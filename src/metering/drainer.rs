use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Map, Value};
use sqlx::PgPool;
use tokio::sync::Notify;
use uuid::Uuid;

use crate::error::Result;

use super::writer::{Throttle, check_redis_url};
use super::{DRAINER_STOP_TIMEOUT, LOG_EVERY, REDIS_TIMEOUT, STREAM_MAXLEN};

/// The outbox backlog: pending rows and the age in seconds of the oldest one (0 when none). An old
/// pending row is undelivered spend.
pub async fn outbox_backlog(pool: &PgPool) -> Result<(i64, i64)> {
    let (pending, oldest): (i64, i64) = sqlx::query_as(
        "SELECT count(*), COALESCE(EXTRACT(EPOCH FROM now() - min(created_at)), 0)::int8 \
         FROM metering_outbox WHERE status = 'pending'",
    )
    .fetch_one(pool)
    .await?;
    Ok((pending, oldest))
}

/// The drainer's knobs.
#[derive(Clone, Copy, Debug)]
pub struct DrainerConfig {
    /// Wait after a pass that found work but less than a full batch, and the first wait once the
    /// outbox is empty.
    pub interval: Duration,
    /// Each pass that finds nothing doubles the wait, from `interval` up to this; any work found
    /// resets it to `interval`. An idle server polls the outbox ~twice a minute, not every second.
    /// (Polling, not LISTEN/NOTIFY: that does not survive a transaction-mode pgbouncer.)
    pub idle_max: Duration,
    /// Rows claimed (and XADDed in one pipeline) per pass.
    pub batch: i64,
    /// A claimed row is leased for this long (`next_attempt_at` moved ahead), so no other drainer
    /// takes it while its XADD runs; a drainer that dies mid-pass releases its rows when the lease
    /// runs out. Must exceed `REDIS_TIMEOUT` plus the time to mark the rows.
    pub lease: Duration,
    /// A row whose XADD failed is retried after `retry_min · 2^(attempts-1)`, at most `retry_max`;
    /// the drainer itself backs off the same way after a failed pass.
    pub retry_min: Duration,
    pub retry_max: Duration,
    /// Sent rows are deleted once older than this.
    pub retention: Duration,
    pub prune_every: Duration,
}

impl Default for DrainerConfig {
    fn default() -> Self {
        DrainerConfig {
            interval: Duration::from_secs(1),
            idle_max: Duration::from_secs(30),
            batch: 500,
            lease: Duration::from_secs(60),
            retry_min: Duration::from_secs(1),
            retry_max: Duration::from_secs(300),
            retention: Duration::from_secs(7 * 24 * 3600),
            prune_every: Duration::from_secs(3600),
        }
    }
}

/// What one drain pass did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrainReport {
    /// Rows XADDed and marked sent.
    pub sent: usize,
    /// Rows claimed that were not delivered (rescheduled with backoff).
    pub failed: usize,
    /// Why Redis could not be used (`None`: it could).
    pub redis_error: Option<String>,
}

/// Delivers `metering_outbox` to billing's stream. A pass:
/// 1. CLAIMS due pending rows in one autocommitted statement (`FOR UPDATE SKIP LOCKED`, and a
///    lease: `next_attempt_at` moved `lease` ahead), so any number of replicas drain without
///    taking the same row;
/// 2. XADDs them (`MAXLEN ~ STREAM_MAXLEN`, one pipeline) with NO database transaction open;
/// 3. marks each row sent, or reschedules it with backoff, in short statements.
///
/// A row whose payload cannot be read is rescheduled on its own; the rest of the batch goes on.
/// At least once: a crash between the XADD and the marking re-sends the rows once the lease runs
/// out, and billing deduplicates on `event_key`.
pub struct Drainer {
    pool: PgPool,
    client: redis::Client,
    stream: String,
    cfg: DrainerConfig,
    conn: Option<redis::aio::ConnectionManager>,
}

/// One row's payload as XADD field / value pairs; `None` when it is not a JSON object.
pub(super) fn xadd_fields(payload: &str) -> Option<Vec<(String, String)>> {
    let fields: Map<String, Value> = serde_json::from_str(payload).ok()?;
    Some(
        fields
            .into_iter()
            .map(|(k, v)| {
                let v = match v {
                    Value::String(s) => s,
                    other => other.to_string(),
                };
                (k, v)
            })
            .collect(),
    )
}

impl Drainer {
    pub fn new(pool: PgPool, redis_url: &str, stream: &str, cfg: DrainerConfig) -> Result<Self> {
        Ok(Drainer {
            pool,
            client: check_redis_url(redis_url)?,
            stream: stream.to_string(),
            cfg,
            conn: None,
        })
    }

    async fn connection(
        &mut self,
    ) -> std::result::Result<&mut redis::aio::ConnectionManager, String> {
        if self.conn.is_none() {
            // one connect attempt per pass: the drainer loop does its own backoff
            let config = redis::aio::ConnectionManagerConfig::new()
                .set_number_of_retries(1)
                .set_connection_timeout(Some(REDIS_TIMEOUT))
                .set_response_timeout(Some(REDIS_TIMEOUT));
            let connected = tokio::time::timeout(
                REDIS_TIMEOUT,
                redis::aio::ConnectionManager::new_with_config(self.client.clone(), config),
            )
            .await;
            match connected {
                Ok(Ok(c)) => self.conn = Some(c),
                Ok(Err(e)) => return Err(format!("connect: {:?}", e.kind())),
                Err(_) => return Err("connect: timeout".to_string()),
            }
        }
        self.conn
            .as_mut()
            .ok_or_else(|| "connect: no connection".to_string())
    }

    async fn reschedule(&self, ids: &[Uuid], error: &str) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        sqlx::query(
            "UPDATE metering_outbox \
             SET attempts = attempts + 1, last_error = $2, \
                 next_attempt_at = now() + make_interval(secs => \
                   LEAST($4::float8, $3::float8 * power(2, attempts))) \
             WHERE id = ANY($1) AND status = 'pending'",
        )
        .bind(ids)
        .bind(error)
        .bind(self.cfg.retry_min.as_secs_f64())
        .bind(self.cfg.retry_max.as_secs_f64())
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// One pass (see [`Drainer`]). A database error is `Err`; a Redis failure is in the report.
    pub async fn drain_once(&mut self) -> Result<DrainReport> {
        // no row is claimed while Redis cannot even be reached
        if let Err(e) = self.connection().await {
            return Ok(DrainReport {
                redis_error: Some(e),
                ..DrainReport::default()
            });
        }
        // 1. claim + lease, committed at once: no transaction stays open across Redis
        let rows: Vec<(Uuid, String)> = sqlx::query_as(
            "UPDATE metering_outbox o \
             SET next_attempt_at = now() + make_interval(secs => $2::float8) \
             FROM (SELECT id FROM metering_outbox \
                   WHERE status = 'pending' AND next_attempt_at <= now() \
                   ORDER BY next_attempt_at, id \
                   LIMIT $1 \
                   FOR UPDATE SKIP LOCKED) c \
             WHERE o.id = c.id \
             RETURNING o.id, o.payload::text",
        )
        .bind(self.cfg.batch.max(1))
        .bind(self.cfg.lease.as_secs_f64())
        .fetch_all(&self.pool)
        .await?;
        if rows.is_empty() {
            return Ok(DrainReport::default());
        }
        // 2. one XADD per readable row; an unreadable one is set aside, the rest go on
        let mut ids = Vec::with_capacity(rows.len());
        let mut unreadable = Vec::new();
        let mut pipe = redis::pipe();
        pipe.ignore_errors();
        for (id, payload) in &rows {
            let Some(fields) = xadd_fields(payload) else {
                unreadable.push(*id);
                continue;
            };
            pipe.cmd("XADD")
                .arg(&self.stream)
                .arg("MAXLEN")
                .arg("~")
                .arg(STREAM_MAXLEN)
                .arg("*");
            for (k, v) in fields {
                pipe.arg(k).arg(v);
            }
            ids.push(*id);
        }
        let mut sent = Vec::new();
        let mut failed: Vec<Uuid> = Vec::new();
        let mut redis_error = None;
        if !ids.is_empty() {
            let answered = match self.connection().await {
                Ok(conn) => {
                    match tokio::time::timeout(
                        REDIS_TIMEOUT,
                        pipe.query_async::<Vec<redis::RedisResult<String>>>(conn),
                    )
                    .await
                    {
                        Ok(Ok(results)) => Ok(results),
                        Ok(Err(e)) => Err(format!("xadd: {:?}", e.kind())),
                        Err(_) => Err("xadd: timeout".to_string()),
                    }
                }
                Err(e) => Err(e),
            };
            match answered {
                Ok(results) => {
                    for (i, id) in ids.iter().enumerate() {
                        match results.get(i) {
                            Some(Ok(_)) => sent.push(*id),
                            Some(Err(e)) => {
                                redis_error = Some(format!("xadd: {:?}", e.kind()));
                                failed.push(*id);
                            }
                            None => failed.push(*id),
                        }
                    }
                }
                Err(error) => {
                    // a failed or hung pipeline: rebuild the connection for the next pass
                    self.conn = None;
                    redis_error = Some(error);
                    failed = ids.clone();
                }
            }
        }
        // 3. mark, in short statements
        if !sent.is_empty() {
            sqlx::query(
                "UPDATE metering_outbox \
                 SET status = 'sent', sent_at = now(), last_error = NULL \
                 WHERE id = ANY($1) AND status = 'pending'",
            )
            .bind(sent.as_slice())
            .execute(&self.pool)
            .await?;
        }
        let error = redis_error
            .clone()
            .unwrap_or_else(|| "xadd: no reply".to_string());
        self.reschedule(&failed, &error).await?;
        if !unreadable.is_empty() {
            tracing::error!(
                rows = unreadable.len(),
                "metering: outbox rows whose payload is not a JSON object; rescheduled"
            );
            self.reschedule(&unreadable, "payload is not a JSON object")
                .await?;
        }
        Ok(DrainReport {
            sent: sent.len(),
            failed: failed.len() + unreadable.len(),
            redis_error,
        })
    }

    /// Deletes sent rows older than the retention window; returns how many.
    pub async fn prune(&self) -> Result<u64> {
        let done = sqlx::query(
            "DELETE FROM metering_outbox WHERE id IN ( \
               SELECT id FROM metering_outbox \
               WHERE status = 'sent' AND sent_at < now() - make_interval(secs => $1::float8) \
               LIMIT 10000)",
        )
        .bind(self.cfg.retention.as_secs_f64())
        .execute(&self.pool)
        .await?;
        Ok(done.rows_affected())
    }

    /// Runs passes until [`DrainerHandle::stop`], which gets one last pass (the stop wakes any
    /// wait). The wait before the next pass is [`Pace`]'s: none after a full batch, `interval`
    /// after a partial one, `interval` doubling to `idle_max` while the outbox stays empty, and a
    /// backoff after a failed pass (database or Redis; `retry_min` doubling to `retry_max`);
    /// failures are logged at most once per `LOG_EVERY` with their count. Sent rows are pruned
    /// every `prune_every`.
    pub fn spawn(mut self) -> DrainerHandle {
        let stop = Arc::new(Notify::new());
        let stopped = Arc::clone(&stop);
        let task = tokio::spawn(async move {
            let mut pace = Pace::new(self.cfg);
            let mut failures = Throttle::new(LOG_EVERY);
            let mut pruned_at: Option<Instant> = None;
            let mut last = false;
            loop {
                let wait = match self.drain_once().await {
                    Ok(
                        report @ DrainReport {
                            redis_error: None, ..
                        },
                    ) => pace.delivered(&report),
                    Ok(DrainReport {
                        redis_error: Some(error),
                        failed,
                        ..
                    }) => {
                        if let Some(n) = failures.hit(Instant::now()) {
                            tracing::warn!(
                                failures = n,
                                rescheduled = failed,
                                %error,
                                "metering: redis unavailable; cost events stay in the outbox"
                            );
                        }
                        pace.failed()
                    }
                    Err(e) => {
                        if let Some(n) = failures.hit(Instant::now()) {
                            tracing::warn!(failures = n, error = %e, "metering: outbox drain failed");
                        }
                        pace.failed()
                    }
                };
                if last {
                    return;
                }
                if pruned_at.is_none_or(|t| t.elapsed() >= self.cfg.prune_every) {
                    pruned_at = Some(Instant::now());
                    match self.prune().await {
                        Ok(0) => {}
                        Ok(n) => tracing::debug!(pruned = n, "metering: sent outbox rows pruned"),
                        Err(e) => tracing::warn!(error = %e, "metering: outbox prune failed"),
                    }
                }
                tokio::select! {
                    // stop: one more pass for what the shutdown flush just wrote, then return
                    _ = stopped.notified() => last = true,
                    _ = tokio::time::sleep(wait) => {}
                }
            }
        });
        DrainerHandle { stop, task }
    }
}

/// The drainer loop's wait before its next pass.
#[derive(Debug)]
pub(super) struct Pace {
    cfg: DrainerConfig,
    /// Next wait after an empty pass: `interval` doubling to `idle_max`.
    idle: Duration,
    /// Next wait after a failed pass: `retry_min` doubling to `retry_max`.
    backoff: Duration,
}

impl Pace {
    pub(super) fn new(cfg: DrainerConfig) -> Self {
        Pace {
            cfg,
            idle: cfg.interval,
            backoff: cfg.retry_min,
        }
    }

    /// After a pass that reached Redis: no wait after a full batch, `interval` after any work,
    /// the growing idle wait after an empty pass.
    pub(super) fn delivered(&mut self, report: &DrainReport) -> Duration {
        self.backoff = self.cfg.retry_min;
        let claimed = report.sent + report.failed;
        if claimed == 0 {
            let wait = self.idle;
            self.idle = (self.idle * 2).min(self.cfg.idle_max.max(self.cfg.interval));
            return wait;
        }
        self.idle = self.cfg.interval;
        if (report.sent as i64) >= self.cfg.batch.max(1) {
            Duration::ZERO
        } else {
            self.cfg.interval
        }
    }

    /// After a failed pass (database or Redis).
    pub(super) fn failed(&mut self) -> Duration {
        let wait = self.backoff;
        self.backoff = (self.backoff * 2).min(self.cfg.retry_max);
        wait
    }
}

/// A running [`Drainer`].
pub struct DrainerHandle {
    stop: Arc<Notify>,
    task: tokio::task::JoinHandle<()>,
}

impl DrainerHandle {
    /// Stops after one last pass, waiting at most `DRAINER_STOP_TIMEOUT` (then the task is
    /// aborted; rows it had leased are taken again by any drainer once the lease runs out).
    pub async fn stop(self) {
        self.stop.notify_one();
        let abort = self.task.abort_handle();
        if tokio::time::timeout(DRAINER_STOP_TIMEOUT, self.task)
            .await
            .is_err()
        {
            abort.abort();
        }
    }
}
