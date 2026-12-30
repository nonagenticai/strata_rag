use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use sqlx::{PgConnection, PgPool};
use tokio::sync::{Notify, mpsc};

use crate::error::{Result, StrataError};
use crate::text::TokenCounter;

use super::event::{Attribution, CostEvent, ProviderMeta, Usage, record};
use super::{
    DB_TIMEOUT, LOG_EVERY, QUEUE_CAPACITY, TOKENS_COUNTED_BY, WRITE_RETRY_MAX, WRITE_RETRY_MIN,
};

async fn insert_rows(
    conn: &mut PgConnection,
    events: &[CostEvent],
) -> std::result::Result<u64, sqlx::Error> {
    let mut tenants = Vec::with_capacity(events.len());
    let mut keys = Vec::with_capacity(events.len());
    let mut payloads = Vec::with_capacity(events.len());
    for e in events {
        let (Some(t), Some(k)) = (e.tenant_id(), e.event_key()) else {
            tracing::error!("metering: a cost event without tenant_id / event_key; not recorded");
            continue;
        };
        tenants.push(t);
        keys.push(k);
        payloads.push(e.payload());
    }
    if keys.is_empty() {
        return Ok(0);
    }
    let done = sqlx::query(
        "INSERT INTO metering_outbox (tenant_id, event_key, payload) \
         SELECT t, k, p::jsonb FROM unnest($1::uuid[], $2::uuid[], $3::text[]) AS u(t, k, p) \
         ON CONFLICT (event_key) DO NOTHING",
    )
    .bind(tenants)
    .bind(keys)
    .bind(payloads)
    .execute(conn)
    .await?;
    Ok(done.rows_affected())
}

/// Inserts `events` into `metering_outbox` in one statement. An event already there (same
/// `event_key`) is skipped, so writing the same events twice records each once.
pub async fn insert_outbox(conn: &mut PgConnection, events: &[CostEvent]) -> Result<u64> {
    Ok(insert_rows(conn, events).await?)
}

/// Rate-limits a repeated warning: [`Throttle::hit`] answers `Some(n)` (the `n` occurrences since
/// the last logged one, this one included) at most once per interval, else `None`.
#[derive(Debug)]
pub struct Throttle {
    interval: Duration,
    last: Option<Instant>,
    unlogged: u64,
}

impl Throttle {
    pub fn new(interval: Duration) -> Self {
        Throttle {
            interval,
            last: None,
            unlogged: 0,
        }
    }

    pub fn hit(&mut self, now: Instant) -> Option<u64> {
        self.unlogged += 1;
        match self.last {
            Some(last) if now.saturating_duration_since(last) < self.interval => None,
            _ => {
                self.last = Some(now);
                Some(std::mem::take(&mut self.unlogged))
            }
        }
    }
}

/// The batch writer's knobs: an INSERT is issued when `batch_max` events are waiting or `linger`
/// after the first of them, whichever comes first (or at once on [`Metering::flush`]).
#[derive(Clone, Copy, Debug)]
pub struct WriterConfig {
    pub batch_max: usize,
    pub linger: Duration,
}

impl Default for WriterConfig {
    fn default() -> Self {
        WriterConfig {
            batch_max: 256,
            linger: Duration::from_millis(200),
        }
    }
}

/// Where events go: the outbox batch writer, or a test receiver.
enum Sink {
    Outbox {
        /// Tells the writer to INSERT what it holds now ([`Metering::flush`]).
        wake: Arc<Notify>,
    },
    Capture,
}

/// The recorder: a bounded in-memory queue in front of one Postgres batch writer
/// (`metering_outbox`). [`Metering::emit`] never waits on the database; the drainer
/// ([`Drainer`], in `strata serve`) takes the rows to Redis.
pub struct Metering {
    tx: mpsc::Sender<CostEvent>,
    tc: Arc<dyn TokenCounter>,
    sink: Sink,
    /// Events queued and not yet in the outbox (outbox mode).
    pending: Arc<AtomicUsize>,
    /// Events lost: queue full, or a row Postgres refused (logged with its payload).
    dropped: Arc<AtomicU64>,
    /// True while the batch writer task is running, false before it starts and after it returns.
    ///
    /// The writer sets `strata_metering_writer_alive` itself, but that write happens at task
    /// start, which is BEFORE the process installs its metrics recorder (`metrics::handle()` is
    /// installed lazily, by the router). A gauge set against the default no-op recorder is
    /// dropped, so the alert read `absent(...)` forever on a healthy writer (measured
    /// 2026-12-10). The flag is the honest source: `metrics::snapshot` reads it at scrape time,
    /// after the recorder exists.
    pub(crate) alive: Arc<AtomicBool>,
    queue_full: Mutex<Throttle>,
}

impl std::fmt::Debug for Metering {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Metering").finish_non_exhaustive()
    }
}

/// `METERING_REDIS_URL` must parse as a Redis URL; the error never echoes it (it may carry a
/// password).
pub fn check_redis_url(url: &str) -> Result<redis::Client> {
    redis::Client::open(url).map_err(|_| {
        StrataError::Config("METERING_REDIS_URL is not a valid redis:// URL".to_string())
    })
}

impl Metering {
    /// Starts the batch writer on `pool` (needs a tokio runtime). `tc` counts tokens for events.
    pub fn start(pool: PgPool, tc: Arc<dyn TokenCounter>) -> Arc<Self> {
        Self::start_with(pool, tc, WriterConfig::default())
    }

    pub fn start_with(pool: PgPool, tc: Arc<dyn TokenCounter>, cfg: WriterConfig) -> Arc<Self> {
        let (tx, rx) = mpsc::channel(QUEUE_CAPACITY);
        let pending = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicU64::new(0));
        let wake = Arc::new(Notify::new());
        let alive = Arc::new(AtomicBool::new(false));
        tokio::spawn(write_batches(
            pool,
            rx,
            Arc::clone(&pending),
            Arc::clone(&dropped),
            Arc::clone(&wake),
            Arc::clone(&alive),
            cfg,
        ));
        Arc::new(Metering {
            tx,
            tc,
            sink: Sink::Outbox { wake },
            pending,
            dropped,
            alive,
            queue_full: Mutex::new(Throttle::new(LOG_EVERY)),
        })
    }

    /// Events go to the returned receiver instead of the outbox (tests).
    pub fn capture(tc: Arc<dyn TokenCounter>) -> (Arc<Self>, mpsc::Receiver<CostEvent>) {
        let (tx, rx) = mpsc::channel(QUEUE_CAPACITY);
        (
            Arc::new(Metering {
                tx,
                tc,
                sink: Sink::Capture,
                pending: Arc::new(AtomicUsize::new(0)),
                dropped: Arc::new(AtomicU64::new(0)),
                alive: Arc::new(AtomicBool::new(false)),
                queue_full: Mutex::new(Throttle::new(LOG_EVERY)),
            }),
            rx,
        )
    }

    /// Token count of `texts` with strata's tokenizer.
    pub fn tokens<'a>(&self, texts: impl IntoIterator<Item = &'a str>) -> u64 {
        texts.into_iter().map(|t| self.tc.count(t) as u64).sum()
    }

    /// Records the event for `usage` as the call returns; never waits, never fails the caller.
    pub fn emit(&self, attr: &Attribution, meta: &ProviderMeta, usage: Usage) {
        if meta.metered_upstream {
            return;
        }
        self.enqueue(record(attr, meta, &usage));
    }

    /// Events queued and not yet in the outbox.
    pub fn queued(&self) -> usize {
        self.pending.load(Ordering::SeqCst)
    }

    /// Events lost since start (queue full, or refused by Postgres).
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::SeqCst)
    }

    /// True while the batch writer task is running. Read at scrape time by
    /// `metrics::snapshot`, which is the only place the gauge can be set reliably.
    pub fn writer_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    /// Queues `event` for the batch writer; a full queue drops it (counted, throttled warning).
    pub fn enqueue(&self, event: CostEvent) {
        let outbox = matches!(self.sink, Sink::Outbox { .. });
        if outbox {
            self.pending.fetch_add(1, Ordering::SeqCst);
        }
        let Err(e) = self.tx.try_send(event) else {
            return;
        };
        if outbox {
            self.pending.fetch_sub(1, Ordering::SeqCst);
        }
        self.dropped.fetch_add(1, Ordering::SeqCst);
        let reason = match e {
            mpsc::error::TrySendError::Full(_) => "metering queue full",
            mpsc::error::TrySendError::Closed(_) => "metering writer stopped",
        };
        let logged = self
            .queue_full
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .hit(Instant::now());
        if let Some(dropped) = logged {
            tracing::warn!(
                dropped,
                capacity = QUEUE_CAPACITY,
                "{reason}; cost events dropped"
            );
        }
    }

    /// Has the writer INSERT everything queued now and waits, at most `timeout`, until it is in the
    /// outbox; returns how many events were still not written. Every process calls this before it
    /// exits (`cli::run_command`; `strata serve` before stopping its drainer).
    pub async fn flush(&self, timeout: Duration) -> usize {
        let Sink::Outbox { wake } = &self.sink else {
            return 0;
        };
        let deadline = Instant::now() + timeout;
        loop {
            let left = self.pending.load(Ordering::SeqCst);
            if left == 0 || Instant::now() >= deadline {
                return left;
            }
            wake.notify_one();
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

/// `extra` for an event: the given pairs plus `tokens_counted_by` when tokens were counted here.
pub fn extra(pairs: &[(&str, Value)], counted: bool) -> Map<String, Value> {
    let mut m: Map<String, Value> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    if counted {
        m.insert("tokens_counted_by".to_string(), json!(TOKENS_COUNTED_BY));
    }
    m
}

/// An INSERT failure: transient (Postgres unreachable, pool exhausted, timeout, a lost race, a
/// missing privilege or any other server-side condition an operator can fix) is retried with the
/// batch kept; only a refusal of the DATA itself will fail again on every retry of that row.
fn is_poison(e: &sqlx::Error) -> bool {
    match e {
        sqlx::Error::Database(db) => db.code().is_some_and(|c| is_poison_code(&c)),
        sqlx::Error::Encode(_) => true,
        _ => false,
    }
}

/// SQLSTATE codes that say this row's data is bad: class 22 (data exception, e.g. 22P05 a NUL in
/// jsonb) and class 23 (integrity constraint). Never class 42 (42501 insufficient_privilege: a
/// broken grant would drop every event), 08 (connection), 53 (resources), 57 (shutdown), 40 (lost
/// race): those are retried.
pub(super) fn is_poison_code(code: &str) -> bool {
    code.starts_with("22") || code.starts_with("23")
}

#[derive(Debug)]
pub(super) enum WriteFailure {
    Transient(String),
    Poison(String),
}

async fn write_batch(pool: &PgPool, events: &[CostEvent]) -> std::result::Result<(), WriteFailure> {
    let mut conn = pool
        .acquire()
        .await
        .map_err(|e| WriteFailure::Transient(e.to_string()))?;
    match tokio::time::timeout(DB_TIMEOUT, insert_rows(&mut conn, events)).await {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(e)) if is_poison(&e) => Err(WriteFailure::Poison(e.to_string())),
        Ok(Err(e)) => Err(WriteFailure::Transient(e.to_string())),
        Err(_) => Err(WriteFailure::Transient("timeout".to_string())),
    }
}

/// One guarded outbox write. `Panicked` is the case that used to be invisible: a panic inside the
/// write ended the writer task, the `JoinHandle` was dropped, and billing writes stopped for the
/// life of the process with nothing logged.
pub(super) enum GuardedWrite {
    Wrote(std::result::Result<(), WriteFailure>),
    Panicked(String),
}

/// Test-only: makes the next guarded write panic, so the catch-and-retry path can be exercised.
/// Compiled out of every other build.
#[cfg(test)]
pub(super) static PANIC_ON_NEXT_WRITE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Runs one outbox write in its own task, so its panic is observed here rather than unwinding the
/// batch writer. The batch is cloned: on a panic it is kept and retried, never lost.
pub(super) async fn guarded_write(pool: PgPool, events: Vec<CostEvent>) -> GuardedWrite {
    let task = tokio::spawn(async move {
        #[cfg(test)]
        if PANIC_ON_NEXT_WRITE.swap(false, Ordering::SeqCst) {
            panic!("injected outbox write panic");
        }
        write_batch(&pool, &events).await
    });
    match task.await {
        Ok(result) => GuardedWrite::Wrote(result),
        Err(join) if join.is_panic() => {
            let payload = join.into_panic();
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic payload".to_string());
            GuardedWrite::Panicked(message)
        }
        Err(join) => GuardedWrite::Panicked(format!("writer task aborted: {join}")),
    }
}

/// One caught write panic: counted and logged at ERROR, because this is the class of failure that
/// used to stop billing writes with no signal at all.
fn record_writer_panic(message: &str, held: usize, queued: usize) {
    ::metrics::counter!("strata_metering_writer_panics_total").increment(1);
    tracing::error!(
        held,
        queued,
        panic = %message,
        "metering: outbox write panicked; the writer stays up and retries"
    );
}

/// Inserts a batch Postgres refused one event at a time. Returns how many events were settled
/// (written or dropped) and the transient error that stopped the pass, if any. A panicked event is
/// kept (`done` does not advance past it), counted and logged with the batch path's counter.
pub(super) async fn insert_one_by_one(
    pool: &PgPool,
    batch: &[CostEvent],
    pending: &AtomicUsize,
    dropped: &AtomicU64,
) -> (usize, Option<String>) {
    let mut transient = None;
    let mut done = 0;
    for e in batch {
        match guarded_write(pool.clone(), vec![e.clone()]).await {
            GuardedWrite::Wrote(Ok(())) => {}
            GuardedWrite::Wrote(Err(WriteFailure::Poison(error))) => {
                dropped.fetch_add(1, Ordering::SeqCst);
                tracing::error!(
                    event_key = e.get("event_key").unwrap_or_default(),
                    payload = %e.payload(),
                    %error,
                    "metering: outbox refused a cost event; dropped"
                );
            }
            GuardedWrite::Wrote(Err(WriteFailure::Transient(error))) => {
                transient = Some(error);
                break;
            }
            GuardedWrite::Panicked(message) => {
                // the event is kept (`done` is not advanced past it) and retried
                record_writer_panic(&message, batch.len(), pending.load(Ordering::SeqCst));
                transient = Some(format!("write panicked: {message}"));
                break;
            }
        }
        done += 1;
    }
    (done, transient)
}

/// The batch writer: collects queued events (up to `batch_max`, for at most `linger`, or until a
/// flush) and INSERTs them in one statement. A transient failure keeps the batch and retries
/// (`WRITE_RETRY_MIN` doubling to `WRITE_RETRY_MAX`). A batch Postgres REFUSES is not retried as a
/// batch (it would block every later event forever): its events are inserted one by one, and an
/// event refused on its own is logged at error with its payload and counted in `dropped`.
///
/// Every write runs through [`guarded_write`], so a panic in the write path is logged, counted in
/// `strata_metering_writer_panics_total` and retried — it cannot end the writer. `strata_metering_
/// writer_alive` is 1 for as long as this loop runs and 0 only when the channel closes, i.e. at
/// shutdown, which is the one honest reason for billing writes to stop.
async fn write_batches(
    pool: PgPool,
    mut rx: mpsc::Receiver<CostEvent>,
    pending: Arc<AtomicUsize>,
    dropped: Arc<AtomicU64>,
    wake: Arc<Notify>,
    alive: Arc<AtomicBool>,
    cfg: WriterConfig,
) {
    let batch_max = cfg.batch_max.max(1);
    let mut batch: Vec<CostEvent> = Vec::new();
    let mut open = true;
    let mut retry = WRITE_RETRY_MIN;
    let mut failed = Throttle::new(LOG_EVERY);
    alive.store(true, Ordering::SeqCst);
    ::metrics::gauge!("strata_metering_writer_alive").set(1.0);
    'writer: loop {
        if batch.is_empty() {
            if !open {
                break 'writer;
            }
            match rx.recv().await {
                Some(e) => batch.push(e),
                None => break 'writer,
            }
        }
        if open {
            let deadline = tokio::time::Instant::now() + cfg.linger;
            while batch.len() < batch_max {
                tokio::select! {
                    biased;
                    e = rx.recv() => match e {
                        Some(e) => batch.push(e),
                        None => {
                            open = false;
                            break;
                        }
                    },
                    _ = wake.notified() => break,
                    _ = tokio::time::sleep_until(deadline) => break,
                }
            }
        }
        let transient = match guarded_write(pool.clone(), batch.clone()).await {
            GuardedWrite::Wrote(Ok(())) => {
                pending.fetch_sub(batch.len(), Ordering::SeqCst);
                batch.clear();
                None
            }
            GuardedWrite::Wrote(Err(WriteFailure::Poison(error))) => {
                tracing::warn!(
                    events = batch.len(),
                    %error,
                    "metering: outbox refused a batch; inserting its events one by one"
                );
                let (done, transient) = insert_one_by_one(&pool, &batch, &pending, &dropped).await;
                pending.fetch_sub(done, Ordering::SeqCst);
                batch.drain(..done);
                transient
            }
            GuardedWrite::Wrote(Err(WriteFailure::Transient(error))) => Some(error),
            GuardedWrite::Panicked(message) => {
                // The batch is kept: a panic is not evidence that the events are unwritable.
                record_writer_panic(&message, batch.len(), pending.load(Ordering::SeqCst));
                Some(format!("write panicked: {message}"))
            }
        };
        match transient {
            None => retry = WRITE_RETRY_MIN,
            Some(error) => {
                if let Some(failures) = failed.hit(Instant::now()) {
                    tracing::warn!(
                        failures,
                        held = batch.len(),
                        queued = pending.load(Ordering::SeqCst),
                        %error,
                        "metering: outbox insert failed; retrying (events are held in memory)"
                    );
                }
                tokio::time::sleep(retry).await;
                retry = (retry * 2).min(WRITE_RETRY_MAX);
            }
        }
    }
    alive.store(false, Ordering::SeqCst);
    ::metrics::gauge!("strata_metering_writer_alive").set(0.0);
}
