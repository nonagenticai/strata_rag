//! Background jobs on `ingest_jobs`: async ingest (`POST /api/stores/{id}/documents/async`) and
//! re-embed (`POST /api/stores/{id}/reembed`). The request answers 202 with a job id and the work
//! runs in the background, for an operation a proxy would cut at its ~100 s idle timeout
//! (`POST /api/eval` went async for the same reason). The lifecycle mirrors `crate::reembed_copy`:
//! a heartbeat while the job runs, and a running row whose process stopped beating reads `failed`
//! (`interrupted`). `kind` tells the two apart; the module name is historical and becomes `jobs`
//! when the modules are split.

use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use sqlx::types::chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::ingest::{IngestRequest, KnowledgeTag, SourceTag};
use crate::tenant::Tenant;

/// A running job whose `heartbeat_at` is older than this reads `failed` (`interrupted`).
pub const INGEST_STALE_AFTER: Duration = Duration::from_secs(60);
/// How often [`Engine::sweep_stale_jobs`] runs while the server serves. The sweep does not depend
/// on this interval for correctness — it also runs at startup and on every submit — it only
/// bounds how long a dead process's job can pin a tenant's cap when nothing else happens.
pub const JOB_SWEEP_EVERY: Duration = Duration::from_secs(30);
/// How often a running job beats.
const BEAT_EVERY: Duration = Duration::from_secs(10);
/// What a `failed` job says when its task panicked or the error is a 500 (never internals).
const INTERNAL_MESSAGE: &str = "internal server error";
/// What a stale `running` job is rewritten to.
const INTERRUPTED: &str = "interrupted: the process handling this job stopped";

const JOB_COLS: &str =
    "id, store_id, state, source, chunks, error, started_at, finished_at, kind, detail";

type JobRow = (
    Uuid,
    Uuid,
    String,
    String,
    i32,
    Option<String>,
    DateTime<Utc>,
    Option<DateTime<Utc>>,
    String,
    serde_json::Value,
);

fn rfc3339(t: DateTime<Utc>) -> String {
    t.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()
}

fn job_of(r: JobRow) -> IngestJob {
    IngestJob {
        job: r.0,
        store_id: r.1,
        state: r.2,
        source: r.3,
        chunks: r.4,
        error: r.5,
        started_at: rfc3339(r.6),
        finished_at: r.7.map(rfc3339),
        kind: r.8,
        detail: r.9,
    }
}

/// A job as `POST` (202) and its `GET` answer it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct IngestJob {
    pub job: Uuid,
    pub store_id: Uuid,
    /// `ingest` or `reembed`.
    pub kind: String,
    pub state: String,
    pub source: String,
    pub chunks: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    /// Free-form outcome: a re-embed records `{stores, chunks, embed_model}` when it finishes.
    pub detail: serde_json::Value,
}

/// The work a job carries: owned, because the background task outlives the request.
pub struct PendingIngest {
    pub store_id: Uuid,
    pub source: String,
    pub title: Option<String>,
    pub text: String,
    pub tag: SourceTag,
    pub knowledge: KnowledgeTag,
}

/// A task beating `job`'s `heartbeat_at` every `every` until the returned [`AbortOnDrop`] guard
/// is dropped.
fn heartbeat(pool: sqlx::PgPool, job: Uuid, every: Duration) -> AbortOnDrop<()> {
    AbortOnDrop(tokio::spawn(async move {
        let mut tick = tokio::time::interval(every);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            if let Err(e) = sqlx::query(
                "UPDATE ingest_jobs SET heartbeat_at = now() WHERE id = $1 AND state = 'running'",
            )
            .bind(job)
            .execute(&pool)
            .await
            {
                tracing::warn!(%job, error = %e, "background job heartbeat not stored");
            }
        }
    }))
}

/// Aborts the task it holds when dropped, so a supervisor that is cancelled — an abort, a
/// shutdown, a dropped `select!` arm — stops both the beat and the work instead of leaving either
/// detached: the beat would otherwise keep a dead job's row `running` forever, and the work would
/// run on with neither the beat nor the caller's permit alive.
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// [`Engine::sweep_stale_jobs`] on a caller's connection, so it runs inside the transaction that
/// already holds the tenant's job advisory lock. Both job tables carry the same lifecycle and the
/// same `running` ⇒ (`finished_at`, `error`) check; the thresholds differ by table, and each is the
/// one its read path uses.
async fn sweep_stale_jobs_on(conn: &mut sqlx::PgConnection, only: Option<Tenant>) -> Result<u64> {
    let tenant = only.map(|t| t.id());
    // Both UPDATEs select their rows with `FOR UPDATE SKIP LOCKED`: the sweep runs inside a
    // submit's transaction (holding the tenant's advisory lock) and as the global 30 s task, and
    // two plain UPDATEs over an overlapping row set would deadlock against each other. A row a
    // submit's transaction holds is skipped here and swept on the next tick, which is safe because
    // the sweep is idempotent and runs again every `JOB_SWEEP_EVERY`.
    // There is no `finished_at`/`error` conflict: a `running` row has both NULL by the table's
    // check constraint, so the update cannot violate it.
    let ingest = sqlx::query(
        "UPDATE ingest_jobs SET state = 'failed', error = $2, finished_at = now() \
         WHERE id IN (SELECT id FROM ingest_jobs \
                      WHERE state = 'running' AND ($1::uuid IS NULL OR tenant = $1) \
                        AND heartbeat_at < now() - make_interval(secs => $3) \
                      FOR UPDATE SKIP LOCKED)",
    )
    .bind(tenant)
    .bind(INTERRUPTED)
    .bind(INGEST_STALE_AFTER.as_secs_f64())
    .execute(&mut *conn)
    .await?
    .rows_affected();
    let copies = sqlx::query(
        "UPDATE reembed_copy_jobs SET state = 'failed', error = $2, finished_at = now() \
         WHERE id IN (SELECT id FROM reembed_copy_jobs \
                      WHERE state = 'running' AND ($1::uuid IS NULL OR tenant = $1) \
                        AND heartbeat_at < now() - make_interval(secs => $3) \
                      FOR UPDATE SKIP LOCKED)",
    )
    .bind(tenant)
    .bind(crate::reembed_copy::INTERRUPTED)
    .bind(crate::reembed_copy::REEMBED_COPY_STALE_AFTER.as_secs_f64())
    .execute(&mut *conn)
    .await?
    .rows_affected();
    let hierarchies = sqlx::query(
        "UPDATE hierarchy_jobs SET state = 'failed', error = $2, finished_at = now() \
         WHERE id IN (SELECT id FROM hierarchy_jobs \
                      WHERE state = 'running' AND ($1::uuid IS NULL OR tenant = $1) \
                        AND heartbeat_at < now() - make_interval(secs => $3) \
                      FOR UPDATE SKIP LOCKED)",
    )
    .bind(tenant)
    .bind(crate::hierarchy::INTERRUPTED)
    .bind(crate::hierarchy::HIERARCHY_STALE_AFTER.as_secs_f64())
    .execute(&mut *conn)
    .await?
    .rows_affected();
    let graphs = sqlx::query(
        "UPDATE graph_jobs SET state = 'interrupted', error = $2, updated_at = now() \
         WHERE id IN (SELECT id FROM graph_jobs \
                      WHERE state = 'running' AND ($1::uuid IS NULL OR tenant = $1) \
                        AND (heartbeat_at IS NULL OR heartbeat_at < now() - make_interval(secs => $3)) \
                      FOR UPDATE SKIP LOCKED)",
    )
    .bind(tenant)
    .bind(crate::graph::INTERRUPTED)
    .bind(crate::graph::GRAPH_STALE_AFTER.as_secs_f64())
    .execute(&mut *conn)
    .await?
    .rows_affected();
    Ok(ingest + copies + hierarchies + graphs)
}

/// Finishes `job` `done` with `chunks`, inside the caller's transaction — the one that writes the
/// document — so the two commit together or not at all. Scoped to the job's own tenant and store,
/// so a caller cannot finish someone else's job by id. A job another path already finished (the
/// stale sweep) matches no `running` row and is a **non-retryable conflict**: the document must not
/// commit under a `failed` job. The caller returns the error and the transaction rolls back.
pub(crate) async fn finish_job_in_tx(
    conn: &mut sqlx::PgConnection,
    job: Uuid,
    tenant: Tenant,
    store_id: Uuid,
    chunks: i32,
) -> Result<()> {
    let done = sqlx::query(
        "UPDATE ingest_jobs SET state = 'done', chunks = $4, finished_at = now(), \
         heartbeat_at = now() \
         WHERE id = $1 AND tenant = $2 AND store_id = $3 AND state = 'running'",
    )
    .bind(job)
    .bind(tenant.id())
    .bind(store_id)
    .bind(chunks)
    .execute(&mut *conn)
    .await?;
    if done.rows_affected() != 1 {
        return Err(StrataError::Conflict {
            message: format!("job {job} is no longer running; nothing was written"),
            retryable: false,
        });
    }
    Ok(())
}

impl Engine {
    /// `tenant`'s running background jobs are below `STRATA_TENANT_JOBS`, or this is a retryable
    /// 429. Counts every kind (`ingest_jobs` holds ingest and re-embed; `reembed_copy_jobs` holds
    /// copies) and runs INSIDE the caller's transaction, after taking a per-tenant advisory lock
    /// that lasts to COMMIT — so two concurrent submits cannot both read `cap - 1` and both
    /// insert. A `running` row whose process died is swept to `failed` here, under the same lock,
    /// before the count: a crashed process must not refuse the tenant's next submit.
    pub(crate) async fn check_tenant_jobs(
        &self,
        conn: &mut sqlx::PgConnection,
        tenant: Tenant,
    ) -> Result<()> {
        sqlx::query(
            "SELECT pg_advisory_xact_lock(hashtext('strata_tenant_jobs'), hashtext($1::text))",
        )
        .bind(tenant.id().to_string())
        .execute(&mut *conn)
        .await?;
        // A job whose process died still counts until it is swept. Sweep this tenant's stale rows
        // here, under the same lock, or a crash would refuse every later submit with 429 for as
        // long as its row exists.
        sweep_stale_jobs_on(&mut *conn, Some(tenant)).await?;
        let running: i64 = sqlx::query_scalar(
            "SELECT (SELECT count(*) FROM ingest_jobs WHERE tenant = $1 AND state = 'running') \
                  + (SELECT count(*) FROM reembed_copy_jobs WHERE tenant = $1 AND state = 'running') \
                  + (SELECT count(*) FROM hierarchy_jobs WHERE tenant = $1 AND state = 'running') \
                  + (SELECT count(*) FROM graph_jobs WHERE tenant = $1 AND state = 'running')",
        )
        .bind(tenant.id())
        .fetch_one(&mut *conn)
        .await?;
        let cap = i64::try_from(self.cfg.tenant_jobs).unwrap_or(i64::MAX);
        if running >= cap {
            return Err(StrataError::TooManyRequests(format!(
                "{running} background jobs are already running for this tenant (cap {cap}); \
                 retry when one finishes"
            )));
        }
        Ok(())
    }

    /// Fails with `interrupted` every `running` job of `only` (or of every tenant with `None`)
    /// whose heartbeat is older than its table's stale threshold — the one that decides what the
    /// read paths call stale. The read paths sweep the job a client asks for; this is what makes a
    /// dead process's job fail when no client asks, so its tenant's cap (`STRATA_TENANT_JOBS`),
    /// the one-running-per-store indexes and the streaming job counts cannot stay pinned forever.
    /// Ages are measured on the database clock only, so replicas' clock skew does not matter.
    /// Answers how many rows it failed. The sweep over every tenant also trims `document_changes`.
    pub async fn sweep_stale_jobs(&self, only: Option<Tenant>) -> Result<u64> {
        // The global sweep also bounds the change log: it is the one periodic task every serving
        // process has, with a BM25 index or without. A failure is no reason to skip the jobs.
        if only.is_none()
            && let Err(e) =
                crate::lexical_index::trim_changes(&self.pool, crate::lexical_index::CHANGES_KEPT)
                    .await
        {
            tracing::warn!(error = %e, "trimming the document change log failed; retrying");
        }
        let mut conn = self.pool.acquire().await?;
        sweep_stale_jobs_on(&mut conn, only).await
    }

    /// Runs `work` in a task of its own, attributed to the current metering caller, while a
    /// heartbeat keeps `job` alive every `beat_every`. Both tasks abort when this future is
    /// dropped — an early return, a panic in `work`, or a cancelled supervisor (abort, shutdown, a
    /// dropped `select!` arm) — so neither the beat nor the work outlives it. A panicking `work`
    /// comes back as `Err` carrying [`INTERNAL_MESSAGE`] (the payload is logged), never as an
    /// unwind here and never as an orphaned beat. Public for tests, which pass a short interval.
    pub async fn supervised<T, F>(
        &self,
        job: Uuid,
        beat_every: Duration,
        work: F,
    ) -> std::result::Result<T, String>
    where
        F: std::future::Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let _beat = heartbeat(self.pool.clone(), job, beat_every);
        let caller = crate::metering::current_caller();
        // Both guards abort on drop: if this future is cancelled, neither the beat nor the work
        // task is left detached. The work handle is awaited through a mutable borrow so the guard
        // lives for the whole await and fires only if the await never completes.
        let mut work = AbortOnDrop(tokio::spawn(crate::metering::with_caller(caller, work)));
        match (&mut work.0).await {
            Ok(value) => Ok(value),
            Err(join) => {
                tracing::error!(%job, error = %join, "background job task panicked");
                Err(INTERNAL_MESSAGE.to_string())
            }
        }
    }

    /// Checks the store, stores the job `running` and starts the ingest in a background task.
    /// 404 when `store_id` is not `tenant`'s; a retryable 429 when `STRATA_INGEST_CONCURRENCY`
    /// ingests already run, or the tenant is at `STRATA_TENANT_JOBS`. The permit is taken before
    /// the INSERT, so a refused request leaves no orphan row.
    pub async fn start_ingest(
        self: &Arc<Self>,
        tenant: Tenant,
        work: PendingIngest,
    ) -> Result<IngestJob> {
        let owned: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM stores WHERE id = $1 AND tenant = $2)",
        )
        .bind(work.store_id)
        .bind(tenant.id())
        .fetch_one(&self.pool)
        .await?;
        if !owned {
            return Err(StrataError::NotFound(format!("store {}", work.store_id)));
        }
        let permit = self.ingest_slots.clone().try_acquire_owned().map_err(|_| {
            StrataError::TooManyRequests(format!(
                "{} async ingests are already running; retry when one finishes",
                self.cfg.ingest_concurrency
            ))
        })?;
        let job = Uuid::now_v7();
        // The tenant cap and the INSERT are one transaction: the advisory lock taken by
        // `check_tenant_jobs` is released at COMMIT, so a concurrent submit sees this row.
        let mut tx = self.pool.begin().await?;
        self.check_tenant_jobs(&mut tx, tenant).await?;
        let row: JobRow = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "INSERT INTO ingest_jobs (id, tenant, store_id, state, source) \
             VALUES ($1, $2, $3, 'running', $4) RETURNING {JOB_COLS}"
        )))
        .bind(job)
        .bind(tenant.id())
        .bind(work.store_id)
        .bind(&work.source)
        .fetch_one(&mut *tx)
        .await?;
        tx.commit().await?;
        let (store, source) = (work.store_id, work.source.clone());
        let engine = Arc::clone(self);
        let caller = crate::metering::current_caller();
        tokio::spawn(crate::metering::with_caller(caller, async move {
            engine.supervise_ingest(tenant, job, work, permit).await;
        }));
        tracing::info!(%tenant, %job, store = %store, source = %source, "async ingest started");
        Ok(job_of(row))
    }

    /// One async-ingest job of `tenant`'s on `store`: 404 for an id that is not. A `running` job
    /// whose process stopped beating is rewritten `failed` (`interrupted`) before it is answered.
    pub async fn ingest_job(&self, tenant: Tenant, store: Uuid, job: Uuid) -> Result<IngestJob> {
        self.job_of_kind(tenant, store, job, "ingest").await
    }

    /// The shared read behind both `GET` routes: a job of `kind` — another tenant's, another
    /// store's or another kind's id is 404 (the two routes cannot answer each other's jobs).
    pub(super) async fn job_of_kind(
        &self,
        tenant: Tenant,
        store: Uuid,
        job: Uuid,
        kind: &str,
    ) -> Result<IngestJob> {
        sqlx::query(
            "UPDATE ingest_jobs SET state = 'failed', error = $4, finished_at = now() \
             WHERE id = $1 AND tenant = $2 AND kind = $3 AND state = 'running' \
               AND heartbeat_at < now() - make_interval(secs => $5)",
        )
        .bind(job)
        .bind(tenant.id())
        .bind(kind)
        .bind(INTERRUPTED)
        .bind(INGEST_STALE_AFTER.as_secs_f64())
        .execute(&self.pool)
        .await?;
        let row: Option<JobRow> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT {JOB_COLS} FROM ingest_jobs \
             WHERE id = $1 AND tenant = $2 AND kind = $4 AND (store_id = $3 \
                 OR NOT EXISTS (SELECT 1 FROM stores WHERE id = $3))"
        )))
        .bind(job)
        .bind(tenant.id())
        .bind(store)
        .bind(kind)
        .fetch_optional(&self.pool)
        .await?;
        row.map(job_of)
            .ok_or_else(|| StrataError::NotFound(format!("{kind} job {job}")))
    }

    /// Runs the ingest while beating; finishes the job `done` with its chunk count, or `failed`
    /// with the error (the generic internal message for a 500 or a panic).
    async fn supervise_ingest(
        self: Arc<Self>,
        tenant: Tenant,
        job: Uuid,
        work: PendingIngest,
        _permit: tokio::sync::OwnedSemaphorePermit,
    ) {
        // The work runs in a task of its own: a panic then comes back as a `JoinError` instead of
        // unwinding this supervisor past its beat (which would leave the heartbeat running and the
        // row `running` for the life of the process). `supervised` owns the beat either way.
        let engine = Arc::clone(&self);
        let outcome = self
            .supervised(job, BEAT_EVERY, async move {
                engine
                    .ingest_document_for_job(
                        tenant,
                        IngestRequest {
                            store_id: work.store_id,
                            source: work.source.clone(),
                            title: work.title.clone(),
                            text: &work.text,
                            tag: work.tag.clone(),
                        },
                        work.knowledge.clone(),
                        job,
                    )
                    .await
            })
            .await;
        let (chunks, failed) = match outcome {
            Ok(Ok(ingested)) => {
                let doc = ingested.document();
                tracing::info!(%tenant, %job, chunks = doc.chunk_count, "async ingest done");
                (doc.chunk_count, None)
            }
            Ok(Err(e)) if e.status() == 500 => {
                tracing::error!(%job, error = %e, detail = ?e, "async ingest failed");
                (0, Some(INTERNAL_MESSAGE.to_string()))
            }
            Ok(Err(e)) => {
                tracing::warn!(%job, error = %e, "async ingest failed");
                (0, Some(format!("{}: {e}", e.code())))
            }
            // a panic: logged and reduced to the generic message by `supervised`
            Err(_) => (0, Some(INTERNAL_MESSAGE.to_string())),
        };
        if let Err(e) = self
            .store_outcome(job, i32::try_from(chunks).unwrap_or(i32::MAX), failed, None)
            .await
        {
            tracing::error!(
                %job,
                error = %e,
                "cannot store an async ingest's outcome; it reads as interrupted once stale"
            );
        }
    }

    /// Marks a still-`running` job `done` (with `chunks` and an optional `detail`) or `failed`.
    /// The `state = 'running'` guard means a job another path already finished is never rewritten.
    async fn store_outcome(
        &self,
        job: Uuid,
        chunks: i32,
        failed: Option<String>,
        detail: Option<serde_json::Value>,
    ) -> sqlx::Result<sqlx::postgres::PgQueryResult> {
        match failed {
            None => {
                sqlx::query(
                    "UPDATE ingest_jobs SET state = 'done', chunks = $2, finished_at = now(), \
                     heartbeat_at = now(), detail = COALESCE($3::jsonb, detail) \
                     WHERE id = $1 AND state = 'running'",
                )
                .bind(job)
                .bind(chunks)
                .bind(detail)
                .execute(&self.pool)
                .await
            }
            Some(message) => {
                sqlx::query(
                    "UPDATE ingest_jobs SET state = 'failed', error = $2, finished_at = now() \
                     WHERE id = $1 AND state = 'running'",
                )
                .bind(job)
                .bind(message)
                .execute(&self.pool)
                .await
            }
        }
    }

    /// Checks `store_id` is `tenant`'s root, takes a re-embed slot, stores the job `running` and
    /// starts [`Engine::reembed_tree`] in the background. 404 when the store is not `tenant`'s;
    /// 422 when it is not a root (a subtree re-embedded below an ancestor mixes two vector spaces
    /// in that ancestor's rollup); 409 (retryable) when every
    /// `STRATA_REEMBED_COPY_CONCURRENCY` slot is busy, or (not retryable) when this store already
    /// has a re-embed running — enforced by `ingest_jobs_one_running_reembed`, not just here.
    ///
    /// The row carries no work: [`Engine::reembed_tree`] re-reads the tree, so a job that reads
    /// `interrupted` is retried by sending the same request again.
    /// `fresh`: see [`Engine::reembed_tree_with`].
    pub async fn start_reembed(
        self: &Arc<Self>,
        tenant: Tenant,
        store_id: Uuid,
        fresh: bool,
    ) -> Result<IngestJob> {
        let parent: Option<Option<Uuid>> =
            sqlx::query_scalar("SELECT parent_id FROM stores WHERE id = $1 AND tenant = $2")
                .bind(store_id)
                .bind(tenant.id())
                .fetch_optional(&self.pool)
                .await?;
        let Some(parent) = parent else {
            return Err(StrataError::NotFound(format!("store {store_id}")));
        };
        if parent.is_some() {
            return Err(StrataError::InvalidInput(format!(
                "store {store_id} is not a root: reembed re-embeds a whole tree, from its root"
            )));
        }
        let permit = self
            .reembed_slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                StrataError::TooManyRequests(format!(
                    "{} re-embeds are already running; retry when one finishes",
                    self.cfg.reembed_copy_concurrency
                ))
            })?;
        let job = Uuid::now_v7();
        let mut tx = self.pool.begin().await?;
        self.check_tenant_jobs(&mut tx, tenant).await?;
        let row: JobRow = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "INSERT INTO ingest_jobs (id, tenant, store_id, state, source, kind, detail) \
             VALUES ($1, $2, $3, 'running', 'reembed', 'reembed', $4) RETURNING {JOB_COLS}"
        )))
        .bind(job)
        .bind(tenant.id())
        .bind(store_id)
        .bind(serde_json::json!({ "batch": crate::reembed::DEFAULT_REEMBED_BATCH, "fresh": fresh }))
        .fetch_one(&mut *tx)
        .await
        .map_err(|e| match &e {
            sqlx::Error::Database(db) if db.code().as_deref() == Some("23505") => {
                StrataError::Conflict {
                    message: format!("a re-embed of store {store_id} is already running"),
                    retryable: false,
                }
            }
            _ => StrataError::from(e),
        })?;
        tx.commit().await?;
        let engine = Arc::clone(self);
        let caller = crate::metering::current_caller();
        tokio::spawn(crate::metering::with_caller(caller, async move {
            engine
                .supervise_reembed(tenant, job, store_id, fresh, permit)
                .await;
        }));
        tracing::info!(%tenant, %job, store = %store_id, "re-embed started");
        Ok(job_of(row))
    }

    /// `tenant`'s re-embed job `job` on `store`: another tenant's, another store's or an ingest
    /// job's id is 404. A stale `running` row reads `failed` (`interrupted`).
    pub async fn reembed_job(&self, tenant: Tenant, store: Uuid, job: Uuid) -> Result<IngestJob> {
        self.job_of_kind(tenant, store, job, "reembed").await
    }

    /// Runs [`Engine::reembed_tree`] while beating; finishes the job `done` with the chunk count
    /// and `{stores, chunks, embed_model}`, or `failed` with the error (generic for a 500/panic).
    async fn supervise_reembed(
        self: Arc<Self>,
        tenant: Tenant,
        job: Uuid,
        store: Uuid,
        fresh: bool,
        _permit: tokio::sync::OwnedSemaphorePermit,
    ) {
        // As in `supervise_ingest`: in its own task, so a panic becomes a value, and the beat is
        // owned by `supervised` so it stops on every path.
        let engine = Arc::clone(&self);
        let outcome = self
            .supervised(job, BEAT_EVERY, async move {
                engine
                    .reembed_tree_with(tenant, store, crate::reembed::DEFAULT_REEMBED_BATCH, fresh)
                    .await
            })
            .await;
        let (chunks, detail, failed) = match outcome {
            Ok(Ok(report)) => {
                tracing::info!(
                    %tenant, %job, stores = report.stores, chunks = report.chunks,
                    "re-embed done"
                );
                let detail = serde_json::json!({
                    "stores": report.stores,
                    "chunks": report.chunks,
                    "embed_model": report.embed_model,
                });
                (
                    i32::try_from(report.chunks).unwrap_or(i32::MAX),
                    Some(detail),
                    None,
                )
            }
            Ok(Err(e)) if e.status() == 500 => {
                tracing::error!(%job, error = %e, detail = ?e, "re-embed failed");
                (0, None, Some(INTERNAL_MESSAGE.to_string()))
            }
            Ok(Err(e)) => {
                tracing::warn!(%job, error = %e, "re-embed failed");
                (0, None, Some(format!("{}: {e}", e.code())))
            }
            // a panic: logged and reduced to the generic message by `supervised`
            Err(_) => (0, None, Some(INTERNAL_MESSAGE.to_string())),
        };
        if let Err(e) = self.store_outcome(job, chunks, failed, detail).await {
            tracing::error!(
                %job,
                error = %e,
                "cannot store a re-embed's outcome; it reads as interrupted once stale"
            );
        }
    }
}
