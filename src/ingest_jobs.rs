//! Async ingest (`POST /api/stores/{id}/documents/async`): the request answers 202 with a job id
//! and the chunk + embed + insert runs in the background, for a document a proxy would cut at its
//! ~100 s idle timeout (`POST /api/eval` went async for the same reason). The lifecycle mirrors
//! `crate::reembed_copy`: a heartbeat while the job runs, and a running row whose process stopped
//! beating reads `failed` (`interrupted`).

use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use sqlx::types::chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::ingest::{IngestOutcome, IngestRequest, KnowledgeTag, SourceTag};
use crate::tenant::Tenant;

/// A running job whose `heartbeat_at` is older than this reads `failed` (`interrupted`).
pub const INGEST_STALE_AFTER: Duration = Duration::from_secs(60);
/// How often a running job beats.
const BEAT_EVERY: Duration = Duration::from_secs(10);
/// What a `failed` job says when its task panicked or the error is a 500 (never internals).
const INTERNAL_MESSAGE: &str = "internal server error";
/// What a stale `running` job is rewritten to.
const INTERRUPTED: &str = "interrupted: the process handling this ingest stopped";

const JOB_COLS: &str = "id, store_id, state, source, chunks, error, started_at, finished_at";

type JobRow = (
    Uuid,
    Uuid,
    String,
    String,
    i32,
    Option<String>,
    DateTime<Utc>,
    Option<DateTime<Utc>>,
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
    }
}

/// A job as `POST` (202) and its `GET` answer it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct IngestJob {
    pub job: Uuid,
    pub store_id: Uuid,
    pub state: String,
    pub source: String,
    pub chunks: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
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

impl Engine {
    /// Checks the store, stores the job `running` and starts the ingest in a background task.
    /// 404 when `store_id` is not `tenant`'s; 409 `conflict` (retryable) when
    /// `STRATA_INGEST_CONCURRENCY` ingests already run. The permit is taken before the INSERT, so
    /// a refused request leaves no orphan row.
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
        let permit =
            self.ingest_slots
                .clone()
                .try_acquire_owned()
                .map_err(|_| StrataError::Conflict {
                    message: format!(
                        "{} async ingests are already running; retry when one finishes",
                        self.cfg.ingest_concurrency
                    ),
                    retryable: true,
                })?;
        let job = Uuid::now_v7();
        let row: JobRow = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "INSERT INTO ingest_jobs (id, tenant, store_id, state, source) \
             VALUES ($1, $2, $3, 'running', $4) RETURNING {JOB_COLS}"
        )))
        .bind(job)
        .bind(tenant.id())
        .bind(work.store_id)
        .bind(&work.source)
        .fetch_one(&self.pool)
        .await?;
        let (store, source) = (work.store_id, work.source.clone());
        let engine = Arc::clone(self);
        let caller = crate::metering::current_caller();
        tokio::spawn(crate::metering::with_caller(caller, async move {
            engine.supervise_ingest(tenant, job, work, permit).await;
        }));
        tracing::info!(%tenant, %job, store = %store, source = %source, "async ingest started");
        Ok(job_of(row))
    }

    /// One job of `tenant`'s on `store`: 404 for an id that is not. A `running` job whose process
    /// stopped beating is rewritten `failed` (`interrupted`) before it is answered.
    pub async fn ingest_job(&self, tenant: Tenant, store: Uuid, job: Uuid) -> Result<IngestJob> {
        sqlx::query(
            "UPDATE ingest_jobs SET state = 'failed', error = $3, finished_at = now() \
             WHERE id = $1 AND tenant = $2 AND state = 'running' \
               AND heartbeat_at < now() - make_interval(secs => $4)",
        )
        .bind(job)
        .bind(tenant.id())
        .bind(INTERRUPTED)
        .bind(INGEST_STALE_AFTER.as_secs_f64())
        .execute(&self.pool)
        .await?;
        let row: Option<JobRow> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT {JOB_COLS} FROM ingest_jobs WHERE id = $1 AND tenant = $2 AND store_id = $3"
        )))
        .bind(job)
        .bind(tenant.id())
        .bind(store)
        .fetch_optional(&self.pool)
        .await?;
        row.map(job_of)
            .ok_or_else(|| StrataError::NotFound(format!("ingest job {job}")))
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
        let beat = {
            let pool = self.pool.clone();
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(BEAT_EVERY);
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    tick.tick().await;
                    if let Err(e) = sqlx::query(
                        "UPDATE ingest_jobs SET heartbeat_at = now() \
                         WHERE id = $1 AND state = 'running'",
                    )
                    .bind(job)
                    .execute(&pool)
                    .await
                    {
                        tracing::warn!(%job, error = %e, "async ingest heartbeat not stored");
                    }
                }
            })
        };
        let outcome = self
            .ingest_document_with(
                tenant,
                IngestRequest {
                    store_id: work.store_id,
                    source: work.source.clone(),
                    title: work.title.clone(),
                    text: &work.text,
                    tag: work.tag.clone(),
                },
                work.knowledge.clone(),
            )
            .await;
        beat.abort();
        let (chunks, failed) = match outcome {
            Ok(ingested) => {
                let doc = match &ingested {
                    IngestOutcome::Created(d) | IngestOutcome::Existing(d) => d,
                };
                tracing::info!(%tenant, %job, chunks = doc.chunk_count, "async ingest done");
                (doc.chunk_count, None)
            }
            Err(e) if e.status() == 500 => {
                tracing::error!(%job, error = %e, detail = ?e, "async ingest failed");
                (0, Some(INTERNAL_MESSAGE.to_string()))
            }
            Err(e) => {
                tracing::warn!(%job, error = %e, "async ingest failed");
                (0, Some(format!("{}: {e}", e.code())))
            }
        };
        let stored = match &failed {
            None => {
                sqlx::query(
                    "UPDATE ingest_jobs SET state = 'done', chunks = $2, finished_at = now(), \
                     heartbeat_at = now() WHERE id = $1 AND state = 'running'",
                )
                .bind(job)
                .bind(i32::try_from(chunks).unwrap_or(i32::MAX))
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
        };
        if let Err(e) = stored {
            tracing::error!(
                %job,
                error = %e,
                "cannot store an async ingest's outcome; it reads as interrupted once stale"
            );
        }
    }
}
