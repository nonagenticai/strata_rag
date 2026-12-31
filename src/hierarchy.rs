//! Semantic hierarchy builder (A2): a resumable, deterministic background job that turns a source
//! tree's documents into a new tree of semantic leaves and routers.
//!
//! The plan is built from the existing chunk embeddings (a document's vector is the normalised
//! mean of its chunks' vectors, so no document/chunk is re-embedded), clustered with deterministic
//! spherical k-means under the leaf token/chunk budgets, and recursively grouped into routers.
//! Planning and summary generation are checkpointed in dedicated `hierarchy_job_*` staging tables,
//! so a process that dies or a provider call that fails leaves the live tree untouched and a resume
//! continues from the last completed phase (`vectorize`, `cluster`, `summaries`, `finalize`).
//!
//! The final transaction locks the source subtree, re-checks its digest, inserts the new stores,
//! documents, chunks (with their original embeddings) and generated summaries, recomputes the
//! rollups, then swaps the root: the new tree takes the source root's name and the old tree is
//! kept under an archived root name unless `delete_source` removes it in the same transaction.
//! Nothing is written to the live tables before that transaction, and any failure rolls it back.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use pgvector::Vector;
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use sqlx::postgres::PgRow;
use sqlx::types::Json;
use sqlx::types::chrono::{DateTime, Utc};
use sqlx::{PgConnection, Row};
use uuid::Uuid;

use crate::db::documents::{self, SourceFields};
use crate::db::stores::{self, NewStore, StoreKind, StoreRow};
use crate::db::summaries::{self, ChunkSample};
use crate::engine::{Engine, desc_text};
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;
use crate::reembed::subtree_depths;
use crate::summaries::{
    MAX_SUMMARY_BYTES, SUMMARY_KIND, child_labels, leaf_summary_texts, router_summary_texts,
};
use crate::tenant::Tenant;
use crate::vecmath::{DIM, l2_normalize};

/// How often a running hierarchy job stamps `heartbeat_at`.
pub const HIERARCHY_BEAT_EVERY: Duration = Duration::from_secs(5);
/// A `running` job whose heartbeat is older than this reads `failed` (`interrupted`).
pub const HIERARCHY_STALE_AFTER: Duration = Duration::from_secs(60);
/// A failed job's error for a 500 or a panic (the detail stays in the log), as the API answers.
const INTERNAL_MESSAGE: &str = "internal server error";
/// The error of a job whose worker stopped beating.
pub const INTERRUPTED: &str = "interrupted: the hierarchy build's process stopped; resume the job";

/// Documents vectorised per phase batch.
const VECTOR_BATCH: usize = 512;
/// Source chunks sampled per leaf for deterministic summary selection.
const SAMPLE_CHUNKS: i64 = 64;
/// Spherical k-means iterations.
const KMEANS_ITERS: usize = 25;
/// Default maximum chunks per generated leaf.
pub const DEFAULT_LEAF_MAX_CHUNKS: i64 = 5000;
/// Upper bound of `leaf_max_chunks`.
pub const MAX_LEAF_MAX_CHUNKS: i64 = 1_000_000;
/// Default maximum children per generated router.
pub const DEFAULT_ROUTER_FANOUT: i32 = 8;
/// Upper bound of `router_fanout`.
pub const MAX_ROUTER_FANOUT: i32 = 64;
/// Default deterministic clustering seed.
pub const DEFAULT_SEED: i64 = 7;
/// Rounds of "read source subtree, lock what is new" in the finalize transaction.
const SOURCE_LOCK_ROUNDS: usize = 8;
/// Documents copied per statement in the finalize transaction.
const COPY_DOC_BATCH: i64 = 500;
/// Rows per multi-row staging INSERT.
const INSERT_BATCH: usize = 1000;

/// The start request of a hierarchy build (API body without transport concerns).
#[derive(Debug, Clone, Default)]
pub struct HierarchyBuildRequest {
    /// Optional subset of the source root's leaves to copy; every id must be one of its leaves.
    pub leaf_ids: Option<Vec<Uuid>>,
    /// Leaf token budget; defaults to, and may not exceed, `STRATA_LEAF_MAX_TOKENS`.
    pub leaf_max_tokens: Option<i64>,
    /// Maximum chunks per generated leaf; default [`DEFAULT_LEAF_MAX_CHUNKS`].
    pub leaf_max_chunks: Option<i64>,
    /// Maximum children per generated router; default [`DEFAULT_ROUTER_FANOUT`].
    pub router_fanout: Option<i32>,
    /// Deterministic clustering seed; default [`DEFAULT_SEED`].
    pub seed: Option<i64>,
    /// Delete the source tree in the swap transaction (default false: it is retained archived).
    pub delete_source: bool,
}

/// A job as `POST` (202), `GET` and resume answer it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HierarchyJob {
    pub job: Uuid,
    pub source_store: Uuid,
    /// `running`, `done` or `failed`.
    pub state: String,
    /// `vectorize`, `cluster`, `summaries`, `finalize` or `done`.
    pub phase: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_root: Option<Uuid>,
    pub embed_model: String,
    pub leaf_max_tokens: i64,
    pub leaf_max_chunks: i64,
    pub router_fanout: i32,
    pub seed: i64,
    pub delete_source: bool,
    pub documents_total: i32,
    pub documents_done: i32,
    pub nodes_total: i32,
    pub nodes_done: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// RFC 3339 (UTC, microseconds).
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
}

fn rfc3339(t: DateTime<Utc>) -> String {
    t.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()
}

fn changed_meanwhile(source: Uuid) -> StrataError {
    StrataError::Conflict {
        message: format!(
            "source tree {source} changed during the hierarchy build; nothing was written, start a \
             new build"
        ),
        retryable: false,
    }
}

#[derive(Debug, Clone)]
struct BuildOptions {
    leaf_max_tokens: i64,
    leaf_max_chunks: i64,
    router_fanout: i32,
    seed: i64,
    delete_source: bool,
}

const JOB_COLS: &str = "id, source_store, source_name, state, phase, leaf_ids, leaf_max_tokens, \
                        leaf_max_chunks, router_fanout, seed, delete_source, embed_model, \
                        source_digest, target_root, documents_total, documents_done, nodes_total, \
                        nodes_done, error, started_at, finished_at";

#[derive(Debug, Clone)]
struct JobRow {
    id: Uuid,
    source_store: Uuid,
    source_name: String,
    state: String,
    phase: String,
    leaf_ids: Vec<Uuid>,
    leaf_max_tokens: i64,
    leaf_max_chunks: i64,
    router_fanout: i32,
    seed: i64,
    delete_source: bool,
    embed_model: String,
    source_digest: Vec<u8>,
    target_root: Option<Uuid>,
    documents_total: i32,
    documents_done: i32,
    nodes_total: i32,
    nodes_done: i32,
    error: Option<String>,
    started_at: DateTime<Utc>,
    finished_at: Option<DateTime<Utc>>,
}

fn job_from_row(row: &PgRow) -> Result<JobRow> {
    Ok(JobRow {
        id: row.try_get("id")?,
        source_store: row.try_get("source_store")?,
        source_name: row.try_get("source_name")?,
        state: row.try_get("state")?,
        phase: row.try_get("phase")?,
        leaf_ids: row.try_get("leaf_ids")?,
        leaf_max_tokens: row.try_get("leaf_max_tokens")?,
        leaf_max_chunks: row.try_get("leaf_max_chunks")?,
        router_fanout: row.try_get("router_fanout")?,
        seed: row.try_get("seed")?,
        delete_source: row.try_get("delete_source")?,
        embed_model: row.try_get("embed_model")?,
        source_digest: row.try_get("source_digest")?,
        target_root: row.try_get("target_root")?,
        documents_total: row.try_get("documents_total")?,
        documents_done: row.try_get("documents_done")?,
        nodes_total: row.try_get("nodes_total")?,
        nodes_done: row.try_get("nodes_done")?,
        error: row.try_get("error")?,
        started_at: row.try_get("started_at")?,
        finished_at: row.try_get("finished_at")?,
    })
}

fn job_view(row: JobRow) -> HierarchyJob {
    HierarchyJob {
        job: row.id,
        source_store: row.source_store,
        state: row.state,
        phase: row.phase,
        target_root: row.target_root,
        embed_model: row.embed_model,
        leaf_max_tokens: row.leaf_max_tokens,
        leaf_max_chunks: row.leaf_max_chunks,
        router_fanout: row.router_fanout,
        seed: row.seed,
        delete_source: row.delete_source,
        documents_total: row.documents_total,
        documents_done: row.documents_done,
        nodes_total: row.nodes_total,
        nodes_done: row.nodes_done,
        error: row.error,
        started_at: rfc3339(row.started_at),
        finished_at: row.finished_at.map(rfc3339),
    }
}

async fn load_job_row(conn: &mut PgConnection, job: Uuid) -> Result<JobRow> {
    let row = sqlx::query(sqlx::AssertSqlSafe(format!(
        "SELECT {JOB_COLS} FROM hierarchy_jobs WHERE id = $1"
    )))
    .bind(job)
    .fetch_optional(&mut *conn)
    .await?
    .ok_or_else(|| StrataError::NotFound(format!("hierarchy job {job}")))?;
    job_from_row(&row)
}

/// Deterministic digest of everything the build copies from the selected source leaves: the leaf
/// rows, their documents' fields/hashes and their chunks' text and embeddings. Computed at start,
/// on resume and under the source lock in the final transaction.
async fn source_digest(conn: &mut PgConnection, leaf_ids: &[Uuid]) -> Result<Vec<u8>> {
    let (stores_md5, docs_md5, chunks_md5): (String, String, String) = sqlx::query_as(
        "SELECT \
         (SELECT md5(COALESCE(string_agg(CONCAT_WS('|', id::text, \
             COALESCE(parent_id::text, ''), kind, name, description, embed_model, \
             token_count::text, chunk_count::text), ';' ORDER BY id), '')) \
          FROM stores WHERE id = ANY($1)), \
         (SELECT md5(COALESCE(string_agg(CONCAT_WS('|', id::text, store_id::text, source, \
             COALESCE(title, ''), encode(content_hash, 'hex'), token_count::text, \
             COALESCE(source_id, ''), COALESCE(source_run, ''), metadata::text, \
             array_to_string(topic_keys, ','), array_to_string(supersedes, ',')), \
             ';' ORDER BY id), '')) \
          FROM documents WHERE store_id = ANY($1)), \
         (SELECT md5(COALESCE(string_agg(CONCAT_WS('|', id::text, document_id::text, \
             store_id::text, ord::text, md5(text), token_count::text, \
             COALESCE(page_start::text, ''), COALESCE(page_end::text, ''), \
             md5(embedding::text)), ';' ORDER BY id), '')) \
          FROM chunks WHERE store_id = ANY($1))",
    )
    .bind(leaf_ids)
    .fetch_one(&mut *conn)
    .await?;
    let mut h = Sha256::new();
    h.update(b"strata-hierarchy-source-v1");
    for id in leaf_ids {
        h.update(id.as_bytes());
    }
    for part in [&stores_md5, &docs_md5, &chunks_md5] {
        h.update((part.len() as u64).to_be_bytes());
        h.update(part.as_bytes());
    }
    Ok(h.finalize().to_vec())
}

/// A source document's vector-free planning inputs.
struct DocMeta {
    id: Uuid,
    title: String,
    token_count: i64,
    chunk_count: i64,
    content_hash_hex: String,
}

struct WorkingNode {
    key: String,
    parent_key: Option<String>,
    kind: StoreKind,
    name: String,
    description: String,
    token_count: i64,
    chunk_count: i64,
    centroid: Vec<f32>,
    source_digest: Vec<u8>,
    children: Vec<usize>,
}

struct PlanNode {
    key: String,
    parent_key: Option<String>,
    kind: StoreKind,
    name: String,
    description: String,
    ord: i32,
    token_count: i64,
    chunk_count: i64,
    centroid: Vec<f32>,
    source_digest: Vec<u8>,
}

struct Plan {
    nodes: Vec<PlanNode>,
    assignments: Vec<(Uuid, String)>,
}

#[derive(Debug)]
struct PlanNodeRow {
    key: String,
    parent_key: Option<String>,
    kind: StoreKind,
    name: String,
    description: String,
    ord: i32,
    chunk_count: i64,
    centroid: Vec<f32>,
    desc_vec: Option<Vec<f32>>,
    source_digest: Vec<u8>,
}

fn plan_node_row(row: &PgRow) -> Result<PlanNodeRow> {
    let kind: String = row.try_get("kind")?;
    Ok(PlanNodeRow {
        key: row.try_get("node_key")?,
        parent_key: row.try_get("parent_key")?,
        kind: StoreKind::parse(&kind)?,
        name: row.try_get("name")?,
        description: row.try_get("description")?,
        ord: row.try_get("ord")?,
        chunk_count: row.try_get("chunk_count")?,
        centroid: row.try_get::<Vector, _>("centroid")?.to_vec(),
        desc_vec: row
            .try_get::<Option<Vector>, _>("desc_vec")?
            .map(|v| v.to_vec()),
        source_digest: row.try_get("source_digest")?,
    })
}

impl Engine {
    /// Starts a semantic hierarchy build of `source`'s tree. `source` must be a root store of
    /// `tenant` outside a published platform pack; `request.leaf_ids` optionally narrows the copy
    /// to a subset of its leaves. 404 when the store is not `tenant`'s; 422 for a non-root, bad
    /// options, bad/foreign leaf ids, no documents, or a document over the leaf budget; 409
    /// `embed_model_mismatch` when a source leaf's model differs from the tenant's resolved embed
    /// model; 409 `pack_published` for a published pack; 409 `conflict` while another build of this
    /// source runs; 429 when over the process/tenant job caps.
    pub async fn start_hierarchy(
        self: &Arc<Self>,
        tenant: Tenant,
        source: Uuid,
        request: HierarchyBuildRequest,
    ) -> Result<HierarchyJob> {
        let options = self.resolve_hierarchy_options(&request)?;
        let inf = self.inference(tenant).await?;
        let model = inf.embed_model_id()?.to_string();
        let rows = stores::list_stores(&self.pool, tenant).await?;
        let by_id: HashMap<Uuid, &StoreRow> = rows.iter().map(|r| (r.id, r)).collect();
        let src = by_id
            .get(&source)
            .ok_or_else(|| StrataError::NotFound(format!("store {source}")))?;
        if src.parent_id.is_some() {
            return Err(StrataError::InvalidInput(format!(
                "store {source} is not a root: a hierarchy build starts from a tree's root"
            )));
        }
        let members = subtree_depths(&rows, source);
        let member_ids: HashSet<Uuid> = members.iter().map(|(id, _)| *id).collect();
        let mut leaf_ids: Vec<Uuid> = match &request.leaf_ids {
            Some(ids) => {
                if ids.is_empty() {
                    return Err(StrataError::InvalidInput(
                        "leaf_ids must not be empty".to_string(),
                    ));
                }
                let mut seen = HashSet::new();
                for id in ids {
                    if !seen.insert(*id) {
                        return Err(StrataError::InvalidInput(format!(
                            "leaf_ids repeats store {id}"
                        )));
                    }
                    let row = by_id
                        .get(id)
                        .ok_or_else(|| StrataError::NotFound(format!("store {id}")))?;
                    if !member_ids.contains(id) {
                        return Err(StrataError::InvalidInput(format!(
                            "store {id} is not in the subtree of store {source}"
                        )));
                    }
                    if row.kind != StoreKind::Leaf {
                        return Err(StrataError::InvalidInput(format!(
                            "store {id} is a router; leaf_ids must name leaves"
                        )));
                    }
                }
                ids.clone()
            }
            None => members
                .iter()
                .filter_map(|(id, _)| {
                    let row = by_id[id];
                    (row.kind == StoreKind::Leaf).then_some(*id)
                })
                .collect(),
        };
        leaf_ids.sort_unstable();
        if leaf_ids.is_empty() {
            return Err(StrataError::InvalidInput(format!(
                "store {source} has no leaves to build from"
            )));
        }
        if let Some((store_id, store_model)) = leaf_ids.iter().find_map(|id| {
            let row = by_id[id];
            (row.embed_model != model).then(|| (row.id, row.embed_model.clone()))
        }) {
            return Err(StrataError::EmbedModelMismatch {
                store_id,
                store_model,
                configured: model,
            });
        }
        crate::db::platform::assert_writable(&self.pool, source).await?;

        let documents_total: i64 =
            sqlx::query_scalar("SELECT count(*) FROM documents WHERE store_id = ANY($1)")
                .bind(leaf_ids.as_slice())
                .fetch_one(&self.pool)
                .await?;
        if documents_total == 0 {
            return Err(StrataError::InvalidInput(format!(
                "store {source} holds no documents to cluster"
            )));
        }
        let oversized: Option<(Uuid, i32, i64)> = sqlx::query_as(
            "SELECT d.id, d.token_count, \
                    (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) \
             FROM documents d WHERE d.store_id = ANY($1) \
               AND (d.token_count::bigint > $2 \
                    OR (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) > $3) \
             ORDER BY d.id LIMIT 1",
        )
        .bind(leaf_ids.as_slice())
        .bind(options.leaf_max_tokens)
        .bind(options.leaf_max_chunks)
        .fetch_optional(&self.pool)
        .await?;
        if let Some((doc, tokens, chunks)) = oversized {
            return Err(StrataError::InvalidInput(format!(
                "source document {doc} holds {tokens} tokens and {chunks} chunks; the leaf budget \
                 is {} tokens and {} chunks",
                options.leaf_max_tokens, options.leaf_max_chunks
            )));
        }
        let digest = {
            let mut conn = self.pool.acquire().await?;
            source_digest(&mut conn, &leaf_ids).await?
        };
        let permit = self
            .hierarchy_slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                StrataError::TooManyRequests(format!(
                    "{} hierarchy builds are already running; retry when one finishes",
                    self.cfg.hierarchy_concurrency
                ))
            })?;
        let job = Uuid::now_v7();
        let mut tx = self.pool.begin().await?;
        self.check_tenant_jobs(&mut tx, tenant).await?;
        sqlx::query(
            "INSERT INTO hierarchy_jobs \
             (id, tenant, source_store, source_name, state, phase, leaf_ids, leaf_max_tokens, \
              leaf_max_chunks, router_fanout, seed, delete_source, embed_model, source_digest, \
              documents_total) \
             VALUES ($1, $2, $3, $4, 'running', 'vectorize', $5, $6, $7, $8, $9, $10, $11, $12, \
                     $13)",
        )
        .bind(job)
        .bind(tenant.id())
        .bind(source)
        .bind(&src.name)
        .bind(leaf_ids.as_slice())
        .bind(options.leaf_max_tokens)
        .bind(options.leaf_max_chunks)
        .bind(options.router_fanout)
        .bind(options.seed)
        .bind(options.delete_source)
        .bind(&model)
        .bind(&digest)
        .bind(i32::try_from(documents_total).unwrap_or(i32::MAX))
        .execute(&mut *tx)
        .await
        .map_err(|e| match &e {
            sqlx::Error::Database(db) if db.code().as_deref() == Some("23505") => {
                StrataError::Conflict {
                    message: format!("a hierarchy build of store {source} is already running"),
                    retryable: false,
                }
            }
            _ => StrataError::from(e),
        })?;
        let row = load_job_row(&mut tx, job).await?;
        tx.commit().await?;
        self.spawn_hierarchy_worker(tenant, job, permit);
        tracing::info!(
            %tenant,
            %job,
            %source,
            model = %model,
            documents = documents_total,
            leaves = leaf_ids.len(),
            "hierarchy build started"
        );
        Ok(job_view(row))
    }

    /// Resumes a failed hierarchy job from its persisted phase checkpoint. 404 for another tenant's
    /// or source's job; 409 when the job is running or already done; 429 over the process/tenant
    /// job caps. The worker re-checks the source digest before continuing.
    pub async fn resume_hierarchy_job(
        self: &Arc<Self>,
        tenant: Tenant,
        source: Uuid,
        job: Uuid,
    ) -> Result<HierarchyJob> {
        // Check the job's scope and state before taking a concurrency permit: a running or done
        // job is a 409, not a misleading 429 while a finishing supervisor still holds its slot.
        let state: Option<String> = sqlx::query_scalar(
            "SELECT state FROM hierarchy_jobs \
             WHERE id = $1 AND tenant = $2 AND source_store = $3",
        )
        .bind(job)
        .bind(tenant.id())
        .bind(source)
        .fetch_optional(&self.pool)
        .await?;
        let Some(state) = state else {
            return Err(StrataError::NotFound(format!("hierarchy job {job}")));
        };
        match state.as_str() {
            "running" => {
                return Err(StrataError::Conflict {
                    message: format!("hierarchy job {job} is already running"),
                    retryable: false,
                });
            }
            "done" => {
                return Err(StrataError::Conflict {
                    message: format!("hierarchy job {job} is already done"),
                    retryable: false,
                });
            }
            "failed" => {}
            other => {
                return Err(StrataError::Model(format!(
                    "hierarchy job {job} has unknown state {other}"
                )));
            }
        }
        let permit = self
            .hierarchy_slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                StrataError::TooManyRequests(format!(
                    "{} hierarchy builds are already running; retry when one finishes",
                    self.cfg.hierarchy_concurrency
                ))
            })?;
        let mut tx = self.pool.begin().await?;
        self.check_tenant_jobs(&mut tx, tenant).await?;
        let locked_state: Option<String> = sqlx::query_scalar(
            "SELECT state FROM hierarchy_jobs \
             WHERE id = $1 AND tenant = $2 AND source_store = $3 FOR UPDATE",
        )
        .bind(job)
        .bind(tenant.id())
        .bind(source)
        .fetch_optional(&mut *tx)
        .await?;
        let Some(locked_state) = locked_state else {
            return Err(StrataError::NotFound(format!("hierarchy job {job}")));
        };
        if locked_state != "failed" {
            return Err(StrataError::Conflict {
                message: format!("hierarchy job {job} is {locked_state}, not resumable"),
                retryable: false,
            });
        }
        let updated = sqlx::query(
            "UPDATE hierarchy_jobs \
             SET state = 'running', error = NULL, finished_at = NULL, heartbeat_at = now() \
             WHERE id = $1 AND tenant = $2 AND source_store = $3 AND state = 'failed'",
        )
        .bind(job)
        .bind(tenant.id())
        .bind(source)
        .execute(&mut *tx)
        .await?
        .rows_affected();
        if updated != 1 {
            return Err(StrataError::Conflict {
                message: format!("hierarchy job {job} could not be resumed"),
                retryable: false,
            });
        }
        let row = load_job_row(&mut tx, job).await?;
        tx.commit().await?;
        self.spawn_hierarchy_worker(tenant, job, permit);
        tracing::info!(%tenant, %job, phase = %row.phase, "hierarchy build resumed");
        Ok(job_view(row))
    }

    /// `tenant`'s hierarchy job `job` of `source`. Another tenant's or source's is 404. A `running`
    /// job whose heartbeat went stale is failed `interrupted` here.
    pub async fn hierarchy_job(
        &self,
        tenant: Tenant,
        source: Uuid,
        job: Uuid,
    ) -> Result<HierarchyJob> {
        let mut conn = self.pool.acquire().await?;
        sqlx::query(
            "UPDATE hierarchy_jobs SET state = 'failed', error = $4, finished_at = now() \
             WHERE id = $1 AND tenant = $2 AND source_store = $3 AND state = 'running' \
               AND heartbeat_at < now() - make_interval(secs => $5)",
        )
        .bind(job)
        .bind(tenant.id())
        .bind(source)
        .bind(INTERRUPTED)
        .bind(HIERARCHY_STALE_AFTER.as_secs_f64())
        .execute(&mut *conn)
        .await?;
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT {JOB_COLS} FROM hierarchy_jobs \
             WHERE id = $1 AND tenant = $2 AND source_store = $3"
        )))
        .bind(job)
        .bind(tenant.id())
        .bind(source)
        .fetch_optional(&mut *conn)
        .await?
        .ok_or_else(|| StrataError::NotFound(format!("hierarchy job {job}")))?;
        Ok(job_view(job_from_row(&row)?))
    }

    fn resolve_hierarchy_options(&self, request: &HierarchyBuildRequest) -> Result<BuildOptions> {
        let leaf_max_tokens = request.leaf_max_tokens.unwrap_or(self.cfg.leaf_max_tokens);
        if !(1..=self.cfg.leaf_max_tokens).contains(&leaf_max_tokens) {
            return Err(StrataError::InvalidInput(format!(
                "leaf_max_tokens must be between 1 and {} (STRATA_LEAF_MAX_TOKENS), got \
                 {leaf_max_tokens}",
                self.cfg.leaf_max_tokens
            )));
        }
        let leaf_max_chunks = request.leaf_max_chunks.unwrap_or(DEFAULT_LEAF_MAX_CHUNKS);
        if !(1..=MAX_LEAF_MAX_CHUNKS).contains(&leaf_max_chunks) {
            return Err(StrataError::InvalidInput(format!(
                "leaf_max_chunks must be between 1 and {MAX_LEAF_MAX_CHUNKS}, got {leaf_max_chunks}"
            )));
        }
        let router_fanout = request.router_fanout.unwrap_or(DEFAULT_ROUTER_FANOUT);
        if !(2..=MAX_ROUTER_FANOUT).contains(&router_fanout) {
            return Err(StrataError::InvalidInput(format!(
                "router_fanout must be between 2 and {MAX_ROUTER_FANOUT}, got {router_fanout}"
            )));
        }
        Ok(BuildOptions {
            leaf_max_tokens,
            leaf_max_chunks,
            router_fanout,
            seed: request.seed.unwrap_or(DEFAULT_SEED),
            delete_source: request.delete_source,
        })
    }

    fn spawn_hierarchy_worker(
        self: &Arc<Self>,
        tenant: Tenant,
        job: Uuid,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) {
        let engine = Arc::clone(self);
        let caller = crate::metering::current_caller();
        tokio::spawn(crate::metering::with_caller(caller, async move {
            engine.supervise_hierarchy_job(tenant, job, permit).await;
        }));
    }

    async fn supervise_hierarchy_job(
        self: Arc<Self>,
        tenant: Tenant,
        job: Uuid,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) {
        let beat = {
            let pool = self.pool.clone();
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(HIERARCHY_BEAT_EVERY);
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    tick.tick().await;
                    if let Err(e) = sqlx::query(
                        "UPDATE hierarchy_jobs SET heartbeat_at = now() \
                         WHERE id = $1 AND state = 'running'",
                    )
                    .bind(job)
                    .execute(&pool)
                    .await
                    {
                        tracing::warn!(%job, error = %e, "hierarchy build heartbeat not stored");
                    }
                }
            })
        };
        let work = {
            let engine = Arc::clone(&self);
            let caller = crate::metering::current_caller();
            tokio::spawn(crate::metering::with_caller(caller, async move {
                engine.run_hierarchy_job(tenant, job).await
            }))
        };
        let outcome = work.await;
        beat.abort();
        // Release the process slot before the terminal state is written, so a resume that observes
        // the job failed (or a next build) never races the supervisor's tail for the permit.
        drop(permit);
        let failed = match outcome {
            Ok(Ok(root)) => {
                tracing::info!(%tenant, %job, %root, "hierarchy build done");
                None
            }
            Ok(Err(e)) if e.status() == 500 => {
                tracing::error!(%job, error = %e, detail = ?e, "hierarchy build failed");
                Some(INTERNAL_MESSAGE.to_string())
            }
            Ok(Err(e)) => {
                tracing::warn!(%job, error = %e, "hierarchy build failed");
                Some(format!("{}: {e}", e.code()))
            }
            Err(join) => {
                tracing::error!(%job, error = %join, "hierarchy build task panicked");
                Some(INTERNAL_MESSAGE.to_string())
            }
        };
        if let Some(message) = failed
            && let Err(e) = sqlx::query(
                "UPDATE hierarchy_jobs SET state = 'failed', error = $2, finished_at = now() \
                 WHERE id = $1 AND state = 'running'",
            )
            .bind(job)
            .bind(message)
            .execute(&self.pool)
            .await
        {
            tracing::error!(
                %job,
                error = %e,
                "cannot store a hierarchy build's outcome; it reads as interrupted once stale"
            );
        }
    }

    async fn run_hierarchy_job(&self, tenant: Tenant, job: Uuid) -> Result<Uuid> {
        let mut conn = self.pool.acquire().await?;
        let job_row = load_job_row(&mut conn, job).await?;
        if job_row.state != "running" {
            return Err(StrataError::Conflict {
                message: format!("hierarchy job {job} is no longer running"),
                retryable: false,
            });
        }
        let inf = self.inference(tenant).await?;
        let configured = inf.embed_model_id()?.to_string();
        if configured != job_row.embed_model {
            return Err(StrataError::EmbedModelMismatch {
                store_id: job_row.source_store,
                store_model: job_row.embed_model.clone(),
                configured,
            });
        }
        let digest = source_digest(&mut conn, &job_row.leaf_ids).await?;
        if digest != job_row.source_digest {
            return Err(changed_meanwhile(job_row.source_store));
        }
        drop(conn);

        if job_row.phase == "vectorize" {
            self.hierarchy_vectorize(&job_row).await?;
            let updated = sqlx::query(
                "UPDATE hierarchy_jobs SET phase = 'cluster', documents_done = $2, \
                 heartbeat_at = now() WHERE id = $1 AND state = 'running'",
            )
            .bind(job_row.id)
            .bind(job_row.documents_total)
            .execute(&self.pool)
            .await?
            .rows_affected();
            if updated != 1 {
                return Err(StrataError::Conflict {
                    message: format!("hierarchy job {job} is no longer running"),
                    retryable: false,
                });
            }
        }
        if job_row.phase == "vectorize" || job_row.phase == "cluster" {
            self.hierarchy_cluster(&job_row).await?;
        }
        if matches!(
            job_row.phase.as_str(),
            "vectorize" | "cluster" | "summaries"
        ) {
            self.hierarchy_summaries(&job_row, &inf).await?;
        }
        self.hierarchy_finalize(tenant, job, &job_row).await
    }

    /// Phase 1: compute each selected document's vector from its existing chunk embeddings and
    /// persist it in `hierarchy_job_vectors`, batch by batch.
    async fn hierarchy_vectorize(&self, job_row: &JobRow) -> Result<()> {
        loop {
            let batch: Vec<(Uuid, String, i32, String)> = sqlx::query_as(
                "SELECT d.id, COALESCE(d.title, ''), d.token_count, encode(d.content_hash, 'hex') \
                 FROM documents d \
                 WHERE d.store_id = ANY($1) \
                   AND NOT EXISTS (SELECT 1 FROM hierarchy_job_vectors v \
                                   WHERE v.job_id = $2 AND v.document_id = d.id) \
                 ORDER BY d.id LIMIT $3",
            )
            .bind(job_row.leaf_ids.as_slice())
            .bind(job_row.id)
            .bind(i64::try_from(VECTOR_BATCH).unwrap_or(i64::MAX))
            .fetch_all(&self.pool)
            .await?;
            if batch.is_empty() {
                break;
            }
            let ids: Vec<Uuid> = batch.iter().map(|r| r.0).collect();
            let chunk_rows: Vec<(Uuid, Vector)> = sqlx::query_as(
                "SELECT document_id, embedding FROM chunks \
                 WHERE document_id = ANY($1) ORDER BY document_id, ord",
            )
            .bind(ids.as_slice())
            .fetch_all(&self.pool)
            .await?;
            let mut sums: HashMap<Uuid, Vec<f64>> = HashMap::new();
            let mut counts: HashMap<Uuid, i64> = HashMap::new();
            for (doc_id, embedding) in chunk_rows {
                let vector = embedding.to_vec();
                let acc = sums.entry(doc_id).or_insert_with(|| vec![0.0_f64; DIM]);
                for (a, x) in acc.iter_mut().zip(vector.iter()) {
                    *a += f64::from(*x);
                }
                *counts.entry(doc_id).or_insert(0) += 1;
            }
            for (doc_id, _, _, _) in &batch {
                if counts.get(doc_id).copied().unwrap_or(0) == 0 {
                    return Err(StrataError::InvalidInput(format!(
                        "source document {doc_id} has no chunks"
                    )));
                }
            }
            let doc_ids: Vec<Uuid> = batch.iter().map(|r| r.0).collect();
            let titles: Vec<String> = batch.iter().map(|r| r.1.clone()).collect();
            let tokens: Vec<i32> = batch.iter().map(|r| r.2).collect();
            let chunk_counts: Vec<i32> = batch
                .iter()
                .map(|r| i32::try_from(counts.get(&r.0).copied().unwrap_or(0)).unwrap_or(i32::MAX))
                .collect();
            let hashes: Vec<String> = batch.iter().map(|r| r.3.clone()).collect();
            let mut embeddings: Vec<Vector> = Vec::with_capacity(batch.len());
            for id in &doc_ids {
                let sum = sums.remove(id).unwrap_or_else(|| vec![0.0_f64; DIM]);
                let mut vector: Vec<f32> = sum.into_iter().map(|x| x as f32).collect();
                l2_normalize(&mut vector);
                embeddings.push(Vector::from(vector));
            }
            sqlx::query(
                "INSERT INTO hierarchy_job_vectors \
                 (job_id, document_id, title, token_count, chunk_count, content_hash_hex, \
                  embedding) \
                 SELECT $1, u.document_id, u.title, u.token_count, u.chunk_count, \
                        u.content_hash_hex, u.embedding \
                 FROM unnest($2::uuid[], $3::text[], $4::int4[], $5::int4[], $6::text[], \
                             $7::vector[]) \
                   AS u(document_id, title, token_count, chunk_count, content_hash_hex, embedding)",
            )
            .bind(job_row.id)
            .bind(doc_ids.as_slice())
            .bind(&titles)
            .bind(&tokens)
            .bind(&chunk_counts)
            .bind(&hashes)
            .bind(&embeddings)
            .execute(&self.pool)
            .await?;
            let done: i64 =
                sqlx::query_scalar("SELECT count(*) FROM hierarchy_job_vectors WHERE job_id = $1")
                    .bind(job_row.id)
                    .fetch_one(&self.pool)
                    .await?;
            sqlx::query(
                "UPDATE hierarchy_jobs SET documents_done = $2, heartbeat_at = now() \
                 WHERE id = $1 AND state = 'running'",
            )
            .bind(job_row.id)
            .bind(i32::try_from(done).unwrap_or(i32::MAX))
            .execute(&self.pool)
            .await?;
        }
        let total: i64 =
            sqlx::query_scalar("SELECT count(*) FROM hierarchy_job_vectors WHERE job_id = $1")
                .bind(job_row.id)
                .fetch_one(&self.pool)
                .await?;
        if total != i64::from(job_row.documents_total) {
            return Err(changed_meanwhile(job_row.source_store));
        }
        Ok(())
    }

    /// Phase 2: load the persisted document vectors, cluster them into budgeted leaves and
    /// recursive routers deterministically, and persist the plan (`hierarchy_job_nodes` and
    /// `hierarchy_job_docs`) with the phase moved to `summaries`.
    async fn hierarchy_cluster(&self, job_row: &JobRow) -> Result<()> {
        let rows = sqlx::query(
            "SELECT document_id, title, token_count, chunk_count, content_hash_hex, embedding \
             FROM hierarchy_job_vectors WHERE job_id = $1 \
             ORDER BY content_hash_hex, document_id",
        )
        .bind(job_row.id)
        .fetch_all(&self.pool)
        .await?;
        let mut docs: Vec<DocMeta> = Vec::with_capacity(rows.len());
        let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(rows.len());
        for row in &rows {
            let id: Uuid = row.try_get("document_id")?;
            let title: String = row.try_get("title")?;
            let token_count: i64 = i64::from(row.try_get::<i32, _>("token_count")?);
            let chunk_count: i64 = i64::from(row.try_get::<i32, _>("chunk_count")?);
            let content_hash_hex: String = row.try_get("content_hash_hex")?;
            let embedding: Vector = row.try_get("embedding")?;
            if token_count > job_row.leaf_max_tokens || chunk_count > job_row.leaf_max_chunks {
                return Err(StrataError::InvalidInput(format!(
                    "source document {id} holds {token_count} tokens and {chunk_count} chunks; \
                     the leaf budget is {} tokens and {} chunks",
                    job_row.leaf_max_tokens, job_row.leaf_max_chunks
                )));
            }
            docs.push(DocMeta {
                id,
                title,
                token_count,
                chunk_count,
                content_hash_hex,
            });
            vectors.push(embedding.to_vec());
        }
        if docs.is_empty() {
            return Err(StrataError::InvalidInput(
                "source tree holds no documents to cluster".to_string(),
            ));
        }
        let plan = build_plan(
            &docs,
            &vectors,
            job_row.leaf_max_tokens,
            job_row.leaf_max_chunks,
            usize::try_from(job_row.router_fanout).unwrap_or(2),
            job_row.seed as u64,
        )?;

        let mut tx = self.pool.begin().await?;
        let state: Option<String> =
            sqlx::query_scalar("SELECT state FROM hierarchy_jobs WHERE id = $1 FOR UPDATE")
                .bind(job_row.id)
                .fetch_optional(&mut *tx)
                .await?;
        if state.as_deref() != Some("running") {
            return Err(StrataError::Conflict {
                message: format!("hierarchy job {} is no longer running", job_row.id),
                retryable: false,
            });
        }
        sqlx::query("DELETE FROM hierarchy_job_docs WHERE job_id = $1")
            .bind(job_row.id)
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM hierarchy_job_nodes WHERE job_id = $1")
            .bind(job_row.id)
            .execute(&mut *tx)
            .await?;
        for batch in plan.nodes.chunks(INSERT_BATCH) {
            let mut qb = sqlx::QueryBuilder::<sqlx::Postgres>::new(
                "INSERT INTO hierarchy_job_nodes \
                 (job_id, node_key, parent_key, kind, name, description, ord, token_count, \
                  chunk_count, centroid, source_digest) ",
            );
            qb.push_values(batch.iter(), |mut b, node| {
                b.push_bind(job_row.id)
                    .push_bind(node.key.clone())
                    .push_bind(node.parent_key.clone())
                    .push_bind(node.kind.as_str())
                    .push_bind(node.name.clone())
                    .push_bind(node.description.clone())
                    .push_bind(node.ord)
                    .push_bind(node.token_count)
                    .push_bind(node.chunk_count)
                    .push_bind(Vector::from(node.centroid.clone()))
                    .push_bind(node.source_digest.clone());
            });
            qb.build().execute(&mut *tx).await?;
        }
        for batch in plan.assignments.chunks(INSERT_BATCH) {
            let mut qb = sqlx::QueryBuilder::<sqlx::Postgres>::new(
                "INSERT INTO hierarchy_job_docs (job_id, document_id, leaf_key) ",
            );
            qb.push_values(batch.iter(), |mut b, (document_id, leaf_key)| {
                b.push_bind(job_row.id)
                    .push_bind(*document_id)
                    .push_bind(leaf_key.clone());
            });
            qb.build().execute(&mut *tx).await?;
        }
        let updated = sqlx::query(
            "UPDATE hierarchy_jobs SET phase = 'summaries', nodes_total = $2, nodes_done = 0, \
             heartbeat_at = now() WHERE id = $1 AND state = 'running'",
        )
        .bind(job_row.id)
        .bind(i32::try_from(plan.nodes.len()).unwrap_or(i32::MAX))
        .execute(&mut *tx)
        .await?
        .rows_affected();
        if updated != 1 {
            return Err(StrataError::Conflict {
                message: format!("hierarchy job {} is no longer running", job_row.id),
                retryable: false,
            });
        }
        tx.commit().await?;
        Ok(())
    }

    /// Phase 3: embed each planned store's description and generate/embed its summary passages
    /// bottom-up (leaf summaries from sampled source chunks, router summaries from child labels),
    /// checkpointing each node in `hierarchy_job_summaries`.
    async fn hierarchy_summaries(&self, job_row: &JobRow, inf: &InferenceHandle) -> Result<()> {
        let rows = sqlx::query(
            "SELECT node_key, parent_key, kind, name, description, ord, chunk_count, centroid, \
                    desc_vec, source_digest \
             FROM hierarchy_job_nodes WHERE job_id = $1 ORDER BY ord",
        )
        .bind(job_row.id)
        .fetch_all(&self.pool)
        .await?;
        let mut nodes: Vec<PlanNodeRow> = rows.iter().map(plan_node_row).collect::<Result<_>>()?;
        if nodes.is_empty() {
            return Err(StrataError::Model(
                "hierarchy job has no planned nodes".to_string(),
            ));
        }
        let mut missing: Vec<usize> = nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| node.desc_vec.is_none())
            .map(|(i, _)| i)
            .collect();
        while !missing.is_empty() {
            let take = missing.len().min(32);
            let batch: Vec<usize> = missing.drain(..take).collect();
            let texts: Vec<String> = batch
                .iter()
                .map(|&i| {
                    let node = &nodes[i];
                    if node.parent_key.is_none() {
                        // The new root takes the source root's name at the swap; embed that final
                        // name, not the plan's temporary key.
                        desc_text(&job_row.source_name, &node.description)
                    } else {
                        desc_text(&node.name, &node.description)
                    }
                })
                .collect();
            let vecs = inf.embed(texts).await?;
            if vecs.len() != batch.len() {
                return Err(StrataError::Model(format!(
                    "{} embeddings for {} hierarchy node descriptions",
                    vecs.len(),
                    batch.len()
                )));
            }
            let keys: Vec<String> = batch.iter().map(|&i| nodes[i].key.clone()).collect();
            let vectors: Vec<Vector> = vecs.iter().map(|v| Vector::from(v.clone())).collect();
            sqlx::query(
                "UPDATE hierarchy_job_nodes n SET desc_vec = u.v \
                 FROM unnest($2::text[], $3::vector[]) AS u(node_key, v) \
                 WHERE n.job_id = $1 AND n.node_key = u.node_key",
            )
            .bind(job_row.id)
            .bind(&keys)
            .bind(&vectors)
            .execute(&self.pool)
            .await?;
            for (&i, vector) in batch.iter().zip(vecs) {
                nodes[i].desc_vec = Some(vector);
            }
        }

        let done_rows: Vec<String> = sqlx::query_scalar(
            "SELECT DISTINCT node_key FROM hierarchy_job_summaries WHERE job_id = $1",
        )
        .bind(job_row.id)
        .fetch_all(&self.pool)
        .await?;
        let done_set: HashSet<String> = done_rows.into_iter().collect();
        let mut children_map: HashMap<String, Vec<(String, String)>> = HashMap::new();
        for node in &nodes {
            if let Some(parent) = &node.parent_key {
                children_map
                    .entry(parent.clone())
                    .or_default()
                    .push((node.name.clone(), node.description.clone()));
            }
        }
        // leaves first, then routers bottom-up (deeper/reverse preorder last in the plan)
        let mut order: Vec<usize> = (0..nodes.len()).collect();
        order.sort_by_key(|&i| {
            let node = &nodes[i];
            (
                node.kind == StoreKind::Router,
                if node.kind == StoreKind::Router {
                    -node.ord
                } else {
                    node.ord
                },
            )
        });
        for idx in order {
            let node = &nodes[idx];
            if done_set.contains(&node.key) {
                continue;
            }
            let texts: Vec<String> = match node.kind {
                StoreKind::Leaf => {
                    let stride = (node.chunk_count / SAMPLE_CHUNKS).max(1);
                    let sample_rows = sqlx::query(
                        "SELECT s.text, s.title, s.embedding FROM ( \
                           SELECT c.text, d.title, c.embedding, \
                                  row_number() OVER ( \
                                    ORDER BY encode(d.content_hash, 'hex'), c.ord \
                                  ) AS rn \
                           FROM hierarchy_job_docs jd \
                           JOIN chunks c ON c.document_id = jd.document_id \
                           JOIN documents d ON d.id = c.document_id \
                           WHERE jd.job_id = $1 AND jd.leaf_key = $2 \
                         ) s WHERE (s.rn - 1) % $3 = 0 ORDER BY s.rn LIMIT $4",
                    )
                    .bind(job_row.id)
                    .bind(&node.key)
                    .bind(stride)
                    .bind(SAMPLE_CHUNKS)
                    .fetch_all(&self.pool)
                    .await?;
                    let mut samples: Vec<ChunkSample> = Vec::with_capacity(sample_rows.len());
                    for row in &sample_rows {
                        let embedding: Vector = row.try_get("embedding")?;
                        samples.push(ChunkSample {
                            text: row.try_get("text")?,
                            title: row.try_get("title")?,
                            embedding: embedding.to_vec(),
                        });
                    }
                    if samples.is_empty() {
                        return Err(StrataError::Model(format!(
                            "hierarchy leaf {} sampled no chunks",
                            node.key
                        )));
                    }
                    leaf_summary_texts(&samples, &node.centroid)
                }
                StoreKind::Router => {
                    let labels = child_labels(
                        children_map
                            .get(&node.key)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                    );
                    router_summary_texts(&labels)
                }
            };
            if texts.is_empty() {
                return Err(StrataError::Model(format!(
                    "hierarchy node {} produced no summary passages",
                    node.key
                )));
            }
            let embeddings = inf.embed(texts.clone()).await?;
            if embeddings.len() != texts.len() {
                return Err(StrataError::Model(format!(
                    "{} embeddings for {} hierarchy summaries",
                    embeddings.len(),
                    texts.len()
                )));
            }
            let mut tx = self.pool.begin().await?;
            sqlx::query("DELETE FROM hierarchy_job_summaries WHERE job_id = $1 AND node_key = $2")
                .bind(job_row.id)
                .bind(&node.key)
                .execute(&mut *tx)
                .await?;
            for (ord, (text, embedding)) in texts.iter().zip(embeddings.iter()).enumerate() {
                sqlx::query(
                    "INSERT INTO hierarchy_job_summaries \
                     (job_id, node_key, ord, text, embedding, embed_model) \
                     VALUES ($1, $2, $3, $4, $5, $6)",
                )
                .bind(job_row.id)
                .bind(&node.key)
                .bind(i32::try_from(ord).unwrap_or(i32::MAX))
                .bind(text)
                .bind(Vector::from(embedding.clone()))
                .bind(&job_row.embed_model)
                .execute(&mut *tx)
                .await?;
            }
            tx.commit().await?;
            let done_count: i64 = sqlx::query_scalar(
                "SELECT count(DISTINCT node_key) FROM hierarchy_job_summaries WHERE job_id = $1",
            )
            .bind(job_row.id)
            .fetch_one(&self.pool)
            .await?;
            sqlx::query(
                "UPDATE hierarchy_jobs SET nodes_done = $2, heartbeat_at = now() \
                 WHERE id = $1 AND state = 'running'",
            )
            .bind(job_row.id)
            .bind(i32::try_from(done_count).unwrap_or(i32::MAX))
            .execute(&self.pool)
            .await?;
        }
        let updated = sqlx::query(
            "UPDATE hierarchy_jobs SET phase = 'finalize', nodes_done = nodes_total, \
             heartbeat_at = now() WHERE id = $1 AND state = 'running'",
        )
        .bind(job_row.id)
        .execute(&self.pool)
        .await?
        .rows_affected();
        if updated != 1 {
            return Err(StrataError::Conflict {
                message: format!("hierarchy job {} is no longer running", job_row.id),
                retryable: false,
            });
        }
        Ok(())
    }

    /// Phase 4: one transaction that locks the source subtree, re-checks its digest, copies the
    /// new stores/documents/chunks/embeddings and generated summaries, recomputes rollups, swaps
    /// the root's name (archiving or deleting the old tree) and marks the job done.
    async fn hierarchy_finalize(
        &self,
        tenant: Tenant,
        job: Uuid,
        job_row: &JobRow,
    ) -> Result<Uuid> {
        let mut tx = self.pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        let state: Option<String> =
            sqlx::query_scalar("SELECT state FROM hierarchy_jobs WHERE id = $1 FOR UPDATE")
                .bind(job)
                .fetch_optional(&mut *tx)
                .await?;
        if state.as_deref() != Some("running") {
            return Err(StrataError::Conflict {
                message: format!("hierarchy job {job} is no longer running; nothing was written"),
                retryable: false,
            });
        }
        let mut locked_ids: HashSet<Uuid> = HashSet::new();
        let mut members: Vec<(Uuid, i32)> = Vec::new();
        for _ in 0..SOURCE_LOCK_ROUNDS {
            members = stores::subtree(&mut tx, tenant, job_row.source_store).await?;
            if members.is_empty() {
                return Err(changed_meanwhile(job_row.source_store));
            }
            let (ids, depths): (Vec<Uuid>, Vec<i32>) = members
                .iter()
                .filter(|(id, _)| !locked_ids.contains(id))
                .copied()
                .unzip();
            if ids.is_empty() {
                break;
            }
            let got: Vec<Uuid> = sqlx::query_scalar(
                "SELECT s.id FROM stores s \
                 JOIN unnest($1::uuid[], $2::int4[]) AS t(id, depth) ON t.id = s.id \
                 WHERE s.tenant = $3 \
                 ORDER BY t.depth DESC, s.id \
                 FOR UPDATE OF s",
            )
            .bind(ids.as_slice())
            .bind(depths.as_slice())
            .bind(tenant.id())
            .fetch_all(&mut *tx)
            .await?;
            locked_ids.extend(got);
        }
        if members.iter().any(|(id, _)| !locked_ids.contains(id)) {
            return Err(StrataError::Conflict {
                message: format!(
                    "store {} kept changing during the hierarchy build; nothing was written",
                    job_row.source_store
                ),
                retryable: true,
            });
        }
        let source_row = match stores::get_store(&mut tx, tenant, job_row.source_store).await {
            Ok(row) => row,
            Err(StrataError::NotFound(_)) => {
                return Err(changed_meanwhile(job_row.source_store));
            }
            Err(e) => return Err(e),
        };
        if source_row.parent_id.is_some() || source_row.name != job_row.source_name {
            return Err(changed_meanwhile(job_row.source_store));
        }
        crate::db::platform::assert_writable(&mut *tx, job_row.source_store).await?;
        let current_digest = source_digest(&mut tx, &job_row.leaf_ids).await?;
        if current_digest != job_row.source_digest {
            return Err(changed_meanwhile(job_row.source_store));
        }

        let node_rows = sqlx::query(
            "SELECT node_key, parent_key, kind, name, description, ord, chunk_count, centroid, \
                    desc_vec, source_digest \
             FROM hierarchy_job_nodes WHERE job_id = $1 ORDER BY ord",
        )
        .bind(job)
        .fetch_all(&mut *tx)
        .await?;
        let nodes: Vec<PlanNodeRow> = node_rows.iter().map(plan_node_row).collect::<Result<_>>()?;
        if nodes.is_empty() {
            return Err(StrataError::Model(
                "hierarchy job has no planned nodes".to_string(),
            ));
        }
        for node in &nodes {
            if node.desc_vec.is_none() {
                return Err(StrataError::Model(format!(
                    "hierarchy node {} has no description vector",
                    node.key
                )));
            }
        }
        let root_keys: Vec<&PlanNodeRow> = nodes
            .iter()
            .filter(|node| node.parent_key.is_none())
            .collect();
        if root_keys.len() != 1 {
            return Err(StrataError::Model(format!(
                "hierarchy plan has {} roots, expected 1",
                root_keys.len()
            )));
        }
        let root_key = root_keys[0].key.clone();

        let summary_rows = sqlx::query(
            "SELECT node_key, ord, text, embedding FROM hierarchy_job_summaries \
             WHERE job_id = $1 ORDER BY node_key, ord",
        )
        .bind(job)
        .fetch_all(&mut *tx)
        .await?;
        let mut summary_map: BTreeMap<String, Vec<(String, Vec<f32>)>> = BTreeMap::new();
        for row in &summary_rows {
            let key: String = row.try_get("node_key")?;
            let text: String = row.try_get("text")?;
            let embedding: Vector = row.try_get("embedding")?;
            summary_map
                .entry(key)
                .or_default()
                .push((text, embedding.to_vec()));
        }
        if let Some(missing) = nodes
            .iter()
            .find(|node| !summary_map.contains_key(&node.key))
        {
            return Err(StrataError::Model(format!(
                "hierarchy node {} has no generated summaries",
                missing.key
            )));
        }

        let mut temp_suffix: u64 = 0;
        let temp_root_name = loop {
            let candidate = if temp_suffix == 0 {
                format!("__hierarchy_build_{}", job.simple())
            } else {
                format!("__hierarchy_build_{}_{temp_suffix}", job.simple())
            };
            let taken: bool = sqlx::query_scalar(
                "SELECT EXISTS (SELECT 1 FROM stores \
                 WHERE tenant = $1 AND parent_id IS NULL AND name = $2)",
            )
            .bind(tenant.id())
            .bind(&candidate)
            .fetch_one(&mut *tx)
            .await?;
            if !taken {
                break candidate;
            }
            temp_suffix += 1;
        };

        let mut key_to_id: HashMap<String, Uuid> = HashMap::with_capacity(nodes.len());
        for node in &nodes {
            let parent_id = match &node.parent_key {
                Some(parent_key) => Some(*key_to_id.get(parent_key).ok_or_else(|| {
                    StrataError::Model(format!(
                        "hierarchy node {} references unknown parent {parent_key}",
                        node.key
                    ))
                })?),
                None => None,
            };
            let name = if node.parent_key.is_none() {
                temp_root_name.clone()
            } else {
                node.name.clone()
            };
            let desc_vec = node.desc_vec.clone().ok_or_else(|| {
                StrataError::Model(format!(
                    "hierarchy node {} has no description vector",
                    node.key
                ))
            })?;
            let inserted = stores::insert_store(
                &mut tx,
                tenant,
                &NewStore {
                    parent_id,
                    kind: node.kind,
                    name,
                    description: node.description.clone(),
                },
                &desc_vec,
                &job_row.embed_model,
            )
            .await?;
            // The root takes the caller's place for the old one; everything below it is strata's
            // to split, merge and describe.
            if node.parent_key.is_some() {
                sqlx::query("UPDATE stores SET managed = true, described_at = now() WHERE id = $1")
                    .bind(inserted.id)
                    .execute(&mut *tx)
                    .await?;
            }
            key_to_id.insert(node.key.clone(), inserted.id);
        }
        let new_root = *key_to_id
            .get(&root_key)
            .ok_or_else(|| StrataError::Model("hierarchy root was not inserted".to_string()))?;

        let mut copied_hashes: HashSet<(Uuid, Vec<u8>)> = HashSet::new();
        let mut last_leaf = String::new();
        let mut last_doc = Uuid::nil();
        loop {
            let doc_rows = sqlx::query(
                "SELECT jd.leaf_key, d.id, d.source, d.title, d.content_hash, d.token_count, \
                        d.source_id, d.source_run, d.item_key, d.metadata, d.topic_keys, \
                        d.supersedes, d.title_embedding, d.profile_text, \
                        d.profile_embedding::vector AS profile_embedding \
                 FROM hierarchy_job_docs jd JOIN documents d ON d.id = jd.document_id \
                 WHERE jd.job_id = $1 \
                   AND (jd.leaf_key > $2 OR (jd.leaf_key = $2 AND jd.document_id > $3)) \
                 ORDER BY jd.leaf_key, jd.document_id LIMIT $4",
            )
            .bind(job)
            .bind(&last_leaf)
            .bind(last_doc)
            .bind(COPY_DOC_BATCH)
            .fetch_all(&mut *tx)
            .await?;
            if doc_rows.is_empty() {
                break;
            }
            for row in &doc_rows {
                let leaf_key: String = row.try_get("leaf_key")?;
                let old_id: Uuid = row.try_get("id")?;
                last_leaf = leaf_key.clone();
                last_doc = old_id;
                let target_leaf = *key_to_id.get(&leaf_key).ok_or_else(|| {
                    StrataError::Model(format!(
                        "hierarchy document {old_id} references unknown leaf {leaf_key}"
                    ))
                })?;
                let content_hash: Vec<u8> = row.try_get("content_hash")?;
                let item_key: Option<String> = row.try_get("item_key")?;
                // an item is itself even when another carries the same text
                if item_key.is_none() && !copied_hashes.insert((target_leaf, content_hash.clone()))
                {
                    continue;
                }
                let source: String = row.try_get("source")?;
                let title: Option<String> = row.try_get("title")?;
                let token_count: i32 = row.try_get("token_count")?;
                let source_id: Option<String> = row.try_get("source_id")?;
                let source_run: Option<String> = row.try_get("source_run")?;
                let Json(metadata): Json<Map<String, Value>> = row.try_get("metadata")?;
                let topic_keys: Vec<String> = row.try_get("topic_keys")?;
                let supersedes: Vec<String> = row.try_get("supersedes")?;
                let title_embedding: Option<Vector> = row.try_get("title_embedding")?;
                let profile_text: Option<String> = row.try_get("profile_text")?;
                let profile: Option<Vector> = row.try_get("profile_embedding")?;
                let vectors = documents::DocumentVectors {
                    title: title_embedding.map(|v| v.to_vec()),
                    profile: profile_text.zip(profile.map(|v| v.to_vec())),
                };
                let new_doc = documents::insert_document(
                    &mut tx,
                    target_leaf,
                    &source,
                    title.as_deref(),
                    &content_hash,
                    token_count,
                    &vectors,
                    &SourceFields {
                        source_id,
                        source_run,
                        item_key,
                        metadata: Some(metadata),
                        topic_keys: Some(topic_keys),
                        supersedes: Some(supersedes),
                    },
                )
                .await?;
                documents::copy_origin(&mut tx, old_id, new_doc).await?;
                sqlx::query(
                    "INSERT INTO chunks \
                     (id, document_id, store_id, ord, text, token_count, page_start, page_end, \
                      embedding) \
                     SELECT uuidv7(), $1, $2, ord, text, token_count, page_start, \
                            page_end, embedding \
                     FROM chunks WHERE document_id = $3 ORDER BY ord",
                )
                .bind(new_doc)
                .bind(target_leaf)
                .bind(old_id)
                .execute(&mut *tx)
                .await?;
            }
        }

        for node in nodes.iter().rev() {
            let id = key_to_id[&node.key];
            stores::recompute_node(&mut tx, tenant, id, self.cfg.profile_alpha).await?;
        }
        stores::recompute_upwards(&mut tx, tenant, new_root, self.cfg.profile_alpha).await?;

        for node in &nodes {
            let id = key_to_id[&node.key];
            let entries = summary_map.get(&node.key).ok_or_else(|| {
                StrataError::Model(format!(
                    "hierarchy node {} has no generated summaries",
                    node.key
                ))
            })?;
            let texts: Vec<String> = entries.iter().map(|(text, _)| text.clone()).collect();
            let embeddings: Vec<Vec<f32>> = entries
                .iter()
                .map(|(_, embedding)| embedding.clone())
                .collect();
            summaries::replace(
                &mut tx,
                tenant,
                id,
                SUMMARY_KIND,
                &texts,
                &embeddings,
                &job_row.embed_model,
                Some(node.source_digest.as_slice()),
                None,
            )
            .await?;
        }

        // Deliveries to the old tree, or to one it replaced before, go to the new one.
        sqlx::query(
            "UPDATE stores SET superseded_by = $1 \
             WHERE tenant = $3 AND (id = $2 OR superseded_by = $2)",
        )
        .bind(new_root)
        .bind(job_row.source_store)
        .bind(tenant.id())
        .execute(&mut *tx)
        .await?;

        let old_name = source_row.name.clone();
        if job_row.delete_source {
            crate::db::platform::release_for_delete(&mut tx, job_row.source_store).await?;
            stores::delete_store(&mut tx, tenant, job_row.source_store, true).await?;
        } else {
            let mut suffix: u64 = 0;
            let archive = loop {
                let candidate = if suffix == 0 {
                    format!("{} (previous {})", old_name, job.simple())
                } else {
                    format!("{} (previous {} {suffix})", old_name, job.simple())
                };
                let taken: bool = sqlx::query_scalar(
                    "SELECT EXISTS (SELECT 1 FROM stores \
                     WHERE tenant = $1 AND parent_id IS NULL AND name = $2)",
                )
                .bind(tenant.id())
                .bind(&candidate)
                .fetch_one(&mut *tx)
                .await?;
                if !taken {
                    break candidate;
                }
                suffix += 1;
            };
            sqlx::query(
                "UPDATE stores SET name = $2, updated_at = now() WHERE id = $1 AND tenant = $3",
            )
            .bind(job_row.source_store)
            .bind(&archive)
            .bind(tenant.id())
            .execute(&mut *tx)
            .await?;
        }
        sqlx::query(
            "UPDATE stores SET name = $2, updated_at = now() WHERE id = $1 AND tenant = $3",
        )
        .bind(new_root)
        .bind(&old_name)
        .bind(tenant.id())
        .execute(&mut *tx)
        .await?;

        let finished = sqlx::query(
            "UPDATE hierarchy_jobs SET state = 'done', phase = 'done', target_root = $2, \
             documents_done = documents_total, nodes_done = nodes_total, finished_at = now(), \
             heartbeat_at = now() WHERE id = $1 AND state = 'running'",
        )
        .bind(job)
        .bind(new_root)
        .execute(&mut *tx)
        .await?
        .rows_affected();
        if finished != 1 {
            return Err(StrataError::Conflict {
                message: format!("hierarchy job {job} is no longer running; nothing was written"),
                retryable: false,
            });
        }
        for table in [
            "hierarchy_job_vectors",
            "hierarchy_job_summaries",
            "hierarchy_job_docs",
            "hierarchy_job_nodes",
        ] {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {table} WHERE job_id = $1"
            )))
            .bind(job)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        self.cache.invalidate(tenant).await;
        Ok(new_root)
    }
}

/// Builds the deterministic plan: document vectors -> spherical k-means leaves under both budgets
/// -> recursive semantic router grouping -> parent-first insertion order and doc/leaf assignments.
fn build_plan(
    docs: &[DocMeta],
    vectors: &[Vec<f32>],
    leaf_max_tokens: i64,
    leaf_max_chunks: i64,
    fanout: usize,
    seed: u64,
) -> Result<Plan> {
    if docs.is_empty() || docs.len() != vectors.len() {
        return Err(StrataError::InvalidInput(
            "hierarchy plan needs one vector per document".to_string(),
        ));
    }
    let n = docs.len();
    let total_tokens: i64 = docs
        .iter()
        .map(|d| d.token_count)
        .fold(0_i64, i64::saturating_add);
    let total_chunks: i64 = docs
        .iter()
        .map(|d| d.chunk_count)
        .fold(0_i64, i64::saturating_add);
    let k_tokens = total_tokens / leaf_max_tokens + i64::from(total_tokens % leaf_max_tokens != 0);
    let k_chunks = total_chunks / leaf_max_chunks + i64::from(total_chunks % leaf_max_chunks != 0);
    let k = usize::try_from(k_tokens.max(k_chunks))
        .unwrap_or(usize::MAX)
        .clamp(1, n);
    let members: Vec<usize> = (0..n).collect();
    let initial = kmeans_groups(vectors, &members, k, seed);
    let leaves = split_leaf_groups(
        initial,
        docs,
        vectors,
        leaf_max_tokens,
        leaf_max_chunks,
        seed,
    )?;

    let mut nodes: Vec<WorkingNode> = Vec::new();
    let mut doc_leaf_key: Vec<String> = vec![String::new(); n];
    for (leaf_idx, group) in leaves.iter().enumerate() {
        let key = format!("leaf-{leaf_idx:04}");
        let token_count = group
            .iter()
            .map(|&i| docs[i].token_count)
            .fold(0_i64, i64::saturating_add);
        let chunk_count = group
            .iter()
            .map(|&i| docs[i].chunk_count)
            .fold(0_i64, i64::saturating_add);
        let vectors_refs: Vec<&[f32]> = group.iter().map(|&i| vectors[i].as_slice()).collect();
        let centroid = mean_normalized(&vectors_refs);
        let titles: Vec<String> = group.iter().map(|&i| docs[i].title.clone()).collect();
        let description = leaf_description(titles.len() as i64, &titles);
        let mut hasher = Sha256::new();
        hasher.update(b"hierarchy-leaf-v1");
        for &i in group {
            hasher.update(docs[i].content_hash_hex.as_bytes());
            hasher.update(b"|");
        }
        nodes.push(WorkingNode {
            key: key.clone(),
            parent_key: None,
            kind: StoreKind::Leaf,
            name: key.clone(),
            description,
            token_count,
            chunk_count,
            centroid,
            source_digest: hasher.finalize().to_vec(),
            children: Vec::new(),
        });
        for &i in group {
            doc_leaf_key[i] = key.clone();
        }
    }

    let mut current: Vec<usize> = (0..nodes.len()).collect();
    let mut router_seq: usize = 0;
    loop {
        if current.len() == 1 && nodes[current[0]].kind == StoreKind::Router {
            break;
        }
        let groups: Vec<Vec<usize>> = if current.len() <= fanout {
            vec![current.clone()]
        } else {
            let level_vectors: Vec<Vec<f32>> = current
                .iter()
                .map(|&idx| nodes[idx].centroid.clone())
                .collect();
            let positions: Vec<usize> = (0..current.len()).collect();
            let k = current.len().div_ceil(fanout).max(2);
            let initial = kmeans_groups(
                &level_vectors,
                &positions,
                k,
                seed ^ 0x5eed_0000u64 ^ (router_seq as u64),
            );
            let split = split_router_groups(initial, &level_vectors, fanout, seed);
            split
                .into_iter()
                .map(|group| group.into_iter().map(|pos| current[pos]).collect())
                .collect()
        };
        let mut next_level: Vec<usize> = Vec::with_capacity(groups.len());
        for group in groups {
            let key = format!("router-{router_seq:04}");
            router_seq += 1;
            let children_meta: Vec<(String, String)> = group
                .iter()
                .map(|&idx| (nodes[idx].name.clone(), nodes[idx].description.clone()))
                .collect();
            let description = router_description(&children_meta);
            let token_count = group
                .iter()
                .map(|&idx| nodes[idx].token_count)
                .fold(0_i64, i64::saturating_add);
            let chunk_count = group
                .iter()
                .map(|&idx| nodes[idx].chunk_count)
                .fold(0_i64, i64::saturating_add);
            let vectors_refs: Vec<&[f32]> = group
                .iter()
                .map(|&idx| nodes[idx].centroid.as_slice())
                .collect();
            let centroid = mean_normalized(&vectors_refs);
            let mut hasher = Sha256::new();
            hasher.update(b"hierarchy-router-v1");
            for &idx in &group {
                hasher.update(nodes[idx].key.as_bytes());
                hasher.update(&nodes[idx].source_digest);
            }
            let new_idx = nodes.len();
            nodes.push(WorkingNode {
                key: key.clone(),
                parent_key: None,
                kind: StoreKind::Router,
                name: key.clone(),
                description,
                token_count,
                chunk_count,
                centroid,
                source_digest: hasher.finalize().to_vec(),
                children: group.clone(),
            });
            for &child in &group {
                nodes[child].parent_key = Some(key.clone());
            }
            next_level.push(new_idx);
        }
        current = next_level;
    }
    let root = current[0];
    let mut order: Vec<usize> = Vec::with_capacity(nodes.len());
    let mut stack: Vec<usize> = vec![root];
    while let Some(idx) = stack.pop() {
        order.push(idx);
        let children = &nodes[idx].children;
        for &child in children.iter().rev() {
            stack.push(child);
        }
    }
    if order.len() != nodes.len() {
        return Err(StrataError::Model(format!(
            "hierarchy plan reached {} of {} nodes from its root",
            order.len(),
            nodes.len()
        )));
    }
    let mut plan_nodes: Vec<PlanNode> = Vec::with_capacity(nodes.len());
    for (ord, &idx) in order.iter().enumerate() {
        let node = &nodes[idx];
        plan_nodes.push(PlanNode {
            key: node.key.clone(),
            parent_key: node.parent_key.clone(),
            kind: node.kind,
            name: node.name.clone(),
            description: node.description.clone(),
            ord: i32::try_from(ord).unwrap_or(i32::MAX),
            token_count: node.token_count,
            chunk_count: node.chunk_count,
            centroid: node.centroid.clone(),
            source_digest: node.source_digest.clone(),
        });
    }
    let assignments: Vec<(Uuid, String)> = docs
        .iter()
        .enumerate()
        .map(|(i, doc)| (doc.id, doc_leaf_key[i].clone()))
        .collect();
    Ok(Plan {
        nodes: plan_nodes,
        assignments,
    })
}

fn fits(group: &[usize], docs: &[DocMeta], max_tokens: i64, max_chunks: i64) -> bool {
    let tokens = group
        .iter()
        .map(|&i| docs[i].token_count)
        .fold(0_i64, i64::saturating_add);
    let chunks = group
        .iter()
        .map(|&i| docs[i].chunk_count)
        .fold(0_i64, i64::saturating_add);
    tokens <= max_tokens && chunks <= max_chunks
}

fn split_leaf_groups(
    initial: Vec<Vec<usize>>,
    docs: &[DocMeta],
    vectors: &[Vec<f32>],
    max_tokens: i64,
    max_chunks: i64,
    seed: u64,
) -> Result<Vec<Vec<usize>>> {
    let mut queue: VecDeque<(Vec<usize>, u32)> =
        initial.into_iter().map(|group| (group, 0)).collect();
    let mut out: Vec<Vec<usize>> = Vec::new();
    while let Some((group, depth)) = queue.pop_front() {
        if fits(&group, docs, max_tokens, max_chunks) {
            out.push(group);
            continue;
        }
        if group.len() <= 1 {
            let doc = &docs[group[0]];
            return Err(StrataError::InvalidInput(format!(
                "source document {} holds {} tokens and {} chunks; the leaf budget is {} tokens \
                 and {} chunks",
                doc.id, doc.token_count, doc.chunk_count, max_tokens, max_chunks
            )));
        }
        let split_seed = seed
            ^ (u64::from(depth)
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ (group[0] as u64);
        let mut split = kmeans_groups(vectors, &group, 2, split_seed);
        if split.len() < 2 {
            let mid = group.len() / 2;
            split = vec![group[..mid].to_vec(), group[mid..].to_vec()];
        }
        for sub in split {
            queue.push_back((sub, depth + 1));
        }
    }
    out.sort_by_key(|group| group[0]);
    Ok(out)
}

fn split_router_groups(
    initial: Vec<Vec<usize>>,
    vectors: &[Vec<f32>],
    fanout: usize,
    seed: u64,
) -> Vec<Vec<usize>> {
    let mut queue: VecDeque<(Vec<usize>, u32)> =
        initial.into_iter().map(|group| (group, 0)).collect();
    let mut out: Vec<Vec<usize>> = Vec::new();
    while let Some((group, depth)) = queue.pop_front() {
        if group.len() <= fanout || group.len() <= 1 {
            out.push(group);
            continue;
        }
        let split_seed = seed
            ^ (u64::from(depth)
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ (group[0] as u64);
        let mut split = kmeans_groups(vectors, &group, 2, split_seed);
        if split.len() < 2 {
            let mid = group.len() / 2;
            split = vec![group[..mid].to_vec(), group[mid..].to_vec()];
        }
        for sub in split {
            queue.push_back((sub, depth + 1));
        }
    }
    out.sort_by_key(|group| group[0]);
    out
}

/// Deterministic spherical k-means over `members` (indices into `vectors`): `k` centroids
/// initialised by seeded sampling, nearest-centroid assignment by cosine dot product (ties to the
/// lowest cluster index), centroid update as the normalised mean. Returns the non-empty groups,
/// each with its member indices sorted ascending and groups ordered by their smallest member.
fn kmeans_groups(vectors: &[Vec<f32>], members: &[usize], k: usize, seed: u64) -> Vec<Vec<usize>> {
    if members.is_empty() {
        return Vec::new();
    }
    let k = k.clamp(1, members.len());
    if k == 1 {
        return vec![members.to_vec()];
    }
    if k == members.len() {
        return members.iter().map(|&member| vec![member]).collect();
    }
    let dim = vectors[members[0]].len();
    let init = sample_positions(members.len(), k, seed);
    let mut centroids: Vec<Vec<f32>> = init
        .iter()
        .map(|&pos| vectors[members[pos]].clone())
        .collect();
    let mut labels = vec![usize::MAX; members.len()];
    for _ in 0..KMEANS_ITERS {
        let mut new_labels = vec![0_usize; members.len()];
        for (mi, &member) in members.iter().enumerate() {
            let vector = &vectors[member];
            let mut best = 0_usize;
            let mut best_sim = dot_f32(vector, &centroids[0]);
            for (ci, centroid) in centroids.iter().enumerate().skip(1) {
                let sim = dot_f32(vector, centroid);
                if sim > best_sim {
                    best_sim = sim;
                    best = ci;
                }
            }
            new_labels[mi] = best;
        }
        let mut sums = vec![vec![0.0_f64; dim]; k];
        let mut counts = vec![0_usize; k];
        for (mi, &member) in members.iter().enumerate() {
            let ci = new_labels[mi];
            counts[ci] += 1;
            let vector = &vectors[member];
            for (acc, &x) in sums[ci].iter_mut().zip(vector.iter()) {
                *acc += f64::from(x);
            }
        }
        for ((sum, count), slot) in sums.into_iter().zip(counts).zip(centroids.iter_mut()) {
            if count == 0 {
                continue;
            }
            let mut centroid: Vec<f32> = sum.iter().map(|&x| x as f32).collect();
            l2_normalize(&mut centroid);
            *slot = centroid;
        }
        let converged = new_labels == labels;
        labels = new_labels;
        if converged {
            break;
        }
    }
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (mi, &member) in members.iter().enumerate() {
        groups[labels[mi]].push(member);
    }
    groups.retain(|group| !group.is_empty());
    for group in &mut groups {
        group.sort_unstable();
    }
    groups.sort_by_key(|group| group[0]);
    groups
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn sample_positions(n: usize, k: usize, seed: u64) -> Vec<usize> {
    let mut pool: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let remaining = n - i;
        let j = i + (rng.next() as usize % remaining);
        pool.swap(i, j);
        out.push(pool[i]);
    }
    out
}

pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += f64::from(x) * f64::from(y);
    }
    sum as f32
}

pub(crate) fn mean_normalized(vectors: &[&[f32]]) -> Vec<f32> {
    if vectors.is_empty() {
        return vec![0.0; DIM];
    }
    let mut sum = vec![0.0_f64; DIM];
    for vector in vectors {
        for (acc, &x) in sum.iter_mut().zip(vector.iter()) {
            *acc += f64::from(x);
        }
    }
    let mut mean: Vec<f32> = sum.into_iter().map(|x| x as f32).collect();
    l2_normalize(&mut mean);
    mean
}

fn normalize_space(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.trim().to_string()
    } else {
        s.chars()
            .take(max_chars)
            .collect::<String>()
            .trim()
            .to_string()
    }
}

/// A leaf of `count` documents, described by the first distinct ones of `titles`.
pub(crate) fn leaf_description(count: i64, titles: &[String]) -> String {
    let mut seen: Vec<String> = Vec::new();
    for title in titles {
        let title = normalize_space(title);
        if !title.is_empty() && !seen.contains(&title) {
            seen.push(title);
        }
        if seen.len() >= 8 {
            break;
        }
    }
    let text = if seen.is_empty() {
        format!("Semantic leaf of {count} documents")
    } else {
        format!("Semantic leaf of {} documents: {}", count, seen.join("; "))
    };
    truncate_chars(&text, MAX_SUMMARY_BYTES.min(1000))
}

pub(crate) fn router_description(children: &[(String, String)]) -> String {
    let labels: Vec<String> = children
        .iter()
        .map(|(name, description)| {
            let desc = normalize_space(description);
            if desc.is_empty() {
                name.clone()
            } else {
                format!("{name}: {}", truncate_chars(&desc, 120))
            }
        })
        .collect();
    truncate_chars(
        &format!(
            "Semantic router of {} nodes: {}",
            children.len(),
            labels.join("; ")
        ),
        1000,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: u128, words: &[&str], tokens: i64, chunks: i64) -> (DocMeta, Vec<f32>) {
        let mut vector = vec![0.0_f32; DIM];
        for word in words {
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            for byte in word.bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            vector[(hash % DIM as u64) as usize] += 1.0;
        }
        l2_normalize(&mut vector);
        (
            DocMeta {
                id: Uuid::from_u128(id),
                title: format!("doc-{id}"),
                token_count: tokens,
                chunk_count: chunks,
                content_hash_hex: format!("{id:032x}"),
            },
            vector,
        )
    }

    #[test]
    fn spherical_kmeans_is_deterministic_and_partitions_all_members() {
        let (docs, vectors): (Vec<DocMeta>, Vec<Vec<f32>>) = [0_u128, 1, 2, 3, 4, 5]
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let word = format!("w{}", i % 3);
                doc(id, &[word.as_str()], 4, 1)
            })
            .unzip();
        let members: Vec<usize> = (0..docs.len()).collect();
        let a = kmeans_groups(&vectors, &members, 2, 7);
        let b = kmeans_groups(&vectors, &members, 2, 7);
        assert_eq!(a, b);
        let mut flat: Vec<usize> = a.iter().flatten().copied().collect();
        flat.sort_unstable();
        assert_eq!(flat, members);
    }

    #[test]
    fn plan_enforces_both_leaf_budgets_and_is_deterministic() {
        let items: Vec<(DocMeta, Vec<f32>)> = (0_u128..9)
            .map(|id| {
                let word = format!("topic{}", id % 3);
                doc(id, &[word.as_str()], 5, 2)
            })
            .collect();
        let (docs, vectors): (Vec<DocMeta>, Vec<Vec<f32>>) = items.into_iter().unzip();
        let plan = build_plan(&docs, &vectors, 10, 2, 2, 7).unwrap();
        let leaves: Vec<&PlanNode> = plan
            .nodes
            .iter()
            .filter(|node| node.kind == StoreKind::Leaf)
            .collect();
        assert!(leaves.len() >= 5, "budget splits documents into leaves");
        for leaf in &leaves {
            assert!(leaf.token_count <= 10, "{} tokens", leaf.token_count);
            assert!(leaf.chunk_count <= 2, "{} chunks", leaf.chunk_count);
        }
        for node in plan
            .nodes
            .iter()
            .filter(|node| node.kind == StoreKind::Router)
        {
            let kids = plan
                .nodes
                .iter()
                .filter(|child| child.parent_key.as_deref() == Some(node.key.as_str()))
                .count();
            assert!(kids <= 2, "router fanout {kids}");
        }
        let again = build_plan(&docs, &vectors, 10, 2, 2, 7).unwrap();
        let shape = |plan: &Plan| -> Vec<(String, Option<String>, String)> {
            plan.nodes
                .iter()
                .map(|node| {
                    (
                        node.name.clone(),
                        node.parent_key.clone(),
                        node.description.clone(),
                    )
                })
                .collect()
        };
        assert_eq!(shape(&plan), shape(&again));
        let assignments = |plan: &Plan| -> Vec<(Uuid, String)> {
            let mut out = plan.assignments.clone();
            out.sort();
            out
        };
        assert_eq!(assignments(&plan), assignments(&again));
    }
}
