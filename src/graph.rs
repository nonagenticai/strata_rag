//! Knowledge-graph layer: deterministic entity extraction from documents, entity statistics, and
//! a resumable background build that clusters a tenant's entity co-occurrence graph.
//!
//! A document's links and relations are always those of its current text. A change to the document
//! removes them in its own transaction (migration 0063), and extracting it replaces them.
//!
//! The job runs in two phases: `extract` walks the subtree's documents that are new or changed
//! since their last extraction in `documents.id` order, checkpoints `last_document_id` after every
//! batch, and replaces their entity links and relations; `analyze` removes the entities no document
//! mentions any more, recomputes `doc_freq`/`idf`, builds the co-occurrence graph over the tenant's
//! hub entities, runs Leiden for communities and a weighted PageRank, and writes the analytics back
//! in batched updates. A running job whose heartbeat goes stale reads `interrupted` and can be
//! resumed from its persisted phase/checkpoint.

use std::collections::HashMap;
use std::time::Duration;

use petgraph::graph::UnGraph;
use petgraph::visit::EdgeRef;
use serde::Serialize;
use sqlx::PgPool;
use uuid::Uuid;

use crate::db::begin_within;
use crate::db::graph::{self, DocumentEntities, EntityInput};
use crate::db::stores;
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::relations::{self, ExtractedRelation, ResolvedRelation};
use crate::tenant::Tenant;

/// How often a running graph job stamps `heartbeat_at`.
pub const GRAPH_BEAT_EVERY: Duration = Duration::from_secs(15);
/// A `running` job whose heartbeat is older than this reads `interrupted`.
pub const GRAPH_STALE_AFTER: Duration = Duration::from_secs(120);
/// A failed job's error for a 500 or a panic (the detail stays in the log).
const INTERNAL_MESSAGE: &str = "internal server error";
/// The error/state of a job whose worker stopped beating.
pub const INTERRUPTED: &str = "interrupted: the graph build's process stopped; resume the job";

/// The version of the extraction rules. Raise it when `extract_records` or `extract_relations`
/// finds something else in the same text: every document is then extracted again.
pub const EXTRACTOR: i32 = 1;
/// Documents extracted per phase batch.
const EXTRACT_BATCH: i64 = 50;
/// Upper bound on the co-occurrence edge map.
const MAX_GRAPH_EDGES: usize = 1_500_000;
/// Entities linked to a single document that take part in co-occurrence pairs.
const MAX_GRAPH_ENTITIES_PER_DOCUMENT: usize = 12;
/// Entities kept per document by extraction.
const MAX_ENTITIES_PER_DOCUMENT: usize = 20;
/// Deterministic Leiden seed.
const LEIDEN_SEED: u64 = 42;
/// Weighted PageRank damping factor.
const PR_DAMPING: f64 = 0.85;
/// Weighted PageRank iteration cap.
const PR_MAX_ITERS: usize = 30;
/// Weighted PageRank convergence tolerance.
const PR_TOLERANCE: f64 = 1e-6;

/// What one statement of a job may take, waiting for a lock included. The pool's limit is for
/// requests: the statistics of a large tenant take longer than that, and so does waiting for the
/// job of another store that writes them.
const GRAPH_STATEMENT_LIMIT: Duration = Duration::from_secs(15 * 60);

/// A graph build job as `start_graph`, `graph_job` and `resume_graph_job` answer it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GraphJob {
    pub id: Uuid,
    pub store_id: Uuid,
    /// `queued`, `running`, `done`, `failed` or `interrupted`.
    pub state: String,
    /// `extract`, `analyze` or `done`.
    pub phase: String,
    /// The documents to extract: those new or changed since their last extraction.
    pub documents_total: i64,
    /// The documents extracted. It ends below `documents_total` when some changed while the job
    /// read them; the next job extracts those.
    pub documents_done: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_document_id: Option<Uuid>,
    pub entities_total: i64,
    pub edges_total: i64,
    pub communities_total: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heartbeat_at: Option<String>,
    /// RFC 3339 (UTC, microseconds).
    pub created_at: String,
    pub updated_at: String,
}

/// Extracts a document's entities: the title entity, identifier-like tokens and proper-noun
/// phrases, normalised to lowercase, deduplicated, capped at 20 and ordered by weight descending
/// then name ascending. Deterministic and pure; no LLM, no regex.
pub fn extract_entities(title: Option<&str>, text: &str) -> Vec<(String, f32)> {
    extract_records(title, text, None)
        .into_iter()
        .map(|candidate| (candidate.norm, candidate.weight))
        .collect()
}

impl Engine {
    /// Starts a graph build for `store_id` (its whole subtree) of `tenant`. 404 when the store is
    /// not `tenant`'s; 409 `conflict` while another graph job of the store is queued or running;
    /// 429 when the process concurrency cap or the tenant job cap is full.
    pub async fn start_graph(&self, tenant: Tenant, store_id: Uuid) -> Result<GraphJob> {
        let mut conn = self.pool.acquire().await?;
        stores::get_store(&mut conn, tenant, store_id).await?;
        let documents_total =
            graph::pending_document_count(&mut conn, tenant, store_id, EXTRACTOR).await?;
        drop(conn);
        let permit = self
            .hierarchy_slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                StrataError::TooManyRequests(format!(
                    "{} background graph builds are already running; retry when one finishes",
                    self.cfg.hierarchy_concurrency
                ))
            })?;
        let job = Uuid::now_v7();
        let mut tx = self.pool.begin().await?;
        self.check_tenant_jobs(&mut tx, tenant).await?;
        graph::mark_stale_running_for_store(
            &mut tx,
            tenant,
            store_id,
            GRAPH_STALE_AFTER.as_secs_f64(),
            INTERRUPTED,
        )
        .await?;
        sqlx::query(
            "INSERT INTO graph_jobs (id, tenant, store_id, state, phase, documents_total, \
                                    heartbeat_at) \
             VALUES ($1, $2, $3, 'running', 'extract', $4, now())",
        )
        .bind(job)
        .bind(tenant.id())
        .bind(store_id)
        .bind(documents_total)
        .execute(&mut *tx)
        .await
        .map_err(|e| match &e {
            sqlx::Error::Database(db) if db.code().as_deref() == Some("23505") => {
                StrataError::Conflict {
                    message: format!("a graph build of store {store_id} is already running"),
                    retryable: false,
                }
            }
            _ => StrataError::from(e),
        })?;
        let row = graph::load_job(&mut tx, tenant, store_id, job).await?;
        tx.commit().await?;
        spawn_graph_worker(self.pool.clone(), tenant, job, permit);
        tracing::info!(
            %tenant,
            %job,
            %store_id,
            documents = documents_total,
            "graph build started"
        );
        Ok(row)
    }

    /// `tenant`'s graph job `job` of `store_id`. Another tenant's, store's or a missing one is 404.
    /// A running job whose heartbeat went stale is marked `interrupted` here.
    pub async fn graph_job(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        job_id: Uuid,
    ) -> Result<GraphJob> {
        let mut conn = self.pool.acquire().await?;
        graph::mark_stale_job(
            &mut conn,
            tenant,
            store_id,
            job_id,
            GRAPH_STALE_AFTER.as_secs_f64(),
            INTERRUPTED,
        )
        .await?;
        graph::load_job(&mut conn, tenant, store_id, job_id).await
    }

    /// Resumes a failed or interrupted graph job from its persisted phase/checkpoint. 404 for
    /// another tenant's, store's or a missing job; 409 when the job is running, done or otherwise
    /// not resumable; 429 over the process/tenant caps.
    pub async fn resume_graph_job(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        job_id: Uuid,
    ) -> Result<GraphJob> {
        {
            let mut conn = self.pool.acquire().await?;
            graph::mark_stale_job(
                &mut conn,
                tenant,
                store_id,
                job_id,
                GRAPH_STALE_AFTER.as_secs_f64(),
                INTERRUPTED,
            )
            .await?;
            let state: Option<String> = sqlx::query_scalar(
                "SELECT state FROM graph_jobs WHERE id = $1 AND tenant = $2 AND store_id = $3",
            )
            .bind(job_id)
            .bind(tenant.id())
            .bind(store_id)
            .fetch_optional(&mut *conn)
            .await?;
            match state.as_deref() {
                None => return Err(StrataError::NotFound(format!("graph job {job_id}"))),
                Some("failed" | "interrupted") => {}
                Some("running") => {
                    return Err(StrataError::Conflict {
                        message: format!("graph job {job_id} is already running"),
                        retryable: false,
                    });
                }
                Some("done") => {
                    return Err(StrataError::Conflict {
                        message: format!("graph job {job_id} is already done"),
                        retryable: false,
                    });
                }
                Some(other) => {
                    return Err(StrataError::Conflict {
                        message: format!("graph job {job_id} is {other}, not resumable"),
                        retryable: false,
                    });
                }
            }
        }
        let permit = self
            .hierarchy_slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                StrataError::TooManyRequests(format!(
                    "{} background graph builds are already running; retry when one finishes",
                    self.cfg.hierarchy_concurrency
                ))
            })?;
        let mut tx = self.pool.begin().await?;
        self.check_tenant_jobs(&mut tx, tenant).await?;
        let locked_state: Option<String> = sqlx::query_scalar(
            "SELECT state FROM graph_jobs WHERE id = $1 AND tenant = $2 AND store_id = $3 \
             FOR UPDATE",
        )
        .bind(job_id)
        .bind(tenant.id())
        .bind(store_id)
        .fetch_optional(&mut *tx)
        .await?;
        let Some(locked_state) = locked_state else {
            return Err(StrataError::NotFound(format!("graph job {job_id}")));
        };
        if locked_state != "failed" && locked_state != "interrupted" {
            return Err(StrataError::Conflict {
                message: format!("graph job {job_id} is {locked_state}, not resumable"),
                retryable: false,
            });
        }
        let updated = sqlx::query(
            "UPDATE graph_jobs \
             SET state = 'running', error = NULL, updated_at = now(), heartbeat_at = now() \
             WHERE id = $1 AND tenant = $2 AND store_id = $3 \
               AND state IN ('failed', 'interrupted')",
        )
        .bind(job_id)
        .bind(tenant.id())
        .bind(store_id)
        .execute(&mut *tx)
        .await?
        .rows_affected();
        if updated != 1 {
            return Err(StrataError::Conflict {
                message: format!("graph job {job_id} could not be resumed"),
                retryable: false,
            });
        }
        let row = graph::load_job(&mut tx, tenant, store_id, job_id).await?;
        tx.commit().await?;
        spawn_graph_worker(self.pool.clone(), tenant, job_id, permit);
        tracing::info!(%tenant, %job_id, phase = %row.phase, "graph build resumed");
        Ok(row)
    }
}

fn spawn_graph_worker(
    pool: PgPool,
    tenant: Tenant,
    job: Uuid,
    permit: tokio::sync::OwnedSemaphorePermit,
) {
    let caller = crate::metering::current_caller();
    tokio::spawn(crate::metering::with_caller(caller, async move {
        supervise_graph_job(pool, tenant, job, permit).await;
    }));
}

async fn supervise_graph_job(
    pool: PgPool,
    tenant: Tenant,
    job: Uuid,
    permit: tokio::sync::OwnedSemaphorePermit,
) {
    let beat = {
        let pool = pool.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(GRAPH_BEAT_EVERY);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                if let Err(e) = sqlx::query(
                    "UPDATE graph_jobs SET heartbeat_at = now() WHERE id = $1 AND state = 'running'",
                )
                .bind(job)
                .execute(&pool)
                .await
                {
                    tracing::warn!(%job, error = %e, "graph build heartbeat not stored");
                }
            }
        })
    };
    let work = {
        let pool = pool.clone();
        let caller = crate::metering::current_caller();
        tokio::spawn(crate::metering::with_caller(caller, async move {
            run_graph_job(&pool, tenant, job).await
        }))
    };
    let outcome = work.await;
    beat.abort();
    // Release the process slot before the terminal state is written, so a resume that observes
    // the job failed (or a next build) never races the supervisor's tail for the permit.
    drop(permit);
    let failed = match outcome {
        Ok(Ok(())) => {
            tracing::info!(%tenant, %job, "graph build done");
            None
        }
        Ok(Err(e)) if e.status() == 500 => {
            tracing::error!(%job, error = %e, detail = ?e, "graph build failed");
            Some(INTERNAL_MESSAGE.to_string())
        }
        Ok(Err(e)) => {
            tracing::warn!(%job, error = %e, "graph build failed");
            Some(format!("{}: {e}", e.code()))
        }
        Err(join) => {
            tracing::error!(%job, error = %join, "graph build task panicked");
            Some(INTERNAL_MESSAGE.to_string())
        }
    };
    if let Some(message) = failed
        && let Err(e) = sqlx::query(
            "UPDATE graph_jobs SET state = 'failed', error = $2, updated_at = now() \
             WHERE id = $1 AND state = 'running'",
        )
        .bind(job)
        .bind(message)
        .execute(&pool)
        .await
    {
        tracing::error!(
            %job,
            error = %e,
            "cannot store a graph build's outcome; it reads as interrupted once stale"
        );
    }
}

async fn run_graph_job(pool: &PgPool, tenant: Tenant, job: Uuid) -> Result<()> {
    let row = {
        let mut conn = pool.acquire().await?;
        graph::load_job_by_id(&mut conn, tenant, job).await?
    };
    if row.state != "running" {
        return Err(StrataError::Conflict {
            message: format!("graph job {job} is no longer running"),
            retryable: false,
        });
    }
    match row.phase.as_str() {
        "extract" => {
            extract_documents(pool, tenant, &row).await?;
            let mut conn = pool.acquire().await?;
            graph::set_phase_analyze(&mut conn, job).await?;
            drop(conn);
            analyze_graph(pool, tenant, job).await
        }
        "analyze" => analyze_graph(pool, tenant, job).await,
        other => Err(StrataError::Model(format!(
            "graph job {job} has unknown phase {other}"
        ))),
    }
}

/// Phase 1: walk the subtree's new and changed documents in id order from the job's checkpoint and
/// replace their links and relations, atomically with the checkpoint per batch. A document that
/// changes meanwhile gets nothing written and stays pending for the next job.
async fn extract_documents(pool: &PgPool, tenant: Tenant, job: &GraphJob) -> Result<()> {
    let mut after = job.last_document_id;
    loop {
        let docs =
            graph::next_pending_batch(pool, tenant, job.store_id, EXTRACTOR, after, EXTRACT_BATCH)
                .await?;
        if docs.is_empty() {
            break;
        }
        let doc_ids: Vec<Uuid> = docs.iter().map(|doc| doc.id).collect();
        let texts = graph::document_chunk_texts(pool, &doc_ids).await?;
        let mut batch: Vec<DocumentEntities> = Vec::with_capacity(docs.len());
        let mut doc_relations: Vec<(Uuid, Vec<ExtractedRelation>)> = Vec::with_capacity(docs.len());
        for doc in &docs {
            let body = texts.get(&doc.id).map(String::as_str).unwrap_or("");
            let records = extract_records(doc.title.as_deref(), body, Some(doc.source.as_str()));
            let entities: Vec<EntityInput> = records
                .into_iter()
                .map(|candidate| EntityInput {
                    norm: candidate.norm,
                    name: candidate.name,
                    kind: candidate.kind.to_string(),
                    weight: candidate.weight,
                })
                .collect();
            let entity_weights: Vec<(String, f32)> = entities
                .iter()
                .map(|entity| (entity.norm.clone(), entity.weight))
                .collect();
            let found = relations::extract_relations(doc.title.as_deref(), body, &entity_weights);
            doc_relations.push((doc.id, found));
            batch.push(DocumentEntities {
                document_id: doc.id,
                entities,
            });
            after = Some(doc.id);
        }
        let Some(last_document_id) = after else {
            break;
        };
        let mut tx = begin_within(pool, GRAPH_STATEMENT_LIMIT).await?;
        graph::share_entities(&mut tx, tenant).await?;
        let unchanged = graph::lock_unchanged(&mut tx, &docs).await?;
        batch.retain(|doc| unchanged.contains(&doc.document_id));
        doc_relations.retain(|(document_id, _)| unchanged.contains(document_id));
        let extracted: Vec<Uuid> = batch.iter().map(|doc| doc.document_id).collect();
        graph::replace_document_entities(&mut tx, tenant, &batch).await?;
        let mut norms: Vec<String> = batch
            .iter()
            .flat_map(|doc| doc.entities.iter().map(|entity| entity.norm.clone()))
            .collect();
        norms.sort();
        norms.dedup();
        let entity_ids = graph::entity_ids_by_norm(&mut tx, tenant, &norms).await?;
        let mut resolved: Vec<ResolvedRelation> = Vec::new();
        for (document_id, found) in &doc_relations {
            resolved.extend(relations::resolve_relations(
                *document_id,
                found,
                &entity_ids,
            ));
        }
        relations::replace_relations(&mut tx, tenant, &extracted, &resolved).await?;
        graph::mark_extracted(&mut tx, &extracted, EXTRACTOR).await?;
        let count = i64::try_from(extracted.len()).unwrap_or(i64::MAX);
        graph::advance_extraction_checkpoint(&mut tx, job.id, count, last_document_id).await?;
        tx.commit().await?;
    }
    Ok(())
}

/// Phase 2: remove the entities no document mentions, recompute entity statistics, select the
/// tenant's hub entities, accumulate co-occurrence edges, run Leiden + weighted PageRank and write
/// the analytics back atomically with the job's terminal state.
async fn analyze_graph(pool: &PgPool, tenant: Tenant, job: Uuid) -> Result<()> {
    let ids = {
        let mut tx = begin_within(pool, GRAPH_STATEMENT_LIMIT).await?;
        graph::lock_entities(&mut tx, tenant).await?;
        graph::delete_unmentioned_entities(&mut tx, tenant).await?;
        let ndocs = graph::tenant_document_count(&mut tx, tenant).await?;
        graph::recompute_entity_stats(&mut tx, tenant, ndocs).await?;
        let hub_max = (ndocs / 50).max(50);
        let ids = graph::select_graph_entities(&mut tx, tenant, hub_max).await?;
        tx.commit().await?;
        ids
    };
    let links = if ids.is_empty() {
        Vec::new()
    } else {
        let mut tx = begin_within(pool, GRAPH_STATEMENT_LIMIT).await?;
        graph::load_entity_links(&mut tx, &ids).await?
    };
    let index: HashMap<Uuid, usize> = ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
    let mut edges: HashMap<(usize, usize), f64> = HashMap::new();
    let mut current_doc: Option<Uuid> = None;
    let mut current: Vec<usize> = Vec::new();
    for (document_id, entity_id) in links {
        let Some(&entity) = index.get(&entity_id) else {
            continue;
        };
        if current_doc != Some(document_id) {
            if current_doc.is_some() {
                add_cooccurrence_pairs(&mut current, &mut edges);
            }
            current_doc = Some(document_id);
        }
        if current.len() < MAX_GRAPH_ENTITIES_PER_DOCUMENT && !current.contains(&entity) {
            current.push(entity);
        }
    }
    if current_doc.is_some() {
        add_cooccurrence_pairs(&mut current, &mut edges);
    }

    let n = ids.len();
    let mut graph: UnGraph<(), f32> = UnGraph::new_undirected();
    let mut nodes = Vec::with_capacity(n);
    for _ in 0..n {
        nodes.push(graph.add_node(()));
    }
    for (&(a, b), &weight) in &edges {
        graph.add_edge(nodes[a], nodes[b], weight as f32);
    }
    let mut degrees: Vec<i32> = vec![0; n];
    for edge in graph.edge_references() {
        let u = edge.source().index();
        let v = edge.target().index();
        degrees[u] = degrees[u].saturating_add(1);
        degrees[v] = degrees[v].saturating_add(1);
    }
    let ranks = weighted_page_rank(&graph, PR_DAMPING, PR_MAX_ITERS, PR_TOLERANCE);

    let (communities, communities_total): (Option<Vec<i64>>, i64) =
        if n > 0 && graph.edge_count() > 0 {
            let mut builder = leiden_rs::GraphDataBuilder::new(n);
            for edge in graph.edge_references() {
                builder
                    .add_edge(
                        edge.source().index(),
                        edge.target().index(),
                        f64::from(*edge.weight()),
                    )
                    .map_err(|err| StrataError::Model(format!("leiden edge rejected: {err}")))?;
            }
            let data = builder
                .build()
                .map_err(|err| StrataError::Model(format!("leiden graph invalid: {err}")))?;
            let config = leiden_rs::LeidenConfig {
                seed: Some(LEIDEN_SEED),
                max_iterations: 100,
                resolution: 1.0,
                quality: leiden_rs::QualityType::Modularity,
                ..Default::default()
            };
            let output = leiden_rs::Leiden::new(config)
                .run(&data)
                .map_err(|err| StrataError::Model(format!("leiden failed: {err}")))?;
            let membership: Vec<i64> = output
                .partition
                .as_slice()
                .iter()
                .map(|&community| i64::try_from(community).unwrap_or(i64::MAX))
                .collect();
            let count = i64::try_from(output.partition.num_communities()).unwrap_or(i64::MAX);
            (Some(membership), count)
        } else {
            (None, 0)
        };

    let entities_total = {
        let mut conn = pool.acquire().await?;
        graph::count_tenant_entities(&mut conn, tenant).await?
    };
    let edges_total = i64::try_from(edges.len()).unwrap_or(i64::MAX);
    let mut tx = begin_within(pool, GRAPH_STATEMENT_LIMIT).await?;
    graph::lock_entities(&mut tx, tenant).await?;
    graph::reset_entity_analytics(&mut tx, tenant).await?;
    if n > 0 {
        graph::update_entity_analytics(
            &mut tx,
            tenant,
            &ids,
            communities.as_deref(),
            &degrees,
            &ranks,
        )
        .await?;
    }
    graph::finish_graph_job(&mut tx, job, entities_total, edges_total, communities_total).await?;
    tx.commit().await?;
    Ok(())
}

fn add_cooccurrence_pairs(current: &mut Vec<usize>, edges: &mut HashMap<(usize, usize), f64>) {
    for (i, &left) in current.iter().enumerate() {
        for &right in &current[i + 1..] {
            let a = left.min(right);
            let b = left.max(right);
            if a == b {
                continue;
            }
            if let Some(weight) = edges.get_mut(&(a, b)) {
                *weight += 1.0;
            } else if edges.len() < MAX_GRAPH_EDGES {
                edges.insert((a, b), 1.0);
            }
        }
    }
    current.clear();
}

/// Damped power iteration over the undirected weighted adjacency matrix. Dangling nodes spread
/// their rank uniformly; the rank vector sums to 1.
fn weighted_page_rank(
    graph: &UnGraph<(), f32>,
    damping: f64,
    max_iters: usize,
    tolerance: f64,
) -> Vec<f32> {
    let n = graph.node_count();
    if n == 0 {
        return Vec::new();
    }
    let mut weighted_degree = vec![0.0_f64; n];
    for edge in graph.edge_references() {
        let weight = f64::from(*edge.weight());
        weighted_degree[edge.source().index()] += weight;
        weighted_degree[edge.target().index()] += weight;
    }
    let n_f = n as f64;
    let mut rank = vec![1.0 / n_f; n];
    for _ in 0..max_iters {
        let dangling: f64 = rank
            .iter()
            .enumerate()
            .filter(|(i, _)| weighted_degree[*i] == 0.0)
            .map(|(_, value)| *value)
            .sum();
        let base = (1.0 - damping) / n_f + damping * dangling / n_f;
        let mut next = vec![base; n];
        for edge in graph.edge_references() {
            let u = edge.source().index();
            let v = edge.target().index();
            let weight = f64::from(*edge.weight());
            if weighted_degree[u] > 0.0 {
                next[v] += damping * weight * rank[u] / weighted_degree[u];
            }
            if weighted_degree[v] > 0.0 {
                next[u] += damping * weight * rank[v] / weighted_degree[v];
            }
        }
        let delta = next
            .iter()
            .zip(rank.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        rank = next;
        if delta < tolerance {
            break;
        }
    }
    rank.into_iter().map(|value| value as f32).collect()
}

// --- deterministic entity extraction ---------------------------------------------------------

const TITLE_WEIGHT: f32 = 2.0;
const IDENTIFIER_WEIGHT: f32 = 2.0;
const PHRASE_BASE_WEIGHT: f32 = 1.0;
const PHRASE_COUNT_WEIGHT: f32 = 0.2;
const PHRASE_COUNT_CAP: usize = 5;
const MIN_TITLE_CHARS: usize = 3;
const MAX_TITLE_CHARS: usize = 200;
const MIN_IDENTIFIER_CHARS: usize = 3;
const MAX_IDENTIFIER_CHARS: usize = 80;

const FILENAME_EXTENSIONS: &[&str] = &[".md", ".txt", ".pdf", ".docx", ".csv", ".json", ".html"];

const GENERIC_TITLES: &[&str] = &[
    "untitled",
    "untitled document",
    "document",
    "readme",
    "index",
    "notes",
    "note",
    "file",
    "test",
    "draft",
    "todo",
    "new document",
    "blank",
    "page",
    "sample",
    "example",
    "contents",
    "table of contents",
    "default",
    "unknown",
];

const STOPWORDS: &[&str] = &[
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been",
    "before", "being", "between", "both", "but", "by", "can", "could", "d", "did", "do", "does",
    "during", "each", "few", "for", "from", "had", "has", "have", "he", "her", "here", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "ll", "m", "may", "might", "more",
    "most", "must", "my", "no", "not", "of", "on", "only", "or", "other", "our", "over", "re", "s",
    "shall", "she", "should", "so", "some", "such", "t", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "very",
    "was", "ve", "we", "were", "what", "when", "where", "which", "who", "whom", "why", "will",
    "with", "within", "without", "would", "you", "your",
];

#[derive(Debug, Clone)]
struct EntityCandidate {
    norm: String,
    name: String,
    kind: &'static str,
    weight: f32,
    priority: u8,
}

fn is_stopword(word: &str) -> bool {
    let lower = word.to_lowercase();
    STOPWORDS.contains(&lower.as_str())
}

/// Lowercases, collapses whitespace and trims punctuation (keeping a leading `#` for `#123`
/// identifiers).
fn normalize_entity(text: &str) -> String {
    let lower = text.to_lowercase();
    let collapsed = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_start_matches(|c: char| !c.is_alphanumeric() && c != '#');
    let trimmed = trimmed.trim_end_matches(|c: char| !c.is_alphanumeric());
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_trailing_parenthetical(title: &str) -> &str {
    let trimmed = title.trim();
    if !trimmed.ends_with(')') {
        return trimmed;
    }
    let Some(open) = trimmed.rfind('(') else {
        return trimmed;
    };
    let inside = &trimmed[open + 1..trimmed.len() - 1];
    if open == 0 || inside.contains('(') || inside.contains(')') {
        return trimmed;
    }
    trimmed[..open].trim_end()
}

fn push_candidate(map: &mut HashMap<String, EntityCandidate>, candidate: EntityCandidate) {
    let replace = match map.get(&candidate.norm) {
        None => true,
        Some(existing) => {
            candidate.weight > existing.weight
                || (candidate.weight == existing.weight && candidate.priority < existing.priority)
        }
    };
    if replace {
        map.insert(candidate.norm.clone(), candidate);
    }
}

fn title_candidate(title: &str) -> Option<EntityCandidate> {
    let stripped = strip_trailing_parenthetical(title);
    if stripped.trim().is_empty() {
        return None;
    }
    let display = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    if display.contains('/') || display.contains('\\') {
        return None;
    }
    let lower = display.to_lowercase();
    if FILENAME_EXTENSIONS.iter().any(|ext| lower.ends_with(ext)) {
        return None;
    }
    let norm = normalize_entity(&display);
    let len = norm.chars().count();
    if !(MIN_TITLE_CHARS..=MAX_TITLE_CHARS).contains(&len) {
        return None;
    }
    if !norm.chars().any(|c| c.is_alphabetic()) {
        return None;
    }
    if GENERIC_TITLES.contains(&norm.as_str()) {
        return None;
    }
    Some(EntityCandidate {
        norm,
        name: display,
        kind: "title",
        weight: TITLE_WEIGHT,
        priority: 0,
    })
}

fn scan_identifier_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || matches!(c, '@' | '.' | '_' | '-' | '+' | '#') {
            current.push(c);
        } else {
            flush_identifier_token(&mut current, &mut tokens);
        }
    }
    flush_identifier_token(&mut current, &mut tokens);
    tokens
}

fn flush_identifier_token(current: &mut String, tokens: &mut Vec<String>) {
    let token = {
        let trimmed = current.trim_start_matches(|c: char| !c.is_alphanumeric() && c != '#');
        let trimmed = trimmed.trim_end_matches(|c: char| !c.is_alphanumeric());
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_lowercase())
        }
    };
    current.clear();
    if let Some(token) = token {
        tokens.push(token);
    }
}

fn identifier_candidates(text: &str, map: &mut HashMap<String, EntityCandidate>) {
    for token in scan_identifier_tokens(text) {
        let has_letter = token.chars().any(|c| c.is_alphabetic());
        let has_digit = token.chars().any(|c| c.is_ascii_digit());
        let hash_digits = token.starts_with('#')
            && token.len() > 1
            && token[1..].chars().all(|c| c.is_ascii_digit());
        let email_like = token.contains('@') && token.contains('.') && has_letter;
        if !((has_letter && has_digit) || hash_digits || email_like) {
            continue;
        }
        let norm = normalize_entity(&token);
        let len = norm.chars().count();
        if !(MIN_IDENTIFIER_CHARS..=MAX_IDENTIFIER_CHARS).contains(&len) {
            continue;
        }
        let name = norm.clone();
        push_candidate(
            map,
            EntityCandidate {
                norm,
                name,
                kind: "identifier",
                weight: IDENTIFIER_WEIGHT,
                priority: 1,
            },
        );
    }
}

struct WordSpan {
    word: String,
    start: usize,
    end: usize,
}

fn capitalize_word(word: &str) -> bool {
    word.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

fn record_noun_run(
    run: &[usize],
    words: &[WordSpan],
    phrases: &mut HashMap<String, (String, usize)>,
) {
    let mut start = 0;
    while start < run.len() && is_stopword(&words[run[start]].word) {
        start += 1;
    }
    let slice = &run[start..];
    if slice.len() <= 1 {
        return;
    }
    let take = slice.len().min(4);
    let display = slice[..take]
        .iter()
        .map(|&index| words[index].word.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let norm = normalize_entity(&display);
    let len = norm.chars().count();
    if !(2..=MAX_TITLE_CHARS).contains(&len) || !norm.chars().any(|c| c.is_alphabetic()) {
        return;
    }
    match phrases.entry(norm) {
        std::collections::hash_map::Entry::Occupied(mut entry) => {
            entry.get_mut().1 += 1;
        }
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert((display, 1));
        }
    }
}

fn proper_noun_candidates(text: &str, map: &mut HashMap<String, EntityCandidate>) {
    let mut words: Vec<WordSpan> = Vec::new();
    let mut current = String::new();
    let mut start = 0_usize;
    for (index, c) in text.char_indices() {
        if c.is_alphabetic() {
            if current.is_empty() {
                start = index;
            }
            current.push(c);
        } else if !current.is_empty() {
            words.push(WordSpan {
                word: std::mem::take(&mut current),
                start,
                end: index,
            });
        }
    }
    if !current.is_empty() {
        words.push(WordSpan {
            word: current,
            start,
            end: text.len(),
        });
    }
    let mut single_counts: HashMap<String, usize> = HashMap::new();
    let mut single_display: HashMap<String, String> = HashMap::new();
    for span in &words {
        if capitalize_word(&span.word) {
            let norm = normalize_entity(&span.word);
            if norm.chars().count() >= 2
                && norm.chars().any(|c| c.is_alphabetic())
                && !is_stopword(&norm)
            {
                *single_counts.entry(norm.clone()).or_insert(0) += 1;
                single_display
                    .entry(norm)
                    .or_insert_with(|| span.word.clone());
            }
        }
    }
    let mut phrases: HashMap<String, (String, usize)> = HashMap::new();
    let mut run: Vec<usize> = Vec::new();
    for (index, span) in words.iter().enumerate() {
        if !capitalize_word(&span.word) {
            if !run.is_empty() {
                record_noun_run(&run, &words, &mut phrases);
                run.clear();
            }
            continue;
        }
        if let Some(&last_index) = run.last() {
            let gap = &text[words[last_index].end..span.start];
            if gap.is_empty() || !gap.chars().all(char::is_whitespace) {
                record_noun_run(&run, &words, &mut phrases);
                run.clear();
            }
        }
        run.push(index);
    }
    if !run.is_empty() {
        record_noun_run(&run, &words, &mut phrases);
    }
    for (norm, count) in single_counts {
        if count >= 2 {
            let display = single_display.remove(&norm).unwrap_or_else(|| norm.clone());
            let weight =
                PHRASE_BASE_WEIGHT + PHRASE_COUNT_WEIGHT * (count.min(PHRASE_COUNT_CAP) as f32);
            push_candidate(
                map,
                EntityCandidate {
                    norm,
                    name: display,
                    kind: "term",
                    weight,
                    priority: 2,
                },
            );
        }
    }
    for (norm, (display, count)) in phrases {
        let weight =
            PHRASE_BASE_WEIGHT + PHRASE_COUNT_WEIGHT * (count.min(PHRASE_COUNT_CAP) as f32);
        push_candidate(
            map,
            EntityCandidate {
                norm,
                name: display,
                kind: "term",
                weight,
                priority: 2,
            },
        );
    }
}

fn extract_records(title: Option<&str>, text: &str, source: Option<&str>) -> Vec<EntityCandidate> {
    let mut map: HashMap<String, EntityCandidate> = HashMap::new();
    if let Some(title) = title
        && let Some(candidate) = title_candidate(title)
    {
        push_candidate(&mut map, candidate);
    }
    let mut identifier_text = String::new();
    if let Some(title) = title {
        identifier_text.push_str(title);
        identifier_text.push(' ');
    }
    identifier_text.push_str(text);
    if let Some(source) = source {
        identifier_text.push(' ');
        identifier_text.push_str(source);
    }
    identifier_candidates(&identifier_text, &mut map);
    let mut noun_text = String::new();
    if let Some(title) = title {
        noun_text.push_str(title);
        noun_text.push(' ');
    }
    noun_text.push_str(text);
    proper_noun_candidates(&noun_text, &mut map);
    let mut records: Vec<EntityCandidate> = map.into_values().collect();
    records.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| a.norm.cmp(&b.norm))
    });
    records.truncate(MAX_ENTITIES_PER_DOCUMENT);
    records
}
