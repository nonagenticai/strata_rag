//! Knowledge-graph storage (migrations 0034 and 0063): tenant-scoped entities, document -> entity
//! links, which documents they are current for, and the resumable graph build job. The extraction,
//! statistics and analytics logic lives in `crate::graph`; this module owns the SQL.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::Serialize;
use sqlx::postgres::PgRow;
use sqlx::types::chrono::{DateTime, Utc};
use sqlx::{PgConnection, PgPool, Row};
use uuid::Uuid;

use crate::error::{Result, StrataError};
use crate::graph::GraphJob;
use crate::tenant::Tenant;

const JOB_COLS: &str = "id, store_id, state, phase, documents_total, documents_done, \
                        last_document_id, entities_total, edges_total, communities_total, error, \
                        heartbeat_at, created_at, updated_at";

fn rfc3339(t: DateTime<Utc>) -> String {
    t.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()
}

/// A document's extraction inputs: its id, `title`, `source` and the hash of its text. A change to
/// any of the last three makes the trigger of migration 0063 drop what was extracted.
#[derive(Debug, Clone)]
pub struct DocSource {
    pub id: Uuid,
    pub title: Option<String>,
    pub source: String,
    pub content_hash: Vec<u8>,
}

/// One extracted entity of one document: its normalised key, display name, kind and weight.
#[derive(Debug, Clone)]
pub struct EntityInput {
    pub norm: String,
    pub name: String,
    pub kind: String,
    pub weight: f32,
}

/// One document's extracted entities.
#[derive(Debug, Clone)]
pub struct DocumentEntities {
    pub document_id: Uuid,
    pub entities: Vec<EntityInput>,
}

/// One persisted typed relation edge joined with its endpoint entity names. `source` -> `target`
/// carries the direction.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RelationFact {
    pub source_id: Uuid,
    pub target_id: Uuid,
    pub source: String,
    pub target: String,
    pub relation: String,
    pub strength: f32,
}

fn job_from_row(row: &PgRow) -> Result<GraphJob> {
    let heartbeat_at: Option<DateTime<Utc>> = row.try_get("heartbeat_at")?;
    let created_at: DateTime<Utc> = row.try_get("created_at")?;
    let updated_at: DateTime<Utc> = row.try_get("updated_at")?;
    Ok(GraphJob {
        id: row.try_get("id")?,
        store_id: row.try_get("store_id")?,
        state: row.try_get("state")?,
        phase: row.try_get("phase")?,
        documents_total: row.try_get("documents_total")?,
        documents_done: row.try_get("documents_done")?,
        last_document_id: row.try_get("last_document_id")?,
        entities_total: row.try_get("entities_total")?,
        edges_total: row.try_get("edges_total")?,
        communities_total: row.try_get("communities_total")?,
        error: row.try_get("error")?,
        heartbeat_at: heartbeat_at.map(rfc3339),
        created_at: rfc3339(created_at),
        updated_at: rfc3339(updated_at),
    })
}

/// `tenant`'s graph job `job` of `store_id`; another tenant's, store's or a missing one is
/// `NotFound`.
pub async fn load_job(
    conn: &mut PgConnection,
    tenant: Tenant,
    store_id: Uuid,
    job: Uuid,
) -> Result<GraphJob> {
    let row = sqlx::query(sqlx::AssertSqlSafe(format!(
        "SELECT {JOB_COLS} FROM graph_jobs WHERE id = $1 AND tenant = $2 AND store_id = $3"
    )))
    .bind(job)
    .bind(tenant.id())
    .bind(store_id)
    .fetch_optional(&mut *conn)
    .await?
    .ok_or_else(|| StrataError::NotFound(format!("graph job {job}")))?;
    job_from_row(&row)
}

/// `tenant`'s graph job `job`, keyed by id alone (the background worker).
pub async fn load_job_by_id(
    conn: &mut PgConnection,
    tenant: Tenant,
    job: Uuid,
) -> Result<GraphJob> {
    let row = sqlx::query(sqlx::AssertSqlSafe(format!(
        "SELECT {JOB_COLS} FROM graph_jobs WHERE id = $1 AND tenant = $2"
    )))
    .bind(job)
    .bind(tenant.id())
    .fetch_optional(&mut *conn)
    .await?
    .ok_or_else(|| StrataError::NotFound(format!("graph job {job}")))?;
    job_from_row(&row)
}

/// Rewrites a stale `running` job of `store_id`/`job` that belongs to `tenant` to `interrupted`.
pub async fn mark_stale_job(
    conn: &mut PgConnection,
    tenant: Tenant,
    store_id: Uuid,
    job: Uuid,
    stale_secs: f64,
    message: &str,
) -> Result<u64> {
    let done = sqlx::query(
        "UPDATE graph_jobs SET state = 'interrupted', error = $5, updated_at = now() \
         WHERE id = $1 AND tenant = $2 AND store_id = $3 AND state = 'running' \
           AND (heartbeat_at IS NULL OR heartbeat_at < now() - make_interval(secs => $4))",
    )
    .bind(job)
    .bind(tenant.id())
    .bind(store_id)
    .bind(stale_secs)
    .bind(message)
    .execute(&mut *conn)
    .await?
    .rows_affected();
    Ok(done)
}

/// Rewrites every stale `running` job of `tenant`'s `store_id` to `interrupted`, so a dead
/// process's job does not keep the one-running-per-store index blocked.
pub async fn mark_stale_running_for_store(
    conn: &mut PgConnection,
    tenant: Tenant,
    store_id: Uuid,
    stale_secs: f64,
    message: &str,
) -> Result<u64> {
    let done = sqlx::query(
        "UPDATE graph_jobs SET state = 'interrupted', error = $3, updated_at = now() \
         WHERE tenant = $1 AND store_id = $2 AND state = 'running' \
           AND (heartbeat_at IS NULL OR heartbeat_at < now() - make_interval(secs => $4))",
    )
    .bind(tenant.id())
    .bind(store_id)
    .bind(message)
    .bind(stale_secs)
    .execute(&mut *conn)
    .await?
    .rows_affected();
    Ok(done)
}

/// Documents in `store_id`'s subtree (the store itself and every descendant of `tenant`) that
/// `extractor` has not extracted since their last change.
pub async fn pending_document_count(
    conn: &mut PgConnection,
    tenant: Tenant,
    store_id: Uuid,
    extractor: i32,
) -> Result<i64> {
    let count: i64 = sqlx::query_scalar(
        "WITH RECURSIVE sub (id, depth) AS ( \
             SELECT id, 0 FROM stores WHERE id = $1 AND tenant = $2 \
             UNION ALL \
             SELECT s.id, sub.depth + 1 FROM stores s JOIN sub ON s.parent_id = sub.id \
             WHERE s.tenant = $2 AND sub.depth < 10000 \
         ) \
         SELECT count(*) FROM documents d JOIN sub ON d.store_id = sub.id \
         WHERE NOT EXISTS (SELECT 1 FROM graph_documents g \
                           WHERE g.document_id = d.id AND g.extractor = $3)",
    )
    .bind(store_id)
    .bind(tenant.id())
    .bind(extractor)
    .fetch_one(&mut *conn)
    .await?;
    Ok(count)
}

/// The next batch of the documents `pending_document_count` counts, ordered by `documents.id`
/// ascending and strictly after `after` (the job's checkpoint).
pub async fn next_pending_batch(
    pool: &PgPool,
    tenant: Tenant,
    store_id: Uuid,
    extractor: i32,
    after: Option<Uuid>,
    limit: i64,
) -> Result<Vec<DocSource>> {
    let rows: Vec<(Uuid, Option<String>, String, Vec<u8>)> = sqlx::query_as(
        "WITH RECURSIVE sub (id, depth) AS ( \
             SELECT id, 0 FROM stores WHERE id = $1 AND tenant = $2 \
             UNION ALL \
             SELECT s.id, sub.depth + 1 FROM stores s JOIN sub ON s.parent_id = sub.id \
             WHERE s.tenant = $2 AND sub.depth < 10000 \
         ) \
         SELECT d.id, d.title, d.source, d.content_hash \
         FROM documents d JOIN sub ON d.store_id = sub.id \
         WHERE ($3::uuid IS NULL OR d.id > $3) \
           AND NOT EXISTS (SELECT 1 FROM graph_documents g \
                           WHERE g.document_id = d.id AND g.extractor = $5) \
         ORDER BY d.id LIMIT $4",
    )
    .bind(store_id)
    .bind(tenant.id())
    .bind(after)
    .bind(limit)
    .bind(extractor)
    .fetch_all(pool)
    .await?;
    Ok(rows
        .into_iter()
        .map(|(id, title, source, content_hash)| DocSource {
            id,
            title,
            source,
            content_hash,
        })
        .collect())
}

/// The concatenated chunk text per document (chunk `ord` order, newline between chunks); a
/// document with no chunks is absent from the map.
pub async fn document_chunk_texts(
    pool: &PgPool,
    document_ids: &[Uuid],
) -> Result<HashMap<Uuid, String>> {
    if document_ids.is_empty() {
        return Ok(HashMap::new());
    }
    let rows: Vec<(Uuid, String)> = sqlx::query_as(
        "SELECT document_id, string_agg(text, chr(10) ORDER BY ord) \
         FROM chunks WHERE document_id = ANY($1) GROUP BY document_id",
    )
    .bind(document_ids)
    .fetch_all(pool)
    .await?;
    Ok(rows.into_iter().collect())
}

/// Keeps `tenant`'s entities in place for the rest of the transaction, so that a link can be
/// written to one that no document had until now. `lock_entities` waits for it.
pub async fn share_entities(conn: &mut PgConnection, tenant: Tenant) -> Result<()> {
    sqlx::query("SELECT pg_advisory_xact_lock_shared(hashtextextended($1::text, 8))")
        .bind(tenant.id().to_string())
        .execute(&mut *conn)
        .await?;
    Ok(())
}

/// Makes this transaction the only one that adds links to `tenant`'s entities, removes entities or
/// writes their statistics. Document writes do not wait for it.
pub async fn lock_entities(conn: &mut PgConnection, tenant: Tenant) -> Result<()> {
    sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1::text, 8))")
        .bind(tenant.id().to_string())
        .execute(&mut *conn)
        .await?;
    Ok(())
}

/// Locks `docs` against a change for the rest of the transaction and returns the ids of those that
/// are still as they were read. The text is read and extracted without a lock, so a document may
/// have been replaced or deleted since, and links of its old text must not be written.
///
/// A document that another transaction holds is left out too, not waited for: a delete or a move of
/// many documents locks them in its own order, and waiting for one while holding others could
/// deadlock with it.
pub async fn lock_unchanged(conn: &mut PgConnection, docs: &[DocSource]) -> Result<HashSet<Uuid>> {
    let ids: Vec<Uuid> = docs.iter().map(|doc| doc.id).collect();
    let rows: Vec<(Uuid, Option<String>, String, Vec<u8>)> = sqlx::query_as(
        "SELECT id, title, source, content_hash FROM documents WHERE id = ANY($1) \
         FOR NO KEY UPDATE SKIP LOCKED",
    )
    .bind(&ids)
    .fetch_all(&mut *conn)
    .await?;
    let read: HashMap<Uuid, &DocSource> = docs.iter().map(|doc| (doc.id, doc)).collect();
    Ok(rows
        .into_iter()
        .filter(|(id, title, source, content_hash)| {
            read.get(id).is_some_and(|doc| {
                doc.title == *title && doc.source == *source && doc.content_hash == *content_hash
            })
        })
        .map(|(id, ..)| id)
        .collect())
}

/// Records that the links of `document_ids` are what `extractor` finds in their current text.
pub async fn mark_extracted(
    conn: &mut PgConnection,
    document_ids: &[Uuid],
    extractor: i32,
) -> Result<()> {
    sqlx::query(
        "INSERT INTO graph_documents (document_id, extractor) \
         SELECT u.document_id, $2 FROM unnest($1::uuid[]) AS u(document_id) \
         ON CONFLICT (document_id) DO UPDATE SET extractor = EXCLUDED.extractor",
    )
    .bind(document_ids)
    .bind(extractor)
    .execute(&mut *conn)
    .await?;
    Ok(())
}

/// Removes `tenant`'s entities that no document mentions any more. The caller holds
/// `lock_entities`: the links of an extraction that is about to commit are not visible here.
pub async fn delete_unmentioned_entities(conn: &mut PgConnection, tenant: Tenant) -> Result<u64> {
    let deleted = sqlx::query(
        "DELETE FROM entities e WHERE e.tenant = $1 \
           AND NOT EXISTS (SELECT 1 FROM document_entities de WHERE de.entity_id = e.id)",
    )
    .bind(tenant.id())
    .execute(&mut *conn)
    .await?
    .rows_affected();
    Ok(deleted)
}

/// Makes `docs`' links exactly the given entities: removes the links they have, upserts the
/// entities (`ON CONFLICT (tenant, norm) DO NOTHING`), reads their ids back and inserts the new
/// links with batched `unnest` arrays, all on the caller's transaction. The caller holds
/// `share_entities` and the documents' locks.
pub async fn replace_document_entities(
    conn: &mut PgConnection,
    tenant: Tenant,
    docs: &[DocumentEntities],
) -> Result<()> {
    let replaced: Vec<Uuid> = docs.iter().map(|doc| doc.document_id).collect();
    sqlx::query("DELETE FROM document_entities WHERE document_id = ANY($1)")
        .bind(&replaced)
        .execute(&mut *conn)
        .await?;
    let mut unique: BTreeMap<&str, (&str, &str)> = BTreeMap::new();
    for doc in docs {
        for entity in &doc.entities {
            unique
                .entry(entity.norm.as_str())
                .or_insert((entity.name.as_str(), entity.kind.as_str()));
        }
    }
    if unique.is_empty() {
        return Ok(());
    }
    let norms: Vec<String> = unique.keys().map(|norm| (*norm).to_string()).collect();
    let names: Vec<String> = unique
        .values()
        .map(|(name, _)| (*name).to_string())
        .collect();
    let kinds: Vec<String> = unique
        .values()
        .map(|(_, kind)| (*kind).to_string())
        .collect();
    sqlx::query(
        "INSERT INTO entities (tenant, norm, name, kind) \
         SELECT $1, u.norm, u.name, u.kind \
         FROM unnest($2::text[], $3::text[], $4::text[]) AS u(norm, name, kind) \
         ON CONFLICT (tenant, norm) DO NOTHING",
    )
    .bind(tenant.id())
    .bind(&norms)
    .bind(&names)
    .bind(&kinds)
    .execute(&mut *conn)
    .await?;
    let rows: Vec<(String, Uuid)> =
        sqlx::query_as("SELECT norm, id FROM entities WHERE tenant = $1 AND norm = ANY($2)")
            .bind(tenant.id())
            .bind(&norms)
            .fetch_all(&mut *conn)
            .await?;
    let ids: HashMap<String, Uuid> = rows.into_iter().collect();
    let mut document_ids: Vec<Uuid> = Vec::new();
    let mut entity_ids: Vec<Uuid> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    for doc in docs {
        for entity in &doc.entities {
            if let Some(entity_id) = ids.get(&entity.norm) {
                document_ids.push(doc.document_id);
                entity_ids.push(*entity_id);
                weights.push(entity.weight);
            }
        }
    }
    if document_ids.is_empty() {
        return Ok(());
    }
    sqlx::query(
        "INSERT INTO document_entities (document_id, entity_id, weight) \
         SELECT u.document_id, u.entity_id, u.weight \
         FROM unnest($1::uuid[], $2::uuid[], $3::real[]) \
           AS u(document_id, entity_id, weight) \
         ON CONFLICT (document_id, entity_id) DO NOTHING",
    )
    .bind(&document_ids)
    .bind(&entity_ids)
    .bind(&weights)
    .execute(&mut *conn)
    .await?;
    Ok(())
}

/// Advances a running job's extraction checkpoint by `extracted` documents and `last_document_id`.
pub async fn advance_extraction_checkpoint(
    conn: &mut PgConnection,
    job: Uuid,
    extracted: i64,
    last_document_id: Uuid,
) -> Result<()> {
    let updated = sqlx::query(
        "UPDATE graph_jobs \
         SET documents_done = documents_done + $2, last_document_id = $3, \
             updated_at = now(), heartbeat_at = now() \
         WHERE id = $1 AND state = 'running'",
    )
    .bind(job)
    .bind(extracted)
    .bind(last_document_id)
    .execute(&mut *conn)
    .await?
    .rows_affected();
    if updated != 1 {
        return Err(StrataError::Conflict {
            message: format!("graph job {job} is no longer running"),
            retryable: false,
        });
    }
    Ok(())
}

/// Moves a running job from the `extract` phase to `analyze`.
pub async fn set_phase_analyze(conn: &mut PgConnection, job: Uuid) -> Result<()> {
    let updated = sqlx::query(
        "UPDATE graph_jobs SET phase = 'analyze', updated_at = now(), heartbeat_at = now() \
         WHERE id = $1 AND state = 'running'",
    )
    .bind(job)
    .execute(&mut *conn)
    .await?
    .rows_affected();
    if updated != 1 {
        return Err(StrataError::Conflict {
            message: format!("graph job {job} is no longer running"),
            retryable: false,
        });
    }
    Ok(())
}

/// The number of documents `tenant` holds across all its stores.
pub async fn tenant_document_count(conn: &mut PgConnection, tenant: Tenant) -> Result<i64> {
    let count: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM documents d JOIN stores s ON s.id = d.store_id \
         WHERE s.tenant = $1",
    )
    .bind(tenant.id())
    .fetch_one(&mut *conn)
    .await?;
    Ok(count)
}

/// Recomputes every entity of `tenant`: `doc_freq` from `document_entities` and
/// `idf = ln(GREATEST(ndocs, 2) / doc_freq)` (0 for an entity with no documents).
pub async fn recompute_entity_stats(
    conn: &mut PgConnection,
    tenant: Tenant,
    ndocs: i64,
) -> Result<()> {
    sqlx::query(
        "UPDATE entities e \
         SET doc_freq = c.df, \
             idf = CASE WHEN c.df > 0 \
                   THEN (ln(GREATEST($2::bigint, 2)::double precision \
                             / c.df::double precision))::real \
                   ELSE 0::real END \
         FROM ( \
             SELECT e2.id AS entity_id, count(de.document_id)::bigint AS df \
             FROM entities e2 \
             LEFT JOIN document_entities de ON de.entity_id = e2.id \
             WHERE e2.tenant = $1 \
             GROUP BY e2.id \
         ) c \
         WHERE e.id = c.entity_id AND e.tenant = $1",
    )
    .bind(tenant.id())
    .bind(ndocs)
    .execute(&mut *conn)
    .await?;
    Ok(())
}

/// Up to 50,000 entities of `tenant` with `doc_freq` between 2 and `hub_max`, ordered by
/// `doc_freq DESC, id`.
pub async fn select_graph_entities(
    conn: &mut PgConnection,
    tenant: Tenant,
    hub_max: i64,
) -> Result<Vec<Uuid>> {
    let ids: Vec<Uuid> = sqlx::query_scalar(
        "SELECT id FROM entities \
         WHERE tenant = $1 AND doc_freq BETWEEN 2 AND $2 \
         ORDER BY doc_freq DESC, id LIMIT 50000",
    )
    .bind(tenant.id())
    .bind(hub_max)
    .fetch_all(&mut *conn)
    .await?;
    Ok(ids)
}

/// Document -> entity links of `entity_ids`, ordered by `document_id` then `entity_id`.
pub async fn load_entity_links(
    conn: &mut PgConnection,
    entity_ids: &[Uuid],
) -> Result<Vec<(Uuid, Uuid)>> {
    if entity_ids.is_empty() {
        return Ok(Vec::new());
    }
    let rows: Vec<(Uuid, Uuid)> = sqlx::query_as(
        "SELECT document_id, entity_id FROM document_entities \
         WHERE entity_id = ANY($1) ORDER BY document_id, entity_id",
    )
    .bind(entity_ids)
    .fetch_all(&mut *conn)
    .await?;
    Ok(rows)
}

/// Clears the analytics columns of every entity of `tenant` before a fresh analysis writes the
/// selected graph's values back.
pub async fn reset_entity_analytics(conn: &mut PgConnection, tenant: Tenant) -> Result<()> {
    sqlx::query(
        "UPDATE entities SET community_id = NULL, degree = NULL, pagerank = NULL \
         WHERE tenant = $1 \
           AND (community_id IS NOT NULL OR degree IS NOT NULL OR pagerank IS NOT NULL)",
    )
    .bind(tenant.id())
    .execute(&mut *conn)
    .await?;
    Ok(())
}

/// Writes `community_id`, `degree` and `pagerank` back for the selected entities in batched
/// `unnest` updates. `communities` is `None` when Leiden was skipped (no edges): the reset has
/// already left `community_id` NULL.
pub async fn update_entity_analytics(
    conn: &mut PgConnection,
    tenant: Tenant,
    ids: &[Uuid],
    communities: Option<&[i64]>,
    degrees: &[i32],
    ranks: &[f32],
) -> Result<()> {
    const BATCH: usize = 1000;
    let total = ids.len();
    for start in (0..total).step_by(BATCH) {
        let end = (start + BATCH).min(total);
        let chunk_ids = &ids[start..end];
        let chunk_degrees = &degrees[start..end];
        let chunk_ranks = &ranks[start..end];
        match communities {
            Some(all) => {
                let chunk_communities = &all[start..end];
                sqlx::query(
                    "UPDATE entities e \
                     SET community_id = u.community_id, degree = u.degree, pagerank = u.pagerank \
                     FROM unnest($2::uuid[], $3::bigint[], $4::int4[], $5::real[]) \
                       AS u(id, community_id, degree, pagerank) \
                     WHERE e.id = u.id AND e.tenant = $1",
                )
                .bind(tenant.id())
                .bind(chunk_ids)
                .bind(chunk_communities)
                .bind(chunk_degrees)
                .bind(chunk_ranks)
                .execute(&mut *conn)
                .await?;
            }
            None => {
                sqlx::query(
                    "UPDATE entities e \
                     SET degree = u.degree, pagerank = u.pagerank \
                     FROM unnest($2::uuid[], $3::int4[], $4::real[]) \
                       AS u(id, degree, pagerank) \
                     WHERE e.id = u.id AND e.tenant = $1",
                )
                .bind(tenant.id())
                .bind(chunk_ids)
                .bind(chunk_degrees)
                .bind(chunk_ranks)
                .execute(&mut *conn)
                .await?;
            }
        }
    }
    Ok(())
}

/// `tenant`'s entity count that is linked to at least one document (`doc_freq > 0`).
pub async fn count_tenant_entities(conn: &mut PgConnection, tenant: Tenant) -> Result<i64> {
    let count: i64 =
        sqlx::query_scalar("SELECT count(*) FROM entities WHERE tenant = $1 AND doc_freq > 0")
            .bind(tenant.id())
            .fetch_one(&mut *conn)
            .await?;
    Ok(count)
}

/// Marks a running job `done` with its final analytics totals.
pub async fn finish_graph_job(
    conn: &mut PgConnection,
    job: Uuid,
    entities_total: i64,
    edges_total: i64,
    communities_total: i64,
) -> Result<()> {
    let updated = sqlx::query(
        "UPDATE graph_jobs \
         SET state = 'done', phase = 'done', entities_total = $2, edges_total = $3, \
             communities_total = $4, error = NULL, updated_at = now(), heartbeat_at = now() \
         WHERE id = $1 AND state = 'running'",
    )
    .bind(job)
    .bind(entities_total)
    .bind(edges_total)
    .bind(communities_total)
    .execute(&mut *conn)
    .await?
    .rows_affected();
    if updated != 1 {
        return Err(StrataError::Conflict {
            message: format!("graph job {job} is no longer running; nothing was written"),
            retryable: false,
        });
    }
    Ok(())
}

/// Maps each of `norms` to `tenant`'s entity id (`entities.norm` is unique per tenant); norms
/// without a row are absent from the map.
pub async fn entity_ids_by_norm(
    conn: &mut PgConnection,
    tenant: Tenant,
    norms: &[String],
) -> Result<HashMap<String, Uuid>> {
    if norms.is_empty() {
        return Ok(HashMap::new());
    }
    let rows: Vec<(String, Uuid)> =
        sqlx::query_as("SELECT norm, id FROM entities WHERE tenant = $1 AND norm = ANY($2)")
            .bind(tenant.id())
            .bind(norms)
            .fetch_all(&mut *conn)
            .await?;
    Ok(rows.into_iter().collect())
}

/// Persisted relation edges of `document_ids` with both endpoint names, strongest first and
/// deterministic on ties.
pub async fn relation_facts(
    pool: &PgPool,
    tenant: Tenant,
    document_ids: &[Uuid],
    limit: usize,
) -> Result<Vec<RelationFact>> {
    if document_ids.is_empty() || limit == 0 {
        return Ok(Vec::new());
    }
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let rows: Vec<(Uuid, Uuid, String, String, String, f32)> = sqlx::query_as(
        "SELECT er.source_entity_id, er.target_entity_id, s.name, t.name, er.relation, \
                er.strength \
         FROM entity_relations er \
         JOIN entities s ON s.id = er.source_entity_id AND s.tenant = er.tenant \
         JOIN entities t ON t.id = er.target_entity_id AND t.tenant = er.tenant \
         WHERE er.tenant = $1 AND er.document_id = ANY($2) \
         ORDER BY er.strength DESC, er.source_entity_id ASC, er.target_entity_id ASC, \
                  er.relation ASC, er.document_id ASC \
         LIMIT $3",
    )
    .bind(tenant.id())
    .bind(document_ids)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows
        .into_iter()
        .map(
            |(source_id, target_id, source, target, relation, strength)| RelationFact {
                source_id,
                target_id,
                source,
                target,
                relation,
                strength,
            },
        )
        .collect())
}

/// Documents in the searched `leaves` (owned by `owners`) linked to relation-neighbours of
/// `seed_entities` of `tenant`: outgoing edges (a seed as source) and incoming edges (a seed as
/// target), scored per document as `sum(strength * neighbour.idf)`, strongest first, with
/// `exclude_docs` omitted. Deterministic on ties by document id.
pub async fn related_documents(
    pool: &PgPool,
    tenant: Tenant,
    leaves: &[Uuid],
    owners: &[Uuid],
    seed_entities: &[Uuid],
    exclude_docs: &[Uuid],
    limit: usize,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || owners.is_empty() || seed_entities.is_empty() || limit == 0 {
        return Ok(Vec::new());
    }
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let rows: Vec<(Uuid, f32)> = sqlx::query_as(
        "WITH neighbours AS ( \
             SELECT er.target_entity_id AS entity_id, er.strength \
             FROM entity_relations er \
             WHERE er.tenant = $1 AND er.source_entity_id = ANY($3) \
             UNION ALL \
             SELECT er.source_entity_id AS entity_id, er.strength \
             FROM entity_relations er \
             WHERE er.tenant = $1 AND er.target_entity_id = ANY($3) \
         ) \
         SELECT d.id, sum(n.strength * e.idf) \
         FROM neighbours n \
         JOIN entities e ON e.id = n.entity_id AND e.tenant = $1 \
         JOIN document_entities de ON de.entity_id = n.entity_id \
         JOIN documents d ON d.id = de.document_id \
         JOIN stores s ON s.id = d.store_id \
         WHERE s.id = ANY($2) \
           AND s.tenant = ANY($4) \
           AND NOT (d.id = ANY($5)) \
         GROUP BY d.id \
         ORDER BY sum(n.strength * e.idf) DESC, d.id ASC \
         LIMIT $6",
    )
    .bind(tenant.id())
    .bind(leaves)
    .bind(seed_entities)
    .bind(owners)
    .bind(exclude_docs)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}
