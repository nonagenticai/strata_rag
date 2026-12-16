//! Query-time graph augmentation: follow entity co-occurrence from the documents already retrieved
//! to other documents in the searched leaves, rerank those bridge passages against the question,
//! and merge them into the base results. Postgres only (the `entities` / `document_entities`
//! tables), owner/tenant-scoped, and fail-soft: the caller logs an error and keeps the base
//! results.

use std::collections::{HashMap, HashSet};

use uuid::Uuid;

use crate::db::search::{ChunkFilter, ChunkText, Owners, fetch_chunks};
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;
use crate::precedence::Layer;
use crate::search::Scores;
use crate::tenant::Tenant;

use super::engine::Readable;
use super::types::QueryResult;

/// Seed documents: the first distinct documents of the base results.
const MAX_SEED_DOCS: usize = 10;
/// Seed entities read per query, highest IDF first, hubs excluded.
const MAX_SEED_ENTITIES: i64 = 25;
/// Bridge documents merged per query, scored by summed seed-entity IDF.
const MAX_BRIDGE_DOCS: i64 = 32;
/// Seed entities of `seed_docs`: non-hub entities of the caller's tenant, highest IDF first.
const SEED_ENTITIES_SQL: &str = "WITH leaves AS ( \
    SELECT s.id FROM stores s WHERE s.id = ANY($1) AND s.tenant = ANY($2) \
), total AS ( \
    SELECT count(*) AS n FROM documents d JOIN leaves l ON l.id = d.store_id \
) \
SELECT e.id FROM document_entities de \
JOIN entities e ON e.id = de.entity_id \
WHERE de.document_id = ANY($3) \
  AND e.tenant = $4 \
  AND e.doc_freq >= 1 \
  AND e.doc_freq <= GREATEST(50, 0.02 * (SELECT n FROM total)) \
GROUP BY e.id, e.idf \
ORDER BY e.idf DESC, e.id ASC \
LIMIT $5";

/// Other documents in the searched leaves sharing at least one seed entity, best first.
const BRIDGE_DOCS_SQL: &str = "SELECT d.id FROM document_entities de \
JOIN entities e ON e.id = de.entity_id \
JOIN documents d ON d.id = de.document_id \
JOIN stores s ON s.id = d.store_id \
WHERE de.entity_id = ANY($1) \
  AND e.tenant = $2 \
  AND NOT (d.id = ANY($3)) \
  AND s.id = ANY($4) \
  AND s.tenant = ANY($5) \
  AND ($7::text[] IS NULL OR d.source_id = ANY($7)) \
  AND ($8::jsonb IS NULL OR d.metadata @> $8) \
GROUP BY d.id \
ORDER BY sum(e.idf) DESC, count(*) DESC, d.id ASC \
LIMIT $6";

/// One chunk id per bridge document: its lowest-`ord` chunk.
const BRIDGE_CHUNK_IDS_SQL: &str = "SELECT DISTINCT ON (c.document_id) c.id \
FROM chunks c \
JOIN documents d ON d.id = c.document_id \
JOIN stores s ON s.id = d.store_id \
WHERE c.document_id = ANY($1) \
  AND s.id = ANY($2) \
  AND s.tenant = ANY($3) \
ORDER BY c.document_id, c.ord ASC, c.id ASC";

/// Reranks the bridge passages against `question`; the same title-prefixed format the search
/// uses.
fn passage(title: Option<&str>, text: &str) -> String {
    match title.map(str::trim).filter(|t| !t.is_empty()) {
        Some(title) => format!("{title}\n{text}"),
        None => text.to_string(),
    }
}

fn result_from_chunk(readable: &Readable, owners: Owners, chunk: ChunkText) -> QueryResult {
    let layer = owners.layer_of(chunk.owner);
    let pack = (layer == Layer::Platform)
        .then(|| readable.pack(chunk.store_id))
        .flatten()
        .map(|p| format!("{}@{}", p.key, p.version));
    QueryResult {
        chunk_id: chunk.chunk_id,
        document_id: chunk.document_id,
        store_path: readable.store_path(chunk.store_id),
        layer,
        pack,
        ord: chunk.ord,
        text: chunk.text,
        page_start: chunk.page_start,
        page_end: chunk.page_end,
        source: chunk.source,
        title: chunk.title,
        scores: Scores {
            dense: None,
            lexical: None,
            rerank: None,
        },
        source_id: chunk.source_id,
        source_run: chunk.source_run,
        metadata: chunk.metadata,
    }
}

/// Augments `results` with entity-linked bridge documents and returns the merged top `top_k`.
/// Any error propagates so the caller can log it and keep the base `results` (fail-soft).
#[allow(clippy::too_many_arguments)]
pub(super) async fn augment(
    engine: &Engine,
    tenant: Tenant,
    readable: &Readable,
    owners: Owners,
    leaves: &[Uuid],
    question: &str,
    inf: &InferenceHandle,
    filter: &ChunkFilter,
    results: Vec<QueryResult>,
    top_k: usize,
) -> Result<Vec<QueryResult>> {
    if results.is_empty() || leaves.is_empty() {
        return Ok(results);
    }
    let mut seed_docs: Vec<Uuid> = Vec::new();
    let mut seen_docs: HashSet<Uuid> = HashSet::new();
    for r in &results {
        if seen_docs.insert(r.document_id) {
            seed_docs.push(r.document_id);
            if seed_docs.len() >= MAX_SEED_DOCS {
                break;
            }
        }
    }

    let owner_ids = owners.ids();
    let seed_entities: Vec<Uuid> = sqlx::query_scalar(SEED_ENTITIES_SQL)
        .bind(leaves)
        .bind(owner_ids.as_slice())
        .bind(seed_docs.as_slice())
        .bind(tenant.id())
        .bind(MAX_SEED_ENTITIES)
        .fetch_all(&engine.pool)
        .await?;
    if seed_entities.is_empty() {
        return Ok(results);
    }

    let existing_docs: HashSet<Uuid> = results.iter().map(|r| r.document_id).collect();
    let bridge_docs: Vec<Uuid> = sqlx::query_scalar(BRIDGE_DOCS_SQL)
        .bind(seed_entities.as_slice())
        .bind(tenant.id())
        .bind(seed_docs.as_slice())
        .bind(leaves)
        .bind(owner_ids.as_slice())
        .bind(MAX_BRIDGE_DOCS)
        .bind(filter.source_ids.as_deref())
        .bind(filter.metadata.as_ref().map(sqlx::types::Json))
        .fetch_all(&engine.pool)
        .await?
        .into_iter()
        .filter(|doc| !existing_docs.contains(doc))
        .collect();
    if bridge_docs.is_empty() {
        return Ok(results);
    }

    let chunk_ids: Vec<Uuid> = sqlx::query_scalar(BRIDGE_CHUNK_IDS_SQL)
        .bind(bridge_docs.as_slice())
        .bind(leaves)
        .bind(owner_ids.as_slice())
        .fetch_all(&engine.pool)
        .await?;
    let fetched = fetch_chunks(&engine.pool, owners, &chunk_ids).await?;
    let mut by_doc: HashMap<Uuid, ChunkText> = HashMap::with_capacity(fetched.len());
    for chunk in fetched {
        by_doc.entry(chunk.document_id).or_insert(chunk);
    }

    let mut bridge_rows: Vec<QueryResult> = Vec::new();
    for doc in bridge_docs {
        if existing_docs.contains(&doc) {
            continue;
        }
        let Some(chunk) = by_doc.remove(&doc) else {
            continue;
        };
        bridge_rows.push(result_from_chunk(readable, owners, chunk));
    }
    if bridge_rows.is_empty() {
        return Ok(results);
    }
    if !inf.has_rerank() {
        return Ok(results);
    }

    let passages: Vec<String> = bridge_rows
        .iter()
        .map(|r| passage(r.title.as_deref(), &r.text))
        .collect();
    let scores = inf.rerank(question.to_string(), passages).await?;
    if scores.len() != bridge_rows.len() {
        return Err(StrataError::Model(format!(
            "reranker returned {} scores for {} passages",
            scores.len(),
            bridge_rows.len()
        )));
    }

    let mut merged = results;
    for (mut row, score) in bridge_rows.into_iter().zip(scores) {
        row.scores.rerank = Some(score);
        merged.push(row);
    }
    // Stable: rerank ties keep the base results ahead of bridge rows, and rows without a rerank
    // score sort below every reranked row.
    merged.sort_by(|a, b| {
        let (a, b) = (
            a.scores.rerank.unwrap_or(f32::MIN),
            b.scores.rerank.unwrap_or(f32::MIN),
        );
        b.total_cmp(&a)
    });
    merged.truncate(top_k);
    Ok(merged)
}
