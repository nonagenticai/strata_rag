//! Query-time graph augmentation: follow entity co-occurrence from the documents already retrieved
//! to other documents in the searched leaves, rerank those bridge passages against the question,
//! and merge them into the base results. Postgres only (the `entities` / `document_entities`
//! tables), owner/tenant-scoped, and fail-soft: the caller logs an error and keeps the base
//! results.

use std::collections::{HashMap, HashSet};

use uuid::Uuid;

use crate::db::search::{ChunkFilter, ChunkText, Owners, fetch_document_chunks};
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;
use crate::precedence::Layer;
use crate::search::{Scores, question_term_overlap, question_terms, rerank_passage_doc};
use crate::tenant::Tenant;

use super::engine::Readable;
use super::types::QueryResult;

/// Seed documents: the first distinct documents of the base results.
const MAX_SEED_DOCS: usize = 10;
/// Seed entities read per query, highest IDF first, hubs excluded.
const MAX_SEED_ENTITIES: i64 = 25;
/// Bridge documents fetched per query, scored by summed seed-entity IDF (the caller caps the
/// number merged with `STRATA_GRAPH_MAX_BRIDGE_DOCS`).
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
  AND ($9::text[] IS NULL OR d.source = ANY($9)) \
GROUP BY d.id \
ORDER BY sum(e.idf) DESC, count(*) DESC, d.id ASC \
LIMIT $6";

/// The best chunk of one bridge document for the cross-encoder: the chunk with the highest
/// question-term overlap (ties by lowest `ord`, then chunk id). This replaces the old lowest-`ord`
/// chunk, which for a long document is typically a header/overview whose CE score is not
/// comparable to the base hits' selected-chunk scores.
fn pick_bridge_chunk(chunks: Vec<ChunkText>, terms: &HashSet<String>) -> Option<ChunkText> {
    if chunks.is_empty() {
        return None;
    }
    let mut scored: Vec<(usize, ChunkText)> = chunks
        .into_iter()
        .map(|c| (question_term_overlap(&c.text, terms), c))
        .collect();
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.ord.cmp(&b.1.ord))
            .then_with(|| a.1.chunk_id.cmp(&b.1.chunk_id))
    });
    scored.into_iter().next().map(|(_, c)| c)
}

/// Merges reranked bridge rows into `results` and returns at most `top_k` results without ever
/// dropping a base result below the base count (unless the base alone exceeds `top_k`). Bridge
/// rows only fill the room below `top_k` (`top_k.saturating_sub(results.len())`):
///
/// - when the base already fills `top_k` no bridge enters, even one scoring above the base;
/// - when base rows carry no comparable rerank score the room rule alone decides — there is no
///   `f32::MIN` threshold that would accept every bridge;
/// - at most `bridge_cap` and at most `room` bridges are appended; the highest-scoring bridges
///   win and the lowest-scoring bridge rows are dropped first.
///
/// The base order is final and is never re-sorted: it may come from the document-level
/// cross-encoder, the grader or the BM25 fusion, none of which the chunk scores in
/// `scores.rerank` reflect. A bridge is inserted below as many base rows as score at least as high
/// as it does (an unscored base row counts as higher), so over a base that IS in score order this
/// is a plain merge by score.
fn merge_bridge_results(
    results: Vec<QueryResult>,
    bridges: Vec<(QueryResult, f32)>,
    top_k: usize,
    bridge_cap: usize,
) -> Vec<QueryResult> {
    if top_k == 0 {
        return Vec::new();
    }
    let mut base = results;
    // Base rows beyond top_k are already over budget: keep the first top_k base rows and accept
    // no bridge row.
    if base.len() > top_k {
        base.truncate(top_k);
        return base;
    }
    if bridge_cap == 0 || bridges.is_empty() {
        return base;
    }
    let room = top_k.saturating_sub(base.len());
    let mut scored: Vec<(QueryResult, f32)> = bridges;
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let accepted: Vec<(QueryResult, f32)> = if room > 0 {
        // Room below top_k: the highest-scoring bridges fill the remaining slots (the final sort
        // and truncate below keeps the total at top_k).
        scored.into_iter().take(bridge_cap).collect()
    } else {
        // Base fills top_k. A bridge may replace only the weakest base row, and only when its
        // score is strictly higher; when any base row carries no rerank score there is nothing to
        // compare against, so no bridge is accepted.
        let Some(weakest) = base
            .iter()
            .map(|r| r.scores.rerank)
            .collect::<Option<Vec<f32>>>()
        else {
            return base;
        };
        let weakest = weakest
            .into_iter()
            .min_by(|a, b| a.total_cmp(b))
            .unwrap_or(f32::MIN);
        scored
            .into_iter()
            .filter(|(_, score)| *score > weakest)
            .take(bridge_cap)
            .collect()
    };
    if accepted.is_empty() {
        return base;
    }
    let positions: Vec<usize> = accepted
        .iter()
        .map(|(_, score)| {
            base.iter()
                .filter(|r| r.scores.rerank.is_none_or(|s| s >= *score))
                .count()
        })
        .collect();
    let mut merged = base;
    // `accepted` is best first, so positions never decrease and each earlier insertion shifts the
    // later ones by one.
    for (inserted, ((mut row, score), at)) in accepted.into_iter().zip(positions).enumerate() {
        row.scores.rerank = Some(score);
        merged.insert(at + inserted, row);
    }
    if merged.len() > top_k {
        merged.truncate(top_k);
    }
    merged
}

/// Scores the bridge rows against `question` with the rerank provider and merges them into
/// `results` (`merge_bridge_results`). Any error propagates so the caller keeps the base results.
async fn score_and_merge_bridges(
    inf: &InferenceHandle,
    question: &str,
    results: Vec<QueryResult>,
    bridge_rows: Vec<QueryResult>,
    top_k: usize,
    bridge_cap: usize,
    doc_prefix: bool,
) -> Result<Vec<QueryResult>> {
    if bridge_rows.is_empty() || bridge_cap == 0 {
        return Ok(results);
    }
    if !inf.has_rerank() {
        return Ok(results);
    }
    let passages: Vec<String> = bridge_rows
        .iter()
        .map(|r| {
            rerank_passage_doc(
                &r.source,
                r.title.as_deref(),
                &r.metadata,
                &r.text,
                doc_prefix,
            )
        })
        .collect();
    let scores = inf.rerank(question.to_string(), passages).await?;
    if scores.len() != bridge_rows.len() {
        return Err(StrataError::Model(format!(
            "reranker returned {} scores for {} passages",
            scores.len(),
            bridge_rows.len()
        )));
    }
    let scored: Vec<(QueryResult, f32)> = bridge_rows.into_iter().zip(scores).collect();
    Ok(merge_bridge_results(results, scored, top_k, bridge_cap))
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
    bridge_cap: usize,
    doc_prefix: bool,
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
        .bind(bridge_cap.min(MAX_BRIDGE_DOCS as usize) as i64)
        .bind(filter.source_ids.as_deref())
        .bind(filter.metadata.as_ref().map(sqlx::types::Json))
        .bind(filter.sources.as_deref())
        .fetch_all(&engine.pool)
        .await?
        .into_iter()
        .filter(|doc| !existing_docs.contains(doc))
        .collect();
    if bridge_docs.is_empty() {
        return Ok(results);
    }

    let terms = question_terms(question);
    let fetched = fetch_document_chunks(&engine.pool, owners, &bridge_docs).await?;
    let mut by_doc: HashMap<Uuid, Vec<ChunkText>> = HashMap::with_capacity(fetched.len());
    for chunk in fetched {
        by_doc.entry(chunk.document_id).or_default().push(chunk);
    }

    let mut bridge_rows: Vec<QueryResult> = Vec::new();
    for doc in bridge_docs {
        if existing_docs.contains(&doc) {
            continue;
        }
        let Some(chunks) = by_doc.remove(&doc) else {
            continue;
        };
        let Some(chunk) = pick_bridge_chunk(chunks, &terms) else {
            continue;
        };
        bridge_rows.push(result_from_chunk(readable, owners, chunk));
    }
    score_and_merge_bridges(
        inf,
        question,
        results,
        bridge_rows,
        top_k,
        bridge_cap,
        doc_prefix,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::{FakeEmbedder, Reranker};
    use crate::search::Scores;

    /// Deterministic reranker for the merge tests: passages containing "HIGH" score 0.95,
    /// "MID" 0.5, "LOW" 0.1, anything else 0.0.
    struct TierReranker;

    impl Reranker for TierReranker {
        fn score(&mut self, _query: &str, passages: &[String]) -> Result<Vec<f32>> {
            Ok(passages
                .iter()
                .map(|p| {
                    if p.contains("HIGH") {
                        0.95
                    } else if p.contains("MID") {
                        0.5
                    } else if p.contains("LOW") {
                        0.1
                    } else {
                        0.0
                    }
                })
                .collect())
        }
    }

    fn result(doc: u128, score: Option<f32>, text: &str) -> QueryResult {
        QueryResult {
            chunk_id: Uuid::from_u128(doc * 100),
            document_id: Uuid::from_u128(doc),
            store_path: vec!["leaf".to_string()],
            layer: Layer::Tenant,
            pack: None,
            ord: 0,
            text: text.to_string(),
            page_start: None,
            page_end: None,
            source: String::new(),
            title: None,
            scores: Scores {
                dense: None,
                lexical: None,
                rerank: score,
            },
            source_id: None,
            source_run: None,
            metadata: serde_json::Map::new(),
        }
    }

    fn doc_ids(rows: &[QueryResult]) -> Vec<u128> {
        rows.iter().map(|r| r.document_id.as_u128()).collect()
    }

    fn handle() -> InferenceHandle {
        InferenceHandle::in_process(Box::new(FakeEmbedder), Box::new(TierReranker))
    }

    #[tokio::test]
    async fn lower_scoring_bridge_does_not_displace_base_docs() {
        let base = vec![
            result(1, Some(0.9), "base a"),
            result(2, Some(0.8), "base b"),
        ];
        let bridges = vec![result(9, None, "LOW bridge")];
        let out = score_and_merge_bridges(&handle(), "q", base, bridges, 2, 8, false)
            .await
            .expect("merge");
        assert_eq!(
            doc_ids(&out),
            vec![1, 2],
            "base docs kept, low bridge rejected"
        );
        assert_eq!(out[0].scores.rerank, Some(0.9));
    }

    #[tokio::test]
    async fn higher_scoring_bridge_replaces_only_the_weakest_base_doc_when_full() {
        let base = vec![
            result(1, Some(0.9), "base a"),
            result(2, Some(0.8), "base b"),
        ];
        // Base fills top_k=2: a strictly higher-scoring bridge replaces the weakest base row
        // (doc 2), never the stronger one, and the result stays at top_k.
        let out = score_and_merge_bridges(
            &handle(),
            "q",
            base.clone(),
            vec![result(9, None, "HIGH bridge")],
            2,
            8,
            false,
        )
        .await
        .expect("merge");
        assert_eq!(doc_ids(&out), vec![9, 1]);
        assert_eq!(out.len(), 2, "capped at top_k");
        assert_eq!(out[0].scores.rerank, Some(0.95));

        // With room (top_k=3) the bridge ranks first and both base documents are kept.
        let out = score_and_merge_bridges(
            &handle(),
            "q",
            base,
            vec![result(9, None, "HIGH bridge")],
            3,
            8,
            false,
        )
        .await
        .expect("merge");
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].document_id.as_u128(), 9);
        assert_eq!(out[0].scores.rerank, Some(0.95));
        assert!(out.iter().any(|r| r.document_id.as_u128() == 1));
        assert!(out.iter().any(|r| r.document_id.as_u128() == 2));
    }

    #[tokio::test]
    async fn bridge_cap_is_respected() {
        let base = vec![result(1, Some(0.1), "base a")];
        let bridges: Vec<QueryResult> = (10..15).map(|i| result(i, None, "HIGH bridge")).collect();
        let out = score_and_merge_bridges(&handle(), "q", base, bridges, 10, 2, false)
            .await
            .expect("merge");
        // base + at most 2 bridges.
        assert_eq!(out.len(), 3, "{:?}", doc_ids(&out));
        assert!(out.iter().any(|r| r.document_id.as_u128() == 1));
        assert_eq!(
            out.iter().filter(|r| r.document_id.as_u128() >= 10).count(),
            2
        );
    }

    #[tokio::test]
    async fn bridge_with_room_appends_without_dropping_base() {
        let base = vec![result(1, Some(0.5), "base a")];
        let bridges = vec![
            result(9, None, "LOW bridge"),
            result(10, None, "MID bridge"),
        ];
        let out = score_and_merge_bridges(&handle(), "q", base, bridges, 10, 8, false)
            .await
            .expect("merge");
        assert_eq!(doc_ids(&out), vec![1, 10, 9]);
    }

    #[tokio::test]
    async fn merged_result_never_exceeds_top_k_and_drops_lowest_bridges_first() {
        // Base has 8 rows, top_k=10: room for 2 bridges of the 8 offered; the highest-scoring
        // two enter and the total is exactly top_k, with every base row kept.
        let base: Vec<QueryResult> = (1..=8)
            .map(|i| result(i, Some(0.9 - i as f32 * 0.01), &format!("base {i}")))
            .collect();
        let bridges: Vec<QueryResult> = (10..18)
            .map(|i| {
                let text = match i {
                    10 => "HIGH bridge",
                    11 => "MID bridge",
                    12 => "LOW bridge",
                    _ => "LOW bridge",
                };
                result(i, None, text)
            })
            .collect();
        let out = score_and_merge_bridges(&handle(), "q", base.clone(), bridges, 10, 8, false)
            .await
            .expect("merge");
        assert_eq!(out.len(), 10, "{:?}", doc_ids(&out));
        for b in &base {
            assert!(
                out.iter().any(|r| r.document_id == b.document_id),
                "base doc {} dropped: {:?}",
                b.document_id.as_u128(),
                doc_ids(&out)
            );
        }
        // The two highest-scoring bridges (docs 10 HIGH, 11 MID) are the ones that enter.
        assert!(out.iter().any(|r| r.document_id.as_u128() == 10));
        assert!(out.iter().any(|r| r.document_id.as_u128() == 11));
        assert!(!out.iter().any(|r| r.document_id.as_u128() == 12));
    }

    #[test]
    fn the_final_base_order_survives_a_bridge_that_enters() {
        // Document-level order 1, 2, 3 with chunk scores that disagree with it.
        let base = vec![
            result(1, Some(0.2), "base a"),
            result(2, Some(0.9), "base b"),
            result(3, Some(0.4), "base c"),
        ];
        let out = merge_bridge_results(base, vec![(result(9, None, "bridge"), 0.5)], 4, 8);
        assert_eq!(doc_ids(&out), vec![1, 9, 2, 3]);
    }

    #[test]
    fn unscored_base_rows_do_not_accept_every_bridge() {
        // Full unscored base: no room and no comparable score -> no bridge accepted.
        let base = vec![result(1, None, "base a"), result(2, None, "base b")];
        let out = merge_bridge_results(base, vec![(result(9, None, "HIGH"), 0.95)], 2, 8);
        assert_eq!(doc_ids(&out), vec![1, 2]);

        // Unscored base with room: the room rule fills the remaining slots.
        let base = vec![result(1, None, "base a")];
        let out = merge_bridge_results(
            base,
            vec![
                (result(9, None, "LOW"), 0.1),
                (result(10, None, "MID"), 0.5),
            ],
            3,
            8,
        );
        assert_eq!(out.len(), 3, "{:?}", doc_ids(&out));
        assert!(out.iter().any(|r| r.document_id.as_u128() == 1));
        assert!(out.iter().any(|r| r.document_id.as_u128() == 9));
        assert!(out.iter().any(|r| r.document_id.as_u128() == 10));
    }

    #[test]
    fn base_larger_than_top_k_is_capped_at_top_k() {
        let base: Vec<QueryResult> = (1..=4)
            .map(|i| result(i, Some(0.9 - i as f32 * 0.1), "base"))
            .collect();
        let out = merge_bridge_results(base, vec![(result(9, None, "HIGH"), 0.95)], 2, 8);
        assert_eq!(out.len(), 2, "{:?}", doc_ids(&out));
        assert!(out.iter().all(|r| r.document_id.as_u128() <= 4));
    }

    #[test]
    fn pick_bridge_chunk_prefers_question_term_overlap_not_lowest_ord() {
        let chunk = |doc: u128, ord: i32, id: u128, text: &str| ChunkText {
            chunk_id: Uuid::from_u128(id),
            document_id: Uuid::from_u128(doc),
            store_id: Uuid::nil(),
            owner: Uuid::nil(),
            ord,
            text: text.to_string(),
            page_start: None,
            page_end: None,
            source: "s".to_string(),
            title: None,
            source_id: None,
            source_run: None,
            metadata: serde_json::Map::new(),
            topic_keys: Vec::new(),
        };
        let chunks = vec![
            chunk(1, 0, 100, "header overview unrelated"),
            chunk(1, 2, 101, "the retry timeout default is 30"),
            chunk(1, 1, 102, "retry mentioned once"),
        ];
        let terms = question_terms("what is the retry timeout?");
        let picked = pick_bridge_chunk(chunks, &terms).expect("chunk");
        assert_eq!(
            picked.chunk_id,
            Uuid::from_u128(101),
            "highest overlap wins"
        );
        // Empty input yields None.
        assert!(pick_bridge_chunk(Vec::new(), &terms).is_none());
    }
}
