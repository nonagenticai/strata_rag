//! Leaf-scoped chunk search queries. The dense search runs one of two paths (`DensePath`): the
//! HNSW index on `chunks.embedding` (migration 0009, spec §8.3), or exact scans with index scans
//! off (bitmap on the `store_id` btree, then a sort) for leaf sets whose every leaf fits
//! `STRATA_EXACT_SCAN_MAX_CHUNKS`; such sets are split into threshold-bounded buckets by
//! `exact_buckets` and merged by similarity.

use std::collections::HashMap;
use std::time::Duration;

use pgvector::Vector;
use serde_json::{Map, Value};
use sqlx::types::Json;
use uuid::Uuid;

use crate::error::{Result, StrataError};
use crate::precedence::Layer;
use crate::tenant::Tenant;

// Every search is owner-scoped in SQL ($4, `Owners::ids`): only the leaves of `$2` that belong to
// the caller (or, for a query granted platform packs, to the platform owner) are searched, so a
// caller passing another tenant's leaf ids gets nothing. `$2` is already the authorised leaf set
// (`crate::query::Readable`); the owner filter never widens it. It is applied to the (short) leaf
// list, not joined per chunk, so the chunk scan's plan is unchanged.
//
// The dense statements are written for the HNSW index: the inner, MATERIALIZED query is the
// index-ordered scan (`ORDER BY embedding <=> $1 LIMIT $3`), the filters are applied to the rows
// it yields, and the session runs it with `hnsw.iterative_scan = relaxed_order` (`set_hnsw_scan`)
// so the scan keeps walking the graph until enough rows have passed the filters. `relaxed_order`
// may return rows slightly out of distance order, so the outer query re-sorts them (the pgvector
// documented pattern); the materialisation keeps the planner from merging the two sorts.
pub // Global ANN path (flat / near-table leaf sets): the unfiltered inner scan is ordered by the vector
// index (HNSW or IVFFlat) and the outer query applies leaf/owner scoping. A filtered inner scan
// over thousands of leaves makes the planner estimate a tiny row count and pick a store-index scan
// + full sort instead of the vector index; the unfiltered scan avoids that trap. The caller only
// uses this path when the searched leaves hold most of the table, so the overfetch is small.
const DENSE_GLOBAL_SQL: &str = "WITH cand AS MATERIALIZED (SELECT id, store_id, embedding <=> $1 AS dist FROM chunks ORDER BY embedding <=> $1 LIMIT $3) SELECT c.id, 1 - c.dist AS sim FROM cand c JOIN stores s ON s.id = c.store_id WHERE c.store_id = ANY($2) AND s.tenant = ANY($4) ORDER BY c.dist, c.id LIMIT $5";
pub const DENSE_SQL: &str = "WITH r AS MATERIALIZED (SELECT id, embedding <=> $1 AS dist FROM chunks WHERE store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) ORDER BY embedding <=> $1 LIMIT $3) SELECT id, 1 - dist AS sim FROM r ORDER BY dist, id";
// OR-of-terms query (NOT websearch_to_tsquery, which ANDs every word: the PoC measured a
// median of 0 lexical candidates on natural-language questions with it). Each lexeme is
// quote_literal'd and the whole cast to tsquery, never re-parsed by to_tsquery: 'simple' keeps
// URLs/hosts whole, and their `:` `&` `(` `!` would be read as operators (syntax error, or a
// silent AND). Stopwords are dropped from the QUERY only (a lexeme the 'english' config reduces to
// nothing): 'simple' keeps them, and an OR over "the"/"of"/"what" matched 10,076 of 10,103 chunks,
// so ts_rank_cd scored the whole corpus (113 ms → 12 ms on the seed library). The index stays
// 'simple', so non-English text still matches; only English function words leave the query.
// Input without (non-stopword) lexemes -> NULL -> no rows.
const LEXICAL_SQL: &str = "SELECT id, ts_rank_cd(tsv, q) AS r FROM chunks, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) l WHERE to_tsvector('english', l) <> ''::tsvector), ' | '), '')::tsquery) AS t(q) WHERE store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND tsv @@ q ORDER BY r DESC LIMIT $3";
// The same two searches restricted by the request's document filters (`ChunkFilter`), applied in
// SQL BEFORE the LIMIT, so a filtered search still fills its candidate list from the matching
// chunks instead of returning the unfiltered top rows minus the ones that do not match. $5: the
// accepted `documents.source_id`s (NULL = any), $6: a JSON object `documents.metadata` must contain
// (NULL = any), $7: chunk ids to exclude (an empty array excludes nothing; the fill loop of
// `search::search_groups_ef` binds the chunks it has already returned), $8: the accepted
// `documents.source` labels (NULL = any). Separate statements, so an unfiltered query keeps its
// join-free plan.
pub const DENSE_FILTERED_SQL: &str = "WITH r AS MATERIALIZED (SELECT c.id, c.embedding <=> $1 AS dist FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.id IN (SELECT id FROM documents WHERE metadata @> $6)) AND NOT (c.id = ANY($7)) AND ($8::text[] IS NULL OR d.source = ANY($8)) ORDER BY c.embedding <=> $1 LIMIT $3) SELECT id, 1 - dist AS sim FROM r ORDER BY dist, id";
const LEXICAL_FILTERED_SQL: &str = "SELECT c.id, ts_rank_cd(c.tsv, q) AS r FROM chunks c JOIN documents d ON d.id = c.document_id, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) l WHERE to_tsvector('english', l) <> ''::tsvector), ' | '), '')::tsquery) AS t(q) WHERE c.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND c.tsv @@ q AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.id IN (SELECT id FROM documents WHERE metadata @> $6)) AND NOT (c.id = ANY($7)) AND ($8::text[] IS NULL OR d.source = ANY($8)) ORDER BY r DESC LIMIT $3";
// The English-stemmed variant (`STRATA_LEXICAL_STEM`, default off; migration 0027): the same
// OR-of-terms construction as `LEXICAL_SQL`, but over `chunks.tsv_english` and with the QUERY
// stemmed by the 'english' config, so "cranes" matches "crane". The 'english' config also drops
// its own stopwords, so unlike `LEXICAL_SQL` there is no separate stopword filter. The unstemmed
// `tsv` list still runs and is fused alongside, so a stemmed match only ADDS candidates.
const LEXICAL_STEM_SQL: &str = "SELECT id, ts_rank_cd(tsv_english, q) AS r FROM chunks, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('english', $1))) l), ' | '), '')::tsquery) AS t(q) WHERE store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND tsv_english @@ q ORDER BY r DESC LIMIT $3";
const LEXICAL_STEM_FILTERED_SQL: &str = "SELECT c.id, ts_rank_cd(c.tsv_english, q) AS r FROM chunks c JOIN documents d ON d.id = c.document_id, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('english', $1))) l), ' | '), '')::tsquery) AS t(q) WHERE c.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND c.tsv_english @@ q AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.id IN (SELECT id FROM documents WHERE metadata @> $6)) AND NOT (c.id = ANY($7)) AND ($8::text[] IS NULL OR d.source = ANY($8)) ORDER BY r DESC LIMIT $3";

// AND-of-terms variants for large corpora: an OR tsquery over a natural-language question matches a
// large share of a multi-million-chunk table, and `ts_rank_cd` must rank every match (measured
// >120 s on the 2.5M-chunk ERB corpus). Requiring every content lexeme is index-fast and precise;
// it is the lexical leg of a full-corpus search, while small leaf sets keep the OR list.
const LEXICAL_AND_SQL: &str = "SELECT id, ts_rank_cd(tsv, q) AS r FROM chunks, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) l WHERE to_tsvector('english', l) <> ''::tsvector), ' & '), '')::tsquery) AS t(q) WHERE store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND tsv @@ q ORDER BY r DESC LIMIT $3";
const LEXICAL_FILTERED_AND_SQL: &str = "SELECT c.id, ts_rank_cd(c.tsv, q) AS r FROM chunks c JOIN documents d ON d.id = c.document_id, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) l WHERE to_tsvector('english', l) <> ''::tsvector), ' & '), '')::tsquery) AS t(q) WHERE c.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND c.tsv @@ q AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.id IN (SELECT id FROM documents WHERE metadata @> $6)) AND NOT (c.id = ANY($7)) AND ($8::text[] IS NULL OR d.source = ANY($8)) ORDER BY r DESC LIMIT $3";
const LEXICAL_STEM_AND_SQL: &str = "SELECT id, ts_rank_cd(tsv_english, q) AS r FROM chunks, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('english', $1))) l), ' & '), '')::tsquery) AS t(q) WHERE store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND tsv_english @@ q ORDER BY r DESC LIMIT $3";
const LEXICAL_STEM_FILTERED_AND_SQL: &str = "SELECT c.id, ts_rank_cd(c.tsv_english, q) AS r FROM chunks c JOIN documents d ON d.id = c.document_id, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('english', $1))) l), ' & '), '')::tsquery) AS t(q) WHERE c.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND c.tsv_english @@ q AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.id IN (SELECT id FROM documents WHERE metadata @> $6)) AND NOT (c.id = ANY($7)) AND ($8::text[] IS NULL OR d.source = ANY($8)) ORDER BY r DESC LIMIT $3";

// AND-cascade lexical statements: `$1` is a caller-built `'lexeme' & 'lexeme'` tsquery string.
// Large corpora use the cascade (see `lexical_cascade_search`) because an OR tsquery matches a
// large share of the table and ranking every match takes minutes.
const LEXICAL_CASCADE_SQL: &str = "SELECT id, ts_rank_cd(tsv, to_tsquery('simple', $1)) AS r FROM chunks WHERE store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND tsv @@ to_tsquery('simple', $1) ORDER BY r DESC LIMIT $3";
const LEXICAL_CASCADE_FILTERED_SQL: &str = "SELECT c.id, ts_rank_cd(c.tsv, to_tsquery('simple', $1)) AS r FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND c.tsv @@ to_tsquery('simple', $1) AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.id IN (SELECT id FROM documents WHERE metadata @> $6)) AND NOT (c.id = ANY($7)) AND ($8::text[] IS NULL OR d.source = ANY($8)) ORDER BY r DESC LIMIT $3";
const LEXICAL_STEM_CASCADE_SQL: &str = "SELECT id, ts_rank_cd(tsv_english, to_tsquery('english', $1)) AS r FROM chunks WHERE store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND tsv_english @@ to_tsquery('english', $1) ORDER BY r DESC LIMIT $3";
const LEXICAL_STEM_CASCADE_FILTERED_SQL: &str = "SELECT c.id, ts_rank_cd(c.tsv_english, to_tsquery('english', $1)) AS r FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND c.tsv_english @@ to_tsquery('english', $1) AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.id IN (SELECT id FROM documents WHERE metadata @> $6)) AND NOT (c.id = ANY($7)) AND ($8::text[] IS NULL OR d.source = ANY($8)) ORDER BY r DESC LIMIT $3";

// Document-title lexical statements: the same search over `documents.title || documents.source`
// (expression GIN index, migration 0033), returning document ids; the caller maps each hit to its
// lowest-ord chunk. `TITLE_CASCADE_*` takes a caller-built AND tsquery, `TITLE_OR_*` builds the
// OR tsquery from the raw question.
const TITLE_OR_SQL: &str = "SELECT d.id, ts_rank_cd(to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source), q) AS r FROM documents d, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) l WHERE to_tsvector('english', l) <> ''::tsvector), ' | '), '')::tsquery) AS t(q) WHERE d.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source) @@ q ORDER BY r DESC LIMIT $3";
const TITLE_OR_FILTERED_SQL: &str = "SELECT d.id, ts_rank_cd(to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source), q) AS r FROM documents d, (SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) l WHERE to_tsvector('english', l) <> ''::tsvector), ' | '), '')::tsquery) AS t(q) WHERE d.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source) @@ q AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.metadata @> $6) AND ($7::text[] IS NULL OR d.source = ANY($7)) ORDER BY r DESC LIMIT $3";
const TITLE_CASCADE_SQL: &str = "SELECT d.id, ts_rank_cd(to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source), to_tsquery('simple', $1)) AS r FROM documents d WHERE d.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source) @@ to_tsquery('simple', $1) ORDER BY r DESC LIMIT $3";
const TITLE_CASCADE_FILTERED_SQL: &str = "SELECT d.id, ts_rank_cd(to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source), to_tsquery('simple', $1)) AS r FROM documents d WHERE d.store_id = ANY(ARRAY(SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4))) AND to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source) @@ to_tsquery('simple', $1) AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.metadata @> $6) AND ($7::text[] IS NULL OR d.source = ANY($7)) ORDER BY r DESC LIMIT $3";

// Document-title dense statements (migration 0036): nearest `documents.title_embedding` vectors,
// mapped to each document's lowest-`ord` chunk. `$1` query vector, `$2` leaves, `$3` limit (the
// global statement's is the inner overfetch), `$4` owners, `$5`/`$6` optional source_id / metadata
// filters and `$7` the source filter (the global statement also has `$7` as its outer limit and
// takes the source filter as `$8`). The direct statement is for a small leaf set (the planner can
// exact-scan it); the global statement is the unfiltered ANN inner scan + outer leaf/owner/filter
// scoping pattern of `DENSE_GLOBAL_SQL`, for a corpus-wide leaf set. `NULL` title embeddings are
// skipped.
const TITLE_DENSE_DIRECT_SQL: &str = "WITH t AS MATERIALIZED (SELECT d.id, d.title_embedding <=> $1 AS dist FROM documents d JOIN stores s ON s.id = d.store_id WHERE d.title_embedding IS NOT NULL AND d.store_id = ANY($2) AND s.tenant = ANY($4) AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.metadata @> $6) AND ($7::text[] IS NULL OR d.source = ANY($7)) ORDER BY d.title_embedding <=> $1 LIMIT $3), p AS MATERIALIZED (SELECT d.id, d.profile_embedding <=> $1::halfvec AS dist FROM documents d JOIN stores s ON s.id = d.store_id WHERE d.profile_embedding IS NOT NULL AND d.store_id = ANY($2) AND s.tenant = ANY($4) AND ($5::text[] IS NULL OR d.source_id = ANY($5)) AND ($6::jsonb IS NULL OR d.metadata @> $6) AND ($7::text[] IS NULL OR d.source = ANY($7)) ORDER BY d.profile_embedding <=> $1::halfvec LIMIT $3), r AS MATERIALIZED (SELECT id, min(dist) AS dist FROM (SELECT id, dist FROM t UNION ALL SELECT id, dist FROM p) u GROUP BY id ORDER BY min(dist) LIMIT $3) SELECT c.id, 1 - r.dist AS sim FROM r JOIN LATERAL (SELECT id FROM chunks WHERE document_id = r.id ORDER BY embedding <=> $1, ord, id LIMIT 1) c ON true ORDER BY r.dist, c.id";
const TITLE_DENSE_GLOBAL_SQL: &str = "WITH tc AS MATERIALIZED (SELECT d.id, d.store_id, d.source_id, d.source, d.metadata, d.title_embedding <=> $1 AS dist FROM documents d WHERE d.title_embedding IS NOT NULL ORDER BY d.title_embedding <=> $1 LIMIT $3), pc AS MATERIALIZED (SELECT d.id, d.store_id, d.source_id, d.source, d.metadata, d.profile_embedding <=> $1::halfvec AS dist FROM documents d WHERE d.profile_embedding IS NOT NULL ORDER BY d.profile_embedding <=> $1::halfvec LIMIT $3), cand AS MATERIALIZED (SELECT id, store_id, source_id, source, metadata, min(dist) AS dist FROM (SELECT id, store_id, source_id, source, metadata, dist FROM tc UNION ALL SELECT id, store_id, source_id, source, metadata, dist FROM pc) u GROUP BY id, store_id, source_id, source, metadata ORDER BY min(dist) LIMIT $3) SELECT c.id, 1 - cand.dist AS sim FROM cand JOIN stores s ON s.id = cand.store_id JOIN LATERAL (SELECT id FROM chunks WHERE document_id = cand.id ORDER BY embedding <=> $1, ord, id LIMIT 1) c ON true WHERE cand.store_id = ANY($2) AND s.tenant = ANY($4) AND ($5::text[] IS NULL OR cand.source_id = ANY($5)) AND ($6::jsonb IS NULL OR cand.metadata @> $6) AND ($8::text[] IS NULL OR cand.source = ANY($8)) ORDER BY cand.dist, c.id LIMIT $7";

// The chunk's document-level provenance rides along in the same query (no per-hit lookup), with
// its store's owner and the document's `topic_keys` for precedence (`crate::precedence`).
// Owner-scoped like the searches: another tenant's chunk ids return no rows.
const FETCH_SQL: &str = "SELECT c.id AS chunk_id, c.document_id, c.store_id, s.tenant AS owner, c.ord, c.text, c.page_start, c.page_end, d.source, d.title, d.source_id, d.source_run, d.metadata, d.topic_keys FROM chunks c JOIN documents d ON d.id = c.document_id JOIN stores s ON s.id = c.store_id WHERE c.id = ANY($1) AND s.tenant = ANY($2)";

#[derive(Debug, Clone, sqlx::FromRow)]
pub struct ChunkText {
    pub chunk_id: Uuid,
    pub document_id: Uuid,
    pub store_id: Uuid,
    /// `stores.tenant` of the chunk's store: the caller, or the platform owner for a platform hit.
    pub owner: Uuid,
    /// The chunk's position in its document.
    pub ord: i32,
    pub text: String,
    /// First / last page the chunk spans (migration 0007); NULL without page anchors.
    pub page_start: Option<i32>,
    pub page_end: Option<i32>,
    /// The document's `source` label and `title`.
    pub source: String,
    pub title: Option<String>,
    /// The document's `source_id` / `source_run` / `metadata` (migration 0004).
    pub source_id: Option<String>,
    pub source_run: Option<String>,
    #[sqlx(json)]
    pub metadata: Map<String, Value>,
    /// The document's `topic_keys` (migration 0022; set on platform documents for shadowing).
    pub topic_keys: Vec<String>,
}

/// Whose stores one search may read (spec platform-knowledge §5): the caller's, plus the platform
/// owner's when the query was granted platform packs. Only a filter over the already authorised
/// leaf set (`crate::query::Readable`), never a grant of its own. A `Tenant` converts to the
/// caller alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Owners {
    pub caller: Tenant,
    /// The platform owner, when platform stores are among the searched leaves (never the caller).
    pub platform: Option<Tenant>,
}

impl Owners {
    /// The `stores.tenant` values a search accepts (`$4` / `$2` above).
    pub fn ids(&self) -> Vec<Uuid> {
        let mut ids = vec![self.caller.id()];
        if let Some(p) = self.platform.filter(|p| *p != self.caller) {
            ids.push(p.id());
        }
        ids
    }

    /// The layer of a chunk whose store `owner` (`ChunkText::owner`) is given.
    pub fn layer_of(&self, owner: Uuid) -> Layer {
        match self.platform {
            Some(p) if p != self.caller && p.id() == owner => Layer::Platform,
            _ => Layer::Tenant,
        }
    }
}

impl From<Tenant> for Owners {
    fn from(caller: Tenant) -> Self {
        Owners {
            caller,
            platform: None,
        }
    }
}

/// Restricts a search to chunks whose DOCUMENT matches (`QueryRequest::source_ids` / `sources` /
/// `metadata`). Validated by the caller (`crate::query`): `metadata` is a JSON object.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChunkFilter {
    /// The document's `source_id` is one of these.
    pub source_ids: Option<Vec<String>>,
    /// The document's `source` label is one of these.
    pub sources: Option<Vec<String>>,
    /// The document's `metadata` contains this object (`@>`).
    pub metadata: Option<Value>,
    /// Chunk ids to leave out (`NOT (c.id = ANY($7))`). Empty = exclude nothing. The
    /// `search_groups_ef` fill loop binds the chunks it has already fetched, so a later pass sees
    /// the documents behind a flooded candidate pool instead of the same chunks again.
    pub exclude_chunks: Vec<Uuid>,
}

impl ChunkFilter {
    pub fn is_empty(&self) -> bool {
        self.source_ids.is_none()
            && self.sources.is_none()
            && self.metadata.is_none()
            && self.exclude_chunks.is_empty()
    }
}

/// `hnsw.ef_search` when none is configured (`STRATA_HNSW_EF_SEARCH`): the size of the HNSW
/// candidate list per scan step. Above the `CANDIDATES` a search asks for, so one step usually
/// fills an unfiltered search.
pub const DEFAULT_EF_SEARCH: u32 = 100;
/// pgvector's own bounds for `hnsw.ef_search`.
pub const MIN_EF_SEARCH: u32 = 1;
pub const MAX_EF_SEARCH: u32 = 1000;

/// pgvector's bounds for `ivfflat.probes` (`STRATA_IVFFLAT_PROBES`; 0 = leave the planner default).
/// Probes is the number of IVFFlat lists scanned per query (1..=32768 in pgvector); higher probes =
/// better recall, slower scan.
pub const MIN_IVFFLAT_PROBES: u32 = 1;
pub const MAX_IVFFLAT_PROBES: u32 = 32768;

/// `STRATA_EXACT_SCAN_MAX_CHUNKS` when unset: a leaf at most this large is exact-scanned; a leaf
/// set whose every leaf fits is split into exact buckets even when the sum exceeds the threshold.
/// The scale harness (`scripts/scale_harness/out/tables.md`) measured, at ~1M chunks dim 256,
/// the HNSW path on a 61-chunk tenant leaf set at recall@10 0.66–0.71 with 75–82% short results (the
/// planner estimates the `ARRAY(subquery)` leaf filter at ~5,040 rows whatever its real size, so it
/// always takes the index, and the filtered iterative scan runs out of memory budget first). At the
/// production dim 1024 (~200k chunks, work_mem 16MB) the exact scan costs ~2 ms per 1k chunks
/// (p95 7 / 10–15 / 15–35 / 31–35 ms at 1k / 2.5k / 5k / 10k); HNSW was broken at 1k (0.5% of the
/// table: p95 ~120 ms, 21/50 short), and from 2.5k on p95 7–20 ms at recall@10 0.99–1.0. The p95
/// crossover is ~2.5k chunks; 5k keeps the exact path down to 0.5% selectivity on a ~1M-chunk table.
pub const DEFAULT_EXACT_SCAN_MAX_CHUNKS: u64 = 5_000;

/// How one dense search was answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DensePath {
    /// Every chunk of the leaf set is scored (index scans off: bitmap on `chunks_store_idx` + sort).
    Exact,
    /// The HNSW index with `hnsw.iterative_scan = relaxed_order` (`set_hnsw_scan`).
    Hnsw,
}

impl DensePath {
    pub fn as_str(self) -> &'static str {
        match self {
            DensePath::Exact => "exact",
            DensePath::Hnsw => "hnsw",
        }
    }
}

/// Exact when the leaf set holds at most `exact_max_chunks` chunks (the legacy single-set rule;
/// `search_pass` now buckets a set whose every leaf fits). `exact_max_chunks = 0` disables the
/// exact path (always HNSW).
pub fn choose_dense_path(chunks: i64, exact_max_chunks: u64) -> DensePath {
    if exact_max_chunks > 0 && u64::try_from(chunks).is_ok_and(|n| n <= exact_max_chunks) {
        DensePath::Exact
    } else {
        DensePath::Hnsw
    }
}

/// The chunk count of `owners`' `leaves` (another tenant's leaves count 0): the sum of
/// `stores.content_chunks`, which migration 0020's triggers keep exact. One index lookup per leaf.
pub async fn leaf_set_chunks(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
) -> Result<i64> {
    if leaves.is_empty() {
        return Ok(0);
    }
    let n: i64 = sqlx::query_scalar(
        "SELECT coalesce(sum(s.content_chunks), 0)::bigint FROM stores s \
         WHERE s.id = ANY($1) AND s.tenant = ANY($2)",
    )
    .bind(leaves)
    .bind(owners.into().ids())
    .fetch_one(pool)
    .await?;
    Ok(n)
}

/// Per-leaf `content_chunks` for `owners`' `leaves` (migration 0020 keeps the counts exact).
/// Unauthorised or missing leaves are absent, exactly like [`leaf_set_chunks`] counting them 0.
pub async fn leaf_chunk_counts(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
) -> Result<Vec<(Uuid, i64)>> {
    if leaves.is_empty() {
        return Ok(Vec::new());
    }
    let owners = owners.into().ids();
    let rows: Vec<(Uuid, i64)> = sqlx::query_as(
        "SELECT id, content_chunks FROM stores WHERE id = ANY($1) AND tenant = ANY($2)",
    )
    .bind(leaves)
    .bind(owners)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

/// Splits `counts` into exact-scan buckets, each holding at most `exact_max_chunks` chunks.
/// `None` when `exact_max_chunks` is 0 or any leaf alone exceeds the threshold: the caller then
/// keeps the HNSW path for the whole group. A leaf with no chunks contributes no bucket.
pub fn exact_buckets(counts: &[(Uuid, i64)], exact_max_chunks: u64) -> Option<Vec<Vec<Uuid>>> {
    if exact_max_chunks == 0 {
        return None;
    }
    let mut buckets: Vec<Vec<Uuid>> = Vec::new();
    let mut cur: Vec<Uuid> = Vec::new();
    let mut cur_chunks = 0u64;
    for (id, chunks) in counts {
        let n = u64::try_from(*chunks).unwrap_or(0);
        if n == 0 {
            continue;
        }
        if n > exact_max_chunks {
            return None;
        }
        if !cur.is_empty() && cur_chunks.saturating_add(n) > exact_max_chunks {
            buckets.push(std::mem::take(&mut cur));
            cur_chunks = 0;
        }
        cur.push(*id);
        cur_chunks = cur_chunks.saturating_add(n);
    }
    if !cur.is_empty() {
        buckets.push(cur);
    }
    Some(buckets)
}

/// For the rest of the current transaction: the planner may not use index scans, so the dense
/// statement cannot take the HNSW index and scores every chunk of the leaf set (a bitmap scan of
/// `chunks_store_idx`, then a sort). This is the exact statement the scale harness validated
/// (`SET LOCAL enable_indexscan = off` around the unchanged `DENSE_SQL`): no rewrite of the
/// statement keeps the planner off the index as reliably, since `ORDER BY embedding <=> $1` is
/// exactly what the HNSW index answers. `SET LOCAL`, so it never leaks to the pooled connection.
pub async fn set_exact_scan(conn: &mut sqlx::PgConnection) -> Result<()> {
    sqlx::query("SELECT set_config('enable_indexscan', 'off', true)")
        .execute(&mut *conn)
        .await?;
    Ok(())
}

/// The `SET LOCAL` statement [`set_hnsw_scan`] runs (`hnsw.iterative_scan` +
/// `hnsw.ef_search`). Kept as a constant so the SQL text is unit-tested without a database.
pub const SET_HNSW_SCAN_SQL: &str = "SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true), \
     set_config('hnsw.ef_search', $1, true)";

/// The `SET LOCAL` statement [`set_ivfflat_probes`] runs (`ivfflat.probes`).
pub const SET_IVFFLAT_PROBES_SQL: &str = "SELECT set_config('ivfflat.probes', $1, true)";

/// For the rest of the current transaction: HNSW scans continue past `hnsw.ef_search` while the
/// filters reject rows (`iterative_scan = relaxed_order`), with `ef_search` candidates per step.
/// `set_config(..., true)` is `SET LOCAL`, so the setting never leaks to the pooled connection's
/// next user. These are HNSW GUCs: the planner ignores them when the vector index it picks is an
/// IVFFlat index — set `ivfflat.probes` with [`set_ivfflat_probes`] for an IVFFlat plan.
pub async fn set_hnsw_scan(conn: &mut sqlx::PgConnection, ef_search: u32) -> Result<()> {
    sqlx::query(SET_HNSW_SCAN_SQL)
        .bind(ef_search.clamp(MIN_EF_SEARCH, MAX_EF_SEARCH).to_string())
        .execute(&mut *conn)
        .await?;
    Ok(())
}

/// For the rest of the current transaction: the number of IVFFlat lists scanned per query
/// (`ivfflat.probes`, `STRATA_IVFFLAT_PROBES`). `SET LOCAL`, so it never leaks to the pooled
/// connection's next user. An HNSW plan ignores `ivfflat.probes`; [`set_hnsw_scan`] sets the
/// HNSW equivalents.
pub async fn set_ivfflat_probes(conn: &mut sqlx::PgConnection, probes: u32) -> Result<()> {
    sqlx::query(SET_IVFFLAT_PROBES_SQL)
        .bind(
            probes
                .clamp(MIN_IVFFLAT_PROBES, MAX_IVFFLAT_PROBES)
                .to_string(),
        )
        .execute(&mut *conn)
        .await?;
    Ok(())
}

/// Applies the configured `ivfflat.probes` inside the current transaction when set (0 = off).
async fn apply_ivfflat_probes(conn: &mut sqlx::PgConnection, probes: u32) -> Result<()> {
    if probes > 0 {
        set_ivfflat_probes(conn, probes).await?;
    }
    Ok(())
}

/// (chunk_id, cosine similarity = 1 − distance), best first, among `filter`'s chunks of
/// `owners`' `leaves` (another tenant's leaves are skipped). `DEFAULT_EF_SEARCH`.
pub async fn dense_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    q: &[f32],
    limit: i64,
    filter: &ChunkFilter,
) -> Result<Vec<(Uuid, f32)>> {
    dense_search_ef(pool, owners, leaves, q, limit, filter, DEFAULT_EF_SEARCH).await
}

/// `dense_search` with an explicit `hnsw.ef_search`, always on the HNSW path.
pub async fn dense_search_ef(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    q: &[f32],
    limit: i64,
    filter: &ChunkFilter,
    ef_search: u32,
) -> Result<Vec<(Uuid, f32)>> {
    dense_search_path(
        pool,
        owners,
        leaves,
        q,
        limit,
        filter,
        ef_search,
        DensePath::Hnsw,
        0,
    )
    .await
}

/// Total chunks over every store (`stores.content_chunks` is trigger-maintained, migration 0020).
/// Used to choose the global ANN path when the searched leaf set holds most of the table.
pub async fn total_content_chunks(pool: &sqlx::PgPool) -> Result<i64> {
    let n: i64 = sqlx::query_scalar("SELECT coalesce(sum(content_chunks), 0)::bigint FROM stores")
        .fetch_one(pool)
        .await?;
    Ok(n)
}

/// Global ANN dense search for large leaf sets: an unfiltered inner ANN scan (the vector index is
/// chosen by the planner) overfetched by `overfetch_factor` and a 2x margin, then leaf/owner-scoped
/// in the outer query. `overfetch_factor` = ceil(total chunks / leaf chunks). Owner/leaf scoping
/// stays in SQL, so only authorized leaves' chunks are ever returned.
#[allow(clippy::too_many_arguments)]
pub async fn dense_global_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    q: &[f32],
    limit: i64,
    ef_search: u32,
    overfetch_factor: i64,
    ivfflat_probes: u32,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 {
        return Ok(Vec::new());
    }
    let owners = owners.into().ids();
    let factor = overfetch_factor.max(1);
    let inner = limit
        .saturating_mul(factor)
        .saturating_mul(2)
        .saturating_add(64)
        .clamp(limit, 50_000);
    let mut tx = pool.begin().await?;
    set_hnsw_scan(&mut tx, ef_search).await?;
    apply_ivfflat_probes(&mut tx, ivfflat_probes).await?;
    let rows: Vec<(Uuid, f64)> = sqlx::query_as::<_, (Uuid, f64)>(DENSE_GLOBAL_SQL)
        .bind(Vector::from(q.to_vec()))
        .bind(leaves)
        .bind(inner)
        .bind(owners)
        .bind(limit)
        .fetch_all(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(rows.into_iter().map(|(id, sim)| (id, sim as f32)).collect())
}

/// `dense_search_ef` on the given path: the same statement and owner scoping either way; `path`
/// only sets the transaction's planner settings (`set_hnsw_scan` / `set_exact_scan`). Runs in its
/// own short transaction, the scope of the `SET LOCAL`s.
#[allow(clippy::too_many_arguments)]
pub async fn dense_search_path(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    q: &[f32],
    limit: i64,
    filter: &ChunkFilter,
    ef_search: u32,
    path: DensePath,
    ivfflat_probes: u32,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 {
        return Ok(Vec::new());
    }
    let owners = owners.into().ids();
    let mut tx = pool.begin().await?;
    match path {
        DensePath::Hnsw => {
            set_hnsw_scan(&mut tx, ef_search).await?;
            apply_ivfflat_probes(&mut tx, ivfflat_probes).await?;
        }
        DensePath::Exact => set_exact_scan(&mut tx).await?,
    }
    let query = if filter.is_empty() {
        sqlx::query_as::<_, (Uuid, f64)>(DENSE_SQL)
    } else {
        sqlx::query_as::<_, (Uuid, f64)>(DENSE_FILTERED_SQL)
    };
    let mut query = query
        .bind(Vector::from(q.to_vec()))
        .bind(leaves)
        .bind(limit)
        .bind(owners);
    if !filter.is_empty() {
        query = query
            .bind(filter.source_ids.as_deref())
            .bind(filter.metadata.as_ref().map(Json))
            .bind(filter.exclude_chunks.as_slice())
            .bind(filter.sources.as_deref());
    }
    let rows: Vec<(Uuid, f64)> = query.fetch_all(&mut *tx).await?;
    tx.commit().await?;
    Ok(rows.into_iter().map(|(id, sim)| (id, sim as f32)).collect())
}

/// (chunk_id, ts_rank_cd), best first, among `filter`'s chunks of `owners`' `leaves`. A chunk matches if it contains ANY
/// query lexeme. Text without lexemes (empty, punctuation only) → [].
pub async fn lexical_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    text: &str,
    limit: i64,
    filter: &ChunkFilter,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 || text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let query = if filter.is_empty() {
        sqlx::query_as::<_, (Uuid, f32)>(LEXICAL_SQL)
    } else {
        sqlx::query_as::<_, (Uuid, f32)>(LEXICAL_FILTERED_SQL)
    };
    let mut query = query
        .bind(text)
        .bind(leaves)
        .bind(limit)
        .bind(owners.into().ids());
    if !filter.is_empty() {
        query = query
            .bind(filter.source_ids.as_deref())
            .bind(filter.metadata.as_ref().map(Json))
            .bind(filter.exclude_chunks.as_slice())
            .bind(filter.sources.as_deref());
    }
    let rows: Vec<(Uuid, f32)> = query.fetch_all(pool).await?;
    Ok(rows)
}

/// AND-of-terms lexical search (every non-stopword content lexeme required), the large-corpus
/// variant of [`lexical_search`]: index-fast where the OR list is not. Same owner scoping,
/// filters and limit.
pub async fn lexical_all_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    text: &str,
    limit: i64,
    filter: &ChunkFilter,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 || text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let query = if filter.is_empty() {
        sqlx::query_as::<_, (Uuid, f32)>(LEXICAL_AND_SQL)
    } else {
        sqlx::query_as::<_, (Uuid, f32)>(LEXICAL_FILTERED_AND_SQL)
    };
    let mut query = query
        .bind(text)
        .bind(leaves)
        .bind(limit)
        .bind(owners.into().ids());
    if !filter.is_empty() {
        query = query
            .bind(filter.source_ids.as_deref())
            .bind(filter.metadata.as_ref().map(Json))
            .bind(filter.exclude_chunks.as_slice())
            .bind(filter.sources.as_deref());
    }
    let rows: Vec<(Uuid, f32)> = query.fetch_all(pool).await?;
    Ok(rows)
}

/// (chunk_id, ts_rank_cd), best first, among `filter`'s chunks of `owners`' `leaves`, matching on
/// the English-stemmed `chunks.tsv_english` (migration 0027) with an 'english'-stemmed query, so
/// "cranes" finds "crane". Same owner scoping, filters and limit as `lexical_search`. Only used
/// when `STRATA_LEXICAL_STEM` is on (see `search::search_groups_ef`); text without (non-stopword)
/// lexemes -> [].
pub async fn lexical_stem_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    text: &str,
    limit: i64,
    filter: &ChunkFilter,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 || text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let query = if filter.is_empty() {
        sqlx::query_as::<_, (Uuid, f32)>(LEXICAL_STEM_SQL)
    } else {
        sqlx::query_as::<_, (Uuid, f32)>(LEXICAL_STEM_FILTERED_SQL)
    };
    let mut query = query
        .bind(text)
        .bind(leaves)
        .bind(limit)
        .bind(owners.into().ids());
    if !filter.is_empty() {
        query = query
            .bind(filter.source_ids.as_deref())
            .bind(filter.metadata.as_ref().map(Json))
            .bind(filter.exclude_chunks.as_slice())
            .bind(filter.sources.as_deref());
    }
    let rows: Vec<(Uuid, f32)> = query.fetch_all(pool).await?;
    Ok(rows)
}

/// Document ids of the given chunk ids, without their text, owner-scoped like every other helper
/// in this module: chunk ids of stores not `owners`' are skipped. The min-rank candidate ordering
/// uses it to group the retrieval lists' leading chunks by document before fetching any chunk
/// text.
const CHUNK_DOCUMENTS_SQL: &str = "SELECT c.id, c.document_id FROM chunks c \
    JOIN stores s ON s.id = c.store_id \
    WHERE c.id = ANY($1) AND s.tenant = ANY($2)";

pub async fn chunk_documents(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    ids: &[Uuid],
) -> Result<HashMap<Uuid, Uuid>> {
    if ids.is_empty() {
        return Ok(HashMap::new());
    }
    let rows: Vec<(Uuid, Uuid)> = sqlx::query_as(CHUNK_DOCUMENTS_SQL)
        .bind(ids)
        .bind(owners.into().ids())
        .fetch_all(pool)
        .await?;
    Ok(rows.into_iter().collect())
}

pub async fn fetch_chunks<'e, E: sqlx::PgExecutor<'e>>(
    db: E,
    owners: impl Into<Owners>,
    ids: &[Uuid],
) -> Result<Vec<ChunkText>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let rows: Vec<ChunkText> = sqlx::query_as(FETCH_SQL)
        .bind(ids)
        .bind(owners.into().ids())
        .fetch_all(db)
        .await?;
    Ok(rows)
}

/// Every chunk of `document_ids` in the same owner scope as [`fetch_chunks`], ordered by
/// document id and `ord`. Used by `/api/ask` document-context expansion (`cfg.ask_expand_documents`).
pub async fn fetch_document_chunks<'e, E: sqlx::PgExecutor<'e>>(
    db: E,
    owners: impl Into<Owners>,
    document_ids: &[Uuid],
) -> Result<Vec<ChunkText>> {
    if document_ids.is_empty() {
        return Ok(Vec::new());
    }
    let rows: Vec<ChunkText> = sqlx::query_as(
        "SELECT c.id AS chunk_id, c.document_id, c.store_id, s.tenant AS owner, c.ord, c.text, \
                c.page_start, c.page_end, d.source, d.title, d.source_id, d.source_run, \
                d.metadata, d.topic_keys \
         FROM chunks c JOIN documents d ON d.id = c.document_id \
         JOIN stores s ON s.id = c.store_id \
         WHERE c.document_id = ANY($1) AND s.tenant = ANY($2) \
         ORDER BY c.document_id, c.ord",
    )
    .bind(document_ids)
    .bind(owners.into().ids())
    .fetch_all(db)
    .await?;
    Ok(rows)
}

/// [`fetch_document_chunks`], which the database stops after `within`.
pub async fn fetch_document_chunks_within(
    pool: &sqlx::PgPool,
    owners: Owners,
    document_ids: &[Uuid],
    within: Duration,
) -> Result<Vec<ChunkText>> {
    if document_ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut tx = super::begin_within(pool, within).await?;
    let rows = fetch_document_chunks(&mut *tx, owners, document_ids).await?;
    tx.commit().await?;
    Ok(rows)
}

/// The `per_doc` chunks of each document most similar (cosine) to `qvec`, in similarity order:
/// `(document_id, text)` rows ordered by document then rank. Used to build a shortlisted
/// document's cross-encoder passage from the chunks nearest the question rather than from the
/// chunk with the most question terms: measured on the 2026-12-26 v12 zero-recall replays, the
/// answering chunk was often NOT the term-overlap chunk (`qst_0091`: answering chunk 3rd by
/// overlap, 1st by dense similarity, CE 0.97 vs 0.59; `qst_0110`: best CE chunk 9th of 12 by
/// overlap, 2nd by similarity; the top-2 chunks together scored 0.87-0.99 against 0.44 for the
/// overlap chunk). Owner-scoped like the searches.
pub async fn fetch_document_chunks_by_similarity(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    document_ids: &[Uuid],
    qvec: &[f32],
    per_doc: usize,
) -> Result<Vec<(Uuid, String)>> {
    if document_ids.is_empty() || per_doc == 0 || qvec.is_empty() {
        return Ok(Vec::new());
    }
    let rows: Vec<(Uuid, String)> = sqlx::query_as(
        "SELECT document_id, text FROM ( \
             SELECT c.document_id, c.text, \
                    row_number() OVER (PARTITION BY c.document_id ORDER BY c.embedding <=> $1, c.ord, c.id) AS rn \
             FROM chunks c JOIN stores s ON s.id = c.store_id \
             WHERE c.document_id = ANY($2) AND s.tenant = ANY($3) \
         ) t WHERE rn <= $4 ORDER BY document_id, rn",
    )
    .bind(Vector::from(qvec.to_vec()))
    .bind(document_ids)
    .bind(owners.into().ids())
    .bind(per_doc as i64)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

/// AND-of-terms stemmed lexical search; the large-corpus variant of [`lexical_stem_search`].
pub async fn lexical_stem_all_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    text: &str,
    limit: i64,
    filter: &ChunkFilter,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 || text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let query = if filter.is_empty() {
        sqlx::query_as::<_, (Uuid, f32)>(LEXICAL_STEM_AND_SQL)
    } else {
        sqlx::query_as::<_, (Uuid, f32)>(LEXICAL_STEM_FILTERED_AND_SQL)
    };
    let mut query = query
        .bind(text)
        .bind(leaves)
        .bind(limit)
        .bind(owners.into().ids());
    if !filter.is_empty() {
        query = query
            .bind(filter.source_ids.as_deref())
            .bind(filter.metadata.as_ref().map(Json))
            .bind(filter.exclude_chunks.as_slice())
            .bind(filter.sources.as_deref());
    }
    let rows: Vec<(Uuid, f32)> = query.fetch_all(pool).await?;
    Ok(rows)
}

/// Large-corpus lexical search: an AND cascade over the query's content lexemes.
///
/// The whole-query AND (all lexemes) is index-fast and precise; when it matches nothing the
/// cascade drops to the longest / most identifier-like lexemes (a prefix of 6, 5, 4, 3, 2 terms)
/// and stops at the first non-empty list. Every AND of 2+ terms is selective (measured 10-100 ms
/// on the 2.5M-chunk ERB corpus, versus >120 s for the OR statement). `stemmed` uses the
/// English-stemmed column and config. Returns `[]` when no prefix matches.
pub async fn lexical_cascade_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    text: &str,
    limit: i64,
    filter: &ChunkFilter,
    stemmed: bool,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 || text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let lexeme_sql = if stemmed {
        "SELECT DISTINCT l FROM unnest(tsvector_to_array(to_tsvector('english', $1))) AS l"
    } else {
        "SELECT DISTINCT l FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) AS l \
         WHERE to_tsvector('english', l) <> ''::tsvector"
    };
    let mut lexemes: Vec<String> = sqlx::query_scalar(lexeme_sql)
        .bind(text)
        .fetch_all(pool)
        .await?;
    if lexemes.is_empty() {
        return Ok(Vec::new());
    }
    // Longest first, identifiers (with a digit) first among equal shapes: the most selective terms
    // survive when a prefix is tried.
    let key = |l: &str| -> (u8, usize) {
        (
            u8::from(l.chars().any(|c| c.is_ascii_digit())),
            l.chars().count(),
        )
    };
    lexemes.sort_by(|a, b| key(b).cmp(&key(a)).then_with(|| a.cmp(b)));
    let n = lexemes.len();
    let mut tries: Vec<usize> = Vec::new();
    if n == 1 {
        // A single-lexeme question ("What is Dune?") has no AND pair: query it directly instead
        // of returning an empty lexical list without running SQL.
        tries.push(1);
    } else if n >= 2 {
        tries.push(n);
    }
    for k in [6usize, 5, 4, 3, 2] {
        if k < n && k >= 2 && !tries.contains(&k) {
            tries.push(k);
        }
    }
    let owners = owners.into().ids();
    // Union the prefix levels instead of returning the first non-empty one: a tiny full-AND
    // match (the most selective level) used to hide every broader partial match, which is exactly
    // where a gold document with an extra/missing term lives. Higher-prefix levels get a mild
    // weight bonus; the union is deduplicated and truncated to the requested limit.
    let mut merged: HashMap<Uuid, f32> = HashMap::new();
    for (level, k) in tries.into_iter().enumerate() {
        let query = lexemes[..k]
            .iter()
            .map(|l| format!("'{}'", l.replace('\\', "").replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(" & ");
        let stmt = if stemmed {
            if filter.is_empty() {
                LEXICAL_STEM_CASCADE_SQL
            } else {
                LEXICAL_STEM_CASCADE_FILTERED_SQL
            }
        } else if filter.is_empty() {
            LEXICAL_CASCADE_SQL
        } else {
            LEXICAL_CASCADE_FILTERED_SQL
        };
        let mut q = sqlx::query_as::<_, (Uuid, f32)>(stmt)
            .bind(&query)
            .bind(leaves)
            .bind(limit)
            .bind(&owners);
        if !filter.is_empty() {
            q = q
                .bind(filter.source_ids.as_deref())
                .bind(filter.metadata.as_ref().map(Json))
                .bind(filter.exclude_chunks.as_slice())
                .bind(filter.sources.as_deref());
        }
        let rows: Vec<(Uuid, f32)> = q.fetch_all(pool).await?;
        let weight = 1.0 / (level as f32 + 1.0);
        for (id, score) in rows {
            let entry = merged.entry(id).or_insert(0.0);
            *entry += score.max(0.0) * weight + weight;
        }
        // Stop once a useful pool is assembled; the union exists to rescue a tiny full-AND
        // hit, not to run every prefix level on a healthy query.
        if merged.len() >= (limit as usize).clamp(1, 64) {
            break;
        }
    }
    let mut out: Vec<(Uuid, f32)> = merged.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(limit as usize);
    Ok(out)
}

/// Ceiling on distinct content lexemes one pair search expands: 16 lexemes form at most 120 AND
/// pairs, each a selective, index-fast match. Measured on the 54 still-zero EnterpriseRAG-Bench
/// rows: 16 content lexemes (length >= 3, non-numeric) with 500 matches per pair put the gold
/// document in the pair list for 27 of 54 rows (15 within the top 500) against 16 of 54 for the
/// previous 12-lexeme / 200-match list, whose length-ordered lexeme pick wasted slots on numeric
/// tokens and very short words.
const LEXICAL_PAIR_MAX_LEXEMES: i64 = 16;
/// Chunks fetched per AND pair before union and OR rescoring. An unordered `LIMIT` lets the GIN
/// bitmap scan stop after this many matches instead of ranking every match of a common pair.
const LEXICAL_PAIR_PER_PAIR_LIMIT: i64 = 500;

/// Large-corpus lexical search over all AND pairs of the query's content lexemes: every pair is
/// matched (selective and index-fast), the union is rescored by the OR of all lexemes, and the
/// best `limit` chunks are returned. Unlike the cascade, a full-AND miss does not hide a document
/// that matches a useful subset of terms. No chunk filters are applied (returns empty when a
/// filter is set); the unfiltered path is the flat corpus search.
const LEXICAL_PAIR_SQL: &str = "WITH lex AS ( \
    SELECT l FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) AS l \
    WHERE to_tsvector('english', l) <> ''::tsvector AND length(l) >= 3 AND l !~ '^[0-9]+$' \
    GROUP BY l ORDER BY length(l) DESC, l LIMIT $4 \
), pairs AS ( \
    SELECT quote_literal(a.l) || ' & ' || quote_literal(b.l) AS tsq \
    FROM lex a JOIN lex b ON a.l < b.l \
), scoped AS MATERIALIZED ( \
    SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($5) \
), hits AS ( \
    SELECT p.tsq, c.id FROM pairs p CROSS JOIN LATERAL ( \
        SELECT c.id FROM chunks c \
        WHERE c.store_id IN (SELECT id FROM scoped) \
          AND c.tsv @@ to_tsquery('simple', p.tsq) \
        LIMIT $6 \
    ) c \
), sizes AS ( \
    SELECT tsq, count(*) AS n FROM hits GROUP BY tsq \
), u AS ( \
    SELECT id, sum(CASE WHEN n < $6 THEN 3.0 ELSE 1.0 END)::float4 AS r \
    FROM hits JOIN sizes USING (tsq) GROUP BY id \
) \
SELECT id, r FROM u ORDER BY r DESC, id LIMIT $3";

/// Pair-AND lexical candidates for `text` over `leaves`, owner-scoped; empty when a document
/// filter is set (the filtered path keeps the existing filtered statements).
pub async fn lexical_pair_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    text: &str,
    limit: i64,
    filter: &ChunkFilter,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 || text.trim().is_empty() || !filter.is_empty() {
        return Ok(Vec::new());
    }
    let owners = owners.into().ids();
    let rows: Vec<(Uuid, f32)> = sqlx::query_as(LEXICAL_PAIR_SQL)
        .bind(text)
        .bind(leaves)
        .bind(limit)
        .bind(LEXICAL_PAIR_MAX_LEXEMES)
        .bind(&owners)
        .bind(LEXICAL_PAIR_PER_PAIR_LIMIT)
        .fetch_all(pool)
        .await?;
    Ok(rows)
}

/// Above this many searched leaves the title-dense search uses the global ANN statement (an
/// unfiltered inner scan, then leaf / owner / filter scoping in the outer query); at or below it
/// the direct filtered statement lets the planner scan the searched leaves.
pub const TITLE_DENSE_GLOBAL_MIN_LEAVES: usize = 64;

/// Which statement the title-dense leg runs for a searched leaf set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleDenseScope {
    Direct,
    Global,
}

/// The title-dense scope for `leaf_count` searched leaves.
pub fn title_dense_scope(leaf_count: usize) -> TitleDenseScope {
    if leaf_count > TITLE_DENSE_GLOBAL_MIN_LEAVES {
        TitleDenseScope::Global
    } else {
        TitleDenseScope::Direct
    }
}

/// The SQL statement the title-dense search runs for `leaf_count` searched leaves.
pub fn title_dense_sql(leaf_count: usize) -> &'static str {
    match title_dense_scope(leaf_count) {
        TitleDenseScope::Direct => TITLE_DENSE_DIRECT_SQL,
        TitleDenseScope::Global => TITLE_DENSE_GLOBAL_SQL,
    }
}

/// (chunk_id, cosine similarity), best first, at most `limit`, for the lowest-`ord` chunk of each
/// `owners`' document in `leaves` whose `title_embedding` is closest to the original query vector
/// `q_vec` (migration 0036). Applies `filter.source_ids` / `filter.sources` /
/// `filter.metadata`; documents with a NULL title embedding are skipped. Only positive
/// similarities are returned: an orthogonal or
/// opposite title vector is not a match and must not inject an arbitrary row into the RRF fusion.
/// The scope is chosen by `title_dense_scope(leaves.len())`; the global path overfetches the inner
/// ANN scan by 2x before the outer scope/filter cut, like `dense_global_search`.
pub async fn title_dense_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    q_vec: &[f32],
    limit: i64,
    filter: &ChunkFilter,
) -> Result<Vec<(Uuid, f32)>> {
    title_dense_search_ef(
        pool,
        owners,
        leaves,
        q_vec,
        limit,
        filter,
        DEFAULT_EF_SEARCH,
        1,
        0,
    )
    .await
}

/// `title_dense_search` with an explicit HNSW `ef_search` and an outer overfetch factor for the
/// global statement (the same `ceil(table_chunks / leaf_chunks)` factor `dense_global_search`
/// uses, so a searched subset of leaves still receives `limit` title hits after scoping).
#[allow(clippy::too_many_arguments)]
pub async fn title_dense_search_ef(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    q_vec: &[f32],
    limit: i64,
    filter: &ChunkFilter,
    ef_search: u32,
    overfetch_factor: i64,
    ivfflat_probes: u32,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 {
        return Ok(Vec::new());
    }
    let owners = owners.into().ids();
    let global = title_dense_scope(leaves.len()) == TitleDenseScope::Global;
    let mut tx = pool.begin().await?;
    set_hnsw_scan(&mut tx, ef_search).await?;
    apply_ivfflat_probes(&mut tx, ivfflat_probes).await?;
    let rows: Vec<(Uuid, f64)> = if global {
        let inner = limit
            .saturating_mul(overfetch_factor.max(1))
            .saturating_mul(2)
            .clamp(limit, 50_000);
        sqlx::query_as::<_, (Uuid, f64)>(TITLE_DENSE_GLOBAL_SQL)
            .bind(Vector::from(q_vec.to_vec()))
            .bind(leaves)
            .bind(inner)
            .bind(&owners)
            .bind(filter.source_ids.as_deref())
            .bind(filter.metadata.as_ref().map(Json))
            .bind(limit)
            .bind(filter.sources.as_deref())
            .fetch_all(&mut *tx)
            .await?
    } else {
        sqlx::query_as::<_, (Uuid, f64)>(TITLE_DENSE_DIRECT_SQL)
            .bind(Vector::from(q_vec.to_vec()))
            .bind(leaves)
            .bind(limit)
            .bind(&owners)
            .bind(filter.source_ids.as_deref())
            .bind(filter.metadata.as_ref().map(Json))
            .bind(filter.sources.as_deref())
            .fetch_all(&mut *tx)
            .await?
    };
    tx.commit().await?;
    Ok(rows
        .into_iter()
        .filter(|(_, sim)| *sim > 0.0)
        .map(|(id, sim)| (id, sim as f32))
        .collect())
}

/// Pair-AND title search: all AND pairs of the query's content lexemes over
/// `documents.title || documents.source`, unioned and OR-rescored. A title that matches two rare
/// query terms (a company or product name) outranks a title matching many common words. Small
/// corpora and narrow leaf sets use the plain OR statement; this is for the flat corpus. Returns
/// the same (chunk, score) shape as `title_lexical_search`.
const TITLE_PAIR_SQL: &str = "WITH lex AS ( \
    SELECT l FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) AS l \
    WHERE to_tsvector('english', l) <> ''::tsvector AND length(l) >= 3 AND l !~ '^[0-9]+$' \
    GROUP BY l ORDER BY length(l) DESC, l LIMIT $4 \
), pairs AS ( \
    SELECT quote_literal(a.l) || ' & ' || quote_literal(b.l) AS tsq \
    FROM lex a JOIN lex b ON a.l < b.l \
), scoped AS MATERIALIZED ( \
    SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($5) \
), hits AS ( \
    SELECT d.id FROM pairs p CROSS JOIN LATERAL ( \
        SELECT d.id FROM documents d \
        WHERE d.store_id IN (SELECT id FROM scoped) \
          AND to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source) @@ to_tsquery('simple', p.tsq) \
        LIMIT $6 \
    ) d \
), u AS (SELECT DISTINCT id FROM hits), \
orq AS ( \
    SELECT NULLIF(array_to_string(ARRAY(SELECT quote_literal(l) FROM lex ORDER BY l), ' | '), '')::tsquery AS t \
) \
SELECT u.id, ts_rank_cd(to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source), orq.t) AS r \
FROM u JOIN documents d ON d.id = u.id CROSS JOIN orq \
WHERE orq.t IS NOT NULL \
ORDER BY r DESC, u.id \
LIMIT $3";

/// Pair-AND title candidates over `leaves`, mapped to each document's lowest-`ord` chunk. Empty
/// when a document filter is set.
pub async fn title_pair_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    text: &str,
    limit: i64,
    filter: &ChunkFilter,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 || text.trim().is_empty() || !filter.is_empty() {
        return Ok(Vec::new());
    }
    let owners = owners.into().ids();
    let docs: Vec<(Uuid, f32)> = sqlx::query_as(TITLE_PAIR_SQL)
        .bind(text)
        .bind(leaves)
        .bind(limit)
        .bind(LEXICAL_PAIR_MAX_LEXEMES)
        .bind(&owners)
        .bind(LEXICAL_PAIR_PER_PAIR_LIMIT / 2)
        .fetch_all(pool)
        .await?;
    if docs.is_empty() {
        return Ok(Vec::new());
    }
    let ids: Vec<Uuid> = docs.iter().map(|(id, _)| *id).collect();
    let rows: Vec<(Uuid, Uuid)> = sqlx::query_as(
        "SELECT DISTINCT ON (document_id) id, document_id FROM chunks \
         WHERE document_id = ANY($1) ORDER BY document_id, ord",
    )
    .bind(&ids)
    .fetch_all(pool)
    .await?;
    let mut chunk_of: HashMap<Uuid, Uuid> = rows.into_iter().map(|(c, d)| (d, c)).collect();
    let mut out = Vec::new();
    for (doc, score) in docs {
        if let Some(chunk) = chunk_of.remove(&doc) {
            out.push((chunk, score));
        }
    }
    Ok(out)
}

/// Adjacent-word phrase title search: each phrase is an exact `<->` phrase match over
/// `documents.title || documents.source`, ranked per phrase and fused by RRF across phrases. An
/// exact name phrase in a title (`Satellite Grove`) wins even when common words in the same
/// query match thousands of titles. Returns the same (chunk, score) shape as
/// `title_lexical_search`; empty when a document filter is set.
const TITLE_PHRASE_SQL: &str = "WITH phrases AS ( \
    SELECT DISTINCT p FROM unnest($1::text[]) AS p \
), scoped AS MATERIALIZED ( \
    SELECT s.id FROM stores s WHERE s.id = ANY($2) AND s.tenant = ANY($4) \
), hits AS ( \
    SELECT p.p, picked.id, picked.r \
    FROM phrases p CROSS JOIN LATERAL ( \
        SELECT d.id, \
               ts_rank_cd(to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source), to_tsquery('simple', p.p)) AS r \
        FROM documents d \
        WHERE d.store_id IN (SELECT id FROM scoped) \
          AND to_tsvector('simple', coalesce(d.title, '') || ' ' || d.source) @@ to_tsquery('simple', p.p) \
        ORDER BY r DESC, d.id \
        LIMIT $5 \
    ) picked \
), ranked AS ( \
    SELECT id, row_number() OVER (PARTITION BY p ORDER BY r DESC, id) AS rn FROM hits \
), fused AS ( \
    SELECT id, sum(1.0 / (60.0 + rn))::float4 AS score \
    FROM ranked GROUP BY id ORDER BY score DESC, id LIMIT $3 \
) SELECT id, score FROM fused";

/// Phrase-matched title candidates for `phrases` (each a `to_tsquery` phrase string), fused by RRF
/// across the per-phrase rankings and mapped to each document's lowest-`ord` chunk.
pub async fn title_phrase_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    phrases: &[String],
    limit: i64,
    filter: &ChunkFilter,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 || phrases.is_empty() || !filter.is_empty() {
        return Ok(Vec::new());
    }
    let owners = owners.into().ids();
    let docs: Vec<(Uuid, f32)> = sqlx::query_as(TITLE_PHRASE_SQL)
        .bind(phrases)
        .bind(leaves)
        .bind(limit)
        .bind(&owners)
        .bind(LEXICAL_PAIR_PER_PAIR_LIMIT / 10)
        .fetch_all(pool)
        .await?;
    if docs.is_empty() {
        return Ok(Vec::new());
    }
    let ids: Vec<Uuid> = docs.iter().map(|(id, _)| *id).collect();
    let rows: Vec<(Uuid, Uuid)> = sqlx::query_as(
        "SELECT DISTINCT ON (document_id) id, document_id FROM chunks \
         WHERE document_id = ANY($1) ORDER BY document_id, ord",
    )
    .bind(&ids)
    .fetch_all(pool)
    .await?;
    let mut chunk_of: HashMap<Uuid, Uuid> = rows.into_iter().map(|(c, d)| (d, c)).collect();
    let mut out = Vec::new();
    for (doc, score) in docs {
        if let Some(chunk) = chunk_of.remove(&doc) {
            out.push((chunk, score));
        }
    }
    Ok(out)
}

/// Document-title lexical search: the same OR list (small leaf sets) or AND cascade (large leaf
/// sets) over `documents.title || documents.source` via the expression GIN index. Returns one
/// result per matched document (its lowest-`ord` chunk), in title-rank order.
pub async fn title_lexical_search(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    text: &str,
    limit: i64,
    filter: &ChunkFilter,
    cascade: bool,
) -> Result<Vec<(Uuid, f32)>> {
    if leaves.is_empty() || limit <= 0 || text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let owners = owners.into().ids();
    let mut docs: Vec<(Uuid, f32)> = Vec::new();
    if !cascade {
        let stmt = if filter.is_empty() {
            TITLE_OR_SQL
        } else {
            TITLE_OR_FILTERED_SQL
        };
        let mut q = sqlx::query_as::<_, (Uuid, f32)>(stmt)
            .bind(text)
            .bind(leaves)
            .bind(limit)
            .bind(&owners);
        if !filter.is_empty() {
            q = q
                .bind(filter.source_ids.as_deref())
                .bind(filter.metadata.as_ref().map(Json))
                .bind(filter.sources.as_deref());
        }
        docs = q.fetch_all(pool).await?;
    } else {
        let lexemes: Vec<String> = sqlx::query_scalar(
            "SELECT DISTINCT l FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) AS l \
             WHERE to_tsvector('english', l) <> ''::tsvector",
        )
        .bind(text)
        .fetch_all(pool)
        .await?;
        let key = |l: &str| -> (u8, usize) {
            (
                u8::from(l.chars().any(|c| c.is_ascii_digit())),
                l.chars().count(),
            )
        };
        let mut lexemes = lexemes;
        lexemes.sort_by(|a, b| key(b).cmp(&key(a)).then_with(|| a.cmp(b)));
        let n = lexemes.len();
        let mut tries: Vec<usize> = Vec::new();
        if n >= 2 {
            tries.push(n);
        }
        for k in [6usize, 5, 4, 3, 2] {
            if k < n && k >= 2 && !tries.contains(&k) {
                tries.push(k);
            }
        }
        for k in tries {
            let query = lexemes[..k]
                .iter()
                .map(|l| format!("'{}'", l.replace('\\', "").replace('\'', "''")))
                .collect::<Vec<_>>()
                .join(" & ");
            let stmt = if filter.is_empty() {
                TITLE_CASCADE_SQL
            } else {
                TITLE_CASCADE_FILTERED_SQL
            };
            let mut q = sqlx::query_as::<_, (Uuid, f32)>(stmt)
                .bind(&query)
                .bind(leaves)
                .bind(limit)
                .bind(&owners);
            if !filter.is_empty() {
                q = q
                    .bind(filter.source_ids.as_deref())
                    .bind(filter.metadata.as_ref().map(Json))
                    .bind(filter.sources.as_deref());
            }
            docs = q.fetch_all(pool).await?;
            if !docs.is_empty() {
                break;
            }
        }
    }
    if docs.is_empty() {
        return Ok(Vec::new());
    }
    let ids: Vec<Uuid> = docs.iter().map(|(id, _)| *id).collect();
    let rows: Vec<(Uuid, Uuid)> = sqlx::query_as(
        "SELECT DISTINCT ON (document_id) id, document_id FROM chunks \
         WHERE document_id = ANY($1) ORDER BY document_id, ord",
    )
    .bind(&ids)
    .fetch_all(pool)
    .await?;
    let mut chunk_of: HashMap<Uuid, Uuid> = rows.into_iter().map(|(c, d)| (d, c)).collect();
    let mut out = Vec::new();
    for (doc, score) in docs {
        if let Some(chunk) = chunk_of.remove(&doc) {
            out.push((chunk, score));
        }
    }
    Ok(out)
}

/// Outcome of [`ensure_vector_indexes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorIndexReport {
    pub chunks_hnsw_created: bool,
    pub titles_hnsw_created: bool,
    /// Indexes an interrupted concurrent build left behind.
    pub invalid_dropped: Vec<String>,
    pub ivfflat_dropped: Vec<String>,
}

/// Ensures the HNSW indexes the dense statements are written for: `chunks_embedding_hnsw`
/// (migration 0009) and `documents_title_embedding_hnsw` (migration 0036). A restored or
/// hand-built database can miss one, or hold one that an interrupted `CREATE INDEX CONCURRENTLY`
/// left invalid: writers keep that up to date, but no search uses it.
///
/// Only a valid, complete HNSW index on the plain column with the operator class of the statements
/// counts. An index on an expression such as `embedding::halfvec(1024)` does not answer them.
///
/// Indexes are built and dropped `CONCURRENTLY`, so the caller must run this outside a transaction,
/// on a connection with no statement timeout. With `drop_ivfflat`, IVFFlat indexes on
/// `chunks.embedding` are dropped, so the planner cannot pick a low-probe scan; never before a valid
/// HNSW index is seen in the catalog.
pub async fn ensure_vector_indexes(
    pool: &sqlx::PgPool,
    drop_ivfflat: bool,
) -> Result<VectorIndexReport> {
    let mut invalid_dropped = Vec::new();
    let chunks_hnsw_created =
        ensure_hnsw(pool, "chunks", "embedding", &mut invalid_dropped).await?;
    let titles_hnsw_created =
        ensure_hnsw(pool, "documents", "title_embedding", &mut invalid_dropped).await?;
    let mut ivfflat_dropped = Vec::new();
    if drop_ivfflat {
        for index in vector_indexes(pool, "chunks", "embedding").await? {
            if index.method == "ivfflat" {
                drop_index(pool, &index.name).await?;
                ivfflat_dropped.push(index.name);
            }
        }
    }
    Ok(VectorIndexReport {
        chunks_hnsw_created,
        titles_hnsw_created,
        invalid_dropped,
        ivfflat_dropped,
    })
}

/// Leaves exactly the state [`ensure_vector_indexes`] promises for one column, or fails. True when
/// it built the index.
async fn ensure_hnsw(
    pool: &sqlx::PgPool,
    table: &str,
    column: &str,
    invalid_dropped: &mut Vec<String>,
) -> Result<bool> {
    let mut found = false;
    for index in vector_indexes(pool, table, column).await? {
        if index.method != "hnsw" || !index.answers {
            continue;
        }
        if index.valid {
            found = true;
        } else if index.building {
            // also invalid, but only until that build ends
            return Err(StrataError::Conflict {
                message: format!("another session is building the index {}", index.name),
                retryable: false,
            });
        } else {
            drop_index(pool, &index.name).await?;
            invalid_dropped.push(index.name);
        }
    }
    if found {
        return Ok(false);
    }
    // No IF NOT EXISTS: an index of this name that does not answer the statements must be an error
    // and not pass for the one that is missing.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "CREATE INDEX CONCURRENTLY {table}_{column}_hnsw \
         ON {table} USING hnsw ({column} vector_cosine_ops)"
    )))
    .execute(pool)
    .await?;
    let ready = vector_indexes(pool, table, column)
        .await?
        .iter()
        .any(|i| i.method == "hnsw" && i.answers && i.valid);
    if !ready {
        return Err(StrataError::Model(format!(
            "the new HNSW index on {table}.{column} is not valid"
        )));
    }
    Ok(true)
}

/// A vector index over one column, plain or inside an expression.
#[derive(sqlx::FromRow)]
struct VectorIndex {
    name: String,
    method: String,
    /// On the plain column, over every row, with `vector_cosine_ops`: it answers
    /// `ORDER BY column <=> $1`.
    answers: bool,
    valid: bool,
    /// Some session is building it now.
    building: bool,
}

async fn vector_indexes(
    pool: &sqlx::PgPool,
    table: &str,
    column: &str,
) -> Result<Vec<VectorIndex>> {
    Ok(sqlx::query_as(
        "SELECT c.relname::text AS name, am.amname::text AS method, \
                pg_get_indexdef(i.indexrelid, 1, false) = $2 AND i.indpred IS NULL \
                  AND o.opcname = 'vector_cosine_ops' AS answers, \
                i.indisvalid AND i.indisready AS valid, \
                EXISTS (SELECT 1 FROM pg_stat_progress_create_index p \
                        WHERE p.index_relid = i.indexrelid) AS building \
         FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid \
         JOIN pg_am am ON am.oid = c.relam JOIN pg_opclass o ON o.oid = i.indclass[0] \
         WHERE i.indrelid = to_regclass($1) AND am.amname IN ('hnsw', 'ivfflat') \
           AND pg_get_indexdef(i.indexrelid, 1, false) ~ ('\\m' || $2 || '\\M') \
         ORDER BY c.relname",
    )
    .bind(table)
    .bind(column)
    .fetch_all(pool)
    .await?)
}

async fn drop_index(pool: &sqlx::PgPool, name: &str) -> Result<()> {
    let quoted = format!("\"{}\"", name.replace('"', "\"\""));
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP INDEX CONCURRENTLY IF EXISTS {quoted}"
    )))
    .execute(pool)
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: usize) -> Vec<Uuid> {
        (0..n).map(|_| Uuid::now_v7()).collect()
    }

    #[test]
    fn exact_buckets_splits_by_the_threshold_and_rejects_an_oversized_leaf() {
        let ids = ids(4);
        let counts = vec![(ids[0], 1), (ids[1], 1), (ids[2], 1), (ids[3], 0)];
        assert_eq!(
            exact_buckets(&counts, 2),
            Some(vec![vec![ids[0], ids[1]], vec![ids[2]]])
        );
        assert_eq!(
            exact_buckets(&counts, 3),
            Some(vec![vec![ids[0], ids[1], ids[2]]])
        );
        assert_eq!(exact_buckets(&counts, 0), None);
        assert_eq!(
            exact_buckets(&[(ids[0], 2)], 1),
            None,
            "a 2-chunk leaf is too large"
        );
        assert_eq!(exact_buckets(&[], 10), Some(vec![]));
    }

    #[test]
    fn title_dense_scope_switches_to_global_past_the_leaf_threshold() {
        assert_eq!(title_dense_scope(0), TitleDenseScope::Direct);
        assert_eq!(
            title_dense_scope(TITLE_DENSE_GLOBAL_MIN_LEAVES),
            TitleDenseScope::Direct
        );
        assert_eq!(
            title_dense_scope(TITLE_DENSE_GLOBAL_MIN_LEAVES + 1),
            TitleDenseScope::Global
        );
        assert_eq!(title_dense_sql(1), TITLE_DENSE_DIRECT_SQL);
        assert_eq!(
            title_dense_sql(TITLE_DENSE_GLOBAL_MIN_LEAVES + 1),
            TITLE_DENSE_GLOBAL_SQL
        );
    }

    #[test]
    fn dense_transaction_settings_sql_sets_hnsw_and_ivfflat_gucs() {
        assert!(SET_HNSW_SCAN_SQL.contains("hnsw.iterative_scan"));
        assert!(SET_HNSW_SCAN_SQL.contains("hnsw.ef_search"));
        assert!(SET_HNSW_SCAN_SQL.contains("relaxed_order"));
        assert!(SET_HNSW_SCAN_SQL.contains("true"), "SET LOCAL scope");
        assert!(SET_IVFFLAT_PROBES_SQL.contains("ivfflat.probes"));
        assert!(SET_IVFFLAT_PROBES_SQL.contains("$1"));
        assert!(SET_IVFFLAT_PROBES_SQL.contains("true"), "SET LOCAL scope");
    }

    #[test]
    fn chunk_documents_is_owner_scoped_in_sql() {
        assert!(CHUNK_DOCUMENTS_SQL.contains("JOIN stores"));
        assert!(CHUNK_DOCUMENTS_SQL.contains("s.tenant = ANY($2)"));
        assert!(CHUNK_DOCUMENTS_SQL.contains("c.id = ANY($1)"));
    }

    #[test]
    fn chunk_filter_is_empty_accounts_for_sources() {
        assert!(ChunkFilter::default().is_empty());
        let sources_only = ChunkFilter {
            sources: Some(vec!["slack".to_string()]),
            ..ChunkFilter::default()
        };
        assert!(!sources_only.is_empty());
    }

    #[test]
    fn every_filtered_statement_applies_the_source_facet() {
        for (name, sql, param) in [
            ("DENSE_FILTERED_SQL", DENSE_FILTERED_SQL, "$8"),
            ("LEXICAL_FILTERED_SQL", LEXICAL_FILTERED_SQL, "$8"),
            ("LEXICAL_STEM_FILTERED_SQL", LEXICAL_STEM_FILTERED_SQL, "$8"),
            ("LEXICAL_FILTERED_AND_SQL", LEXICAL_FILTERED_AND_SQL, "$8"),
            (
                "LEXICAL_STEM_FILTERED_AND_SQL",
                LEXICAL_STEM_FILTERED_AND_SQL,
                "$8",
            ),
            (
                "LEXICAL_CASCADE_FILTERED_SQL",
                LEXICAL_CASCADE_FILTERED_SQL,
                "$8",
            ),
            (
                "LEXICAL_STEM_CASCADE_FILTERED_SQL",
                LEXICAL_STEM_CASCADE_FILTERED_SQL,
                "$8",
            ),
            ("TITLE_OR_FILTERED_SQL", TITLE_OR_FILTERED_SQL, "$7"),
            (
                "TITLE_CASCADE_FILTERED_SQL",
                TITLE_CASCADE_FILTERED_SQL,
                "$7",
            ),
            ("TITLE_DENSE_DIRECT_SQL", TITLE_DENSE_DIRECT_SQL, "$7"),
            ("TITLE_DENSE_GLOBAL_SQL", TITLE_DENSE_GLOBAL_SQL, "$8"),
        ] {
            assert!(
                sql.contains("source_id = ANY($5)"),
                "{name}: expected the source_ids facet"
            );
            let alias = if name == "TITLE_DENSE_GLOBAL_SQL" {
                "cand"
            } else {
                "d"
            };
            assert!(
                sql.contains(&format!(
                    "({param}::text[] IS NULL OR {alias}.source = ANY({param}))"
                )),
                "{name}: expected the sources facet {param}"
            );
        }
        // TITLE_DENSE_DIRECT_SQL applies the source facet in both the title and profile CTEs.
        assert_eq!(
            TITLE_DENSE_DIRECT_SQL
                .matches("($7::text[] IS NULL OR d.source = ANY($7))")
                .count(),
            2
        );
    }
}
