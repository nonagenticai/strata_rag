//! `POST /api/query` (spec §6): embed → route → leaf search → rerank.
//!
//! A query names what it searches in one of three ways: `root_id` (one tree, routed), `root_ids`
//! (several trees, each routed, the selected leaves unioned) or `leaf_ids` (exactly those leaves,
//! no routing, no pruning). Leaves may sit in different embedding models (D83): the question is
//! embedded once per model, each model's leaves are searched with its own vector, and RRF fuses
//! the lists (`search::search_groups_ef`).
//!
//! Platform knowledge (spec 2026-10-20-platform-knowledge-design.md §5-§7): `root_ids` /
//! `leaf_ids` / `root_id` may also name stores of the platform packs granted to the caller
//! (`Readable`); a default query searches the caller's own tree only. Platform leaves embed the
//! question with the platform owner's providers (one group per owner and model), and their hits
//! rank under the caller's own by `crate::precedence` (shadowing, margin, dedup), labelled with
//! `layer` and `pack`.

use crate::search::CANDIDATES;

/// Targets whose providers are resolved concurrently (each resolution may query the database).
const RESOLVE_CONCURRENCY: usize = 8;

/// Search never returns more than `CANDIDATES` rows, so a larger `top_k` is rejected, not silently capped.
pub const MAX_TOP_K: usize = CANDIDATES;

/// Widest beam one query may ask for. Routing expands the beam into provider calls
/// (`embed_select` takes `2 * beam`), so an unbounded beam would let one request fan out across the
/// whole tree; the cap is the same bound [`MAX_QUERY_STORES`] puts on how many stores a query names.
pub const MAX_BEAM: usize = MAX_QUERY_STORES;

/// Longest accepted query, in chars (a question, not a document; bounds tokenizer + laya work).
pub const MAX_QUERY_CHARS: usize = 4096;

/// Most `source_ids` one query may filter on.
pub const MAX_FILTER_SOURCE_IDS: usize = 1000;

/// Most distinct document `source` labels one query may filter on.
pub const MAX_FILTER_SOURCES: usize = 32;

/// Most stores one query may name in `root_ids` or `leaf_ids`.
pub const MAX_QUERY_STORES: usize = 256;

/// Most topic keys one query may name in `supersedes`.
pub const MAX_QUERY_SUPERSEDES: usize = 256;

mod engine;
mod graph;
mod leaves;
mod types;

// `Readable` is named only by the doc links in `db::{platform,search}`, not by any code path.
#[allow(unused_imports)]
pub(crate) use engine::{Readable, ambiguous_root, in_time};
pub use types::{
    ModelTimings, QueryRequest, QueryResponse, QueryResult, RoutingInfo, StageProvider,
    StageProviders, Timings, d_beam, d_max_chunks_per_document, d_min_score, d_top_k,
};

#[cfg(test)]
mod tests;
