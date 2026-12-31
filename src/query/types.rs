use uuid::Uuid;

use crate::db::summaries::SummaryHit;
use crate::expand::ExpansionInfo;
use crate::funnel::Degraded;
use crate::funnel::trace::QueryTrace;
use crate::inference::InferenceHandle;
use crate::metering::ProviderMeta;
use crate::precedence::Layer;
use crate::routing::RouteMode;
use crate::search::Scores;

// The query defaults (spec §6), defined here once: serde, `QueryRequest::new` and callers use these.
pub fn d_top_k() -> usize {
    8
}
pub fn d_beam() -> usize {
    3
}
pub fn d_min_score() -> f32 {
    0.35
}
/// Most chunks of one document a result set carries (diversity control; `0` = no cap).
pub fn d_max_chunks_per_document() -> usize {
    3
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct QueryRequest {
    pub query: String,
    #[serde(default = "d_top_k")]
    pub top_k: usize,
    /// Defaults to `RouteMode::Hybrid` (`RouteMode`'s `#[default]`).
    #[serde(default)]
    pub route_mode: RouteMode,
    #[serde(default = "d_beam")]
    pub beam: usize,
    /// Leaf budget for `route_mode: "hierarchical"` (default 10, capped at `MAX_QUERY_STORES`).
    #[serde(default)]
    pub max_leaves: Option<usize>,
    #[serde(default = "d_min_score")]
    pub min_score: f32,
    /// Drop results whose cross-encoder rerank score is below this value (within [0, 1]).
    /// Absent: the deployment's `STRATA_MIN_RERANK_SCORE` applies (`0` = no cutoff). `top_k` then
    /// stays a ceiling: a query may return fewer results, or none, when every candidate scores
    /// below the cutoff. Applied to the raw rerank score, before platform precedence penalties.
    /// Without effect in the document funnel (`STRATA_FUNNEL`), which scores passages.
    #[serde(default)]
    pub min_rerank_score: Option<f32>,
    /// Route from this store (one tree). At most one of `root_id` / `root_ids` / `leaf_ids`; none
    /// of them = the tenant's only root (several roots: 409 `ambiguous_root`, D90).
    #[serde(default)]
    pub root_id: Option<Uuid>,
    /// Route from each of these stores and search the union of the selected leaves.
    #[serde(default)]
    pub root_ids: Option<Vec<Uuid>>,
    /// Search exactly these leaves: no routing (`route_mode`, `beam` and `min_score` do not apply).
    /// Each must be a leaf the caller may read, or one that was split since, which stands for its
    /// present leaves (`readable_leaves`).
    #[serde(default)]
    pub leaf_ids: Option<Vec<Uuid>>,
    /// Query expansion (HyDE passage + rewrites, one chat-provider call) for the dense search; see
    /// `expand`.
    #[serde(default)]
    pub expand: bool,
    /// Ask the chat provider to listwise-select relevant documents from the fused-order candidate
    /// shortlist and return one result per selected document (reduces unrelated extras and
    /// promotes lexical candidates the cross-encoder misses). Requires a chat provider.
    #[serde(default)]
    pub llm_rerank: bool,
    /// Opt-in corpus-vocabulary research: one bounded chat call reads the first-pass candidates
    /// and adds short queries written in the corpus's own vocabulary to the dense/lexical lists.
    /// Requires a chat provider; a failed call degrades to the single-pass search.
    #[serde(default)]
    pub research: bool,
    /// Only chunks of documents whose `source_id` is one of these (non-empty list).
    #[serde(default)]
    pub source_ids: Option<Vec<String>>,
    /// Only chunks of documents whose `source` is one of these (non-empty list).
    #[serde(default)]
    pub sources: Option<Vec<String>>,
    /// Only chunks of documents whose `metadata` contains this JSON object (`@>`).
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
    /// Topic keys the caller's knowledge supersedes for this query, on top of the stored
    /// `supersedes` of its documents in the searched leaves: a platform hit whose document
    /// `topic_keys` meet them is dropped (spec platform-knowledge §6).
    #[serde(default)]
    pub supersedes: Option<Vec<String>>,
    /// Subtracted from each platform hit's rerank score, within [0, 1] (default
    /// `STRATA_PLATFORM_PENALTY`).
    #[serde(default)]
    pub platform_penalty: Option<f32>,
    /// Platform hits scoring below this after the penalty are dropped (default: none).
    #[serde(default)]
    pub platform_min_score: Option<f32>,
    /// Opt-in query-time graph augmentation: after the normal search, follow entity co-occurrence
    /// from the top result documents to bridge documents in the searched leaves, rerank them, and
    /// merge them into the results (default false; also enabled by `STRATA_GRAPH_AUGMENT`).
    #[serde(default)]
    pub graph: bool,
    /// Most chunks of any one document in the result (default 3, `0` = no cap). Diversity control,
    /// so `top_k` results are not several passages of the same document.
    #[serde(default = "d_max_chunks_per_document")]
    pub max_chunks_per_document: usize,
    /// Optional overrides of the deployment's retrieval knobs, each clamped DOWN to the deployment
    /// value (`min`): a request can make a search cheaper, never wider than the deployment allows.
    /// `rerank_candidates` is additionally floored at `top_k` (every returned row is reranked); for
    /// multi-leaf `route_mode: "hierarchical"` routing the deployment value is
    /// `max(STRATA_RERANK_CANDIDATES, STRATA_HIERARCHICAL_RERANK_CANDIDATES)`.
    #[serde(default)]
    pub rerank_candidates: Option<usize>,
    /// Optional override of the fused candidate-pool budget, clamped DOWN to the deployment's
    /// `STRATA_CANDIDATE_POOL`. A wide pool with `max_chunks_per_document: 1` retrieves at the
    /// document level: many distinct documents enter the pool, the best `rerank_candidates` are
    /// reranked.
    #[serde(default)]
    pub candidate_pool: Option<usize>,
    #[serde(default)]
    pub ef_search: Option<u32>,
    #[serde(default)]
    pub exact_scan_max_chunks: Option<u64>,
    /// Return what each stage saw and kept, as ids, ranks and scores (`crate::funnel::trace`). Only
    /// the funnel (`STRATA_FUNNEL`) makes a trace.
    #[serde(default)]
    pub trace: bool,
}

impl QueryRequest {
    /// A request with every parameter at its default.
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            top_k: d_top_k(),
            route_mode: RouteMode::default(),
            beam: d_beam(),
            max_leaves: None,
            min_score: d_min_score(),
            min_rerank_score: None,
            root_id: None,
            root_ids: None,
            leaf_ids: None,
            expand: false,
            llm_rerank: false,
            research: false,
            source_ids: None,
            sources: None,
            metadata: None,
            supersedes: None,
            platform_penalty: None,
            platform_min_score: None,
            graph: false,
            max_chunks_per_document: d_max_chunks_per_document(),
            rerank_candidates: None,
            candidate_pool: None,
            ef_search: None,
            exact_scan_max_chunks: None,
            trace: false,
        }
    }
}
#[derive(Debug, Clone, serde::Serialize)]
pub struct QueryResult {
    pub chunk_id: Uuid,
    pub document_id: Uuid,
    /// Store names from the root down to the chunk's leaf. For a platform hit: the pack key, then
    /// the path within the platform owner's tree from the pack's root (`Readable::store_path`).
    pub store_path: Vec<String>,
    /// `tenant` (the caller's own knowledge) or `platform` (a platform pack).
    pub layer: Layer,
    /// The platform hit's pack, `"<key>@<version>"`; absent for a tenant hit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pack: Option<String>,
    /// The chunk's position in its document.
    pub ord: i32,
    pub text: String,
    /// First / last page the chunk spans; `null` when the document has no pages.
    pub page_start: Option<i32>,
    pub page_end: Option<i32>,
    /// The document's `source` label and `title`, for citations.
    pub source: String,
    pub title: Option<String>,
    pub scores: Scores,
    /// The hit's document provenance (see `db::documents::SourceFields`).
    pub source_id: Option<String>,
    pub source_run: Option<String>,
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RoutingInfo {
    /// `null` when nothing was routed (`leaf_ids`).
    pub mode_used: Option<RouteMode>,
    pub leaves: Vec<Uuid>,
    pub laya_consulted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub laya_fallback: Option<String>,
    /// Matched node-summary passages from `route_mode: "hierarchical"` (empty otherwise).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub summary_hits: Vec<SummaryHit>,
    /// Ancestor/bridge summaries collected for the selected leaves (empty otherwise).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bridge: Vec<SummaryHit>,
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct Timings {
    /// The question's embedding; with `expand` this stage also covers the overlapped chat call and
    /// the variant embeddings (`expansion.ms` isolates the chat part).
    pub embed: u64,
    pub route: u64,
    pub search: u64,
    pub rerank: u64,
    pub total: u64,
}

/// One embedding model's share of a query: the leaves in that model, how long embedding the
/// question in it and searching its leaves took.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ModelTimings {
    /// `stores.embed_model` of these leaves (`"{model}@{dims}"`).
    pub embed_model: String,
    /// Which layer this model group belongs to (`tenant` or `platform`); groups fuse at
    /// candidate level by rank (RRF), never by comparing similarities across models/owners.
    pub layer: Layer,
    pub leaves: usize,
    /// The question's embedding in this model (expansion variants not included).
    pub embed: u64,
    /// This model's dense searches (they run concurrently with the other models').
    pub search: u64,
    /// How this model's leaves were searched: `"exact"` (a leaf set of at most
    /// `STRATA_EXACT_SCAN_MAX_CHUNKS` chunks) or `"hnsw"`. Absent when the model had no leaves.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<crate::db::search::DensePath>,
}

/// The provider and model behind one stage of a query or ask.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct StageProvider {
    pub provider: String,
    pub model: String,
    /// The stage was answered from the query-embedding cache: no provider call (embed only;
    /// omitted when false).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cached: bool,
}

impl From<&ProviderMeta> for StageProvider {
    fn from(m: &ProviderMeta) -> Self {
        StageProvider {
            provider: m.provider.clone(),
            model: m.model.clone(),
            cached: false,
        }
    }
}

/// Per stage, the provider configured for it in this request (absent: not configured, or the
/// stage did not run: `chat` only with `expand` or on `/api/ask`).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct StageProviders {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embed: Option<StageProvider>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank: Option<StageProvider>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat: Option<StageProvider>,
}

impl StageProviders {
    /// The embed and rerank providers of `inf`.
    pub fn of(inf: &InferenceHandle) -> Self {
        StageProviders {
            embed: inf.embed_provider().map(StageProvider::from),
            rerank: inf.rerank_provider().map(StageProvider::from),
            chat: None,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct QueryResponse {
    pub results: Vec<QueryResult>,
    pub routing: RoutingInfo,
    pub timings_ms: Timings,
    /// Which provider served each stage (`timings_ms` says how long it took). With leaves in
    /// several embedding models, `embed` names the first target store's (see `timings_by_model`).
    pub providers: StageProviders,
    /// Per embedding model searched, in target order (one entry for a single-model query).
    pub timings_by_model: Vec<ModelTimings>,
    /// Present only when the request asked for `expand`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expansion: Option<ExpansionInfo>,
    /// The stages that did less than they were asked to. Absent when all did their work. Without the
    /// funnel only a search that documents moved under says so here.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub degraded: Vec<Degraded>,
    /// Present only when the request asked for `trace` and the funnel answered.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<QueryTrace>,
}
