use std::collections::HashMap;
use std::fmt;
use std::net::SocketAddr;
use std::path::PathBuf;

use crate::error::Result;
use crate::funnel::candidates::{MAX_LEXICAL_WEIGHT, MAX_REWRITES_WEIGHT};
use crate::funnel::passages::MAX_PER_DOCUMENT;
use crate::tenant::Tenant;

use super::env::{config_err, get, licenses_path, merge_env, parse, url};
use super::redact::redact_url;
use super::secret::{ApiToken, Secret, parse_api_tokens};
use super::{
    DEFAULT_BIND, DEFAULT_DATABASE_URL, DEFAULT_EVAL_QUESTIONS, DEFAULT_LAYA_URL,
    DEFAULT_LICENSE_APP_KEYS, DEFAULT_PLATFORM_LICENSES, MAX_EXACT_SCAN_MAX_CHUNKS,
    MAX_LICENSE_CACHE_S,
};

/// One prompt shows the judge all its documents, so more of them than this would not be read.
const MAX_FUNNEL_JUDGE: usize = 100;
/// Every list of every search may hold this many documents in memory.
const MAX_FUNNEL_RETRIEVE: usize = 20_000;
/// Characters of source text in an answer prompt: room for one short document, and what a chat
/// model with a long context still reads when a question doubles it.
const MIN_FUNNEL_CONTEXT: usize = 1_000;
const MAX_FUNNEL_CONTEXT: usize = 1_000_000;
/// Characters of each document that the judge is shown: a few sentences, and a length at which
/// [`MAX_FUNNEL_JUDGE`] documents still take less than [`MAX_FUNNEL_CONTEXT`] in its one prompt.
const MIN_FUNNEL_EXCERPT: usize = 400;
const MAX_FUNNEL_EXCERPT: usize = 6_000;

/// `Debug` is hand-written so the database password never reaches a log line.
#[derive(Clone)]
pub struct Config {
    pub database_url: String,
    pub bind: SocketAddr,
    /// `STRATA_METRICS_BIND`: a second, metrics-only listener (`GET /metrics`, nothing else).
    /// `None` (unset or empty) disables it.
    pub metrics_bind: Option<SocketAddr>,
    pub leaf_max_tokens: i64,
    pub profile_alpha: f32,
    pub chunk_target: usize,
    pub chunk_overlap: usize,
    /// `STRATA_RERANK_CANDIDATES`: how many fused rows the cross-encoder scores (default 20;
    /// floored at `top_k`, capped at `search::MAX_CANDIDATES`). Measured 2026-12-11 on HotpotQA
    /// n=50: recall@5 0.96 at 10 → 0.98 at 20, no further gain at 50 while query p50 went
    /// 0.9 s → 4.7 s; 20 is the knee for single-leaf/leaf-scoped searches.
    pub rerank_candidates: usize,
    /// `STRATA_HIERARCHICAL_RERANK_CANDIDATES`: the rerank and candidate-pool budget for
    /// multi-leaf hierarchical routing (default 100, 1..=`search::MAX_CANDIDATES`). The effective
    /// budget is `max(rerank_candidates, hierarchical_rerank_candidates)` capped at
    /// `search::MAX_CANDIDATES`. Full-corpus EnterpriseRAG-Bench measured 0.447 doc recall with
    /// the 20-row default over up to 256 routed leaves (~50k docs) while summary routing reached
    /// the dense ceiling (~0.704); the wider pool lets the cross-encoder see the dense/lexical
    /// recall@50–100 range. A multi-leaf route splits the rerank into calls of at most
    /// `search::RERANK_BATCH_SIZE` passages. Single-leaf, `leaf_ids` and non-hierarchical paths
    /// keep `rerank_candidates`.
    pub hierarchical_rerank_candidates: usize,
    /// `STRATA_CANDIDATE_POOL`: how many fused candidate chunks (per dense/lexical list, and the
    /// pool the fill pass fetches) one search may draw (default 50, 1..=`search::MAX_CANDIDATES`).
    /// A wide pool with `max_chunks_per_document: 1` is document-level retrieval: hundreds of
    /// distinct candidate documents are fused, then the best `rerank_candidates` are reranked.
    /// Under `STRATA_CANDIDATE_MIN_RANK` with the LLM selector or document rerank
    /// (`max_chunks_per_document > 0`) this budget counts DOCUMENTS, so each document's up-to-3
    /// sibling chunks no longer divide the pool coverage; the per-list lookup depth is the pool
    /// clamped to `search::MAX_CANDIDATES`.
    pub candidate_pool: usize,
    /// `STRATA_PROVIDERS_FILE`: the deployment's `providers.toml`.
    pub providers_file: PathBuf,
    /// The loaded `providers_file`: set by [`Config::from_env`] (which has the env its `env:` key
    /// references resolve against); `None` from [`Config::from_map`]. Required to build an engine.
    pub deployment: Option<crate::providers::Deployment>,
    /// `STRATA_PROVIDER_KEY`: base64 of the 32-byte AES-256-GCM key sealing tenant provider keys
    /// (validated here, never printed). Required once any tenant key is stored and for the PUT API.
    pub provider_key: Option<Secret>,
    /// Most texts per ingest embed request (`STRATA_BULK_EMBED_BATCH`).
    pub embed_batch: usize,
    /// Concurrent ingest embed requests per embed provider (`STRATA_PROVIDER_BULK_CONCURRENCY`),
    /// capped at the provider's `concurrency`; separate from its query slots so ingest cannot
    /// starve queries.
    pub provider_bulk_concurrency: usize,
    pub laya_url: String,
    pub laya_token: Option<Secret>,
    pub laya_model: String,
    pub laya_timeout_ms: u64,
    /// Wall-clock budget for ALL laya calls of one query; each call is also cut at `laya_timeout_ms`.
    pub laya_query_budget_ms: u64,
    /// Bearer service tokens for the HTTP API (`STRATA_API_TOKENS`, comma list of
    /// `<tenant-uuid>:<token>` / `*:<token>`, see [`parse_api_tokens`]). Empty = no auth, which
    /// `strata serve` only allows on a loopback bind ([`Config::check_serve_auth`]); requests then
    /// still name their tenant in `X-Tenant-Id`.
    pub api_tokens: Vec<ApiToken>,
    /// `STRATA_LICENSE_INTROSPECT_URL`: the licences service's `POST /license/introspect` endpoint
    /// (full URL). Set = a bearer that matches no `STRATA_API_TOKENS` entry is introspected there
    /// and accepted as an active licence of one of `license_app_keys`, acting for the licence's
    /// tenant (`crate::api::licence`). Unset = licence auth off.
    pub license_introspect_url: Option<String>,
    /// `STRATA_LICENSE_APP_KEYS` (comma list, default [`DEFAULT_LICENSE_APP_KEYS`]): the app keys
    /// whose licences are accepted.
    pub license_app_keys: Vec<String>,
    /// Seconds an accepted licence token is reused without asking again (`STRATA_LICENSE_CACHE_S`,
    /// default 30, 0..=[`MAX_LICENSE_CACHE_S`]; 0 = introspect every request).
    pub license_cache_s: u64,
    /// Timeout of one introspect call (`STRATA_LICENSE_TIMEOUT_MS`, default 3000).
    pub license_timeout_ms: u64,
    /// Questions `POST /api/eval` scores (`STRATA_EVAL_QUESTIONS`).
    pub eval_questions: PathBuf,
    /// Tree `POST /api/eval` scores against (`STRATA_EVAL_TREE`); unset = `tree.json` next to the
    /// questions file, as `strata eval` resolves it.
    pub eval_tree: Option<PathBuf>,
    /// Seconds a probe result is reused by `/health?probe=true` (`STRATA_HEALTH_CACHE_S`, default
    /// 10; 0 = probe whenever due). A plain `/health` poll answers from the cached report and never
    /// starts a probe. `/health` is unauthenticated and probes laya and the default providers.
    pub health_cache_s: u64,
    /// `hnsw.ef_search` for the dense searches (`STRATA_HNSW_EF_SEARCH`, default 100, 1..=1000):
    /// candidates per HNSW scan step; higher = better recall, slower scan.
    pub hnsw_ef_search: u32,
    /// A leaf set whose every leaf holds at most this many chunks is searched exactly (in
    /// threshold-bounded buckets), without the HNSW index (`STRATA_EXACT_SCAN_MAX_CHUNKS`,
    /// default 5000, at most 1000000; 0 = always HNSW). A leaf over the threshold uses HNSW. See
    /// `db::search::exact_buckets`.
    pub exact_scan_max_chunks: u64,
    /// `ivfflat.probes` set per dense-search transaction (`STRATA_IVFFLAT_PROBES`, default 0 =
    /// leave the planner/DB default; 1..=32768): the number of IVFFlat lists scanned per ANN
    /// query. Applied with `SET LOCAL` beside `hnsw.iterative_scan`/`hnsw.ef_search`; the HNSW
    /// settings only take effect when the planner uses an HNSW index and are ignored by an
    /// IVFFlat plan, so a store indexed with IVFFlat needs this knob for higher recall (measured
    /// on the EnterpriseRAG-Bench store: raises dense top-12,000 gold-document reach from 45/54
    /// at probes 64 to 47/54 at probes 128). 0 leaves the database-level setting untouched.
    pub ivfflat_probes: u32,
    /// Fuse an English-stemmed lexical list as a third RRF list (`STRATA_LEXICAL_STEM`, default
    /// false): "cranes" then matches "crane". English-only; migration 0027 added the stored
    /// `chunks.tsv_english` column and its GIN index (a one-time full heap rewrite under ACCESS
    /// EXCLUSIVE on a populated table). Off until a measurement shows a recall gain; enabling it
    /// costs no rewrite. See `search::search_groups_ef`.
    pub lexical_stem: bool,
    /// Writable directory for the per-tenant whole-document BM25 indexes
    /// (`STRATA_LEXICAL_INDEX_DIR`; unset = no index and no BM25 fusion). Derived data: it can be
    /// ephemeral storage, `strata serve` rebuilds what is missing. See `crate::lexical_index`.
    pub lexical_index_dir: Option<PathBuf>,
    /// `METERING_REDIS_URL`: billing's Redis, and the one metering switch: set = every process
    /// records cost events in `metering_outbox` and `strata serve` drains them to this Redis;
    /// unset = off (`crate::metering`). May carry a password, so it is a `Secret`.
    pub metering_redis_url: Option<Secret>,
    /// `METERING_STREAM` (default `billing:costs`): the stream cost events are `XADD`ed to.
    pub metering_stream: String,
    /// Query vectors kept in the LRU (`STRATA_QUERY_EMBED_CACHE`, default 1024; 0 = off).
    pub query_embed_cache: usize,
    /// Concurrent async ingests one process runs (`STRATA_INGEST_CONCURRENCY`, default 2): a
    /// further request is a retryable 429 (`crate::ingest_jobs`).
    pub ingest_concurrency: usize,
    /// Concurrent re-embed copies one process runs (`STRATA_REEMBED_COPY_CONCURRENCY`, default
    /// 2): each one holds a permit for its whole life, and a further request is a retryable 429.
    pub reembed_copy_concurrency: usize,
    /// Concurrent semantic hierarchy builds one process runs
    /// (`STRATA_HIERARCHY_CONCURRENCY`, default 1): a further request is a retryable 429.
    pub hierarchy_concurrency: usize,
    /// Concurrent query/ask requests ONE TENANT may run in this process
    /// (`STRATA_TENANT_QUERY_CONCURRENCY`, default 8): the next one is a retryable 429 with
    /// `Retry-After`, and another tenant is unaffected.
    pub tenant_query_concurrency: usize,
    /// Background jobs (ingest, re-embed, re-embed copy) ONE TENANT may have running
    /// (`STRATA_TENANT_JOBS`, default 4): the next submit is a retryable 429, enforced in the
    /// database so it holds across replicas.
    pub tenant_jobs: usize,
    /// Most pooled Postgres connections per process (`STRATA_DB_MAX_CONNECTIONS`, default 16).
    /// The deployment's pgbouncer `pool_size` must cover this x (replicas + surge).
    pub db_max_connections: u32,
    /// Seconds an idle pooled connection is kept (`STRATA_DB_IDLE_TIMEOUT_S`, default 120). Must
    /// stay below the server-side idle reapers (pgbouncer `server_idle_timeout` 240 s, postgres
    /// `idle_session_timeout` 600 s) so the pool closes a connection before the server drops it
    /// under us (the EOF errors on the first query after an idle spell).
    pub db_idle_timeout_s: u64,
    /// Seconds before a pooled connection is recycled regardless of use
    /// (`STRATA_DB_MAX_LIFETIME_S`, default 1800).
    pub db_max_lifetime_s: u64,
    /// Milliseconds one SQL statement may run before Postgres cancels it
    /// (`STRATA_DB_STATEMENT_TIMEOUT_MS`, default 30000; 0 = off). Set on every pooled
    /// connection, never on the migration connection (a rewrite migration may legitimately run
    /// past it).
    pub db_statement_timeout_ms: u64,
    /// Milliseconds a non-streaming HTTP request may take before the API answers 408
    /// (`STRATA_REQUEST_TIMEOUT_MS`, default 60000). `/api/ask`, `/api/ask/stream`, `/health`,
    /// `/ready`, `/live` and `/metrics` are deliberately exempt (generation and probes may run
    /// long).
    pub request_timeout_ms: u64,
    /// `STRATA_PLATFORM_OWNER` (non-nil uuid): the tenant owning platform knowledge packs
    /// (`crate::platform`). Unset = platform knowledge off; every `/api/platform` route is 404.
    pub platform_owner: Option<Tenant>,
    /// `STRATA_PLATFORM_LICENSES` (comma list, default [`DEFAULT_PLATFORM_LICENSES`]): the licence
    /// ids a document ingested into a platform store may carry.
    pub platform_licenses: Vec<String>,
    /// `STRATA_PLATFORM_PENALTY` (default 0.05, within [0, 1]): subtracted from a platform hit's
    /// reranked score, so tenant knowledge wins near-ties.
    pub platform_penalty: f32,
    /// `STRATA_ASK_STRATEGY` (default `single`): the ask strategy used when a request names none
    /// (`"single"` or `"scaffold"`); a request's own `strategy` overrides it.
    pub ask_strategy: crate::scaffold::Strategy,
    /// `STRATA_ASK_EXPAND_DOCUMENTS` (default true): when true, `/api/ask` includes every chunk
    /// of each retrieved document (bounded by `ask_document_context_max_chars`) in the answer
    /// prompt, not only the matched chunks.
    pub ask_expand_documents: bool,
    /// `STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS` (default 160000): total characters of prompt
    /// source text an ask may carry when documents are expanded — the ranked chunks plus every
    /// expanded chunk added to them (the ranked chunks are counted against this cap too).
    pub ask_document_context_max_chars: usize,
    /// `STRATA_ASK_EXPANSION_FAIR` (default false): when true, document-evidence expansion
    /// allocates a fair share of the character budget to every retrieved document before any
    /// document takes the surplus (two passes), marks documents whose expansion was truncated in
    /// the prompt (`partial (k of m passages; not the whole document)`), and stitches consecutive
    /// chunks without repeating an exact suffix/prefix overlap (≥ 20 chars). Off keeps the
    /// historical rank-ordered prompt byte-identical.
    pub ask_expansion_fair: bool,
    /// `STRATA_GRAPH_AUGMENT` (default false): enable query-time graph augmentation for every
    /// query, as if the request set `graph: true`.
    pub graph_augment: bool,
    /// `STRATA_GRAPH_MAX_BRIDGE_DOCS` (default 8, 1..=32): most bridge documents graph
    /// augmentation merges per query. Kept small so a query's base results are never crowded out
    /// by entity-linked bridge documents (a bridge only enters the top `top_k` when its
    /// cross-encoder score beats the weakest base result).
    pub graph_max_bridge_docs: usize,
    /// `STRATA_MIN_RERANK_SCORE` (default 0.0, within [0, 1]): when above 0, results whose
    /// cross-encoder rerank score is below this value are dropped for every query that does not
    /// set its own `min_rerank_score` (`top_k` stays a ceiling). Without effect under
    /// `STRATA_FUNNEL`.
    pub min_rerank_score: f32,
    /// `STRATA_DOC_RERANK` (default false): document-level rerank refinement for every query —
    /// the top documents by best-chunk score are re-scored over up to `doc_rerank_chunks` of
    /// their chunks, and results are ranked one document at a time by the document's best chunk
    /// score (see `search::DocRerankOpts`).
    pub doc_rerank: bool,
    /// `STRATA_DOC_RERANK_DOCS` (default 20, 0..=200): most documents one search re-scores in the
    /// document-level refinement.
    pub doc_rerank_docs: usize,
    /// `STRATA_DOC_RERANK_CHUNKS` (default 10, 1..=64): most chunks of one document the document-
    /// level refinement scores in total (chunks already in the rerank window count).
    pub doc_rerank_chunks: usize,
    /// `STRATA_SHORT_ANSWER_EXTRACT` (default false): after generation, one bounded chat call
    /// extracts the minimal short-answer span from the prose answer
    /// (`crate::ask::refine_short_answer`); the prose body is always kept.
    pub short_answer_extract: bool,
    /// `STRATA_ASK_VERIFY` (default off): the answer-stage verification pass after a synthesis
    /// answer is generated — `supplement` appends only the facts the draft is missing
    /// (`crate::ask::refine_supplement_answer`), `additive` replaces the draft with the rewritten
    /// complete answer (`crate::ask::refine_additive_answer`), `aggregate` runs the
    /// source-by-source checklist on aggregation questions (`crate::ask::refine_aggregate_answer`).
    pub ask_verify: crate::ask::AskVerify,
    /// `STRATA_ASK_CHECKLIST` (default `off`): the deterministic evidence-checklist stage run
    /// after a synthesis answer and after any `STRATA_ASK_VERIFY` pass — `quotes` appends the
    /// uncovered source sentences verbatim with their `[n]` citations (zero extra chat calls),
    /// `repair` sends only the uncovered sentences to one bounded chat call whose bullets are
    /// appended append-only (`crate::ask::refine_checklist_answer`). Off keeps the answer
    /// byte-identical.
    pub ask_checklist: crate::ask::AskChecklist,
    /// `STRATA_ASK_FACT_QUOTES` (default false): the validated fact-quote completeness pass run
    /// after synthesis (and after any verify/checklist stage) on the non-streaming `POST /api/ask`
    /// path — one bounded chat call asks for up to 8 missing facts tied to the question's
    /// subparts as JSON `{"subpart", "source", "quote", "attribute"}`; each quote is validated as
    /// a whitespace-normalised verbatim substring of the cited source's included text, must add
    /// a value/rare term not already in the draft, and is appended deterministically as a
    /// `- <quote> [n]` bullet (at most 8, at most 1500 chars added). Fail-soft: malformed,
    /// truncated, timed-out or `NONE` replies keep the draft. Off keeps the answer
    /// byte-identical.
    pub ask_fact_quotes: bool,
    /// `STRATA_ASK_TALLY` (default false): the deterministic tally pass for counting,
    /// superlative and enumeration questions (`crate::ask::is_tally_question`). One bounded chat
    /// call returns JSON candidate items with a verbatim quote and `qualifies` flag; the code
    /// validates every quote against the cited source's included text, drops near-misses, dedupes
    /// the normalised item and computes the count or winner deterministically, replacing the
    /// draft with the grounded verdict only when the tally is non-empty. Fail-soft: malformed,
    /// truncated, timed-out or empty replies keep the draft. Off keeps the answer byte-identical.
    pub ask_tally: bool,
    /// `STRATA_ASK_GROUNDING` (default false): numeric and identifier claim grounding. Extracts
    /// numbers/units/dates/versions/identifiers from the draft (`extract_claim_tokens`), flags
    /// claims absent from the cited sources' included text (`unsupported_claims`), and makes one
    /// bounded repair chat call that corrects or removes them while keeping citations; the repair
    /// is applied only when non-empty, non-truncated, non-refusal, citing a source and still
    /// answering. Fail-soft keeps the draft. Off keeps the answer byte-identical.
    pub ask_grounding: bool,
    /// `STRATA_ASK_ABSTAIN_GUARD` (default false): false-abstention rescue. When the draft says
    /// the sources do not contain the answer but the cited sources match a question rare term or
    /// an identifier variant (suffix/prefix/component, `_`/`-` variants), one bounded chat call
    /// answers from the matched evidence lines; the rescue reply is kept only when non-empty,
    /// non-truncated, non-refusal, non-abstention, citing a source and still answering. Fail-soft
    /// keeps the original abstention. Off keeps the answer byte-identical.
    pub ask_abstain_guard: bool,
    /// `STRATA_ASK_AGG_RETRIEVAL` (default `off`): the aggregation-coverage retrieval pass —
    /// `off` keeps retrieval, prompt and response byte-identical; `topics` runs up to 4 focused
    /// sub-query retrieval steps for an aggregation question (`is_aggregation_question`), merges
    /// their documents into the ask's sources and selects by score coverage
    /// (`crate::ask::aggregate_retrieve_with`).
    pub ask_agg_retrieval: crate::ask::AskAggRetrieval,
    /// `STRATA_ASK_AGG_MAX_DOCUMENTS` (default 60, 50..=100): distinct-document ceiling of the
    /// merged aggregation evidence and its coverage selection.
    pub ask_agg_max_documents: usize,
    /// `STRATA_ASK_AGG_STEP_TOP_K` (default 5, 1..=10): hits requested per aggregation sub-query
    /// step.
    pub ask_agg_step_top_k: usize,
    /// `STRATA_ASK_AGG_SCORE_DELTA` (default 0.05, 0..=1): rerank-score band below the k-th
    /// document's score within which further documents join the answer sources.
    pub ask_agg_score_delta: f32,
    /// `STRATA_ASK_CONTINUE_TRUNCATED` (default false): when a synthesis answer ends with
    /// `finish_reason: "length"` and the request's `max_tokens` was below `MAX_ANSWER_TOKENS`,
    /// retry the generation once at `MAX_ANSWER_TOKENS` and keep the reply that did not hit
    /// `length` (or the longer text if both did). Fail-soft: a failed retry keeps the first reply.
    pub ask_continue_truncated: bool,
    /// `STRATA_ASK_SOURCE_MATCH` (default `off`): the answer-stage source-match commitment —
    /// `off` is byte-identical; `rank` appends the deterministic match line to the top-N source
    /// labels and makes one bounded chat call (`SOURCE_MATCH_PROMPT`) moving matched sources to
    /// the front of the prompt (all sources remain, renumbered `[1..]` in prompt order);
    /// `select` additionally drops documents beyond `ask_max_documents` on single-fact questions
    /// (`!is_aggregation_question`) — risk: it can drop the gold document.
    pub ask_source_match: crate::ask::AskSourceMatch,
    /// `STRATA_ASK_SOURCE_MATCH_DOCS` (default 20, 1..=50): how many top sources by selector/CE
    /// order get a deterministic match line and enter the source-match chat call.
    pub ask_source_match_docs: usize,
    /// `STRATA_ASK_MAX_DOCUMENTS` (default 0 = off, 0..=50): when above 0, a single-fact
    /// question (`!is_aggregation_question`) keeps only the first this-many documents (in the
    /// current selector/CE rank order — after source-match ranking when that flag is on) and
    /// drops the rest from `results`, `documents`, citations and the prompt; aggregation
    /// questions are exempt.
    pub ask_max_documents: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DOCS` (default 0 = off): when above 0 and a request sets
    /// `llm_rerank`, the first this-many candidate documents (retrieval order) are scored by the
    /// rerank provider on a short passage (title + evidence excerpt) before the listwise LLM
    /// selector, and the selector shortlist becomes the union of the screen's top documents and
    /// the rank-major list head (`crate::search::ScreenOpts`). 0 keeps the pre-existing
    /// retrieval-order shortlist unchanged.
    pub llm_rerank_screen_docs: usize,
    /// `STRATA_LLM_RERANK_SHORTLIST_DOCS` (default 40, 1..=`search::SCREEN_MAX_DOCS`): how many of
    /// the screen's top documents enter the LLM selector shortlist when the screen is on. With the
    /// cross-encoder final selection (`STRATA_LLM_RERANK_FINAL_CE`) and a richer final passage
    /// (`STRATA_LLM_RERANK_CE_NEAREST_CHUNKS` > 0 or `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK`), a
    /// deployment that screens N documents re-ranks the screen top-N on that passage by setting
    /// this to at least N: the bench value is `STRATA_LLM_RERANK_SHORTLIST_DOCS` equal to
    /// `STRATA_LLM_RERANK_SCREEN_DOCS` (or the single-call final selection threshold
    /// `STRATA_LLM_RERANK_BATCH_DOCS`, whichever is larger — a shortlist wider than the batch size
    /// is screened in LLM batches first on the non-CE final path).
    pub llm_rerank_shortlist_docs: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DIRECT` (default false): when the cross-encoder screen and the
    /// final cross-encoder selection score the same passage (screen dense chunk off, no nearest
    /// chunks, rich floor off, no LLM screen), skip the duplicate final CE pass and select the
    /// final documents directly from the screen's full document order (the screen's top documents
    /// first, then the rank-major head documents the screen did not score). Reuse each screened
    /// document's screen score in the final CE call for the documents whose final passage is
    /// byte-identical to the screen passage (`crate::search::ScreenOpts::screen_direct`).
    pub llm_rerank_screen_direct: bool,
    /// `STRATA_LLM_RERANK_HEAD_DOCS` (default 30, 0..=400): how many rank-major list-head
    /// documents are added to the screened shortlist.
    pub llm_rerank_head_docs: usize,
    /// `STRATA_LLM_RERANK_SCREEN_CHARS` (default 240, 40..=1000): evidence excerpt length of one
    /// screening passage.
    pub llm_rerank_screen_chars: usize,
    /// `STRATA_LLM_RERANK_FULL_CHARS` (default 0 = the 520-char evidence snippet): when above 0,
    /// the LLM selector sees the representative chunk's whole text (whitespace-collapsed, capped
    /// at this many chars) instead of the evidence snippet.
    pub llm_rerank_full_chars: usize,
    /// `STRATA_LLM_RERANK_LLM_SCREEN_DOCS` (default 0 = off): when above 0 and a request sets
    /// `llm_rerank`, the listwise LLM selector screens the top this-many candidate documents
    /// (ordered by best dense similarity) in batches before the final selection, instead of the
    /// cross-encoder screen (`crate::search::ScreenOpts::llm_docs`).
    pub llm_rerank_llm_screen_docs: usize,
    /// `STRATA_LLM_RERANK_BATCH_DOCS` (default 400, 1..=2000): documents per LLM screening batch.
    pub llm_rerank_batch_docs: usize,
    /// `STRATA_LLM_RERANK_SCREEN_PICK` (default 20, 1..=100): document numbers one screening
    /// batch may return.
    pub llm_rerank_screen_pick: usize,
    /// `STRATA_LLM_RERANK_FINAL_DOCS` (default 120, 1..=2000): most screening picks handed to the
    /// final ordering call. A 3,000-document shortlist screens into up to 160 picks (8 batches x
    /// 20); a cap below that drops the last batches' picks before the final selection.
    pub llm_rerank_final_docs: usize,
    /// `STRATA_LLM_RERANK_SCREEN_MAX_TOKENS` (default 220, 32..=2048): output budget of one
    /// screening batch reply.
    pub llm_rerank_screen_max_tokens: u32,
    /// `STRATA_LLM_RERANK_MAX_TOKENS` (default 200, 32..=2048): output budget of the final
    /// ordering call's reply.
    pub llm_rerank_max_tokens: u32,
    /// `STRATA_LLM_RERANK_TITLE_CHARS` (default 140, 20..=1000): longest document title shown in
    /// one selector excerpt.
    pub llm_rerank_title_chars: usize,
    /// `STRATA_LLM_RERANK_FINAL_INCLUSIVE` (default false): use the inclusive screening wording
    /// (include partial/related documents, when unsure include it) for the final ordering call
    /// instead of the exclusive wording (`crate::search::ScreenOpts::llm_final_inclusive`).
    pub llm_rerank_final_inclusive: bool,
    /// `STRATA_LLM_RERANK_SKIP_FINAL` (default false): skip the final LLM ordering call and
    /// rerank the screening picks' chunks directly (`crate::search::ScreenOpts::llm_skip_final`).
    pub llm_rerank_skip_final: bool,
    /// `STRATA_LLM_RERANK_FINAL_HEAD_DOCS` (default 0 = off): when above 0 and the final
    /// ordering call runs, the final call also reads the first this-many documents of the
    /// screen order (rank-major head, then the deep dense heads) besides the screening picks
    /// (`crate::search::ScreenOpts::llm_final_head_docs`).
    pub llm_rerank_final_head_docs: usize,
    /// `STRATA_LLM_RERANK_SCREEN_CONCURRENCY` (default 1, 1..=8): screening batches one search
    /// may have in flight at once (`crate::search::ScreenOpts::llm_screen_concurrency`).
    pub llm_rerank_screen_concurrency: usize,
    /// `STRATA_CANDIDATE_MIN_RANK` (default false): order the candidate pool and the LLM
    /// screening shortlist by the best (lowest) rank a chunk/document reaches in ANY retrieval
    /// list instead of by weighted RRF / best dense similarity. Measured on the 54 still-zero
    /// EnterpriseRAG-Bench rows: the gold document's best rank over the dense variant lists is
    /// within 2,000 for 43 of 54 and within 3,000 for 47 of 54, while the weighted RRF order
    /// buried variant-list hits under rank-2,000 documents of the original list and the
    /// best-similarity order placed the gold at 2,400-9,600 on the same rows.
    pub candidate_min_rank: bool,
    /// `STRATA_CANDIDATE_MIN_RANK_WEIGHTED` (default false): under `STRATA_CANDIDATE_MIN_RANK`,
    /// rank a chunk/document by `raw_rank / list_weight` (the list weights of
    /// `expand::dense_weights` and the title/pair/phrase list weights) instead of the raw rank,
    /// so a high-precision list (original dense weight 25, pair 3.0, title phrase 2.5) keeps
    /// priority over a wide 512-row title OR list or a 12,000-row lexical list. Off keeps the
    /// pre-existing raw min-rank order.
    pub candidate_min_rank_weighted: bool,
    /// `STRATA_LLM_RERANK_FINAL_CE` (default false): rank the final shortlist (screening picks
    /// plus the screen-order head) with the cross-encoder on each document's representative
    /// chunk instead of the final LLM ordering call
    /// (`crate::search::ScreenOpts::llm_final_ce`).
    pub llm_rerank_final_ce: bool,
    /// `STRATA_LLM_RERANK_ORIG_DENSE_DOCS` (default 0 = off): how many documents from the head
    /// of the original-question dense list the screen order carries right after the rank-major
    /// head (`crate::search::ScreenOpts::llm_orig_dense_docs`). When above 0 the CE screen window
    /// is widened to at least `head_docs + orig_dense_docs + LLM_RERANK_DENSE_HEAD_DOCS` so a
    /// configured original-dense head is never silently truncated by
    /// `STRATA_LLM_RERANK_SCREEN_DOCS`. Bench value: 2,200 covers original-dense document ranks
    /// beyond the 401-1,600 band that the 1,500-document / 400-orig-dense window missed (32 of
    /// the 54 zero-recall rows are dense rank <= 1,600, 40 <= 4,000); with 200 rank-major head
    /// and 100 variant head the screen window becomes 2,500 documents.
    pub llm_rerank_orig_dense_docs: usize,
    /// `STRATA_LLM_RERANK_CE_NEAREST_CHUNKS` (default 0 = off): when above 0 and the final
    /// selection is the cross-encoder (`STRATA_LLM_RERANK_FINAL_CE`), each shortlisted
    /// document's cross-encoder passage carries its representative chunk plus up to this many
    /// chunks nearest the original question vector
    /// (`crate::search::ScreenOpts::ce_nearest_chunks`).
    pub llm_rerank_ce_nearest_chunks: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK` (default false): score each screened document's
    /// cross-encoder passage from the chunk nearest the original question vector instead of the
    /// representative chunk (`crate::search::ScreenOpts::screen_dense_chunk`). One chunk per
    /// document either way, but the token count differs and the fetch adds one SQL query.
    pub llm_rerank_screen_dense_chunk: bool,
    /// `STRATA_LLM_RERANK_CE_RICH_FLOOR` (default false): when the final cross-encoder selection
    /// runs with a rich passage (`STRATA_LLM_RERANK_CE_NEAREST_CHUNKS` > 0), a document's score
    /// is the higher of its rich-passage score and its representative-chunk-only score
    /// (`crate::search::ScreenOpts::ce_rich_floor`). Only the top `2 * max_pick` documents of
    /// the rich ranking are re-scored.
    pub llm_rerank_ce_rich_floor: bool,
    /// `STRATA_LLM_RERANK_CE_MAX_CHUNKS` (default 0 = off, 0..=4): when above 0 and the final
    /// selection is the cross-encoder (`STRATA_LLM_RERANK_FINAL_CE`), score up to this many
    /// distinct passages per shortlisted document separately and keep the document's maximum
    /// score (max-over-k), instead of one concatenated passage. The passages are the
    /// question-nearest chunk, the question-term-overlap representative chunk, then further
    /// nearest chunks, deduplicated and capped at k; concatenation is not used.
    /// (`crate::search::ScreenOpts::ce_max_chunks`).
    pub llm_rerank_ce_max_chunks: usize,
    /// `STRATA_LLM_RERANK_DOC_PREFIX` (default false): prepend the document's compact source
    /// label and publication date (`<source> · <title> · <date>\n`) to cross-encoder passages and
    /// LLM selector excerpts, so near-duplicate documents from different sources (gmail vs
    /// confluence, etc.) can be told apart by the model. Off keeps the pre-existing `title\ntext`
    /// passage byte-identical (`crate::search::ScreenOpts::doc_prefix`).
    pub llm_rerank_doc_prefix: bool,
    /// `STRATA_LLM_RERANK_SPECIFICITY_WEIGHT` (default 0.0 = off, 0.0..=1.0): after the final
    /// cross-encoder ranks the shortlist (`STRATA_LLM_RERANK_FINAL_CE`), blend an IDF-weighted
    /// content-specificity score computed over the shortlist's documents into each document's
    /// CE score (`ce + weight * normalised_specificity`, specificity divided by the shortlist
    /// maximum). The score rewards question content terms present in the document (IDF), the
    /// best chunk's IDF coverage, bigram IDF, distinctive terms present in at most
    /// `max(5, 0.12 * n)` documents and rare question terms in the title. 0.0 skips the
    /// computation and keeps the cross-encoder order byte-identical.
    pub llm_rerank_specificity_weight: f32,
    /// `STRATA_LLM_RERANK_RARE_CHUNK` (default false): pick each document's representative chunk
    /// for the CE screen/final passage and the max-over-k passage list by the question's rare
    /// terms first (quoted spans, digit/underscore/hyphen identifiers, capitalised mid-sentence
    /// and all-caps words), then question-term overlap, dense similarity, chunk order and id.
    /// Off keeps the pre-existing question-term-overlap representative byte-identical.
    pub llm_rerank_rare_chunk: bool,
    /// `STRATA_LLM_RERANK_GRADE_DOCS` (default 0 = off, 0..=200): after the cross-encoder final
    /// selection (`STRATA_LLM_RERANK_FINAL_CE`), the chat model grades this many top documents one
    /// at a time against the question and the ranking is stably re-ordered by grade
    /// (`crate::grade`). Costs one chat call per document.
    pub llm_rerank_grade_docs: usize,
    /// `STRATA_LLM_RERANK_GRADE_CONCURRENCY` (default 4, 1..=16): grading calls one search keeps
    /// in flight.
    pub llm_rerank_grade_concurrency: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DEEP_DOCS` (default 0 = off): documents taken from the screen
    /// order right after the CE screen window and pre-screened with a short passage
    /// (`crate::search::ScreenOpts::screen_deep_docs`).
    pub llm_rerank_screen_deep_docs: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DEEP_KEEP` (default 0 = `shortlist_docs`): how many of the
    /// deep-band documents enter the shortlist
    /// (`crate::search::ScreenOpts::screen_deep_keep`).
    pub llm_rerank_screen_deep_keep: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DEEP_CHARS` (default 200, 40..=1000): longest body text of one
    /// deep-band short passage (`crate::search::ScreenOpts::screen_deep_chars`).
    pub llm_rerank_screen_deep_chars: usize,
    /// `STRATA_RERANK_BATCH_CONCURRENCY` (default 8, 1..=64): concurrent rerank provider calls
    /// one search may have in flight (each of at most `search::RERANK_BATCH_SIZE` passages). A
    /// local rerank service serialises concurrent calls and answers 503 under heavy concurrency
    /// (measured 2026-12-23 at concurrency 5 queries x 8 batches); a deployment on such a service
    /// sets 1-2.
    pub rerank_batch_concurrency: usize,
    /// `STRATA_FUNNEL` (default false): queries and answers go through the document funnel
    /// (`crate::funnel`) instead of routing, leaf search and rerank. None of the
    /// `STRATA_LLM_RERANK*` settings has an effect then.
    pub funnel: bool,
    /// How many documents each stage of the funnel lets through: `STRATA_FUNNEL_RETRIEVE_DOCS`
    /// (default 4000), `STRATA_FUNNEL_SCORE_DOCS` (default 600), `STRATA_FUNNEL_JUDGE_DOCS`
    /// (default 100), and `STRATA_FUNNEL_CONTEXT_CHARS` (default 90000) of source text in an answer
    /// prompt; a question that needs several documents gets twice that. `STRATA_FUNNEL_PASSAGES`
    /// (default 3, 1..=3) is the number of passages scored of each document, and
    /// `STRATA_FUNNEL_EXCERPT_CHARS` (default 2400, 400..=6000) what the judge is shown of each.
    pub funnel_limits: crate::funnel::Limits,
    /// `STRATA_FUNNEL_LEXICAL_WEIGHT` (default 3, within [0, 4]): the weight of the word search
    /// (BM25) when the funnel fuses its signals. At 1 it counts as much as one of the vector
    /// signals, which together hold about three quarters of the votes; at 3 the word search weighs
    /// three times one vector signal.
    pub funnel_lexical_weight: f32,
    /// `STRATA_FUNNEL_REWRITES_WEIGHT` (default 0.25, within [0, 1]): what all rewrites of the
    /// question weigh together in one signal when the funnel fuses its signals; the question
    /// itself weighs one. The rewrites share it, so more of them never give a signal more say and
    /// they cannot outvote the question. At 0 the rewrites add nothing to the candidate order but
    /// still supply passages to the cross-encoder. Lower values keep the candidate order steadier
    /// between runs, whose rewordings can differ.
    pub funnel_rewrites_weight: f32,
    /// `STRATA_FUNNEL_BUDGET_MS` (default 90000, at least 1000): how long the funnel may look for
    /// the sources of an answer. What is found by then is used and `degraded` says what was cut.
    /// `/api/query` takes its budget from `STRATA_REQUEST_TIMEOUT_MS` instead.
    pub funnel_budget_ms: u64,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("database_url", &redact_url(&self.database_url))
            .field("bind", &self.bind)
            .field("metrics_bind", &self.metrics_bind)
            .field("leaf_max_tokens", &self.leaf_max_tokens)
            .field("profile_alpha", &self.profile_alpha)
            .field("chunk_target", &self.chunk_target)
            .field("chunk_overlap", &self.chunk_overlap)
            .field("rerank_candidates", &self.rerank_candidates)
            .field(
                "hierarchical_rerank_candidates",
                &self.hierarchical_rerank_candidates,
            )
            .field("candidate_pool", &self.candidate_pool)
            .field("providers_file", &self.providers_file)
            .field("deployment", &self.deployment)
            .field("provider_key", &self.provider_key)
            .field("embed_batch", &self.embed_batch)
            .field("provider_bulk_concurrency", &self.provider_bulk_concurrency)
            .field("laya_url", &self.laya_url)
            .field("laya_token", &self.laya_token)
            .field("laya_model", &self.laya_model)
            .field("laya_timeout_ms", &self.laya_timeout_ms)
            .field("laya_query_budget_ms", &self.laya_query_budget_ms)
            .field("api_tokens", &self.api_tokens)
            .field("license_introspect_url", &self.license_introspect_url)
            .field("license_app_keys", &self.license_app_keys)
            .field("license_cache_s", &self.license_cache_s)
            .field("license_timeout_ms", &self.license_timeout_ms)
            .field("eval_questions", &self.eval_questions)
            .field("eval_tree", &self.eval_tree)
            .field("health_cache_s", &self.health_cache_s)
            .field("hnsw_ef_search", &self.hnsw_ef_search)
            .field("exact_scan_max_chunks", &self.exact_scan_max_chunks)
            .field("ivfflat_probes", &self.ivfflat_probes)
            .field("lexical_stem", &self.lexical_stem)
            .field("lexical_index_dir", &self.lexical_index_dir)
            .field("metering_redis_url", &self.metering_redis_url)
            .field("metering_stream", &self.metering_stream)
            .field("query_embed_cache", &self.query_embed_cache)
            .field("db_max_connections", &self.db_max_connections)
            .field("db_idle_timeout_s", &self.db_idle_timeout_s)
            .field("db_max_lifetime_s", &self.db_max_lifetime_s)
            .field("ingest_concurrency", &self.ingest_concurrency)
            .field("hierarchy_concurrency", &self.hierarchy_concurrency)
            .field("tenant_query_concurrency", &self.tenant_query_concurrency)
            .field("tenant_jobs", &self.tenant_jobs)
            .field("db_statement_timeout_ms", &self.db_statement_timeout_ms)
            .field("request_timeout_ms", &self.request_timeout_ms)
            .field("platform_owner", &self.platform_owner)
            .field("platform_licenses", &self.platform_licenses)
            .field("platform_penalty", &self.platform_penalty)
            .field("ask_strategy", &self.ask_strategy)
            .field("ask_expand_documents", &self.ask_expand_documents)
            .field(
                "ask_document_context_max_chars",
                &self.ask_document_context_max_chars,
            )
            .field("ask_expansion_fair", &self.ask_expansion_fair)
            .field("graph_augment", &self.graph_augment)
            .field("graph_max_bridge_docs", &self.graph_max_bridge_docs)
            .field("min_rerank_score", &self.min_rerank_score)
            .field("funnel", &self.funnel)
            .field("funnel_limits", &self.funnel_limits)
            .field("funnel_lexical_weight", &self.funnel_lexical_weight)
            .field("funnel_rewrites_weight", &self.funnel_rewrites_weight)
            .field("funnel_budget_ms", &self.funnel_budget_ms)
            .field("doc_rerank", &self.doc_rerank)
            .field("doc_rerank_docs", &self.doc_rerank_docs)
            .field("doc_rerank_chunks", &self.doc_rerank_chunks)
            .field("short_answer_extract", &self.short_answer_extract)
            .field("ask_verify", &self.ask_verify)
            .field("ask_checklist", &self.ask_checklist)
            .field("ask_fact_quotes", &self.ask_fact_quotes)
            .field("ask_tally", &self.ask_tally)
            .field("ask_grounding", &self.ask_grounding)
            .field("ask_abstain_guard", &self.ask_abstain_guard)
            .field("ask_agg_retrieval", &self.ask_agg_retrieval)
            .field("ask_agg_max_documents", &self.ask_agg_max_documents)
            .field("ask_agg_step_top_k", &self.ask_agg_step_top_k)
            .field("ask_agg_score_delta", &self.ask_agg_score_delta)
            .field("ask_continue_truncated", &self.ask_continue_truncated)
            .field("ask_source_match", &self.ask_source_match)
            .field("ask_source_match_docs", &self.ask_source_match_docs)
            .field("ask_max_documents", &self.ask_max_documents)
            .field("llm_rerank_screen_docs", &self.llm_rerank_screen_docs)
            .field("llm_rerank_shortlist_docs", &self.llm_rerank_shortlist_docs)
            .field("llm_rerank_screen_direct", &self.llm_rerank_screen_direct)
            .field("llm_rerank_head_docs", &self.llm_rerank_head_docs)
            .field("llm_rerank_screen_chars", &self.llm_rerank_screen_chars)
            .field("llm_rerank_full_chars", &self.llm_rerank_full_chars)
            .field(
                "llm_rerank_llm_screen_docs",
                &self.llm_rerank_llm_screen_docs,
            )
            .field("llm_rerank_batch_docs", &self.llm_rerank_batch_docs)
            .field("llm_rerank_screen_pick", &self.llm_rerank_screen_pick)
            .field("llm_rerank_final_docs", &self.llm_rerank_final_docs)
            .field(
                "llm_rerank_screen_max_tokens",
                &self.llm_rerank_screen_max_tokens,
            )
            .field("llm_rerank_max_tokens", &self.llm_rerank_max_tokens)
            .field("llm_rerank_title_chars", &self.llm_rerank_title_chars)
            .field(
                "llm_rerank_final_inclusive",
                &self.llm_rerank_final_inclusive,
            )
            .field("llm_rerank_skip_final", &self.llm_rerank_skip_final)
            .field(
                "llm_rerank_final_head_docs",
                &self.llm_rerank_final_head_docs,
            )
            .field(
                "llm_rerank_screen_concurrency",
                &self.llm_rerank_screen_concurrency,
            )
            .field("candidate_min_rank", &self.candidate_min_rank)
            .field(
                "candidate_min_rank_weighted",
                &self.candidate_min_rank_weighted,
            )
            .field("llm_rerank_ce_max_chunks", &self.llm_rerank_ce_max_chunks)
            .field("llm_rerank_doc_prefix", &self.llm_rerank_doc_prefix)
            .field(
                "llm_rerank_specificity_weight",
                &self.llm_rerank_specificity_weight,
            )
            .field("llm_rerank_rare_chunk", &self.llm_rerank_rare_chunk)
            .field("llm_rerank_grade_docs", &self.llm_rerank_grade_docs)
            .field(
                "llm_rerank_grade_concurrency",
                &self.llm_rerank_grade_concurrency,
            )
            .field("rerank_batch_concurrency", &self.rerank_batch_concurrency)
            .finish()
    }
}

impl Config {
    /// Reads the process environment plus the licences file (process env wins).
    pub fn from_env() -> Result<Self> {
        let process: HashMap<String, String> = std::env::vars_os()
            .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
            .collect();
        let path = licenses_path(&process);
        let merged = merge_env(process, path.as_deref())?;
        let mut cfg = Self::from_map(&merged)?;
        cfg.deployment = Some(crate::providers::Deployment::load(
            &cfg.providers_file,
            &merged,
        )?);
        Ok(cfg)
    }

    /// Pure: builds and validates a config from a key/value map.
    pub fn from_map(env: &HashMap<String, String>) -> Result<Self> {
        let cfg = Config {
            database_url: get(env, "STRATA_DATABASE_URL")
                .unwrap_or(DEFAULT_DATABASE_URL)
                .to_string(),
            bind: parse(env, "STRATA_BIND", DEFAULT_BIND)?,
            metrics_bind: match get(env, "STRATA_METRICS_BIND") {
                None => None,
                Some(raw) => Some(raw.parse::<SocketAddr>().map_err(|e| {
                    config_err(format!("STRATA_METRICS_BIND={raw:?} is invalid: {e}"))
                })?),
            },
            leaf_max_tokens: parse(env, "STRATA_LEAF_MAX_TOKENS", "1000000")?,
            profile_alpha: parse(env, "STRATA_PROFILE_ALPHA", "0.7")?,
            chunk_target: parse(env, "STRATA_CHUNK_TARGET", "384")?,
            chunk_overlap: parse(env, "STRATA_CHUNK_OVERLAP", "48")?,
            rerank_candidates: parse(env, "STRATA_RERANK_CANDIDATES", "20")?,
            hierarchical_rerank_candidates: parse(
                env,
                "STRATA_HIERARCHICAL_RERANK_CANDIDATES",
                "100",
            )?,
            candidate_pool: parse(
                env,
                "STRATA_CANDIDATE_POOL",
                &crate::search::CANDIDATES.to_string(),
            )?,
            providers_file: PathBuf::from(
                get(env, "STRATA_PROVIDERS_FILE")
                    .unwrap_or(crate::providers::deployment::DEFAULT_PROVIDERS_FILE),
            ),
            deployment: None,
            provider_key: get(env, "STRATA_PROVIDER_KEY").map(Secret::new),
            embed_batch: parse(env, "STRATA_BULK_EMBED_BATCH", "32")?,
            provider_bulk_concurrency: parse(env, "STRATA_PROVIDER_BULK_CONCURRENCY", "2")?,
            laya_url: url(env, "STRATA_LAYA_URL", DEFAULT_LAYA_URL)?,
            laya_token: get(env, "LAYA_LICENSE_TOKEN").map(Secret::new),
            laya_model: get(env, "STRATA_LAYA_MODEL")
                .unwrap_or("jev-latest")
                .to_string(),
            laya_timeout_ms: parse(env, "STRATA_LAYA_TIMEOUT_MS", "800")?,
            laya_query_budget_ms: parse(env, "STRATA_LAYA_QUERY_BUDGET_MS", "1200")?,
            api_tokens: get(env, "STRATA_API_TOKENS")
                .map(parse_api_tokens)
                .transpose()?
                .unwrap_or_default(),
            license_introspect_url: get(env, "STRATA_LICENSE_INTROSPECT_URL")
                .map(|_| url(env, "STRATA_LICENSE_INTROSPECT_URL", ""))
                .transpose()?,
            license_app_keys: get(env, "STRATA_LICENSE_APP_KEYS")
                .unwrap_or(DEFAULT_LICENSE_APP_KEYS)
                .split(',')
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .map(str::to_string)
                .collect(),
            license_cache_s: parse(env, "STRATA_LICENSE_CACHE_S", "30")?,
            license_timeout_ms: parse(env, "STRATA_LICENSE_TIMEOUT_MS", "3000")?,
            eval_questions: PathBuf::from(
                get(env, "STRATA_EVAL_QUESTIONS").unwrap_or(DEFAULT_EVAL_QUESTIONS),
            ),
            eval_tree: get(env, "STRATA_EVAL_TREE").map(PathBuf::from),
            health_cache_s: parse(env, "STRATA_HEALTH_CACHE_S", "10")?,
            hnsw_ef_search: parse(env, "STRATA_HNSW_EF_SEARCH", "100")?,
            exact_scan_max_chunks: parse(env, "STRATA_EXACT_SCAN_MAX_CHUNKS", "5000")?,
            ivfflat_probes: parse(env, "STRATA_IVFFLAT_PROBES", "0")?,
            lexical_stem: parse(env, "STRATA_LEXICAL_STEM", "false")?,
            lexical_index_dir: get(env, "STRATA_LEXICAL_INDEX_DIR").map(PathBuf::from),
            metering_redis_url: get(env, "METERING_REDIS_URL").map(Secret::new),
            metering_stream: get(env, "METERING_STREAM")
                .unwrap_or(crate::metering::DEFAULT_STREAM)
                .to_string(),
            query_embed_cache: parse(env, "STRATA_QUERY_EMBED_CACHE", "1024")?,
            ingest_concurrency: parse(env, "STRATA_INGEST_CONCURRENCY", "2")?,
            reembed_copy_concurrency: parse(env, "STRATA_REEMBED_COPY_CONCURRENCY", "2")?,
            hierarchy_concurrency: parse(env, "STRATA_HIERARCHY_CONCURRENCY", "1")?,
            tenant_query_concurrency: parse(env, "STRATA_TENANT_QUERY_CONCURRENCY", "8")?,
            tenant_jobs: parse(env, "STRATA_TENANT_JOBS", "4")?,
            db_max_connections: parse(env, "STRATA_DB_MAX_CONNECTIONS", "16")?,
            db_idle_timeout_s: parse(env, "STRATA_DB_IDLE_TIMEOUT_S", "120")?,
            db_max_lifetime_s: parse(env, "STRATA_DB_MAX_LIFETIME_S", "1800")?,
            db_statement_timeout_ms: parse(env, "STRATA_DB_STATEMENT_TIMEOUT_MS", "30000")?,
            request_timeout_ms: parse(env, "STRATA_REQUEST_TIMEOUT_MS", "60000")?,
            platform_owner: get(env, "STRATA_PLATFORM_OWNER")
                .map(|raw| {
                    Tenant::parse(raw).map_err(|_| {
                        config_err(format!(
                            "STRATA_PLATFORM_OWNER={raw:?} must be a non-nil uuid"
                        ))
                    })
                })
                .transpose()?,
            platform_licenses: get(env, "STRATA_PLATFORM_LICENSES")
                .unwrap_or(DEFAULT_PLATFORM_LICENSES)
                .split(',')
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect(),
            platform_penalty: parse(env, "STRATA_PLATFORM_PENALTY", "0.05")?,
            ask_strategy: match get(env, "STRATA_ASK_STRATEGY") {
                None => crate::scaffold::Strategy::Single,
                Some(raw) => crate::scaffold::Strategy::parse(Some(raw)).map_err(|e| {
                    config_err(format!("STRATA_ASK_STRATEGY={raw:?} is invalid: {e}"))
                })?,
            },
            ask_expand_documents: parse(env, "STRATA_ASK_EXPAND_DOCUMENTS", "true")?,
            ask_document_context_max_chars: parse(
                env,
                "STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS",
                "160000",
            )?,
            ask_expansion_fair: parse(env, "STRATA_ASK_EXPANSION_FAIR", "false")?,
            graph_augment: parse(env, "STRATA_GRAPH_AUGMENT", "false")?,
            graph_max_bridge_docs: parse(
                env,
                "STRATA_GRAPH_MAX_BRIDGE_DOCS",
                &crate::search::GRAPH_DEFAULT_BRIDGE_DOCS.to_string(),
            )?,
            min_rerank_score: parse(env, "STRATA_MIN_RERANK_SCORE", "0.0")?,
            doc_rerank: parse(env, "STRATA_DOC_RERANK", "false")?,
            doc_rerank_docs: parse(
                env,
                "STRATA_DOC_RERANK_DOCS",
                &crate::search::DOC_RERANK_DEFAULT_DOCS.to_string(),
            )?,
            doc_rerank_chunks: parse(
                env,
                "STRATA_DOC_RERANK_CHUNKS",
                &crate::search::DOC_RERANK_DEFAULT_CHUNKS.to_string(),
            )?,
            short_answer_extract: parse(env, "STRATA_SHORT_ANSWER_EXTRACT", "false")?,
            ask_verify: crate::ask::AskVerify::parse(get(env, "STRATA_ASK_VERIFY"))
                .map_err(|e| config_err(format!("STRATA_ASK_VERIFY is invalid: {e}")))?,
            ask_checklist: crate::ask::AskChecklist::parse(get(env, "STRATA_ASK_CHECKLIST"))
                .map_err(|e| config_err(format!("STRATA_ASK_CHECKLIST is invalid: {e}")))?,
            ask_fact_quotes: parse(env, "STRATA_ASK_FACT_QUOTES", "false")?,
            ask_tally: parse(env, "STRATA_ASK_TALLY", "false")?,
            ask_grounding: parse(env, "STRATA_ASK_GROUNDING", "false")?,
            ask_abstain_guard: parse(env, "STRATA_ASK_ABSTAIN_GUARD", "false")?,
            ask_agg_retrieval: crate::ask::AskAggRetrieval::parse(get(
                env,
                "STRATA_ASK_AGG_RETRIEVAL",
            ))
            .map_err(|e| config_err(format!("STRATA_ASK_AGG_RETRIEVAL is invalid: {e}")))?,
            ask_agg_max_documents: parse(
                env,
                "STRATA_ASK_AGG_MAX_DOCUMENTS",
                &crate::ask::AGG_DEFAULT_MAX_DOCUMENTS.to_string(),
            )?,
            ask_agg_step_top_k: parse(
                env,
                "STRATA_ASK_AGG_STEP_TOP_K",
                &crate::ask::AGG_DEFAULT_STEP_TOP_K.to_string(),
            )?,
            ask_agg_score_delta: parse(
                env,
                "STRATA_ASK_AGG_SCORE_DELTA",
                &crate::ask::AGG_DEFAULT_SCORE_DELTA.to_string(),
            )?,
            ask_continue_truncated: parse(env, "STRATA_ASK_CONTINUE_TRUNCATED", "false")?,
            ask_source_match: crate::ask::AskSourceMatch::parse(get(
                env,
                "STRATA_ASK_SOURCE_MATCH",
            ))
            .map_err(|e| config_err(format!("STRATA_ASK_SOURCE_MATCH is invalid: {e}")))?,
            ask_source_match_docs: parse(
                env,
                "STRATA_ASK_SOURCE_MATCH_DOCS",
                &crate::ask::SOURCE_MATCH_DEFAULT_DOCS.to_string(),
            )?,
            ask_max_documents: parse(env, "STRATA_ASK_MAX_DOCUMENTS", "0")?,
            llm_rerank_screen_docs: parse(env, "STRATA_LLM_RERANK_SCREEN_DOCS", "0")?,
            llm_rerank_shortlist_docs: parse(
                env,
                "STRATA_LLM_RERANK_SHORTLIST_DOCS",
                &crate::search::SCREEN_DEFAULT_SHORTLIST_DOCS.to_string(),
            )?,
            llm_rerank_screen_direct: parse(env, "STRATA_LLM_RERANK_SCREEN_DIRECT", "false")?,
            llm_rerank_head_docs: parse(
                env,
                "STRATA_LLM_RERANK_HEAD_DOCS",
                &crate::search::SCREEN_DEFAULT_HEAD_DOCS.to_string(),
            )?,
            llm_rerank_screen_chars: parse(
                env,
                "STRATA_LLM_RERANK_SCREEN_CHARS",
                &crate::search::SCREEN_DEFAULT_CHARS.to_string(),
            )?,
            llm_rerank_full_chars: parse(env, "STRATA_LLM_RERANK_FULL_CHARS", "0")?,
            llm_rerank_llm_screen_docs: parse(env, "STRATA_LLM_RERANK_LLM_SCREEN_DOCS", "0")?,
            llm_rerank_batch_docs: parse(
                env,
                "STRATA_LLM_RERANK_BATCH_DOCS",
                &crate::search::LLM_RERANK_BATCH_DOCS.to_string(),
            )?,
            llm_rerank_screen_pick: parse(
                env,
                "STRATA_LLM_RERANK_SCREEN_PICK",
                &crate::search::LLM_RERANK_SCREEN_PICK.to_string(),
            )?,
            llm_rerank_final_docs: parse(
                env,
                "STRATA_LLM_RERANK_FINAL_DOCS",
                &crate::search::LLM_RERANK_FINAL_DOCS.to_string(),
            )?,
            llm_rerank_screen_max_tokens: parse(
                env,
                "STRATA_LLM_RERANK_SCREEN_MAX_TOKENS",
                &crate::search::LLM_RERANK_SCREEN_MAX_TOKENS.to_string(),
            )?,
            llm_rerank_max_tokens: parse(
                env,
                "STRATA_LLM_RERANK_MAX_TOKENS",
                &crate::search::LLM_RERANK_MAX_TOKENS.to_string(),
            )?,
            llm_rerank_title_chars: parse(
                env,
                "STRATA_LLM_RERANK_TITLE_CHARS",
                &crate::search::LLM_RERANK_TITLE_CHARS.to_string(),
            )?,
            llm_rerank_final_inclusive: parse(env, "STRATA_LLM_RERANK_FINAL_INCLUSIVE", "false")?,
            llm_rerank_skip_final: parse(env, "STRATA_LLM_RERANK_SKIP_FINAL", "false")?,
            llm_rerank_final_head_docs: parse(env, "STRATA_LLM_RERANK_FINAL_HEAD_DOCS", "0")?,
            candidate_min_rank: parse(env, "STRATA_CANDIDATE_MIN_RANK", "false")?,
            candidate_min_rank_weighted: parse(env, "STRATA_CANDIDATE_MIN_RANK_WEIGHTED", "false")?,
            llm_rerank_screen_concurrency: parse(env, "STRATA_LLM_RERANK_SCREEN_CONCURRENCY", "1")?,
            llm_rerank_final_ce: parse(env, "STRATA_LLM_RERANK_FINAL_CE", "false")?,
            llm_rerank_orig_dense_docs: parse(env, "STRATA_LLM_RERANK_ORIG_DENSE_DOCS", "0")?,
            llm_rerank_ce_nearest_chunks: parse(env, "STRATA_LLM_RERANK_CE_NEAREST_CHUNKS", "0")?,
            llm_rerank_screen_dense_chunk: parse(
                env,
                "STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK",
                "false",
            )?,
            llm_rerank_ce_rich_floor: parse(env, "STRATA_LLM_RERANK_CE_RICH_FLOOR", "false")?,
            llm_rerank_ce_max_chunks: parse(env, "STRATA_LLM_RERANK_CE_MAX_CHUNKS", "0")?,
            llm_rerank_doc_prefix: parse(env, "STRATA_LLM_RERANK_DOC_PREFIX", "false")?,
            llm_rerank_specificity_weight: parse(
                env,
                "STRATA_LLM_RERANK_SPECIFICITY_WEIGHT",
                "0.0",
            )?,
            llm_rerank_rare_chunk: parse(env, "STRATA_LLM_RERANK_RARE_CHUNK", "false")?,
            llm_rerank_grade_docs: parse(env, "STRATA_LLM_RERANK_GRADE_DOCS", "0")?,
            llm_rerank_grade_concurrency: parse(env, "STRATA_LLM_RERANK_GRADE_CONCURRENCY", "4")?,
            llm_rerank_screen_deep_docs: parse(env, "STRATA_LLM_RERANK_SCREEN_DEEP_DOCS", "0")?,
            llm_rerank_screen_deep_keep: parse(env, "STRATA_LLM_RERANK_SCREEN_DEEP_KEEP", "0")?,
            llm_rerank_screen_deep_chars: parse(env, "STRATA_LLM_RERANK_SCREEN_DEEP_CHARS", "200")?,
            rerank_batch_concurrency: parse(env, "STRATA_RERANK_BATCH_CONCURRENCY", "8")?,
            funnel: parse(env, "STRATA_FUNNEL", "false")?,
            funnel_limits: crate::funnel::Limits {
                retrieve: parse(env, "STRATA_FUNNEL_RETRIEVE_DOCS", "4000")?,
                score: parse(env, "STRATA_FUNNEL_SCORE_DOCS", "600")?,
                passages: parse(env, "STRATA_FUNNEL_PASSAGES", "3")?,
                judge: parse(env, "STRATA_FUNNEL_JUDGE_DOCS", "100")?,
                excerpt_chars: parse(env, "STRATA_FUNNEL_EXCERPT_CHARS", "2400")?,
                context_chars: parse(env, "STRATA_FUNNEL_CONTEXT_CHARS", "90000")?,
            },
            funnel_lexical_weight: parse(env, "STRATA_FUNNEL_LEXICAL_WEIGHT", "3")?,
            funnel_rewrites_weight: parse(env, "STRATA_FUNNEL_REWRITES_WEIGHT", "0.25")?,
            funnel_budget_ms: parse(env, "STRATA_FUNNEL_BUDGET_MS", "90000")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let funnel = self.funnel_limits;
        if funnel.judge == 0
            || funnel.judge > MAX_FUNNEL_JUDGE
            || funnel.score < funnel.judge
            || funnel.retrieve < funnel.score
            || funnel.retrieve > MAX_FUNNEL_RETRIEVE
        {
            return Err(config_err(format!(
                "the funnel's cuts must narrow: 1 <= STRATA_FUNNEL_JUDGE_DOCS ({}, at most \
                 {MAX_FUNNEL_JUDGE}) <= STRATA_FUNNEL_SCORE_DOCS ({}) <= \
                 STRATA_FUNNEL_RETRIEVE_DOCS ({}, at most {MAX_FUNNEL_RETRIEVE})",
                funnel.judge, funnel.score, funnel.retrieve
            )));
        }
        if !(MIN_FUNNEL_EXCERPT..=MAX_FUNNEL_EXCERPT).contains(&funnel.excerpt_chars) {
            return Err(config_err(format!(
                "STRATA_FUNNEL_EXCERPT_CHARS must be within [{MIN_FUNNEL_EXCERPT}, \
                 {MAX_FUNNEL_EXCERPT}], got {}",
                funnel.excerpt_chars
            )));
        }
        if !(1..=MAX_PER_DOCUMENT).contains(&funnel.passages) {
            return Err(config_err(format!(
                "STRATA_FUNNEL_PASSAGES must be within [1, {MAX_PER_DOCUMENT}], got {}",
                funnel.passages
            )));
        }
        // NaN is in no range
        if !(0.0..=MAX_LEXICAL_WEIGHT).contains(&self.funnel_lexical_weight) {
            return Err(config_err(format!(
                "STRATA_FUNNEL_LEXICAL_WEIGHT must be within [0, {MAX_LEXICAL_WEIGHT}], got {}",
                self.funnel_lexical_weight
            )));
        }
        if !(0.0..=MAX_REWRITES_WEIGHT).contains(&self.funnel_rewrites_weight) {
            return Err(config_err(format!(
                "STRATA_FUNNEL_REWRITES_WEIGHT must be within [0, {MAX_REWRITES_WEIGHT}], got {}",
                self.funnel_rewrites_weight
            )));
        }
        if self.funnel_budget_ms < 1_000 {
            return Err(config_err(format!(
                "STRATA_FUNNEL_BUDGET_MS must be >= 1000, got {}",
                self.funnel_budget_ms
            )));
        }
        if !(MIN_FUNNEL_CONTEXT..=MAX_FUNNEL_CONTEXT).contains(&funnel.context_chars) {
            return Err(config_err(format!(
                "STRATA_FUNNEL_CONTEXT_CHARS must be within [{MIN_FUNNEL_CONTEXT}, \
                 {MAX_FUNNEL_CONTEXT}], got {}",
                funnel.context_chars
            )));
        }
        if !(0.0..=1.0).contains(&self.profile_alpha) {
            return Err(config_err(format!(
                "STRATA_PROFILE_ALPHA must be within [0, 1], got {}",
                self.profile_alpha
            )));
        }
        if self.chunk_target == 0 {
            return Err(config_err("STRATA_CHUNK_TARGET must be >= 1".to_string()));
        }
        if self.chunk_overlap >= self.chunk_target {
            return Err(config_err(format!(
                "STRATA_CHUNK_OVERLAP ({}) must be < STRATA_CHUNK_TARGET ({})",
                self.chunk_overlap, self.chunk_target
            )));
        }
        if self.rerank_candidates == 0 {
            return Err(config_err(
                "STRATA_RERANK_CANDIDATES must be >= 1".to_string(),
            ));
        }
        if self.hierarchical_rerank_candidates == 0
            || self.hierarchical_rerank_candidates > crate::search::MAX_CANDIDATES
        {
            return Err(config_err(format!(
                "STRATA_HIERARCHICAL_RERANK_CANDIDATES must be within [1, {}], got {}",
                crate::search::MAX_CANDIDATES,
                self.hierarchical_rerank_candidates
            )));
        }
        if self.candidate_pool == 0 || self.candidate_pool > crate::search::MAX_CANDIDATES {
            return Err(config_err(format!(
                "STRATA_CANDIDATE_POOL must be within [1, {}], got {}",
                crate::search::MAX_CANDIDATES,
                self.candidate_pool
            )));
        }
        if !self.min_rerank_score.is_finite() || !(0.0..=1.0).contains(&self.min_rerank_score) {
            return Err(config_err(format!(
                "STRATA_MIN_RERANK_SCORE must be within [0, 1], got {}",
                self.min_rerank_score
            )));
        }
        if self.doc_rerank_docs > crate::search::DOC_RERANK_MAX_DOCS {
            return Err(config_err(format!(
                "STRATA_DOC_RERANK_DOCS must be within [0, {}], got {}",
                crate::search::DOC_RERANK_MAX_DOCS,
                self.doc_rerank_docs
            )));
        }
        if self.doc_rerank_chunks == 0
            || self.doc_rerank_chunks > crate::search::DOC_RERANK_MAX_CHUNKS
        {
            return Err(config_err(format!(
                "STRATA_DOC_RERANK_CHUNKS must be within [1, {}], got {}",
                crate::search::DOC_RERANK_MAX_CHUNKS,
                self.doc_rerank_chunks
            )));
        }
        if self.llm_rerank_screen_docs > crate::search::SCREEN_MAX_DOCS {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SCREEN_DOCS must be within [0, {}], got {}",
                crate::search::SCREEN_MAX_DOCS,
                self.llm_rerank_screen_docs
            )));
        }
        if self.llm_rerank_shortlist_docs == 0
            || self.llm_rerank_shortlist_docs > crate::search::SCREEN_MAX_DOCS
        {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SHORTLIST_DOCS must be within [1, {}], got {}",
                crate::search::SCREEN_MAX_DOCS,
                self.llm_rerank_shortlist_docs
            )));
        }
        if self.llm_rerank_head_docs > 400 {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_HEAD_DOCS must be within [0, 400], got {}",
                self.llm_rerank_head_docs
            )));
        }
        if !(40..=1000).contains(&self.llm_rerank_screen_chars) {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SCREEN_CHARS must be within [40, 1000], got {}",
                self.llm_rerank_screen_chars
            )));
        }
        if self.llm_rerank_llm_screen_docs > crate::search::SCREEN_MAX_DOCS {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_LLM_SCREEN_DOCS must be within [0, {}], got {}",
                crate::search::SCREEN_MAX_DOCS,
                self.llm_rerank_llm_screen_docs
            )));
        }
        if self.llm_rerank_full_chars > crate::search::SCREEN_MAX_FULL_CHARS {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_FULL_CHARS must be within [0, {}], got {}",
                crate::search::SCREEN_MAX_FULL_CHARS,
                self.llm_rerank_full_chars
            )));
        }
        if self.llm_rerank_batch_docs == 0 || self.llm_rerank_batch_docs > 2000 {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_BATCH_DOCS must be within [1, 2000], got {}",
                self.llm_rerank_batch_docs
            )));
        }
        if self.llm_rerank_screen_pick == 0 || self.llm_rerank_screen_pick > 100 {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SCREEN_PICK must be within [1, 100], got {}",
                self.llm_rerank_screen_pick
            )));
        }
        if self.llm_rerank_final_docs == 0 || self.llm_rerank_final_docs > 2000 {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_FINAL_DOCS must be within [1, 2000], got {}",
                self.llm_rerank_final_docs
            )));
        }
        if !(32..=2048).contains(&self.llm_rerank_screen_max_tokens) {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SCREEN_MAX_TOKENS must be within [32, 2048], got {}",
                self.llm_rerank_screen_max_tokens
            )));
        }
        if !(32..=2048).contains(&self.llm_rerank_max_tokens) {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_MAX_TOKENS must be within [32, 2048], got {}",
                self.llm_rerank_max_tokens
            )));
        }
        if !(20..=1000).contains(&self.llm_rerank_title_chars) {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_TITLE_CHARS must be within [20, 1000], got {}",
                self.llm_rerank_title_chars
            )));
        }
        if self.rerank_batch_concurrency == 0 || self.rerank_batch_concurrency > 64 {
            return Err(config_err(format!(
                "STRATA_RERANK_BATCH_CONCURRENCY must be within [1, 64], got {}",
                self.rerank_batch_concurrency
            )));
        }
        if self.llm_rerank_orig_dense_docs > crate::search::SCREEN_MAX_DOCS {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_ORIG_DENSE_DOCS must be within [0, {}], got {}",
                crate::search::SCREEN_MAX_DOCS,
                self.llm_rerank_orig_dense_docs
            )));
        }
        if self.llm_rerank_ce_nearest_chunks > 8 {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_CE_NEAREST_CHUNKS must be within [0, 8], got {}",
                self.llm_rerank_ce_nearest_chunks
            )));
        }
        if self.llm_rerank_ce_max_chunks > crate::search::CE_MAX_CHUNKS_MAX {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_CE_MAX_CHUNKS must be within [0, {}], got {}",
                crate::search::CE_MAX_CHUNKS_MAX,
                self.llm_rerank_ce_max_chunks
            )));
        }
        if !self.llm_rerank_specificity_weight.is_finite()
            || !(0.0..=1.0).contains(&self.llm_rerank_specificity_weight)
        {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SPECIFICITY_WEIGHT must be within [0, 1], got {}",
                self.llm_rerank_specificity_weight
            )));
        }
        if self.llm_rerank_grade_docs > crate::grade::MAX_GRADE_DOCS {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_GRADE_DOCS must be within [0, {}], got {}",
                crate::grade::MAX_GRADE_DOCS,
                self.llm_rerank_grade_docs
            )));
        }
        if !(1..=crate::grade::MAX_GRADE_CONCURRENCY).contains(&self.llm_rerank_grade_concurrency) {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_GRADE_CONCURRENCY must be within [1, {}], got {}",
                crate::grade::MAX_GRADE_CONCURRENCY,
                self.llm_rerank_grade_concurrency
            )));
        }
        if self.graph_max_bridge_docs == 0
            || self.graph_max_bridge_docs > crate::search::GRAPH_MAX_BRIDGE_DOCS
        {
            return Err(config_err(format!(
                "STRATA_GRAPH_MAX_BRIDGE_DOCS must be within [1, {}], got {}",
                crate::search::GRAPH_MAX_BRIDGE_DOCS,
                self.graph_max_bridge_docs
            )));
        }
        if self.llm_rerank_screen_concurrency == 0 || self.llm_rerank_screen_concurrency > 8 {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SCREEN_CONCURRENCY must be within [1, 8], got {}",
                self.llm_rerank_screen_concurrency
            )));
        }
        if self.llm_rerank_screen_deep_docs > crate::search::SCREEN_MAX_DOCS * 4 {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SCREEN_DEEP_DOCS must be within [0, {}], got {}",
                crate::search::SCREEN_MAX_DOCS * 4,
                self.llm_rerank_screen_deep_docs
            )));
        }
        if self.llm_rerank_screen_deep_keep > 400 {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SCREEN_DEEP_KEEP must be within [0, 400], got {}",
                self.llm_rerank_screen_deep_keep
            )));
        }
        if !(40..=1000).contains(&self.llm_rerank_screen_deep_chars) {
            return Err(config_err(format!(
                "STRATA_LLM_RERANK_SCREEN_DEEP_CHARS must be within [40, 1000], got {}",
                self.llm_rerank_screen_deep_chars
            )));
        }
        if self.leaf_max_tokens < 1 {
            return Err(config_err(
                "STRATA_LEAF_MAX_TOKENS must be >= 1".to_string(),
            ));
        }
        if self.embed_batch == 0 {
            return Err(config_err(
                "STRATA_BULK_EMBED_BATCH must be >= 1".to_string(),
            ));
        }
        if self.hierarchy_concurrency == 0 {
            return Err(config_err(
                "STRATA_HIERARCHY_CONCURRENCY must be >= 1".to_string(),
            ));
        }
        if self.provider_bulk_concurrency == 0 {
            return Err(config_err(
                "STRATA_PROVIDER_BULK_CONCURRENCY must be >= 1".to_string(),
            ));
        }
        if let Some(k) = &self.provider_key {
            crate::providers::crypto::decode_key(k.expose())?;
        }
        if self.laya_timeout_ms == 0 {
            return Err(config_err(
                "STRATA_LAYA_TIMEOUT_MS must be >= 1".to_string(),
            ));
        }
        if self.laya_query_budget_ms == 0 {
            return Err(config_err(
                "STRATA_LAYA_QUERY_BUDGET_MS must be >= 1".to_string(),
            ));
        }
        if !(crate::db::search::MIN_EF_SEARCH..=crate::db::search::MAX_EF_SEARCH)
            .contains(&self.hnsw_ef_search)
        {
            return Err(config_err(format!(
                "STRATA_HNSW_EF_SEARCH must be within [{}, {}], got {}",
                crate::db::search::MIN_EF_SEARCH,
                crate::db::search::MAX_EF_SEARCH,
                self.hnsw_ef_search
            )));
        }
        if self.exact_scan_max_chunks > MAX_EXACT_SCAN_MAX_CHUNKS {
            return Err(config_err(format!(
                "STRATA_EXACT_SCAN_MAX_CHUNKS must be within [0, {MAX_EXACT_SCAN_MAX_CHUNKS}], got {}",
                self.exact_scan_max_chunks
            )));
        }
        if self.ivfflat_probes > crate::db::search::MAX_IVFFLAT_PROBES {
            return Err(config_err(format!(
                "STRATA_IVFFLAT_PROBES must be within [0, {}] (0 = off), got {}",
                crate::db::search::MAX_IVFFLAT_PROBES,
                self.ivfflat_probes
            )));
        }
        if self.ask_source_match_docs == 0
            || self.ask_source_match_docs > crate::ask::SOURCE_MATCH_MAX_DOCS
        {
            return Err(config_err(format!(
                "STRATA_ASK_SOURCE_MATCH_DOCS must be within [1, {}], got {}",
                crate::ask::SOURCE_MATCH_MAX_DOCS,
                self.ask_source_match_docs
            )));
        }
        if self.ask_max_documents > crate::ask::ASK_MAX_DOCUMENTS_MAX {
            return Err(config_err(format!(
                "STRATA_ASK_MAX_DOCUMENTS must be within [0, {}], got {}",
                crate::ask::ASK_MAX_DOCUMENTS_MAX,
                self.ask_max_documents
            )));
        }
        if !(crate::ask::AGG_MAX_DOCUMENTS_MIN..=crate::ask::AGG_MAX_DOCUMENTS_MAX)
            .contains(&self.ask_agg_max_documents)
        {
            return Err(config_err(format!(
                "STRATA_ASK_AGG_MAX_DOCUMENTS must be within [{}, {}], got {}",
                crate::ask::AGG_MAX_DOCUMENTS_MIN,
                crate::ask::AGG_MAX_DOCUMENTS_MAX,
                self.ask_agg_max_documents
            )));
        }
        if self.ask_agg_step_top_k == 0 || self.ask_agg_step_top_k > crate::ask::AGG_STEP_TOP_K_MAX
        {
            return Err(config_err(format!(
                "STRATA_ASK_AGG_STEP_TOP_K must be within [1, {}], got {}",
                crate::ask::AGG_STEP_TOP_K_MAX,
                self.ask_agg_step_top_k
            )));
        }
        if !self.ask_agg_score_delta.is_finite() || !(0.0..=1.0).contains(&self.ask_agg_score_delta)
        {
            return Err(config_err(format!(
                "STRATA_ASK_AGG_SCORE_DELTA must be within [0, 1], got {}",
                self.ask_agg_score_delta
            )));
        }
        if self.ingest_concurrency == 0 {
            return Err(config_err(
                "STRATA_INGEST_CONCURRENCY must be >= 1".to_string(),
            ));
        }
        if self.reembed_copy_concurrency == 0 {
            return Err(config_err(
                "STRATA_REEMBED_COPY_CONCURRENCY must be >= 1".to_string(),
            ));
        }
        if self.tenant_query_concurrency == 0 {
            return Err(config_err(
                "STRATA_TENANT_QUERY_CONCURRENCY must be >= 1".to_string(),
            ));
        }
        if self.tenant_jobs == 0 {
            return Err(config_err("STRATA_TENANT_JOBS must be >= 1".to_string()));
        }
        if self.db_max_connections == 0 {
            return Err(config_err(
                "STRATA_DB_MAX_CONNECTIONS must be >= 1".to_string(),
            ));
        }
        if self.db_idle_timeout_s == 0 {
            return Err(config_err(
                "STRATA_DB_IDLE_TIMEOUT_S must be >= 1".to_string(),
            ));
        }
        if self.request_timeout_ms == 0 {
            return Err(config_err(
                "STRATA_REQUEST_TIMEOUT_MS must be >= 1".to_string(),
            ));
        }
        if self.license_app_keys.is_empty() {
            return Err(config_err(
                "STRATA_LICENSE_APP_KEYS must name at least one app key".to_string(),
            ));
        }
        if self.license_cache_s > MAX_LICENSE_CACHE_S {
            return Err(config_err(format!(
                "STRATA_LICENSE_CACHE_S must be within [0, {MAX_LICENSE_CACHE_S}], got {}",
                self.license_cache_s
            )));
        }
        if self.license_timeout_ms == 0 {
            return Err(config_err(
                "STRATA_LICENSE_TIMEOUT_MS must be >= 1".to_string(),
            ));
        }
        if self.platform_licenses.is_empty() {
            return Err(config_err(
                "STRATA_PLATFORM_LICENSES must name at least one licence".to_string(),
            ));
        }
        if !(0.0..=1.0).contains(&self.platform_penalty) {
            return Err(config_err(format!(
                "STRATA_PLATFORM_PENALTY must be within [0, 1], got {}",
                self.platform_penalty
            )));
        }
        if self.metrics_bind == Some(self.bind) {
            return Err(config_err(format!(
                "STRATA_METRICS_BIND must differ from STRATA_BIND (both {})",
                self.bind
            )));
        }
        if self.db_max_lifetime_s < self.db_idle_timeout_s {
            return Err(config_err(format!(
                "STRATA_DB_MAX_LIFETIME_S ({}) must be >= STRATA_DB_IDLE_TIMEOUT_S ({})",
                self.db_max_lifetime_s, self.db_idle_timeout_s
            )));
        }
        Ok(())
    }

    /// The Postgres pool sizing and recycling knobs, for [`crate::db::connect_with`].
    pub fn pool_settings(&self) -> crate::db::PoolSettings {
        crate::db::PoolSettings {
            max_connections: self.db_max_connections,
            idle_timeout: std::time::Duration::from_secs(self.db_idle_timeout_s),
            max_lifetime: std::time::Duration::from_secs(self.db_max_lifetime_s),
            // 0 disables the server-side limit.
            statement_timeout: std::time::Duration::from_millis(self.db_statement_timeout_ms),
        }
    }
}

impl Config {
    /// True when requests need a bearer: `STRATA_API_TOKENS` holds a token or licence auth is on.
    pub fn auth_enabled(&self) -> bool {
        !self.api_tokens.is_empty() || self.license_introspect_url.is_some()
    }

    /// `strata serve` refuses an open API on a non-loopback bind: with `STRATA_BIND` reachable from
    /// other hosts, `STRATA_API_TOKENS` must hold at least one token or
    /// `STRATA_LICENSE_INTROSPECT_URL` must be set. Only the serve path calls this; the CLI
    /// subcommands run in-process and never listen.
    pub fn check_serve_auth(&self) -> Result<()> {
        if !self.auth_enabled() && !self.bind.ip().is_loopback() {
            return Err(config_err(format!(
                "STRATA_BIND {} is not a loopback address and STRATA_API_TOKENS is empty; \
                 set STRATA_API_TOKENS (comma-separated <tenant-uuid>:<token> or *:<token>), \
                 STRATA_LICENSE_INTROSPECT_URL, or bind 127.0.0.1",
                self.bind
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::Config;

    /// The sample env file must agree with the real default, so copying it does not silently
    /// change behaviour (`STRATA_EXACT_SCAN_MAX_CHUNKS` was advertised as 10000 while both the
    /// README and `from_map` said 5000).
    #[test]
    fn env_example_uses_the_exact_scan_default() {
        let cfg = Config::from_map(&HashMap::new()).expect("defaults");
        assert_eq!(cfg.exact_scan_max_chunks, 5000);
        let sample = include_str!("../../.env.example");
        let line = sample
            .lines()
            .find(|l| l.starts_with("STRATA_EXACT_SCAN_MAX_CHUNKS="))
            .expect(".env.example sets STRATA_EXACT_SCAN_MAX_CHUNKS");
        assert_eq!(
            line,
            format!("STRATA_EXACT_SCAN_MAX_CHUNKS={}", cfg.exact_scan_max_chunks)
        );
    }
}
