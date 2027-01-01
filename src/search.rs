//! Leaf search: dense (HNSW, or exact buckets when every selected leaf fits
//! `STRATA_EXACT_SCAN_MAX_CHUNKS`) + Postgres full-text, fused by RRF, an optional per-document diversity cap, then
//! cross-encoder rerank of at least `top_k` fused rows — every returned row carries a rerank score
//! (spec §6.3–6.4, stitching note 9). With platform packs among the leaves, tenant-over-platform
//! precedence (`crate::precedence`) is applied around the rerank (`Precedence`).

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use uuid::Uuid;

use crate::clients::chat::ChatMessage;
use crate::db::search::{
    ChunkFilter, ChunkText, DEFAULT_EF_SEARCH, DEFAULT_EXACT_SCAN_MAX_CHUNKS, DensePath, Owners,
    choose_dense_path, dense_global_search, dense_search_path, exact_buckets, fetch_chunks,
    leaf_chunk_counts, leaf_set_chunks, lexical_cascade_search, lexical_pair_search,
    lexical_search, lexical_stem_search, title_dense_search_ef, title_lexical_search,
    title_phrase_search, total_content_chunks,
};
use crate::error::{Result, StrataError};
use crate::inference::{InferenceHandle, RerankStage};
use crate::precedence::{self, Layer, PrecedenceOpts, Ranked};
use crate::tenant::Tenant;

pub const RRF_K: f32 = 60.0;
pub const CANDIDATES: usize = 50;
/// Hard ceiling on the fused candidate pool and rerank budget of one search. `CANDIDATES` stays
/// the default pool (and `MAX_TOP_K`); a wider deployment budget (multi-leaf hierarchical routing)
/// may grow the pool up to this bound.
pub const MAX_CANDIDATES: usize = 24000;
/// Most passages one rerank provider call carries. A rerank budget larger than this is split into
/// batches of at most this many passages, so each provider call keeps the latency / timeout
/// envelope of the default 20-passage search while the total candidate budget grows.
pub const RERANK_BATCH_SIZE: usize = 20;
/// Ceiling on the exact-scan bucket count of one leaf set. A leaf set whose every leaf is small
/// is exact-scanned in buckets (A3a), but a whole-corpus flat search spans thousands of leaves;
/// thousands of serial exact-scan statements are slower than the global HNSW path, so above these
/// bounds the search keeps the HNSW path for the whole set.
const MAX_EXACT_BUCKETS: usize = 64;
/// Ceiling on the total chunks an exact-bucket leaf set may hold before the HNSW path is preferred.
const MAX_EXACT_BUCKET_CHUNKS: i64 = 250_000;
/// Above this many chunks in the searched leaf set the lexical leg uses the AND-of-terms query:
/// an OR tsquery over a whole-corpus leaf set matches most of the table and its `ts_rank_cd`
/// ordering is too slow for a query (measured >120 s on 2.5M chunks); AND is index-fast.
const LEXICAL_OR_MAX_CHUNKS: i64 = 50_000;
/// RRF weight of the document-title lexical list: a title match is a strong relevance signal.
const TITLE_LIST_WEIGHT: f32 = 1.0;
/// Weight of exact adjacent-phrase and pair-AND title lists: a rare entity phrase in a title is a
/// strong, precision signal and must survive RRF fusion against broad dense/lexical lists.
const TITLE_STRONG_WEIGHT: f32 = 2.5;
/// RRF weight of the document-title dense list (`title || source` embedding, migration 0036).
pub const TITLE_DENSE_WEIGHT: f32 = 1.0;
/// Ceiling on the rows each document-title list may contribute to fusion on a wide search. A
/// title list spans the whole corpus of titles, so letting it fill the candidate budget lets weak
/// title matches at rank 3000 outvote a strong chunk vector hit at the same rank and pushes the
/// chunk hit out of the rerank pool (measured on the ERB full corpus). Small searches keep their
/// full limit.
const TITLE_LIST_LIMIT: i64 = 512;
/// RRF weight of each pair-AND lexical list built from an expansion search query. A pair match is
/// selective and lands the answer chunk in the pool even when a dense or title match ranks it deep,
/// so it votes above the broad dense/title lists.
const PAIR_LIST_WEIGHT: f32 = 3.0;
/// Chunks returned by one pair-AND lexical list before fusion.
const PAIR_LIST_LIMIT: usize = 1000;
/// Most expansion search queries turned into pair-AND lexical lists per search.
const MAX_PAIR_QUERIES: usize = 3;
/// Rows each expansion query's title-lexical list may contribute to fusion.
const TITLE_QUERY_LIST_LIMIT: i64 = 128;
/// Distinct candidate documents screened by the optional listwise LLM selector. Measured on the 94
/// zero-recall ERB rows: with 200 documents the gold document reached the shortlist for 27% of the
/// rows and the selector picked it for 91% of those, so shortlist coverage, not selection, was the
/// bottleneck. The answer model's context is 1M tokens and the single ordering call prefills the
/// shortlist once, so the shortlist is 400 documents (the 200-document build's prompt was ~50k
/// tokens; this one is ~100k).
const LLM_RERANK_DOCS: usize = 400;
/// Of the `LLM_RERANK_DOCS` shortlist slots, how many are filled rank-major from the head of every
/// retrieval list (rank 0 of each list, then rank 1, ...): the top ~9 entries of each dense,
/// lexical, title, title-dense, phrase and pair list. The auxiliary lists (title, title-dense,
/// phrase, pair) merge their per-query variants by rank sum, so a document at rank 4 of the
/// original question's title-dense list can sit past the first ~5 entries of the merged list;
/// covering rank 0..9 restores what the 200-document retrieval-order shortlist reached.
const LLM_RERANK_HEAD_DOCS: usize = 200;
/// Of the `LLM_RERANK_DOCS` shortlist slots, how many the selector shortlist then takes from the
/// deep head of the original dense list and, after it, of the first dense variant (the HyDE
/// passage), each in its own rank order. Dense similarity is not comparable across query vectors
/// (a HyDE passage scores almost every document higher than the question does), so ranking the
/// shortlist by a single maximum-similarity score put HyDE-scale documents in the head and pushed
/// the original question's own dense head (rank 12..200) out of it. Measured on the 94 zero-recall
/// ERB rows: 20 gold documents sat at dense rank 1..200 of the original question vector, and the
/// HyDE variant's gold similarity beat the original question's top-163 threshold on 35 of 45 rows.
const LLM_RERANK_DENSE_HEAD_DOCS: usize = 100;
/// Documents per screening call; larger shortlists are screened in concurrent batches. Equals
/// `LLM_RERANK_DOCS` so a full shortlist is ordered in one call (the batch screen asks for only
/// up to 10 picks per batch and is the fallback for shortlists larger than this).
pub(crate) const LLM_RERANK_BATCH_DOCS: usize = 400;
/// Longest evidence excerpt per document in one screening batch prompt. Measured on the ERB
/// benchmark: 200 docs x 360 chars is ~13k prompt tokens per batch; 240 chars carries the terms
/// that identify the answering document while cutting GPU prefill ~33%.
const LLM_RERANK_SCREEN_CHARS: usize = 240;
/// Longest evidence excerpt per document in the final ordering prompt.
const LLM_RERANK_SNIPPET_CHARS: usize = 520;
/// Longest document title included in a selector excerpt. Some corpus documents carry a title of
/// several thousand characters (measured: 325 of the 512 top title-lexical hits for an ERB question
/// had titles over 1,000 chars, ~1.5M chars in all), which made one screening prompt ~100k tokens;
/// collapsing whitespace and capping the title keeps the prompt bounded while retaining the head.
pub(crate) const LLM_RERANK_TITLE_CHARS: usize = 140;
/// Documents sent to the final ordering call (the union of batch picks is capped to this). A
/// 3,000-document shortlist screens in 8 batches of 400 x 20 = 160 picks; with 120 the picks
/// of the last two batches (dense rank >= 2400) were truncated away before the final call
/// (2 of the 23 in-pool zero-recall ERB rows of the bench log had their gold there), so a
/// deployment screening 3,000 documents sets `STRATA_LLM_RERANK_FINAL_DOCS` >= 160.
pub(crate) const LLM_RERANK_FINAL_DOCS: usize = 120;
/// Concurrent screening calls one search may have in flight. One: vLLM serves 3 concurrent 12k
/// prompts in ~3.6 s total but 8 concurrent in ~9.1 s, so letting each of several concurrent
/// queries fan out its 3 batches to 9-12 in-flight calls thrashed the GPU (90 s rerank stage);
/// sequential batches keep ~3 concurrent calls and cut the stage to ~13 s while the next query's
/// batches overlap.
const LLM_RERANK_SCREEN_CONCURRENCY: usize = 1;
/// Output budget of the listwise selector's JSON reply.
pub(crate) const LLM_RERANK_MAX_TOKENS: u32 = 200;
/// Output budget of one screening batch reply.
pub(crate) const LLM_RERANK_SCREEN_MAX_TOKENS: u32 = 220;
/// Document numbers one 400-document screen batch may return. Measured on the pilot of the 94
/// zero-recall ERB rows: with 10 picks per batch the screen surfaced the gold document for 6 of
/// 9 in-pool rows; the batch prompt asks for up to 20 inclusive picks so the union reaching the
/// final selection covers more of the gold documents.
pub(crate) const LLM_RERANK_SCREEN_PICK: usize = 20;
/// Screening batch prompt asking for up to `pick` inclusive picks, most relevant first. The
/// pick count is formatted from `LLM_RERANK_SCREEN_PICK` (or `STRATA_LLM_RERANK_SCREEN_PICK`)
/// so a raised pick cap is not undercut by a prompt that still says 20. "most relevant first"
/// makes the reply-order cap in `llm_select_documents` meaningful: without it the model
/// returned its picks in ascending document-number order (measured 38-221 numbers for a
/// 20-pick prompt on the in-pool ERB rows) and the cap kept the lowest numbers, not the best
/// picks; with it the model returned exactly the requested count.
fn llm_screen_prompt(pick: usize) -> String {
    format!(
        "You screen candidate documents for a question. Each numbered document below shows its title and a short excerpt. List up to {pick} document numbers that could help answer the question, most relevant first — include a document if it answers the question fully or only partially, or gives a useful related fact (names, numbers, dates, configuration keys); when unsure, include it; omit only clearly unrelated documents. Reply with ONLY strict JSON: {{\"docs\":[numbers]}}."
    )
}
fn llm_rerank_prompt(max_pick: usize) -> String {
    format!(
        "You select and order the documents that answer a question. Given the question and candidate documents (title and excerpt), return the document numbers that contain information needed to answer it completely, most relevant first. Include every document that supplies a needed fact or value — a question with several parts may need several documents — and omit unrelated documents; include at most {max_pick}. If none are relevant return an empty list. Reply with ONLY strict JSON: {{\"docs\":[numbers]}}."
    )
}
/// Inclusive final-selection prompt (`STRATA_LLM_RERANK_FINAL_INCLUSIVE=true`): the screening
/// batch wording ("include partial or related documents, when unsure include it") instead of
/// the exclusive "omit unrelated documents" wording of [`llm_rerank_prompt`]. On the bench
/// selector log the exclusive final call returned 1 document on 6 of 23 in-pool zero-recall
/// rows and the cap-saturated 30 on 11 of them, so a gold document the screen had picked was
/// still dropped; this wording is the cheaper alternative to `STRATA_LLM_RERANK_SKIP_FINAL`.
fn llm_rerank_inclusive_prompt(max_pick: usize) -> String {
    format!(
        "You select and order the documents that could help answer a question. Given the question and candidate documents (title and excerpt), return the document numbers that could help answer it, most relevant first. Include a document if it answers the question fully or only partially, or gives a useful related fact (names, numbers, dates, configuration keys); when unsure, include it; omit only clearly unrelated documents; include at most {max_pick}. Reply with ONLY strict JSON: {{\"docs\":[numbers]}}."
    )
}
/// Retry prompt after the selector answered an empty list on a non-empty shortlist (the model
/// sometimes refuses the whole shortlist although the candidate documents are on-topic). One
/// retry only; the caller falls back to the cross-encoder screen order when it is still empty.
fn llm_rerank_strict_prompt(max_pick: usize) -> String {
    format!(
        "You select and order the documents that answer a question. The candidate documents below were retrieved for this question and are on topic, so you MUST choose at least one and at most {max_pick} documents: the documents that contain the facts needed to answer it, most relevant first. Never return an empty list. Reply with ONLY strict JSON: {{\"docs\":[numbers]}}."
    )
}
/// Concurrent rerank batches one search may have in flight (bounded so one wide query does not
/// take every query slot of the provider).
const RERANK_BATCH_CONCURRENCY: usize = 8;
/// Wall-clock limit of one title-phrase search before that list is skipped (and logged). The list
/// is a strong precision signal; on a loaded database (8 concurrent searches against the 6-CPU
/// bench store) 10 s was exceeded and the list was dropped, degrading retrieval silently, so the
/// cap leaves headroom for a busy database while still bounding one pathological query.
const TITLE_PHRASE_TIMEOUT: Duration = Duration::from_secs(30);
/// Wall-clock limit of one pair-AND lexical search; same rationale as `TITLE_PHRASE_TIMEOUT`.
const PAIR_LEXICAL_TIMEOUT: Duration = Duration::from_secs(30);
/// Document-level rerank refinement (`DocRerankOpts`): after the chunk-level rerank, the top
/// `docs` documents by their best chunk score are re-scored over up to `chunks_per_doc` of their
/// chunks (the cross-encoder sees the section that answers, not only the section that fused), and
/// results are ranked one document at a time by the document's best chunk score. Off by default in
/// the library; the deployment enables it with `STRATA_DOC_RERANK`.
pub const DOC_RERANK_DEFAULT_DOCS: usize = 20;
/// Most chunks of one document the document-level refinement scores (total, including chunks
/// already in the rerank window). Measured on the 511,794-document ERB store: chunks per document
/// avg 4.9, p50 4, p90 9, p99 11, max 36 — 10 covers p90 of documents completely while capping a
/// huge document's share of the rerank call.
pub const DOC_RERANK_DEFAULT_CHUNKS: usize = 10;
/// Ceiling on `DocRerankOpts::docs` (the refinement only re-scores what the rerank window found).
pub const DOC_RERANK_MAX_DOCS: usize = 200;
/// Ceiling on `DocRerankOpts::chunks_per_doc`: one document cannot turn the refinement into an
/// unbounded rerank of its whole text.
pub const DOC_RERANK_MAX_CHUNKS: usize = 64;

/// Whether the cross-encoder passage (`STRATA_LLM_RERANK_FINAL_CE`) adds the document's
/// dense-nearest chunk beside the representative chunk (the candidate chunk with the most
/// question terms). Off: measured on the 2026-12-26 full-run pilot, the dense-nearest chunk
/// alone lost `qst_0008` (representative chunk CE 0.97, dense chunk 0.32) and gained `qst_0091`
/// (dense 0.97, representative 0.59); the v13 two-chunk pilot doubled the cross-encoder time
/// per shortlisted document.
const LLM_RERANK_CE_DENSE_CHUNK: bool = false;

/// Ceiling on `ScreenOpts::ce_max_chunks` (`STRATA_LLM_RERANK_CE_MAX_CHUNKS`, default 0 = off):
/// at most this many distinct passages are cross-encoded per shortlisted document in max-over-k
/// mode.
pub const CE_MAX_CHUNKS_MAX: usize = 4;
/// Default number of bridge documents graph augmentation merges per query
/// (`STRATA_GRAPH_MAX_BRIDGE_DOCS`).
pub const GRAPH_DEFAULT_BRIDGE_DOCS: usize = 8;
/// Ceiling on `STRATA_GRAPH_MAX_BRIDGE_DOCS`.
pub const GRAPH_MAX_BRIDGE_DOCS: usize = 32;

/// Cross-encoder screening of the candidate documents before the listwise LLM selector
/// (`STRATA_LLM_RERANK_SCREEN_DOCS`, default 0 = off, the pre-existing retrieval-order shortlist).
/// Measured on the 94 zero-recall EnterpriseRAG-Bench rows: the candidate pool (1,600 chunks,
/// ≈ 1,400 documents) holds the gold document for 65 % of the rows, but the 400-document
/// retrieval-order shortlist only reached 37.5 % of them (its 200 rank-major head slots cover
/// ranks ~0–13 of each list and its deep-head slots only the original and HyDE dense lists). The
/// same rerank model that orders the final passages ranks the gold document near the top when it
/// scores every candidate document on a short passage (title + evidence excerpt): `qst_0002`
/// ranked #2 of 1,436. The screen scores the first `docs` candidate documents in retrieval order,
/// and the selector shortlist becomes the union of the screen's top `shortlist_docs` and the
/// rank-major list-head documents (`head_docs`), so a document whose excerpt is uninformative but
/// which sits at the head of a retrieval list (the `qst_0033` case) stays in the shortlist.
pub const SCREEN_MAX_DOCS: usize = 4000;
/// Default shortlist size taken from the cross-encoder screen ranking.
pub const SCREEN_DEFAULT_SHORTLIST_DOCS: usize = 40;
/// Default number of rank-major list-head documents added to the screened shortlist.
pub const SCREEN_DEFAULT_HEAD_DOCS: usize = 30;
/// Default length of the evidence excerpt of one screening passage.
pub const SCREEN_DEFAULT_CHARS: usize = 240;
/// Ceiling on `ScreenOpts::full_chars` (one chunk's text; measured max chunk 1,878 chars).
pub const SCREEN_MAX_FULL_CHARS: usize = 4000;
/// Passages per rerank provider call for the screening pass. A local rerank service serialises
/// concurrent calls (measured: ~31 docs/s for 60-token passages at one call in flight, ~11 docs/s
/// at 4 and ~6 docs/s at 8), so the screen runs sequential batches of this size.
pub const SCREEN_BATCH_SIZE: usize = 64;

/// Cross-encoder screening settings for one search; `docs == 0` turns the screen off and keeps
/// the pre-existing retrieval-order shortlist byte-identical.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScreenOpts {
    /// Most candidate documents (in retrieval order) scored by the screen; 0 = off.
    pub docs: usize,
    /// How many of the screen's top documents enter the LLM selector shortlist.
    pub shortlist_docs: usize,
    /// How many rank-major list-head documents are added to the shortlist.
    pub head_docs: usize,
    /// Evidence excerpt length of one screening passage (0 = [`LLM_RERANK_SCREEN_CHARS`]).
    pub chars: usize,
    /// Longest representative-chunk text shown to the LLM selector in one document entry
    /// (`STRATA_LLM_RERANK_FULL_CHARS`; 0 = the pre-existing 520-char evidence snippet). A positive
    /// value shows the whole chunk (whitespace-collapsed, capped at this many chars) so the
    /// selector reads the answering sentence even when it sits outside a question-term window
    /// (measured on the 94 zero-recall rows: the 240-char evidence window of `qst_0054` missed the
    /// `Decisions taken` sentence in the same chunk, and `qst_0033`'s answer sat in another chunk
    /// of the same document).
    pub full_chars: usize,
    /// `STRATA_LLM_RERANK_LLM_SCREEN_DOCS` (default 0 = off): when above 0, the listwise LLM
    /// selector screens the top `llm_docs` candidate documents ordered by best dense similarity
    /// (in 400-document batches with the short excerpt, then a final pass over the picks with the
    /// full excerpt) instead of relying on the cross-encoder screen. Measured on the 94 zero-recall
    /// EnterpriseRAG-Bench rows: the cross-encoder screen on title + 240-char excerpt ranked the
    /// gold document 214-1508th of ~1,600 candidates on five of six in-pool rows (it scored the
    /// gold 0.03-0.10 against 0.8-0.98 for the top), while the LLM screening the same pool picked
    /// the gold document on 4-5 of the 6 (including one the cross-encoder ranked 369th).
    pub llm_docs: usize,
    /// `STRATA_LLM_RERANK_BATCH_DOCS` (0 = [`LLM_RERANK_BATCH_DOCS`]): documents per LLM
    /// screening batch.
    pub llm_batch_docs: usize,
    /// `STRATA_LLM_RERANK_SCREEN_PICK` (0 = [`LLM_RERANK_SCREEN_PICK`]): picks each screening
    /// batch may return.
    pub llm_screen_pick: usize,
    /// `STRATA_LLM_RERANK_FINAL_DOCS` (0 = [`LLM_RERANK_FINAL_DOCS`]): most screening picks
    /// passed to the final ordering call. A 3,000-document shortlist screens in 8 batches of
    /// 400 x 20 picks = 160 picks; with the 120 cap the last two batches' picks were truncated
    /// away before the final selection, so a gold document in those batches (dense rank > 2400)
    /// could never be chosen.
    pub llm_final_docs: usize,
    /// `STRATA_LLM_RERANK_SCREEN_MAX_TOKENS` (0 = [`LLM_RERANK_SCREEN_MAX_TOKENS`]): output
    /// budget of one screening batch reply.
    pub llm_screen_max_tokens: u32,
    /// `STRATA_LLM_RERANK_MAX_TOKENS` (0 = [`LLM_RERANK_MAX_TOKENS`]): output budget of the
    /// final ordering call's reply.
    pub llm_max_tokens: u32,
    /// `STRATA_LLM_RERANK_TITLE_CHARS` (0 = [`LLM_RERANK_TITLE_CHARS`]): longest title shown in
    /// one selector excerpt.
    pub llm_title_chars: usize,
    /// `STRATA_LLM_RERANK_FINAL_INCLUSIVE`: use [`llm_rerank_inclusive_prompt`] (the inclusive
    /// screening wording) for the final ordering call instead of [`llm_rerank_prompt`].
    pub llm_final_inclusive: bool,
    /// `STRATA_LLM_RERANK_SKIP_FINAL` (default false): skip the final LLM ordering call and
    /// hand the screening picks (capped by `llm_final_docs`) straight to the cross-encoder
    /// rerank, which then selects the top `top_k` documents by rerank score. Removes the final
    /// selector's pick loss and saves its prompt tokens at the cost of reranking the picks'
    /// chunks. Measured on the 6 in-pool zero-recall ERB rows: bge-reranker-v2-m3 over the
    /// screening picks' chunks ranked the gold document 1-5 of 42-100 picked documents (top 30
    /// on 5 of 5 rows the screen had picked), while the final LLM call cost 9-23k prompt tokens
    /// per query and on the bench log picked 1 or the saturated 30 documents.
    pub llm_skip_final: bool,
    /// `STRATA_LLM_RERANK_FINAL_HEAD_DOCS` (default 0 = off): when above 0 and the final
    /// ordering call runs, the final call also reads the first this-many documents of the
    /// screen order (the rank-major list head followed by the deep heads of the original and
    /// HyDE dense lists) in addition to the screening picks. Measured on the 2026-12-24 v7
    /// run: with the picks alone the screen dropped gold documents that sat at position 0-3 of
    /// the first screening batch (100-character excerpts), losing 10 of the first 68 v3
    /// full-recall rows; the same documents' 520-character excerpts in the v3 400-document
    /// shortlist were picked by the selector.
    pub llm_final_head_docs: usize,
    /// `STRATA_CANDIDATE_MIN_RANK` (default false): build the candidate pool and the LLM
    /// screening document order by each chunk/document's best (lowest) rank in ANY retrieval
    /// list instead of the weighted RRF order and best-dense-similarity order.
    pub min_rank_order: bool,
    /// `STRATA_LLM_RERANK_SCREEN_CONCURRENCY` (0 = [`LLM_RERANK_SCREEN_CONCURRENCY`]): screening
    /// batches one search may have in flight at once.
    pub llm_screen_concurrency: usize,
    /// `STRATA_LLM_RERANK_FINAL_CE` (default false): rank the final shortlist (the screening
    /// picks plus the screen-order head, `final_selection_docs`) with the cross-encoder on each
    /// document's representative chunk (title + full chunk text) and keep the top `top_k`
    /// documents, instead of a final LLM ordering call. Measured on the EnterpriseRAG-Bench v11
    /// zero-recall replays: the final LLM call dropped a gold document the screen order carried
    /// at position 141 (it returned the saturated 50 picks), while the cross-encoder ranked the
    /// same document first of 300; a shortlist document the LLM final call skipped is recovered
    /// by the cross-encoder ranking, and the call is deterministic.
    pub llm_final_ce: bool,
    /// `STRATA_LLM_RERANK_ORIG_DENSE_DOCS` (default 0 = off): when above 0, the screen order
    /// takes this many documents from the head of the original-question dense list (by list
    /// rank) right after the rank-major head, ahead of the variant dense heads. Measured on the
    /// 54 v11 zero-recall EnterpriseRAG-Bench rows: the gold document is within the original
    /// dense list's top 400 documents for 17 rows, top 800 for 23 and top 1,600 for 32; the
    /// min-rank order buries those deep dense ranks behind thousands of variant-list hits
    /// (one gold document at dense rank 316 sat past position 3000).
    pub llm_orig_dense_docs: usize,
    /// `STRATA_LLM_RERANK_CE_NEAREST_CHUNKS` (default 0 = off): when above 0 and the final
    /// selection is the cross-encoder (`llm_final_ce`), each shortlisted document's CE passage
    /// carries its representative chunk plus up to this many chunks nearest the original
    /// question vector (fetched for the shortlist only). Measured on the v11 zero-recall
    /// EnterpriseRAG-Bench rows: the representative chunk (most question terms) can be the wrong
    /// chunk — the chunk nearest the question vector scored 0.748 vs 0.056 for the representative
    /// chunk on qst_0043 and 0.970 vs 0.593 on qst_0091 — while on qst_0058 and qst_0110 the
    /// nearest chunk IS the representative chunk. Appending the nearest chunks is not a monotone
    /// gain: on qst_0185 the rich passage scored 0.318 against 0.519 for the representative chunk
    /// alone, and qst_0178 scored 0.011 on every chunk (0.0048 as the rich final-CE passage)
    /// (`ce_rich_floor` guards against this).
    pub ce_nearest_chunks: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK` (default false): score each screened document's
    /// cross-encoder passage from the chunk nearest the original question vector instead of the
    /// representative chunk (the candidate chunk with the most distinct question terms). On the
    /// v11 zero-recall EnterpriseRAG-Bench rows the representative chunk is the wrong chunk for
    /// some documents the screen misses: the same gold document scores 0.056 vs 0.748 (qst_0043)
    /// and 0.593 vs 0.970 (qst_0091) with the representative chunk vs the dense-nearest chunk
    /// (on qst_0058 and qst_0110 the nearest chunk is the representative chunk itself). The
    /// screen reads one chunk per document either way, but the token count differs and the fetch
    /// adds one SQL query over the screened ids; the representative chunk remains the fallback
    /// when the fetch fails or returns nothing.
    pub screen_dense_chunk: bool,
    /// `STRATA_LLM_RERANK_CE_RICH_FLOOR` (default false): when the final cross-encoder selection
    /// runs with a rich passage (`ce_nearest_chunks > 0`), every shortlisted document that
    /// carries nearest chunks is also scored on its representative-chunk passage alone and keeps
    /// the higher of the two scores. Appending nearest chunks can lower the score of a document
    /// whose representative chunk already answers (measured on the v11 zero-recall rows:
    /// qst_0185 0.318 rich vs 0.519 representative-chunk-only). The whole shortlist is
    /// re-scored, not a top band: the documents the rich passage pushes below the cut sit deep
    /// in the rich ranking (qst_0185 rank 127 of 454, qst_0178 197). Cost: one extra CE pass
    /// over the documents that carry nearest chunks (about the shortlist size).
    pub ce_rich_floor: bool,
    /// `STRATA_LLM_RERANK_CE_MAX_CHUNKS` (default 0 = off, 0..=[`CE_MAX_CHUNKS_MAX`]): when above
    /// 0 and the final selection is the cross-encoder (`llm_final_ce`), score up to this many
    /// distinct passages per shortlisted document separately and keep the document's maximum
    /// score (max-over-k). Passages: the question-nearest chunk, the question-term-overlap
    /// representative chunk, then further nearest chunks up to k; duplicate passages are skipped
    /// and concatenation is not used in this mode. Off keeps the single-passage path
    /// byte-identical.
    pub ce_max_chunks: usize,
    /// `STRATA_LLM_RERANK_DOC_PREFIX` (default false): prepend the document's compact source
    /// label and publication date (`<source> · <title> · <date>\n`) to cross-encoder passages and
    /// LLM selector excerpts, so near-duplicates from different sources are distinguishable.
    /// Off keeps the pre-existing `title\ntext` passage byte-identical; with no source/date the
    /// prefixed builder is byte-identical too.
    pub doc_prefix: bool,
    /// `STRATA_LLM_RERANK_SCREEN_DEEP_DOCS` (default 0 = off): documents taken from the screen
    /// order immediately beyond the CE screen window (`docs`) and pre-screened with a short
    /// passage (title + the first `screen_deep_chars` characters of the document's screen
    /// chunk). The top `screen_deep_keep` of them join the shortlist beside the CE screen's top
    /// documents, so the final cross-encoder scores them on the full passage. Measured on the
    /// v11 zero-recall EnterpriseRAG-Bench rows: 15 of the 23 misses have their gold document
    /// outside the 1500-document CE screen order (original-dense document rank 1214-14836),
    /// because the screen window reaches only the head of the min-rank order. A short-passage
    /// stage-1 pass over the next band is cheaper per document than the full-chunk screen, so it
    /// widens the window without raising the full-chunk screen cost.
    pub screen_deep_docs: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DEEP_KEEP` (default 0 = `shortlist_docs`): how many of the
    /// deep-band documents (the top by short-passage score) enter the shortlist.
    pub screen_deep_keep: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DEEP_CHARS` (default 0 = [`LLM_RERANK_SCREEN_DEEP_CHARS`]):
    /// longest body text of one deep-band short passage (the title is added on top).
    pub screen_deep_chars: usize,
    /// `STRATA_LLM_RERANK_SCREEN_DIRECT` (default false): when the CE screen and the final CE
    /// selection score the same passage (`screen_dense_chunk` off, `ce_nearest_chunks == 0`,
    /// `ce_rich_floor` off, `llm_docs == 0`), take the final documents directly from the screen's
    /// full document order (the screen ranking, then the rank-major head documents the screen did
    /// not score) instead of re-scoring the shortlist on byte-identical passages. When the
    /// passages differ, each screened document whose final passage is still byte-identical reuses
    /// its screen score in the final CE call.
    pub screen_direct: bool,
    /// `STRATA_CANDIDATE_MIN_RANK_WEIGHTED` (default false): under `min_rank_order`, rank a chunk
    /// or document by `raw_rank / list_weight` instead of the raw rank, so high-weight precision
    /// lists (original dense 25, pair 3.0, title phrase 2.5) keep priority over broad title and
    /// lexical lists.
    pub min_rank_weighted: bool,
    /// `STRATA_LLM_RERANK_SPECIFICITY_WEIGHT` (default 0.0 = off, 0.0..=1.0): after the final
    /// cross-encoder ranks the shortlist (`STRATA_LLM_RERANK_FINAL_CE`), blend an IDF-weighted
    /// content-specificity score computed over the shortlist's documents into each document's
    /// CE score (`ce + weight * normalised_specificity`). 0.0 skips the computation and keeps the
    /// cross-encoder order byte-identical.
    pub specificity_weight: f32,
    /// `STRATA_LLM_RERANK_RARE_CHUNK` (default false): pick each document's representative chunk
    /// for the CE screen/final passage and the max-over-k passage list by the question's rare
    /// terms first, then question-term overlap, dense similarity, chunk order and id. Off keeps
    /// the pre-existing question-term-overlap representative byte-identical.
    pub rare_chunk: bool,
    /// `STRATA_LLM_RERANK_GRADE_DOCS` (default 0 = off): after the cross-encoder final selection
    /// (`llm_final_ce`, not `llm_skip_final`), the chat model grades this many top documents one
    /// at a time and the ranking is stably re-ordered by grade (`crate::grade`).
    pub grade_docs: usize,
    /// `STRATA_LLM_RERANK_GRADE_CONCURRENCY`: grading calls one search keeps in flight.
    pub grade_concurrency: usize,
}

/// How many documents the grading stage reads: `grade_docs` when the cross-encoder makes the
/// final selection, else 0 (the LLM selector's own order is not re-graded).
fn grading_docs(screen: &ScreenOpts) -> usize {
    if screen.llm_final_ce && !screen.llm_skip_final {
        screen.grade_docs
    } else {
        0
    }
}

impl ScreenOpts {
    /// The pre-existing behaviour: no screen.
    pub const OFF: Self = Self {
        docs: 0,
        shortlist_docs: 0,
        head_docs: 0,
        chars: 0,
        full_chars: 0,
        llm_docs: 0,
        llm_batch_docs: 0,
        llm_screen_pick: 0,
        llm_final_docs: 0,
        llm_screen_max_tokens: 0,
        llm_max_tokens: 0,
        llm_title_chars: 0,
        llm_final_inclusive: false,
        llm_skip_final: false,
        llm_final_head_docs: 0,
        min_rank_order: false,
        llm_screen_concurrency: 0,
        llm_final_ce: false,
        llm_orig_dense_docs: 0,
        ce_nearest_chunks: 0,
        screen_dense_chunk: false,
        ce_rich_floor: false,
        ce_max_chunks: 0,
        doc_prefix: false,
        screen_deep_docs: 0,
        screen_deep_keep: 0,
        screen_deep_chars: 0,
        screen_direct: false,
        min_rank_weighted: false,
        specificity_weight: 0.0,
        rare_chunk: false,
        grade_docs: 0,
        grade_concurrency: 0,
    };
}

/// Default longest body text of one deep-band short-passage screen document
/// (`ScreenOpts::screen_deep_chars`).
pub const LLM_RERANK_SCREEN_DEEP_CHARS: usize = 200;

/// How deep into each retrieval list the min-rank candidate ordering looks up chunk documents
/// (`STRATA_CANDIDATE_MIN_RANK`): the configured candidate pool, bounded by [`MAX_CANDIDATES`], so
/// a 12,000-document pool is not silently capped at a fixed 3,500-rank lookup depth. With the
/// default 50-row pool this is 50 (unchanged from the old `min(3_500, pool)`).
fn min_rank_lookup_depth(pass_limit: usize) -> usize {
    pass_limit.clamp(1, MAX_CANDIDATES)
}

/// The min-rank key of a chunk/document: `(effective_rank, raw_rank, list_index)`, ordered
/// ascending (lower is better). Without weighting the effective rank equals the raw rank, so the
/// pre-existing order is preserved; with weighting (`min_rank_weighted`) the effective rank is
/// `raw_rank / list_weight` (a zero/non-finite weight falls back to 1.0).
type MinRankKey = (f32, usize, usize);

/// Best (lowest) min-rank key a chunk reaches in any retrieval list, keyed by chunk id. A
/// document that is rank 30 of one variant list must not be buried under rank-2,000 documents of
/// another list.
fn min_rank_keys(
    lists: &[Vec<Uuid>],
    weights: &[f32],
    weighted: bool,
) -> HashMap<Uuid, MinRankKey> {
    let mut best: HashMap<Uuid, MinRankKey> = HashMap::new();
    for (li, list) in lists.iter().enumerate() {
        let weight = if weighted {
            let w = weights.get(li).copied().unwrap_or(1.0);
            if w.is_finite() && w > 0.0 { w } else { 1.0 }
        } else {
            1.0
        };
        for (rank, id) in list.iter().enumerate() {
            let eff = if weighted {
                rank as f32 / weight
            } else {
                rank as f32
            };
            let key: MinRankKey = (eff, rank, li);
            let e = best
                .entry(*id)
                .or_insert((f32::INFINITY, usize::MAX, usize::MAX));
            let better = key
                .0
                .total_cmp(&e.0)
                .then_with(|| key.1.cmp(&e.1))
                .then_with(|| key.2.cmp(&e.2))
                == std::cmp::Ordering::Less;
            if better {
                *e = key;
            }
        }
    }
    best
}

/// Best (lowest) raw rank a chunk reaches in any retrieval list, keyed by chunk id.
#[cfg(test)]
fn best_rank_by_chunk(lists: &[Vec<Uuid>]) -> HashMap<Uuid, (usize, usize)> {
    let mut best: HashMap<Uuid, (usize, usize)> = HashMap::new();
    for (li, list) in lists.iter().enumerate() {
        for (rank, id) in list.iter().enumerate() {
            let e = best.entry(*id).or_insert((usize::MAX, usize::MAX));
            if rank < e.0 {
                *e = (rank, li);
            }
        }
    }
    best
}

/// Order candidate documents by the lowest min-rank key of their candidate chunks (ties by
/// document id), capped at `limit`. With `weighted` false the key is the raw best rank, matching
/// [`best_rank_by_chunk`].
fn min_rank_docs_ordered(
    candidates: &[ScoredChunk],
    lists: &[Vec<Uuid>],
    weights: &[f32],
    weighted: bool,
    limit: usize,
) -> Vec<Uuid> {
    if limit == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let best = min_rank_keys(lists, weights, weighted);
    let missing: MinRankKey = (f32::INFINITY, usize::MAX, usize::MAX);
    let mut doc_rank: HashMap<Uuid, MinRankKey> = HashMap::new();
    for c in candidates {
        let r = best.get(&c.chunk.chunk_id).copied().unwrap_or(missing);
        let e = doc_rank.entry(c.chunk.document_id).or_insert(missing);
        let less =
            r.0.total_cmp(&e.0)
                .then_with(|| r.1.cmp(&e.1))
                .then_with(|| r.2.cmp(&e.2))
                == std::cmp::Ordering::Less;
        if less {
            *e = r;
        }
    }
    let mut docs: Vec<(Uuid, MinRankKey)> = doc_rank.into_iter().collect();
    docs.sort_by(|a, b| {
        a.1.0
            .total_cmp(&b.1.0)
            .then_with(|| a.1.1.cmp(&b.1.1))
            .then_with(|| a.1.2.cmp(&b.1.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    docs.into_iter().take(limit).map(|(id, _)| id).collect()
}

/// Candidate documents ordered by the best rank any of their candidate chunks reaches in any
/// retrieval list (lowest first, ties by the list that supplied the rank, then document id),
/// capped at `limit`.
#[cfg(test)]
fn min_rank_docs(candidates: &[ScoredChunk], lists: &[Vec<Uuid>], limit: usize) -> Vec<Uuid> {
    min_rank_docs_ordered(candidates, lists, &[], false, limit)
}

/// The candidate chunk ids of the min-rank pool, in document order: each document contributes up
/// to `per_doc` of its chunks (in best-rank order). With `count_docs` the pool budget `budget`
/// counts DOCUMENTS (`budget` distinct documents, each with its sibling chunks), so the
/// `per_doc` sibling chunks no longer shrink how many documents the pool covers; otherwise the
/// budget counts chunk ids (the pre-existing behaviour).
fn min_rank_pool_ids(
    doc_order: &[(Uuid, MinRankKey)],
    by_doc: &HashMap<Uuid, Vec<(MinRankKey, Uuid)>>,
    budget: usize,
    per_doc: usize,
    count_docs: bool,
) -> Vec<Uuid> {
    if budget == 0 {
        return Vec::new();
    }
    let mut out: Vec<Uuid> = Vec::new();
    let mut seen: HashSet<Uuid> = HashSet::new();
    let mut docs = 0usize;
    for (doc, _) in doc_order {
        if (count_docs && docs >= budget) || (!count_docs && out.len() >= budget) {
            break;
        }
        let Some(chunks) = by_doc.get(doc) else {
            continue;
        };
        if count_docs {
            docs += 1;
        }
        for (_, id) in chunks.iter().take(per_doc) {
            if !count_docs && out.len() >= budget {
                break;
            }
            if seen.insert(*id) {
                out.push(*id);
            }
        }
    }
    out
}

/// Full retrieval-list chunk→document map (chunk ids of every list entry up to the lookup depth
/// mapped to their document id, `docs_of`). The list-head helpers use it so a document whose best
/// dense chunk lost the per-document fetch cap (at most 3 chunks) is still mapped to its document
/// instead of being silently skipped (F3).
type ChunkDocMap = HashMap<Uuid, Uuid>;

/// The deduplicated union of the first `depth` chunk ids of every retrieval list, in list order.
/// Drives the full chunk→document map (`ChunkDocMap`, F3) regardless of the candidate ordering
/// mode, so a dense chunk not fetched into `candidates` still maps to its document.
fn list_union_ids(lists: &[Vec<Uuid>], depth: usize) -> Vec<Uuid> {
    let mut union: Vec<Uuid> = Vec::new();
    let mut seen: HashSet<Uuid> = HashSet::new();
    for list in lists {
        for id in list.iter().take(depth) {
            if seen.insert(*id) {
                union.push(*id);
            }
        }
    }
    union
}

/// Extends the full chunk→document map (`ChunkDocMap`, F3) with one pass' `docs_of` rows.
fn extend_chunk_doc(chunk_doc: &mut ChunkDocMap, docs_of: &HashMap<Uuid, Uuid>) {
    chunk_doc.extend(docs_of.iter().map(|(chunk, doc)| (*chunk, *doc)));
}

/// Candidate documents ordered by their best dense similarity (highest first), capped at `limit`.
/// This is the document order the LLM screen reads: the densest matches first, so a long pool is
/// presented in the order most likely to contain the answering document.
fn dense_ranked_docs(candidates: &[ScoredChunk], limit: usize) -> Vec<Uuid> {
    if limit == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut best: HashMap<Uuid, f32> = HashMap::new();
    for c in candidates {
        let s = c.scores.dense.unwrap_or(f32::MIN);
        let entry = best.entry(c.chunk.document_id).or_insert(f32::MIN);
        if s > *entry {
            *entry = s;
        }
    }
    let mut docs: Vec<(Uuid, f32)> = best.into_iter().collect();
    docs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    docs.into_iter().take(limit).map(|(id, _)| id).collect()
}

/// The document order the LLM screen reads: the rank-major head of every retrieval list (up to
/// `head_docs` documents), then the deep heads of the original and HyDE dense lists (up to
/// `dense_head_slots` documents per list), then the candidate documents by best dense
/// similarity, deduplicated and capped at `limit`. The head keeps documents found only by the
/// lexical / title / title-phrase / pair lists (no dense score, sorted last by similarity)
/// inside the screened shortlist; the dense tail covers the rest of the candidate pool. With
/// `head_docs = 200` and `dense_head_slots = 100` the first 400 documents are the v3 selector
/// shortlist, which the final ordering call can also read (`llm_final_head_docs`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn llm_screen_doc_order(
    candidates: &[ScoredChunk],
    lists: &[Vec<Uuid>],
    limit: usize,
    head_docs: usize,
    dense_list_count: usize,
    dense_head_slots: usize,
    min_rank_order: bool,
    orig_dense_docs: usize,
    weights: &[f32],
    min_rank_weighted: bool,
) -> Vec<Uuid> {
    llm_screen_doc_order_with_map(
        candidates,
        lists,
        limit,
        head_docs,
        dense_list_count,
        dense_head_slots,
        min_rank_order,
        orig_dense_docs,
        weights,
        min_rank_weighted,
        &ChunkDocMap::new(),
    )
}

/// [`llm_screen_doc_order`] with the full retrieval-list chunk→document map (`docs_of`, F3).
#[allow(clippy::too_many_arguments)]
fn llm_screen_doc_order_with_map(
    candidates: &[ScoredChunk],
    lists: &[Vec<Uuid>],
    limit: usize,
    head_docs: usize,
    dense_list_count: usize,
    dense_head_slots: usize,
    min_rank_order: bool,
    orig_dense_docs: usize,
    weights: &[f32],
    min_rank_weighted: bool,
    chunk_doc: &ChunkDocMap,
) -> Vec<Uuid> {
    if limit == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let head = rank_major_head_docs_with(candidates, lists, head_docs, chunk_doc);
    // F1: reserve at least half of the post-head window for the min-rank/dense tail, so a large
    // `STRATA_LLM_RERANK_ORIG_DENSE_DOCS` head or variant dense-head slots can never starve the
    // tail (with head 200 and orig 2200 over a 2500-document window the old order gave the tail
    // 0 slots and the original dense head silently replaced it). Layout: rank-major head, capped
    // original-dense head, capped variant dense-head slots (the HyDE variant head must be
    // scheduled ahead of the tail, E), then the min-rank/dense tail filling to `limit`.
    let post_head = limit.saturating_sub(head_docs);
    let tail_reserve = post_head / 2;
    let requested_orig = dense_head_slots.max(orig_dense_docs);
    let orig_slots = requested_orig.min(tail_reserve);
    let orig_heads = if orig_slots > 0 && dense_list_count > 0 {
        dense_head_docs_split(
            candidates,
            lists,
            dense_list_count.min(1),
            orig_slots,
            0,
            &HashSet::new(),
            chunk_doc,
        )
    } else {
        Vec::new()
    };
    // Variant slots may use only the part of the post-head window beyond the original-dense head
    // and the tail's reserved share, so placing the variant head before the tail cannot shrink
    // the tail below its reserved half of the post-head window.
    let variant_slots = dense_head_slots.min(
        post_head
            .saturating_sub(orig_slots)
            .saturating_sub(tail_reserve),
    );
    let variant_heads = if variant_slots > 0 && dense_list_count > 1 {
        dense_head_docs_split(
            candidates,
            lists,
            dense_list_count,
            0,
            variant_slots,
            &HashSet::new(),
            chunk_doc,
        )
    } else {
        Vec::new()
    };
    let dense = if min_rank_order {
        min_rank_docs_ordered(candidates, lists, weights, min_rank_weighted, limit)
    } else {
        dense_ranked_docs(candidates, limit)
    };
    tracing::debug!(
        target: "strata::selector",
        limit,
        head = head.len(),
        orig_slots,
        tail = dense.len(),
        variant_slots,
        "screen document order"
    );
    let mut order: Vec<Uuid> = Vec::with_capacity(limit.min(head.len() + dense.len()));
    let mut seen: HashSet<Uuid> = HashSet::new();
    for doc_id in head
        .into_iter()
        .chain(orig_heads)
        .chain(variant_heads)
        .chain(dense)
    {
        if order.len() >= limit {
            break;
        }
        if seen.insert(doc_id) {
            order.push(doc_id);
        }
    }
    order
}

/// Document-level rerank refinement settings for one search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocRerankOpts {
    pub enabled: bool,
    pub docs: usize,
    pub chunks_per_doc: usize,
}

impl DocRerankOpts {
    /// The pre-existing behaviour: chunk-level rerank only, results in chunk-score order.
    pub const OFF: Self = Self {
        enabled: false,
        docs: 0,
        chunks_per_doc: 0,
    };
}
/// Floor for the number of search passes `search_groups_ef` runs when the per-document cap starves
/// `top_k`. The budget grows with the rows the cap can still starve (`fill_pass_budget`), and each
/// retry fetches a doubling window, so a document larger than the whole candidate pool no longer
/// exhausts a fixed 4 x `CANDIDATES` budget.
const MAX_FILL_PASSES: usize = 4;
/// Ceiling on one fill pass' fetched rows per list. Each starved retry doubles the previous pass'
/// window (starting at the candidate pool), capped here so pathological input cannot turn the fill
/// loop into an unbounded scan. Scales with the configured candidate pool (a single pass starts
/// at `candidate_pool`), so a 12,000-row pool is not capped at the 50-row pool's 1,600-row
/// ceiling; the default pool of 50 yields the pre-existing 1,600 rows.
fn max_fill_fetch(candidate_pool: usize) -> usize {
    candidate_pool.max(1).saturating_mul(32)
}
/// Ceiling on the fill passes, independent of `top_k`: bounds the retries on pathological input.
/// The `MAX_FILL_TOTAL` row budget normally stops the loop first.
const MAX_FILL_PASS_CEILING: usize = 12;
/// Ceiling on the cumulative per-list SQL `LIMIT` one search may request across all its fill
/// passes (`SUM(fill_limit)`). Each retry doubles its window, so with the default 50-row pool the
/// ladder starts 50 + 100 + 200 + 400 + 800 = 1,550 and continues in 1,600-row steps up to
/// `MAX_FILL_TOTAL` (5,550), so a wide candidate pool fits one pass. Without this bound a tenant
/// could ingest one huge repetitive document and force `MAX_FILL_PASS_CEILING` passes at
/// `max_fill_fetch` rows each — up to 12 × 1,600 = 19,200 rows scanned per list on a capped query at the default pool.
/// The budget is what stops the loop when the cap keeps starving `top_k`: a document larger than
/// 1,550 fetched ids still starves it. The search then returns the rows it did find within the
/// budget (never an error); exclusion lists grow only by ids a completed pass actually fetched.
pub const MAX_FILL_TOTAL: usize = 26_000;
/// RRF weight of the English-stemmed lexical list when `STRATA_LEXICAL_STEM` is on. Equal to the
/// unstemmed lexical list's 1.0: it is a different matcher over the same query (stemmed vs exact
/// lexeme), not a supplement of the same one, and a document matching both legitimately earns both
/// votes. When the flag is off the list is never queried or fused (output is unchanged).
pub const LEXICAL_STEM_WEIGHT: f32 = 1.0;

#[derive(Debug, Clone, serde::Serialize)]
pub struct Scores {
    pub dense: Option<f32>,
    /// The unstemmed lexical `ts_rank_cd`; when `STRATA_LEXICAL_STEM` is on, a row found only by
    /// the English-stemmed list carries that list's score instead (never both).
    pub lexical: Option<f32>,
    /// `None` = not reranked: the row fell outside the rerank budget (stitching note 9) or its
    /// batch failed (the provider gave no score).
    pub rerank: Option<f32>,
}

/// A rerank score from `rerank_batched`: `None` for the failed-batch placeholder `f32::MIN`, so a
/// passage the provider failed on is reported as not reranked (`null`), never as a score.
pub(crate) fn rerank_score(score: f32) -> Option<f32> {
    (score > f32::MIN).then_some(score)
}

#[derive(Debug, Clone)]
pub struct ScoredChunk {
    pub chunk: ChunkText,
    pub scores: Scores,
    /// `Platform` for a chunk of the platform owner's stores (`Owners::layer_of`).
    pub layer: Layer,
}

/// Precedence ranks by the rerank score; a row outside the rerank budget (`None`) ranks below
/// every reranked row, keeps its RRF order, and is never rescored.
impl Ranked for ScoredChunk {
    fn layer(&self) -> Layer {
        self.layer
    }
    fn score(&self) -> f32 {
        self.scores.rerank.unwrap_or(f32::NEG_INFINITY)
    }
    fn set_score(&mut self, s: f32) {
        if self.scores.rerank.is_some() {
            self.scores.rerank = Some(s);
        }
    }
    fn text(&self) -> &str {
        &self.chunk.text
    }
}

/// Tenant-over-platform precedence for one search (spec platform-knowledge §6): platform
/// candidates whose document `topic_keys` meet `shadow` are dropped before the rerank
/// (`precedence::shadowed`); after it, `precedence::apply` with `opts` (margin, minimum score,
/// the cut to `top_k`, near-duplicate dedup against the kept tenant hits). Nothing changes without platform candidates.
#[derive(Debug, Clone)]
pub struct Precedence {
    pub shadow: HashSet<String>,
    pub opts: PrecedenceOpts,
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct SearchTimings {
    pub search: u64,
    pub rerank: u64,
    /// Dense+lexical search passes run: 1 unless the per-document cap starved `top_k` and the fill
    /// loop re-queried (`search_groups_ef`). Diagnostic only — not reported in `Timings`.
    pub passes: u32,
    /// Screening batches (LLM screen or CE screen / deep band) that still failed after their
    /// bounded retry; their picks/scores fell back to ordering last. Additive diagnostic counter.
    pub screen_failed_batches: u32,
}

pub(crate) fn elapsed_ms(t: Instant) -> u64 {
    u64::try_from(t.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Reciprocal rank fusion: score(id) = Σ 1 / (k + rank), rank 1-based. Sorted by score desc;
/// equal scores keep first-appearance order (list 0 scanned fully, then list 1, …).
pub fn rrf(lists: &[Vec<Uuid>], k: f32) -> Vec<(Uuid, f32)> {
    rrf_weighted(lists, &vec![1.0; lists.len()], k)
        .expect("rrf supplies exactly one weight per list")
}

/// `rrf` with a per-list weight: score(id) = Σ w_list / (k + rank). `weights` must have exactly
/// one entry per list; a mismatch is a caller bug and returns `InvalidInput` — it must never fuse
/// a list at an unintended 1.0 (the release-build behaviour this replaces).
pub fn rrf_weighted(lists: &[Vec<Uuid>], weights: &[f32], k: f32) -> Result<Vec<(Uuid, f32)>> {
    if lists.len() != weights.len() {
        return Err(StrataError::InvalidInput(format!(
            "rrf: {} list(s) but {} weight(s); one weight per list is required",
            lists.len(),
            weights.len()
        )));
    }
    let mut order: Vec<Uuid> = Vec::new();
    let mut score: HashMap<Uuid, f32> = HashMap::new();
    for (list, &w) in lists.iter().zip(weights) {
        for (rank, id) in list.iter().enumerate() {
            let s = w / (k + (rank + 1) as f32);
            match score.get_mut(id) {
                Some(v) => *v += s,
                None => {
                    score.insert(*id, s);
                    order.push(*id);
                }
            }
        }
    }
    let mut fused: Vec<(Uuid, f32)> = order.into_iter().map(|id| (id, score[&id])).collect();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1)); // stable: ties keep first appearance
    Ok(fused)
}

/// Dense top `candidate_pool` per query vector + lexical top `candidate_pool` over `leaves`
/// (concurrently), fused by RRF and cut to `candidate_pool` (`max(CANDIDATES, rerank_budget)`,
/// capped at `MAX_CANDIDATES`). `lexical_stem` adds an English-stemmed lexical list
/// (`STRATA_LEXICAL_STEM`; see `search_groups_ef`). `q_vecs[0]` is the question itself; any
/// further vectors are expansion variants (see `expand`), and then the question's dense list
/// carries `expand::ORIGINAL_QUERY_WEIGHT`. `scores.dense` is the best similarity over all vectors.
/// At least `max(rerank_candidates, top_k)` fused rows are reranked (capped at `MAX_CANDIDATES`,
/// in provider calls of at most `RERANK_BATCH_SIZE` passages), so every returned row carries a
/// rerank score (rerank desc, ties in RRF order), then truncated to `top_k`. No diversity cap on
/// this path (an eval measures the raw ranking). An empty leaf slice
/// (or no query vectors) is a no-op: `Ok(empty)`, no SQL — this is the eval contract, where a tree
/// with no leaves measures as zero hits before the engine's router guard could reject it. (A
/// caller that passes the same empty scope to `search_groups_ef` directly still gets
/// `InvalidInput`; see there.) Only `tenant`'s leaves and chunks are read. `filter` restricts both
/// candidate searches in SQL (see `ChunkFilter`).
#[allow(clippy::too_many_arguments)]
pub async fn search_leaves(
    pool: &sqlx::PgPool,
    tenant: Tenant,
    inf: &InferenceHandle,
    leaves: &[Uuid],
    q_vecs: &[Vec<f32>],
    q_text: &str,
    top_k: usize,
    rerank_candidates: usize,
    filter: &ChunkFilter,
    lexical_stem: bool,
) -> Result<(Vec<ScoredChunk>, SearchTimings)> {
    search_leaves_ef(
        pool,
        tenant,
        inf,
        leaves,
        q_vecs,
        q_text,
        top_k,
        rerank_candidates,
        filter,
        DEFAULT_EF_SEARCH,
        DEFAULT_EXACT_SCAN_MAX_CHUNKS,
        lexical_stem,
        0,
    )
    .await
}

/// `search_leaves` with the dense searches' `hnsw.ef_search` (`STRATA_HNSW_EF_SEARCH`) and exact-scan
/// threshold (`STRATA_EXACT_SCAN_MAX_CHUNKS`, see `choose_dense_path`).
#[allow(clippy::too_many_arguments)]
pub async fn search_leaves_ef(
    pool: &sqlx::PgPool,
    tenant: Tenant,
    inf: &InferenceHandle,
    leaves: &[Uuid],
    q_vecs: &[Vec<f32>],
    q_text: &str,
    top_k: usize,
    rerank_candidates: usize,
    filter: &ChunkFilter,
    ef_search: u32,
    exact_max_chunks: u64,
    lexical_stem: bool,
    ivfflat_probes: u32,
) -> Result<(Vec<ScoredChunk>, SearchTimings)> {
    // Restore the eval contract for this entry point: an empty scope is a no-op, not an error.
    // The eval paths (`eval::flat`, `tenant_eval::flat`) pass their tree's leaves here, and a tree
    // with none must measure as zero hits rather than turn a previously Ok-empty eval into an
    // error. `search_groups_ef` keeps the explicit signal for a caller that supplies the empty
    // group itself; the HTTP route guards before either.
    if leaves.is_empty() || q_vecs.is_empty() {
        return Ok((Vec::new(), SearchTimings::default()));
    }
    // No diversity control on the eval path: an eval measures the raw ranking.
    let (hits, timings, _) = search_groups_ef(
        pool,
        tenant.into(),
        inf,
        &[DenseGroup { leaves, q_vecs }],
        q_text,
        top_k,
        rerank_candidates,
        0,
        filter,
        ef_search,
        exact_max_chunks,
        lexical_stem,
        None,
        ivfflat_probes,
    )
    .await?;
    Ok((hits, timings))
}

/// One embedding model's share of a search: the leaves embedded by that model and the query
/// vectors that model made (`q_vecs[0]` the question, then any expansion variants).
#[derive(Debug, Clone, Copy)]
pub struct DenseGroup<'a> {
    pub leaves: &'a [Uuid],
    pub q_vecs: &'a [Vec<f32>],
}

/// How one group's dense searches ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupSearch {
    /// Wall time of the group's chunk count and dense searches.
    pub ms: u64,
    pub path: DensePath,
}

/// Passes `search_groups_ef` may run when `max_per_document` starves `top_k`. A starved pass
/// admits at most `max_per_document` rows of a flooding document, so the still-missing rows bound
/// the useful passes; `MAX_FILL_PASSES` stays the floor for small requests and the ceiling bounds
/// retries on pathological input.
fn fill_pass_budget(top_k: usize, max_per_document: usize) -> usize {
    (MAX_FILL_PASSES + top_k.div_ceil(max_per_document.max(1))).min(MAX_FILL_PASS_CEILING)
}

/// `search_leaves_ef` over leaves in several embedding models (spec §6.3): each group's dense
/// searches run over its own leaves with its own vectors, all groups concurrently; the lexical
/// search (model-free) runs once over every group's leaves. One RRF fuses every list: it is
/// rank-based, so similarities from different models are never compared. When `lexical_stem` is
/// on (`STRATA_LEXICAL_STEM`), an English-stemmed lexical search runs as one more list (see
/// `LEXICAL_STEM_WEIGHT`); off, it is never queried and the output is unchanged. `inf` reranks the fused
/// candidates. Each group first counts its leaves' chunks (`leaf_set_chunks`) and takes the exact
/// path at most `exact_max_chunks` (0 = never), else the HNSW path (`choose_dense_path`). Also
/// answers each non-empty group's dense-search time and path, in `groups` order. Only `owners`'
/// leaves and chunks are read; `prec` (when given) ranks platform rows under tenant rows.
///
/// `max_per_document > 0` caps how many chunks one document contributes. Because the cap runs
/// after a pass' fetch, one document can fill the candidate pool and starve `top_k`; when that
/// happens, further passes re-query excluding the chunk ids each completed pass fetched and append
/// their fused order after the previous pass'. Each retry doubles its fetch window up to
/// `max_fill_fetch`, but the per-list `LIMIT` summed across every pass is capped at
/// `MAX_FILL_TOTAL` (5,550 rows; the default 50-row pool ladder is
/// 50 + 100 + 200 + 400 + 800, then 1,600-row steps up to the budget), so the
/// pass-count ceiling can never turn a tenant's one huge repetitive document into ~19,200 rows of
/// dense/lexical scan per list. A document larger than that budget still starves `top_k`; the
/// search returns the rows it found within the budget and never errors. With
/// `max_per_document == 0`, or when the first pass already fills `top_k`, exactly one pass runs.
///
/// A non-empty `groups` whose every group has empty leaves or no query vectors is a
/// caller-selected empty scope and returns `InvalidInput`; passing no groups at all is a no-op
/// (`Ok` empty). The engine answers a childless router with an empty result before this call, and
/// `search_leaves_ef` (the eval entry point) guards an empty leaf slice to `Ok(empty)` itself.
#[allow(clippy::too_many_arguments)]
pub async fn search_groups_ef(
    pool: &sqlx::PgPool,
    owners: Owners,
    inf: &InferenceHandle,
    groups: &[DenseGroup<'_>],
    q_text: &str,
    top_k: usize,
    rerank_candidates: usize,
    max_per_document: usize,
    filter: &ChunkFilter,
    ef_search: u32,
    exact_max_chunks: u64,
    lexical_stem: bool,
    prec: Option<&Precedence>,
    ivfflat_probes: u32,
) -> Result<(Vec<ScoredChunk>, SearchTimings, Vec<GroupSearch>)> {
    search_groups_ef_with_pool(
        pool,
        owners,
        inf,
        groups,
        q_text,
        top_k,
        rerank_candidates,
        rerank_candidates,
        max_per_document,
        filter,
        ef_search,
        exact_max_chunks,
        lexical_stem,
        prec,
        &[],
        &[],
        false,
        ScreenOpts::OFF,
        None,
        RERANK_BATCH_CONCURRENCY,
        DocRerankOpts::OFF,
        0.0,
        ivfflat_probes,
    )
    .await
}

/// [`search_groups_ef`] with an explicit fused candidate-pool budget (`candidate_pool_requested`,
/// clamped into `[CANDIDATES, MAX_CANDIDATES]` and never below the rerank budget). A wide pool lets
/// a document-level caller (e.g. a flat corpus search with one chunk per document) see many more
/// documents than the cross-encoder can score, then rerank the best of them.
#[allow(clippy::too_many_arguments)]
pub async fn search_groups_ef_with_pool(
    pool: &sqlx::PgPool,
    owners: Owners,
    inf: &InferenceHandle,
    groups: &[DenseGroup<'_>],
    q_text: &str,
    top_k: usize,
    rerank_candidates: usize,
    candidate_pool_requested: usize,
    max_per_document: usize,
    filter: &ChunkFilter,
    ef_search: u32,
    exact_max_chunks: u64,
    lexical_stem: bool,
    prec: Option<&Precedence>,
    lexical_queries: &[String],
    research_queries: &[String],
    llm_rerank: bool,
    screen: ScreenOpts,
    aux_text: Option<&str>,
    rerank_concurrency: usize,
    doc_rerank: DocRerankOpts,
    min_rerank_score: f32,
    ivfflat_probes: u32,
) -> Result<(Vec<ScoredChunk>, SearchTimings, Vec<GroupSearch>)> {
    let supplied = groups.len();
    let groups: Vec<DenseGroup<'_>> = groups
        .iter()
        .copied()
        .filter(|g| !g.leaves.is_empty() && !g.q_vecs.is_empty())
        .collect();
    if top_k == 0 || (groups.is_empty() && supplied == 0) {
        return Ok((Vec::new(), SearchTimings::default(), Vec::new()));
    }
    if groups.is_empty() {
        // Every supplied group was dropped: the caller named a scope with nothing searchable in
        // it. `Ok` would report "no results" for a request that never searched anything.
        return Err(StrataError::InvalidInput(
            "no searchable groups: every group has empty leaves or no query vectors".to_string(),
        ));
    }
    let t_search = Instant::now();
    // Every returned row must carry a rerank score (an unreranked row ranks below every reranked
    // one), so the budget is at least `top_k`. A wider budget also widens the dense/lexical
    // candidate pool and the fetched fused pool up to MAX_CANDIDATES: a 256-leaf hierarchical
    // route spans ~50k documents, and a 20-passage rerank window over a 50-pool cannot promote a
    // gold document that sits deeper in the dense/lexical lists.
    let (rerank_budget, candidate_pool) =
        search_budget(rerank_candidates, top_k, candidate_pool_requested);
    // With a diversity cap the fetch spans the whole candidate pool: a document that floods the
    // fused list must not starve top_k of the other documents.
    let fetch_budget = if max_per_document == 0 {
        rerank_budget
    } else {
        candidate_pool
    };
    // The per-document cap is applied AFTER a pass' fetch, so one document's chunks can fill the
    // whole fused pool and leave fewer than `top_k` rows. When that happens (and only then), run
    // further passes that exclude the chunk ids already fetched — the caller's `exclude_chunks`
    // plus every completed pass' `ids` — and append each pass' fused order after the previous one.
    // Only FETCHED ids are excluded: an id fused past the fetch budget was never fetched and must
    // stay eligible for a later pass. The cap counts across all passes, so a later pass can never
    // add a second chunk of a document an earlier pass already filled. Each retry doubles its
    // fetch window (up to `max_fill_fetch`) and the per-list `LIMIT` summed across passes is capped
    // at `MAX_FILL_TOTAL`, so a document larger than the old 4 x 50 budget is walked within a small
    // total budget rather than an unbounded scan. `max_per_document == 0` never enters a second
    // pass and never sets `exclude_chunks`.
    let max_passes = if max_per_document == 0 {
        1
    } else {
        fill_pass_budget(top_k, max_per_document)
    };
    let mut fill_limit = candidate_pool;
    // Cumulative per-list rows this search has asked for, summed across passes. `MAX_FILL_TOTAL`
    // bounds the TOTAL work, not just the pass count: a tenant who ingests one huge repetitive
    // document can keep the cap starving `top_k`, and without this the doubling window would
    // rescan up to `MAX_FILL_PASS_CEILING` times at `max_fill_fetch` rows each (~19,200 per list at the default pool).
    let mut fill_total: usize = 0;
    let mut paths: Option<Vec<DensePath>> = None;
    let mut group_searches: Vec<GroupSearch> = Vec::new();
    let mut seen: HashSet<Uuid> = filter.exclude_chunks.iter().copied().collect();
    let mut pass_filter = filter.clone();
    let mut candidates: Vec<ScoredChunk> = Vec::new();
    // Full retrieval-list chunk→document map across every pass (`docs_of`, F3). The list-head
    // helpers use it so a document whose dense-best chunk was not fetched into `candidates` (the
    // per-document fetch cap keeps at most 3 chunks) is still mapped to its document.
    let mut chunk_doc: ChunkDocMap = ChunkDocMap::new();
    let mut per_doc: HashMap<Uuid, usize> = HashMap::new();
    // The first pass' lists in their own rank order, kept for the LLM selector shortlist (which
    // takes the deep head of the original dense list and its first variant by list rank).
    let mut selector_lists: Vec<Vec<Uuid>> = Vec::new();
    let mut selector_weights: Vec<f32> = Vec::new();
    let mut selector_dense_list_count: usize = 0;
    let mut pass_no: usize = 0;
    loop {
        // Stop before a pass would exceed the cumulative row budget and clamp the last pass to
        // what remains; with the default 50-row pool the ladder lands on
        // 50/100/200/400/800 (1,550 total). The first pass always runs
        // (`candidate_pool <= MAX_CANDIDATES < MAX_FILL_TOTAL`). A document larger than the budget
        // still starves `top_k`: the search returns what it did find, never an error.
        let remaining = MAX_FILL_TOTAL.saturating_sub(fill_total);
        if remaining == 0 {
            break;
        }
        let pass_limit = fill_limit.min(remaining);
        pass_no += 1;
        let pass = search_pass(
            pool,
            owners,
            &groups,
            paths.as_deref(),
            q_text,
            pass_limit as i64,
            &pass_filter,
            ef_search,
            exact_max_chunks,
            lexical_stem,
            lexical_queries,
            research_queries,
            ivfflat_probes,
        )
        .await?;
        fill_total += pass_limit;
        if pass_no == 1 {
            group_searches = pass.group_searches;
            paths = Some(pass.paths);
            if llm_rerank {
                selector_lists = pass.lists.clone();
                selector_weights = pass.weights.clone();
                selector_dense_list_count = pass.dense_list_count;
            }
        }
        // Under the min-rank ordering the candidate order comes from `min_rank_keys` below, so
        // the weighted RRF fusion is not used (and not computed): the list weights apply to the
        // min-rank keys only with `min_rank_weighted`.
        let fused: Vec<(Uuid, f32)> = if screen.min_rank_order && !pass.lists.is_empty() {
            Vec::new()
        } else {
            rrf_weighted(&pass.lists, &pass.weights, RRF_K)?
        };
        let take = if max_per_document == 0 {
            fetch_budget
        } else {
            pass_limit
        };
        // Guarantee every list's top entries reach the rerank pool: under heavy RRF crowding a
        // gold chunk that appears in one expansion list (e.g. a rewrite dense list) can sit past
        // the global rerank cutoff. Round-robin the per-list head first, then fill from the fused
        // order; the quota prefix is bounded by the rerank budget, so no extra reranks are spent.
        let mut ordered_ids: Vec<Uuid> = Vec::with_capacity(take);
        let mut picked: HashSet<Uuid> = HashSet::new();
        // Full retrieval-list chunk→document map (F3): populated for the union of the pass'
        // lists unconditionally (not only under `min_rank_order`), so the list-head helpers map
        // a dense chunk that is not among the <=3 fetched candidate chunks in every mode.
        // The lookup depth follows the configured pool (bounded by MAX_CANDIDATES), so a
        // 12,000-document pool reaches list ranks to 12,000 instead of a fixed 3,500.
        let lookup_depth = min_rank_lookup_depth(pass_limit);
        let union = list_union_ids(&pass.lists, lookup_depth);
        let docs_of = crate::db::search::chunk_documents(pool, owners, &union).await?;
        extend_chunk_doc(&mut chunk_doc, &docs_of);
        if screen.min_rank_order && !pass.lists.is_empty() {
            // `STRATA_CANDIDATE_MIN_RANK`: the pool is a set of DOCUMENTS ordered by the best
            // (lowest) rank any of their chunks reaches in any retrieval list. Chunks are grouped
            // by document first: ordering chunks alone would put rank-0 chunks of all ~25 lists
            // before rank-1 chunks, so a gold document at rank 2,000 of one variant list would
            // still sit past a 12,000-chunk pool. Ties break by the list that supplied the rank,
            // then document id. With `min_rank_weighted` the key is `raw_rank / list_weight`.
            let best = min_rank_keys(&pass.lists, &pass.weights, screen.min_rank_weighted);
            let missing: MinRankKey = (f32::INFINITY, usize::MAX, usize::MAX);
            let mut by_doc: HashMap<Uuid, Vec<(MinRankKey, Uuid)>> = HashMap::new();
            for id in &union {
                let Some(doc) = docs_of.get(id) else {
                    continue;
                };
                let key = best.get(id).copied().unwrap_or(missing);
                by_doc.entry(*doc).or_default().push((key, *id));
            }
            for chunks in by_doc.values_mut() {
                chunks.sort_by(|a, b| {
                    a.0.0
                        .total_cmp(&b.0.0)
                        .then_with(|| a.0.1.cmp(&b.0.1))
                        .then_with(|| a.0.2.cmp(&b.0.2))
                        .then_with(|| a.1.cmp(&b.1))
                });
            }
            let mut doc_order: Vec<(Uuid, MinRankKey)> = by_doc
                .iter()
                .map(|(doc, chunks)| (*doc, chunks.first().map(|c| c.0).unwrap_or(missing)))
                .collect();
            doc_order.sort_by(|a, b| {
                a.1.0
                    .total_cmp(&b.1.0)
                    .then_with(|| a.1.1.cmp(&b.1.1))
                    .then_with(|| a.1.2.cmp(&b.1.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let per_doc = if max_per_document > 0 && (doc_rerank.enabled || llm_rerank) {
                max_per_document.max(3)
            } else {
                max_per_document.max(1)
            };
            // Under the LLM selector / document rerank the pool budget counts DOCUMENTS when
            // `max_per_document > 0`, so the up-to-3 sibling chunks per document no longer shrink
            // a 12,000 chunk pool to ~4,000-6,000 documents.
            let count_docs = max_per_document > 0 && (doc_rerank.enabled || llm_rerank);
            ordered_ids = min_rank_pool_ids(&doc_order, &by_doc, take, per_doc, count_docs);
        } else {
            if pass.lists.len() > 1 && pass.lists.len() <= rerank_budget && !pass.weights.is_empty()
            {
                let total_weight: f32 = pass.weights.iter().sum();
                let quotas: Vec<usize> = pass
                    .weights
                    .iter()
                    .map(|w| (rerank_budget as f32 * *w / total_weight).floor() as usize)
                    .collect();
                let max_quota = quotas.iter().copied().max().unwrap_or(0);
                for rank in 0..max_quota {
                    for (i, list) in pass.lists.iter().enumerate() {
                        if rank >= quotas[i] {
                            continue;
                        }
                        if let Some(id) = list.get(rank)
                            && picked.insert(*id)
                        {
                            ordered_ids.push(*id);
                        }
                    }
                }
            }
            for (id, _) in &fused {
                if ordered_ids.len() >= take {
                    break;
                }
                if picked.insert(*id) {
                    ordered_ids.push(*id);
                }
            }
        }
        let ids: Vec<Uuid> = ordered_ids;
        let mut by_id: HashMap<Uuid, ChunkText> = fetch_chunks(pool, owners, &ids)
            .await?
            .into_iter()
            .map(|c| (c.chunk_id, c))
            .collect();
        // RRF order; a chunk deleted between search and fetch simply drops out. Shadowing (the
        // strongest precedence rule) drops a platform row before the cap or the rerank sees it.
        // Under a per-document cap, keep that document's chunks with the best fused (RRF)
        // position rather than the first to arrive: the answering chunk can enter through a
        // later list while earlier lists carry lower-value siblings of the same document.
        let fused_pos: HashMap<Uuid, usize> = if screen.min_rank_order {
            // With min-rank ordering the candidate order itself is the best-ranked order, so a
            // document's kept chunks (and its representative chunk) follow it.
            ids.iter().enumerate().map(|(i, id)| (*id, i)).collect()
        } else {
            fused
                .iter()
                .enumerate()
                .map(|(i, (id, _))| (*id, i))
                .collect()
        };
        // Keep a few extra chunks per document when the LLM selector or document-level rerank
        // is active: the final selection below still enforces `max_per_document`, while the
        // reranker/selector can now see a sibling chunk that actually answers the question
        // instead of only the lowest-`ord` chunk a title/lexical hit maps to.
        let fetch_cap = if max_per_document > 0 && (doc_rerank.enabled || llm_rerank) {
            max_per_document.max(3)
        } else {
            max_per_document
        };
        let mut selected: Option<HashSet<Uuid>> = None;
        if max_per_document > 0 {
            let mut per_doc_best: HashMap<Uuid, Vec<(usize, Uuid)>> = HashMap::new();
            for id in &ids {
                let Some(chunk) = by_id.get(id) else {
                    continue;
                };
                let layer = owners.layer_of(chunk.owner);
                if prec.is_some_and(|p| {
                    layer == Layer::Platform && precedence::shadowed(&chunk.topic_keys, &p.shadow)
                }) {
                    continue;
                }
                per_doc_best
                    .entry(chunk.document_id)
                    .or_default()
                    .push((fused_pos.get(id).copied().unwrap_or(usize::MAX), *id));
            }
            let mut keep: HashSet<Uuid> = HashSet::new();
            for list in per_doc_best.into_values() {
                for id in order_doc_chunks(&list, &pass.dense_by, doc_rerank.enabled)
                    .into_iter()
                    .take(fetch_cap)
                {
                    keep.insert(id);
                }
            }
            selected = Some(keep);
        }
        for id in &ids {
            let Some(chunk) = by_id.remove(id) else {
                continue;
            };
            let layer = owners.layer_of(chunk.owner);
            if prec.is_some_and(|p| {
                layer == Layer::Platform && precedence::shadowed(&chunk.topic_keys, &p.shadow)
            }) {
                continue;
            }
            if let Some(keep) = &selected {
                if !keep.contains(id) {
                    continue;
                }
                let n = per_doc.entry(chunk.document_id).or_insert(0);
                if *n >= fetch_cap {
                    continue;
                }
                *n += 1;
            }
            candidates.push(ScoredChunk {
                scores: Scores {
                    dense: pass.dense_by.get(&chunk.chunk_id).copied(),
                    lexical: pass.lexical_by.get(&chunk.chunk_id).copied(),
                    rerank: None,
                },
                layer,
                chunk,
            });
        }
        // Stop once the cap has not starved top_k (the common case, and every pass with
        // `max_per_document == 0`), once no list filled — nothing more exists — or once either
        // the extra-pass budget or the cumulative row budget is spent.
        let starved = max_per_document > 0 && candidates.len() < top_k;
        if !starved || pass.all_short || pass_no >= max_passes || fill_total >= MAX_FILL_TOTAL {
            break;
        }
        // Grow the exclusion by exactly the ids this pass FETCHED, never its whole fused list: an
        // id fused past the fetch budget was never fetched, so excluding it would hide a genuinely
        // eligible chunk from every later pass forever. `seen` began as the caller's
        // `exclude_chunks`, so after each pass it is the union of those exclusions and the ids
        // fetched by every completed pass — exactly what a later pass must not fetch again.
        seen.extend(ids.iter().copied());
        pass_filter.exclude_chunks = seen.iter().copied().collect();
        // A pass that was flooded by one capped document fetched only a window of it; widen the
        // next window so the document is walked in logarithmically many passes.
        fill_limit = (fill_limit * 2).min(max_fill_fetch(candidate_pool));
    }
    let passes = u32::try_from(pass_no).unwrap_or(u32::MAX);
    // Across all passes the rerank budget is still the first `rerank_budget` rows of the combined
    // order, never one budget per pass: extra passes add candidates, not rerank calls.
    let n_rerank = rerank_budget.min(candidates.len());
    if n_rerank == 0 {
        let candidates = apply_precedence(candidates, prec, top_k);
        return Ok((
            candidates,
            SearchTimings {
                search: elapsed_ms(t_search),
                rerank: 0,
                passes,
                screen_failed_batches: 0,
            },
            group_searches,
        ));
    }

    // The shortlist document order, kept for the selector shortfall backfill.
    let mut shortlist_doc_order: Vec<Uuid> = Vec::new();
    // Documents ranked by the cross-encoder screen, best first (empty when the screen is off or
    // failed). Drives the selector shortlist, the shortfall backfill and the selector-failure
    // fallback.
    let mut screened_order: Vec<Uuid> = Vec::new();
    // The CE screen's own scores/passages for `STRATA_LLM_RERANK_SCREEN_DIRECT` (empty when the
    // flag is off, so the final CE scores every document exactly as before).
    let mut screened_reuse: ScreenScores = ScreenScores::default();
    // True when the CE screen ran, succeeded on every batch and may be taken directly as the
    // final CE selection (`screen_direct_eligible`); false on every other path.
    let mut screen_direct_selection = false;
    // The screen's own body text (the nearest chunk when `screen_dense_chunk` is on) per
    // screened document, so the final CE passage matches the screen passage.
    let mut screen_bodies: HashMap<Uuid, String> = HashMap::new();
    // Screening batches (LLM screen and CE screen) that failed after their retry; recorded in
    // `SearchTimings::screen_failed_batches`.
    let mut screen_failed_batches: u32 = 0;
    let title_chars = if screen.llm_title_chars == 0 {
        LLM_RERANK_TITLE_CHARS
    } else {
        screen.llm_title_chars
    };
    // F3: full-document representative chunks (filled inside the CE-screen branch below);
    // declared here so the final result can return them as the chosen documents' chunk.
    let mut rep_chunks: HashMap<Uuid, ChunkText> = HashMap::new();
    let llm_shortlist: Vec<LlmCandidate> = if llm_rerank {
        // One representative chunk per document, with two evidence excerpts: a short one to screen
        // many documents and a longer one to order the shortlisted few. The excerpt is centred on
        // the question's own terms so the answer sentence is visible even when it sits deep
        // inside a long chunk. The representative chunks are the document's candidate chunks with
        // the most distinct question terms in their text (ties by dense similarity), so the
        // selector reads the section that carries the question's vocabulary, not only the
        // dense-nearest section.
        let mut terms = question_terms(q_text);
        if let Some(aux) = aux_text {
            terms.extend(question_terms(aux));
        }
        // `STRATA_LLM_RERANK_RARE_CHUNK`: rank the candidate chunks by the question's rare terms
        // first (lexicographic rare-first, then question-term overlap, then dense similarity) so
        // the representative chunk carries the distinctive entity/number/identifier. Off keeps
        // the pre-existing question-term-overlap order byte-identical.
        let rare_chunk = screen.rare_chunk;
        let rare_terms = if rare_chunk {
            question_rare_terms(q_text)
        } else {
            HashSet::new()
        };
        let mut by_doc: HashMap<Uuid, Vec<&ScoredChunk>> = HashMap::new();
        for c in &candidates {
            by_doc.entry(c.chunk.document_id).or_default().push(c);
        }
        for chunks in by_doc.values_mut() {
            chunks.sort_by(|a, b| {
                let ra = if rare_chunk {
                    rare_term_overlap(&a.chunk.text, &rare_terms)
                } else {
                    0
                };
                let rb = if rare_chunk {
                    rare_term_overlap(&b.chunk.text, &rare_terms)
                } else {
                    0
                };
                let oa = question_term_overlap(&a.chunk.text, &terms);
                let ob = question_term_overlap(&b.chunk.text, &terms);
                rb.cmp(&ra).then_with(|| ob.cmp(&oa)).then_with(|| {
                    b.scores
                        .dense
                        .unwrap_or(f32::MIN)
                        .total_cmp(&a.scores.dense.unwrap_or(f32::MIN))
                })
            });
        }
        // F3: representative chunks selected over ALL of a screen-window document's chunks
        // (filled inside the CE-screen branch below); empty for every other document, which keeps
        // the <=3 candidate-chunk representative. Keeps the <=3-chunk candidate set for the final
        // chunk rerank window untouched.
        rep_chunks.clear();
        // The pure LLM-screen path (no CE screen) keeps the pre-existing behaviour; when the CE
        // screen is also enabled (`screen.docs > 0`) the CE-screen branch below runs and unions
        // the LLM screen's picks into the shortlist.
        let doc_order = if screen.llm_docs > 0 && screen.docs == 0 && !by_doc.is_empty() {
            // LLM screen over the candidate pool: the rank-major head of every retrieval list
            // first, then the candidate documents by best dense similarity. Measured on the
            // 2026-12-23 v6 full run: building the shortlist from the dense ranking alone
            // dropped the v3 rank-major list head (documents found only by the lexical, title,
            // title-phrase and pair lists have no dense score and sorted last, cut by the cap)
            // and lost 34 rows v3 had answered (paired document recall 27 W / 34 L / 238 T on
            // 299 common rows). `llm_select_shortlist` screens this list in batches and hands
            // the picks to the final selection (or straight to the cross-encoder rerank with
            // `llm_skip_final`).
            llm_screen_doc_order_with_map(
                &candidates,
                &selector_lists,
                screen.llm_docs,
                screen.head_docs,
                selector_dense_list_count,
                LLM_RERANK_DENSE_HEAD_DOCS,
                screen.min_rank_order,
                screen.llm_orig_dense_docs,
                &selector_weights,
                screen.min_rank_weighted,
                &chunk_doc,
            )
        } else if screen.docs > 0 && screen.shortlist_docs > 0 && !by_doc.is_empty() {
            // Cross-encoder screen of the candidate documents in the same document order the LLM
            // screen reads (`llm_screen_doc_order`: the rank-major list head, then the dense
            // heads, then the min-rank or dense tail — so lexical-only and title-only documents
            // sit at the head instead of sorting last by dense similarity), scored with the full
            // representative chunk (`rerank_passage`: title + whole chunk text). The passage
            // length matters for a cross-encoder: measured on the EnterpriseRAG-Bench zero-recall
            // rows, title + a 240-char excerpt ranked the gold document 214-1508th of ~1,600
            // candidates, while the full chunk ranked it 0-19th of 600. The shortlist is the
            // union of the screen's top documents and the rank-major list head.
            // The screen order runs to the wider of the CE screen and the LLM screen: the
            // listwise LLM screen (`STRATA_LLM_RERANK_LLM_SCREEN_DOCS`) reads the same order,
            // and its picks join the shortlist beside the CE screen's top documents. On the 18
            // baseline zero-recall rows the v12 LLM-screen trace (3500 documents) recovered
            // 10/18 (`v12_funnel.json`) and the union replay recovered 11/18
            // (`retr_union_v17/results.jsonl`), so a deployment that wants both sets both knobs.
            // The deep-band short-passage screen (`STRATA_LLM_RERANK_SCREEN_DEEP_DOCS`) reads
            // the order right after the CE screen window, so the order must reach that far.
            // `STRATA_LLM_RERANK_SCREEN_DOCS`: the CE screen window. When a deployment sets
            // `STRATA_LLM_RERANK_ORIG_DENSE_DOCS` the window widens so the rank-major head + the
            // original-dense head + one variant head all fit (`ce_screen_window`); with the
            // default 0 the window is `screen.docs` unchanged.
            let ce_window = ce_screen_window(
                screen.docs,
                screen.head_docs,
                screen.llm_orig_dense_docs,
                LLM_RERANK_DENSE_HEAD_DOCS,
            );
            let order_limit = ce_window
                .max(screen.llm_docs)
                .max(ce_window.saturating_add(screen.screen_deep_docs));
            let candidate_docs = llm_screen_doc_order_with_map(
                &candidates,
                &selector_lists,
                order_limit,
                screen.head_docs,
                selector_dense_list_count,
                LLM_RERANK_DENSE_HEAD_DOCS,
                screen.min_rank_order,
                screen.llm_orig_dense_docs,
                &selector_weights,
                screen.min_rank_weighted,
                &chunk_doc,
            );
            let screen_chars = if screen.chars == 0 {
                LLM_RERANK_SCREEN_CHARS
            } else {
                screen.chars
            };
            let ce_docs = candidate_docs.len().min(ce_window);
            // F1: log the effective window and order size beside the configured head/head-demand
            // so a window that cannot fit every configured lane is visible in the selector log.
            tracing::debug!(
                target: "strata::selector",
                question = %q_text,
                ce_window,
                order = candidate_docs.len(),
                ce_docs,
                head_docs = screen.head_docs,
                orig_dense_docs = screen.llm_orig_dense_docs,
                "CE screen window"
            );
            let mut ids: Vec<Uuid> = Vec::with_capacity(ce_docs);
            for doc_id in &candidate_docs[..ce_docs] {
                if by_doc.contains_key(doc_id) {
                    ids.push(*doc_id);
                }
            }
            // F3: choose each screen-window document's representative chunk over ALL of its
            // chunks (bounded at `DOC_RERANK_MAX_CHUNKS`), not only the <=3 candidate chunks that
            // survived the per-document fetch cap: the answering chunk can be chunk 5 of 8. The
            // fetch is owner-scoped and fail-soft; on failure `rep_chunks` stays empty and the
            // candidate-chunk representative is kept.
            let dense_scores: HashMap<Uuid, f32> = candidates
                .iter()
                .filter_map(|c| c.scores.dense.map(|s| (c.chunk.chunk_id, s)))
                .collect();
            let full_chunks = fetch_document_chunks_bounded(pool, owners, &ids).await;
            rep_chunks = full_chunks
                .iter()
                .filter_map(|(doc_id, chunks)| {
                    pick_representative_chunk(
                        chunks,
                        &terms,
                        &rare_terms,
                        rare_chunk,
                        &dense_scores,
                    )
                    .cloned()
                    .map(|chunk| (*doc_id, chunk))
                })
                .collect();
            // `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK`: the screen passage is the chunk nearest the
            // original question vector instead of the representative chunk (the candidate chunk
            // with the most question terms). One chunk per document either way, but the token
            // count differs and the fetch adds one SQL query over the screened ids; the
            // representative chunk is the fallback. The fetch is scoped by `owners` (tenant)
            // and `ids` is a subset of the request-filtered candidate documents, so the request
            // filter (source_ids / metadata) is honoured transitively — `fetch_document_chunks_by_similarity`
            // takes no `ChunkFilter` and none is needed for these ids.
            let nearest: HashMap<Uuid, String> = if screen.screen_dense_chunk {
                fetch_nearest_chunks(
                    pool,
                    owners,
                    groups
                        .iter()
                        .find_map(|g| g.q_vecs.first())
                        .map(|v| v.as_slice()),
                    &ids,
                    "screen nearest",
                )
                .await
            } else {
                HashMap::new()
            };
            let mut passages: Vec<String> = Vec::with_capacity(ids.len());
            let mut bodies: HashMap<Uuid, String> = HashMap::new();
            for doc_id in &ids {
                let Some(best) = rep_chunks
                    .get(doc_id)
                    .or_else(|| by_doc.get(doc_id).map(|chunks| &chunks[0].chunk))
                else {
                    continue;
                };
                let title = selector_title(best.title.as_deref(), title_chars);
                let body = screen_passage_body(nearest.get(doc_id).map(String::as_str), &best.text);
                if screen.screen_dense_chunk {
                    bodies.insert(*doc_id, body.to_string());
                }
                passages.push(rerank_passage_doc(
                    &best.source,
                    (!title.is_empty()).then_some(title.as_str()),
                    &best.metadata,
                    body,
                    screen.doc_prefix,
                ));
            }
            screen_bodies = bodies;
            let screen_result = rerank_screen(inf, q_text, &passages).await;
            let screen_all_failed = screen_result.all_failed();
            let ScreenRerank {
                scores: screen_scores,
                failed_batches: screen_failed,
                total_batches: screen_total,
            } = screen_result;
            screen_failed_batches = screen_failed_batches.saturating_add(screen_failed);
            let screened: Vec<Uuid> = match screen_ranked_order(
                &ids,
                &screen_scores,
                screen_failed,
                screen_total,
            ) {
                Some(ranked) => {
                    // Diagnostic (RUST_LOG=strata::selector=debug): the full screened ranking
                    // with scores, in 100-document parts so one log line stays small. A missed
                    // document can then be traced to the screen order (absent from the ranking)
                    // or to its CE rank (present, ranked below the shortlist cut).
                    let parts = ranked.len().div_ceil(100);
                    for (part, chunk) in ranked.chunks(100).enumerate() {
                        let line: Vec<String> = chunk
                            .iter()
                            .map(|(id, s, _)| format!("{id}:{s:.4}"))
                            .collect();
                        tracing::debug!(
                            target: "strata::selector",
                            question = %q_text,
                            part,
                            parts,
                            ranked = %line.join(","),
                            "cross-encoder screen ranked"
                        );
                    }
                    if screen.screen_direct {
                        // Cache only real screen scores: a failed batch's `f32::MIN`
                        // placeholder must never be reused as a final CE score.
                        for (id, score, pos) in &ranked {
                            if *score > f32::MIN {
                                screened_reuse.scores.insert(*id, *score);
                                if let Some(passage) = passages.get(*pos) {
                                    screened_reuse.passages.insert(*id, passage.clone());
                                }
                            }
                        }
                    }
                    ranked.into_iter().map(|(id, _, _)| id).collect()
                }
                None => {
                    if screen_all_failed {
                        tracing::warn!(
                            failed_batches = screen_failed,
                            total_batches = screen_total,
                            "cross-encoder screen failed on every batch; using the retrieval-order shortlist"
                        );
                    } else {
                        tracing::warn!(
                            got = screen_scores.len(),
                            want = ids.len(),
                            "cross-encoder screen returned a mismatched score count; using the retrieval-order shortlist"
                        );
                    }
                    Vec::new()
                }
            };
            // The rank-major list head and the LLM screen picks are computed whether or not the
            // CE screen succeeded: a failed or empty CE screen must not disable the LLM screen
            // when the deployment enables it (`STRATA_LLM_RERANK_LLM_SCREEN_DOCS`).
            let head = rank_major_head_docs_with(
                &candidates,
                &selector_lists,
                screen.head_docs,
                &chunk_doc,
            );
            let llm_picks: Vec<Uuid> = if screen.llm_docs > 0 {
                let mut pairs: Vec<(Uuid, String)> = Vec::new();
                for doc_id in candidate_docs.iter().take(screen.llm_docs) {
                    let Some(best) = rep_chunks
                        .get(doc_id)
                        .or_else(|| by_doc.get(doc_id).map(|chunks| &chunks[0].chunk))
                    else {
                        continue;
                    };
                    let title = selector_title(best.title.as_deref(), title_chars);
                    let body = evidence_snippet_terms(&best.text, &terms, screen_chars);
                    let excerpt = rerank_passage_doc(
                        &best.source,
                        (!title.is_empty()).then_some(title.as_str()),
                        &best.metadata,
                        &body,
                        screen.doc_prefix,
                    );
                    pairs.push((*doc_id, excerpt));
                }
                llm_screen_picks(inf, q_text, &pairs, screen, &mut screen_failed_batches).await
            } else {
                Vec::new()
            };
            if screened.is_empty() {
                // CE screen failed or returned nothing: the retrieval-order shortlist, with the
                // LLM screen picks (when enabled) merged in front of it.
                let fallback = selector_doc_order_with_map(
                    &candidates,
                    LLM_RERANK_DOCS,
                    LLM_RERANK_HEAD_DOCS,
                    &selector_lists,
                    selector_dense_list_count,
                    LLM_RERANK_DENSE_HEAD_DOCS,
                    &chunk_doc,
                );
                llm_fallback_shortlist(&llm_picks, &fallback, LLM_RERANK_DOCS)
            } else {
                tracing::debug!(
                    target: "strata::selector",
                    question = %q_text,
                    screened = screened.len(),
                    top = ?screened.iter().take(10).collect::<Vec<_>>(),
                    "cross-encoder screen"
                );
                screened_order = screened.clone();
                // Union: the screen's top `shortlist_docs`, the deep-band picks, the LLM screen
                // picks (when the LLM screen is enabled beside the CE screen), then the
                // rank-major list head (documents whose excerpt may be uninformative but which
                // sit at the head of a retrieval list), deduplicated in that order and capped
                // by `union_shortlist_cap` (the slots each contributor can fill, never above
                // the LLM screen's batch size, so the union stays in `llm_select_shortlist`'s
                // single-call branch). The final CE selection ranks the whole union.
                // `STRATA_LLM_RERANK_SCREEN_DEEP_DOCS`: a short-passage stage-1 screen over the
                // documents just beyond the CE screen window. The band is scored with a short
                // passage (title + the first `screen_deep_chars` characters of the document's
                // screen chunk), which is cheaper per document than the full-chunk screen, and
                // its top `screen_deep_keep` documents join the shortlist beside the CE
                // screen's top documents, the LLM picks and the rank-major head. The final
                // cross-encoder then scores them on the full passage.
                let deep_keep = if screen.screen_deep_keep == 0 {
                    screen.shortlist_docs
                } else {
                    screen.screen_deep_keep
                };
                // `STRATA_LLM_RERANK_SCREEN_DIRECT`: with identical screen/final passages the
                // final selection reads the screen's full order directly; the deep band (a
                // different, short passage) is not needed. `screen_direct_eligible` requires the
                // screen to have run and succeeded on every batch, `llm_final_ce` without
                // `llm_skip_final`, and a non-empty screened order — with `SCREEN_DOCS=0` or a
                // failed screen the normal path must run instead. `screen_direct_order` unions
                // the screen ranking with the rank-major head so head documents are not lost.
                let direct =
                    screen_direct_eligible(&screen, screen_failed, !screened_order.is_empty());
                screen_direct_selection = direct;
                // F2: the deep band is computed regardless of `direct`: `screen_direct_eligible`
                // requires `screen_deep_docs == 0`, and even if a direct selection and a deep band
                // were ever paired the deep picks are unioned into the shortlist below instead of
                // being silently dropped.
                let deep_picks: Vec<Uuid> = {
                    let band: &[Uuid] =
                        deep_band_docs(&candidate_docs, ce_docs, screen.screen_deep_docs);
                    if band.is_empty() {
                        Vec::new()
                    } else {
                        let deep_chars = if screen.screen_deep_chars == 0 {
                            LLM_RERANK_SCREEN_DEEP_CHARS
                        } else {
                            screen.screen_deep_chars
                        };
                        let d_ids: Vec<Uuid> = band
                            .iter()
                            .copied()
                            .filter(|doc_id| by_doc.contains_key(doc_id))
                            .collect();
                        // `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK` applies to the deep band too:
                        // the band reads the same question-nearest chunk body as the main
                        // screen, and its short passage is anchored on the question terms
                        // instead of the first `deep_chars` characters of the chunk.
                        let band_nearest = if screen.screen_dense_chunk {
                            fetch_nearest_chunks(
                                pool,
                                owners,
                                groups
                                    .iter()
                                    .find_map(|g| g.q_vecs.first())
                                    .map(|v| v.as_slice()),
                                &d_ids,
                                "deep screen nearest",
                            )
                            .await
                        } else {
                            HashMap::new()
                        };
                        let mut d_passages: Vec<String> = Vec::with_capacity(d_ids.len());
                        for doc_id in &d_ids {
                            let Some(best) = rep_chunks
                                .get(doc_id)
                                .or_else(|| by_doc.get(doc_id).map(|chunks| &chunks[0].chunk))
                            else {
                                continue;
                            };
                            let title = selector_title(best.title.as_deref(), title_chars);
                            let text = screen_passage_body(
                                band_nearest.get(doc_id).map(String::as_str),
                                &best.text,
                            );
                            let body = evidence_snippet_terms(text, &terms, deep_chars);
                            d_passages.push(rerank_passage_doc(
                                &best.source,
                                (!title.is_empty()).then_some(title.as_str()),
                                &best.metadata,
                                &body,
                                screen.doc_prefix,
                            ));
                        }
                        let ScreenRerank {
                            scores: deep_scores,
                            failed_batches: deep_failed,
                            total_batches: deep_total,
                        } = rerank_screen(inf, q_text, &d_passages).await;
                        screen_failed_batches = screen_failed_batches.saturating_add(deep_failed);
                        match screen_ranked_order(&d_ids, &deep_scores, deep_failed, deep_total) {
                            Some(ranked) => {
                                let picks: Vec<Uuid> = ranked
                                    .into_iter()
                                    .take(deep_keep)
                                    .map(|(id, _, _)| id)
                                    .collect();
                                tracing::debug!(
                                    target: "strata::selector",
                                    question = %q_text,
                                    band = d_ids.len(),
                                    picks = picks.len(),
                                    "cross-encoder deep screen"
                                );
                                picks
                            }
                            None => {
                                if deep_total > 0 && deep_failed >= deep_total {
                                    tracing::warn!(
                                        failed_batches = deep_failed,
                                        total_batches = deep_total,
                                        "cross-encoder deep screen failed on every batch; skipping the deep band"
                                    );
                                } else {
                                    tracing::warn!(
                                        got = deep_scores.len(),
                                        want = d_ids.len(),
                                        "cross-encoder deep screen returned a mismatched score count; skipping the deep band"
                                    );
                                }
                                Vec::new()
                            }
                        }
                    }
                };
                let batch_docs = if screen.llm_batch_docs == 0 {
                    LLM_RERANK_BATCH_DOCS
                } else {
                    screen.llm_batch_docs
                };
                let screen_pick = if screen.llm_screen_pick == 0 {
                    LLM_RERANK_SCREEN_PICK
                } else {
                    screen.llm_screen_pick
                };
                // F4: `llm_select_shortlist` runs the final cross-encoder over the whole union
                // before its batch-size branch, so the `batch_docs` clamp only applies to the LLM
                // final ordering path; with the CE final selection the union is capped only by
                // `SCREEN_MAX_DOCS`.
                let ce_final = screen.llm_final_ce && !screen.llm_skip_final;
                let union_cap = union_shortlist_cap(
                    screen.shortlist_docs,
                    if screen.screen_deep_docs > 0 {
                        deep_keep
                    } else {
                        0
                    },
                    screen.llm_docs,
                    batch_docs,
                    screen_pick,
                    screen.head_docs,
                    ce_final,
                );
                let selection: Vec<Uuid> = if direct {
                    // Same total ceiling as the non-direct shortlist (`SCREEN_MAX_DOCS`); F2: the
                    // deep-band picks (empty when `direct` is eligible) are kept, never dropped.
                    screen_direct_order(&screened_order, &deep_picks, &head, SCREEN_MAX_DOCS)
                } else {
                    screened_shortlist_or_union(
                        &screened_order,
                        &llm_picks,
                        &deep_picks,
                        &head,
                        screen.shortlist_docs,
                        screen.head_docs,
                        union_cap,
                        SCREEN_MAX_DOCS,
                    )
                };
                // F2: log the effective selection path (direct vs CE union vs LLM ordering).
                tracing::debug!(
                    target: "strata::selector",
                    question = %q_text,
                    path = if direct {
                        "direct"
                    } else if ce_final {
                        "union_ce"
                    } else if screen.llm_skip_final {
                        "skip_final"
                    } else {
                        "llm"
                    },
                    shortlist = selection.len(),
                    direct,
                    deep_picks = deep_picks.len(),
                    llm_picks = llm_picks.len(),
                    head = head.len(),
                    "selector shortlist path"
                );
                selection
            }
        } else {
            selector_doc_order_with_map(
                &candidates,
                LLM_RERANK_DOCS,
                LLM_RERANK_HEAD_DOCS,
                &selector_lists,
                selector_dense_list_count,
                LLM_RERANK_DENSE_HEAD_DOCS,
                &chunk_doc,
            )
        };
        shortlist_doc_order = doc_order.clone();
        // Cross-encoder passages for the shortlist come from the chunks nearest the ORIGINAL
        // question vector, not from the chunk carrying the most question terms: measured on the
        // 2026-12-26 v12 zero-recall replays the answering chunk was often a different chunk of
        // the document (`qst_0091`: answering chunk 3rd by term overlap, 1st by dense similarity,
        // CE 0.97 vs 0.59; `qst_0110`: best CE chunk 9th of 12 by overlap, 2nd by similarity;
        // the top-2 chunks together scored 0.87-0.99 against 0.44 for the overlap chunk). Only
        // the cross-encoder final selection reads these passages (`llm_final_ce`).
        let ce_chunks: HashMap<Uuid, Vec<String>> = if screen.llm_final_ce
            && LLM_RERANK_CE_DENSE_CHUNK
        {
            let qvec = groups.iter().find_map(|g| g.q_vecs.first());
            match qvec {
                Some(v) => match crate::db::search::fetch_document_chunks_by_similarity(
                    pool, owners, &doc_order, v, 1,
                )
                .await
                {
                    Ok(rows) => {
                        let mut m: HashMap<Uuid, Vec<String>> = HashMap::new();
                        for (doc_id, text) in rows {
                            m.entry(doc_id).or_default().push(text);
                        }
                        m
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "ce chunk fetch failed; using the representative chunk");
                        HashMap::new()
                    }
                },
                None => HashMap::new(),
            }
        } else {
            HashMap::new()
        };
        let mut docs = Vec::with_capacity(doc_order.len());
        for doc_id in &doc_order {
            let Some(chunks) = by_doc.get(doc_id) else {
                continue;
            };
            // F3: the full-chunk representative for screen-window docs (selected over ALL chunks),
            // else the candidate-chunk representative (`chunks[0]`).
            let Some(best) = rep_chunks
                .get(doc_id)
                .or_else(|| by_doc.get(doc_id).map(|chunks| &chunks[0].chunk))
            else {
                continue;
            };
            let title = selector_title(best.title.as_deref(), title_chars);
            let screen_chars = if screen.chars == 0 {
                LLM_RERANK_SCREEN_CHARS
            } else {
                screen.chars
            };
            let mut screen_body = evidence_snippet_terms(&best.text, &terms, screen_chars);
            let mut full_body = if screen.full_chars > 0 {
                let flat = best.text.split_whitespace().collect::<Vec<_>>().join(" ");
                flat.chars().take(screen.full_chars).collect::<String>()
            } else {
                evidence_snippet_terms(&best.text, &terms, LLM_RERANK_SNIPPET_CHARS)
            };
            // The LLM screen reads hundreds of documents per call: one excerpt per document
            // keeps its prompt inside a sane token budget. The cross-encoder screen and the
            // final LLM selection keep the second-chunk excerpt.
            if screen.llm_docs == 0
                && let Some(second) = chunks.get(1)
            {
                screen_body.push_str(" … ");
                screen_body.push_str(&evidence_snippet_terms(
                    &second.chunk.text,
                    &terms,
                    screen_chars / 2,
                ));
                if screen.full_chars == 0 {
                    full_body.push_str(" … ");
                    full_body.push_str(&evidence_snippet_terms(
                        &second.chunk.text,
                        &terms,
                        LLM_RERANK_SNIPPET_CHARS / 2,
                    ));
                }
            }
            let with_title = |body: &str| {
                rerank_passage_doc(
                    &best.source,
                    (!title.is_empty()).then_some(title.as_str()),
                    &best.metadata,
                    body,
                    screen.doc_prefix,
                )
            };
            // The cross-encoder passage of the document: its title (when it has one) and the
            // whole chunk text, the same format the chunk rerank uses. A truncated excerpt hides
            // the answering sentence from a cross-encoder (measured on the 94 zero-recall ERB
            // rows: a 240-char excerpt ranked the gold document 214-1508th of ~1,600 candidates,
            // while the full chunk ranked it first). When `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK`
            // is on, the final CE reads the same question-nearest chunk body the screen scored
            // (`screen_bodies`), so a screen lift is not demoted by re-scoring a different
            // chunk; the representative-chunk passage is kept separately for `ce_rich_floor`.
            let title_opt = (!title.is_empty()).then_some(title.as_str());
            let rep_ce = rerank_passage_doc(
                &best.source,
                title_opt,
                &best.metadata,
                &best.text,
                screen.doc_prefix,
            );
            let rich_text: Option<String> = ce_chunks
                .get(doc_id)
                .filter(|texts| !texts.is_empty())
                .map(|texts| texts.join("\n"));
            let ce_text = final_ce_body(
                screen_bodies.get(doc_id).map(String::as_str),
                rich_text.as_deref(),
                &best.text,
            );
            let ce = rerank_passage_doc(
                &best.source,
                title_opt,
                &best.metadata,
                ce_text,
                screen.doc_prefix,
            );
            docs.push(LlmCandidate {
                doc_id: *doc_id,
                title: title.clone(),
                source: best.source.clone(),
                metadata: best.metadata.clone(),
                screen: with_title(&screen_body),
                full: with_title(&full_body),
                ce,
                rep_ce,
            });
        }
        docs
    } else {
        Vec::new()
    };
    // The CE screen and the selector run before the rerank stage; `search` covers everything
    // through the shortlist build so `search + rerank <= total` holds (the CE-screen time used to
    // be in neither stage).
    let search = elapsed_ms(t_search);
    let t_rerank = Instant::now();
    let mut llm_chosen = false;
    // Listwise LLM selection first: when the chat model picks the answering documents from the
    // shortlist, only those documents' candidate chunks are cross-encoded. The full-budget
    // cross-encoder pass (and document refinement) runs only when LLM selection is off or fails,
    // which keeps the single-pass path unchanged and cuts the query's rerank cost from the whole
    // budget to at most `top_k` documents.
    let mut chosen_doc_ids: Vec<Uuid> = Vec::new();
    if llm_rerank && !llm_shortlist.is_empty() {
        let max_pick = top_k.max(1);
        let final_prompt = if screen.llm_final_inclusive {
            llm_rerank_inclusive_prompt(max_pick)
        } else {
            llm_rerank_prompt(max_pick)
        };
        let qvec = groups
            .iter()
            .find_map(|g| g.q_vecs.first())
            .map(|v| v.as_slice());
        let strict_prompt = llm_rerank_strict_prompt(max_pick);
        let grade_docs = grading_docs(&screen);
        let selection = llm_select_shortlist(
            inf,
            pool,
            owners,
            qvec,
            q_text,
            &llm_shortlist,
            // the grading stage needs the candidates ranked below top_k to promote from
            top_k.max(grade_docs),
            &final_prompt,
            &strict_prompt,
            screen,
            screen_direct_selection,
            rerank_concurrency,
            &screened_reuse,
            &mut screen_failed_batches,
        )
        .await;
        match selection {
            Ok(selected) if !selected.is_empty() => {
                let selected = if grade_docs > 0 {
                    crate::grade::regrade(
                        inf,
                        pool,
                        owners,
                        q_text,
                        &selected,
                        grade_docs,
                        screen.grade_concurrency,
                    )
                    .await
                } else {
                    selected
                };
                // Diagnostic (RUST_LOG=strata::selector=debug): the shortlist handed to the
                // selector and the documents it chose, so a missed document can be traced to the
                // shortlist or to the selector's pick.
                tracing::debug!(
                    target: "strata::selector",
                    question = %q_text,
                    shortlist = ?llm_shortlist.iter().map(|d| d.doc_id).collect::<Vec<_>>(),
                    chosen = ?selected,
                    "llm selector shortlist"
                );
                // With `llm_skip_final` the "selected" list is the screening picks themselves
                // (capped by `llm_final_docs`), all of which are reranked and the top_k kept by
                // rerank score; the pre-existing path keeps the selector's top_k picks only.
                let chosen_cap = if screen.llm_skip_final {
                    usize::MAX
                } else {
                    top_k
                };
                for doc_id in selected {
                    let present = candidates.iter().any(|c| c.chunk.document_id == doc_id);
                    if present && !chosen_doc_ids.contains(&doc_id) {
                        chosen_doc_ids.push(doc_id);
                    }
                    if chosen_doc_ids.len() >= chosen_cap {
                        break;
                    }
                }
            }
            Ok(_) => tracing::warn!(
                "llm selector returned an empty selection; using the cross-encoder screen order"
            ),
            Err(err) => tracing::warn!(
                error = %err,
                "llm rerank failed; using the cross-encoder screen order"
            ),
        }
    }
    // Screen fallback: when the selector failed and the screen ranked the documents, take the
    // screen's top documents instead of cross-encoding the whole candidate pool.
    if chosen_doc_ids.is_empty() && !screened_order.is_empty() {
        for doc_id in &screened_order {
            if chosen_doc_ids.len() >= top_k {
                break;
            }
            if candidates.iter().any(|c| c.chunk.document_id == *doc_id)
                && !chosen_doc_ids.contains(doc_id)
            {
                chosen_doc_ids.push(*doc_id);
            }
        }
    }
    if !chosen_doc_ids.is_empty() {
        // The selector may return fewer documents than top_k (it used to return one document on a
        // quarter of the ERB rows). Backfill from the screen ranking first (when the screen ran),
        // then the deep dense heads (the original question's dense list, then the HyDE variant's),
        // then the rest of the shortlist order, then the retrieval order, so top_k is a ceiling,
        // not an underfill; the relevance cutoff below can still drop low-scoring backfilled
        // documents.
        if chosen_doc_ids.len() < top_k {
            let dense_head = dense_head_docs_with(
                &candidates,
                &selector_lists,
                selector_dense_list_count,
                LLM_RERANK_DENSE_HEAD_DOCS,
                &HashSet::new(),
                &chunk_doc,
            );
            backfill_chosen_docs(
                &mut chosen_doc_ids,
                &candidates,
                &screened_order,
                &dense_head,
                &shortlist_doc_order,
                top_k,
            );
        }
        let chosen_docs: Vec<Vec<usize>> = chosen_doc_ids
            .iter()
            .map(|doc_id| {
                candidates
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.chunk.document_id == *doc_id)
                    .map(|(i, _)| i)
                    .collect::<Vec<_>>()
            })
            .filter(|idxs| !idxs.is_empty())
            .collect();
        let flat: Vec<usize> = chosen_docs.iter().flatten().copied().collect();
        let passages: Vec<String> = flat
            .iter()
            .map(|&i| {
                let c = &candidates[i].chunk;
                rerank_passage_doc(
                    &c.source,
                    c.title.as_deref(),
                    &c.metadata,
                    &c.text,
                    screen.doc_prefix,
                )
            })
            .collect();
        match rerank_batched(inf, q_text, &passages, rerank_concurrency).await {
            Ok(scores) if scores.len() == flat.len() => {
                for (k, &i) in flat.iter().enumerate() {
                    candidates[i].scores.rerank = rerank_score(scores[k]);
                }
            }
            Ok(_) => tracing::warn!(
                "reranker returned a mismatched score count for the selected documents; keeping dense order"
            ),
            Err(err) => tracing::warn!(
                error = %err,
                "rerank of the selected documents failed; keeping dense order"
            ),
        }
        // Order the selected documents by their best cross-encoder score; the selector's order
        // breaks ties. Without rerank scores the selector order is kept (dense order breaks ties).
        // With the cross-encoder final selection (`llm_final_ce`) the selector order IS a
        // cross-encoder ranking of the documents' two nearest chunks, which sees the answering
        // chunk the single candidate chunk can miss: measured on qst_0091 (v13 pilot), the CE
        // ranked the gold document first of the 540-document shortlist and the candidate-chunk
        // rerank then demoted it to rank 12 of the 50 returned documents. Keep the CE order.
        let mut doc_best: Vec<(Uuid, f32, f32)> = chosen_docs
            .iter()
            .filter_map(|idxs| {
                let doc_id = candidates[*idxs.first()?].chunk.document_id;
                let best_rerank = idxs
                    .iter()
                    .filter_map(|&i| candidates[i].scores.rerank)
                    .fold(f32::MIN, f32::max);
                let best_dense = idxs
                    .iter()
                    .filter_map(|&i| candidates[i].scores.dense)
                    .fold(f32::MIN, f32::max);
                Some((doc_id, best_rerank, best_dense))
            })
            .collect();
        if !screen.llm_final_ce {
            doc_best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));
        }
        let mut ordered: Vec<ScoredChunk> = Vec::with_capacity(doc_best.len());
        for (doc_id, _, _) in doc_best {
            if let Some(idxs) = chosen_docs.iter().find(|idxs| {
                idxs.first()
                    .is_some_and(|&i| candidates[i].chunk.document_id == doc_id)
            }) {
                let best = idxs.iter().copied().max_by(|&a, &b| {
                    let ra = candidates[a].scores.rerank.unwrap_or(f32::MIN);
                    let rb = candidates[b].scores.rerank.unwrap_or(f32::MIN);
                    ra.total_cmp(&rb).then_with(|| {
                        candidates[a]
                            .scores
                            .dense
                            .unwrap_or(f32::MIN)
                            .total_cmp(&candidates[b].scores.dense.unwrap_or(f32::MIN))
                    })
                });
                if let Some(i) = best {
                    ordered.push(candidates[i].clone());
                }
            }
        }
        if !ordered.is_empty() {
            candidates = ordered;
            llm_chosen = true;
        }
    }
    if !llm_chosen {
        // Prefix a passage with its document title (when it has one): the cross-encoder then sees
        // the document's name as well as its text, and title matches lift the right document.
        // When the LLM selector failed with the CE screen off (`screened_order` empty), the
        // fallback rerank is capped (`selector_failure_rerank_budget`) instead of cross-encoding
        // the whole candidate pool.
        let rerank_n =
            selector_failure_rerank_budget(n_rerank, llm_rerank, !screened_order.is_empty());
        let passages: Vec<String> = candidates[..rerank_n]
            .iter()
            .map(|c| {
                rerank_passage_doc(
                    &c.chunk.source,
                    c.chunk.title.as_deref(),
                    &c.chunk.metadata,
                    &c.chunk.text,
                    screen.doc_prefix,
                )
            })
            .collect();
        let scores = rerank_batched(inf, q_text, &passages, rerank_concurrency).await?;
        if scores.len() != rerank_n {
            return Err(StrataError::Model(format!(
                "reranker returned {} scores for {} passages",
                scores.len(),
                rerank_n
            )));
        }
        for (c, s) in candidates.iter_mut().take(rerank_n).zip(scores) {
            c.scores.rerank = rerank_score(s);
        }
        // The candidate order before the rerank sort is the retrieval order: per-list quota heads
        // round-robin (every dense rewrite, lexical, title, title-dense, pair and phrase list's best
        // rows) followed by the fused tail. Keep it for document-level refinement: a document found
        // through a summary/header chunk can rank poorly on that one chunk while another chunk of
        // the same document answers the question, and the retrieval position is what places it in
        // the refinement window.
        let retrieval_doc_order: Vec<Uuid> = {
            let mut seen: HashSet<Uuid> = HashSet::new();
            candidates
                .iter()
                .filter_map(|c| {
                    seen.insert(c.chunk.document_id)
                        .then_some(c.chunk.document_id)
                })
                .collect()
        };
        // stable: rerank ties keep RRF order; the un-reranked tail is untouched
        candidates[..rerank_n].sort_by(|a, b| {
            let (a, b) = (
                a.scores.rerank.unwrap_or(f32::MIN),
                b.scores.rerank.unwrap_or(f32::MIN),
            );
            b.total_cmp(&a)
        });
        if doc_rerank.enabled && doc_rerank.docs > 0 && doc_rerank.chunks_per_doc > 1 {
            candidates = doc_rerank_refine(
                pool,
                owners,
                inf,
                q_text,
                candidates,
                prec,
                doc_rerank,
                &retrieval_doc_order,
                rerank_concurrency,
                screen.doc_prefix,
            )
            .await;
        }
        // Relevance cutoff (`min_rerank_score`): drop candidates below the threshold (and the
        // un-reranked tail) after the document refinement, before the top_k cut, so `top_k` is a
        // ceiling rather than a quota.
        candidates = retain_min_rerank(candidates, min_rerank_score);
    }
    if llm_chosen {
        // The LLM-selected path must honour the same quality controls as the cross-encoder path:
        // document-level refinement, the relevance cutoff and the per-document cap. The selected
        // documents are the refinement window in selector/rerank order.
        let retrieval_doc_order: Vec<Uuid> = {
            let mut seen: HashSet<Uuid> = HashSet::new();
            candidates
                .iter()
                .filter_map(|c| {
                    seen.insert(c.chunk.document_id)
                        .then_some(c.chunk.document_id)
                })
                .collect()
        };
        if doc_rerank.enabled && doc_rerank.docs > 0 && doc_rerank.chunks_per_doc > 1 {
            candidates = doc_rerank_refine(
                pool,
                owners,
                inf,
                q_text,
                candidates,
                prec,
                doc_rerank,
                &retrieval_doc_order,
                rerank_concurrency,
                screen.doc_prefix,
            )
            .await;
        }
        if candidates.iter().any(|c| c.scores.rerank.is_some()) {
            candidates = retain_min_rerank(candidates, min_rerank_score);
        }
        // F5: keep the final-CE document order instead of re-sorting it by the chunk rerank.
        // `doc_rerank_refine` ends with a chunk-rerank sort; when preserve_order applies,
        // restore the selector/CE document order (`chosen_doc_ids`) before the final selection
        // so the refinement's rerank scores cannot override it. The per-document cap still
        // applies inside `select_document_ranked`.
        let preserve_order = screen.llm_final_ce && !screen.llm_skip_final;
        if preserve_order {
            candidates = order_candidates_by_docs(candidates, &chosen_doc_ids);
        }
        candidates = select_document_ranked(candidates, top_k, max_per_document, preserve_order);
    }
    if doc_rerank.enabled && !llm_chosen {
        candidates = select_document_ranked(candidates, top_k, max_per_document, false);
    }
    // F3: return each chosen document's full-document representative chunk when one was selected
    // over all of the document's chunks (the answering chunk can be chunk 5 of 8, outside the
    // <=3 fetched candidate chunks).
    let candidates = apply_rep_chunks(candidates, &rep_chunks);
    let candidates = apply_precedence(candidates, prec, top_k);
    Ok((
        candidates,
        SearchTimings {
            search,
            rerank: elapsed_ms(t_rerank),
            passes,
            screen_failed_batches,
        },
        group_searches,
    ))
}

/// Collapse a title's whitespace to one line and cap it at `max_chars` characters with an
/// ellipsis, so one anomalous long title cannot dominate a selector prompt.
fn selector_title(title: Option<&str>, max_chars: usize) -> String {
    let flat = title
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if flat.chars().count() <= max_chars {
        return flat;
    }
    let mut cut: String = flat.chars().take(max_chars).collect();
    cut.push('…');
    cut
}

/// One candidate document for the listwise LLM selector: its id plus the short screening excerpt
/// and the longer excerpt used to order the shortlisted documents.
struct LlmCandidate {
    doc_id: Uuid,
    /// The document's capped selector title (empty when it has none).
    title: String,
    /// The document's `source` label (for the optional doc-prefix passage header).
    source: String,
    /// The document's metadata (for the optional compact date in the passage header).
    metadata: serde_json::Map<String, serde_json::Value>,
    screen: String,
    full: String,
    /// Cross-encoder passage of the document for the final selection
    /// (`STRATA_LLM_RERANK_FINAL_CE`): the same question-nearest chunk body the CE screen scored
    /// when `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK` is on, else the representative chunk.
    ce: String,
    /// Cross-encoder passage of the document's representative chunk alone (title + full chunk
    /// text), the floor passage `STRATA_LLM_RERANK_CE_RICH_FLOOR` re-scores.
    rep_ce: String,
}

/// True for question words that must not anchor an evidence window (the phrase stopword list).
pub(crate) fn is_question_stopword(word: &str) -> bool {
    PHRASE_STOPWORDS.contains(&word)
}

/// True for a short token (fewer than 3 chars) that is numeric and worth keeping as a question
/// term: all-digit tokens of any length (`48`, `5`, `20`) and short alphanumeric tokens carrying a
/// digit (`v4`). Short words (`is`, `an`, `to`) are not kept.
fn is_short_numeric_term(w: &str) -> bool {
    let n = w.chars().count();
    (1..3).contains(&n)
        && w.chars().all(|c| c.is_alphanumeric())
        && w.chars().any(|c| c.is_ascii_digit())
}

/// The content words of `question`: lowercased alphanumeric/underscore tokens of at least three
/// characters or short numeric tokens (`48`, `5`, `v4`) that are not question stopwords.
pub(crate) fn question_terms(question: &str) -> HashSet<String> {
    question
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .filter(|w| {
            (w.chars().count() >= 3 || is_short_numeric_term(w)) && !is_question_stopword(w)
        })
        .collect()
}

/// Number of distinct terms of `terms` that occur as words in `text` (the same word
/// normalisation as `evidence_snippet`). Used to pick a document's representative chunk for the
/// LLM selector: the section that carries the question's vocabulary is the one to show.
pub(crate) fn question_term_overlap(text: &str, terms: &HashSet<String>) -> usize {
    if terms.is_empty() {
        return 0;
    }
    let mut seen: HashSet<String> = HashSet::new();
    for word in text.split_whitespace() {
        let norm: String = word
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_')
            .collect::<String>()
            .to_lowercase();
        if !norm.is_empty() && terms.contains(&norm) {
            seen.insert(norm);
        }
    }
    seen.len()
}

/// Content terms of `question` in question order, deduplicated: the same tokenizer, stopwords
/// and length rules as [`question_terms`], used to build the specificity bigrams deterministically.
fn question_terms_ordered(question: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for word in question.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if word.is_empty() {
            continue;
        }
        let w = word.to_lowercase();
        if (w.chars().count() >= 3 || is_short_numeric_term(&w))
            && !is_question_stopword(&w)
            && seen.insert(w.clone())
        {
            out.push(w);
        }
    }
    out
}

/// Question tokens matching `[A-Za-z0-9_][A-Za-z0-9_\-.]*`: the tokenizer the rare-term
/// classifier reads (keeps hyphenated and dotted identifiers whole).
fn question_words(question: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in question.char_indices() {
        let starts = ch.is_ascii_alphanumeric() || ch == '_';
        let continues = starts || ch == '-' || ch == '.';
        if let Some(s) = start {
            if !continues {
                out.push(&question[s..idx]);
                start = None;
            }
        } else if starts {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        out.push(&question[s..]);
    }
    out
}

/// Question terms likely to be entities, numbers, dates or identifiers (the measured ERB
/// specificity signal): quoted spans, tokens with digits, underscore/hyphen identifiers,
/// capitalised mid-sentence words and all-caps words, lowercased.
fn question_rare_terms(question: &str) -> HashSet<String> {
    let mut rares: HashSet<String> = HashSet::new();
    let mut open: Option<char> = None;
    let mut span = String::new();
    for ch in question.chars() {
        match open {
            Some(_) => {
                if ch == '"' || ch == '”' {
                    if (2..=60).contains(&span.chars().count()) {
                        let t = span.trim().to_lowercase();
                        if !t.is_empty() {
                            rares.insert(t);
                        }
                    }
                    open = None;
                    span.clear();
                } else {
                    span.push(ch);
                }
            }
            None => {
                if ch == '"' || ch == '“' {
                    open = Some(ch);
                    span.clear();
                }
            }
        }
    }
    for (i, w) in question_words(question).into_iter().enumerate() {
        let wl = w.trim_matches(|c| c == '.' || c == '\'').to_lowercase();
        if wl.chars().count() < 2 {
            continue;
        }
        let has_digit = w.chars().any(|c| c.is_ascii_digit());
        let has_ident = w.contains('_') || w.contains('-');
        let first_upper = w.chars().next().is_some_and(|c| c.is_uppercase());
        let all_upper = w.chars().any(|c| c.is_alphabetic())
            && w.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
        if has_digit
            || has_ident
            || (i > 0 && first_upper && !is_question_stopword(&wl))
            || (all_upper && wl.chars().count() >= 2)
        {
            rares.insert(wl);
        }
    }
    rares
}

/// Number of distinct rare question terms that match `text`: multi-word quoted spans by
/// substring, single tokens as normalised words (alphanumeric/underscore, lowercased).
fn rare_term_overlap(text: &str, rare: &HashSet<String>) -> usize {
    if rare.is_empty() {
        return 0;
    }
    let lower = text.to_lowercase();
    let tokens: HashSet<String> = text
        .split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric() || *c == '_')
                .collect::<String>()
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    rare.iter()
        .filter(|term| {
            if term.contains(char::is_whitespace) {
                lower.contains(term.as_str())
            } else {
                let norm: String = term
                    .chars()
                    .filter(|c| c.is_alphanumeric() || *c == '_')
                    .collect::<String>()
                    .to_lowercase();
                !norm.is_empty() && tokens.contains(&norm)
            }
        })
        .count()
}

/// The representative chunk of one document from its full chunk list (F3): the chunk whose text
/// has the most distinct question terms, ties by the best dense similarity when the chunk's
/// similarity is known (`dense`, keyed by chunk id), then by chunk order (`ord`, then chunk id).
/// Choosing from the <=3 fetched candidate chunks missed a document's answering chunk when it sat
/// deeper in the document (chunk 5 of 8 in the retrieval audit), so screen-window documents are
/// fetched in full (bounded at [`DOC_RERANK_MAX_CHUNKS`]) and picked with this. With
/// `rare_chunk` (`STRATA_LLM_RERANK_RARE_CHUNK`) the question's rare-term overlap ranks first
/// (lexicographically ahead of question-term overlap), so a chunk carrying the question's
/// distinctive entity/number/identifier wins over a generic-vocabulary chunk.
fn pick_representative_chunk<'a>(
    chunks: &'a [ChunkText],
    terms: &HashSet<String>,
    rare: &HashSet<String>,
    rare_chunk: bool,
    dense: &HashMap<Uuid, f32>,
) -> Option<&'a ChunkText> {
    chunks.iter().min_by(|a, b| {
        let ra = if rare_chunk {
            rare_term_overlap(&a.text, rare)
        } else {
            0
        };
        let rb = if rare_chunk {
            rare_term_overlap(&b.text, rare)
        } else {
            0
        };
        let oa = question_term_overlap(&a.text, terms);
        let ob = question_term_overlap(&b.text, terms);
        let da = dense.get(&a.chunk_id).copied().unwrap_or(f32::MIN);
        let db = dense.get(&b.chunk_id).copied().unwrap_or(f32::MIN);
        rb.cmp(&ra)
            .then_with(|| ob.cmp(&oa))
            .then_with(|| db.total_cmp(&da))
            .then_with(|| a.ord.cmp(&b.ord))
            .then_with(|| a.chunk_id.cmp(&b.chunk_id))
    })
}

/// One shortlist document's text for the IDF specificity blend: lowercased title, combined text
/// (title + source + every available passage excerpt) and the available chunk texts
/// (representative and final-CE passages).
#[derive(Debug, Clone)]
struct SpecificityDoc {
    title: String,
    text: String,
    chunks: Vec<String>,
}

fn specificity_doc(doc: &LlmCandidate) -> SpecificityDoc {
    let title = doc.title.to_lowercase();
    let source = doc.source.to_lowercase();
    let rep = doc.rep_ce.to_lowercase();
    let ce = doc.ce.to_lowercase();
    let screen = doc.screen.to_lowercase();
    let full = doc.full.to_lowercase();
    let mut chunks = vec![rep.clone()];
    if ce != rep {
        chunks.push(ce.clone());
    }
    let text = format!("{title}\n{source}\n{rep}\n{ce}\n{screen}\n{full}");
    SpecificityDoc {
        title,
        text,
        chunks,
    }
}

fn specificity_idf(n: usize, df: usize) -> f32 {
    let n = n as f32;
    let df = df as f32;
    ((n + 1.0) / (df + 1.0)).ln() + 1.0
}

/// IDF-weighted content-specificity score of each document in `docs` (the measured ERB signal):
/// question-term IDF coverage over the document text, the best chunk's IDF coverage, bigram IDF,
/// 2.0x distinctive terms present in at most `max(5, 0.12 * n)` documents and 1.5x rare question
/// terms in the title. Deterministic; document frequency is counted over `docs` by substring.
fn specificity_scores(question: &str, docs: &[SpecificityDoc]) -> Vec<f32> {
    let n = docs.len();
    if n == 0 {
        return Vec::new();
    }
    let content = question_terms_ordered(question);
    let rare = question_rare_terms(question);
    let df = |term: &str| docs.iter().filter(|d| d.text.contains(term)).count();
    let term_df: Vec<usize> = content.iter().map(|t| df(t)).collect();
    let bigrams: Vec<String> = content
        .windows(2)
        .map(|pair| format!("{} {}", pair[0], pair[1]))
        .collect();
    let bigram_df: Vec<usize> = bigrams.iter().map(|b| df(b)).collect();
    let threshold = 5.0_f32.max(0.12 * n as f32);
    let distinctive: Vec<usize> = term_df
        .iter()
        .enumerate()
        .filter(|(_, count)| **count as f32 <= threshold)
        .map(|(i, _)| i)
        .collect();
    docs.iter()
        .map(|doc| {
            let mut score = 0.0_f32;
            for (i, term) in content.iter().enumerate() {
                if doc.text.contains(term.as_str()) {
                    score += specificity_idf(n, term_df[i]);
                }
            }
            let best_chunk = doc
                .chunks
                .iter()
                .map(|chunk| {
                    content
                        .iter()
                        .enumerate()
                        .filter(|(i, term)| term_df[*i] > 0 && chunk.contains(term.as_str()))
                        .map(|(i, _)| specificity_idf(n, term_df[i]))
                        .sum::<f32>()
                })
                .fold(0.0_f32, f32::max);
            score += best_chunk;
            for (j, bigram) in bigrams.iter().enumerate() {
                if doc.text.contains(bigram.as_str()) {
                    score += specificity_idf(n, bigram_df[j]);
                }
            }
            for &i in &distinctive {
                if doc.text.contains(content[i].as_str()) {
                    score += 2.0;
                }
            }
            for term in &rare {
                if doc.title.contains(term.as_str()) {
                    score += 1.5;
                }
            }
            score
        })
        .collect()
}

/// Normalise specificity scores across a shortlist by the maximum, clamped to 0..=1; an all-zero
/// (or non-positive/non-finite) maximum yields all zeros (no division by zero).
fn normalise_specificity(scores: &[f32]) -> Vec<f32> {
    let max = scores
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .fold(0.0_f32, f32::max);
    if max <= 0.0 {
        return vec![0.0; scores.len()];
    }
    scores
        .iter()
        .map(|s| {
            let value = *s;
            if value.is_finite() {
                (value / max).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

/// Applies the specificity blend to per-document CE scores (`blended = ce + weight *
/// normalised_specificity`, weight clamped to 0..=1) and returns `(index, blended score)` best
/// first, ties stable by input index. With `specificity_weight <= 0.0` the specificity score is
/// not computed and the CE ranking is exactly the pre-existing one.
fn rank_ce_documents(
    ce_scores: &[f32],
    question: &str,
    docs: &[SpecificityDoc],
    specificity_weight: f32,
) -> Vec<(usize, f32)> {
    let mut scores = ce_scores.to_vec();
    if specificity_weight > 0.0 && docs.len() == scores.len() && !scores.is_empty() {
        let weight = specificity_weight.clamp(0.0, 1.0);
        let raw = specificity_scores(question, docs);
        let normalised = normalise_specificity(&raw);
        for (score, norm) in scores.iter_mut().zip(normalised) {
            *score += weight * norm;
        }
    }
    let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
}

/// The document order for the listwise LLM selector, deduplicated and capped at `limit`:
/// 1. the head of every retrieval list, rank-major (rank 0 of each list, then rank 1, ...), up to
///    `head_slots` documents;
/// 2. the deep head of the original dense list, then of the first dense variant (the HyDE passage
///    when expansion ran), each in its own rank order for up to `dense_head_slots` documents;
/// 3. the remaining candidate documents in retrieval order.
///
/// Only documents with a fetched candidate chunk (in `candidates`) are placed; a list's chunk id
/// that was not fetched is skipped. `lists` are the retrieval lists in their own rank order and
/// `dense_list_count` is how many of the leading lists are dense (original question vector first,
/// then its variants).
///
/// [`rank_major_head_docs`] is the rank-major head alone (step 1), used to keep list-head
/// documents in the shortlist alongside the cross-encoder screen's top documents.
///
/// [`screened_shortlist`] builds that shortlist: the screen's top `shortlist_docs` documents, then
/// the rank-major head, deduplicated and capped at `shortlist_docs + head_docs` (never more than
/// `limit`).
fn screened_shortlist(
    screened: &[Uuid],
    head: &[Uuid],
    shortlist_docs: usize,
    head_docs: usize,
    limit: usize,
) -> Vec<Uuid> {
    let cap = shortlist_docs
        .saturating_add(head_docs)
        .clamp(shortlist_docs, limit);
    let mut order: Vec<Uuid> = Vec::with_capacity(cap.min(screened.len() + head.len()));
    let mut seen: HashSet<Uuid> = HashSet::new();
    for doc_id in screened.iter().take(shortlist_docs) {
        if seen.insert(*doc_id) {
            order.push(*doc_id);
        }
    }
    for doc_id in head {
        if order.len() >= cap {
            break;
        }
        if seen.insert(*doc_id) {
            order.push(*doc_id);
        }
    }
    order.truncate(cap);
    order
}

/// The shortlist when the deep-band picks or the LLM screen picks join the CE screen's top
/// documents: the screen's top `shortlist_docs`, then the deep-band picks, the LLM screen picks
/// and the rank-major head, deduplicated in that order and capped at `cap`
/// ([`union_shortlist_cap`]).
fn union_shortlist(
    screened: &[Uuid],
    llm_picks: &[Uuid],
    deep_picks: &[Uuid],
    head: &[Uuid],
    shortlist_docs: usize,
    cap: usize,
) -> Vec<Uuid> {
    let mut order: Vec<Uuid> = Vec::with_capacity(cap);
    let mut seen: HashSet<Uuid> = HashSet::new();
    for doc_id in screened.iter().take(shortlist_docs) {
        if seen.insert(*doc_id) {
            order.push(*doc_id);
        }
    }
    for doc_id in deep_picks.iter().chain(llm_picks.iter()).chain(head.iter()) {
        if order.len() >= cap {
            break;
        }
        if seen.insert(*doc_id) {
            order.push(*doc_id);
        }
    }
    order.truncate(cap);
    order
}

/// The cap on the shortlist union (the CE screen's top documents, the deep-band picks, the LLM
/// screen picks and the rank-major head): the slots each contributor can fill (`shortlist_docs`,
/// `deep_keep`, `ceil(llm_docs / batch_docs) * screen_pick` picks and `head_docs`), never above
/// `batch_docs`, the LLM screen's batch size: `llm_select_shortlist` runs its single-call branch
/// when the shortlist is at most `batch_docs` long, so a longer union would be screened again in
/// batches. With the EnterpriseRAG-Bench bench values (shortlist 50, LLM screen 3000 in 6
/// batches of 500 x 40 picks = 240, head 200, deep band off) the cap is 490 and the measured
/// union (427-461 documents, `retr_union_v17/results.jsonl`) is preserved with the rank-major
/// head intact; dropping the head is a known loss (v6: 34 rows).
///
/// F4: with the final cross-encoder selection (`ce_final`, `llm_final_ce && !llm_skip_final`)
/// `llm_select_shortlist` runs `ce_rank_shortlist` over the WHOLE union before its `batch_docs`
/// branch, so the batch-size clamp is wrong there (with `LLM_SCREEN_DOCS=0` and the deep band on,
/// a 3,200-document union was cut to 500); the union is then capped only at `SCREEN_MAX_DOCS`.
fn union_shortlist_cap(
    shortlist_docs: usize,
    deep_keep: usize,
    llm_docs: usize,
    batch_docs: usize,
    screen_pick: usize,
    head_docs: usize,
    ce_final: bool,
) -> usize {
    let batches = if batch_docs == 0 {
        0
    } else {
        llm_docs.div_ceil(batch_docs)
    };
    let total = shortlist_docs
        .saturating_add(deep_keep)
        .saturating_add(batches.saturating_mul(screen_pick))
        .saturating_add(head_docs);
    if ce_final {
        total.min(SCREEN_MAX_DOCS)
    } else if batch_docs == 0 {
        total
    } else {
        total.min(batch_docs)
    }
}

/// The shortlist after the CE screen: the screened shortlist (the screen's top documents plus
/// the rank-major head) when neither the LLM screen picks nor the deep-band picks exist, else
/// the capped union (the screen's top documents, the deep-band picks, the LLM screen picks and
/// the rank-major head).
#[allow(clippy::too_many_arguments)]
fn screened_shortlist_or_union(
    screened: &[Uuid],
    llm_picks: &[Uuid],
    deep_picks: &[Uuid],
    head: &[Uuid],
    shortlist_docs: usize,
    head_docs: usize,
    union_cap: usize,
    limit: usize,
) -> Vec<Uuid> {
    if llm_picks.is_empty() && deep_picks.is_empty() {
        screened_shortlist(screened, head, shortlist_docs, head_docs, limit)
    } else {
        union_shortlist(
            screened,
            llm_picks,
            deep_picks,
            head,
            shortlist_docs,
            union_cap,
        )
    }
}

/// The shortlist when the CE screen failed or returned nothing: the retrieval-order fallback
/// list, with the LLM screen picks (when the LLM screen is enabled) merged in front of it and
/// deduplicated, capped at `limit`.
fn llm_fallback_shortlist(picks: &[Uuid], fallback: &[Uuid], limit: usize) -> Vec<Uuid> {
    let mut order: Vec<Uuid> = Vec::with_capacity(limit.min(picks.len() + fallback.len()));
    let mut seen: HashSet<Uuid> = HashSet::new();
    for doc_id in picks.iter().chain(fallback.iter()) {
        if order.len() >= limit {
            break;
        }
        if seen.insert(*doc_id) {
            order.push(*doc_id);
        }
    }
    order
}

/// Chunk→document lookup for the list-head helpers: the candidate chunks plus the full
/// retrieval-list map (`chunk_doc`), with the full map filling in chunks that were not fetched
/// into `candidates` (F3: a document's dense-best chunk can lose the per-document fetch cap).
fn doc_map_with(candidates: &[ScoredChunk], chunk_doc: &ChunkDocMap) -> ChunkDocMap {
    let mut doc_of: ChunkDocMap = candidates
        .iter()
        .map(|c| (c.chunk.chunk_id, c.chunk.document_id))
        .collect();
    for (chunk, doc) in chunk_doc {
        doc_of.entry(*chunk).or_insert(*doc);
    }
    doc_of
}

#[cfg(test)]
fn rank_major_head_docs(
    candidates: &[ScoredChunk],
    lists: &[Vec<Uuid>],
    slots: usize,
) -> Vec<Uuid> {
    rank_major_head_docs_with(candidates, lists, slots, &ChunkDocMap::new())
}

fn rank_major_head_docs_with(
    candidates: &[ScoredChunk],
    lists: &[Vec<Uuid>],
    slots: usize,
    chunk_doc: &ChunkDocMap,
) -> Vec<Uuid> {
    if slots == 0 || (candidates.is_empty() && chunk_doc.is_empty()) {
        return Vec::new();
    }
    let doc_of = doc_map_with(candidates, chunk_doc);
    let mut seen: HashSet<Uuid> = HashSet::new();
    let mut out: Vec<Uuid> = Vec::with_capacity(slots.min(doc_of.len()));
    let longest = lists.iter().map(Vec::len).max().unwrap_or(0);
    'head: for rank in 0..longest {
        for list in lists {
            if let Some(chunk) = list.get(rank)
                && let Some(doc) = doc_of.get(chunk)
                && seen.insert(*doc)
            {
                out.push(*doc);
                if out.len() >= slots {
                    break 'head;
                }
            }
        }
    }
    out
}

#[cfg(test)]
fn selector_doc_order(
    candidates: &[ScoredChunk],
    limit: usize,
    head_slots: usize,
    lists: &[Vec<Uuid>],
    dense_list_count: usize,
    dense_head_slots: usize,
) -> Vec<Uuid> {
    selector_doc_order_with_map(
        candidates,
        limit,
        head_slots,
        lists,
        dense_list_count,
        dense_head_slots,
        &ChunkDocMap::new(),
    )
}

fn selector_doc_order_with_map(
    candidates: &[ScoredChunk],
    limit: usize,
    head_slots: usize,
    lists: &[Vec<Uuid>],
    dense_list_count: usize,
    dense_head_slots: usize,
    chunk_doc: &ChunkDocMap,
) -> Vec<Uuid> {
    if limit == 0 || (candidates.is_empty() && chunk_doc.is_empty()) {
        return Vec::new();
    }
    let doc_of = doc_map_with(candidates, chunk_doc);
    let mut seen: HashSet<Uuid> = HashSet::new();
    let mut order: Vec<Uuid> = Vec::with_capacity(limit.min(doc_of.len()));
    // 1. Rank-major head of every list.
    let head_limit = head_slots.min(limit);
    let longest = lists.iter().map(Vec::len).max().unwrap_or(0);
    'head: for rank in 0..longest {
        for list in lists {
            if let Some(chunk) = list.get(rank)
                && let Some(doc) = doc_of.get(chunk)
                && seen.insert(*doc)
            {
                order.push(*doc);
                if order.len() >= head_limit {
                    break 'head;
                }
            }
        }
    }
    // 2. Deep head of the original dense list, then of the first dense variant.
    for doc in dense_head_docs_with(
        candidates,
        lists,
        dense_list_count,
        dense_head_slots,
        &seen,
        chunk_doc,
    ) {
        if order.len() >= limit {
            break;
        }
        if seen.insert(doc) {
            order.push(doc);
        }
    }
    // 3. Fill the rest in retrieval order.
    for c in candidates {
        if order.len() >= limit {
            break;
        }
        if seen.insert(c.chunk.document_id) {
            order.push(c.chunk.document_id);
        }
    }
    order
}

/// The deep head of the original dense list and then of the first dense variant (the HyDE
/// passage), each in its own rank order, up to `per_list` distinct candidate documents per list
/// that are not already in `exclude`. This is the backfill priority when the selector returns
/// fewer documents than `top_k`: the selector sometimes answers with a handful of picks from a
/// large shortlist, and the retrieval order alone reaches only the first ranks of each list (gold
/// documents at original dense rank 14 and 45 were in the 400-document shortlist yet never
/// backfilled).
#[cfg(test)]
fn dense_head_docs(
    candidates: &[ScoredChunk],
    lists: &[Vec<Uuid>],
    dense_list_count: usize,
    per_list: usize,
    exclude: &HashSet<Uuid>,
) -> Vec<Uuid> {
    dense_head_docs_with(
        candidates,
        lists,
        dense_list_count,
        per_list,
        exclude,
        &ChunkDocMap::new(),
    )
}

fn dense_head_docs_with(
    candidates: &[ScoredChunk],
    lists: &[Vec<Uuid>],
    dense_list_count: usize,
    per_list: usize,
    exclude: &HashSet<Uuid>,
    chunk_doc: &ChunkDocMap,
) -> Vec<Uuid> {
    dense_head_docs_split(
        candidates,
        lists,
        dense_list_count,
        per_list,
        per_list,
        exclude,
        chunk_doc,
    )
}

/// [`dense_head_docs`] with independent depths for the original-question list (`orig_slots`) and
/// the first variant list (`variant_slots`): `STRATA_LLM_RERANK_ORIG_DENSE_DOCS` widens only the
/// original list's head, because its deep ranks are the strongest single signal (the gold
/// document is within its top 400 documents for 17 of the 54 v11 zero-recall rows).
fn dense_head_docs_split(
    candidates: &[ScoredChunk],
    lists: &[Vec<Uuid>],
    dense_list_count: usize,
    orig_slots: usize,
    variant_slots: usize,
    exclude: &HashSet<Uuid>,
    chunk_doc: &ChunkDocMap,
) -> Vec<Uuid> {
    let doc_of = doc_map_with(candidates, chunk_doc);
    let mut seen: HashSet<Uuid> = exclude.clone();
    let mut out: Vec<Uuid> = Vec::new();
    for (i, list) in lists.iter().take(dense_list_count.min(2)).enumerate() {
        let slots = if i == 0 { orig_slots } else { variant_slots };
        if slots == 0 {
            continue;
        }
        let target = out.len().saturating_add(slots);
        for chunk in list {
            if let Some(doc) = doc_of.get(chunk)
                && seen.insert(*doc)
            {
                out.push(*doc);
                if out.len() >= target {
                    break;
                }
            }
        }
    }
    out
}

/// The excerpt of `text` most likely to hold the answer: the whitespace-collapsed words of the
/// longest window whose characters fit `max_chars` and which contains the most distinct content
/// words of `question`. With no question term in the text the first `max_chars` characters are
/// returned. Used to build the LLM selector's document excerpts from long chunks.
#[cfg(test)]
fn evidence_snippet(text: &str, question: &str, max_chars: usize) -> String {
    evidence_snippet_terms(text, &question_terms(question), max_chars)
}

/// [`evidence_snippet`] with the anchor terms given directly (the question's terms unioned with
/// the HyDE passage's terms when expansion ran: measured on the 94 zero-recall ERB rows, the
/// HyDE terms move the window onto the answering sentence for `qst_0054` and `qst_0033`, whose
/// answer sits outside the question-terms window).
fn evidence_snippet_terms(text: &str, terms: &HashSet<String>, max_chars: usize) -> String {
    let joined = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if joined.is_empty() || joined.chars().count() <= max_chars {
        return joined;
    }
    if terms.is_empty() {
        return joined.chars().take(max_chars).collect();
    }
    // Word byte spans and their normalised form (lowercase alphanumerics + underscore).
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    let mut offset = 0usize;
    for (i, word) in joined.split(' ').enumerate() {
        if i > 0 {
            offset += 1;
        }
        let start = offset;
        offset += word.len();
        let norm: String = word
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_')
            .collect::<String>()
            .to_lowercase();
        spans.push((start, offset, norm));
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut distinct = 0usize;
    let mut left = 0usize;
    let mut best: Option<(usize, usize, usize)> = None;
    for right in 0..spans.len() {
        let term = &spans[right].2;
        if terms.contains(term) {
            let entry = counts.entry(term.clone()).or_insert(0);
            if *entry == 0 {
                distinct += 1;
            }
            *entry += 1;
        }
        while left <= right && joined[spans[left].0..spans[right].1].chars().count() > max_chars {
            let term = &spans[left].2;
            if terms.contains(term)
                && let Some(entry) = counts.get_mut(term)
            {
                *entry = entry.saturating_sub(1);
                if *entry == 0 {
                    distinct = distinct.saturating_sub(1);
                }
            }
            left += 1;
        }
        if left <= right && best.is_none_or(|(most, _, _)| distinct > most) {
            // Track the word-index window; it is widened to the full excerpt budget below.
            best = Some((distinct, left, right));
        }
    }
    let (start, end) = match best {
        Some((most, best_left, best_right)) if most > 0 => {
            // Fill the rest of the excerpt budget with neighbouring context so an answer sentence
            // just after the matched terms is included too (expand right first, then left).
            let mut l = best_left;
            let mut r = best_right;
            while r + 1 < spans.len()
                && joined[spans[l].0..spans[r + 1].1].chars().count() <= max_chars
            {
                r += 1;
            }
            while l > 0 && joined[spans[l - 1].0..spans[r].1].chars().count() <= max_chars {
                l -= 1;
            }
            (spans[l].0, spans[r].1)
        }
        _ => {
            let end = joined
                .char_indices()
                .nth(max_chars)
                .map(|(i, _)| i)
                .unwrap_or(joined.len());
            (0, end)
        }
    };
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    out.push_str(joined[start..end].trim());
    if end < joined.len() {
        out.push('…');
    }
    out
}

/// True when the cross-encoder screen passage and the final-CE base passage are byte-identical
/// for every document: the screen scores one chunk per document (the representative chunk, or the
/// question-nearest chunk under `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK`, whose body
/// `final_ce_body` reuses verbatim from `screen_bodies` — F7), no nearest chunks are appended
/// (`ce_nearest_chunks == 0`), no rich floor re-ranks, no LLM screen picks are merged and no richer
/// representative chunk exists. Under this condition the screen's scores ARE the final CE scores
/// for the screened documents, and re-scoring them is a no-op.
fn screen_passage_matches_final_ce(screen: &ScreenOpts) -> bool {
    screen.ce_nearest_chunks == 0
        && screen.ce_max_chunks == 0
        && !screen.ce_rich_floor
        && screen.llm_docs == 0
        && !LLM_RERANK_CE_DENSE_CHUNK
}

/// True when the screen's order may be taken directly as the final CE selection
/// (`STRATA_LLM_RERANK_SCREEN_DIRECT`): the screen must actually have run (`screen.docs > 0` and
/// a non-empty screened shortlist), every screen batch must have succeeded (`failed_batches ==
/// 0`), the final selection must be the cross-encoder (`llm_final_ce`, not `llm_skip_final`,
/// which returns the shortlist ids for the caller's chunk rerank) and the screen and final CE
/// passages must be byte-identical (`screen_passage_matches_final_ce`). Without all of these the
/// direct path would return retrieval-order documents with no CE or LLM ordering at all.
fn screen_direct_eligible(
    screen: &ScreenOpts,
    failed_batches: u32,
    screened_non_empty: bool,
) -> bool {
    screen.screen_direct
        && screen.llm_final_ce
        && !screen.llm_skip_final
        && screen.docs > 0
        && screen.shortlist_docs > 0
        // F2: a deep band is a second short-passage screen whose picks join the union; the direct
        // path takes the single-passage screen ranking and would silently drop those picks.
        && screen.screen_deep_docs == 0
        && screened_non_empty
        && failed_batches == 0
        && screen_passage_matches_final_ce(screen)
}

/// The screen's ranked order from its scores: `(doc_id, score, input_index)` best first. `None`
/// when the screen is unusable — every batch failed after its retry (`total_batches > 0` and
/// `failed_batches >= total_batches`) or the score count does not match `ids` — so the caller
/// takes the retrieval-order shortlist fallback instead of ranking `f32::MIN` placeholders by
/// UUID. The sort is stable on the score alone: equal scores (including failed-batch documents at
/// `f32::MIN`) keep their input (retrieval) order.
fn screen_ranked_order(
    ids: &[Uuid],
    scores: &[f32],
    failed_batches: u32,
    total_batches: u32,
) -> Option<Vec<(Uuid, f32, usize)>> {
    if total_batches > 0 && failed_batches >= total_batches {
        return None;
    }
    if scores.len() != ids.len() {
        return None;
    }
    let mut ranked: Vec<(Uuid, f32, usize)> = ids
        .iter()
        .copied()
        .zip(scores.iter().copied())
        .enumerate()
        .map(|(i, (id, score))| (id, score, i))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    Some(ranked)
}

/// The effective CE screen window: always `screen_docs` (F1). Previously a configured
/// `STRATA_LLM_RERANK_ORIG_DENSE_DOCS` silently widened the window to head + orig + variant, which
/// both exceeded the configured screen budget and (because `llm_screen_doc_order` chained the
/// original-dense head ahead of the min-rank tail) starved the tail to ~0 slots. The configured
/// heads now schedule documents *within* `screen_docs` (`llm_screen_doc_order` reserves at least
/// half of the post-head window for the min-rank order), and an oversized request is logged instead
/// of silently overriding `screen_docs`.
fn ce_screen_window(
    screen_docs: usize,
    head_docs: usize,
    orig_dense_docs: usize,
    variant_head: usize,
) -> usize {
    let wanted = head_docs
        .saturating_add(orig_dense_docs)
        .saturating_add(variant_head);
    if orig_dense_docs > 0 && wanted > screen_docs {
        tracing::debug!(
            target: "strata::selector",
            screen_docs,
            head_docs,
            orig_dense_docs,
            variant_head,
            "screen heads do not fit inside screen_docs; keeping the configured window"
        );
    }
    screen_docs
}

/// The final selection order under `STRATA_LLM_RERANK_SCREEN_DIRECT` when the screen and final
/// cross-encoder passages are identical: the screen's full ranking, then any deep-band picks (F2:
/// they must never be dropped), then the rank-major list head documents the screen did not score,
/// deduplicated and capped at `limit`.
fn screen_direct_order(
    screened: &[Uuid],
    deep_picks: &[Uuid],
    head: &[Uuid],
    limit: usize,
) -> Vec<Uuid> {
    let mut out: Vec<Uuid> = Vec::with_capacity(
        limit.min(
            screened
                .len()
                .saturating_add(deep_picks.len())
                .saturating_add(head.len()),
        ),
    );
    let mut seen: HashSet<Uuid> = HashSet::new();
    for id in screened.iter().chain(deep_picks.iter()).chain(head.iter()) {
        if out.len() >= limit {
            break;
        }
        if seen.insert(*id) {
            out.push(*id);
        }
    }
    out
}

/// The base body text of one document's final cross-encoder passage: the screen's own body (the
/// question-nearest chunk) when `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK` scored it, else the
/// richer per-document chunk text (`ce_chunks`), else the representative chunk. Keeps the final
/// CE passage identical to the screen passage for screened documents, so a screen lift is not
/// demoted by re-scoring a different chunk.
fn final_ce_body<'a>(screen_body: Option<&'a str>, rich: Option<&'a str>, rep: &'a str) -> &'a str {
    match screen_body {
        Some(body) if !body.trim().is_empty() => body,
        _ => match rich {
            Some(text) if !text.trim().is_empty() => text,
            _ => rep,
        },
    }
}

/// The cross-encoder screen's own scores and exact passages, keyed by document
/// (`STRATA_LLM_RERANK_SCREEN_DIRECT`). Empty when the flag is off, so the final CE scores every
/// document exactly as before.
#[derive(Debug, Default, Clone)]
struct ScreenScores {
    scores: HashMap<Uuid, f32>,
    passages: HashMap<Uuid, String>,
}

/// Reuse plan for the final CE selection: for each `(doc_id, final_passage)` entry, the screen's
/// score when the screen scored that document on the byte-identical passage; `None` means a
/// fresh cross-encoder call is required. Because an identical passage gives the identical score,
/// reusing it is exact and saves the duplicate CE call.
fn screen_score_reuse(entries: &[(Uuid, String)], screen: &ScreenScores) -> Vec<Option<f32>> {
    entries
        .iter()
        .map(|(id, passage)| {
            if screen.passages.get(id).is_some_and(|p| p == passage) {
                // `f32::MIN` is the failed-batch placeholder, never a real CE score: it must not
                // be reused as a final CE score.
                screen
                    .scores
                    .get(id)
                    .copied()
                    .filter(|score| *score > f32::MIN)
            } else {
                None
            }
        })
        .collect()
}

/// The passage of one document in the cross-encoder final selection: its representative-chunk
/// passage (`ce`), followed by the question-nearest chunks (`extra`) when the document has any.
fn ce_final_passage(ce: &str, extra: Option<&str>) -> String {
    match extra {
        Some(more) if !more.is_empty() => format!("{ce}\n{more}"),
        _ => ce.to_string(),
    }
}

/// The deduplicated question-nearest chunks of one shortlisted document for the cross-encoder
/// final selection: blank texts, texts already the tail of the representative passage (`rep_ce`)
/// and repeats are skipped; the kept texts are joined with a newline (empty when none remain).
fn nearest_texts_joined(rep_ce: &str, texts: &[String]) -> String {
    let mut extra: Vec<&str> = Vec::new();
    for t in texts {
        let t = t.as_str();
        if t.trim().is_empty() || rep_ce.ends_with(t) || extra.contains(&t) {
            continue;
        }
        extra.push(t);
    }
    extra.join("\n")
}

/// The documents of the final cross-encoder selection that `STRATA_LLM_RERANK_CE_RICH_FLOOR`
/// re-scores on the representative-chunk passage alone: every shortlisted document that carries
/// a rich passage (nearest chunks appended). The whole shortlist is covered, not a top band: the
/// documents the rich passage pushes below the cut sit deep in the rich ranking (measured on the
/// v11 zero-recall rows: the gold of qst_0185 at rich rank 127 of 454 and qst_0178 at 197).
fn rich_floor_band(has_extra: &[bool]) -> Vec<usize> {
    has_extra
        .iter()
        .enumerate()
        .filter(|(_, has)| **has)
        .map(|(i, _)| i)
        .collect()
}

/// Applies the rich floor: each document in `band` keeps the higher of its rich-passage score
/// and its representative-chunk-only score (`rep_scores` in band order).
fn apply_rich_floor(scores: &mut [f32], band: &[usize], rep_scores: &[f32]) {
    for (pos, i) in band.iter().enumerate() {
        if let Some(s) = rep_scores.get(pos)
            && *s > scores[*i]
        {
            scores[*i] = *s;
        }
    }
}

/// The options of the final cross-encoder selection ([`ce_rank_docs`]).
#[derive(Debug, Clone, Copy, Default)]
struct CeRankOpts {
    /// `STRATA_LLM_RERANK_CE_RICH_FLOOR`: re-score the representative-chunk passage alone and keep
    /// the higher score.
    rich_floor: bool,
    /// `STRATA_LLM_RERANK_CE_MAX_CHUNKS` (0 = off, the pre-existing single-passage path): score up
    /// to this many distinct passages per document separately and keep the per-document maximum.
    max_chunks: usize,
    /// `STRATA_LLM_RERANK_DOC_PREFIX`: prefix the document source label and date on passages.
    doc_prefix: bool,
    /// `STRATA_LLM_RERANK_SPECIFICITY_WEIGHT` (0.0 = off): blend the IDF content-specificity
    /// score into the cross-encoder document scores.
    specificity_weight: f32,
}

/// Passages for one document in max-over-k mode: the question-nearest chunk first, then the
/// question-term-overlap representative chunk ([`LlmCandidate::rep_ce`]), then further nearest
/// chunks, up to `max_chunks` distinct passages. Duplicate passages (e.g. a nearest chunk that IS
/// the representative chunk) and blank texts are skipped; concatenation is not used. With
/// `include_rep` (rich floor) the representative passage is always included. Falls back to the
/// representative or final-CE passage when no nearest chunk is available.
fn ce_max_passages(
    doc: &LlmCandidate,
    nearest: &[String],
    max_chunks: usize,
    include_rep: bool,
    doc_prefix: bool,
) -> Vec<String> {
    let cap = max_chunks.max(1);
    let mut out: Vec<String> = Vec::with_capacity(cap + usize::from(include_rep));
    let title = (!doc.title.is_empty()).then_some(doc.title.as_str());
    let build = |text: &str| -> String {
        rerank_passage_doc(&doc.source, title, &doc.metadata, text, doc_prefix)
    };
    let push_unique = |out: &mut Vec<String>, passage: String| {
        if !passage.trim().is_empty() && !out.contains(&passage) {
            out.push(passage);
        }
    };
    let mut nearest_iter = nearest.iter().filter(|t| !t.trim().is_empty());
    if let Some(first) = nearest_iter.next() {
        push_unique(&mut out, build(first));
    }
    if cap >= 2 || include_rep {
        push_unique(&mut out, doc.rep_ce.clone());
    }
    for text in nearest_iter {
        if out.len() >= cap {
            break;
        }
        push_unique(&mut out, build(text));
    }
    if out.is_empty() {
        let fallback = if !doc.rep_ce.trim().is_empty() {
            doc.rep_ce.clone()
        } else {
            doc.ce.clone()
        };
        if !fallback.trim().is_empty() {
            out.push(fallback);
        }
    }
    out.truncate(cap);
    if include_rep && !doc.rep_ce.trim().is_empty() && !out.contains(&doc.rep_ce) {
        out.push(doc.rep_ce.clone());
    }
    out
}

/// Per-document score in max-over-k mode: the maximum score over the document's scored passages
/// (`entry_docs[i]` is the document index of `entry_scores[i]`). A document without an entry
/// stays `f32::MIN`.
fn aggregate_doc_max(entry_docs: &[usize], entry_scores: &[f32], doc_count: usize) -> Vec<f32> {
    let mut scores = vec![f32::MIN; doc_count];
    for (&di, &score) in entry_docs.iter().zip(entry_scores) {
        if let Some(cur) = scores.get_mut(di)
            && score > *cur
        {
            *cur = score;
        }
    }
    scores
}

/// Cross-encoder ranking of a document shortlist (`STRATA_LLM_RERANK_FINAL_CE`): score each
/// document's representative chunk passage (`LlmCandidate::ce`: title + full chunk text), plus
/// the question-nearest chunks (`extra`, `ScreenOpts::ce_nearest_chunks`) when present, against
/// the question with the rerank provider and return the `max_pick` best document ids, best first.
/// With `rich_floor` (`STRATA_LLM_RERANK_CE_RICH_FLOOR`) every shortlisted document that carries
/// nearest chunks is also scored on the representative-chunk passage alone and keeps the higher
/// score. With `opts.max_chunks > 0` (`STRATA_LLM_RERANK_CE_MAX_CHUNKS`) up to k distinct passages
/// per document (`chunks`: the question-nearest chunk texts) are scored separately and the
/// per-document maximum is kept; concatenation is not used in that mode. Both paths dedupe the
/// requested ids defensively (a repeated document id is scored once) and look documents up by a
/// `HashMap` keyed by Uuid. A mismatched score count is an error (the caller falls back to the LLM
/// ordering call).
#[allow(clippy::too_many_arguments)]
async fn ce_rank_docs(
    inf: &InferenceHandle,
    question: &str,
    docs: &[LlmCandidate],
    ids: &[Uuid],
    max_pick: usize,
    rerank_concurrency: usize,
    extra: &HashMap<Uuid, String>,
    chunks: &HashMap<Uuid, Vec<String>>,
    opts: CeRankOpts,
    screen_scores: &ScreenScores,
) -> Result<Vec<Uuid>> {
    let by_id: HashMap<Uuid, &LlmCandidate> = docs.iter().map(|d| (d.doc_id, d)).collect();
    let mut kept: Vec<Uuid> = Vec::with_capacity(ids.len());
    let mut seen: HashSet<Uuid> = HashSet::with_capacity(ids.len());
    for id in ids {
        if seen.insert(*id) && by_id.contains_key(id) {
            kept.push(*id);
        }
    }
    if kept.is_empty() {
        return Ok(Vec::new());
    }
    let scores: Vec<f32> = if opts.max_chunks > 0 {
        // Max-over-k: up to `opts.max_chunks` distinct passages per document, scored separately,
        // keeping the document's maximum score. Concatenation is not used in this mode.
        let mut entry_docs: Vec<usize> = Vec::with_capacity(kept.len());
        let mut entry_ids: Vec<Uuid> = Vec::with_capacity(kept.len());
        let mut entry_passages: Vec<String> = Vec::with_capacity(kept.len());
        for (di, id) in kept.iter().enumerate() {
            let doc = by_id[id];
            let nearest = chunks.get(id).map(Vec::as_slice).unwrap_or(&[]);
            for passage in ce_max_passages(
                doc,
                nearest,
                opts.max_chunks,
                opts.rich_floor,
                opts.doc_prefix,
            ) {
                entry_docs.push(di);
                entry_ids.push(*id);
                entry_passages.push(passage);
            }
        }
        if entry_passages.is_empty() {
            return Ok(Vec::new());
        }
        let reuse: Vec<Option<f32>> = if screen_scores.passages.is_empty() {
            vec![None; entry_passages.len()]
        } else {
            let entries: Vec<(Uuid, String)> = entry_ids
                .iter()
                .copied()
                .zip(entry_passages.iter().cloned())
                .collect();
            screen_score_reuse(&entries, screen_scores)
        };
        let fresh_idx: Vec<usize> = reuse
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.is_none().then_some(i))
            .collect();
        let fresh_passages: Vec<String> = fresh_idx
            .iter()
            .map(|&i| entry_passages[i].clone())
            .collect();
        let fresh_scores = if fresh_passages.is_empty() {
            Vec::new()
        } else {
            let scores = rerank_batched(inf, question, &fresh_passages, rerank_concurrency).await?;
            if scores.len() != fresh_passages.len() {
                return Err(StrataError::Model(format!(
                    "cross-encoder final selection returned {} scores for {} passages",
                    scores.len(),
                    fresh_passages.len()
                )));
            }
            scores
        };
        let mut entry_scores: Vec<f32> = reuse.iter().map(|s| s.unwrap_or(f32::MIN)).collect();
        for (pos, &i) in fresh_idx.iter().enumerate() {
            entry_scores[i] = fresh_scores[pos];
        }
        aggregate_doc_max(&entry_docs, &entry_scores, kept.len())
    } else {
        // Single-passage path: byte-identical to the pre-existing final CE selection.
        let mut passages: Vec<String> = Vec::with_capacity(kept.len());
        let mut rep_passages: Vec<String> = Vec::with_capacity(kept.len());
        let mut has_extra: Vec<bool> = Vec::with_capacity(kept.len());
        for id in &kept {
            let d = by_id[id];
            rep_passages.push(d.rep_ce.clone());
            let more = extra.get(id).map(String::as_str);
            has_extra.push(more.is_some_and(|m| !m.is_empty()));
            passages.push(ce_final_passage(&d.ce, more));
        }
        // Reuse the screen's score for any document whose final passage is byte-identical to the
        // passage the screen scored (`STRATA_LLM_RERANK_SCREEN_DIRECT`); the remaining documents
        // get a fresh cross-encoder call. With the flag off `screen_scores` is empty and every
        // document is scored exactly as before.
        let reuse: Vec<Option<f32>> = if screen_scores.passages.is_empty() {
            vec![None; passages.len()]
        } else {
            let entries: Vec<(Uuid, String)> =
                kept.iter().copied().zip(passages.iter().cloned()).collect();
            screen_score_reuse(&entries, screen_scores)
        };
        let fresh_idx: Vec<usize> = reuse
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.is_none().then_some(i))
            .collect();
        let fresh_passages: Vec<String> = fresh_idx.iter().map(|&i| passages[i].clone()).collect();
        let fresh_scores = if fresh_passages.is_empty() {
            Vec::new()
        } else {
            let scores = rerank_batched(inf, question, &fresh_passages, rerank_concurrency).await?;
            if scores.len() != fresh_passages.len() {
                return Err(StrataError::Model(format!(
                    "cross-encoder final selection returned {} scores for {} passages",
                    scores.len(),
                    fresh_passages.len()
                )));
            }
            scores
        };
        let mut scores: Vec<f32> = reuse.iter().map(|s| s.unwrap_or(f32::MIN)).collect();
        for (pos, &i) in fresh_idx.iter().enumerate() {
            scores[i] = fresh_scores[pos];
        }
        if opts.rich_floor {
            // `STRATA_LLM_RERANK_CE_RICH_FLOOR`: re-score every shortlisted document that carries
            // a rich passage on its representative-chunk passage alone and keep the higher score,
            // so an appended nearest chunk cannot lower a document whose representative chunk
            // answers. The whole shortlist is covered: the documents the rich passage pushes
            // below the cut sit deep in the rich ranking (qst_0185 rank 127 of 454, qst_0178
            // 197). A representative passage the screen already scored is reused the same way.
            let band = rich_floor_band(&has_extra);
            if !band.is_empty() {
                let entries: Vec<(Uuid, String)> = band
                    .iter()
                    .map(|&i| (kept[i], rep_passages[i].clone()))
                    .collect();
                let reuse = if screen_scores.passages.is_empty() {
                    vec![None; band.len()]
                } else {
                    screen_score_reuse(&entries, screen_scores)
                };
                let fresh_idx: Vec<usize> = reuse
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| s.is_none().then_some(i))
                    .collect();
                let rep_batch: Vec<String> =
                    fresh_idx.iter().map(|&i| entries[i].1.clone()).collect();
                if rep_batch.is_empty() {
                    let rep_scores: Vec<f32> =
                        reuse.iter().map(|s| s.unwrap_or(f32::MIN)).collect();
                    apply_rich_floor(&mut scores, &band, &rep_scores);
                } else {
                    match rerank_batched(inf, question, &rep_batch, rerank_concurrency).await {
                        Ok(fresh) if fresh.len() == rep_batch.len() => {
                            let mut rep_scores: Vec<f32> =
                                reuse.iter().map(|s| s.unwrap_or(f32::MIN)).collect();
                            for (pos, &i) in fresh_idx.iter().enumerate() {
                                rep_scores[i] = fresh[pos];
                            }
                            apply_rich_floor(&mut scores, &band, &rep_scores);
                        }
                        Ok(fresh) => tracing::warn!(
                            got = fresh.len(),
                            want = rep_batch.len(),
                            "cross-encoder rich-floor re-score returned a mismatched score count; keeping the rich scores"
                        ),
                        Err(err) => tracing::warn!(
                            error = %err,
                            "cross-encoder rich-floor re-score failed; keeping the rich scores"
                        ),
                    }
                }
            }
        }
        scores
    };
    // `STRATA_LLM_RERANK_SPECIFICITY_WEIGHT`: blend the shortlist's IDF specificity score into
    // each CE score before ranking. Weight 0.0 skips the computation entirely and keeps the
    // pre-existing ranking byte-identical.
    let specificity_weight = opts.specificity_weight;
    let specificity_docs: Vec<SpecificityDoc> = if specificity_weight > 0.0 {
        kept.iter().map(|id| specificity_doc(by_id[id])).collect()
    } else {
        Vec::new()
    };
    let ranked = rank_ce_documents(&scores, question, &specificity_docs, specificity_weight);
    // Diagnostic (RUST_LOG=strata::selector=debug): the shortlist ranking with scores, in
    // 100-document parts. Shows whether a shortlisted document was dropped by this ranking.
    let parts = ranked.len().div_ceil(100);
    for (part, chunk) in ranked.chunks(100).enumerate() {
        let line: Vec<String> = chunk
            .iter()
            .map(|(i, s)| format!("{}:{s:.4}", kept[*i]))
            .collect();
        tracing::debug!(
            target: "strata::selector",
            question = %question,
            part,
            parts,
            ranked = %line.join(","),
            "cross-encoder final ranked"
        );
    }
    Ok(ranked
        .into_iter()
        .take(max_pick.max(1))
        .map(|(i, _)| kept[i])
        .collect())
}

/// Up to `per_doc` chunk texts nearest the original question vector for each id, in similarity
/// order, for max-over-k cross-encoder scoring (individual chunk passages, not concatenated).
/// Owner-scoped and fail-soft: empty when no vector is available or the fetch fails.
async fn ce_near_texts(
    pool: &sqlx::PgPool,
    owners: Owners,
    qvec: Option<&[f32]>,
    ids: &[Uuid],
    per_doc: usize,
) -> HashMap<Uuid, Vec<String>> {
    if per_doc == 0 || ids.is_empty() {
        return HashMap::new();
    }
    let Some(v) = qvec else {
        return HashMap::new();
    };
    let rows = match crate::db::search::fetch_document_chunks_by_similarity(
        pool, owners, ids, v, per_doc,
    )
    .await
    {
        Ok(rows) => rows,
        Err(err) => {
            tracing::warn!(error = %err, "ce nearest chunk fetch failed; using the representative chunk");
            return HashMap::new();
        }
    };
    let mut out: HashMap<Uuid, Vec<String>> = HashMap::new();
    for (doc_id, text) in rows {
        out.entry(doc_id).or_default().push(text);
    }
    out
}

/// The chunks of each shortlisted document nearest the original question vector, joined per
/// document, for the cross-encoder final selection (`ScreenOpts::ce_nearest_chunks`). The
/// representative chunk is already in the passage (`LlmCandidate::ce`), so a fetched chunk whose
/// text is that passage's tail is skipped. Like the screen nearest-chunk fetch, the query is
/// scoped by `owners` (tenant) and `ids` is a subset of the request-filtered candidates, so the
/// request filter is honoured transitively.
async fn ce_nearest_text(
    pool: &sqlx::PgPool,
    owners: Owners,
    qvec: Option<&[f32]>,
    docs: &[LlmCandidate],
    ids: &[Uuid],
    per_doc: usize,
) -> HashMap<Uuid, String> {
    if per_doc == 0 || ids.is_empty() {
        return HashMap::new();
    }
    let Some(v) = qvec else {
        return HashMap::new();
    };
    let rows = match crate::db::search::fetch_document_chunks_by_similarity(
        pool, owners, ids, v, per_doc,
    )
    .await
    {
        Ok(rows) => rows,
        Err(err) => {
            tracing::warn!(error = %err, "ce nearest chunk fetch failed; using the representative chunk");
            return HashMap::new();
        }
    };
    let by_id: HashMap<Uuid, &LlmCandidate> = docs.iter().map(|d| (d.doc_id, d)).collect();
    let mut by_doc: HashMap<Uuid, Vec<String>> = HashMap::new();
    for (doc_id, text) in rows {
        by_doc.entry(doc_id).or_default().push(text);
    }
    let mut out: HashMap<Uuid, String> = HashMap::new();
    for (doc_id, texts) in by_doc {
        let rep_ce = by_id.get(&doc_id).map(|d| d.ce.clone()).unwrap_or_default();
        let joined = nearest_texts_joined(&rep_ce, &texts);
        if !joined.is_empty() {
            out.insert(doc_id, joined);
        }
    }
    out
}

/// The final cross-encoder ranking of `ids` in `docs`: chooses the max-over-k chunk fetch
/// (`STRATA_LLM_RERANK_CE_MAX_CHUNKS`) or the pre-existing single-passage path
/// (`STRATA_LLM_RERANK_CE_NEAREST_CHUNKS` concatenation) and calls [`ce_rank_docs`].
#[allow(clippy::too_many_arguments)]
async fn ce_rank_shortlist(
    inf: &InferenceHandle,
    pool: &sqlx::PgPool,
    owners: Owners,
    qvec: Option<&[f32]>,
    question: &str,
    docs: &[LlmCandidate],
    ids: &[Uuid],
    max_pick: usize,
    rerank_concurrency: usize,
    screen: ScreenOpts,
    screen_scores: &ScreenScores,
) -> Result<Vec<Uuid>> {
    let opts = CeRankOpts {
        rich_floor: screen.ce_rich_floor,
        max_chunks: screen.ce_max_chunks,
        doc_prefix: screen.doc_prefix,
        specificity_weight: screen.specificity_weight,
    };
    if screen.ce_max_chunks > 0 {
        let chunks = ce_near_texts(pool, owners, qvec, ids, screen.ce_max_chunks).await;
        ce_rank_docs(
            inf,
            question,
            docs,
            ids,
            max_pick,
            rerank_concurrency,
            &HashMap::new(),
            &chunks,
            opts,
            screen_scores,
        )
        .await
    } else {
        let extra = ce_nearest_text(pool, owners, qvec, docs, ids, screen.ce_nearest_chunks).await;
        ce_rank_docs(
            inf,
            question,
            docs,
            ids,
            max_pick,
            rerank_concurrency,
            &extra,
            &HashMap::new(),
            opts,
            screen_scores,
        )
        .await
    }
}

/// The listwise LLM screening pass over `pairs` (`(doc_id, screen excerpt)`): batches of
/// `llm_batch_docs`, each asking for up to `llm_screen_pick` inclusive picks, up to
/// `llm_screen_concurrency` batches in flight. Shared by the LLM-screen shortlist path and the
/// union with the cross-encoder screen.
async fn llm_screen_picks(
    inf: &InferenceHandle,
    question: &str,
    pairs: &[(Uuid, String)],
    screen: ScreenOpts,
    failed_batches: &mut u32,
) -> Vec<Uuid> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let batch_docs = if screen.llm_batch_docs == 0 {
        LLM_RERANK_BATCH_DOCS
    } else {
        screen.llm_batch_docs
    };
    let screen_pick = if screen.llm_screen_pick == 0 {
        LLM_RERANK_SCREEN_PICK
    } else {
        screen.llm_screen_pick
    };
    let screen_max_tokens = if screen.llm_screen_max_tokens == 0 {
        LLM_RERANK_SCREEN_MAX_TOKENS
    } else {
        screen.llm_screen_max_tokens
    };
    let screen_concurrency = if screen.llm_screen_concurrency == 0 {
        LLM_RERANK_SCREEN_CONCURRENCY
    } else {
        screen.llm_screen_concurrency
    };
    let batches = screen_batches(pairs, batch_docs);
    let screen_prompt = llm_screen_prompt(screen_pick);
    let mut picked: Vec<Uuid> = Vec::new();
    for wave in batches.chunks(screen_concurrency) {
        let results = futures_util::future::join_all(wave.iter().map(|batch| {
            llm_select_documents(
                inf,
                question,
                batch,
                &screen_prompt,
                screen_max_tokens,
                screen_pick,
            )
        }))
        .await;
        // Keep each batch's picks in batch order: a batch retried successfully after a sibling
        // failed is merged at its own position, not after the later batches of the same wave
        // (screening order is the documented pick order, relevant when the `llm_final_docs` cap
        // cuts the picks).
        let mut outcomes: Vec<Option<Vec<Uuid>>> = Vec::with_capacity(wave.len());
        let mut retry_indices: Vec<usize> = Vec::new();
        let mut retry: Vec<&[(Uuid, String)]> = Vec::new();
        for (i, (batch, result)) in wave.iter().zip(results).enumerate() {
            match result {
                Ok(ids) => outcomes.push(Some(ids)),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "llm rerank screening batch failed; retrying it once"
                    );
                    outcomes.push(None);
                    retry_indices.push(i);
                    retry.push(*batch);
                }
            }
        }
        if !retry.is_empty() {
            let retried = futures_util::future::join_all(retry.iter().map(|batch| {
                llm_select_documents(
                    inf,
                    question,
                    batch,
                    &screen_prompt,
                    screen_max_tokens,
                    screen_pick,
                )
            }))
            .await;
            for (i, result) in retry_indices.into_iter().zip(retried) {
                match result {
                    Ok(ids) => outcomes[i] = Some(ids),
                    Err(err) => {
                        *failed_batches = (*failed_batches).saturating_add(1);
                        tracing::warn!(
                            error = %err,
                            failed_batches = *failed_batches,
                            "llm rerank screening batch failed after retry; dropping its picks"
                        );
                    }
                }
            }
        }
        for ids in outcomes.into_iter().flatten() {
            merge_picks(&mut picked, &ids);
        }
    }
    picked
}

/// The LLM screening batches: the `(doc_id, excerpt)` pairs split into chunks of `batch_docs`
/// (empty when `batch_docs` is 0).
fn screen_batches(pairs: &[(Uuid, String)], batch_docs: usize) -> Vec<&[(Uuid, String)]> {
    if batch_docs == 0 {
        return Vec::new();
    }
    pairs.chunks(batch_docs).collect()
}

/// Appends the ids not already picked (order preserved): the union of the LLM screen batches'
/// picks, deduplicated.
fn merge_picks(picked: &mut Vec<Uuid>, ids: &[Uuid]) {
    for id in ids {
        if !picked.contains(id) {
            picked.push(*id);
        }
    }
}

/// The final LLM ordering call over `docs` with `prompt`, plus one retry with `strict_prompt`
/// over the SAME pairs when the model answers an empty selection (the model sometimes refuses an
/// on-topic shortlist). Re-screening batches is never repeated: the retry only re-asks the final
/// ordering step (`Finding 11`: an empty-selection retry used to re-enter `llm_select_shortlist`
/// from the top and re-run every screening batch and the CE screen).
async fn llm_final_ordering(
    inf: &InferenceHandle,
    question: &str,
    docs: &[(Uuid, String)],
    prompt: &str,
    strict_prompt: &str,
    max_tokens: u32,
    max_pick: usize,
) -> Result<Vec<Uuid>> {
    let selected = llm_select_documents(inf, question, docs, prompt, max_tokens, max_pick).await?;
    if !selected.is_empty() {
        return Ok(selected);
    }
    llm_select_documents(inf, question, docs, strict_prompt, max_tokens, max_pick).await
}

/// Select and order documents with the chat model. Short lists get one ordering call; a longer
/// shortlist is first screened in batches (each asks for up to `screen_pick` inclusive picks),
/// then the union of the picks is ordered by a final call over the longer excerpts. With
/// `screen.llm_final_ce` the final ordering is a cross-encoder ranking of the same shortlist
/// (`ce_rank_shortlist`) instead of the LLM call; a failed cross-encoder call falls back to the
/// LLM. `screen.llm_skip_final` is honoured FIRST on BOTH branches: the final ordering step is
/// skipped and the shortlist ids (single-call branch) or screening picks (long-shortlist branch)
/// are returned as-is for the caller's chunk rerank. `direct` (computed at the call site by
/// [`screen_direct_eligible`]) means the CE screen ran, succeeded and scored the identical final
/// passage, so its top documents are the final selection without a duplicate CE pass; when false
/// the normal selection path runs. `strict_prompt` retries only the final ordering call over the
/// same document pairs (`llm_final_ordering`).
#[allow(clippy::too_many_arguments)]
async fn llm_select_shortlist(
    inf: &InferenceHandle,
    pool: &sqlx::PgPool,
    owners: Owners,
    qvec: Option<&[f32]>,
    question: &str,
    docs: &[LlmCandidate],
    top_k: usize,
    prompt: &str,
    strict_prompt: &str,
    screen: ScreenOpts,
    direct: bool,
    rerank_concurrency: usize,
    screen_scores: &ScreenScores,
    failed_batches: &mut u32,
) -> Result<Vec<Uuid>> {
    let max_pick = top_k.max(1);
    let batch_docs = if screen.llm_batch_docs == 0 {
        LLM_RERANK_BATCH_DOCS
    } else {
        screen.llm_batch_docs
    };
    let max_tokens = if screen.llm_max_tokens == 0 {
        LLM_RERANK_MAX_TOKENS
    } else {
        screen.llm_max_tokens
    };
    let final_cap = if screen.llm_final_docs == 0 {
        LLM_RERANK_FINAL_DOCS
    } else {
        screen.llm_final_docs
    };
    // `STRATA_LLM_RERANK_SKIP_FINAL`: honoured FIRST on both branches. A shortlist within one
    // screening batch returns its ids as-is for the caller's chunk rerank; a longer shortlist
    // screens the batches and returns the screening picks (below), never a CE or LLM ordering
    // call.
    if screen.llm_skip_final && docs.len() <= batch_docs {
        return Ok(docs.iter().map(|d| d.doc_id).collect());
    }
    // `STRATA_LLM_RERANK_SCREEN_DIRECT`: when the call site confirmed the CE screen ran to
    // completion on the byte-identical final passage, the screen's full document order IS the
    // final ranking; take its top documents directly instead of paying a duplicate CE pass over
    // the shortlist. `direct` already requires `llm_final_ce`, `!llm_skip_final`, `docs > 0`, a
    // non-empty screened order and zero failed screen batches.
    if direct {
        return Ok(docs.iter().take(max_pick).map(|d| d.doc_id).collect());
    }
    let mut ce_failed = false;
    if screen.llm_final_ce && !screen.llm_skip_final {
        let ids: Vec<Uuid> = docs.iter().map(|d| d.doc_id).collect();
        match ce_rank_shortlist(
            inf,
            pool,
            owners,
            qvec,
            question,
            docs,
            &ids,
            max_pick,
            rerank_concurrency,
            screen,
            screen_scores,
        )
        .await
        {
            Ok(ranked) => return Ok(ranked),
            Err(err) => {
                ce_failed = true;
                tracing::warn!(
                    error = %err,
                    "cross-encoder final selection failed; using the LLM ordering call"
                );
            }
        }
    }
    if docs.len() <= batch_docs {
        let pairs: Vec<(Uuid, String)> = docs.iter().map(|d| (d.doc_id, d.full.clone())).collect();
        return llm_final_ordering(
            inf,
            question,
            &pairs,
            prompt,
            strict_prompt,
            max_tokens,
            max_pick,
        )
        .await;
    }
    let pairs: Vec<(Uuid, String)> = docs.iter().map(|d| (d.doc_id, d.screen.clone())).collect();
    let picked = llm_screen_picks(inf, question, &pairs, screen, failed_batches).await;
    if picked.is_empty() {
        return Ok(Vec::new());
    }
    let head_slots = if screen.llm_skip_final {
        0
    } else {
        screen.llm_final_head_docs
    };
    let final_docs: Vec<(Uuid, String)> =
        final_selection_docs(docs, &picked, head_slots, final_cap);
    if screen.llm_skip_final {
        // No final ordering call: the screening picks are the chosen documents and the
        // cross-encoder rerank selects the top_k by score.
        return Ok(final_docs.into_iter().map(|(id, _)| id).collect());
    }
    if screen.llm_final_ce && !ce_failed {
        let ids: Vec<Uuid> = final_docs.iter().map(|(id, _)| *id).collect();
        match ce_rank_shortlist(
            inf,
            pool,
            owners,
            qvec,
            question,
            docs,
            &ids,
            max_pick,
            rerank_concurrency,
            screen,
            screen_scores,
        )
        .await
        {
            Ok(ranked) => return Ok(ranked),
            Err(err) => tracing::warn!(
                error = %err,
                "cross-encoder final selection failed; using the LLM final ordering call"
            ),
        }
    }
    llm_final_ordering(
        inf,
        question,
        &final_docs,
        prompt,
        strict_prompt,
        max_tokens,
        max_pick,
    )
    .await
}

/// The `(doc_id, full excerpt)` pairs the final ordering call reads: first the first
/// `head_slots` documents of the screen order (the rank-major head, then the deep dense heads),
/// then the screening picks in screening order (batch order, reply order within a batch), with
/// duplicates dropped and the whole list capped at `final_cap`. Head slots are taken BEFORE picks
/// so a cap smaller than `head_slots + picks` (e.g. 240 picks with a 400-document cap and 200
/// head slots) can never squeeze the head documents out; `final_cap` should be at least
/// `head_slots + picks` to keep the remaining picks. Kept as a pure helper so the cap (a
/// 3,000-document shortlist screens into up to 160 picks; the old 120 cap silently dropped the
/// last two batches' picks) is unit-tested without a model. `final_cap == 0` keeps everything.
fn final_selection_docs(
    docs: &[LlmCandidate],
    picked: &[Uuid],
    head_slots: usize,
    final_cap: usize,
) -> Vec<(Uuid, String)> {
    let cap = if final_cap == 0 {
        usize::MAX
    } else {
        final_cap
    };
    let by_id: HashMap<Uuid, &LlmCandidate> = docs.iter().map(|d| (d.doc_id, d)).collect();
    let mut out: Vec<(Uuid, String)> = Vec::new();
    let mut seen: HashSet<Uuid> = HashSet::new();
    for d in docs.iter().take(head_slots) {
        if out.len() >= cap {
            break;
        }
        if seen.insert(d.doc_id) {
            out.push((d.doc_id, d.full.clone()));
        }
    }
    for id in picked {
        if out.len() >= cap {
            break;
        }
        if seen.insert(*id)
            && let Some(d) = by_id.get(id)
        {
            out.push((*id, d.full.clone()));
        }
    }
    out
}

/// The rerank budget used when the listwise LLM selector failed (`!llm_chosen`) and the
/// cross-encoder screen did not rank documents (`screened_order` empty, e.g. CE screen off): cap
/// the fallback rerank to `LLM_RERANK_DOCS` passages instead of cross-encoding the entire
/// candidate pool (12,000 passages on the bench pool ≈ 1,600 s at 7.5 docs/s). Normal searches
/// (`llm_rerank` off) and the screened fallback keep their budget unchanged.
fn selector_failure_rerank_budget(n_rerank: usize, llm_rerank: bool, screened: bool) -> usize {
    if llm_rerank && !screened {
        n_rerank.min(LLM_RERANK_DOCS)
    } else {
        n_rerank
    }
}

/// The expansion/research queries the title-lexical, title-phrase and pair-AND lists read (at
/// most `max`): round-robin between the expansion rewrites (`rewrites`) and the research queries
/// (`research`), rewrites first, so neither source starves the other. A research list used to be
/// prepended to the rewrites and then `.take(MAX_PAIR_QUERIES)` kept only research queries,
/// excluding every expansion rewrite from all three lists. Blank queries are skipped. With only
/// one source present the order is that source's order (unchanged from before).
fn auxiliary_lexical_queries(rewrites: &[String], research: &[String], max: usize) -> Vec<String> {
    let clean = |queries: &[String]| -> Vec<String> {
        queries
            .iter()
            .filter(|q| !q.trim().is_empty())
            .cloned()
            .collect()
    };
    let rewrites = clean(rewrites);
    let research = clean(research);
    let mut out: Vec<String> = Vec::with_capacity(max.min(rewrites.len() + research.len()));
    let mut i = 0usize;
    while out.len() < max && (i < rewrites.len() || i < research.len()) {
        if let Some(q) = rewrites.get(i) {
            out.push(q.clone());
        }
        if out.len() >= max {
            break;
        }
        if let Some(q) = research.get(i) {
            out.push(q.clone());
        }
        i += 1;
    }
    out
}

/// Parse the selector reply: the `{"docs":[numbers]}` object the prompt asks for, a bare JSON
/// array of numbers, or a bare list of numbers (no words). The model sometimes answers with a
/// JSON array or a plain list instead of the object; a numeric selection is still usable, so only
/// a reply carrying no document numbers (or prose with stray digits) is an error.
fn parse_doc_selection(reply: &str) -> Result<Vec<usize>> {
    let trimmed = reply.trim();
    let fenced = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed);
    let fenced = fenced.strip_suffix("```").unwrap_or(fenced).trim();
    #[derive(serde::Deserialize)]
    struct Raw {
        #[serde(default)]
        docs: Vec<usize>,
    }
    if let (Some(start), Some(end)) = (fenced.find('{'), fenced.rfind('}'))
        && end >= start
        && let Ok(raw) = serde_json::from_str::<Raw>(&fenced[start..=end])
    {
        return Ok(raw.docs);
    }
    if let (Some(start), Some(end)) = (fenced.find('['), fenced.rfind(']'))
        && end > start
        && let Ok(docs) = serde_json::from_str::<Vec<usize>>(&fenced[start..=end])
    {
        return Ok(docs);
    }
    // Only a reply made of digits and separators (no words) is read as a bare number list.
    if reply.chars().any(|c| c.is_alphabetic()) {
        return Err(StrataError::Model(
            "llm rerank: no JSON object in reply".to_string(),
        ));
    }
    let mut out: Vec<usize> = Vec::new();
    let mut digits = String::new();
    for ch in reply.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
        } else if !digits.is_empty() {
            if let Ok(n) = digits.parse::<usize>() {
                out.push(n);
            }
            digits.clear();
        }
    }
    if !digits.is_empty()
        && let Ok(n) = digits.parse::<usize>()
    {
        out.push(n);
    }
    if out.is_empty() {
        return Err(StrataError::Model(
            "llm rerank: no document selection in reply".to_string(),
        ));
    }
    Ok(out)
}

/// Ask the chat model to choose relevant documents from `docs` with `prompt`. Returns the selected
/// document ids in the model's order, at most `max_pick`; an unparseable reply is an error (the
/// caller keeps the cross-encoder result).
async fn llm_select_documents(
    inf: &InferenceHandle,
    question: &str,
    docs: &[(Uuid, String)],
    prompt: &str,
    max_tokens: u32,
    max_pick: usize,
) -> Result<Vec<Uuid>> {
    let mut user = format!("Question: {question}\n\nCandidate documents:\n");
    for (i, (_, snippet)) in docs.iter().enumerate() {
        user.push_str(&format!("[{}] {}\n", i + 1, snippet));
    }
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: prompt.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: user,
        },
    ];
    let reply = inf.chat(&messages, max_tokens).await?;
    let selected = parse_doc_selection(&reply)?;
    let mut out: Vec<Uuid> = Vec::new();
    for n in selected {
        if out.len() >= max_pick {
            break;
        }
        if let Some((id, _)) = n.checked_sub(1).and_then(|i| docs.get(i))
            && !out.contains(id)
        {
            out.push(*id);
        }
    }
    Ok(out)
}

/// Metadata keys that carry a document's publication/update date, in order of preference.
const DOC_DATE_METADATA_KEYS: [&str; 3] = ["date", "created_at", "updated_at"];

/// Compact publication date from a document's metadata (`date`, `created_at` or `updated_at`):
/// the trimmed value cut at the first `T`/whitespace (an ISO timestamp loses its time part) and
/// capped at 10 characters. `None` when no usable date is present.
fn document_date(metadata: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    for key in DOC_DATE_METADATA_KEYS {
        let raw = match metadata.get(key) {
            Some(serde_json::Value::String(s)) => s.trim().to_string(),
            Some(serde_json::Value::Number(n)) => n.to_string(),
            _ => continue,
        };
        let head = raw
            .split(|c: char| c == 'T' || c == 't' || c.is_whitespace())
            .next()
            .unwrap_or("")
            .trim();
        if head.is_empty() {
            continue;
        }
        let compact: String = head.chars().take(10).collect();
        return Some(compact);
    }
    None
}

/// The header line of a cross-encoder / selector passage: `<source> · <title> · <date>` (present
/// parts joined with ` · `) when `prefix` is on, else the trimmed title alone. With `prefix` off,
/// or with no source and date, this is the pre-existing title header (a byte-identical passage).
fn passage_header(
    source: &str,
    title: Option<&str>,
    metadata: &serde_json::Map<String, serde_json::Value>,
    prefix: bool,
) -> Option<String> {
    let title = title.map(str::trim).filter(|t| !t.is_empty());
    if !prefix {
        return title.map(str::to_string);
    }
    let source = source.trim();
    let date = document_date(metadata);
    let mut parts: Vec<&str> = Vec::new();
    if !source.is_empty() {
        parts.push(source);
    }
    if let Some(t) = title {
        parts.push(t);
    }
    if let Some(d) = date.as_deref() {
        parts.push(d);
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" · "))
    }
}

/// Builds a passage from an optional header line and the body text: `header\ntext`, or just
/// `text` when the header is absent.
fn passage_with_header(header: Option<&str>, text: &str) -> String {
    match header {
        Some(header) if !header.is_empty() => format!("{header}\n{text}"),
        _ => text.to_string(),
    }
}

/// The passage text one chunk is reranked as: its document title first when it has one, so the
/// cross-encoder sees the document's name as well as the chunk text.
#[cfg(test)]
fn rerank_passage(title: Option<&str>, text: &str) -> String {
    let header = title.map(str::trim).filter(|t| !t.is_empty());
    passage_with_header(header, text)
}

/// [`rerank_passage`] with the document source label and compact publication date
/// (`STRATA_LLM_RERANK_DOC_PREFIX`): `source · title · date\ntext` when `prefix` is on; with
/// `prefix` off, or with no source and date, byte-identical to [`rerank_passage`].
pub(crate) fn rerank_passage_doc(
    source: &str,
    title: Option<&str>,
    metadata: &serde_json::Map<String, serde_json::Value>,
    text: &str,
    prefix: bool,
) -> String {
    let header = passage_header(source, title, metadata, prefix);
    passage_with_header(header.as_deref(), text)
}

/// The body of one cross-encoder screen passage: the question-nearest chunk when it was fetched
/// and is not blank, else the document's representative chunk.
fn screen_passage_body<'a>(nearest: Option<&'a str>, rep: &'a str) -> &'a str {
    match nearest {
        Some(text) if !text.trim().is_empty() => text,
        _ => rep,
    }
}

/// The documents of the deep-band short-passage screen: the screen-order documents right after
/// the CE screen window (`ce_docs`), at most `deep_docs` of them. Empty when the deep screen is
/// off or the order ends at the window.
fn deep_band_docs(order: &[Uuid], ce_docs: usize, deep_docs: usize) -> &[Uuid] {
    if deep_docs == 0 || ce_docs >= order.len() {
        return &[];
    }
    let end = ce_docs.saturating_add(deep_docs).min(order.len());
    &order[ce_docs..end]
}

/// The documents one refinement pass re-scores: the first `docs` by retrieval order (per-list
/// quota and fused order before the chunk-score sort) union the top `docs` by current best-chunk
/// rerank score, de-duplicated and capped at `2 * docs`. Retrieval order keeps a document whose
/// first candidate chunk is a summary/header (low rerank score) in the window, so its answering
/// chunk can be scored; rerank order keeps the chunk-level winners refined.
fn refine_doc_ids(
    retrieval_doc_order: &[Uuid],
    ranked_docs: &[(Uuid, f32)],
    docs: usize,
) -> Vec<Uuid> {
    let mut doc_ids: Vec<Uuid> = Vec::with_capacity(docs.saturating_mul(2));
    let mut selected: HashSet<Uuid> = HashSet::new();
    for id in retrieval_doc_order.iter().take(docs) {
        if selected.insert(*id) {
            doc_ids.push(*id);
        }
    }
    for (id, _) in ranked_docs.iter().take(docs) {
        if selected.insert(*id) {
            doc_ids.push(*id);
        }
    }
    doc_ids
}

/// Document-level rerank refinement (see [`DocRerankOpts`]): for the top `docs` documents by
/// retrieval position (`retrieval_doc_order`, the per-list quota and fused order before the
/// chunk-score sort) union the top `docs` documents by current best-chunk rerank score, fetch the
/// document's chunks, cross-encode up to `chunks_per_doc` chunks of it in total (the ones already
/// scored count toward the cap), add the newly scored chunks to `candidates`, and leave
/// `candidates` in chunk-score order. Fail-soft: a failed fetch or rerank call logs a warning and
/// keeps the chunk-level result unchanged.
#[allow(clippy::too_many_arguments)]
async fn doc_rerank_refine(
    pool: &sqlx::PgPool,
    owners: Owners,
    inf: &InferenceHandle,
    q_text: &str,
    mut candidates: Vec<ScoredChunk>,
    prec: Option<&Precedence>,
    opts: DocRerankOpts,
    retrieval_doc_order: &[Uuid],
    rerank_concurrency: usize,
    doc_prefix: bool,
) -> Vec<ScoredChunk> {
    let mut best_by_doc: HashMap<Uuid, f32> = HashMap::new();
    for c in &candidates {
        if let Some(s) = c.scores.rerank {
            let entry = best_by_doc
                .entry(c.chunk.document_id)
                .or_insert(f32::NEG_INFINITY);
            if s > *entry {
                *entry = s;
            }
        }
    }
    let mut ranked_docs: Vec<(Uuid, f32)> = best_by_doc.into_iter().collect();
    ranked_docs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let doc_ids = refine_doc_ids(retrieval_doc_order, &ranked_docs, opts.docs);
    if doc_ids.is_empty() {
        return candidates;
    }
    let fetched = match crate::db::search::fetch_document_chunks(pool, owners, &doc_ids).await {
        Ok(rows) => rows,
        Err(err) => {
            tracing::warn!(
                error = %err,
                "document rerank fetch failed; keeping the chunk-level rerank"
            );
            return candidates;
        }
    };
    // Only already-SCORED chunks are skipped; an un-scored chunk of a refined document that sits
    // in the un-reranked tail is scored in place (never duplicated). Only already-SCORED chunks
    // count toward the per-document cap.
    let mut already_scored: HashSet<Uuid> = HashSet::new();
    let mut position: HashMap<Uuid, usize> = HashMap::new();
    let mut scored_per_doc: HashMap<Uuid, usize> = HashMap::new();
    for (i, c) in candidates.iter().enumerate() {
        position.entry(c.chunk.chunk_id).or_insert(i);
        if c.scores.rerank.is_some() {
            already_scored.insert(c.chunk.chunk_id);
            *scored_per_doc.entry(c.chunk.document_id).or_insert(0) += 1;
        }
    }
    let mut to_score: Vec<ChunkText> = Vec::new();
    for chunk in fetched {
        if already_scored.contains(&chunk.chunk_id) {
            continue;
        }
        let n = scored_per_doc.entry(chunk.document_id).or_insert(0);
        if *n >= opts.chunks_per_doc {
            continue;
        }
        *n += 1;
        already_scored.insert(chunk.chunk_id);
        to_score.push(chunk);
    }
    if to_score.is_empty() {
        return candidates;
    }
    let passages: Vec<String> = to_score
        .iter()
        .map(|c| {
            rerank_passage_doc(
                &c.source,
                c.title.as_deref(),
                &c.metadata,
                &c.text,
                doc_prefix,
            )
        })
        .collect();
    let scores = match rerank_batched(inf, q_text, &passages, rerank_concurrency).await {
        Ok(scores) if scores.len() == to_score.len() => scores,
        Ok(scores) => {
            tracing::warn!(
                got = scores.len(),
                want = to_score.len(),
                "document rerank returned the wrong score count; keeping the chunk-level rerank"
            );
            return candidates;
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "document rerank scoring failed; keeping the chunk-level rerank"
            );
            return candidates;
        }
    };
    for (chunk, score) in to_score.into_iter().zip(scores) {
        if let Some(&idx) = position.get(&chunk.chunk_id) {
            candidates[idx].scores.rerank = rerank_score(score);
            continue;
        }
        let layer = owners.layer_of(chunk.owner);
        if prec.is_some_and(|p| {
            layer == Layer::Platform && precedence::shadowed(&chunk.topic_keys, &p.shadow)
        }) {
            continue;
        }
        candidates.push(ScoredChunk {
            scores: Scores {
                dense: None,
                lexical: None,
                rerank: rerank_score(score),
            },
            layer,
            chunk,
        });
    }
    // Stable: chunks with equal scores keep their previous relative order.
    candidates.sort_by(|a, b| {
        b.scores
            .rerank
            .unwrap_or(f32::MIN)
            .total_cmp(&a.scores.rerank.unwrap_or(f32::MIN))
    });
    candidates
}

/// Backfills `chosen_doc_ids` to `top_k` from the screen ranking, the deep dense heads, the
/// shortlist order and finally the candidate order. A document id must exist in `candidates`
/// before it is pushed: the screen/dense-head lists are built from the full retrieval-list map
/// (F3), so they can name a document with no fetched candidate chunk; pushing such a phantom
/// id consumes a `top_k` slot that `chosen_docs` later filters out, leaving fewer than `top_k`
/// results (D).
fn backfill_chosen_docs(
    chosen_doc_ids: &mut Vec<Uuid>,
    candidates: &[ScoredChunk],
    screened_order: &[Uuid],
    dense_head: &[Uuid],
    shortlist_doc_order: &[Uuid],
    top_k: usize,
) {
    let present = |doc_id: &Uuid| candidates.iter().any(|c| c.chunk.document_id == *doc_id);
    for doc_id in screened_order
        .iter()
        .chain(dense_head.iter())
        .chain(shortlist_doc_order.iter())
    {
        if chosen_doc_ids.len() >= top_k {
            break;
        }
        if present(doc_id) && !chosen_doc_ids.contains(doc_id) {
            chosen_doc_ids.push(*doc_id);
        }
    }
    for c in candidates {
        if chosen_doc_ids.len() >= top_k {
            break;
        }
        let doc_id = c.chunk.document_id;
        if !chosen_doc_ids.contains(&doc_id) {
            chosen_doc_ids.push(doc_id);
        }
    }
}

/// Reorders `candidates` by document in `doc_order` (the LLM selector's / final-CE document
/// order), keeping each document's candidates in their existing relative order; documents not
/// named in `doc_order` follow defensively. Used before `select_document_ranked` with
/// `preserve_order` (F5) so a document refinement pass' chunk-rerank sort cannot override the
/// final-CE document order.
fn order_candidates_by_docs(candidates: Vec<ScoredChunk>, doc_order: &[Uuid]) -> Vec<ScoredChunk> {
    let mut ordered: Vec<ScoredChunk> = Vec::with_capacity(candidates.len());
    for doc_id in doc_order {
        for c in &candidates {
            if c.chunk.document_id == *doc_id {
                ordered.push(c.clone());
            }
        }
    }
    for c in candidates {
        if !doc_order.contains(&c.chunk.document_id) {
            ordered.push(c);
        }
    }
    ordered
}

/// F3: makes the full-document representative chunk (`rep_chunks`, chosen over all chunks of a
/// document) the returned chunk of each document's first result. The candidate set keeps its
/// <=3 fetched chunks for the chunk rerank window; only the returned payload is substituted, so
/// the answering chunk (e.g. chunk 5 of 8) reaches results and prompts. Result order and scores
/// are kept unchanged.
fn apply_rep_chunks(
    candidates: Vec<ScoredChunk>,
    rep_chunks: &HashMap<Uuid, ChunkText>,
) -> Vec<ScoredChunk> {
    if rep_chunks.is_empty() {
        return candidates;
    }
    let mut seen: HashSet<Uuid> = HashSet::new();
    candidates
        .into_iter()
        .map(|mut c| {
            let doc_id = c.chunk.document_id;
            if seen.insert(doc_id)
                && let Some(rep) = rep_chunks.get(&doc_id)
                && rep.chunk_id != c.chunk.chunk_id
            {
                c.chunk = rep.clone();
            }
            c
        })
        .collect()
}

/// Order `candidates` by document rather than chunk: documents rank by their best chunk rerank
/// score, each document's chunks follow by score, and at most `max_chunks_per_document` chunks
/// (0 = no cap) of any document are kept inside `top_k` results. A document whose chunks all tie
/// keeps the candidates' relative order (stable sort), so ties stay RRF-ordered as before. With
/// `preserve_order` (`STRATA_LLM_RERANK_FINAL_CE`, F5) the input order is kept: it IS the
/// cross-encoder document ranking, and re-sorting it by the candidate-chunk rerank score demoted
/// documents the CE ranked first (qst_0091: CE rank 1, candidate-chunk rerank rank 12 of 50);
/// only the per-document chunk cap still applies.
fn select_document_ranked(
    candidates: Vec<ScoredChunk>,
    top_k: usize,
    max_chunks_per_document: usize,
    preserve_order: bool,
) -> Vec<ScoredChunk> {
    let mut ordered = candidates;
    if !preserve_order {
        let mut best_by_doc: HashMap<Uuid, f32> = HashMap::new();
        for c in &ordered {
            let entry = best_by_doc
                .entry(c.chunk.document_id)
                .or_insert(f32::NEG_INFINITY);
            let s = c.scores.rerank.unwrap_or(f32::NEG_INFINITY);
            if s > *entry {
                *entry = s;
            }
        }
        ordered.sort_by(|a, b| {
            let da = best_by_doc[&a.chunk.document_id];
            let db = best_by_doc[&b.chunk.document_id];
            db.total_cmp(&da).then_with(|| {
                b.scores
                    .rerank
                    .unwrap_or(f32::MIN)
                    .total_cmp(&a.scores.rerank.unwrap_or(f32::MIN))
            })
        });
    }
    let cap = if max_chunks_per_document == 0 {
        usize::MAX
    } else {
        max_chunks_per_document
    };
    let mut per_doc: HashMap<Uuid, usize> = HashMap::new();
    let mut out = Vec::with_capacity(top_k.min(ordered.len()));
    for c in ordered {
        if out.len() >= top_k {
            break;
        }
        let n = per_doc.entry(c.chunk.document_id).or_insert(0);
        if *n >= cap {
            continue;
        }
        *n += 1;
        out.push(c);
    }
    out
}

/// One fill pass of `search_groups_ef`: every dense group's vectors plus the lexical list (and
/// the English-stemmed list when `lexical_stem`) over one `ChunkFilter`, returned as fused-input
/// lists with the same order and weights the first pass uses. `paths` is `None` on the first pass
/// (choose the dense path from the leaf counts and time that choice with the searches); later
/// passes reuse the chosen paths, since the leaf counts cannot have changed.
struct PassResult {
    group_searches: Vec<GroupSearch>,
    paths: Vec<DensePath>,
    lists: Vec<Vec<Uuid>>,
    weights: Vec<f32>,
    /// How many leading `lists` are dense lists: the original question vector first, then its
    /// expansion/research variants, before the lexical, title and auxiliary lists.
    dense_list_count: usize,
    dense_by: HashMap<Uuid, f32>,
    lexical_by: HashMap<Uuid, f32>,
    /// Every list held fewer than the pass' `limit` rows: excluding more chunks cannot find any.
    all_short: bool,
}

#[allow(clippy::too_many_arguments)]
async fn search_pass(
    pool: &sqlx::PgPool,
    owners: Owners,
    groups: &[DenseGroup<'_>],
    paths: Option<&[DensePath]>,
    q_text: &str,
    limit: i64,
    filter: &ChunkFilter,
    ef_search: u32,
    exact_max_chunks: u64,
    lexical_stem: bool,
    lexical_queries: &[String],
    research_queries: &[String],
    ivfflat_probes: u32,
) -> Result<PassResult> {
    // The auxiliary title-lexical, title-phrase and pair-AND lists read at most
    // `MAX_PAIR_QUERIES` expansion/research queries; allocate those slots round-robin between the
    // expansion rewrites and the research queries so a research list cannot starve the rewrites.
    let aux_queries =
        auxiliary_lexical_queries(lexical_queries, research_queries, MAX_PAIR_QUERIES);
    let all_leaves: Vec<Uuid> = groups
        .iter()
        .flat_map(|g| g.leaves.iter().copied())
        .collect();
    // Global ANN path conditions: the searched leaves hold at least 5% of the table, so an
    // unfiltered ANN overfetch returns enough authorized rows, and the request has no document
    // filter (a filtered inner scan would be wrong to scope outside the filter).
    let leaf_chunks = leaf_set_chunks(pool, owners, &all_leaves).await?;
    let table_chunks = total_content_chunks(pool).await?;
    let use_global = filter.is_empty()
        && all_leaves.len() > 1
        && leaf_chunks > LEXICAL_OR_MAX_CHUNKS
        && table_chunks > 0
        && leaf_chunks.saturating_mul(20) >= table_chunks;
    let overfetch_factor = if leaf_chunks > 0 {
        (table_chunks.saturating_add(leaf_chunks - 1)) / leaf_chunks
    } else {
        1
    };
    let dense_fut =
        futures_util::future::try_join_all(groups.iter().enumerate().map(|(i, g)| async move {
            let t = Instant::now();
            let (lists, path) = match paths {
                Some(p) => {
                    let path = p[i];
                    let lists =
                        futures_util::future::try_join_all(g.q_vecs.iter().map(|v| async move {
                            if path == DensePath::Hnsw && use_global && filter.is_empty() {
                                dense_global_search(
                                    pool,
                                    owners,
                                    g.leaves,
                                    v,
                                    limit,
                                    ef_search,
                                    overfetch_factor,
                                    ivfflat_probes,
                                )
                                .await
                            } else {
                                dense_search_path(
                                    pool,
                                    owners,
                                    g.leaves,
                                    v,
                                    limit,
                                    filter,
                                    ef_search,
                                    path,
                                    ivfflat_probes,
                                )
                                .await
                            }
                        }))
                        .await?;
                    (lists, path)
                }
                None => {
                    // A leaf set made only of bounded leaves is exact-scanned in buckets, even
                    // when the sum of its leaves exceeds the threshold. One global filtered HNSW
                    // query over the same leaves loses recall on small sets; each bucket is a
                    // small exact scan and the candidate lists merge by similarity.
                    let buckets = if exact_max_chunks == 0 {
                        None
                    } else {
                        let counts = leaf_chunk_counts(pool, owners, g.leaves).await?;
                        let total: i64 = counts.iter().map(|(_, n)| *n).sum();
                        if counts.len() <= MAX_EXACT_BUCKETS && total <= MAX_EXACT_BUCKET_CHUNKS {
                            exact_buckets(&counts, exact_max_chunks)
                        } else {
                            None
                        }
                    };
                    if let Some(buckets) = buckets {
                        crate::metrics::record_dense_path(DensePath::Exact);
                        let mut all = Vec::with_capacity(g.q_vecs.len());
                        for v in g.q_vecs {
                            let mut best: HashMap<Uuid, f32> = HashMap::new();
                            for bucket in buckets.iter().filter(|b| !b.is_empty()) {
                                let rows = dense_search_path(
                                    pool,
                                    owners,
                                    bucket,
                                    v,
                                    limit,
                                    filter,
                                    ef_search,
                                    DensePath::Exact,
                                    ivfflat_probes,
                                )
                                .await?;
                                for (id, sim) in rows {
                                    let entry = best.entry(id).or_insert(f32::NEG_INFINITY);
                                    if sim > *entry {
                                        *entry = sim;
                                    }
                                }
                            }
                            let mut list: Vec<(Uuid, f32)> = best.into_iter().collect();
                            list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                            list.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
                            all.push(list);
                        }
                        (all, DensePath::Exact)
                    } else {
                        let path = if exact_max_chunks == 0 {
                            DensePath::Hnsw // no count needed
                        } else {
                            choose_dense_path(
                                leaf_set_chunks(pool, owners, g.leaves).await?,
                                exact_max_chunks,
                            )
                        };
                        crate::metrics::record_dense_path(path);
                        let lists = futures_util::future::try_join_all(g.q_vecs.iter().map(
                            |v| async move {
                                if path == DensePath::Hnsw && use_global && filter.is_empty() {
                                    dense_global_search(
                                        pool,
                                        owners,
                                        g.leaves,
                                        v,
                                        limit,
                                        ef_search,
                                        overfetch_factor,
                                        ivfflat_probes,
                                    )
                                    .await
                                } else {
                                    dense_search_path(
                                        pool,
                                        owners,
                                        g.leaves,
                                        v,
                                        limit,
                                        filter,
                                        ef_search,
                                        path,
                                        ivfflat_probes,
                                    )
                                    .await
                                }
                            },
                        ))
                        .await?;
                        (lists, path)
                    }
                }
            };
            Ok::<_, StrataError>((
                lists,
                GroupSearch {
                    ms: elapsed_ms(t),
                    path,
                },
            ))
        }));
    // Large leaf sets (a flat corpus search) use the AND-of-terms lexical statement; a small leaf
    // set keeps the OR list (its ranking is cheap there and finds partial term matches).
    let lexical_and = leaf_chunks > LEXICAL_OR_MAX_CHUNKS;
    let lex_fut = async {
        if lexical_and {
            lexical_cascade_search(pool, owners, &all_leaves, q_text, limit, filter, false).await
        } else {
            lexical_search(pool, owners, &all_leaves, q_text, limit, filter).await
        }
    };
    // Document-title list: one chunk per matched document (title || source label), same OR/cascade
    // split as the chunk lexical leg.
    let title_limit = limit.min(TITLE_LIST_LIMIT);
    // Title matches always use the OR statement: titles are short and few, so the OR ranking is
    // cheap and the AND cascade's first-match rule hid relevant titles whenever one prefix level
    // happened to match an unrelated title.
    let title_fut = title_lexical_search(
        pool,
        owners,
        &all_leaves,
        q_text,
        title_limit,
        filter,
        false,
    );
    // Title OR lists for the expansion search queries too: an expansion query that names the
    // entity in a document title (the company or product in question) puts that document at the
    // top of the title list even when the original question's words rank it deep.
    let extra_title_fut = async {
        if lexical_queries.is_empty() {
            return Ok::<Vec<Vec<(Uuid, f32)>>, StrataError>(Vec::new());
        }
        let extra_limit = title_limit.min(TITLE_QUERY_LIST_LIMIT);
        let futures = aux_queries.iter().map(|q| {
            title_lexical_search(pool, owners, &all_leaves, q, extra_limit, filter, false)
        });
        futures_util::future::try_join_all(futures).await
    };
    // Pair-AND title lists for the original question and the expansion queries: a title that
    // matches a rare name pair (a company or product) is not buried under common-word titles.
    // Pair-AND title scans are superseded by the stopword-filtered phrase title list below; on a
    // 511k-document store common pairs scan for many seconds, so the list is disabled.
    let title_pair_fut = async { Ok::<Vec<Vec<(Uuid, f32)>>, StrataError>(Vec::new()) };
    // Adjacent-phrase title lists for the question and the expansion queries: an exact name phrase
    // in a title ranks first in its phrase list even when common words match thousands of titles.
    let title_phrase_fut = async {
        if !lexical_and {
            return Ok::<Vec<Vec<(Uuid, f32)>>, StrataError>(Vec::new());
        }
        let queries: Vec<String> = std::iter::once(q_text.to_string())
            .chain(aux_queries.iter().cloned())
            .collect();
        let phrase_lists: Vec<Vec<String>> = queries
            .iter()
            .map(|q| phrase_queries(q))
            .filter(|p| !p.is_empty())
            .collect();
        let leaves: &[Uuid] = &all_leaves;
        let futures = phrase_lists.into_iter().map(move |phrases| {
            let leaves = leaves;
            async move {
                match tokio::time::timeout(
                    TITLE_PHRASE_TIMEOUT,
                    title_phrase_search(
                        pool,
                        owners,
                        leaves,
                        &phrases,
                        title_limit.min(TITLE_QUERY_LIST_LIMIT),
                        filter,
                    ),
                )
                .await
                {
                    Ok(Ok(rows)) => rows,
                    Ok(Err(err)) => {
                        tracing::warn!(error = %err, "title phrase search failed; skipping it");
                        Vec::new()
                    }
                    Err(_) => {
                        tracing::warn!("title phrase search timed out; skipping it");
                        Vec::new()
                    }
                }
            }
        });
        Ok(futures_util::future::join_all(futures).await)
    };
    // Document-title dense list(s): each embedding-model group's original query vector against its
    // leaves' `documents.title_embedding` (migration 0036). Empty lists are dropped.
    let title_dense_fut = title_dense_lists(
        pool,
        owners,
        groups,
        title_limit,
        filter,
        ef_search,
        overfetch_factor,
        ivfflat_probes,
    );
    // Expansion search queries become selective pair-AND lexical lists on a large corpus.
    let pair_limit = limit.min(PAIR_LIST_LIMIT as i64);
    let pair_lists_fut = async {
        if !lexical_and {
            return Ok::<Vec<Vec<(Uuid, f32)>>, StrataError>(Vec::new());
        }
        // The original question plus up to three expansion rewrites: the original's own rare
        // word pairs are the most precise lexical signal when the question shares vocabulary
        // with the answering document.
        let queries: Vec<String> = std::iter::once(q_text.to_string())
            .chain(aux_queries.iter().cloned())
            .collect();
        let leaves: &[Uuid] = &all_leaves;
        let futures = queries.into_iter().map(move |q| {
            let query = q.clone();
            let leaves = leaves;
            async move {
                match tokio::time::timeout(
                    PAIR_LEXICAL_TIMEOUT,
                    lexical_pair_search(pool, owners, leaves, query.as_str(), pair_limit, filter),
                )
                .await
                {
                    Ok(Ok(rows)) => rows,
                    Ok(Err(err)) => {
                        tracing::warn!(error = %err, "pair lexical search failed; skipping it");
                        Vec::new()
                    }
                    Err(_) => {
                        tracing::warn!("pair lexical search timed out; skipping it");
                        Vec::new()
                    }
                }
            }
        });
        Ok(futures_util::future::join_all(futures).await)
    };
    // `STRATA_LEXICAL_STEM` (default off): a further, English-stemmed lexical list. Off = the
    // stemmed statement is never run and the fused input is exactly the pre-existing lists.
    let (
        dense_groups,
        lexical,
        stem,
        title,
        extra_titles,
        title_pairs,
        title_phrases,
        title_dense,
        pairs,
    ) = if lexical_stem {
        let stem_fut = async {
            if lexical_and {
                lexical_cascade_search(pool, owners, &all_leaves, q_text, limit, filter, true).await
            } else {
                lexical_stem_search(pool, owners, &all_leaves, q_text, limit, filter).await
            }
        };
        let (
            dense,
            lexical,
            stem,
            title,
            extra_titles,
            title_pairs,
            title_phrases,
            title_dense,
            pairs,
        ) = tokio::join!(
            dense_fut,
            lex_fut,
            stem_fut,
            title_fut,
            extra_title_fut,
            title_pair_fut,
            title_phrase_fut,
            title_dense_fut,
            pair_lists_fut
        );
        (
            dense?,
            lexical?,
            Some(stem?),
            title?,
            extra_titles?,
            title_pairs?,
            title_phrases?,
            title_dense?,
            pairs?,
        )
    } else {
        let (dense, lexical, title, extra_titles, title_pairs, title_phrases, title_dense, pairs) = tokio::join!(
            dense_fut,
            lex_fut,
            title_fut,
            extra_title_fut,
            title_pair_fut,
            title_phrase_fut,
            title_dense_fut,
            pair_lists_fut
        );
        (
            dense?,
            lexical?,
            None,
            title?,
            extra_titles?,
            title_pairs?,
            title_phrases?,
            title_dense?,
            pairs?,
        )
    };

    let mut group_searches: Vec<GroupSearch> = Vec::with_capacity(dense_groups.len());
    let mut paths_used: Vec<DensePath> = Vec::with_capacity(dense_groups.len());
    let mut lists: Vec<Vec<Uuid>> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    let mut all_short = true;
    for (group_lists, group) in &dense_groups {
        for list in group_lists {
            all_short &= (list.len() as i64) < limit;
            lists.push(list.iter().map(|(id, _)| *id).collect());
        }
        weights.extend(crate::expand::dense_weights(group_lists.len()));
        group_searches.push(*group);
        paths_used.push(group.path);
    }
    // How many leading `lists` are dense lists (the original question vector first, then its
    // expansion/research variants), before the lexical, title and auxiliary lists.
    let dense_list_count = lists.len();
    all_short &= (lexical.len() as i64) < limit;
    let dense_lists: Vec<&Vec<(Uuid, f32)>> =
        dense_groups.iter().flat_map(|(l, _)| l.iter()).collect();
    // the best similarity over the chunk's own model's vectors (a chunk sits in one leaf, so in
    // one group: similarities of different models never meet here)
    let mut dense_by: HashMap<Uuid, f32> = HashMap::new();
    for (id, sim) in dense_lists.iter().copied().flatten() {
        let best = dense_by.entry(*id).or_insert(*sim);
        *best = best.max(*sim);
    }
    let mut lexical_by: HashMap<Uuid, f32> = lexical.iter().copied().collect();
    lists.push(lexical.iter().map(|(id, _)| *id).collect());
    weights.push(1.0);
    // The optional third list: English-stemmed lexical. Appended last, so an off flag (None) is
    // byte-identical to the pre-existing dense + lexical fusion. A chunk found only by the stemmed
    // list still reports a lexical score (`scores.lexical`), so no row is left with no list score.
    if let Some(stem) = stem.as_ref() {
        all_short &= (stem.len() as i64) < limit;
        for (id, score) in stem {
            lexical_by.entry(*id).or_insert(*score);
        }
        lists.push(stem.iter().map(|(id, _)| *id).collect());
        weights.push(LEXICAL_STEM_WEIGHT);
    }
    // The title list: a document whose title matches the question is a strong candidate; one chunk
    // per document carries the RRF vote, and its score is reported as the lexical score when the
    // chunk has no lexical score of its own.
    if !title.is_empty() {
        all_short &= (title.len() as i64) < limit;
        for (id, score) in &title {
            lexical_by.entry(*id).or_insert(*score);
        }
        lists.push(title.iter().map(|(id, _)| *id).collect());
        weights.push(TITLE_LIST_WEIGHT);
    }
    // Auxiliary categories are each fused into ONE list (rank sum across their per-query
    // variants) so the per-list rerank quota stays deep: splitting title-dense/phrase/pair votes
    // across a dozen lists shrinks every list's quota to a handful of rows.
    for (items, weight, is_strong) in [
        (title_dense, TITLE_DENSE_WEIGHT, false),
        (extra_titles, TITLE_LIST_WEIGHT, false),
        (title_pairs, TITLE_STRONG_WEIGHT, false),
        (title_phrases, TITLE_STRONG_WEIGHT, true),
        (pairs, PAIR_LIST_WEIGHT, true),
    ] {
        let id_lists: Vec<Vec<Uuid>> = items
            .into_iter()
            .filter(|l| !l.is_empty())
            .map(|l| l.into_iter().map(|(id, _)| id).collect())
            .collect();
        if id_lists.is_empty() {
            continue;
        }
        all_short &= id_lists.iter().all(|l| (l.len() as i64) < limit);
        // The first list is the original question's own signal; weight it strongly so a rare
        // hit at rank 57 of the original pair list is not buried under multi-query common hits.
        let first_weight = if is_strong { 6.0_f32 } else { 2.0_f32 };
        let mut merged_scores: HashMap<Uuid, f32> = HashMap::new();
        for (i, list) in id_lists.iter().enumerate() {
            let w = if i == 0 { first_weight } else { 1.0 };
            for (rank, id) in list.iter().enumerate() {
                *merged_scores.entry(*id).or_insert(0.0) += w / (RRF_K + rank as f32);
            }
        }
        let mut merged: Vec<(Uuid, f32)> = merged_scores.into_iter().collect();
        merged.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (id, score) in &merged {
            lexical_by.entry(*id).or_insert(*score);
        }
        lists.push(merged.iter().map(|(id, _)| *id).collect());
        weights.push(weight);
    }
    Ok(PassResult {
        group_searches,
        paths: paths_used,
        lists,
        weights,
        dense_list_count,
        dense_by,
        lexical_by,
        all_short,
    })
}

/// Function/question words that must not anchor an adjacent-phrase title match: bigrams such as
/// "what is" or "of the" match almost every title and bury the rare entity phrases.
const PHRASE_STOPWORDS: &[&str] = &[
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "here", "how", "if", "in", "into",
    "is", "it", "its", "may", "might", "no", "not", "of", "on", "or", "our", "over", "should",
    "so", "than", "that", "the", "their", "then", "there", "these", "they", "this", "those", "to",
    "under", "was", "we", "were", "what", "when", "where", "which", "who", "whom", "whose", "why",
    "will", "with", "would", "yes",
];

/// Adjacent-word phrase queries (`'a' <-> 'b'`) for the title phrase search. Words are lowercased
/// and stripped to alphanumerics; at most 12 distinct content bigrams (both words non-stopword and
/// at least 2 characters). Stopword-filtered so a rare entity phrase like "satellite grove" is not
/// outranked by documents matching several common-word bigrams.
fn phrase_queries(text: &str) -> Vec<String> {
    let words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect();
    let mut candidates: Vec<(usize, String)> = Vec::new();
    for pair in words.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if a.len() < 2
            || b.len() < 2
            || PHRASE_STOPWORDS.contains(&a.as_str())
            || PHRASE_STOPWORDS.contains(&b.as_str())
        {
            continue;
        }
        let phrase = format!("'{a}' <-> '{b}'");
        if !candidates.iter().any(|(_, p)| *p == phrase) {
            candidates.push((a.chars().count() + b.chars().count(), phrase));
        }
    }
    // Prefer the longest content bigrams wherever they sit in the question: a long ERB question
    // puts the entity/product phrase late, and the first 12 positional bigrams were often generic
    // wording ("recent change", "default pass") that match thousands of titles.
    candidates.sort_by_key(|(len, _)| std::cmp::Reverse(*len));
    candidates.into_iter().take(12).map(|(_, p)| p).collect()
}

/// One title-dense list per embedding-model group and query vector (the question plus every
/// expansion variant: rewrites that paraphrase the question's topic find semantically matching
/// titles even when the original question's words do not). Empty lists are dropped so a database
/// with no title embeddings adds no list to the fusion.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn title_dense_lists(
    pool: &sqlx::PgPool,
    owners: Owners,
    groups: &[DenseGroup<'_>],
    limit: i64,
    filter: &ChunkFilter,
    ef_search: u32,
    overfetch_factor: i64,
    ivfflat_probes: u32,
) -> Result<Vec<Vec<(Uuid, f32)>>> {
    // Bounded concurrency (4): the 10 expansion vectors used to run one after another (~40
    // sequential transactions dominated flat-search latency), while launching all of them at once
    // exhausted the connection pool under concurrent ask traffic. Chunked `try_join_all` (not a
    // buffered stream: its closure does not satisfy the higher-ranked `Send` bound of API callers).
    let queries: Vec<(&[Uuid], &[f32])> = groups
        .iter()
        .flat_map(|g| g.q_vecs.iter().map(move |q| (g.leaves, q.as_slice())))
        .collect();
    let mut indexed: Vec<(usize, Vec<(Uuid, f32)>)> = Vec::with_capacity(queries.len());
    for (chunk_start, chunk) in queries.chunks(4).enumerate() {
        let part = futures_util::future::try_join_all(chunk.iter().enumerate().map(
            |(j, (leaves, q_vec))| {
                let i = chunk_start * 4 + j;
                async move {
                    let list = title_dense_search_ef(
                        pool,
                        owners,
                        leaves,
                        q_vec,
                        limit,
                        filter,
                        ef_search,
                        overfetch_factor,
                        ivfflat_probes,
                    )
                    .await?;
                    Ok::<_, StrataError>((i, list))
                }
            },
        ))
        .await?;
        indexed.extend(part);
    }
    indexed.sort_by_key(|(i, _)| *i);
    Ok(indexed
        .into_iter()
        .map(|(_, list)| list)
        .filter(|l| !l.is_empty())
        .collect())
}

/// The rerank budget and candidate pool of one search: `(rerank_budget, candidate_pool)`.
/// `rerank_budget` is floored at `top_k` (every returned row is reranked) and capped at
/// `MAX_CANDIDATES`. `candidate_pool` keeps the default `CANDIDATES` floor and grows with a wider
/// rerank budget, capped at `MAX_CANDIDATES`, so a wider budget also fetches deeper dense and
/// lexical lists to fuse.
pub fn search_budget(
    rerank_candidates: usize,
    top_k: usize,
    candidate_pool: usize,
) -> (usize, usize) {
    let rerank_budget = rerank_candidates.max(top_k).min(MAX_CANDIDATES);
    let candidate_pool = candidate_pool
        .max(CANDIDATES)
        .max(rerank_budget)
        .min(MAX_CANDIDATES);
    (rerank_budget, candidate_pool)
}

/// Retries of one failed rerank provider call before the batch is given up (`rerank_batched`) or
/// falls back to the lowest score (`rerank_screen`).
const RERANK_BATCH_RETRIES: usize = 1;

/// One rerank provider call with a bounded retry: a transport error or a score-count mismatch is
/// retried once, unless `stage` has no time left for it, then returned as an error.
async fn rerank_one_batch(
    inf: &InferenceHandle,
    stage: &RerankStage,
    query: &str,
    batch: &[String],
) -> Result<Vec<f32>> {
    let mut last_err: Option<StrataError> = None;
    for _ in 0..=RERANK_BATCH_RETRIES {
        match inf
            .rerank_in(stage, query.to_string(), batch.to_vec())
            .await
        {
            Ok(scores) if scores.len() == batch.len() => return Ok(scores),
            Ok(scores) => {
                last_err = Some(StrataError::Model(format!(
                    "reranker returned {} scores for {} passages",
                    scores.len(),
                    batch.len()
                )));
            }
            Err(err) => last_err = Some(err),
        }
        if stage.is_over() {
            break;
        }
    }
    Err(last_err.unwrap_or_else(|| {
        StrataError::Model("reranker returned no scores for a non-empty batch".to_string())
    }))
}

/// Scores every passage, splitting a budget wider than `RERANK_BATCH_SIZE` into bounded provider
/// calls (at most `RERANK_BATCH_CONCURRENCY` in flight, input order preserved). Each batch is
/// retried once on failure; a batch that still fails does not abort the other batches: its
/// passages receive `f32::MIN` (below every real score) and the failure count is logged. When
/// every batch fails the call returns the error, so callers keep their existing fallback (the LLM
/// final selection, dense order, or the merged order). A budget within one batch is the single
/// pre-existing `inf.rerank` call (with one retry on failure). On a registered reranker all
/// batches together have what is left of the search's time (`InferenceHandle::rerank_stage`).
pub(crate) async fn rerank_batched(
    inf: &InferenceHandle,
    query: &str,
    passages: &[String],
    concurrency: usize,
) -> Result<Vec<f32>> {
    let stage = inf.rerank_stage();
    if passages.len() <= RERANK_BATCH_SIZE {
        return rerank_one_batch(inf, &stage, query, passages).await;
    }
    let mut scores = Vec::with_capacity(passages.len());
    let wave = RERANK_BATCH_SIZE * concurrency.max(1);
    let mut failed_batches = 0usize;
    let mut first_err: Option<StrataError> = None;
    for group in passages.chunks(wave) {
        let batches: Vec<&[String]> = group.chunks(RERANK_BATCH_SIZE).collect();
        let results = futures_util::future::join_all(
            batches
                .iter()
                .map(|batch| rerank_one_batch(inf, &stage, query, batch)),
        )
        .await;
        for (batch, result) in batches.iter().zip(results) {
            match result {
                Ok(part) => scores.extend(part),
                Err(err) => {
                    failed_batches += 1;
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    scores.extend(std::iter::repeat_n(f32::MIN, batch.len()));
                }
            }
        }
    }
    if let Some(err) = first_err {
        if failed_batches == passages.chunks(RERANK_BATCH_SIZE).count() {
            return Err(err);
        }
        tracing::warn!(
            failed_batches,
            total_batches = passages.chunks(RERANK_BATCH_SIZE).count(),
            error = %err,
            "rerank batches failed after retry; keeping the other batches and scoring the failed passages last"
        );
    }
    Ok(scores)
}

/// The screening rerank result: one score per passage in input order (`f32::MIN` for a passage
/// whose batch failed after its retry), the count of failed batches and the total batches run.
pub(crate) struct ScreenRerank {
    pub(crate) scores: Vec<f32>,
    failed_batches: u32,
    total_batches: u32,
}

impl ScreenRerank {
    /// True when every screening batch failed after its retry: the result carries no usable
    /// ranking and the caller must fall back to the retrieval-order shortlist.
    fn all_failed(&self) -> bool {
        self.total_batches > 0 && self.failed_batches >= self.total_batches
    }
}

/// Scores the candidate-document screening passages: sequential provider calls of at most
/// [`SCREEN_BATCH_SIZE`] passages (input order preserved). A local rerank service serialises
/// concurrent calls and is 2–5× slower with 4–8 in flight, so one batch at a time keeps it at
/// full throughput. Each batch is retried once; a partial failure is not fatal: the failed
/// batch's documents receive `f32::MIN` (so they rank after every scored document, in retrieval
/// order) and count in `failed_batches` — a partial screen is never thrown away. Each batch is
/// its own stage; a batch that times out or fails is charged to the search's rerank budget, so a
/// failing or hanging provider cannot earn a fresh budget per batch, while a long screen that is
/// answered leaves the ranking's time alone. When EVERY batch fails the caller checks
/// [`ScreenRerank::all_failed`] and takes the retrieval-order fallback instead of treating the
/// `f32::MIN` placeholders as scores.
pub(crate) async fn rerank_screen(
    inf: &InferenceHandle,
    query: &str,
    passages: &[String],
) -> ScreenRerank {
    let mut scores = Vec::with_capacity(passages.len());
    let mut failed_batches = 0u32;
    let mut total_batches = 0u32;
    for batch in passages.chunks(SCREEN_BATCH_SIZE) {
        total_batches = total_batches.saturating_add(1);
        let mut stage = inf.screening_stage();
        match rerank_one_batch(inf, &stage, query, batch).await {
            Ok(part) => scores.extend(part),
            Err(err) => {
                stage.mark_failed();
                failed_batches = failed_batches.saturating_add(1);
                tracing::warn!(
                    error = %err,
                    failed_batches,
                    total_batches,
                    "cross-encoder screen batch failed after retry; ranking its documents last"
                );
                scores.extend(std::iter::repeat_n(f32::MIN, batch.len()));
            }
        }
    }
    ScreenRerank {
        scores,
        failed_batches,
        total_batches,
    }
}

/// The text of each document's chunk nearest the original question vector (one per document),
/// scoped to `owners`. Empty when no original vector is available or the fetch fails (callers
/// fall back to the representative chunk).
async fn fetch_nearest_chunks(
    pool: &sqlx::PgPool,
    owners: Owners,
    qvec: Option<&[f32]>,
    ids: &[Uuid],
    context: &str,
) -> HashMap<Uuid, String> {
    let Some(v) = qvec else {
        return HashMap::new();
    };
    if ids.is_empty() {
        return HashMap::new();
    }
    match crate::db::search::fetch_document_chunks_by_similarity(pool, owners, ids, v, 1).await {
        Ok(rows) => {
            let mut m: HashMap<Uuid, String> = HashMap::new();
            for (doc_id, text) in rows {
                m.entry(doc_id).or_insert(text);
            }
            m
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "{} chunk fetch failed; using the representative chunk",
                context
            );
            HashMap::new()
        }
    }
}

/// Every chunk of each document in `doc_ids`, bounded at [`DOC_RERANK_MAX_CHUNKS`] chunks per
/// document (in the fetch order: document id, `ord`), for representative-chunk selection over the
/// whole document (F3). Owner-scoped like [`fetch_nearest_chunks`]; fail-soft (empty on error, so
/// the caller keeps the candidate-chunk representative).
async fn fetch_document_chunks_bounded(
    pool: &sqlx::PgPool,
    owners: Owners,
    doc_ids: &[Uuid],
) -> HashMap<Uuid, Vec<ChunkText>> {
    if doc_ids.is_empty() {
        return HashMap::new();
    }
    match crate::db::search::fetch_document_chunks(pool, owners, doc_ids).await {
        Ok(rows) => {
            let mut out: HashMap<Uuid, Vec<ChunkText>> = HashMap::new();
            for chunk in rows {
                let list = out.entry(chunk.document_id).or_default();
                if list.len() < DOC_RERANK_MAX_CHUNKS {
                    list.push(chunk);
                }
            }
            out
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "representative chunk fetch failed; using the fetched candidate chunks"
            );
            HashMap::new()
        }
    }
}

/// Orders one document's candidate chunks for the per-document cap and returns the chunk ids.
/// Without document-level rerank, by fused position (the pre-existing choice). With
/// `prefer_dense` (document-level rerank), a chunk with a dense similarity comes first, highest
/// similarity first, and chunks without one follow in fused order. A document's representative
/// chunk is then its most query-similar chunk rather than whichever chunk happened to fuse
/// first — with `max_chunks_per_document: 1` a summary or title chunk that entered through a
/// cheaper list would otherwise hide the chunk that actually answers.
fn order_doc_chunks(
    chunks: &[(usize, Uuid)],
    dense_by: &HashMap<Uuid, f32>,
    prefer_dense: bool,
) -> Vec<Uuid> {
    let mut ordered = chunks.to_vec();
    if prefer_dense {
        ordered.sort_by(|(fa, ia), (fb, ib)| {
            let da = dense_by.get(ia).copied();
            let db = dense_by.get(ib).copied();
            match (da, db) {
                (Some(x), Some(y)) => y
                    .total_cmp(&x)
                    .then_with(|| fa.cmp(fb))
                    .then_with(|| ia.cmp(ib)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => fa.cmp(fb).then_with(|| ia.cmp(ib)),
            }
        });
    } else {
        ordered.sort_unstable();
    }
    ordered.into_iter().map(|(_, id)| id).collect()
}

/// Keeps candidates whose cross-encoder rerank score is at least `min` (0.0 = no cutoff: every
/// candidate is kept, exactly as before). A candidate without a rerank score (the un-reranked
/// tail) is dropped when a cutoff is set: it is not known to be relevant.
fn retain_min_rerank(candidates: Vec<ScoredChunk>, min: f32) -> Vec<ScoredChunk> {
    if min <= 0.0 {
        return candidates;
    }
    candidates
        .into_iter()
        .filter(|c| c.scores.rerank.is_some_and(|s| s >= min))
        .collect()
}

/// `precedence::apply` (which cuts to `top_k` itself, so the near-duplicate dedup only counts
/// tenant hits that are kept) when there is a precedence and at least one platform row; else
/// `hits` cut to `top_k` (a tenant-only search keeps exactly its pre-platform order).
fn apply_precedence(
    mut hits: Vec<ScoredChunk>,
    prec: Option<&Precedence>,
    top_k: usize,
) -> Vec<ScoredChunk> {
    match prec {
        Some(p) if hits.iter().any(|h| h.layer == Layer::Platform) => {
            precedence::apply(hits, &p.opts, top_k)
        }
        _ => {
            hits.truncate(top_k);
            hits
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::InferenceHandle;
    use uuid::Uuid;

    fn id(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    #[test]
    fn rrf_sums_reciprocal_ranks() {
        let fused = rrf(&[vec![id(1), id(2)], vec![id(2), id(3)]], 60.0);
        let ids: Vec<Uuid> = fused.iter().map(|(i, _)| *i).collect();
        assert_eq!(ids, vec![id(2), id(1), id(3)]);
        assert!((fused[0].1 - (1.0 / 62.0 + 1.0 / 61.0)).abs() < 1e-7);
        assert!((fused[1].1 - 1.0 / 61.0).abs() < 1e-7);
        assert!((fused[2].1 - 1.0 / 62.0).abs() < 1e-7);
    }

    #[test]
    fn best_rank_by_chunk_keeps_the_lowest_rank_and_its_list() {
        let lists = vec![vec![id(1), id(2), id(3)], vec![id(3), id(4)]];
        let best = best_rank_by_chunk(&lists);
        assert_eq!(best.get(&id(1)), Some(&(0, 0)));
        assert_eq!(best.get(&id(3)), Some(&(0, 1)));
        assert_eq!(best.get(&id(2)), Some(&(1, 0)));
        assert_eq!(best.get(&id(4)), Some(&(1, 1)));
    }

    #[test]
    fn min_rank_docs_orders_by_best_list_rank_not_similarity() {
        // Doc 1's chunk has the highest dense similarity but only rank 2 in its list; doc 2 is
        // rank 0 of the second list. The best-rank order puts doc 2 first.
        let candidates = vec![
            scored_chunk(1, 11, Some(0.99)),
            scored_chunk(2, 21, Some(0.10)),
            scored_chunk(3, 31, Some(0.50)),
        ];
        let lists = vec![vec![id(31), id(32), id(11)], vec![id(21), id(11)]];
        let docs = min_rank_docs(&candidates, &lists, 3);
        assert_eq!(docs, vec![id(3), id(2), id(1)]);
        // A limit caps the result and a chunk missing from every list sorts last.
        let candidates = vec![
            scored_chunk(1, 11, Some(0.9)),
            scored_chunk(9, 91, Some(0.8)),
        ];
        let lists = vec![vec![id(11)]];
        assert_eq!(min_rank_docs(&candidates, &lists, 2), vec![id(1), id(9)]);
        assert_eq!(min_rank_docs(&candidates, &lists, 1), vec![id(1)]);
    }

    #[test]
    fn rrf_ties_keep_first_appearance() {
        // a and b: 1/61 + 1/62 each, exactly equal → a (seen first) wins
        let fused = rrf(&[vec![id(1), id(2)], vec![id(2), id(1)]], 60.0);
        assert_eq!(fused[0].0, id(1));
        assert_eq!(fused[1].0, id(2));
        assert_eq!(fused[0].1, fused[1].1);
    }

    #[test]
    fn rrf_item_in_one_list_only() {
        // a = 1/61 (list 0 rank 1), c = 1/61 (list 1 rank 1), b = 1/62: a before c by first appearance
        let fused = rrf(&[vec![id(1), id(2)], vec![id(3)]], 60.0);
        let ids: Vec<Uuid> = fused.iter().map(|(i, _)| *i).collect();
        assert_eq!(ids, vec![id(1), id(3), id(2)]);
    }

    #[test]
    fn rrf_weighted_scales_each_list() {
        // id 2 is rank 1 in a weight-2 list: 2/61 beats id 1's 1/61 + 1/62
        let fused = rrf_weighted(&[vec![id(2)], vec![id(1), id(2)]], &[2.0, 1.0], 60.0)
            .expect("one weight per list");
        assert_eq!(fused[0].0, id(2));
        assert!((fused[0].1 - (2.0 / 61.0 + 1.0 / 62.0)).abs() < 1e-7);
        assert!((fused[1].1 - 1.0 / 61.0).abs() < 1e-7);
        // unit weights are exactly `rrf`
        let lists = [vec![id(1), id(2)], vec![id(2), id(3)]];
        assert_eq!(
            rrf_weighted(&lists, &[1.0, 1.0], 60.0).expect("one weight per list"),
            rrf(&lists, 60.0)
        );
    }

    /// A short weight slice used to fuse the missing list at an unintended 1.0 in a release build
    /// (only `debug_assert!` guarded it). It is now a visible error in every build.
    #[test]
    fn rrf_weighted_rejects_a_mismatched_weight_slice() {
        let lists = [vec![id(1)], vec![id(2)]];
        let short = rrf_weighted(&lists, &[1.0], 60.0);
        assert!(
            matches!(&short, Err(StrataError::InvalidInput(_))),
            "a missing weight must not silently fuse at 1.0: {short:?}"
        );
        assert!(
            matches!(
                rrf_weighted(&lists, &[1.0, 1.0, 1.0], 60.0),
                Err(StrataError::InvalidInput(_))
            ),
            "an extra weight is not a weight per list either"
        );
    }

    #[test]
    fn rrf_of_nothing_is_empty() {
        assert!(rrf(&[], 60.0).is_empty());
        assert!(rrf(&[vec![], vec![]], 60.0).is_empty());
    }

    #[test]
    fn search_budget_keeps_the_default_pool_and_widens_with_the_rerank_budget() {
        // A default budget keeps today's 50-candidate pool and 20 rerank calls.
        assert_eq!(search_budget(20, 10, CANDIDATES), (20, CANDIDATES));
        // top_k floors the rerank budget and never shrinks the candidate pool.
        assert_eq!(search_budget(4, 10, CANDIDATES), (10, CANDIDATES));
        // A wider budget widens the pool to match it, bounded at MAX_CANDIDATES.
        assert_eq!(search_budget(100, 10, CANDIDATES), (100, 100));
        assert_eq!(search_budget(500, 10, CANDIDATES), (500, 500));
        assert_eq!(
            search_budget(MAX_CANDIDATES + 1, 10, CANDIDATES),
            (MAX_CANDIDATES, MAX_CANDIDATES)
        );
        // A request may widen the candidate pool independently of the rerank budget.
        assert_eq!(search_budget(100, 10, 800), (100, 800));
    }

    /// The eval entry point keeps its previous contract: an empty leaf scope is an `Ok` empty
    /// result, not an error. `src/eval.rs` and `src/tenant_eval.rs` pass their tree's `all_leaves`
    /// here, and a tree with no leaves must measure as zero hits. No SQL runs, so the lazy pool is
    /// never used. (`search_groups_ef`, which the engine guards, still errors for a supplied empty
    /// group — see `search_groups_with_no_groups_is_still_a_no_op`.)
    #[tokio::test]
    async fn search_leaves_with_no_leaves_is_ok_empty() {
        // a lazy pool to a port nobody listens on: any query would error
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect_lazy("postgres://nobody:nothing@127.0.0.1:1/none")
            .unwrap();
        let inf = InferenceHandle::fake();
        let (hits, timings) = search_leaves(
            &pool,
            Tenant::new(Uuid::from_u128(1)).unwrap(),
            &inf,
            &[],
            &[vec![0.0; 4]],
            "anything",
            8,
            8,
            &ChunkFilter::default(),
            false,
        )
        .await
        .expect("an empty leaf scope is Ok(empty), the eval contract");
        assert!(hits.is_empty(), "nothing to search is nothing found");
        assert_eq!(timings.passes, 0, "no pass ran, and no SQL was issued");
    }

    /// Nothing requested at all stays a no-op: only a *supplied* group set that is entirely
    /// unsearchable is an error.
    #[tokio::test]
    async fn search_groups_with_no_groups_is_still_a_no_op() {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect_lazy("postgres://nobody:nothing@127.0.0.1:1/none")
            .unwrap();
        let inf = InferenceHandle::fake();
        let (hits, timings, searches) = search_groups_ef(
            &pool,
            Tenant::new(Uuid::from_u128(1)).unwrap().into(),
            &inf,
            &[],
            "anything",
            8,
            8,
            1,
            &ChunkFilter::default(),
            DEFAULT_EF_SEARCH,
            DEFAULT_EXACT_SCAN_MAX_CHUNKS,
            false,
            None,
            0,
        )
        .await
        .expect("no groups is a no-op");
        assert!(hits.is_empty());
        assert!(searches.is_empty());
        assert_eq!(timings.passes, 0);
    }

    #[test]
    fn phrase_queries_drops_stopword_bigrams() {
        let phrases = phrase_queries(
            "What was the high-percentile latency concern reported after a smoke test for Satellite Grove?",
        );
        assert!(phrases.contains(&"'satellite' <-> 'grove'".to_string()));
        assert!(phrases.contains(&"'smoke' <-> 'test'".to_string()));
        assert!(
            !phrases
                .iter()
                .any(|p| p.contains("'the'") || p.contains("'was'"))
        );
    }

    fn scored_chunk(doc: u128, chunk: u128, score: Option<f32>) -> ScoredChunk {
        ScoredChunk {
            chunk: ChunkText {
                chunk_id: id(chunk),
                document_id: id(doc),
                store_id: id(9),
                owner: id(10),
                ord: 0,
                text: format!("chunk {chunk}"),
                page_start: None,
                page_end: None,
                source: "test".to_string(),
                title: None,
                source_id: None,
                source_run: None,
                metadata: serde_json::Map::new(),
                topic_keys: Vec::new(),
            },
            scores: Scores {
                dense: None,
                lexical: None,
                rerank: score,
            },
            layer: Layer::Tenant,
        }
    }

    #[test]
    fn rerank_passage_prepends_a_non_blank_title_only() {
        assert_eq!(
            rerank_passage(Some(" Doc title "), "body"),
            "Doc title\nbody"
        );
        assert_eq!(rerank_passage(Some("   "), "body"), "body");
        assert_eq!(rerank_passage(None, "body"), "body");
    }

    #[test]
    fn screen_passage_body_prefers_the_nearest_chunk_and_falls_back_to_the_representative() {
        assert_eq!(screen_passage_body(Some("nearest"), "rep"), "nearest");
        assert_eq!(screen_passage_body(Some("   "), "rep"), "rep");
        assert_eq!(screen_passage_body(None, "rep"), "rep");
    }

    #[test]
    fn deep_band_docs_takes_the_order_after_the_screen_window() {
        let order: Vec<Uuid> = (1u128..=10).map(id).collect();
        assert_eq!(deep_band_docs(&order, 4, 3), &order[4..7]);
        // The band is capped by the end of the order.
        assert_eq!(deep_band_docs(&order, 8, 5), &order[8..10]);
        // Off, or a window that already reaches the end, gives an empty band.
        assert!(deep_band_docs(&order, 4, 0).is_empty());
        assert!(deep_band_docs(&order, 10, 3).is_empty());
        assert!(deep_band_docs(&order, 12, 3).is_empty());
        assert!(deep_band_docs(&[], 0, 3).is_empty());
    }

    #[test]
    fn document_ranked_selection_orders_documents_by_best_chunk() {
        // Chunk order: A's best 0.9, B 0.8, C 0.7, A's other 0.5 (not sorted by doc).
        let hits = vec![
            scored_chunk(1, 11, Some(0.9)),
            scored_chunk(2, 21, Some(0.8)),
            scored_chunk(3, 31, Some(0.7)),
            scored_chunk(1, 12, Some(0.5)),
        ];
        let out = select_document_ranked(hits, 2, 1, false);
        let ids: Vec<Uuid> = out.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(ids, vec![id(11), id(21)]);
    }

    #[test]
    fn document_ranked_selection_lifts_a_document_whose_other_chunk_scores_higher() {
        // X's first chunk scored 0.6; a later refinement pass scored X's second chunk 0.95.
        // Ordering by document best score puts X (0.95) ahead of Y (0.7).
        let hits = vec![
            scored_chunk(2, 21, Some(0.7)),
            scored_chunk(1, 11, Some(0.6)),
            scored_chunk(1, 12, Some(0.95)),
        ];
        let out = select_document_ranked(hits, 2, 1, false);
        let ids: Vec<Uuid> = out.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(ids, vec![id(12), id(21)]);
    }

    #[test]
    fn document_ranked_selection_honours_the_per_document_chunk_cap() {
        let hits = vec![
            scored_chunk(1, 11, Some(0.9)),
            scored_chunk(1, 12, Some(0.8)),
            scored_chunk(2, 21, Some(0.7)),
        ];
        let capped = select_document_ranked(hits.clone(), 3, 1, false);
        let ids: Vec<Uuid> = capped.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(ids, vec![id(11), id(21)]);
        // 0 = no cap: the second chunk of doc 1 comes before doc 2's chunk.
        let uncapped = select_document_ranked(hits, 3, 0, false);
        let ids: Vec<Uuid> = uncapped.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(ids, vec![id(11), id(12), id(21)]);
    }

    #[test]
    fn document_ranked_selection_keeps_unscored_chunks_after_scored_ones() {
        let hits = vec![
            scored_chunk(1, 11, Some(0.4)),
            scored_chunk(2, 21, None),
            scored_chunk(3, 31, Some(0.6)),
        ];
        let out = select_document_ranked(hits, 3, 1, false);
        let ids: Vec<Uuid> = out.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(ids, vec![id(31), id(11), id(21)]);
    }

    #[test]
    fn select_document_ranked_preserves_ce_order() {
        // F5: with `llm_final_ce` the input order IS the cross-encoder document ranking; the
        // chunk-rerank score must not re-sort it, while `top_k` and the per-document cap still
        // apply. Here CE ranks doc 1 before doc 2 although doc 2's chunk scored higher.
        let hits = vec![
            scored_chunk(1, 11, Some(0.2)),
            scored_chunk(2, 21, Some(0.95)),
            scored_chunk(1, 12, Some(0.1)),
        ];
        let kept = select_document_ranked(hits.clone(), 3, 1, true);
        let ids: Vec<Uuid> = kept.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(
            ids,
            vec![id(11), id(21)],
            "CE order kept, per-doc cap applied"
        );
        // Off: the pre-existing chunk-rerank document order (doc 2's 0.95 first).
        let sorted = select_document_ranked(hits, 3, 1, false);
        let ids: Vec<Uuid> = sorted.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(ids, vec![id(21), id(11)]);
    }

    #[test]
    fn doc_rerank_reorder_keeps_chosen_doc_order_with_preserve_order() {
        // A: simulate candidates after `doc_rerank_refine`, which ends with a rerank-score sort
        // (doc 2 first, 0.95) and adds refined chunks per document. With `preserve_order`
        // (final CE, no skip_final) the chosen_doc_ids order (doc 1, doc 2) must win, keeping
        // the per-document cap.
        let candidates = vec![
            scored_chunk(2, 21, Some(0.95)),
            scored_chunk(1, 12, Some(0.8)),
            scored_chunk(1, 11, Some(0.2)),
            scored_chunk(2, 22, Some(0.9)),
        ];
        let ordered = order_candidates_by_docs(candidates, &[id(1), id(2)]);
        let kept = select_document_ranked(ordered, 3, 1, true);
        let ids: Vec<Uuid> = kept.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(
            ids,
            vec![id(12), id(21)],
            "chosen doc order kept, per-doc cap applied"
        );
        // Without preserve_order the rerank score sorts doc 2 first as before.
        let sorted = select_document_ranked(
            order_candidates_by_docs(
                vec![
                    scored_chunk(2, 21, Some(0.95)),
                    scored_chunk(1, 12, Some(0.8)),
                ],
                &[id(1), id(2)],
            ),
            3,
            1,
            false,
        );
        let ids: Vec<Uuid> = sorted.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(ids, vec![id(21), id(12)]);
    }

    #[test]
    fn apply_rep_chunks_returns_the_full_document_representative_chunk() {
        // B: doc 1's three fetched candidate chunks (<=3) do not include the representative
        // chunk 105 chosen over all 8 chunks of the document. The returned first chunk of doc 1
        // must become chunk 105; order and scores stay unchanged and doc 2 is untouched.
        let candidates = vec![
            scored_chunk(1, 11, Some(0.9)),
            scored_chunk(1, 12, Some(0.8)),
            scored_chunk(1, 13, Some(0.7)),
            scored_chunk(2, 21, Some(0.6)),
        ];
        let mut rep_chunks = HashMap::new();
        rep_chunks.insert(id(1), scored_chunk(1, 105, Some(0.1)).chunk);
        let selected = select_document_ranked(candidates, 2, 1, false);
        assert_eq!(selected[0].chunk.chunk_id, id(11), "precondition");
        let out = apply_rep_chunks(selected, &rep_chunks);
        assert_eq!(out[0].chunk.chunk_id, id(105));
        assert_eq!(out[0].chunk.document_id, id(1));
        assert_eq!(out[0].scores.rerank, Some(0.9), "score kept");
        assert_eq!(out[1].chunk.chunk_id, id(21));
        // No rep_chunks entry: unchanged.
        let unchanged = apply_rep_chunks(out.clone(), &HashMap::new());
        let ids: Vec<Uuid> = unchanged.iter().map(|c| c.chunk.chunk_id).collect();
        let expected: Vec<Uuid> = out.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(ids, expected);
    }

    #[test]
    fn backfill_skips_phantom_shortlist_ids_and_fills_top_k() {
        // D: doc 99 is named by the shortlist order (built from the full retrieval-list map) but
        // has no fetched candidate chunk. Pushing it would consume a top_k slot that chosen_docs
        // later filters out, leaving fewer than top_k results.
        let candidates = vec![
            scored_chunk(1, 11, Some(0.9)),
            scored_chunk(2, 21, Some(0.8)),
            scored_chunk(3, 31, Some(0.7)),
        ];
        let mut chosen = vec![id(1)];
        backfill_chosen_docs(
            &mut chosen,
            &candidates,
            &[],
            &[],
            &[id(99), id(2), id(3)],
            3,
        );
        assert_eq!(chosen, vec![id(1), id(2), id(3)]);
        // Top_k 2 with only the phantom in the shortlist: the candidate fill loop still reaches
        // top_k.
        let mut chosen = vec![id(1)];
        backfill_chosen_docs(&mut chosen, &candidates[..2], &[], &[], &[id(99)], 2);
        assert_eq!(chosen, vec![id(1), id(2)]);
    }

    #[test]
    fn order_doc_chunks_prefers_dense_similarity_only_when_requested() {
        let mut dense = HashMap::new();
        dense.insert(id(21), 0.80);
        dense.insert(id(11), 0.70);
        // (fused_pos, chunk id): chunk 11 fused first, chunk 21 second, chunk 31 third (no dense).
        let chunks = vec![(0usize, id(11)), (5usize, id(21)), (2usize, id(31))];
        assert_eq!(
            order_doc_chunks(&chunks, &dense, false),
            vec![id(11), id(31), id(21)],
            "off: fused order unchanged"
        );
        assert_eq!(
            order_doc_chunks(&chunks, &dense, true),
            vec![id(21), id(11), id(31)],
            "on: highest dense similarity first, chunks without one last"
        );
        // Equal dense scores fall back to fused position; no dense scores keep fused order.
        let mut tie = HashMap::new();
        tie.insert(id(11), 0.5);
        tie.insert(id(21), 0.5);
        assert_eq!(
            order_doc_chunks(&[(3, id(21)), (1, id(11))], &tie, true),
            vec![id(11), id(21)]
        );
        assert_eq!(
            order_doc_chunks(&[(3, id(21)), (1, id(11))], &HashMap::new(), true),
            vec![id(11), id(21)]
        );
    }

    #[test]
    fn retain_min_rerank_zero_keeps_everything_and_drops_below_the_cutoff() {
        let candidates = vec![
            scored_chunk(1, 1, Some(0.9)),
            scored_chunk(2, 2, Some(0.8)),
            scored_chunk(3, 3, Some(0.5)),
            scored_chunk(4, 4, None),
        ];
        let kept = retain_min_rerank(candidates.clone(), 0.0);
        assert_eq!(kept.len(), 4, "0.0 is no cutoff: unchanged");
        let kept = retain_min_rerank(candidates.clone(), 0.8);
        let ids: Vec<Uuid> = kept.iter().map(|c| c.chunk.chunk_id).collect();
        assert_eq!(
            ids,
            vec![id(1), id(2)],
            "the value equal to the cutoff is kept"
        );
        assert!(retain_min_rerank(candidates, 0.95).is_empty());
    }

    #[test]
    fn refine_doc_ids_takes_retrieval_order_heads_and_rerank_heads() {
        // Retrieval order: doc 1 found through a weak summary chunk, doc 2, doc 3, doc 4.
        let retrieval = vec![id(1), id(2), id(3), id(4)];
        // Rerank order: doc 2 (0.9), doc 3 (0.8), doc 5 (0.7).
        let ranked = vec![(id(2), 0.9), (id(3), 0.8), (id(5), 0.7)];
        let picked = refine_doc_ids(&retrieval, &ranked, 2);
        // retrieval head: 1, 2; rerank head (top 2): 2, 3; doc 1 stays despite not being a rerank
        // winner, and duplicate doc 2 is not repeated.
        assert_eq!(picked, vec![id(1), id(2), id(3)]);
        assert_eq!(refine_doc_ids(&retrieval, &ranked, 0), Vec::<Uuid>::new());
    }
}

#[cfg(test)]
mod llm_snippet_tests {
    use super::*;

    fn id(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    #[test]
    fn evidence_snippet_finds_the_question_terms_deep_in_a_long_chunk() {
        let text = format!(
            "{} the default kernel stability threshold is 0.92 (fraction of microbench runs that must pass) and the machine steps down from the safest numeric mode {}",
            "intro filler words ".repeat(20),
            "trailing unrelated material ".repeat(20)
        );
        let snippet = evidence_snippet(
            &text,
            "what default pass rate steps down from the safest numeric mode",
            180,
        );
        assert!(snippet.contains("0.92"), "{snippet}");
        assert!(
            snippet.chars().count() <= 184,
            "{}",
            snippet.chars().count()
        );
    }

    #[test]
    fn evidence_snippet_keeps_short_text_whole_and_bounds_long_text() {
        assert_eq!(evidence_snippet("hello world", "hello", 50), "hello world");
        let long = "word ".repeat(100);
        let snippet = evidence_snippet(&long, "nothing matches here xyz", 40);
        assert!(snippet.chars().count() <= 42, "{}", snippet.chars().count());
    }

    #[test]
    fn selector_title_collapses_whitespace_and_caps_long_titles() {
        assert_eq!(selector_title(Some("  a\n  b  "), 20), "a b");
        assert_eq!(selector_title(None, 20), "");
        let long = "word ".repeat(100);
        let capped = selector_title(Some(&long), 20);
        assert_eq!(capped.chars().count(), 21);
        assert!(capped.ends_with('…'));
        assert!(selector_title(Some("short"), 20) == "short");
    }

    #[test]
    fn llm_candidate_batches_keep_the_screen_and_full_excerpts() {
        let c = LlmCandidate {
            doc_id: Uuid::nil(),
            title: "Doc".to_string(),
            source: "gmail".to_string(),
            metadata: serde_json::Map::new(),
            screen: "t".repeat(10),
            full: "t".repeat(20),
            ce: "t".repeat(20),
            rep_ce: "t".repeat(20),
        };
        assert!(c.screen.chars().count() <= LLM_RERANK_SCREEN_CHARS);
        assert!(c.full.chars().count() <= LLM_RERANK_SNIPPET_CHARS);
    }

    #[test]
    fn final_selection_docs_keep_every_pick_when_the_cap_allows() {
        let docs: Vec<LlmCandidate> = (0..160u128)
            .map(|i| LlmCandidate {
                doc_id: Uuid::from_u128(i + 1),
                title: format!("t{i}"),
                source: String::new(),
                metadata: serde_json::Map::new(),
                screen: format!("s{i}"),
                full: format!("f{i}"),
                ce: format!("c{i}"),
                rep_ce: format!("r{i}"),
            })
            .collect();
        let picked: Vec<Uuid> = docs.iter().map(|d| d.doc_id).collect();
        // A 3,000-document shortlist screens in 8 batches of 400 x 20 = 160 picks. The old 120
        // cap silently dropped the last two batches' picks before the final selection.
        assert_eq!(final_selection_docs(&docs, &picked, 0, 120).len(), 120);
        let all = final_selection_docs(&docs, &picked, 0, 200);
        assert_eq!(all.len(), 160);
        assert_eq!(all[159].0, picked[159]);
        assert_eq!(all[159].1, "f159");
        // 0 = no cap.
        assert_eq!(final_selection_docs(&docs, &picked, 0, 0).len(), 160);
        // Unknown ids are skipped; order is the screening order.
        let mut with_unknown = picked.clone();
        with_unknown.insert(0, Uuid::from_u128(999));
        let out = final_selection_docs(&docs, &with_unknown, 0, 200);
        assert_eq!(out.len(), 160);
        assert_eq!(out[0].0, picked[0]);
        // Head union: the first `head_slots` documents of the screen order lead (reserved before
        // picks can fill the cap), then the picks that are not already head documents.
        let one_pick = vec![docs[5].doc_id];
        let union = final_selection_docs(&docs, &one_pick, 3, 200);
        assert_eq!(
            union.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![
                docs[0].doc_id,
                docs[1].doc_id,
                docs[2].doc_id,
                docs[5].doc_id
            ]
        );
        assert_eq!(union[0].1, "f0");
        assert_eq!(union[3].1, "f5");
        let capped_union = final_selection_docs(&docs, &one_pick, 3, 2);
        assert_eq!(capped_union.len(), 2);
        assert_eq!(capped_union[0].0, docs[0].doc_id);
        assert_eq!(capped_union[1].0, docs[1].doc_id);
    }

    #[test]
    fn final_selection_docs_reserves_head_slots_before_picks_overflow_the_cap() {
        let docs: Vec<LlmCandidate> = (0..20u128)
            .map(|i| LlmCandidate {
                doc_id: Uuid::from_u128(i + 1),
                title: format!("t{i}"),
                source: String::new(),
                metadata: serde_json::Map::new(),
                screen: format!("s{i}"),
                full: format!("f{i}"),
                ce: format!("c{i}"),
                rep_ce: format!("r{i}"),
            })
            .collect();
        // Picks alone exceed the cap: the 4 head documents still fill 4 of 5 slots.
        let picked: Vec<Uuid> = docs.iter().map(|d| d.doc_id).collect();
        let out = final_selection_docs(&docs, &picked, 4, 5);
        assert_eq!(
            out.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![
                docs[0].doc_id,
                docs[1].doc_id,
                docs[2].doc_id,
                docs[3].doc_id,
                docs[4].doc_id,
            ],
            "4 head slots are reserved, the remaining slot takes the first pick not in the head"
        );
        // Default head_slots 0: picks fill the cap in screening order, unchanged.
        let out = final_selection_docs(&docs, &picked, 0, 3);
        assert_eq!(
            out.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            picked[..3].to_vec()
        );
        // Exact fit: head_slots + distinct picks == cap keeps every head document and every pick.
        let picks = vec![docs[2].doc_id, docs[5].doc_id, docs[7].doc_id];
        let out = final_selection_docs(&docs, &picks, 2, 5);
        assert_eq!(
            out.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![
                docs[0].doc_id,
                docs[1].doc_id,
                docs[2].doc_id,
                docs[5].doc_id,
                docs[7].doc_id,
            ]
        );
        // head_slots larger than the cap: the cap clamps to the first head documents.
        let out = final_selection_docs(&docs, &picks, 10, 3);
        assert_eq!(
            out.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![docs[0].doc_id, docs[1].doc_id, docs[2].doc_id]
        );
        // A pick that is also a head document is deduplicated (one entry, head position).
        let out = final_selection_docs(&docs, &[docs[0].doc_id], 2, 10);
        assert_eq!(
            out.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![docs[0].doc_id, docs[1].doc_id]
        );
    }

    #[test]
    fn screen_and_inclusive_final_prompts_state_their_pick_cap() {
        let p = llm_screen_prompt(30);
        assert!(p.contains("List up to 30 document numbers"));
        assert!(p.contains("most relevant first"));
        assert!(p.contains("when unsure, include it"));
        let p = llm_rerank_inclusive_prompt(30);
        assert!(p.contains("include at most 30"));
        assert!(p.contains("when unsure, include it"));
        assert!(llm_rerank_prompt(30).contains("include at most 30"));
    }

    fn chunk_text(doc: u128, chunk: u128, ord: i32, text: &str) -> ChunkText {
        ChunkText {
            chunk_id: id(chunk),
            document_id: id(doc),
            store_id: id(9),
            owner: id(10),
            ord,
            text: text.to_string(),
            page_start: None,
            page_end: None,
            source: "test".to_string(),
            title: None,
            source_id: None,
            source_run: None,
            metadata: serde_json::Map::new(),
            topic_keys: Vec::new(),
        }
    }

    #[test]
    fn pick_representative_chunk_finds_the_answer_in_chunk_five_of_eight() {
        // F3: the representative chunk is chosen over ALL of the document's chunks; the candidate
        // fetch kept at most 3 chunks, so the old choice never saw chunk 5 of 8.
        let terms = question_terms("what is the retry backoff limit");
        let chunks: Vec<ChunkText> = (0..8)
            .map(|ord| {
                let text = if ord == 5 {
                    "the retry backoff limit is 2500 ms".to_string()
                } else {
                    format!("unrelated chunk {ord}")
                };
                chunk_text(1, 100 + ord as u128, ord, &text)
            })
            .collect();
        let rare = HashSet::new();
        let picked = pick_representative_chunk(&chunks, &terms, &rare, false, &HashMap::new())
            .expect("a representative");
        assert_eq!(picked.chunk_id, id(105), "chunk 5 of 8 (ord 5)");
        // Equal term overlap breaks by dense similarity (when known), then by chunk order.
        let dense: HashMap<Uuid, f32> = HashMap::from([(id(100), 0.9), (id(101), 0.2)]);
        let tied: Vec<ChunkText> = (0..2)
            .map(|ord| chunk_text(1, 100 + ord as u128, ord, "retry backoff"))
            .collect();
        assert_eq!(
            pick_representative_chunk(&tied, &terms, &rare, false, &dense)
                .expect("a representative")
                .chunk_id,
            id(100)
        );
        assert!(pick_representative_chunk(&[], &terms, &rare, false, &dense).is_none());
    }

    #[test]
    fn pick_representative_chunk_rare_chunk_prefers_the_rare_term_chunk() {
        // 8 chunks: ord 2 carries more generic question-term overlap (retry + policy), ord 5
        // carries the question's rare identifier (acmepay_2024). Off keeps the old representative;
        // on ranks the rare-term overlap first.
        let question = "What is the retry policy for AcmePay_2024?";
        let terms = question_terms(question);
        let rare = question_rare_terms(question);
        assert!(rare.contains("acmepay_2024"), "{rare:?}");
        let chunks: Vec<ChunkText> = (0..8)
            .map(|ord| {
                let text = match ord {
                    2 => "the retry policy settings are described here".to_string(),
                    5 => "the acmepay_2024 credential rotation is 90 days".to_string(),
                    _ => format!("unrelated chunk {ord}"),
                };
                chunk_text(1, 100 + ord as u128, ord, &text)
            })
            .collect();
        let dense = HashMap::new();
        let off = pick_representative_chunk(&chunks, &terms, &rare, false, &dense)
            .expect("a representative");
        assert_eq!(
            off.chunk_id,
            id(102),
            "flag off keeps the generic-overlap chunk"
        );
        let on = pick_representative_chunk(&chunks, &terms, &rare, true, &dense)
            .expect("a representative");
        assert_eq!(on.chunk_id, id(105), "flag on picks the rare-term chunk");
    }

    #[test]
    fn question_rare_terms_extracts_quotes_identifiers_and_capitals() {
        let rare =
            question_rare_terms("What is \"Project Atlas\" cost for Q3 and RETRY_MAX in AcmePay?");
        for term in ["project atlas", "q3", "retry_max", "acmepay"] {
            assert!(rare.contains(term), "{term} missing from {rare:?}");
        }
        // A capitalised first word is not mid-sentence; stopwords are excluded.
        let rare = question_rare_terms("What is the value?");
        assert!(rare.is_empty(), "{rare:?}");
    }

    #[test]
    fn specificity_rank_moves_specific_doc_above_near_duplicate() {
        let question = "What is the retry_backoff_ms value for AcmePay?";
        let near_dup = SpecificityDoc {
            title: "general settings".to_string(),
            text: "general settings\nsettings\nthe value is described in this document".to_string(),
            chunks: vec!["the value is described in this document".to_string()],
        };
        let specific = SpecificityDoc {
            title: "retry_backoff_ms settings".to_string(),
            text: "retry_backoff_ms settings\nservice\nthe retry_backoff_ms value is 2500 for acmepay systems".to_string(),
            chunks: vec!["the retry_backoff_ms value is 2500 for acmepay systems".to_string()],
        };
        let docs = [near_dup, specific];
        let ce = [0.80_f32, 0.78_f32];
        let off = rank_ce_documents(&ce, question, &docs, 0.0);
        assert_eq!(off.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(off[0].1, 0.80);
        assert_eq!(off[1].1, 0.78);
        let on = rank_ce_documents(&ce, question, &docs, 0.5);
        assert_eq!(on.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![1, 0]);
        assert!(on[0].1 > on[1].1);
        assert!(on[0].1 > 0.78);
    }

    #[test]
    fn specificity_n1_no_terms_and_zero_max_normalisation() {
        // Empty/stopword-only question: no terms, all scores zero, normalisation has no division.
        let doc = SpecificityDoc {
            title: "guide".to_string(),
            text: "guide\nretry".to_string(),
            chunks: vec!["retry".to_string()],
        };
        assert_eq!(
            specificity_scores("", std::slice::from_ref(&doc)),
            vec![0.0]
        );
        assert_eq!(
            specificity_scores("what is the", std::slice::from_ref(&doc)),
            vec![0.0]
        );
        assert_eq!(normalise_specificity(&[0.0, 0.0]), vec![0.0, 0.0]);
        assert!(normalise_specificity(&[]).is_empty());
        // n = 1: df is 1 for present terms; the rare question term in the title adds 1.5.
        let question = "What is AcmePay retry?";
        let with_title = SpecificityDoc {
            title: "acmepay guide".to_string(),
            text: "retry".to_string(),
            chunks: vec!["retry".to_string()],
        };
        let no_title = SpecificityDoc {
            title: "guide".to_string(),
            text: "retry".to_string(),
            chunks: vec!["retry".to_string()],
        };
        let with_title_score = specificity_scores(question, &[with_title])[0];
        let no_title_score = specificity_scores(question, &[no_title])[0];
        // n = 1: retry idf 1.0 + best chunk 1.0 + distinctive 2.0 = 4.0; title rare +1.5.
        assert!((with_title_score - 5.5).abs() < 1e-5, "{with_title_score}");
        assert!((no_title_score - 4.0).abs() < 1e-5, "{no_title_score}");
        // All-zero specificity leaves the CE order unchanged even with a positive weight.
        let zero_docs = [doc.clone(), doc];
        let ce = [0.4_f32, 0.6_f32];
        let ranked = rank_ce_documents(&ce, "", &zero_docs, 1.0);
        assert_eq!(
            ranked.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![1, 0]
        );
        assert_eq!(ranked[0].1, 0.6);
    }

    #[test]
    fn ce_max_passages_includes_the_rare_best_chunk_when_k_at_least_two() {
        // With STRATA_LLM_RERANK_RARE_CHUNK the representative passage is the rare-best chunk;
        // max-over-k keeps it for k >= 2 (replacing the last-nearest) and leaves k = 1 unchanged.
        let doc = candidate(1, "Doc", "Doc\nAcmePay_2024 rotation chunk");
        let nearest = vec![
            "generic near one".to_string(),
            "generic near two".to_string(),
            "generic near three".to_string(),
        ];
        let k2 = ce_max_passages(&doc, &nearest, 2, false, false);
        assert_eq!(
            k2,
            vec![
                "Doc\ngeneric near one".to_string(),
                "Doc\nAcmePay_2024 rotation chunk".to_string()
            ]
        );
        let k3 = ce_max_passages(&doc, &nearest, 3, false, false);
        assert!(k3.contains(&"Doc\nAcmePay_2024 rotation chunk".to_string()));
        assert_eq!(k3.len(), 3);
        let k1 = ce_max_passages(&doc, &nearest, 1, false, false);
        assert_eq!(k1, vec!["Doc\ngeneric near one".to_string()]);
    }

    fn selector_candidate(doc: u128, chunk: u128, dense: Option<f32>, text: &str) -> ScoredChunk {
        ScoredChunk {
            chunk: ChunkText {
                chunk_id: Uuid::from_u128(chunk),
                document_id: Uuid::from_u128(doc),
                store_id: Uuid::from_u128(9),
                owner: Uuid::from_u128(10),
                ord: 0,
                text: text.to_string(),
                page_start: None,
                page_end: None,
                source: "test".to_string(),
                title: None,
                source_id: None,
                source_run: None,
                metadata: serde_json::Map::new(),
                topic_keys: Vec::new(),
            },
            scores: Scores {
                dense,
                lexical: None,
                rerank: None,
            },
            layer: Layer::Tenant,
        }
    }

    #[test]
    fn selector_doc_order_takes_the_rank_major_head_of_every_list_first() {
        // Retrieval order: D, C, B, A. List 0: chunk of A, then B; list 1: chunk of C, then A.
        // Head slots 3: rank 0 of both lists (A, C) then rank 1 (B).
        let candidates = vec![
            selector_candidate(4, 40, None, "d"),
            selector_candidate(3, 30, None, "c"),
            selector_candidate(2, 20, None, "b"),
            selector_candidate(1, 10, None, "a"),
        ];
        let lists = vec![
            vec![Uuid::from_u128(10), Uuid::from_u128(20)],
            vec![Uuid::from_u128(30), Uuid::from_u128(10)],
        ];
        let order = selector_doc_order(&candidates, 4, 3, &lists, 0, 0);
        assert_eq!(
            order,
            vec![
                Uuid::from_u128(1),
                Uuid::from_u128(3),
                Uuid::from_u128(2),
                Uuid::from_u128(4)
            ]
        );
    }

    #[test]
    fn selector_doc_order_takes_deep_dense_heads_by_list_rank_not_similarity() {
        // Retrieval order: E, D, C, B, A. Original dense list (list 0): A, B, C. First variant
        // (list 1): D, E. Head slots 2: A (list 0 rank 0), D (list 1 rank 0). Deep head slots 1
        // each: B (list 0 rank 1), E (list 1 rank 1). Then retrieval order fills: C.
        let candidates = vec![
            selector_candidate(5, 50, Some(0.9), "e"),
            selector_candidate(4, 40, Some(0.8), "d"),
            selector_candidate(3, 30, Some(0.1), "c"),
            selector_candidate(2, 20, Some(0.2), "b"),
            selector_candidate(1, 10, Some(0.3), "a"),
        ];
        let lists = vec![
            vec![
                Uuid::from_u128(10),
                Uuid::from_u128(20),
                Uuid::from_u128(30),
            ],
            vec![Uuid::from_u128(40), Uuid::from_u128(50)],
        ];
        let order = selector_doc_order(&candidates, 5, 2, &lists, 2, 1);
        assert_eq!(
            order,
            vec![
                Uuid::from_u128(1),
                Uuid::from_u128(4),
                Uuid::from_u128(2),
                Uuid::from_u128(5),
                Uuid::from_u128(3)
            ]
        );
    }

    #[test]
    fn selector_doc_order_skips_unfetched_chunks_dedups_and_respects_the_limit() {
        // Two chunks of doc 1 and one of doc 2; list chunk 99 was never fetched.
        let candidates = vec![
            selector_candidate(2, 20, None, "b"),
            selector_candidate(1, 11, None, "a1"),
            selector_candidate(1, 12, None, "a2"),
        ];
        let lists = vec![vec![
            Uuid::from_u128(99),
            Uuid::from_u128(12),
            Uuid::from_u128(11),
            Uuid::from_u128(20),
        ]];
        let order = selector_doc_order(&candidates, 2, 1, &lists, 1, 1);
        assert_eq!(order, vec![Uuid::from_u128(1), Uuid::from_u128(2)]);
        assert_eq!(
            selector_doc_order(&candidates, 0, 1, &lists, 1, 1),
            Vec::<Uuid>::new()
        );
        assert_eq!(
            selector_doc_order(&[], 5, 3, &lists, 1, 1),
            Vec::<Uuid>::new()
        );
    }

    #[test]
    fn dense_head_docs_lists_the_original_then_the_variant_head_and_honours_exclude() {
        let candidates = vec![
            selector_candidate(1, 10, None, "a"),
            selector_candidate(2, 20, None, "b"),
            selector_candidate(3, 30, None, "c"),
            selector_candidate(4, 40, None, "d"),
        ];
        let lists = vec![
            vec![Uuid::from_u128(20), Uuid::from_u128(10)],
            vec![Uuid::from_u128(40), Uuid::from_u128(30)],
        ];
        assert_eq!(
            dense_head_docs(&candidates, &lists, 2, 1, &HashSet::new()),
            vec![Uuid::from_u128(2), Uuid::from_u128(4)]
        );
        let mut exclude = HashSet::new();
        exclude.insert(Uuid::from_u128(2));
        assert_eq!(
            dense_head_docs(&candidates, &lists, 2, 1, &exclude),
            vec![Uuid::from_u128(1), Uuid::from_u128(4)]
        );
    }

    #[test]
    fn screened_shortlist_unions_screen_top_with_the_rank_major_head() {
        let screened = vec![Uuid::from_u128(3), Uuid::from_u128(2), Uuid::from_u128(1)];
        let head = vec![Uuid::from_u128(2), Uuid::from_u128(4), Uuid::from_u128(5)];
        assert_eq!(
            screened_shortlist(&screened, &head, 2, 2, 400),
            vec![
                Uuid::from_u128(3),
                Uuid::from_u128(2),
                Uuid::from_u128(4),
                Uuid::from_u128(5)
            ]
        );
        assert_eq!(
            screened_shortlist(&screened, &head, 2, 0, 400),
            vec![Uuid::from_u128(3), Uuid::from_u128(2)]
        );
        assert_eq!(
            screened_shortlist(&screened, &head, 2, 2, 3),
            vec![Uuid::from_u128(3), Uuid::from_u128(2), Uuid::from_u128(4)]
        );
    }

    #[test]
    fn union_shortlist_orders_screen_deep_llm_head_and_caps() {
        let screened = vec![Uuid::from_u128(3), Uuid::from_u128(2), Uuid::from_u128(1)];
        let deep = vec![Uuid::from_u128(2), Uuid::from_u128(9)];
        let llm = vec![Uuid::from_u128(4), Uuid::from_u128(3), Uuid::from_u128(5)];
        let head = vec![Uuid::from_u128(5), Uuid::from_u128(6)];
        // Order: screened top, deep picks, LLM picks, head; duplicates dropped.
        assert_eq!(
            union_shortlist(&screened, &llm, &deep, &head, 2, 400),
            vec![
                Uuid::from_u128(3),
                Uuid::from_u128(2),
                Uuid::from_u128(9),
                Uuid::from_u128(4),
                Uuid::from_u128(5),
                Uuid::from_u128(6)
            ]
        );
        // The cap truncates the tail (here the head's last document).
        assert_eq!(
            union_shortlist(&screened, &llm, &deep, &head, 2, 4),
            vec![
                Uuid::from_u128(3),
                Uuid::from_u128(2),
                Uuid::from_u128(9),
                Uuid::from_u128(4)
            ]
        );
        assert_eq!(
            union_shortlist(&screened, &llm, &deep, &head, 2, 3),
            vec![Uuid::from_u128(3), Uuid::from_u128(2), Uuid::from_u128(9)]
        );
    }

    #[test]
    fn union_shortlist_cap_keeps_the_bench_union_and_the_rank_major_head() {
        // Bench values: shortlist 50, LLM screen 3000 docs in 6 batches of 500 with 40 picks
        // (240 picks), rank-major head 200, deep band off -> 490 (the measured union 427-461).
        // `ce_final = false` keeps the pre-existing LLM-final batch clamp.
        assert_eq!(union_shortlist_cap(50, 0, 3000, 500, 40, 200, false), 490);
        // Deep band on (keep 50): 540 slots, capped at the batch size 500.
        assert_eq!(union_shortlist_cap(50, 50, 3000, 500, 40, 200, false), 500);
        // No LLM screen, no deep band: shortlist + head only.
        assert_eq!(union_shortlist_cap(50, 0, 0, 500, 40, 200, false), 250);
        // A small batch size bounds the union below the sum of its slots.
        assert_eq!(union_shortlist_cap(50, 0, 3000, 300, 40, 200, false), 300);

        // The bench union (50 screened + 240 picks + 200 head) fits the cap with the head kept
        // and stays within the LLM screen's batch size (the single-call branch threshold).
        let screened: Vec<Uuid> = (0u128..50).map(Uuid::from_u128).collect();
        let picks: Vec<Uuid> = (1000u128..1240).map(Uuid::from_u128).collect();
        let head: Vec<Uuid> = (2000u128..2200).map(Uuid::from_u128).collect();
        let cap = union_shortlist_cap(50, 0, 3000, 500, 40, 200, false);
        let union = union_shortlist(&screened, &picks, &[], &head, 50, cap);
        assert_eq!(union.len(), 490);
        assert!(union.len() <= 500);
        assert_eq!(union[0], Uuid::from_u128(0));
        assert_eq!(union[50], Uuid::from_u128(1000));
        assert_eq!(union[290], Uuid::from_u128(2000));
        assert_eq!(*union.last().unwrap(), Uuid::from_u128(2199));
    }

    #[test]
    fn union_shortlist_cap_keeps_shortlist_docs_when_ce_final() {
        // F4: with the final cross-encoder (`llm_final_ce && !llm_skip_final`) the union is scored
        // in full before the batch branch, so the batch_docs clamp must not cut it: LLM_SCREEN_DOCS
        // 0 + deep band on, shortlist 3000 + head 200 = 3200 (old cap: 500).
        assert_eq!(union_shortlist_cap(3000, 0, 0, 500, 40, 200, true), 3200);
        assert_eq!(union_shortlist_cap(50, 50, 3000, 500, 40, 200, true), 540);
        // Still bounded by SCREEN_MAX_DOCS.
        assert_eq!(
            union_shortlist_cap(5000, 50, 3000, 500, 40, 200, true),
            SCREEN_MAX_DOCS
        );
    }

    #[test]
    fn union_shortlist_cap_still_batches_llm_final() {
        // F4: without the CE final selection (LLM final ordering) the union still stays within one
        // LLM screen batch so `llm_select_shortlist` takes its single-call branch.
        assert_eq!(union_shortlist_cap(3000, 0, 0, 500, 40, 200, false), 500);
        assert_eq!(union_shortlist_cap(50, 50, 3000, 500, 40, 200, false), 500);
        assert_eq!(union_shortlist_cap(50, 0, 3000, 500, 40, 200, false), 490);
    }

    #[test]
    fn screened_shortlist_or_union_takes_the_screened_shortlist_without_picks() {
        let screened = vec![Uuid::from_u128(3), Uuid::from_u128(2), Uuid::from_u128(1)];
        let head = vec![Uuid::from_u128(4)];
        let llm = vec![Uuid::from_u128(5)];
        let deep = vec![Uuid::from_u128(6)];
        // No LLM picks and no deep picks: screened_shortlist (screen top + head, capped).
        assert_eq!(
            screened_shortlist_or_union(&screened, &[], &[], &head, 2, 1, 400, 400),
            screened_shortlist(&screened, &head, 2, 1, 400)
        );
        // LLM picks: the union in order screened top, deep, llm, head.
        assert_eq!(
            screened_shortlist_or_union(&screened, &llm, &[], &head, 2, 1, 400, 400),
            vec![
                Uuid::from_u128(3),
                Uuid::from_u128(2),
                Uuid::from_u128(5),
                Uuid::from_u128(4)
            ]
        );
        // Deep picks only: the union too.
        assert_eq!(
            screened_shortlist_or_union(&screened, &[], &deep, &head, 2, 1, 400, 400),
            vec![
                Uuid::from_u128(3),
                Uuid::from_u128(2),
                Uuid::from_u128(6),
                Uuid::from_u128(4)
            ]
        );
        // The union is capped by union_cap.
        assert_eq!(
            screened_shortlist_or_union(&screened, &llm, &deep, &head, 2, 1, 3, 400),
            vec![Uuid::from_u128(3), Uuid::from_u128(2), Uuid::from_u128(6)]
        );
    }

    #[test]
    fn llm_fallback_shortlist_puts_picks_first_then_the_fallback() {
        let picks = vec![Uuid::from_u128(4), Uuid::from_u128(3)];
        let fallback = vec![Uuid::from_u128(1), Uuid::from_u128(3), Uuid::from_u128(2)];
        assert_eq!(
            llm_fallback_shortlist(&picks, &fallback, 400),
            vec![
                Uuid::from_u128(4),
                Uuid::from_u128(3),
                Uuid::from_u128(1),
                Uuid::from_u128(2)
            ]
        );
        // No picks: the fallback, still capped at the limit.
        assert_eq!(
            llm_fallback_shortlist(&[], &fallback, 400),
            vec![Uuid::from_u128(1), Uuid::from_u128(3), Uuid::from_u128(2)]
        );
        assert_eq!(
            llm_fallback_shortlist(&[], &fallback, 2),
            vec![Uuid::from_u128(1), Uuid::from_u128(3)]
        );
        // Capped at the limit.
        assert_eq!(
            llm_fallback_shortlist(&picks, &fallback, 2),
            vec![Uuid::from_u128(4), Uuid::from_u128(3)]
        );
    }

    #[test]
    fn rich_floor_band_covers_every_document_with_nearest_chunks() {
        assert_eq!(rich_floor_band(&[true, false, true, false]), vec![0, 2]);
        assert_eq!(rich_floor_band(&[]), Vec::<usize>::new());
        assert_eq!(rich_floor_band(&[false, false]), Vec::<usize>::new());
    }

    #[test]
    fn apply_rich_floor_keeps_the_higher_score_per_band_document() {
        let mut scores = vec![0.31_f32, 0.9, 0.2, 0.5];
        let band = vec![0usize, 2, 3];
        let rep = vec![0.52_f32, 0.1, 0.7];
        apply_rich_floor(&mut scores, &band, &rep);
        // 0: rep 0.52 > rich 0.31 -> 0.52; 2: rep 0.1 < rich 0.2 -> 0.2; 3: rep 0.7 > 0.5 ->
        // 0.7; 1 is not in the band -> unchanged.
        assert_eq!(scores, vec![0.52_f32, 0.9, 0.2, 0.7]);
        // A short rep score slice leaves the remaining documents unchanged.
        let mut scores = vec![0.1_f32, 0.2];
        apply_rich_floor(&mut scores, &[0, 1], &[0.5]);
        assert_eq!(scores, vec![0.5_f32, 0.2]);
    }

    #[test]
    fn screen_batches_splits_pairs_into_batches_and_merge_picks_dedups() {
        let pairs: Vec<(Uuid, String)> = (1u128..=5)
            .map(|n| (Uuid::from_u128(n), format!("doc {n}")))
            .collect();
        let batches = screen_batches(&pairs, 2);
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].len(), 2);
        assert_eq!(batches[2].len(), 1);
        assert_eq!(batches[0][0].0, Uuid::from_u128(1));
        assert!(screen_batches(&pairs, 0).is_empty());

        let mut picked: Vec<Uuid> = vec![Uuid::from_u128(4), Uuid::from_u128(3)];
        merge_picks(
            &mut picked,
            &[
                Uuid::from_u128(3),
                Uuid::from_u128(1),
                Uuid::from_u128(4),
                Uuid::from_u128(2),
                Uuid::from_u128(2),
            ],
        );
        assert_eq!(
            picked,
            vec![
                Uuid::from_u128(4),
                Uuid::from_u128(3),
                Uuid::from_u128(1),
                Uuid::from_u128(2)
            ]
        );
    }

    #[test]
    fn ce_final_passage_appends_the_nearest_chunks_only_when_present() {
        assert_eq!(ce_final_passage("rep", Some("near")), "rep\nnear");
        assert_eq!(ce_final_passage("rep", Some("")), "rep");
        assert_eq!(ce_final_passage("rep", None), "rep");
    }

    #[test]
    fn nearest_texts_joined_skips_blank_tail_and_duplicate_chunks() {
        let texts = vec![
            "other".to_string(),
            "   ".to_string(),
            "tail".to_string(),
            "other".to_string(),
            "last".to_string(),
        ];
        // "tail" is the tail of the representative passage; blank and repeated texts are skipped.
        assert_eq!(nearest_texts_joined("title\ntail", &texts), "other\nlast");
        assert_eq!(nearest_texts_joined("title\ntail", &[]), "");
        assert_eq!(
            nearest_texts_joined("rep", &["   ".to_string(), "tail".to_string()]),
            "tail"
        );
    }

    #[test]
    fn llm_screen_doc_order_puts_the_list_head_first_then_the_dense_tail() {
        // Three documents: doc 3 has no dense score (found only by a lexical list) and sits in
        // the rank-major head; doc 2 is the densest; doc 1 is dense but behind doc 2.
        let candidates = vec![
            selector_candidate(1, 10, Some(0.5), "a"),
            selector_candidate(2, 20, Some(0.9), "b"),
            selector_candidate(3, 30, None, "c"),
        ];
        let lists = vec![
            vec![Uuid::from_u128(30), Uuid::from_u128(20)],
            vec![Uuid::from_u128(10)],
        ];
        let order = llm_screen_doc_order(&candidates, &lists, 10, 1, 0, 0, false, 0, &[], false);
        assert_eq!(
            order,
            vec![Uuid::from_u128(3), Uuid::from_u128(2), Uuid::from_u128(1)],
            "the head (doc 3, no dense score) leads, then dense order (2, 1)"
        );
        // One head slot: doc 3, then the densest doc (2).
        let capped = llm_screen_doc_order(&candidates, &lists, 2, 1, 0, 0, false, 0, &[], false);
        assert_eq!(capped, vec![Uuid::from_u128(3), Uuid::from_u128(2)]);
        // Two head slots (rank 0 of list 0, rank 0 of list 1 = docs 3 and 1) fill the limit
        // before the dense tail; the head is deduplicated against the dense list.
        let head_two = llm_screen_doc_order(&candidates, &lists, 2, 2, 0, 0, false, 0, &[], false);
        assert_eq!(head_two, vec![Uuid::from_u128(3), Uuid::from_u128(1)]);
        let all = llm_screen_doc_order(&candidates, &lists, 10, 2, 0, 0, false, 0, &[], false);
        assert_eq!(
            all,
            vec![Uuid::from_u128(3), Uuid::from_u128(1), Uuid::from_u128(2)]
        );
        assert!(
            llm_screen_doc_order(&candidates, &lists, 0, 10, 0, 0, false, 0, &[], false).is_empty()
        );
        // Deep dense-list heads follow the rank-major head and precede the dense tail: the
        // dense list orders doc 3, doc 2, doc 1 while dense similarity orders doc 1, doc 2,
        // doc 3; the dense head brings doc 2 ahead of the denser doc 1.
        let dense_cands = vec![
            selector_candidate(1, 10, Some(0.9), "a"),
            selector_candidate(2, 20, Some(0.5), "b"),
            selector_candidate(3, 30, None, "c"),
        ];
        let dense_lists = vec![
            vec![
                Uuid::from_u128(30),
                Uuid::from_u128(20),
                Uuid::from_u128(10),
            ],
            vec![Uuid::from_u128(10)],
        ];
        let without_head = llm_screen_doc_order(
            &dense_cands,
            &dense_lists,
            10,
            1,
            0,
            0,
            false,
            0,
            &[],
            false,
        );
        assert_eq!(
            without_head,
            vec![Uuid::from_u128(3), Uuid::from_u128(1), Uuid::from_u128(2)]
        );
        let with_dense_head = llm_screen_doc_order(
            &dense_cands,
            &dense_lists,
            10,
            1,
            1,
            2,
            false,
            0,
            &[],
            false,
        );
        assert_eq!(
            with_dense_head,
            vec![Uuid::from_u128(3), Uuid::from_u128(2), Uuid::from_u128(1)]
        );
    }

    #[test]
    fn llm_screen_doc_order_widens_only_the_original_dense_head() {
        // Original dense list: docs 3, 2, 1; variant list: docs 1, 4.
        let cands = vec![
            selector_candidate(1, 10, Some(0.9), "a"),
            selector_candidate(2, 20, Some(0.5), "b"),
            selector_candidate(3, 30, Some(0.4), "c"),
            selector_candidate(4, 40, Some(0.3), "d"),
        ];
        let lists = vec![
            vec![
                Uuid::from_u128(30),
                Uuid::from_u128(20),
                Uuid::from_u128(10),
            ],
            vec![Uuid::from_u128(10), Uuid::from_u128(40)],
        ];
        // One slot per list: the original head (doc 3) then the variant head (doc 1).
        let narrow = llm_screen_doc_order(&cands, &lists, 10, 0, 2, 1, false, 0, &[], false);
        assert_eq!(
            narrow[..2].to_vec(),
            vec![Uuid::from_u128(3), Uuid::from_u128(1)]
        );
        // orig_dense_docs = 3: the original list contributes its first three documents
        // (3, 2, 1) before the variant list's head; the variant list still takes one slot.
        let wide = llm_screen_doc_order(&cands, &lists, 10, 0, 2, 1, false, 3, &[], false);
        assert_eq!(
            wide[..3].to_vec(),
            vec![Uuid::from_u128(3), Uuid::from_u128(2), Uuid::from_u128(1)]
        );
        assert_eq!(
            wide[3],
            Uuid::from_u128(4),
            "variant head follows the original head"
        );
    }

    #[test]
    fn rank_major_head_docs_takes_rank_zero_of_every_list_then_rank_one() {
        let candidates = vec![
            selector_candidate(1, 10, None, "a"),
            selector_candidate(2, 20, None, "b"),
            selector_candidate(3, 30, None, "c"),
        ];
        let lists = vec![
            vec![Uuid::from_u128(20), Uuid::from_u128(10)],
            vec![Uuid::from_u128(30), Uuid::from_u128(20)],
        ];
        assert_eq!(
            rank_major_head_docs(&candidates, &lists, 3),
            vec![Uuid::from_u128(2), Uuid::from_u128(3), Uuid::from_u128(1)]
        );
        assert_eq!(
            rank_major_head_docs(&candidates, &lists, 0),
            Vec::<Uuid>::new()
        );
    }

    #[test]
    fn list_union_chunk_doc_maps_dense_chunk_not_in_candidates_without_min_rank() {
        // C: with STRATA_CANDIDATE_MIN_RANK=false the chunk_doc map is now populated for the
        // union of the retrieval lists too. Dense chunk 99 belongs to doc 7, but only doc 1's
        // chunk 11 was fetched into candidates; the map still maps 99 -> 7.
        let candidates = vec![selector_candidate(1, 11, Some(0.5), "a")];
        let lists = vec![vec![id(99), id(11)]];
        let union = list_union_ids(&lists, 10);
        assert_eq!(union, vec![id(99), id(11)]);
        let docs_of = HashMap::from([(id(99), id(7)), (id(11), id(1))]);
        let mut chunk_doc = ChunkDocMap::new();
        extend_chunk_doc(&mut chunk_doc, &docs_of);
        assert_eq!(chunk_doc.get(&id(99)), Some(&id(7)));
        assert_eq!(
            dense_head_docs_split(&candidates, &lists, 1, 1, 0, &HashSet::new(), &chunk_doc),
            vec![id(7)]
        );
    }

    #[test]
    fn dense_head_docs_split_uses_full_chunk_doc_map() {
        // F3: the dense list's rank-0 chunk (id 99) belongs to doc 7, but only doc 7's chunk 71
        // was fetched into `candidates` (the per-document fetch cap keeps at most 3 chunks). The
        // full `docs_of` map (`ChunkDocMap`) still maps 99 -> 7, so the deep dense head includes
        // doc 7 instead of skipping the rank.
        let candidates = vec![selector_candidate(1, 11, Some(0.5), "a")];
        let lists = vec![vec![id(99), id(11)]];
        let mut chunk_doc = ChunkDocMap::new();
        chunk_doc.insert(id(99), id(7));
        assert_eq!(
            dense_head_docs_split(&candidates, &lists, 1, 1, 0, &HashSet::new(), &chunk_doc),
            vec![id(7)]
        );
        // The rank-major head uses the same full map.
        assert_eq!(
            rank_major_head_docs_with(&candidates, &lists, 2, &chunk_doc),
            vec![id(7), id(1)]
        );
        // Without the map the unfetched dense chunk is skipped (the old behaviour).
        assert_eq!(
            dense_head_docs_split(
                &candidates,
                &lists,
                1,
                1,
                0,
                &HashSet::new(),
                &ChunkDocMap::new()
            ),
            vec![id(1)]
        );
    }

    #[test]
    fn question_term_overlap_counts_distinct_question_terms() {
        let terms = question_terms("What is the default timeout for the cache?");
        assert!(terms.contains("default"));
        assert!(terms.contains("timeout"));
        assert!(!terms.contains("what"));
        assert!(!terms.contains("the"));
        let text = "the default cache eviction timeout is 30 seconds; default cache timeout";
        assert_eq!(question_term_overlap(text, &terms), 3);
        assert_eq!(question_term_overlap("unrelated words", &terms), 0);
        assert_eq!(question_term_overlap(text, &HashSet::new()), 0);
    }

    #[test]
    fn question_terms_keep_short_numeric_tokens() {
        let terms = question_terms("What is the 48-hour timeout for v4 with 5 retries?");
        assert!(terms.contains("48"), "{terms:?}");
        assert!(terms.contains("v4"), "{terms:?}");
        assert!(terms.contains("5"), "{terms:?}");
        assert!(terms.contains("timeout"));
        assert!(!terms.contains("is"));
        assert!(!terms.contains("the"));
        assert!(is_short_numeric_term("48"));
        assert!(is_short_numeric_term("5"));
        assert!(is_short_numeric_term("v4"));
        assert!(!is_short_numeric_term("in"));
        assert!(!is_short_numeric_term("v"));
        assert!(!is_short_numeric_term("123"));
    }

    #[test]
    fn screen_passage_matches_final_ce_only_when_the_knobs_keep_the_passage() {
        assert!(screen_passage_matches_final_ce(&ScreenOpts::OFF));
        // F7: `screen_dense_chunk` is accepted: `final_ce_body` reuses the identical screen body
        // stored in `screen_bodies` instead of re-scoring a different chunk.
        assert!(screen_passage_matches_final_ce(&ScreenOpts {
            screen_dense_chunk: true,
            ..ScreenOpts::OFF
        }));
        for screen in [
            ScreenOpts {
                ce_nearest_chunks: 1,
                ..ScreenOpts::OFF
            },
            ScreenOpts {
                ce_rich_floor: true,
                ..ScreenOpts::OFF
            },
            ScreenOpts {
                ce_max_chunks: 2,
                ..ScreenOpts::OFF
            },
            ScreenOpts {
                llm_docs: 10,
                ..ScreenOpts::OFF
            },
        ] {
            assert!(!screen_passage_matches_final_ce(&screen), "{screen:?}");
        }
    }

    #[test]
    fn final_ce_body_prefers_the_screen_body_then_rich_then_representative() {
        assert_eq!(
            final_ce_body(Some("nearest"), Some("rich"), "rep"),
            "nearest"
        );
        assert_eq!(final_ce_body(Some("   "), Some("rich"), "rep"), "rich");
        assert_eq!(final_ce_body(None, Some("rich"), "rep"), "rich");
        assert_eq!(final_ce_body(None, None, "rep"), "rep");
        assert_eq!(final_ce_body(Some(""), None, "rep"), "rep");
    }

    #[test]
    fn screen_direct_eligible_requires_a_completed_screen() {
        let base = ScreenOpts {
            docs: 1500,
            shortlist_docs: 1500,
            screen_direct: true,
            llm_final_ce: true,
            ..ScreenOpts::OFF
        };
        assert!(screen_direct_eligible(&base, 0, true));
        // `STRATA_LLM_RERANK_SCREEN_DOCS=0` (default): no screen ran -> not direct.
        assert!(!screen_direct_eligible(
            &ScreenOpts { docs: 0, ..base },
            0,
            true
        ));
        assert!(!screen_direct_eligible(
            &ScreenOpts {
                shortlist_docs: 0,
                ..base
            },
            0,
            true
        ));
        // A failed screen batch, an empty screened order, no final CE, skip_final or a differing
        // passage all disable the direct path.
        assert!(!screen_direct_eligible(&base, 1, true));
        assert!(!screen_direct_eligible(&base, 0, false));
        assert!(!screen_direct_eligible(
            &ScreenOpts {
                llm_final_ce: false,
                ..base
            },
            0,
            true
        ));
        assert!(!screen_direct_eligible(
            &ScreenOpts {
                llm_skip_final: true,
                ..base
            },
            0,
            true
        ));
        assert!(!screen_direct_eligible(
            &ScreenOpts {
                ce_nearest_chunks: 1,
                ..base
            },
            0,
            true
        ));
        assert!(!screen_direct_eligible(
            &ScreenOpts {
                screen_direct: false,
                ..base
            },
            0,
            true
        ));
    }

    #[test]
    fn screen_ranked_order_rejects_total_failure_and_keeps_input_order_on_ties() {
        // All batches failed: no usable ranking (caller takes the retrieval-order fallback).
        assert!(screen_ranked_order(&[id(1), id(2)], &[f32::MIN, f32::MIN], 1, 1).is_none());
        // Score-count mismatch: no ranking.
        assert!(screen_ranked_order(&[id(1), id(2)], &[0.5], 0, 1).is_none());
        // Equal scores keep the input (retrieval) order, not the UUID order.
        let ranked = screen_ranked_order(&[id(3), id(1), id(2)], &[0.5, 0.5, 0.9], 0, 1).unwrap();
        let order: Vec<Uuid> = ranked.iter().map(|(doc, _, _)| *doc).collect();
        assert_eq!(order, vec![id(2), id(3), id(1)]);
        // A partial failure ranks the failed batch's documents last in input order.
        let ranked =
            screen_ranked_order(&[id(3), id(1), id(2)], &[f32::MIN, 0.4, f32::MIN], 1, 2).unwrap();
        let order: Vec<Uuid> = ranked.iter().map(|(doc, _, _)| *doc).collect();
        assert_eq!(order, vec![id(1), id(3), id(2)]);
        // Single-batch screen is not "all failed" when its batch succeeded.
        assert!(screen_ranked_order(&[id(1)], &[0.5], 0, 1).is_some());
        assert!(screen_ranked_order(&[], &[], 0, 0).is_some());
    }

    #[test]
    fn screen_score_reuse_only_reuses_byte_identical_passages() {
        let mut screen = ScreenScores::default();
        screen.scores.insert(id(1), 0.9);
        screen.scores.insert(id(2), 0.4);
        screen.scores.insert(id(4), f32::MIN);
        screen.passages.insert(id(1), "t\nsame".to_string());
        screen.passages.insert(id(2), "t\nscreen".to_string());
        screen.passages.insert(id(4), "t\nsame".to_string());
        let entries = vec![
            (id(1), "t\nsame".to_string()),
            (id(2), "t\nfinal".to_string()),
            (id(3), "t\nunscreened".to_string()),
            (id(4), "t\nsame".to_string()),
        ];
        let reuse = screen_score_reuse(&entries, &screen);
        // The `f32::MIN` failed-batch sentinel is never reused as a final CE score.
        assert_eq!(reuse, vec![Some(0.9), None, None, None]);
        // An empty ScreenScores (flag off) never reuses a score.
        let none = screen_score_reuse(&entries, &ScreenScores::default());
        assert_eq!(none, vec![None, None, None, None]);
    }

    #[test]
    fn screen_direct_order_keeps_the_screen_ranking_and_unions_the_head() {
        let screened = vec![id(3), id(2), id(1)];
        let head = vec![id(2), id(4), id(5)];
        assert_eq!(
            screen_direct_order(&screened, &[], &head, 10),
            vec![id(3), id(2), id(1), id(4), id(5)]
        );
        assert_eq!(
            screen_direct_order(&screened, &[], &head, 4),
            vec![id(3), id(2), id(1), id(4)]
        );
        // A head document the screen did not score is retained after the screened ranking.
        assert_eq!(
            screen_direct_order(&[id(7)], &[], &head, 10),
            vec![id(7), id(2), id(4), id(5)]
        );
        assert!(screen_direct_order(&screened, &[], &head, 0).is_empty());
    }

    #[test]
    fn direct_path_does_not_drop_deep_picks() {
        // F2: the direct shortlist keeps the deep-band picks between the screen ranking and the
        // rank-major head (they are empty when `screen_direct_eligible` holds, but if a direct
        // selection is ever paired with a deep band the picks must not be silently discarded).
        let screened = vec![id(3), id(2), id(1)];
        let deep = vec![id(9), id(2), id(8)];
        let head = vec![id(4)];
        assert_eq!(
            screen_direct_order(&screened, &deep, &head, 10),
            vec![id(3), id(2), id(1), id(9), id(8), id(4)]
        );
        // Capped at limit, and the deep pick still survives the cap ahead of the head.
        assert_eq!(
            screen_direct_order(&screened, &deep, &head, 4),
            vec![id(3), id(2), id(1), id(9)]
        );
    }

    #[test]
    fn screen_direct_eligible_false_when_deep_docs_set() {
        // F2: a deep-band short-passage screen joins the union shortlist; SCREEN_DIRECT would
        // return only the single-passage screen ranking and drop the deep picks, so it must not
        // be eligible while the deep band is configured.
        let base = ScreenOpts {
            docs: 1500,
            shortlist_docs: 1500,
            screen_direct: true,
            llm_final_ce: true,
            ..ScreenOpts::OFF
        };
        assert!(screen_direct_eligible(&base, 0, true));
        assert!(!screen_direct_eligible(
            &ScreenOpts {
                screen_deep_docs: 100,
                ..base
            },
            0,
            true
        ));
    }

    #[test]
    fn screen_direct_eligible_with_identical_dense_chunk_passages() {
        // F7: under `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK` the final CE reuses the identical screen
        // body (`final_ce_body`), so the screen scores ARE the final CE scores and direct is
        // eligible when no other passage knob changes the passage.
        let screen = ScreenOpts {
            docs: 1500,
            shortlist_docs: 1500,
            screen_direct: true,
            llm_final_ce: true,
            screen_dense_chunk: true,
            ..ScreenOpts::OFF
        };
        assert!(screen_direct_eligible(&screen, 0, true));
    }

    #[test]
    fn ce_screen_window_respects_screen_docs() {
        // F1: the effective window is always the configured `screen_docs`; a configured
        // ORIG_DENSE_DOCS head schedules documents inside that window (at most half of the
        // post-head slots) instead of silently widening it past screen_docs.
        assert_eq!(ce_screen_window(1500, 200, 0, 100), 1500);
        assert_eq!(ce_screen_window(50, 30, 0, 100), 50);
        assert_eq!(ce_screen_window(1500, 200, 400, 100), 1500);
        assert_eq!(ce_screen_window(1500, 200, 2200, 100), 1500);
        assert_eq!(ce_screen_window(500, 200, 400, 100), 500);
        assert_eq!(ce_screen_window(0, 30, 100, 100), 0);
    }

    #[test]
    fn auxiliary_lexical_queries_share_slots_between_rewrites_and_research() {
        let rewrites: Vec<String> = (0..4).map(|i| format!("rw{i}")).collect();
        let research: Vec<String> = (0..5).map(|i| format!("rs{i}")).collect();
        // Round-robin, rewrites first: rewrites keep 2 of the 3 slots.
        assert_eq!(
            auxiliary_lexical_queries(&rewrites, &research, 3),
            vec!["rw0", "rs0", "rw1"]
        );
        assert_eq!(
            auxiliary_lexical_queries(&rewrites, &research, 6),
            vec!["rw0", "rs0", "rw1", "rs1", "rw2", "rs2"]
        );
        // Research only (existing behaviour): the first three research queries.
        assert_eq!(
            auxiliary_lexical_queries(&[], &research, 3),
            vec!["rs0", "rs1", "rs2"]
        );
        // Rewrites only (existing behaviour): the first three rewrites.
        assert_eq!(
            auxiliary_lexical_queries(&rewrites, &[], 3),
            vec!["rw0", "rw1", "rw2"]
        );
        assert!(auxiliary_lexical_queries(&[], &[], 3).is_empty());
        assert_eq!(
            auxiliary_lexical_queries(&["  ".to_string(), "rw".to_string()], &[], 3),
            vec!["rw"]
        );
    }

    #[test]
    fn selector_failure_fallback_is_bounded_only_when_the_screen_is_off() {
        assert_eq!(selector_failure_rerank_budget(12_000, true, false), 400);
        assert_eq!(selector_failure_rerank_budget(300, true, false), 300);
        assert_eq!(selector_failure_rerank_budget(12_000, true, true), 12_000);
        assert_eq!(selector_failure_rerank_budget(12_000, false, false), 12_000);
    }

    #[test]
    fn min_rank_lookup_depth_follows_the_pool_and_is_bounded() {
        assert_eq!(min_rank_lookup_depth(50), 50);
        assert_eq!(min_rank_lookup_depth(3500), 3500);
        assert_eq!(min_rank_lookup_depth(12_000), 12_000);
        assert_eq!(min_rank_lookup_depth(100_000), MAX_CANDIDATES);
        assert_eq!(min_rank_lookup_depth(0), 1);
    }

    #[test]
    fn min_rank_keys_weighted_ranks_high_precision_lists_first() {
        // Original dense list (weight 25) vs title list (weight 1): doc 1000 is rank 100 of
        // orig (effective rank 4), doc 2000 is rank 5 of the title list (effective rank 5).
        let candidates = vec![
            selector_candidate(1000, 1000, None, "a"),
            selector_candidate(2000, 2000, None, "b"),
        ];
        let mut orig: Vec<Uuid> = (1u128..=99).map(id).collect();
        orig.push(id(1000));
        let mut title = vec![id(1); 5];
        title.push(id(2000));
        let lists = vec![orig, title];
        let raw = min_rank_docs_ordered(&candidates, &lists, &[25.0, 1.0], false, 10);
        assert_eq!(raw, vec![id(2000), id(1000)]);
        let weighted = min_rank_docs_ordered(&candidates, &lists, &[25.0, 1.0], true, 10);
        assert_eq!(weighted, vec![id(1000), id(2000)]);
        // A missing/zero weight falls back to 1.0 instead of dividing by zero.
        let keys = min_rank_keys(&lists, &[0.0], true);
        assert!(keys.contains_key(&id(1000)));
    }

    #[test]
    fn min_rank_pool_ids_counts_documents_when_requested() {
        // 12,000 documents with 3 chunks each: counting documents keeps all 12,000 documents
        // (36,000 chunk ids) instead of stopping at ~4,000 documents after 12,000 chunks.
        let docs = 12_000usize;
        let mut doc_order: Vec<(Uuid, MinRankKey)> = Vec::with_capacity(docs);
        let mut by_doc: HashMap<Uuid, Vec<(MinRankKey, Uuid)>> = HashMap::new();
        for d in 0..docs {
            let doc = id(1_000_000 + d as u128);
            doc_order.push((doc, (d as f32, d, 0)));
            let chunks = (0..3u128)
                .map(|c| {
                    let chunk = id((d as u128) * 10 + c + 1);
                    ((d as f32, d, 0), chunk)
                })
                .collect();
            by_doc.insert(doc, chunks);
        }
        let out = min_rank_pool_ids(&doc_order, &by_doc, docs, 3, true);
        assert_eq!(out.len(), docs * 3);
        let distinct: HashSet<Uuid> = out
            .iter()
            .map(|chunk| {
                let d = ((chunk.as_u128() - 1) / 10) as usize;
                id(1_000_000 + d as u128)
            })
            .collect();
        assert_eq!(distinct.len(), docs);
        assert!(
            distinct.contains(&id(1_000_000 + 5_000)),
            "a document at pool position 5,000 is inside the pool"
        );
        // Without `count_docs` the budget still counts chunks: 6 chunks of 3-chunk documents
        // cover only 2 documents (the pre-existing behaviour).
        let out = min_rank_pool_ids(&doc_order, &by_doc, 6, 3, false);
        assert_eq!(out.len(), 6);
        assert_eq!(min_rank_pool_ids(&doc_order, &by_doc, 0, 3, true).len(), 0);
    }

    #[test]
    fn llm_screen_doc_order_places_variant_head_before_tail_and_keeps_tail_reserve() {
        // E: original dense list (docs 1, 2, 3, 6) and HyDE variant list (docs 4, 5, 6).
        // Limit 4, head 0, orig_dense_docs 0, dense_head_slots 1: post_head 4, tail_reserve 2,
        // orig_slots 1 (doc 1), variant_slots = min(1, 4 - 1 - 2) = 1 (doc 4), so the variant
        // head is scheduled BEFORE the dense tail. The old order chained the variant head after
        // the tail, which had already filled the window (variant never appeared).
        let candidates: Vec<ScoredChunk> = (1..=6u128)
            .map(|d| selector_candidate(d, d, Some(1.0 - d as f32 * 0.1), "t"))
            .collect();
        let lists = vec![vec![id(1), id(2), id(3), id(6)], vec![id(4), id(5), id(6)]];
        let order = llm_screen_doc_order(&candidates, &lists, 4, 0, 2, 1, false, 0, &[], false);
        assert_eq!(
            order[..2].to_vec(),
            vec![id(1), id(4)],
            "original dense head, then the HyDE variant head, before the tail"
        );
        assert_eq!(order.len(), 4);
        // The reservation math still guarantees the tail its share: limit 2 leaves
        // variant_slots = min(1, 2 - 1 - 1) = 0, so the variant cannot displace the dense tail.
        let small = llm_screen_doc_order(&candidates, &lists, 2, 0, 2, 1, false, 0, &[], false);
        assert_eq!(small, vec![id(1), id(2)]);
    }

    #[test]
    fn llm_screen_doc_order_keeps_min_rank_tail_when_orig_dense_head_large() {
        // F1: limit 2500, head 200, orig_dense_docs 2200. The old order chained head + the full
        // 2200-document original-dense head ahead of the min-rank tail, leaving the tail ~0 slots.
        // Doc 3000 is present ONLY at lexical rank 3 (the last of 199 non-dense lists); its
        // min-rank key is (3, 3, 199), behind the 597 lexical rank-0..2 documents, so the old
        // 101-slot tail never reached it. The capped original-dense head (1150 = half of the
        // post-head window) leaves the min-rank tail 1150 slots and doc 3000 is ordered.
        let n = 3000u128;
        let candidates: Vec<ScoredChunk> = (1..=n)
            .map(|d| selector_candidate(d, d, Some(0.5), "t"))
            .collect();
        let mut lists: Vec<Vec<Uuid>> = vec![(1..=n).map(id).collect()];
        for j in 0..199u128 {
            let special = if j == 198 { id(3000) } else { id(199 + j) };
            lists.push(vec![id(2201 + j), id(2400 + j), id(2600 + j), special]);
        }
        let order = llm_screen_doc_order(
            &candidates,
            &lists,
            2500,
            200,
            1,
            100,
            true,
            2200,
            &[],
            false,
        );
        assert_eq!(order.len(), 2500, "the window is filled to its limit");
        assert!(
            order.contains(&id(3000)),
            "the lexical-rank-3 document is in the min-rank tail, not starved by the orig head"
        );
        // The configured orig-dense head is capped at half the post-head window (1150): its
        // slots are taken from the first 1150 documents of the original dense list.
        let orig_head = dense_head_docs_split(
            &candidates,
            &lists,
            1,
            1150,
            0,
            &HashSet::new(),
            &ChunkDocMap::new(),
        );
        assert_eq!(orig_head.len(), 1150);
        assert!(order.contains(&id(1150)));
    }

    #[test]
    fn llm_screen_doc_order_reaches_deep_original_dense_ranks_and_keeps_head_first() {
        // 19 retrieval lists over 2,400 distinct documents (one chunk per document). The
        // original dense list (list 0) is in doc order; the other 18 lists are shifted copies
        // (the ~19 lists a real search fuses). With orig_dense_docs = 1,600 over a 2,500-document
        // window, F1 caps the original-dense head at half the post-head window (1,150 slots) so
        // the min-rank tail keeps the remaining slots; the doc at original-dense rank 1,214 is no
        // longer force-placed by the dense head (its min rank is 71 in another list) and still
        // lands inside the window. The old ordering let the 1,600-dense head push the tail out
        // entirely, which is the starvation F1 fixed.
        let n = 2400u128;
        let candidates: Vec<ScoredChunk> = (1..=n)
            .map(|d| selector_candidate(d, d, Some(0.5), "t"))
            .collect();
        let lists: Vec<Vec<Uuid>> = (0..19u128)
            .map(|li| (1..=n).map(|d| id(((d + li * 127 - 1) % n) + 1)).collect())
            .collect();
        let order = llm_screen_doc_order(
            &candidates,
            &lists,
            2500,
            200,
            19,
            100,
            true,
            1600,
            &[],
            false,
        );
        let pos = order
            .iter()
            .position(|doc| *doc == id(1215))
            .expect("doc at original-dense rank 1214 is in the order");
        assert!(
            pos < 2500,
            "rank-1214 doc at position {pos}, inside the 2500-document window"
        );
        assert_eq!(order.len(), 2400, "all candidate documents are ordered");
        // The original-dense head (top 1,150 docs) stays inside the head + capped dense-head
        // budget (200 + 1,150), before the min-rank tail takes the rest of the window.
        for doc in 1..=1150u128 {
            let p = order
                .iter()
                .position(|d| *d == id(doc))
                .expect("each original-dense head doc is ordered");
            assert!(p < 200 + 1150, "doc {doc} at position {p}");
        }
        // The min-rank tail does not displace the rank-major head: every document of the first
        // 200 positions comes from the lists' rank-major head (the head is first in the order).
        let head = rank_major_head_docs(&candidates, &lists, 200);
        assert_eq!(&order[..head.len()], &head[..]);
    }

    #[test]
    fn weighted_screen_order_puts_a_high_weight_list_hit_ahead_of_a_title_hit() {
        let candidates = vec![
            selector_candidate(1000, 1000, None, "a"),
            selector_candidate(2000, 2000, None, "b"),
        ];
        let mut orig: Vec<Uuid> = (1u128..=99).map(id).collect();
        orig.push(id(1000));
        let mut title = vec![id(1); 5];
        title.push(id(2000));
        let lists = vec![orig, title];
        let weighted = llm_screen_doc_order(
            &candidates,
            &lists,
            10,
            0,
            2,
            0,
            true,
            0,
            &[25.0, 1.0],
            true,
        );
        assert_eq!(weighted, vec![id(1000), id(2000)]);
        let raw = llm_screen_doc_order(
            &candidates,
            &lists,
            10,
            0,
            2,
            0,
            true,
            0,
            &[25.0, 1.0],
            false,
        );
        assert_eq!(raw, vec![id(2000), id(1000)]);
    }

    #[test]
    fn deep_band_body_finds_the_answer_past_two_hundred_chars() {
        let filler = "generic status update ".repeat(30);
        let text = format!("{filler}the configured retry_backoff_ms value is 2500 milliseconds");
        let terms = question_terms("what is the retry_backoff_ms value?");
        let body = evidence_snippet_terms(&text, &terms, 200);
        assert!(body.contains("retry_backoff_ms"), "{body}");
        assert!(body.chars().count() <= 202);
    }

    struct FlakyChat {
        fail_first: usize,
        calls: std::sync::atomic::AtomicUsize,
        reply: String,
    }

    impl crate::inference::Chat for FlakyChat {
        fn complete<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _max_tokens: u32,
            _routed: Option<&'a crate::clients::chat::RouterIdentity>,
        ) -> crate::routing::BoxFut<'a, Result<String>> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let fail = n < self.fail_first;
            let reply = self.reply.clone();
            Box::pin(async move {
                if fail {
                    Err(StrataError::GenerationUnavailable(
                        "flaky chat batch".to_string(),
                    ))
                } else {
                    Ok(reply)
                }
            })
        }

        fn complete_stream<'a>(
            &'a self,
            messages: &'a [ChatMessage],
            max_tokens: u32,
            routed: Option<&'a crate::clients::chat::RouterIdentity>,
            _on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
        ) -> crate::routing::BoxFut<'a, Result<String>> {
            self.complete(messages, max_tokens, routed)
        }

        fn health(&self) -> crate::routing::BoxFut<'_, Result<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    /// A chat stub that always returns `reply` and counts completed calls.
    struct ReplyChat {
        reply: String,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl crate::inference::Chat for ReplyChat {
        fn complete<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _max_tokens: u32,
            _routed: Option<&'a crate::clients::chat::RouterIdentity>,
        ) -> crate::routing::BoxFut<'a, Result<String>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let reply = self.reply.clone();
            Box::pin(async move { Ok(reply) })
        }

        fn complete_stream<'a>(
            &'a self,
            messages: &'a [ChatMessage],
            max_tokens: u32,
            routed: Option<&'a crate::clients::chat::RouterIdentity>,
            _on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
        ) -> crate::routing::BoxFut<'a, Result<String>> {
            self.complete(messages, max_tokens, routed)
        }

        fn health(&self) -> crate::routing::BoxFut<'_, Result<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    #[test]
    fn grading_runs_only_on_a_cross_encoder_final_selection() {
        let on = ScreenOpts {
            grade_docs: 80,
            llm_final_ce: true,
            ..ScreenOpts::OFF
        };
        assert_eq!(grading_docs(&ScreenOpts::OFF), 0);
        assert_eq!(grading_docs(&on), 80);
        assert_eq!(
            grading_docs(&ScreenOpts {
                llm_final_ce: false,
                ..on
            }),
            0
        );
        assert_eq!(
            grading_docs(&ScreenOpts {
                llm_skip_final: true,
                ..on
            }),
            0
        );
    }

    #[test]
    fn max_fill_fetch_scales_with_the_candidate_pool() {
        assert_eq!(max_fill_fetch(CANDIDATES), 1_600, "default pool unchanged");
        assert_eq!(max_fill_fetch(12_000), 384_000);
        assert_eq!(max_fill_fetch(0), 32, "never zero for a degenerate pool");
    }

    #[test]
    fn rerank_passage_doc_prefixes_source_title_and_date_only_when_enabled() {
        let empty = serde_json::Map::new();
        // prefix off: byte-identical to rerank_passage, source ignored.
        assert_eq!(
            rerank_passage_doc("gmail", Some(" Doc "), &empty, "body", false),
            "Doc\nbody"
        );
        assert_eq!(rerank_passage_doc("", None, &empty, "body", false), "body");
        // prefix on with empty source/metadata: byte-identical to the no-prefix passage.
        assert_eq!(
            rerank_passage_doc("", Some("Doc"), &empty, "body", true),
            rerank_passage(Some("Doc"), "body")
        );
        assert_eq!(rerank_passage_doc("", None, &empty, "body", true), "body");
        // source only, source + title, source + title + ISO date.
        assert_eq!(
            rerank_passage_doc("gmail", None, &empty, "body", true),
            "gmail\nbody"
        );
        assert_eq!(
            rerank_passage_doc("gmail", Some("Doc"), &empty, "body", true),
            "gmail · Doc\nbody"
        );
        let mut meta = serde_json::Map::new();
        meta.insert(
            "updated_at".to_string(),
            serde_json::Value::String("2024-03-15T10:00:00Z".to_string()),
        );
        assert_eq!(
            rerank_passage_doc("gmail", Some("Doc"), &meta, "body", true),
            "gmail · Doc · 2024-03-15\nbody"
        );
        // `date` wins over `created_at`/`updated_at`; empty values are skipped.
        let mut meta = serde_json::Map::new();
        meta.insert(
            "created_at".to_string(),
            serde_json::Value::String("2023-01-02".to_string()),
        );
        meta.insert(
            "date".to_string(),
            serde_json::Value::String("2024-05-06 12:00".to_string()),
        );
        assert_eq!(document_date(&meta).as_deref(), Some("2024-05-06"));
        let mut meta = serde_json::Map::new();
        meta.insert(
            "date".to_string(),
            serde_json::Value::String("   ".to_string()),
        );
        assert_eq!(document_date(&meta), None);
    }

    fn candidate(doc: u128, title: &str, rep: &str) -> LlmCandidate {
        LlmCandidate {
            doc_id: Uuid::from_u128(doc),
            title: title.to_string(),
            source: String::new(),
            metadata: serde_json::Map::new(),
            screen: String::new(),
            full: String::new(),
            ce: rep.to_string(),
            rep_ce: rep.to_string(),
        }
    }

    #[test]
    fn ce_max_passages_dedupes_and_caps_at_k() {
        let doc = candidate(1, "Doc", "Doc\nrep chunk");
        // nearest[0] is the representative chunk: duplicate skipped; nearest[1] is new.
        let nearest = vec!["rep chunk".to_string(), "near two".to_string()];
        assert_eq!(
            ce_max_passages(&doc, &nearest, 3, false, false),
            vec!["Doc\nrep chunk", "Doc\nnear two"]
        );
        // k=1: the question-nearest chunk only (no concatenation).
        assert_eq!(
            ce_max_passages(&doc, &nearest, 1, false, false),
            vec!["Doc\nrep chunk"]
        );
        // k=2 with two distinct nearest chunks: nearest first, then the representative chunk.
        let doc2 = candidate(2, "Doc", "Doc\nrep chunk");
        let nearest2 = vec!["near one".to_string(), "near two".to_string()];
        assert_eq!(
            ce_max_passages(&doc2, &nearest2, 2, false, false),
            vec!["Doc\nnear one", "Doc\nrep chunk"]
        );
        // k=3 then takes the extra nearest chunk.
        assert_eq!(
            ce_max_passages(&doc2, &nearest2, 3, false, false),
            vec!["Doc\nnear one", "Doc\nrep chunk", "Doc\nnear two"]
        );
        // No nearest chunks: falls back to the representative passage.
        assert_eq!(
            ce_max_passages(&doc, &[], 2, false, false),
            vec!["Doc\nrep chunk"]
        );
        // rich floor (include_rep) keeps the representative passage at k=1.
        assert_eq!(
            ce_max_passages(&doc, &nearest2, 1, true, false),
            vec!["Doc\nnear one", "Doc\nrep chunk"]
        );
    }

    #[test]
    fn aggregate_doc_max_takes_the_best_passage_per_document() {
        let scores = aggregate_doc_max(&[0, 0, 1, 2, 2], &[0.2, 0.9, 0.5, 0.1, 0.7], 3);
        assert_eq!(scores, vec![0.9, 0.5, 0.7]);
        // A document without entries stays f32::MIN.
        let scores = aggregate_doc_max(&[0], &[0.4], 2);
        assert_eq!(scores[0], 0.4);
        assert_eq!(scores[1], f32::MIN);
    }

    /// Reranker for the max-over-k test: scores by a marker word in the passage.
    struct CeMarkerReranker {
        seen: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl crate::inference::Reranker for CeMarkerReranker {
        fn score(&mut self, _query: &str, passages: &[String]) -> Result<Vec<f32>> {
            self.seen
                .lock()
                .expect("lock")
                .extend(passages.iter().cloned());
            Ok(passages
                .iter()
                .map(|p| {
                    if p.contains("near") {
                        0.9
                    } else if p.contains("rep") {
                        0.2
                    } else {
                        0.1
                    }
                })
                .collect())
        }
    }

    #[tokio::test]
    async fn ce_rank_docs_max_over_k_keeps_the_best_chunk_and_dedupes_docs() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let inf = InferenceHandle::in_process(
            Box::new(crate::inference::FakeEmbedder),
            Box::new(CeMarkerReranker {
                seen: std::sync::Arc::clone(&seen),
            }),
        );
        let docs = vec![
            candidate(1, "Doc One", "Doc One\nrep chunk"),
            candidate(2, "Doc Two", "Doc Two\nrep only"),
        ];
        let mut chunks = HashMap::new();
        // Doc 1: nearest chunk scores 0.9 (max), rep scores 0.2; the duplicate nearest text is
        // deduped. Doc 2 has no nearest chunks (falls back to rep, 0.2).
        chunks.insert(id(1), vec!["near one".to_string(), "rep chunk".to_string()]);
        let ids = vec![id(1), id(2), id(1)];
        let opts = CeRankOpts {
            rich_floor: false,
            max_chunks: 2,
            doc_prefix: false,
            specificity_weight: 0.0,
        };
        let ranked = ce_rank_docs(
            &inf,
            "q",
            &docs,
            &ids,
            5,
            4,
            &HashMap::new(),
            &chunks,
            opts,
            &ScreenScores::default(),
        )
        .await
        .expect("rank");
        // Duplicate id 1 is scored once; doc 1 leads on its 0.9 nearest-chunk score.
        assert_eq!(ranked, vec![id(1), id(2)]);
        let seen = seen.lock().expect("lock").clone();
        assert_eq!(
            seen.len(),
            3,
            "doc1: nearest + rep; doc2: rep; no duplicate passage: {seen:?}"
        );
        assert_eq!(
            seen.iter().filter(|p| p.contains("Doc One")).count(),
            2,
            "the duplicate nearest chunk passage was not scored twice: {seen:?}"
        );
    }

    #[tokio::test]
    async fn ce_rank_docs_single_passage_path_is_unchanged_when_max_chunks_off() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let inf = InferenceHandle::in_process(
            Box::new(crate::inference::FakeEmbedder),
            Box::new(CeMarkerReranker {
                seen: std::sync::Arc::clone(&seen),
            }),
        );
        let docs = vec![candidate(1, "Doc One", "Doc One\nrep chunk")];
        let mut extra = HashMap::new();
        extra.insert(id(1), "nearest tail".to_string());
        let ranked = ce_rank_docs(
            &inf,
            "q",
            &docs,
            &[id(1)],
            5,
            4,
            &extra,
            &HashMap::new(),
            CeRankOpts::default(),
            &ScreenScores::default(),
        )
        .await
        .expect("rank");
        assert_eq!(ranked, vec![id(1)]);
        let seen = seen.lock().expect("lock").clone();
        assert_eq!(
            seen,
            vec!["Doc One\nrep chunk\nnearest tail".to_string()],
            "off: concatenated single passage, byte-identical"
        );
    }

    #[tokio::test]
    async fn skip_final_short_circuits_the_single_call_branch() {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect_lazy("postgres://nobody:nothing@127.0.0.1:1/none")
            .expect("lazy pool");
        // A chat lane that fails if called: skip_final must not make the LLM call.
        struct FailingChat;
        impl crate::inference::Chat for FailingChat {
            fn complete<'a>(
                &'a self,
                _messages: &'a [ChatMessage],
                _max_tokens: u32,
                _routed: Option<&'a crate::clients::chat::RouterIdentity>,
            ) -> crate::routing::BoxFut<'a, Result<String>> {
                Box::pin(async { Err(StrataError::GenerationUnavailable("must not call".into())) })
            }
            fn complete_stream<'a>(
                &'a self,
                messages: &'a [ChatMessage],
                max_tokens: u32,
                routed: Option<&'a crate::clients::chat::RouterIdentity>,
                _on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
            ) -> crate::routing::BoxFut<'a, Result<String>> {
                self.complete(messages, max_tokens, routed)
            }
            fn health(&self) -> crate::routing::BoxFut<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }
        let inf = InferenceHandle::fake().with_chat(std::sync::Arc::new(FailingChat));
        let docs = vec![candidate(1, "A", "A\nrep"), candidate(2, "B", "B\nrep")];
        let screen = ScreenOpts {
            llm_skip_final: true,
            llm_batch_docs: 10,
            ..ScreenOpts::OFF
        };
        let mut failed = 0u32;
        let out = llm_select_shortlist(
            &inf,
            &pool,
            Tenant::new(Uuid::from_u128(1)).unwrap().into(),
            None,
            "q",
            &docs,
            5,
            "prompt",
            "strict",
            screen,
            false,
            4,
            &ScreenScores::default(),
            &mut failed,
        )
        .await
        .expect("skip_final returns the shortlist ids as-is");
        assert_eq!(out, vec![id(1), id(2)]);
    }

    #[tokio::test]
    async fn skip_final_long_shortlist_with_final_ce_skips_the_ce_and_returns_picks() {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect_lazy("postgres://nobody:nothing@127.0.0.1:1/none")
            .expect("lazy pool");
        // A reranker that fails if called: skip_final must not run the CE pass even with
        // FINAL_CE=true and a long shortlist (> batch_docs).
        struct FailingReranker;
        impl crate::inference::Reranker for FailingReranker {
            fn score(&mut self, _query: &str, _passages: &[String]) -> Result<Vec<f32>> {
                Err(StrataError::GenerationUnavailable("must not rerank".into()))
            }
        }
        // Two screening batches (docs 1,2 and doc 3); each reply picks its batch's first doc.
        let chat = std::sync::Arc::new(ReplyChat {
            reply: r#"{"docs":[1]}"#.to_string(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let inf = InferenceHandle::in_process(
            Box::new(crate::inference::FakeEmbedder),
            Box::new(FailingReranker),
        )
        .with_chat(chat.clone());
        let docs = vec![
            candidate(1, "A", "A\nrep"),
            candidate(2, "B", "B\nrep"),
            candidate(3, "C", "C\nrep"),
        ];
        let screen = ScreenOpts {
            llm_skip_final: true,
            llm_final_ce: true,
            llm_batch_docs: 2,
            llm_screen_concurrency: 1,
            llm_screen_pick: 5,
            ..ScreenOpts::OFF
        };
        let mut failed = 0u32;
        let out = llm_select_shortlist(
            &inf,
            &pool,
            Tenant::new(Uuid::from_u128(1)).unwrap().into(),
            None,
            "q",
            &docs,
            5,
            "prompt",
            "strict",
            screen,
            false,
            4,
            &ScreenScores::default(),
            &mut failed,
        )
        .await
        .expect("skip_final long shortlist returns the screening picks");
        assert_eq!(out, vec![id(1), id(3)]);
        assert_eq!(chat.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn screen_direct_with_screen_docs_zero_runs_the_normal_selection() {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect_lazy("postgres://nobody:nothing@127.0.0.1:1/none")
            .expect("lazy pool");
        // SCREEN_DOCS=0 with SCREEN_DIRECT=true and FINAL_CE=true: the screen never ran, so the
        // normal path must run (the CE attempt fails here and falls back to the LLM ordering
        // call, which returns doc 2). The buggy direct early return would have returned [1, 2]
        // in retrieval order without any CE or LLM ordering.
        let screen = ScreenOpts {
            docs: 0,
            shortlist_docs: 40,
            screen_direct: true,
            llm_final_ce: true,
            llm_batch_docs: 10,
            ..ScreenOpts::OFF
        };
        let direct = screen_direct_eligible(&screen, 0, true);
        assert!(!direct, "SCREEN_DOCS=0 is never direct");
        let chat = std::sync::Arc::new(ReplyChat {
            reply: r#"{"docs":[2]}"#.to_string(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let inf = InferenceHandle::in_process(
            Box::new(crate::inference::FakeEmbedder),
            Box::new(MarkerReranker),
        )
        .with_chat(chat.clone());
        let docs = vec![
            candidate(1, "A", "A\nFAIL rep"),
            candidate(2, "B", "B\nFAIL rep"),
        ];
        let mut failed = 0u32;
        let out = llm_select_shortlist(
            &inf,
            &pool,
            Tenant::new(Uuid::from_u128(1)).unwrap().into(),
            None,
            "q",
            &docs,
            2,
            "prompt",
            "strict",
            screen,
            direct,
            4,
            &ScreenScores::default(),
            &mut failed,
        )
        .await
        .expect("normal selection path");
        assert_eq!(out, vec![id(2)]);
        assert_eq!(
            chat.calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "the LLM ordering call ran"
        );
    }

    #[tokio::test]
    async fn direct_selection_returns_the_screen_order_without_a_ce_call() {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect_lazy("postgres://nobody:nothing@127.0.0.1:1/none")
            .expect("lazy pool");
        let screen = ScreenOpts {
            docs: 10,
            shortlist_docs: 10,
            screen_direct: true,
            llm_final_ce: true,
            llm_batch_docs: 10,
            ..ScreenOpts::OFF
        };
        assert!(screen_direct_eligible(&screen, 0, true));
        struct FailingReranker;
        impl crate::inference::Reranker for FailingReranker {
            fn score(&mut self, _query: &str, _passages: &[String]) -> Result<Vec<f32>> {
                Err(StrataError::GenerationUnavailable("must not rerank".into()))
            }
        }
        let inf = InferenceHandle::in_process(
            Box::new(crate::inference::FakeEmbedder),
            Box::new(FailingReranker),
        );
        let docs = vec![
            candidate(1, "A", "A\nrep"),
            candidate(2, "B", "B\nrep"),
            candidate(3, "C", "C\nrep"),
        ];
        let mut failed = 0u32;
        let out = llm_select_shortlist(
            &inf,
            &pool,
            Tenant::new(Uuid::from_u128(1)).unwrap().into(),
            None,
            "q",
            &docs,
            2,
            "prompt",
            "strict",
            screen,
            true,
            4,
            &ScreenScores::default(),
            &mut failed,
        )
        .await
        .expect("direct selection");
        assert_eq!(out, vec![id(1), id(2)], "top_k of the screen order");
    }

    #[tokio::test]
    async fn llm_final_ordering_retries_only_the_final_step_with_the_same_pairs() {
        struct SequenceChat {
            replies: std::sync::Mutex<Vec<String>>,
            prompts: std::sync::Mutex<Vec<String>>,
        }
        impl crate::inference::Chat for SequenceChat {
            fn complete<'a>(
                &'a self,
                messages: &'a [ChatMessage],
                _max_tokens: u32,
                _routed: Option<&'a crate::clients::chat::RouterIdentity>,
            ) -> crate::routing::BoxFut<'a, Result<String>> {
                self.prompts
                    .lock()
                    .expect("lock")
                    .push(messages[0].content.clone());
                let reply = {
                    let mut replies = self.replies.lock().expect("lock");
                    if replies.is_empty() {
                        String::new()
                    } else {
                        replies.remove(0)
                    }
                };
                Box::pin(async move {
                    if reply.is_empty() {
                        Err(StrataError::GenerationUnavailable("no reply".into()))
                    } else {
                        Ok(reply)
                    }
                })
            }
            fn complete_stream<'a>(
                &'a self,
                messages: &'a [ChatMessage],
                max_tokens: u32,
                routed: Option<&'a crate::clients::chat::RouterIdentity>,
                _on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
            ) -> crate::routing::BoxFut<'a, Result<String>> {
                self.complete(messages, max_tokens, routed)
            }
            fn health(&self) -> crate::routing::BoxFut<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }
        let chat = std::sync::Arc::new(SequenceChat {
            replies: std::sync::Mutex::new(vec![
                r#"{"docs":[]}"#.to_string(),
                r#"{"docs":[2]}"#.to_string(),
            ]),
            prompts: std::sync::Mutex::new(Vec::new()),
        });
        let inf = InferenceHandle::fake().with_chat(chat.clone());
        let docs = vec![
            (id(1), "doc one".to_string()),
            (id(2), "doc two".to_string()),
        ];
        let out = llm_final_ordering(&inf, "q", &docs, "normal", "strict", 100, 5)
            .await
            .expect("retry succeeds");
        assert_eq!(out, vec![id(2)]);
        let prompts = chat.prompts.lock().expect("lock").clone();
        assert_eq!(prompts, vec!["normal".to_string(), "strict".to_string()]);
    }

    #[tokio::test]
    async fn llm_screen_picks_retries_a_failed_batch_and_records_a_permanent_failure() {
        let pairs: Vec<(Uuid, String)> = (1u128..=2).map(|n| (id(n), format!("doc {n}"))).collect();
        let screen = ScreenOpts {
            llm_batch_docs: 1,
            llm_screen_concurrency: 1,
            llm_screen_pick: 5,
            ..ScreenOpts::OFF
        };
        // The first call fails once, its retry succeeds; the second batch succeeds immediately.
        let chat = std::sync::Arc::new(FlakyChat {
            fail_first: 1,
            calls: std::sync::atomic::AtomicUsize::new(0),
            reply: r#"{"docs":[1]}"#.to_string(),
        });
        let inf = InferenceHandle::fake().with_chat(chat.clone());
        let mut failed = 0u32;
        let picks = llm_screen_picks(&inf, "q", &pairs, screen, &mut failed).await;
        assert_eq!(picks, vec![id(1), id(2)]);
        assert_eq!(failed, 0);
        assert_eq!(chat.calls.load(std::sync::atomic::Ordering::SeqCst), 3);

        // A permanently failing batch is retried once, dropped, and counted.
        let chat = std::sync::Arc::new(FlakyChat {
            fail_first: usize::MAX,
            calls: std::sync::atomic::AtomicUsize::new(0),
            reply: r#"{"docs":[1]}"#.to_string(),
        });
        let inf = InferenceHandle::fake().with_chat(chat.clone());
        let mut failed = 0u32;
        let picks = llm_screen_picks(&inf, "q", &pairs, screen, &mut failed).await;
        assert!(picks.is_empty());
        assert_eq!(failed, 2);
        assert_eq!(chat.calls.load(std::sync::atomic::Ordering::SeqCst), 4);
    }

    struct FlakyReranker {
        fail_first: usize,
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl crate::inference::Reranker for FlakyReranker {
        fn score(&mut self, _query: &str, passages: &[String]) -> Result<Vec<f32>> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n < self.fail_first {
                return Err(StrataError::GenerationUnavailable(
                    "flaky rerank batch".to_string(),
                ));
            }
            Ok(vec![0.5; passages.len()])
        }
    }

    struct MarkerReranker;

    impl crate::inference::Reranker for MarkerReranker {
        fn score(&mut self, _query: &str, passages: &[String]) -> Result<Vec<f32>> {
            if passages.iter().any(|p| p.contains("FAIL")) {
                return Err(StrataError::GenerationUnavailable("FAIL batch".to_string()));
            }
            Ok(vec![0.75; passages.len()])
        }
    }

    #[tokio::test]
    async fn rerank_screen_retries_once_and_falls_back_per_batch() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let inf = InferenceHandle::in_process(
            Box::new(crate::inference::FakeEmbedder),
            Box::new(FlakyReranker {
                fail_first: 1,
                calls: calls.clone(),
            }),
        );
        let passages = vec!["a".to_string(), "b".to_string()];
        let out = rerank_screen(&inf, "q", &passages).await;
        assert_eq!(out.scores, vec![0.5, 0.5]);
        assert_eq!(out.failed_batches, 0);
        assert_eq!(out.total_batches, 1);
        assert!(!out.all_failed());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);

        // Permanent failure: the batch is retried once, then its documents get f32::MIN. Every
        // batch failed, which is reported explicitly so the caller takes the retrieval-order
        // fallback instead of ranking f32::MIN placeholders.
        let inf = InferenceHandle::in_process(
            Box::new(crate::inference::FakeEmbedder),
            Box::new(FlakyReranker {
                fail_first: usize::MAX,
                calls: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            }),
        );
        let out = rerank_screen(&inf, "q", &passages).await;
        assert_eq!(out.scores, vec![f32::MIN, f32::MIN]);
        assert_eq!(out.failed_batches, 1);
        assert_eq!(out.total_batches, 1);
        assert!(out.all_failed());
    }

    #[tokio::test]
    async fn rerank_batched_keeps_successful_batches_when_one_batch_fails_permanently() {
        // 45 passages => 3 batches of 20/20/5; the middle batch carries "FAIL" and fails after
        // its retry, while the first and third batches succeed.
        let mut passages: Vec<String> = (0..45).map(|i| format!("passage {i}")).collect();
        passages[25] = "FAIL passage".to_string();
        let inf = InferenceHandle::in_process(
            Box::new(crate::inference::FakeEmbedder),
            Box::new(MarkerReranker),
        );
        let scores = rerank_batched(&inf, "q", &passages, 1).await.unwrap();
        assert_eq!(scores.len(), 45);
        assert!(scores[..20].iter().all(|s| *s == 0.75));
        assert!(scores[20..40].iter().all(|s| *s == f32::MIN));
        assert!(scores[40..].iter().all(|s| *s == 0.75));
        // Every batch failing keeps the existing Err fallback.
        let all_fail: Vec<String> = (0..25).map(|_| "FAIL".to_string()).collect();
        assert!(rerank_batched(&inf, "q", &all_fail, 1).await.is_err());
    }
}

#[cfg(test)]
mod llm_parse_tests {
    use super::*;

    #[test]
    fn parse_doc_selection_accepts_object_array_fence_and_bare_list() {
        assert_eq!(
            parse_doc_selection(r#"{"docs":[3,1]}"#).unwrap(),
            vec![3, 1]
        );
        assert_eq!(
            parse_doc_selection("```json\n{\"docs\":[2]}\n```").unwrap(),
            vec![2]
        );
        assert_eq!(
            parse_doc_selection("Answer: [4, 5] done").unwrap(),
            vec![4, 5]
        );
        assert_eq!(parse_doc_selection("1, 4, 7").unwrap(), vec![1, 4, 7]);
        assert_eq!(
            parse_doc_selection(r#"{"docs":[]}"#).unwrap(),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn parse_doc_selection_rejects_replies_without_a_numeric_selection() {
        for reply in [
            "",
            "   ",
            "I am not sure which documents help.",
            "Document one looks relevant (see 3).",
            "{\"docs\":\"none\"}",
        ] {
            assert!(parse_doc_selection(reply).is_err(), "{reply:?}");
        }
    }
}
