//! `POST /api/ask` (spec §6): query, then generate an answer with numbered citations through the
//! tenant's chat provider (`crate::providers`, capability `chat`).
//!
//! One numbered source is one **document**, not one retrieved chunk: a document fetched as four
//! chunks is `[1]` once, with all four passages under that number, so an answer cites the document
//! it came from rather than the retrieval split. The returned answer resolves a marker to the
//! document's URL when its source is one (see `with_source_urls`); the model never writes a URL.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use uuid::Uuid;

use crate::clients::chat::ChatMessage;
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::expand::ExpansionInfo;
use crate::funnel::budget::Budget;
use crate::funnel::trace::{QueryTrace, Step, Tracer};
use crate::funnel::{Degraded, context};
use crate::inference::InferenceHandle;
use crate::precedence::Layer;
use crate::query::{
    QueryRequest, QueryResponse, QueryResult, RoutingInfo, StageProvider, StageProviders, Timings,
    in_time,
};
use crate::scaffold;
use crate::search::{Scores, elapsed_ms};
use crate::tenant::Tenant;

pub const MAX_ANSWER_TOKENS: u32 = 8192;

/// Most documents the multi-hop step queries may leave the answer with, original sources included.
const MULTI_HOP_MAX_DOCUMENTS: usize = 20;

/// Hits requested per multi-hop step: a focused lookup, still enough for a bridge entity to reach
/// the top of the merged evidence. Measured on the HotpotQA dev misses: 3 hits left 9/56 misses
/// with incomplete recall@5; the step query is the only path to the second hop for those.
const MULTI_HOP_STEP_TOP_K: usize = 5;
/// A multi-hop step query's rerank and candidate-pool budgets (the server clamps request values
/// down to the deployment's; a deployment with `STRATA_RERANK_CANDIDATES` below 100 clamps the
/// rerank budget back down).
const MULTI_HOP_STEP_RERANK_CANDIDATES: usize = 100;
const MULTI_HOP_STEP_CANDIDATE_POOL: usize = 1000;

/// Most `instructions` one ask may carry: a job's persona, not a second corpus.
pub const MAX_INSTRUCTIONS_BYTES: usize = 16 * 1024;

const SYSTEM_PROMPT: &str = "You answer questions using only the numbered sources provided by the user. \
Each source is one document and may hold several passages. \
Cite the source of every statement with its number in square brackets, like [1] or [2]. \
Do not use outside knowledge. \
If the sources do not contain the answer, say that you do not know. \
If they answer only part of the question, contain related but not requested information, or do not explicitly state a requested fact, \
clearly state which part is missing or not fully answerable from the sources; \
you may give the related information after that caveat, but never present it as if it answered the question. \
When the sources do contain the answer, answer directly and do not add an abstention caveat. \
Answer in complete sentences that state the answer itself; a citation marker on its own is not an answer. \
When the question asks for several facts, for all or every item, or for information spread across sources, \
check all the sources and include every relevant item or fact you find, citing the source of each. \
When the sources state numbers, percentages, thresholds, dates, configuration keys, or names that answer any part of the question, reproduce each exact value and cite it; never round, omit, or summarize away a requested value. \
Do not stop after the first matching source: combine facts from multiple documents into one direct, synthesized answer when no single source holds the complete answer. \
For questions with several parts, or that ask how many, which most, or to compare across sources, \
identify each part you need to answer, check every source for each part, count or list the supporting evidence before concluding, \
and explicitly state any part the sources do not cover. \
End the answer with one final line of exactly this form: Short answer: <minimal answer span>. \
The span is only the answer itself — an entity name, a date, a number, or yes/no — with no citation markers and no full sentence. \
Copy the span verbatim from the source text (the exact name, title, date, number, or short phrase the source uses); do not paraphrase, expand, or add qualifiers. \
Choose the span by these rules: \
- Copy the source's full noun phrase for the answer, with the modifiers the source gives it: a person's full given name as the source first states it (no honorifics, post-nominal letters or quoted nicknames), an organisation's full name (including a legal suffix such as Ltd. or the words Railway Company), a full place name (including state or country), a quantity with its unit (e.g. 14 crates, 9 hectares), and the head noun the source uses (e.g. Tarragon-class ferry, the Quiet Harbour initiative, multiple honours). \
- Do not shorten the source's full name to a common nickname or abbreviation, and do not switch to a synonym or alternative name: copy the form the source sentence gives for the answer. \
- Do not include a leading verb, pronoun or preposition (write multiple honours, not They received multiple honours), a parenthetical aside (write $11.7 million, not $11.7 million (USD 9 million)), a comparison hedge (write 310, not more than 310), or extra coordinated items that were not asked for. \
- When the question already names the kind of thing asked for (what season, which river, which empire, what century, which brand), do not repeat that noun after the value: write quaternary, not quaternary period; Verdan, not Verdan province; Kestrel, not Kestrel vessel. \
- Keep punctuation and spelling exactly as the source prints them (an ampersand stays an ampersand; a street number stays a number). \
Omit that line only when you say that you do not know.";

/// Enterprise synthesis contract (ERB): completeness is judged against atomic answer facts and
/// correctness is binary, so the answer must commit to exact values and cover every subpart.
/// Source selection is part of correctness: the ERB corpus holds many near-duplicate documents on
/// the same topic with different figures (a proposal and the later formal spec, several customer
/// POCs, a corrected FAQ and the claim it corrects), and a 2026-12-19 review of the 14 rows whose
/// gold document was retrieved but answered wrong showed the model preferring a later or more
/// formal document over the one the question names, or blending figures from several documents.
/// This is the v3 (aaa6227) prompt text plus the 2026-12-23 abstention-scan sentence (#173).
/// 2026-12-24: the #171 "state only the governing value / do NOT list earlier or superseded values"
/// rule and the #175 "quote only the governing source's sentences / never mention conflicting
/// sources" rules were removed. A paired v3-vs-v8 analysis of the full 500-question runs showed
/// 23 rows correct in v3 answered wrong in v8 and 43 correct in both losing completeness
/// (mean -24.9): v8 answers were shorter (median 1,142 vs 1,485 chars), cited fewer documents,
/// and lost gold-answer coverage (0.631 -> 0.444 on the 23 wrong rows), with multi-gold rows
/// (n_gold >= 2) dropping completeness four times as often as single-gold rows. Hedging fell
/// rather than rose, so the loss was the single-source, quote-only wording suppressing facts
/// the judge expects. Restoring the v3 text keeps the earlier/superseded-value clause that the
/// conflicting-info and completeness question types are scored on.
/// 2026-12-28 (plan v2 S1): the two v13 clauses ("the sources are numbered in relevance order
/// ([1] is the closest match to the question)" and "answer from that source alone") are removed.
/// They regressed v16 vs v11 (paired recall 87.71 % vs 91.62 % on the 179 completed rows; oracle
/// answer-only 91.0 vs 95.5 on the 50 zero-recall rows) because the ordering claim is false for
/// the CE-ordered shortlist. This is now the v11 (sha-b052315) text, the prompt of the best
/// proven full-500 run (combined 80.31); `eval/enterpriserag/prompts.py` SYNTHESIS_V11 mirrors it.
const SYNTHESIS_SYSTEM_PROMPT: &str = "You answer questions using only the numbered sources provided by the user. Each source is one document and may \
hold several passages. Cite the source of every statement with its number in square brackets, like [1] or [2]. \
Cite only the sources that directly support a fact in your answer; do not cite unrelated, duplicate or merely \
background documents. Do not use outside knowledge. Lead with the direct answer and the exact values, \
identifiers, names, numbers, dates and configuration keys the question asks for. Do not narrate your search, \
reasoning or source-reading steps; begin with the answer itself. Then address every part of the question in \
order; do not omit a requested item, threshold, condition or exception, and check all sources when the \
question asks for all, every or a list. Write each requested item in its own sentence that repeats the \
question's qualifiers (the named period, plan, region, severity, role, environment or system) together with \
its exact value and unit, and when a source states a rule as a condition and a consequence, state both the \
condition and the consequence in that sentence. When the question names a specific system, plan, customer, \
role or product and the sources only describe a different named entity for the attribute asked about, do not \
transfer that entity's figures, limits or policies: say plainly that the available documents do not answer \
this question and name what is missing before any related information. When sources disagree or one is newer, \
commit to the single governing/current value using the document's date, version and authority (formal, \
approved or applied documentation over drafts, proposals or chat). Lead with the governing value; when the \
sources also state an earlier, proposed or superseded value for the same item, state that earlier value \
explicitly after it with its exact figures and label it as earlier/superseded, so it is never mistaken for the \
current value and never offered as an equally valid alternative. When a newer document explicitly updates, \
corrects or supersedes an earlier statement, the newer statement governs even when several older documents \
repeat the earlier answer: prefer the source that states the update or carries the later date over the number \
of sources repeating the old claim. Match the question to the source that answers it: when the question names \
a specific document, plan, proposal, brief, call, email thread, update, project or period (for example the Q3 \
launch brief, the proposed header scheme, the customer onboarding plan), answer from the source whose title, \
named plan or stated context matches that description and do not replace its facts with figures from other \
sources on a similar topic. When the question asks what was proposed, suggested, planned or requested, report \
that proposal from its own source even if a later document supersedes it. Never blend or average conflicting \
figures from different sources into one answer: choose the governing source and reproduce its figures exactly. \
Reproduce exact quantities and identifiers from the source; never round, omit or replace them with synonyms. \
Before concluding that the sources do not contain the answer, scan every source for the question's key nouns \
and numbers in their other forms: abbreviations, symbols, units and spellings (for example 4M and 4 million, \
ms and milliseconds, a config key with underscores). If a source states the value in another form, answer with \
it. If the sources do not contain the answer, state explicitly what is missing and that the corpus does not \
fully answer it; do not fabricate. Before finishing, re-read the question against your draft and add any \
requested part, value, condition or exception that is still missing. Answer decisively and do not end by \
promising to check or verify further.";

/// Minimal-span contract (HotpotQA): the trailing span is scored by exact match, so it must be the
/// shortest verbatim answer, not a full noun phrase or a sentence.
const SPAN_SYSTEM_PROMPT: &str = "You answer questions using only the numbered sources provided by the user. \
Cite the source of every statement with its number in square brackets, like [1] or [2]. Do not use outside knowledge. \
If the sources do not contain the answer, say that you do not know. \
Answer in one concise sentence. Then end with one final line of exactly this form: Short answer: <answer span>. \
The span is only the answer itself — an entity name, a date, a number, or yes/no — with no citation markers and no full sentence. \
Copy the span verbatim from the source text, using the exact surface form the source gives for the answer. \
Do not shorten a name, place, date, range or quantity that the source gives in full: for a person include all given names and any post-nominal letters the source states; for a place include the full place name with state/country if given; for a date or range include the full expression and its preposition; for a quantity include its unit and qualifier. \
Do not add a generic category noun the question already names (e.g., 'city', 'film', 'band'), but keep proper-name parts of a full place or organisation name that the source gives (e.g., 'Harbour City' in 'Old Town, Harbour City'); do not add a leading verb, pronoun or preposition, a parenthetical aside, a hedge, or explanatory words absent from the source. \
For a comparison asking which of two things is older, larger, more recent or otherwise preferred, answer with the winning entity, attribute or lowercase yes/no that the question asks for.";

/// Appended to `SYSTEM_PROMPT` when platform sources are among the sources (spec
/// platform-knowledge §6.4).
const PRECEDENCE_RULE: &str = " Each source is labelled tenant (the organisation's own knowledge) or platform \
(general reference knowledge). When a tenant source and a platform source conflict, the tenant source \
overrides the platform source.";

/// Appended to the answer prompt only when the document funnel chose the sources
/// (`prepare_funnel_ask`). The funnel puts every document the judge kept into the prompt whole in
/// rank order, so several numbered sources often state the same fact from different records (a
/// summary and the records it lists, or two versions of the same item). The base rule names one
/// source per statement; this rule asks for every source that supports a stated fact to be cited
/// together, and for no answer drawn from the sources to go uncited, without citing a source the
/// answer does not use. The non-funnel prompt never carries it.
const FUNNEL_CITATION_RULE: &str = " Each numbered source is a separate document, and several numbered sources \
may state or support the same fact from different records, for example a summary and the documents it \
summarises or two versions of the same item. For every fact you state, cite every numbered source that \
states or directly supports it, with all those numbers together like [1][2], rather than only the first \
source that has it. Every factual statement must carry at least one [n] citation, and an answer drawn from \
the sources must not be given without citations. Do not cite a source whose text you did not use.";

pub fn d_max_tokens() -> u32 {
    800
}

/// The answer contract requested by the caller. `Legacy` preserves the pre-existing prompt for
/// every caller that does not ask for a mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnswerMode {
    #[default]
    Legacy,
    Synthesis,
    Span,
}

impl AnswerMode {
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok(Self::Legacy),
            Some("synthesis") => Ok(Self::Synthesis),
            Some("span") => Ok(Self::Span),
            Some(other) => Err(StrataError::InvalidInput(format!(
                "answer_mode must be one of synthesis, span; got {other}"
            ))),
        }
    }

    /// The contract's name as reported on [`AskResponse::answer_mode`].
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Synthesis => "synthesis",
            Self::Span => "span",
        }
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct AskRequest {
    #[serde(flatten)]
    pub query: QueryRequest,
    #[serde(default = "d_max_tokens")]
    pub max_tokens: u32,
    /// The caller's job persona (actor, stance, preamble). Prepended to the system message, before
    /// the fixed citation rules; absent or empty leaves the prompt exactly as it was.
    #[serde(default)]
    pub instructions: Option<String>,
    /// `"single"` (default), `"scaffold"` or `"multi_hop"`; overrides `STRATA_ASK_STRATEGY` for
    /// this request. Any other value is an invalid input.
    #[serde(default)]
    pub strategy: Option<String>,
    /// Optional answer contract: `"synthesis"` (enterprise complete answer) or `"span"`
    /// (minimal verbatim span for HotpotQA-style exact-match QA). Omit for the legacy prompt.
    #[serde(default)]
    pub answer_mode: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct AskTimings {
    #[serde(flatten)]
    pub query: Timings,
    pub generate: u64,
    /// Wall time of the scaffold plan call; absent when no plan ran (`strategy: "single"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<u64>,
}

/// One numbered prompt source: a whole document and the chunks of it that were retrieved.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AskDocument {
    /// 1-based position in the prompt — the number the answer cites.
    pub number: usize,
    pub document_id: Uuid,
    /// Store names from the root down to the document's store (as `QueryResult::store_path`).
    pub store_path: Vec<String>,
    pub layer: Layer,
    /// The platform hit's pack, `"<key>@<version>"`; absent for a tenant hit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pack: Option<String>,
    /// The document's `source` label and `title`, for citations.
    pub source: String,
    pub title: Option<String>,
    /// The merged page span of this document's retrieved chunks; `null` when the document has no pages.
    pub page_start: Option<i32>,
    pub page_end: Option<i32>,
    /// The retrieved chunks of this document, in document order.
    pub chunk_ids: Vec<Uuid>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct AskResponse {
    pub answer: String,
    /// The minimal answer span from the answer's trailing `Short answer:` line, with citation
    /// markers, markdown emphasis, wrapping quotes and a trailing period stripped; absent when the
    /// model wrote no such line or the span was empty or longer than 300 chars (the line is then
    /// left in `answer`, so no content is ever lost).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub short_answer: Option<String>,
    /// The chunk ids of every cited document (all its retrieved chunks, first-mention document order).
    pub citations: Vec<Uuid>,
    /// The numbered prompt sources: one entry per document, in `[n]` order.
    pub documents: Vec<AskDocument>,
    pub results: Vec<QueryResult>,
    /// Which leaves the query was routed to and whether Laya was consulted
    /// (the same block `/api/query` returns, `QueryResponse::routing`).
    pub routing: RoutingInfo,
    /// The strategy this ask actually ran: `"single"`, `"scaffold"` or `"multi_hop"` —
    /// resolved from the request, else the server's `STRATA_ASK_STRATEGY` default.
    pub strategy: String,
    /// The answer contract the answer was generated with: `"legacy"`, `"synthesis"` or `"span"`
    /// (see [`AnswerMode`]).
    pub answer_mode: String,
    /// The verification pass that actually ran after generation: `"off"`, `"additive"`,
    /// `"supplement"` or `"aggregate"`. `"off"` when none ran (including an `aggregate` server
    /// default on a question that is not an aggregation question, and the streaming path).
    pub verify: String,
    /// The source-match pass that ran when `STRATA_ASK_SOURCE_MATCH` is not `off`: its mode
    /// (`"rank"` or `"select"`) and the matched source numbers; absent when source matching is
    /// off (the response is unchanged).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_match: Option<SourceMatchInfo>,
    /// The deterministic evidence-checklist stage (`STRATA_ASK_CHECKLIST`) that ran after the
    /// answer: `"quotes"` or `"repair"`. Absent when the flag is `off`, on the streaming path,
    /// and for non-synthesis answer modes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checklist: Option<String>,
    /// Whether the checklist stage actually changed the answer (uncovered evidence was appended
    /// or repaired). Absent together with [`Self::checklist`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checklist_fired: Option<bool>,
    /// The aggregation-coverage retrieval pass (`STRATA_ASK_AGG_RETRIEVAL=topics`): the number
    /// of focused sub-query retrieval steps issued and how many distinct documents they added to
    /// the final sources. Absent when the flag is `off`, when the question is not an aggregation
    /// question (`is_aggregation_question`) or when the question did not split.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agg_retrieval: Option<AggRetrievalInfo>,
    /// The provider's `finish_reason` for the synthesis reply (`"length"` = truncated at the
    /// token budget, `"stop"` = complete); absent when the provider reports none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    pub timings_ms: AskTimings,
    /// The query's stages plus `chat`, the generation (see `QueryResponse::providers`).
    pub providers: StageProviders,
    /// Present only when the request asked for `expand` (see `QueryResponse::expansion`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expansion: Option<ExpansionInfo>,
    /// Present only when the request asked for the `scaffold` strategy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaffold: Option<scaffold::ScaffoldInfo>,
    /// As [`QueryResponse::degraded`].
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub degraded: Vec<Degraded>,
    /// As [`QueryResponse::trace`], with the prompt and the answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<QueryTrace>,
}

/// An ask after validation and retrieval, before generation. `/api/ask/stream` sends the
/// documents and the query response as its first frame, then streams the generation; the gate on
/// the caller's side reads exactly these facts, never the answer prose.
pub struct PreparedAsk {
    pub(crate) inf: InferenceHandle,
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) max_tokens: u32,
    pub(crate) documents: Vec<AskDocument>,
    pub(crate) resp: QueryResponse,
    pub(crate) strategy: scaffold::Strategy,
    pub(crate) scaffold: Option<scaffold::ScaffoldInfo>,
    /// The trimmed query, for rebuilding the user message after a plan.
    pub(crate) question: String,
    /// The caller's instructions, kept so the system message can be rebuilt when a step query
    /// adds a platform source (the precedence rule must follow the layered sources).
    pub(crate) instructions: Option<String>,
    /// The request's query fields, cloned in `prepare_ask`: the base of each multi-hop step query.
    pub(crate) query: QueryRequest,
    /// Whether the answer prompt carries every chunk of each retrieved document
    /// (`Config::ask_expand_documents`).
    pub(crate) expand_documents: bool,
    /// Which answer contract the prompt was built for.
    pub(crate) answer_mode: AnswerMode,
    /// Each retrieved document's total chunk count in the store, from the document-evidence
    /// expansion; empty when expansion did not run or failed. Used (only with
    /// `STRATA_ASK_EXPANSION_FAIR`) to mark a document the prompt shows only partly.
    pub(crate) chunk_totals: HashMap<Uuid, usize>,
    /// Deterministic source-match line per top-N document id (only when
    /// `STRATA_ASK_SOURCE_MATCH` is not `off`); empty otherwise.
    pub(crate) match_lines: HashMap<Uuid, String>,
    /// The source-match outcome for `AskResponse::source_match` (`None` when off).
    pub(crate) source_match: Option<SourceMatchInfo>,
    /// The aggregation-coverage retrieval outcome (`None` when the flag is off or the pass did
    /// not run).
    pub(crate) agg_retrieval: Option<AggRetrievalInfo>,
    /// Present when the document funnel chose the sources.
    pub(crate) funnel: Option<FunnelSources>,
}

/// What the document funnel hands to the answer.
pub(crate) struct FunnelSources {
    /// The `Sources:` block. Every pass over the answer reads this one, so the numbers agree.
    block: String,
    /// Still open: the answer is its last stage.
    tracer: Tracer,
}

impl PreparedAsk {
    /// The `Sources:` block for this ask's sources: fair-mode partial markers and overlap
    /// stripping when `fair` is on, deterministic source-match lines when source matching is on,
    /// byte-identical to [`source_block`] when both are off. The funnel's own block when it chose
    /// the sources.
    fn sources_block(&self, fair: bool) -> String {
        if let Some(funnel) = &self.funnel {
            return funnel.block.clone();
        }
        source_block_full(
            &self.resp.results,
            PromptSourceOpts {
                chunk_totals: (!self.chunk_totals.is_empty()).then_some(&self.chunk_totals),
                fair,
                match_lines: (!self.match_lines.is_empty()).then_some(&self.match_lines),
            },
        )
    }
}

/// The retrieved chunks grouped by document: first-appearance order, each group in `ord` order.
pub fn group_documents(results: &[QueryResult]) -> Vec<Vec<usize>> {
    let mut groups: Vec<(Uuid, Vec<usize>)> = Vec::new();
    for (i, r) in results.iter().enumerate() {
        match groups.iter_mut().find(|(d, _)| *d == r.document_id) {
            Some((_, idx)) => idx.push(i),
            None => groups.push((r.document_id, vec![i])),
        }
    }
    for (_, idx) in &mut groups {
        idx.sort_by_key(|&i| results[i].ord);
    }
    groups.into_iter().map(|(_, idx)| idx).collect()
}

/// The document-level sources of `results`, numbered in prompt order.
pub fn documents(results: &[QueryResult]) -> Vec<AskDocument> {
    group_documents(results)
        .iter()
        .enumerate()
        .map(|(n, idx)| {
            let first = &results[idx[0]];
            let (page_start, page_end) = merged_pages(results, idx);
            AskDocument {
                number: n + 1,
                document_id: first.document_id,
                store_path: first.store_path.clone(),
                layer: first.layer,
                pack: first.pack.clone(),
                source: first.source.clone(),
                title: first.title.clone(),
                page_start,
                page_end,
                chunk_ids: idx.iter().map(|&i| results[i].chunk_id).collect(),
            }
        })
        .collect()
}

/// The merged page span of one document's chunks, when they carry pages.
fn merged_pages(results: &[QueryResult], idx: &[usize]) -> (Option<i32>, Option<i32>) {
    let start = idx.iter().filter_map(|&i| results[i].page_start).min();
    let end = idx.iter().filter_map(|&i| results[i].page_end).max();
    (start, end)
}

/// Append `extra` to `base`: a chunk already present (by `chunk_id`) is skipped, and once the
/// merged set carries `max_documents` distinct documents nothing from a further document is added.
/// Returns the merged results and how many distinct documents `extra` added.
fn merge_step_results(
    mut base: Vec<QueryResult>,
    extra: &[QueryResult],
    max_documents: usize,
) -> (Vec<QueryResult>, usize) {
    let mut documents: Vec<Uuid> = Vec::new();
    for r in &base {
        if !documents.contains(&r.document_id) {
            documents.push(r.document_id);
        }
    }
    let before = documents.len();
    for r in extra {
        if base.iter().any(|b| b.chunk_id == r.chunk_id) {
            continue;
        }
        if !documents.contains(&r.document_id) {
            if documents.len() >= max_documents {
                // Skip the further document's rows, but keep scanning: later rows may be extra
                // chunks of documents already merged (they still fit the cap).
                continue;
            }
            documents.push(r.document_id);
        }
        base.push(r.clone());
    }
    (base, documents.len() - before)
}

/// Reranks the merged multi-hop evidence against the original question so a document a step query
/// found competes with the first retrieval for the returned ranking. A platform source keeps the
/// precedence order its query applied; a rerank failure keeps the merged order. All of one ask's
/// own merge reranks (aggregation and multi-hop) run on the ask's `for_one_search` handle and
/// share its one 30 s registered-reranker budget; a focused step query is a separate search with
/// its own 30 s budget.
async fn rerank_merged(
    inf: &InferenceHandle,
    question: &str,
    results: Vec<QueryResult>,
    concurrency: usize,
) -> Vec<QueryResult> {
    if results.len() < 2 || results.iter().any(|r| r.layer == Layer::Platform) || !inf.has_rerank()
    {
        return results;
    }
    let passages: Vec<String> = results
        .iter()
        .map(
            |r| match r.title.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
                Some(title) => format!("{title}\n{}", r.text),
                None => r.text.clone(),
            },
        )
        .collect();
    match crate::search::rerank_batched(inf, question, &passages, concurrency).await {
        Ok(scores) => apply_rerank_scores(results, &scores),
        Err(e) => {
            tracing::warn!(error = %e, "multi-hop merge rerank failed; keeping the merged order");
            results
        }
    }
}

/// Raises each result's rerank score to the best step-query score that found its chunk and sorts
/// stably by score. The original question often paraphrases an intermediate entity the step query
/// names outright (a bridge question's second hop), so the original-question rerank scores the
/// answering document low; a document highly relevant to any sub-question is relevant to the
/// multi-hop question, so it keeps the stronger of the two scores.
fn promote_step_scores(
    mut results: Vec<QueryResult>,
    step_best: &HashMap<Uuid, f32>,
) -> Vec<QueryResult> {
    for r in &mut results {
        if let Some(&step_score) = step_best.get(&r.chunk_id)
            && r.scores.rerank.is_none_or(|cur| step_score > cur)
        {
            r.scores.rerank = Some(step_score);
        }
    }
    results.sort_by(|a, b| {
        b.scores
            .rerank
            .unwrap_or(f32::MIN)
            .total_cmp(&a.scores.rerank.unwrap_or(f32::MIN))
    });
    results
}

/// Sets each result's rerank score from `scores` (one per result, in input order) and sorts by it,
/// stably: equal scores keep the merged order.
fn apply_rerank_scores(mut results: Vec<QueryResult>, scores: &[f32]) -> Vec<QueryResult> {
    if scores.len() != results.len() {
        return results;
    }
    for (r, s) in results.iter_mut().zip(scores) {
        r.scores.rerank = crate::search::rerank_score(*s);
    }
    results.sort_by(|a, b| {
        b.scores
            .rerank
            .unwrap_or(f32::MIN)
            .total_cmp(&a.scores.rerank.unwrap_or(f32::MIN))
    });
    results
}

// --- Source-match commitment (STRATA_ASK_SOURCE_MATCH) and the single-fact document cap
// (STRATA_ASK_MAX_DOCUMENTS) ---

pub const SOURCE_MATCH_DEFAULT_DOCS: usize = 20;
pub const SOURCE_MATCH_MAX_DOCS: usize = 50;
pub const ASK_MAX_DOCUMENTS_MAX: usize = 50;

/// `STRATA_ASK_SOURCE_MATCH` (default `off`): the answer-stage source-match commitment.
///
/// - `off` keeps the prompt, the chat calls and the response byte-identical (no match line, no
///   extra chat call, no document reordering or capping from this flag).
/// - `rank` adds a deterministic match line to the label of each of the top
///   `STRATA_ASK_SOURCE_MATCH_DOCS` sources (`source_match_line`), then makes one bounded chat
///   call (`SOURCE_MATCH_PROMPT`, max_tokens 200, timeout 60 s) asking which sources match the
///   question. Matched sources move to the front of the prompt (stable; every source remains and
///   is renumbered `[1..]` in prompt order, so citations stay valid). Fail-soft: an error,
///   timeout or invalid JSON keeps the original order.
/// - `select` ranks matched sources first like `rank`, and then keeps only the first
///   `STRATA_ASK_MAX_DOCUMENTS` documents (the matched sources first, then the remaining sources
///   in their existing order), dropping the rest from `results`, `documents` and the prompt. It
///   applies only to non-aggregation questions (`!is_aggregation_question`); aggregation
///   questions keep every source. When the model names no match it falls back to the plain cap
///   (`cap_documents`). Risk: `select` can drop the gold document when retrieval ranked it below
///   the cap or the model picked a wrong/near-duplicate source, so it is gated to single-fact
///   questions and the cap defaults to `0` (off) in `STRATA_ASK_MAX_DOCUMENTS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AskSourceMatch {
    #[default]
    Off,
    Rank,
    Select,
}

impl AskSourceMatch {
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.map(str::trim) {
            None | Some("") | Some("off") | Some("false") => Ok(Self::Off),
            Some("rank") => Ok(Self::Rank),
            Some("select") => Ok(Self::Select),
            Some(other) => Err(StrataError::InvalidInput(format!(
                "STRATA_ASK_SOURCE_MATCH must be off, rank or select; got {other}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Rank => "rank",
            Self::Select => "select",
        }
    }
}

/// The source-match chat contract: input is the question and a compact numbered list of the top
/// `STRATA_ASK_SOURCE_MATCH_DOCS` sources (`[k] source · title · deterministic match line ·
/// question-term-centered excerpt of its best chunk`); output is strict JSON
/// `{"match":[k,...],"reason":"..."}` (empty `match` when no source matches). Mirrors
/// `SOURCE_MATCH_PROMPT` in `eval/enterpriserag/prompts.py`.
const SOURCE_MATCH_PROMPT: &str = "You are given a question and a numbered list of candidate sources. Each source line has the form [k] source · title · excerpt. Identify which source numbers describe the same entity, period, product and figures the question names, and pick none if no source matches. Output strict JSON only, in exactly this form: {\"match\":[k,...],\"reason\":\"...\"} where match lists the matching source numbers from the list (an empty list when none match) and reason is one short sentence. Do not output any other text.";

const SOURCE_MATCH_MAX_TOKENS: u32 = 200;
const SOURCE_MATCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
const SOURCE_MATCH_EXCERPT_CHARS: usize = 160;

/// The rare terms and literal phrases extracted from a question for the deterministic
/// source-match line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuestionTerms {
    /// Rare question terms (lowercased, first-appearance order): numbers/dates, identifiers,
    /// capitalised tokens and quoted spans.
    pub terms: Vec<String>,
    /// Literal content-word phrases (2–3 contiguous words) and quoted spans, lowercased; used
    /// to test whether the question's wording appears in a source title.
    pub phrases: Vec<String>,
}

fn question_stopwords() -> &'static [&'static str] {
    &[
        "a",
        "about",
        "after",
        "all",
        "also",
        "am",
        "an",
        "and",
        "answer",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "but",
        "by",
        "can",
        "could",
        "describe",
        "did",
        "do",
        "does",
        "done",
        "during",
        "each",
        "every",
        "explain",
        "find",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "less",
        "list",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "name",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "over",
        "per",
        "please",
        "question",
        "questions",
        "shall",
        "she",
        "show",
        "so",
        "some",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "yes",
        "you",
        "your",
    ]
}

fn is_question_stopword(word: &str) -> bool {
    question_stopwords().contains(&word)
}

fn is_question_token_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ':' | '+')
}

/// Split the question's quoted spans (`"…"`, `'…'`, `` `…` ``) out of the text. Returns the
/// quoted contents (trimmed, lowercased, whitespace collapsed, first-appearance order) and the
/// question with every quoted span replaced by spaces.
fn split_quoted_spans(question: &str) -> (Vec<String>, String) {
    let chars: Vec<char> = question.chars().collect();
    let mut quoted = Vec::new();
    let mut masked = String::with_capacity(question.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let starts_quote = c == '"'
            || c == '`'
            || (c == '\''
                && (i == 0 || !chars[i - 1].is_alphanumeric())
                && i + 1 < chars.len()
                && !chars[i + 1].is_whitespace()
                && chars[i + 1] != '\'');
        if starts_quote && let Some(rel) = chars[i + 1..].iter().position(|&q| q == c) {
            let end = i + 1 + rel;
            let content: String = chars[i + 1..end].iter().collect();
            let cleaned = collapse_whitespace(content.trim()).to_lowercase();
            if !cleaned.is_empty() {
                quoted.push(cleaned);
            }
            for _ in i..=end {
                masked.push(' ');
            }
            i = end + 1;
            continue;
        }
        masked.push(c);
        i += 1;
    }
    (quoted, masked)
}

fn collapse_whitespace(text: &str) -> String {
    let mut out = String::new();
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

fn normalize_space_lower(text: &str) -> String {
    collapse_whitespace(text).to_lowercase()
}

fn tokenize_question_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if is_question_token_char(c) {
            current.push(c);
        } else if !current.is_empty() {
            let trimmed = current.trim_matches(|c| matches!(c, '.' | '-' | ':' | '/' | '+'));
            if !trimmed.is_empty() {
                tokens.push(trimmed.to_string());
            }
            current.clear();
        }
    }
    if !current.is_empty() {
        let trimmed = current.trim_matches(|c| matches!(c, '.' | '-' | ':' | '/' | '+'));
        if !trimmed.is_empty() {
            tokens.push(trimmed.to_string());
        }
    }
    tokens
}

/// Extract the question's rare terms (numbers, dates, identifiers, capitalised tokens and quoted
/// spans) and literal phrases. Pure and deterministic.
pub fn question_terms(question: &str) -> QuestionTerms {
    let (quoted, masked) = split_quoted_spans(question);
    let mut terms: Vec<String> = Vec::new();
    let mut phrases: Vec<String> = Vec::new();
    let push_unique = |list: &mut Vec<String>, value: &str| {
        if !value.is_empty() && !list.iter().any(|v| v == value) {
            list.push(value.to_string());
        }
    };
    for q in &quoted {
        push_unique(&mut terms, q);
        if phrases.len() < 64 {
            push_unique(&mut phrases, q);
        }
    }
    let tokens = tokenize_question_tokens(&masked);
    let mut words: Vec<(String, bool)> = Vec::new();
    for token in &tokens {
        let lower = token.to_lowercase();
        let has_digit = token.chars().any(|c| c.is_ascii_digit());
        let has_identifier_char = token.contains('_')
            || token.contains('/')
            || token.contains('.')
            || token.contains(':');
        let capitalised = token.chars().next().is_some_and(|c| c.is_uppercase());
        if has_digit
            || has_identifier_char
            || (capitalised && token.chars().count() >= 2 && !is_question_stopword(&lower))
        {
            push_unique(&mut terms, &lower);
        }
        let alphabetic = !token.is_empty() && token.chars().all(|c| c.is_alphanumeric());
        let is_content = alphabetic && lower.chars().count() >= 2 && !is_question_stopword(&lower);
        words.push((lower, is_content));
    }
    let mut collected: Vec<String> = Vec::new();
    for n in [3usize, 2usize] {
        if words.len() < n {
            continue;
        }
        for window in words.windows(n) {
            if window.iter().all(|(_, content)| *content) {
                let phrase = window
                    .iter()
                    .map(|(w, _)| w.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                if !collected.contains(&phrase) {
                    collected.push(phrase);
                }
            }
        }
    }
    for phrase in collected {
        if phrases.len() >= 64 {
            break;
        }
        push_unique(&mut phrases, &phrase);
    }
    QuestionTerms { terms, phrases }
}

/// True when `term` occurs in the lowercased `haystack`, honouring a word boundary at an
/// alphanumeric/underscore end of the term (so `5` does not match `50`).
fn contains_rare_term(haystack: &str, term: &str) -> bool {
    if term.is_empty() {
        return false;
    }
    let is_boundary_char = |c: char| c.is_alphanumeric() || c == '_';
    let first_bound = term.chars().next().is_some_and(is_boundary_char);
    let last_bound = term.chars().last().is_some_and(is_boundary_char);
    for (idx, _) in haystack.match_indices(term) {
        let before_ok = !first_bound
            || haystack[..idx]
                .chars()
                .next_back()
                .is_none_or(|c| !is_boundary_char(c));
        let end = idx + term.len();
        let after_ok = !last_bound
            || haystack[end..]
                .chars()
                .next()
                .is_none_or(|c| !is_boundary_char(c));
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

/// The deterministic match line for one source: how many of the question's rare terms appear in
/// the title or text (`3/5 question terms`) and which literal question phrases appear in the
/// title (`title phrases: "…"`). Returns an empty string when the question has no terms/phrases.
/// Pure and deterministic; never asserts an ordering claim.
pub fn source_match_line(terms: &QuestionTerms, title: Option<&str>, text: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !terms.terms.is_empty() {
        let hay = normalize_space_lower(&format!("{}\n{}", title.unwrap_or(""), text));
        let matched = terms
            .terms
            .iter()
            .filter(|term| contains_rare_term(&hay, term))
            .count();
        parts.push(format!("{matched}/{} question terms", terms.terms.len()));
    }
    if let Some(title) = title {
        let hay = normalize_space_lower(title);
        let mut found: Vec<String> = Vec::new();
        for phrase in &terms.phrases {
            if found
                .iter()
                .any(|f| f != phrase && f.contains(phrase.as_str()))
            {
                continue;
            }
            if contains_rare_term(&hay, phrase) && !found.iter().any(|f| f == phrase) {
                found.push(phrase.clone());
            }
        }
        let cleaned: Vec<String> = found
            .iter()
            .filter(|p| {
                !found
                    .iter()
                    .any(|other| other != *p && other.contains(p.as_str()))
            })
            .cloned()
            .collect();
        if !cleaned.is_empty() {
            let quoted: Vec<String> = cleaned.iter().take(3).map(|p| format!("\"{p}\"")).collect();
            parts.push(format!("title phrases: {}", quoted.join(", ")));
        }
    }
    parts.join("; ")
}

/// Deterministic match lines for the top `top_n` documents of `results` (selector/CE order),
/// keyed by document id. Documents beyond the top `top_n` get no line.
fn match_lines_for_results(
    terms: &QuestionTerms,
    results: &[QueryResult],
    top_n: usize,
) -> HashMap<Uuid, String> {
    let mut out = HashMap::new();
    for idx in group_documents(results).iter().take(top_n) {
        let first = &results[idx[0]];
        let mut text = String::new();
        for &i in idx {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&results[i].text);
        }
        let line = source_match_line(terms, first.title.as_deref(), &text);
        if !line.is_empty() {
            out.insert(first.document_id, line);
        }
    }
    out
}

/// One candidate line sent to the source-match chat call.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SourceMatchCandidate {
    number: usize,
    text: String,
}

impl SourceMatchCandidate {
    fn line(&self) -> String {
        format!("[{}] {}", self.number, self.text)
    }
}

/// First char index of `term` in `chars` (case-insensitive, word-boundary at alphanumeric ends of
/// the term, same rule as [`contains_rare_term`]).
fn find_term_char_index(chars: &[char], term: &str) -> Option<usize> {
    let term_chars: Vec<char> = term.chars().flat_map(char::to_lowercase).collect();
    if term_chars.is_empty() || term_chars.len() > chars.len() {
        return None;
    }
    let lower: Vec<char> = chars
        .iter()
        .map(|c| c.to_lowercase().next().unwrap_or(*c))
        .collect();
    let is_boundary = |c: char| c.is_alphanumeric() || c == '_';
    let first_bound = term.chars().next().is_some_and(is_boundary);
    let last_bound = term.chars().last().is_some_and(is_boundary);
    for start in 0..=(lower.len() - term_chars.len()) {
        if lower[start..start + term_chars.len()] != term_chars[..] {
            continue;
        }
        let before_ok = !first_bound || start == 0 || !is_boundary(lower[start - 1]);
        let end = start + term_chars.len();
        let after_ok = !last_bound || end >= lower.len() || !is_boundary(lower[end]);
        if before_ok && after_ok {
            return Some(start);
        }
    }
    None
}

/// A bounded excerpt of `text` (whitespace collapsed, at most [`SOURCE_MATCH_EXCERPT_CHARS`]
/// chars) centred on the first occurrence of a rare question term; falls back to the leading
/// chars when the question has no rare term in the text.
fn question_centered_excerpt(text: &str, terms: &QuestionTerms) -> String {
    let flat = collapse_whitespace(text);
    let chars: Vec<char> = flat.chars().collect();
    if chars.len() <= SOURCE_MATCH_EXCERPT_CHARS {
        return flat;
    }
    let hit = terms
        .terms
        .iter()
        .filter_map(|term| find_term_char_index(&chars, term))
        .min();
    let Some(pos) = hit else {
        return chars.into_iter().take(SOURCE_MATCH_EXCERPT_CHARS).collect();
    };
    let max = SOURCE_MATCH_EXCERPT_CHARS;
    let mut start = pos.saturating_sub(max / 3);
    if start + max > chars.len() {
        start = chars.len().saturating_sub(max);
    }
    let end = (start + max).min(chars.len());
    chars[start..end].iter().collect()
}

/// The compact top-`top_n` source list for the source-match chat call: `[k] source · title ·
/// deterministic match line (when the question has terms or phrases) · question-term-centered
/// excerpt (at most 160 chars) of its best (best-ranked) chunk`, keyed by the original
/// selector/CE document order.
fn source_match_candidates(
    terms: &QuestionTerms,
    results: &[QueryResult],
    top_n: usize,
) -> Vec<SourceMatchCandidate> {
    let mut out = Vec::new();
    for (n, idx) in group_documents(results).iter().take(top_n).enumerate() {
        let first = &results[idx[0]];
        // The document's first appearance in the ranked results is its best chunk.
        let best = idx
            .iter()
            .copied()
            .min()
            .map(|i| &results[i])
            .unwrap_or(first);
        let mut combined = String::new();
        for &i in idx {
            if !combined.is_empty() {
                combined.push('\n');
            }
            combined.push_str(&results[i].text);
        }
        let mut parts: Vec<String> = Vec::new();
        let source = first.source.trim();
        if !source.is_empty() {
            parts.push(source.to_string());
        }
        if let Some(title) = first
            .title
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
        {
            parts.push(title.to_string());
        }
        let match_line = source_match_line(terms, first.title.as_deref(), &combined);
        if !match_line.is_empty() {
            parts.push(match_line);
        }
        let excerpt = question_centered_excerpt(&best.text, terms);
        if !excerpt.is_empty() {
            parts.push(excerpt);
        }
        out.push(SourceMatchCandidate {
            number: n + 1,
            text: parts.join(" · "),
        });
    }
    out
}

fn source_match_user_message(question: &str, candidates: &[SourceMatchCandidate]) -> String {
    let mut out = format!("Question: {question}\n\nSources:\n");
    if candidates.is_empty() {
        out.push_str("(no sources found)\n");
    }
    for c in candidates {
        out.push_str(&c.line());
        out.push('\n');
    }
    out
}

fn strip_json_fence(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if !trimmed.starts_with("```") {
        return Some(trimmed.to_string());
    }
    let lines: Vec<&str> = trimmed.lines().collect();
    if lines.len() < 2 {
        return None;
    }
    let open = lines[0].trim_start().strip_prefix("```")?;
    if !open.trim().is_empty() && !open.trim().eq_ignore_ascii_case("json") {
        return None;
    }
    if lines[lines.len() - 1].trim() != "```" {
        return None;
    }
    let inner = lines[1..lines.len() - 1].join("\n");
    if inner.trim().is_empty() || inner.contains("```") {
        return None;
    }
    Some(inner)
}

fn json_number_to_index(value: &serde_json::Value) -> Option<usize> {
    let n = value.as_u64()?;
    usize::try_from(n).ok()
}

/// Parse a source-match reply into 1-based source numbers `1..=n_docs`. Accepts a JSON object
/// `{"match":[k,...],"reason":"..."}`, the same JSON inside one markdown code fence, or a bare
/// JSON list `[k,...]`. Rejects prose or extra text around the JSON, non-integer values,
/// out-of-range numbers (`0` or `> n_docs`) and duplicate numbers; returns `None` on any
/// rejection. Pure.
pub fn parse_source_match(reply: &str, n_docs: usize) -> Option<Vec<usize>> {
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        return None;
    }
    let body = strip_json_fence(trimmed)?;
    let value: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    let numbers: Vec<usize> = match &value {
        serde_json::Value::Object(map) => map
            .get("match")?
            .as_array()?
            .iter()
            .map(json_number_to_index)
            .collect::<Option<Vec<_>>>()?,
        serde_json::Value::Array(list) => list
            .iter()
            .map(json_number_to_index)
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    let mut seen: HashSet<usize> = HashSet::new();
    for &n in &numbers {
        if n == 0 || n > n_docs || !seen.insert(n) {
            return None;
        }
    }
    Some(numbers)
}

/// Moves the documents named by `matched` (1-based document numbers in the input's
/// first-appearance order, as returned by the source-match model) to the front of the result
/// list. Keeps every chunk of a document together, preserves the relative order of the matched
/// documents, the unmatched documents and each document's chunks, and keeps every result. An
/// empty or wholly out-of-range match list is a no-op (the input order is returned unchanged).
pub fn reorder_documents(results: &[QueryResult], matched: &[usize]) -> Vec<QueryResult> {
    let mut doc_ids: Vec<Uuid> = Vec::new();
    let mut indices_by_doc: HashMap<Uuid, Vec<usize>> = HashMap::new();
    for (i, r) in results.iter().enumerate() {
        if !indices_by_doc.contains_key(&r.document_id) {
            doc_ids.push(r.document_id);
        }
        indices_by_doc.entry(r.document_id).or_default().push(i);
    }
    let matched_set: HashSet<usize> = matched
        .iter()
        .copied()
        .filter(|&k| k >= 1 && k <= doc_ids.len())
        .collect();
    if matched_set.is_empty() {
        return results.to_vec();
    }
    let mut order: Vec<Uuid> = Vec::with_capacity(doc_ids.len());
    for (n, id) in doc_ids.iter().enumerate() {
        if matched_set.contains(&(n + 1)) {
            order.push(*id);
        }
    }
    for (n, id) in doc_ids.iter().enumerate() {
        if !matched_set.contains(&(n + 1)) {
            order.push(*id);
        }
    }
    let mut out = Vec::with_capacity(results.len());
    for id in order {
        for &i in &indices_by_doc[&id] {
            out.push(results[i].clone());
        }
    }
    out
}

/// Keep the chunks of the first `max_docs` distinct documents (first-appearance document order),
/// dropping every result of later documents. Keeps the original order of the kept results,
/// never splits a document's chunks, and returns the input order unchanged when `max_docs` is
/// `0` (off) or the results already carry at most `max_docs` distinct documents.
pub fn cap_documents(results: &[QueryResult], max_docs: usize) -> Vec<QueryResult> {
    if max_docs == 0 {
        return results.to_vec();
    }
    let mut kept: Vec<Uuid> = Vec::new();
    for r in results {
        if !kept.contains(&r.document_id) {
            if kept.len() >= max_docs {
                break;
            }
            kept.push(r.document_id);
        }
    }
    if kept.len()
        == results
            .iter()
            .map(|r| r.document_id)
            .collect::<HashSet<_>>()
            .len()
    {
        return results.to_vec();
    }
    results
        .iter()
        .filter(|r| kept.contains(&r.document_id))
        .cloned()
        .collect()
}

/// [`cap_documents`] gated to single-fact questions: aggregation questions
/// (`is_aggregation_question`) are exempt and keep every document, and `max_docs == 0` is off.
fn cap_documents_for_question(
    results: &[QueryResult],
    question: &str,
    max_docs: usize,
) -> Vec<QueryResult> {
    if max_docs == 0 || is_aggregation_question(question) {
        return results.to_vec();
    }
    cap_documents(results, max_docs)
}

// --- Aggregation-coverage retrieval (`STRATA_ASK_AGG_RETRIEVAL`) ---

/// Distinct document ids of `results`, in first-appearance order.
fn distinct_document_ids(results: &[QueryResult]) -> Vec<Uuid> {
    let mut docs: Vec<Uuid> = Vec::new();
    for r in results {
        if !docs.contains(&r.document_id) {
            docs.push(r.document_id);
        }
    }
    docs
}

/// Alphanumeric word count of a sub-query fragment: a fragment with fewer than two words
/// ("Python", "cost") is too weak to be a focused retrieval query on its own.
fn subquery_word_count(text: &str) -> usize {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .count()
}

/// Deterministic focused sub-queries for an aggregation question, derived from
/// [`crate::ask_checklist::question_subparts`]: at most `max` fragments (itself capped at
/// [`AGG_MAX_SUBQUERIES`]), duplicates and trivial single-word fragments dropped. When the
/// question does not split, or the split leaves fewer than two useful fragments, the trimmed
/// question is returned as the single sub-query.
pub fn aggregation_subqueries(question: &str, max: usize) -> Vec<String> {
    let trimmed = question.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let limit = max.min(AGG_MAX_SUBQUERIES);
    if limit == 0 {
        return Vec::new();
    }
    let parts = crate::ask_checklist::question_subparts(trimmed);
    if parts.len() <= 1 {
        return vec![trimmed.to_string()];
    }
    let mut out: Vec<String> = Vec::new();
    for part in parts {
        let part = part.trim();
        if part.is_empty() || subquery_word_count(part) < 2 {
            continue;
        }
        if out.iter().any(|q| q.eq_ignore_ascii_case(part)) {
            continue;
        }
        out.push(part.to_string());
        if out.len() >= limit {
            break;
        }
    }
    if out.len() < 2 && limit >= 2 {
        return vec![trimmed.to_string()];
    }
    out
}

/// The focused step queries the aggregation-coverage pass issues for `question` under `mode`:
/// empty when the flag is `off`, the question is not an aggregation question, or
/// [`aggregation_subqueries`] fell back to the whole question (the base retrieval already ran
/// it, so a step query would only repeat it).
fn aggregation_step_subqueries(question: &str, mode: AskAggRetrieval) -> Vec<String> {
    if mode == AskAggRetrieval::Off || !is_aggregation_question(question) {
        return Vec::new();
    }
    let whole = question.trim();
    aggregation_subqueries(question, AGG_MAX_SUBQUERIES)
        .into_iter()
        .filter(|q| !q.eq_ignore_ascii_case(whole))
        .collect()
}

/// Coverage-based document selection for the answer sources: keep the chunks of the top-`k`
/// distinct documents (first-appearance prompt order), then also keep any further document whose
/// best rerank score is within `delta` of the k-th document's score, up to `cap` distinct
/// documents in all (`0` = no cap). Never splits a document's chunks and preserves the input
/// order of kept results. A `k` of `0` selects nothing; a missing score on the k-th document
/// keeps the top-k only, and a further document with no score never qualifies.
pub fn coverage_selection(
    results: &[QueryResult],
    k: usize,
    delta: f32,
    cap: usize,
) -> Vec<QueryResult> {
    if k == 0 {
        return Vec::new();
    }
    let mut docs: Vec<(Uuid, Option<f32>)> = Vec::new();
    for r in results {
        match docs.iter_mut().find(|(id, _)| *id == r.document_id) {
            Some((_, score)) => {
                if let Some(s) = r.scores.rerank {
                    *score = Some((*score).map_or(s, |cur| cur.max(s)));
                }
            }
            None => docs.push((r.document_id, r.scores.rerank)),
        }
    }
    let limit = if cap == 0 { usize::MAX } else { cap };
    let top = k.min(docs.len()).min(limit);
    if top == 0 {
        return Vec::new();
    }
    let threshold = docs.get(top - 1).and_then(|(_, s)| *s);
    let mut kept: Vec<Uuid> = docs[..top].iter().map(|(id, _)| *id).collect();
    if let Some(t) = threshold {
        for (id, score) in &docs[top..] {
            if kept.len() >= limit {
                break;
            }
            if let Some(s) = *score
                && t - s <= delta
            {
                kept.push(*id);
            }
        }
    }
    if kept.len() == docs.len() {
        return results.to_vec();
    }
    results
        .iter()
        .filter(|r| kept.contains(&r.document_id))
        .cloned()
        .collect()
}

/// Tuning for one aggregation-coverage retrieval pass.
#[derive(Debug, Clone, Copy)]
struct AggRetrievalOpts {
    /// Distinct-document ceiling for the merge and the coverage selection.
    max_documents: usize,
    /// Rerank-score band below the k-th document's score that still joins the prompt.
    score_delta: f32,
    /// CE rerank batch concurrency (`Config::rerank_batch_concurrency`).
    concurrency: usize,
}

/// One aggregation-coverage retrieval pass over `base`: for each sub-query in `subqueries`
/// (at most [`AGG_MAX_SUBQUERIES`]), `query_step` fetches its focused step results. A step
/// query error, timeout or empty result is ignored (fail-soft). Step results are merged into
/// `base` with [`merge_step_results`] (deduped by chunk, capped at `opts.max_documents` distinct
/// documents); when any chunk was added, the merged evidence is reranked against the original
/// question ([`rerank_merged`], one bounded CE call over the merged set — skipped when the
/// deployment has no rerank provider or any platform source is present) and the step scores
/// promoted ([`promote_step_scores`]), exactly as the multi-hop path does. Finally
/// [`coverage_selection`] keeps the top-k documents (k = the distinct-document count of the base
/// retrieval) plus every document within `opts.score_delta` of the k-th score, up to
/// `opts.max_documents`.
async fn aggregate_retrieve_with<F, Fut>(
    inf: &InferenceHandle,
    question: &str,
    base: Vec<QueryResult>,
    subqueries: &[String],
    opts: AggRetrievalOpts,
    mut query_step: F,
) -> (Vec<QueryResult>, AggRetrievalInfo)
where
    F: FnMut(&str) -> Fut,
    Fut: std::future::Future<Output = Result<Vec<QueryResult>>>,
{
    let base_docs = distinct_document_ids(&base);
    let k = base_docs.len();
    let original_len = base.len();
    let mut merged = base;
    let mut step_best: HashMap<Uuid, f32> = HashMap::new();
    let mut subqueries_run = 0usize;
    for sub_q in subqueries.iter().take(AGG_MAX_SUBQUERIES) {
        subqueries_run += 1;
        match query_step(sub_q).await {
            Ok(hits) if !hits.is_empty() => {
                for hit in &hits {
                    if let Some(score) = hit.scores.rerank {
                        let entry = step_best.entry(hit.chunk_id).or_insert(score);
                        if score > *entry {
                            *entry = score;
                        }
                    }
                }
                let (next, _added) = merge_step_results(merged, &hits, opts.max_documents);
                merged = next;
            }
            Ok(_) => {}
            Err(e) => tracing::warn!(
                error = %e,
                subquery = %sub_q,
                "aggregation step query failed; continuing with the sources so far"
            ),
        }
    }
    if merged.len() != original_len {
        merged = rerank_merged(inf, question, merged, opts.concurrency).await;
        merged = promote_step_scores(merged, &step_best);
    }
    let selected = coverage_selection(&merged, k, opts.score_delta, opts.max_documents);
    let docs_added = distinct_document_ids(&selected)
        .iter()
        .filter(|d| !base_docs.contains(d))
        .count();
    (
        selected,
        AggRetrievalInfo {
            subqueries: subqueries_run,
            docs_added,
        },
    )
}

/// Source-match outcome reported on [`AskResponse::source_match`] when
/// `STRATA_ASK_SOURCE_MATCH` is not `off`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SourceMatchInfo {
    /// `"rank"` or `"select"`.
    pub mode: String,
    /// 1-based source numbers (in the compact top-N list sent to the model, i.e. the original
    /// selector/CE document order) that the model matched; empty when it matched none or the
    /// call failed.
    pub matched: Vec<usize>,
}

async fn match_sources_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    candidates: &[SourceMatchCandidate],
    timeout: std::time::Duration,
) -> Option<Vec<usize>> {
    if candidates.is_empty() {
        return Some(Vec::new());
    }
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: SOURCE_MATCH_PROMPT.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: source_match_user_message(question, candidates),
        },
    ];
    let reply = match tokio::time::timeout(
        timeout,
        inf.chat_outcome(&messages, SOURCE_MATCH_MAX_TOKENS),
    )
    .await
    {
        Ok(Ok(reply)) => {
            if reply.finish_reason.as_deref() == Some("length") {
                tracing::warn!(
                    "source-match reply was truncated; keeping the original source order"
                );
                return None;
            }
            reply.text
        }
        Ok(Err(err)) => {
            tracing::warn!(
                error = %err,
                "source-match call failed; keeping the original source order"
            );
            return None;
        }
        Err(_) => {
            tracing::warn!("source-match call timed out; keeping the original source order");
            return None;
        }
    };
    let parsed = parse_source_match(&reply, candidates.len());
    if parsed.is_none() {
        tracing::warn!("source-match reply was not valid JSON; keeping the original source order");
    }
    parsed
}

/// Apply the source-match pass (`mode`) and the single-fact document cap (`max_documents`) to
/// the retrieved `results`: returns the (possibly reordered/capped) results, the deterministic
/// match line per top-N document id, and the response outcome (`None` when `mode` is `Off`).
/// Fail-soft: a failed, timed-out or invalid source-match reply keeps the original order.
async fn apply_source_match_and_limit_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    results: Vec<QueryResult>,
    mode: AskSourceMatch,
    source_match_docs: usize,
    max_documents: usize,
    timeout: std::time::Duration,
) -> (
    Vec<QueryResult>,
    HashMap<Uuid, String>,
    Option<SourceMatchInfo>,
) {
    let mut results = results;
    let mut match_lines = HashMap::new();
    let mut info = None;
    if mode != AskSourceMatch::Off {
        let terms = question_terms(question);
        match_lines = match_lines_for_results(&terms, &results, source_match_docs);
        let candidates = source_match_candidates(&terms, &results, source_match_docs);
        let matched = match_sources_with_timeout(inf, question, &candidates, timeout).await;
        let matched_numbers = matched.clone().unwrap_or_default();
        if let Some(indices) = matched.as_deref()
            && !indices.is_empty()
        {
            results = reorder_documents(&results, indices);
        }
        info = Some(SourceMatchInfo {
            mode: mode.as_str().to_string(),
            matched: matched_numbers,
        });
    }
    // `select` caps only when the source-match model named at least one matching source; when it
    // matched none (empty list or failed/invalid reply) every source is kept.
    let select_caps =
        mode != AskSourceMatch::Select || info.as_ref().is_some_and(|i| !i.matched.is_empty());
    if select_caps {
        results = cap_documents_for_question(&results, question, max_documents);
    }
    (results, match_lines, info)
}

async fn apply_source_match_and_limit(
    inf: &InferenceHandle,
    question: &str,
    results: Vec<QueryResult>,
    mode: AskSourceMatch,
    source_match_docs: usize,
    max_documents: usize,
) -> (
    Vec<QueryResult>,
    HashMap<Uuid, String>,
    Option<SourceMatchInfo>,
) {
    apply_source_match_and_limit_with_timeout(
        inf,
        question,
        results,
        mode,
        source_match_docs,
        max_documents,
        SOURCE_MATCH_TIMEOUT,
    )
    .await
}

/// The bracketed label of one source: its store path, then the document title and pages when known
/// (`library / physics · Survey · p. 2–3`), so the answer can name where a statement comes from.
/// With `layered` (platform sources present) prefixed by its layer (spec platform-knowledge §6.4):
/// `tenant: …` or `platform <key>@<version>: …`.
fn source_label(
    r: &QueryResult,
    (page_start, page_end): (Option<i32>, Option<i32>),
    layered: bool,
) -> String {
    let mut label = origin_label(r, layered);
    // The document's source type (slack, gmail, linear, confluence, github, jira, ...): the
    // question often names the kind of document it asks about ("the email thread", "the Slack
    // thread", "the proposal"), so the answer can match the source to that description.
    if let Some(source) = Some(r.source.trim()).filter(|s| !s.is_empty()) {
        label.push_str(" · ");
        label.push_str(source);
    }
    if let Some(title) = r.title.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
        label.push_str(" · ");
        label.push_str(title);
    }
    match (page_start, page_end) {
        (Some(a), Some(b)) if b > a => label.push_str(&format!(" · p. {a}–{b}")),
        (Some(a), _) => label.push_str(&format!(" · p. {a}")),
        _ => {}
    }
    label
}

/// Where a source is stored: its store path, with `layered` behind its layer.
fn origin_label(r: &QueryResult, layered: bool) -> String {
    let layer = match (layered, r.layer, r.pack.as_deref()) {
        (false, _, _) => String::new(),
        (true, Layer::Platform, Some(pack)) => format!("platform {pack}: "),
        (true, Layer::Platform, None) => "platform: ".to_string(),
        (true, Layer::Tenant, _) => "tenant: ".to_string(),
    };
    layer + &r.store_path.join(" / ")
}

/// The system message: the caller's instructions when given, then the fixed citation rules. Only
/// when platform sources are present is the tenant-overrides-platform rule appended, so a
/// tenant-only prompt with no instructions stays exactly as it was.
fn system_prompt_for(mode: AnswerMode, instructions: Option<&str>, layered: bool) -> String {
    let mut out = String::new();
    if let Some(i) = instructions.map(str::trim).filter(|i| !i.is_empty()) {
        out.push_str(i);
        out.push_str("\n\n");
    }
    out.push_str(match mode {
        AnswerMode::Legacy => SYSTEM_PROMPT,
        AnswerMode::Synthesis => SYNTHESIS_SYSTEM_PROMPT,
        AnswerMode::Span => SPAN_SYSTEM_PROMPT,
    });
    if layered {
        out.push_str(PRECEDENCE_RULE);
    }
    out
}

/// The system message of a funnel ask: [`system_prompt_for`] plus [`FUNNEL_CITATION_RULE`].
fn funnel_system_prompt_for(mode: AnswerMode, instructions: Option<&str>, layered: bool) -> String {
    let mut out = system_prompt_for(mode, instructions, layered);
    out.push_str(FUNNEL_CITATION_RULE);
    out
}

/// The messages of a funnel ask: [`funnel_system_prompt_for`] and the funnel's own `Sources:`
/// block followed by the question. Without the funnel rule the system message is byte-identical
/// to the non-funnel prompt's.
fn funnel_messages(
    block: &str,
    question: &str,
    answer_mode: AnswerMode,
    instructions: Option<&str>,
    layered: bool,
) -> Vec<ChatMessage> {
    vec![
        ChatMessage::new(
            "system",
            funnel_system_prompt_for(answer_mode, instructions, layered),
        ),
        ChatMessage::new("user", assemble_user(block, None, question)),
    ]
}

#[cfg(test)]
fn system_prompt(instructions: Option<&str>, layered: bool) -> String {
    system_prompt_for(AnswerMode::Legacy, instructions, layered)
}

/// The `Sources:` block of the user message: one `[n] (label)` block per document — its chunks
/// in document order, blank-line separated — each followed by a blank line.
fn source_block(results: &[QueryResult]) -> String {
    source_block_ex(results, None, false)
}

/// The byte length of the longest suffix of `previous` that is an exact prefix of `next`, when
/// that overlap is at least 20 characters long (chunk overlap from the chunker repeats the
/// boundary text verbatim); `0` when there is no such overlap. The returned length is a valid
/// char boundary in `next`.
fn overlap_suffix_prefix_len(previous: &str, next: &str) -> usize {
    const MIN_OVERLAP_CHARS: usize = 20;
    let max_overlap = previous.chars().count().min(next.chars().count());
    if max_overlap < MIN_OVERLAP_CHARS {
        return 0;
    }
    let mut boundaries: Vec<usize> = next.char_indices().map(|(i, _)| i).collect();
    boundaries.push(next.len());
    for chars in (MIN_OVERLAP_CHARS..=max_overlap).rev() {
        let end = boundaries[chars];
        if previous.ends_with(&next[..end]) {
            return end;
        }
    }
    0
}

/// Options for [`source_block_full`]: the fair-expansion flags and the deterministic
/// source-match lines (keyed by document id).
struct PromptSourceOpts<'a> {
    chunk_totals: Option<&'a HashMap<Uuid, usize>>,
    fair: bool,
    match_lines: Option<&'a HashMap<Uuid, String>>,
}

/// [`source_block`] with the fair-expansion prompt behaviour (`STRATA_ASK_EXPANSION_FAIR`) and
/// optional deterministic source-match lines (`STRATA_ASK_SOURCE_MATCH`):
/// - when `fair` is on, a document that shows fewer chunks than `chunk_totals` says the store
///   has gets a ` · partial (k of m passages; not the whole document)` label suffix (the
///   `Sources:` line is the only place the warning lives; the system prompt stays unchanged),
///   and consecutive chunks of one document are stitched without repeating an exact
///   suffix/prefix overlap of at least 20 characters ([`overlap_suffix_prefix_len`]);
/// - when `match_lines` is given, a document with a line gets ` · <line>` appended to its label
///   after the existing parts.
///
/// When both are off the output is byte-identical to the historical block.
fn source_block_full(results: &[QueryResult], opts: PromptSourceOpts<'_>) -> String {
    let layered = results.iter().any(|r| r.layer == Layer::Platform);
    let mut user = String::from("Sources:\n\n");
    if results.is_empty() {
        user.push_str("(no sources found)\n\n");
    }
    for (n, idx) in group_documents(results).iter().enumerate() {
        let first = &results[idx[0]];
        let mut label = source_label(first, merged_pages(results, idx), layered);
        if let Some(lines) = opts.match_lines
            && let Some(line) = lines.get(&first.document_id)
            && !line.is_empty()
        {
            label.push_str(" · ");
            label.push_str(line);
        }
        if opts.fair
            && let Some(total) = opts
                .chunk_totals
                .and_then(|counts| counts.get(&first.document_id))
            && *total > idx.len()
        {
            label.push_str(&format!(
                " · partial ({} of {} passages; not the whole document)",
                idx.len(),
                total
            ));
        }
        user.push_str(&format!("[{}] ({})\n", n + 1, label));
        let mut previous: Option<&str> = None;
        for (k, &i) in idx.iter().enumerate() {
            if k > 0 {
                user.push_str("\n\n");
            }
            let text = results[i].text.trim_end();
            if opts.fair
                && let Some(prior) = previous
            {
                let overlap = overlap_suffix_prefix_len(prior, text);
                user.push_str(&text[overlap..]);
            } else {
                user.push_str(text);
            }
            previous = Some(text);
        }
        user.push_str("\n\n");
    }
    user
}

/// [`source_block_full`] with only the fair-expansion options (no source-match lines).
fn source_block_ex(
    results: &[QueryResult],
    chunk_totals: Option<&HashMap<Uuid, usize>>,
    fair: bool,
) -> String {
    source_block_full(
        results,
        PromptSourceOpts {
            chunk_totals,
            fair,
            match_lines: None,
        },
    )
}

/// The user message: the source block, then the optional scaffold reasoning notes, then the
/// question. Without notes this is exactly the single-pass prompt.
fn assemble_user(block: &str, notes: Option<&str>, query: &str) -> String {
    let mut user = String::from(block);
    if let Some(notes) = notes {
        user.push_str(notes.trim_end());
        user.push_str("\n\n");
    }
    user.push_str("Question: ");
    user.push_str(query);
    user
}

/// User message with one `[n] (label)` block per document — its chunks in document order, blank-line
/// separated — then the question.
pub fn build_prompt(
    query: &str,
    results: &[QueryResult],
    instructions: Option<&str>,
) -> Vec<ChatMessage> {
    build_prompt_mode(AnswerMode::Legacy, query, results, instructions)
}

/// Like [`build_prompt`], with an explicit answer contract.
pub fn build_prompt_mode(
    mode: AnswerMode,
    query: &str,
    results: &[QueryResult],
    instructions: Option<&str>,
) -> Vec<ChatMessage> {
    build_prompt_mode_ex(mode, query, results, instructions, None, false)
}

/// [`build_prompt_mode`] with the fair-expansion source block ([`source_block_ex`]).
fn build_prompt_mode_ex(
    mode: AnswerMode,
    query: &str,
    results: &[QueryResult],
    instructions: Option<&str>,
    chunk_totals: Option<&HashMap<Uuid, usize>>,
    fair: bool,
) -> Vec<ChatMessage> {
    build_prompt_mode_full(mode, query, results, instructions, chunk_totals, fair, None)
}

/// [`build_prompt_mode_ex`] plus the deterministic source-match lines ([`source_block_full`]).
fn build_prompt_mode_full(
    mode: AnswerMode,
    query: &str,
    results: &[QueryResult],
    instructions: Option<&str>,
    chunk_totals: Option<&HashMap<Uuid, usize>>,
    fair: bool,
    match_lines: Option<&HashMap<Uuid, String>>,
) -> Vec<ChatMessage> {
    let layered = results.iter().any(|r| r.layer == Layer::Platform);
    let block = match match_lines {
        Some(lines) => source_block_full(
            results,
            PromptSourceOpts {
                chunk_totals,
                fair,
                match_lines: Some(lines),
            },
        ),
        None if fair => source_block_ex(results, chunk_totals, true),
        None => source_block(results),
    };
    let user = assemble_user(&block, None, query);
    vec![
        ChatMessage {
            role: "system".to_string(),
            content: system_prompt_for(mode, instructions, layered),
        },
        ChatMessage {
            role: "user".to_string(),
            content: user,
        },
    ]
}

/// The `Short answer:` line length ceiling: a sentence is not a short answer.
const SHORT_ANSWER_MAX_CHARS: usize = 300;

/// `STRATA_SHORT_ANSWER_EXTRACT` (default false): after generation, one bounded chat call extracts
/// the short-answer span from the prose answer. The reply is the span alone or `NOT_FOUND`.
const SHORT_ANSWER_EXTRACT_PROMPT: &str = "You extract the short answer span for a question from \
numbered sources and an answer written from them. Output ONLY the span, copied verbatim from the \
sources, with no explanation, quotes, citation markers or trailing period; output NOT_FOUND when \
the answer says the sources do not contain it. The answer text only tells you which fact is \
wanted: find the exact phrase for it in the SOURCES and copy that phrase. Follow these rules: \
- Copy the source sentence's full noun phrase for the answer, with the modifiers the source gives \
it: a person's full given name as the source first states it (no honorifics, post-nominal letters \
or quoted nicknames), an organisation's full name (including a legal suffix such as Ltd. or the \
words Football Club), a full place name (including state or country), a quantity with its unit \
(e.g. 14 crates, 9 hectares), and the head noun the source uses (e.g. Tarragon-class ferry, the \
Quiet Harbour initiative, multiple honours). \
- Prefer the source's own form over the answer's shorthand: write Mirelle Danika Thorne, not \
Miri Thorne; write Veyra & Lonn, not Veyra and Lonn; write 3187 Halcyon Row, not 3187 Halcyon \
Road. Do not substitute a synonym or alternative name. \
- Do not include a leading verb, pronoun or preposition (output multiple honours, not They received \
multiple honours), anything in parentheses (output Northwind Railway Company, not Northwind \
Railway Company (NRC)), a comparison hedge before a number (output 9 hectares, not nearly 9 \
hectares; output 310, not more than 310), or extra coordinated items or other names that were \
not asked for. \
- When the question already names the kind of thing asked for, do not repeat that noun after the \
value: which province -> Verdan; which vessel -> Tarragon; what era -> quaternary; which \
pigment -> ochre. \
- Keep punctuation and spelling exactly as the source prints them (an ampersand stays an \
ampersand; an abbreviation like 5th stays 5th).";
/// Minimal-span extraction prompt for the span answer mode (HotpotQA): unlike the legacy ERB
/// "full noun phrase" rules, this asks for the shortest exact answer span and rejects extra
/// category words, hedges and explanatory sentences.
const SPAN_EXTRACT_PROMPT: &str = "You extract the short answer span for a question from \
numbered sources and an answer written from them. Output ONLY the span, copied verbatim from the \
sources, with no explanation, quotes, citation markers or trailing period; output NOT_FOUND when \
the answer says the sources do not contain it. Use the exact word or phrase that answers the \
question: an entity name, a date, a number, or yes/no. Do not shorten a name, place, date, range or \
quantity that the source gives in full: for a person include all given names and any post-nominal \
letters the source states; for a place include the full place name with state/country if given; for \
a date or range include the full expression and its preposition; for a quantity include its unit and \
qualifier. Do not add a generic category noun the question already names (e.g., 'city', 'film', 'band'), \
but keep proper-name parts of a full place or organisation name that the source gives (e.g., \
'Harbour City' in 'Old Town, Harbour City'); do not add a leading verb, pronoun or \
preposition, a parenthetical aside, a hedge, or explanatory words absent from the source. For a \
comparison question, output the winning entity or lowercase yes/no the question asks for. Keep \
the source's surface spelling and punctuation.";

/// Output budget of the span-extraction call: one short span plus a label at most.
const SHORT_ANSWER_EXTRACT_MAX_TOKENS: u32 = 80;
/// Wall-clock bound on the span-extraction call; a timeout keeps the original answer.
const SHORT_ANSWER_EXTRACT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// `STRATA_ASK_VERIFY=additive`: after a synthesis answer is generated, one bounded chat call
/// rewrites the draft with the facts from the numbered sources that answer part of the question
/// and are missing from it (`refine_additive_answer`). The reply replaces the draft. This is the
/// pass measured on the 2026-12-28 oracle470 (eval `replay_answer.py --verify additive`,
/// combined 96.6 -> 97.37): it finds more missing facts than the supplement pass but rewrites
/// the draft (24 already-complete rows regressed). The text mirrors `VERIFY_ADDITIVE_PROMPT` in
/// `eval/enterpriserag/prompts.py`.
const VERIFY_ADDITIVE_PROMPT: &str = "You are given numbered sources, a question and a draft answer. Your job is only to make the draft answer \
complete: find every specific fact in the sources that answers any part of the question and is missing from \
the draft — exact values, units, names, identifiers, dates, thresholds, conditions, exceptions, earlier or \
superseded values, setup and context details, and next steps or support instructions — and add it to the \
answer in a clear sentence with its [n] citation. Keep the draft answer and its commitments unchanged; do \
not remove facts, do not contradict the draft, do not refuse and do not hedge. Output only the final \
complete answer, leading with the direct answer.";

/// `STRATA_ASK_VERIFY=supplement`: after a synthesis answer is generated, one bounded chat
/// call lists the facts from the numbered sources that answer part of the question and are
/// missing from the draft (`refine_supplement_answer`); only those lines are appended to the
/// draft, so the draft's own commitments, counts and wording are never rewritten. The additive
/// rewrite pass (above) lifted oracle470 combined 96.6 -> 97.37 but broke 24 already-complete
/// rows (a correct count changed, a policy conclusion flipped, the pass narrated its check);
/// this pass can only add (oracle470 97.14; real-prompt dev120 +3.59 combined, 61.74 vs 58.15
/// — the earlier +4.05 figure was the 60-row half only). The text mirrors
/// `VERIFY_SUPPLEMENT_PROMPT` in `eval/enterpriserag/prompts.py`.
const VERIFY_SUPPLEMENT_PROMPT: &str = "You are given numbered sources, a question and a draft answer. Your job is only to make the draft answer \
complete: find every specific fact in the sources that answers any part of the question and is missing from \
the draft — exact values, units, names, identifiers, dates, thresholds, conditions, exceptions, earlier or \
superseded values, setup and context details, and next steps or support instructions — and list each one. \
Rules: - Read every source in full and check it against every part of the question. A fact is missing when \
the draft does not state it explicitly, even if the draft quotes the same passage or discusses the same \
topic. - List only facts the draft does not already state; never repeat or paraphrase the draft. - Never \
contradict, correct, replace or question anything the draft states: if a source gives a different figure for \
an item the draft already answers, leave that figure out. - Each fact is one short sentence with its exact \
value, name, identifier, number, date, threshold, condition, exception, enum value, field name, metric or \
step, and its [n] citation. - Include secondary figures the draft omits (for example p95 or p50 alongside \
p99, ranges and parenthetical values), every item of a list the draft covers only partly, and any step, next \
action or support instruction the draft leaves out. - Output only the missing facts, one per line, each \
starting with '- ' and ending with its [n] citation. No preamble, no heading, no checklist of covered items, \
no check marks, no commentary, no reasoning. If the draft already states every relevant fact, reply with \
exactly: NONE";

/// Wall-clock bound on the supplement verification call; a timeout keeps the draft answer.
const SUPPLEMENT_VERIFY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

/// `STRATA_ASK_VERIFY=aggregate`: the aggregation-checklist pass for questions that ask for
/// several items spread across the sources (`is_aggregation_question`). One bounded chat call
/// walks the numbered sources one at a time and lists only the items the draft answer does not
/// state; for a counting or superlative question it first applies the question's stated
/// condition to the enumerated items and, when the draft's count or winner differs from that
/// enumeration, emits a final `Aggregate:` line (`merge_aggregate`). The draft is never rewritten.
/// Motivated by the 2026-12-28 oracle470: project_related 90.48 and completeness 89.49 are the
/// weakest types (multi-document aggregation), and the counting rows qst_0437 (15 vs 16) and
/// qst_0439 (5 vs 4) stay wrong under the flat supplement and additive passes. The text mirrors
/// `VERIFY_AGGREGATE_PROMPT` in `eval/enterpriserag/prompts.py`.
const VERIFY_AGGREGATE_PROMPT: &str = "You are given numbered sources, a question that asks for several items spread across the sources (a list, a count, a comparison, or everything that matches a condition), and a draft answer. Your job is only to make the draft answer complete, source by source, and to state a count or winner the sources support. Work through the numbered sources in order: for each numbered source [n], find every specific item in that source that answers any part of the question — a name, value, number, date, condition, exception, step or fact — and check whether the draft answer already states it. Then output only the items the draft answer does not state, one per line, each starting with '- ' and ending with its [n] citation. Rules: - Check every numbered source, in order, including sources that look off-topic; never skip a source. - List only items the draft does not state; never repeat or paraphrase the draft. - Never contradict, correct or replace anything the draft states, except through the 'Aggregate: ' or 'Unavailable: ' lines below. - When sources describe the same topic with different figures (different versions, releases, dates or drafts), the governing source is the one matching the question's stated context (its named period, team, product, region, customer or document) or the newer authoritative document: never list another source's conflicting figure as a missing item, and never blend figures from different sources. - When the question asks how many or which item has the most, apply the exact condition the question states (the period, team, product, region or event it names): enumerate only the items that satisfy it, with their [n] citations, leaving out near-misses such as accidental, planned-but-not-executed or out-of-period cases, then count the listed items. If the draft's count or winner differs from that enumeration, reply with the corrected answer only: a first line starting 'Aggregate: ' that states the corrected count or winner in a full sentence with its [n] citations, followed by every matching item, one per line, each starting with '- ' and ending with its [n] citation; that reply replaces the draft, so it must answer the question completely on its own. - When the question asks for an exact value, rate, number, threshold, name or identifier and the numbered sources do not state that exact value for the thing the question names, do not substitute a related figure: start the reply with a line starting 'Unavailable: ' saying what is missing. - Include every item of a list the draft covers only partly, and any step, condition or exception the draft leaves out. - Output only the missing items (one per line, each starting with '- ' and ending with its [n] citation), the 'Aggregate: ' corrected answer, or the 'Unavailable: ' line. No preamble, no heading, no checklist of covered items, no commentary, no reasoning. If the draft already states every relevant item from every source and its count or winner is right, reply with exactly: NONE";

/// Wall-clock bound on the aggregation-checklist call; a timeout keeps the draft answer.
const AGGREGATE_VERIFY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

/// `STRATA_ASK_VERIFY` (default `off`): the answer-stage verification pass run after a synthesis
/// answer is generated. `off` keeps the single-pass answer; `supplement` appends only the missing
/// facts the verify call lists (`refine_supplement_answer`); `additive` replaces the draft with
/// the rewritten answer the verify call returns (`refine_additive_answer`); `aggregate` runs the
/// source-by-source checklist pass on aggregation questions only (`is_aggregation_question`,
/// `refine_aggregate_answer`) and leaves other questions as the single pass answered them. `true`
/// is accepted as `supplement` for the boolean flag it replaced.
///
/// Scope: the pass runs in [`Engine::ask`] (the non-streaming `POST /api/ask` path) only. The
/// streaming path (`Engine::ask_prepared`, `POST /api/ask/stream`) streams the single-pass
/// answer and does not verify it, because the client already received the draft deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AskVerify {
    #[default]
    Off,
    Additive,
    Supplement,
    Aggregate,
}

impl AskVerify {
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.map(str::trim) {
            None | Some("") | Some("off") | Some("false") => Ok(Self::Off),
            Some("additive") => Ok(Self::Additive),
            Some("supplement") | Some("true") => Ok(Self::Supplement),
            Some("aggregate") => Ok(Self::Aggregate),
            Some(other) => Err(StrataError::InvalidInput(format!(
                "STRATA_ASK_VERIFY must be off, additive, supplement or aggregate; got {other}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Additive => "additive",
            Self::Supplement => "supplement",
            Self::Aggregate => "aggregate",
        }
    }
}

/// `STRATA_ASK_CHECKLIST=repair`: one bounded chat call over the question, the draft answer
/// and only the uncovered source sentences the deterministic checklist found
/// (`refine_checklist_answer`, `crate::ask_checklist`). The reply is a bullet list of missing
/// details merged append-only with `merge_supplement`; fail-soft keeps the draft. The text
/// mirrors `VERIFY_CHECKLIST_PROMPT` in `eval/enterpriserag/prompts.py`.
const VERIFY_CHECKLIST_PROMPT: &str = "You are given a question, a draft answer and a short list of uncovered source sentences, each with its [n] source number. These sentences are details from the sources that the draft answer does not state. Your job is only to add the details those sentences state that answer any part of the question and are missing from the draft, as bullet lines. Rules: - Use only the listed sentences; do not add facts from anywhere else. - List only details the draft does not already state; never repeat or paraphrase the draft. - Never contradict, correct, replace or question anything the draft states. - Keep each detail short and state its exact value, name, identifier, number, date, unit or condition. - Output only the missing details, one per line, each starting with '- ' and ending with its [n] citation. No preamble, no heading, no check marks, no commentary, no reasoning. If none of the listed sentences adds a detail the draft is missing, reply with exactly: NONE";

/// Wall-clock bound on the checklist repair call; a timeout keeps the draft answer.
const CHECKLIST_VERIFY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

/// `STRATA_ASK_CHECKLIST` (default `off`): the deterministic evidence-checklist stage run after
/// a synthesis answer and after any `STRATA_ASK_VERIFY` pass. `off` keeps the answer
/// byte-identical. `quotes` appends the uncovered source sentences verbatim under
/// `Additional details from the sources:` with their `[n]` citations (zero extra chat calls,
/// `crate::ask_checklist::apply_checklist_quotes`); `repair` sends only the uncovered sentences
/// with the question and draft to one bounded chat call whose missing-fact bullets are appended
/// via `merge_supplement` (`refine_checklist_answer`), fail-soft. Single-fact questions restrict
/// the evidence to the source numbers the draft already cites (so a near-duplicate's conflicting
/// value is never appended); aggregation questions (`is_aggregation_question`) use every
/// source.
///
/// Scope: the stage runs in [`Engine::ask`] (the non-streaming `POST /api/ask` path) only, like
/// [`AskVerify`]; the streaming path (`Engine::ask_prepared`) does not run it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AskChecklist {
    #[default]
    Off,
    Quotes,
    Repair,
}

impl AskChecklist {
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.map(str::trim) {
            None | Some("") | Some("off") | Some("false") => Ok(Self::Off),
            Some("quotes") => Ok(Self::Quotes),
            Some("repair") => Ok(Self::Repair),
            Some(other) => Err(StrataError::InvalidInput(format!(
                "STRATA_ASK_CHECKLIST must be off, quotes or repair; got {other}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Quotes => "quotes",
            Self::Repair => "repair",
        }
    }
}

/// Most focused sub-queries one aggregation-coverage retrieval pass issues.
pub const AGG_MAX_SUBQUERIES: usize = 4;
/// Default distinct-document ceiling for the merged aggregation evidence (`STRATA_ASK_AGG_MAX_DOCUMENTS`).
pub const AGG_DEFAULT_MAX_DOCUMENTS: usize = 60;
/// Accepted range of `STRATA_ASK_AGG_MAX_DOCUMENTS`.
pub const AGG_MAX_DOCUMENTS_MIN: usize = 50;
pub const AGG_MAX_DOCUMENTS_MAX: usize = 100;
/// Default hits requested per aggregation sub-query (`STRATA_ASK_AGG_STEP_TOP_K`).
pub const AGG_DEFAULT_STEP_TOP_K: usize = 5;
/// Accepted upper bound of `STRATA_ASK_AGG_STEP_TOP_K`.
pub const AGG_STEP_TOP_K_MAX: usize = 10;
/// Default rerank-score band below the k-th document's score within which further documents
/// join the prompt (`STRATA_ASK_AGG_SCORE_DELTA`).
pub const AGG_DEFAULT_SCORE_DELTA: f32 = 0.05;

/// `STRATA_ASK_AGG_RETRIEVAL` (default `off`): the aggregation-coverage retrieval pass. `off`
/// keeps retrieval, prompt and response byte-identical. `topics` applies, on aggregation
/// questions only (`is_aggregation_question`) with a base retrieval, up to
/// [`AGG_MAX_SUBQUERIES`] focused sub-query retrieval steps (`aggregation_subqueries`, mirrored
/// on the multi-hop step `Engine::query` request), merges their documents into the ask's
/// sources (`merge_step_results`, reranked against the original question and score-promoted like
/// the multi-hop path), and selects documents by score coverage (`coverage_selection`). Runs in
/// `Engine::prepare_ask`, so it applies to both the non-streaming `POST /api/ask` and the
/// streaming `POST /api/ask/stream` paths (before generation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AskAggRetrieval {
    #[default]
    Off,
    Topics,
}

impl AskAggRetrieval {
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.map(str::trim) {
            None | Some("") | Some("off") | Some("false") => Ok(Self::Off),
            Some("topics") => Ok(Self::Topics),
            Some(other) => Err(StrataError::InvalidInput(format!(
                "STRATA_ASK_AGG_RETRIEVAL must be off or topics; got {other}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Topics => "topics",
        }
    }
}

/// Diagnostics of the aggregation-coverage retrieval pass, reported on
/// [`AskResponse::agg_retrieval`] when it ran.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct AggRetrievalInfo {
    /// Focused sub-query retrieval steps issued (at most [`AGG_MAX_SUBQUERIES`]).
    pub subqueries: usize,
    /// Distinct documents in the final sources that the base retrieval did not return.
    pub docs_added: usize,
}

/// The number of interrogative-led question clauses in `question`: the text is split on `?`,
/// `;`, a sentence end (`. `), ` and ` (with or without a preceding comma) and `, `, and a
/// clause counts when its first word is what/which/how/why/when/who/where. A question with two
/// or more such clauses asks several things ("what caused X and what exception did we apply");
/// an interrogative word inside a subordinate clause ("track when the stream ends") is not a
/// clause of its own and does not count.
fn question_clause_count(question: &str) -> usize {
    let mut normalized = question.to_lowercase();
    for pat in [", and ", " and ", ". ", ", ", "?", ";"] {
        normalized = normalized.replace(pat, "\n");
    }
    normalized
        .lines()
        .filter(|line| {
            let first = line
                .trim()
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .find(|w| !w.is_empty())
                .unwrap_or("");
            matches!(
                first,
                "what" | "which" | "how" | "why" | "when" | "who" | "where"
            )
        })
        .count()
}

/// True when the question asks for several items spread across the sources. The rule fires on:
/// - a count or superlative ("how many", "how much", "the most/fewest/least", "highest/largest/
///   greatest number");
/// - an explicit enumeration phrase ("list all/every/the", "name all/every", "across all",
///   "enumerate all/every", "what are all ", "list all/every ", "summarize all/every ");
/// - a plural-customer exception question ("which customers/accounts/clients/users were");
/// - a complete-procedure phrase ("the complete ...", "complete SOP/procedure/list",
///   "end-to-end process", "procedure for");
/// - a multi-part question (two or more interrogative-led question clauses: "what caused X and
///   what exception did we apply").
///
/// Bare `all`/`each`/`every` words ("the all-hands", "each entry"), generic `which <plural>`
/// ("which items") and bare `complete`/`procedure`/`workflow` words are deliberately NOT cues:
/// they produced 19 weak-only false positives in the dev120 audit. Gates the
/// `STRATA_ASK_VERIFY=aggregate` checklist pass: a single-fact question keeps the draft.
pub fn is_aggregation_question(question: &str) -> bool {
    let lower = question.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .collect();
    let has_pair = |a: &str, b: &str| words.windows(2).any(|w| w[0] == a && w[1] == b);
    if has_pair("how", "many")
        || has_pair("how", "much")
        || has_pair("the", "most")
        || has_pair("the", "fewest")
        || has_pair("the", "least")
        || has_pair("highest", "number")
        || has_pair("largest", "number")
        || has_pair("greatest", "number")
        || has_pair("list", "all")
        || has_pair("list", "every")
        || has_pair("list", "the")
        || has_pair("name", "all")
        || has_pair("name", "every")
        || has_pair("across", "all")
        || has_pair("enumerate", "all")
        || has_pair("enumerate", "every")
    {
        return true;
    }
    // Complete-procedure and enumeration phrases (phrase patterns, not bare words).
    if lower.contains("the complete ")
        || lower.contains("complete sop")
        || lower.contains("complete procedure")
        || lower.contains("complete list")
        || lower.contains("end-to-end process")
        || lower.contains("procedure for")
        || lower.contains("what are all ")
        || lower.contains("summarize every ")
        || lower.contains("summarize all ")
        || lower.contains("list all ")
        || lower.contains("list every ")
        || lower.contains("which customers were")
        || lower.contains("which accounts were")
        || lower.contains("which clients were")
        || lower.contains("which users were")
    {
        return true;
    }
    question_clause_count(question) >= 2
}

/// Strip bracketed citation markers such as `[1]`, `[2, 5]` and `[G1]` from a span.
fn strip_citation_markers_for_span(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find(']') else {
            out.push('[');
            out.push_str(after);
            return out;
        };
        let inner = &after[..close];
        let numeric = !inner.is_empty()
            && inner.split(',').all(|part| {
                let part = part.trim();
                let part = part
                    .strip_prefix('G')
                    .or_else(|| part.strip_prefix('g'))
                    .unwrap_or(part);
                !part.is_empty() && part.chars().all(|c| c.is_ascii_digit())
            });
        if !numeric {
            out.push('[');
            out.push_str(inner);
            out.push(']');
        }
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

/// Remove balanced parenthetical groups `(...)` (an acronym or an alternate-unit aside) from a
/// span. An unbalanced parenthesis pair leaves the text unchanged.
fn strip_parentheticals(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut depth = 0usize;
    for ch in text.chars() {
        match ch {
            '(' => depth += 1,
            ')' => {
                if depth > 0 {
                    depth -= 1;
                } else {
                    out.push(ch);
                }
            }
            _ => {
                if depth == 0 {
                    out.push(ch);
                }
            }
        }
    }
    if depth == 0 { out } else { text.to_string() }
}

/// Drop a leading comparison hedge before a number ("more than 310" -> "310", "nearly 12 km" ->
/// "12 km"). Only numeric remainders are changed, so an ordinary "about the team" span is kept.
fn strip_numeric_hedge(span: &str) -> String {
    const HEDGES: &[&str] = &[
        "more than ",
        "nearly ",
        "about ",
        "around ",
        "approximately ",
        "roughly ",
        "up to ",
        "at least ",
        "almost ",
        "over ",
        "under ",
    ];
    for hedge in HEDGES {
        if let Some(prefix) = span.get(..hedge.len())
            && prefix.eq_ignore_ascii_case(hedge)
        {
            let rest = span[hedge.len()..].trim();
            if rest
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit() || c == '$')
            {
                return rest.to_string();
            }
        }
    }
    span.to_string()
}

/// Clean a raw span: remove parenthetical asides, markdown emphasis, wrapping quotes, a trailing
/// period and a leading numeric hedge, in any order until stable.
fn cleanup_span(raw: &str) -> String {
    let mut span = raw.to_string();
    loop {
        let before = span.clone();
        span = strip_parentheticals(&span);
        span = span.trim().trim_matches(['*', '_', '`']).trim().to_string();
        span = span.trim_end_matches('.').trim().to_string();
        if span.chars().count() >= 2 && span.starts_with(['"', '\'']) && span.ends_with(['"', '\''])
        {
            let start = span.chars().next().map_or(0, char::len_utf8);
            let end = span
                .len()
                .saturating_sub(span.chars().last().map_or(0, char::len_utf8));
            span = span[start..end].trim().to_string();
        }
        span = strip_numeric_hedge(&span);
        span = span.trim().to_string();
        if span == before {
            break;
        }
    }
    span
}

/// Split a trailing `Short answer: <span>` line off a synthesis answer.
///
/// The last matching line wins (the prompt asks for it at the end). Every such line is removed
/// from the body; the span is cleaned of citation markers, markdown emphasis, wrapping quotes and
/// a trailing period. An empty or over-long span is `None`. Never loses content: an over-long
/// span leaves the text untouched, and a line-only synthesis keeps the original text as the body.
pub fn split_short_answer(text: &str) -> (String, Option<String>) {
    let mut found: Option<(usize, String)> = None;
    for (i, line) in text.lines().enumerate() {
        let trimmed = line.trim_start_matches([' ', '\t', '>', '*', '_', '#', '-']);
        let label = "short answer:";
        if trimmed.len() >= label.len()
            && trimmed.is_char_boundary(label.len())
            && trimmed[..label.len()].eq_ignore_ascii_case(label)
        {
            found = Some((i, trimmed[label.len()..].to_string()));
        }
    }
    let Some((line_idx, raw_span)) = found else {
        return (text.to_string(), None);
    };
    let mut span = strip_citation_markers_for_span(&raw_span);
    span = cleanup_span(&span);
    if span.chars().count() > SHORT_ANSWER_MAX_CHARS {
        return (text.to_string(), None);
    }
    let body = text
        .lines()
        .enumerate()
        .filter(|(i, _)| *i != line_idx)
        .map(|(_, l)| l)
        .collect::<Vec<_>>()
        .join("\n");
    let body = body.trim().to_string();
    let body = if body.is_empty() {
        text.to_string()
    } else {
        body
    };
    (body, (!span.is_empty()).then_some(span))
}

/// The span from a span-extraction reply: its first non-empty line, with a leading
/// `Short answer:` label, markdown emphasis, wrapping quotes, citation markers and a trailing
/// period removed. A blank, `NOT_FOUND` or over-long reply is `None` (keep the original answer).
pub fn parse_extracted_span(reply: &str) -> Option<String> {
    let line = reply.lines().map(str::trim).find(|l| !l.is_empty())?;
    let line = line.trim_matches(['*', '_', '`', ' ', '>', '#', '-']);
    let label = "short answer:";
    let line = if line.len() >= label.len()
        && line.is_char_boundary(label.len())
        && line[..label.len()].eq_ignore_ascii_case(label)
    {
        line[label.len()..]
            .trim()
            .trim_matches(['*', '_', '`'])
            .trim()
    } else {
        line
    };
    let span = strip_citation_markers_for_span(line);
    let span = cleanup_span(&span);
    let lower = span.to_ascii_lowercase();
    if span.is_empty()
        || !span.chars().any(|c| c.is_alphanumeric())
        || matches!(lower.as_str(), "not_found" | "not found" | "none")
        || span.chars().count() > SHORT_ANSWER_MAX_CHARS
    {
        return None;
    }
    Some(span)
}

/// Rewrites an answer's trailing `Short answer:` line with the span a bounded extraction call
/// returns when `STRATA_SHORT_ANSWER_EXTRACT` is on. The call sees the numbered `sources` block and
/// the prose answer, so the extracted span can be copied in the source sentence's full form rather
/// than the answer's shorthand. Fail-soft: a failed, timed-out, blank or `NOT_FOUND` reply returns
/// `raw_answer` unchanged; the prose body is always kept.
pub async fn refine_short_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &str,
) -> String {
    let (body, _existing) = split_short_answer(raw_answer);
    if body.trim().is_empty() {
        return raw_answer.to_string();
    }
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: SHORT_ANSWER_EXTRACT_PROMPT.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: format!("{sources}Question: {question}\n\nAnswer:\n{body}\n"),
        },
    ];
    let reply = tokio::time::timeout(
        SHORT_ANSWER_EXTRACT_TIMEOUT,
        inf.chat(&messages, SHORT_ANSWER_EXTRACT_MAX_TOKENS),
    )
    .await;
    let span = match reply {
        Ok(Ok(reply)) => parse_extracted_span(&reply),
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "short-answer extraction failed; keeping the answer");
            None
        }
        Err(_) => {
            tracing::warn!("short-answer extraction timed out; keeping the answer");
            None
        }
    };
    match span {
        Some(span) => format!("{}\nShort answer: {span}", body.trim_end()),
        None => raw_answer.to_string(),
    }
}

/// Span-mode extraction: always run a minimal-span pass over the prose answer so the scored
/// `Short answer:` line is copied verbatim from evidence rather than left as an overlong sentence.
/// Fail-soft: a failed, timed-out, blank or NOT_FOUND reply keeps the original answer.
pub async fn refine_span_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &str,
) -> String {
    let (body, _existing) = split_short_answer(raw_answer);
    if body.trim().is_empty() {
        return raw_answer.to_string();
    }
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: SPAN_EXTRACT_PROMPT.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: format!("{sources}Question: {question}\n\nAnswer:\n{body}\n"),
        },
    ];
    let reply = tokio::time::timeout(
        SHORT_ANSWER_EXTRACT_TIMEOUT,
        inf.chat(&messages, SHORT_ANSWER_EXTRACT_MAX_TOKENS),
    )
    .await;
    let reply = match reply {
        Ok(Ok(reply)) => reply,
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "span extraction failed; keeping the generated answer");
            return raw_answer.to_string();
        }
        Err(_) => {
            tracing::warn!("span extraction timed out; keeping the generated answer");
            return raw_answer.to_string();
        }
    };
    match parse_extracted_span(&reply) {
        Some(span) => format!("{body}\n\nShort answer: {span}"),
        None => raw_answer.to_string(),
    }
}

/// True when `line` is a bullet line (`- ...`, `* ...`, `• ...` or an exact `-`). A markdown
/// horizontal rule (`---`, `--`) or a negative number (`-5`) is not a bullet line.
fn is_bullet_line(line: &str) -> bool {
    line.starts_with("- ") || line.starts_with("* ") || line.starts_with("• ") || line.trim() == "-"
}

/// True when a bullet line is a ticked check item (`… ✓` / `… ✔`) rather than a fact: the
/// verification prompts forbid check marks, and a ticked line is a checklist item, never a fact.
fn is_ticked_bullet(line: &str) -> bool {
    line.trim_end().ends_with('✓') || line.trim_end().ends_with('✔')
}

/// Hardening caps for the verify/merge passes (`merge_supplement`, `merge_aggregate`): at most 6
/// appended lines, each at most 240 chars, at most 1500 chars added in total; a raw line longer
/// than 400 chars is rejected outright.
const MERGE_MAX_LINES: usize = 6;
const MERGE_MAX_LINE_CHARS: usize = 240;
const MERGE_REJECT_LINE_CHARS: usize = 400;
const MERGE_MAX_ADDED_CHARS: usize = 1500;

fn strip_bullet_marker(line: &str) -> &str {
    for marker in ["- ", "* ", "• "] {
        if let Some(rest) = line.strip_prefix(marker) {
            return rest.trim_start();
        }
    }
    line
}

/// True when `s` starts with a short numbered-list ordinal (`1. ...`, `2) ...`, `(2) ...`).
/// Longer leading numbers (years such as `2024. ...` and `(2024) ...`) are not ordinals.
fn starts_with_numbering(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0usize;
    if b.first() == Some(&b'(') {
        i = 1;
    }
    let start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    let digits = i - start;
    if digits == 0 || digits > 3 || i >= b.len() || !matches!(b[i], b'.' | b')') {
        return false;
    }
    let after = &s[i + 1..];
    after.chars().next().is_none_or(|c| c.is_whitespace())
}

/// True when `s` starts with a chat timestamp: a bracketed clock (`[09:00]`, `(09:00)`) or a
/// dash-led clock (`09:00 -`). A fact sentence beginning with a bare clock (`09:00 UTC is the
/// backup window`) is prose, not a timestamp artifact.
fn starts_with_timestamp(s: &str) -> bool {
    fn is_clock(candidate: &str) -> bool {
        let chars: Vec<char> = candidate.chars().take(5).collect();
        chars.len() == 5
            && chars[0].is_ascii_digit()
            && chars[1].is_ascii_digit()
            && chars[2] == ':'
            && chars[3].is_ascii_digit()
            && chars[4].is_ascii_digit()
    }
    let t = s.trim_start();
    for (open, close) in [('[', ']'), ('(', ')')] {
        if let Some(rest) = t.strip_prefix(open)
            && is_clock(rest)
            && rest.chars().nth(5) == Some(close)
        {
            return true;
        }
    }
    if is_clock(t) {
        let after: String = t.chars().skip(5).collect();
        let after = after.trim_start();
        if after.starts_with('-') || after.starts_with('–') || after.starts_with('—') {
            return true;
        }
    }
    false
}

fn is_slack_emoji_only(s: &str) -> bool {
    let tokens: Vec<&str> = s.split_whitespace().collect();
    !tokens.is_empty()
        && tokens.iter().all(|t| {
            t.len() >= 3
                && t.starts_with(':')
                && t.ends_with(':')
                && t[1..t.len() - 1]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '+' | '-'))
        })
}

/// True when `s` is a pipe-delimited table row: two or more non-empty cells separated by `|`,
/// with no backticks (a shell pipeline such as ``Run `psql | grep x | sort` `` is prose) and
/// short cell widths.
fn is_table_row(s: &str) -> bool {
    if s.contains('`') {
        return false;
    }
    let cells: Vec<&str> = s
        .split('|')
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .collect();
    cells.len() >= 2 && cells.iter().all(|c| c.chars().count() <= 40)
}

/// True when the text after a chat speaker is a non-word reaction payload: empty, `+1`/`-1`,
/// or emoji-only (no alphanumeric characters).
fn is_reaction_payload(rest: &str) -> bool {
    let r = rest.trim();
    if r.is_empty() || is_slack_emoji_only(r) || !r.chars().any(|c| c.is_alphanumeric()) {
        return true;
    }
    let first = r
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches(['.', ',', '!', '?']);
    first == "+1" || first == "-1"
}

/// True when `line` is a markdown/table/numbering/chat-noise artifact rather than a fact: a
/// horizontal rule (`---`, `***`), a pipe-delimited table row, a short numbered-list ordinal
/// (`1. ...`, `2) ...`), an emoji-only or Slack-emoji-code line, a bracketed/dash-led chat
/// timestamp, or a chat speaker reaction (`mike: +1 ...`). A backticked shell pipeline, a
/// clock-led fact (`09:00 UTC is ...`), a year-led sentence (`(2024) ...`, `2024. ...`) and a
/// lowercase speaker with a word payload (`total: +12% ...`) are facts and kept.
fn is_noise_line(line: &str) -> bool {
    let s = line.trim();
    if s.is_empty() {
        return true;
    }
    let rule_chars = s
        .chars()
        .filter(|c| matches!(c, '-' | '*' | '_' | '='))
        .count();
    if rule_chars >= 3
        && s.chars()
            .all(|c| matches!(c, '-' | '*' | '_' | '=') || c.is_whitespace())
    {
        return true;
    }
    if is_table_row(s) {
        return true;
    }
    if starts_with_numbering(s) {
        return true;
    }
    if !s.chars().any(|c| c.is_alphanumeric()) || is_slack_emoji_only(s) {
        return true;
    }
    if starts_with_timestamp(s) {
        return true;
    }
    if let Some((speaker, rest)) = s.split_once(':') {
        let speaker = speaker.trim();
        let handle_like = !speaker.is_empty()
            && speaker.len() <= 32
            && speaker.chars().all(|c| {
                c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '.' | '-')
            });
        if handle_like && is_reaction_payload(rest) {
            return true;
        }
    }
    false
}

/// The trailing `[n]` / `[n, m]` citation suffix of `line` (a trailing period included), if any.
fn trailing_citation_suffix(line: &str) -> Option<&str> {
    let trimmed = line.trim_end();
    let body = trimmed.strip_suffix('.').unwrap_or(trimmed);
    if !body.ends_with(']') {
        return None;
    }
    let open = body.rfind('[')?;
    let inner = &body[open + 1..body.len() - 1];
    let numeric = !inner.is_empty()
        && inner.split(',').all(|part| {
            let part = part.trim();
            !part.is_empty() && part.chars().all(|c| c.is_ascii_digit())
        });
    numeric.then_some(&trimmed[open..])
}

/// Truncate `line` to at most `max` chars, keeping a trailing `[n]` citation when it fits.
fn truncate_merge_line(line: &str, max: usize) -> String {
    if line.chars().count() <= max {
        return line.to_string();
    }
    let citation = trailing_citation_suffix(line);
    let body_limit = match citation {
        Some(marker) => max.saturating_sub(marker.chars().count() + 1),
        None => max,
    };
    let body: String = line
        .chars()
        .take(body_limit)
        .collect::<String>()
        .trim_end()
        .to_string();
    match citation {
        Some(marker) if !body.is_empty() => format!("{body} {marker}"),
        _ => body,
    }
}

/// Sanitize one merge candidate line: drop blank lines, lines over
/// [`MERGE_REJECT_LINE_CHARS`], empty bullet markers and noise artifacts; truncate lines longer
/// than [`MERGE_MAX_LINE_CHARS`]. Keeps the original bullet marker (or prose text) otherwise.
fn sanitize_merge_line(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.chars().count() > MERGE_REJECT_LINE_CHARS {
        return None;
    }
    let body = strip_bullet_marker(trimmed).trim();
    if body.is_empty() || is_noise_line(body) || is_noise_line(trimmed) {
        return None;
    }
    let text = truncate_merge_line(trimmed, MERGE_MAX_LINE_CHARS);
    if text.trim().is_empty() {
        return None;
    }
    Some(text)
}

fn is_kv_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "of"
            | "to"
            | "in"
            | "on"
            | "at"
            | "for"
            | "with"
            | "by"
            | "from"
            | "as"
            | "and"
            | "or"
            | "that"
            | "this"
            | "these"
            | "those"
            | "it"
            | "its"
            | "has"
            | "have"
            | "had"
            | "set"
            | "equals"
            | "equal"
            | "using"
            | "per"
            | "over"
            | "under"
            | "about"
            | "into"
            | "than"
            | "then"
            | "there"
            | "their"
            | "they"
            | "we"
            | "you"
            | "can"
            | "should"
            | "must"
            | "will"
            | "would"
            | "may"
            | "might"
            | "also"
            | "not"
            | "no"
            | "only"
            | "all"
            | "each"
            | "every"
            | "more"
            | "most"
            | "one"
            | "two"
            | "other"
            | "another"
            | "such"
            | "so"
            | "if"
            | "when"
            | "which"
            | "what"
            | "who"
            | "where"
            | "how"
    )
}

/// Tokenize a merge line for key/value and near-duplicate comparison (lowercased, commas between
/// digits removed, punctuation dropped except identifier punctuation).
fn merge_tokens(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if c == ','
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit()
        {
            continue;
        }
        if c.is_alphanumeric() || matches!(c, '_' | '.' | '-' | '$' | '%' | '/') {
            cur.push(c);
        } else if !cur.is_empty() {
            let tok = cur
                .trim_matches(|c: char| matches!(c, '.' | '-' | '/' | '$' | '%'))
                .to_lowercase();
            cur.clear();
            if !tok.is_empty() {
                out.push(tok);
            }
        }
    }
    let tok = cur
        .trim_matches(|c: char| matches!(c, '.' | '-' | '/' | '$' | '%'))
        .to_lowercase();
    if !tok.is_empty() {
        out.push(tok);
    }
    out
}

fn normalize_kv_value(token: &str) -> String {
    let mut v = token
        .trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | ')' | '('))
        .trim_start_matches('$')
        .trim_end_matches('%')
        .to_lowercase();
    let core = v
        .trim_end_matches(|c: char| c.is_ascii_alphabetic())
        .to_string();
    if core != v && !core.is_empty() && core.chars().all(|c| c.is_ascii_digit() || c == '.') {
        v = core;
    }
    if v.chars().all(|c| c.is_ascii_digit() || c == '.')
        && v.matches('.').count() == 1
        && let Some((int_part, frac)) = v.split_once('.')
    {
        let frac = frac.trim_end_matches('0');
        v = if frac.is_empty() {
            int_part.to_string()
        } else {
            format!("{int_part}.{frac}")
        };
    }
    v
}

fn is_value_token(token: &str) -> bool {
    token.chars().any(|c| c.is_ascii_digit())
        || (token.contains('_') && token.chars().any(|c| c.is_alphabetic()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct KeyValue {
    key: String,
    value: String,
    scope: String,
}

/// Extract `<key> <copula/colon> <numeric-or-identifier value>` triples from a line: the key
/// (the last 3 content tokens before the value), the normalised value, and the trailing scope
/// (the immediate unit token and any trailing scope words after the value). Used to reject a
/// verify bullet that states a different value for the same key and unit/scope the draft
/// already states; e.g. `The limit is 10 MiB` vs `The limit is 50 MiB` conflicts, while
/// `The limit is 10 MiB` vs `The limit is 50 uploads per minute` or `code 2 on failure` vs
/// `code 0 on success` do not.
fn extract_key_values(line: &str) -> Vec<KeyValue> {
    let stripped = strip_citation_markers_for_span(line);
    let mut out = Vec::new();
    for clause in stripped.split(['.', ',', ';', '\n']) {
        let clause = clause.replace([':', '='], " is ");
        let tokens = merge_tokens(&clause);
        let Some(idx) = tokens.iter().position(|t| is_value_token(t)) else {
            continue;
        };
        let value = normalize_kv_value(&tokens[idx]);
        if value.is_empty() {
            continue;
        }
        let key_tokens: Vec<String> = tokens[..idx]
            .iter()
            .filter(|t| !is_kv_stopword(t) && t.chars().count() >= 2)
            .cloned()
            .collect();
        if key_tokens.is_empty() {
            continue;
        }
        let start = key_tokens.len().saturating_sub(3);
        let scope = tokens[idx + 1..].join(" ");
        out.push(KeyValue {
            key: key_tokens[start..].join(" "),
            value,
            scope,
        });
    }
    out
}

/// True when `line` states a different numeric/identifier value for a key and unit/scope the
/// draft already states (`The limit is 10 MiB` vs `The limit is 50 MiB`).
fn conflicts_with_draft(line: &str, draft_kvs: &[KeyValue]) -> bool {
    extract_key_values(line).into_iter().any(|b| {
        draft_kvs
            .iter()
            .any(|d| d.key == b.key && d.scope == b.scope && d.value != b.value)
    })
}

fn near_identical_key(text: &str) -> Vec<String> {
    let stripped = strip_citation_markers_for_span(text);
    let body = strip_bullet_marker(stripped.trim());
    merge_tokens(body)
}

fn near_identical(a: &[String], b: &[String]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if a == b {
        return true;
    }
    let shared = a.iter().filter(|w| b.contains(w)).count();
    let mut union = a.to_vec();
    for w in b {
        if !union.contains(w) {
            union.push(w.clone());
        }
    }
    if shared >= 4 && shared * 5 >= union.len() * 4 {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    short.len() >= 2 && short.iter().all(|w| long.contains(w))
}

fn normalized_line_key(text: &str) -> String {
    let stripped = strip_citation_markers_for_span(text);
    collapse_whitespace(strip_bullet_marker(stripped.trim())).to_lowercase()
}

/// Filter and cap merge candidate lines: sanitize each line, dedupe near-identical bullets (and,
/// when `dedupe_against_draft`, lines already in the draft), reject a line stating a conflicting
/// value for a draft key when `check_draft_conflict`, and enforce [`MERGE_MAX_LINES`],
/// [`MERGE_MAX_LINE_CHARS`] and [`MERGE_MAX_ADDED_CHARS`]. The `Aggregate:` correction branch
/// passes `dedupe_against_draft = false` because its items replace the old draft.
fn collect_merge_lines(
    lines: &[&str],
    draft: &str,
    check_draft_conflict: bool,
    dedupe_against_draft: bool,
) -> Vec<String> {
    let draft_kvs: Vec<KeyValue> = if check_draft_conflict {
        draft.lines().flat_map(extract_key_values).collect()
    } else {
        Vec::new()
    };
    let draft_keys: Vec<Vec<String>> = if dedupe_against_draft {
        draft
            .lines()
            .map(near_identical_key)
            .filter(|k| !k.is_empty())
            .collect()
    } else {
        Vec::new()
    };
    let draft_flat = if dedupe_against_draft {
        normalized_line_key(draft)
    } else {
        String::new()
    };
    let mut out: Vec<String> = Vec::new();
    let mut seen: Vec<Vec<String>> = Vec::new();
    let mut added_chars = 0usize;
    for raw in lines {
        if out.len() >= MERGE_MAX_LINES {
            break;
        }
        let Some(line) = sanitize_merge_line(raw) else {
            continue;
        };
        let key = near_identical_key(&line);
        if key.is_empty() {
            continue;
        }
        if dedupe_against_draft {
            let flat = normalized_line_key(&line);
            if flat.chars().count() >= 12 && draft_flat.contains(flat.as_str()) {
                continue;
            }
            if draft_keys.iter().any(|k| near_identical(k, &key)) {
                continue;
            }
        }
        if seen.iter().any(|k| near_identical(k, &key)) {
            continue;
        }
        if check_draft_conflict && conflicts_with_draft(&line, &draft_kvs) {
            continue;
        }
        let cost = line.chars().count() + 1;
        if added_chars + cost > MERGE_MAX_ADDED_CHARS {
            break;
        }
        added_chars += cost;
        seen.push(key);
        out.push(line);
    }
    out
}

/// Merge a supplement reply into the draft answer: keep the draft verbatim and append only the
/// bullet lines of the reply (so any preamble, checklist or reasoning the model emitted is
/// dropped); a prose-only reply is appended whole. Ticked checklist bullets (`… ✓` / `… ✔`) are
/// dropped, and when the reply had bullet lines but every one was ticked nothing is appended.
/// An empty or `NONE`-only reply returns the draft unchanged; a `NONE` first line does not
/// discard bullets or prose that follow it (`NONE\n- fact [1]` appends the fact, mirroring
/// `merge_aggregate`), and `NONE` lines are skipped. Hardened by [`collect_merge_lines`]: at
/// most [`MERGE_MAX_LINES`] appended lines each at most [`MERGE_MAX_LINE_CHARS`] chars and at
/// most [`MERGE_MAX_ADDED_CHARS`] added chars; lines over [`MERGE_REJECT_LINE_CHARS`], markdown
/// rules/tables/numbering/chat noise, near-duplicate bullets and bullets stating a different
/// value for a key the draft states are rejected. Mirrors `merge_supplement` in
/// `eval/enterpriserag/replay_answer.py`.
pub fn merge_supplement(draft: &str, reply: &str) -> String {
    let text = reply.trim();
    if text.is_empty() {
        return draft.to_string();
    }
    let bullet_lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| is_bullet_line(line))
        .collect();
    let bullets: Vec<&str> = bullet_lines
        .iter()
        .copied()
        .filter(|line| !is_ticked_bullet(line))
        .collect();
    // The reply was a bulleted checklist whose every line was ticked: no fact to append.
    if !bullet_lines.is_empty() && bullets.is_empty() {
        return draft.to_string();
    }
    let prose: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !is_none_line(line))
        .collect();
    let raw: Vec<&str> = if bullets.is_empty() { prose } else { bullets };
    let kept = collect_merge_lines(&raw, draft, true, true);
    if kept.is_empty() {
        return draft.to_string();
    }
    format!(
        "{}\n\nAdditional details from the sources:\n{}",
        draft.trim_end(),
        kept.join("\n")
    )
}

/// One line of an aggregation-checklist reply, classified after markdown normalisation.
enum AggregateLine {
    /// `Aggregate: …` — a corrected count or winner (the draft's is wrong); the text is the
    /// corrected sentence with the `Aggregate:` label stripped.
    Aggregate(String),
    /// `Unavailable: …` — the sources do not state the exact value the question asks for.
    Unavailable(String),
    /// A missing-item bullet.
    Bullet(String),
    /// Anything else (preamble, `NONE`, prose).
    Other,
}

/// Classify one reply line. Markdown around the label is accepted (`**Aggregate:** 16 items`,
/// `### Aggregate: 16 items`, `- **Aggregate:** 16 items`, `**Unavailable:** …`): heading marks,
/// a bullet marker and `*` / backtick emphasis are stripped from a special line's text. `_` is
/// kept (identifiers such as `overall_timeout_ms`). The `Aggregate:` label itself is stripped
/// from the correction's text so the user-visible answer does not keep the reply's protocol label.
fn classify_aggregate_line(line: &str) -> AggregateLine {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return AggregateLine::Other;
    }
    let mut s = trimmed.trim_start_matches('#').trim_start();
    for marker in ["- ", "* ", "• "] {
        if let Some(rest) = s.strip_prefix(marker) {
            s = rest.trim_start();
            break;
        }
    }
    let cleaned: String = s.chars().filter(|c| !matches!(c, '*' | '`')).collect();
    let cleaned = cleaned.trim();
    let lower = cleaned.to_lowercase();
    if lower.starts_with("aggregate:") {
        let rest = cleaned
            .get("aggregate:".len()..)
            .map(str::trim)
            .unwrap_or("");
        // A bare `Aggregate:` label with no correction text is not a replacement answer.
        if rest.is_empty() {
            return AggregateLine::Other;
        }
        return AggregateLine::Aggregate(rest.to_string());
    }
    if lower.starts_with("unavailable:") {
        return AggregateLine::Unavailable(cleaned.to_string());
    }
    if is_bullet_line(trimmed) {
        return AggregateLine::Bullet(trimmed.to_string());
    }
    AggregateLine::Other
}

/// True when an aggregation-checklist reply carries an `Aggregate:` correction (in any markdown
/// form): the reply then replaces the draft answer ([`merge_aggregate`]).
pub fn reply_has_aggregate_correction(reply: &str) -> bool {
    reply
        .lines()
        .any(|line| matches!(classify_aggregate_line(line), AggregateLine::Aggregate(_)))
}

/// True when a reply line is the `NONE` sentinel (markdown and a trailing period ignored).
fn is_none_line(line: &str) -> bool {
    let s: String = line
        .trim()
        .chars()
        .filter(|c| !matches!(c, '*' | '_' | '`' | '#'))
        .collect();
    s.trim().trim_end_matches('.').eq_ignore_ascii_case("none")
}

/// Merge an aggregation-checklist reply into the draft answer. The reply is classified line by
/// line ([`classify_aggregate_line`], markdown-tolerant):
/// - An `Aggregate: …` correction means the draft's count or winner is wrong. The reply is the
///   corrected answer (corrected sentence first, then the enumerated items), so it **replaces**
///   the draft: the draft's old figure is not kept beside the corrected one. The `Aggregate:`
///   protocol label is stripped from the corrected sentence.
/// - An `Unavailable: …` note is **prepended** to the draft, so the answer leads with the caveat
///   that the sources do not state the exact asked value; the draft's body follows.
/// - Missing-item bullets are appended under "Additional items from the sources:" with the draft
///   kept verbatim; ticked checklist bullets (`… ✓` / `… ✔`) are dropped, and a bulleted reply
///   whose every bullet was ticked adds nothing.
///
/// A `NONE` line leaves the draft unchanged unless the reply also carries bullets or a special
/// line (`NONE\nAggregate: …` is a correction). An empty reply or a `NONE`-only reply returns the
/// draft unchanged; a prose-only reply with neither bullets nor special lines is appended whole.
/// Bullets and prose go through [`collect_merge_lines`] (caps, noise, dedupe, conflicting-value
/// rejection); an explicit `Aggregate:` correction is exempt from the conflict rule.
/// Mirrors `merge_aggregate` in `eval/enterpriserag/replay_answer.py`.
pub fn merge_aggregate(draft: &str, reply: &str) -> String {
    let text = reply.trim();
    if text.is_empty() {
        return draft.to_string();
    }
    let mut bullets: Vec<String> = Vec::new();
    let mut bullet_lines = 0usize;
    let mut aggregate: Option<String> = None;
    let mut unavailable: Option<String> = None;
    let mut prose: Vec<String> = Vec::new();
    for line in text.lines() {
        match classify_aggregate_line(line) {
            AggregateLine::Aggregate(s) => {
                if aggregate.is_none() {
                    aggregate = Some(s);
                }
            }
            AggregateLine::Unavailable(s) => {
                if unavailable.is_none() {
                    unavailable = Some(s);
                }
            }
            AggregateLine::Bullet(s) => {
                bullet_lines += 1;
                if !is_ticked_bullet(&s) {
                    bullets.push(s);
                }
            }
            AggregateLine::Other => {
                let trimmed = line.trim();
                if !trimmed.is_empty() && !is_none_line(trimmed) {
                    prose.push(trimmed.to_string());
                }
            }
        }
    }
    // 1. A correction replaces the draft: the corrected sentence first, then the items.
    if let Some(agg) = aggregate {
        let mut out = agg;
        let bullet_refs: Vec<&str> = bullets.iter().map(String::as_str).collect();
        // The corrected reply replaces the draft, so its items are neither checked against the
        // draft's old values nor deduped against the old draft's lines.
        let kept = collect_merge_lines(&bullet_refs, draft, false, false);
        if !kept.is_empty() {
            out.push_str("\n\n");
            out.push_str(&kept.join("\n"));
        }
        if let Some(un) = unavailable {
            out.push_str("\n\n");
            out.push_str(&un);
        }
        return out;
    }
    // 2. An unavailability note leads the answer; the draft follows.
    if let Some(un) = unavailable {
        let mut out = format!("{un}\n\n{}", draft.trim_end());
        let bullet_refs: Vec<&str> = bullets.iter().map(String::as_str).collect();
        let kept = collect_merge_lines(&bullet_refs, draft, true, true);
        if !kept.is_empty() {
            out.push_str("\n\nAdditional items from the sources:\n");
            out.push_str(&kept.join("\n"));
        }
        return out;
    }
    // 3. Bullets only: append them to the draft.
    if !bullets.is_empty() {
        let bullet_refs: Vec<&str> = bullets.iter().map(String::as_str).collect();
        let kept = collect_merge_lines(&bullet_refs, draft, true, true);
        if kept.is_empty() {
            return draft.to_string();
        }
        return format!(
            "{}\n\nAdditional items from the sources:\n{}",
            draft.trim_end(),
            kept.join("\n")
        );
    }
    // 4. A bulleted checklist whose every line was ticked: nothing to add.
    if bullet_lines > 0 {
        return draft.to_string();
    }
    // 5. NONE only (or empty): the draft stands.
    if prose.is_empty() {
        return draft.to_string();
    }
    // 6. A prose-only reply is appended whole (same rule as merge_supplement).
    let prose_refs: Vec<&str> = prose.iter().map(String::as_str).collect();
    let kept = collect_merge_lines(&prose_refs, draft, true, true);
    if kept.is_empty() {
        return draft.to_string();
    }
    format!("{}\n\n{}", draft.trim_end(), kept.join("\n"))
}

/// The `[n]` / `[n, m]` citation numbers in `text`, in first-mention order — the same marker
/// syntax [`extract_citations`] parses.
fn citation_numbers(text: &str) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        let Some(close) = after.find(']') else { break };
        let inner = &after[..close];
        let numbers: Option<Vec<usize>> = inner
            .split(',')
            .map(|s| s.trim().parse::<usize>().ok())
            .collect();
        let Some(numbers) = numbers else {
            rest = after;
            continue;
        };
        for n in numbers {
            if !out.contains(&n) {
                out.push(n);
            }
        }
        rest = &after[close + 1..];
    }
    out
}

/// Preserve the draft's citations across a rewriting verify pass: the additive rewrite replaces
/// the draft, and a rewrite that omits a `[n]` marker the draft cited would drop that source
/// from `finish_ask`'s citation list (and from the cited documents a benchmark answer returns).
/// Any draft citation number missing from `reply` is re-attached as a trailing
/// `Also cited: [n] …` line; a reply that keeps every draft citation is returned unchanged.
fn preserve_draft_citations(draft: &str, reply: &str) -> String {
    let kept = citation_numbers(reply);
    let missing: Vec<usize> = citation_numbers(draft)
        .into_iter()
        .filter(|n| !kept.contains(n))
        .collect();
    if missing.is_empty() {
        return reply.to_string();
    }
    let markers: Vec<String> = missing.iter().map(|n| format!("[{n}]")).collect();
    format!("{reply}\n\nAlso cited: {}", markers.join(" "))
}

/// Output budget of an answer-stage verify call: the draft's own budget, floored at 4096 tokens
/// so a verify reply is not cut off at a small synthesis cap, capped at [`MAX_ANSWER_TOKENS`].
fn verify_max_tokens(draft_max_tokens: u32) -> u32 {
    draft_max_tokens.clamp(4096, MAX_ANSWER_TOKENS)
}

/// One verification chat call over the numbered sources and the draft body, bounded by
/// `timeout`. `None` means the call failed, timed out, returned a blank reply, or was truncated
/// (`finish_reason == "length"` — a truncated verify reply is corrupt and is never applied;
/// fail-soft: the caller keeps the draft).
#[allow(clippy::too_many_arguments)]
async fn verify_chat(
    inf: &InferenceHandle,
    prompt: &str,
    sources: &str,
    question: &str,
    body: &str,
    max_tokens: u32,
    timeout: std::time::Duration,
    label: &str,
) -> Option<String> {
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: prompt.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: format!("{sources}Question: {question}\n\nDraft answer:\n{body}\n"),
        },
    ];
    match tokio::time::timeout(timeout, inf.chat_outcome(&messages, max_tokens)).await {
        Ok(Ok(reply)) => {
            if reply.finish_reason.as_deref() == Some("length") {
                tracing::warn!(
                    "{label} reply was truncated (finish_reason=length); keeping the draft answer"
                );
                return None;
            }
            let text = reply.text.trim().to_string();
            (!text.is_empty()).then_some(text)
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "{label} failed; keeping the draft answer");
            None
        }
        Err(_) => {
            tracing::warn!("{label} timed out; keeping the draft answer");
            None
        }
    }
}

/// True when a verify reply is a `NONE` sentinel or a refusal rather than a rewritten answer.
/// The additive rewrite replaces the draft, so a refusal must never replace it.
fn is_refusal_like_reply(reply: &str) -> bool {
    let text = reply.trim();
    if text.is_empty() {
        return true;
    }
    if text.lines().all(is_none_line) {
        return true;
    }
    let lower = collapse_whitespace(text).to_lowercase();
    const REFUSAL_PREFIXES: &[&str] = &[
        "i'm sorry",
        "i am sorry",
        "sorry",
        "i apologize",
        "apologies",
        "i cannot",
        "i can't",
        "i am unable",
        "i'm unable",
        "i am not able",
        "i don't know",
        "i do not know",
        "as an ai",
        "unable to answer",
        "cannot answer",
    ];
    REFUSAL_PREFIXES.iter().any(|p| lower.starts_with(p))
}

/// Aggregation checklist (`STRATA_ASK_VERIFY=aggregate`): one bounded chat call over the same
/// numbered `sources` and the draft answer walks the sources one at a time and returns the
/// items the draft does not state; `merge_aggregate` appends them to the draft (and any
/// `Aggregate:` count/winner correction or `Unavailable:` note). Fail-soft: a failed, timed-out,
/// blank or `NONE` reply keeps `raw_answer` unchanged.
pub async fn refine_aggregate_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &str,
    max_tokens: u32,
) -> String {
    refine_aggregate_answer_with_timeout(
        inf,
        question,
        raw_answer,
        sources,
        max_tokens,
        AGGREGATE_VERIFY_TIMEOUT,
    )
    .await
}

/// [`refine_aggregate_answer`] with an explicit wall-clock bound (tests use a short one).
pub(crate) async fn refine_aggregate_answer_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &str,
    max_tokens: u32,
    timeout: std::time::Duration,
) -> String {
    let (body, span) = split_short_answer(raw_answer);
    if body.trim().is_empty() {
        return raw_answer.to_string();
    }
    let Some(reply) = verify_chat(
        inf,
        VERIFY_AGGREGATE_PROMPT,
        sources,
        question,
        &body,
        max_tokens,
        timeout,
        "aggregation checklist",
    )
    .await
    else {
        return raw_answer.to_string();
    };
    let merged = merge_aggregate(&body, &reply);
    if merged == body {
        return raw_answer.to_string();
    }
    if reply_has_aggregate_correction(&reply) {
        // The correction replaced the draft, so the draft's Short answer span (which stated the
        // old count or winner) is not re-attached. The draft's [n] citations that the corrected
        // answer does not repeat are re-attached, so the correction does not drop a document
        // from `finish_ask`'s citation list (cited-docs-only recall).
        return preserve_draft_citations(&body, &merged);
    }
    match span {
        Some(span) => format!("{merged}\nShort answer: {span}"),
        None => merged,
    }
}

/// Supplement verification (`STRATA_ASK_VERIFY`): one bounded chat call over the same numbered
/// `sources` and the draft answer returns only the missing facts; they are appended to the
/// draft. Fail-soft: a failed, timed-out, blank or `NONE` reply keeps `raw_answer` unchanged.
pub async fn refine_supplement_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &str,
    max_tokens: u32,
) -> String {
    refine_supplement_answer_with_timeout(
        inf,
        question,
        raw_answer,
        sources,
        max_tokens,
        SUPPLEMENT_VERIFY_TIMEOUT,
    )
    .await
}

/// [`refine_supplement_answer`] with an explicit wall-clock bound (tests use a short one).
pub(crate) async fn refine_supplement_answer_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &str,
    max_tokens: u32,
    timeout: std::time::Duration,
) -> String {
    let (body, span) = split_short_answer(raw_answer);
    if body.trim().is_empty() {
        return raw_answer.to_string();
    }
    let Some(reply) = verify_chat(
        inf,
        VERIFY_SUPPLEMENT_PROMPT,
        sources,
        question,
        &body,
        max_tokens,
        timeout,
        "supplement verification",
    )
    .await
    else {
        return raw_answer.to_string();
    };
    let merged = merge_supplement(&body, &reply);
    if merged == body {
        return raw_answer.to_string();
    }
    match span {
        Some(span) => format!("{merged}\nShort answer: {span}"),
        None => merged,
    }
}

/// Additive verification (`STRATA_ASK_VERIFY=additive`): one bounded chat call over the same
/// numbered `sources` and the draft answer returns the complete answer with the missing facts
/// added; the reply replaces the draft. The draft's `[n]` citations that the rewrite dropped are
/// re-attached (`preserve_draft_citations`). Fail-soft: a failed, timed-out or blank reply keeps
/// `raw_answer` unchanged.
pub async fn refine_additive_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &str,
    max_tokens: u32,
) -> String {
    refine_additive_answer_with_timeout(
        inf,
        question,
        raw_answer,
        sources,
        max_tokens,
        SUPPLEMENT_VERIFY_TIMEOUT,
    )
    .await
}

/// [`refine_additive_answer`] with an explicit wall-clock bound (tests use a short one).
pub(crate) async fn refine_additive_answer_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &str,
    max_tokens: u32,
    timeout: std::time::Duration,
) -> String {
    let (body, span) = split_short_answer(raw_answer);
    if body.trim().is_empty() {
        return raw_answer.to_string();
    }
    let Some(reply) = verify_chat(
        inf,
        VERIFY_ADDITIVE_PROMPT,
        sources,
        question,
        &body,
        max_tokens,
        timeout,
        "additive verification",
    )
    .await
    else {
        return raw_answer.to_string();
    };
    // A `NONE` or refusal reply must not replace the draft.
    if is_refusal_like_reply(&reply) {
        tracing::warn!(
            "additive verification reply was NONE or a refusal; keeping the draft answer"
        );
        return raw_answer.to_string();
    }
    let text = preserve_draft_citations(&body, &reply);
    match span {
        Some(span) => format!("{text}\nShort answer: {span}"),
        None => text,
    }
}

/// The numbered sources for the checklist stage (`STRATA_ASK_CHECKLIST`): one
/// [`crate::ask_checklist::ChecklistSource`] per document in prompt order (the `[n]` numbering
/// `source_block` uses), with the document's included chunk texts joined by newlines.
pub fn checklist_sources(results: &[QueryResult]) -> Vec<crate::ask_checklist::ChecklistSource> {
    group_documents(results)
        .iter()
        .enumerate()
        .map(|(n, idx)| {
            let first = &results[idx[0]];
            crate::ask_checklist::ChecklistSource {
                number: n + 1,
                title: first.title.clone(),
                text: idx
                    .iter()
                    .map(|&i| results[i].text.trim())
                    .collect::<Vec<_>>()
                    .join("\n"),
            }
        })
        .collect()
}

/// One bounded chat call for the checklist repair pass (`STRATA_ASK_CHECKLIST=repair`): the
/// system prompt is [`VERIFY_CHECKLIST_PROMPT`] and the user message is the question, the draft
/// body and only the uncovered sentences ([`crate::ask_checklist::checklist_user_message`]).
/// `None` on error, timeout, blank reply or a truncated reply (`finish_reason == "length"`).
async fn checklist_chat(
    inf: &InferenceHandle,
    question: &str,
    body: &str,
    uncovered: &[crate::ask_checklist::Evidence],
    max_tokens: u32,
    timeout: std::time::Duration,
) -> Option<String> {
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: VERIFY_CHECKLIST_PROMPT.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: crate::ask_checklist::checklist_user_message(question, body, uncovered),
        },
    ];
    match tokio::time::timeout(timeout, inf.chat_outcome(&messages, max_tokens)).await {
        Ok(Ok(reply)) => {
            if reply.finish_reason.as_deref() == Some("length") {
                tracing::warn!(
                    "checklist repair reply was truncated (finish_reason=length); keeping the draft answer"
                );
                return None;
            }
            let text = reply.text.trim().to_string();
            (!text.is_empty()).then_some(text)
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "checklist repair failed; keeping the draft answer");
            None
        }
        Err(_) => {
            tracing::warn!("checklist repair timed out; keeping the draft answer");
            None
        }
    }
}

/// Checklist repair (`STRATA_ASK_CHECKLIST=repair`): deterministically find the uncovered source
/// sentences for the question and the draft (`crate::ask_checklist::checklist_uncovered`), send
/// only those sentences with the question and draft to one bounded chat call, and append the
/// reply's missing-detail bullets with `merge_supplement` (the draft's `Short answer:` span is
/// re-attached). Returns `(answer, fired)`; no uncovered evidence makes no chat call, and a
/// failed, timed-out, blank, truncated (`finish_reason == "length"`) or `NONE` reply keeps
/// `raw_answer` unchanged with `fired == false`.
pub async fn refine_checklist_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
) -> (String, bool) {
    refine_checklist_answer_with_timeout(
        inf,
        question,
        raw_answer,
        sources,
        max_tokens,
        CHECKLIST_VERIFY_TIMEOUT,
    )
    .await
}

/// [`refine_checklist_answer`] with an explicit wall-clock bound (tests use a short one).
pub(crate) async fn refine_checklist_answer_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
    timeout: std::time::Duration,
) -> (String, bool) {
    let (body, span) = split_short_answer(raw_answer);
    if body.trim().is_empty() {
        return (raw_answer.to_string(), false);
    }
    let uncovered = crate::ask_checklist::checklist_uncovered(question, &body, sources);
    if uncovered.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let Some(reply) = checklist_chat(inf, question, &body, &uncovered, max_tokens, timeout).await
    else {
        return (raw_answer.to_string(), false);
    };
    let merged = merge_supplement(&body, &reply);
    if merged == body {
        return (raw_answer.to_string(), false);
    }
    let out = match span {
        Some(span) => format!("{merged}\nShort answer: {span}"),
        None => merged,
    };
    (out, true)
}

/// `STRATA_ASK_FACT_QUOTES` (default false): the validated fact-quote completeness pass. One
/// bounded chat call asks for up to 8 missing facts tied to the question's subparts as JSON
/// `{"subpart", "source", "quote", "attribute"}`; the code validates every quote as a
/// whitespace-normalised verbatim substring of the cited source, requires a value/rare term not
/// already in the draft, dedupes, and appends deterministic `- <quote> [n]` bullets. The prompt
/// is synthetic (not mirrored by the Python eval prompts).
const FACT_QUOTES_PROMPT: &str = "You are given a question, its numbered subparts, a draft answer and numbered sources. Find facts that answer the question's subparts and are missing from the draft. Each fact must be supported by a sentence quoted verbatim from exactly one numbered source. Output strict JSON only, in exactly this form: {\"facts\":[{\"subpart\":1,\"source\":2,\"quote\":\"verbatim sentence from source 2\",\"attribute\":\"field the question asks for\"}]} where subpart is the 1-based subpart number the fact answers, source is the 1-based source number the quote comes from, quote is an exact sentence from that source, and attribute names the field asked for. Output at most 8 facts. If no fact is missing, output {\"facts\":[]}. Do not output any other text.";

const FACT_QUOTES_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);
const FACT_QUOTES_MAX: usize = 8;
const FACT_QUOTES_MAX_ADDED_CHARS: usize = 1500;
const FACT_QUOTE_MAX_CHARS: usize = 400;

/// One validated fact-quote candidate tied to a question subpart and a numbered source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactQuote {
    pub subpart: usize,
    pub source: usize,
    pub quote: String,
    pub attribute: String,
}

/// Parse a fact-quotes reply into candidates. Accepts a JSON object `{"facts":[...]}` (optionally
/// inside one markdown code fence) or a bare JSON array of fact objects. Each fact object must
/// carry integer `subpart` and `source`, string `quote` and string `attribute`; any malformed
/// shape returns `None`. Range, verbatim, novelty and cap checks live in
/// [`validate_fact_quotes`].
pub fn parse_fact_quotes(reply: &str) -> Option<Vec<FactQuote>> {
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        return None;
    }
    if is_none_line(trimmed) {
        return Some(Vec::new());
    }
    let body = strip_json_fence(trimmed)?;
    let value: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    let list = match &value {
        serde_json::Value::Object(map) => map.get("facts")?.as_array()?,
        serde_json::Value::Array(list) => list,
        _ => return None,
    };
    let mut out = Vec::new();
    for item in list {
        let obj = item.as_object()?;
        let subpart = json_number_to_index(obj.get("subpart")?)?;
        let source = json_number_to_index(obj.get("source")?)?;
        let quote = obj.get("quote")?.as_str()?.to_string();
        let attribute = obj.get("attribute")?.as_str()?.to_string();
        out.push(FactQuote {
            subpart,
            source,
            quote,
            attribute,
        });
    }
    Some(out)
}

/// Validate parsed fact quotes against the draft and the numbered sources: the source and subpart
/// numbers must be in range, the quote (whitespace-normalised) must be a verbatim substring of
/// the cited source's included text, it must be non-empty, non-noise, at most
/// [`FACT_QUOTE_MAX_CHARS`] chars, not already in the draft, carry at least one salient
/// (value/numeric/identifier/quoted/proper) token absent from the draft, and be unique. At most
/// [`FACT_QUOTES_MAX`] quotes and [`FACT_QUOTES_MAX_ADDED_CHARS`] rendered chars (header,
/// bullet prefixes and newlines included) are kept.
pub fn validate_fact_quotes(
    parsed: &[FactQuote],
    draft_body: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    n_subparts: usize,
) -> Vec<FactQuote> {
    let draft_tokens: HashSet<String> = crate::ask_checklist::canonical_tokens(draft_body)
        .into_iter()
        .collect();
    let draft_flat = collapse_whitespace(draft_body).to_lowercase();
    let normalized_sources: HashMap<usize, String> = sources
        .iter()
        .map(|s| (s.number, collapse_whitespace(&s.text)))
        .collect();
    let header_chars = crate::ask_checklist::CHECKLIST_HEADER.chars().count();
    let mut out: Vec<FactQuote> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut added_chars = 0usize;
    for fact in parsed {
        if out.len() >= FACT_QUOTES_MAX {
            break;
        }
        if fact.subpart == 0 || fact.subpart > n_subparts {
            continue;
        }
        let Some(source_text) = normalized_sources.get(&fact.source) else {
            continue;
        };
        let quote = collapse_whitespace(fact.quote.trim());
        let quote_chars = quote.chars().count();
        if quote.is_empty() || quote_chars > FACT_QUOTE_MAX_CHARS || is_noise_line(&quote) {
            continue;
        }
        if !source_text.contains(quote.as_str()) {
            continue;
        }
        if draft_flat.contains(quote.to_lowercase().as_str()) {
            continue;
        }
        let salient = crate::ask_checklist::salient_tokens(&quote);
        if salient.is_empty() || !salient.iter().any(|token| !draft_tokens.contains(token)) {
            continue;
        }
        let key = quote.to_lowercase();
        if !seen.insert(key) {
            continue;
        }
        let bullet_len = quote.chars().count() + fact.source.to_string().len() + 5;
        let rendered_len = if out.is_empty() {
            header_chars + 1 + bullet_len
        } else {
            1 + bullet_len
        };
        if added_chars + rendered_len > FACT_QUOTES_MAX_ADDED_CHARS {
            break;
        }
        added_chars += rendered_len;
        out.push(FactQuote {
            quote,
            ..fact.clone()
        });
    }
    out
}

/// Render validated fact quotes as deterministic bullets with `[n]` citations under the shared
/// checklist header; empty when there is nothing to append.
pub fn render_fact_quotes(quotes: &[FactQuote]) -> String {
    if quotes.is_empty() {
        return String::new();
    }
    let lines: Vec<String> = quotes
        .iter()
        .map(|q| format!("- {} [{}]", q.quote, q.source))
        .collect();
    format!(
        "{}\n{}",
        crate::ask_checklist::CHECKLIST_HEADER,
        lines.join("\n")
    )
}

/// Pure merge step: parse, validate and append the fact-quote bullets to `draft_body`. Returns
/// `None` when the reply is malformed or nothing validates.
pub fn merge_fact_quotes(
    draft_body: &str,
    reply: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    n_subparts: usize,
) -> Option<String> {
    let parsed = parse_fact_quotes(reply)?;
    let validated = validate_fact_quotes(&parsed, draft_body, sources, n_subparts);
    if validated.is_empty() {
        return None;
    }
    let rendered = render_fact_quotes(&validated);
    Some(format!("{}\n\n{}", draft_body.trim_end(), rendered))
}

fn fact_quotes_user_message(
    question: &str,
    subparts: &[String],
    draft_body: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
) -> String {
    let mut out = format!("Question: {question}\n\nSubparts:\n");
    for (i, subpart) in subparts.iter().enumerate() {
        out.push_str(&format!("{}. {}\n", i + 1, subpart.trim()));
    }
    out.push_str(&format!("\nDraft answer:\n{draft_body}\n\nSources:\n"));
    for source in sources {
        out.push_str(&format!("[{}]", source.number));
        if let Some(title) = source
            .title
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
        {
            out.push(' ');
            out.push_str(title);
        }
        out.push('\n');
        out.push_str(source.text.trim());
        out.push_str("\n\n");
    }
    out
}

/// Fact-quote completeness pass (`STRATA_ASK_FACT_QUOTES`): one bounded chat call over the
/// question, its subparts, the draft body and the numbered sources; the reply is parsed,
/// validated and appended as deterministic `- <quote> [n]` bullets. Fail-soft: an error,
/// timeout, truncated reply (`finish_reason == "length"`), `NONE`, malformed JSON or reply where
/// nothing validates keeps `raw_answer` unchanged and returns `false`.
pub async fn refine_fact_quotes_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
) -> (String, bool) {
    refine_fact_quotes_answer_with_timeout(
        inf,
        question,
        raw_answer,
        sources,
        max_tokens,
        FACT_QUOTES_TIMEOUT,
    )
    .await
}

/// [`refine_fact_quotes_answer`] with an explicit wall-clock bound (tests use a short one).
pub(crate) async fn refine_fact_quotes_answer_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
    timeout: std::time::Duration,
) -> (String, bool) {
    let (body, span) = split_short_answer(raw_answer);
    if body.trim().is_empty() || sources.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let subparts = crate::ask_checklist::question_subparts(question);
    if subparts.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: FACT_QUOTES_PROMPT.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: fact_quotes_user_message(question, &subparts, &body, sources),
        },
    ];
    let reply = match tokio::time::timeout(timeout, inf.chat_outcome(&messages, max_tokens)).await {
        Ok(Ok(reply)) => {
            if reply.finish_reason.as_deref() == Some("length") {
                tracing::warn!(
                    "fact-quote reply was truncated (finish_reason=length); keeping the draft answer"
                );
                return (raw_answer.to_string(), false);
            }
            reply.text
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "fact-quote pass failed; keeping the draft answer");
            return (raw_answer.to_string(), false);
        }
        Err(_) => {
            tracing::warn!("fact-quote pass timed out; keeping the draft answer");
            return (raw_answer.to_string(), false);
        }
    };
    let Some(merged) = merge_fact_quotes(&body, &reply, sources, subparts.len()) else {
        return (raw_answer.to_string(), false);
    };
    let out = match span {
        Some(span) => format!("{merged}\nShort answer: {span}"),
        None => merged,
    };
    (out, true)
}

// --- Deterministic tally (`STRATA_ASK_TALLY`), numeric/identifier claim grounding
// (`STRATA_ASK_GROUNDING`) and false-abstention rescue (`STRATA_ASK_ABSTAIN_GUARD`) ---

/// The numbered `[n] title` + text block shared by the new answer-stage user messages.
fn numbered_sources_block(sources: &[crate::ask_checklist::ChecklistSource]) -> String {
    let mut out = String::new();
    for source in sources {
        out.push_str(&format!("[{}]", source.number));
        if let Some(title) = source
            .title
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
        {
            out.push(' ');
            out.push_str(title);
        }
        out.push('\n');
        out.push_str(source.text.trim());
        out.push_str("\n\n");
    }
    out
}

// --- 1. Tally (`STRATA_ASK_TALLY`, default false) ---

const TALLY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);
/// Most accepted tally items kept (after validation, near-miss filtering and dedupe).
const TALLY_MAX_ITEMS: usize = 40;
const TALLY_MAX_ITEM_CHARS: usize = 200;
const TALLY_MAX_QUOTE_CHARS: usize = 400;
/// Most verbatim quote bullets rendered under a winner verdict.
const TALLY_MAX_EVIDENCE_QUOTES: usize = 6;

/// Synthetic prompt (not mirrored by the Python eval prompts): strict JSON candidate items with
/// a verbatim quote and a `qualifies` flag; near-misses are labelled `qualifies: false`.
const TALLY_PROMPT: &str = "You are given a question and numbered sources. Find every candidate item in the sources that is relevant to the question, including near-misses. For each candidate, output its 1-based source number, a normalised item name, whether it qualifies, and one quote copied verbatim from that source. A candidate qualifies only when it satisfies the question's exact condition: mark near-misses such as out-of-period, planned-but-not-executed, excluded, incidental or unrelated items as qualifies false. Output strict JSON only, in exactly this form: {\"items\":[{\"source\":1,\"item\":\"Sample Item\",\"qualifies\":true,\"quote\":\"Sample Item appears in the final tally.\"}]} where source is the 1-based source number, item is the normalised entity or item name, qualifies is true or false, and quote is an exact sentence from that source. One entry per candidate item and source. Output at most 40 entries. If nothing is relevant, output {\"items\":[]}. Do not output any other text.";

/// What a tally question asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TallyKind {
    /// `how many` / `how much` / `count of` — count the qualifying items.
    Count,
    /// `which/who/what ... most/fewest/least/highest/lowest/largest/smallest` — pick the winner
    /// by item frequency.
    Winner,
    /// `list every/each/all ...` — enumerate the qualifying items (rendered like a count).
    List,
}

/// One candidate item from a [`TALLY_PROMPT`] reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TallyItem {
    pub source: usize,
    pub item: String,
    pub qualifies: bool,
    pub quote: String,
}

fn tally_words(question: &str) -> Vec<String> {
    question
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// True when the question uses info-not-found/abstention phrasing ("do not contain", "not
/// mentioned", "no information", ...): such a question is about missing information, not a tally.
/// Documented exclusion for [`tally_kind`].
fn question_has_not_found_phrasing(question: &str) -> bool {
    let lower = collapse_whitespace(question).to_lowercase();
    const PHRASES: &[&str] = &[
        "do not contain",
        "does not contain",
        "not mentioned",
        "not specified",
        "no information",
        "cannot find",
        "could not find",
        "unavailable in the provided",
        "no source",
    ];
    PHRASES.iter().any(|p| lower.contains(p))
}

/// Classify `question` as a tally question: counting (`how many` / `how much` / `count of`), a
/// superlative winner (`which` / `who` / `what` together with `most` / `fewest` / `least` /
/// `highest` / `lowest` / `largest` / `smallest`), or an enumeration (`list` / `name` /
/// `enumerate` with `every` / `each` / `all`). Bare `all`/`each`/`every`, generic `which <plural>`
/// and info-not-found phrasing are deliberately not cues. `None` for any other question.
pub fn tally_kind(question: &str) -> Option<TallyKind> {
    if question_has_not_found_phrasing(question) {
        return None;
    }
    let words = tally_words(question);
    let has_pair = |a: &str, b: &str| words.windows(2).any(|w| w[0] == a && w[1] == b);
    if has_pair("how", "many") || has_pair("how", "much") || has_pair("count", "of") {
        return Some(TallyKind::Count);
    }
    let has_interrogative = words
        .iter()
        .any(|w| matches!(w.as_str(), "which" | "who" | "what"));
    let has_superlative = words.iter().any(|w| {
        matches!(
            w.as_str(),
            "most" | "fewest" | "least" | "highest" | "lowest" | "largest" | "smallest"
        )
    });
    if has_interrogative && has_superlative {
        return Some(TallyKind::Winner);
    }
    if has_pair("list", "all")
        || has_pair("list", "every")
        || has_pair("list", "each")
        || has_pair("name", "all")
        || has_pair("name", "every")
        || has_pair("name", "each")
        || has_pair("enumerate", "all")
        || has_pair("enumerate", "every")
        || has_pair("enumerate", "each")
    {
        return Some(TallyKind::List);
    }
    None
}

/// True when `question` asks for a deterministic tally (`STRATA_ASK_TALLY`): counting,
/// superlative winner or enumeration (see [`tally_kind`]).
pub fn is_tally_question(question: &str) -> bool {
    tally_kind(question).is_some()
}

/// Parse a tally reply into candidate items. Accepts a JSON object `{"items":[...]}`
/// (optionally inside one markdown code fence) or a bare JSON array of item objects; `NONE` is
/// an empty list. Each object must carry integer `source`, string `item`, bool `qualifies` and
/// string `quote`; any malformed or truncated shape returns `None`.
pub fn parse_tally_items(reply: &str) -> Option<Vec<TallyItem>> {
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        return None;
    }
    if is_none_line(trimmed) {
        return Some(Vec::new());
    }
    let body = strip_json_fence(trimmed)?;
    let value: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    let list = match &value {
        serde_json::Value::Object(map) => map.get("items")?.as_array()?,
        serde_json::Value::Array(list) => list,
        _ => return None,
    };
    let mut out = Vec::new();
    for entry in list {
        let obj = entry.as_object()?;
        let source = json_number_to_index(obj.get("source")?)?;
        let item = obj.get("item")?.as_str()?.trim().to_string();
        let qualifies = obj.get("qualifies")?.as_bool()?;
        let quote = obj.get("quote")?.as_str()?.trim().to_string();
        out.push(TallyItem {
            source,
            item,
            qualifies,
            quote,
        });
    }
    Some(out)
}

/// Normalise an item name for dedupe: lowercase alphanumerics only, punctuation and whitespace
/// collapsed to single spaces.
fn normalize_tally_item_key(item: &str) -> String {
    let mut out = String::new();
    for ch in item.chars() {
        if ch.is_alphanumeric() {
            out.extend(ch.to_lowercase());
        } else if !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
    }
    out.trim().to_string()
}

/// Validate parsed tally items against the numbered sources: the source number must be in
/// range, the quote (whitespace-normalised) must be a verbatim substring of that source's
/// included text, and both item and quote must be non-empty, non-noise and bounded in length.
/// Near-misses (`qualifies == false`) and invalid items are dropped; the normalised item is
/// deduped per source (same item, same source appears once) and at most [`TALLY_MAX_ITEMS`]
/// qualifying items are kept.
pub fn validate_tally_items(
    parsed: &[TallyItem],
    sources: &[crate::ask_checklist::ChecklistSource],
) -> Vec<TallyItem> {
    let normalized_sources: HashMap<usize, String> = sources
        .iter()
        .map(|s| (s.number, collapse_whitespace(&s.text)))
        .collect();
    let mut out: Vec<TallyItem> = Vec::new();
    let mut seen: HashSet<(String, usize)> = HashSet::new();
    for entry in parsed {
        if out.len() >= TALLY_MAX_ITEMS {
            break;
        }
        let Some(source_text) = normalized_sources.get(&entry.source) else {
            continue;
        };
        let item = collapse_whitespace(entry.item.trim());
        if item.is_empty() || item.chars().count() > TALLY_MAX_ITEM_CHARS || is_noise_line(&item) {
            continue;
        }
        let key = normalize_tally_item_key(&item);
        if key.is_empty() {
            continue;
        }
        let quote = collapse_whitespace(entry.quote.trim());
        if quote.is_empty()
            || quote.chars().count() > TALLY_MAX_QUOTE_CHARS
            || is_noise_line(&quote)
        {
            continue;
        }
        if !source_text.contains(quote.as_str()) {
            continue;
        }
        if !entry.qualifies {
            continue;
        }
        if !seen.insert((key, entry.source)) {
            continue;
        }
        out.push(TallyItem {
            source: entry.source,
            item,
            qualifies: true,
            quote,
        });
    }
    out
}

fn format_tally_sources(sources: &[usize]) -> String {
    match sources {
        [] => String::new(),
        [one] => format!("[{one}]"),
        many => format!(
            "[{}]",
            many.iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Render the deterministic tally answer for `question` from the validated qualifying `items`:
/// - counting / listing: `"N items qualify:"` (or `1 item qualifies:`) followed by one
///   `- <item> [n, ...]` bullet per distinct normalised item (sources merged), at most
///   [`TALLY_MAX_ITEMS`] items;
/// - winner: `"<item> (appears N times) [n, ...]."` where `N` is the number of distinct sources
///   that produced the item, followed by up to [`TALLY_MAX_EVIDENCE_QUOTES`] verbatim quote
///   bullets. Ties are broken deterministically: the item whose first accepted entry appears
///   earliest in `items` wins (source/prompt order), so equal-frequency ties keep the earlier
///   item.
///
/// Returns `None` when `question` is not a tally question or `items` is empty.
pub fn render_tally_answer(question: &str, items: &[TallyItem]) -> Option<String> {
    let kind = tally_kind(question)?;
    if items.is_empty() {
        return None;
    }
    // Group by normalised item key, preserving first-appearance order.
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for item in items {
        let key = normalize_tally_item_key(&item.item);
        if key.is_empty() {
            continue;
        }
        if let Some((_, sources)) = groups.iter_mut().find(|(k, _)| *k == key) {
            if !sources.contains(&item.source) {
                sources.push(item.source);
            }
        } else {
            groups.push((key, vec![item.source]));
        }
    }
    if groups.is_empty() {
        return None;
    }
    let display_of = |key: &str| -> String {
        items
            .iter()
            .find(|i| normalize_tally_item_key(&i.item) == key)
            .map(|i| i.item.clone())
            .unwrap_or_else(|| key.to_string())
    };
    match kind {
        TallyKind::Count | TallyKind::List => {
            let n = groups.len();
            let noun = if n == 1 {
                "item qualifies"
            } else {
                "items qualify"
            };
            let mut out = format!("{n} {noun}:");
            for (key, mut sources) in groups {
                sources.sort_unstable();
                sources.dedup();
                out.push_str(&format!(
                    "\n- {} {}",
                    display_of(&key),
                    format_tally_sources(&sources)
                ));
            }
            Some(out)
        }
        TallyKind::Winner => {
            // Frequency = number of accepted entries (one per source) for the normalised item.
            // Strictly-greater replacement keeps the earliest first appearance on ties.
            let mut winner_key = String::new();
            let mut winner_count = 0usize;
            for (key, _) in &groups {
                let count = items
                    .iter()
                    .filter(|i| normalize_tally_item_key(&i.item) == *key)
                    .count();
                if count > winner_count {
                    winner_count = count;
                    winner_key = key.clone();
                }
            }
            let mut sources: Vec<usize> = items
                .iter()
                .filter(|i| normalize_tally_item_key(&i.item) == winner_key)
                .map(|i| i.source)
                .collect();
            sources.sort_unstable();
            sources.dedup();
            let display = display_of(&winner_key);
            let mut out = format!(
                "{display} (appears {winner_count} times) {}.",
                format_tally_sources(&sources)
            );
            for item in items
                .iter()
                .filter(|i| normalize_tally_item_key(&i.item) == winner_key)
                .take(TALLY_MAX_EVIDENCE_QUOTES)
            {
                out.push_str(&format!("\n- {} [{}]", item.quote, item.source));
            }
            Some(out)
        }
    }
}

/// Pure tally pipeline: parse, validate, drop near-misses, dedupe, filter `qualifies`, and
/// render the deterministic answer. `None` when the reply is malformed, nothing validates, or
/// the question is not a tally question.
pub fn merge_tally(
    reply: &str,
    question: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
) -> Option<String> {
    let parsed = parse_tally_items(reply)?;
    let accepted = validate_tally_items(&parsed, sources);
    if accepted.is_empty() {
        return None;
    }
    render_tally_answer(question, &accepted)
}

fn tally_user_message(question: &str, sources: &[crate::ask_checklist::ChecklistSource]) -> String {
    format!(
        "Question: {question}\n\nSources:\n{}",
        numbered_sources_block(sources)
    )
}

/// Tally pass (`STRATA_ASK_TALLY`): one bounded chat call over the question and numbered
/// sources when `question` is a tally question, returning `(answer, fired)`. The reply is parsed,
/// validated (verbatim quotes, in-range source), near-misses are dropped, items deduped and the
/// count/winner computed in code; the deterministic verdict **replaces** the draft (like the
/// `Aggregate:` correction protocol, so the draft's old count/winner is not kept beside the
/// corrected one and its `Short answer:` span stating the old figure is dropped) and the draft's
/// citations are re-attached with `preserve_draft_citations`. Fail-soft: a non-tally question,
/// error, timeout (180 s), truncated reply (`finish_reason == "length"`), `NONE`, malformed JSON,
/// invalid quotes or an empty tally keeps `raw_answer` unchanged and returns `false`.
pub async fn refine_tally_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
) -> (String, bool) {
    refine_tally_answer_with_timeout(
        inf,
        question,
        raw_answer,
        sources,
        max_tokens,
        TALLY_TIMEOUT,
    )
    .await
}

/// [`refine_tally_answer`] with an explicit wall-clock bound (tests use a short one).
pub(crate) async fn refine_tally_answer_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
    timeout: std::time::Duration,
) -> (String, bool) {
    if tally_kind(question).is_none() || sources.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let (body, _span) = split_short_answer(raw_answer);
    if body.trim().is_empty() {
        return (raw_answer.to_string(), false);
    }
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: TALLY_PROMPT.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: tally_user_message(question, sources),
        },
    ];
    let reply = match tokio::time::timeout(timeout, inf.chat_outcome(&messages, max_tokens)).await {
        Ok(Ok(reply)) => {
            if reply.finish_reason.as_deref() == Some("length") {
                tracing::warn!(
                    "tally reply was truncated (finish_reason=length); keeping the draft answer"
                );
                return (raw_answer.to_string(), false);
            }
            reply.text
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "tally pass failed; keeping the draft answer");
            return (raw_answer.to_string(), false);
        }
        Err(_) => {
            tracing::warn!("tally pass timed out; keeping the draft answer");
            return (raw_answer.to_string(), false);
        }
    };
    let Some(verdict) = merge_tally(&reply, question, sources) else {
        return (raw_answer.to_string(), false);
    };
    let out = preserve_draft_citations(&body, &verdict);
    tracing::debug!("tally pass replaced the draft answer");
    (out, true)
}

// --- 2. Claim grounding (`STRATA_ASK_GROUNDING`, default false) ---

const GROUNDING_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

/// Synthetic prompt (not mirrored by the Python eval prompts): rewrite or remove unsupported
/// numeric/identifier claims using only the numbered sources, keeping citations.
const GROUNDING_REPAIR_PROMPT: &str = "You are given a question, a draft answer and numbered sources. The draft answer states claims that are not supported by the cited sources: numeric values, units, dates, versions or identifiers listed as unsupported. Rewrite the answer so every unsupported claim is corrected to the value the cited sources state or removed, using only the cited sources, keeping the source citations in square brackets like [1], and still answering the question. Do not invent a replacement value that the sources do not state; for example, if a source states a sample limit of 50 units and the draft says 99 units, write 50 units with its citation instead of 99. Output only the corrected final answer and no commentary.";
const GROUNDING_TIMEOUT_LABEL: &str = "grounding repair";

/// True for a token that is a bare single-digit integer (`0`–`9`) with no unit, decimal,
/// percent, multiplier, underscore or hyphen. Documented noise rule for [`unsupported_claims`]:
/// such small bare integers are skipped because they are common in prose ("2 items", "1 of 3")
/// and would trigger repairs on harmless counts; any integer with a unit/percent/decimal/
/// multiplier or two or more digits is checked.
fn is_noise_claim(token: &str) -> bool {
    token.chars().count() == 1 && token.chars().all(|c| c.is_ascii_digit())
}

fn unify_dashes(text: &str) -> String {
    // En dash (8211), em dash (8212) and minus sign (8722) normalise to ASCII hyphen.
    text.chars()
        .map(|c| {
            if matches!(c as u32, 8211 | 8212 | 8722) {
                '-'
            } else {
                c
            }
        })
        .collect()
}

fn strip_digit_commas(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == ','
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit()
        {
            continue;
        }
        out.push(c);
    }
    out
}

fn normalize_claim_token(token: &str) -> String {
    let unified = unify_dashes(token).to_lowercase();
    let mut s: String = unified.trim_start_matches('$').to_string();
    if s.starts_with('v') && s.chars().nth(1).is_some_and(|c| c.is_ascii_digit()) {
        s = s.chars().skip(1).collect();
    }
    s
}

fn claim_raw_tokens(text: &str) -> Vec<String> {
    let stripped = strip_citation_markers_for_span(text);
    let chars: Vec<char> = stripped.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        let raw = cur.trim_matches(|c: char| matches!(c, '.' | '-' | '_' | '/'));
        if !raw.is_empty() {
            out.push(raw.to_string());
        }
        cur.clear();
    };
    for (i, &c) in chars.iter().enumerate() {
        if c == ','
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit()
        {
            continue;
        }
        if c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '$' | '%' | '/') {
            cur.push(c);
        } else if !cur.is_empty() {
            flush(&mut cur, &mut out);
        }
    }
    if !cur.is_empty() {
        flush(&mut cur, &mut out);
    }
    out
}

fn is_pure_number_token(tok: &str) -> bool {
    let t = tok.trim_start_matches('$');
    let t = t.strip_suffix('%').unwrap_or(t);
    let t = t.strip_suffix('x').unwrap_or(t);
    !t.is_empty()
        && t.chars().any(|c| c.is_ascii_digit())
        && t.chars().all(|c| c.is_ascii_digit() || c == '.')
        && t.matches('.').count() <= 1
}

/// True for word tokens that read as a unit/multiplier immediately after a number, so the
/// extractor keeps the numeric value together with its unit (`45 GiB`, `30 days`, `7 attempts`).
fn is_claim_unit(word: &str) -> bool {
    matches!(
        word,
        "ms" | "msec"
            | "msecs"
            | "millisecond"
            | "milliseconds"
            | "s"
            | "sec"
            | "secs"
            | "second"
            | "seconds"
            | "min"
            | "mins"
            | "minute"
            | "minutes"
            | "h"
            | "hr"
            | "hrs"
            | "hour"
            | "hours"
            | "d"
            | "day"
            | "days"
            | "wk"
            | "wks"
            | "week"
            | "weeks"
            | "mo"
            | "mos"
            | "month"
            | "months"
            | "yr"
            | "yrs"
            | "year"
            | "years"
            | "b"
            | "kb"
            | "mb"
            | "gb"
            | "tb"
            | "pb"
            | "kib"
            | "mib"
            | "gib"
            | "tib"
            | "pib"
            | "byte"
            | "bytes"
            | "bit"
            | "bits"
            | "rps"
            | "qps"
            | "tps"
            | "bps"
            | "req"
            | "reqs"
            | "requests"
            | "percent"
            | "pct"
            | "usd"
            | "eur"
            | "dollars"
            | "cents"
            | "million"
            | "billion"
            | "trillion"
            | "thousand"
            | "k"
            | "m"
            | "bn"
            | "x"
            | "times"
            | "items"
            | "users"
            | "tenants"
            | "calls"
            | "attempts"
            | "retries"
            | "nodes"
            | "pods"
            | "workers"
            | "shards"
            | "replicas"
            | "chunks"
    )
}

fn is_claim_like(tok: &str) -> bool {
    let has_digit = tok.chars().any(|c| c.is_ascii_digit());
    let has_alpha = tok.chars().any(|c| c.is_alphabetic());
    if has_digit {
        return true;
    }
    if has_alpha && tok.contains('_') {
        return true;
    }
    // Hyphenated identifiers without digits are kept only when they carry an uppercase letter
    // (for example `PROJ-ORION`); plain lowercase hyphenated compounds are left alone.
    has_alpha && tok.contains('-') && tok.chars().any(|c| c.is_ascii_uppercase())
}

/// Extract the numeric and identifier-like claim tokens from a draft answer, in first-appearance
/// order, deduped: numbers (a number may carry its immediate unit word, `%`, `x` multiplier or
/// date/version punctuation; thousands commas removed; leading `$` and a leading `v` before a
/// version digit normalised away), snake_case identifiers, hyphenated IDs with a digit or
/// uppercase letter, and versions/dates such as `2.3.1` or `2026-02-14`. Citation markers
/// (`[n]`, `[n, m]`, `[G1]`) are skipped. Bare single-digit integers are skipped as noise (see
/// [`is_noise_claim`]).
pub fn extract_claim_tokens(answer: &str) -> Vec<String> {
    let raw = claim_raw_tokens(answer);
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut i = 0usize;
    while i < raw.len() {
        let tok = &raw[i];
        let normalized = normalize_claim_token(tok);
        let suffix_special = tok.ends_with('%') || tok.ends_with('x');
        if is_pure_number_token(tok) && !suffix_special {
            if let Some(next) = raw.get(i + 1) {
                let next_norm = normalize_claim_token(next);
                if next.chars().all(|c| c.is_alphabetic())
                    && next_norm.chars().all(|c| c.is_alphabetic())
                    && is_claim_unit(&next_norm)
                {
                    let claim = format!("{normalized} {next_norm}");
                    if !is_noise_claim(&claim) && seen.insert(claim.clone()) {
                        out.push(claim);
                    }
                    i += 2;
                    continue;
                }
            }
            if !normalized.is_empty()
                && !is_noise_claim(&normalized)
                && seen.insert(normalized.clone())
            {
                out.push(normalized);
            }
            i += 1;
            continue;
        }
        if is_claim_like(tok)
            && !normalized.is_empty()
            && !is_noise_claim(&normalized)
            && seen.insert(normalized.clone())
        {
            out.push(normalized);
        }
        i += 1;
    }
    out
}

/// Normalise source text for claim matching: citation markers stripped, dashes unified,
/// thousands commas removed, lowercased and whitespace-collapsed.
fn normalize_source_match_text(text: &str) -> String {
    let stripped = strip_citation_markers_for_span(text);
    let unified = unify_dashes(&stripped).to_lowercase();
    collapse_whitespace(&strip_digit_commas(&unified))
}

/// Boundary-aware containment: the claim must not be glued to alphanumeric/`_`/`-` characters
/// and must not match the digits on either side of a decimal point (`45` does not match `45.5`
/// or `2.45`, and vice versa).
fn contains_claim_token(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let needle_digit_start = needle.chars().next().is_some_and(|c| c.is_ascii_digit());
    let mut from = 0usize;
    while let Some(pos) = haystack[from..].find(needle) {
        let start = from + pos;
        let end = start + needle.len();
        let prev = haystack[..start].chars().next_back();
        let next = haystack[end..].chars().next();
        let next2 = haystack[end..].chars().nth(1);
        let edge_ok =
            |c: Option<char>| !matches!(c, Some(c) if c.is_alphanumeric() || c == '_' || c == '-');
        let dot_next = next == Some('.') && next2.is_some_and(|c| c.is_ascii_digit());
        let dot_prev = prev == Some('.') && needle_digit_start;
        if edge_ok(prev) && edge_ok(next) && !dot_next && !dot_prev {
            return true;
        }
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        from = start + step;
    }
    false
}

/// Claims in `answer` whose normalised token (or numeric value with its immediate unit) does
/// not appear in `sources_text` (the cited sources' included text, whitespace-normalised,
/// case-insensitive). Matching is boundary-aware and also unions the normalised claim tokens
/// extracted from the sources, so `2.3.1` matches `v2.3.1` and `45 GiB` matches `45 GiB`.
/// Bare single-digit integers are skipped as noise ([`is_noise_claim`]).
pub fn unsupported_claims(answer: &str, sources_text: &str) -> Vec<String> {
    let source_norm = normalize_source_match_text(sources_text);
    let source_claims: HashSet<String> = extract_claim_tokens(sources_text).into_iter().collect();
    extract_claim_tokens(answer)
        .into_iter()
        .filter(|claim| {
            !source_claims.contains(claim) && !contains_claim_token(&source_norm, claim)
        })
        .collect()
}

/// The included text of the numbered sources the answer cites (`[n]` markers); when the answer
/// cites nothing (or cites no in-range source) every source's text is used so an uncited but
/// grounded draft is not flagged wholesale.
fn cited_sources_text(answer: &str, sources: &[crate::ask_checklist::ChecklistSource]) -> String {
    let cited = citation_numbers(answer);
    let selected: Vec<&crate::ask_checklist::ChecklistSource> = if cited.is_empty() {
        sources.iter().collect()
    } else {
        let hits: Vec<&crate::ask_checklist::ChecklistSource> = sources
            .iter()
            .filter(|s| cited.contains(&s.number))
            .collect();
        if hits.is_empty() {
            sources.iter().collect()
        } else {
            hits
        }
    };
    selected
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn grounding_repair_user_message(
    question: &str,
    body: &str,
    unsupported: &[String],
    sources: &[crate::ask_checklist::ChecklistSource],
) -> String {
    let mut out = format!("Question: {question}\n\nUnsupported claims in the draft answer:\n");
    for claim in unsupported {
        out.push_str(&format!("- {claim}\n"));
    }
    out.push_str(&format!("\nDraft answer:\n{body}\n\nSources:\n"));
    out.push_str(&numbered_sources_block(sources));
    out
}

/// Whether a grounding repair reply may replace the draft: non-empty, not `NONE`, not a refusal,
/// not an abstention when the draft was answering, with some prose, preserving the draft's
/// citations (if the draft cited a source the reply must cite at least one valid source number;
/// any reply citations must include an in-range source). Missing draft citations are later
/// re-attached by `preserve_draft_citations`.
fn grounding_reply_acceptable(draft_body: &str, reply: &str, n_sources: usize) -> bool {
    let text = reply.trim();
    if text.is_empty() || is_none_line(text) || is_refusal_like_reply(text) {
        return false;
    }
    if !text.chars().any(|c| c.is_alphanumeric()) {
        return false;
    }
    if !is_abstention_answer(draft_body) && is_abstention_answer(text) {
        return false;
    }
    let draft_cites = citation_numbers(draft_body);
    let reply_cites = citation_numbers(text);
    if !draft_cites.is_empty() && reply_cites.is_empty() {
        return false;
    }
    if !reply_cites.is_empty() && !reply_cites.iter().any(|n| *n >= 1 && *n <= n_sources) {
        return false;
    }
    true
}

/// Numeric/identifier claim grounding (`STRATA_ASK_GROUNDING`): extract the draft's claim
/// tokens, flag the ones absent from the cited sources' included text, and when any are found
/// make one bounded repair chat call (180 s, `max_tokens` from the caller, `finish_reason ==
/// "length"` rejected) listing the unsupported claims and the numbered sources. The repair is
/// accepted only when it is non-empty, non-truncated, non-refusal, keeps citations and still
/// answers; the draft's `Short answer:` span is kept only when it has no unsupported claim.
/// Fail-soft: any error, timeout, invalid reply or no unsupported claim keeps `raw_answer`
/// unchanged and returns `false`.
pub async fn refine_grounding_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
) -> (String, bool) {
    refine_grounding_answer_with_timeout(
        inf,
        question,
        raw_answer,
        sources,
        max_tokens,
        GROUNDING_TIMEOUT,
    )
    .await
}

/// [`refine_grounding_answer`] with an explicit wall-clock bound (tests use a short one).
pub(crate) async fn refine_grounding_answer_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
    timeout: std::time::Duration,
) -> (String, bool) {
    let (body, span) = split_short_answer(raw_answer);
    if body.trim().is_empty() || sources.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let cited_text = cited_sources_text(&body, sources);
    let unsupported = unsupported_claims(&body, &cited_text);
    if unsupported.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: GROUNDING_REPAIR_PROMPT.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: grounding_repair_user_message(question, &body, &unsupported, sources),
        },
    ];
    let reply = match tokio::time::timeout(timeout, inf.chat_outcome(&messages, max_tokens)).await {
        Ok(Ok(reply)) => {
            if reply.finish_reason.as_deref() == Some("length") {
                tracing::warn!(
                    "{GROUNDING_TIMEOUT_LABEL} reply was truncated (finish_reason=length); keeping the draft answer"
                );
                return (raw_answer.to_string(), false);
            }
            reply.text.trim().to_string()
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "{GROUNDING_TIMEOUT_LABEL} failed; keeping the draft answer");
            return (raw_answer.to_string(), false);
        }
        Err(_) => {
            tracing::warn!("{GROUNDING_TIMEOUT_LABEL} timed out; keeping the draft answer");
            return (raw_answer.to_string(), false);
        }
    };
    if !grounding_reply_acceptable(&body, &reply, sources.len()) {
        return (raw_answer.to_string(), false);
    }
    let text = preserve_draft_citations(&body, &reply);
    let keep_span = span
        .as_ref()
        .is_some_and(|s| unsupported_claims(s, &cited_text).is_empty());
    let out = match (keep_span, span) {
        (true, Some(span)) => format!("{text}\nShort answer: {span}"),
        _ => text,
    };
    tracing::debug!("grounding repair replaced the draft answer");
    (out, true)
}

// --- 3. False-abstention rescue (`STRATA_ASK_ABSTAIN_GUARD`, default false) ---

const ABSTAIN_RESCUE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);
/// Most matched evidence lines sent to the rescue call.
const ABSTAIN_RESCUE_MAX_LINES: usize = 8;
/// Longest fallback excerpt per source when sentence splitting yields no usable line.
const ABSTAIN_RESCUE_LINE_MAX_CHARS: usize = 400;

/// Synthetic prompt (not mirrored by the Python eval prompts): answer from matched evidence
/// lines when the draft abstained, keeping `[n]` citations.
const ABSTAIN_RESCUE_PROMPT: &str = "You are given a question, a draft answer that says the sources do not contain the answer, and matched evidence lines quoted from numbered sources. Answer the question using only the numbered evidence lines and sources. Cite every source you use with its number in square brackets, like [1]. Do not claim the sources lack the answer when the evidence lines contain it; answer directly from the evidence. If the evidence lines still do not answer the question, state that the sources do not contain the answer. Output only the final answer in complete sentences with its citations, and no commentary.";

/// True when `text` is an abstention answer: it says the answer is missing from the sources
/// ("do not contain", "does not contain", "no source(s)", "not specified", "cannot find",
/// "could not find", "no information", "not mentioned", "unavailable in the provided",
/// "not stated", "not provided", "not found in the", "no mention", "does not mention/state",
/// "cannot be determined", "not enough information", "cannot answer"/"unable to answer",
/// "do not know"). Case-insensitive, whitespace-normalised.
pub fn is_abstention_answer(text: &str) -> bool {
    let lower = collapse_whitespace(text).to_lowercase();
    if lower.is_empty() {
        return false;
    }
    const PHRASES: &[&str] = &[
        "do not contain",
        "does not contain",
        "don't contain",
        "doesn't contain",
        "no source",
        "no sources",
        "not specified",
        "not mentioned",
        "not stated",
        "not provided",
        "not available",
        "not found in the",
        "cannot find",
        "could not find",
        "can't find",
        "couldn't find",
        "no information",
        "no relevant information",
        "unavailable in the provided",
        "no mention",
        "do not mention",
        "does not mention",
        "do not state",
        "does not state",
        "cannot be determined",
        "not enough information",
        "insufficient information",
        "cannot answer",
        "unable to answer",
        "do not know",
        "don't know",
    ];
    PHRASES.iter().any(|p| lower.contains(p))
}

fn is_rescue_stopword(word: &str) -> bool {
    matches!(
        word,
        "a" | "about"
            | "above"
            | "according"
            | "after"
            | "again"
            | "against"
            | "all"
            | "also"
            | "am"
            | "an"
            | "and"
            | "answer"
            | "any"
            | "are"
            | "as"
            | "at"
            | "available"
            | "be"
            | "because"
            | "been"
            | "before"
            | "being"
            | "below"
            | "between"
            | "both"
            | "but"
            | "by"
            | "called"
            | "can"
            | "could"
            | "did"
            | "do"
            | "does"
            | "document"
            | "documents"
            | "doing"
            | "done"
            | "down"
            | "during"
            | "each"
            | "either"
            | "else"
            | "etc"
            | "even"
            | "ever"
            | "every"
            | "find"
            | "for"
            | "from"
            | "further"
            | "get"
            | "gets"
            | "give"
            | "got"
            | "had"
            | "has"
            | "have"
            | "having"
            | "he"
            | "her"
            | "here"
            | "hers"
            | "herself"
            | "him"
            | "himself"
            | "his"
            | "how"
            | "however"
            | "i"
            | "if"
            | "in"
            | "information"
            | "into"
            | "is"
            | "it"
            | "its"
            | "itself"
            | "just"
            | "list"
            | "many"
            | "me"
            | "mention"
            | "mentioned"
            | "more"
            | "most"
            | "much"
            | "my"
            | "myself"
            | "name"
            | "named"
            | "no"
            | "nor"
            | "not"
            | "now"
            | "of"
            | "off"
            | "on"
            | "once"
            | "only"
            | "or"
            | "other"
            | "our"
            | "ours"
            | "ourselves"
            | "out"
            | "over"
            | "own"
            | "per"
            | "provided"
            | "question"
            | "same"
            | "she"
            | "should"
            | "show"
            | "so"
            | "some"
            | "source"
            | "sources"
            | "such"
            | "tell"
            | "than"
            | "that"
            | "the"
            | "their"
            | "theirs"
            | "them"
            | "themselves"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "through"
            | "to"
            | "too"
            | "under"
            | "until"
            | "up"
            | "very"
            | "was"
            | "we"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "while"
            | "who"
            | "whom"
            | "why"
            | "will"
            | "with"
            | "would"
            | "you"
            | "your"
            | "yours"
            | "yourself"
            | "yourselves"
    )
}

/// Lowercased identifier/word tokens of `text`: runs of alphanumeric, `_` and `-` (dashes
/// unified), trimmed of edge separators.
fn identifier_tokens(text: &str) -> Vec<String> {
    fn flush(cur: &mut String, out: &mut Vec<String>) {
        let trimmed = cur.trim_matches(|c| c == '_' || c == '-').to_string();
        if !trimmed.is_empty() {
            out.push(trimmed);
        }
        cur.clear();
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || matches!(ch, '_' | '-') || matches!(ch as u32, 8211 | 8212) {
            if matches!(ch as u32, 8211 | 8212) {
                cur.push('-');
            } else {
                cur.push(ch.to_ascii_lowercase());
            }
        } else if !cur.is_empty() {
            flush(&mut cur, &mut out);
        }
    }
    if !cur.is_empty() {
        flush(&mut cur, &mut out);
    }
    out
}

fn split_identifier_components(value: &str) -> Vec<String> {
    value
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|p| !p.is_empty())
        .map(str::to_string)
        .collect()
}

/// Boundary-aware term containment: not glued to alphanumeric/`_`/`-`.
fn contains_bounded_term(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut from = 0usize;
    while let Some(pos) = haystack[from..].find(needle) {
        let start = from + pos;
        let end = start + needle.len();
        let prev = haystack[..start].chars().next_back();
        let next = haystack[end..].chars().next();
        let edge_ok =
            |c: Option<char>| !matches!(c, Some(c) if c.is_alphanumeric() || c == '_' || c == '-');
        if edge_ok(prev) && edge_ok(next) {
            return true;
        }
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        from = start + step;
    }
    false
}

fn term_variants(term: &str) -> Vec<String> {
    let lower = term.to_lowercase();
    let mut out = vec![lower.clone()];
    let underscore = lower.replace('-', "_");
    if !out.contains(&underscore) {
        out.push(underscore);
    }
    let hyphen = lower.replace('_', "-");
    if !out.contains(&hyphen) {
        out.push(hyphen);
    }
    out
}

/// True when `term` occurs in a source: directly as a bounded token (or its `_`/`-` variant), or
/// as a contiguous component sequence of a source identifier (`emit_latency_ms` matches
/// `token_emit_latency_ms`; `renamed` matches `renamed_endpoint`; `emit-latency-ms` matches
/// `token_emit_latency_ms`).
fn rescue_term_in_source(term: &str, source_lower: &str, source_ids: &[String]) -> bool {
    if term.is_empty() {
        return false;
    }
    for variant in term_variants(term) {
        if contains_bounded_term(source_lower, &variant) {
            return true;
        }
    }
    let comps = split_identifier_components(term);
    if comps.is_empty() {
        return false;
    }
    for id in source_ids {
        let id_comps = split_identifier_components(id);
        if id_comps.len() >= comps.len()
            && id_comps.windows(comps.len()).any(|w| w == comps.as_slice())
        {
            return true;
        }
    }
    false
}

/// Question rescue terms: the question's rare/salient tokens (identifiers, numbers, quoted
/// values, proper nouns) plus remaining content words of length >= 3 that are not stopwords.
fn question_rescue_terms(question: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for tok in crate::ask_checklist::salient_tokens(question) {
        if tok.chars().count() >= 2 && seen.insert(tok.clone()) {
            out.push(tok);
        }
    }
    for tok in crate::ask_checklist::canonical_tokens(question) {
        if tok.chars().count() < 3 || is_rescue_stopword(&tok) {
            continue;
        }
        if tok.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if seen.insert(tok.clone()) {
            out.push(tok);
        }
    }
    out
}

/// The question rare terms / identifier tokens found in `sources`, as `(source_number,
/// matched_question_term)` in first-appearance order (deduped per source and term). Underscore
/// and hyphen variants are matched, and a question token matches as a suffix, prefix or
/// component of a source identifier (`emit_latency_ms` matches `token_emit_latency_ms`).
pub fn abstention_rescue_terms(
    question: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
) -> Vec<(usize, String)> {
    let terms = question_rescue_terms(question);
    let mut out: Vec<(usize, String)> = Vec::new();
    for source in sources {
        let lower = collapse_whitespace(&source.text).to_lowercase();
        let ids = identifier_tokens(&source.text);
        for term in &terms {
            if out.iter().any(|(n, t)| *n == source.number && t == term) {
                continue;
            }
            if rescue_term_in_source(term, &lower, &ids) {
                out.push((source.number, term.clone()));
            }
        }
    }
    out
}

/// Matched evidence lines for the rescue prompt: the source sentences (via
/// `ask_checklist::split_sentences`) that contain a rescue term, falling back to a bounded
/// excerpt of the source text when sentence splitting yields no hit.
fn rescue_evidence_lines(
    question: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
) -> Vec<(usize, String)> {
    let terms = question_rescue_terms(question);
    let mut out: Vec<(usize, String)> = Vec::new();
    let mut seen: HashSet<(usize, String)> = HashSet::new();
    for source in sources {
        let lower = collapse_whitespace(&source.text).to_lowercase();
        let ids = identifier_tokens(&source.text);
        let matched: Vec<&String> = terms
            .iter()
            .filter(|t| rescue_term_in_source(t.as_str(), &lower, &ids))
            .collect();
        if matched.is_empty() {
            continue;
        }
        let mut added_any = false;
        for sentence in crate::ask_checklist::split_sentences(&source.text) {
            let line = sentence.trim();
            if line.is_empty() {
                continue;
            }
            let line_lower = collapse_whitespace(line).to_lowercase();
            let line_ids = identifier_tokens(line);
            if matched
                .iter()
                .any(|t| rescue_term_in_source(t.as_str(), &line_lower, &line_ids))
                && seen.insert((source.number, line.to_string()))
            {
                out.push((source.number, line.to_string()));
                added_any = true;
                if out.len() >= ABSTAIN_RESCUE_MAX_LINES {
                    return out;
                }
            }
        }
        if !added_any {
            let excerpt: String = source
                .text
                .trim()
                .chars()
                .take(ABSTAIN_RESCUE_LINE_MAX_CHARS)
                .collect();
            if !excerpt.is_empty() && seen.insert((source.number, excerpt.clone())) {
                out.push((source.number, excerpt));
                if out.len() >= ABSTAIN_RESCUE_MAX_LINES {
                    return out;
                }
            }
        }
    }
    out
}

fn abstain_rescue_user_message(question: &str, body: &str, lines: &[(usize, String)]) -> String {
    let mut out =
        format!("Question: {question}\n\nDraft answer:\n{body}\n\nMatched evidence lines:\n");
    for (number, line) in lines {
        out.push_str(&format!("[{number}] {line}\n"));
    }
    out
}

/// Whether a rescue reply may replace the abstention: non-empty, not `NONE`, not a refusal, not
/// itself an abstention, with prose, and citing at least one in-range source (`[n]`).
fn abstain_reply_acceptable(reply: &str, n_sources: usize) -> bool {
    let text = reply.trim();
    if text.is_empty() || is_none_line(text) || is_refusal_like_reply(text) {
        return false;
    }
    if is_abstention_answer(text) || !text.chars().any(|c| c.is_alphanumeric()) {
        return false;
    }
    let cites = citation_numbers(text);
    cites.iter().any(|n| *n >= 1 && *n <= n_sources)
}

/// False-abstention rescue (`STRATA_ASK_ABSTAIN_GUARD`): when `raw_answer` abstains
/// ([`is_abstention_answer`]) and question rare terms / identifier variants match the cited
/// sources ([`abstention_rescue_terms`]), make one bounded chat call (180 s) with the matched
/// evidence lines and accept its answer only when non-empty, non-truncated (`finish_reason !=
/// "length"`), non-refusal, non-abstention, answering and citing an in-range source; otherwise
/// keep the original abstention. Returns `(answer, fired)`; a non-abstention draft, no rescue
/// evidence, error, timeout or invalid reply makes no replacement and returns `false`.
pub async fn refine_abstain_answer(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
) -> (String, bool) {
    refine_abstain_answer_with_timeout(
        inf,
        question,
        raw_answer,
        sources,
        max_tokens,
        ABSTAIN_RESCUE_TIMEOUT,
    )
    .await
}

/// [`refine_abstain_answer`] with an explicit wall-clock bound (tests use a short one).
pub(crate) async fn refine_abstain_answer_with_timeout(
    inf: &InferenceHandle,
    question: &str,
    raw_answer: &str,
    sources: &[crate::ask_checklist::ChecklistSource],
    max_tokens: u32,
    timeout: std::time::Duration,
) -> (String, bool) {
    let (body, _span) = split_short_answer(raw_answer);
    let check_text = if body.trim().is_empty() {
        raw_answer.trim()
    } else {
        body.trim()
    };
    if !is_abstention_answer(check_text) || sources.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let cited = if citation_numbers(&body).is_empty() {
        citation_numbers(raw_answer)
    } else {
        citation_numbers(&body)
    };
    let scope: Vec<crate::ask_checklist::ChecklistSource> = if cited.is_empty() {
        sources.to_vec()
    } else {
        let selected: Vec<crate::ask_checklist::ChecklistSource> = sources
            .iter()
            .filter(|s| cited.contains(&s.number))
            .cloned()
            .collect();
        if selected.is_empty() {
            sources.to_vec()
        } else {
            selected
        }
    };
    let terms = abstention_rescue_terms(question, &scope);
    if terms.is_empty() {
        return (raw_answer.to_string(), false);
    }
    let mut lines = rescue_evidence_lines(question, &scope);
    if lines.is_empty() {
        lines = terms.iter().map(|(n, t)| (*n, t.clone())).collect();
    }
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: ABSTAIN_RESCUE_PROMPT.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: abstain_rescue_user_message(question, check_text, &lines),
        },
    ];
    let reply = match tokio::time::timeout(timeout, inf.chat_outcome(&messages, max_tokens)).await {
        Ok(Ok(reply)) => {
            if reply.finish_reason.as_deref() == Some("length") {
                tracing::warn!(
                    "abstention rescue reply was truncated (finish_reason=length); keeping the abstention"
                );
                return (raw_answer.to_string(), false);
            }
            reply.text.trim().to_string()
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "abstention rescue failed; keeping the abstention");
            return (raw_answer.to_string(), false);
        }
        Err(_) => {
            tracing::warn!("abstention rescue timed out; keeping the abstention");
            return (raw_answer.to_string(), false);
        }
    };
    if !abstain_reply_acceptable(&reply, sources.len()) {
        return (raw_answer.to_string(), false);
    }
    let out = preserve_draft_citations(&body, &reply);
    tracing::debug!("abstention rescue replaced the abstaining draft");
    (out, true)
}

/// `[n]` / `[n, m]` markers → the chunk ids of the `n`th document, 1-based, out-of-range ignored,
/// deduped, first-mention order.
pub fn extract_citations(answer: &str, documents: &[AskDocument]) -> Vec<Uuid> {
    let mut out: Vec<Uuid> = Vec::new();
    let mut rest = answer;
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        let Some(close) = after.find(']') else { break };
        let inner = &after[..close];
        let numbers: Option<Vec<usize>> = inner
            .split(',')
            .map(|s| s.trim().parse::<usize>().ok())
            .collect();
        let Some(numbers) = numbers else {
            rest = after; // not a citation (e.g. "[[2]]" or "[abc]"): resume just past this '['
            continue;
        };
        for n in numbers {
            if let Some(doc) = n.checked_sub(1).and_then(|i| documents.get(i)) {
                for id in &doc.chunk_ids {
                    if !out.contains(id) {
                        out.push(*id);
                    }
                }
            }
        }
        rest = &after[close + 1..];
    }
    out
}

/// A document's citation URL: its `source` when that is an absolute http(s) URL. strata_ingest
/// sends a URL job's final page URL as the document's `source`, so a page ingested from the web
/// carries one; an upload's filename and a caller-supplied label do not.
fn document_url(d: &AskDocument) -> Option<&str> {
    let s = d.source.trim();
    (s.starts_with("http://") || s.starts_with("https://")).then_some(s)
}

/// The answer with every resolvable citation marker replaced by the cited documents' URLs.
///
/// `[1]` / `[1, 2]` are prompt numbers, not something a reader can open. A marker that names a
/// document with an http(s) `source` becomes ` (https://…)` for every such document — bare URLs,
/// because the website widget writes server text with `textContent` and linkifies bare URLs only,
/// never Markdown. A marker that names several documents links the ones it can and drops a
/// document without a URL, rather than losing the whole citation. A document is shown once: a
/// later marker for an already-shown document is removed with its preceding space. A marker none
/// of whose documents has a URL, and every bracket that is not a citation (`[2026]`, `[x]`, `[5]`
/// over four documents), is left exactly as it was, so a client that renders markers itself still
/// can. The URL always comes from `documents`, never from the model's prose.
pub fn with_source_urls(answer: &str, documents: &[AskDocument]) -> String {
    let mut out = String::with_capacity(answer.len());
    let mut shown: Vec<usize> = Vec::new();
    let mut rest = answer;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find(']') else {
            out.push('[');
            out.push_str(after);
            return out;
        };
        let inner = &after[..close];
        // A citation only when every comma-part is an integer naming a document (the same parse
        // as `extract_citations`, plus the range check the marker's meaning needs).
        let numbers: Option<Vec<usize>> = inner
            .split(',')
            .map(|p| {
                p.trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=documents.len()).contains(n))
            })
            .collect();
        let Some(numbers) = numbers else {
            // Not a citation: leave the bracket for the client.
            out.push('[');
            rest = after;
            continue;
        };
        // Resolve each part on its own: one unlinkable document (say a PDF beside an article) must
        // not sink the URLs the rest of the marker can provide.
        let linked: Vec<(usize, &str)> = numbers
            .iter()
            .filter_map(|&n| document_url(&documents[n - 1]).map(|u| (n, u)))
            .collect();
        if linked.is_empty() {
            // No document this marker names can be linked: leave the bracket for the client.
            out.push('[');
            rest = after;
            continue;
        }
        let mut fresh: Vec<(usize, &str)> = Vec::new();
        for (n, url) in linked {
            if !shown.contains(&n) && !fresh.iter().any(|&(seen, _)| seen == n) {
                fresh.push((n, url));
            }
        }
        if out.ends_with(' ') {
            out.pop();
        }
        if !fresh.is_empty() {
            if !out.is_empty() {
                out.push(' ');
            }
            let urls: Vec<&str> = fresh.iter().map(|&(_, url)| url).collect();
            out.push('(');
            out.push_str(&urls.join(" "));
            out.push(')');
            shown.extend(fresh.into_iter().map(|(n, _)| n));
        }
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

/// [`with_source_urls`] for a streamed generation: each content delta is given the rewritten text
/// that is final at that point, so a consumer that renders deltas as they arrive never shows a
/// marker — and the concatenation of everything pushed plus [`Self::finish`] is exactly
/// `with_source_urls` of the whole answer, which `done` carries.
///
/// Two boundaries make this more than a per-delta call: a marker can be split across deltas
/// (`"[1"`, `"]"`), and the rewrite of the space before a marker depends on the character next to
/// it. The rewriter therefore holds back everything from the last unclosed `[` and any trailing
/// spaces, rewrites that stable prefix, and hands out only what it has not handed out yet. The
/// rewrite of a stable prefix never changes when more text arrives, so holding the tail is the
/// only state needed. Cost is quadratic in the answer's length and the answer is bounded by
/// `max_tokens`.
pub struct StreamedAnswer<'a> {
    documents: &'a [AskDocument],
    /// Every character received so far, raw.
    seen: String,
    /// Bytes of `with_source_urls(stable prefix)` already handed out.
    emitted: usize,
}

impl<'a> StreamedAnswer<'a> {
    pub fn new(documents: &'a [AskDocument]) -> Self {
        Self {
            documents,
            seen: String::new(),
            emitted: 0,
        }
    }

    /// The final rewritten text this delta completes; empty when the delta ended inside a marker
    /// or its preceding spaces.
    pub fn push(&mut self, delta: &str) -> String {
        self.seen.push_str(delta);
        let stable = stable_prefix_len(&self.seen);
        self.take(stable)
    }

    /// Whatever is still held when the answer ends — the tail of the last delta.
    pub fn finish(&mut self) -> String {
        let len = self.seen.len();
        self.take(len)
    }

    fn take(&mut self, upto: usize) -> String {
        let rewritten = with_source_urls(&self.seen[..upto], self.documents);
        debug_assert!(
            rewritten.len() >= self.emitted,
            "a stable prefix's rewrite can only grow"
        );
        let out = rewritten[self.emitted..].to_string();
        self.emitted = rewritten.len();
        out
    }
}

/// The byte length of the prefix of `text` whose rewrite cannot change when more text arrives:
/// up to the last `[` no `]` follows, and back over any trailing spaces (a marker's rewrite takes
/// the space before it with it). Always a character boundary: it is either a `[`, the end, or one
/// past a space.
fn stable_prefix_len(text: &str) -> usize {
    let mut cut = match (text.rfind('['), text.rfind(']')) {
        (Some(open), Some(close)) if open > close => open,
        (Some(open), None) => open,
        _ => text.len(),
    };
    while cut > 0 && text.as_bytes()[cut - 1] == b' ' {
        cut -= 1;
    }
    cut
}

/// The result of document-evidence expansion: the expanded results plus, per document, the total
/// number of chunks the document has in the store (for the fair-mode partial marker).
struct ExpandedEvidence {
    results: Vec<QueryResult>,
    chunk_totals: HashMap<Uuid, usize>,
}

/// Minimum per-document character share of the fair-share expansion (`STRATA_ASK_EXPANSION_FAIR`):
/// a document's fair share is `max(remaining / n_docs, EXPANSION_FAIR_MIN_CHARS)` added
/// characters, where `remaining` is the budget left after the ranked chunks (roughly one short
/// chunk). When the equal share is at least this floor, the pass-1 shares fit the remaining
/// budget, so every document gets its share before any document takes the surplus. When
/// `remaining < n_docs * EXPANSION_FAIR_MIN_CHARS` the floor is dropped and the share is the
/// equal share `remaining / n_docs`, so an early document cannot spend a later document's share.
const EXPANSION_FAIR_MIN_CHARS: usize = 1_000;

/// Choose the extra (unranked) chunks to add for `document_ids` (rank order), within `cap` total
/// prompt-source characters (`ranked_chars` already counts the ranked chunks). Returns the chunks
/// to add and every document's total chunk count in the store.
///
/// With `fair` off this is the historical rank-ordered pass: each document's unranked chunks are
/// taken in `ord` order while the running total fits `cap`; the first chunk that does not fit
/// ends that document's expansion.
///
/// With `fair` on, two passes: (1) every document in `document_ids` may add chunks up to its
/// share — `max(remaining / n_docs, EXPANSION_FAIR_MIN_CHARS)` characters, or just the equal
/// share `remaining / n_docs` when `remaining < n_docs * EXPANSION_FAIR_MIN_CHARS` so the floor
/// cannot exceed the budget (`remaining` is the budget left after the ranked chunks) — documents
/// in rank order, chunks in `ord` order, stopping that document at the first chunk that does not
/// fit its share; (2) the remaining global budget is distributed over the documents in rank
/// order for their remaining chunks. The global `cap` is never exceeded.
fn allocate_extra_chunks(
    document_ids: &[Uuid],
    ranked_chars: usize,
    ranked: &HashSet<(Uuid, i32)>,
    fetched: Vec<crate::db::search::ChunkText>,
    cap: usize,
    fair: bool,
) -> (Vec<crate::db::search::ChunkText>, HashMap<Uuid, usize>) {
    // fetch_document_chunks orders by document_id, ord; group and sort by (ord, chunk_id), count
    // each document's total chunks, and keep the unranked candidates (contiguous by ord, skipping
    // ords the ranked rows already carry) in `ord` order.
    let mut by_document: HashMap<Uuid, Vec<crate::db::search::ChunkText>> = HashMap::new();
    for c in fetched {
        by_document.entry(c.document_id).or_default().push(c);
    }
    let mut totals: HashMap<Uuid, usize> = HashMap::new();
    let mut candidates: HashMap<Uuid, Vec<crate::db::search::ChunkText>> = HashMap::new();
    for (doc, mut chunks) in by_document {
        chunks.sort_by_key(|c| (c.ord, c.chunk_id));
        totals.insert(doc, chunks.len());
        let mut seen_ord: HashSet<i32> = HashSet::new();
        for &(ranked_doc, ord) in ranked.iter() {
            if ranked_doc == doc {
                seen_ord.insert(ord);
            }
        }
        let list: Vec<_> = chunks
            .into_iter()
            .filter(|c| seen_ord.insert(c.ord))
            .collect();
        candidates.insert(doc, list);
    }
    let mut chars = ranked_chars;
    let mut added: Vec<crate::db::search::ChunkText> = Vec::new();
    let mut cursors: HashMap<Uuid, usize> = HashMap::new();
    if !fair {
        for doc in document_ids {
            let mut idx = 0usize;
            if let Some(list) = candidates.get(doc) {
                while idx < list.len() {
                    let len = list[idx].text.chars().count();
                    if chars.saturating_add(len) > cap {
                        break;
                    }
                    chars = chars.saturating_add(len);
                    added.push(list[idx].clone());
                    idx += 1;
                }
            }
            cursors.insert(*doc, idx);
        }
        return (added, totals);
    }
    // Pass 1: fair share per document, in rank order. The share is an equal slice of the budget
    // left after the ranked chunks (`cap - ranked_chars`), so the shares fit the remaining budget
    // and cannot starve the late-ranked documents.
    let n_docs = document_ids.len().max(1);
    let remaining = cap.saturating_sub(ranked_chars);
    let equal_share = remaining / n_docs;
    // Below `n_docs * floor` the floor would hand an early document more than the equal share
    // and starve the later ones; use the equal share there.
    let share = if remaining < n_docs.saturating_mul(EXPANSION_FAIR_MIN_CHARS) {
        equal_share
    } else {
        equal_share.max(EXPANSION_FAIR_MIN_CHARS)
    };
    for doc in document_ids {
        let mut idx = 0usize;
        if let Some(list) = candidates.get(doc) {
            let mut spent = 0usize;
            while idx < list.len() {
                let len = list[idx].text.chars().count();
                if spent.saturating_add(len) > share {
                    break;
                }
                if chars.saturating_add(len) > cap {
                    break;
                }
                spent = spent.saturating_add(len);
                chars = chars.saturating_add(len);
                added.push(list[idx].clone());
                idx += 1;
            }
        }
        cursors.insert(*doc, idx);
    }
    // Pass 2: the remaining global budget, in rank order, for each document's remaining chunks.
    for doc in document_ids {
        let start = cursors.get(doc).copied().unwrap_or(0);
        if let Some(list) = candidates.get(doc) {
            let mut idx = start;
            while idx < list.len() {
                let len = list[idx].text.chars().count();
                if chars.saturating_add(len) > cap {
                    break;
                }
                chars = chars.saturating_add(len);
                added.push(list[idx].clone());
                idx += 1;
            }
        }
    }
    (added, totals)
}

/// Generate the answer reply, returning its `finish_reason` too. When `continue_truncated` is
/// set, the synthesis reply ended with `finish_reason: "length"` and the request's budget was
/// below [`MAX_ANSWER_TOKENS`], retry once at [`MAX_ANSWER_TOKENS`] and keep the reply that did
/// not hit `length` (or the longer text when both did). Fail-soft: a failed retry keeps the first
/// reply.
async fn generate_answer(
    inf: &InferenceHandle,
    messages: &[ChatMessage],
    max_tokens: u32,
    continue_truncated: bool,
) -> Result<crate::clients::chat::ChatReply> {
    let first = inf.chat_outcome(messages, max_tokens).await?;
    if continue_truncated
        && first.finish_reason.as_deref() == Some("length")
        && max_tokens < MAX_ANSWER_TOKENS
    {
        match inf.chat_outcome(messages, MAX_ANSWER_TOKENS).await {
            Ok(retry) => {
                let retry_truncated = retry.finish_reason.as_deref() == Some("length");
                if !retry_truncated || retry.text.chars().count() > first.text.chars().count() {
                    return Ok(retry);
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "truncated-answer continuation failed; keeping the first reply"
                );
            }
        }
    }
    Ok(first)
}

impl Engine {
    /// Adds every not-yet-included chunk of each document present in `results` (owner-scoped,
    /// bounded by `ask_document_context_max_chars`), copying the document's store path, layer,
    /// source labels and metadata from its ranked chunk. Existing ranked rows stay first and
    /// unchanged; added rows carry empty scores. Documents with no ranked chunk are not added.
    ///
    /// With `STRATA_ASK_EXPANSION_FAIR` on, [`allocate_extra_chunks`] gives every document a fair
    /// share of the budget before any document takes the surplus; off keeps the historical
    /// rank-ordered allocation. The per-document total chunk count is returned for the partial
    /// label in the prompt.
    async fn expand_document_evidence(
        &self,
        tenant: Tenant,
        results: &[QueryResult],
    ) -> Result<ExpandedEvidence> {
        let mut templates: HashMap<Uuid, QueryResult> = HashMap::new();
        let mut document_ids: Vec<Uuid> = Vec::new();
        let mut seen_documents: HashSet<Uuid> = HashSet::new();
        let mut have: HashSet<(Uuid, i32)> = HashSet::new();
        let mut chars: usize = 0;
        for r in results {
            chars = chars.saturating_add(r.text.chars().count());
            have.insert((r.document_id, r.ord));
            if seen_documents.insert(r.document_id) {
                document_ids.push(r.document_id);
                templates.insert(r.document_id, r.clone());
            }
        }
        let owners = crate::db::search::Owners {
            caller: tenant,
            platform: self.cfg.platform_owner,
        };
        let fetched =
            crate::db::search::fetch_document_chunks(&self.pool, owners, &document_ids).await?;
        let (added, chunk_totals) = allocate_extra_chunks(
            &document_ids,
            chars,
            &have,
            fetched,
            self.cfg.ask_document_context_max_chars,
            self.cfg.ask_expansion_fair,
        );
        let mut results = results.to_vec();
        for c in added {
            let Some(t) = templates.get(&c.document_id) else {
                continue;
            };
            results.push(QueryResult {
                chunk_id: c.chunk_id,
                document_id: c.document_id,
                store_path: t.store_path.clone(),
                layer: t.layer,
                pack: t.pack.clone(),
                ord: c.ord,
                text: c.text,
                page_start: c.page_start,
                page_end: c.page_end,
                source: c.source,
                title: c.title,
                scores: Scores {
                    dense: None,
                    lexical: None,
                    rerank: None,
                },
                source_id: c.source_id,
                source_run: c.source_run,
                metadata: c.metadata,
            });
        }
        Ok(ExpandedEvidence {
            results,
            chunk_totals,
        })
    }

    /// [`Self::expand_document_evidence`] fail-soft (F9): a transient expansion error logs a
    /// warning and keeps the ranked sources unchanged, instead of failing the whole ask. Returns
    /// the results to use and the per-document chunk totals (empty when expansion failed).
    async fn expand_documents_or_keep(
        &self,
        tenant: Tenant,
        results: &[QueryResult],
    ) -> (Vec<QueryResult>, HashMap<Uuid, usize>) {
        match self.expand_document_evidence(tenant, results).await {
            Ok(expanded) => (expanded.results, expanded.chunk_totals),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "document evidence expansion failed; keeping the ranked sources"
                );
                (results.to_vec(), HashMap::new())
            }
        }
    }

    /// Validation and retrieval for one ask, before generation: the split `/api/ask/stream`
    /// needs (its first frame is the retrieval, and it goes out before the first token). Every
    /// failure that can be a real HTTP status happens here, not mid-stream.
    pub async fn prepare_ask(&self, tenant: Tenant, req: &AskRequest) -> Result<PreparedAsk> {
        // the start store's chat provider (its nearest store binding, else the tenant's, D92); no
        // usable one: 409 provider_not_configured (or the registration's own error) before any
        // retrieval work. An ambiguous, unknown or forbidden target fails here too, as the query would.
        let start = self.query_start(tenant, &req.query).await?;
        // One budget for every rerank stage this ask runs on its own handle (aggregation and
        // multi-hop merge reranks); the base and focused step queries are searches of their own.
        let inf = self.inference_for(tenant, start).await?.for_one_search();
        inf.require_chat()?;
        if !(1..=MAX_ANSWER_TOKENS).contains(&req.max_tokens) {
            return Err(StrataError::InvalidInput(format!(
                "max_tokens must be between 1 and {MAX_ANSWER_TOKENS}, got {}",
                req.max_tokens
            )));
        }
        if let Some(i) = &req.instructions
            && i.len() > MAX_INSTRUCTIONS_BYTES
        {
            return Err(StrataError::InvalidInput(format!(
                "instructions must be at most {MAX_INSTRUCTIONS_BYTES} bytes, got {}",
                i.len()
            )));
        }
        let strategy = match req.strategy.as_deref() {
            Some(raw) => scaffold::Strategy::parse(Some(raw))?,
            None => self.cfg.ask_strategy,
        };
        let answer_mode = AnswerMode::parse(req.answer_mode.as_deref())?;
        if self.cfg.funnel {
            return self
                .prepare_funnel_ask(tenant, req, inf, strategy, answer_mode)
                .await;
        }
        let mut resp = self.query(tenant, &req.query).await?;
        let mut chunk_totals: HashMap<Uuid, usize> = HashMap::new();
        if self.cfg.ask_expand_documents && !resp.results.is_empty() {
            // Fail-soft (F9): a transient expansion error keeps the ranked sources rather than
            // failing the whole ask (mirrors the multi-hop degradation in `plan_ask`).
            let (results, totals) = self.expand_documents_or_keep(tenant, &resp.results).await;
            resp.results = results;
            chunk_totals = totals;
        }
        let question = req.query.query.trim().to_string();
        // Aggregation-coverage retrieval (`STRATA_ASK_AGG_RETRIEVAL=topics`): on an aggregation
        // question with a base retrieval, issue up to `AGG_MAX_SUBQUERIES` focused sub-query
        // steps (mirroring the multi-hop step request), merge their documents into the sources
        // and select by score coverage. Fail-soft per sub-query; runs before source-match and
        // before documents/messages are built, so prompt, documents and citations agree. Also
        // reaches the streaming path, since `POST /api/ask/stream` calls `prepare_ask`.
        let mut agg_retrieval: Option<AggRetrievalInfo> = None;
        if self.cfg.ask_agg_retrieval != AskAggRetrieval::Off && !resp.results.is_empty() {
            let step_subqueries =
                aggregation_step_subqueries(&question, self.cfg.ask_agg_retrieval);
            if !step_subqueries.is_empty() {
                let query_base = req.query.clone();
                let step_top_k = self.cfg.ask_agg_step_top_k;
                let base_results = resp.results.clone();
                let opts = AggRetrievalOpts {
                    max_documents: self.cfg.ask_agg_max_documents,
                    score_delta: self.cfg.ask_agg_score_delta,
                    concurrency: self.cfg.rerank_batch_concurrency,
                };
                let (selected, info) = aggregate_retrieve_with(
                    &inf,
                    &question,
                    resp.results.clone(),
                    &step_subqueries,
                    opts,
                    |sub_q| {
                        let mut sub = query_base.clone();
                        sub.query = sub_q.to_string();
                        sub.top_k = step_top_k;
                        sub.expand = false;
                        sub.llm_rerank = true;
                        sub.rerank_candidates = Some(MULTI_HOP_STEP_RERANK_CANDIDATES);
                        sub.candidate_pool = Some(MULTI_HOP_STEP_CANDIDATE_POOL);
                        let engine = self;
                        async move { engine.query(tenant, &sub).await.map(|r| r.results) }
                    },
                )
                .await;
                let changed = selected.len() != base_results.len()
                    || selected
                        .iter()
                        .zip(&base_results)
                        .any(|(a, b)| a.chunk_id != b.chunk_id);
                let mut selected = selected;
                if changed && self.cfg.ask_expand_documents && !selected.is_empty() {
                    match self.expand_document_evidence(tenant, &selected).await {
                        Ok(expanded) => {
                            selected = expanded.results;
                            chunk_totals = expanded.chunk_totals;
                        }
                        Err(e) => tracing::warn!(
                            error = %e,
                            "aggregation evidence expansion failed; keeping the merged sources"
                        ),
                    }
                }
                resp.results = selected;
                agg_retrieval = Some(info);
            }
        }
        // Source match (`STRATA_ASK_SOURCE_MATCH`) and the single-fact document cap
        // (`STRATA_ASK_MAX_DOCUMENTS`) run after retrieval/expansion and before the documents,
        // prompt and citations are built, so all three agree. Reuses the ask's chat handle; a
        // failed source-match call is fail-soft and keeps the original order.
        let (results, match_lines, source_match) = apply_source_match_and_limit(
            &inf,
            &question,
            resp.results,
            self.cfg.ask_source_match,
            self.cfg.ask_source_match_docs,
            self.cfg.ask_max_documents,
        )
        .await;
        resp.results = results;
        let documents = documents(&resp.results);
        let messages = build_prompt_mode_full(
            answer_mode,
            &question,
            &resp.results,
            req.instructions.as_deref(),
            (!chunk_totals.is_empty()).then_some(&chunk_totals),
            self.cfg.ask_expansion_fair,
            (!match_lines.is_empty()).then_some(&match_lines),
        );
        Ok(PreparedAsk {
            inf,
            messages,
            max_tokens: req.max_tokens,
            documents,
            resp,
            strategy,
            scaffold: None,
            question,
            instructions: req.instructions.clone(),
            query: req.query.clone(),
            expand_documents: self.cfg.ask_expand_documents,
            answer_mode,
            chunk_totals,
            match_lines,
            source_match,
            agg_retrieval,
            funnel: None,
        })
    }

    /// [`Self::prepare_ask`] through the document funnel (`STRATA_FUNNEL`). The judge decides how
    /// many documents the prompt gets, not `top_k`, and each is one source, whole where it fits.
    async fn prepare_funnel_ask(
        &self,
        tenant: Tenant,
        req: &AskRequest,
        inf: InferenceHandle,
        strategy: scaffold::Strategy,
        answer_mode: AnswerMode,
    ) -> Result<PreparedAsk> {
        let started = Instant::now();
        let question = req.query.query.trim().to_string();
        let mut tracer = Tracer::new(req.query.trace);
        let budget = Budget::new(std::time::Duration::from_millis(self.cfg.funnel_budget_ms));
        let mut run = self.funnel(tenant, &req.query, budget, &mut tracer).await?;
        let limits = self.cfg.funnel_limits;
        let sources =
            run.found
                .context(&self.pool, run.owners, limits, budget.result(), &mut tracer);
        let context = in_time(budget.result(), "reading the sources", sources).await?;
        let results: Vec<QueryResult> = context
            .documents
            .iter()
            .map(|d| {
                let (_, score) = run.found.best_chunk(d.chunk.document_id);
                run.row(d.chunk.clone(), score)
            })
            .collect();
        let layered = results.iter().any(|r| r.layer == Layer::Platform);
        let origins: HashMap<Uuid, String> = results
            .iter()
            .map(|r| (r.document_id, origin_label(r, layered)))
            .collect();
        let block = context::source_block(&context.documents, |d| {
            origins
                .get(&d.chunk.document_id)
                .cloned()
                .unwrap_or_default()
        });
        run.resp.degraded.extend(context.degraded);
        run.resp.results = results;
        run.resp.timings_ms.total = elapsed_ms(started);
        let instructions = req.instructions.as_deref();
        Ok(PreparedAsk {
            inf,
            messages: funnel_messages(&block, &question, answer_mode, instructions, layered),
            max_tokens: req.max_tokens,
            documents: documents(&run.resp.results),
            resp: run.resp,
            // the funnel searches for missing parts itself, so there are no hops to plan
            strategy: if strategy.is_multi_hop() {
                scaffold::Strategy::Single
            } else {
                strategy
            },
            scaffold: None,
            question,
            instructions: req.instructions.clone(),
            query: req.query.clone(),
            expand_documents: false,
            answer_mode,
            chunk_totals: HashMap::new(),
            match_lines: HashMap::new(),
            source_match: None,
            agg_retrieval: None,
            funnel: Some(FunnelSources { block, tracer }),
        })
    }

    /// The scaffold plan, when the prepared ask selected that strategy: one planning chat call
    /// whose reasoning notes are prepended to the answer prompt. A failed plan never fails the
    /// ask — the messages stay byte-identical to the single-pass prompt and the failure is
    /// reported in `scaffold.fallback`.
    ///
    /// For `multi_hop`, each plan step also becomes a focused query with the request's own
    /// targeting (so a tree-scope step routes again and can reach a leaf the first route missed),
    /// and the documents it adds are merged into the answer's sources (deduped, at most
    /// [`MULTI_HOP_MAX_DOCUMENTS`] in all). The merged set is reranked against the original
    /// question, so step-found evidence competes with the first retrieval for the returned
    /// ranking, before the answer prompt is rebuilt.
    pub async fn plan_ask(&self, tenant: Tenant, mut prepared: PreparedAsk) -> PreparedAsk {
        if !prepared.strategy.is_scaffold() && !prepared.strategy.is_multi_hop() {
            return prepared;
        }
        // Nothing was retrieved: a plan can only be grounded in sources, so the plan call is
        // skipped and the answer pass runs on the "(no sources found)" prompt.
        if prepared.resp.results.is_empty() {
            prepared.scaffold = Some(scaffold::ScaffoldInfo {
                steps: Vec::new(),
                ms: 0,
                fallback: Some("no sources retrieved".to_string()),
                retrieved: 0,
            });
            return prepared;
        }
        let t = Instant::now();
        let body = prepared.messages[1].content.clone();
        let plan = scaffold::run(
            &prepared.inf,
            &scaffold::build_messages(&body),
            scaffold::PLAN_TIMEOUT,
        )
        .await;
        // The plan's wall time; the response omits it only when no plan ran at all (None).
        let ms = elapsed_ms(t);
        match plan {
            Ok(plan) => {
                let mut retrieved = 0;
                if prepared.strategy.is_multi_hop() && !prepared.resp.routing.leaves.is_empty() {
                    let mut merged = prepared.resp.results.clone();
                    let original_len = merged.len();
                    let mut leaves_used = prepared.resp.routing.leaves.clone();
                    let mut step_best: HashMap<Uuid, f32> = HashMap::new();
                    for step in &plan.steps {
                        let mut sub = prepared.query.clone();
                        sub.query = step.question.clone();
                        sub.top_k = MULTI_HOP_STEP_TOP_K;
                        sub.expand = false;
                        sub.rerank_candidates = Some(MULTI_HOP_STEP_RERANK_CANDIDATES);
                        sub.candidate_pool = Some(MULTI_HOP_STEP_CANDIDATE_POOL);
                        // The request's own targeting stays: a root-scoped step routes again from
                        // the root, so a leaf the first route missed can still be reached.
                        match self.query(tenant, &sub).await {
                            Ok(r) => {
                                for leaf in &r.routing.leaves {
                                    if !leaves_used.contains(leaf) {
                                        leaves_used.push(*leaf);
                                    }
                                }
                                for hit in &r.results {
                                    if let Some(score) = hit.scores.rerank {
                                        let entry = step_best.entry(hit.chunk_id).or_insert(score);
                                        if score > *entry {
                                            *entry = score;
                                        }
                                    }
                                }
                                let (next, added) =
                                    merge_step_results(merged, &r.results, MULTI_HOP_MAX_DOCUMENTS);
                                merged = next;
                                retrieved += added;
                            }
                            Err(e) => {
                                tracing::warn!(
                                    error = %e,
                                    question = %step.question,
                                    "multi-hop step query failed; continuing with the sources so far"
                                );
                            }
                        }
                    }
                    prepared.resp.routing.leaves = leaves_used;
                    // Any added chunk widens the evidence, even when it belongs to a document that
                    // was already present. Rerank the merged set against the original question so
                    // step-found evidence competes for the returned ranking; platform rows keep
                    // their precedence order.
                    if merged.len() != original_len {
                        merged = rerank_merged(
                            &prepared.inf,
                            &prepared.question,
                            merged,
                            self.cfg.rerank_batch_concurrency,
                        )
                        .await;
                        merged = promote_step_scores(merged, &step_best);
                        if prepared.expand_documents {
                            match self.expand_document_evidence(tenant, &merged).await {
                                Ok(expanded) => {
                                    merged = expanded.results;
                                    prepared.chunk_totals = expanded.chunk_totals;
                                }
                                Err(e) => tracing::warn!(
                                    error = %e,
                                    "document evidence expansion failed; keeping the merged sources"
                                ),
                            }
                        }
                        // Re-apply source match and the single-fact cap to the rebuilt evidence
                        // so the prompt, documents and citations stay consistent.
                        let (limited, match_lines, source_match) = apply_source_match_and_limit(
                            &prepared.inf,
                            &prepared.question,
                            merged,
                            self.cfg.ask_source_match,
                            self.cfg.ask_source_match_docs,
                            self.cfg.ask_max_documents,
                        )
                        .await;
                        prepared.resp.results = limited;
                        prepared.match_lines = match_lines;
                        prepared.source_match = source_match;
                        prepared.documents = documents(&prepared.resp.results);
                        let layered = prepared
                            .resp
                            .results
                            .iter()
                            .any(|r| r.layer == Layer::Platform);
                        prepared.messages[0] = ChatMessage::new(
                            "system",
                            system_prompt_for(
                                prepared.answer_mode,
                                prepared.instructions.as_deref(),
                                layered,
                            ),
                        );
                    }
                }
                let block = prepared.sources_block(self.cfg.ask_expansion_fair);
                let user = assemble_user(&block, Some(&scaffold::notes(&plan)), &prepared.question);
                prepared.messages =
                    vec![prepared.messages[0].clone(), ChatMessage::new("user", user)];
                prepared.scaffold = Some(scaffold::ScaffoldInfo {
                    steps: plan.steps,
                    ms,
                    fallback: None,
                    retrieved,
                });
            }
            Err(e) => {
                tracing::warn!(error = %e, "scaffold plan failed; falling back to the single-pass ask");
                prepared.scaffold = Some(scaffold::ScaffoldInfo {
                    steps: Vec::new(),
                    ms,
                    fallback: Some(e.to_string()),
                    retrieved: 0,
                });
            }
        }
        prepared
    }

    /// `query` within `tenant` (filters included), then generate.
    pub async fn ask(&self, tenant: Tenant, req: &AskRequest) -> Result<AskResponse> {
        let prepared = self
            .plan_ask(tenant, self.prepare_ask(tenant, req).await?)
            .await;
        let t = Instant::now();
        let continue_truncated =
            self.cfg.ask_continue_truncated && prepared.answer_mode == AnswerMode::Synthesis;
        let reply = generate_answer(
            &prepared.inf,
            &prepared.messages,
            prepared.max_tokens,
            continue_truncated,
        )
        .await?;
        let synthesis_finish_reason = reply.finish_reason;
        let answer = reply.text;
        let verify_budget = verify_max_tokens(prepared.max_tokens);
        let (answer, verify) = match prepared.answer_mode {
            AnswerMode::Span => {
                let sources = prepared.sources_block(self.cfg.ask_expansion_fair);
                (
                    refine_span_answer(&prepared.inf, &prepared.question, &answer, &sources).await,
                    "off",
                )
            }
            AnswerMode::Synthesis if self.cfg.ask_verify == AskVerify::Additive => {
                let sources = prepared.sources_block(self.cfg.ask_expansion_fair);
                (
                    refine_additive_answer(
                        &prepared.inf,
                        &prepared.question,
                        &answer,
                        &sources,
                        verify_budget,
                    )
                    .await,
                    "additive",
                )
            }
            AnswerMode::Synthesis if self.cfg.ask_verify == AskVerify::Supplement => {
                let sources = prepared.sources_block(self.cfg.ask_expansion_fair);
                (
                    refine_supplement_answer(
                        &prepared.inf,
                        &prepared.question,
                        &answer,
                        &sources,
                        verify_budget,
                    )
                    .await,
                    "supplement",
                )
            }
            AnswerMode::Synthesis
                if self.cfg.ask_verify == AskVerify::Aggregate
                    && is_aggregation_question(&prepared.question) =>
            {
                let sources = prepared.sources_block(self.cfg.ask_expansion_fair);
                (
                    refine_aggregate_answer(
                        &prepared.inf,
                        &prepared.question,
                        &answer,
                        &sources,
                        verify_budget,
                    )
                    .await,
                    "aggregate",
                )
            }
            AnswerMode::Synthesis => (answer, "off"),
            AnswerMode::Legacy if self.cfg.short_answer_extract => {
                let sources = prepared.sources_block(self.cfg.ask_expansion_fair);
                (
                    refine_short_answer(&prepared.inf, &prepared.question, &answer, &sources).await,
                    "off",
                )
            }
            AnswerMode::Legacy => (answer, "off"),
        };
        // `STRATA_ASK_CHECKLIST` runs after the verify stage (so it catches the verify pass's
        // misses) on synthesis answers only; like `AskVerify`, it runs on the non-streaming
        // path only (see `AskChecklist`).
        let (answer, checklist) = if prepared.answer_mode == AnswerMode::Synthesis
            && self.cfg.ask_checklist != AskChecklist::Off
        {
            let sources = checklist_sources(&prepared.resp.results);
            match self.cfg.ask_checklist {
                AskChecklist::Quotes => {
                    let (out, fired) = crate::ask_checklist::apply_checklist_quotes(
                        &prepared.question,
                        &answer,
                        &sources,
                    );
                    (out, Some((AskChecklist::Quotes.as_str(), fired)))
                }
                AskChecklist::Repair => {
                    let (out, fired) = refine_checklist_answer(
                        &prepared.inf,
                        &prepared.question,
                        &answer,
                        &sources,
                        verify_budget,
                    )
                    .await;
                    (out, Some((AskChecklist::Repair.as_str(), fired)))
                }
                AskChecklist::Off => (answer, None),
            }
        } else {
            (answer, None)
        };
        // `STRATA_ASK_FACT_QUOTES` (default false): validated fact-quote completeness pass on
        // synthesis answers after verify and checklist, non-streaming path only (like verify).
        let (answer, _fact_quotes_fired) =
            if prepared.answer_mode == AnswerMode::Synthesis && self.cfg.ask_fact_quotes {
                let sources = checklist_sources(&prepared.resp.results);
                refine_fact_quotes_answer(
                    &prepared.inf,
                    &prepared.question,
                    &answer,
                    &sources,
                    verify_budget,
                )
                .await
            } else {
                (answer, false)
            };
        // `STRATA_ASK_GROUNDING` (default false): numeric/identifier claim grounding on
        // synthesis answers after verify/checklist/fact-quotes, non-streaming path only.
        let (answer, _grounding_fired) =
            if prepared.answer_mode == AnswerMode::Synthesis && self.cfg.ask_grounding {
                let sources = checklist_sources(&prepared.resp.results);
                refine_grounding_answer(
                    &prepared.inf,
                    &prepared.question,
                    &answer,
                    &sources,
                    verify_budget,
                )
                .await
            } else {
                (answer, false)
            };
        // `STRATA_ASK_TALLY` (default false): deterministic counting/superlative/enumeration
        // tally on synthesis answers; runs after grounding so the computed count/winner replaces
        // the draft without being re-flagged as an unsupported number.
        let (answer, _tally_fired) = if prepared.answer_mode == AnswerMode::Synthesis
            && self.cfg.ask_tally
            && is_tally_question(&prepared.question)
        {
            let sources = checklist_sources(&prepared.resp.results);
            refine_tally_answer(
                &prepared.inf,
                &prepared.question,
                &answer,
                &sources,
                verify_budget,
            )
            .await
        } else {
            (answer, false)
        };
        // `STRATA_ASK_ABSTAIN_GUARD` (default false): false-abstention rescue on synthesis
        // answers, non-streaming path only.
        let (answer, _abstain_rescue_fired) =
            if prepared.answer_mode == AnswerMode::Synthesis && self.cfg.ask_abstain_guard {
                let sources = checklist_sources(&prepared.resp.results);
                refine_abstain_answer(
                    &prepared.inf,
                    &prepared.question,
                    &answer,
                    &sources,
                    verify_budget,
                )
                .await
            } else {
                (answer, false)
            };
        Ok(Self::finish_ask(
            prepared,
            answer,
            elapsed_ms(t),
            synthesis_finish_reason,
            verify,
            checklist,
        ))
    }

    /// [`Self::ask`] from an already-prepared ask, streamed: `on_delta` receives each content
    /// delta as it arrives; the returned answer, citations and timings are the same `ask` returns.
    ///
    /// The answer-stage verification passes (`STRATA_ASK_VERIFY`: additive, supplement, aggregate)
    /// and the deterministic evidence-checklist stage (`STRATA_ASK_CHECKLIST`: quotes, repair)
    /// run in [`Self::ask`] (the non-streaming `POST /api/ask` path) only, not here. The streaming
    /// path forwards each generated delta to the client as it arrives, so a post-generation verify
    /// call would rewrite or append text after the client had already received the draft deltas
    /// and the streamed text would no longer match the response answer. Benchmark runs and API
    /// callers that want verification use the non-streaming path.
    pub async fn ask_prepared(
        &self,
        prepared: PreparedAsk,
        on_delta: &mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Result<AskResponse> {
        let t = Instant::now();
        let reply = prepared
            .inf
            .chat_stream_outcome(&prepared.messages, prepared.max_tokens, on_delta)
            .await?;
        let finish_reason = reply.finish_reason;
        Ok(Self::finish_ask(
            prepared,
            reply.text,
            elapsed_ms(t),
            finish_reason,
            "off",
            None,
        ))
    }

    fn finish_ask(
        prepared: PreparedAsk,
        answer: String,
        generate: u64,
        finish_reason: Option<String>,
        verify: &str,
        checklist: Option<(&str, bool)>,
    ) -> AskResponse {
        // Markers are parsed BEFORE `split_short_answer` removes the trailing `Short answer:`
        // line (a citation written only in that line still counts) and BEFORE `with_source_urls`
        // rewrites them: an answer whose citations have already become URLs would cite nothing.
        let citations = extract_citations(&answer, &prepared.documents);
        // The trailing `Short answer:` line is split off so the body is the prose answer.
        let (answer_body, short_answer) = split_short_answer(&answer);
        let answer = with_source_urls(&answer_body, &prepared.documents);
        let mut providers = prepared.resp.providers;
        providers.chat = prepared.inf.chat_provider().map(StageProvider::from);
        let plan = prepared.scaffold.as_ref().map(|s| s.ms);
        let trace = prepared.funnel.and_then(|mut funnel| {
            funnel.tracer.lap(Step::Answer);
            funnel.tracer.finish()
        });
        AskResponse {
            answer,
            short_answer,
            citations,
            documents: prepared.documents,
            results: prepared.resp.results,
            routing: prepared.resp.routing,
            strategy: prepared.strategy.as_str().to_string(),
            answer_mode: prepared.answer_mode.as_str().to_string(),
            verify: verify.to_string(),
            source_match: prepared.source_match,
            checklist: checklist.map(|(mode, _)| mode.to_string()),
            checklist_fired: checklist.map(|(_, fired)| fired),
            agg_retrieval: prepared.agg_retrieval,
            finish_reason,
            timings_ms: AskTimings {
                query: prepared.resp.timings_ms,
                generate,
                plan,
            },
            providers,
            expansion: prepared.resp.expansion,
            scaffold: prepared.scaffold,
            degraded: prepared.resp.degraded,
            trace,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::Scores;

    fn result(text: &str, path: &[&str]) -> QueryResult {
        QueryResult {
            chunk_id: Uuid::now_v7(),
            document_id: Uuid::now_v7(),
            store_path: path.iter().map(|s| s.to_string()).collect(),
            layer: Layer::Tenant,
            pack: None,
            ord: 0,
            text: text.to_string(),
            page_start: None,
            page_end: None,
            source: "src".to_string(),
            title: None,
            scores: Scores {
                dense: None,
                lexical: None,
                rerank: Some(0.5),
            },
            source_id: None,
            source_run: None,
            metadata: serde_json::Map::new(),
        }
    }

    /// A chunk of the document `document_id`, at `ord`.
    fn chunk_of(document_id: Uuid, text: &str, ord: i32, path: &[&str]) -> QueryResult {
        QueryResult {
            document_id,
            ord,
            ..result(text, path)
        }
    }

    #[test]
    fn answer_mode_parse_and_prompts_are_distinct() {
        assert_eq!(AnswerMode::parse(None).unwrap(), AnswerMode::Legacy);
        assert_eq!(AnswerMode::parse(Some("span")).unwrap(), AnswerMode::Span);
        assert_eq!(
            AnswerMode::parse(Some("synthesis")).unwrap(),
            AnswerMode::Synthesis
        );
        assert!(AnswerMode::parse(Some("bogus")).is_err());
        let rs = vec![result("Photons are light [1].", &["leaf"])];
        let synthesis = build_prompt_mode(AnswerMode::Synthesis, "q?", &rs, None);
        let span = build_prompt_mode(AnswerMode::Span, "q?", &rs, None);
        assert!(synthesis[0].content.contains("governing/current value"));
        assert!(
            synthesis[0]
                .content
                .contains("Match the question to the source that answers it")
        );
        assert!(
            synthesis[0]
                .content
                .contains("even if a later document supersedes it")
        );
        assert!(
            synthesis[0]
                .content
                .contains("Never blend or average conflicting figures")
        );
        assert!(
            synthesis[0]
                .content
                .contains("state that earlier value explicitly after it")
        );
        assert!(
            synthesis[0]
                .content
                .contains("Before concluding that the sources do not contain the answer")
        );
        assert!(
            !synthesis[0]
                .content
                .contains("Quote only the governing source's sentences")
        );
        assert!(
            !synthesis[0]
                .content
                .contains("Do NOT list alternative, conflicting, earlier or superseded values")
        );
        assert!(
            !build_prompt_mode(AnswerMode::Legacy, "q?", &rs, None)[0]
                .content
                .contains("Before concluding that the sources do not contain the answer")
        );
        assert!(span[0].content.contains("post-nominal letters"));
        assert_ne!(synthesis[0].content, span[0].content);
    }

    #[test]
    fn build_prompt_numbers_sources_with_store_paths() {
        let rs = vec![
            result("quantum photons", &["library", "physics"]),
            result("violin melody", &["library", "music"]),
        ];
        let msgs = build_prompt("what is light?", &rs, None);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[0].content.contains("only"));
        assert!(msgs[0].content.contains("[1]"));
        // measured 2026-10-16: without this rule the model answers a near-verbatim source with
        // just "[2]" (8/35 HotpotQA trials; 0/35 with it)
        assert!(
            msgs[0]
                .content
                .contains("a citation marker on its own is not an answer")
        );
        assert!(
            msgs[0]
                .content
                .contains("include every relevant item or fact you find")
        );
        assert_eq!(msgs[1].role, "user");
        assert_eq!(
            msgs[1].content,
            "Sources:\n\n[1] (library / physics · src)\nquantum photons\n\n[2] (library / music · src)\nviolin melody\n\nQuestion: what is light?"
        );
    }

    #[test]
    fn short_answer_is_split_losslessly() {
        let (body, span) = split_short_answer("The limit is 10 MB [1].\nShort answer: 10 MB");
        assert_eq!(body, "The limit is 10 MB [1].");
        assert_eq!(span.as_deref(), Some("10 MB"));
        // last line wins, markdown tolerated
        let (body, span) = split_short_answer("Prose.\n**Short answer:** Paris [2].");
        assert_eq!(body, "Prose.");
        assert_eq!(span.as_deref(), Some("Paris"));
        // over-long span leaves the text untouched
        let long = format!("Prose.\nShort answer: {}", "x".repeat(301));
        let (body, span) = split_short_answer(&long);
        assert_eq!(body, long);
        assert!(span.is_none());
        // no line at all: unchanged
        let (body, span) = split_short_answer("just prose");
        assert_eq!(body, "just prose");
        assert!(span.is_none());
    }

    #[test]
    fn build_prompt_requires_grounded_abstention_cross_source_synthesis_and_coverage() {
        let rs = vec![result("a fact", &["x"])];
        let msgs = build_prompt("q?", &rs, None);
        let system = &msgs[0].content;
        for rule in [
            "Cite the source of every statement with its number in square brackets",
            "say that you do not know",
            "clearly state which part is missing or not fully answerable",
            "never present it as if it answered the question",
            "When the sources do contain the answer, answer directly",
            "combine facts from multiple documents into one direct, synthesized answer",
            "Do not stop after the first matching source",
            "identify each part you need to answer",
            "check every source for each part",
            "explicitly state any part the sources do not cover",
        ] {
            assert!(
                system.contains(rule),
                "system prompt lacks {rule:?}: {system}"
            );
        }
        // The format contract stays intact: one numbered source per document, question last.
        assert_eq!(
            msgs[1].content,
            "Sources:\n\n[1] (x · src)\na fact\n\nQuestion: q?"
        );
    }

    #[test]
    fn build_prompt_numbers_one_document_once_with_all_its_chunks() {
        let doc = Uuid::now_v7();
        // retrieved in rank order: the document's second chunk outranks its first
        let rs = vec![
            chunk_of(doc, "second passage", 1, &["library", "harbour"]),
            result("other document", &["library", "music"]),
            chunk_of(doc, "first passage", 0, &["library", "harbour"]),
        ];
        let msgs = build_prompt("what?", &rs, None);
        assert_eq!(
            msgs[1].content,
            "Sources:\n\n[1] (library / harbour · src)\nfirst passage\n\nsecond passage\n\n[2] (library / music · src)\nother document\n\nQuestion: what?"
        );
        let docs = documents(&rs);
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].number, 1);
        assert_eq!(docs[0].document_id, doc);
        assert_eq!(docs[0].chunk_ids, vec![rs[2].chunk_id, rs[0].chunk_id]);
        assert_eq!(docs[1].number, 2);
    }

    #[test]
    fn build_prompt_labels_sources_with_title_and_pages() {
        let mut span = result("survey text", &["library", "harbour"]);
        span.title = Some("Quillmere Harbour Survey".to_string());
        span.page_start = Some(2);
        span.page_end = Some(3);
        let mut one = result("one page", &["library"]);
        one.title = Some("  ".to_string()); // a blank title is no title
        one.page_start = Some(4);
        one.page_end = Some(4);
        let msgs = build_prompt("q?", &[span, one], None);
        assert_eq!(
            msgs[1].content,
            "Sources:\n\n[1] (library / harbour · src · Quillmere Harbour Survey · p. 2–3)\nsurvey text\n\n[2] (library · src · p. 4)\none page\n\nQuestion: q?"
        );
    }

    #[test]
    fn build_prompt_merges_one_documents_page_span() {
        let doc = Uuid::now_v7();
        let mut a = chunk_of(doc, "p2", 0, &["library"]);
        a.page_start = Some(2);
        a.page_end = Some(2);
        let mut b = chunk_of(doc, "p5", 1, &["library"]);
        b.page_start = Some(5);
        b.page_end = Some(5);
        let msgs = build_prompt("q?", &[a, b], None);
        assert_eq!(
            msgs[1].content,
            "Sources:\n\n[1] (library · src · p. 2–5)\np2\n\np5\n\nQuestion: q?"
        );
    }

    #[test]
    fn build_prompt_labels_layers_and_states_precedence_with_platform_sources() {
        let own = result("our leave is thirty days", &["hr", "leave"]);
        let mut shared = result("statutory leave is twenty days", &["base", "employment"]);
        shared.layer = Layer::Platform;
        shared.pack = Some("base@3".to_string());
        let msgs = build_prompt("how much leave?", &[own.clone(), shared], None);
        assert!(
            msgs[0]
                .content
                .ends_with("the tenant source overrides the platform source."),
            "{}",
            msgs[0].content
        );
        assert_eq!(
            msgs[1].content,
            "Sources:\n\n[1] (tenant: hr / leave · src)\nour leave is thirty days\n\n[2] (platform base@3: base / employment · src)\nstatutory leave is twenty days\n\nQuestion: how much leave?"
        );
        // tenant sources only: no layer labels, no extra rule
        let msgs = build_prompt("q?", &[own], None);
        assert_eq!(msgs[0].content, SYSTEM_PROMPT);
        assert!(
            msgs[1]
                .content
                .starts_with("Sources:\n\n[1] (hr / leave · src)")
        );
    }

    #[test]
    fn build_prompt_without_sources_says_so() {
        let msgs = build_prompt("q?", &[], None);
        assert_eq!(
            msgs[1].content,
            "Sources:\n\n(no sources found)\n\nQuestion: q?"
        );
    }

    #[test]
    fn instructions_come_before_the_rules_and_absence_is_unchanged() {
        let rs = vec![result("a", &["x"])];
        assert_eq!(build_prompt("q?", &rs, None)[0].content, SYSTEM_PROMPT);
        assert_eq!(
            build_prompt("q?", &rs, Some("  "))[0].content,
            SYSTEM_PROMPT
        );
        let msgs = build_prompt("q?", &rs, Some("You are the site host."));
        assert_eq!(
            msgs[0].content,
            format!("You are the site host.\n\n{SYSTEM_PROMPT}")
        );
    }

    #[test]
    fn funnel_prompt_cites_every_supporting_source_on_top_of_each_answer_mode() {
        for mode in [AnswerMode::Legacy, AnswerMode::Synthesis, AnswerMode::Span] {
            let plain = system_prompt_for(mode, None, false);
            let funnel = funnel_system_prompt_for(mode, None, false);
            assert_eq!(funnel, format!("{plain}{FUNNEL_CITATION_RULE}"));
            assert!(
                !plain.contains(FUNNEL_CITATION_RULE),
                "the non-funnel prompt must not carry the funnel rule"
            );
            assert!(funnel.contains("Cite the source of every statement"));
            for rule in [
                "Each numbered source is a separate document",
                "cite every numbered source that states or directly supports it",
                "with all those numbers together like [1][2]",
                "Every factual statement must carry at least one [n] citation",
                "must not be given without citations",
                "Do not cite a source whose text you did not use",
            ] {
                assert!(
                    funnel.contains(rule),
                    "funnel prompt lacks {rule:?}: {funnel}"
                );
            }
        }
    }

    #[test]
    fn funnel_messages_wrap_the_funnel_block_and_keep_instructions_first() {
        let block = "Sources:\n\n[1] (x · src)\na\n\n[2] (x · src)\nb\n\n";
        let msgs = funnel_messages(block, "q?", AnswerMode::Legacy, None, false);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(
            msgs[0].content,
            format!("{SYSTEM_PROMPT}{FUNNEL_CITATION_RULE}")
        );
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].content, format!("{block}Question: q?"));
        // The caller's instructions still come first, the platform rule before the funnel rule.
        let msgs = funnel_messages(
            block,
            "q?",
            AnswerMode::Legacy,
            Some("You are the site host."),
            true,
        );
        let system = &msgs[0].content;
        assert!(system.starts_with("You are the site host.\n\n"));
        assert!(system.contains(PRECEDENCE_RULE));
        assert!(system.ends_with(FUNNEL_CITATION_RULE));
        assert_eq!(
            msgs[1].content,
            assemble_user(block, None, "q?"),
            "the funnel source block and question keep the single-pass user layout"
        );
    }

    #[test]
    fn non_funnel_prompts_never_carry_the_funnel_citation_rule() {
        let rs = vec![result("a", &["x"])];
        for mode in [AnswerMode::Legacy, AnswerMode::Synthesis, AnswerMode::Span] {
            let msgs = build_prompt_mode(mode, "q?", &rs, Some("Persona."));
            assert_eq!(
                msgs[0].content,
                system_prompt_for(mode, Some("Persona."), false),
                "the non-funnel prompt stays byte-identical"
            );
            assert!(!msgs[0].content.contains(FUNNEL_CITATION_RULE));
            assert!(!msgs[0].content.contains("cite every numbered source"));
        }
    }

    #[test]
    fn scaffold_notes_are_inserted_between_the_sources_and_the_question() {
        let rs = vec![result("a", &["x"])];
        let block = source_block(&rs);
        let notes = "Reasoning notes (not sources; do not cite):\n1. who? — a\n\n";
        assert_eq!(
            assemble_user(&block, Some(notes), "q?"),
            "Sources:\n\n[1] (x · src)\na\n\nReasoning notes (not sources; do not cite):\n1. who? — a\n\nQuestion: q?"
        );
        // Without notes the user message is exactly the single-pass build_prompt's.
        assert_eq!(
            assemble_user(&block, None, "q?"),
            build_prompt("q?", &rs, None)[1].content
        );
    }

    #[test]
    fn extract_citations_maps_markers_in_first_mention_order() {
        let rs = vec![
            result("a", &["x"]),
            result("b", &["x"]),
            result("c", &["x"]),
        ];
        let docs = documents(&rs);
        let (r1, r2, r3) = (rs[0].chunk_id, rs[1].chunk_id, rs[2].chunk_id);
        assert_eq!(extract_citations("see [2] and [1]", &docs), vec![r2, r1]);
        assert_eq!(
            extract_citations("[1] [1] [2] [1]", &docs),
            vec![r1, r2],
            "deduped"
        );
        assert_eq!(extract_citations("both [3, 1]", &docs), vec![r3, r1]);
        assert_eq!(extract_citations("nested [[2]]", &docs), vec![r2]);
        assert_eq!(extract_citations("spaced [ 3 ]", &docs), vec![r3]);
    }

    #[test]
    fn extract_citations_expands_a_cited_document_to_its_chunks() {
        let doc = Uuid::now_v7();
        let rs = vec![
            chunk_of(doc, "first", 0, &["x"]),
            chunk_of(doc, "second", 1, &["x"]),
        ];
        let docs = documents(&rs);
        assert_eq!(docs.len(), 1);
        assert_eq!(
            extract_citations("as [1] says", &docs),
            vec![rs[0].chunk_id, rs[1].chunk_id]
        );
    }

    #[test]
    fn extract_citations_ignores_out_of_range_and_non_numbers() {
        let rs = vec![result("a", &["x"]), result("b", &["x"])];
        let docs = documents(&rs);
        assert!(extract_citations("[9] [0] [abc] [] [1a] no cites", &docs).is_empty());
        assert_eq!(
            extract_citations("[9] then [2]", &docs),
            vec![rs[1].chunk_id]
        );
        assert!(extract_citations("unclosed [1", &docs).is_empty());
    }

    /// Documents numbered 1..n from results whose `source` values are given in rank order.
    fn docs_with_sources(sources: &[&str]) -> Vec<AskDocument> {
        let rs: Vec<QueryResult> = sources
            .iter()
            .map(|s| QueryResult {
                source: (*s).to_string(),
                ..result("text", &["site-blog"])
            })
            .collect();
        documents(&rs)
    }

    #[test]
    fn with_source_urls_replaces_a_web_citation() {
        let docs = docs_with_sources(&["https://nonagentic.ai/blog/x"]);
        assert_eq!(
            with_source_urls("Conveyor is a game of life [1].", &docs),
            "Conveyor is a game of life (https://nonagentic.ai/blog/x)."
        );
        assert_eq!(
            with_source_urls("[1] opens it.", &docs),
            "(https://nonagentic.ai/blog/x) opens it.",
            "no leading space when the marker starts the answer"
        );
    }

    #[test]
    fn with_source_urls_keeps_a_document_without_a_url() {
        let docs = docs_with_sources(&["returns-policy.pdf", "  "]);
        assert_eq!(
            with_source_urls("Returns take 30 days [1] [2].", &docs),
            "Returns take 30 days [1] [2].",
            "a filename and a blank label are not URLs; the marker stays for the client"
        );
        assert_eq!(
            with_source_urls("Returns take 30 days [1, 2].", &docs),
            "Returns take 30 days [1, 2].",
            "a multi-document marker none of whose documents is a URL stays whole"
        );
    }

    #[test]
    fn with_source_urls_shows_a_url_once() {
        let docs = docs_with_sources(&["https://nonagentic.ai/blog/x"]);
        assert_eq!(
            with_source_urls("Conveyor [1] is first. It recurs [1].", &docs),
            "Conveyor (https://nonagentic.ai/blog/x) is first. It recurs.",
            "the second marker goes with its preceding space"
        );
    }

    #[test]
    fn with_source_urls_expands_a_multi_document_marker() {
        let docs = docs_with_sources(&[
            "https://nonagentic.ai/blog/x",
            "https://nonagentic.ai/blog/y",
        ]);
        assert_eq!(
            with_source_urls("Both [1, 2] say so.", &docs),
            "Both (https://nonagentic.ai/blog/x https://nonagentic.ai/blog/y) say so."
        );
        // One of the two cannot be linked: the article is still cited and the PDF is dropped,
        // rather than losing the whole citation.
        let mixed = docs_with_sources(&["https://nonagentic.ai/blog/x", "notes.pdf"]);
        assert_eq!(
            with_source_urls("Both [1, 2] say so.", &mixed),
            "Both (https://nonagentic.ai/blog/x) say so."
        );
    }

    #[test]
    fn with_source_urls_leaves_brackets_that_are_not_citations() {
        let docs = docs_with_sources(&[
            "https://nonagentic.ai/blog/x",
            "https://nonagentic.ai/blog/y",
            "https://nonagentic.ai/blog/z",
            "https://nonagentic.ai/blog/w",
        ]);
        assert_eq!(
            with_source_urls("The 2026 [5] review, [x], [] and [1a] stay.", &docs),
            "The 2026 [5] review, [x], [] and [1a] stay."
        );
        assert_eq!(
            with_source_urls("unclosed [1", &docs),
            "unclosed [1",
            "a marker with no closing bracket is prose"
        );
    }

    /// Feed `answer` to a [`StreamedAnswer`] split at `cuts`, returning every emitted piece.
    fn stream(answer: &str, docs: &[AskDocument], cuts: &[usize]) -> Vec<String> {
        let mut out = Vec::new();
        let mut streamed = StreamedAnswer::new(docs);
        let mut last = 0;
        for &cut in cuts {
            let cut = cut.min(answer.len());
            if cut < last || !answer.is_char_boundary(cut) {
                continue;
            }
            out.push(streamed.push(&answer[last..cut]));
            last = cut;
        }
        out.push(streamed.push(&answer[last..]));
        out.push(streamed.finish());
        out
    }

    #[test]
    fn streamed_answer_rewrites_a_marker_split_across_deltas() {
        let docs = docs_with_sources(&["https://nonagentic.ai/blog/x"]);
        // Every single-byte chunking: "[1]" arrives as "[", "1", "]".
        let answer = "Conveyor is first [1]. It recurs [1].";
        let cuts: Vec<usize> = (1..answer.len()).collect();
        let pieces = stream(answer, &docs, &cuts);
        let joined: String = pieces.concat();
        assert_eq!(
            joined,
            with_source_urls(answer, &docs),
            "deltas concatenate to the answer `done` carries"
        );
        for piece in &pieces {
            assert!(
                !piece.contains("[1"),
                "no preview piece shows the marker: {piece:?}"
            );
            assert!(
                !piece.contains('['),
                "nothing unresolved is previewed: {piece:?}"
            );
        }
    }

    #[test]
    fn streamed_answer_matches_the_whole_answer_for_any_split() {
        let docs = docs_with_sources(&[
            "https://nonagentic.ai/blog/x",
            "https://nonagentic.ai/blog/y",
        ]);
        let answers = [
            "Both [1, 2] say so.",
            "[1] opens it.",
            "The 2026 [5] review, [x], [] and [1a] stay.",
            "unclosed [1",
            "trailing space [1] ",
            "no marker at all",
            "",
        ];
        for answer in answers {
            // Every cut, and every cut one byte past the previous: adjacent markers, commas and
            // trailing spaces are the boundaries that matter.
            let every: Vec<usize> = (1..=answer.len()).collect();
            let strided: Vec<usize> = (1..=answer.len()).step_by(3).collect();
            for cuts in [&every[..], &strided[..]] {
                let joined: String = stream(answer, &docs, cuts).concat();
                assert_eq!(
                    joined,
                    with_source_urls(answer, &docs),
                    "answer {answer:?} split at {cuts:?}"
                );
            }
        }
    }

    #[test]
    fn streamed_answer_holds_a_marker_until_it_resolves() {
        let docs = docs_with_sources(&["https://nonagentic.ai/blog/x"]);
        let mut streamed = StreamedAnswer::new(&docs);
        assert_eq!(streamed.push("See "), "See");
        assert_eq!(
            streamed.push("["),
            "",
            "the trailing space is held with the bracket"
        );
        assert_eq!(streamed.push("1"), "");
        assert_eq!(
            streamed.push("]."),
            " (https://nonagentic.ai/blog/x).",
            "the marker resolves as soon as its closing bracket arrives"
        );
        assert_eq!(streamed.finish(), "");
    }

    #[test]
    fn ask_request_flattens_query_params_and_defaults_max_tokens() {
        let r: AskRequest = serde_json::from_str(r#"{"query":"x","top_k":3}"#).unwrap();
        assert_eq!(r.query.query, "x");
        assert_eq!(r.query.top_k, 3);
        assert_eq!(r.max_tokens, 800);
        assert_eq!(r.instructions, None);
        let r: AskRequest =
            serde_json::from_str(r#"{"query":"x","source_ids":["s"],"metadata":{"k":1}}"#).unwrap();
        assert_eq!(r.query.source_ids, Some(vec!["s".to_string()]));
        assert_eq!(r.query.metadata, Some(serde_json::json!({"k": 1})));
        let r: AskRequest =
            serde_json::from_str(r#"{"query":"x","instructions":"You are the host."}"#).unwrap();
        assert_eq!(r.instructions.as_deref(), Some("You are the host."));
    }

    #[test]
    fn merge_step_results_dedupes_by_chunk_and_caps_documents() {
        let existing = Uuid::now_v7();
        let base = vec![chunk_of(existing, "base", 0, &["x"])];
        let dup = base[0].clone();
        let new_doc = Uuid::now_v7();
        let (merged, added) = merge_step_results(
            base.clone(),
            &[dup, chunk_of(new_doc, "added", 0, &["x"])],
            20,
        );
        assert_eq!(merged.len(), 2, "the duplicate chunk_id is skipped");
        assert_eq!(added, 1);

        // The cap counts documents, the seed included: with a cap of 2, only one new document
        // enters and the rest of that step's hits are dropped.
        let seed = chunk_of(Uuid::now_v7(), "seed", 0, &["x"]);
        let extra: Vec<QueryResult> = (0..5)
            .map(|i| chunk_of(Uuid::now_v7(), &format!("d{i}"), 0, &["x"]))
            .collect();
        let (merged, added) = merge_step_results(vec![seed], &extra, 2);
        assert_eq!(merged.len(), 2, "the seed plus exactly one new document");
        assert_eq!(added, 1);

        // At the document cap, a new document's rows are skipped without breaking: a later
        // extra chunk of a document already in the base is still merged.
        let doc_a = Uuid::now_v7();
        let doc_b = Uuid::now_v7();
        let base = vec![chunk_of(doc_a, "base", 0, &["x"])];
        let extra = vec![
            chunk_of(doc_b, "new document", 0, &["x"]),
            chunk_of(doc_a, "extra chunk of base doc", 1, &["x"]),
        ];
        let (merged, added) = merge_step_results(base, &extra, 1);
        assert_eq!(added, 0, "no new document enters at the cap");
        assert_eq!(merged.len(), 2, "the base document's extra chunk is kept");
        assert_eq!(merged[1].text, "extra chunk of base doc");
        assert!(merged.iter().all(|r| r.document_id != doc_b));
    }

    #[test]
    fn merged_rerank_lets_step_evidence_compete_for_the_ranking() {
        let existing = Uuid::now_v7();
        let step_doc = Uuid::now_v7();
        let base = vec![chunk_of(existing, "first retrieval", 0, &["x"])];
        let (merged, _) =
            merge_step_results(base, &[chunk_of(step_doc, "step evidence", 0, &["x"])], 20);
        // The original question's rerank prefers the step-found chunk.
        let reranked = apply_rerank_scores(merged, &[0.2, 0.9]);
        assert_eq!(reranked[0].document_id, step_doc);
        assert_eq!(reranked[0].scores.rerank, Some(0.9));
        assert_eq!(reranked[1].document_id, existing);
        assert_eq!(reranked[1].scores.rerank, Some(0.2));
    }

    #[test]
    fn step_scores_promote_a_step_retrieved_document_over_the_original_rerank() {
        let first = chunk_of(Uuid::now_v7(), "first retrieval", 0, &["x"]);
        let second_hop = chunk_of(Uuid::now_v7(), "step second hop", 0, &["x"]);
        let (first_id, second_id) = (first.document_id, second_hop.document_id);
        // The original-question rerank favors the first-hop document; the step query scored the
        // second-hop document high on its own sub-question.
        let reranked = apply_rerank_scores(vec![first.clone(), second_hop.clone()], &[0.80, 0.10]);
        assert_eq!(reranked[0].document_id, first_id);
        let mut step_best = HashMap::new();
        step_best.insert(second_hop.chunk_id, 0.9);
        let promoted = promote_step_scores(reranked, &step_best);
        assert_eq!(promoted[0].document_id, second_id);
        assert_eq!(promoted[0].scores.rerank, Some(0.9));
        assert_eq!(promoted[1].document_id, first_id);
        assert_eq!(promoted[1].scores.rerank, Some(0.80));
        // A lower step score never weakens the original question's score.
        let mut low = HashMap::new();
        low.insert(second_hop.chunk_id, 0.05);
        let kept = promote_step_scores(promoted, &low);
        assert_eq!(kept[0].document_id, second_id);
        assert_eq!(kept[0].scores.rerank, Some(0.9));
    }

    #[test]
    fn apply_rerank_scores_keeps_order_on_equal_scores_and_length_mismatch() {
        let mut a = chunk_of(Uuid::now_v7(), "a", 0, &["x"]);
        let mut b = chunk_of(Uuid::now_v7(), "b", 0, &["x"]);
        a.scores.rerank = Some(0.1);
        b.scores.rerank = Some(0.9);
        let (a_id, b_id) = (a.document_id, b.document_id);
        let equal = apply_rerank_scores(vec![a.clone(), b.clone()], &[0.5, 0.5]);
        assert_eq!(equal[0].document_id, a_id, "ties keep the merged order");
        assert_eq!(equal[1].document_id, b_id);
        let short = apply_rerank_scores(vec![a, b], &[0.5]);
        assert_eq!(
            short.len(),
            2,
            "a score vector of the wrong length changes nothing"
        );
        assert_eq!(
            short[0].scores.rerank,
            Some(0.1),
            "the old scores are untouched"
        );
    }

    #[test]
    fn apply_rerank_scores_maps_the_failed_batch_placeholder_to_absent() {
        let a = chunk_of(Uuid::now_v7(), "a", 0, &["x"]);
        let b = chunk_of(Uuid::now_v7(), "b", 0, &["x"]);
        let (a_id, b_id) = (a.document_id, b.document_id);
        let out = apply_rerank_scores(vec![a, b], &[0.8, f32::MIN]);
        assert_eq!(out[0].document_id, a_id);
        assert_eq!(out[0].scores.rerank, Some(0.8));
        assert_eq!(out[1].document_id, b_id);
        assert_eq!(
            out[1].scores.rerank, None,
            "the failed-batch placeholder is not a score"
        );
    }

    #[test]
    fn parse_extracted_span_cleans_the_first_reply_line() {
        assert_eq!(
            parse_extracted_span("Short answer: Tarragon-class ferry\n").as_deref(),
            Some("Tarragon-class ferry")
        );
        assert_eq!(
            parse_extracted_span("  **multiple honours** [2].\n").as_deref(),
            Some("multiple honours")
        );
        assert_eq!(
            parse_extracted_span("\n\n\"Quiet Harbour\" initiative.\n").as_deref(),
            Some("\"Quiet Harbour\" initiative"),
            "an internal quoted phrase is kept; only a wrapping quote pair is stripped"
        );
        assert_eq!(
            parse_extracted_span("Veyra & Lonn\nexplanation ignored").as_deref(),
            Some("Veyra & Lonn")
        );
        assert_eq!(
            parse_extracted_span("**Short answer:** 3187 Halcyon Row.\n").as_deref(),
            Some("3187 Halcyon Row")
        );
        assert_eq!(
            parse_extracted_span("SHORT ANSWER: Kestrel\n").as_deref(),
            Some("Kestrel")
        );
    }

    #[test]
    fn parse_extracted_span_rejects_not_found_and_over_long_replies() {
        for reply in [
            "",
            "   \n",
            "NOT_FOUND",
            "not found",
            "None",
            "Short answer: ",
        ] {
            assert_eq!(parse_extracted_span(reply), None, "{reply:?}");
        }
        let long = "x".repeat(SHORT_ANSWER_MAX_CHARS + 1);
        assert_eq!(parse_extracted_span(&long), None);
    }

    #[test]
    fn parse_extracted_span_tidies_parentheticals_hedges_and_empty_spans() {
        assert_eq!(
            parse_extracted_span("Northwind Broadcasting Company (NBC)").as_deref(),
            Some("Northwind Broadcasting Company")
        );
        assert_eq!(
            parse_extracted_span("more than 310").as_deref(),
            Some("310")
        );
        assert_eq!(
            parse_extracted_span("nearly 12 km").as_deref(),
            Some("12 km")
        );
        assert_eq!(
            parse_extracted_span("about the team").as_deref(),
            Some("about the team")
        );
        assert_eq!(parse_extracted_span("( )"), None);
        assert_eq!(parse_extracted_span("()"), None);
    }

    #[test]
    fn system_prompt_states_the_span_conventions() {
        let prompt = system_prompt(None, false);
        for needle in [
            "full noun phrase for the answer",
            "no honorifics, post-nominal letters or quoted nicknames",
            "write multiple honours, not They received multiple honours",
            "write quaternary, not quaternary period",
            "an ampersand stays an ampersand",
        ] {
            assert!(prompt.contains(needle), "missing {needle:?}");
        }
    }

    #[test]
    fn ask_verify_parses_the_modes() {
        assert_eq!(AskVerify::parse(None).unwrap(), AskVerify::Off);
        assert_eq!(AskVerify::parse(Some("off")).unwrap(), AskVerify::Off);
        assert_eq!(AskVerify::parse(Some("false")).unwrap(), AskVerify::Off);
        assert_eq!(
            AskVerify::parse(Some("additive")).unwrap(),
            AskVerify::Additive
        );
        assert_eq!(
            AskVerify::parse(Some("supplement")).unwrap(),
            AskVerify::Supplement
        );
        assert_eq!(
            AskVerify::parse(Some("true")).unwrap(),
            AskVerify::Supplement
        );
        assert_eq!(
            AskVerify::parse(Some("aggregate")).unwrap(),
            AskVerify::Aggregate
        );
        assert!(AskVerify::parse(Some("maybe")).is_err());
        assert_eq!(AskVerify::Additive.as_str(), "additive");
        assert_eq!(AskVerify::Aggregate.as_str(), "aggregate");
    }

    #[test]
    fn aggregate_prompt_states_the_checklist_contract() {
        for needle in [
            "Work through the numbered sources in order",
            "never skip a source",
            "Never contradict, correct or replace anything the draft states",
            "starting 'Aggregate: '",
            "starting 'Unavailable: '",
            "that reply replaces the draft, so it must answer the question completely on its own",
            "never list another source's conflicting figure as a missing item",
            "never blend figures from different sources",
            "reply with exactly: NONE",
        ] {
            assert!(
                VERIFY_AGGREGATE_PROMPT.contains(needle),
                "missing {needle:?}"
            );
        }
    }

    #[test]
    fn merge_aggregate_correction_replaces_the_draft() {
        let draft = "The Platform team has 15 items [1].";
        assert_eq!(merge_aggregate(draft, "NONE"), draft);
        assert_eq!(merge_aggregate(draft, " none. "), draft);
        assert_eq!(merge_aggregate(draft, ""), draft);
        // An Aggregate: correction replaces the draft (the old figure is not kept beside it):
        // the corrected sentence leads, then the enumerated items.
        let reply = "Checked every source:\n- One more item for Platform [4].\n- Another item [7].\nAggregate: 16 items for Platform [1][4][7].";
        let merged = merge_aggregate(draft, reply);
        // The `Aggregate:` protocol label is stripped from the user-visible replacement.
        assert!(merged.starts_with("16 items for Platform [1][4][7]."));
        assert!(merged.contains("- One more item for Platform [4]."));
        assert!(!merged.contains("Aggregate:"));
        assert!(!merged.contains("15 items"), "the old figure must be gone");
        assert!(!merged.contains("Checked every source"));
        assert_eq!(
            merge_aggregate(draft, "Aggregate: 16 items for Platform [1]."),
            "16 items for Platform [1]."
        );
        // An Unavailable: note is prepended so the caveat leads the answer; the draft follows.
        let unavail = merge_aggregate(draft, "Unavailable: the sources do not state the rate.");
        assert_eq!(
            unavail,
            "Unavailable: the sources do not state the rate.\n\nThe Platform team has 15 items [1]."
        );
        // Bullets only: appended to the draft (draft kept verbatim).
        let bullets = merge_aggregate(draft, "- One more item [4].\n- Another item [7].");
        assert!(bullets.starts_with(draft));
        assert!(bullets.contains("Additional items from the sources:"));
        assert!(bullets.contains("- One more item [4]."));
        // A prose-only reply is appended whole (same rule as merge_supplement).
        let prose = merge_aggregate(draft, "The sources also state the 50 MiB cap [2].");
        assert!(prose.ends_with("The sources also state the 50 MiB cap [2]."));
    }

    #[test]
    fn merge_aggregate_parses_markdown_and_none_followed_by_special_lines() {
        let draft = "The Platform team has 15 items [1].";
        // Markdown around the Aggregate label: bold, heading, bulleted bold.
        for reply in [
            "**Aggregate:** 16 items for Platform [1][4].",
            "### Aggregate: 16 items for Platform [1][4].",
            "- **Aggregate:** 16 items for Platform [1][4].",
            "- **Aggregate:** 16 items for Platform [1][4].\n- Extra item [7].",
        ] {
            let merged = merge_aggregate(draft, reply);
            assert!(
                merged.starts_with("16 items for Platform [1][4]."),
                "reply {reply:?} → {merged:?}"
            );
            assert!(!merged.contains("Aggregate:"));
            assert!(!merged.contains("15 items"), "reply {reply:?} → {merged:?}");
            assert!(!merged.contains('*'), "markdown stripped: {merged:?}");
        }
        // Bold Unavailable is recognised and prepended.
        let unavail = merge_aggregate(draft, "**Unavailable:** the sources do not state the rate.");
        assert_eq!(
            unavail,
            "Unavailable: the sources do not state the rate.\n\nThe Platform team has 15 items [1]."
        );
        // NONE followed by an Aggregate line is a correction, not a plain NONE.
        let none_agg = merge_aggregate(draft, "NONE\nAggregate: 16 items for Platform [1].");
        assert_eq!(none_agg, "16 items for Platform [1].");
        assert!(reply_has_aggregate_correction(
            "NONE\n**Aggregate:** 16 items [1]."
        ));
        assert!(!reply_has_aggregate_correction("NONE\n- an item [1]."));
    }

    #[test]
    fn aggregation_question_detector_matches_aggregation_cues() {
        for q in [
            "Across all incident postmortems, which Redwood team was assigned the most follow-up action items?",
            "How many weekly status updates for Project Orion marked the project as 'At Risk'?",
            "List every internal communication thread about the rollback loop bug.",
            "Which intake channel has the most reports of token accounting discrepancy?",
            "What is the complete SOP for enabling customer-managed audit log export?",
            "What is Redwood Inference's end-to-end process for making a production change?",
            "For the Proxima Bank 429 spike, what caused the throttling and what temporary policy exception did we apply?",
            "What is the procedure for rotating a tenant signing key across regions?",
            "What are all the retention periods?",
            "Summarize every incident in RMT.",
            "Summarize all incidents in RMT.",
            "List all retention policies.",
            "List every customer exception.",
            "Which customers were granted an exception to the default retention policy?",
            "Which users were granted an exception?",
        ] {
            assert!(is_aggregation_question(q), "expected aggregation: {q}");
        }
        for q in [
            "What is the default stream_idle_timeout_ms?",
            "Which region hosts the billing ledger?",
            "What is the capital of France?",
            "Who owns the on-call rotation for the scheduler team?",
            // An interrogative word inside a subordinate clause is not a second question clause.
            "What is the name of the new metric added so SRE can track when server-side streaming sessions get finalized due to hitting the time limit?",
            // Bare process / sop / steps words are not aggregation cues.
            "What is the expected turnaround time for security to approve access to a high risk internal tool role in Redwood's tool access governance process?",
            "What is the recommended liability cap language in the procurement legal triage SOP for vendor contracts?",
            // Weak-only cues removed: bare all/each/every, generic which <plural>, bare workflow.
            "What happened at the all-hands meeting for the engineering team?",
            "What does each entry in the contract conformance results ledger contain?",
            "Which items are listed in the hiring workflow document for managers?",
            "Which customers have been granted an exception to the default retention policy?",
        ] {
            assert!(!is_aggregation_question(q), "expected single-fact: {q}");
        }
        assert_eq!(question_clause_count("What is the capital of France?"), 1);
        assert_eq!(
            question_clause_count(
                "For the Proxima Bank 429 spike after priority routing rollout, what caused the throttling and what temporary policy exception did we apply, and how do we verify it is not burning the enterprise route SLOs?"
            ),
            3
        );
    }

    #[test]
    fn additive_prompt_states_the_rewrite_contract() {
        for needle in [
            "find every specific fact in the sources",
            "Keep the draft answer and its commitments unchanged",
            "Output only the final complete answer",
        ] {
            assert!(
                VERIFY_ADDITIVE_PROMPT.contains(needle),
                "missing {needle:?}"
            );
        }
    }

    #[test]
    fn supplement_prompt_states_the_additive_contract() {
        for needle in [
            "find every specific fact in the sources that answers any part of the question",
            "Never contradict, correct, replace or question anything the draft states",
            "reply with exactly: NONE",
            "each starting with '- '",
        ] {
            assert!(
                VERIFY_SUPPLEMENT_PROMPT.contains(needle),
                "missing {needle:?}"
            );
        }
    }

    #[test]
    fn merge_supplement_keeps_the_draft_and_appends_only_bullets() {
        let draft = "The limit is 10 MiB [1].";
        assert_eq!(merge_supplement(draft, "NONE"), draft);
        assert_eq!(merge_supplement(draft, " none. "), draft);
        assert_eq!(merge_supplement(draft, ""), draft);
        let reply = "Here is what I found:\n- The total limit is 50 MiB [1].\n- max_file_size is the key [2].";
        let merged = merge_supplement(draft, reply);
        assert!(merged.starts_with(draft));
        assert!(merged.contains("Additional details from the sources:"));
        assert!(merged.contains("The total limit is 50 MiB [1]."));
        assert!(!merged.contains("Here is what I found"));
        let prose = merge_supplement(draft, "The timeout is 30 s [2].");
        assert!(prose.ends_with("The timeout is 30 s [2]."));
        // A NONE first line does not discard bullets that follow it (mirrors merge_aggregate).
        let none_then_bullets = merge_supplement(draft, "NONE\n- The total limit is 50 MiB [2].");
        assert!(none_then_bullets.starts_with(draft));
        assert!(none_then_bullets.contains("Additional details from the sources:"));
        assert!(none_then_bullets.contains("- The total limit is 50 MiB [2]."));
        assert!(!none_then_bullets.contains("NONE"));
        // NONE followed by prose keeps the prose.
        let none_then_prose = merge_supplement(draft, "NONE\nThe timeout is 30 s [2].");
        assert!(none_then_prose.ends_with("The timeout is 30 s [2]."));
        assert!(!none_then_prose.contains("NONE"));
        // NONE-only replies (even several) still leave the draft unchanged.
        assert_eq!(merge_supplement(draft, "NONE\nNONE"), draft);
    }

    #[test]
    fn merge_supplement_drops_ticked_bullets_and_appends_nothing_when_all_are_ticked() {
        let draft = "The limit is 10 MiB [1].";
        // Ticked checklist bullets are not facts: drop them, keep the real bullets.
        let mixed = merge_supplement(draft, "- covered item ✓\n- The total limit is 50 MiB [1].");
        assert!(mixed.contains("- The total limit is 50 MiB [1]."));
        assert!(!mixed.contains('✓'));
        assert!(!mixed.contains("covered item"));
        // A checklist whose every bullet is ticked appends nothing at all (not the whole reply).
        let all_ticked = "- covered item ✓\n- another covered item ✔";
        assert_eq!(merge_supplement(draft, all_ticked), draft);
    }

    #[test]
    fn merge_aggregate_drops_ticked_bullets() {
        let draft = "The Platform team has 15 items [1].";
        // Ticked bullets are dropped; the Aggregate correction replaces the draft.
        let mixed = merge_aggregate(
            draft,
            "- covered item ✓\n- One more item [4].\nAggregate: 16 items [1][4].",
        );
        assert_eq!(mixed, "16 items [1][4].\n\n- One more item [4].");
        assert!(!mixed.contains('✓'));
        // Ticked bullets only (no correction) → the draft unchanged.
        assert_eq!(
            merge_aggregate(draft, "- covered item ✓\n- another ✔"),
            draft
        );
        // Ticked bullets plus a real bullet → only the real bullet is appended.
        let kept = merge_aggregate(draft, "- covered item ✓\n- Real item [4].");
        assert!(kept.starts_with(draft));
        assert!(kept.contains("- Real item [4]."));
        assert!(!kept.contains('✓'));
    }

    #[test]
    fn is_bullet_line_requires_a_real_bullet_marker() {
        assert!(is_bullet_line("- a fact"));
        assert!(is_bullet_line("* a fact"));
        assert!(is_bullet_line("• a fact"));
        assert!(is_bullet_line("-"));
        assert!(!is_bullet_line("---"));
        assert!(!is_bullet_line("-5"));
        assert!(!is_bullet_line("-- note"));
        assert!(!is_bullet_line("•fact"));
        // merge classification does not treat a horizontal rule as a bullet.
        let draft = "The limit is 10 MiB [1].";
        assert_eq!(merge_supplement(draft, "---"), draft);
        assert_eq!(merge_aggregate(draft, "---"), draft);
    }

    #[test]
    fn merge_supplement_hardens_noise_conflicts_dedupe_and_caps() {
        let draft = "The limit is 10 MiB [1].";
        // Noise artifacts are rejected: HR, table row, numbered artifact, emoji, chat reaction,
        // timestamp.
        let noise = "---\n| key | value |\n3. [4] - age: 2 working days.\n\
:hourglass_flowing_sand:\nmike: +1 to pushing full SSO to v1.\n\
[09:30] A stray line about the quota for the production workspace.\n\
- 1. numbered bullet item [1].";
        assert_eq!(merge_supplement(draft, noise), draft);
        // A bullet > 400 chars is rejected outright.
        let huge = format!("- {} [1].", "word ".repeat(100));
        assert_eq!(merge_supplement(draft, &huge), draft);
        // A 300-char bullet is capped at 240 chars (citation kept when it fits).
        let long = format!("- {} [2].", "detail ".repeat(45));
        let merged = merge_supplement(draft, &long);
        let appended = merged
            .split("Additional details from the sources:\n")
            .nth(1)
            .unwrap();
        assert!(
            appended.chars().count() <= MERGE_MAX_LINE_CHARS,
            "{appended}"
        );
        assert!(appended.trim().ends_with("[2]."), "{appended}");
        // More than 6 bullets: capped at 6.
        let many: String = (1..=9)
            .map(|n| format!("- Extra fact number {n} about the tenant {n}0 units [2].\n"))
            .collect();
        let merged = merge_supplement(draft, &many);
        assert_eq!(merged.matches("\n- ").count(), MERGE_MAX_LINES, "{merged}");
        // Near-identical bullets are deduped.
        let dup = "- The retry window is 45 seconds for the queue [2].\n\
- The retry window is 45 seconds for the queue [3].";
        let merged = merge_supplement(draft, dup);
        assert_eq!(
            merged.matches("retry window is 45 seconds").count(),
            1,
            "{merged}"
        );
        // A bullet stating a different value for a key, unit and scope the draft states is
        // rejected.
        let conflict = "- The limit is 50 MiB [2].";
        assert_eq!(merge_supplement(draft, conflict), draft);
        // A different key with the same number is not a conflict.
        let other_key = "- The retry window is 30 seconds for the queue [2].";
        assert!(merge_supplement(draft, other_key).contains("retry window is 30 seconds"));
        // Different unit/scope with the same key is not a conflict.
        let diff_unit = "- The limit is 50 uploads per minute [2].";
        assert!(
            merge_supplement(draft, diff_unit)
                .contains("- The limit is 50 uploads per minute [2].")
        );
        let code_draft = "The CLI exits with code 2 on failure [1].";
        let diff_scope = "- The CLI exits with code 0 on success [2].";
        assert!(merge_supplement(code_draft, diff_scope).contains(diff_scope));
        // Same key, unit and scope with a different value is still a conflict.
        let timeout_draft = "The default timeout is 30 seconds [1].";
        let timeout_conflict = "- The default timeout is 60 seconds [2].";
        assert_eq!(
            merge_supplement(timeout_draft, timeout_conflict),
            timeout_draft
        );
        // Valid fact lines that resemble noise artifacts are kept.
        for valid in [
            "- Run `psql | grep x | sort` to inspect the queue [2].",
            "- 09:00 UTC is the backup window [2].",
            "- (2024) The retention review runs in March [2].",
            "- 2024. The retention review runs in March [2].",
            "- total: +12% increase in traffic this quarter [2].",
        ] {
            assert!(merge_supplement(draft, valid).contains(valid), "{valid}");
        }
    }

    #[test]
    fn noise_line_keeps_valid_facts_and_rejects_chat_junk() {
        for valid in [
            "Run `psql | grep x | sort` to inspect the queue.",
            "09:00 UTC is the backup window.",
            "(2024) The retention review runs in March.",
            "2024. The retention review runs in March.",
            "total: +12% increase in traffic this quarter.",
        ] {
            assert!(!is_noise_line(valid), "valid fact rejected: {valid}");
        }
        for junk in [
            "---",
            "| key | value |",
            "| quota | 45 GiB | workspace |",
            "1. A numbered list item.",
            "2) A numbered list item.",
            "(2) A parenthesized ordinal.",
            "[09:00] The backup window starts.",
            "(09:00) The backup window starts.",
            "09:00 - The backup window starts.",
            ":hourglass_flowing_sand:",
            "mike: +1 to pushing full SSO to v1.",
            "mike: 👍",
        ] {
            assert!(is_noise_line(junk), "junk accepted: {junk}");
        }
    }

    #[test]
    fn merge_aggregate_hardens_bullets_but_keeps_aggregate_corrections() {
        let draft = "The Platform team has 15 items [1].";
        // A conflicting bullet for a key the draft states is rejected (no correction line).
        assert_eq!(
            merge_aggregate(draft, "- The Platform team has 16 items [2]."),
            draft
        );
        // An explicit Aggregate: correction is exempt from the numeric conflict rule and replaces
        // the draft.
        let corrected = merge_aggregate(draft, "Aggregate: 16 items for Platform [1][4].");
        assert_eq!(corrected, "16 items for Platform [1][4].");
        // Bullets following a correction are capped at 6 and noise is dropped.
        let many: String = std::iter::once("Aggregate: 16 items for Platform [1].".to_string())
            .chain((1..=9).map(|n| format!("- Extra item number {n} for Platform [2].")))
            .collect::<Vec<_>>()
            .join("\n");
        let merged = merge_aggregate(draft, &many);
        assert_eq!(merged.matches("\n- ").count(), MERGE_MAX_LINES, "{merged}");
        assert_eq!(merge_aggregate(draft, "---\n- | x | y |"), draft);
        // A correction bullet identical to an old-draft line is kept (the correction replaces
        // the old draft, so it is not deduped against it).
        let replaced = merge_aggregate(
            draft,
            "Aggregate: 16 items for Platform [1].\n- The Platform team has 15 items [1].",
        );
        assert!(
            replaced.contains("- The Platform team has 15 items [1]."),
            "{replaced}"
        );
    }

    #[tokio::test]
    async fn refine_additive_answer_rejects_none_and_refusal_replies() {
        let draft = "The limit is 10 MiB [1].";
        for reply in [
            "NONE",
            " none. ",
            "I'm sorry, but I cannot answer that from the provided sources.",
            "As an AI language model, I cannot verify this.",
            "I cannot find that information in the sources.",
        ] {
            let inf = fake_chat(Ok(reply), false);
            assert_eq!(
                refine_additive_answer(&inf, "q", draft, "[1] doc", 512).await,
                draft,
                "reply {reply:?} must keep the draft"
            );
        }
    }

    #[test]
    fn parse_fact_quotes_parses_json_and_rejects_malformed_replies() {
        let reply = r#"{"facts":[{"subpart":1,"source":2,"quote":"The quota is 45 GiB.","attribute":"quota"}]}"#;
        let parsed = parse_fact_quotes(reply).expect("valid json");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].subpart, 1);
        assert_eq!(parsed[0].source, 2);
        assert_eq!(parsed[0].quote, "The quota is 45 GiB.");
        assert_eq!(parsed[0].attribute, "quota");
        // Fenced JSON and a bare array are accepted; NONE is an empty list.
        let fenced = format!("```json\n{reply}\n```");
        assert_eq!(parse_fact_quotes(&fenced).unwrap().len(), 1);
        let bare = r#"[{"subpart":1,"source":1,"quote":"Q.","attribute":"a"}]"#;
        assert_eq!(parse_fact_quotes(bare).unwrap()[0].source, 1);
        assert_eq!(parse_fact_quotes("NONE").unwrap(), Vec::<FactQuote>::new());
        // Malformed shapes are rejected.
        for bad in [
            "",
            "not json",
            r#"{"facts":"nope"}"#,
            r#"{"facts":[{"subpart":"1","source":1,"quote":"Q.","attribute":"a"}]}"#,
            r#"{"facts":[{"subpart":1,"source":1,"quote":"Q."}]}"#,
            r#"{"facts":[{"subpart":1,"source":1,"attribute":"a"}]}"#,
            r#"{"facts":[1,2]}"#,
        ] {
            assert!(parse_fact_quotes(bad).is_none(), "bad reply {bad:?}");
        }
    }

    #[test]
    fn validate_fact_quotes_requires_verbatim_novel_and_dedupes() {
        let sources = vec![crate::ask_checklist::ChecklistSource {
            number: 1,
            title: Some("Guide A".to_string()),
            text: "The retention window is 30 days for the primary region. \
The export limit is 45 GiB per workspace. \
The retry ceiling is 7 attempts per job."
                .to_string(),
        }];
        let draft = "The retention window is 30 days [1].";
        let q = |subpart, source, quote: &str| FactQuote {
            subpart,
            source,
            quote: quote.to_string(),
            attribute: "quota".to_string(),
        };
        let parsed = vec![
            // Valid: verbatim, novel numeric value.
            q(1, 1, "The export limit is 45 GiB per workspace."),
            // Rejected: not a verbatim substring (altered value).
            q(1, 1, "The export limit is 50 GiB per workspace."),
            // Rejected: value already stated in the draft.
            q(
                1,
                1,
                "The retention window is 30 days for the primary region.",
            ),
            // Rejected: out-of-range source and subpart.
            q(1, 2, "The retry ceiling is 7 attempts per job."),
            q(2, 1, "The retry ceiling is 7 attempts per job."),
            q(0, 1, "The retry ceiling is 7 attempts per job."),
            // Valid, then an exact duplicate.
            q(1, 1, "The retry ceiling is 7 attempts per job."),
            q(1, 1, "The retry ceiling is 7 attempts per job."),
        ];
        let kept = validate_fact_quotes(&parsed, draft, &sources, 1);
        assert_eq!(kept.len(), 2, "{kept:?}");
        assert_eq!(kept[0].quote, "The export limit is 45 GiB per workspace.");
        assert_eq!(kept[1].quote, "The retry ceiling is 7 attempts per job.");
        let rendered = render_fact_quotes(&kept);
        assert!(rendered.starts_with("Additional details from the sources:\n"));
        assert!(rendered.contains("- The export limit is 45 GiB per workspace. [1]"));
        assert!(rendered.contains("- The retry ceiling is 7 attempts per job. [1]"));
    }

    #[test]
    fn validate_fact_quotes_caps_count_and_added_chars() {
        let text: String = (1..=10)
            .map(|i| format!("The metric{i} ceiling is {i}0 units per node."))
            .collect::<Vec<_>>()
            .join("\n");
        let sources = vec![crate::ask_checklist::ChecklistSource {
            number: 1,
            title: None,
            text,
        }];
        let parsed: Vec<FactQuote> = (1..=10)
            .map(|i| FactQuote {
                subpart: 1,
                source: 1,
                quote: format!("The metric{i} ceiling is {i}0 units per node."),
                attribute: "ceiling".to_string(),
            })
            .collect();
        let kept = validate_fact_quotes(&parsed, "A short draft.", &sources, 1);
        assert_eq!(kept.len(), FACT_QUOTES_MAX, "{kept:?}");
        // Added chars cap: long valid sentences stop once the next would exceed 1500 chars.
        let filler = "alpha ".repeat(45);
        let long_text: String = (1..=5)
            .map(|i| {
                format!(
                    "The configured {filler}limit value is {i}0 requests per minute for production tenants."
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let long_sources = vec![crate::ask_checklist::ChecklistSource {
            number: 1,
            title: None,
            text: long_text,
        }];
        let long_parsed: Vec<FactQuote> = (1..=5)
            .map(|i| FactQuote {
                subpart: 1,
                source: 1,
                quote: format!(
                    "The configured {filler}limit value is {i}0 requests per minute for production tenants."
                ),
                attribute: "limit".to_string(),
            })
            .collect();
        let kept = validate_fact_quotes(&long_parsed, "A short draft.", &long_sources, 1);
        assert!(
            (1..5).contains(&kept.len()),
            "added-chars cap limits the kept quotes: {}",
            kept.len()
        );
        let rendered = render_fact_quotes(&kept);
        assert!(
            rendered.chars().count() <= FACT_QUOTES_MAX_ADDED_CHARS,
            "rendered length {}",
            rendered.chars().count()
        );
    }

    #[tokio::test]
    async fn refine_fact_quotes_appends_validated_bullets_and_keeps_draft_otherwise() {
        let sources = vec![crate::ask_checklist::ChecklistSource {
            number: 1,
            title: Some("Guide A".to_string()),
            text: "The retention window is 30 days for the primary region. \
The export limit is 45 GiB per workspace."
                .to_string(),
        }];
        let draft = "The retention window is 30 days [1].\nShort answer: 30 days";
        let reply = r#"{"facts":[{"subpart":1,"source":1,"quote":"The export limit is 45 GiB per workspace.","attribute":"limit"}]}"#;
        let inf = fake_chat(Ok(reply), false);
        let (out, fired) =
            refine_fact_quotes_answer(&inf, "What is the retention window?", draft, &sources, 512)
                .await;
        assert!(fired, "{out}");
        assert!(out.starts_with("The retention window is 30 days [1]."));
        assert!(out.contains("Additional details from the sources:"));
        assert!(out.contains("- The export limit is 45 GiB per workspace. [1]"));
        assert!(out.ends_with("Short answer: 30 days"));
        // NONE, malformed, non-verbatim, truncated, error and timeout replies keep the draft.
        let bad_replies = [
            ("NONE", false, None),
            ("not json", false, None),
            (
                r#"{"facts":[{"subpart":1,"source":1,"quote":"The export limit is 99 GiB per workspace.","attribute":"limit"}]}"#,
                false,
                None,
            ),
            (reply, false, Some("length")),
        ];
        for (text, hang, finish) in bad_replies {
            let inf = fake_chat_with_finish(Ok(text), hang, finish);
            let (out, fired) = refine_fact_quotes_answer(
                &inf,
                "What is the retention window?",
                draft,
                &sources,
                512,
            )
            .await;
            assert_eq!(out, draft, "reply {text:?}");
            assert!(!fired, "reply {text:?}");
        }
        let err = fake_chat(Err("provider down"), false);
        let (out, fired) = refine_fact_quotes_answer(&err, "q?", draft, &sources, 512).await;
        assert_eq!(out, draft);
        assert!(!fired);
        let hang = fake_chat(Ok(reply), true);
        let (out, fired) =
            refine_fact_quotes_answer_with_timeout(&hang, "q?", draft, &sources, 512, SHORT).await;
        assert_eq!(out, draft);
        assert!(!fired);
    }

    #[test]
    fn tally_question_detector_matches_count_superlative_and_list() {
        for q in [
            "How many postmortems mention a rollback?",
            "How much capacity is left in the primary region?",
            "Count of failed jobs per region?",
            "Which team was assigned the most follow-up action items?",
            "What has the highest latency in the fleet?",
            "Who has the fewest commits this quarter?",
            "Which service has the lowest error rate?",
            "What is the largest shard?",
            "Which module uses the smallest footprint?",
            "List every customer in the pilot.",
            "List all named contacts.",
            "Name each service owner.",
            "Enumerate all matching tickets.",
        ] {
            assert!(is_tally_question(q), "expected tally: {q}");
        }
        // Tightened aggregation detector's false-positive examples stay negative, plus
        // info-not-found phrasing is excluded.
        for q in [
            "What is the default stream_idle_timeout_ms?",
            "Which region hosts the billing ledger?",
            "What is the capital of France?",
            "Who owns the on-call rotation for the scheduler team?",
            "What is the name of the new metric added so SRE can track when server-side streaming sessions get finalized due to hitting the time limit?",
            "What is the expected turnaround time for security to approve access to a high risk internal tool role in Redwood's tool access governance process?",
            "What is the recommended liability cap language in the procurement legal triage SOP for vendor contracts?",
            "What happened at the all-hands meeting for the engineering team?",
            "What does each entry in the contract conformance results ledger contain?",
            "Which items are listed in the hiring workflow document for managers?",
            "Which customers have been granted an exception to the default retention policy?",
            "How many sources do not contain a retry policy?",
            "What is the latest release note?",
        ] {
            assert!(!is_tally_question(q), "expected non-tally: {q}");
        }
        assert_eq!(
            tally_kind("How many postmortems mention a rollback?"),
            Some(TallyKind::Count)
        );
        assert_eq!(
            tally_kind("Which team was assigned the most follow-up action items?"),
            Some(TallyKind::Winner)
        );
        assert_eq!(
            tally_kind("List every customer in the pilot."),
            Some(TallyKind::List)
        );
        assert_eq!(
            tally_kind("What is the default stream_idle_timeout_ms?"),
            None
        );
    }

    #[test]
    fn parse_tally_items_parses_json_and_rejects_malformed() {
        let reply = r#"{"items":[{"source":2,"item":"Widget Alpha","qualifies":true,"quote":"Widget Alpha is approved."}]}"#;
        let parsed = parse_tally_items(reply).expect("valid json");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].source, 2);
        assert_eq!(parsed[0].item, "Widget Alpha");
        assert!(parsed[0].qualifies);
        assert_eq!(parsed[0].quote, "Widget Alpha is approved.");
        let fenced = format!("```json\n{reply}\n```");
        assert_eq!(parse_tally_items(&fenced).unwrap().len(), 1);
        let bare = r#"[{"source":1,"item":"Sample","qualifies":false,"quote":"Q."}]"#;
        assert!(!parse_tally_items(bare).unwrap()[0].qualifies);
        assert_eq!(parse_tally_items("NONE").unwrap(), Vec::<TallyItem>::new());
        for bad in [
            "",
            "not json",
            r#"{"items":[{"source":1,"item":"A","qualifies":true,"quote":"X."}"#,
            r#"{"items":"nope"}"#,
            r#"{"items":[{"source":"1","item":"A","qualifies":true,"quote":"X."}]}"#,
            r#"{"items":[{"source":1,"item":"A","qualifies":"yes","quote":"X."}]}"#,
            r#"{"items":[{"source":1,"item":"A","qualifies":true}]}"#,
            r#"{"items":[{"source":1,"qualifies":true,"quote":"X."}]}"#,
            r#"{"items":[{}, 1]}"#,
            "Widget Alpha qualifies.",
        ] {
            assert!(parse_tally_items(bad).is_none(), "bad reply {bad:?}");
        }
    }

    #[test]
    fn validate_tally_items_drops_invalid_quotes_ranges_near_misses_and_dedupes() {
        let sources = vec![
            checklist_source(
                1,
                "P1",
                "Postmortem P1 involved a rollback of the billing service.",
            ),
            checklist_source(
                2,
                "P2",
                "Postmortem P2 involved a rollback of the search service.",
            ),
        ];
        let item = |source: usize, name: &str, qualifies: bool, quote: &str| TallyItem {
            source,
            item: name.to_string(),
            qualifies,
            quote: quote.to_string(),
        };
        let parsed = vec![
            item(
                1,
                "Billing Service",
                true,
                "Postmortem P1 involved a rollback of the billing service.",
            ),
            // Near-miss: validates but qualifies=false, so dropped.
            item(
                2,
                "Planned Only",
                false,
                "Postmortem P2 involved a rollback of the search service.",
            ),
            // Non-verbatim quote (altered entity): dropped.
            item(
                1,
                "Billing Service",
                true,
                "Postmortem P1 involved a rollback of the checkout service.",
            ),
            // Out-of-range source and source 0: dropped.
            item(
                3,
                "Other",
                true,
                "Postmortem P1 involved a rollback of the billing service.",
            ),
            item(
                0,
                "Zero",
                true,
                "Postmortem P1 involved a rollback of the billing service.",
            ),
            // Quote belonging to another source: dropped.
            item(
                1,
                "Wrong Source",
                true,
                "Postmortem P2 involved a rollback of the search service.",
            ),
            // Duplicate normalised item (case/punctuation/whitespace) from the same source.
            item(
                1,
                "  billing-service! ",
                true,
                "Postmortem P1 involved a rollback of the billing service.",
            ),
            // Same item from another source: kept (source occurrence retained for frequency).
            item(
                2,
                "Billing Service",
                true,
                "Postmortem P2 involved a rollback of the search service.",
            ),
        ];
        let kept = validate_tally_items(&parsed, &sources);
        assert_eq!(kept.len(), 2, "{kept:?}");
        assert_eq!(kept[0].item, "Billing Service");
        assert_eq!(kept[0].source, 1);
        assert_eq!(kept[1].item, "Billing Service");
        assert_eq!(kept[1].source, 2);
        // Cap: at most TALLY_MAX_ITEMS valid entries.
        let text = (1..=45)
            .map(|i| format!("Item{i} is listed."))
            .collect::<Vec<_>>()
            .join(" ");
        let cap_sources = vec![checklist_source(1, "Big", &text)];
        let cap_parsed: Vec<TallyItem> = (1..=45)
            .map(|i| item(1, &format!("Item{i}"), true, &format!("Item{i} is listed.")))
            .collect();
        let capped = validate_tally_items(&cap_parsed, &cap_sources);
        assert_eq!(capped.len(), TALLY_MAX_ITEMS, "{capped:?}");
    }

    #[test]
    fn tally_count_renders_bullets_and_excludes_near_misses() {
        let sources = vec![
            checklist_source(1, "P1", "Postmortem P1 mentions a rollback."),
            checklist_source(2, "P2", "Postmortem P2 mentions a rollback."),
            checklist_source(
                3,
                "P3",
                "Postmortem P3 planned a rollback that was cancelled.",
            ),
            checklist_source(4, "P4", "Postmortem P1 was also reviewed."),
        ];
        let reply = r#"{"items":[
            {"source":1,"item":"Postmortem P1","qualifies":true,"quote":"Postmortem P1 mentions a rollback."},
            {"source":2,"item":"Postmortem P2","qualifies":true,"quote":"Postmortem P2 mentions a rollback."},
            {"source":3,"item":"Postmortem P3","qualifies":false,"quote":"Postmortem P3 planned a rollback that was cancelled."},
            {"source":4,"item":"postmortem-p1!","qualifies":true,"quote":"Postmortem P1 was also reviewed."}
        ]}"#;
        let out = merge_tally(reply, "How many postmortems mention a rollback?", &sources)
            .expect("tally verdict");
        assert_eq!(
            out,
            "2 items qualify:\n- Postmortem P1 [1, 4]\n- Postmortem P2 [2]"
        );
        // One-item singular phrasing.
        let single = r#"{"items":[{"source":1,"item":"Postmortem P1","qualifies":true,"quote":"Postmortem P1 mentions a rollback."}]}"#;
        let out = merge_tally(single, "How many postmortems mention a rollback?", &sources)
            .expect("single verdict");
        assert_eq!(out, "1 item qualifies:\n- Postmortem P1 [1]");
        // Empty and invalid replies yield no verdict, so the caller keeps the draft.
        assert!(
            merge_tally(
                "{\"items\":[]}",
                "How many postmortems mention a rollback?",
                &sources
            )
            .is_none()
        );
        assert!(
            merge_tally(
                "not json",
                "How many postmortems mention a rollback?",
                &sources
            )
            .is_none()
        );
    }

    #[test]
    fn tally_winner_uses_frequency_with_earliest_first_tie_break() {
        let sources = vec![
            checklist_source(1, "S1", "Team Beta owns the follow-up items."),
            checklist_source(2, "S2", "Team Alpha owns the follow-up items."),
            checklist_source(3, "S3", "Team Alpha owns another follow-up item."),
            checklist_source(4, "S4", "Team Beta owns another follow-up item."),
            checklist_source(5, "S5", "Team Alpha owns a further follow-up item."),
        ];
        let question = "Which team was assigned the most follow-up action items?";
        // Tie at 2 vs 2: Team Beta appeared first (source 1), so it wins deterministically.
        let tied = r#"{"items":[
            {"source":1,"item":"Team Beta","qualifies":true,"quote":"Team Beta owns the follow-up items."},
            {"source":2,"item":"Team Alpha","qualifies":true,"quote":"Team Alpha owns the follow-up items."},
            {"source":3,"item":"Team Alpha","qualifies":true,"quote":"Team Alpha owns another follow-up item."},
            {"source":4,"item":"Team Beta","qualifies":true,"quote":"Team Beta owns another follow-up item."}
        ]}"#;
        let out = merge_tally(tied, question, &sources).expect("winner verdict");
        assert!(
            out.starts_with("Team Beta (appears 2 times) [1, 4]."),
            "{out}"
        );
        assert!(
            out.contains("- Team Beta owns the follow-up items. [1]"),
            "{out}"
        );
        // Clear winner by frequency: Team Alpha appears in three sources.
        let clear = r#"{"items":[
            {"source":1,"item":"Team Beta","qualifies":true,"quote":"Team Beta owns the follow-up items."},
            {"source":2,"item":"Team Alpha","qualifies":true,"quote":"Team Alpha owns the follow-up items."},
            {"source":3,"item":"Team Alpha","qualifies":true,"quote":"Team Alpha owns another follow-up item."},
            {"source":5,"item":"team-alpha","qualifies":true,"quote":"Team Alpha owns a further follow-up item."}
        ]}"#;
        let out = merge_tally(clear, question, &sources).expect("winner verdict");
        assert!(
            out.starts_with("Team Alpha (appears 3 times) [2, 3, 5]."),
            "{out}"
        );
    }

    #[tokio::test]
    async fn refine_tally_answer_replaces_only_on_valid_tally_and_keeps_draft_otherwise() {
        let sources = vec![
            checklist_source(1, "P1", "Postmortem P1 mentions a rollback."),
            checklist_source(2, "P2", "Postmortem P2 mentions a rollback."),
        ];
        let question = "How many postmortems mention a rollback?";
        let draft = "Three postmortems mention a rollback [1].\nShort answer: three";
        let valid = r#"{"items":[
            {"source":1,"item":"Postmortem P1","qualifies":true,"quote":"Postmortem P1 mentions a rollback."},
            {"source":2,"item":"Postmortem P2","qualifies":true,"quote":"Postmortem P2 mentions a rollback."}
        ]}"#;
        let (inf, chat) = scripted_chat(&[(valid, None)]);
        let (out, fired) = refine_tally_answer(&inf, question, draft, &sources, 512).await;
        assert!(fired);
        assert_eq!(
            out,
            "2 items qualify:\n- Postmortem P1 [1]\n- Postmortem P2 [2]"
        );
        assert_eq!(*chat.seen_max_tokens.lock().unwrap(), vec![512]);
        // Non-tally question: no chat call.
        let (inf, chat) = scripted_chat(&[]);
        let (out, fired) = refine_tally_answer(
            &inf,
            "What is the default stream_idle_timeout_ms?",
            draft,
            &sources,
            512,
        )
        .await;
        assert_eq!(out, draft);
        assert!(!fired);
        assert!(chat.seen_max_tokens.lock().unwrap().is_empty());
        // NONE, malformed, non-verbatim, near-miss-only, truncated keep the draft.
        let near_miss = r#"{"items":[{"source":1,"item":"Postmortem P1","qualifies":false,"quote":"Postmortem P1 mentions a rollback."}]}"#;
        let non_verbatim = r#"{"items":[{"source":1,"item":"Postmortem P1","qualifies":true,"quote":"Postmortem P9 mentions a rollback."}]}"#;
        for (text, finish) in [
            ("NONE", None),
            ("not json", None),
            (near_miss, None),
            (non_verbatim, None),
            (valid, Some("length")),
        ] {
            let inf = fake_chat_with_finish(Ok(text), false, finish);
            let (out, fired) = refine_tally_answer(&inf, question, draft, &sources, 512).await;
            assert_eq!(out, draft, "reply {text:?}");
            assert!(!fired, "reply {text:?}");
        }
        let err = fake_chat(Err("provider down"), false);
        let (out, fired) = refine_tally_answer(&err, question, draft, &sources, 512).await;
        assert_eq!(out, draft);
        assert!(!fired);
        let hang = fake_chat(Ok(valid), true);
        let (out, fired) =
            refine_tally_answer_with_timeout(&hang, question, draft, &sources, 512, SHORT).await;
        assert_eq!(out, draft);
        assert!(!fired);
    }

    #[test]
    fn extract_claim_tokens_extracts_numbers_versions_and_identifiers() {
        let answer = "The limit is 45 GiB (12%), the latency is 2x the stream_idle_timeout_ms of 1500 ms; \
version 2.3.1 build INC-1042 released 2026-02-14 [1].";
        assert_eq!(
            extract_claim_tokens(answer),
            vec![
                "45 gib",
                "12%",
                "2x",
                "stream_idle_timeout_ms",
                "1500 ms",
                "2.3.1",
                "inc-1042",
                "2026-02-14",
            ]
        );
        // Citation markers and bare single-digit integers are skipped as noise.
        assert_eq!(
            extract_claim_tokens("There are 5 things and 2 more [1, 4] [G2]."),
            Vec::<String>::new()
        );
        // Currency and v-prefixed versions normalise.
        let normalized = extract_claim_tokens("Cost $45 per month in v2.3.1.");
        assert_eq!(normalized, vec!["45", "2.3.1"]);
        // Hyphenated uppercase IDs without digits are kept; lowercase compounds are not claims.
        assert_eq!(
            extract_claim_tokens("See PROJ-ORION and state-of-the-art."),
            vec!["proj-orion"]
        );
    }

    #[test]
    fn unsupported_claims_flags_only_absent_claims_across_multiline_sources() {
        let sources_text = "Default limit is 45 GiB per workspace.\n\
The stream_idle_timeout_ms value is 1500 ms.\n\
Release v2.3.1 shipped on 2026-02-14 for INC-1042.\n\
Retry ceiling: 7 attempts per job.";
        let grounded = "The limit is 45 GiB [1], stream_idle_timeout_ms is 1500 ms [2], \
release 2.3.1 (2026-02-14) shipped for INC-1042 [3], with 7 attempts per job [4].";
        assert_eq!(
            unsupported_claims(grounded, sources_text),
            Vec::<String>::new()
        );
        let bad = "The limit is 50 GiB [1], version 3.0.0 shipped for INC-9999 [2], \
and the cap is 5 days [3].";
        assert_eq!(
            unsupported_claims(bad, sources_text),
            vec!["50 gib", "3.0.0", "inc-9999", "5 days"]
        );
        // Single-digit bare integers are noise; a numeric token does not match inside a longer
        // number.
        assert!(unsupported_claims("There are 2 things and 1 more [1].", sources_text).is_empty());
        assert_eq!(
            unsupported_claims("The count is 14 [1].", "The count is 145 [1]."),
            vec!["14"]
        );
    }

    #[tokio::test]
    async fn refine_grounding_repair_accepts_only_valid_answers_and_keeps_draft() {
        let sources = vec![checklist_source(
            1,
            "Limits",
            "The default limit is 45 GiB per workspace.",
        )];
        let question = "What is the default limit?";
        let draft = "The default limit is 50 GiB per workspace [1].";
        let valid = "The default limit is 45 GiB per workspace [1].";
        let (inf, chat) = scripted_chat(&[(valid, None)]);
        let (out, fired) = refine_grounding_answer(&inf, question, draft, &sources, 512).await;
        assert!(fired);
        assert_eq!(out, valid);
        assert_eq!(*chat.seen_max_tokens.lock().unwrap(), vec![512]);
        // Grounded draft: no chat call.
        let (inf, chat) = scripted_chat(&[]);
        let (out, fired) = refine_grounding_answer(&inf, question, valid, &sources, 512).await;
        assert_eq!(out, valid);
        assert!(!fired);
        assert!(chat.seen_max_tokens.lock().unwrap().is_empty());
        // Refusal, abstention, missing citation, out-of-range citation, empty, NONE and
        // truncated replies keep the draft.
        for (text, finish) in [
            ("I'm sorry, I cannot help with that.", None),
            ("The sources do not contain the default limit [1].", None),
            ("The default limit is 45 GiB per workspace.", None),
            ("The default limit is 45 GiB per workspace [9].", None),
            ("", None),
            ("NONE", None),
            (valid, Some("length")),
        ] {
            let inf = fake_chat_with_finish(Ok(text), false, finish);
            let (out, fired) = refine_grounding_answer(&inf, question, draft, &sources, 512).await;
            assert_eq!(out, draft, "reply {text:?}");
            assert!(!fired, "reply {text:?}");
        }
        let err = fake_chat(Err("provider down"), false);
        let (out, fired) = refine_grounding_answer(&err, question, draft, &sources, 512).await;
        assert_eq!(out, draft);
        assert!(!fired);
        let hang = fake_chat(Ok(valid), true);
        let (out, fired) =
            refine_grounding_answer_with_timeout(&hang, question, draft, &sources, 512, SHORT)
                .await;
        assert_eq!(out, draft);
        assert!(!fired);
        // A draft whose `Short answer:` span states the unsupported value drops the span when
        // the repair is accepted; a grounded span is re-attached.
        let bad_span = format!("{draft}\nShort answer: 50 GiB");
        let ok = fake_chat(Ok(valid), false);
        let (out, fired) = refine_grounding_answer(&ok, question, &bad_span, &sources, 512).await;
        assert!(fired);
        assert_eq!(out, valid);
        let good_span = format!("{draft}\nShort answer: 45 GiB");
        let ok = fake_chat(Ok(valid), false);
        let (out, fired) = refine_grounding_answer(&ok, question, &good_span, &sources, 512).await;
        assert!(fired);
        assert_eq!(out, format!("{valid}\nShort answer: 45 GiB"));
    }

    #[test]
    fn abstention_answer_detection_matches_phrases_and_not_answers() {
        for text in [
            "The sources do not contain the latency value.",
            "It is not specified in the documents.",
            "I could not find any mention of the token.",
            "No information is available about that.",
            "That detail is not mentioned.",
            "The figure is unavailable in the provided documents.",
            "This is not stated in the sources.",
            "The answer cannot be determined.",
            "No source describes the metric.",
            "I cannot find the rotation schedule.",
        ] {
            assert!(is_abstention_answer(text), "expected abstention: {text}");
        }
        for text in [
            "The token_emit_latency_ms metric reports 42 ms [1].",
            "The default limit is 45 GiB [1].",
            "It is specified in section 2 [1].",
            "This policy does not apply to contractors [2].",
            "",
        ] {
            assert!(!is_abstention_answer(text), "expected answer: {text}");
        }
    }

    #[test]
    fn abstention_rescue_terms_matches_identifier_variants() {
        let sources = vec![
            checklist_source(
                1,
                "Metrics",
                "The token_emit_latency_ms metric reports 42 ms.\nThe renamed_endpoint serves traffic.",
            ),
            checklist_source(2, "Other", "The billing ledger uses 12 shards."),
        ];
        let terms = abstention_rescue_terms(
            "What is emit_latency_ms for the renamed endpoint?",
            &sources,
        );
        assert!(
            terms.contains(&(1, "emit_latency_ms".to_string())),
            "{terms:?}"
        );
        assert!(terms.contains(&(1, "renamed".to_string())), "{terms:?}");
        assert!(terms.contains(&(1, "endpoint".to_string())), "{terms:?}");
        assert!(terms.iter().all(|(n, _)| *n == 1), "{terms:?}");
        // Hyphen/underscore variant of a question identifier matches the source identifier.
        let hyphen_terms = abstention_rescue_terms("What is emit-latency-ms?", &sources);
        assert_eq!(hyphen_terms, vec![(1, "emit-latency-ms".to_string())]);
        // Unrelated question: no rescue terms.
        assert!(
            abstention_rescue_terms(
                "What is the warranty period for the zorblax module?",
                &sources
            )
            .is_empty()
        );
    }

    #[tokio::test]
    async fn refine_abstain_answer_rescues_only_with_valid_grounded_reply() {
        let sources = vec![checklist_source(
            1,
            "Metrics",
            "The token_emit_latency_ms metric reports 42 ms.",
        )];
        let question = "What is emit_latency_ms?";
        let draft = "The sources do not contain the value for emit_latency_ms [1].";
        let valid = "The token_emit_latency_ms metric reports 42 ms [1].";
        let (inf, chat) = scripted_chat(&[(valid, None)]);
        let (out, fired) = refine_abstain_answer(&inf, question, draft, &sources, 512).await;
        assert!(fired);
        assert_eq!(out, valid);
        assert_eq!(*chat.seen_max_tokens.lock().unwrap(), vec![512]);
        // Non-abstention draft: no chat call.
        let (inf, chat) = scripted_chat(&[]);
        let (out, fired) = refine_abstain_answer(&inf, question, valid, &sources, 512).await;
        assert_eq!(out, valid);
        assert!(!fired);
        assert!(chat.seen_max_tokens.lock().unwrap().is_empty());
        // Abstention with no rescue evidence: no chat call.
        let (inf, chat) = scripted_chat(&[]);
        let no_evidence_draft = "The sources do not contain the warranty period.";
        let (out, fired) = refine_abstain_answer(
            &inf,
            "What is the warranty period for the zorblax module?",
            no_evidence_draft,
            &sources,
            512,
        )
        .await;
        assert_eq!(out, no_evidence_draft);
        assert!(!fired);
        assert!(chat.seen_max_tokens.lock().unwrap().is_empty());
        // Invalid rescue replies keep the original abstention.
        for (text, finish) in [
            ("The sources do not contain emit_latency_ms [1].", None),
            ("I'm sorry, I cannot answer that.", None),
            ("The metric reports 42 ms.", None),
            ("The metric reports 42 ms [9].", None),
            ("", None),
            ("NONE", None),
            (valid, Some("length")),
        ] {
            let inf = fake_chat_with_finish(Ok(text), false, finish);
            let (out, fired) = refine_abstain_answer(&inf, question, draft, &sources, 512).await;
            assert_eq!(out, draft, "reply {text:?}");
            assert!(!fired, "reply {text:?}");
        }
        let err = fake_chat(Err("provider down"), false);
        let (out, fired) = refine_abstain_answer(&err, question, draft, &sources, 512).await;
        assert_eq!(out, draft);
        assert!(!fired);
        let hang = fake_chat(Ok(valid), true);
        let (out, fired) =
            refine_abstain_answer_with_timeout(&hang, question, draft, &sources, 512, SHORT).await;
        assert_eq!(out, draft);
        assert!(!fired);
    }

    #[test]
    fn citation_numbers_and_preserve_draft_citations() {
        assert_eq!(
            citation_numbers("a [1] b [2, 5] c [1] [x] [3]"),
            vec![1, 2, 5, 3]
        );
        assert_eq!(citation_numbers("no markers"), Vec::<usize>::new());
        let draft = "The limit is 10 MiB [1] and the cap is 50 MiB [2].";
        // The rewrite keeps every draft citation: unchanged.
        assert_eq!(
            preserve_draft_citations(draft, "The limit is 10 MiB [1] and the cap is 50 MiB [2]."),
            "The limit is 10 MiB [1] and the cap is 50 MiB [2]."
        );
        // The rewrite drops [2]: it is re-attached.
        let kept = preserve_draft_citations(draft, "The limit is 10 MiB [1].");
        assert!(kept.starts_with("The limit is 10 MiB [1]."));
        assert!(kept.ends_with("\n\nAlso cited: [2]"));
        // A rewrite that cites a new source keeps it and re-attaches only the dropped draft one.
        let new_src = preserve_draft_citations(draft, "The limit is 10 MiB [1] and the cap [7].");
        assert!(new_src.contains("[7]"));
        assert!(new_src.ends_with("\n\nAlso cited: [2]"));
    }

    /// A chat provider for the verify-pass tests: returns a fixed reply, an error, or hangs,
    /// with a configurable `finish_reason`.
    struct FakeChat {
        reply: std::result::Result<String, String>,
        hang: bool,
        finish: Option<String>,
    }

    impl crate::inference::Chat for FakeChat {
        fn complete<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _max_tokens: u32,
            _routed: Option<&'a crate::clients::chat::RouterIdentity>,
        ) -> crate::routing::BoxFut<'a, Result<String>> {
            let reply = self.reply.clone();
            let hang = self.hang;
            Box::pin(async move {
                if hang {
                    std::future::pending::<()>().await;
                }
                reply.map_err(|message| StrataError::Upstream {
                    service: "chat",
                    message,
                })
            })
        }

        fn complete_outcome<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _max_tokens: u32,
            _routed: Option<&'a crate::clients::chat::RouterIdentity>,
        ) -> crate::routing::BoxFut<'a, Result<crate::clients::chat::ChatReply>> {
            let reply = self.reply.clone();
            let hang = self.hang;
            let finish = self.finish.clone();
            Box::pin(async move {
                if hang {
                    std::future::pending::<()>().await;
                }
                let text = reply.map_err(|message| StrataError::Upstream {
                    service: "chat",
                    message,
                })?;
                Ok(crate::clients::chat::ChatReply {
                    text,
                    finish_reason: finish,
                })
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

    fn fake_chat_with_finish(
        reply: std::result::Result<&str, &str>,
        hang: bool,
        finish: Option<&str>,
    ) -> InferenceHandle {
        InferenceHandle::fake().with_chat(std::sync::Arc::new(FakeChat {
            reply: reply.map(|s| s.to_string()).map_err(|s| s.to_string()),
            hang,
            finish: finish.map(str::to_string),
        }))
    }

    fn fake_chat(reply: std::result::Result<&str, &str>, hang: bool) -> InferenceHandle {
        fake_chat_with_finish(reply, hang, None)
    }

    /// A chat provider returning a scripted sequence of `(text, finish_reason)` replies and
    /// recording the `max_tokens` of every call (for the truncation/continuation tests).
    struct ScriptedChat {
        replies: std::sync::Mutex<std::collections::VecDeque<(String, Option<String>)>>,
        seen_max_tokens: std::sync::Mutex<Vec<u32>>,
        seen_messages: std::sync::Mutex<Vec<Vec<ChatMessage>>>,
    }

    impl crate::inference::Chat for ScriptedChat {
        fn complete<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _max_tokens: u32,
            _routed: Option<&'a crate::clients::chat::RouterIdentity>,
        ) -> crate::routing::BoxFut<'a, Result<String>> {
            Box::pin(async move { Err(StrataError::Model("complete is not scripted".to_string())) })
        }

        fn complete_outcome<'a>(
            &'a self,
            messages: &'a [ChatMessage],
            max_tokens: u32,
            _routed: Option<&'a crate::clients::chat::RouterIdentity>,
        ) -> crate::routing::BoxFut<'a, Result<crate::clients::chat::ChatReply>> {
            self.seen_max_tokens.lock().unwrap().push(max_tokens);
            self.seen_messages.lock().unwrap().push(messages.to_vec());
            let reply = self.replies.lock().unwrap().pop_front();
            Box::pin(async move {
                let (text, finish_reason) =
                    reply.ok_or_else(|| StrataError::Model("script exhausted".to_string()))?;
                Ok(crate::clients::chat::ChatReply {
                    text,
                    finish_reason,
                })
            })
        }

        fn complete_stream<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _max_tokens: u32,
            _routed: Option<&'a crate::clients::chat::RouterIdentity>,
            _on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
        ) -> crate::routing::BoxFut<'a, Result<String>> {
            Box::pin(async move {
                Err(StrataError::Model(
                    "complete_stream is not scripted".to_string(),
                ))
            })
        }

        fn health(&self) -> crate::routing::BoxFut<'_, Result<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    fn scripted_chat(
        replies: &[(&str, Option<&str>)],
    ) -> (InferenceHandle, std::sync::Arc<ScriptedChat>) {
        let chat = std::sync::Arc::new(ScriptedChat {
            replies: std::sync::Mutex::new(
                replies
                    .iter()
                    .map(|reply| (reply.0.to_string(), reply.1.map(str::to_string)))
                    .collect(),
            ),
            seen_max_tokens: std::sync::Mutex::new(Vec::new()),
            seen_messages: std::sync::Mutex::new(Vec::new()),
        });
        let inf = InferenceHandle::fake().with_chat(chat.clone());
        (inf, chat)
    }

    const SHORT: std::time::Duration = std::time::Duration::from_millis(50);

    #[tokio::test]
    async fn refine_supplement_answer_appends_and_reattaches_the_short_answer_span() {
        let inf = fake_chat(Ok("- The total limit is 50 MiB [2]."), false);
        let draft = "The limit is 10 MiB [1].\nShort answer: 10 MiB [1]";
        let out = refine_supplement_answer(&inf, "What is the limit?", draft, "[1] doc", 512).await;
        assert!(out.starts_with("The limit is 10 MiB [1]."));
        assert!(out.contains("Additional details from the sources:"));
        assert!(out.contains("- The total limit is 50 MiB [2]."));
        // `split_short_answer` strips citation markers from the span, so the re-attached line
        // carries the cleaned span (no [1]).
        assert!(out.ends_with("Short answer: 10 MiB"));
        // A NONE reply keeps the draft verbatim (including its Short answer line).
        let none = fake_chat(Ok("NONE"), false);
        let kept = refine_supplement_answer(&none, "q", draft, "[1] doc", 512).await;
        assert_eq!(kept, draft);
    }

    #[tokio::test]
    async fn refine_supplement_answer_keeps_the_draft_on_error_and_timeout() {
        let draft = "The limit is 10 MiB [1].";
        let err = fake_chat(Err("retryable: status 503"), false);
        assert_eq!(
            refine_supplement_answer(&err, "q", draft, "[1] doc", 512).await,
            draft
        );
        let hang = fake_chat(Ok("- never seen [1]"), true);
        assert_eq!(
            refine_supplement_answer_with_timeout(&hang, "q", draft, "[1] doc", 512, SHORT).await,
            draft
        );
    }

    #[tokio::test]
    async fn refine_additive_answer_rewrites_preserves_draft_citations_and_span() {
        let inf = fake_chat(Ok("The limit is 10 MiB [1], the cap 50 MiB [2]."), false);
        let draft = "The limit is 10 MiB [1] and the cap is 50 MiB [2].\nShort answer: 10 MiB";
        let out = refine_additive_answer(&inf, "q", draft, "[1] doc [2] doc", 512).await;
        assert!(out.starts_with("The limit is 10 MiB [1], the cap 50 MiB [2]."));
        assert!(out.ends_with("Short answer: 10 MiB"));
        // A rewrite that drops the draft's [2] re-attaches it.
        let drop = fake_chat(Ok("The limit is 10 MiB [1]."), false);
        let out = refine_additive_answer(&drop, "q", draft, "[1] doc [2] doc", 512).await;
        assert!(out.ends_with("\n\nAlso cited: [2]\nShort answer: 10 MiB"));
        // The re-attached citation survives extract_citations with the prompt's documents.
        let doc = |n: usize| AskDocument {
            number: n,
            document_id: Uuid::now_v7(),
            store_path: Vec::new(),
            layer: Layer::Tenant,
            pack: None,
            source: String::new(),
            title: Some(format!("doc {n}")),
            page_start: None,
            page_end: None,
            chunk_ids: vec![Uuid::now_v7()],
        };
        let documents = vec![doc(1), doc(2)];
        let body = split_short_answer(&out).0;
        assert_eq!(extract_citations(&body, &documents).len(), 2);
    }

    #[tokio::test]
    async fn refine_additive_answer_keeps_the_draft_on_error_and_timeout() {
        let draft = "The limit is 10 MiB [1].";
        let err = fake_chat(Err("retryable: status 503"), false);
        assert_eq!(
            refine_additive_answer(&err, "q", draft, "[1] doc", 512).await,
            draft
        );
        let hang = fake_chat(Ok("never seen [1]"), true);
        assert_eq!(
            refine_additive_answer_with_timeout(&hang, "q", draft, "[1] doc", 512, SHORT).await,
            draft
        );
        // A blank reply keeps the draft.
        let blank = fake_chat(Ok("   "), false);
        assert_eq!(
            refine_additive_answer(&blank, "q", draft, "[1] doc", 512).await,
            draft
        );
        // A truncated reply (finish_reason == "length") keeps the draft.
        let trunc = fake_chat_with_finish(Ok("The limit is 10 MiB [1]."), false, Some("length"));
        assert_eq!(
            refine_additive_answer(&trunc, "q", draft, "[1] doc", 512).await,
            draft
        );
    }

    #[tokio::test]
    async fn refine_aggregate_answer_applies_the_correction_and_keeps_the_draft_on_error_and_timeout()
     {
        let inf = fake_chat(
            Ok("- One more item [4].\nAggregate: 16 items for Platform [1][4]."),
            false,
        );
        let draft = "The Platform team has 15 items [1].\nShort answer: Platform";
        let out = refine_aggregate_answer(&inf, "which team?", draft, "[1] doc", 512).await;
        // The correction replaces the draft, its `Aggregate:` label is stripped, and the draft's
        // stale Short answer span is dropped.
        assert!(out.starts_with("16 items for Platform [1][4]."));
        assert!(out.contains("- One more item [4]."));
        assert!(!out.contains("15 items"));
        assert!(!out.contains("Short answer:"));
        // Bullets only: appended to the draft and the Short answer span is re-attached.
        let bullets = fake_chat(Ok("- One more item [4]."), false);
        let appended = refine_aggregate_answer(&bullets, "q", draft, "[1] doc", 512).await;
        assert!(appended.starts_with("The Platform team has 15 items [1]."));
        assert!(appended.contains("Additional items from the sources:"));
        assert!(appended.ends_with("Short answer: Platform"));
        // An Unavailable note leads the answer and the span is kept.
        let unavailable = fake_chat(Ok("Unavailable: the sources do not state the rate."), false);
        let led = refine_aggregate_answer(&unavailable, "q", draft, "[1] doc", 512).await;
        assert!(led.starts_with("Unavailable: the sources do not state the rate.\n\n"));
        assert!(led.ends_with("Short answer: Platform"));
        // A correction that omits a draft [n] re-attaches it (the citation list keeps the draft's
        // document: cited-docs-only recall).
        let draft_two = "The Platform team has 15 items [1] and 16 follow-ups [2].";
        let partial = fake_chat(Ok("Aggregate: 16 items for Platform [1]."), false);
        let corrected = refine_aggregate_answer(&partial, "q", draft_two, "[1] doc", 512).await;
        assert_eq!(corrected, "16 items for Platform [1].\n\nAlso cited: [2]");
        let doc = |n: usize| AskDocument {
            number: n,
            document_id: Uuid::now_v7(),
            store_path: Vec::new(),
            layer: Layer::Tenant,
            pack: None,
            source: String::new(),
            title: Some(format!("doc {n}")),
            page_start: None,
            page_end: None,
            chunk_ids: vec![Uuid::now_v7()],
        };
        let documents = vec![doc(1), doc(2)];
        assert_eq!(extract_citations(&corrected, &documents).len(), 2);
        let err = fake_chat(Err("retryable: status 503"), false);
        assert_eq!(
            refine_aggregate_answer(&err, "q", draft, "[1] doc", 512).await,
            draft
        );
        let hang = fake_chat(Ok("- never seen [1]"), true);
        assert_eq!(
            refine_aggregate_answer_with_timeout(&hang, "q", draft, "[1] doc", 512, SHORT).await,
            draft
        );
    }

    #[test]
    fn extraction_prompt_prefers_the_sources_full_form() {
        for needle in [
            "copied verbatim from the sources",
            "find the exact phrase for it in the SOURCES and copy that phrase",
            "Mirelle Danika Thorne, not Miri Thorne",
            "which province -> Verdan",
            "output Northwind Railway Company, not Northwind Railway Company (NRC)",
            "output 9 hectares, not nearly 9 hectares",
        ] {
            assert!(
                SHORT_ANSWER_EXTRACT_PROMPT.contains(needle),
                "missing {needle:?}"
            );
        }
    }

    // --- F2: fair-share document expansion ---

    #[test]
    fn overlap_suffix_prefix_len_finds_the_longest_shared_boundary() {
        let shared = "four five six xeven eight"; // 25 chars
        let prev = format!("one two three {shared}");
        let next = format!("{shared} nine ten");
        let k = overlap_suffix_prefix_len(&prev, &next);
        assert_eq!(&next[..k], shared);
        assert_eq!(&next[k..], " nine ten");
        // Short overlaps (< 20 chars) are ignored.
        assert_eq!(
            overlap_suffix_prefix_len("ends with ABCDEFGHIJ", "ABCDEFGHIJ next"),
            0
        );
        // No overlap at all.
        assert_eq!(overlap_suffix_prefix_len("aaaa", "bbbb"), 0);
        // The next chunk repeats the whole previous chunk.
        let full = "x".repeat(25);
        assert_eq!(overlap_suffix_prefix_len(&full, &full), full.len());
        // Unicode text: the returned length is a char boundary of `next`.
        let uni = "héllo wörld — èté automne hiver printemps";
        let prev = format!("prefix {uni}");
        let next = format!("{uni} suffix");
        let k = overlap_suffix_prefix_len(&prev, &next);
        assert_eq!(&next[..k], uni);
    }

    #[test]
    fn source_block_fair_mode_marks_partial_documents_and_strips_overlap() {
        let doc = Uuid::now_v7();
        let shared = "shared boundary phrase here ok"; // 29 chars
        let first = format!("alpha first passage {shared}");
        let second = format!("{shared} and the tail of the second passage");
        let a = chunk_of(doc, &first, 0, &["library"]);
        let b = chunk_of(doc, &second, 1, &["library"]);
        let rs = vec![a, b];
        let totals: HashMap<Uuid, usize> = [(doc, 3)].into_iter().collect();
        // Off: byte-identical to the historical block, no marker, overlap repeated.
        let off = source_block_ex(&rs, Some(&totals), false);
        assert_eq!(off, source_block(&rs));
        assert!(!off.contains("partial"));
        assert_eq!(off.matches(shared).count(), 2);
        // On: partial marker and the shared boundary text appears once.
        let fair = source_block_ex(&rs, Some(&totals), true);
        assert!(
            fair.contains("library · src · partial (2 of 3 passages; not the whole document)"),
            "{fair}"
        );
        assert_eq!(fair.matches(shared).count(), 1);
        assert!(fair.contains("and the tail of the second passage"));
        // A complete document (included == total) gets no marker.
        let complete: HashMap<Uuid, usize> = [(doc, 2)].into_iter().collect();
        assert!(!source_block_ex(&rs, Some(&complete), true).contains("partial"));
    }

    fn chunk_text(doc: Uuid, ord: i32, text: &str) -> crate::db::search::ChunkText {
        crate::db::search::ChunkText {
            chunk_id: Uuid::now_v7(),
            document_id: doc,
            store_id: Uuid::now_v7(),
            owner: Uuid::now_v7(),
            ord,
            text: text.to_string(),
            page_start: None,
            page_end: None,
            source: "src".to_string(),
            title: None,
            source_id: None,
            source_run: None,
            metadata: serde_json::Map::new(),
            topic_keys: Vec::new(),
        }
    }

    /// 3 documents: ranked ord 0 (100 chars) and 9 unranked chunks of 1,000 chars each.
    fn fair_fixture() -> (
        Vec<Uuid>,
        HashSet<(Uuid, i32)>,
        Vec<crate::db::search::ChunkText>,
    ) {
        let docs: Vec<Uuid> = (0..3).map(|_| Uuid::now_v7()).collect();
        let mut ranked = HashSet::new();
        let mut fetched = Vec::new();
        for &doc in &docs {
            ranked.insert((doc, 0));
            for ord in 0..10 {
                let len = if ord == 0 { 100 } else { 1_000 };
                fetched.push(chunk_text(doc, ord, &"x".repeat(len)));
            }
        }
        (docs, ranked, fetched)
    }

    #[test]
    fn allocate_extra_chunks_fair_share_precedes_the_rank_one_surplus() {
        let (docs, ranked, fetched) = fair_fixture();
        // cap 10,300 = 300 ranked chars + 10,000 expansion budget: share = 3,333 per document,
        // so pass 1 adds 3 chunks to every document (9,000) and pass 2 gives the 1,000 left to
        // rank 1.
        let (added, totals) = allocate_extra_chunks(&docs, 300, &ranked, fetched, 10_300, true);
        for &doc in &docs {
            assert_eq!(totals[&doc], 10);
        }
        let count = |doc: Uuid| added.iter().filter(|c| c.document_id == doc).count();
        assert_eq!(count(docs[0]), 4);
        assert_eq!(count(docs[1]), 3);
        assert_eq!(count(docs[2]), 3);
        let total_chars: usize = 300 + added.iter().map(|c| c.text.chars().count()).sum::<usize>();
        assert!(total_chars <= 10_300, "global cap respected: {total_chars}");
        // The surplus chunk is added in pass 2, after every document got its share.
        let last = added.last().unwrap();
        assert_eq!(last.document_id, docs[0]);
        assert_eq!(last.ord, 4);
    }

    #[test]
    fn allocate_extra_chunks_without_fair_fills_rank_one_first() {
        let (docs, ranked, fetched) = fair_fixture();
        let (added, totals) = allocate_extra_chunks(&docs, 300, &ranked, fetched, 10_300, false);
        for &doc in &docs {
            assert_eq!(totals[&doc], 10);
        }
        let count = |doc: Uuid| added.iter().filter(|c| c.document_id == doc).count();
        // Historical rank-ordered allocation: rank 1 takes its 9 chunks, rank 2 only one, rank 3
        // none.
        assert_eq!(count(docs[0]), 9);
        assert_eq!(count(docs[1]), 1);
        assert_eq!(count(docs[2]), 0);
        let total_chars: usize = 300 + added.iter().map(|c| c.text.chars().count()).sum::<usize>();
        assert_eq!(total_chars, 10_300);
    }

    #[test]
    fn allocate_extra_chunks_fair_small_budget_shares_before_rank_one() {
        // 3 documents, 400-char extra chunks, remaining budget 1,600 < 3 * 1,000 floor.
        // Without dropping the floor the share would be 1,000: rank 1 and rank 2 would take
        // two chunks each (1,600) and rank 3 would get none. With the equal share (533) each
        // document takes one chunk first, then rank 1 takes the surplus chunk.
        let docs: Vec<Uuid> = (0..3).map(|_| Uuid::now_v7()).collect();
        let mut ranked = HashSet::new();
        let mut fetched = Vec::new();
        for &doc in &docs {
            ranked.insert((doc, 0));
            for ord in 0..5 {
                fetched.push(chunk_text(doc, ord, &"x".repeat(400)));
            }
        }
        let (added, totals) = allocate_extra_chunks(&docs, 1_200, &ranked, fetched, 2_800, true);
        for &doc in &docs {
            assert_eq!(totals[&doc], 5);
        }
        let count = |doc: Uuid| added.iter().filter(|c| c.document_id == doc).count();
        assert_eq!(count(docs[0]), 2, "rank 1 gets the surplus chunk");
        assert_eq!(count(docs[1]), 1);
        assert_eq!(count(docs[2]), 1, "the last document is not starved");
        let added_chars: usize = added.iter().map(|c| c.text.chars().count()).sum();
        assert_eq!(added_chars, 1_600);
    }

    #[test]
    fn fair_expansion_prompt_is_byte_identical_when_off() {
        let rs = vec![result("quantum photons", &["library", "physics"])];
        let mut totals = HashMap::new();
        totals.insert(rs[0].document_id, 7);
        let plain = build_prompt_mode(AnswerMode::Synthesis, "q?", &rs, None);
        let off =
            build_prompt_mode_ex(AnswerMode::Synthesis, "q?", &rs, None, Some(&totals), false);
        assert_eq!(plain[0].role, off[0].role);
        assert_eq!(plain[0].content, off[0].content);
        assert_eq!(plain[1].role, off[1].role);
        assert_eq!(plain[1].content, off[1].content);
        let fair =
            build_prompt_mode_ex(AnswerMode::Synthesis, "q?", &rs, None, Some(&totals), true);
        assert!(
            fair[1]
                .content
                .contains("partial (1 of 7 passages; not the whole document)")
        );
        assert_eq!(
            fair[0].content, plain[0].content,
            "the system prompt is unchanged in fair mode"
        );
    }

    // --- F4: finish_reason / truncation / verify budget ---

    #[tokio::test]
    async fn verify_passes_reject_a_truncated_reply_and_keep_the_draft() {
        let draft = "The limit is 10 MiB [1].";
        let trunc = fake_chat_with_finish(
            Ok("- The total limit is 50 MiB [2]."),
            false,
            Some("length"),
        );
        assert_eq!(
            refine_supplement_answer(&trunc, "q", draft, "[1] doc", 512).await,
            draft
        );
        let trunc = fake_chat_with_finish(
            Ok("The limit is 10 MiB [1], the cap 50 MiB [2]."),
            false,
            Some("length"),
        );
        assert_eq!(
            refine_additive_answer(&trunc, "q", draft, "[1] doc [2] doc", 512).await,
            draft
        );
        let trunc = fake_chat_with_finish(
            Ok("Aggregate: 16 items for Platform [1]."),
            false,
            Some("length"),
        );
        assert_eq!(
            refine_aggregate_answer(&trunc, "which team?", draft, "[1] doc", 512).await,
            draft
        );
        // A stop finish_reason applies the reply as before.
        let stop =
            fake_chat_with_finish(Ok("- The total limit is 50 MiB [2]."), false, Some("stop"));
        assert!(
            refine_supplement_answer(&stop, "q", draft, "[1] doc", 512)
                .await
                .contains("The total limit is 50 MiB [2].")
        );
    }

    #[test]
    fn verify_max_tokens_floors_at_4096_and_caps_at_max_answer_tokens() {
        assert_eq!(verify_max_tokens(512), 4096);
        assert_eq!(verify_max_tokens(2048), 4096);
        assert_eq!(verify_max_tokens(4096), 4096);
        assert_eq!(verify_max_tokens(7000), 7000);
        assert_eq!(verify_max_tokens(MAX_ANSWER_TOKENS), MAX_ANSWER_TOKENS);
    }

    fn chat_messages() -> Vec<ChatMessage> {
        vec![ChatMessage::new("user", "q")]
    }

    #[tokio::test]
    async fn generate_answer_continues_a_truncated_reply_when_enabled() {
        let messages = chat_messages();
        let (inf, chat) = scripted_chat(&[
            ("cut off mid", Some("length")),
            ("the complete longer answer", Some("stop")),
        ]);
        let out = generate_answer(&inf, &messages, 2048, true).await.unwrap();
        assert_eq!(out.text, "the complete longer answer");
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
        assert_eq!(
            *chat.seen_max_tokens.lock().unwrap(),
            vec![2048, MAX_ANSWER_TOKENS]
        );
        // Disabled: no retry, the first (truncated) reply stands.
        let (inf, chat) = scripted_chat(&[("cut off mid", Some("length"))]);
        let out = generate_answer(&inf, &messages, 2048, false).await.unwrap();
        assert_eq!(out.text, "cut off mid");
        assert_eq!(out.finish_reason.as_deref(), Some("length"));
        assert_eq!(*chat.seen_max_tokens.lock().unwrap(), vec![2048]);
        // Both truncated: the longer text is kept.
        let (inf, _) = scripted_chat(&[
            ("short", Some("length")),
            ("a longer second reply", Some("length")),
        ]);
        let out = generate_answer(&inf, &messages, 2048, true).await.unwrap();
        assert_eq!(out.text, "a longer second reply");
        assert_eq!(out.finish_reason.as_deref(), Some("length"));
        // Both truncated and the retry is shorter: the first reply stands.
        let (inf, _) = scripted_chat(&[
            ("a longer first reply", Some("length")),
            ("short", Some("length")),
        ]);
        let out = generate_answer(&inf, &messages, 2048, true).await.unwrap();
        assert_eq!(out.text, "a longer first reply");
        // Already at MAX_ANSWER_TOKENS: no retry.
        let (inf, chat) = scripted_chat(&[("cut off", Some("length"))]);
        let out = generate_answer(&inf, &messages, MAX_ANSWER_TOKENS, true)
            .await
            .unwrap();
        assert_eq!(out.text, "cut off");
        assert_eq!(
            *chat.seen_max_tokens.lock().unwrap(),
            vec![MAX_ANSWER_TOKENS]
        );
        // A failed retry keeps the first reply (fail-soft).
        let (inf, _) = scripted_chat(&[("first reply", Some("length"))]);
        let out = generate_answer(&inf, &messages, 2048, true).await.unwrap();
        assert_eq!(out.text, "first reply");
        assert_eq!(out.finish_reason.as_deref(), Some("length"));
    }

    fn prepared_for_finish(answer_mode: AnswerMode, documents: Vec<AskDocument>) -> PreparedAsk {
        PreparedAsk {
            inf: InferenceHandle::fake(),
            messages: Vec::new(),
            max_tokens: 100,
            documents,
            resp: QueryResponse {
                results: Vec::new(),
                routing: RoutingInfo {
                    mode_used: None,
                    leaves: Vec::new(),
                    laya_consulted: false,
                    laya_fallback: None,
                    summary_hits: Vec::new(),
                    bridge: Vec::new(),
                },
                timings_ms: Timings::default(),
                providers: StageProviders::default(),
                timings_by_model: Vec::new(),
                expansion: None,
                degraded: Vec::new(),
                trace: None,
            },
            strategy: scaffold::Strategy::Single,
            scaffold: None,
            question: "q".to_string(),
            instructions: None,
            query: QueryRequest::new("q"),
            expand_documents: false,
            answer_mode,
            chunk_totals: HashMap::new(),
            match_lines: HashMap::new(),
            source_match: None,
            agg_retrieval: None,
            funnel: None,
        }
    }

    #[test]
    fn finish_ask_reports_finish_reason_answer_mode_verify_and_short_answer_citations() {
        let doc = |n: usize, chunk: Uuid| AskDocument {
            number: n,
            document_id: Uuid::now_v7(),
            store_path: Vec::new(),
            layer: Layer::Tenant,
            pack: None,
            source: String::new(),
            title: Some(format!("doc {n}")),
            page_start: None,
            page_end: None,
            chunk_ids: vec![chunk],
        };
        let (c1, c2) = (Uuid::now_v7(), Uuid::now_v7());
        let prepared = prepared_for_finish(AnswerMode::Synthesis, vec![doc(1, c1), doc(2, c2)]);
        let resp = Engine::finish_ask(
            prepared,
            "The answer is five [1].\nShort answer: five [2]".to_string(),
            12,
            Some("length".to_string()),
            "supplement",
            None,
        );
        assert_eq!(resp.finish_reason.as_deref(), Some("length"));
        assert_eq!(resp.answer_mode, "synthesis");
        assert_eq!(resp.verify, "supplement");
        assert_eq!(resp.short_answer.as_deref(), Some("five"));
        // The citation written only in the `Short answer:` line is counted too.
        assert_eq!(resp.citations, vec![c1, c2]);
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["finish_reason"], "length");
        assert_eq!(json["answer_mode"], "synthesis");
        assert_eq!(json["verify"], "supplement");
        assert!(json.get("source_match").is_none(), "{json}");
        // Source-match info is serialized additively when present.
        let mut prepared = prepared_for_finish(AnswerMode::Synthesis, Vec::new());
        prepared.source_match = Some(SourceMatchInfo {
            mode: "rank".to_string(),
            matched: vec![2, 5],
        });
        let resp = Engine::finish_ask(prepared, "answer".to_string(), 1, None, "off", None);
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["source_match"]["mode"], "rank");
        assert_eq!(json["source_match"]["matched"], serde_json::json!([2, 5]));
        // No finish_reason: the field is omitted from the response JSON.
        let prepared = prepared_for_finish(AnswerMode::Legacy, Vec::new());
        let resp = Engine::finish_ask(prepared, "answer".to_string(), 1, None, "off", None);
        assert_eq!(resp.answer_mode, "legacy");
        let json = serde_json::to_value(&resp).unwrap();
        assert!(json.get("finish_reason").is_none(), "{json}");
        // Off / not-run: the checklist fields are absent (additive, byte-identical JSON).
        assert!(json.get("checklist").is_none(), "{json}");
        assert!(json.get("checklist_fired").is_none(), "{json}");
        // Checklist ran: mode and fired are reported additively.
        let prepared = prepared_for_finish(AnswerMode::Synthesis, Vec::new());
        let resp = Engine::finish_ask(
            prepared,
            "answer".to_string(),
            1,
            None,
            "off",
            Some(("quotes", true)),
        );
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["checklist"], "quotes");
        assert_eq!(json["checklist_fired"], true);
    }

    // --- F9: fail-soft document expansion ---

    #[tokio::test]
    async fn expansion_failure_keeps_the_ranked_sources() {
        let cfg = crate::config::Config::from_map(&std::collections::HashMap::new()).unwrap();
        // A lazy pool to an unreachable port: acquiring a connection fails in expansion.
        let pool = sqlx::postgres::PgPoolOptions::new()
            .max_connections(1)
            .acquire_timeout(std::time::Duration::from_millis(200))
            .connect_lazy("postgres://strata_rag:strata_rag@127.0.0.1:1/strata_rag")
            .expect("lazy pool");
        let engine = Engine::new(
            pool,
            InferenceHandle::fake(),
            std::sync::Arc::new(crate::text::WhitespaceCounter),
            cfg,
        );
        let tenant = Tenant::parse("0195f48b-d000-7000-8000-000000000001").unwrap();
        let rs = vec![result("ranked chunk text", &["library"])];
        let (kept, totals) = engine.expand_documents_or_keep(tenant, &rs).await;
        assert_eq!(kept.len(), 1, "ranked sources kept on expansion failure");
        assert_eq!(kept[0].chunk_id, rs[0].chunk_id);
        assert_eq!(kept[0].text, "ranked chunk text");
        assert!(totals.is_empty());
    }

    // --- M1: source-match commitment + M3: single-fact document cap ---

    fn layout(results: &[QueryResult]) -> Vec<(Uuid, Uuid, i32, String)> {
        results
            .iter()
            .map(|r| (r.document_id, r.chunk_id, r.ord, r.text.clone()))
            .collect()
    }

    #[test]
    fn ask_source_match_parses_the_modes() {
        assert_eq!(AskSourceMatch::parse(None).unwrap(), AskSourceMatch::Off);
        assert_eq!(
            AskSourceMatch::parse(Some("off")).unwrap(),
            AskSourceMatch::Off
        );
        assert_eq!(
            AskSourceMatch::parse(Some("false")).unwrap(),
            AskSourceMatch::Off
        );
        assert_eq!(
            AskSourceMatch::parse(Some("rank")).unwrap(),
            AskSourceMatch::Rank
        );
        assert_eq!(
            AskSourceMatch::parse(Some("select")).unwrap(),
            AskSourceMatch::Select
        );
        assert!(AskSourceMatch::parse(Some("maybe")).is_err());
        assert_eq!(AskSourceMatch::Off.as_str(), "off");
        assert_eq!(AskSourceMatch::Rank.as_str(), "rank");
        assert_eq!(AskSourceMatch::Select.as_str(), "select");
    }

    #[test]
    fn source_match_prompt_states_the_json_contract() {
        for needle in [
            "strict JSON only",
            "\"match\"",
            "\"reason\"",
            "source numbers",
            "empty list when none match",
        ] {
            assert!(SOURCE_MATCH_PROMPT.contains(needle), "missing {needle:?}");
        }
        assert!(!SOURCE_MATCH_PROMPT.contains("relevance order"));
    }

    #[test]
    fn parse_source_match_accepts_json_fences_bare_lists_and_rejects_bad_replies() {
        assert_eq!(
            parse_source_match("{\"match\":[2,4],\"reason\":\"same entity\"}", 5),
            Some(vec![2, 4])
        );
        assert_eq!(
            parse_source_match("```json\n{\"match\":[1],\"reason\":\"ok\"}\n```", 3),
            Some(vec![1])
        );
        assert_eq!(
            parse_source_match("```\n{\"match\":[3]}\n```", 3),
            Some(vec![3])
        );
        assert_eq!(parse_source_match("[1, 3]", 3), Some(vec![1, 3]));
        assert_eq!(parse_source_match("{\"match\":[]}", 3), Some(vec![]));
        for bad in [
            "",
            "   ",
            "Sources 2 and 3 match.",
            "The match is [1] because it names the same entity.",
            "{\"match\":[1]} because it matches",
            "{\"match\":[0]}",
            "{\"match\":[4]}",
            "{\"match\":[2,2]}",
            "{\"match\":[\"2\"]}",
            "{\"match\":\"2\"}",
            "{\"reason\":\"no match key\"}",
            "{\"match\":[1, 2.5]}",
            "{\"match\":[-1]}",
            "not json at all",
            "```json\n{\"match\":[1]}\n",
            "```json\n{\"match\":[1]}\n``` trailing prose",
        ] {
            assert_eq!(parse_source_match(bad, 3), None, "reply: {bad:?}");
        }
    }

    #[test]
    fn question_terms_extract_rare_terms_and_title_phrases() {
        let terms =
            question_terms("What is the \"Retention Policy\" for Project Orion in 2026-02-14?");
        assert_eq!(
            terms.terms,
            vec!["retention policy", "project", "orion", "2026-02-14"]
        );
        assert!(terms.phrases.contains(&"retention policy".to_string()));
        assert!(terms.phrases.contains(&"project orion".to_string()));
        // Stopwords ("what", "is", "the") are not rare terms or content phrases.
        assert!(!terms.terms.contains(&"what".to_string()));
        // A number matches on a word boundary: 5 does not match 50.
        let number = question_terms("What is the limit for project 5?");
        assert_eq!(number.terms, vec!["5"]);
        let line = source_match_line(
            &terms,
            Some("Retention Policy for Project Orion"),
            "Effective 2026-02-14.",
        );
        assert_eq!(
            line,
            "4/4 question terms; title phrases: \"retention policy\", \"project orion\""
        );
        let line = source_match_line(&terms, Some("Retention Policy"), "Effective 2026-03-01.");
        assert_eq!(
            line,
            "1/4 question terms; title phrases: \"retention policy\""
        );
        assert_eq!(
            source_match_line(&question_terms("What is 5?"), None, "The limit is 50."),
            "0/1 question terms"
        );
        assert_eq!(
            source_match_line(&question_terms("What is 5?"), None, "The limit is 5."),
            "1/1 question terms"
        );
        // No rare terms and no phrases: no line.
        assert_eq!(question_terms("What is this?").terms.len(), 0);
        assert_eq!(
            source_match_line(&question_terms("What is this?"), None, "anything"),
            ""
        );
    }

    #[test]
    fn source_match_candidates_list_top_docs_with_bounded_excerpts() {
        let a = Uuid::now_v7();
        let b = Uuid::now_v7();
        let mut first = chunk_of(a, "best ranked chunk text", 1, &["leaf"]);
        first.title = Some("Thread A".to_string());
        first.source = "slack".to_string();
        let mut second = chunk_of(a, "other chunk", 0, &["leaf"]);
        second.title = Some("Thread A".to_string());
        second.source = "slack".to_string();
        let mut other = result("other doc", &["leaf"]);
        other.document_id = b;
        other.title = Some("Title B".to_string());
        let rs = vec![first, other, second];
        let terms = question_terms("What is X?");
        let candidates = source_match_candidates(&terms, &rs, 1);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].number, 1);
        assert_eq!(
            candidates[0].line(),
            "[1] slack · Thread A · best ranked chunk text"
        );
        let long = "word ".repeat(80);
        let mut big = result(&long, &["leaf"]);
        big.title = None;
        let excerpt = source_match_candidates(&terms, &[big], 20);
        let line = excerpt[0].line();
        let body = line.strip_prefix("[1] src · ").unwrap_or(&line);
        assert_eq!(body.chars().count(), SOURCE_MATCH_EXCERPT_CHARS);
        // The compact user message carries the question then the numbered list.
        let msg = source_match_user_message("What is X?", &candidates);
        assert!(msg.starts_with("Question: What is X?\n\nSources:\n[1] slack · Thread A"));
        assert_eq!(
            source_match_user_message("q?", &[]),
            "Question: q?\n\nSources:\n(no sources found)\n"
        );
        // With question terms, the candidate line carries the deterministic match line and the
        // excerpt is centred on the first occurrence of a rare question term.
        let prefix = "general filler text about the platform and its services ".repeat(8);
        let centred = format!("{prefix}the retention policy for Project Orion applies. {prefix}");
        let mut doc = result(&centred, &["leaf"]);
        doc.title = Some("Thread Orion".to_string());
        let terms = question_terms("What is the retention policy for Project Orion?");
        let cands = source_match_candidates(&terms, &[doc], 20);
        let line = cands[0].line();
        assert!(line.contains("question terms"), "{line}");
        let body = line.rsplit(" · ").next().unwrap_or(&line);
        assert!(body.chars().count() <= SOURCE_MATCH_EXCERPT_CHARS, "{body}");
        assert!(body.contains("Project Orion"), "{body}");
    }

    #[test]
    fn reorder_documents_is_stable_groups_chunks_and_is_a_noop_when_empty() {
        let d1 = Uuid::now_v7();
        let d2 = Uuid::now_v7();
        let d3 = Uuid::now_v7();
        let c1a = chunk_of(d1, "d1 a", 0, &["l"]);
        let c2 = chunk_of(d2, "d2", 0, &["l"]);
        let c1b = chunk_of(d1, "d1 b", 1, &["l"]);
        let c3 = chunk_of(d3, "d3", 0, &["l"]);
        let rs = vec![c1a.clone(), c2.clone(), c1b.clone(), c3.clone()];
        // Empty / invalid match: exact input order (no-op).
        assert_eq!(layout(&reorder_documents(&rs, &[])), layout(&rs));
        assert_eq!(layout(&reorder_documents(&rs, &[99])), layout(&rs));
        // Matched doc 2 moves first; all chunks remain, doc 1's chunks stay together in order.
        let reordered = reorder_documents(&rs, &[2]);
        assert_eq!(
            layout(&reordered),
            layout(&[c2.clone(), c1a.clone(), c1b.clone(), c3.clone()])
        );
        assert_eq!(reordered.len(), rs.len());
        // Matched document order is stable (original order, not the model's list order).
        let reordered = reorder_documents(&rs, &[3, 1]);
        assert_eq!(
            layout(&reordered),
            layout(&[c1a.clone(), c1b.clone(), c3.clone(), c2.clone()])
        );
    }

    #[test]
    fn cap_documents_keeps_order_whole_docs_and_aggregation_is_exempt() {
        let d1 = Uuid::now_v7();
        let d2 = Uuid::now_v7();
        let d3 = Uuid::now_v7();
        let rs = vec![
            chunk_of(d1, "d1 a", 0, &["l"]),
            chunk_of(d2, "d2 a", 0, &["l"]),
            chunk_of(d1, "d1 b", 1, &["l"]),
            chunk_of(d3, "d3 a", 0, &["l"]),
            chunk_of(d2, "d2 b", 1, &["l"]),
        ];
        // Off (0), under the cap, and at the cap: byte-identical order.
        assert_eq!(layout(&cap_documents(&rs, 0)), layout(&rs));
        assert_eq!(layout(&cap_documents(&rs, 3)), layout(&rs));
        assert_eq!(layout(&cap_documents(&rs, 10)), layout(&rs));
        // Cap 2 keeps every chunk of the first two documents in original order.
        let capped = cap_documents(&rs, 2);
        assert_eq!(capped.len(), 4);
        assert_eq!(
            layout(&capped),
            layout(&[rs[0].clone(), rs[1].clone(), rs[2].clone(), rs[4].clone()])
        );
        assert!(capped.iter().all(|r| r.document_id != d3));
        // Cap 1 keeps only doc 1's chunks (never splits a document).
        let capped = cap_documents(&rs, 1);
        assert_eq!(layout(&capped), layout(&[rs[0].clone(), rs[2].clone()]));
        // Aggregation questions are exempt; single-fact questions are capped.
        let agg = "How many incidents mention Project Orion?";
        let single = "What is the default stream_idle_timeout_ms?";
        assert!(is_aggregation_question(agg));
        assert!(!is_aggregation_question(single));
        assert_eq!(
            layout(&cap_documents_for_question(&rs, agg, 2)),
            layout(&rs)
        );
        assert_eq!(
            layout(&cap_documents_for_question(&rs, single, 2)),
            layout(&cap_documents(&rs, 2))
        );
        assert_eq!(
            layout(&cap_documents_for_question(&rs, single, 0)),
            layout(&rs)
        );
    }

    #[test]
    fn source_match_and_cap_are_byte_identical_when_off() {
        let mut r = result("Photons are light.", &["library", "physics"]);
        r.title = Some("Survey".to_string());
        r.page_start = Some(2);
        r.page_end = Some(3);
        let rs = vec![r.clone()];
        let msgs = build_prompt_mode(AnswerMode::Synthesis, "What is a photon?", &rs, None);
        assert_eq!(
            msgs[1].content,
            "Sources:\n\n[1] (library / physics · src · Survey · p. 2–3)\nPhotons are light.\n\nQuestion: What is a photon?"
        );
        assert!(!msgs[1].content.contains("question terms"));
        let empty: HashMap<Uuid, String> = HashMap::new();
        let full = build_prompt_mode_full(
            AnswerMode::Synthesis,
            "What is a photon?",
            &rs,
            None,
            None,
            false,
            Some(&empty),
        );
        assert_eq!(full[1].content, msgs[1].content);
        assert_eq!(
            build_prompt_mode_ex(
                AnswerMode::Synthesis,
                "What is a photon?",
                &rs,
                None,
                None,
                false
            )[1]
            .content,
            msgs[1].content
        );
        let mut match_lines = HashMap::new();
        match_lines.insert(r.document_id, "2/3 question terms".to_string());
        let on = build_prompt_mode_full(
            AnswerMode::Synthesis,
            "What is a photon?",
            &rs,
            None,
            None,
            false,
            Some(&match_lines),
        );
        assert!(
            on[1]
                .content
                .contains("[1] (library / physics · src · Survey · p. 2–3 · 2/3 question terms)\n")
        );
        // The deterministic line is appended after the existing label parts and makes no
        // ordering claim.
        assert!(!on[1].content.contains("relevance order"));
        // M3 off / under cap leaves the prompt byte-identical too.
        assert_eq!(layout(&cap_documents(&rs, 0)), layout(&rs));
        assert_eq!(layout(&cap_documents(&rs, 5)), layout(&rs));
    }

    #[tokio::test]
    async fn source_match_call_is_fail_soft_and_parses() {
        let rs = vec![
            result("alpha chunk", &["leaf"]),
            result("beta chunk", &["leaf"]),
        ];
        let terms = question_terms("q?");
        let candidates = source_match_candidates(&terms, &rs, 20);
        let (inf, chat) = scripted_chat(&[("{\"match\":[2],\"reason\":\"same\"}", None)]);
        assert_eq!(
            match_sources_with_timeout(&inf, "q?", &candidates, SHORT).await,
            Some(vec![2])
        );
        assert_eq!(*chat.seen_max_tokens.lock().unwrap(), vec![200]);
        // Invalid / prose reply keeps the original order.
        let bad = fake_chat(Ok("Source 2 is the match."), false);
        assert_eq!(
            match_sources_with_timeout(&bad, "q?", &candidates, SHORT).await,
            None
        );
        // Error and timeout are fail-soft.
        let err = fake_chat(Err("provider down"), false);
        assert_eq!(
            match_sources_with_timeout(&err, "q?", &candidates, SHORT).await,
            None
        );
        let hang = fake_chat(Ok("{\"match\":[1]}"), true);
        assert_eq!(
            match_sources_with_timeout(&hang, "q?", &candidates, SHORT).await,
            None
        );
        // A truncated reply is not applied.
        let trunc = fake_chat_with_finish(Ok("{\"match\":[1]}"), false, Some("length"));
        assert_eq!(
            match_sources_with_timeout(&trunc, "q?", &candidates, SHORT).await,
            None
        );
        // No documents: no chat call.
        let (inf, chat) = scripted_chat(&[]);
        assert_eq!(
            match_sources_with_timeout(&inf, "q?", &[], SHORT).await,
            Some(vec![])
        );
        assert!(chat.seen_max_tokens.lock().unwrap().is_empty());
    }

    async fn source_match_results_fixture() -> (Vec<QueryResult>, [Uuid; 4]) {
        let d = [
            Uuid::now_v7(),
            Uuid::now_v7(),
            Uuid::now_v7(),
            Uuid::now_v7(),
        ];
        let rs = vec![
            chunk_of(d[0], "doc one Project Orion", 0, &["leaf"]),
            chunk_of(d[1], "doc two Project Orion", 0, &["leaf"]),
            chunk_of(d[2], "doc three", 0, &["leaf"]),
            chunk_of(d[3], "doc four", 0, &["leaf"]),
        ];
        (rs, d)
    }

    fn doc_order(results: &[QueryResult]) -> Vec<Uuid> {
        let mut docs: Vec<Uuid> = Vec::new();
        for r in results {
            if !docs.contains(&r.document_id) {
                docs.push(r.document_id);
            }
        }
        docs
    }

    #[tokio::test]
    async fn source_match_rank_and_select_reorder_and_cap_with_aggregation_exemption() {
        let single = "What is the limit for Project Orion in 2026-02-14?";
        let aggregation = "How many incidents mention Project Orion?";
        let matched_reply = "{\"match\":[2],\"reason\":\"names Project Orion\"}";
        // rank: matched doc 2 moves first, all 4 docs remain, match lines on every top doc.
        let (rs, d) = source_match_results_fixture().await;
        let (inf, _) = scripted_chat(&[(matched_reply, None)]);
        let (out, lines, info) = apply_source_match_and_limit_with_timeout(
            &inf,
            single,
            rs,
            AskSourceMatch::Rank,
            20,
            0,
            SHORT,
        )
        .await;
        assert_eq!(doc_order(&out), vec![d[1], d[0], d[2], d[3]]);
        assert_eq!(lines.len(), 4);
        assert!(lines.values().any(|l| l.contains("question terms")));
        let info = info.expect("source match info");
        assert_eq!(info.mode, "rank");
        assert_eq!(info.matched, vec![2]);

        // select (default cap 2): matched doc 2 first, then doc 1; docs 3 and 4 dropped.
        let (rs, d) = source_match_results_fixture().await;
        let (inf, _) = scripted_chat(&[(matched_reply, None)]);
        let (out, _, info) = apply_source_match_and_limit_with_timeout(
            &inf,
            single,
            rs,
            AskSourceMatch::Select,
            20,
            2,
            SHORT,
        )
        .await;
        assert_eq!(doc_order(&out), vec![d[1], d[0]]);
        assert_eq!(out.len(), 2);
        assert_eq!(info.unwrap().mode, "select");

        // select on an aggregation question keeps every source (only ordering changes).
        let (rs, d) = source_match_results_fixture().await;
        let (inf, _) = scripted_chat(&[(matched_reply, None)]);
        let (out, _, _) = apply_source_match_and_limit_with_timeout(
            &inf,
            aggregation,
            rs,
            AskSourceMatch::Select,
            20,
            2,
            SHORT,
        )
        .await;
        assert_eq!(doc_order(&out), vec![d[1], d[0], d[2], d[3]]);
        assert_eq!(out.len(), 4);

        // No matches: no reorder and no cap — select keeps every source when matched is empty.
        let (rs, d) = source_match_results_fixture().await;
        let (inf, _) = scripted_chat(&[("{\"match\":[],\"reason\":\"none\"}", None)]);
        let (out, _, info) = apply_source_match_and_limit_with_timeout(
            &inf,
            single,
            rs,
            AskSourceMatch::Select,
            20,
            2,
            SHORT,
        )
        .await;
        assert_eq!(doc_order(&out), vec![d[0], d[1], d[2], d[3]]);
        assert_eq!(out.len(), 4);
        assert!(info.unwrap().matched.is_empty());

        // Invalid select reply: fail-soft, matched is empty, so every source is kept too.
        let (rs, d) = source_match_results_fixture().await;
        let (inf, _) = scripted_chat(&[("I think source 2 matches.", None)]);
        let (out, _, info) = apply_source_match_and_limit_with_timeout(
            &inf,
            single,
            rs,
            AskSourceMatch::Select,
            20,
            2,
            SHORT,
        )
        .await;
        assert_eq!(doc_order(&out), vec![d[0], d[1], d[2], d[3]]);
        assert!(info.unwrap().matched.is_empty());

        // Invalid reply in rank: fail-soft to plain cap in original order.
        let (rs, d) = source_match_results_fixture().await;
        let (inf, _) = scripted_chat(&[("I think source 2 matches.", None)]);
        let (out, _, info) = apply_source_match_and_limit_with_timeout(
            &inf,
            single,
            rs,
            AskSourceMatch::Rank,
            20,
            2,
            SHORT,
        )
        .await;
        assert_eq!(doc_order(&out), vec![d[0], d[1]]);
        assert!(info.unwrap().matched.is_empty());
    }

    #[tokio::test]
    async fn source_match_off_makes_no_chat_call_and_applies_only_the_cap() {
        let single = "What is the limit for Project Orion in 2026-02-14?";
        let (rs, d) = source_match_results_fixture().await;
        let (inf, chat) = scripted_chat(&[]);
        let (out, lines, info) = apply_source_match_and_limit_with_timeout(
            &inf,
            single,
            rs.clone(),
            AskSourceMatch::Off,
            20,
            0,
            SHORT,
        )
        .await;
        assert_eq!(layout(&out), layout(&rs));
        assert!(lines.is_empty());
        assert!(info.is_none());
        assert!(
            chat.seen_max_tokens.lock().unwrap().is_empty(),
            "no source-match chat call when off"
        );
        // M3 alone caps single-fact questions in selector order.
        let (inf, chat) = scripted_chat(&[]);
        let (out, lines, info) = apply_source_match_and_limit_with_timeout(
            &inf,
            single,
            rs,
            AskSourceMatch::Off,
            20,
            2,
            SHORT,
        )
        .await;
        assert_eq!(doc_order(&out), vec![d[0], d[1]]);
        assert!(lines.is_empty());
        assert!(info.is_none());
        assert!(chat.seen_max_tokens.lock().unwrap().is_empty());
    }

    // --- M2: deterministic evidence checklist (`STRATA_ASK_CHECKLIST`) ---

    #[test]
    fn ask_checklist_parses_the_modes() {
        assert_eq!(AskChecklist::parse(None).unwrap(), AskChecklist::Off);
        assert_eq!(AskChecklist::parse(Some("off")).unwrap(), AskChecklist::Off);
        assert_eq!(
            AskChecklist::parse(Some("false")).unwrap(),
            AskChecklist::Off
        );
        assert_eq!(
            AskChecklist::parse(Some("quotes")).unwrap(),
            AskChecklist::Quotes
        );
        assert_eq!(
            AskChecklist::parse(Some("repair")).unwrap(),
            AskChecklist::Repair
        );
        assert!(AskChecklist::parse(Some("maybe")).is_err());
        assert!(AskChecklist::parse(Some("true")).is_err());
        assert_eq!(AskChecklist::Off.as_str(), "off");
        assert_eq!(AskChecklist::Quotes.as_str(), "quotes");
        assert_eq!(AskChecklist::Repair.as_str(), "repair");
    }

    #[test]
    fn checklist_prompt_states_the_repair_contract() {
        for needle in [
            "Use only the listed sentences",
            "List only details the draft does not already state",
            "Never contradict, correct, replace or question anything the draft states",
            "each starting with '- '",
            "reply with exactly: NONE",
        ] {
            assert!(
                VERIFY_CHECKLIST_PROMPT.contains(needle),
                "missing {needle:?}"
            );
        }
    }

    fn checklist_source(
        number: usize,
        title: &str,
        text: &str,
    ) -> crate::ask_checklist::ChecklistSource {
        crate::ask_checklist::ChecklistSource {
            number,
            title: Some(title.to_string()),
            text: text.to_string(),
        }
    }

    const CHECKLIST_QUESTION: &str = "What is the request timeout and the backoff policy?";
    const CHECKLIST_SOURCE_TEXT: &str = "The request timeout is 45 seconds for every production workspace. \
The backoff policy starts at 250 ms and doubles after each failure in the retry loop.";
    const CHECKLIST_DRAFT: &str =
        "The request timeout is 45 seconds [1].\nShort answer: 45 seconds";

    #[tokio::test]
    async fn refine_checklist_answer_sends_only_uncovered_sentences_and_appends() {
        let sources = vec![checklist_source(1, "Guide", CHECKLIST_SOURCE_TEXT)];
        let (inf, chat) = scripted_chat(&[(
            "- The backoff policy starts at 250 ms and doubles after each failure [1].",
            None,
        )]);
        let (out, fired) =
            refine_checklist_answer(&inf, CHECKLIST_QUESTION, CHECKLIST_DRAFT, &sources, 512).await;
        assert!(fired, "{out}");
        assert!(out.starts_with("The request timeout is 45 seconds [1]."));
        assert!(out.contains(
            "Additional details from the sources:\n- The backoff policy starts at 250 ms and doubles after each failure [1]."
        ));
        assert!(out.ends_with("Short answer: 45 seconds"));
        assert_eq!(*chat.seen_max_tokens.lock().unwrap(), vec![512]);
        // The repair user message carries the question, the draft body and ONLY the uncovered
        // sentence (source 1's covered timeout sentence is absent).
        let messages = chat.seen_messages.lock().unwrap().clone();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0][0].role, "system");
        assert_eq!(messages[0][0].content, VERIFY_CHECKLIST_PROMPT);
        assert_eq!(messages[0][1].role, "user");
        let user = &messages[0][1].content;
        assert!(user.starts_with(&format!("Question: {CHECKLIST_QUESTION}\n\nDraft answer:\nThe request timeout is 45 seconds [1].\n\nUncovered source sentences (numbered by source):\n")), "{user}");
        assert!(
            user.contains("- The backoff policy starts at 250 ms and doubles after each failure in the retry loop. [1]\n"),
            "{user}"
        );
        assert!(
            !user.contains("request timeout is 45 seconds for every production workspace"),
            "{user}"
        );

        // A NONE reply keeps the draft verbatim and is not "fired".
        let (inf, _) = scripted_chat(&[("NONE", None)]);
        let (out, fired) =
            refine_checklist_answer(&inf, CHECKLIST_QUESTION, CHECKLIST_DRAFT, &sources, 512).await;
        assert!(!fired);
        assert_eq!(out, CHECKLIST_DRAFT);

        // A draft that covers every salient token makes no chat call at all.
        let (inf, chat) = scripted_chat(&[]);
        let full = "The request timeout is 45 seconds [1]. The backoff policy starts at 250 ms and doubles after each failure [1].";
        let (out, fired) =
            refine_checklist_answer(&inf, CHECKLIST_QUESTION, full, &sources, 512).await;
        assert!(!fired);
        assert_eq!(out, full);
        assert!(chat.seen_max_tokens.lock().unwrap().is_empty());
        assert!(chat.seen_messages.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn refine_checklist_answer_keeps_the_draft_on_error_timeout_and_truncation() {
        let sources = vec![checklist_source(1, "Guide", CHECKLIST_SOURCE_TEXT)];
        let err = fake_chat(Err("retryable: status 503"), false);
        let (out, fired) =
            refine_checklist_answer(&err, CHECKLIST_QUESTION, CHECKLIST_DRAFT, &sources, 512).await;
        assert!(!fired);
        assert_eq!(out, CHECKLIST_DRAFT);
        let hang = fake_chat(Ok("- never seen [1]"), true);
        let (out, fired) = refine_checklist_answer_with_timeout(
            &hang,
            CHECKLIST_QUESTION,
            CHECKLIST_DRAFT,
            &sources,
            512,
            SHORT,
        )
        .await;
        assert!(!fired);
        assert_eq!(out, CHECKLIST_DRAFT);
        // A truncated reply (finish_reason == "length") is corrupt and rejected.
        let truncated = fake_chat_with_finish(
            Ok("- The backoff policy starts at 250 ms [1]."),
            false,
            Some("length"),
        );
        let (out, fired) = refine_checklist_answer(
            &truncated,
            CHECKLIST_QUESTION,
            CHECKLIST_DRAFT,
            &sources,
            512,
        )
        .await;
        assert!(!fired);
        assert_eq!(out, CHECKLIST_DRAFT);
        // A blank reply keeps the draft.
        let blank = fake_chat(Ok("   "), false);
        let (out, fired) =
            refine_checklist_answer(&blank, CHECKLIST_QUESTION, CHECKLIST_DRAFT, &sources, 512)
                .await;
        assert!(!fired);
        assert_eq!(out, CHECKLIST_DRAFT);
    }

    #[test]
    fn checklist_sources_number_documents_in_prompt_order() {
        let doc = Uuid::now_v7();
        let rs = vec![
            chunk_of(doc, "first passage", 0, &["library"]),
            result("other document passage", &["library"]),
            chunk_of(doc, "second passage", 1, &["library"]),
        ];
        let sources = checklist_sources(&rs);
        assert_eq!(sources.len(), 2);
        assert_eq!(sources[0].number, 1);
        assert_eq!(sources[0].text, "first passage\nsecond passage");
        assert_eq!(sources[1].number, 2);
        assert_eq!(sources[1].text, "other document passage");
    }

    #[test]
    fn checklist_off_leaves_the_built_prompt_byte_identical() {
        // The checklist flag never touches the synthesis prompt or the source block: building
        // the prompt with the default config equals the literal historical user message.
        let cfg = crate::config::Config::from_map(&std::collections::HashMap::new()).unwrap();
        assert_eq!(cfg.ask_checklist, AskChecklist::Off);
        let rs = vec![result("a fact", &["x"])];
        let msgs = build_prompt_mode(AnswerMode::Synthesis, "q?", &rs, None);
        assert_eq!(
            msgs[1].content,
            "Sources:\n\n[1] (x · src)\na fact\n\nQuestion: q?"
        );
    }

    // --- R1: aggregation-coverage retrieval (`STRATA_ASK_AGG_RETRIEVAL`) ---

    fn scored_result(doc: Uuid, chunk: Uuid, score: Option<f32>, text: &str) -> QueryResult {
        let mut r = result(text, &["leaf"]);
        r.document_id = doc;
        r.chunk_id = chunk;
        r.scores.rerank = score;
        r
    }

    fn test_agg_opts(max_documents: usize) -> AggRetrievalOpts {
        AggRetrievalOpts {
            max_documents,
            score_delta: AGG_DEFAULT_SCORE_DELTA,
            concurrency: 4,
        }
    }

    fn no_rerank_handle() -> InferenceHandle {
        InferenceHandle::fake().with_fault(
            "rerank",
            crate::inference::LaneFault::Internal("rerank disabled for this test".to_string()),
        )
    }

    #[test]
    fn ask_agg_retrieval_parses_the_modes() {
        assert_eq!(AskAggRetrieval::parse(None).unwrap(), AskAggRetrieval::Off);
        assert_eq!(
            AskAggRetrieval::parse(Some("off")).unwrap(),
            AskAggRetrieval::Off
        );
        assert_eq!(
            AskAggRetrieval::parse(Some("false")).unwrap(),
            AskAggRetrieval::Off
        );
        assert_eq!(
            AskAggRetrieval::parse(Some("topics")).unwrap(),
            AskAggRetrieval::Topics
        );
        assert!(AskAggRetrieval::parse(Some("maybe")).is_err());
        assert!(AskAggRetrieval::parse(Some("true")).is_err());
        assert_eq!(AskAggRetrieval::Off.as_str(), "off");
        assert_eq!(AskAggRetrieval::Topics.as_str(), "topics");
    }

    #[test]
    fn aggregation_subqueries_splits_real_questions_and_falls_back() {
        // Real EnterpriseRAG-Bench questions (eval/enterpriserag/data/questions.jsonl).
        let q0025 = "In the enterprise tenant cutover go-live runbook, what latency threshold \
triggers escalation based on the 95th percentile being too high, and how long does it need to \
be sustained?";
        let subs = aggregation_subqueries(q0025, 4);
        assert_eq!(subs.len(), 3, "{subs:?}");
        assert_eq!(subs[0], "In the enterprise tenant cutover go-live runbook");
        assert!(
            subs[1].starts_with("what latency threshold triggers escalation"),
            "{subs:?}"
        );
        assert_eq!(subs[2], "how long does it need to be sustained");

        let q0031 = "What is the operator procedure to put a private deployment tenant into \
local-only telemetry mode and how can you verify the mode afterward?";
        assert_eq!(
            aggregation_subqueries(q0031, 4),
            vec![
                "What is the operator procedure to put a private deployment tenant into local-only telemetry mode",
                "how can you verify the mode afterward",
            ]
        );

        // Single-word fragments (Python, TypeScript, Go) are dropped as trivial.
        let q0148 = "In the recent SDK update that added typed streaming errors and a \
reconnecting iterator API across Python, TypeScript, and Go, what package versions were \
released for each SDK?";
        let subs = aggregation_subqueries(q0148, 4);
        assert_eq!(subs.len(), 3, "{subs:?}");
        assert!(
            subs.iter().all(|s| s != "TypeScript" && s != "Go"),
            "{subs:?}"
        );

        // At most `max` sub-queries, and never more than AGG_MAX_SUBQUERIES (4).
        let q0436 = "Across Redwood's Go, Python, and TypeScript SDKs, which SDK has the \
highest number of customer-reported auth-related bug reports, and what are the corresponding \
support ticket IDs?";
        let subs = aggregation_subqueries(q0436, 2);
        assert_eq!(
            subs,
            vec!["Across Redwood's Go", "TypeScript SDKs"],
            "{subs:?}"
        );
        let subs = aggregation_subqueries(q0436, 99);
        assert_eq!(subs.len(), 4, "{subs:?}");
        assert_eq!(subs[3], "what are the corresponding support ticket IDs");

        // No split: fallback to the whole trimmed question (with its question mark).
        let q0174 = "What are the required fields that each entry in the contract conformance \
results ledger must include?";
        assert_eq!(aggregation_subqueries(q0174, 4), vec![q0174.to_string()]);
        assert_eq!(
            aggregation_subqueries("What is the capital of France?", 4),
            vec!["What is the capital of France?"]
        );
        assert!(aggregation_subqueries("   ", 4).is_empty());
        assert!(aggregation_subqueries(q0025, 0).is_empty());
    }

    #[test]
    fn aggregation_step_subqueries_gate_on_flag_aggregation_and_split() {
        let agg = "What is the operator procedure to put a private deployment tenant into \
local-only telemetry mode and how can you verify the mode afterward?";
        let single = "What is the capital of France?";
        assert!(aggregation_step_subqueries(agg, AskAggRetrieval::Off).is_empty());
        assert!(aggregation_step_subqueries(single, AskAggRetrieval::Topics).is_empty());
        let subs = aggregation_step_subqueries(agg, AskAggRetrieval::Topics);
        assert_eq!(subs.len(), 2, "{subs:?}");
        assert!(subs.iter().all(|s| !s.eq_ignore_ascii_case(agg)));
        // An aggregation question that does not split falls back to the whole question, which
        // the step pass skips (the base retrieval already ran it): no extra query.
        let no_split = "How many required fields must the contract conformance ledger include?";
        assert!(is_aggregation_question(no_split));
        assert!(aggregation_step_subqueries(no_split, AskAggRetrieval::Topics).is_empty());
    }

    #[test]
    fn coverage_selection_keeps_top_k_plus_delta_band_up_to_cap() {
        let docs: Vec<Uuid> = (0..5).map(|_| Uuid::now_v7()).collect();
        let chunks: Vec<Uuid> = (0..5).map(|_| Uuid::now_v7()).collect();
        let scores = [0.90f32, 0.80, 0.72, 0.50, 0.30];
        let rs: Vec<QueryResult> = (0..5)
            .map(|i| scored_result(docs[i], chunks[i], Some(scores[i]), &format!("doc {i}")))
            .collect();
        // k = 2: docs 0 and 1 are the top-k; doc 2 (0.72) is within 0.1 of 0.80; 3, 4 are not.
        let out = coverage_selection(&rs, 2, 0.1, 0);
        assert_eq!(doc_order(&out), vec![docs[0], docs[1], docs[2]]);
        // delta 0.05: 0.80 - 0.72 = 0.08 > 0.05 -> top-k only.
        let out = coverage_selection(&rs, 2, 0.05, 0);
        assert_eq!(doc_order(&out), vec![docs[0], docs[1]]);
        // cap bounds the total distinct documents (top-k + band).
        let band = vec![
            scored_result(docs[0], chunks[0], Some(0.90), "doc 0"),
            scored_result(docs[1], chunks[1], Some(0.80), "doc 1"),
            scored_result(docs[2], chunks[2], Some(0.79), "doc 2"),
            scored_result(docs[3], chunks[3], Some(0.78), "doc 3"),
        ];
        let out = coverage_selection(&band, 2, 0.05, 3);
        assert_eq!(doc_order(&out), vec![docs[0], docs[1], docs[2]]);
        // Ties at the k-th score qualify even with delta 0.
        let tied = vec![
            scored_result(docs[0], chunks[0], Some(0.8), "doc 0"),
            scored_result(docs[1], chunks[1], Some(0.8), "doc 1"),
            scored_result(docs[2], chunks[2], Some(0.8), "doc 2"),
        ];
        let out = coverage_selection(&tied, 1, 0.0, 0);
        assert_eq!(doc_order(&out), vec![docs[0], docs[1], docs[2]]);
        // k beyond the document count / no-op keeps every result in input order.
        assert_eq!(layout(&coverage_selection(&rs, 10, 0.05, 60)), layout(&rs));
        // All chunks of a kept document stay (best chunk score per document), input order holds.
        let interleaved = vec![
            scored_result(docs[0], chunks[0], Some(0.90), "a1"),
            scored_result(docs[1], chunks[1], Some(0.88), "b1"),
            scored_result(docs[0], Uuid::now_v7(), Some(0.70), "a2"),
            scored_result(docs[2], chunks[2], Some(0.10), "c1"),
        ];
        let out = coverage_selection(&interleaved, 1, 0.05, 60);
        let texts: Vec<&str> = out.iter().map(|r| r.text.as_str()).collect();
        assert_eq!(texts, vec!["a1", "b1", "a2"]);
        // Missing scores: a missing k-th score keeps the top-k only; a further document with no
        // score never qualifies.
        let missing = vec![
            scored_result(docs[0], chunks[0], Some(0.9), "d0"),
            scored_result(docs[1], chunks[1], None, "d1"),
            scored_result(docs[2], chunks[2], Some(0.9), "d2"),
        ];
        assert_eq!(
            doc_order(&coverage_selection(&missing, 2, 0.1, 0)),
            vec![docs[0], docs[1]]
        );
        let missing_extra = vec![
            scored_result(docs[0], chunks[0], Some(0.9), "d0"),
            scored_result(docs[1], chunks[1], None, "d1"),
        ];
        assert_eq!(
            doc_order(&coverage_selection(&missing_extra, 1, 0.5, 0)),
            vec![docs[0]]
        );
        // k = 0 selects nothing.
        assert!(coverage_selection(&rs, 0, 0.05, 0).is_empty());
    }

    #[tokio::test]
    async fn aggregate_retrieve_merges_dedupes_and_selects_by_coverage() {
        let inf = no_rerank_handle();
        let base_doc = [Uuid::now_v7(), Uuid::now_v7()];
        let base_chunk = [Uuid::now_v7(), Uuid::now_v7()];
        let base = vec![
            scored_result(base_doc[0], base_chunk[0], Some(0.90), "base zero"),
            scored_result(base_doc[1], base_chunk[1], Some(0.80), "base one"),
        ];
        let new_near = Uuid::now_v7();
        let new_near_chunk = Uuid::now_v7();
        let new_far = Uuid::now_v7();
        let new_far_chunk = Uuid::now_v7();
        let dup_hit = scored_result(base_doc[0], base_chunk[0], Some(0.95), "base zero");
        let mut seen_queries: Vec<String> = Vec::new();
        let step_results = vec![
            Ok(vec![
                scored_result(new_near, new_near_chunk, Some(0.78), "near step doc"),
                dup_hit,
            ]),
            Ok(vec![scored_result(
                new_far,
                new_far_chunk,
                Some(0.10),
                "far step doc",
            )]),
        ];
        let mut iter = step_results.into_iter();
        let (out, info) = aggregate_retrieve_with(
            &inf,
            "aggregation question",
            base.clone(),
            &["sub one".to_string(), "sub two".to_string()],
            test_agg_opts(60),
            |q| {
                seen_queries.push(q.to_string());
                let next = iter.next().unwrap_or_else(|| Ok(Vec::new()));
                async move { next }
            },
        )
        .await;
        assert_eq!(seen_queries, vec!["sub one", "sub two"]);
        // Deduped by chunk; doc far below the k-th score dropped; one new doc added.
        assert_eq!(
            info,
            AggRetrievalInfo {
                subqueries: 2,
                docs_added: 1
            }
        );
        assert_eq!(out.len(), 3, "{out:?}");
        assert_eq!(doc_order(&out), vec![base_doc[0], base_doc[1], new_near]);
        assert!(out.iter().all(|r| r.chunk_id != new_far_chunk));
        assert_eq!(
            out.iter().filter(|r| r.chunk_id == base_chunk[0]).count(),
            1
        );
        // The duplicate hit's higher step score was promoted onto the base chunk.
        let promoted = out
            .iter()
            .find(|r| r.chunk_id == base_chunk[0])
            .expect("base chunk");
        assert_eq!(promoted.scores.rerank, Some(0.95));
    }

    #[tokio::test]
    async fn aggregate_retrieve_is_fail_soft_and_caps_extra_queries() {
        let inf = no_rerank_handle();
        let d0 = Uuid::now_v7();
        let c0 = Uuid::now_v7();
        let base = vec![scored_result(d0, c0, Some(0.90), "base")];
        let d1 = Uuid::now_v7();
        let c1 = Uuid::now_v7();
        let mut calls: Vec<String> = Vec::new();
        let mut responses = vec![
            Err(StrataError::Model("step query failed".to_string())),
            Ok(Vec::new()),
            Ok(vec![scored_result(d1, c1, Some(0.88), "added")]),
        ];
        let (out, info) = aggregate_retrieve_with(
            &inf,
            "q",
            base.clone(),
            &[
                "one".into(),
                "two".into(),
                "three".into(),
                "four".into(),
                "five".into(),
            ],
            test_agg_opts(60),
            |q| {
                calls.push(q.to_string());
                let next = if responses.is_empty() {
                    Ok(Vec::new())
                } else {
                    responses.remove(0)
                };
                async move { next }
            },
        )
        .await;
        // At most AGG_MAX_SUBQUERIES (4) step queries, even for 5 sub-queries.
        assert_eq!(calls, vec!["one", "two", "three", "four"]);
        assert_eq!(
            info,
            AggRetrievalInfo {
                subqueries: 4,
                docs_added: 1
            }
        );
        assert_eq!(doc_order(&out), vec![d0, d1]);

        // Every step query failing leaves the base results unchanged.
        let mut fail = |_q: &str| async {
            Err::<Vec<QueryResult>, StrataError>(StrataError::Model("down".to_string()))
        };
        let (out, info) = aggregate_retrieve_with(
            &inf,
            "q",
            base.clone(),
            &["one".to_string(), "two".to_string()],
            test_agg_opts(60),
            &mut fail,
        )
        .await;
        assert_eq!(layout(&out), layout(&base));
        assert_eq!(
            info,
            AggRetrievalInfo {
                subqueries: 2,
                docs_added: 0
            }
        );
    }

    #[tokio::test]
    async fn aggregate_retrieve_with_no_subqueries_keeps_the_base_without_step_calls() {
        let inf = no_rerank_handle();
        let d0 = Uuid::now_v7();
        let base = vec![scored_result(d0, Uuid::now_v7(), Some(0.9), "base")];
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let (out, info) = aggregate_retrieve_with(
            &inf,
            "q",
            base.clone(),
            &[],
            test_agg_opts(60),
            |_q: &str| {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                async move { Ok::<Vec<QueryResult>, StrataError>(Vec::new()) }
            },
        )
        .await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(layout(&out), layout(&base));
        assert_eq!(
            info,
            AggRetrievalInfo {
                subqueries: 0,
                docs_added: 0
            }
        );
    }

    #[tokio::test]
    async fn aggregation_documents_prompt_and_citations_renumber_in_prompt_order() {
        let inf = no_rerank_handle();
        let d0 = Uuid::now_v7();
        let base_chunk = Uuid::now_v7();
        let base = vec![scored_result(
            d0,
            base_chunk,
            Some(0.90),
            "Base document passage.",
        )];
        let d1 = Uuid::now_v7();
        let d2 = Uuid::now_v7();
        let c1 = Uuid::now_v7();
        let c2 = Uuid::now_v7();
        let question = "What is the operator procedure to put a private deployment tenant into \
local-only telemetry mode and how can you verify the mode afterward?";
        let subs = aggregation_step_subqueries(question, AskAggRetrieval::Topics);
        assert_eq!(subs.len(), 2);
        let step_results = vec![
            vec![
                scored_result(d1, c1, Some(0.88), "First added document passage."),
                scored_result(d2, c2, Some(0.87), "Second added document passage."),
            ],
            vec![],
        ];
        let mut iter = step_results.into_iter();
        let (selected, info) = aggregate_retrieve_with(
            &inf,
            question,
            base,
            &subs,
            test_agg_opts(AGG_DEFAULT_MAX_DOCUMENTS),
            |_q| {
                let next = iter.next().unwrap_or_default();
                async move { Ok(next) }
            },
        )
        .await;
        assert_eq!(
            info,
            AggRetrievalInfo {
                subqueries: 2,
                docs_added: 2
            }
        );
        let docs = documents(&selected);
        assert_eq!(docs.len(), 3);
        assert_eq!(
            docs.iter().map(|d| d.number).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(docs[1].document_id, d1);
        assert_eq!(docs[2].document_id, d2);
        let msgs = build_prompt_mode_full(
            AnswerMode::Synthesis,
            question,
            &selected,
            None,
            None,
            false,
            None,
        );
        let user = &msgs[1].content;
        assert!(
            user.contains("[1] (leaf · src)\nBase document passage."),
            "{user}"
        );
        assert!(
            user.contains("[2] (leaf · src)\nFirst added document passage."),
            "{user}"
        );
        assert!(
            user.contains("[3] (leaf · src)\nSecond added document passage."),
            "{user}"
        );
        // Citation markers resolve against the renumbered prompt-order documents.
        let citations = extract_citations("Answered by [1] and [3].", &docs);
        assert_eq!(citations, vec![base_chunk, c2]);
    }

    #[tokio::test]
    async fn aggregate_retrieve_respects_the_max_documents_cap() {
        let inf = no_rerank_handle();
        let d0 = Uuid::now_v7();
        let base = vec![scored_result(d0, Uuid::now_v7(), Some(0.90), "base")];
        let d1 = Uuid::now_v7();
        let d2 = Uuid::now_v7();
        let mut iter = vec![vec![
            scored_result(d1, Uuid::now_v7(), Some(0.89), "added one"),
            scored_result(d2, Uuid::now_v7(), Some(0.88), "added two"),
        ]]
        .into_iter();
        let (out, info) = aggregate_retrieve_with(
            &inf,
            "q",
            base.clone(),
            &["sub".to_string()],
            test_agg_opts(2),
            |_q| {
                let next = iter.next().unwrap_or_default();
                async move { Ok(next) }
            },
        )
        .await;
        // The merged set never holds more than 2 distinct documents: only the first added
        // document joins; the second is dropped at the cap.
        assert_eq!(doc_order(&out), vec![d0, d1]);
        assert_eq!(
            info,
            AggRetrievalInfo {
                subqueries: 1,
                docs_added: 1
            }
        );
    }

    #[test]
    fn finish_ask_reports_agg_retrieval_additively_when_present() {
        let prepared = prepared_for_finish(AnswerMode::Legacy, Vec::new());
        let resp = Engine::finish_ask(prepared, "answer".to_string(), 1, None, "off", None);
        let json = serde_json::to_value(&resp).unwrap();
        assert!(json.get("agg_retrieval").is_none(), "{json}");
        let mut prepared = prepared_for_finish(AnswerMode::Legacy, Vec::new());
        prepared.agg_retrieval = Some(AggRetrievalInfo {
            subqueries: 2,
            docs_added: 3,
        });
        let resp = Engine::finish_ask(prepared, "answer".to_string(), 1, None, "off", None);
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["agg_retrieval"]["subqueries"], 2);
        assert_eq!(json["agg_retrieval"]["docs_added"], 3);
    }
}
