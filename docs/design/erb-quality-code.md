# Strata RAG ERB quality — code-reasoning follow-up (lane/erb-quality-code)

Status: implementation record (2026-12-30). Follow-up to
[`erb-quality-implementation.md`](erb-quality-implementation.md) (#211, merged as `2376741`).
This document claims **no new measured benchmark score**: the bench stack is still on image
`sha-2376741`; nothing below has been run on the full 500 or on a replay yet. It records the
code fixes, the measurement corrections, and the configuration to measure next.

## 1. Measurement corrections (read first)

- **The #211 dev120 answer-variant deltas were resampling noise.** On `local-llm`, temperature
  0.0 is not deterministic across runs: only 4 of 120 synthesis answers were identical between
  two replays of the same snapshot; rows whose verify reply changed nothing (`NONE`, <30 chars)
  still changed the final answer on 26/30 rows. The recorded `+3.59` / `-0.31` / `+1.51` deltas
  measure draft re-sampling plus judge noise, not the passes. `eval/enterpriserag/replay_answer.py`
  now records `draft_reply` and supports `--draft-from <run_dir>`: variants replay the **same
  draft**, so only the pass under test changes it.
- **The dev120 snapshot is a cited-doc snapshot** (median 4 docs, max 50; not the real 50-doc
  prompt). Source-match/supplement/checklist behaviour on it is not representative of a 50-doc
  prompt with near-duplicates. The live bench pod therefore carries answer flags
  (`STRATA_ASK_VERIFY=supplement`, `STRATA_ASK_CHECKLIST=quotes`, `STRATA_ASK_SOURCE_MATCH=rank`,
  `STRATA_ASK_EXPANSION_FAIR=true`, `STRATA_ASK_CONTINUE_TRUNCATED=true`) that were set from the
  invalid replay; **reset them before the next measured run**.
- `eval/enterpriserag/run.py --snapshot-out` now writes the faithful 50-doc prompt snapshot
  during a full run (per successful ask response + bench Postgres gold lookup), and
  `replay_retrieval.py` parses per-part `cross-encoder screen ranked` / `final ranked` lines
  into gold screen/CE positions and scores (`gold_screen_pos`, `gold_final_ce_pos`, scores,
  `parts_seen`). Capture pod logs by streaming (`kubectl logs -f`): a 50-row debug log is
  ~10.5 MB and kubelet rotates at 10 MiB.

## 2. Commits on the lane (`origin/main..lane/erb-quality-code`)

| commit | scope | what |
|---|---|---|
| `95e9777` | eval | harness parity fixes (fair-share floor fallback, citations before short-answer split, verify span re-attachment, ASCII citation digits, non-empty marker stripping, collision-aware doc mapping), ranked funnel tracing, `run.py --snapshot-out`; 190 tests |
| `e38d6e6` | `src/search.rs` | retrieval funnel fixes F1–F5, F7 (see §3) |
| `304b5a4` | `src/ask.rs`, `ask_checklist.rs`, settings | verify/merge hardening, checklist evidence rules, aggregation detector, source-match candidates/select, new `STRATA_ASK_FACT_QUOTES` pass |
| `28f2d12` | `src/query/*`, `src/db/search.rs`, `src/query/graph.rs` | `QueryRequest.sources` facet filter across all 12 filtered SQL statements + binds; validation (non-empty, trimmed, deduped, max 32) |
| `178092a` | `src/ask.rs` | clippy fixes after the first preflight |
| `eb87970` | eval | Python mirror of `304b5a4`; `--draft-from`, `--fact-quotes`, `--continue-truncated`, per-pass timeouts (180 s / 60 s) and recorded outcomes; 225 tests |
| `e1dcad6` | `src/ask.rs`, settings | default-off `STRATA_ASK_TALLY`, `STRATA_ASK_GROUNDING`, `STRATA_ASK_ABSTAIN_GUARD` (validated quote/claim/identifier logic, one bounded call each, fail-soft) |
| `9a1c8fa` | `src/search.rs`, `src/query/engine.rs`, settings | default-off `STRATA_LLM_RERANK_SPECIFICITY_WEIGHT`, `STRATA_LLM_RERANK_RARE_CHUNK` (threaded through `ScreenOpts`); validator fixes A–E (see §4) |
| `9fd99a6` | `src/ask.rs`, `src/ask_checklist.rs`, eval | validator fixes in checklist, merges, noise filters, conflict scope, aggregation cues, fact-quote cap, mirrors; 230 Python tests |

New flags are **default off**; with them off the synthesis prompt, answer text and retrieval
order for existing flag combinations are unchanged (unit-tested). New Rust unit tests: ~50
`#[test]`/`#[tokio::test]` functions; Python suite: 175 → 230 tests (ruff + basedpyright clean).

## 3. Retrieval funnel fixes (`src/search.rs`, always-on where the behaviour was a bug)

Evidence base: the 50-row zero-recall replay on `sha-2376741` recovered 21/50 (mean recall
0.420), regressing the earlier 26/50 union replay by 7 rows; offline dense ranks of the gold
doc: ≤400 17/54, ≤1600 32/54, ≤4000 40/54, ≤12000 48/54. Artifacts in
`/private/tmp/erb_098_runs/` and `/private/tmp/retrieval_funnel/`.

- **F1 screen window tail** — `llm_screen_doc_order` let the `ORIG_DENSE_DOCS` head consume the
  window (200 + 2200 > `SCREEN_DOCS=1500`), so the min-rank tail (lexical/title/variant/graph
  lists) got ~0 slots; `ce_screen_window` silently exceeded `screen_docs`. Now the orig-dense
  head is capped at half the post-head budget, the tail keeps the other half, variant heads sit
  before the tail, and the window never exceeds `screen_docs`.
- **F2 `SCREEN_DIRECT` disabled the deep band and the union+rich-CE path** — direct selection
  now requires `SCREEN_DEEP_DOCS=0`; deep-band picks are computed and kept regardless of the
  direct path; the effective selection path is logged.
- **F3 3-chunk cap hid the answering chunk** — the full `chunk_doc` map is built for the list
  union in both ordering modes; screen-window docs fetch all chunks (cap 64) and the
  representative chunk is chosen over all of them; the chosen doc's returned row now uses that
  representative chunk.
- **F4 `union_shortlist_cap` cut the shortlist to 500** whenever picks existed; the batch clamp
  now applies only when the final selection is not CE.
- **F5 CE order re-sorted by chunk rerank** — `select_document_ranked` keeps the CE order when
  final CE applies, including after `doc_rerank_refine`.
- **F7** — direct eligibility now accepts identical screen/final passages under
  `SCREEN_DENSE_CHUNK`.
- Validator follow-ups in `9a1c8fa`: phantom backfill ids cannot consume `top_k`; variant head
  precedes the tail while preserving the tail reserve.

## 4. Answer-stage fixes and mechanisms

Always-on hardening (active only when a verify/checklist flag is on):

- `merge_supplement` / `merge_aggregate`: ≤6 lines, ≤240 chars/line, ≤1500 added chars, noise
  filters (HR/table/numbering/timestamps/reactions), near-duplicate rejection, key-value
  conflict rejection with unit/scope signature (keeps different-scope facts; `Aggregate:`
  corrections bypass conflict and draft-dedupe).
- `refine_additive_answer`: rejects `NONE`/refusal/length replies.
- Checklist evidence: `matched_rare >= 1 || matched_content >= 2`; chat/system noise excluded;
  sentences missing a salient value are never skipped as "covered"; caps 2/source, 6 total.
- Aggregation detector: bare `all/each/every` and generic `which <plural>` removed; phrase cues
  (`what are all`, `summarize every/all`, `list all/every`, `which customers/accounts/... were`)
  added.
- Source-match: candidate lines include the deterministic match line and a question-centered
  excerpt; up to 50 docs (default 20), 200 tokens; `select` caps only when a match is non-empty.

New default-off flags:

- `STRATA_ASK_FACT_QUOTES` — one 180 s JSON call for up to 8 missing facts as verbatim quotes
  tied to subparts; code validates the quote is a verbatim substring of the cited source text
  and adds a novel value/rare term, dedupes, caps rendered addition at 1500 chars, appends
  bullets; malformed/truncated/timeout keeps the draft.
- `STRATA_ASK_TALLY` — counting/superlative/list questions: JSON items with `qualifies` and a
  verbatim quote; code validates quotes, filters, dedupes and computes count/winner (ties by
  first appearance); 180 s fail-soft.
- `STRATA_ASK_GROUNDING` — extracts numeric/version/identifier claims absent from the cited
  sources and runs one bounded repair call; accepts only citation-preserving, non-abstaining
  replies.
- `STRATA_ASK_ABSTAIN_GUARD` — when the draft abstains, matches question rare terms and
  underscore/hyphen identifier variants in cited sources; one rescue call only if evidence
  exists.

## 5. New retrieval flags (default off, unmeasured)

- `STRATA_LLM_RERANK_SPECIFICITY_WEIGHT` (0.0..=1.0, default 0.0): blends an IDF content-coverage
  score (sig4 definition: unigram IDF coverage + best-chunk IDF + bigram IDF + 2× distinctive
  terms + 1.5× rare terms in title, df over the shortlist) into the final CE document score
  (`ce = ce + weight * normalised_specificity`); weight 0 skips the computation.
- `STRATA_LLM_RERANK_RARE_CHUNK` (bool): representative chunk prefers chunks covering the
  question's rare/numeric/identifier terms, then question-term overlap, then dense similarity;
  included in `ce_max_passages` for k ≥ 2.

## 6. Configuration to measure next (NOT yet measured)

Retrieval (bench pod):
- **no gold-label source filter.** `question.source_types` describes the expected documents, so
  sending it as `QueryRequest.sources` leaks the answer key. `run.py` no longer has the flag;
  `replay_retrieval.py --oracle-sources` keeps it as a declared diagnostic upper bound only.
- `STRATA_LLM_RERANK_SCREEN_DOCS=2500–3000`, `SHORTLIST_DOCS=SCREEN_DOCS`,
  `ORIG_DENSE_DOCS=2200`, `HEAD_DOCS=200`, `LLM_SCREEN_DOCS=0` (or 3000 union — measured 26/50
  earlier), `SCREEN_DENSE_CHUNK=true`, `CE_MAX_CHUNKS=2`, `CE_RICH_FLOOR=true`,
  `SCREEN_DIRECT=false` (or true only with deep docs off), `IVFFLAT_PROBES=64`, graph/expand/
  research on.
- trial flags one per replay: `SPECIFICITY_WEIGHT=0.2–0.5`, `RARE_CHUNK=true`,
  `SCREEN_DEEP_DOCS=3000/50/200`.

Answer (operator pod env — reset the invalid ones first):
- reset `STRATA_ASK_VERIFY=off`, `STRATA_ASK_CHECKLIST=off`, `STRATA_ASK_SOURCE_MATCH=off`,
  `STRATA_ASK_EXPANSION_FAIR=false`, `STRATA_ASK_CONTINUE_TRUNCATED=false`, then measure on a
  real 50-doc snapshot (`run.py --snapshot-out` or zero50 snapshot) with `--draft-from`:
  `source-match select --max-docs 20`, `verify=supplement|aggregate`, `checklist=quotes`,
  `fact-quotes`, `tally`, `grounding`, `abstain-guard`, `expansion-fair`, `continue-truncated`.

Gates: (1) same-draft answer replays on a real 50-doc snapshot (paired W/L/T); (2) 50-row
retrieval replay with streaming log capture (target ≥30/50, no loss vs 26/50 baseline);
(3) 44 partial multi-gold rows; (4) one full 500 at concurrency 2 with retries, official
scorer + judge controls; record `results/<date>-vN/full-500/` + `RESULTS.md`; then
`nonagentic_homepage` `rag.html` + 10 locales + chart.

## 7. Remaining work / not done

- No bench run with this lane: every score claim in §6 is a hypothesis until the gates pass.
- Not implemented: M4 decompose-extract; a deep route for the 6 rows whose gold dense rank is
  >12 000 (`qst_0184, 0298, 0220, 0267, 0234, 0437`); prompt-level anti-hedge / "newer
  governs" restriction (9/16 full-recall-wrong rows hedge; 3 over-apply the newer rule);
  multi-gold completeness beyond the fact-quote pass; DB-backed integration test for the
  `sources` filter (unit tests assert SQL text and binds only).
- `sources` stays a product request facet for callers; no scored benchmark run may set it.

## 8. Reproduce

```bash
# offline harness tests
cd eval/enterpriserag && uv run pytest -q && uv run ruff check . && uv run basedpyright
# preflight (compile + clippy) is GitHub-hosted on a lane/** push
# same-draft answer ablation (needs a replay with draft_reply, e.g. a new run)
uv run python replay_answer.py --snapshot runs/zero50_snapshot.jsonl --prompt v11 --draft-from runs/prev --verify supplement --out runs/new
# retrieval replay with streaming log
uv run python replay_retrieval.py --ids data/zero50.txt --llm-rerank --expand --research --graph \
  --server-log podlog.txt --out runs/zero50_v13
```

## Addendum 2026-12-30: document grading and measured dead ends

`STRATA_LLM_RERANK_GRADE_DOCS` (default 0 = off, max 200) and `STRATA_LLM_RERANK_GRADE_CONCURRENCY`
(default 4): `src/grade.rs`. After the cross-encoder final selection the chat model grades each top
document 0-3 on its whole text and the ranking is stably re-ordered by grade. One chat call per
document, 120 s budget, fail-soft.

Offline evidence, run outside the service on recorded rankings of previously zero-recall rows. It
is not a benchmark score, and there were no easy-row controls:

- 21 rows with gold in the returned 50: gold graded 3 on 21 of 21; its position improved on 9,
  never worsened. Grade 3 is given freely (3 to 44 of the 50), so it only separates part of the list.
- Gold ranked below 50 (6 of 48 rows): one row was graded before the probe was stopped to take load
  off the shared chat provider; gold moved from position 52 to 25. The other five are unmeasured.

Tried and not built:

- Blind per-source candidate quotas: 37 -> 38 of 54 rows at +200 documents per source.
- IDF-weighted document lexical search: adds 1 row in 40 to the dense top 2,500.
- Source-styled hypothetical excerpts (9 per question): +3 rows in 47 at 300 per source over the
  dense top 2,500, at ~2,700 extra documents to screen.
- A source prior predicted from the question: top-1 accuracy 0.40; about +2 rows in 48.

Ceiling: with only the gold documents as context the same answer model scored 96.6 to 97.4, so 0.99
is not reachable by retrieval changes alone.

Grading adds up to `GRADE_DOCS` chat calls per question on a provider production also uses. Agree
an isolated provider or a quiet window before any replay.
