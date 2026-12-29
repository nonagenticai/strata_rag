# Strata RAG quality: plan v2 — what the v11 answers say and what to build next

Status: plan (2026-12-27). Follow-up to [`erb-quality-plan.md`](erb-quality-plan.md) (#189,
merged 2026-12-27). Same scope: raise EnterpriseRAG-Bench combined from **80.31** (v11,
`sha-b052315`) toward 90 with the same models (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`,
`Qwen4-35B-A3B-FP8`) and the same 511,794-document store.

This document records what reading the v11 answers changed. Two recommendations of #189 are
withdrawn; one is reversed.

## 1. State (verified 2026-12-27 20:00 UTC)

- Best proven: **v11, 80.31** (500/500 scored, 0 errors). `main` is v16 (`4bbab78`), which is a
  regression on its 179 completed rows (paired recall 87.71 % vs v11 91.62 %, 4 W / 11 L).
- Bench stack is up in namespace `strata-rag` (strata-bench 10.42.0.160, pg-bench 10.42.0.134,
  ir-proxy 10.42.0.148). The tunnel and judge shim are stopped; no benchmark process runs.
- #189 is merged; none of WP1–WP5 has started. `nonagentic.ai/rag` shows v11.

## 2. New evidence (v11 `score.json`, `results.jsonl`, `answers.jsonl`, bench Postgres)

### 2.1 Loss, recomputed

| bucket | rows | loss (pts) |
|---|---:|---:|
| zero-recall wrong | 50 | 10.00 |
| full-recall wrong | 15 | 3.00 |
| partial-recall wrong | 13 | 2.60 |
| full-recall incomplete | 45 | 1.92 |
| partial-recall correct, incomplete | 32 | 1.27 |
| no-gold wrong | 3 | 0.60 |
| zero-recall correct | 4 | 0.29 |
| **total** | 500 | **19.69** |

(#189's table splits the same rows 16/12 between full- and partial-recall wrong; one row's
bucket differs, the loss is the same.)

### 2.2 The 50 zero-recall wrong rows are three different failures

A surface read of the 50 v11 answers:

- **~15 abstain**: "the available documents do not contain …", "no source describes …".
- **5 hedge**: "the corpus contains multiple distinct …", "does not specify a single …".
- **~30 answer from a near-duplicate** with a different value. Examples:
  - `qst_0178` answers 0.98 (confluence "Hosted Inference v4 — Adaptive Quantization & Fallback:
    Release Notes"); the gold is 0.92 (github "introduce-kernel-stability-thresholds-and-precision-
    annealing-with-kv-sync-guard").
  - `qst_0180` answers "Turnstile safety lane"; the gold is "TrafficEscrow".
  - `qst_0184` answers Odin Healthcare (fireflies); the gold is CytoHealth (gmail).
  - `qst_0234` answers 0.5 → 5 → 25 → 100 %; the gold is 10 → 20 → 40 → 80 → 100 %.

The near-duplicates are not different customers or entities: they are other versions, releases
and sources of the same topic.

### 2.3 Near-duplicates share the question's rare terms — lexical matching cannot separate them

Measured on the 50 gold documents and the 367 documents the v11 answers cited (both fetched from
the bench Postgres):

- 40 of the 50 questions contain a rare term (capitalised name, number, date, identifier); for
  those 40 the gold document contains 80 % of them (median 100 %).
- Of the 38 rows where the gold contains the terms, the cited near-duplicate documents contain
  **all** of them in 34 rows and none in 1.
- Question content-term overlap: the gold document beats the best cited document on 19 rows,
  ties on 8, loses on 23 (mean 0.57 vs 0.59).

**Withdrawn: #189 WP4.3 (rare-term lexical leg).** Its premise — "the gold document names the
question's entity; its near-duplicates name another" — is false on this corpus.

### 2.4 The pool holds the gold for most of the bucket; the selection drops it

Gold-document dense rank, best chunk (`/private/tmp/erb_diag/docpool_ranks.json`, 39 of the 50):

| rank of the gold document | rows |
|---|---:|
| ≤ 400 | 8 |
| ≤ 1,600 | 18 |
| ≤ 3,000 | 23 |
| ≤ 12,000 (the v11 pool) | 33 |
| > 12,000 (outside the pool) | 6 |

The six outside the pool: `qst_0184` 14,835, `qst_0298` 17,392, `qst_0220` 27,783, `qst_0267`
61,577, `qst_0234` 78,813, `qst_0437` 123,445.

In the v12 retrieval traces (28 zero-recall rows, shortlist 3,000 docs): the gold document was in
the shortlist on 20 rows, in the final 50 on 15.

### 2.5 The harness cannot tell "not retrieved" from "retrieved but not cited"

`run.py` writes `n_gold_retrieved` after `cited_docs_only` has filtered `results` to the chunks
the answer cited (`eval/enterpriserag/run.py:739-754`). A row whose gold document was in the
top-50 but not cited is recorded as zero-recall. Every zero-recall number in this campaign —
and in #189 — mixes the two. Record the pre-filter recall beside the cited recall.

### 2.6 The 15 full-recall-wrong rows are hedging, not missing retrieval

The gold document is cited and the answer still lists several conflicting values (`qst_0064`,
`qst_0128`, `qst_0149`, `qst_0168`, `qst_0222`) or picks the near-duplicate's value (`qst_0087`:
"5 seconds" where the gold is 5 minutes). The judge scores hedging as wrong.

### 2.7 The one measured retrieval win is the cross-encoder final selection

The v12 retrieval diag (CE over the 600-document shortlist, full chunk text) put the gold in the
final 50 on 15 of 28 zero-recall rows; the CE lab on 4 rows ranked the gold document 0/19/18/3
of 600. Cost: 600 documents ≈ 80 s per question at the shared rerank host (~7.5 docs/s).

**Changed: #189 WP1 said to turn `STRATA_LLM_RERANK_FINAL_CE` off by default.** It is the only
retrieval change with a positive measurement. Keep it, and re-measure it on the 50 before any
tuning.

## 3. What to do, in order

### S0 — measure the ceiling first (½ day)

1. `devset.py`: freeze `dev120.jsonl` from the v11 `score.json` (#189 §3.1). The other 380 rows
   are the holdout — do not tune on them.
2. `paired.py`: W/L/T and mean delta per bucket against v11.
3. `run.py`: record `doc_recall_retrieved` before `cited_docs_only` beside `doc_recall`; retry
   502/503/ReadTimeout (3 attempts, 5/20/60 s); record `attempts` and `stage_errors`.
4. **Oracle answer replay** on the 50 zero-recall rows: answer-only, gold document forced into
   the prompt. Gives the answer-stage ceiling of the 10.00 points.
5. **Retrieval replay** on the same 50: gold position at pool → shortlist → picks → final 50.

Stop rule: if the oracle gets fewer than half of the 50 right with the gold document in the
prompt, retrieval work cannot reach 90 and the answer stage becomes the whole programme.

#### S0 results (2026-12-28)

Built and tested in `eval/enterpriserag/`:

- `devset.py` froze `data/dev120.jsonl` + `data/dev120.manifest.json` from the v11 scored rows
  (30 zero-recall wrong, 16 full-recall wrong, 20 full-incomplete, 20 partial recall, 20
  controls, 10 no-gold, 4 zero-recall correct; sha256-ordered, seed 20261227).
- `paired.py`: paired W/L/T + mean delta of two `score.json` runs, overall and per bucket.
- `run.py`: retries of transient ask/query failures (HTTP 502/503/504, transport errors;
  `--retries 3`, backoff 5/20/60 s), `attempts`, `error_kind`, `stage_errors` (retried attempts
  and server-reported `expansion_fallback`/`scaffold_fallback`), and the pre-citation-filter
  recall (`doc_recall_retrieved`, `n_gold_retrieved_prefilter`,
  `invalid_extra_docs_prefilter`, `n_documents_retrieved_prefilter`) beside the cited recall.
- `replay_answer.py` + `snapshot.py` + `prompts.py`: answer-only replay from a recorded
  snapshot or the gold documents (`--gold-only`), rendering the server's exact synthesis prompt
  (`src/ask.rs`) with named prompt variants (`v11`, `v16`) and post-processing the reply like
  `/api/ask`. `tests/test_replay_answer.py` checks the `src/ask.rs` prompt literal is one of the
  variants, so a server prompt edit cannot drift from the replay silently.
- `replay_retrieval.py`: `POST /api/query` replay with gold positions, the selector funnel from
  the `RUST_LOG=strata::selector=debug` log (`shortlist` / `chosen` positions, mapped to dsids
  through the bench Postgres), and `--snapshot-out` for `replay_answer.py`. Rows are appended as
  they complete, so a stopped replay resumes where it stopped.

**Oracle (answer-only, the gold document(s) forced as the only prompt source), the 50 v11
zero-recall-wrong rows** — `results/2026-12-28-s0-oracle/`:

| prompt | correct | completeness | combined |
|---|---:|---:|---:|
| v11 (`sha-b052315`) | 49/50 (98.0 %) | 95.5 | **95.5** |
| v16 (`main 4bbab78`, v13 clauses) | 48/50 (96.0 %) | 93.0 | 91.0 |

The stop rule passes: with the gold document in the prompt the answer stage answers 49 of 50
correctly (combined 95.5 vs the v11 full-recall bucket's 94.8), so the 10.00-point zero-recall
bucket is a retrieval/selection loss, not an answer-stage ceiling. The one v11-prompt failure is
`qst_0437` — a multi-document counting question (9 postmortems, "which Redwood team was assigned
the most follow-up action items"): the model counted from the gold documents and still named the
wrong team (SRE, 10) instead of Platform (16), an aggregation failure rather than a missing fact.
The v16 prompt scores 4.5 combined points lower on the identical sources (5 rows worse, 1
better): the v13 clauses cost quality even with perfect retrieval, confirming S1.

**Retrieval replay (the same 50, the current bench stack: v16 image, `STRATA_LLM_RERANK_FINAL_CE=true`,
screen 3,500 docs, head 600 / final 840, orig-dense 400, expand + research + graph on, concurrency 1)**

The replay started (concurrency 1, `replay_retrieval.py --ids <the 50> --out /private/tmp/s0_retrieval50`),
completed 1 of 50 rows (`qst_0031`: gold in the final top-50, recall 1.0), and was stopped:
the shared MLX rerank host is serving live production traffic (two tenants, several
`/api/query` requests per second on `strata-rag`), and the bench query's 840-document
cross-encoder plus chunk rerank pushed production `rerank_ms` from ~0.8-1.5 s to 10-16 s while
it ran. The replay resumes from `/private/tmp/s0_retrieval50/results.jsonl` (`--resume`) in a
quiet window; until then the funnel evidence stays what §2.4/§2.7 already measured: the offline
exact dense ranks for all 50 (`<=400`: 16, `<=1,600`: 28, `<=3,000`: 34, `<=12,000`: 44,
`>12,000`: 6) and the v12 retrieval traces (gold in the 3,000-document shortlist on 20/28 rows,
in the final 50 on 15/28).

#### Oracle470 and prompt variants (2026-12-28, later the same day)

The 50-row oracle was extended to every gold-document row (470 of 500; `results/2026-12-28-oracle470/`):
the gold document(s) forced as the only prompt source, official scorer.

| prompt | combined | correctness | completeness |
|---|---:|---:|---:|
| v11 (`sha-b052315`) | **96.6** | 98.72 | 97.38 |
| v17 (v11 + completeness/detail/source-commitment rules) | 96.28 | 98.72 | 97.09 |

The answer-stage ceiling with perfect retrieval is **96.6**, not ~99: 6 wrong rows and 48
incomplete rows remain even with only the gold documents in the prompt. By type (v11): basic
98.39, semantic 97.67, intra_document_reasoning 97.5, project_related 87.41, constrained 99.41,
conflicting_info 92.95, completeness 87.75, miscellaneous 99.17. The losses are specific-detail
omissions (a PR name, an SLO number, a support instruction), multi-document aggregation
(project_related/completeness) and the 6 wrong rows (counting across 9 postmortems, one value
swap). v17 is a wash on the 470 (26 W / 29 L / 415 T) though it gains on the 50-row subset
(95.5 -> 96.83); v18 (detail rule) 96.33, v19 (concise contract) 95.75, and a second verify
pass 94.83 (it made the model refuse one correct answer) on the same 50 rows.

So 98.9 needs both halves: retrieval must put the gold documents in the prompt for essentially
every row (v11: 372/470 full recall, 44 partial, 54 zero), and the answer stage must climb from
96.6 toward 99 with a mechanism stronger than prompt wording.

#### Retrieval: cross-encoder screen over the min-rank document order (2026-12-28)

The CE screen branch scored the fused order with a 240-char excerpt. Measured on the
zero-recall rows (ce_lab, `s0_ce600`): title + 240-char excerpt ranks the gold document
214-1508th of ~1,600, while the full representative chunk ranks it 0-19th of 600; CE over the
dense top-600 with full chunks puts the gold document in the top 50 for 20 of 29 measured rows.
`strata_rag` #192 (merged, image `sha-4c29b67`): the CE screen now reads `llm_screen_doc_order`
(rank-major head, dense heads, min-rank tail) and scores `rerank_passage(title, whole chunk)`.
Bench stack (gitops #5969): `STRATA_LLM_RERANK_SCREEN_DOCS=1500`, `SHORTLIST_DOCS=50`,
`LLM_SCREEN_DOCS=0` (the CE screen replaces the LLM screen), `FINAL_CE=true`. Retrieval replay on
the 50 zero-recall rows running.

### S1 — restore v11 (½ day; #189 WP1)

Revert the two v13 prompt clauses (`src/ask.rs:101-102`: "sources are numbered in relevance
order" and "answer from that source alone"). Keep the CE final selection (see §2.7).

Gate: answer-only replay on the 11 regressed rows returns to v11 recall with no correctness
loss.

### S2 — answer-stage commitment (the 15 + ~30 rows; 3.00 + ~6.00 pts)

The answer sees 50 documents, most near-duplicates, and nothing says which one the question was
written from. Two changes, measured separately:

1. **Prompt rule, no new call**: answer from the single source whose wording, date and specifics
   match the question; when sources disagree, state the value from the source that matches the
   question's description in all its specifics and do not list the alternatives. (The v13 rule
   failed because it also asserted a false ordering; the rule without that claim is untested.)
2. **Deterministic source-match line** in the prompt: for each source, the question terms it
   contains and its CE score, sources ordered by CE score. The model then has a factual basis to
   commit.

Gate: answer-only replay on the 15 full-recall-wrong + 30 near-duplicate rows + 20 controls:
≥ 8 of 15 fixed, ≤ 1 control lost.

### S3 — retrieval (the 23 in-pool rows + the 6 out-of-pool rows)

- **In-pool**: CE final selection over the shortlist (full chunk text, representative chunk),
  shortlist size 600 → 840 measured against the cost.
- **Out-of-pool (6)**: gold outside the 12,000-chunk dense pool. Widen the pool to 24,000
  (`MAX_CANDIDATES`) or add a title-dense pass; check the CE ranks them once they are in the
  shortlist.

Gate: retrieval-only on the 50: gold in the final 50 for ≥ 30 of 50 (v12 traces: 15).

### S4 — completeness (3.19 pts) and multi-gold (2.60 pts)

As #189 WP3: inclusive wording, aggregation detection for all/every/list, per-item checklist.

### S5 — proof and publication

Full 500 at concurrency 2 with retries, 0 errors; official scorer + judge controls; record
`eval/enterpriserag/results/<date>-vN/full-500/` + `RESULTS.md`; then `rag.html` + 10 locales +
chart; `make verify`; PR.

## 4. Honest ceiling

- Answer stage with the gold document present: v11's recall-100 bucket is 96.4 % correct,
  combined 94.8 — that is the answer-stage ceiling.
- Retrieval: the CE final selection recovered 15/28 zero-recall rows; 6 of the 39 traced rows
  have their gold outside the pool.

80.31 + 0.6 × 10.00 + 0.5 × (3.00 + 2.60) + 0.3 × 3.19 ≈ **89.3**.

90 is the top of the range, not the middle. If S0's oracle is below 50 %, report that instead of
running the campaign.

## 5. Budget

| stage | wall-clock | notes |
|---|---|---|
| S0 | ½ day | replay only; oracle is 50 answer-only calls |
| S1 | ½ day | dev120 answer-only replay |
| S2 | 1 day | answer-only replays |
| S3 | 1–2 days | retrieval replays at concurrency 1–2 |
| S4 | 1 day | answer-only replays |
| S5 | 20–24 h | one full 500 run at concurrency 2 |

Total ≈ 5 days plus one full run.

## 6. Reproduce the §2 measurements

- Buckets: join `eval/enterpriserag/results/2026-12-26-v11/full-500/score.json` (`question_scores`)
  with `results.jsonl` (`n_gold`, `n_gold_retrieved`) and `data/questions.jsonl`.
- Answers: `/private/tmp/erb_v11_full/answers.jsonl` (not committed).
- Gold and cited document texts: bench Postgres `documents` + `chunks` by `source_id` (the ERB
  `dsid_*`), e.g. `select source_id, source, title from documents where source_id in (…)`.
- Pool ranks: `/private/tmp/erb_diag/docpool_ranks.json`; v12 traces: `traces_v12.json`,
  `ce_lab_full.json` in the same directory.

## 7. Implementation — lane/erb-quality-098 (2026-12-29)

Status: code landed on `lane/erb-quality-098` (code head `7b3e257`, merged `origin/main`
`8913bee` at `932cc02`; the record docs commit lands on top), **not measured**; bench stack
stopped (replicas 0). Full record:
[`erb-quality-implementation.md`](erb-quality-implementation.md) — slice commits and flags,
always-on behaviour changes vs flag-gated ones (off-path scope), recommended bench
configuration with replay commands, honest ceiling, remaining work, and reproducibility.
Summary:

| slice | findings | commit | new flags (default off / unchanged unless noted) | Rust tests added |
|---|---|---|---|---|
| answer-fixes | F2, F4, F9, F10, F11 | `543142e` | `STRATA_ASK_EXPANSION_FAIR`, `STRATA_ASK_CONTINUE_TRUNCATED` | +13 |
| retrieval-fixes | retrieval 1–7 | `dfc93a7` | `STRATA_LLM_RERANK_SCREEN_DIRECT`, `STRATA_CANDIDATE_MIN_RANK_WEIGHTED` | +19 |
| source-match | M1 + M3 | `de32a62` | `STRATA_ASK_SOURCE_MATCH`, `STRATA_ASK_SOURCE_MATCH_DOCS`, `STRATA_ASK_MAX_DOCUMENTS` | +12 |
| checklist | M2 | `1a657d7` | `STRATA_ASK_CHECKLIST` | +15 |
| retrieval-design | retrieval 8–11 + IVFFlat knob | `2970452` | `STRATA_LLM_RERANK_CE_MAX_CHUNKS`, `STRATA_LLM_RERANK_DOC_PREFIX`, `STRATA_GRAPH_MAX_BRIDGE_DOCS`, `STRATA_IVFFLAT_PROBES` | +17 |
| agg-retrieval | R1 | `8165d2a` | `STRATA_ASK_AGG_RETRIEVAL`, `STRATA_ASK_AGG_MAX_DOCUMENTS`, `STRATA_ASK_AGG_STEP_TOP_K`, `STRATA_ASK_AGG_SCORE_DELTA` | +11 |
| harness-parity | F7 snapshot budget parity | `9ce800e` | none in Rust (Python `--context-max-chars`, `--expansion-fair`, `--top-docs`) | 0 (Python 157→171) |
| validation fixes | validation blockers 1–2, should-fixes 3–6, nits 8–10 | `7b3e257` | none new | +9 net |

Not every existing configuration is byte-identical with the new flags off: the always-on
changes (CE over the whole shortlist when `FINAL_CE` is on; document-counted min-rank pool;
nearest-chunk final CE passage; graph merge/bridge-chunk semantics; fail-soft `rerank_batched`
and screen/selector time in `SearchTimings.search`; numeric question terms and query slot
sharing) are listed with reasons under "Off-path scope" in the implementation record.

Lane lib tests: 619 passed, 0 failed, 2 ignored (after merging `origin/main` `8913bee` and the
validation fixes). Python eval suite: 175 passed. Recommended next measured config keeps
`STRATA_ASK_VERIFY=supplement`, `STRATA_LLM_RERANK_SCREEN_DOCS=1500`, `FINAL_CE=true`,
`SHORTLIST_DOCS=1500`, `HEAD_DOCS=200`, `ORIG_DENSE_DOCS=2200`, `SCREEN_DENSE_CHUNK=true`,
`SCREEN_DIRECT=true`, `STRATA_ASK_EXPANSION_FAIR=true`, `STRATA_ASK_CHECKLIST=quotes`,
`STRATA_ASK_SOURCE_MATCH=rank`, `STRATA_ASK_CONTINUE_TRUNCATED=true`; `ASK_VERIFY=aggregate`,
`CHECKLIST=repair`, `SOURCE_MATCH=select` + `MAX_DOCUMENTS`, `AGG_RETRIEVAL=topics`,
`CE_MAX_CHUNKS`, `CE_NEAREST_CHUNKS`+`CE_RICH_FLOOR`, `DOC_PREFIX`, `SCREEN_DEEP_*`,
`LLM_SCREEN_DOCS`, `CANDIDATE_MIN_RANK_WEIGHTED` are measure-first replays. Ceiling unchanged
(§4): oracle470 96.6 (v11) / 97.37 (additive); 98 needs the answer stage above the measured
oracle ceiling and ~100 % doc recall; realistic landing of measured/cheap mechanisms 88–92;
judge noise ~±0.5 pt. No new measured score is claimed.
