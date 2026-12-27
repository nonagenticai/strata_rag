# Strata RAG quality: plan for the next stage

Status: plan (2026-12-27). Continues [`erb-performance-plan.md`](erb-performance-plan.md)
(§8–§10 cover v8–v16). Scope: raise EnterpriseRAG-Bench quality (combined **80.31 → 90**) with
the same models — `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `Qwen4-35B-A3B-FP8` — and the same
511,794-document store. No re-ingest, no model change.

## 0. State when the plan starts

- The v16 full-corpus run was stopped at 385/500: rows 180–385 (206 rows) failed with HTTP
  502/503 from the chat upstream and `ReadTimeout`; 179 rows completed (175 basic, 4 semantic).
  Tunnel and judge shim stopped; the bench stack (`strata-rag` namespace: `pg-bench`,
  `strata-bench`, `ir-proxy`) stays deployed.
- Best proven result: **v11, `sha-b052315`, combined 80.31** (500/500 scored, 0 errors):
  correctness 83.80 %, completeness 85.34 %, recall 84.58 %, extras 2.90.
  `nonagentic.ai/rag` (10 locales) shows v11; nothing to update until a run beats it.
- `main` is at `4bbab78` (v16). It is **not better than v11**: see §1.2.

## 1. Diagnosis: why the score is stuck at ~80

### 1.1 Where the 19.69 points are (v11, per-question `score.json`)

| bucket | rows | loss (pts) | what it is |
|---|---:|---:|---|
| zero-recall wrong | 50 | 10.00 | gold document not cited |
| full-recall wrong | 16 | 3.20 | gold cited, answer picks a near-duplicate value / hedges |
| partial-recall wrong | 12 | 2.40 | multi-gold rows missing gold documents |
| correct but incomplete | 77 | 3.19 | correct, omits requested facts (45 full-recall + 32 partial) |
| no-gold wrong | 3 | 0.60 | info_not_found over-answered |
| zero-recall correct | 4 | 0.29 | |
| **total** | | **19.69** | 1 point = 5 questions at combined 100 |

Reaching 90 needs ~48 questions' worth of the 81 wrong + 77 incomplete rows fixed — essentially
the whole zero-recall bucket plus most of the answer-stage losses.

### 1.2 v12–v16 regressed: the current main is not a baseline

Changes since v11: cross-encoder final selection over the shortlist
(`STRATA_LLM_RERANK_FINAL_CE`, replacing the LLM final ordering), wider original-dense head
(400), source-type label, CE passages from the nearest chunks (v13, reverted in v16 to the
representative chunk), 4 HyDE + 8 rewrites (v13, reverted in v15 to 2 + 4), and the v13
synthesis-prompt rewrite ("the sources are numbered in relevance order ([1] is the closest
match)"; "answer from the single source… do not list the other sources' figures").

Measured on the 179 rows the v16 run completed, paired against v11 on the same rows:

| metric | v11 | v16 (179 rows) |
|---|---:|---:|
| document recall | 91.62 % | 87.71 % (4 W / 11 L / 164 T) |
| e2e median | 491.7 s | 836.1 s |
| rerank stage median | 277.2 s | 680.7 s |
| search stage median | 86.0 s | 70.5 s |

- **All 11 lost rows cite a near-duplicate document instead of the gold.** qst_0152 gold
  `slack · eng-infra` cited `slack · eng-sre` (rack 14 instead of rack 4); qst_0139 gold
  `hubspot · DiffSmith Labs` cited `Lighthouse Code Guard` / `LintLane Technologies`; qst_0146
  gold `github · KV freelist defragmenter` cited `compact-block-allocator`; qst_0126 gold
  `fireflies · IronCrest Bioinformatics` cited `Acme Modernization · Redwood`. v11 cited the
  gold on all 11.
- The v13 prompt's two clauses are the likely cause: "sources are numbered in relevance order"
  is false (the order is the CE/selector order and puts near-duplicates first), and "answer
  from that source alone" collapsed cited documents from 4–100+ (v11) to 1–10 — the answer
  cites the one source it chose, which is a near-duplicate.
- The cross-encoder final selection over ~840 documents tripled the rerank stage
  (277 s → 681 s median) and its recall gain is unproven: the v12 retrieval-only diag on 28
  v11 zero-recall rows put the gold in the CE top-50 for 15 (54 %) and in the 3,500-document
  screen order for 22 (79 %).
- The v13 answer pilot on the 16 v11 full-recall-wrong rows fixed 6/16 (combined 35.42, +1.13
  points on the 500 scale) — the only positive measurement of the v12–v16 bundle.

### 1.3 The real bottleneck is selection among near-duplicates, not dense recall

- Exact dense rank of the gold chunk among 2.5 M chunks (v11 analysis of the 54 zero-recall
  rows): ≤ 400 for 16, ≤ 1,600 for 30, ≤ 4,000 for 40, ≤ 12,000 for 48. The 12,000-chunk
  candidate pool covers ~89 % of them. IVFFlat `probes=64` returns 45/54 in the top 12,000
  (`probes=128`: 47/54) — ANN recall is a 3–5-row issue, not the cause.
- The corpus is built from shared templates across customers, teams, regions and dates (many
  `slack · <channel>` incident threads, `hubspot · <company>` notes, `fireflies · <company>
  quickstart` calls, `github · <feature>` issues). The gold differs from its near-duplicates by
  the named entity, the numbers and the date — exactly the terms the question quotes.
- The funnel drops the gold after the pool: the screen order carries 79 % of the zero-recall
  rows' gold docs, the CE top-50 54 %. When the gold is in the answer prompt the answer still
  cites it only about half the time (4/15 recovered in the v16 sample; 15/28 in the
  retrieval-only diag).
- The answer prompt carries 50 documents plus up to 160,000 characters of document context,
  mostly near-duplicates; the model must disambiguate without a reliable ranking signal.

### 1.4 Measurement is currently unreliable

- **Silent degradation**: a failed screen batch (40 picks of 500 docs) is skipped, not retried;
  a research query timeout drops the list; an expansion JSON overflow drops the whole expansion
  (v14 pilot: `expected ',' or ']'`); a failed CE falls back to the LLM. Each of these turns a
  transient service error into a silent recall loss.
- **Service saturation**: at concurrency 6 the shared MLX reranker and the chat service saturate
  — 206 of 385 v16 rows errored on HTTP 502/503/ReadTimeout after 23:13 UTC, and the same code
  recovers 7/14 zero-recall rows in a quiet replay vs 4/15 in the loaded run.
- A full run takes 13–20 h; the last five iterations were each tested on a full run (or not at
  all), which is why regressions shipped.

## 2. Principles for the next stage

1. **A full run is a proof, not an experiment.** Every change passes a fixed dev set first.
2. **One change per experiment**, with a paired score against the v11 per-question baseline.
3. **No silent degradation.** Transient errors retry; a row that degraded is flagged
   (`stage_errors`), never averaged in as a clean result.
4. **Deterministic ranking beats LLM listwise ordering** where measured; the chat model is for
   synthesis and entity-aware selection only where the dev set shows a win.
5. **Optimise correctness, then completeness.** `combined = completeness if correct else 0`;
   document recall is computed on cited documents after `cited_docs_only`; extras cost nothing.
6. **Cheap replays first**: answer-only (minutes), retrieval-only (minutes), dev pilot (≈1 h),
   full 500 (proof only).

## 3. Build first: the measurement loop

### 3.1 Fixed dev set (`eval/enterpriserag/data/dev120.jsonl`, script `devset.py`)

Stratified from the v11 scored rows (per-question `score.json`), deterministic sample, fixed for
the whole campaign (keep a held-out slice for the final check):

| bucket | v11 rows | dev rows |
|---|---:|---:|
| zero-recall wrong | 50 | 30 |
| full-recall wrong | 16 | 16 |
| correct but incomplete (full recall) | 45 | 20 |
| partial recall (wrong 12 + incomplete 32) | 44 | 20 |
| controls: full recall, correct, complete | 311 | 20 |
| no-gold (high_level + info_not_found) | 30 | 10 |
| zero-recall correct | 4 | 4 |
| **total** | 500 | **120** |

`paired.py` reports W/L/T and the mean delta per bucket against
`eval/enterpriserag/results/2026-12-26-v11/full-500/score.json`.

### 3.2 Replay tools (`eval/enterpriserag/`)

| tool | what it runs | cost for 120 rows |
|---|---|---|
| `replay_answer.py` | recorded retrieval snapshot (top-50 docs + texts) → answer prompt variant → judge | 10–15 min |
| `replay_retrieval.py` | `/api/query` only + selector debug positions (pool / screen order / picks / shortlist / CE / top-50) + stage seconds | 10–20 min |
| `pilot.py` | `run.py` + `score.py` on the dev set at concurrency 2 | ≈1 h |
| full run | 500 questions, concurrency 2, retries | 13–20 h |

### 3.3 Harness and server reliability (before any measurement)

- `run.py`: retry 502/503/ReadTimeout (3 attempts, backoff 5/20/60 s); record `attempts` and
  `error_kind`.
- Server: retry a failed screen batch once; on a second failure flag the row `degraded` and
  count it; retry an expansion parse failure once; count research timeouts in the response.
  No silent 40-pick loss.
- Bench stack at **concurrency 2** (not 6): the shared MLX/chat services serialise; concurrency
  6 buys nothing and causes 502s.

## 4. Work packages (ordered by expected value per hour)

### WP1 — Re-establish v11-level behaviour (≈0.5 day)

- Synthesis prompt: remove the v13 clauses — "the sources are numbered in relevance order ([1]
  is the closest match to the question)" and "answer from that source alone; do not list the
  other sources' figures". Restore the v11 source-selection wording (match the named
  document/plan/period; never blend or average conflicting figures; state earlier/superseded
  values explicitly). Keep the source-type label (`… · slack · eng-security`) and the v11
  abstention scan.
- `STRATA_LLM_RERANK_FINAL_CE=false` by default; back to the v11 final selection until the CE
  screen wins on the dev set.
- Request config back to v11's (`top_k=50`, `candidate_pool=12000`, `rerank_candidates=12000`,
  `STRATA_LLM_RERANK_LLM_SCREEN_DOCS=3000`, `BATCH_DOCS=500`, `SCREEN_PICK=40`,
  `FINAL_DOCS=400`, `FINAL_HEAD_DOCS=200`, `HEAD_DOCS=200`, `FINAL_INCLUSIVE=true`).
- **Gate**: answer-only replay on the 11 regressed rows + 16 full-recall-wrong rows returns to
  v11 recall with no correctness loss; dev120 pilot ≥ 80.3.

### WP2 — Source disambiguation in the answer stage (16 full-recall-wrong = 3.2 pts; part of the zero-recall bucket)

1. **Source-match call** (one short chat call before the answer): question + the top ~24
   sources as `(number, source type, title, date, first 200 chars)` → "list the source numbers
   whose named entity, period and figures match the question's specifics; NONE if none". Put
   matched sources first in the answer prompt; keep the rest after them.
2. **Adaptive source set**: for single-fact questions pass the top 8–12 documents (full
   context); for all/every/list questions up to 50. Fewer near-duplicates in the prompt → less
   hedging and fewer wrong-source picks.
3. **Verification pass** (measure first): draft → "check every stated figure/name against the
   governing source and every requested item against the sources; revise only if wrong or
   missing".
- **Gate**: answer-only replay on 16 full-recall-wrong + 20 incomplete + 20 controls:
  +1.5 pts on the 500 scale, ≤ 1 control lost.

### WP3 — Completeness (77 incomplete rows = 3.19 pts)

- A fact-checklist instruction/output: enumerate each requested item and its exact value from
  the sources (the v11 prompt has a version; 45 rows still miss exactly one fact).
- Multi-gold rows: inclusive wording, `top_k=50`, aggregation detection for all/every/list/
  how-many questions (project_related 69.91, completeness 58.20).
- **Gate**: +1.0 on the 20 incomplete + 20 multi-gold dev rows.

### WP4 — Retrieval funnel (50 zero-recall wrong = 10.0 pts)

1. **Funnel table** for the 30 zero-recall dev rows: gold position at pool → screen order →
   screen pick → shortlist → CE → final top-50, from the selector debug log. This decides which
   sub-stage to change.
2. **Cross-encoder screen replaces the LLM screen** (A/B): rank the screen-order documents
   (rank-major head 200 + orig-dense 400 + dense tail → 800–1,200 docs) with
   `bge-reranker-v2-m3` on `title + best chunk` (~400 tokens); keep the top 40–60; for the top
   60 score up to 3 candidate chunks and take the max; then the chunk rerank → top 30–50.
   Deterministic, ≈30–40 s/question at 31 docs/s (vs 6–7 LLM screen calls + 840-doc CE).
3. **Rare-term lexical leg**: the question's rare terms (proper nouns, IDs, numbers, dates,
   quoted strings) → chunks containing ≥ 1 rare term, ranked by rare-term count × IDF, added to
   the RRF pool with its own weight. The gold document names the question's entity; its
   near-duplicates name another.
4. **Passage choice**: representative chunk vs max over up to 3 candidate chunks — measure on
   the dev set (v13/v16 showed each wins on different rows: qst_0008 vs qst_0091).
5. **Screen coverage**: if the funnel table shows the screen order is the loss (79 %), widen
   the orig-dense head / screen order.
- **Gate**: retrieval-only on the 30 zero-recall dev rows: gold in top-50 ≥ 75 % (v11 ≈ 50 %),
  median e2e ≤ 300 s at concurrency 2, no loss on the 20 controls.

### WP5 — Proof and publication

- Full 500 run at concurrency 2 with retries; 500/500 scored, 0 errors; official scorer + judge
  controls (20/20 positive, 0/20 negative, 0/20 citation-only).
- Record `eval/enterpriserag/results/<date>-vN/full-500/` + `RESULTS.md`; then `rag.html` + 10
  locales + chart with the new run only; `make verify`; PR.
- If the run lands below 90, record it and continue the next WP — no re-tuning after the fact.

## 5. Expected value

| bucket | rows | loss | lever | expected |
|---|---:|---:|---|---:|
| zero-recall wrong | 50 | 10.00 | WP4 funnel + WP2 source match | +5 to +7 |
| full-recall wrong | 16 | 3.20 | WP2 source match, adaptive set | +1.5 to +2.5 |
| partial-recall wrong | 12 | 2.40 | WP3 inclusive, aggregation | +1.0 |
| correct incomplete | 77 | 3.19 | WP3 checklist/verification | +1.0 to +1.5 |
| no-gold wrong | 3 | 0.60 | abstention gate | +0.4 |
| **total** | | **19.69** | | **+9 to +12 → 89–92** |

90 needs most of the zero-recall bucket. If the funnel ceiling is ~75 % recovery the score lands
around 87–89; the measured number is what gets recorded.

## 6. What not to do (lessons from v12–v16)

- No knob churn without a dev-set gate (CE passage, expansion counts, head sizes).
- No prompt rule that asserts a false ordering ("sources are numbered in relevance order").
- No change that triples latency without a measured gain (CE over 840 docs).
- No full run as an experiment; stop a run that is erroring (v16 wasted ~8 h after 23:13 UTC).

## 7. First day

1. `devset.py` + `paired.py` from the v11 score.json; freeze `dev120.jsonl`. (2 h)
2. Harness retries + `stage_errors` counters. (2 h)
3. Answer-only replay: v11 prompt vs v13 prompt vs v13-minus-harmful-clauses on the 16
   full-recall-wrong + 11 regressed rows. (2 h)
4. Funnel table for the 30 zero-recall dev rows on the current stack. (2 h)
5. WP2.1 source-match call behind a config flag; replay. (4 h)
