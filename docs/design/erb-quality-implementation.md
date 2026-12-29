# Strata RAG ERB quality — implementation record (lane/erb-quality-098)

Status: implementation record (2026-12-29). Follow-up to
[`erb-quality-plan-2.md`](erb-quality-plan-2.md). This document claims **no new measured
score**: the bench stack is stopped (replicas 0) and none of the slices below has been run on
the full 500.

**Off-path scope.** Every **new** env flag defaults to its pre-change behaviour (most default
off; see the slice table), and with all new flags off the synthesis prompt and expansion path
(`allocate_extra_chunks` fair-off and `build_prompt_mode_ex`) is byte-identical to the pre-slice
code (`fair_expansion_prompt_is_byte_identical_when_off`, `src/config/tests.rs`). It is **not**
true that every existing configuration is unchanged with the new flags off: the retrieval-fixes
and retrieval-design slices landed these always-on behaviour changes (intended, but they alter
existing flag combinations and must be accounted for in a v11-vs-new bench comparison):

- `STRATA_LLM_RERANK_FINAL_CE=true` with a shortlist longer than
  `STRATA_LLM_RERANK_BATCH_DOCS` (the recommended 1500 vs default 400): the cross-encoder
  scores the whole shortlist (`ce_rank_shortlist` over every shortlist document) instead of
  first LLM-screening batches down to `final_docs`; `llm_screen_picks` runs only when
  `STRATA_LLM_RERANK_SKIP_FINAL=true` (honoured on both shortlist branches).
- `STRATA_CANDIDATE_MIN_RANK=true` + `llm_rerank` + `max_chunks_per_document > 0`:
  `min_rank_pool_ids` counts documents instead of chunk ids, so the candidate pool can grow up
  to ~3x.
- `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK=true`: the final CE passage is the screen's
  nearest-chunk body (`final_ce_body`) instead of the representative chunk;
  `STRATA_LLM_RERANK_SCREEN_DEEP_DOCS>0`: the deep-band passage is `evidence_snippet_terms` +
  the dense chunk instead of the old short body.
- `graph: true` / `STRATA_GRAPH_AUGMENT`: bridge chunk selection uses question-term overlap
  (`pick_bridge_chunk`); the merge keeps every base row and caps the result at `top_k` (bridges
  fill only the room below `top_k`, up to `STRATA_GRAPH_MAX_BRIDGE_DOCS`; a full base accepts
  no bridge and a scoreless base never accepts every bridge).
- `rerank_batched` partial failure is fail-soft (`f32::MIN` for a failed batch, error only
  when every batch fails); `SearchTimings.search` now includes the screen/selector time.
- `question_terms` keeps short numeric tokens (changing selector excerpts, representative-chunk
  overlap and graph bridge scoring for numeric questions); auxiliary title/phrase/pair query
  slots round-robin rewrites and research queries.

Everything else is flag-gated by the new flags in the table below.

## 1. Slices landed on lane/erb-quality-098

Lane branch `lane/erb-quality-098`, lane start `6ff2e4c` (on `origin/main`), merged
`origin/main` at `932cc02` (base `8913bee`, #209/#210), validation fixes at `7b3e257` (lane
code head before this record commit; this docs record lands directly on top of it). Slice
branches were merged into the lane locally (`f0a0195` retrieval-fixes, `a67cbb4` source-match,
`a8ffe7e` checklist, `3148a53` harness-parity); the whole lane is one delivery unit and at most
one PR.

| slice | findings | commit | new flags (values, default) | Rust unit tests added |
|---|---|---|---|---|
| answer-fixes | F2, F4, F9, F10, F11 (+ `answer_mode`/`verify`/`finish_reason` on response and `run.py` meta) | `543142e` | `STRATA_ASK_EXPANSION_FAIR` bool, default false; `STRATA_ASK_CONTINUE_TRUNCATED` bool, default false | +13 (lib 536 passed) |
| retrieval-fixes | retrieval findings 1–7 | `dfc93a7` | `STRATA_LLM_RERANK_SCREEN_DIRECT` bool, default false; `STRATA_CANDIDATE_MIN_RANK_WEIGHTED` bool, default false | +19 net (20 added, 1 removed; lib 542) |
| source-match | M1 source-match commitment + M3 single-fact document cap | `de32a62` | `STRATA_ASK_SOURCE_MATCH` `off\|rank\|select`, default `off`; `STRATA_ASK_SOURCE_MATCH_DOCS` 1..=200, default 20; `STRATA_ASK_MAX_DOCUMENTS` 0..=50, default 0 (off) | +12 (lib 548) |
| checklist | M2 deterministic evidence-checklist / quote coverage | `1a657d7` | `STRATA_ASK_CHECKLIST` `off\|quotes\|repair`, default `off` | +15 (lib 551 on base `543142e`) |
| retrieval-design | retrieval findings 8–11 + IVFFlat probes knob | `2970452` | `STRATA_LLM_RERANK_CE_MAX_CHUNKS` 0..=4, default 0; `STRATA_LLM_RERANK_DOC_PREFIX` bool, default false; `STRATA_GRAPH_MAX_BRIDGE_DOCS` 1..=32, default 8; `STRATA_IVFFLAT_PROBES` 0..=32768, default 0 (off) | +17 (lib 584) |
| agg-retrieval | R1 aggregation-coverage retrieval | `8165d2a` | `STRATA_ASK_AGG_RETRIEVAL` `off\|topics`, default `off`; `STRATA_ASK_AGG_MAX_DOCUMENTS` 50..=100, default 60; `STRATA_ASK_AGG_STEP_TOP_K` 1..=10, default 5; `STRATA_ASK_AGG_SCORE_DELTA` 0.0..=1.0, default 0.05 | +11 (lib 610) |
| harness-parity | F7 snapshot global-budget renderer + replay budget/truncation parity | `9ce800e` (merged `3148a53`) | none in Rust; Python `replay_answer.py`: `--context-max-chars` (default 160000), `--expansion-fair` (default false), `--top-docs` (default 0) | 0 (Python 157 → 171) |
| validation fixes | adversarial validation blockers 1–2, should-fixes 3–6, nits 8–10 | `7b3e257` | none new | +9 net (lib 619 after merging `origin/main`; Python 171 → 175) |

What landed in each slice:

- **answer-fixes** (`543142e`, `src/ask.rs`, `src/config/settings.rs`, `src/clients/chat.rs`,
  `src/inference/mod.rs`): F2 fair-share expansion (`STRATA_ASK_EXPANSION_FAIR`: two-pass
  budget share, `partial (k of m passages; not the whole document)` source label, overlap-strip
  stitching); F4 `finish_reason` parsed and threaded (verify passes keep the draft on
  `finish_reason == "length"`, always on; verify budget `verify_max_tokens` 4096..MAX_ANSWER_TOKENS;
  optional one-shot continuation `STRATA_ASK_CONTINUE_TRUNCATED`); F9 expansion failure keeps the
  ranked sources; F10 citation extraction before `split_short_answer`; F11 `merge_supplement`
  keeps bullets after `NONE`, `merge_aggregate` strips the `Aggregate:` label;
  `AskResponse.answer_mode`/`verify`/`finish_reason` additive. `replay_answer.py` mirrors updated.
- **retrieval-fixes** (`dfc93a7`, `src/search.rs`, `src/expand.rs`, `src/query/engine.rs`):
  screen → final CE direct selection and per-document score reuse (`STRATA_LLM_RERANK_SCREEN_DIRECT`);
  shortlist cap raised 400 → `SCREEN_MAX_DOCS` (4000) with final CE over the whole shortlist;
  screen window widened for `STRATA_LLM_RERANK_ORIG_DENSE_DOCS` (bench value 2200 → window
  2500); screen/final passage consistency; head slots before picks; per-pool min-rank lookup
  depth and document-counted pool; batch retries / fail-soft / timings; selector-failure cap;
  research/expansion query slot sharing, HyDE weight, numeric question terms;
  `STRATA_CANDIDATE_MIN_RANK_WEIGHTED`.
- **source-match** (`de32a62`, `src/ask.rs`): deterministic match line + one bounded chat call
  (60 s, 120 tokens), `rank` reorders matched sources first (all sources kept), `select` also
  caps non-aggregation questions at `STRATA_ASK_MAX_DOCUMENTS` (aggregation exempt; it can drop
  the gold document); `AskResponse.source_match`; `replay_answer.py --source-match / --max-docs`.
- **checklist** (`1a657d7`, new `src/ask_checklist.rs`, `src/ask.rs`): pure deterministic
  functions (subparts, sentences, canonical/salient tokens, evidence extraction, coverage,
  render, repair message); `quotes` appends uncovered source sentences verbatim with `[n]`
  (zero chat calls), `repair` sends only the uncovered sentences to one bounded chat call (180 s;
  rejects blank/timeout/error/`length`); non-streaming `/api/ask` only, run after
  `STRATA_ASK_VERIFY`; `AskResponse.checklist` / `checklist_fired`; Python mirror and
  `--verify checklist|checklist-quotes`.
- **retrieval-design** (`2970452`, `src/search.rs`, `src/query/graph.rs`, `src/query/engine.rs`,
  `src/db/search.rs`): CE max-over-k (`STRATA_LLM_RERANK_CE_MAX_CHUNKS`); `source · title · date`
  doc prefix on CE passages and selector excerpts (`STRATA_LLM_RERANK_DOC_PREFIX`); graph
  top-overlap bridge chunk, protected merge (base docs never dropped, result capped at `top_k`,
  bridges fill room only), bridge cap (`STRATA_GRAPH_MAX_BRIDGE_DOCS`); strict always-on fixes
  (`skip_final` single-call, strict retry of only the final ordering step, owner-scoped
  `chunk_documents`, `max_fill_fetch`, HashMap lookups, `expand.rs` doc drift);
  `ivfflat.probes` set with `SET LOCAL` per dense/title-dense transaction
  (`STRATA_IVFFLAT_PROBES`). `EnsureIndexes` / cluster manifests untouched.
- **agg-retrieval** (`8165d2a`, `src/ask.rs`): `topics` runs up to 4 focused sub-query retrieval
  steps for an aggregation question (`is_aggregation_question`), merges and reranks against the
  original question, selects by coverage (top-k documents plus a `STRATA_ASK_AGG_SCORE_DELTA`
  score band, capped at `STRATA_ASK_AGG_MAX_DOCUMENTS`); fail-soft per step; runs in
  `Engine::prepare_ask` so both `/api/ask` and `/api/ask/stream` use it;
  `AskResponse.agg_retrieval { subqueries, docs_added }`. No Python eval mirror yet (the
  snapshot has no rerank scores; R1 is validated with `replay_retrieval.py`).
- **harness-parity** (`9ce800e`): `eval/enterpriserag/snapshot.py` global-budget renderer
  parity with `src/ask.rs` (`included_chunks_for_documents` fair/off, overlap stripping,
  `partial (k of m passages; not the whole document)` marker, `source_budget_stats`), replay
  CLI `--context-max-chars` / `--expansion-fair` / `--top-docs`, allocation on the full
  snapshot before source-match reorder/doc cap, per-row budget/mode/truncation fields and meta
  aggregates; `tests/test_snapshot_parity.py` fixtures and updated replay tests.
- **validation fixes** (`7b3e257`): `rerank_screen` all-batches-failed fallback (retrieval
  order, no `f32::MIN` reuse, stable tie order); `SCREEN_DIRECT` requires a completed screen
  (`docs > 0`, non-empty order, zero failed batches, passage match) and `llm_skip_final` is
  honoured first on both shortlist branches; graph bridge merge capped at `top_k` with base
  rows kept and no scoreless-base broad acceptance; `merge_step_results` continues past the
  document cap; fair-share expansion drops the 1000-char floor when `remaining < n_docs *
  floor`; LLM screening retry keeps batch pick order; dead `SearchTimings.graph` removed;
  Python replay mirrors `verify_max_tokens` (4096..=8192), rejects truncated verify/checklist
  and source-match replies, and keeps the synthesis `finish_reason` (verify's stored
  separately); `origin/main` `8913bee` merged at `932cc02`.

## 2. Recommended bench configuration for the next measured run

"Recommended" is the deployment env for the next measured run once the replay gates pass. The
v11-compatible base (keep): `STRATA_LLM_RERANK_SCREEN_DOCS=1500`,
`STRATA_LLM_RERANK_FINAL_CE=true`, `STRATA_LLM_RERANK_HEAD_DOCS=200`,
`STRATA_CANDIDATE_MIN_RANK=true`, `STRATA_LEXICAL_STEM=true`, `graph=true` on the request
(`STRATA_GRAPH_AUGMENT` not needed), `STRATA_ASK_STRATEGY=single`.

### 2.1 Enabled in the recommended config

| stage | flag | recommended value | basis / replay check before the full run |
|---|---|---|---|
| answer | `STRATA_ASK_VERIFY` | `supplement` | measured: dev120 snapshot **+3.59** (19 W / 10 L / 91 T), oracle470 **97.14** vs 96.60; additive is −0.32 on real prompts (97.37 only at the gold-only oracle) |
| answer | `STRATA_ASK_EXPANSION_FAIR` | `true` | new (F2); no extra chat call, prompt-only (fair-share budget, partial marker, overlap strip) |
| answer | `STRATA_ASK_CHECKLIST` | `quotes` | new (M2); deterministic append of uncovered source sentences, zero extra chat calls; `repair` is measure-first (below) |
| answer | `STRATA_ASK_CONTINUE_TRUNCATED` | `true` | new (F4); only fires on `finish_reason: "length"`, fail-soft retry at `MAX_ANSWER_TOKENS` |
| answer | `STRATA_ASK_SOURCE_MATCH` | `rank` | new (M1); match lines + matched-first reorder, all sources kept; replay gate: dev120 `--source-match rank` (≥ 8/16 fixed, ≤ 1 control lost); `select` is measure-first |
| answer | `STRATA_ASK_SOURCE_MATCH_DOCS` | `20` | default |
| answer | `STRATA_ASK_MAX_DOCUMENTS` | `0` (off) | M3 cap is measure-first (it can drop the gold document) |
| retrieval | `STRATA_LLM_RERANK_SCREEN_DOCS` | `1500` | largest measured lever (+4.9 pts at 26/50 zero-recall recovered; ce1500 replay 8/18) |
| retrieval | `STRATA_LLM_RERANK_SHORTLIST_DOCS` | `1500` (≥ `SCREEN_DOCS`) | ceiling raised to `SCREEN_MAX_DOCS` (4000); recovers the 2 rows lost between screen and final (`qst_0450`, `qst_0204`) |
| retrieval | `STRATA_LLM_RERANK_HEAD_DOCS` | `200` | keep v11 value |
| retrieval | `STRATA_LLM_RERANK_ORIG_DENSE_DOCS` | `2200` | documented bench value in `settings.rs` (window becomes 2500 with head 200 + variant 100); replay check on the 11 in-pool-unseen rows |
| retrieval | `STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK` | `true` | free passage swap (dense-nearest chunk); with retrieval finding 3 the final CE scores the same chunk |
| retrieval | `STRATA_LLM_RERANK_SCREEN_DIRECT` | `true` | new (R2); with identical screen/final passages it skips the duplicate final CE pass / reuses screen scores; replay gate: 50-row replay unchanged 26/50 + 2 dropped rows recovered, rerank time lower |
| retrieval | `STRATA_GRAPH_MAX_BRIDGE_DOCS` | `8` | default cap; base results are never dropped and the merged list is capped at `top_k`: a bridge enters only when there is room below `top_k` |

### 2.2 Measure first in a small replay (do not enable until the replay passes)

| stage | flag | candidate value | targets / cost | replay |
|---|---|---|---|---|
| answer | `STRATA_ASK_VERIFY` | `aggregate` (and `supplement`+`aggregate`) | never measured; fires on 37/54 oracle loss rows (24/26 project_related) but also 127/416 complete rows; one extra chat call on ~36 % of rows | `replay_answer.py --verify aggregate` on oracle470 (gold-only) and the dev120 snapshot |
| answer | `STRATA_ASK_CHECKLIST` | `repair` (vs `quotes`) | one bounded chat call over only uncovered sentences; expect ≥ supplement, fewer regressions | `replay_answer.py --verify checklist` |
| answer | `STRATA_ASK_SOURCE_MATCH` / `STRATA_ASK_MAX_DOCUMENTS` | `select` + `12`–`20` | single-fact cap; risk: drops the gold document | `replay_answer.py --source-match select --max-docs 20`; dev120 top-12 vs v11 |
| answer | `STRATA_ASK_AGG_RETRIEVAL` (+ `_MAX_DOCUMENTS=60`, `_STEP_TOP_K=5`, `_SCORE_DELTA=0.05`) | `topics` | new (R1); up to 4 extra queries on aggregation questions (~180/500); multi-gold recall on the 44 partial + 50 zero-recall rows | `replay_retrieval.py` on those rows; gate: recall up, no control loss |
| answer | `STRATA_ASK_STRATEGY` | `multi_hop` | existing subset of R4; never measured on the full corpus under current retrieval | `replay_retrieval.py` (dev120 / partial rows) |
| retrieval | `STRATA_LLM_RERANK_CE_MAX_CHUNKS` | `1`–`4` (e.g. `2`) | new (finding 8); max-over-k final CE over the shortlist | 50-row `replay_retrieval.py` |
| retrieval | `STRATA_LLM_RERANK_CE_NEAREST_CHUNKS` + `CE_RICH_FLOOR` | `2` + `true` | targets the 4 low-CE rows (`qst_0178`, `qst_0207`, `qst_0297`, `qst_0185`); +60–120 s/question | 50-row `replay_retrieval.py` |
| retrieval | `STRATA_LLM_RERANK_DOC_PREFIX` | `true` | new (finding 10); `source · title · date` header on CE passages/selector excerpts; cheap | 50-row `replay_retrieval.py` |
| retrieval | `STRATA_LLM_RERANK_SCREEN_DEEP_DOCS` / `_KEEP` / `_CHARS` | `3000` / `50` / `200` | deep band; the cheap path to the 11 in-pool-unseen rows | 50-row `replay_retrieval.py` |
| retrieval | `STRATA_LLM_RERANK_LLM_SCREEN_DOCS` (+ `BATCH_DOCS=500`, `SCREEN_PICK=40`, `SCREEN_CONCURRENCY=3`, `SCREEN_CHARS=160`, `TITLE_CHARS=120`) | `3000` | union with CE screen: earlier paired replay 11/18 vs 8/18, 0 losses; 6 chat screen calls/question | 50-row `replay_retrieval.py` |
| retrieval | `STRATA_CANDIDATE_MIN_RANK_WEIGHTED` | `true` | new; list-weight ordering under `CANDIDATE_MIN_RANK` | 50-row `replay_retrieval.py` |
| retrieval | `STRATA_CANDIDATE_POOL` / `STRATA_RERANK_CANDIDATES` | `24000` | only 2 of the 6 out-of-pool rows; high scan cost (+0.2–0.4) | after the above |
| retrieval | `STRATA_GRAPH_MAX_BRIDGE_DOCS` | sweep 1..=32 | new cap; only if graph bridge rows matter | 50-row `replay_retrieval.py` |
| ops | `STRATA_IVFFLAT_PROBES` | `64` (or leave 0) | new knob (finding 12): `SET LOCAL ivfflat.probes` per dense/title-dense transaction; the bench store is served by an IVFFlat index at probes=64, `hnsw.*` is inert; confirm with `EnsureIndexes` ops before relying on it | ops check; code knob only |

### 2.3 Replay commands

From `eval/enterpriserag/README.md`; answer-only variants run against a recorded snapshot
(minutes), retrieval against the live bench stack (server env = the config under test).

```bash
cd eval/enterpriserag

# Answer-only replay on the frozen dev120 snapshot (v11 cited-document snapshot).
# Variant flags: --verify supplement|additive|aggregate|checklist|checklist-quotes,
# --source-match rank|select, --max-docs N.
uv run python replay_answer.py --snapshot runs/retrieval/dev120-snapshot.jsonl --prompt v11 \
  --verify supplement --out runs/answer_supplement
uv run python replay_answer.py --snapshot runs/retrieval/dev120-snapshot.jsonl --prompt v11 \
  --verify aggregate --out runs/answer_aggregate
uv run python replay_answer.py --snapshot runs/retrieval/dev120-snapshot.jsonl --prompt v11 \
  --verify checklist-quotes --out runs/answer_checklist_quotes
uv run python replay_answer.py --snapshot runs/retrieval/dev120-snapshot.jsonl --prompt v11 \
  --verify checklist --out runs/answer_checklist_repair
uv run python replay_answer.py --snapshot runs/retrieval/dev120-snapshot.jsonl --prompt v11 \
  --source-match rank --source-match-docs 20 --out runs/answer_source_match_rank
uv run python replay_answer.py --snapshot runs/retrieval/dev120-snapshot.jsonl --prompt v11 \
  --source-match select --max-docs 20 --out runs/answer_source_match_select_max20

# Oracle ceiling (gold documents only; needs the bench Postgres).
uv run python replay_answer.py --gold-only --prompt v11 --verify aggregate \
  --out runs/oracle470_aggregate

# Score + paired comparison against the v11 baseline.
uv run python score.py --erb-repo ~/src/EnterpriseRAG-Bench \
  --answers runs/answer_supplement/answers.jsonl --out runs/answer_supplement/score.json
uv run python paired.py --candidate runs/answer_supplement/score.json \
  --manifest data/dev120.manifest.json

# Retrieval-only replay on the bench stack (50 zero-recall rows; selector funnel from the
# server's RUST_LOG=strata::selector=debug stdout log).
uv run python replay_retrieval.py --ids <50-zero-recall-ids.txt> \
  --llm-rerank --expand --research --graph --concurrency 1 \
  --server-log <strata-bench-stdout.log> \
  --snapshot-out runs/retrieval/snapshot.jsonl --out runs/retrieval/ce1500
```

## 3. Honest ceiling

- Answer stage with the gold document(s) as the only prompt source (oracle470, v11 prompt):
  **96.6** combined (correctness 98.72, completeness 97.38; 6 wrong + 48 incomplete rows).
  Additive verify: **97.37**; supplement verify: **97.14** (the additive/supplement gap is within
  judge noise; on real dev120 prompts supplement is +3.59 and additive −0.32).
- **98 requires both halves**: the answer stage must beat the measured gold-only ceiling by
  1.3–1.6 pts on gold rows **and** document recall must reach ~100 % (from 84.58 %; all 742
  gold documents across 470 rows, all 54 zero-recall rows recovered and cited). Retrieval-only
  fixes cap at ~96.2 with today's answer stage (96.8 if no-gold rows score 100).
- Realistic landing of the measured / cheap mechanisms: **88–92** (v11 80.31 + CE-screen
  retrieval + answer-stage supplement/checklist/source-match). 98 needs the new answer-stage
  mechanisms (M1/M2 and likely M4) to work at the oracle level.
- **Judge noise ~±0.5 pt** on 470 rows (re-running the same prompt flips ~3.6 % of rows);
  compare paired W/L/T, not means alone.
- No new measured score in this lane: bench stack stopped (replicas 0), no full-500 run with
  these changes.

## 4. Remaining work / not done

- **No bench measurement**: bench stack stopped (replicas 0); no full-500 run, no 50-row
  retrieval replay and no answer replay with any of these slices; every gate in §2 is pending.
- **Deferred from the implementation notes**:
  - Only `STRATA_ASK_VERIFY` and `STRATA_ASK_CHECKLIST` are non-streaming (they run in
    `Engine::ask`, not `Engine::ask_prepared`). `STRATA_ASK_SOURCE_MATCH` and the
    `STRATA_ASK_MAX_DOCUMENTS` cap run in `Engine::prepare_ask`, so match lines, matched-first
    reordering, the cap and the `source_match` response field all apply to both `POST /api/ask`
    and `POST /api/ask/stream` (agg-retrieval likewise runs in `prepare_ask`).
  - R1 eval mirror in `replay_answer.py` not built (snapshot carries no rerank scores;
    `replay_retrieval.py` is R1's validation).
  - Postgres-backed integration tests not added (`tests/ask.rs`, `tests/retrieval_integrity.rs`
    wiring: expansion failure end-to-end, graph augmentation end-to-end, HNSW/IVFFlat probes on a
    real Postgres, owner-scoped `chunk_documents`, `prepare_ask` pipeline); pure helpers and fake
    chat/rerank are unit-tested, all test targets compile.
  - IVFFlat / `EnsureIndexes` ops not touched (deployment item; `STRATA_IVFFLAT_PROBES` is a code
    knob only).
- **Not built**: M5 deterministic tally, M6 claim check / abstention gate, R4 evidence-sufficiency
  loop, M4 decompose-extract-synthesize; F3/F5/F6 (verify replacement / prompt / request override);
  prompt variants v17+ not adopted (a wash at oracle470). (F7 snapshot global-budget parity
  landed in harness-parity `9ce800e`.)

## 5. Reproducibility

- **Offline analysis**: lived in ephemeral `/private/tmp/erb_098/{answer,retrieval,retrieval-design,mechanisms,checklist,source-match,agg-retrieval}/`
  on 2026-12-29 (scratch, not a durable source). The numbers that matter are copied into plan v2
  and here: v11 80.31 with 19.69 pts lost (zero-recall wrong 50 rows = 10.00; full-recall wrong
  15 = 3.00; partial wrong 13 = 2.60; full-incomplete 45 = 1.92; partial-correct-incomplete
  32 = 1.27; no-gold wrong 3 = 0.60; zero-recall correct 4 = 0.29); oracle470 96.6 (v11) /
  97.37 (additive) / 97.14 (supplement); dev120 answer-only replay supplement +3.59
  (19 W / 10 L / 91 T), additive −0.32; CE screen 1500 recovered 26/50 zero-recall rows, ce600
  lab put the gold document in the top 50 for 20/29 measured rows; dense-rank buckets over the
  54 zero-recall rows: ≤ 400: 17, ≤ 1600: 32, ≤ 4000: 40, ≤ 12000: 48.
- **Test evidence**: Rust lib tests counted on the lane commits — baseline `origin/main` 523
  passed (+2 ignored) → 536 (answer-fixes) → 542 (retrieval-fixes, on the main base) → 548
  (source-match) → 551 (checklist, on the answer-fixes base) → 584 (retrieval-design, merged
  lane) → 599 after the checklist merge → 610 at `3148a53` → **619 passed, 0 failed, 2 ignored**
  after merging `origin/main` `8913bee` and the validation fixes (`7b3e257`; this record commit
  adds docs only). Python eval suite: 140 → 147 (source-match) → 150 (checklist) → 171
  (harness-parity, 157 baseline + parity fixtures) → 175 passed after the validation fixes.
  `cargo fmt --all -- --check`, `cargo-guard.py clippy --all-targets -- -D warnings` and
  `ruff check .` are clean; DB-backed integration tests and benchmarks were not run per slice
  rules.
- **Lane**: one branch, one unit, at most one PR; slice branches merge into
  `lane/erb-quality-098` locally (this docs slice follows the same pattern).
