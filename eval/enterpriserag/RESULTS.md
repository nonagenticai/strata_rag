# EnterpriseRAG-Bench — 2026-12-14 (image `d001ce2`, 500 questions, gold scope, official scorer)

The 2026-12-14 re-run on `#97` (multi_hop step re-routing + merged-evidence rerank): the same
500 questions, 722-doc gold store and official `metrics_based_eval` scorer as the record below.
Image `ghcr.io/nonagenticai/strata-rag:sha-d001ce2` (`sha256:e5cdec76…`, the production pod
digest). Raw artifacts: `results/2026-12-14-u3/` (`score.json`, `results.jsonl`, `meta.json`,
`provenance.json`). Judge: `local-llm` via `judge_shim.py`, same caveats as below (self-graded,
not leaderboard-comparable; `--no-correction --skip-citation-stripping`).

## Result (500/500 answered, 0 error rows, strategy `multi_hop` on every row)

| metric | 2026-12-14 (#94 image) | this run (#97 image) | delta |
|---|---:|---:|---:|
| average correctness | 83.80 % | **85.20 %** | +1.40 |
| average completeness | 85.28 % | **86.65 %** | +1.37 |
| combined (Overall Score) | 79.55 | **81.05** | +1.50 |
| average document recall (gold scope) | 95.99 % | 96.45 % | +0.46 |
| average invalid extra docs (gold scope) | 8.15 | 8.02 | −0.13 |

Per question type (this run):

| question type | n | correctness % | completeness % | combined | recall % |
|---|---:|---:|---:|---:|---:|
| basic | 175 | 89.14 | 91.31 | 88.53 | 98.29 |
| semantic | 125 | 85.60 | 86.70 | 82.40 | 96.00 |
| intra_document_reasoning | 40 | 77.50 | 88.54 | 75.83 | 100.00 |
| project_related | 40 | 82.50 | 67.99 | 58.40 | 92.15 |
| constrained | 30 | 83.33 | 92.48 | 81.50 | 100.00 |
| conflicting_info | 20 | 100.00 | 93.95 | 93.95 | 100.00 |
| completeness | 20 | 45.00 | 52.44 | 33.60 | 72.16 |
| miscellaneous | 20 | 100.00 | 94.58 | 94.58 | 100.00 |
| high_level | 10 | 50.00 | 65.17 | 47.50 | 0.00 |
| info_not_found | 20 | 100.00 | 100.00 | 100.00 | 0.00 |

The aggregate gain is unpaired across dates (the previous record committed aggregates only);
the only service change between the two images is `#97`. The weakest categories remain
`completeness` (45 % correct) and `high_level` (50 %). Latency at concurrency 5, ms: e2e p50
57,424 / p95 108,431; query p50 5,145; generation p50 16,017 (not comparable to the
concurrency-4 record below).

## Run notes

- Main pass 2026-12-14 21:51:04 → 23:41:08 UTC, concurrency 5, 500 rows, 3 transient HTTP 503
  `generation_unavailable` rows (`qst_0197`, `qst_0369`, `qst_0365`). Resumed 23:41:50 →
  23:43:37 UTC with `--reuse-store --resume` (497 skipped, 3 re-asked, 0 errors).
  `meta.json` describes the resume pass.
- Bench-only settings: `STRATA_LEAF_MAX_TOKENS=10000000`, rerank `timeout_ms` 30 s in the bench
  providers copy, `STRATA_ASK_STRATEGY=multi_hop`.

## Full-corpus note (measured 2026-12-14)

Ingest throughput was measured on the same shared embedding service: app CPU, Postgres CPU,
bulk concurrency (2 → 8) and leaf locking are not the ceiling — a 200-doc sample stays at
0.93–1.01 docs/s across all of them. The embedding call itself scales linearly with text
(~10k chars/s ≈ 2.5k tokens/s; 400 chars 0.13 s, 8k 0.83 s, 32k 2.89 s) and concurrent calls
scale only ~1.5–2×, so the ~688 M-token corpus is ~60+ h of embedding compute plus multi-leaf
sharding. That is outside this repository (the serving engine) and remains the blocker for a
full-corpus run.

## Coverage-instruction arm (measured, not landed)

A 140-question stratified subset (completeness 20, project_related 40, high_level 10,
conflicting_info 20, basic 25, semantic 25; 372 gold docs; `strategy: single` on both arms,
image `#94`) scored with the official scorer:

| arm | correctness % | completeness % | combined | recall % |
|---|---:|---:|---:|---:|
| baseline | 70.00 | 72.87 | 62.38 | 88.96 |
| completeness instruction (`--instructions`) | 72.86 | 72.27 | 63.61 | 88.96 |

Paired correctness 6W/2L/132T, exact sign test p = 0.29; combined +1.23 (pre-registered bar:
combined ≥ +2 points and p ≤ 0.05). Not landed; the `lane/coverage-answers` branch is the record.

# EnterpriseRAG-Bench — 2026-12-14 (500 questions, gold scope, official scorer)

The first scored run of the EnterpriseRAG-Bench harness (`eval/enterpriserag`), on the merged
service image that makes `multi_hop` the live default. All 500 leaderboard questions were asked
through `POST /api/ask` (live default `strategy: multi_hop`, `top_k` 10, `route_mode` hybrid,
`max_tokens` 1024, concurrency 4) and scored by ERB's own `metrics_based_eval` at the pinned
commit. Raw artifacts: `results/2026-12-14/` (`score.json`, text-free `results.jsonl`,
`meta.json`, `provenance.json`).

## Result

| metric | value |
|---|---:|
| completed / total questions | 500 / 500 |
| average correctness | 83.80 % |
| average completeness | 85.28 % |
| combined correctness × completeness (Overall Score) | **79.55** |
| average document recall | 95.99 % (gold-scope; not leaderboard-comparable) |
| average invalid extra docs | 8.15 (gold-scope; not leaderboard-comparable) |
| skipped rows | 0 |
| error rows (final) | 0 |

Per question type (ERB's own breakdown, from `score.json`):

| question type | n | correctness % | completeness % | combined | recall % | extra docs |
|---|---:|---:|---:|---:|---:|---:|
| basic | 175 | 88.57 | 90.35 | 87.89 | 98.29 | 8.15 |
| semantic | 125 | 82.40 | 81.59 | 77.89 | 94.40 | 9.82 |
| intra_document_reasoning | 40 | 80.00 | 92.71 | 80.00 | 100.00 | 8.55 |
| project_related | 40 | 82.50 | 68.62 | 59.05 | 91.08 | 3.95 |
| constrained | 30 | 73.33 | 91.37 | 71.95 | 100.00 | 8.60 |
| conflicting_info | 20 | 85.00 | 85.51 | 80.54 | 100.00 | 6.00 |
| completeness | 20 | 60.00 | 61.09 | 51.92 | 73.50 | 6.55 |
| miscellaneous | 20 | 100.00 | 94.58 | 94.58 | 100.00 | 8.35 |
| high_level | 10 | 50.00 | 71.00 | 50.00 | 0.00 | 0.00 |
| info_not_found | 20 | 100.00 | 95.00 | 95.00 | 0.00 | 0.00 |

Weakest categories are `completeness` (60 % correct, 61 % complete — gathering all relevant
documents across up to 10 gold docs), `high_level` (50 % — no single gold document holds the
answer), and `project_related` (82.5 % correct but only 68.6 % complete). `info_not_found` and
`miscellaneous` score 95–100 % combined.

Latency (concurrency 4, ms): e2e p50 70,864 / p95 162,381; query p50 2,871 / p95 5,761;
generation p50 32,031 / p95 92,918. The e2e includes the multi_hop plan call, which is not part
of `timings_ms.generate`.

## What this measures — and what it does not

- **Gold scope, not full corpus.** `--ingest gold` ingests only the 500 questions' 722 gold
  documents; document recall (95.99 %) and invalid-extra-docs are near-trivial in that store and
  are **not** leaderboard-comparable. Correctness, completeness and combined are the official
  ERB scorer's answer-quality metrics against the official gold answers.
- **Why not the full corpus.** Measured, not assumed: the 722 gold documents alone total
  1,320,325 tokens (5,154 chunks), above strata's default 1,000,000-token leaf guard, so the
  bench raised `STRATA_LEAF_MAX_TOKENS` to 10,000,000 for this store. The full 511,962-document
  corpus is ~2.46 B characters ≈ 688 M tokens (~688 default leaves by the token cap), and the
  measured ingest rate was 0.96–1.37 docs/s (373-doc sample on the default cap failed with
  `409 leaf_full`; 722 gold docs ingested in 525.1 s at concurrency 4). A full-corpus run is
  ~4–6 days of ingestion plus multi-leaf tree sharding the single-leaf harness does not do.
  That is a recorded limitation, not a substituted smoke: this record is a 500-question
  gold-scope answer-quality measurement.
- **Judge.** ERB's own `metrics_based_eval` at commit `d36685e`, invoked through
  `judge_shim.py` → inference-router → `local-llm` (no external key). `local-llm` is also the
  model the system answers with, so this is a self-graded, reproducible baseline, not
  comparable to ERB's GPT-5/Claude judge configuration. Defaults `--no-correction` and
  `--skip-citation-stripping` were used; 500 questions completed, 0 skipped.
- **The ERB scorer's aggregate recall folds in the 30 no-gold questions as 0.0** (by design of
  the scorer), which is why aggregate `average_recall_pct` (95.99) is below the per-gold-type
  values.

## Run notes (all in `provenance.json`)

- Image `sha-6087e3f` (`sha256:03ec4cea…` = the merged `#94` binary); the only later commit,
  `#93` (`f2bc6a3`), is eval-only. Bench stack was an ephemeral `pg-bench` + `strata-bench` in
  `strata-rag` on `mf1`, providers pinned chat to `local-llm`, auth off, tenant `…00b1`; the
  stack was scaled to 2 CPU / 2 GiB (app) and 4 CPU / 8 GiB (pg) to fit the 1.32 M-token gold
  store and its HNSW index.
- A first pass at concurrency 8 failed fast with `502 upstream_unavailable` because the
  shared reranker timed out at 10 s under 8 concurrent asks; the run was resumed at
  concurrency 4 with `--reuse-store --resume` (722 docs skipped in 7.8 s). Two questions
  timed out at the client's 300 s ReadTimeout during the main pass (`qst_0212`, `qst_0447`);
  both were re-asked under the same configuration in isolated single-question gold stores
  (188.3 s and 237.8 s) and spliced into `results.jsonl` / `answers.jsonl`, so the scored file
  has 500 complete answers. `meta.json` keeps the main run's `n_errors: 2`; the final
  `results.jsonl` has 0 error rows.
- `answers.jsonl` and ERB's raw per-question results (`erb_results.json`) are not committed;
  `results.jsonl` is text-free and `score.json` carries the aggregate and per-type stats.

## Reproduce

See `README.md` (`--ingest gold`, `judge_shim.py`, `score.py`). The staged commands:

```bash
# run the 500 questions against a bench server (gold scope)
uv run python run.py --base-url http://127.0.0.1:18094 \
  --tenant 00000000-0000-7000-8000-0000000000b1 \
  --corpus ~/data/erb/test.parquet --ingest gold --concurrency 4 --no-score --out runs/full-gold

# judge bridge + official scorer
uv run python judge_shim.py --port 18096 --upstream-url https://api.nonagentic.ai/inference-router/api/chat/completions \
  --token-file ~/.config/strata-rag/licenses.env --token-key IR_LICENSE_TOKEN &
LLM_PROVIDER=anthropic LLM_API_KEY=shim LLM_MODEL_NAME=local-llm CHEAP_LLM_MODEL_NAME=local-llm \
ANTHROPIC_BASE_URL=http://127.0.0.1:18096 uv run python score.py \
  --erb-repo ~/src/EnterpriseRAG-Bench --answers runs/full-gold/answers.jsonl \
  --out runs/full-gold/score.json --parallelism 8
```
