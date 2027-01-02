# EnterpriseRAG-Bench harness for strata

Benchmarks the strata HTTP API on [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)
(MIT, pinned commit `d36685e273713975ee20299bbf1ab64165575b3c`): **500 questions** over one
global **511,962-document** enterprise corpus (about 3.7 GB) across nine source types (slack,
gmail, linear, google_drive, hubspot, fireflies, github, jira, confluence).

It sits alongside [`eval/hotpotqa/`](../hotpotqa/) and follows the same shape: a self-contained
`uv` project with flat modules, offline `respx` tests, and a deterministic cleanup of the
benchmark store. HotpotQA measures multi-hop QA over ~500 Wikipedia passages with a copied KAG
judge; this harness measures enterprise retrieval + answer quality with **ERB's own official
scorer** invoked as a subprocess from a user-supplied pinned ERB checkout — the judge is never
reimplemented here.

## Files

| file | what |
|---|---|
| `data/questions.jsonl` | the committed 500-question fixture (764,927 bytes, sha256 `f9524b91...`) |
| `constants.py` | pinned ERB commit, fixture sha256, question-type counts, ERB scorer path |
| `questions.py` | load + validate `questions.jsonl` rows |
| `fetch_questions.py` | deterministic download from the pinned commit, sha256-verified; `--extra` also fetches `extra_questions.jsonl` |
| `corpus.py` | streaming corpus loaders (parquet, ERB zip, ERB clone JSON layout) + gold-doc filtering |
| `strata_client.py` | httpx client, ingest with `source_id = dsid`, `results[].source_id` → dsid mapping |
| `run.py` | ingest + ask/query runner; writes `answers.jsonl`, `results.jsonl`, `meta.json`, checkpoint; retries transient ask failures and records pre-filter recall |
| `score.py` | invokes ERB's `metrics_based_eval` subprocess and summarises `score.json` |
| `judge_shim.py` | local Anthropic-Messages bridge so ERB's judge runs on the estate's inference-router OpenAI-compatible endpoint with no external key |
| `devset.py` | freezes the fixed stratified dev set (`data/dev120.jsonl` + `data/dev120.manifest.json`) from the v11 scored run |
| `paired.py` | paired per-question W/L/T + mean delta of two `score.json` runs, overall and per dev-set bucket |
| `question_sets.py` | draws `data/sets/*.json`: hard questions, easy controls, development and held-out sets (ids only) |
| `trace_store.py` | one `traces/<question_id>.json.gz` per question: document ids and scores at every stage; the only text is what the chat model wrote |
| `ann_recall.py` | whether the half-precision vector scan finds the same documents as float32 on a loaded database, and its time |
| `funnel_report.py` | the stage that lost each gold document, recall at every cut, time per stage; paired comparison of two runs with confidence intervals |
| `rebuild_store.py` | rebuilds the 512k-document store from the corpus and the saved leaf manifest, resumable after a kill; `verify` checks any copy of it |
| `dry_run.py` | `run.py --dry-run`: rehearses a command against a small fake server |
| `prompts.py` | the server's synthesis system prompt as fixed variants (`v11`, `v16`) for answer-only replays |
| `snapshot.py` | retrieval snapshot format, the server's prompt rendering (`Sources:` block, labels, global context budget, fair-share/partial/overlap mode), answer post-processing, bench-Postgres gold lookup |
| `replay_answer.py` | answer-only replay: snapshot (or gold documents) → prompt variant → chat → ERB answers; `--gold-only` measures the answer-stage ceiling |
| `replay_retrieval.py` | retrieval-only replay (`POST /api/query`) + the selector funnel (shortlist/chosen positions) parsed from the server's `strata::selector` debug log |
| `tests/` | offline pytest suite (respx + tmp_path; no network, no real ERB checkout) |

## Question categories

ERB's 500 leaderboard questions, exactly as committed (`questions.py` validates the counts):

| category | count | description |
|---|---:|---|
| basic | 175 | Simple questions with a single ground-truth document. |
| semantic | 125 | Like basic but roundabout, with little keyword overlap. |
| intra_document_reasoning | 40 | Combines distant sections of one long document. |
| project_related | 40 | Aggregates related documents from one project/initiative. |
| constrained | 30 | Multiple relevant documents, qualifiers disqualify all but one answer. |
| conflicting_info | 20 | Documents contradict each other; the answer must be complete and correct. |
| completeness | 20 | Requires fetching all relevant documents (up to 10). |
| miscellaneous | 20 | Informal, off-topic or loosely organised documents. |
| high_level | 10 | No single document holds the answer (no gold doc ids). |
| info_not_found | 20 | Answer is unavailable; gold answer is an abstention instruction (no gold doc ids). |

30 questions (high_level + info_not_found) have empty `expected_doc_ids`.

## Corpus: sources, pinning and fetching

The corpus is **never downloaded or committed by this repo**. Obtain one of the three layouts:

1. **HuggingFace parquet** — `onyx-dot-app/EnterpriseRAG-Bench`, file
   `data/documents/test.parquet` (1.41 GB; columns `doc_id, source_type, title, content`).
   Needs the optional `corpus` extra (`pyarrow`): `uv sync --extra corpus`. Pass the parquet file
   or a directory containing it with `--corpus`.
2. **ERB release zip** — `all_documents.zip` (about 3.7 GB) from ERB's latest GitHub release.
   Flat entries `{dsid}__{name}.txt` whose body is title + blank line + content. Pass the zip
   path (or a `<source_type>_slice_<n>.zip` / glob) with `--corpus`.
3. **ERB clone JSON layout** — a clone of the ERB repo at the pinned commit; the loader reads
   `generated_data/uuid_index.json` (`dsid -> relative path`) and
   `generated_data/sources/**/*.json`, using ERB's `title_field_name` / `content_field_names`
   extraction. Pass the clone root (or the `generated_data` dir) with `--corpus`.

All loaders stream documents; the 511,962-document corpus is never materialised in memory.
`--corpus` is repeatable and accepts globs, e.g. `--corpus '~/data/erb/*_slice_*.zip'`.

Questions are pinned and committed: `questions.jsonl` is byte-identical to ERB commit
`d36685e273713975ee20299bbf1ab64165575b3c` (sha256
`f9524b9157cd43aae36b99333a124738804306ea6d07f332d49faa6d3d147905`). Rebuild it with:

```bash
cd eval/enterpriserag
uv run python fetch_questions.py            # verifies sha256, writes data/questions.jsonl
uv run python fetch_questions.py --extra    # also extra_questions.jsonl (100 metadata questions)
```

## Answer and score contract

`run.py` writes `answers.jsonl` in ERB's answer schema — exactly one row per asked question,
question and gold text excluded:

```json
{"question_id": "qst_0001", "answer": "...", "document_ids": ["dsid_..."]}
```

`document_ids` is the system's retrieved document set in result rank order, mapped from strata's
`results[].source_id` (set to the ERB `dsid` on ingest) and, for text-dedup collisions, from the
`document_id → dsids` inverse. Each retrieve/ask result is one document; chunks are deduplicated.

Official scoring is ERB's own script, invoked with `cwd` set to the `--erb-repo` checkout:

```bash
python -m src.scripts.answer_evaluation.metrics_based_eval \
  --answers-file ... --questions-file ... --results-file ... \
  --updated-questions-file ... --no-correction --skip-citation-stripping
```

- `--no-correction` is the default. ERB's 3-judge gold-correction flow rewrites gold answers and
  facts and needs the full 3.7 GB corpus; skipping it makes scoring repeatable against the
  committed `questions.jsonl` with no corpus. Use `--with-correction` only if you have the corpus
  and want the leaderboard correction flow.
- `--skip-citation-stripping` is the default. Strata emits `[n]` citation markers, not ERB
  `dsid_` doc ids; the LLM stripping pass would only add judge calls and noise. Disable with
  `--with-citation-stripping`.
- The judge runs on ERB's own LLM configuration (`LLM_PROVIDER`, `LLM_API_KEY`,
  `LLM_MODEL_NAME` in the environment); the harness passes the environment through unchanged and
  never requires a network in its tests.
- The scorer subprocess uses ERB's own Python environment: `$ERB_PYTHON` if set, else
  `<erb-repo>/.venv/bin/python` or `<erb-repo>/venv/bin/python`, else the current interpreter.
  This harness's venv has only `httpx` (plus dev tools), not ERB's LLM dependencies.

`score.py` parses ERB's `results.json` into `score.json` and prints a table:
`aggregate_stats` (`average_correctness_pct`, `average_completeness_pct`,
`combined_correctness_completeness_score` — the leaderboard Overall Score,
`average_recall_pct`, `average_invalid_extra_docs`) and `question_type_stats` per category.

## Running

Default server is `http://127.0.0.1:8092`. Auth uses `--tenant` (default `$STRATA_TENANT_ID`)
and `--token` (default `$STRATA_API_TOKEN`); both headers are sent on every request including
cleanup.

```bash
cd eval/enterpriserag
uv sync                                   # add --extra corpus for parquet

# Fast pipeline smoke — NOT a quality number: ingests only the 3 questions' gold docs
uv run python run.py \
  --corpus ~/data/erb/all_documents.zip \
  --ingest gold --limit 3 \
  --erb-repo ~/src/EnterpriseRAG-Bench \
  --out runs/smoke

# Real measurement — ingests the full 511,962-document corpus
uv run python run.py \
  --corpus ~/data/erb/all_documents.zip \
  --ingest corpus \
  --erb-repo ~/src/EnterpriseRAG-Bench \
  --out runs/full

# Retrieval only (POST /api/query, no generation); score only doc recall
uv run python run.py --corpus ... --ingest corpus --retrieval-only --no-score --out runs/retrieval

# Re-score a finished run later (no strata calls)
uv run python score.py --erb-repo ~/src/EnterpriseRAG-Bench \
  --answers runs/full/answers.jsonl --out runs/full/score.json
```

Key flags: `--batch-size N` (documents per `POST /documents/batch` request, default 1 = the single-document endpoint), `--top-k 10`, `--route-mode hybrid` (or `hierarchical` with `--max-leaves N`), `--max-tokens 1024`, `--strategy`,
`--instructions`, `--max-chunks-per-document`, `--rerank-candidates`, `--beam`, `--min-score`,
`--concurrency 1`, `--limit N`, `--ids FILE` (only these questions; repeatable), `--dry-run`, `--ingest corpus|gold`, `--tree`, `--leaf-char-budget`, `--reuse-store`, `--keep-store`,
`--resume`, `--retrieval-only`, `--ingest-only`, `--no-score`, `--erb-args '...'`. `--ingest-only`
stops after ingest and keeps the store for a later `--reuse-store` run. The four retrieval knobs are
sent only when given and are recorded in `meta.json`; the server clamps them down to its
deployment values.

### Multi-leaf tree (`--tree`)

The full 511,962-document corpus (~688 M tokens) exceeds the default 1 M-token leaf guard
(`STRATA_LEAF_MAX_TOKENS`), so the leaderboard protocol needs many leaves. With `--tree` the
harness creates a root router named `enterpriserag-<data stem>`, one `group-<source_type>` router
per ERB source type, and `leaf-<source_type>-<NNNN>` leaves packed sequentially to roughly
`--leaf-char-budget` characters (default 3.5 M, about 1 M tokens). Assignment is deterministic
in corpus order, so `--resume --reuse-store` re-derives each document's leaf without a shard
manifest. Each leaf's description is written from up to six sampled document titles after
ingest (the server re-embeds it and rolls the profile up), and every ask/query targets the root
router, so tree routing is exercised and `routing.leaves` is recorded per row. Cleanup deletes
the root recursively. `meta.json` records `tree: true` and `tree_summary` (groups, leaves).

`--ingest gold` is a pipeline smoke test: it ingests only the selected questions'
`expected_doc_ids`, so document recall is trivially possible and the score is NOT comparable to
the leaderboard. `meta.json` records `quality_measurement: false` for it.

### Store lifecycle and resume

The leaf store is named deterministically `enterpriserag-<data stem>` (e.g.
`enterpriserag-questions`), created under the existing root router or as root on an empty
server. Every document is ingested with `source` = ERB source type, `title`, and
`source_id` = `dsid`. Ingest is bounded-concurrency and writes a resumable
`ingest_checkpoint.jsonl` (`{dsid, document_id, status}`); with `--resume --reuse-store` and an
existing store, checkpointed dsids are skipped. `--resume` also skips question_ids already
present in `results.jsonl` without an error (error rows are retried).

The store is deleted with `DELETE /api/stores/{id}` at the end — including on error and Ctrl-C —
unless `--keep-store`, because a leftover leaf changes routing for every other strata query. It
refuses to start if the store already exists unless `--reuse-store`.

### Outputs

- `answers.jsonl` — ERB schema (`question_id`, `answer`, `document_ids`); question and gold text
  are never written.
- `results.jsonl` — text-free per-question metrics: question_id, question_type, source_types,
  timings (`latency_ms_e2e`, `latency_ms_query`, `latency_ms_generate`, `timings_ms`),
  `n_results`, `n_documents_retrieved`, `n_gold`, `n_gold_retrieved`, `doc_recall` (null when no
  gold docs), `invalid_extra_docs` (null when no gold docs), `answer_chars`, `n_citations`,
  routing counts, `attempts` (ask/query attempts made; retries of transient 502/503/504 and
  transport errors, `--retries 3` with `--retry-backoff 5,20,60`), `stage_errors` (retried
  attempts and server-reported degradations such as `expansion_fallback: …`), and — beside the
  cited recall — the pre-citation-filter recall (`doc_recall_retrieved`,
  `n_gold_retrieved_prefilter`, `invalid_extra_docs_prefilter`,
  `n_documents_retrieved_prefilter`), so "not retrieved" and "retrieved but not cited" are never
  conflated. Failed questions are preserved as rows with `error` and `error_kind`; never dropped.
  After scoring, each row also carries ERB's per-question numeric scores (`erb_answer_correct`,
  `erb_completeness_pct`, `erb_combined` = completeness if correct else 0, plus recall/extra
  when present) — no judge text.
- `traces/<question_id>.json.gz` — for every answered question: the document ids of its gold
  documents, the final list before the citation filter, the documents in the prompt, the cited
  ones, and the server's stage trace (`trace_store.py`): the lists, the scores of every signal and
  passage, the judge's verdicts, the rewrites and the replies that could not be read. `run.py` always asks with `trace: true`;
  a server that predates the field sends none, the row then says `traced: false` and the run
  goes on.
- `meta.json` — config, store id/name, ingest stats (created/existing/resumed/collisions/seconds),
  gold-doc coverage for `--ingest gold`, counts, scoring summary.
- `score.json` — ERB scorer aggregate and question_type_stats (written by `score.py`), plus a
  text-free `question_scores` projection per question.

### Judge controls

Before trusting a score, run the judge controls (same positive/negative/citation-only shape as
the HotpotQA harness, through ERB's own scorer):

```bash
uv run python judge_controls.py --erb-repo ~/src/EnterpriseRAG-Bench --out runs/controls --repeat
```

Bounds: positive ≥ n−2 correct, negative ≤ 2, citation-only 0; `--repeat` rescores the positive
arm and reports per-question agreement (judge drift). Exit 3 if positive or negative fails.

## Rebuilding the full store

A dump is the first line of recovery. `rebuild_store.py` is the second: it makes the 511,794-document
store again from the corpus parquet and two saved files, `leaf_manifest.jsonl.gz` and
`ingest_checkpoint.jsonl.gz`. All three are checked against pinned sha256 values and only read.

It needs an empty database with a strata server on it, `psql` access (`PGPASSWORD`), the `strata`
command with the server's environment, and about 6 GB for `--out`. Tokens come from
`STRATA_API_TOKEN` and `STRATA_EMBED_API_KEY`.

```bash
# A small store first: 5 of the 1,772 leaves, checked in the same way
uv run --extra corpus python rebuild_store.py run --limit 5 --out runs/rebuild-5 \
  --saved ~/bench/erb_v17_full --corpus ~/data/erb/test.parquet \
  --embed-url http://127.0.0.1:18011/v1 --lexical-index-dir /var/lib/strata/lexical
# Then everything, into another empty database: the same without --limit, and another --out.
# Checks alone, against any copy of the store. Writes verify.json; exit 1 on a mismatch.
uv run python rebuild_store.py verify --out runs/check --saved ... --embed-url ...
```

- **After a kill** run the same command again. `state.json` holds the finished steps; the ingest
  goes on from `ingest_checkpoint.jsonl`, which `run.py --resume --reuse-store` can use afterwards.
  A `strata` command that outlived the script keeps the lock, so a rerun refuses until it ends.
- **It refuses** a store that holds anything, another database than the one it started on, changed
  inputs, and an `--out` beside or under an input, under `strata-bench`, or with foreign files.
- **Load**: at most `--concurrency` requests at a time. A failure pauses all of them, up to a minute
  each time; a request that is too slow is repeated with fewer documents. After 30 minutes without
  any success it stops. Expect embedding to take a day or more; the estimate it prints covers the
  current step only, at the rate just measured.
- **Vector indexes** are dropped before the load and built after it. Give that build memory with
  `PGOPTIONS='-c maintenance_work_mem=8GB'`, or it is several times slower.
- **Adding a step**: append a `PostIngest` to `POST_INGEST` with the `strata` arguments
  (`{tenant}` and `{root}` are filled in) and one `Check` per thing to verify, SQL that gives 0 when
  nothing is missing. It then runs before the indexes are built, its first check is its progress, and
  `verify` repeats its checks. A new vector column also belongs in `HNSW_COLUMNS`.
- **Not the same as the original**: ids, the description texts, and the summaries, which are the
  server's own (`/summaries/generate`), not the topic passages of the published runs. `verify.json`
  lists as `not_checked` what it could not compare, such as the chunk count with `--limit`.

## Funnel runs: rehearse, run, report

```bash
# 1. Rehearse the exact command. Takes seconds and contacts nothing but itself.
uv run python run.py <all the arguments of the real run> --dry-run
# 2. Tune on the development questions only.
uv run python run.py ... --ids data/sets/quick_development.json --out runs/funnel_dev
uv run python funnel_report.py runs/funnel_dev
# 3. Prove the chosen settings on the held-out questions.
uv run python run.py ... --ids data/sets/quick_held_out.json --out runs/funnel_held_out
uv run python funnel_report.py runs/funnel_held_out --baseline runs/baseline_held_out
```

`--ids` keeps `--data`, and so the store name: a question file of its own would look for another
store.

**Question sets** (`data/sets/`, lists of question ids). `question_sets.py` draws them from the
committed `score.json` and `results.jsonl` files with seed 20261231; `--check` and a test compare
the files with the draw.

| set | n | how it was drawn |
|---|---:|---|
| `hard50` | 50 | the v11 run cited no gold document and answered wrong |
| `easy_controls` | 70 | correct and complete in each of the last five full runs (12-18-final, 12-18-v2, 12-23-v3, 12-24-v8, 12-26-v11), question types drawn in turn |
| `development` | 139 | the 120 `dev120` questions, already tuned on, plus the development share of the easy controls |
| `held_out` | 361 | every other question |
| `quick_development` | 60 | 30 hard + 30 easy, inside `development` |
| `quick_held_out` | 60 | 20 hard + 40 easy, inside `held_out` |

- All eight earlier full runs together leave no `project_related`, `high_level` or
  `info_not_found` question that was always perfect; the first three scored 41 to 54. Hence the
  last five.
- The hard questions were chosen because v11 failed on them. Any rerun gains there by chance, so
  never compare them with v11 itself: run the baseline again.
- The 20 held-out hard questions are not unseen: retrieval replays and the 2026-12-31 loss
  diagnosis covered all 50. They are held out from here on.

**Reading the report.** A gold document is charged to the first cut it did not pass after the last
one it did. `unknown id` means the run never learned the document's id; it is not a loss. `search,
or below the traced depth` means a signal found more than the 2,000 documents a trace keeps. A
comparison pairs the questions and calls a difference `within noise` when its 95 % interval contains
zero. Rewriting the same answers alone gives a full 500 a standard error of about 0.9 points; two
different versions differ by more (v8 to v11: +2.5, standard error 1.6, so within noise).

**What the rehearsal covers.** A clean run, a run killed between two answers and resumed, a server
restart, and a server that leaves out every optional field. It does not cover the ERB scorer,
`--snapshot-out` or reading the real corpus.

## Measurement loop: dev set, replays, paired comparison

A full 500-question run takes 13–20 h, so quality experiments are judged on a fixed 120-question
dev set with cheap replays first; a full run is the final proof only
(`docs/design/erb-quality-plan-2.md` §3).

- **Dev set** — `data/dev120.jsonl` (with `data/dev120.manifest.json`) is a deterministic
  stratified sample of the v11 scored rows: 30 zero-recall wrong, 16 full-recall wrong, 20
  full-recall incomplete, 20 partial recall, 20 controls, 10 no-gold, 4 zero-recall correct.
  Regenerate with `uv run python devset.py` (fixed seed; the other 380 rows are the holdout).
  `run.py --data data/dev120.jsonl` asks exactly those questions.
- **Paired comparison** — `paired.py` compares two `score.json` files per question (W/L/T and
  mean delta of combined/correct/completeness/recall), overall and per dev-set bucket:
  `uv run python paired.py --candidate runs/pilot/score.json --manifest data/dev120.manifest.json`.
- **Answer-only replay** — `replay_answer.py` renders the server's exact synthesis prompt
  (`prompts.py` + `snapshot.py`) from a recorded snapshot and calls the chat model directly, so
  prompt/source-selection variants are measured in minutes without rebuilding the server:
  `uv run python replay_answer.py --snapshot runs/retrieval/snapshot.jsonl --prompt v11 --out runs/answer_pilot`.
  `--gold-only` is the oracle: the gold document(s) as the only source, fetched from the bench
  corpus Postgres (`psql`; `PGPASSWORD` from the environment) — it measures the answer-stage
  ceiling of a bucket. `--prompt` picks a variant from `prompts.py` (`v11`, `v16`) or
  `--system-prompt-file FILE`. The chat call goes to `--chat-url` (default
  `http://127.0.0.1:18099/v1`, the bench stack's ir-proxy tunnel) with the bearer token from
  `--token-file`/`--token-key` (default `~/.config/strata-rag/licenses.env`, `VLLM_LICENSE_TOKEN`).
  Score the output with `score.py` + `judge_shim.py` as for a full run.
  Prompt rendering mirrors `src/ask.rs` (`expand_document_evidence` + `source_block_full`):
  `--context-max-chars` (default 160000, `STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS`) is one
  **global** budget across all documents with ranked chunks counted first and expansion in
  document rank order; `--expansion-fair` (default off, `STRATA_ASK_EXPANSION_FAIR`) enables
  fair-share expansion, partial passage labels and chunk-overlap stripping. Every `replay.jsonl`
  row records `context_max_chars`, `expansion_fair`, `source_chars`,
  `source_chars_available`, `prompt_truncated` (the global budget dropped chunks) and
  `prompt_over_budget` (ranked chunks alone exceed the cap); `meta.json` aggregates
  `n_prompt_truncated`, `n_prompt_over_budget`, `max_source_chars` and
  `max_replayed_prompt_chars`.
  **Snapshot caveat:** the `results/2026-12-28-dev120-answer` snapshot holds the documents the
  v11 run cited (post-`cited_docs_only`: median 4 docs, mean 6.9, max 50), not the server's
  real top-50 prompt (`top_k=50`, `max_chunks_per_document=1`), so it understates prompt clutter
  and truncation. When the bench stack is up, build a representative 50-doc snapshot from the
  pre-filter retrieval results with `replay_retrieval.py --snapshot-out FILE` (same request
  knobs; default `--top-k 50`) or `run.py --snapshot-out FILE` (from each successful ask
  response's top-k results; chunks from the bench corpus Postgres) and pass it to
  `replay_answer.py --snapshot FILE`. `--top-docs N`
  trims a larger snapshot to its first N ranked documents per row (it cannot pad a small
  cited-docs-only snapshot).
- **Retrieval-only replay** — `replay_retrieval.py` runs `POST /api/query` with the benchmark's
  request knobs and records the gold document's position in the returned top-k
  (`gold_positions`). With `--server-log FILE` (the bench server's stdout captured while the
  replay ran, `RUST_LOG=strata::selector=debug`) it parses the selector debug lines and records
  the gold position in the LLM selector's `shortlist` and `chosen` lists, the full per-part
  cross-encoder screen ranking (`gold_screen_pos`/`gold_screen_score`) and final ranking
  (`gold_final_ce_pos`/`gold_final_ce_score`), and the screen ranking's `parts`/`parts_seen`
  (`final_ce_parts`/`final_ce_parts_seen` for the final ranking) in `funnel.jsonl`; positions
  are indices into the full logged order, and unmapped uuids keep their slot. Capture the pod log
  by streaming (`kubectl logs -f <pod> > podlog.txt`): the 50-row debug log is ~10.5 MB and
  exceeds kubelet's 10 MiB log rotation, so a post-hoc `kubectl logs` can be truncated (a
  `parts_seen < parts` mismatch shows it). `--snapshot-out FILE` writes the answer-prompt
  snapshot for `replay_answer.py`.

## Scoring without an external provider key

ERB's scorer chooses its judge through `LLM_PROVIDER` and its own SDK client. The
`anthropic` provider builds `anthropic.Anthropic(api_key=...)` and streams `POST /v1/messages`;
the SDK honors `ANTHROPIC_BASE_URL`. `judge_shim.py` serves that small slice of the Anthropic
Messages API (streaming SSE and JSON) on loopback and translates each call to one non-streaming
`POST <upstream>/v1/chat/completions` — the estate inference-router (`model: local-llm`,
thinking off), the same instrument every HotpotQA judge record used — so the official scorer
runs with no OpenAI or Anthropic key. Supply the upstream with `--upstream-url` or
`ERB_JUDGE_UPSTREAM_URL` (the internal router base ending `/api/chat/completions`); no default is
checked in because this repository is public.

```bash
cd eval/enterpriserag
export ERB_JUDGE_UPSTREAM_URL=https://<internal-router-host>/api/chat/completions
uv run python judge_shim.py --port 18096 &            # token: ~/.config/strata-rag/licenses.env VLLM_LICENSE_TOKEN
LLM_PROVIDER=anthropic LLM_API_KEY=shim LLM_MODEL_NAME=local-llm \
CHEAP_LLM_MODEL_NAME=local-llm ANTHROPIC_BASE_URL=http://127.0.0.1:18096 \
uv run python score.py --erb-repo ~/src/EnterpriseRAG-Bench \
  --answers runs/full/answers.jsonl --out runs/full/score.json
```

The shim clamps the Anthropic client's hardcoded `max_tokens = 64000` to `--max-tokens`
(default 2048, because the served model rejects requests larger than its context), forces
`temperature 0.0` and `enable_thinking: false`, and reads the bearer licence token from a file
(`--token-file`, `--token-key`), never argv. `--upstream-url` is required (or set
`ERB_JUDGE_UPSTREAM_URL`); `--model` and `--timeout-s` are configurable (`--model` also reads
`ERB_JUDGE_MODEL`). The shim attributes its router calls for billing: when the upstream ends
`/api/chat/completions` it asks the router's `GET /api/whoami` for the licence's tenant and sends
`X-Project-Id` = that tenant uuid reversed (billing's tenant-level project id), once per shim;
`--project-id` or `ERB_JUDGE_PROJECT_ID` (a canonical UUID) overrides it and skips whoami. A
whoami failure warns on stderr and the judge still runs without the header.

**Caveat.** The judge model is `local-llm` — the same model the system answers with under the
estate config — so the resulting score is a self-graded, reproducible baseline, **not** a
leaderboard-comparable number against ERB's GPT-5/Claude judge configuration. Record the judge
model next to any score produced this way.

## Cost and caveats

- **Ingest cost.** The full corpus is 511,962 documents (~3.7 GB, 2.46 B characters). Ingest is
  synchronous embedding + indexing per document; expect it to dominate wall time and embedding
  cost. Measured 2026-12-14 on an ephemeral bench: 0.96 docs/s at concurrency 8 (500-document
  sample, 2 CPU) and 1.37 docs/s at concurrency 4 (722 gold documents in 525 s), so the full
  corpus is ~4–6 days of ingestion. Use `--reuse-store` + `--resume` after an interruption, or
  test one source type / slice zip first.
- **Leaf capacity (measured 2026-12-14).** Strata caps a leaf at `STRATA_LEAF_MAX_TOKENS`
  (default 1,000,000). A 500-document corpus sample failed with `409 leaf_full` at document 373
  on the default cap; the 500 questions' 722 gold documents alone total 1.32 M tokens (5,154
  chunks). The full corpus is ~688 M tokens by the same measure — about 688 default-sized
  leaves. A single-leaf `--ingest corpus` run cannot complete against the default cap; the
  harness and strata need multi-leaf sharding (~hundreds of leaves) before the full-corpus
  leaderboard protocol is runnable. Gold-scope runs for all 500 questions also need the
  bench's `STRATA_LEAF_MAX_TOKENS` raised (10 M in the 2026-12-14 record).
- **Judge non-determinism.** ERB's metrics are LLM-judged (correctness, per-fact completeness,
  and the default 3-judge correction flow), so identical runs can differ by a few points. Treat
  small deltas as noise. `--no-correction --skip-citation-stripping` removes the biggest sources
  of variance and cost.
- **Correction flow needs the corpus.** Enabling `--with-correction` requires ERB's full corpus
  and document index to regenerate gold answers/facts; the harness defaults it off.
- **Retrieval-only scoring.** ERB with empty answers still reports `average_recall_pct` and
  `average_invalid_extra_docs`, but correctness/completeness will be ~0; use a recall-only arm
  with that in mind.
- **No private defaults.** The harness defaults to localhost and public URLs only; the corpus
  and ERB checkout are supplied by the operator.

## Tests

```bash
uv run pytest -q && uv run ruff check . && uv run ruff format --check . && uv run basedpyright
```

The suite is fully offline: `respx` mocks strata, the ERB subprocess is mocked, and corpus tests
build small zip/JSON fixtures in `tmp_path`. It covers fixture integrity (500 questions, type
counts, 30 without gold docs, sha256), deterministic store naming, auth headers on every call
and cleanup, the full run's ERB answer schema and text-free results, error rows, store cleanup
on error/Ctrl-C/`--keep-store`, ingest checkpoint resume, `--ingest gold` subsetting,
retrieval-only mode, question_id resume, and score-command construction.
