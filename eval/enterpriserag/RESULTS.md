# EnterpriseRAG-Bench full corpus — 2026-12-26 v11 (image `sha-b052315`, official scorer, 500/500 scored)

Merged main `b052315` (#181 min-rank candidate order / deeper pool ceiling / screen concurrency / synthesis completeness, qualifier, abstention and no-narration rules; #182 research and expand timeouts 240 s for a busy chat provider / pair-AND lexical list with 16 content lexemes and 500 matches per pair), image `ghcr.io/nonagenticai/strata-rag:sha-b052315` (`sha256:922bab907e57a58abee172376a23228d31c35e7e5c852a10bdb75756ab1ebd72`). Bench stack namespace `strata-rag` (gitops PRs #5927, #5928, #5930, #5934; then #5936 converted the bench providers and ir-proxy ConfigMaps to content-hashed generators and rolled the pods): `pg-bench` (store `01a2798c-d01b-7746-8162-472cf1628159`, tenant `00000000-0000-7000-8000-0000000000b1`, `ivfflat.probes=64` for this run; 513,772 documents, 1,772 leaves, 2,513,190 chunks), `strata-bench` (`STRATA_CANDIDATE_MIN_RANK=true`, `STRATA_CANDIDATE_POOL=12000`, `STRATA_RERANK_CANDIDATES=12000`, `STRATA_LLM_RERANK_LLM_SCREEN_DOCS=3000`, `BATCH_DOCS=500`, `SCREEN_PICK=40`, `SCREEN_CHARS=160`, `TITLE_CHARS=120`, `SCREEN_CONCURRENCY=3`, `SCREEN_MAX_TOKENS=300`, `FINAL_DOCS=400`, `FINAL_HEAD_DOCS=200`, `FINAL_INCLUSIVE=true`, `SKIP_FINAL=false`, `MAX_TOKENS=300`, `HEAD_DOCS=200`, `STRATA_LEXICAL_STEM=true`, `STRATA_DOC_RERANK=false`, `STRATA_ASK_STRATEGY=single`, `STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS=160000`, `STRATA_REQUEST_TIMEOUT_MS=900000`, `STRATA_DB_STATEMENT_TIMEOUT_MS=300000`, `STRATA_RERANK_BATCH_CONCURRENCY=1`; chat provider timeout 300000), `ir-proxy`. No re-ingest: 511,957 checkpoint records resumed, 0 created, `created_leaves` 0. Providers: embed `BAAI/bge-m3` and rerank `BAAI/bge-reranker-v2-m3` on the estate text-inference service (MLX on mini2); chat `Qwen4-35B-A3B-FP8` `local-llm` (pgx vLLM via ir-proxy -> inference-router).

Request config: 500 questions, `route_mode=flat`, `top_k=50`, `max_chunks_per_document=1`, `candidate_pool=12000`, `rerank_candidates=12000`, `strategy=single`, `max_tokens=2048`, `expand=true`, `llm_rerank=true`, `research=true`, `graph=true`, `answer_mode=synthesis`, `cited_docs_only=true`, document-context expansion on (cap 160,000 chars), concurrency 6. Pipeline: expansion returns two HyDE passages and four rewrites plus up to five research queries; the candidate pool (12,000 chunks) is ordered by each document's best rank in any retrieval list (`STRATA_CANDIDATE_MIN_RANK`; chunks grouped by document, lookup depth 3,500 per list); the LLM screen reads up to 3,000 documents in six 500-document batches with 40 picks per batch (160-char excerpts, three batches in flight); the final listwise selection reads the picks plus the first 200 documents of the screen order (520-char excerpts, inclusive wording, at most 50 documents); the selected documents' chunks are cross-encoded by `bge-reranker-v2-m3` and the top 50 kept. Judge: `local-llm` via `judge_shim.py` (127.0.0.1:18096) -> bench chat tunnel; official ERB scorer `--no-correction --skip-citation-stripping --parallelism 8`; self-graded. **500 of 500 rows scored, 0 skipped.**

Run history: the first pass reached 223/500 rows; a concurrent gitops commit (#5936) rolled the bench pods at ~20:18 UTC and broke the SSH tunnel, failing the remaining 277 rows with `ReadError` in seconds. The tunnel was repointed to the new pod IPs and the run resumed (`--resume` retries error rows); 498 rows completed by 03:03 UTC and the two transient 503 rows (`qst_0253`, `qst_0444`) were retried at concurrency 2, finishing 500/500 with 0 errors.

| metric | prior full corpus `sha-c9610fd` (2026-12-24 v8) | this run `b052315` (v11) | delta |
|---|---:|---:|---:|
| average correctness | 81.80 % | **83.80 %** | +2.00 |
| average completeness | 81.79 % | **85.34 %** | +3.55 |
| combined (Overall Score) | 77.79 | **80.31** | **+2.52** |
| average document recall | 78.63 % | **84.58 %** | +5.95 |
| average invalid extra docs | 1.17 | **2.90** | +1.73 |

- Paired per question vs v8 (500 common rows): combined **71 W / 57 L / 372 T** (mean 80.31 vs 77.79); answer correct 419 vs 409; document recall better on 70 rows, worse on 27.
- The 75 zero-recall rows of v8: **39 now retrieve the gold document** (38 full, 1 partial); 32 of the 75 are answered correctly (8 in v8); average combined **40.3** (8.2 in v8); average document recall 51.3 % (0 %). Conversely 23 rows that had full recall in v8 lost the gold document.
- Latency (concurrency 6, shared text-inference and chat services): e2e median 491.7 s; median stage times embed 55.3 s, search 86.0 s, rerank 277.2 s, generate 53.6 s.
- **Leaderboard gap:** combined 80.31 is still far below the 98.36 codos.ai leaderboard best; the 0.90 goal is **not met**. Retrieval recall rose from 78.63 % to 84.58 % and the answer stage improved completeness (81.79 % -> 85.34 %), but 36 of the 75 v8 zero-recall rows still retrieve nothing (their gold document is outside the 3,000-document screen, or was dropped by the final selector), and 23 v8-full-recall rows lost the gold document (final-selector and screen-boundary losses).

| question type | n | correct % | complete % | combined | recall % | extra docs |
|---|---:|---:|---:|---:|---:|---:|
| basic | 175 | 89.14 | 91.48 | 87.93 | 92.00 | 2.33 |
| semantic | 125 | 69.60 | 72.73 | 65.84 | 71.20 | 3.92 |
| intra_document_reasoning | 40 | 92.50 | 95.00 | 92.50 | 95.00 | 0.45 |
| project_related | 40 | 85.00 | 77.08 | 69.91 | 74.45 | 6.08 |
| constrained | 30 | 90.00 | 95.56 | 88.30 | 96.67 | 0.60 |
| conflicting_info | 20 | 90.00 | 91.90 | 85.23 | 90.00 | 0.90 |
| completeness | 20 | 70.00 | 69.12 | 58.20 | 63.66 | 8.35 |
| miscellaneous | 20 | 95.00 | 91.25 | 91.25 | 100.00 | 0.20 |
| high_level | 10 | 80.00 | 87.50 | 80.00 | n/a (no gold) | 0.00 |
| info_not_found | 20 | 95.00 | 95.00 | 95.00 | n/a (no gold) | 0.00 |

Raw text-free rows, meta, score and provenance: `results/2026-12-26-v11/full-500/`.

---

# EnterpriseRAG-Bench full corpus — 2026-12-24 v8 (image `sha-c9610fd`, official scorer, 500/500 scored)

Merged main `c9610fd` (#168 cross-encoder screen before the LLM selector, #169 whole-chunk selector excerpts, #170 rerank batch concurrency + question+HyDE snippet terms, #171 LLM screen over the candidate pool / four HyDE passages / orig-heavy pool quotas / committed-answer prompt, #172 object-shaped `hyde_passages` parser, #173 inclusive LLM screen (20 picks per 400-document batch, 2 HyDE + 4 rewrites), #174 funnel knobs / skip-final path / most-relevant-first screen prompt / rank-major list head union, #175 quote-the-governing-source synthesis rules, #176 final selection reads the v3-style shortlist head besides the screen picks), image
`ghcr.io/nonagenticai/strata-rag:sha-c9610fd` (`sha256:5f1cf6fa6a3c54c0aa74363ef4ce12c4fd4e47f18cb4783515926bab54457c1b`). Bench stack namespace `strata-rag`, now declared in gitops (`clusters/strato/services/strata-rag/bench-*.yaml`, Flux kustomization `services`; PRs #5904, #5905, #5908): `pg-bench` (restored store `01a2798c-d01b-7746-8162-472cf1628159`, tenant `00000000-0000-7000-8000-0000000000b1`, DB `ivfflat.probes=128`; 513,772 documents = 511,794 corpus documents + 1,978 added 2026-12-18 by an earlier bench ingest; 1,772 leaves; 2,513,190 chunks), `strata-bench` (this image; `STRATA_LLM_RERANK_LLM_SCREEN_DOCS=2000`, `BATCH_DOCS=400`, `SCREEN_PICK=20`, `SCREEN_CHARS=120`, `TITLE_CHARS=120`, `FULL_CHARS=0` (520-char evidence snippet), `HEAD_DOCS=200`, `FINAL_DOCS=600`, `FINAL_HEAD_DOCS=400`, `SKIP_FINAL=false`, `SCREEN_MAX_TOKENS=220`, `MAX_TOKENS=300`, `STRATA_LEXICAL_STEM=true`, `STRATA_DOC_RERANK=false`, `STRATA_RERANK_CANDIDATES=4000`, `STRATA_CANDIDATE_POOL=4000`, `STRATA_RERANK_BATCH_CONCURRENCY=1`, `STRATA_ASK_STRATEGY=single`, `STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS=160000`, `STRATA_REQUEST_TIMEOUT_MS=900000`, `STRATA_DB_STATEMENT_TIMEOUT_MS=300000`, `RUST_LOG=strata_rag=info,strata::selector=debug`), `ir-proxy`. No re-ingest: 511,957 checkpoint records resumed, 0 created, `created_leaves` 0. Providers: embed `BAAI/bge-m3` and rerank `BAAI/bge-reranker-v2-m3` on the estate text-inference service (MLX on mini2, cohere rerank dialect); chat `Qwen4-35B-A3B-FP8` `local-llm` (pgx vLLM via ir-proxy -> inference-router).

Request config: 500 questions, `route_mode=flat`, `top_k=30`, `max_chunks_per_document=1`, `candidate_pool=4000`, `rerank_candidates=4000`, `strategy=single`, `max_tokens=2048`, `expand=true`, `llm_rerank=true`, `research=false`, `graph=false`, `answer_mode=synthesis`, `cited_docs_only=true`, document-context expansion on (cap 160,000 chars), concurrency 6. Pipeline: expansion returns two HyDE passages and four rewrites (original dense weight 25x, each variant 0.5x); LLM screen over up to 2,000 candidate documents (rank-major list head 200, then deep dense heads 100+100, then dense order) in five 400-document batches; final listwise selection over the picks plus the first 400 documents of the screen order (520-char excerpts, at most 30 documents); the selected documents' chunks are cross-encoded by `bge-reranker-v2-m3` and the top 30 kept; document refinement off. Judge: `local-llm` via `judge_shim.py` (127.0.0.1:18096) -> bench chat tunnel; official ERB scorer `--no-correction --skip-citation-stripping --parallelism 8`; self-graded. Judge controls (`results/2026-12-24-v8/erb-judge-controls.json`): positive 20/20, negative 0/20, citation-only 0/20.

Run history: the full run started 2026-12-24 08:31:18 UTC. the k3s control-plane node was drained and rebooted by `safe-node-reboot.sh` at 08:51 UTC (not this session), failing rows 14-500 with connection errors; the run was resumed at 09:07 UTC on the new pod IPs and completed 500 rows at 17:21 UTC with 41 transient error rows (36 HTTP 503 `generation_unavailable`, 5 `ReadTimeout`). Resumed passes retried them: 17:22 UTC (41 -> 13 errors), 18:26 UTC at concurrency 3 (13 -> 2), 18:52 UTC at concurrency 1 (2 -> 0). **500 of 500 rows scored, 0 skipped.** Two earlier 2026-12-24 runs were stopped on evidence: a 6-row run at 4,000-document screens (~360 s screen stage per question at concurrency 6) and a 75-row run with `SKIP_FINAL=true` that lost 10 of the first 68 v3 full-recall rows (paired recall 3 W / 10 L / 55 T); the selector debug log showed gold documents at screen-order positions 0-3 that the screen did not pick, which #176 fixes (final selection reads the v3-style shortlist head).

| metric | prior full corpus `sha-aaa6227` (2026-12-23) | this run `c9610fd` | delta |
|---|---:|---:|---:|
| average correctness | 78.87 % | **81.80 %** | +2.93 |
| average completeness | 81.27 % | **81.79 %** | +0.52 |
| combined (Overall Score) | 76.02 | **77.79** | **+1.77** |
| average document recall | 76.24 % | **78.63 %** | +2.39 |
| average invalid extra docs | 2.26 | **1.17** | −1.09 |

- Paired per question vs `aaa6227` (497 common rows): combined **62 W / 66 L / 369 T** (mean on common rows 77.86 vs 76.02); answer correct 38 W / 23 L / 436 T; document recall (470 gold rows) 51 W / 49 L / 368 T; invalid extra docs better on 155 rows, worse on 38. Three rows v3 skipped (`qst_0335`, `qst_0444`, `qst_0495`) are scored here (two correct).
- Zero-recall rows of 2026-12-23 (94): **40 now retrieve and cite the gold document**; 39 of the 40 are answered correctly; 44 of the 94 are answered correctly (13 before), average combined **44.4** (9.9 before). Conversely 21 rows that had full recall in v3 lost the gold document (13 of them v3-correct).
- Answer-stage losses: 23 rows correct in v3 are wrong now; 43 rows correct in both have lower completeness (mean −24.9 points; answers are shorter, median 1,142 chars vs 1,485 in v3, e.g. `qst_0133` lists only the smoke tier and omits the nightly tier).
- Latency (concurrency 6, shared text-inference and chat services): e2e p50 339 s, p95 473 s; median stage times embed 54.5 s, search 46.3 s, rerank 181.8 s, generate 43.6 s (v3: e2e p50 190.5 s).
- **Leaderboard gap:** combined 77.79 remains far below the 98.36 codos.ai leaderboard best and the 0.9 goal is **not met**. Zero-recall rows fell from 94 to 75; the remaining ones are the ceiling: on the 2026-12-23 set the gold document lies outside the top 2,000 dense candidates for 14 of 88 measured rows, and the screen's pick rate over in-pool gold documents is roughly half. The answer stage now costs more than it gains on already-retrieved rows (43 completeness drops, 23 correct->wrong), which is the next lever.

| question type | n | correct % | complete % | combined | recall % | extra docs |
|---|---:|---:|---:|---:|---:|---:|
| basic | 175 | 85.71 | 86.95 | 84.89 | 86.29 | 0.68 |
| semantic | 125 | 68.80 | 68.45 | 63.50 | 64.80 | 1.48 |
| intra_document_reasoning | 40 | 95.00 | 95.00 | 95.00 | 95.00 | 0.15 |
| project_related | 40 | 82.50 | 70.28 | 62.56 | 69.47 | 3.20 |
| constrained | 30 | 93.33 | 95.38 | 90.62 | 96.67 | 0.57 |
| conflicting_info | 20 | 85.00 | 86.52 | 80.95 | 60.00 | 0.50 |
| completeness | 20 | 65.00 | 67.32 | 55.75 | 58.80 | 4.20 |
| miscellaneous | 20 | 95.00 | 95.00 | 92.50 | 95.00 | 0.05 |
| high_level | 10 | 80.00 | 87.50 | 80.00 | n/a (no gold) | 0.00 |
| info_not_found | 20 | 85.00 | 90.00 | 85.00 | n/a (no gold) | 0.00 |

Raw text-free rows, meta, score and provenance: `results/2026-12-24-v8/full-500/`.

---

# EnterpriseRAG-Bench full corpus — 2026-12-23 v3 (image `sha-aaa6227`, official scorer, 497/500 scored)

Merged main `aaa6227` (#164 selector shortlist by per-list rank + synthesis source-selection prompt rules, #165 selector shortlist 200 -> 400 documents with 200 rank-major head slots, 100+100 deep dense heads and HyDE dense-list weight 2.0, #166 shortfall backfill from the deep dense heads), image
`ghcr.io/nonagenticai/strata-rag:sha-aaa6227` (`sha256:6035760e8e0eeb5dea8d1a98b38f7b58a58a39814ed400e9624fa25835c68cc2`). Bench stack namespace `strata-rag`: `pg-bench` (restored 511,794-doc / 1,772-leaf / 2,511,180-chunk store `01a2798c-d01b-7746-8162-472cf1628159`, tenant `00000000-0000-7000-8000-0000000000b1`, DB `ivfflat.probes=32`),
`strata-bench` (this image; `STRATA_DOC_RERANK=true`, `STRATA_RERANK_CANDIDATES=4000`, `STRATA_CANDIDATE_POOL=4000`, `STRATA_REQUEST_TIMEOUT_MS=600000`, `STRATA_DB_STATEMENT_TIMEOUT_MS=180000`, `RUST_LOG=strata_rag=info,strata::selector=debug`), `ir-proxy`. No re-ingest: 511,957 checkpoint records resumed, 0 newly created, `created_leaves` 0 (leaf manifest built from the existing tree). Providers: embed `BAAI/bge-m3` and rerank `BAAI/bge-reranker-v2-m3` on the estate text-inference service (MLX on mini2, cohere rerank dialect; same model identities as 2026-12-19; MLX on mini2 instead of the 2026-12-19 pgx vLLM instances, which were not running), chat `Qwen4-35B-A3B-FP8` `local-llm` (pgx vLLM :8001 via ir-proxy -> inference-router).

Request config: 500 questions, `route_mode=flat`, `top_k=20`, `max_chunks_per_document=1`, `candidate_pool=1600`, `rerank_candidates=1600`, `strategy=single`, `max_tokens=2048`, `expand=true`, `llm_rerank=true`, `research=true`, `graph=true`, `answer_mode=synthesis`, `cited_docs_only=true`, document-context expansion on (cap 160,000 chars), concurrency 5. Judge: `local-llm` via `judge_shim.py` (127.0.0.1:18096) -> bench chat tunnel; official ERB scorer `--no-correction --skip-citation-stripping --parallelism 8`; self-graded.

Run history: the full run started 2026-12-22 23:08:27 UTC and finished 2026-12-23 05:28:13 UTC in three passes (483 rows + 17 errors; resumed pass 500 rows + 6 errors; second resumed pass 500 rows + 3 errors). Errors were transient chat timeouts and rerank 503s from the MLX reranker under load. Three rows (`qst_0335`, `qst_0495`, `qst_0444`) kept failing with HTTP 502 `upstream_unavailable`: the listwise selector returned an empty selection and the pipeline fell back to cross-encoding the full 1600-candidate pool, which the MLX reranker answered with 503. They are skipped by the scorer: **497 of 500 rows scored**.

| metric | prior full corpus `sha-8cd7c39` (2026-12-19) | this run `aaa6227` | delta |
|---|---:|---:|---:|
| average correctness | 77.00 % | **78.87 %** | +1.87 |
| average completeness | 79.80 % | **81.27 %** | +1.47 |
| combined (Overall Score) | 73.69 | **76.02** | **+2.33** |
| average document recall | 75.64 % | **76.24 %** | +0.60 |
| average invalid extra docs | 2.29 | **2.26** | −0.03 |

- Paired per question vs `8cd7c39` (497 common rows): combined **65 W / 37 L / 395 T**; answer correct 30 W / 21 L / 446 T; document recall 34 W / 29 L / 434 T.
- Zero-recall rows of 2026-12-19 (94): 19 now retrieve and cite the gold document (0 before), 26 are answered correctly (0 before), average combined **24.2** (5.6 before). Of the 14 rows whose gold document was retrieved but answered wrong in 2026-12-19, 8 are now correct.
- **Leaderboard gap:** combined 76.02 remains far below the 92.64 end-to-end target and the 98.36 codos.ai leaderboard best. The 0.9 goal is **not met**. Retrieval recall remains the bottleneck: on the 94 zero-recall rows the original-question dense bi-encoder (IVFFlat probes=32, top 4000 chunks) places the gold document outside its top 4000 for 39 rows and between chunk rank 201 and 4000 for 35 more, and the selector's shortlist (400 documents drawn from up to 1600 candidate chunks) is where most remaining misses die. A single run of 94 zero-recall rows with the final code and config retrieved the gold document in top-20 for 24 of 75 non-error rows (v4 test; 32%), versus 14/93 (15%) for `sha-8cd7c39`.

| question type | n | correct % | complete % | combined | recall % | extra docs |
|---|---:|---:|---:|---:|---:|---:|
| basic | 175 | 84.00 | 87.29 | 83.33 | 85.71 | 1.42 |
| semantic | 125 | 59.20 | 62.86 | 55.31 | 53.60 | 3.43 |
| intra_document_reasoning | 39 | 89.74 | 91.03 | 89.74 | 89.74 | 0.54 |
| project_related | 40 | 82.50 | 79.98 | 70.99 | 76.74 | 5.17 |
| constrained | 30 | 93.33 | 95.78 | 90.62 | 96.67 | 0.63 |
| conflicting_info | 20 | 80.00 | 82.75 | 75.52 | 77.50 | 0.95 |
| completeness | 19 | 73.68 | 68.80 | 63.89 | 55.85 | 5.79 |
| miscellaneous | 20 | 90.00 | 95.00 | 90.00 | 95.00 | 0.25 |
| high_level | 10 | 80.00 | 87.50 | 80.00 | n/a (no gold) | 0.00 |
| info_not_found | 19 | 100.00 | 100.00 | 100.00 | n/a (no gold) | 0.00 |

Raw text-free rows, meta, score and provenance: `results/2026-12-23-v3/full-500/`.

---

# EnterpriseRAG-Bench full corpus — 2026-12-19 v2 (image `sha-8cd7c39`, official scorer, 500/500)

Merged main `8cd7c39` (#154 selector/ranking/cascade/profile fixes, #155 span full-form + reembed profile clear + selector 200, #156 synthesis superseded-value/self-check contract + synthetic span qualifier rule), image
`ghcr.io/nonagenticai/strata-rag:sha-8cd7c39` (`sha256:5ace661620003cf67e76f856162fc7c0267d8d6a7e3eeca390641d425215e49b`). Ephemeral bench stack
namespace `strata-rag`: `pg-bench` (restored 511,794-doc / 1,772-leaf / 2,511,180-chunk store `01a2798c-d01b-7746-8162-472cf1628159`, tenant `00000000-0000-7000-8000-0000000000b1`),
`strata-bench`, `ir-proxy`; providers bge-m3 (vLLM pgx :8010), bge-reranker-v2-m3 (vLLM classify pgx :8012, max-model-len 8192), Qwen4-35B-A3B-FP8 `local-llm` (pgx :8001). No re-ingest:
511,957 checkpoint records resumed, 0 newly created, 511,794 documents indexed. `documents.profile_text` / `profile_embedding` were backfilled for **511,794/511,794** root-tree documents
(200-character title + source + leading-chunk profile text embedded with bge-m3; `documents_profile_embedding_hnsw` on halfvec(1024)), alongside the existing title-embedding HNSW index.

Request config: 500 questions, `route_mode=flat`, `top_k=20`, `max_chunks_per_document=1`, `candidate_pool=800` (server ceiling 4000), `rerank_candidates=800`, `strategy=single`,
`max_tokens=2048`, `expand=true`, `llm_rerank=true`, `research=true`, `answer_mode=synthesis`, `cited_docs_only=true`, `graph=false`, document-context expansion on (cap 160,000 chars),
server `STRATA_DOC_RERANK=true` (docs 20, chunks 10), `STRATA_DB_MAX_CONNECTIONS=180`, `STRATA_REQUEST_TIMEOUT_MS=600000`, concurrency 6. Judge: `local-llm` via `judge_shim.py`
(127.0.0.1:18096) -> bench chat tunnel -> vLLM `/v1/chat/completions`; official ERB scorer `--no-correction --skip-citation-stripping --parallelism 8`; self-graded. The 21:47–02:24 UTC run completed
499/500 rows with 1 error (`qst_0226`, DB statement timeout at 365 s). A resumed run at 02:24 UTC with the eval client read timeout raised from 300 s to 900 s (`eval/enterpriserag/strata_client.py`)
skipped the 499 completed rows, retried `qst_0226`, and completed 500/500 rows with 0 errors; `results.jsonl` holds all 500 rows and `score.json` scores all 500.

| metric | prior full corpus `sha-296bd62` (2026-12-18) | this run `8cd7c39` | delta |
|---|---:|---:|---:|
| average correctness | 69.80 % | **77.00 %** | +7.20 |
| average completeness | 70.89 % | **79.80 %** | +8.91 |
| combined (Overall Score) | 65.17 | **73.69** | **+8.52** |
| average document recall | 65.33 % | **75.64 %** | +10.31 |
| average invalid extra docs | 4.33 | **2.29** | −2.04 |

- Paired per question vs `296bd62`: combined **99 W / 51 L / 350 T** (+8.52); answer correct 66 W / 30 L / 404 T; document recall (470 gold rows) 88 W / 26 L / 356 T;
  invalid extra docs (470 gold rows, lower better) 66 W / 281 L / 123 T.
- Latency (concurrency 6, 6-CPU bench DB with full profile index): e2e p50 190.0 s, p95 253.9 s; median stage times embed 12.7 s, search 75.7 s, rerank 34.2 s, generate 56.6 s.
- **Leaderboard gap:** combined 73.69 remains below the 92.64 end-to-end target and 98.36 codos.ai leaderboard best (correctness 99.2, completeness 98.54, recall 98.12, extras 0.87).
  Every question type improved except completeness combined (46.38 → 37.24; recall 47.08 → 51.17). The weakest areas remain semantic (combined 56.09, recall 55.20),
  completeness (37.24, recall 51.17) and project_related (63.46, recall 74.39). **The bar is not met**; this is a +8.52 combined / +10.31 recall improvement over the
  same 500 questions and official scorer, self-graded.

| question type | n | correct % | complete % | combined | recall % | extra docs |
|---|---:|---:|---:|---:|---:|---:|
| basic | 175 | 81.71 | 84.51 | 79.58 | 82.29 | 1.94 |
| semantic | 125 | 58.40 | 62.77 | 56.09 | 55.20 | 2.88 |
| intra_document_reasoning | 40 | 92.50 | 92.77 | 92.14 | 92.50 | 0.60 |
| project_related | 40 | 77.50 | 75.84 | 63.46 | 74.39 | 5.22 |
| constrained | 30 | 96.67 | 96.32 | 93.94 | 98.33 | 0.57 |
| conflicting_info | 20 | 85.00 | 84.84 | 78.45 | 80.00 | 0.90 |
| completeness | 20 | 45.00 | 55.43 | 37.24 | 51.17 | 5.10 |
| miscellaneous | 20 | 90.00 | 92.50 | 87.50 | 100.00 | 0.25 |
| high_level | 10 | 80.00 | 97.50 | 80.00 | n/a (no gold) | 0.00 |
| info_not_found | 20 | 100.00 | 100.00 | 100.00 | n/a (no gold) | 0.00 |

Raw text-free rows, meta, score and provenance: `results/2026-12-18-v2/full-500/`.

---

# EnterpriseRAG-Bench full corpus — 2026-12-18 final (image `sha-296bd62`, official scorer, 500/500)

Merged main `296bd62` (PR #147 robust LLM-selector reply parser, #148 LLM-selector fast path that
cross-encodes only the selected documents' chunks, #149 corpus-vocabulary research queries
`research: true`, #150 multi-hop step-score promotion + restored full-phrase span prompt, #151
screening concurrency/token tuning, #152 selector title cap 140 chars), image
`ghcr.io/nonagenticai/strata-rag:sha-296bd62`
(`sha256:7a3278984f9997cde0419243b287ec10493e149c9e40425b80c250260806d98f`). Ephemeral bench stack
namespace `strata-rag`: `pg-bench` (restored 511,794-doc / 1,772-leaf / 2,511,180-chunk store
`01a2798c-d01b-7746-8162-472cf1628159`, tenant `00000000-0000-7000-8000-0000000000b1`, DB
`ivfflat.probes=32`), `strata-bench`, `ir-proxy`; providers bge-m3 (vLLM pgx :8010), bge-reranker-v2-m3
(MLX mini2), Qwen4-35B-A3B-FP8 `local-llm` (pgx :8001). No re-ingest: 511,957 checkpoint records
resumed, 0 newly created; existing title-embedding HNSW index reused.

Request config: 500 questions, `route_mode=flat`, `top_k=10`, `max_chunks_per_document=1`,
`candidate_pool=800` (server ceiling 4000), `rerank_candidates=800`, `strategy=single`,
`max_tokens=2048`, `expand=true` (HyDE + 8 rewrites), `llm_rerank=true` (LLM listwise selector,
up to 600 screened docs, final top 30 → at most 10), `research=true` (up to 8 first-pass
title/excerpt candidates → up to 5 new queries), `graph=false`, document-context expansion on
(cap 160,000 chars), server `STRATA_DOC_RERANK=true` (fast path skips full cross-encoder/doc
refinement when the selector succeeds), `STRATA_SHORT_ANSWER_EXTRACT=false`,
`STRATA_DB_MAX_CONNECTIONS=180`, `STRATA_REQUEST_TIMEOUT_MS=600000` for the final leg. The run
started at concurrency 5 (16 rows), restarted at concurrency 8 (357 new rows to 373 total), then
restarted at concurrency 6 with the 600 s request timeout for the remaining 127 rows to avoid
request-timeout rows on multi-gold questions; `--resume` skipped completed rows each time and
there were 0 error rows overall. Judge: `local-llm` via `judge_shim.py` (127.0.0.1:18098) →
bench chat tunnel 18013; official ERB scorer `--no-correction --skip-citation-stripping
--parallelism 8`; self-graded. Prior judge sanity controls (positive 4/4, negative 0/4,
citation-only 0/4) apply to the same instrument; not re-run this session. 500/500 answers scored,
0 skipped.

| metric | prior full corpus `sha-6891330` (2026-12-17) | this run `296bd62` | delta |
|---|---:|---:|---:|
| average correctness | 57.20 % | **69.80 %** | +12.60 |
| average completeness | 61.17 % | **70.89 %** | +9.72 |
| combined (Overall Score) | 53.95 | **65.17** | **+11.22** |
| average document recall | 50.50 % | **65.33 %** | +14.83 |
| average invalid extra docs | 9.29 | **4.33** | −4.96 |

- Paired per question vs `6891330`: combined **125 W / 60 L / 315 T** (exact sign p = 2.0e-06,
  +11.22); answer correct 100 W / 37 L (p = 7.0e-08); document recall 128 W / 39 L
  (p = 2.9e-12); invalid extra docs (lower better) 11 W / 365 L (p = 6.2e-93, 30 no-gold rows).
- Latency (mixed concurrency 5/8/6, single 6-CPU bench DB): e2e p50 158.2 s, p95 237.0 s;
  median stage times embed 14.9 s, search 52.6 s, rerank 53.0 s, generate 26.2 s.
- **Leaderboard gap:** combined 65.17 remains below the 92.64 end-to-end target and 98.36
  codos.ai leaderboard best (correctness 99.2, completeness 98.54, recall 98.12, extras 0.87).
  Every question type improved or held except project_related combined (56.40 → 55.47, recall
  47.11 → 57.84 but completeness 69.82 → 65.76); the weakest areas remain semantic (combined
  43.73, recall 42.40), completeness (46.38, recall 47.08) and project_related (55.47, recall
  57.84). 278 of 470 gold rows retrieved all gold documents; 136 rows retrieved none (30 rows have
  no gold documents). The target is honestly **not met**; this is a +11.22 combined / +14.83
  recall improvement on the same 500 questions and official scorer.

| question type | n | correct % | complete % | combined | recall % | extra docs |
|---|---:|---:|---:|---:|---:|---:|
| basic | 175 | 75.43 | 75.11 | 72.91 | 74.29 | 3.06 |
| semantic | 125 | 48.00 | 52.57 | 43.73 | 42.40 | 5.70 |
| intra_document_reasoning | 40 | 70.00 | 73.96 | 70.00 | 75.00 | 2.83 |
| project_related | 40 | 75.00 | 65.76 | 55.47 | 57.84 | 7.53 |
| constrained | 30 | 86.67 | 95.60 | 85.42 | 93.33 | 5.93 |
| conflicting_info | 20 | 90.00 | 81.80 | 78.26 | 77.50 | 2.35 |
| completeness | 20 | 55.00 | 58.79 | 46.38 | 47.08 | 5.25 |
| miscellaneous | 20 | 85.00 | 84.17 | 79.17 | 90.00 | 2.20 |
| high_level | 10 | 70.00 | 77.50 | 70.00 | n/a (no gold) | 0.00 |
| info_not_found | 20 | 100.00 | 100.00 | 100.00 | n/a (no gold) | 0.00 |

Raw text-free rows, meta, score and provenance:
`results/2026-12-18-final/full-500/`.

---

# Retrieval-fix pilots — 2026-12-18 (image `sha-f1434df`, official ERB scorer, 20-question hard subset + 60-question stratified paired subset)

Merged main `f1434df` (PR #141 retrieval-order document refinement, title-dense ef/overfetch/bounded
concurrency, original-query dense weight 5, ranked title-phrase lateral; on top of #136 eight
rewrites, #135 doc-chunk representative, #133 min_rerank_score, #131 doc_rerank, #139 ingest batch
fix), image `ghcr.io/nonagenticai/strata-rag:sha-f1434df`. Bench stack in namespace `strata-rag`,
existing 511,794-doc / 1,772-leaf / 2,511,180-chunk store root `01a2798c-d01b-7746-8162-472cf1628159`,
tenant `…b1`; DB `ivfflat.probes=64`. Request config: `route_mode=flat`, `top_k=10`,
`max_chunks_per_document=1`, `rerank_candidates=800` (`STRATA_RERANK_CANDIDATES=800`),
`candidate_pool=4000`, `expand=true`, `strategy=single`, `doc_rerank=true` (docs 20, chunks 10),
`min_rerank_score=0`, `ask_expand_documents=true`, document context max 120,000 chars,
`max_tokens=2048`, concurrency 3 (ask20) / 2 (resume). Judge: `local-llm` via `judge_shim.py`
(127.0.0.1:18098) -> `ir-proxy` 18099; official ERB scorer `--no-correction
--skip-citation-stripping --parallelism 4`; self-graded.

This is a **pilot subset, not the 500-question leaderboard cell**: 8 known-fail basic
(`qst_0032,0038,0041,0050,0056,0058,0061,0064`) + 6 semantic (`qst_0176-0181`) + 3
project_related (`qst_0341-0343`) + 3 conflicting_info (`qst_0411-0413`), 20 answers, 0 errors.

| metric | ask20 (`f1434df`) | phase-2 `18635a2` on the 14 overlapping questions |
|---|---:|---:|
| average correctness | **65.00 %** | 35.71 % (5/14) |
| average completeness | 60.25 % | — |
| combined | **55.25** | **33.93** |
| average document recall | 59.58 % | — |
| average invalid extra docs | 9.10 | — |

Paired on the 14 overlapping questions: combined **33.93 → 48.21** (+14.28, +42 % relative),
correct 5 → 7 (gained `qst_0038`, `qst_0050`, `qst_0061`; lost `qst_0176`). By type (ask20):
basic combined 50.00 (correct 50 %, recall 50 %), semantic 45.83 (50 % / 50 %), project_related
73.33 (100 % / 63.9 %), conflicting_info 70.00 (100 % / 100 %). Extras remain 9.1 because every
returned top-10 document is submitted (no relevance cutoff in this arm).

Retrieval-only 10-question arm on the same known-fail slice: original image 3/10, probes64+min0
without code fixes 4/10, retrieval-phase4 budget 400 **5/10**, budget 800 **6/10** (`qst_0032`
recovered by the retrieval-order doc refinement; `qst_0041` at exact dense rank 144 recovered by
the widened original-list quota). Remaining misses: `qst_0056` (gold doc rank 1 dense, but its
answer chunk reranks below top-10), `qst_0058`, and semantic `qst_0178`/`qst_0180` (best dense
rank 1271 across all 10 query variants — outside every quota).

Stratified 60-question paired subset (40 basic + 20 semantic sampled seed 42 from the 175+26
phase-2 scored rows; same image/config, concurrency 4 then 2 after a k3s control-plane restart,
0 errors): correctness **63.33 %** (phase-2 65.0 %), completeness **68.02 %** (63.48 %), combined
**62.17** (phase-2 61.42; paired 6 W / 6 L / 48 T), document recall **66.67 %** (66.67 %; basic
82.5 % vs 80.0 %, semantic 35.0 % vs 40.0 %, 3 gained / 3 lost), extras 9.33. On this random slice
the combined delta is +0.75 and recall is unchanged: the retrieval-fix gains observed on the hard
known-fail pilots are not uniform across the corpus — semantic deep-rank misses remain the main
gap (e.g. `qst_0178` best dense rank 1271 across 10 variants is outside every list quota) and the
no-cutoff arm still returns 10 documents per question (extras 9.33).

Raw text-free rows, meta, score and provenance:
`results/2026-12-18-phase3/{ask20,ask60}/`. Full-500 rerun was not completed in this session
(throughput ~33 s/question at concurrency 3-4 on the 6-CPU bench DB, ~4 h for 500); the earlier
full-500 baseline (image `6891330`, 2026-12-17) was combined 53.95 / recall 50.50 / extras 9.29,
so the ERB leaderboard bar (92.64; best 98.36) remains unmet.

---

# EnterpriseRAG-Bench full corpus — 2026-12-17 (image `sha-6891330`, official scorer, 500/500)

Merged main `6891330` (`#124` document title-embedding retrieval leg, candidate pool ceiling
4000, `strata backfill-titles`; on top of `#123` flat route, short answers, Rust/Postgres entity
graph with typed relations), image `ghcr.io/nonagenticai/strata-rag:sha-6891330`
(`sha256:4c780e0f330a7b6f4dfeb42740d4e74a6f30b8b3e0496b503405fbb4bac7aea5`). Bench stack in
namespace `strata-rag` (ephemeral benchmark stack): `pg-bench` (restored 511,794-doc / 1,772-leaf /
2,511,180-chunk store `01a2798c-d01b-7746-8162-472cf1628159`, tenant
`00000000-0000-7000-8000-0000000000b1`), `strata-bench`, `ir-proxy`. No re-ingest: 511,957
checkpoint records resumed, 0 created. Stored schema additions used in this run: migration 0036
`documents.title_embedding` backfilled for 513,565 documents (BAAI/bge-m3 vectors computed with the
same title||source / 500-char rule, loaded by pgvector binary COPY; HNSW index built in 2m47s);
chunk vectors served by IVFFlat lists=512 with `ivfflat.probes=16` (the restored bench DB did not
carry migration 0009's HNSW). The full-corpus graph job also completed on this store (1,310,578
entities, 1,500,000 co-occurrence edges at the cap, 22,108 Leiden communities); query-time graph
augmentation was off for this ERB run.

Request config: 500 questions, `route_mode=flat` (all 1,772 leaves), `top_k=10`,
`max_chunks_per_document=1`, `candidate_pool=4000`, `rerank_candidates=50`, `strategy=single`,
`max_tokens=1024`, query expansion off, document-context expansion on (cap 160,000 chars),
concurrency 2. Judge: `local-llm` (Qwen4-35B-A3B-FP8) through `judge_shim.py` (127.0.0.1:18098) ->
router 18099; official ERB scorer `--no-correction --skip-citation-stripping --parallelism 8`.
Prior judge sanity controls (positive 4/4, negative 0/4, citation-only 0/4) apply to the same
instrument; not re-run this session. 500/500 answers scored, 0 skipped.

| metric | prior full corpus `sha-3bbb95c` (2026-12-15) | this run `6891330` | delta |
|---|---:|---:|---:|
| average correctness | 54.80 % | **57.20 %** | +2.40 |
| average completeness | 61.28 % | **61.17 %** | −0.11 |
| combined (Overall Score) | 52.26 | **53.95** | **+1.69** |
| average document recall | 49.21 % | **50.50 %** | +1.29 |
| average invalid extra docs | 8.53 | 9.29 | +0.76 |
| answered / skipped / errors | 500 / 0 / 0 | 500 / 0 / 0 | — |

Paired by question against the 2026-12-15 full-corpus run (same 500 questions and scorer):
correctness **66 W / 54 L / 380 T** (exact two-sided sign test p = 0.315), completeness **101 W /
104 L / 295 T** (p = 0.889), combined **83 W / 74 L / 343 T** (p = 0.523), document recall **72 W /
64 L / 334 T** (p = 0.549). **The change is not statistically significant at n=500: the ERB
leaderboard target (codos.ai 98.36 overall / 98.12 recall; fresh end-to-end top 92.64) was not
met.** The measured diagnosis is that retrieval remains the bottleneck: flat dense ANN over the
2.51M chunks (probes=16) has a BGE-M3 recall ceiling around 0.55–0.62 recall@100 docs even with
title-vector fusion (+~0.05 offline), and cross-encoder reranking cannot recover gold documents
that never enter the candidate pool.

Per question type (combined; prior → this): basic 53.50 → **57.80** (n=175), semantic 35.58 →
32.20 (n=125), intra_document_reasoning 60.00 → **70.00** (n=40), project_related 41.54 → **56.40**
(n=40), constrained 65.09 → **72.41** (n=30), conflicting_info 68.66 → 54.47 (n=20), completeness
35.02 → 29.28 (n=20), miscellaneous 82.50 → 62.50 (n=20), high_level 58.00 → **68.00** (n=10),
info_not_found 100.00 → 100.00 (n=20). Latency at concurrency 2, ms: e2e p50 41,200 / p95 84,700;
query p50 16,300 / p95 37,600; generate p50 21,600 / p95 58,400.

Run passes (all in `provenance.json`): main pass started 06:22:17Z, stopped at 350 rows to
re-evaluate config; resumed pass 08:49:48Z–09:57:01Z reached 500 rows with 23 rerank-timeout
(`retryable: timeout`/503) error rows; a 10:26 retry pass failed all 23 during a rerank-provider
degradation; an 11:14 concurrency-1 retry fixed 20 of 23; the final 11:39 retry of the 3 remaining
rows at `rerank_candidates=20`, concurrency 1 succeeded → 500/500 rows, 0 errors. Scoring
11:45–12:07 UTC.

---

# EnterpriseRAG-Bench rerun — 2026-12-15/16 (image `sha-3bbb95c`, official scorer)

Merged main `3bbb95c` (`#119` answer prompts, `#120` hierarchical rerank widening, `#121` A2
hierarchy builder), image `ghcr.io/nonagenticai/strata-rag:sha-3bbb95c`
(`sha256:58da82e94901436236bcafac01ea45a09ee1d4e54061626db88aea417f737d74`). Raw artifacts:
`results/2026-12-15-rerun/` (`weak60/`, `full-500/`, `erb-judge-controls.json`). Judge:
`local-llm` via local `judge_shim.py` (127.0.0.1:18098) -> local port-forward
127.0.0.1:18099 -> internal inference-router; official ERB scorer `--no-correction --skip-citation-stripping
--parallelism 8`. Judge controls: positive 4/4, negative 0/4, citation-only 0/4 — pass.
Self-graded caveat applies (not leaderboard-comparable). The inference-router tenant was
topped up with a 1,000,000,000-token manual monthly stacking budget after the original 50M
monthly cap was exhausted.

## Full corpus — all 500 questions, hierarchical tree (511,794 docs, 1,772 leaves)

Corpus: `~/data/erb/test.parquet` (sha256 `6b0747bf…`), restored root
`01a2798c-d01b-7746-8162-472cf1628159` (`enterpriserag-questions`, tenant `…00b1`) with 9 routers,
1,772 leaves, 511,794 documents, 2,511,180 chunks, 17,156 `store_summaries`. No re-ingest: the
manifest (511,957 rows, sha256 `592cdda0…`) and checkpoint (511,957 rows, sha256 `1e0dca3f…`)
were reconstructed from the DB; 163 content-dedup collided dsids were matched to their duplicate
stored document by Rust-normalised content_hash and assigned its leaf. Request config: 500
questions, `route_mode=hierarchical`, `max_leaves=256`, `strategy=single`, top_k 10, max_tokens
1024, expansion on (default), `STRATA_RERANK_CANDIDATES=20` with the new #120 default
`STRATA_HIERARCHICAL_RERANK_CANDIDATES=100` effective on multi-leaf routes (5 batches of 20
passages, up to 2 in flight per query). 0 error rows, 0 skipped rows, every row `strategy=single`.

| metric | prior full corpus (`sha-5fe43e2`, 2026-12-15) | this rerun (`sha-3bbb95c`) | delta |
|---|---:|---:|---:|
| average correctness | 44.20 % | **54.80 %** | +10.60 |
| average completeness | 48.71 % | **61.28 %** | +12.57 |
| combined (Overall Score) | 41.29 | **52.26** | **+10.97** |
| average document recall | 44.71 % | **49.21 %** | +4.50 |
| average invalid extra docs | 8.62 | 8.53 | −0.09 |
| answered / skipped / errors | 500 / 0 / 0 | 500 / 0 / 0 | — |

Per question type (combined; prior → this): basic 47.77 → 53.50 (n=175), semantic 28.80 → 35.58
(n=125), intra_document_reasoning 57.50 → 60.00 (n=40), project_related 47.63 → 41.54 (n=40,
−6.09), constrained 55.67 → 65.09 (n=30), conflicting_info 62.38 → 68.66 (n=20), completeness
19.70 → 35.02 (n=20), miscellaneous 58.33 → 82.50 (n=20), high_level 0.00 → 58.00 (n=10),
info_not_found 0.00 → 100.00 (n=20). Paired by question against the prior full-corpus record:
correctness **71 W / 18 L / 411 T** (exact two-sided sign test p = 1.30e-08), recall **40 W /
15 L / 415 T** (p = 0.0010), completeness improved 127 / worsened 52 / tied 321. Latency at the
mixed concurrency passes, ms: e2e p50 69,371 / p95 123,771; query p50 45,480 / p95 76,106;
generate p50 21,590 / p95 62,336 (rerank p50 22,882; search p50 20,709; mean 194.4 leaves).

Run passes (ask): an initial concurrency-8 attempt aborted after 6 rows because #120's batched
100-candidate rerank (8 asks × 2 concurrent batches) returned rerank 503 busy; the main
concurrency-4 pass reached 340 non-error rows + 13 transient `rerank timeout` /
`generation_unavailable` rows before a timeout burst; a short concurrency-2 subset, then a
concurrency-4 resume reached 500 rows with 2 `generation_unavailable` error rows (`qst_0465`,
`qst_0466`), and a final concurrency-2 `--resume` retried those two to a clean 500/500, 0 error
rows. Ask window 03:27:50–06:27:49 UTC; scoring 06:28:02–06:50:18 UTC (22m16s). Committed
`meta.json` is the final retry pass (498 resumed, 2 asked, 0 errors); the full pass history,
manifest/DB hashes, and per-pass logs are in `results/2026-12-15-rerun/full-500/provenance.json`.

## Weak-category subset 60 (gold scope, 284 docs)

60 questions (`completeness` 20 + `project_related` 40, reconstructed deterministically from the
committed fixture; sha256 `19115238…`), 284 gold docs, 0 error rows, 0 skipped, strategy
`multi_hop`, top_k 10, hybrid, max_tokens 1024, rerank_candidates 20, document-context expansion
on (default), concurrency 4. Ask 02:17:57–02:50:59 UTC (33m02s); scoring 02:53:54–03:01:19 UTC.

| metric | base (`sha-5fe43e2`, expand=false) | expand (`sha-5fe43e2`, expand=true) | this rerun (`sha-3bbb95c`, expand=true) | delta vs prior expand |
|---|---:|---:|---:|---:|
| average correctness | 70.00 % | 86.67 % | **91.67 %** | +5.00 |
| average completeness | 66.44 % | 80.26 % | **81.52 %** | +1.26 |
| combined (Overall Score) | 52.20 | 74.12 | **78.30** | **+4.18** |
| average document recall (gold scope) | 85.60 % | 87.81 % | 86.87 % | −0.94 |
| average invalid extra docs | 3.68 | 3.28 | 3.38 | +0.10 |

Per type (this run): `project_related` n=40 correct 97.5 %, complete 81.93 %, combined 81.10,
recall 92.33; `completeness` n=20 correct 80.0 %, complete 80.72 %, combined 72.72, recall 75.95.
Paired correctness vs prior expand: 3 W / 0 L / 57 T, exact sign test p = 0.25 (small sample;
completeness improved on 17, worsened on 14, tied 29 of 60). 0 error/skipped rows; per-question
60-row set matches the prior 60 question ids. Full provenance/deltas:
`results/2026-12-15-rerun/weak60/provenance.json`.

---

# EnterpriseRAG-Bench — 2026-12-15 expansion + full corpus (image `sha-5fe43e2`, official scorer)

Final image measured: `ghcr.io/nonagenticai/strata-rag:sha-5fe43e2`
(`sha256:c6b93eb254591a5fef28001002ed78b7f97f9d7e3d075ab2f8722c0676f17199`); `#117` merged
during the benchmark flips the measured expansion default on (`5b7ccd8`). Raw artifacts:
`results/2026-12-15-ask-expand/` (`weak60-base/`, `weak60-expand/`, `full-500/`, `paired.json`).
Judge: `local-llm` via `judge_shim.py` -> in-cluster `ir-proxy` (IR licence secretRef) ->
inference-router; official ERB scorer `--no-correction --skip-citation-stripping --parallelism 8`.
Judge controls (`2026-12-15/erb-judge-controls.json`): positive 4/4, negative 0/4, citation-only
0/4 — pass. Self-graded caveat applies (not leaderboard-comparable).

## Answer-quality arm — full-document evidence expansion (60-q weak subset, gold scope)

60 questions (`completeness` 20 + `project_related` 40), 284 gold docs, 0 error rows, strategy
`multi_hop`, top_k 10, hybrid, max_tokens 1024, rerank_candidates 20, concurrency 8 (base) / 4
(expand arm).

| metric | base (`expand=false`) | expansion (`expand=true`) | delta |
|---|---:|---:|---:|
| average correctness | 70.00 % | **86.67 %** | +16.67 |
| average completeness | 66.44 % | **80.26 %** | +13.82 |
| combined (Overall Score) | 52.20 | **74.12** | **+21.92** |
| average document recall (gold scope) | 85.60 % | 87.81 % | +2.21 |
| average invalid extra docs | 3.68 | 3.28 | -0.40 |

Paired correctness: **12 W / 2 L / 46 T**, exact two-sided sign test **p = 0.0129**; completeness
improved on 33/60 and worsened on 8/60. Clears the pre-registered bar (combined delta >= +5,
p <= 0.05), and HotpotQA n=150 non-regression passed (below). Default flag flipped in `#117`.

## Full-corpus run — all 511,962 docs, hierarchical repository search (500 questions)

511,794 docs indexed into 1,772 semantic leaves (8 groups; 2,511,180 chunks; manifest
`/tmp/strata-bench/semantic-full.jsonl`, sha256 `8d41ce78…`), 17,156 summary rows (topic-clustered
title passages per leaf + router title summaries), leaf-exact search over up to 256 routed leaves
(`route_mode=hierarchical`, `max_leaves=256`), `strategy=single`, expansion on, top_k 10,
max_tokens 1024, rerank_candidates 20, concurrency 8, 0 error rows (5 transient DB statement
timeouts re-asked at concurrency 2 and succeeded).

| metric | full corpus (500 q) |
|---|---:|
| average correctness | 44.20 % |
| average completeness | 48.71 % |
| combined (Overall Score) | 41.29 |
| average document recall | 44.71 % |
| average invalid extra docs | 8.62 |
| answered / skipped / errors | 500 / 0 / 0 |

Per question type: basic 47.77 (n=175), semantic 28.80 (n=125), intra_document_reasoning 57.50
(n=40), project_related 47.63 (n=40), constrained 55.67 (n=30), conflicting_info 62.38 (n=20),
completeness 19.70 (n=20), miscellaneous 58.33 (n=20), high_level 0.00 (n=10), info_not_found
0.00 (n=20). p50 e2e 84.4 s / p95 170.0 s (query p50 40.3 s, generation p50 37.5 s; bench had
6-node CPU saturation from 256-leaf exact scans and provider contention).

**Bottleneck measured:** routing itself is at the dense ceiling — ideal doc/chunk dense retrieval
on the 511k corpus reaches recall@256 docs 0.704 / @512 0.769, and summary routing reproduces
0.704 at max_leaves=256 (simulation over 500 question embeddings). The answer path reaches only
0.447 doc recall because intra-leaf hybrid + rerank_candidates 20 does not promote gold docs from
a ~50k-doc routed candidate pool; next lever is rerank/top_k budget or a cross-leaf rerank stage.
Also high_level (needs multi-document synthesis) and info_not_found both scored 0.00.

---

# EnterpriseRAG-Bench — 2026-12-15 (image `0211bd9`, 60-question weak-category subset, official scorer)

The 2026-12-15 session's measurement record. Final main is `ad95c8e`: it carries `#99`
(coverage prompt + missing-information plan steps) and reverts `#102` (`#104`), whose net effect
on answer quality was negative (recorded below). The server binary of `ad95c8e` is identical to
`sha-0211bd9`, the image measured here. Raw artifacts: `results/2026-12-15/`
(`erb-subset60-base/`, `erb-subset60-102/`, `erb-judge-controls.json`).

Judge controls (4 questions, official scorer through `judge_shim.py`, local-llm): positive 4/4
(bound ≥2), negative 0/4 (bound ≤2), citation-only 0/4 (bound ≤0) — all pass.

## Subset result — completeness + project_related (60 questions, 284 gold docs)

The subset is the 20 `completeness` and 40 `project_related` rows of the committed 500-question
fixture (the two weakest categories), ingested as their 284 gold documents (`--ingest gold`),
asked with `strategy: multi_hop`, top_k 10, hybrid, max_tokens 1024, concurrency 4, 0 error rows.
The previous record's per-question results (`results/2026-12-14-u3`, image `d001ce2`) were
recomputed on the same 60 questions for the paired comparison:

| metric (60 questions) | 2026-12-14 (`d001ce2`) | 2026-12-15 (`0211bd9`, #99) | delta |
|---|---:|---:|---:|
| average correctness | 70.00 % | 70.00 % | 0.00 |
| average completeness | 62.81 % | **64.44 %** | +1.63 |
| combined (Overall Score) | 50.13 | **52.59** | +2.46 |
| average document recall (gold scope) | 85.49 % | 85.70 % | +0.21 |
| average invalid extra docs (gold scope) | 4.58 | 3.78 | −0.80 |
| `completeness` category: correctness / completeness / combined | 45.0 / 52.4 / 33.6 | **50.0 / 57.6 / 38.3** | +5.0 / +5.2 / +4.7 |
| `project_related` category: correctness / completeness / combined | 82.5 / 68.0 / 58.4 | 80.0 / 67.9 / 59.7 | −2.5 / −0.1 / +1.3 |

Paired correctness against the prior record: 5 W / 5 L / 50 T, exact sign test p = 1.0 (60
questions is a small sample; the completeness-category gain is 3 W / 2 L). The judge is the same
self-graded `local-llm` instrument (`--no-correction --skip-citation-stripping`); gold-scope
recall/extra-docs are not leaderboard-comparable. Cross-date caveats apply; judge controls pass.

## Negative arm — `#102` multi_hop step document coverage (reverted in `#104`)

`#102` changed multi-hop step queries to `top_k = 5, max_chunks_per_document = 1`. Measured on
the same 60 questions, same image family (`sha-405af51` vs `sha-0211bd9` parent):

| metric | base (`0211bd9`) | #102 (`405af51`) | delta |
|---|---:|---:|---:|
| document recall (per row mean) | 0.857 | **0.948** | +0.091 |
| mean documents retrieved | 7.80 | 11.45 | +3.65 |
| average correctness | 70.00 % | 65.00 % | −5.00 |
| average completeness | 64.44 % | 63.05 % | −1.39 |
| combined | 52.59 | 50.57 | −2.02 |
| `project_related` correctness | 80.0 % | 70.0 % | −10.0 |
| `completeness` combined | 38.3 | 44.7 | +6.4 |

Paired correctness 5 W / 8 L / 47 T, p = 0.58. More documents in the answer context improved
document recall and the completeness category but confused `project_related` answers (wrong
specifics chosen from added passages), so the change was reverted in `#104` and recorded here.
Raw artifacts: `results/2026-12-15/erb-subset60-102/`.

## U0 — full-corpus measurement (2026-12-15) and why it stays un-run

The full 511,962-document corpus is 2,464,987,973 characters. The 722 unique gold documents (one
corpus row is a duplicate dsid; the harness keeps the first occurrence and skips the second) are
4,730,141 characters / 1,320,325 tokens (3.58 chars/token), projecting the corpus to ~688 M tokens (~55 h at the measured embedding
ceiling, longer with chunk overlap).

Embedding-service throughput sweep (`mlx-api-text` bge-m3, 354-token texts, held fixed):

| batch | concurrency | tokens/s |
|---:|---:|---:|
| 1 | 1 | 3,045 |
| 4 | 1 | 3,291 |
| 8 | 1 | 3,373 |
| 32 | 1 | 3,453 |
| 64 | 1 | 3,466 |
| 1 | 4 | 3,422 |
| 1 | 8 | 3,408 |
| 32 | 2 | 3,481 |
| 32 | 4 | 3,489 |

Throughput saturates at ~3.45 k tokens/s regardless of batch size (1–64) and concurrency (1–8):
the ceiling is the embedding service, not the request shape or client. At that ceiling the
~688 M tokens need **~55 h raw / ~63 h with chunk overlap** — a multi-day ingest that is still
the blocker for a full-corpus ERB run, and is outside this repository.

App-side ingest profile (tiny ~70-token documents, so embedding does not dominate): 1 leaf
p50 215 ms; 50 leaves 229 ms; 200 leaves 190 ms; concurrency 8: 1 leaf 11.6 docs/s, 20 leaves
19.7 docs/s. A 200-leaf router adds no measurable scan penalty; the leaf row lock is the only
serialization (removed by multi-leaf sharding). Real per-document ingest of the 722 gold documents took 559.1 s (1.29 docs/s): 2,361 doc-tokens/s,
68 % of the 3,450-token/s ceiling (the 2026-12-14 run at 525.1 s gives 2,515 doc-tokens/s, 73 %;
chunk overlap adds ~10–15 % more embed tokens). Cross-document batching/rollup changes (U1/U2)
could therefore cut ingest wall time by up to ~30 % (e.g. ~75 h → ~55 h), but cannot move the
service ceiling that dominates; they were not landed because the embedding service remains the
blocker.

ERB retrieval-only doc-recall sweep on the 60 weak-category questions (gold store, single-pass
`/api/query`, no generation; concurrency 2, retries on transient rerank 503):

| top_k | max_chunks_per_document | completeness recall (full) | project_related recall (full) | all-60 mean |
|---:|---:|---:|---:|---:|
| 10 (baseline) | 3 (default) | 0.621 (4/20) | 0.859 (24/40) | 0.780 |
| 10 | 1 | 0.645 (4/20) | 0.934 (28/40) | 0.838 |
| 10 | 2 | 0.630 (4/20) | 0.896 (27/40) | 0.807 |
| 20 | 1 | **0.686** (4/20) | **1.000** (40/40) | **0.895** |
| 20 | 2 | 0.666 (4/20) | 0.956 (33/40) | 0.859 |

Distinct documents (not more chunks) raise gold-document recall; the generation step does not
convert that into correctness when the context grows (see the `#102` arm), so the knob sweep is
recorded and not adopted as a default.

Multi-leaf tree sharding for the full corpus landed in `#101` (`--tree`: root router →
source-type routers → char-budgeted leaves, title-based descriptions, leaf-aware resume,
root-routed asks, recursive cleanup). A full-corpus ingest was not started because the measured
embedding wall (~63 h) exceeds any session window; the harness is ready to run it where the
embedding capacity exists.

---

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
uv run python judge_shim.py --port 18096 --upstream-url https://<internal-router-host>/api/chat/completions \
  --token-file ~/.config/strata-rag/licenses.env --token-key IR_LICENSE_TOKEN &
LLM_PROVIDER=anthropic LLM_API_KEY=shim LLM_MODEL_NAME=local-llm CHEAP_LLM_MODEL_NAME=local-llm \
ANTHROPIC_BASE_URL=http://127.0.0.1:18096 uv run python score.py \
  --erb-repo ~/src/EnterpriseRAG-Bench --answers runs/full-gold/answers.jsonl \
  --out runs/full-gold/score.json --parallelism 8
```
