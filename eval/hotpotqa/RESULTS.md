# HotpotQA local distractor validation — 2026-12-19 v2 (image `sha-8cd7c39`, n=150 and n=50, 0 errors)

Merged main `8cd7c39` (image `ghcr.io/nonagenticai/strata-rag:sha-8cd7c39`,
`sha256:5ace661620003cf67e76f856162fc7c0267d8d6a7e3eeca390641d425215e49b`). Ephemeral bench stack in namespace `strata-rag`; tenants `…c1` (n150, store
`01a28a56-f7fa-7198-ae75-73c3e651015b`) / `…d1` (n50, store `01a287b0-4c9e-70f2-8b2a-41642b278e2c`); **local distractor validation** (10 paragraphs per question, not fullwiki);
hybrid leaf scope, top_k 10, max_tokens 1024, strategy `multi_hop`, answer_mode `span`, rerank_candidates 100, expand off, concurrency 4 (n150) / 3 (n50). Judge: offline `rejudge.py`
with `STRATA_BENCH_JUDGE_PROTOCOL=vllm`, `STRATA_BENCH_JUDGE_URL=http://127.0.0.1:18015` -> master chat 18013/v1, model `local-llm`, concurrency 2; self-graded. After the 18:29–18:40 UTC
datacenter outage and master k3s upgrade/restart, bench tunnels and pgx embed/rerank vLLM were recreated; rerank ran with `--max-model-len 8192` (the 1024 context had returned HTTP 400 on
1025-token passages). Both runs finished with 0 errors.

| cell | n | err | recall@5 | recall@10 | cover_em | judge | EM | F1 |
|---|---|---|---|---|---|---|---|---|
| n=150 decision set (`8cd7c39`) | 150 | 0 | **0.9733** | **0.9867** | 0.8000 | 0.9306 (134/144 scored; 1 abstention, 5 partial context) | **0.6467** | **0.8013** |
| n=50 KAG set (`8cd7c39`) | 50 | 0 | **0.9900** | **0.9900** | 0.7800 | 0.9400 (47/50) | **0.6800** | **0.7884** |

- Paired n=150 vs committed `296bd62` baseline: EM **11 W / 13 L / 126 T** (0.6600 → 0.6467, −1.33 pt); F1 14 W / 18 L (0.8187 → 0.8013, −1.74 pt);
  recall@5 0.9700 → 0.9733; cover_em 0.8533 → 0.8000; judge 0.9400 (141/150) → 0.9306 (134/144 scored). Per type (n150): bridge n=127 EM 0.6378 / F1 0.7931 /
  recall@5 0.9685 / cover_em 0.8504; comparison n=23 EM 0.6957 / F1 0.8466 / recall@5 1.0000 / cover_em 0.5217.
- Paired n=50 vs `296bd62`: EM **2 W / 1 L / 47 T** (0.6600 → 0.6800, +2.00 pt); F1 2 W / 4 L (0.7756 → 0.7884, +1.28 pt); judge 0.9000 (45/50) → 0.9400 (47/50).
  An intermediate n50 run on image `sha-f8c0fc4` (before the #156 span proper-name qualifier rule) scored EM 0.7200 / F1 0.8329; the final merged image scored 0.6800 / 0.7884.
- **Leaderboard gap:** local distractor top Beam Retrieval is EM 72.69 / F1 85.04; n150 is below by 8.02 EM / 4.91 F1 (and slightly below our `296bd62` baseline), judge target 0.95
  missed by 0.0194 (134/144), recall@5 target ≥0.97 met (0.9733). No fullwiki run was made, so the fullwiki leaderboard numbers (AISO 67.46 / 80.52) are **not** claimed or compared as a like-for-like result.
  The span-extraction changes helped n50 but did not hold on n150; true span-surface misses remain.

Raw text-free rows, meta and provenance: `results/2026-12-18-v2/{n150,n50}/`.

---

# Merged main `296bd62` — 2026-12-18 final (image `sha-296bd62`, n=150 decision set and n=50 KAG set)

Merged main `296bd62` (PR #148 LLM-selector fast path, #149 corpus-vocabulary research queries,
#150 multi-hop step-score promotion + full-phrase span prompt restored, #151 screening
concurrency/token tuning, #152 selector title cap), image
`ghcr.io/nonagenticai/strata-rag:sha-296bd62`. Ephemeral bench stack in namespace `strata-rag`;
tenants `…c1` (n150) / `…d1` (n50), reused stores, concurrency 4, top_k 10, hybrid leaf scope,
max_tokens 1024, strategy `multi_hop`, rerank_candidates 100, short_answer_extract on, doc_rerank
off, bench DB `ivfflat.probes=32`, judge `local-llm` via vllm protocol on the local port-forward
(offline `rejudge.py`, 0 failures, 0 token-metric drift; self-graded). The run's answer pass used
`--no-judge` because run.py's judge preflight prompt ("You are a grading API…") returns `!` from the
local model while the actual qa.py rubric prompts grade normally; `rejudge.py` re-scored every row
from the same answers. Raw text-free rows and provenance: `results/2026-12-18-final/{n150,n50}/`.

| cell | n | err | recall@5 | recall@10 | cover_em | judge_correct | EM | F1 |
|---|---|---|---|---|---|---|---|---|
| n=150 decision set (`296bd62`) | 150 | 0 | **0.9700** | **0.9867** | 0.8533 | **0.9400** (141/150) | **0.6600** | **0.8187** |
| n=50 KAG set (`296bd62`) | 50 | 0 | **0.9900** | **0.9900** | **0.8200** | **0.9000** (45/50) | **0.6600** | **0.7756** |

- Paired n=150 vs the clean `6c5540e` record: EM 9 W / 11 L / 130 T (exact sign p 0.824), F1
  16 W / 13 L (p 0.711), **recall@5 11 W / 0 L (p 0.001)**, **recall@10 10 W / 0 L (p 0.002)**,
  cover_em 4 W / 7 L, judge 4 W / 4 L. Per type (n150): bridge n=127 EM 0.646 / F1 0.817 /
  recall@5 0.965 / judge 0.937; comparison n=23 EM 0.739 / F1 0.826 / recall@5 1.000 / judge 0.957.
- Leaderboard reference (official HotpotQA top Answer): EM 67.46 / F1 80.52. This run reaches
  **F1 81.87** (above, +1.35) and **recall@5 0.97** (target ≥0.97 met), but **EM 66.00** is 1.46
  pt below 67.46 (2.2 questions) and **judge 0.9400** is 1 point / 0.01 below the 0.95 target.
  The span prompt revert restored the clean full-phrase contract (EM stayed within noise of
  67.33), while step-score promotion fixed second-hop evidence: recall@5 rose 0.930 -> 0.970.
- KAG head-to-head (n=50, same questions; KAG promoted baseline `kag_n50_20260902` full):
  judge 0.900 vs 0.840, recall@5 0.990 vs 0.930, cover_em 0.820 vs 0.780, EM 0.660 vs 0.000, F1
  0.7756 vs 0.100 — above KAG on every listed cell. Paired n=50 vs clean `6c5540e`: EM 2 W / 2 L,
  F1 2 W / 3 L, recall@5 3 W / 0 L, judge 0 W / 1 L.

---

# Merged main `6c5540e` — 2026-12-18 (image `sha-6c5540e`, n=150 decision set and n=50 KAG set, clean rerun after prompt-leak removal)

Merged main `6c5540e` (PR #138 removes benchmark gold answers that had been embedded as prompt
examples; PR #140 rank-ordered evidence expansion + batched multi-hop merge rerank; PR #137
rejudge `--data` + short_answer basis), image `ghcr.io/nonagenticai/strata-rag:sha-6c5540e`.
Ephemeral bench stack in namespace `strata-rag`; tenant `…c1` (n150) / `…d1` (n50), reused stores,
concurrency 4, top_k 10, hybrid leaf scope, max_tokens 1024, strategy `multi_hop`,
rerank_candidates 100, short_answer_extract on, doc_rerank off, judge `local-llm` via vllm protocol
on the local port-forward (offline rejudge, 0 failures, 0 token-metric drift; self-graded).
Raw text-free rows and provenance: `results/2026-12-18-phase3/{n150,n50}/`.

| cell | n | err | recall@5 | recall@10 | cover_em | judge_correct | EM | F1 | p50 e2e |
|---|---|---|---|---|---|---|---|---|---|
| n=150 decision set (`6c5540e`) | 150 | 0 | 0.9300 | 0.9533 | 0.8733 | **0.9400** (141/150) | **0.6733** | **0.8099** | 16,090 ms |
| n=50 KAG set (`6c5540e`) | 50 | 0 | 0.9600 | 0.9800 | 0.7600 | **0.9200** (46/50) | **0.6600** | **0.8175** | 16,549 ms |

- **Leakage withdrawal**: the 2026-12-18 pre-fix run (n150 EM 0.7400 / F1 0.8539; n50 0.6200 /
  0.7660) used `SYSTEM_PROMPT` and `SHORT_ANSWER_EXTRACT_PROMPT` containing 20 fixture gold
  answers as examples (audit finding). PR #138 replaced them with synthetic examples and added
  `tests/test_prompt_leak.py`; the numbers above are the clean rerun. EM/F1 are scored on the
  server `short_answer` span (150/150 and 50/50 rows; `scored_on=short_answer`), 0 errors.
- Paired n=150 vs phase-2 `c5d96ab`: EM 15 W / 8 L / 127 T (sign p 0.21), F1 21 W / 13 L / 116 T
  (p 0.23), recall@5 2 W / 2 L, recall@10 2 W / 11 L. Against the 2026-12-17 `6891330` record:
  EM 0.5800 → 0.6733, F1 0.7538 → 0.8099.
- Leaderboard reference (official HotpotQA top Answer): EM 67.46 / F1 80.52. Clean n=150 reaches
  F1 80.99 (above) and EM 67.33 (0.13 pt below = 0.2 question); recall@5 0.930 is below the 0.97
  target and judge 0.94 is below the 0.95 target.
- KAG head-to-head (n=50, same questions; KAG promoted baseline `kag_n50_20260902` full):
  judge 0.920 vs 0.840, recall@5 0.960 vs 0.930, cover_em 0.760 vs 0.780, EM 0.660 vs 0.000 and
  F1 0.8175 vs 0.100 (KAG's baseline predates its short-answer scoring after its baseline row; it
  is above strata here only on cover_em by 0.02). Against phase-2 n=50: EM 3 W / 2 L, F1 5 W / 5 L.

---

# Merged main `6891330` — 2026-12-17 (image `sha-6891330`, n=150 decision set and n=50 KAG set, official short-answer EM/F1)

Merged main `6891330` (`#124` title-embedding retrieval leg, candidate pool ceiling 4000,
`strata backfill-titles`; on top of `#123` flat route, short answers, Rust/Postgres entity graph
with typed relations), image `ghcr.io/nonagenticai/strata-rag:sha-6891330`
(`sha256:4c780e0f330a7b6f4dfeb42740d4e74a6f30b8b3e0496b503405fbb4bac7aea5`). Ephemeral bench
stack in namespace `strata-rag` (ephemeral benchmark stack) (`pg-bench` restored full ERB corpus with
`documents.title_embedding` backfilled for 513,565 documents via binary COPY of the title
vectors, `strata-bench`, `ir-proxy`); tenant `00000000-0000-7000-8000-0000000000d1`, fresh stores,
auth off, concurrency 4, top_k 10, hybrid leaf scope, max_tokens 800, strategy `multi_hop`,
doc-context expansion on (default), judge `local-llm` via router/rubric v2 (0 judge failures).
Raw text-free rows and provenance: `results/2026-12-17/n150/` and `results/2026-12-17/n50/`.

| cell | n | err | recall@5 | recall@10 | nDCG@10 | MRR | judge_correct | cover_em | EM | F1 | p50 e2e | p95 e2e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n=150 decision set (`6891330`) | 150 | 0 | 0.9267 | 0.9700 | 0.9230 | 0.9632 | **0.9067** (136/150) | 0.82 | **0.5800** | **0.7538** | 26,200 ms | 40,700 ms |
| n=50 KAG set (`6891330`) | 50 | 0 | 0.9700 | 1.0000 | 0.9628 | 0.9800 | **0.9000** (45/50) | 0.88 | **0.5800** | **0.7615** | 25,200 ms | 41,300 ms |

- Official HotpotQA EM/F1 is scored on the parsed `Short answer:` span: 146/150 and 50/50 rows
  (`scored_on=short_answer`), with answer-line/full-answer fallback recorded per row. On the
  2026-12-15 record (same 150 questions) F1 was 0.119 and EM 0.000 because no short span was
  emitted; paired EM 87 W / 0 L / 63 T and F1 129 W / 16 L / 5 T.
- n=150 paired against the prior `sha-3bbb95c` record on the same questions/judge: judge 4 W /
  8 L / 138 T (exact sign test p = 0.388), recall@5 2 W / 8 L / 140 T (p = 0.109), recall@10
  1 W / 6 L / 143 T (p = 0.125) — small downward drift within run-to-run noise; 0 errors.
- **KAG head-to-head (n=50, same questions and judge rubric, KAG promoted baseline
  `kag_n50_20260902`)**: against KAG full — judge 0.900 vs 0.800 (6 W / 1 L / 43 T, p = 0.125),
  recall@5 0.970 vs 0.940 (3 W / 0 L, p = 0.25), cover_em 0.880 vs 0.780 (5 W / 0 L, p = 0.0625),
  official EM 0.580 vs 0.000 and F1 0.761 vs 0.100 (KAG's promoted baseline predates its
  short-answer scoring; quality rests on judge/recall/cover_em). Against KAG `full_nobridge`:
  recall@5 0.970 vs 0.960, judge 0.900 vs 0.840, cover_em 0.880 vs 0.780. Against KAG
  `hybrid_rerank` (shipped default): judge 0.900 vs 0.840, recall@5 0.970 vs 0.930, cover_em
  0.880 vs 0.760 (p = 0.031). Strata needs no Neo4j or multi-agent KARMA/HiRAG pipeline.
- Judge controls: prior v2 controls on the same judge instrument and rubric passed (positive
  50/50, negative 0/50, citation-only 0/50); not re-run this session. `local-llm` is also the
  answer model, so judge scores are self-graded and are not an external-leaderboard measurement.

---

# Merged main `3bbb95c` rerun — 2026-12-15/16 (image `sha-3bbb95c`, n=150 decision set, leaf/hybrid, document-context expansion default)

Merged main `3bbb95c` (`#119` answer prompts, `#120` hierarchical rerank widening, `#121` A2
hierarchy builder), image `ghcr.io/nonagenticai/strata-rag:sha-3bbb95c`
(`sha256:58da82e94901436236bcafac01ea45a09ee1d4e54061626db88aea417f737d74`). Fresh tenant
`00000000-0000-7000-8000-0000000000d1` (empty), fresh store `01a27ccd-57ed-762b-ad4c-fed98d31dcd3`
(`hotpotqa-n150`), 1,487 passages ingested in 162.5 s, 0 collisions. Concurrency 4, top_k 10,
hybrid leaf scope, max_tokens 800, strategy `multi_hop`, doc-context expansion on (default
`STRATA_ASK_EXPAND_DOCUMENTS=true`; harness query-expansion flag not requested, as in the prior
record), rerank_candidates 20, judge via router (`local-llm`, rubric v2; 0 judge
failures). Run 03:02:40–03:21:58 UTC. Raw rows/meta/provenance:
`results/2026-12-15-rerun/` (`results.jsonl`, `meta.json`, `provenance.json`).

| cell | n | err | recall@5 | recall@10 | nDCG@10 | MRR | F1 | cover_em | judge_correct | abstain | p50 e2e | p95 e2e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| merged main (`sha-3bbb95c`, `multi_hop`) | 150 | 0 | 0.9467 | 0.9867 | 0.9355 | 0.9671 | 0.1188 | 0.8667 | **0.9333** (140/150) | 0.000 | 23,602 ms | 32,635 ms |

Paired against the prior 2026-12-15-final record (`sha-5fe43e2`, same questions/judge): judge
4 W / 4 L / 142 T, exact sign test p = 1.0; recall@5 1 W / 0 L / 149 T (0.9433 → 0.9467, +1
question); recall@10 1 W / 2 L / 147 T (0.9900 → 0.9867, net −1). Non-regression confirmed; 0
errors, 0 expansion fallbacks, every row reports `multi_hop`. Judge controls: prior v2 controls
(positive 50/50, negative 0/50, citation-only 0/50) plus fresh ERB judge-shim controls this
session (positive 4/4, negative 0/4, citation-only 0/4) passed. The inference-router tenant was
topped up with a 1,000,000,000-token manual monthly stacking budget after the original 50M cap.

---

# Final expansion default — 2026-12-15 (image `sha-5fe43e2`, n=150 decision set, leaf/hybrid, expansion on)

Final image `ghcr.io/nonagenticai/strata-rag:sha-5fe43e2` (`#117` merged during the run flips
`STRATA_ASK_EXPAND_DOCUMENTS` default to true; run used the env override on the same binary),
fresh tenant, concurrency 4, chat `multi_hop` (`local-llm`), document-context expansion on,
judge via router (`local-llm`/`pgx-local`, rubric v2). Raw rows/meta/provenance:
`results/2026-12-15-final/`.

| cell | n | err | recall@5 | recall@10 | judge_correct | p50 e2e |
|---|---|---|---|---|---|---|
| expansion on (`sha-5fe43e2`, `multi_hop`) | 150 | 0 | 0.9433 | 0.9900 | **0.9333** (140/150) | 24,007 ms |

Paired against the pre-#117 2026-12-15 record (`results/2026-12-15`, image `ad95c8e`, same
questions/judge): judge 2 W / 3 L / 145 T, exact sign test p = 1.0; recall@5 0.9433 -> 0.9433,
recall@10 0.9833 -> 0.9900 (+1 question). Non-regression confirmed (delta -0.0067 judge, within
noise); 0 error rows.

---

# Final main `ad95c8e` — 2026-12-15 (n=150 decision set, leaf/hybrid, judge rubric v2)

Final main is `ad95c8e`: it carries `#99` (coverage prompt + missing-information plan steps) and
reverts `#102` (`#104`; net-negative on the ERB subset). Its server binary is identical to
`sha-0211bd9`; image measured: `ghcr.io/nonagenticai/strata-rag:sha-ad95c8e`. Ephemeral bench on
mf1, concurrency 2, chat pinned `local-llm`; judge rubric v2 via a loopback forwarder pod to
inference-router (`local-llm` / `pgx-local`). Raw rows/meta/provenance:
`results/2026-12-15/`.

| cell | n | err | recall@5 | recall@10 | nDCG@10 | judge_correct | p50 |
|---|---|---|---|---|---|---|---|
| final main (`ad95c8e`, `multi_hop`) | 150 | 0 | 0.9433 | 0.9833 | 0.9338 | **0.940** (141/150) | 18,112 ms |

Paired against the 2026-12-14 record (`results/2026-12-14-u3/n150-multihop`, image `d001ce2`,
same questions and judge model/rubric): recall@5 0.9433 → 0.9433 (1 up / 1 down), recall@10
0.9867 → 0.9833 (0 up / 1 down), judge 3W/2L/145T, exact sign test p = 1.0 — no material change
on HotpotQA. Judge controls are the 2026-12-14 v2 controls (same judge model and rubric:
positive 50/50, negative 0/50, citation-only 0/50); the 2026-12-15 ERB controls run on the same
judge instrument also pass (4/4, 0/4, 0/4).

Two transient 503 `generation_unavailable` rows in the main pass were re-run alone in a fresh
store with the same configuration and spliced (both judge 1.0); final rows 150, 0 errors, and
`meta.json` keeps the main pass `n_errors: 2`.

---

# multi_hop re-routing and merged rerank — 2026-12-14 (image `d001ce2`, n=150)

`#97` makes every multi_hop plan step keep the request's targeting (a tree-scope step routes
again and can reach a leaf the first route missed) and reranks the merged evidence against the
original question so step-found documents compete for the returned ranking. Image
`ghcr.io/nonagenticai/strata-rag:sha-d001ce2` (`sha256:e5cdec76…`, the production pod digest);
ephemeral bench on mf1, concurrency 2, providers pinned chat to `local-llm`, judge rubric v2.
Raw rows/meta/provenance: `results/2026-12-14-u3/`.

Judge controls (v2, `judge-controls.json`): positive 50/50 (bound ≥48), negative 0/50 (bound ≤2), citation-only 0/50 (bound ≤0) — all pass.

| cell | n | err | recall@5 | recall@10 | nDCG@10 | MRR | F1 | cover_em | judge_correct | abstain | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| live default (`multi_hop`) | 150 | 0 | 0.9433 | 0.9867 | 0.936 | 0.967 | 0.120 | 0.867 | **0.9333** (140/150) | 0.000 | 17,375 ms | 23,846 ms |
| `--strategy single` control | 150 | 0 | 0.9233 | 0.9467 | 0.915 | 0.967 | 0.110 | 0.780 | 0.8733 (131/150) | 0.007 | 5,805 ms | 16,589 ms |

Paired:
- against the 2026-12-14-live `multi_hop` record (same questions and judge): recall@5 +0.020
  (7 questions up, 1 down), recall@10 +0.040 (12 up, 0 down); judge 4W/3L/143T, p = 1.0 (no
  judge verdict change beyond noise);
- live default vs same-image single control: 12W/3L/135T, exact sign test p = 0.035.

One transient 503 row in the main pass was re-run alone in a fresh store with the same
configuration and spliced (final rows 150, 0 errors; `meta.json` keeps the main pass
`n_errors: 1`). Latency p50/p95 are at concurrency 2, not comparable to the concurrency-1
record.

# Live-default record — 2026-12-14 (merged image, `multi_hop` default, judge v2)

This is the post-merge record: `STRATA_ASK_STRATEGY=multi_hop` is the live default, both eval
harnesses read the effective strategy from `AskResponse.strategy` (#94), and the judge is rubric
v2 (#86). Image `ghcr.io/nonagenticai/strata-rag:sha-f2bc6a3` (`sha256:0d3f5326…` — the digest
serving the production pod), ephemeral production-limit bench on mf1, concurrency 1, providers
pinned chat to `local-llm`. Raw rows, meta and provenance: `results/2026-12-14-live/`.

## Judge controls (v2)

`judge-controls.json`: positive 50/50 (bound ≥48), negative 0/50 (bound ≤2), citation-only 0/50
(bound ≤0) — all pass. Every cell served `local-llm` / `pgx-local`, 0 judge failures, 0 error
rows.

## n=50 matrix — live default (`multi_hop`)

| cell | n | err | recall@5 | recall@10 | nDCG@10 | MRR | F1 | cover_em | judge_correct | abstain | leaves | laya | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| leaf/hybrid | 50 | 0 | 0.980 | 0.990 | 0.953 | 0.980 | 0.120 | 0.840 | 0.880 | 0.000 | 1.00 | 0 | 12,899 ms | 19,209 ms |
| tree/embed | 50 | 0 | 0.940 | 0.960 | 0.924 | 0.950 | 0.117 | 0.820 | 0.840 | 0.020 | 3.08 | 0 | 13,768 ms | 20,624 ms |
| tree/laya | 50 | 0 | 0.930 | 0.960 | 0.923 | 0.950 | 0.119 | 0.800 | 0.840 | 0.040 | 4.14 | 50 | 13,818 ms | 18,901 ms |
| tree/hybrid | 50 | 0 | 0.930 | 0.960 | 0.923 | 0.950 | 0.117 | 0.840 | 0.880 | 0.040 | 3.66 | 26 | 14,184 ms | 20,656 ms |
| tree/hybrid+expand | 50 | 0 | 0.940 | 0.960 | 0.924 | 0.950 | 0.117 | 0.820 | 0.880 | 0.020 | 3.62 | 26 | 30,980 ms | 194,190 ms |

- **Retrieval is unchanged from the 2026-12-13 matrix** (same leaf scores, same tree scores, same
  leaf counts): multi_hop adds step-retrieved evidence to the answer prompt, not to the ranking.
- **Judge correctness moved within run noise**: leaf 0.880 vs 0.920, embed 0.840 vs 0.880, laya
  0.840 vs 0.900, hybrid 0.880 vs 0.900, expand 0.880 vs 0.880 — differences of 0–3 questions per
  50, and the judge rubric changed (v1 leniency is gone). The n=150 pair below is the
  statistically powered comparison.
- **Latency**: p50 ~13–14 s per question (multi_hop plan + answer) vs 4.6–5.0 s single in the
  2026-12-13 record. `tree/hybrid+expand`'s p95 194 s is inflated by a shared embedding-service
  outage during that cell (embed p50 20,276 ms / p95 153,162 ms vs 0–214 ms in every other
  cell); its correctness/recall are unaffected.
- `tree/laya` consults Laya on all 50 questions and routes 4.14 leaves mean; the hybrid cells
  consult it on 26/50 and land at 3.62–3.66 leaves.

## n=150 decision set — live default vs single control (paired)

| cell | n | err | recall@5 | recall@10 | nDCG@10 | MRR | F1 | cover_em | judge_correct | abstain | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| live default (`multi_hop`, no `--strategy`) | 150 | 0 | 0.9233 | 0.9467 | 0.915 | 0.971 | 0.119 | 0.880 | **0.9267** (139/150) | 0.000 | 20,179 ms | 32,068 ms |
| control (`--strategy single`) | 150 | 0 | 0.9200 | 0.9433 | 0.914 | 0.971 | 0.111 | 0.800 | **0.8467** (127/150) | 0.007 | 5,845 ms | 8,978 ms |

Paired by question id: **17 wins / 5 losses / 128 ties, exact two-sided sign test p = 0.0169**
(net +12). Recall is unchanged (the step sources are appended for the answer prompt), and both
cells are 0-error with every row reporting the strategy actually run (`multi_hop` / `single`).
This is the first measurement where `meta.strategy` is read from the service rather than assumed.

## Provenance and method

| fact | value |
|---|---|
| repository / image | `nonagenticai/strata_rag` main `f2bc6a3` (eval-only on `6087e3f`); image `sha-f2bc6a3`, digest `sha256:0d3f5326…` — the live production pod digest |
| instance | ephemeral `pg-bench` + `strata-bench`, namespace `strata-rag`, node `mf1`, limits 1 CPU / 1 GiB (production limits), reached by port-forward, auth off, tenant `…00b1` |
| env | `STRATA_ASK_STRATEGY=multi_hop`; providers.toml pinned chat `local-llm` via inference-router, thinking off; embed/rerank `mlx-api-text:9131` |
| corpus | n=50: 492 passages → 491 documents (one content-dedup collision); n=150: 1,487 passages decided; seeded tree 17 leaves (16 Gutenberg books + benchmark leaf), 192 seed docs |
| judge | router protocol, `local-llm` (served `pgx-local`), temperature 0, max_tokens 900, 2 retries, rubric v2; controls passed |
| timing | n=150 pair 15:55–17:25 UTC; n=50 matrix 17:26–19:16 UTC (two cells' ingestion each ~74 s) |
| cleanup | ephemeral stack deleted and namespace verified clean (only `strata-rag` remains); temporary licence file deleted; production pod untouched (1/1, 0 restarts) |

Caveats: self-grading judge; synthetic 17-leaf Gutenberg tree for the routing cells; latency is
wall clock at concurrency 1 and includes generation; `answers.jsonl` is not committed; the
expand cell's latency was hit by an external embedding-service slowdown.

---

# The second-hop arm and the reasoning switch — 2026-12-14 (n=150)

Two things happened on this date: the merged `multi_hop` arm (#84) was measured on the 150-row
decision set, and the reasoning switch that had blocked the generation arms since 12-14 was
diagnosed and fixed. Raw text-free rows, the paired report and the provenance:
`results/2026-12-14-second-hop/`.

## The reasoning switch was not the model — it was the client's spelling

With `thinking = true`, every `/api/ask` failed as `503 generation_unavailable` from a router 400
in about 1 s, and the identical body posted by hand returned 200. The measured cause, reproduced
from a pod in `strata-rag`:

1. strata chose the thinking *spelling* from whether the call carried a `RouterIdentity`
   (`src/clients/chat.rs`), and that identity is absent whenever metering is off. A router lane
   with metering off therefore sent vLLM's `chat_template_kwargs.enable_thinking`;
2. the router's `pgx-local` forces its own dialect and inserted `chat_template_kwargs
   .reasoning_effort = "none"` **without removing the caller's key**;
3. vLLM rejected the pair with `400 {"error":{"message":"conflict thinking settings:
   enable_thinking=True reasoning_effort='off'"}}`.

Fix, merged as #85: the spelling is a property of the lane's `[default.chat] routed` config, and
the per-call identity only decides whether the billing headers are attached. Verified on the fixed
image `sha-9be624d` with `thinking = true`: a real ask returns 200 with a non-empty answer. The
router-side hardening (drop the redundant spelling when a dialect is forced, and log every refusal
with its reason) is queued as conveyor#2550 — the router logs no refusal at all today.

## The second-hop arm (`multi_hop`, #84)

| cell | n | n_scored | n_errors | recall@5 | recall@10 | judge_correct | abstain | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|
| control `single` | 150 | 149 | 1 | 0.919 | 0.943 | 0.866 (129/149) | 1 | 5,832 ms | 10,828 ms |
| `multi_hop` (as run) | 150 | 147 | 3 | 0.918 | 0.942 | 0.918 (135/147) | 0 | 17,984 ms | 31,598 ms |
| `multi_hop` (the 3 errors re-run) | 150 | 150 | 0 | 0.920 | 0.943 | 0.920 (138/150) | 0 | — | — |

Paired by question: 13W/5L/128T as run (p=0.096); **16W/5L/128T with the three transient router
502 rows re-run in place** (each was a control win; all three came back correct) — net +11, exact
sign-test **p=0.027**, which clears the pre-registered bar. Recall is unchanged by construction:
the step-retrieved documents are appended after the first ranking, so the gain is evidence in the
answer prompt, not in the top-5 recall metric. 0 plan fallbacks; latency is 3× the single pass.

## The reasoning arm (`thinking = true`)

Now that #85 makes the switch reach the router, the arm the earlier records could not run was
measured on the fixed image (`sha-9be624d`), single strategy, n=150:

| cell | n | err | recall@5 | recall@10 | judge_correct | abstain | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| control (thinking off, `sha-349c946`) | 149 | 1 | 0.919 | 0.943 | 0.866 (129/149) | 1 | 5,832 ms | 10,828 ms |
| `thinking = true` (`sha-9be624d`) | 150 | 0 | 0.920 | 0.943 | 0.887 (133/150) | 0 | 13,904 ms | 30,931 ms |

Paired by question: 4W / 1L / 144T (net +3), exact sign-test p=0.375 — **below the pre-registered
bar; not landed**. The reasoning mode adds ~8 s per answer and moves the judge 2.1 points, but at
this sample the effect is not distinguishable from noise. It stays opt-in (`[default.chat]
thinking = false`), recorded as a near-miss; a `multi_hop + thinking` arm is the untried
combination.

Comparability: the two cells ran on different images (349c946 vs 9be624d). The only behavioural
difference is the thinking spelling, which is inert when `thinking = false`, so the control stands;
raw rows: `results/2026-12-14-thinking/`.

## Judge v2

The cells above were judged with the v1 rubric (citation-only 9/50, as in every record). The v2
rubric (an answer that states no fact of its own is incorrect) zeroes the citation-only control
(0/50, positive 50/50, negative 0/50) and leaves the saved control answers' judge_correct
unchanged at 0.866 — so both the v1 columns and every earlier record stay comparable (PR #86).

## Landing

`STRATA_ASK_STRATEGY=multi_hop` in gitops PR #5682, on the measured win above; rollback is the one
line.

# The scaffold strategy — 2026-12-13 (n=50 and n=150)

The first measurement of `strategy: "scaffold"` (#82, image `sha-d11fead`): one planning completion
breaks the question into grounded steps, then the answer completion receives them as non-citable
notes. Same questions, scorers and judge as the other records; the judge controls ran first.

## Instrument identity (n=50 leaf/hybrid, no strategy)

| cell | n | err | recall@5 | recall@10 | judge_correct | cover_em | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| leaf/hybrid, identity | 50 | 0 | 0.980 | 1.000 | 0.900 | 0.820 | 4,648 ms | 6,818 ms |

The 2026-12-13 baseline is 0.980 / 1.000 / 0.920; 0.900 is within the instrument's one-question
noise, so the cell is comparable. (This identity row ran with the pre-#82 harness, which sends no
`strategy`; the service then has no strategy field in its meta. The served path is the single pass.)

## The arm

| cell | n | err | recall@5 | recall@10 | judge_correct | cover_em | fallbacks | steps | plan p50 | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n=50 leaf/hybrid, scaffold | 50 | 0 | 0.980 | 1.000 | 0.920 | 0.840 | 0 | 2.44 | 3.9 s | 8,203 ms | 12,628 ms |
| n=150 leaf/hybrid, control | 150 | 0 | 0.920 | 0.943 | 0.867 | 0.800 | — | — | — | 4,194 ms | 5,835 ms |
| n=150 leaf/hybrid, scaffold | 150 | 1 | 0.919 | 0.943 | 0.859 | 0.799 | 1 | 2.53 | 3.9 s | 8,530 ms | 14,407 ms |

Paired by question id:

- n=50: **2 W / 1 L / 47 T, p = 1.0**; recall identical; p50 4.65 → 8.20 s (1.76×).
- n=150: **2 W / 3 L / 145 T, p = 1.0**; recall 1 loss (the one error row); p50 4.19 → 8.53 s (2.03×).

**Verdict: the scaffold does not clear the pre-registered bar (net ≥ 6, p ≤ 0.05).** It is not made
the deployment default; the capability stays opt-in and the live Deployment is unchanged. The one
error row is the fail-open path working: the plan emitted `question: null`, the parser refused it,
and the ask answered from the byte-identical single-pass prompt (`scaffold.fallback` set).

## Why: at n=150 the residue is retrieval, not generation

Of the control's 20 judge failures (19 bridge, 1 comparison), **13 miss one of the two gold
documents from the returned context entirely** (recall@5 = 0.5; the prompt carries top-10), and only
7 have both gold documents in it. The scaffold can reach only those 7: it fixed 2 and lost 3
elsewhere. At n=50 the opposite held — every failure had full evidence — which is why the same arm
reads neutral there and why the earlier generation-only diagnosis did not transfer to the larger
decision set.

The next arm is therefore **per-step focused retrieval**: the plan's sub-questions become a second
query, so the missing bridge document is fetched before the answer pass.

## Judge controls

Positive 50/50 (bound ≥ 48) **pass**; negative 0/50 with 1 unscored (bound ≤ 2) **pass**;
citation-only 8/50 (bound 0) **fails**, the same leniency as every prior record — the paired
comparisons hold against the earlier records.

Raw text-free rows: `results/2026-12-13-scaffold/`. `answers.jsonl` is not committed; the ephemeral
bench stack was deleted and verified gone.

---

# HotpotQA n=50 — 2026-12-14 (reasoning switch, chain-of-thought, beam cap)

The same 50 questions, scorers and judge as the 2026-12-11/12/13 records. This run exists to answer
one question: **is any remaining benchmark headroom reachable?** The 2026-12-13 decomposition said
the leaf/tree residue is answer generation — every judge failure with retrieval intact is a
bridge/comparison question whose answer text is wrong — so the arms here attack generation, and one
attacks the tree routing residue.

The one new thing in the service is `#79`: a routed chat call now sends the inference-router's
`enable_reasoning` instead of vLLM's `chat_template_kwargs.enable_thinking`, which the router's
request model silently dropped. That defect is real and fixed (the deployment's `thinking` knob had
never had any effect). **Enabling it does not work yet** — see the blocker below — so this record
measures the arms that are reachable today.

## Instrument identity

| cell | image | n | err | recall@5 | judge_correct |
|---|---|---|---|---|---|
| leaf/hybrid, thinking off | `sha-71dd567` (pre-#79) | 50 | 0 | 0.980 | 0.900 |
| leaf/hybrid, thinking off | `sha-845769b` (#79) | 50 | 0 | 0.980 | 0.880 |

Recall reproduces exactly; the judge differ by one question between two runs of the same config,
which is the instrument's measured noise (the 2026-12-13 record's B0 vs B0′ differed by one).
The 2026-12-13 baseline stands at 0.980 / 0.920.

## Arms — none landed

| arm | n | recall@5 | judge_correct | paired vs control |
|---|---|---|---|---|
| control: leaf/hybrid, thinking off | 50 | 0.980 | 0.880 | — |
| chain-of-thought instruction (`--instructions`) | 50 | 0.980 | 0.880 | 1 W / 1 L / 48 T, p = 1.0 |
| tree/embed, beam 3 (retrieval only) | 50 | 0.940 | — | leaves 3.08 |
| tree/embed, beam 4 (retrieval only) | 50 | 0.940 | — | 0 W / 0 L, leaves 4.06 |

The chain-of-thought arm was **genuinely applied**: median answer length 231 → 297 characters, so
the model changed what it wrote, and the judge did not move. Beam 4 admitted one more leaf per
query (3.08 → 4.06) and recovered nothing: both routing-miss gold leaves rank below the fourth
child. Pre-registered bounds (≥6 net wins, p ≤ 0.031; mean leaves ≤ 4.0) were not met, so nothing
was landed.

## Blocker: the router refuses the service's reasoning request

`#79` makes `[default.chat] thinking = true` reach the router. With it set, **every `/api/ask`
fails** — `503 generation_unavailable`, from a router `400` in ~0.5 s with
`served_provider=None` (no provider dialled) and no reason in the router's log. `thinking = false`
returns 200 on the same image, same prompt, same configuration.

What was ruled out, measured on this bench:

| attempt | result |
|---|---|
| the exact body strata sends (`system` + 9.7 kB `user` + `enable_reasoning: true`), posted to the same router from inside the bench pod | **200**, with a `reasoning_content` trace |
| the same, short prompt, from this workstation through the public edge | 200 |
| model alias `local-llm` vs `tier-medium` | both 400 |
| `max_tokens` 64 / 800 / 4096 | all 400 |
| in-cluster service vs public edge | both 400 |
| `routed = false` (so the vLLM spelling is sent instead) with `thinking = true` | 400 |
| identity-bearing hand-made call from the pod | refused earlier by the budget gate (429), so its project uuid is not the one strata derives |

A request body capture was not obtainable: `kubectl debug` is denied by PodSecurity, and a sidecar
listener was inconclusive. The next step belongs on the router side — log the request body or the
400 detail for `enable_reasoning` requests — not more guessing from strata.

## Judge controls

Identical to the 2026-12-13 instrument: positive 50/50 (bound ≥48) **pass**, negative 0/50
(bound ≤2) **pass**, citation-only 9/50 (bound 0) **fail** — the known leniency, unchanged, so the
paired comparisons above hold against the earlier records.

## Caveats

n=50; a self-grading judge; the cells are pinned to `local-llm` (the live `default` alias cell was
not re-run: #79 does not touch model selection); a synthetic 17-leaf book tree; `answers.jsonl` is
not committed. Raw text-free rows: `results/2026-12-14/`.

---

# HotpotQA n=50 — 2026-12-13 (deployment config, retrieval and answer sweeps)

The same 50 questions, scorers and judge as the 2026-12-11/12 records, run on the image built
from `b2ba710` (the same binary the live Deployment runs: `latest` and `sha-b2ba710` both resolve
to `sha256:cfb049f5…`). Nothing in the service's Rust code changed since 2026-12-12 — that record's
matrix is the baseline — but the **deployment config did**: `STRATA_LEXICAL_STEM` was removed
(gitops #5659), because two runs showed it costing ranking. This record measures the post-change
live config and the levers the 2026-12-12 report left open: the routing floor, rerank depth, and
four answer-generation arms.

## Provenance

| fact | value |
|---|---|
| repository | `nonagenticai/strata_rag` at `b2ba710` (eval-only change on top of `56ce659`) |
| service image | `ghcr.io/nonagenticai/strata-rag:sha-b2ba710` = `latest` = `sha256:cfb049f5…`; the live Deployment runs the same digest |
| instance | ephemeral `strata-bench` Deployment, ns `strata-rag`, node `mf1`, limits 1 CPU / 1 GiB (the production limits), reached through a `kubectl port-forward`, auth off, tenant `…00b1` |
| database | ephemeral `pgvector/pgvector:0.8.7-pg19`, emptyDir. `sslmode=disable` is required: the pg19 image answers the SSLRequest and the client resets without it |
| providers | live `providers.toml` (dev mode): bge-m3 embed, bge-reranker-v2-m3 rerank on `mlx-api-text:9131`; chat via `inference-router` |
| chat model | **pinned `local-llm`** for every comparison cell — the live `default` alias is a router-side pick we cannot observe from the response, so arms would be confounded. One cell runs `default` to show the deployment's real number |
| env | `STRATA_LEXICAL_STEM=false` (the code default, and now the deployment), `STRATA_RERANK_CANDIDATES` 20 |
| judge | inference-router → `local-llm`, temperature 0, max_tokens 900; controls in `results/2026-12-13/judge-controls.json` |
| questions | `data/n50.jsonl`, sha256 `e9e1b1a7…` |
| seed | `seed_books.py` sha256 `d96dea97…`, root `bench-books`, 16 leaves, 192 documents at ≤6,000 chars; corpus dir sha256 `f437fe4c…` |
| corpus | HotpotQA distractor n=50: 491 documents (one content-dedup collision) |
| raw rows | `results/2026-12-13/` (text-free; `answers.jsonl` is never committed) |

## Matrix (live config: stem off, rerank 20, chat pinned to `local-llm`)

| cell | n | err | recall@5 | recall@10 | nDCG@10 | MRR | F1 | cover_em | judge_correct | abstain | leaves | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| leaf/hybrid | 50 | 0 | 0.980 | 1.000 | 0.958 | 0.980 | 0.118 | 0.860 | 0.920 | 0 | 1.00 | 4,630 ms | 6,517 ms |
| tree/embed | 50 | 0 | 0.940 | 0.960 | 0.924 | 0.950 | 0.119 | 0.840 | 0.880 | 1 | 3.08 | 4,753 ms | 6,896 ms |
| tree/laya | 50 | 0 | 0.930 | 0.960 | 0.923 | 0.950 | 0.121 | 0.820 | 0.900 | 1 | 4.14 | 5,037 ms | 6,769 ms |
| tree/hybrid | 50 | 0 | 0.930 | 0.960 | 0.923 | 0.950 | 0.120 | 0.820 | 0.900 | 2 | 3.68 | 4,908 ms | 6,874 ms |
| tree/hybrid+expand | 50 | 0 | 0.940 | 0.960 | 0.924 | 0.950 | 0.123 | 0.820 | 0.880 | 1 | 3.68 | 13,328 ms | 18,669 ms |
| leaf/hybrid, live `default` alias | 50 | 0 | 0.980 | 1.000 | 0.958 | 0.980 | 0.124 | 0.840 | 0.880 | 0 | 1.00 | 4,682 ms | 6,840 ms |

## Before → after against 2026-12-12 (paired on questions both scored)

Two differences are in play against that record: the stem list is off (this run) and the chat
model is pinned to `local-llm` here but was the router's `default` alias there. The
`default`-alias cell below separates the second.

| cell | judge wins/losses/ties | sign-test p | mean recall@5 delta |
|---|---|---|---|
| leaf/hybrid | 4 / 0 / 46 | 0.125 | +0.000 |
| tree/embed | 3 / 0 / 47 | 0.250 | +0.010 |
| tree/laya | 4 / 0 / 46 | 0.125 | +0.000 |
| tree/hybrid | **6 / 0 / 44** | **0.031** | +0.000 |
| tree/hybrid+expand | 3 / 0 / 47 | 0.250 | +0.000 |

Every comparison moves in one direction, but only tree/hybrid clears the pre-registered
significance floor on its own. Recall is unchanged everywhere: the ranking was already at this
corpus's ceiling, and the gain is in answer quality.

**The deployment change itself**, isolated to the live `default` alias on both sides (2026-12-12
`leaf-hybrid`, stem on → this record's `default`-alias cell, stem off):

| comparison | judge wins/losses/ties | p | mean recall@5 delta |
|---|---|---|---|
| live deployment before → after | **5 / 0 / 45** | **0.062** | **+0.020** |

Pinning `local-llm` is *not* the explanation for the judge movement: the same config run pinned
scores 0.92 against the alias's 0.88 (0 wins / 2 losses in the alias's favour, p = 0.5). The gain
is the stem removal, and the 5-to-0 direction is the same one the 2026-12-12 stem A/B measured.

## The sweeps this record carries

### Routing floor (`min_score`) — measured, not landed

Tree/embed, stem off, beam 3, rerank 20. `embed_select` admits top-`beam` plus every child
≥ `min_score`, capped at 2·beam; the two tree questions whose gold leaf was never searched sit
below the 0.35 default.

| `min_score` | recall@5 | recall@10 | mean leaves | query p50 |
|---|---|---|---|---|
| 0.35 (default) | 0.940 | 0.960 | 3.08 | 1,850 ms |
| 0.30 | 0.940 | 0.960 | 3.18 | 1,830 ms |
| 0.25 | 0.940 | 0.960 | 4.24 | 1,864 ms |
| 0.20 | **0.980** | **1.000** | **5.70** | 1,858 ms |

Recovering both misses requires searching ~2× the leaves. The pre-registered bound was mean
leaves ≤ 4.0; 0.20 misses it, so the default is unchanged. The knob is per-request
(`min_score` on `/api/query` and `/api/ask`) for a caller that wants the trade.

### Rerank depth at tree scope — measured, not landed

| rerank budget | recall@5 | recall@10 | query p50 | rerank p50 |
|---|---|---|---|---|
| 20 (default) | 0.940 | 0.960 | 1,850 ms | 1,842 ms |
| 30 | 0.930 | 0.960 | 3,018 ms | 2,938 ms |
| 50 | 0.930 | 0.960 | 4,994 ms | 4,956 ms |

The three rank-window questions are ranked 6–10 by the cross-encoder itself, not left unscored:
a deeper budget re-orders them without lifting them, and costs 1.6–2.7× query time.

### The stem list at both scopes — landed as a config removal

Same image, same corpus, same rerank budget, only `STRATA_LEXICAL_STEM` differs:

| scope | stem off | stem on |
|---|---|---|
| leaf/hybrid recall@5 | **0.980** | 0.958 |
| tree/embed recall@5 | **0.940** | 0.930 |
| questions gaining a gold | — | 0 |

Two runs (2026-12-12 and this sweep) agree. Landed as gitops #5659; the generated column and GIN
index remain, so re-enabling is one line.

### Answer-generation arms — measured, none landed

Leaf/hybrid, n=50, the same judge, single-factor arms against a control. The control was run
twice to size the instrument's own noise.

| arm | judge_correct | cover_em | F1 | wins/losses/ties vs control |
|---|---|---|---|---|
| B0 control | 0.900 | 0.860 | 0.119 | — |
| B0′ repeat | 0.898 | 0.837 | — | 1 / 1 / 48 |
| B1 answer-first instruction | 0.900 | 0.900 | 0.084 | 3 / 3 / 44 |
| B3 generation temperature 0.0 | 0.920 | 0.800 | 0.117 | 1 / 0 / 49 |
| B4 generation context top_k 5 | 0.900 | 0.820 | — | 1 / 1 / 48 |

The run-to-run noise is one question, so the pre-registered bar (≥ 6 net discordant wins,
p ≤ 0.031) is the right bar — and no arm comes close. The `max_tokens` arm was not run: no answer
exceeded 1,077 characters (~270 tokens) against an 800-token cap, so the arm has nothing to
measure. `judge_correct` at 0.88–0.92 with retrieval intact on 49/50 is generation-bound and did
not move.

## Judge controls

Positive 50/50 (bound ≥48) **pass**, negative 0/50 (bound ≤2) **pass**, citation-only 9/50
(bound 0) **fail** — the same lenient-instrument finding as 2026-12-11 (7/50). `judge_correct` is
optimistic by roughly that much; the arms above are compared against each other, not against an
absolute.

## Caveats

n=50; a self-grading judge; a synthetic 17-leaf book tree; latency includes generation and is not
like-for-like with KAG; `answers.jsonl` is not committed. The chat model is pinned for the arms,
so the matrix is not the live `default` alias except in the cell that says so.

---

# Baseline record (2026-12-12) — unchanged below

# HotpotQA n=50 — 2026-12-12 (retrieval improvements)

The same 50 questions, scorers and judge as the 2026-12-11 record, run against the image built
from `5203eb7` (#74 routing floor, #75 rerank depth 20, #73 harness knobs). The main matrix runs
the **live deployment config** (`STRATA_LEXICAL_STEM=true`, no rerank override); the
`leaf-hybrid-stemoff` cell is the same image with the stem list off, because that flag is what the
2026-12-11 record effectively used (it was enabled after that run).

## Provenance

| fact | value |
|---|---|
| repository | `nonagenticai/strata_rag` at `5203eb7` |
| service image | `ghcr.io/nonagenticai/strata-rag:sha-5203eb7` (pod imageID `sha256:19b9d7bd…`) |
| instance | ephemeral `strata-bench` Deployment, ns `strata-rag`, node `mf1`, limits 1 CPU / 1 GiB (the production limits), bound to 127.0.0.1, auth off, tenant `…00b1` |
| database | ephemeral `pgvector/pgvector:0.8.7-pg19`, emptyDir; no production data touched |
| providers | live `providers.toml` (dev mode): bge-m3 embed, bge-reranker-v2-m3 rerank, chat via inference-router |
| env | `STRATA_LEXICAL_STEM=true`; rerank budget = the new code default 20 (no override) |
| judge | inference-router → `local-llm`, temperature 0, max_tokens 900, protocol `router`; controls in `results/2026-12-12/judge-controls.json` |
| corpus | HotpotQA distractor n=50: 492 passages, 491 documents (one dedup collision) |
| tree | seeded root + 16 Gutenberg leaves; the benchmark leaf `hotpotqa-n50` |
| raw rows | `results/2026-12-12/` (text-free; `answers.jsonl` is never committed) |

## Matrix (live config, stem on)

| cell | n | err | recall@5 | recall@10 | judge_correct | cover_em | abstain | leaves | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| leaf/hybrid | 50 | 0 | 0.960 | 0.970 | 0.780 | 0.720 | 0.00 | 1.0 | 4,473 ms | 14,417 ms |
| tree/embed | 50 | 0 | 0.930 | 0.940 | 0.820 | 0.700 | 0.02 | 3.08 | 4,597 ms | 13,225 ms |
| tree/laya | 50 | 0 | 0.930 | 0.940 | 0.820 | 0.760 | 0.02 | 4.14 | 4,695 ms | 11,750 ms |
| tree/hybrid | 50 | 0 | 0.930 | 0.940 | 0.780 | 0.760 | 0.02 | 3.68 | 4,583 ms | 11,107 ms |
| tree/hybrid+expand | 50 | 0 | 0.940 | 0.950 | 0.820 | 0.700 | 0.02 | 3.68 | 20,779 ms | 34,329 ms |

Zero error rows in every cell (the 2026-12-11 record kept one 503 and one unparseable judge
reply). The full comparison against KAG is in `results/2026-12-12/report.md`.

## Before → after against the 2026-12-11 record (paired on questions both scored)

| cell | recall@5 (paired) | judge wins/losses/ties | sign-test p |
|---|---|---|---|
| leaf/hybrid, stem off | 0.949 → **0.980** | 2 / 1 / 46 | 1.000 |
| leaf/hybrid, stem on (live) | 0.949 → 0.959 | 1 / 3 / 45 | 0.625 |
| tree/embed | 0.888 → 0.939 | 5 / 1 / 43 | 0.219 |
| tree/laya | 0.180 → **0.930** | **32 / 0** / 18 | <0.001 |
| tree/hybrid | 0.790 → **0.930** | **10 / 1** / 39 | 0.012 |
| tree/hybrid+expand | 0.796 → 0.939 | 8 / 3 / 38 | 0.227 |

The tree scope was routing-bound, not retrieval-bound: with the embed shortlist as a floor,
Laya can add leaves but can no longer delete the correct one, and all three modes now land on the
same 0.93 retrieval. The 2/50 questions still missed are the two where the benchmark leaf ranks
4th-5th by cosine under the default beam 3 (see the lever below).

## The stem list is a measurable loss on this corpus (config finding)

Same image, same corpus, rerank 20, only `STRATA_LEXICAL_STEM` differs:

| arm | recall@5 | judge_correct | cover_em | p50 |
|---|---|---|---|---|
| stem off | **0.980** | **0.840** | 0.800 | 4,277 ms |
| stem on (live) | 0.960 | 0.780 | 0.720 | 4,473 ms |

Per-question, the stemmed list loses one gold document on 2 questions at rerank 20 (6 questions
at the old rerank 10) and gains on none; the judge follows. The flag was enabled on candidate-
coverage evidence (`+37%` lexical hits); this measures ranking quality, where it dilutes the
fused pool. Recommendation: turn it off, or weight the stemmed list below the unstemmed one.
It is a live config decision (all tenants), so this change is flagged, not made here.

## Other measured levers (not all landed)

- **Rerank depth** (landed as default 20): recall@5 0.96 at 10, **0.98** at 20, 0.97 at 50;
  query p50 0.88 s / 1.82 s / 4.74 s. 20 is the knee.
- **Beam 6** (not landed): tree/embed recall@5 0.98 with 50/50 gold-leaf hits, vs 0.94 and 48/50
  at the default beam 3. It doubles the routed leaf set; left as a documented lever.
- **top_k 20 and max_chunks_per_document 0/2**: no change (0.98 at every setting) — not levers.
- **All-leaves ceiling**: 0.95, i.e. searching every leaf is no better than the correct leaf
  alone. Fusion over many leaves is not the loss; leaf selection was.

## Judge controls

Same instrument as 2026-12-11: positive 50/50 (bound ≥48) **pass**, negative 0/50 (bound ≤2)
**pass**, citation-only 7/50 (bound ≤0) **fail**. `judge_correct` remains optimistic by roughly
that 14%, so the paired differences above are read with the ±4-row noise band and the sign tests.

## Caveats

n=50; self-grading by `local-llm`; a deliberately synthetic 17-leaf book tree; latency includes
generation and is not like-for-like with KAG; the dedup collision is reported per row;
`answers.jsonl` is not committed.

---

# Baseline record (2026-12-11) — unchanged below

# HotpotQA n=50 — full benchmark (2026-12-11)

The same 50 questions KAG's promoted `n50-20260902` baseline was scored on, run against a
released strata build that carries every post-0.2.0 unit, with KAG's scorers, KAG's judge and the
same corpus. Raw rows are under `results/2026-12-11/`: they carry metrics and a one-line judge
reason, never an answer (`answers.jsonl` is not committed), and `provenance.json` holds the image,
node, limits and per-cell timestamps this report cites.

## Provenance

| fact | value |
|---|---|
| repository | `nonagenticai/strata_rag` at `ef68909` (#66, #67, #68, #69, #70 merged on top of `e21a571`) |
| service image | `ghcr.io/nonagenticai/strata-rag:sha-ef68909` (`latest` resolves to the same amd64 manifest `sha256:e25ecb2…`; pod imageID `sha256:e5c872f1…`, both in `results/2026-12-11/provenance.json`) |
| instance | ephemeral `strata-bench` Deployment in ns `strata-rag`, node `mf1`, limits 1 CPU / 1 GiB — the production Deployment's limits — bound to `127.0.0.1` (no `STRATA_API_TOKENS`), tenant `00000000-0000-7000-8000-0000000000b1` |
| database | ephemeral `pgvector/pgvector:0.8.7-pg19` (the CI image), emptyDir; no production data touched |
| providers | the live Deployment's `providers.toml` (dev mode): `BAAI/bge-m3` embed + `BAAI/bge-reranker-v2-m3` rerank on `mlx-api-text:9131`; chat via `inference-router` (`model = default`, routed + delegated billing) |
| judge | `inference-router` → `local-llm`, temperature 0, max_tokens 900, protocol `router`, served model reported `local-llm`, on an active `inference-router` app licence; judge controls in `results/2026-12-11/judge-controls.json` |
| corpus | HotpotQA distractor n=50: 492 passages ingested as 491 documents (one content-dedup collision covering 2 passage ids), the same dedup KAG's corpus did not have |
| tree | a seeded root router + one leaf per Gutenberg book (`eval/corpus`, 192 documents at ≤6,000 chars), so `--scope tree` routes among 17 leaves |
| harness | `eval/hotpotqa` at `ef68909`; offline suite 52 tests, `ruff`, `basedpyright` green, also run by the `eval-tests` CI job |

## Design

`--scope leaf` pins `root_id` to the benchmark leaf: routing starts there, so `--route-mode` has
no effect and the cell measures the retrieval core (dense + stemmed lexical RRF, rerank,
generation). One leaf cell is therefore enough; three would be the same run.

`--scope tree` leaves `root_id` null: the question is routed from the root through the seeded
book leaves plus `hotpotqa-n50`, which is what makes `embed`, `laya` and `hybrid` (and the
`--expand` HyDE variant) different cells.

## Matrix

| cell | n | err | recall@5 | recall@10 | nDCG@10 | MRR | F1 | cover_em | judge_correct | abstain | leaves | laya | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| leaf-hybrid | 50 | 1 | 0.949 | 0.959 | 0.932 | 0.980 | 0.139 | 0.735 | 0.816 (n=49) | 0 | 1.0 | 0 | 4853 ms | 11916 ms |
| tree-embed | 50 | 0 | 0.880 | 0.890 | 0.874 | 0.930 | 0.117 | 0.580 | 0.755 (n=49) | 2 | 3.1 | 0 | 4465 ms | 11937 ms |
| tree-laya | 50 | 0 | 0.180 | 0.180 | 0.175 | 0.180 | 0.047 | 0.280 | 0.180 (n=50) | 39 | 1.6 | 50 | 4493 ms | 6861 ms |
| tree-hybrid | 50 | 0 | 0.790 | 0.790 | 0.786 | 0.840 | 0.115 | 0.620 | 0.600 (n=50) | 9 | 2.8 | 26 | 4046 ms | 11498 ms |
| tree-hybrid-expand | 50 | 1 | 0.796 | 0.816 | 0.797 | 0.837 | 0.123 | 0.633 | 0.735 (n=49) | 8 | 2.8 | 26 | 19231 ms | 35863 ms |

p50/p95 are end-to-end wall clock per question over non-error rows, computed with `report.py`'s
linear-interpolation percentile (the same function the comparison table below uses).

`leaves` is the mean of `routing.leaves` per answered question (the block `/api/ask` now
returns, #66); `laya` is how many of the 50 questions consulted Laya.

- **The retrieval core is at KAG's level.** `leaf/hybrid` recall@5 0.949 is above KAG
  `hybrid_rerank` (0.93) and `hybrid` (0.90), just under `full_nobridge` (0.96);
  judge_correct 0.816 ties `hybrid_rerank`/`full_nobridge` (0.82). The paired comparison
  (below) finds no significant difference against `full_nobridge` (5 wins / 6 losses / 38 ties,
  p≈1.0).
- **Routing is what costs tree scope, and the router choice dominates it.** With the same
  corpus one level deeper, `tree/embed` keeps recall@5 0.880 while `tree/laya` collapses to
  0.180: Laya routed these questions to the seeded book leaves instead of `hotpotqa-n50` and the
  model then abstained 39 times. `tree/hybrid` consults Laya on 26/50 and lands between (0.790).
  This measures a deliberately synthetic tree (16 Gutenberg book leaves) against Wikipedia
  questions — the routing finding is about this tree, not a production verdict.
- `--expand` restores answer quality at tree scope (judge 0.600 → 0.735) and roughly matches
  KAG `full`'s latency class (p50 19.2 s vs 24.2 s), at 12.3 s of extra query cost per question.
- Two rows could not be answered (HTTP 503 `generation_unavailable` from the router; one in
  `leaf/hybrid`, one in `tree/hybrid+expand`). Both are kept as error rows, not dropped.
  `tree/embed` lost one judge verdict to an unparseable reply after three attempts (hence
  `n=49`).

## Judge controls

`judge_controls.py` over the same instrument (150 calls; `results/2026-12-11/judge-controls.json`):
positive controls 50/50 correct (bound ≥48) **pass**; negative 0/50 (bound ≤2) **pass**;
citation-only 7/50 (bound ≤0) **fail**. The judge accepts a citation-only non-answer about 14% of
the time, so `judge_correct` is optimistic by roughly that much — the same judge-noise class KAG
recorded in its own runs (up to 4 rows of swing per mode).

## Comparison with KAG (promoted summary)

Generated by `report.py` from the raw rows (`results/2026-12-11/report.md`):

| system | n | n_scored | n_errors | recall@5 | cover_em | judge_correct | abstain_rate | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| strata leaf/hybrid | 50 | 49 | 1 | 0.949 | 0.735 | 0.816 | 0.000 | 4,853 | 11,916 |
| strata tree/embed | 50 | 49 | 0 | 0.880 | 0.580 | 0.755 (n=49) | 0.040 | 4,465 | 11,937 |
| strata tree/laya | 50 | 50 | 0 | 0.180 | 0.280 | 0.180 | 0.780 | 4,493 | 6,861 |
| strata tree/hybrid | 50 | 50 | 0 | 0.790 | 0.620 | 0.600 | 0.180 | 4,046 | 11,498 |
| strata tree/hybrid+expand | 50 | 49 | 1 | 0.796 | 0.633 | 0.735 | 0.163 | 19,231 | 35,863 |
| KAG dense | 50 | 50 | 0 | 0.890 | 0.720 | 0.780 | 0.080 | 4,793 | 17,115 |
| KAG hybrid | 50 | 50 | 0 | 0.900 | 0.680 | 0.700 | 0.140 | 5,488 | 22,523 |
| KAG hybrid_rerank | 50 | 50 | 0 | 0.930 | 0.720 | 0.820 | 0.060 | 7,078 | 28,553 |
| KAG full_nobridge | 50 | 50 | 0 | 0.960 | 0.740 | 0.820 | 0.060 | 20,236 | 41,292 |
| KAG full | 50 | 50 | 0 | 0.930 | 0.780 | 0.840 | 0.040 | 24,197 | 41,396 |

Paired `judge_correct` on questions both scored (sign test, from `report.py`):

| strata cell | KAG mode | n | strata wins | KAG wins | ties | strata | KAG | p |
|---|---|---|---|---|---|---|---|---|
| leaf/hybrid | full_nobridge | 49 | 5 | 6 | 38 | 0.816 | 0.837 | 1.000 |
| leaf/hybrid | dense | 48 | 10 | 5 | 33 | 0.833 | 0.729 | 0.302 |
| tree/embed | full_nobridge | 49 | 5 | 9 | 35 | 0.755 | 0.837 | 0.424 |
| tree/embed | dense | 48 | 8 | 6 | 34 | 0.771 | 0.729 | 0.791 |
| tree/hybrid | full_nobridge | 50 | 2 | 14 | 34 | 0.600 | 0.840 | 0.004 |
| tree/hybrid+expand | full_nobridge | 49 | 4 | 10 | 35 | 0.735 | 0.857 | 0.180 |
| tree/hybrid+expand | dense | 48 | 9 | 9 | 30 | 0.750 | 0.750 | 1.000 |

EM is 0.0 in every strata cell: the answers are prose with citation markers, so token-exact match
fails; KAG's generated answers scored the same way. Read `judge_correct` and `recall@5`, not EM.

## Caveats

- **Self-grading.** The judge model is `local-llm`, the same model strata generated with, exactly
  as KAG's baseline was graded (its `deepseek-v4-flash` request name was served by `local-llm`).
  The judge is noisy, and the citation-only control shows where.
- **Retrieval depth.** Strata answers from `--top-k 10` chunks; KAG used `top_k` 8 over a
  50-candidate pool. `recall@5` is on distinct documents in both.
- **Latency is not like-for-like.** KAG's latency includes HyDE/graph augmentation through the
  cluster edge; these numbers are wall clock per question against this instance, generation
  included, `--concurrency 1`.
- **Corpus.** Strata's leaf holds only the 492 passages; KAG's shared tenant held residue from
  other runs. The dedup collision is reported per row (`dedup_collisions_top5`,
  `collision_gold_credits_top5`).
