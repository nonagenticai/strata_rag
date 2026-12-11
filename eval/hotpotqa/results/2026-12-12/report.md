# strata vs KAG - HotpotQA distractor n=50

Same 50 questions, same scorers (copied from KAG), same pinned judge model `local-llm`.
Means are over non-error rows; a mean over fewer rows than `n - n_errors` shows its own
`(n=...)`. Latency is end-to-end wall clock per question, generation included.

| system | n | n_scored | n_errors | recall@5 | cover_em | judge_correct | abstain_rate | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| strata leaf/hybrid | 50 | 50 | 0 | 0.960 | 0.720 | 0.780 | 0.000 | 4,473 | 14,417 |
| strata tree/embed | 50 | 50 | 0 | 0.930 | 0.700 | 0.820 | 0.020 | 4,597 | 13,225 |
| strata tree/laya | 50 | 50 | 0 | 0.930 | 0.760 | 0.820 | 0.020 | 4,695 | 11,750 |
| strata tree/hybrid | 50 | 50 | 0 | 0.930 | 0.760 | 0.780 | 0.020 | 4,583 | 11,107 |
| strata tree/hybrid+expand | 50 | 50 | 0 | 0.940 | 0.700 | 0.820 | 0.020 | 20,779 | 34,329 |
| KAG dense | 50 | 50 | 0 | 0.890 | 0.720 | 0.780 | 0.080 | 4,793 | 17,115 |
| KAG hybrid | 50 | 50 | 0 | 0.900 | 0.680 | 0.700 | 0.140 | 5,488 | 22,523 |
| KAG hybrid_rerank | 50 | 50 | 0 | 0.930 | 0.720 | 0.820 | 0.060 | 7,078 | 28,553 |
| KAG full_nobridge | 50 | 50 | 0 | 0.960 | 0.740 | 0.820 | 0.060 | 20,236 | 41,292 |
| KAG full | 50 | 50 | 0 | 0.930 | 0.780 | 0.840 | 0.040 | 24,197 | 41,396 |

KAG rows: metrics from the promoted summary `n50-20260902`; KAG latency (median / p95 of
`latency_ms`, includes HyDE/graph + generation, measured on the cluster) from the per-row
re-run 35268554903.

## strata leaf/hybrid

- query-only latency p50: 2,057 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 34.6}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 7 | 39 | 0.780 | 0.840 | 0.549 | 0/0 |
| dense | 49 | 10 | 7 | 32 | 0.796 | 0.735 | 0.629 | 1/0 |

## strata tree/embed

- query-only latency p50: 2,133 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 32.3}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 5 | 41 | 0.820 | 0.840 | 1.000 | 0/0 |
| dense | 49 | 9 | 4 | 36 | 0.837 | 0.735 | 0.267 | 1/0 |

## strata tree/laya

- query-only latency p50: 2,308 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 32.5}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 5 | 41 | 0.820 | 0.840 | 1.000 | 0/0 |
| dense | 49 | 9 | 4 | 36 | 0.837 | 0.735 | 0.267 | 1/0 |

## strata tree/hybrid

- query-only latency p50: 2,207 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 32.6}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 7 | 39 | 0.780 | 0.840 | 0.549 | 0/0 |
| dense | 49 | 9 | 6 | 34 | 0.796 | 0.735 | 0.607 | 1/0 |

## strata tree/hybrid+expand

- query-only latency p50: 15,280 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 33.8}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 5 | 41 | 0.820 | 0.840 | 1.000 | 0/0 |
| dense | 49 | 9 | 4 | 36 | 0.837 | 0.735 | 0.267 | 1/0 |

