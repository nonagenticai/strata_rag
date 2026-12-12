# strata vs KAG - HotpotQA distractor n=50

Same 50 questions, same scorers (copied from KAG), same pinned judge model `local-llm`.
Means are over non-error rows; a mean over fewer rows than `n - n_errors` shows its own
`(n=...)`. Latency is end-to-end wall clock per question, generation included.

| system | n | n_scored | n_errors | recall@5 | cover_em | judge_correct | abstain_rate | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| strata leaf/hybrid | 50 | 50 | 0 | 0.980 | 0.860 | 0.920 | 0.000 | 4,630 | 6,517 |
| strata tree/embed | 50 | 50 | 0 | 0.940 | 0.840 | 0.880 | 0.020 | 4,753 | 6,896 |
| strata tree/laya | 50 | 50 | 0 | 0.930 | 0.820 | 0.900 | 0.020 | 5,037 | 6,769 |
| strata tree/hybrid | 50 | 50 | 0 | 0.930 | 0.820 | 0.900 | 0.040 | 4,908 | 6,874 |
| strata tree/hybrid+expand | 50 | 50 | 0 | 0.940 | 0.820 | 0.880 | 0.020 | 13,328 | 18,669 |
| strata leaf/hybrid (live `default` alias) | 50 | 50 | 0 | 0.980 | 0.840 | 0.880 | 0.000 | 4,682 | 6,840 |
| KAG dense | 50 | 50 | 0 | 0.890 | 0.720 | 0.780 | 0.080 | 4,793 | 17,115 |
| KAG hybrid | 50 | 50 | 0 | 0.900 | 0.680 | 0.700 | 0.140 | 5,488 | 22,523 |
| KAG hybrid_rerank | 50 | 50 | 0 | 0.930 | 0.720 | 0.820 | 0.060 | 7,078 | 28,553 |
| KAG full_nobridge | 50 | 50 | 0 | 0.960 | 0.740 | 0.820 | 0.060 | 20,236 | 41,292 |
| KAG full | 50 | 50 | 0 | 0.930 | 0.780 | 0.840 | 0.040 | 24,197 | 41,396 |

KAG rows: metrics from the promoted summary `n50-20260902`; KAG latency (median / p95 of
`latency_ms`, includes HyDE/graph + generation, measured on the cluster) from the per-row
re-run 35268554903.

## strata leaf/hybrid

- query-only latency p50: 1,954 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 35.6}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 0 | 46 | 0.920 | 0.840 | 0.125 | 0/0 |
| dense | 49 | 10 | 1 | 38 | 0.918 | 0.735 | 0.012 | 1/0 |

## strata tree/embed

- query-only latency p50: 1,996 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 45.4}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 2 | 44 | 0.880 | 0.840 | 0.688 | 0/0 |
| dense | 49 | 9 | 2 | 38 | 0.878 | 0.735 | 0.065 | 1/0 |

## strata tree/laya

- query-only latency p50: 2,359 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 37.2}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 1 | 45 | 0.900 | 0.840 | 0.375 | 0/0 |
| dense | 49 | 9 | 1 | 39 | 0.898 | 0.735 | 0.021 | 1/0 |

## strata tree/hybrid

- query-only latency p50: 2,218 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 37.4}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 1 | 45 | 0.900 | 0.840 | 0.375 | 0/0 |
| dense | 49 | 9 | 1 | 39 | 0.898 | 0.735 | 0.021 | 1/0 |

## strata tree/hybrid+expand

- query-only latency p50: 10,022 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 34.7}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 2 | 44 | 0.880 | 0.840 | 0.688 | 0/0 |
| dense | 49 | 9 | 2 | 38 | 0.878 | 0.735 | 0.065 | 1/0 |

## strata leaf/hybrid

- query-only latency p50: 1,954 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 36.2}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 4 | 2 | 44 | 0.880 | 0.840 | 0.688 | 0/0 |
| dense | 49 | 10 | 3 | 36 | 0.878 | 0.735 | 0.092 | 1/0 |

