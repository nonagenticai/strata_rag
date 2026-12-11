# strata vs KAG - HotpotQA distractor n=50

Same 50 questions, same scorers (copied from KAG), same pinned judge model `local-llm`.
Means are over non-error rows; a mean over fewer rows than `n - n_errors` shows its own
`(n=...)`. Latency is end-to-end wall clock per question, generation included.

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

KAG rows: metrics from the promoted summary `n50-20260902`; KAG latency (median / p95 of
`latency_ms`, includes HyDE/graph + generation, measured on the cluster) from the per-row
re-run 35268554903.

## strata leaf/hybrid

- query-only latency p50: 1,040 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 32.8}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 49 | 5 | 6 | 38 | 0.816 | 0.837 | 1.000 | 0/1 |
| dense | 48 | 10 | 5 | 33 | 0.833 | 0.729 | 0.302 | 1/1 |

## strata tree/embed

- query-only latency p50: 988 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 33.2}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 1, "failed_attempts": 3, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": "unparseable judge reply: '{\"correct\": false, \"reason\": \"The answer incorrectly identifies Shirley Temple as the actress who portrayed Corliss Archer in Kiss and Tell (it was actually Shirley Temple\\'s contemporary, but more imp'"}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 49 | 5 | 9 | 35 | 0.755 | 0.837 | 0.424 | 0/1 |
| dense | 48 | 8 | 6 | 34 | 0.771 | 0.729 | 0.791 | 1/1 |

## strata tree/laya

- query-only latency p50: 1,560 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 36.6}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 1 | 34 | 15 | 0.180 | 0.840 | 0.000 | 0/0 |
| dense | 49 | 1 | 28 | 20 | 0.184 | 0.735 | 0.000 | 1/0 |

## strata tree/hybrid

- query-only latency p50: 1,157 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 35.2}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 50 | 2 | 14 | 34 | 0.600 | 0.840 | 0.004 | 0/0 |
| dense | 49 | 6 | 12 | 31 | 0.612 | 0.735 | 0.238 | 1/0 |

## strata tree/hybrid+expand

- query-only latency p50: 12,336 ms (timings_ms.total)
- ingest: {"n_passages": 492, "n_documents": 491, "created": 0, "existing": 492, "collision_docs": 1, "collided_passages": 2, "seconds": 32.7}
- top-5 gold credits that came only through a content-dedup collision: 0
- judge counters: {"failures": 0, "failed_attempts": 0, "served_models": ["local-llm"], "served_providers": ["pgx-local"], "last_error": null}

Paired judge_correct (strata vs KAG mode, questions both scored):

| vs KAG | n_paired | strata wins | KAG wins | ties | strata mean | KAG mean | sign-test p | unpaired (strata/KAG) |
|---|---|---|---|---|---|---|---|---|
| full_nobridge | 49 | 4 | 10 | 35 | 0.735 | 0.857 | 0.180 | 0/1 |
| dense | 48 | 9 | 9 | 30 | 0.750 | 0.750 | 1.000 | 1/1 |

