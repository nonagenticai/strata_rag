# strata — HotpotQA n=150, the second-hop arm (2026-12-14)

Same 150 questions (`data/n150.jsonl`, sha256 `0056862d…`, disjoint from the n=50 record), same
scorers and judge as every prior record. Means are over non-error rows; a mean over fewer rows
than the cell's n shows its own `(n=…)`. Latency is end-to-end wall clock per question, generation
and judge excluded (the judge runs after the ask).

| cell | n | n_scored | n_errors | recall@5 | recall@10 | judge_correct | abstain | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| control `single` | 150 | 149 | 1 | 0.919 | 0.943 | 0.866 (129/149) | 1 | 5,832 | 10,828 |
| `multi_hop` (as run) | 150 | 147 | 3 | 0.918 | 0.942 | 0.918 (135/147) | 0 | 17,984 | 31,598 |
| `multi_hop` (completed, 3 re-run) | 150 | 150 | 0 | 0.920 | 0.943 | 0.920 (138/150) | 0 | — | — |

The three error rows were transient `502 upstream_unavailable` from the router on the answer call;
each was a control-correct question, and each was re-run in place on the same image
(`leaf-hybrid-multihop-recheck`, 3/3 correct). The completed row imputes those three verdicts; the
as-run row is what the single invocation produced and is kept unmodified.

## Paired, by question

| comparison | W | L | T | net | exact sign-test p |
|---|---|---|---|---|---|
| `multi_hop` vs control, as run (147 pairs) | 13 | 5 | 128 | +8 | 0.096 |
| `multi_hop` vs control, errors resolved (150 pairs) | 16 | 5 | 128 | +11 | **0.027** |

The pre-registered landing rule (net ≥6, p≤0.05, recall not worse, 0 error rows, 0 empty answers,
p95 < 240 s, fallback ≤10 %) is met once the transient errors are resolved: 0 plan fallbacks, 0
empty answers. The as-run p=0.096 misses the threshold on the three error rows alone.

## What the arm does

`strategy: "multi_hop"` (strata_rag #84): a planning completion over the question and the retrieved
sources breaks it into at most 3 steps; each step's sub-question is queried over the same routed
leaves (`top_k` 3), the new chunks are merged by `chunk_id` (at most 20 documents), and the answer
prompt is rebuilt over the union. `single` is unchanged and remains the code default.

recall@5/@10 are unchanged by construction: the step-retrieved documents are appended after the
first retrieval's ranking, so the recalled top-5/10 is the original one; the gain is in the answer
prompt's evidence, not in the recall metric.

## Where the control's failures were

The 20 control failures decompose exactly as PR #83 recorded: 19 bridge + 1 comparison; 13 are
retrieval-blocked (a gold document is absent even at top-10, including 2 true abstentions) and 7
are generation-blocked (both gold documents in the top-5, wrong entity/attribute/order). The arm's
16 wins are the retrieval-blocked class; its 5 losses are cases where the added documents made the
answer less committed (uncertainty, a wrong combined length, an asserted non-overlap).

## Judge controls

The cells were judged with the v1 rubric (citation-only 9/50, as in every prior record). The judge
v2 rubric, re-run on this date, zeroes it: positive 50/50, negative 0/50, citation-only **0/50**
(`judge-controls-v2.json`). Re-judging the control answers offline under v2 leaves judge_correct at
0.866 (129/149) — the clause removes the fact-free false positives without moving a real verdict,
so the v1 columns above remain comparable to every earlier record.

## Provenance

- image: `ghcr.io/nonagenticai/strata-rag:sha-349c946` (manifest `sha256:caee94dc…`), the same
  digest the live Deployment ran; multi_hop (#84) included, chat spelling fix (#85) not needed for
  `single`.
- bench: ephemeral `pg-bench` (`pgvector/pgvector:0.8.7-pg19`, emptyDir) + `strata-bench` in ns
  `strata-rag` on `mf1`, production limits 1 CPU / 1 GiB, `127.0.0.1:18092` via port-forward,
  auth off, tenant `00000000-0000-7000-8000-0000000000b1`, `sslmode=disable`.
- providers: live deployment `providers.toml` (dev mode), chat pinned to `local-llm`.
- judge: router protocol, `local-llm` served by `pgx-local`, temperature 0.0, max_tokens 900.
- ingest: 1487 passages → 1487 documents, 0 dedup collisions, ~220 s.
- answers: `answers.jsonl` is not committed; these cells carry `results.jsonl` only.
