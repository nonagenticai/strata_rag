# Hierarchical store layout and multi-level search

Status: A0 architecture decision record (evidence from the 2026-12-15 spike)
Scope: vector-database layout and retrieval over many layered stores.

## Context

The product model is a tree of small stores: splitting knowledge into smaller, semantically
meaningful stores improves retrieval compared with one monolithic index. The current
implementation has two architectural limits that work against that model:

1. **One global chunk HNSW index, filtered after the fact.** Leaves are selected by routing and
   then searched through a global HNSW over all chunks (with an exact-scan cutover when the
   selected leaf set is at most 5,000 chunks). The scale harness shows the trap: at ~1M chunks
   a 61-chunk leaf set gets recall@10 0.66-0.68 through the filtered global HNSW and 1.0 in
   ~2 ms through `chunks_store_idx`; at 1024 dimensions a forced HNSW lookup of 37 chunks gets
   recall@10 0.67 at ~98 ms p50 while the exact scan is 1.0 at ~1.9 ms. Exact scans stay around
   2-17 ms p50 for 1k-60k chunk leaf sets (and ~20 ms for 53k in the 256-d run).
2. **Routers have no searchable content at the level of the hierarchy.** A router holds a short
   description and mean-derived `content_vec`/`profile_vec`; routing is greedy top-down
   cosine/Laya over children (`src/routing/algorithm.rs`). There is no way for a question to hit
   a summary at an internal level, no global comparison across levels, and no ancestor/bridge
   context. The ERB `--tree` harness gives leaves only title-sampled descriptions and group
   routers generic `"<source_type> source documents"` strings. A larger tree built this way
   spends its recall budget on routing, not on semantically good small stores.

Research inputs:

- **HiRAG (`arXiv:2503.10150`, `hhy-huang/HiRAG`)** — recursive semantic clustering with
  generated summary nodes at each layer; retrieval over the whole hierarchy: local hits at any
  level, global summary/community context, and bridge paths through shared ancestors. The
  supplied `2507.05714v3` URL is a different HIRAG (instruction-tuning) paper with no hierarchy;
  `nonagenticai/hirag` was not available, so the original hierarchical HiRAG paper/repo is the
  reference.
- **KAG (`arXiv:2409.13731`)** — layered knowledge (schema/concept, instances, raw chunks),
  mutual indexing between layers, concept alignment, logical-form guided retrieval and bounded
  reflection when evidence is missing. We take the layering, alignment and plan/reflection
  ideas; a graph database is not required.

## Decision (proposed; unit gates follow)

### 1. Separate node index from leaf chunk index

- Chunks remain in leaves. Search a leaf with a **leaf-scoped exact scan** via
  `chunks_store_idx` (or a per-leaf/partitioned HNSW only for a leaf over the budget). The query
  planner splits a selected leaf set into exact-searchable leaf subsets instead of running one
  filtered global HNSW query. The global HNSW remains only as an explicit fallback for oversized
  leaves or a deliberate cross-store search; tree retrieval should not depend on it.
- Every store node may own **searchable summary passages** in a dedicated table: text, embedding,
  level, model, source digest/version and provenance. Node summaries cover routers and leaves;
  multiple passages per node avoid mean-vector dilution. The node index is small (hundreds to low
  thousands of nodes, even for a 512k-document corpus), so it is exact-searchable; an optional ANN
  index can be added if measured necessary.
- A store's leaf budget is an architectural parameter. Bounded leaves make leaf-scoped exact
  search cheap and keep summary generation local; splitting/rebalancing is an index operation.

### 2. Build semantic hierarchies

- An app-level hierarchy builder clusters documents (or child leaves) by embedding/summary
  similarity into leaves under the token/chunk budget, recursively clusters leaves into router
  levels, and generates summaries bottom-up (LLM abstraction when a chat provider is configured,
  deterministic extractive/title/key-phrase fallback otherwise). This is a RAPTOR/HiRAG-style
  indexing pass adapted to strata's router/leaf model.
- The builder is deterministic, resumable and rebuildable into a new tree with atomic swap (like
  reembed-copy); hand-curated trees stay supported and can be backfilled with summaries.
- Summary invalidation follows child/document/description changes. Cache/generation handling must
  cover the new summary table; existing `store_generations` only watches `stores`.

### 3. Search every level, not one greedy path

- **Global node retrieval:** score node summaries across the hierarchy in the authorized search
  scope. Leaf-level summaries are the primary leaf selector (A0 measured that propagating an
  ancestor score to every descendant leaf dilutes precision); internal-node summaries contribute
  global context and are used to widen/backtrack when leaf confidence is low.
- **Local chunk retrieval:** select a bounded set of leaves explicitly (not the routing beam's
  2× expansion), run leaf-scoped exact chunk search, fuse candidates (dense/lexical) and rerank
  against the original question. Adaptive leaf count: more leaves when the question has several
  entities/aspects or all-gold coverage is incomplete.
- **Bridge context:** include summaries along the ancestor path to the lowest common ancestor of
  matched nodes so coarse and connecting knowledge reaches generation without adding every leaf.
- **Adaptive breadth:** widen to siblings/parents when leaf scores are ambiguous, the question has
  several entities/aspects, or coverage is low; cap leaves, calls and time. Existing
  beam/min-score/Laya routing becomes one signal inside this planner.
- **Observability:** expose matched nodes/levels/summaries, selected leaves, exact/HNSW paths,
  widening reason and timings; eval measures leaf/node recall as well as chunk metrics.

### 4. Layers and models are one search plan

- A plan contains `(layer, scope/tree, embed-model group, filters)` scopes. Tenant trees, granted
  platform packs and future concept/summary layers are searched under one plan; per-group
  candidates fuse by RRF and rerank once; existing platform precedence/dedupe applies (tenant wins).
- Cross-layer alignment links tenant nodes/leaves to platform topic/concept nodes via
  `topic_keys`/concept metadata and summary similarity; a platform summary may add global/bridge
  context while tenant evidence has precedence. Platform packs may participate when granted, not
  only when a caller hand-names a platform store.
- Different embed models/providers stay separate vector spaces; fusion is rank-level, never raw
  cross-model distance. Authorization remains store-ID based and is enforced in SQL.

## A0 measurements

### Current layout evidence (existing harness records)

| measurement | result |
|---|---:|
| 61-chunk leaf set on ~1M global HNSW, filtered (256d) | recall@10 0.66-0.68, 78-124 ms p50, 80-82/100 short |
| same leaf set, exact via `chunks_store_idx` | recall@10 1.000, 1.9 ms p50 / 6.5 ms p95 |
| 60k-chunk leaf set, exact (256d) | recall@10 1.000, 17.3 ms p50 / 23.8 ms p95 |
| 37-chunk leaf set, forced HNSW (1024d) | recall@10 0.674, 97.8 ms p50 |
| same 37-chunk leaf set, exact (1024d) | recall@10 1.000, 1.9 ms p50 / 4.6 ms p95 |
| 7.5k-53k-chunk leaf sets, exact (1024d) | recall@10 1.000, 16-21 ms p50 |
| HotpotQA tree retrieval, beam 3 / beam 4 (50 q, 16-book root) | gold leaf selected 48/50, mean leaves used 3.08 / 4.06; tree recall@5 0.94 |

The scale harness files are `scripts/scale_harness/out/tables.md`,
`scripts/scale_harness/out/dim1024/tables.md`, and the HotpotQA tree rows
`eval/hotpotqa/results/2026-12-14/tree-beam{3,4}-retrieval.jsonl`.

### New spike: global node-summary selection vs greedy routing

`scripts/tree_spike/route_experiment.py` embeds the 60-question ERB weak subset (284 gold
documents) with bge-m3, builds semantic and source-type hierarchies at several leaf sizes, and
compares greedy level routing with global leaf/multi-level summary selection. The metric is
upper-bound document recall if all documents in a selected leaf were searched, plus the fraction
of questions whose every gold document's leaf was selected. Embeddings are cached under `/tmp` and
never committed; the JSON result is aggregate only.

The spike ran on 60 weak-category questions / 284 documents (all 8 trees, k = 3/5/10/20).
Full aggregate JSON: `scripts/tree_spike/results-2026-12-15.json` (no embeddings, no text).
The two 8-document-leaf trees are representative:

| tree (8 docs/leaf) | method | leaves selected | doc recall | all-gold coverage |
|---|---|---:|---:|---:|
| semantic | greedy profile, beam 3 (`min_score` 0.35) | 6.0 | 0.904 | 0.800 |
| semantic | global leaf summaries, k=3 | 3.0 | 0.895 | 0.717 |
| semantic | global leaf summaries, k=5 | 5.0 | 0.950 | 0.883 |
| semantic | greedy profile, beam 5 | 10.0 | 0.959 | 0.900 |
| semantic | global leaf summaries, k=10 | 10.0 | 0.981 | 0.933 |
| semantic | greedy profile, beam 10 | 19.9 | 0.996 | 0.967 |
| source_type | greedy profile, beam 3 | 6.0 | 0.614 | 0.233 |
| source_type | global leaf summaries, k=3 | 3.0 | 0.749 | 0.400 |
| source_type | global leaf summaries, k=5 | 5.0 | 0.859 | 0.650 |
| source_type | greedy profile, beam 5 | 10.0 | 0.831 | 0.517 |
| source_type | global leaf summaries, k=10 | 10.0 | 0.973 | 0.883 |
| source_type | greedy profile, beam 10 | 20.0 | 0.982 | 0.933 |

Key findings:

1. **Global leaf-summary selection gets the same or better routing recall with roughly half the
   leaves.** Greedy with `min_score=0.35` selected ~2×beam leaves (6 for beam 3, 10 for beam 5)
   on these embeddings; comparing at equal leaves (5 vs 10; 10 vs 20) is the fair comparison. On
   source_type-8, global summaries at k=5 beat greedy beam 5 (0.859/0.650 vs 0.831/0.517) with
   half the leaves; semantically clustered leaves at k=5 reach 0.950/0.883 vs greedy's 0.959/0.900
   with 10 leaves. The planner must budget leaves explicitly, not inherit the beam expansion.
2. **Semantic clustering beats source-type grouping as the hierarchy.** Under greedy routing,
   semantic-8 recall is 0.904/0.800 at beam 3 vs 0.614/0.233 for source_type-8; the source-type
   router is a weak top level (generic descriptions, cross-source questions). Global search
   narrows the gap but semantic-8 still leads at k=3/5 (0.895/0.950 vs 0.749/0.859).
3. **Multiple summary vectors per node are the strongest representation tested.** Average across
   all 8 trees at k=10: multi-summary 0.980 doc / 0.923 all-gold; mean vector 0.967/0.885;
   profile 0.933/0.804; short description 0.879/0.694; extractive text 0.886/0.713. At k=5:
   multi-summary 0.897/0.733 vs mean 0.860/0.663. Multiple passages (HiRAG-style summary units)
   outperform one mean/profile vector; a single vector dilutes a heterogeneous store.
4. **Leaf-level summary scoring, not ancestor-score propagation, should select leaves.** Folding
   every node's score into all descendant leaves (`global-all-summaries`) drops average k=10 to
   0.864/0.673, because a broad router hit boosts unrelated leaves. Keep router/ancestor summaries
   for global/bridge context and for widening when leaf confidence is low, not as the primary leaf
   score. This is a refinement of the HiRAG adaptation: local retrieval selects evidence; global
   summaries supply context.
5. **Text summaries need work; the spike's title/extractive text was weak.** The extractive
   snippet proxy (no LLM) scored below mean and multi-summary vectors. A2 must measure actual LLM
   summaries against these baselines; the index must support text passages for context even when
   vector summaries select leaves.
6. **Small leaves sharpen routing but reduce all-gold coverage at a fixed top-k.** At leaf_docs=4,
   global multi-summary k=10 on semantic-4 reached 0.962 doc / 0.917 all-gold; source_type-4
   0.935/0.750. The planner needs adaptive leaf count (more leaves for multi-document questions)
   rather than one fixed k.

Limits of this spike: 284 documents/60 questions, upper-bound document recall if all documents in
a selected leaf were searched (no chunk retrieval), no Laya, and extractive rather than LLM
summaries. The clustering used only document embeddings (no gold IDs); gold IDs were used only to
score. Actual chunk retrieval and layer/model fusion remain A3/A4/A5 gates.

## Alternatives considered

- **Per-leaf physical HNSW / partitioned vector tables (keep/expand V2/V3).** Not chosen first:
  exact scan of bounded leaves already returns 1.0 recall at 2-17 ms p50 for normal leaf budgets,
  and a node-summary index is tiny. Reconsider a physical per-leaf/partition index if A5 shows a
  leaf budget or fan-out where exact scan latency misses the bar (for example, large legacy leaves
  over ~100k chunks, or hundreds of selected leaves per query).
- **Keep greedy top-down routing and only improve descriptions.** Rejected as the primary design:
  the planner cannot recover if an ancestor's child ranking omits the right branch, has no
  cross-level global hit, and has a single global beam budget across the whole level. Better
  descriptions help every method but do not fix the search shape.
- **Flat all-leaf exact search (no hierarchy).** Rejected: it discards the small-store semantic
  structure, makes every query scan the whole corpus, and removes the parent summaries that give
  global/bridge context. It may remain a ceiling control in evals, not the design.

## Unit gates after A0

- A1 (node-summary table/lifecycle) starts after this ADR; acceptance: summaries searchable per
  authorized node across levels, invalidated/rebuilt atomically, cache/version safe.
- A2 (semantic hierarchy builder) acceptance: deterministic/resumable tree over a real corpus,
  bounded leaves, generated summaries measured against title-only and mean baselines.
- A3 (multi-level search) acceptance: leaf-scoped exact path; global node-summary selection plus
  adaptive widening; bridge/ancestor context; metrics beat the greedy A0 baseline on leaf/doc
  recall and stay within latency budget.
- A4 (layered/multi-model plan) acceptance: tenant + granted platform + multiple model groups
  under one plan with RRF/rerank and existing precedence, no authorization leak.
- A5 (scale validation) acceptance: 1M-chunk synthetic and full ERB-size tree builds; recall,
  p50/p95, index build/storage recorded; physical-index fallback only if exact misses its bar.

## Schema and integration sketch (for A1/A3)

- **New node-summary table** (migration after 0030; never edit shipped migrations):
  `store_summaries(id uuid pk, store_id uuid not null references stores(id) on delete cascade,
  kind text not null, ord int not null, text text not null, embedding vector(1024) not null,
  embed_model text not null, source_digest bytea not null, created_at/updated_at, unique
  (store_id, kind, ord))`. Indexes: btree on `store_id`; optional HNSW on `embedding`; optional
  GIN on text if summary lexical search is measured useful. Authorization is the same authorized
  store set as chunk search, enforced in SQL via the store/tenant ownership predicates.
- **Summary lifecycle:** writes go through the store's resolved embed provider/model; a replace
  writes the new passages and source digest atomically. Summary text/provenance is generated by
  the A2 builder or backfill; a summary write must invalidate any cached summary tier. The
  existing `Tree` cache/`store_generations` watches `stores` only, so either summary search reads
  the table directly (small N) or the generation mechanism is extended; reembed/rebuild includes
  summaries.
- **Leaf-scoped exact chunk search:** `search_groups_ef` currently selects one path for the whole
  model-group leaf set from the summed chunk count (`src/search.rs:239-244,535-554`). The plan-
  aware version splits each model group's selected leaves into exact buckets whose chunk sum is
  within the exact-scan budget, runs the existing exact SQL/text path per bucket, and merges the
  dense lists before RRF/rerank; leaves over budget use the existing HNSW path (or a later
  per-leaf physical index). This reuses `db::search` SQL and fill/rerank logic; timings/plan expose
  which buckets took exact vs HNSW.
- **Multi-level query planner:** reuse `Readable`, `Targets`, `ModelGroup`, `Tree`, `route_with_budget`
  and `Precedence`. Compile one plan from targets/layers/models; search node summaries per plan
  scope, derive candidate leaves (leaf hits plus descendants of router hits, with adaptive
  sibling/parent expansion), run leaf-scoped chunk search, then existing fusion/rerank/precedence.
  Add additive response fields for matched nodes/summaries, bridge context, widened reason and
  leaf-set search path; keep existing `routing`/`ModelTimings` fields compatible.
- **Hierarchy builder (A2):** run deterministic spherical/GMM clustering on document/chunk
  embeddings, enforce leaf token/chunk budgets, recurse on leaf summaries with a fanout/depth stop
  rule, generate node summaries (LLM or extractive fallback), and materialize a new tree under
  the same tenant (new root or new store versions), then atomically switch/reindex. Reuse
  `src/ingest.rs` chunk/embed paths, `src/reembed.rs` job/staging patterns and
  `src/db/stores.rs` rollup invariants. Moving existing documents is forbidden by trigger; a
  rebuild creates new leaves/documents or uses the existing reembed-copy staging pattern.

## Full-corpus sizing check

The ERB full corpus is 511,962 documents / ~2.46B characters / ~688M tokens. At the default
384-token chunk target (48 overlap) that is roughly 2M chunks. With the existing ~1M-token leaf
budget, ~2,600 chunks per leaf, that is ~690 leaves (the recorded estimate is ~688); three summary
passages per leaf plus routers gives ~2,200 node-summary vectors. Selecting 10 leaves searches
~26k chunks; the scale harness measured 20k-50k-chunk exact scans at 9.2-17.3 ms p50 (256d) and
5-25k sets at ~16-21 ms p50 (1024d), recall 1.0. A 2,200-vector node-summary exact scan is two
orders of magnitude smaller than those chunk sets. Even 20 selected leaves (~52k chunks) was
17-32 ms p50 exact. The proposed layout therefore does not require a global filtered HNSW at
ERB scale; the remaining hard problem is **which** leaves/summaries to select, which A0 measures.
