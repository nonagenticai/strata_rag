# Tree architecture spike (A0)

`route_experiment.py` is a throwaway-quality prototype for deciding the hierarchical store layout
and search strategy before product changes. It:

1. Reads the 60 weak-category EnterpriseRAG-Bench questions and their 284 gold documents.
2. Embeds documents and questions with the estate bge-m3 provider (cached under `/tmp`, never
   committed).
3. Builds semantic and source-type hierarchies at several leaf sizes.
4. Compares greedy level-by-level routing (the shipped shape) with global leaf and multi-level
   node-summary selection, plus summary representations (mean, description/title, profile,
   multi-summary centroids, extractive summary).

Metrics are aggregate and text-free: upper-bound document recall if every document in a selected
leaf were searched, all-gold coverage, leaf recall, and leaves selected. `test_route_experiment.py`
covers the pure routing/tree logic.

```bash
uv run --with numpy --with httpx --with pyarrow \
  python scripts/tree_spike/route_experiment.py --out /tmp/strata-tree-spike/results.json
uv run --with numpy --with httpx --with pyarrow \
  python -m unittest scripts/tree_spike/test_route_experiment.py -v
```

The results used in `docs/architecture/tree-store-layout.md` are committed as
`results-2026-12-15.json` (no embeddings, no answer text).
