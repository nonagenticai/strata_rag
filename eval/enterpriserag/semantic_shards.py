"""Cluster an ERB corpus into a semantic leaf manifest for ``run.py --tree --leaf-manifest``.

Reads the corpus (any layout ``corpus.py`` supports), embeds each document's title (or a short
content prefix when it has no title) with an OpenAI-dialect embeddings endpoint, runs spherical
k-means, splits clusters over the per-leaf token budget, groups the leaves into a small number of
router groups, and writes one JSONL row per document: ``{dsid, router, leaf}``.

    uv run --with numpy --with httpx --with pyarrow \
      python semantic_shards.py --corpus ~/data/erb/test.parquet \
      --embed-url http://127.0.0.1:18011/v1 --model BAAI/bge-m3 \
      --out runs/semantic-manifest.jsonl

The manifest is deterministic for a given corpus and seed. It carries no document text.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np  # pyright: ignore[reportMissingImports]

from corpus import iter_corpus_specs

DEFAULT_PROFILE_CHARS = 0


def log(msg: str) -> None:
    print(f"[semantic_shards {datetime.now(UTC):%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build a semantic leaf manifest for the ERB corpus")
    ap.add_argument("--corpus", action="append", required=True, metavar="PATH_OR_GLOB")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--embed-url", required=True, help="OpenAI embeddings base URL (ending /v1)")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--n-clusters", type=int, default=960)
    ap.add_argument("--n-groups", type=int, default=8)
    ap.add_argument("--max-tokens-per-leaf", type=int, default=850_000)
    ap.add_argument("--profile-chars", type=int, default=DEFAULT_PROFILE_CHARS)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N documents only")
    return ap.parse_args(argv)


def embed_profiles(
    profiles: Sequence[str], url: str, model: str, api_key: str | None, batch: int, concurrency: int
) -> np.ndarray:
    """Unit-normalised float32 embeddings for `profiles`, in input order."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    client = httpx.Client(
        timeout=120.0, headers=headers, limits=httpx.Limits(max_connections=concurrency + 2)
    )
    out = np.zeros((len(profiles), 1024), dtype=np.float32)
    batches = [range(i, min(i + batch, len(profiles))) for i in range(0, len(profiles), batch)]
    from concurrent.futures import ThreadPoolExecutor

    def one(rng: range) -> tuple[range, np.ndarray]:
        texts = [profiles[i] for i in rng]
        last: Exception | None = None
        for attempt in range(4):
            try:
                r = client.post(
                    f"{url.rstrip('/')}/embeddings",
                    json={
                        "model": model,
                        "input": texts,
                        "dimensions": 1024,
                        "encoding_format": "float",
                        "input_type": "document",
                    },
                )
                r.raise_for_status()
                data = sorted(r.json()["data"], key=lambda d: d["index"])
                arr = np.asarray([d["embedding"] for d in data], dtype=np.float32)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                arr /= np.maximum(norms, 1e-12)
                return rng, arr
            except Exception as e:
                last = e
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"embedding batch {rng} failed: {last}")

    done = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for rng, arr in ex.map(one, batches):
            out[rng.start : rng.stop] = arr
            done += len(rng)
            if done % (batch * 200) < batch or done == len(profiles):
                log(f"embedded {done}/{len(profiles)} profiles in {time.perf_counter() - t0:.1f}s")
    client.close()
    return out


def spherical_kmeans(vecs: np.ndarray, k: int, seed: int, iters: int = 10) -> np.ndarray:
    """k unit-length centroids via spherical k-means on `vecs` (n x d), deterministic."""
    rng = np.random.default_rng(seed)
    n = len(vecs)
    k = min(k, n)
    init = rng.choice(n, size=k, replace=False)
    centroids = vecs[init].copy()
    for _ in range(iters):
        labels = nearest(vecs, centroids)
        new = np.zeros_like(centroids)
        np.add.at(new, labels, vecs)
        norms = np.linalg.norm(new, axis=1, keepdims=True)
        empty = norms[:, 0] < 1e-9
        if empty.any():
            new[empty] = vecs[rng.choice(n, size=int(empty.sum()), replace=False)]
            norms = np.linalg.norm(new, axis=1, keepdims=True)
        centroids = new / np.maximum(norms, 1e-12)
    return centroids


def nearest(vecs: np.ndarray, centroids: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """Argmax cosine label per row, matrix-multiplied in chunks (unit vectors)."""
    out = np.empty(len(vecs), dtype=np.int32)
    for i in range(0, len(vecs), chunk):
        out[i : i + chunk] = np.argmax(vecs[i : i + chunk] @ centroids.T, axis=1)
    return out


def split_oversized(
    groups: list[list[int]], vecs: np.ndarray, tokens: np.ndarray, budget: int, seed: int
) -> list[list[int]]:
    out: list[list[int]] = []
    queue = list(groups)
    while queue:
        idx = queue.pop()
        total = int(tokens[idx].sum())
        if total <= budget or len(idx) <= 1:
            out.append(idx)
            continue
        x = vecs[idx]
        centres = spherical_kmeans(x, 2, seed + len(out))
        labels = nearest(x, centres)
        left = [i for i, lab in zip(idx, labels, strict=True) if lab == 0]
        right = [i for i, lab in zip(idx, labels, strict=True) if lab != 0]
        if not left or not right:
            mid = len(idx) // 2
            left, right = idx[:mid], idx[mid:]
        queue.append(left)
        queue.append(right)
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.n_clusters < 1 or args.n_groups < 1:
        raise SystemExit("--n-clusters and --n-groups must be >= 1")
    t0 = time.perf_counter()
    dsids: list[str] = []
    profiles: list[str] = []
    lengths: list[int] = []
    for doc in iter_corpus_specs(args.corpus):
        dsids.append(doc.dsid)
        title = (doc.title or "").strip()
        if title:
            profiles.append(title[:500])
        else:
            profiles.append((doc.text or "")[: max(200, args.profile_chars)][:500] or doc.dsid)
        lengths.append(max(1, len(doc.text or "")))
        if args.limit and len(dsids) >= args.limit:
            break
    if not dsids:
        raise SystemExit("corpus yielded no documents")
    log(f"loaded {len(dsids)} profiles in {time.perf_counter() - t0:.1f}s")
    vecs = embed_profiles(
        profiles, args.embed_url, args.model, args.api_key, args.batch_size, args.concurrency
    )
    tokens = np.maximum(1, np.rint(np.asarray(lengths, dtype=np.float64) / 3.5)).astype(np.int64)
    # centroid training on a deterministic sample; assignment on all documents
    rng = np.random.default_rng(args.seed)
    sample = rng.choice(len(vecs), size=min(len(vecs), 60_000), replace=False)
    centroids = spherical_kmeans(vecs[sample], args.n_clusters, args.seed)
    labels = nearest(vecs, centroids)
    raw_groups: list[list[int]] = [[] for _ in range(len(centroids))]
    for i, lab in enumerate(labels):
        raw_groups[int(lab)].append(i)
    raw_groups = [g for g in raw_groups if g]
    log(f"assigned {len(vecs)} docs to {len(raw_groups)} clusters; splitting oversized leaves")
    leaves = split_oversized(raw_groups, vecs, tokens, args.max_tokens_per_leaf, args.seed)
    # order leaves deterministically by their smallest document index
    leaves.sort(key=lambda g: min(g))
    leaf_centroids = np.zeros((len(leaves), vecs.shape[1]), dtype=np.float32)
    for j, idx in enumerate(leaves):
        c = vecs[idx].mean(axis=0)
        c /= max(float(np.linalg.norm(c)), 1e-12)
        leaf_centroids[j] = c
    n_groups = min(args.n_groups, len(leaves))
    group_centres = spherical_kmeans(leaf_centroids, n_groups, args.seed + 1)
    leaf_group = nearest(leaf_centroids, group_centres)
    # per-group leaf numbering, sorted by leaf order
    counters = [0] * n_groups
    leaf_names: list[str] = []
    for j in range(len(leaves)):
        g = int(leaf_group[j])
        leaf_names.append(f"leaf-g{g}-{counters[g]:04d}")
        counters[g] += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for j, idx in enumerate(leaves):
            router = f"g{int(leaf_group[j])}"
            leaf = leaf_names[j]
            for i in idx:
                fh.write(
                    json.dumps(
                        {"dsid": dsids[i], "router": router, "leaf": leaf},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    summary: dict[str, Any] = {
        "n_docs": len(dsids),
        "n_leaves": len(leaves),
        "n_groups": n_groups,
        "estimated_tokens": int(tokens.sum()),
        "max_leaf_tokens": int(max(int(tokens[g].sum()) for g in leaves)),
        "mean_leaf_docs": round(len(dsids) / len(leaves), 1),
        "seconds": round(time.perf_counter() - t0, 1),
        "embed_model": args.model,
        "seed": args.seed,
        "max_tokens_per_leaf": args.max_tokens_per_leaf,
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
