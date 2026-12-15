# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "httpx>=0.27", "pyarrow>=18"]
# ///
"""A0 prototype: compare greedy top-down tree routing with global node-summary search.

Reads the ERB weak-category subset (60 questions / 284 gold documents), embeds the documents and
questions with the estate bge-m3 provider, builds semantic and source-type hierarchies at several
leaf sizes, and measures whether each routing method selects the leaves that hold a question's
gold documents.

This is an architecture spike, not product code. Embeddings are cached outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUESTIONS = ROOT / "eval/enterpriserag/data/questions.jsonl"
DEFAULT_PARQUET = Path.home() / "data/erb/test.parquet"
DEFAULT_EMBED_URL = os.environ.get("STRATA_SPIKE_EMBED_URL", "http://mlx-api-text:9131/v1/embeddings")
DEFAULT_MODEL = os.environ.get("STRATA_SPIKE_EMBED_MODEL", "BAAI/bge-m3")
DEFAULT_MIN_SCORE = 0.35


@dataclass
class Doc:
    dsid: str
    source_type: str
    title: str
    text: str


@dataclass
class Node:
    id: str
    name: str
    kind: str  # root | router | leaf
    parent: str | None = None
    children: list[str] = field(default_factory=list)
    docs: list[int] = field(default_factory=list)  # descendant doc indices
    level: int = 0


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def embed_texts(texts: list[str], url: str, model: str, batch: int, timeout: float) -> np.ndarray:
    """Embed texts in order, preserving input order."""
    out: list[list[float]] = []
    with httpx.Client(timeout=timeout) as client:
        for start in range(0, len(texts), batch):
            chunk = texts[start : start + batch]
            for attempt in range(4):
                try:
                    r = client.post(
                        url,
                        json={
                            "model": model,
                            "input": chunk,
                            "dimensions": 1024,
                            "encoding_format": "float",
                        },
                    )
                    r.raise_for_status()
                    data = sorted(r.json()["data"], key=lambda x: x["index"])
                    if len(data) != len(chunk):
                        raise RuntimeError(f"got {len(data)} vectors for {len(chunk)} inputs")
                    out.extend(item["embedding"] for item in data)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    print(f"embed attempt {attempt + 1} failed: {e}; retrying", file=sys.stderr)
                    time.sleep(2 + attempt * 3)
            print(f"  embedded {min(start + batch, len(texts))}/{len(texts)}", file=sys.stderr)
    return unit(np.asarray(out, dtype=np.float32))


def cached_embed(
    cache: Path,
    key: str,
    texts: list[str],
    url: str,
    model: str,
    batch: int,
    timeout: float,
) -> np.ndarray:
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        json.dumps({"model": model, "texts": texts}, ensure_ascii=False).encode()
    ).hexdigest()[:16]
    path = cache / f"{key}-{digest}.npz"
    if path.exists():
        return np.load(path)["v"]
    v = embed_texts(texts, url, model, batch, timeout)
    np.savez(path, v=v)
    return v


def load_docs(parquet: Path, wanted: set[str]) -> dict[str, Doc]:
    found: dict[str, Doc] = {}
    pf = pq.ParquetFile(str(parquet))
    for b in pf.iter_batches(batch_size=4096, columns=["doc_id", "source_type", "title", "content"]):
        d = b.to_pydict()
        for i, dsid in enumerate(d["doc_id"]):
            s = str(dsid)
            if s in wanted and s not in found:
                found[s] = Doc(
                    dsid=s,
                    source_type=str(d["source_type"][i] or "unknown"),
                    title=str(d["title"][i] or ""),
                    text=str(d["content"][i] or ""),
                )
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"missing {len(missing)} documents from {parquet}")
    return found


def spherical_kmeans(vecs: np.ndarray, k: int, seed: int = 7, iters: int = 20) -> list[np.ndarray]:
    """Deterministic spherical k-means returning a list of index arrays."""
    n = len(vecs)
    if k <= 1 or n <= 1:
        return [np.arange(n)]
    k = min(k, n)
    rng = random.Random(seed)
    centers = [vecs[rng.randrange(n)].copy()]
    while len(centers) < k:
        sim = np.max(np.stack([vecs @ c for c in centers], axis=0), axis=0)
        centers.append(vecs[int(np.argmin(sim))].copy())
    c = unit(np.stack(centers))
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        sims = vecs @ c.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            m = labels == j
            if m.any():
                c[j] = unit(vecs[m].mean(axis=0))
    return [np.where(labels == j)[0] for j in range(k) if (labels == j).any()]


def make_leaf_groups(doc_vecs: np.ndarray, indices: list[int], target: int) -> list[list[int]]:
    k = max(1, math.ceil(len(indices) / target))
    return [
        [indices[i] for i in part] for part in spherical_kmeans(doc_vecs[indices], k)
    ]


def build_tree(
    shape: str,
    docs: list[Doc],
    doc_vecs: np.ndarray,
    leaf_docs: int,
    fanout: int,
) -> tuple[dict[str, Node], str]:
    nodes: dict[str, Node] = {"root": Node("root", "root", "root")}
    if shape == "source_type":
        groups: list[tuple[str, list[int]]] = []
        by_src: dict[str, list[int]] = {}
        for i, d in enumerate(docs):
            by_src.setdefault(d.source_type, []).append(i)
        for src in sorted(by_src):
            groups.append((src, by_src[src]))
    else:
        groups = []
        top_k = max(1, math.ceil(len(docs) / (leaf_docs * fanout)))
        for gi, part in enumerate(spherical_kmeans(doc_vecs, top_k)):
            groups.append((f"topic-{gi}", [int(i) for i in part]))

    for gi, (gname, gdocs) in enumerate(groups):
        gid = f"g{gi}"
        nodes[gid] = Node(gid, gname, "router", parent="root", docs=list(gdocs), level=1)
        nodes["root"].children.append(gid)
        for li, ldocs in enumerate(make_leaf_groups(doc_vecs, gdocs, leaf_docs)):
            lid = f"l{gi}_{li}"
            nodes[lid] = Node(lid, f"{gname}-leaf-{li}", "leaf", parent=gid, docs=list(ldocs), level=2)
            nodes[gid].children.append(lid)
    return nodes, "root"


def descendants(nodes: dict[str, Node], nid: str) -> list[str]:
    out: list[str] = []
    stack = [nid]
    while stack:
        cur = stack.pop()
        if nodes[cur].kind == "leaf":
            out.append(cur)
        stack.extend(nodes[cur].children)
    return out


def route_greedy(
    nodes: dict[str, Node],
    root: str,
    q: np.ndarray,
    vectors: dict[str, np.ndarray],
    beam: int,
    min_score: float,
) -> list[str]:
    """Current routing shape: per level, score children of the frontier, take global beam."""
    frontier = [root]
    leaves: list[str] = []
    while frontier:
        child_ids: list[str] = []
        for nid in frontier:
            child_ids.extend(nodes[nid].children)
        if not child_ids:
            break
        scored = [(float(q @ vectors[c]), c) for c in child_ids]
        scored.sort(key=lambda x: (-x[0], nodes[x[1]].name))
        selected = [
            cid
            for i, (score, cid) in enumerate(scored)
            if i < beam or score >= min_score
        ][: beam * 2]
        next_frontier: list[str] = []
        leaves.extend(nodes[c].id for c in selected if nodes[c].kind == "leaf")
        next_frontier.extend(c for c in selected if nodes[c].kind == "router")
        frontier = next_frontier
    return leaves


def build_representations(
    nodes: dict[str, Node],
    doc_vecs: np.ndarray,
    desc_vecs: dict[str, np.ndarray],
    multi_k: int,
    alpha: float = 0.7,
) -> dict[str, dict[str, np.ndarray | list[np.ndarray]]]:
    """Per-node vectors for the representations under test."""
    reps: dict[str, dict[str, np.ndarray | list[np.ndarray]]] = {}
    for nid, node in nodes.items():
        if not node.docs:
            continue
        vs = doc_vecs[node.docs]
        mean = unit(vs.mean(axis=0))
        desc = desc_vecs[nid]
        profile = unit(alpha * desc + (1 - alpha) * mean)
        k = min(multi_k, len(node.docs))
        summaries = [unit(vs[idx].mean(axis=0)) for idx in spherical_kmeans(vs, k, seed=13)]
        reps[nid] = {
            "mean": mean,
            "desc": desc,
            "profile": profile,
            "summaries": summaries,
        }
    return reps


def select_global(
    nodes: dict[str, Node],
    q: np.ndarray,
    reps: dict[str, dict[str, np.ndarray | list[np.ndarray]]],
    vector_kind: str,
    k_leaves: int,
    multilevel: bool,
    multi_k: int,
) -> list[str]:
    """Rank leaves by node-summary cosine. multilevel folds ancestor summary scores into leaves."""
    leaf_scores: dict[str, float] = {}
    nodes_to_score = [n for n in nodes.values() if n.docs and n.kind != "root"]
    if not multilevel:
        nodes_to_score = [n for n in nodes_to_score if n.kind == "leaf"]
    for node in nodes_to_score:
        r = reps[node.id]
        if vector_kind == "summaries":
            vals = r["summaries"]
            assert isinstance(vals, list)
            s = max(float(q @ v) for v in vals[:multi_k])
        else:
            v = r[vector_kind]
            assert isinstance(v, np.ndarray)
            s = float(q @ v)
        for lid in descendants(nodes, node.id):
            if s > leaf_scores.get(lid, -1e9):
                leaf_scores[lid] = s
    ranked = sorted(leaf_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [lid for lid, _ in ranked[:k_leaves]]


def evaluate(
    nodes: dict[str, Node],
    chosen: list[str],
    gold_doc_ids: list[str],
    doc_index: dict[str, int],
) -> tuple[float, float, float]:
    """doc recall (by leaf), all-gold coverage, unique gold-leaf recall."""
    selected = set(chosen)
    gold_docs = [d for d in gold_doc_ids if d in doc_index]
    if not gold_docs:
        return 0.0, 0.0, 0.0
    leaf_of: dict[int, str] = {}
    for nid, node in nodes.items():
        if node.kind == "leaf":
            for i in node.docs:
                leaf_of[i] = nid
    gold_leaves = {leaf_of[doc_index[d]] for d in gold_docs}
    got_docs = sum(1 for d in gold_docs if leaf_of[doc_index[d]] in selected)
    got_leaves = len(gold_leaves & selected)
    return got_docs / len(gold_docs), float(got_leaves == len(gold_leaves)), got_leaves / len(gold_leaves)


def node_texts(shape: str, node: Node, docs: list[Doc]) -> tuple[str, str]:
    """(description, extractive summary) for one node."""
    if shape == "source_type" and node.level == 1:
        return f"{node.name} source documents", f"{node.name} source documents"
    titles: list[str] = []
    seen: set[str] = set()
    for i in node.docs:
        t = " ".join(docs[i].title.split())
        if t and t not in seen:
            seen.add(t)
            titles.append(t[:90])
        if len(titles) >= 8:
            break
    if shape == "source_type":
        group = docs[node.docs[0]].source_type
        desc = f"{group} documents: " + "; ".join(titles[:6])
    else:
        desc = f"{node.name}: " + "; ".join(titles[:8])
    snippets = []
    for i in node.docs[: min(4, len(node.docs))]:
        body = " ".join(docs[i].text.split())[:260]
        snippets.append(f"{docs[i].title}. {body}")
    extract = f"{node.name}: " + " ".join(snippets)
    return desc[:500], extract[:1500]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/strata-tree-spike"))
    ap.add_argument("--embed-url", default=DEFAULT_EMBED_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--leaf-sizes", default="4,8,16,32")
    ap.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    leaf_sizes = [int(x) for x in args.leaf_sizes.split(",") if x.strip()]
    all_q = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    weak = [q for q in all_q if q["question_type"] in ("completeness", "project_related")]
    wanted = {d for q in weak for d in (q.get("expected_doc_ids") or [])}
    print(f"weak questions={len(weak)} docs={len(wanted)}", file=sys.stderr)
    doc_by_id = load_docs(args.parquet, wanted)
    docs = [doc_by_id[d] for d in sorted(wanted)]
    doc_index = {d.dsid: i for i, d in enumerate(docs)}

    doc_texts = [f"{d.title}\n\n{d.text[:30000]}" for d in docs]
    doc_vecs = cached_embed(
        args.cache_dir, "docs", doc_texts, args.embed_url, args.model, args.batch, args.timeout
    )
    q_texts = [q["question"] for q in weak]
    q_vecs = cached_embed(
        args.cache_dir, "questions", q_texts, args.embed_url, args.model, args.batch, args.timeout
    )
    print(f"doc_vecs={doc_vecs.shape} q_vecs={q_vecs.shape}", file=sys.stderr)

    trees = {}
    for shape in ("semantic", "source_type"):
        for leaf_docs in leaf_sizes:
            nodes, root = build_tree(shape, docs, doc_vecs, leaf_docs=leaf_docs, fanout=6)
            desc_ids: list[str] = []
            desc_texts: list[str] = []
            extract_texts: list[str] = []
            for nid, node in nodes.items():
                if node.kind == "root" or not node.docs:
                    continue
                desc, extract = node_texts(shape, node, docs)
                desc_ids.append(nid)
                desc_texts.append(desc)
                extract_texts.append(extract)
            desc_vec = cached_embed(
                args.cache_dir,
                f"desc-{shape}-{leaf_docs}",
                desc_texts,
                args.embed_url,
                args.model,
                args.batch,
                args.timeout,
            )
            extract_vec = cached_embed(
                args.cache_dir,
                f"extract-{shape}-{leaf_docs}",
                extract_texts,
                args.embed_url,
                args.model,
                args.batch,
                args.timeout,
            )
            desc_map = {nid: desc_vec[i] for i, nid in enumerate(desc_ids)}
            extract_map = {nid: extract_vec[i] for i, nid in enumerate(desc_ids)}
            trees[(shape, leaf_docs)] = (nodes, root, desc_map, extract_map)
            print(
                f"tree {shape} leaf_docs={leaf_docs}: nodes={len(nodes)} "
                f"leaves={sum(n.kind == 'leaf' for n in nodes.values())}",
                file=sys.stderr,
            )

    results: dict = {"n_questions": len(weak), "n_docs": len(docs), "trees": {}, "methods": {}}

    for (shape, leaf_docs), (nodes, root, desc_map, extract_map) in trees.items():
        tkey = f"{shape}-{leaf_docs}"
        results["trees"][tkey] = {
            "nodes": len(nodes),
            "leaves": sum(1 for n in nodes.values() if n.kind == "leaf"),
        }
        reps = build_representations(nodes, doc_vecs, desc_map, multi_k=3)
        reps_extract = build_representations(nodes, doc_vecs, extract_map, multi_k=3)
        for nid in reps:
            reps_extract[nid]["extract"] = extract_map[nid]
            reps_extract[nid]["desc"] = desc_map[nid]
            reps_extract[nid]["mean"] = reps[nid]["mean"]
            reps_extract[nid]["summaries"] = reps[nid]["summaries"]

        profile_vecs = {n: r["profile"] for n, r in reps.items()}
        desc_vecs_map = {n: r["desc"] for n, r in reps.items()}
        for k in (3, 5, 10, 20):
            methods = [
                (f"greedy-profile-beam{k}", lambda q, k=k: route_greedy(nodes, root, q, profile_vecs, k, args.min_score)),
                (f"greedy-desc-beam{k}", lambda q, k=k: route_greedy(nodes, root, q, desc_vecs_map, k, args.min_score)),
                (f"global-leaf-mean-k{k}", lambda q, k=k: select_global(nodes, q, reps, "mean", k, False, 3)),
                (f"global-leaf-desc-k{k}", lambda q, k=k: select_global(nodes, q, reps, "desc", k, False, 3)),
                (f"global-leaf-profile-k{k}", lambda q, k=k: select_global(nodes, q, reps, "profile", k, False, 3)),
                (f"global-leaf-summaries-k{k}", lambda q, k=k: select_global(nodes, q, reps, "summaries", k, False, 3)),
                (f"global-leaf-extract-k{k}", lambda q, k=k: select_global(nodes, q, reps_extract, "extract", k, False, 3)),
                (f"global-all-desc-k{k}", lambda q, k=k: select_global(nodes, q, reps, "desc", k, True, 3)),
                (f"global-all-profile-k{k}", lambda q, k=k: select_global(nodes, q, reps, "profile", k, True, 3)),
                (f"global-all-summaries-k{k}", lambda q, k=k: select_global(nodes, q, reps, "summaries", k, True, 3)),
                (f"global-all-extract-k{k}", lambda q, k=k: select_global(nodes, q, reps_extract, "extract", k, True, 3)),
            ]
            for name, method in methods:
                doc_recalls, all_gold, leaf_recalls, selected_counts = [], [], [], []
                for qi, q in enumerate(weak):
                    chosen = method(q_vecs[qi])
                    selected_counts.append(len(chosen))
                    dr, ag, lr = evaluate(nodes, chosen, q.get("expected_doc_ids") or [], doc_index)
                    doc_recalls.append(dr)
                    all_gold.append(ag)
                    leaf_recalls.append(lr)
                results["methods"][f"{tkey}|{name}"] = {
                    "tree": tkey,
                    "method": name,
                    "k": k,
                    "doc_recall": round(float(np.mean(doc_recalls)), 4),
                    "all_gold": round(float(np.mean(all_gold)), 4),
                    "leaf_recall": round(float(np.mean(leaf_recalls)), 4),
                    "mean_leaves_selected": round(float(np.mean(selected_counts)), 2),
                }

    print("\n## route experiment results\n")
    print("tree | method | k | doc_recall | all_gold | leaf_recall | leaves_selected")
    print("---|---|---:|---:|---:|---:|---:")
    for r in sorted(results["methods"].values(), key=lambda r: (r["tree"], r["method"])):
        print(
            f"{r['tree']} | {r['method']} | {r['k']} | {r['doc_recall']:.3f} | "
            f"{r['all_gold']:.3f} | {r['leaf_recall']:.3f} | {r['mean_leaves_selected']}"
        )

    if args.out:
        args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
