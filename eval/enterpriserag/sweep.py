"""Retrieval-only sweep over an existing benchmark store (no ingest, no generation).

Queries ``POST /api/query`` for a question subset and reports document recall (all / at rank
cutoffs), invalid extra documents (expected ids not returned), result counts, route leaves and
latency. The store is assumed to already hold the corpus (for example the full ERB tree created by
``run.py --ingest-only --tree``); nothing is created or deleted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from constants import QUESTIONS_FILE
from questions import Question, load_questions
from strata_client import ROUTE_MODES, DocIndex, map_results_to_dsids

# Small, deterministic iteration sets derived from the committed 2026-12-17 phase-2 records.
# `knownfail30` names semantic/basic questions where the 2026-12-17 phase-2 partial full-corpus
# record (`results/2026-12-17-phase2/full-500-partial-201`, image `sha-18635a2`) retrieved zero
# gold documents (12 basic + 13 semantic) plus five passing controls; it is the fast loop for a
# retrieval change.
KNOWNFAIL_IDS = (
    # 12 basic zero-gold rows of the 2026-12-17 phase-2 201-row record
    "qst_0002",
    "qst_0021",
    "qst_0032",
    "qst_0038",
    "qst_0041",
    "qst_0043",
    "qst_0050",
    "qst_0056",
    "qst_0058",
    "qst_0061",
    "qst_0064",
    "qst_0068",
    # 13 semantic zero-gold rows of the same record
    "qst_0178",
    "qst_0180",
    "qst_0181",
    "qst_0182",
    "qst_0183",
    "qst_0184",
    "qst_0185",
    "qst_0186",
    "qst_0187",
    "qst_0188",
    "qst_0189",
    "qst_0190",
    "qst_0191",
    # five passing controls (full gold recall on the same record)
    "qst_0001",
    "qst_0003",
    "qst_0005",
    "qst_0006",
    "qst_0007",
)

MISS60_IDS = (
    "qst_0004",
    "qst_0016",
    "qst_0017",
    "qst_0030",
    "qst_0031",
    "qst_0039",
    "qst_0041",
    "qst_0043",
    "qst_0047",
    "qst_0049",
    "qst_0050",
    "qst_0054",
    "qst_0058",
    "qst_0061",
    "qst_0064",
    "qst_0065",
    "qst_0074",
    "qst_0075",
    "qst_0078",
    "qst_0082",
    "qst_0178",
    "qst_0181",
    "qst_0182",
    "qst_0184",
    "qst_0185",
    "qst_0186",
    "qst_0187",
    "qst_0188",
    "qst_0190",
    "qst_0191",
    "qst_0197",
    "qst_0198",
    "qst_0199",
    "qst_0201",
    "qst_0202",
    "qst_0204",
    "qst_0205",
    "qst_0206",
    "qst_0207",
    "qst_0209",
    "qst_0210",
    "qst_0212",
    "qst_0357",
    "qst_0374",
    "qst_0367",
    "qst_0354",
    "qst_0358",
    "qst_0343",
    "qst_0355",
    "qst_0361",
    "qst_0437",
    "qst_0444",
    "qst_0448",
    "qst_0450",
    "qst_0301",
    "qst_0303",
    "qst_0430",
    "qst_0412",
    "qst_0385",
    "qst_0454",
)


DEV100_COUNTS = {
    "semantic": 40,
    "basic": 30,
    "intra_document_reasoning": 8,
    "project_related": 5,
    "constrained": 4,
    "conflicting_info": 3,
    "completeness": 2,
    "miscellaneous": 2,
    "high_level": 2,
    "info_not_found": 4,
}

STRATIFIED60_COUNTS = {
    "basic": 13,
    "semantic": 10,
    "intra_document_reasoning": 5,
    "project_related": 5,
    "constrained": 5,
    "conflicting_info": 4,
    "completeness": 5,
    "miscellaneous": 5,
    "high_level": 4,
    "info_not_found": 4,
}


def _stratified(questions: list[Question], counts: dict[str, int]) -> list[Question]:
    by_type: dict[str, list[Question]] = defaultdict(list)
    for q in questions:
        by_type[q.question_type].append(q)
    picked: list[Question] = []
    for qtype, n in counts.items():
        bucket = by_type.get(qtype, [])
        if not bucket:
            continue
        step = max(1, len(bucket) // n)
        picked.extend(bucket[::step][:n])
    return sorted(picked, key=lambda q: q.question_id)


def select_questions(questions: list[Question], subset: str, limit: int) -> list[Question]:
    if subset == "weak60":
        return [q for q in questions if q.question_type in {"completeness", "project_related"}]
    if subset == "knownfail30":
        wanted = set(KNOWNFAIL_IDS)
        return [q for q in questions if q.question_id in wanted]
    if subset == "miss60":
        wanted = set(MISS60_IDS)
        return [q for q in questions if q.question_id in wanted]
    if subset == "stratified60":
        return _stratified(questions, STRATIFIED60_COUNTS)
    if subset == "dev100":
        return _stratified(questions, DEV100_COUNTS)
    selected = list(questions)
    if limit > 0:
        selected = selected[:limit]
    return selected


def load_index(path: Path | None) -> DocIndex:
    index = DocIndex()
    if path is None or not path.is_file():
        return index
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            index.add(str(rec.get("document_id") or ""), str(rec.get("dsid") or ""), "existing")
    return index


def body_for(args: argparse.Namespace, question: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "query": question,
        "top_k": args.top_k,
        "route_mode": args.route_mode,
        "root_id": args.root_id,
    }
    for key, value in (
        ("max_leaves", args.max_leaves),
        ("beam", args.beam),
        ("min_score", args.min_score),
        ("min_rerank_score", args.min_rerank_score),
        ("max_chunks_per_document", args.max_chunks_per_document),
        ("rerank_candidates", args.rerank_candidates),
        ("candidate_pool", args.candidate_pool),
        ("ef_search", args.ef_search),
        ("exact_scan_max_chunks", args.exact_scan_max_chunks),
    ):
        if value is not None:
            body[key] = value
    if args.expand:
        body["expand"] = True
    if args.llm_rerank:
        body["llm_rerank"] = True
    if args.research:
        body["research"] = True
    if args.graph:
        body["graph"] = True
    return body


def row_for(
    q: Question, resp: dict[str, Any], index: DocIndex, latency_ms: float, error: str | None
) -> dict[str, Any]:
    results = list(resp.get("results") or [])
    docs = map_results_to_dsids(results, index, q.expected_doc_ids)
    gold = set(q.expected_doc_ids)
    hits = [d for d in docs if d in gold]
    n_gold = len(gold)
    # Per-document best rerank score, aligned with `docs` order, for offline cutoff calibration.
    scores: dict[str, float] = {}
    for r in results:
        sid = r.get("source_id")
        rerank = (r.get("scores") or {}).get("rerank")
        if isinstance(sid, str) and isinstance(rerank, (int, float)):
            scores[sid] = max(scores.get(sid, float("-inf")), float(rerank))
    doc_rerank = [round(scores[d], 4) if d in scores else None for d in docs]
    gold_flags = [d in gold for d in docs]
    timing = resp.get("timings_ms") or {}
    routing = resp.get("routing") or {}
    row: dict[str, Any] = {
        "question_id": q.question_id,
        "question_type": q.question_type,
        "source_types": list(q.source_types),
        "n_gold": n_gold,
        "n_results": len(results),
        "n_documents": len(docs),
        "n_gold_retrieved": len(hits),
        "doc_recall": (len(hits) / n_gold) if n_gold else None,
        "invalid_extra_docs": (len(docs) - len(hits)) if n_gold else None,
        "latency_ms": latency_ms,
        "route_ms": timing.get("route"),
        "search_ms": timing.get("search"),
        "rerank_ms": timing.get("rerank"),
        "leaves_used": len(routing.get("leaves") or []),
        "doc_rerank": doc_rerank,
        "doc_gold": gold_flags,
        "error": error,
    }
    for k in (1, 5, 10, 20, 30, 50):
        row[f"doc_recall_at_{k}"] = (
            (sum(1 for d in docs[:k] if d in gold) / n_gold) if n_gold else None
        )
    return row


async def run(args: argparse.Namespace) -> dict[str, Any]:
    questions = select_questions(load_questions(args.questions), args.subset, args.limit)
    index = load_index(args.checkpoint)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    done: set[str] = set()
    if args.resume and res_path.is_file():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["question_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    headers = {"X-Tenant-Id": args.tenant}
    if args.token:
        headers["Authorization"] = f"Bearer {args.token}"
    sem = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient(timeout=args.timeout) as client:

        async def one(q: Question) -> dict[str, Any] | None:
            if q.question_id in done:
                return None
            async with sem:
                started = time.perf_counter()
                error = None
                resp: dict[str, Any] = {}
                try:
                    r = await client.post(
                        f"{args.base_url}/api/query",
                        headers=headers,
                        json=body_for(args, q.question),
                    )
                    if r.status_code != 200:
                        error = f"HTTP {r.status_code}: {r.text[:200]}"
                    else:
                        resp = r.json()
                except Exception as e:
                    error = f"{type(e).__name__}: {e}"[:300]
                latency_ms = (time.perf_counter() - started) * 1000.0
                return row_for(q, resp, index, latency_ms, error)

        tasks = [one(q) for q in questions]
        with res_path.open("a", encoding="utf-8") as fh:
            for coro in asyncio.as_completed(tasks):
                row = await coro
                if row is None:
                    continue
                fh.write(json.dumps(row) + "\n")
                fh.flush()

    rows = [json.loads(line) for line in res_path.read_text(encoding="utf-8").splitlines()]
    return summarize(rows, questions, args, out_dir)


def summarize(
    rows: list[dict[str, Any]], questions: list[Question], args: argparse.Namespace, out_dir: Path
) -> dict[str, Any]:
    wanted = {q.question_id for q in questions}
    rows = [r for r in rows if r["question_id"] in wanted]
    ok = [r for r in rows if not r.get("error")]
    gold_rows = [r for r in ok if r.get("n_gold")]

    def mean(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [r[key] for r in items if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else None

    by_type: dict[str, dict[str, Any]] = {}
    for qtype in sorted({r["question_type"] for r in rows}):
        sub = [r for r in rows if r["question_type"] == qtype and not r.get("error")]
        sub_gold = [r for r in sub if r.get("n_gold")]
        by_type[qtype] = {
            "n": len(sub),
            "doc_recall": mean(sub_gold, "doc_recall"),
            "doc_recall_at_10": mean(sub_gold, "doc_recall_at_10"),
            "invalid_extra_docs": mean(sub_gold, "invalid_extra_docs"),
            "n_documents": mean(sub, "n_documents"),
        }
    lat = [r["latency_ms"] for r in ok]
    summary: dict[str, Any] = {
        "config": {
            "route_mode": args.route_mode,
            "top_k": args.top_k,
            "expand": args.expand,
            "llm_rerank": args.llm_rerank,
            "graph": args.graph,
            "max_leaves": args.max_leaves,
            "max_chunks_per_document": args.max_chunks_per_document,
            "rerank_candidates": args.rerank_candidates,
            "min_rerank_score": args.min_rerank_score,
            "candidate_pool": args.candidate_pool,
            "ef_search": args.ef_search,
            "exact_scan_max_chunks": args.exact_scan_max_chunks,
            "subset": args.subset,
        },
        "n": len(rows),
        "n_gold": len(gold_rows),
        "n_errors": len(rows) - len(ok),
        "doc_recall": mean(gold_rows, "doc_recall"),
        "doc_recall_at_10": mean(gold_rows, "doc_recall_at_10"),
        "doc_recall_at_20": mean(gold_rows, "doc_recall_at_20"),
        "doc_recall_at_50": mean(gold_rows, "doc_recall_at_50"),
        "invalid_extra_docs": mean(gold_rows, "invalid_extra_docs"),
        "n_documents": mean(ok, "n_documents"),
        "latency_p50_ms": round(statistics.median(lat), 1) if lat else None,
        "latency_p95_ms": round(statistics.quantiles(lat, n=20)[18], 1) if len(lat) >= 20 else None,
        "by_type": by_type,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_type"}, indent=2))
    return summary


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8092")
    ap.add_argument("--tenant", default=os.environ.get("STRATA_TENANT_ID"))
    ap.add_argument("--token", default=None)
    ap.add_argument("--root-id", required=True)
    ap.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--subset",
        choices=("all", "stratified60", "weak60", "knownfail30", "dev100", "miss60"),
        default="all",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--route-mode", choices=(*ROUTE_MODES, "flat"), default="flat")
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--max-leaves", type=int, default=None)
    ap.add_argument("--beam", type=int, default=None)
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument(
        "--min-rerank-score",
        type=float,
        default=None,
        help="drop results whose rerank score is below this value (0..1; server default 0)",
    )
    ap.add_argument("--max-chunks-per-document", type=int, default=1)
    ap.add_argument("--rerank-candidates", type=int, default=None)
    ap.add_argument("--candidate-pool", type=int, default=None)
    ap.add_argument("--ef-search", type=int, default=None)
    ap.add_argument("--exact-scan-max-chunks", type=int, default=None)
    ap.add_argument("--expand", action="store_true")
    ap.add_argument("--llm-rerank", action="store_true")
    ap.add_argument("--research", action="store_true")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    asyncio.run(run(parse(argv)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
