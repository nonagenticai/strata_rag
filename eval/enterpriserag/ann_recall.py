"""Does the half-precision vector table find the same documents as float32, and how fast?

    uv run python ann_recall.py --embed-url http://127.0.0.1:18080 --embed-model bge-m3 --limit 100
    uv run python ann_recall.py --vectors questions.vectors.jsonl --out recall.json

strata finds documents by an exact scan of ``chunk_vectors`` (halfvec). This compares that scan with
the same scan over ``chunks.embedding`` (float32), the source of truth, on a loaded database: the
share of the float32 top documents that the half-precision list also holds at each depth, the
largest change of a similarity, and the time of the scan for ``--together`` questions at once, as a
request with that many query forms would take. Read-only.

``--vectors`` is a JSONL file of ``{"id": ..., "vector": [...]}``. Without it the questions are
embedded through an OpenAI-compatible ``/v1/embeddings`` endpoint, which must serve the model that
embedded the corpus.

Exit status 1: an overlap is below ``--min-overlap`` or the median time is above ``--max-ms``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import httpx

from constants import QUESTIONS_FILE
from questions import load_questions
from snapshot import PgCorpus, PgCorpusError

DEPTHS = (50, 1000, 4000)
HALF = "SELECT document_id, embedding FROM chunk_vectors"
# `vector(..., false)` fetches the out-of-line vector once per row, not once per question
FLOAT = "SELECT document_id, vector(embedding, 1024, false) AS embedding FROM chunks OFFSET 0"

# One question's documents, best first, with their similarity.
Ranking = list[tuple[str, float]]


class Database(Protocol):
    def _query(self, sql: str) -> str: ...


def scan_sql(rows: str, type_: str, vectors: Sequence[Sequence[float]], depth: int) -> str:
    """One scan of ``rows`` that ranks the documents for every vector: (question, document, sim)."""
    scores = ", ".join(
        f"max(1 - (embedding <=> '{json.dumps(list(v))}'::{type_}(1024))) AS s{i}"
        for i, v in enumerate(vectors)
    )
    tops = " UNION ALL ".join(
        f"(SELECT {i} AS q, document_id, s{i} AS sim FROM scored"
        f" ORDER BY s{i} DESC, document_id LIMIT {depth})"
        for i in range(len(vectors))
    )
    return (
        f"WITH scored AS MATERIALIZED (SELECT document_id, {scores} FROM ({rows}) r"
        f" GROUP BY document_id) SELECT q, document_id, sim FROM ({tops}) t"
        " ORDER BY q, sim DESC, document_id"
    )


def settings_sql(workers: int | None) -> str:
    """The planner settings strata uses for this scan (``src/db/vectors.rs``)."""
    sql = "SET parallel_setup_cost = 0; SET parallel_tuple_cost = 0; "
    if workers is not None:
        sql += f"SET max_parallel_workers_per_gather = {workers}; "
    return sql


def ranked(db: Database, setup: str, scan: str, questions: int) -> list[Ranking]:
    out: list[Ranking] = [[] for _ in range(questions)]
    for line in db._query(f"{setup}{scan};").splitlines():
        question, document, similarity = line.split("|")
        out[int(question)].append((document, float(similarity)))
    return out


def scan_ms(db: Database, setup: str, scan: str) -> float:
    plan = db._query(f"{setup}EXPLAIN (ANALYZE, TIMING OFF, FORMAT JSON) {scan};")
    return float(json.loads(plan)[0]["Execution Time"])


def overlap(truth: Ranking, got: Ranking, depth: int) -> float:
    """The share of the first ``depth`` documents of ``truth`` among the first ``depth`` found."""
    want = {document for document, _ in truth[:depth]}
    if not want:
        return 1.0
    return len(want & {document for document, _ in got[:depth]}) / len(want)


def largest_change(truth: Ranking, got: Ranking) -> float:
    exact = dict(truth)
    return max((abs(exact[d] - sim) for d, sim in got if d in exact), default=0.0)


def measure(
    db: Database,
    vectors: Mapping[str, Sequence[float]],
    *,
    depths: Sequence[int],
    together: int,
    workers: int | None,
) -> dict[str, Any]:
    setup = settings_sql(workers)
    ids = list(vectors)
    found: dict[int, dict[str, float]] = {depth: {} for depth in depths}
    change = 0.0
    times: dict[str, list[float]] = {"half": [], "float": []}
    for start in range(0, len(ids), together):
        group = ids[start : start + together]
        batch = [vectors[i] for i in group]
        half = scan_sql(HALF, "halfvec", batch, max(depths))
        full = scan_sql(FLOAT, "vector", batch, max(depths))
        got = ranked(db, setup, half, len(group))
        truth = ranked(db, setup, full, len(group))
        # a last, smaller group would make the scan look faster than a full one
        if len(group) == together or start == 0:
            times["half"].append(scan_ms(db, setup, half))
            times["float"].append(scan_ms(db, setup, full))
        for question, exact, approximate in zip(group, truth, got, strict=True):
            change = max(change, largest_change(exact, approximate))
            for depth in depths:
                found[depth][question] = overlap(exact, approximate, depth)
        print(f"{start + len(group)}/{len(ids)} questions", file=sys.stderr, flush=True)
    return {
        "questions": len(ids),
        "together": together,
        "overlap": {
            str(depth): {
                "mean": statistics.fmean(shares.values()),
                "min": min(shares.values()),
                "worst_question": min(shares, key=lambda q: shares[q]),
            }
            for depth, shares in found.items()
        },
        "largest_similarity_change": change,
        "scan_ms": {
            name: {"median": statistics.median(ms), "max": max(ms)} for name, ms in times.items()
        },
        "database": json.loads(
            db._query(
                f"{setup}SELECT json_build_object("
                "'chunks', (SELECT count(*) FROM chunks),"
                " 'vectors', (SELECT count(*) FROM chunk_vectors),"
                " 'vector_bytes', pg_table_size('chunk_vectors'),"
                " 'shared_buffers', current_setting('shared_buffers'),"
                " 'work_mem', current_setting('work_mem'),"
                " 'workers_per_scan', current_setting('max_parallel_workers_per_gather'));"
            )
        ),
    }


def failures(report: Mapping[str, Any], min_overlap: float, max_ms: float | None) -> list[str]:
    out = [
        f"overlap at {depth} is {row['mean']:.5f}, below {min_overlap}"
        for depth, row in report["overlap"].items()
        if row["mean"] < min_overlap
    ]
    counts = report["database"]
    if counts["chunks"] != counts["vectors"]:
        out.append(f"{counts['vectors']} vectors for {counts['chunks']} chunks: backfill first")
    median = report["scan_ms"]["half"]["median"]
    if max_ms is not None and median > max_ms:
        out.append(f"the median scan took {median:.0f} ms, above {max_ms:.0f}")
    return out


def load_vectors(path: Path) -> dict[str, list[float]]:
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {str(row["id"]): row["vector"] for row in rows}


def embed(
    base_url: str, model: str, texts: Mapping[str, str], key: str | None
) -> dict[str, list[float]]:
    """The questions' vectors from an OpenAI-compatible endpoint, 32 texts per request."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    ids = list(texts)
    out: dict[str, list[float]] = {}
    with httpx.Client(base_url=base_url, headers=headers, timeout=120) as client:
        for start in range(0, len(ids), 32):
            group = ids[start : start + 32]
            response = client.post(
                "/v1/embeddings", json={"model": model, "input": [texts[i] for i in group]}
            )
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
            out.update((i, row["embedding"]) for i, row in zip(group, rows, strict=True))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--vectors", type=Path, help="JSONL of {id, vector}")
    source.add_argument("--embed-url", help="base URL; its key is read from EMBED_API_KEY")
    parser.add_argument("--embed-model", default="bge-m3")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    parser.add_argument("--limit", type=int, default=100, help="questions to compare")
    parser.add_argument("--together", type=int, default=4, help="vectors per scan")
    parser.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS))
    parser.add_argument("--workers", type=int, help="parallel workers (default: the server's)")
    parser.add_argument("--min-overlap", type=float, default=0.999)
    parser.add_argument("--max-ms", type=float, help="fail when the median scan takes longer")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pg-host", default="127.0.0.1")
    parser.add_argument("--pg-port", type=int, default=15432)
    parser.add_argument("--pg-user", default="postgres")
    parser.add_argument("--pg-database", default="postgres")
    args = parser.parse_args(argv)
    if min(args.limit, args.together, *args.depths) < 1:
        parser.error("--limit, --together and --depths must be at least 1")

    if args.vectors:
        vectors = load_vectors(args.vectors)
    else:
        questions = load_questions(args.questions)[: args.limit]
        vectors = embed(
            args.embed_url,
            args.embed_model,
            {q.question_id: q.question for q in questions},
            os.environ.get("EMBED_API_KEY"),
        )
    vectors = dict(list(vectors.items())[: args.limit])
    if not vectors:
        parser.error("no question vectors")
    db = PgCorpus(
        host=args.pg_host, port=args.pg_port, user=args.pg_user, database=args.pg_database
    )
    try:
        report = measure(
            db, vectors, depths=args.depths, together=args.together, workers=args.workers
        )
    except PgCorpusError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    failed = failures(report, args.min_overlap, args.max_ms)
    for reason in failed:
        print(f"FAIL: {reason}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
