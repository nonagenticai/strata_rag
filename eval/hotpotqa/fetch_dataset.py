"""Build the benchmark question files from HF ``hotpotqa/hotpot_qa`` (streamed).

Two modes:

* **KAG mode** (``--n`` omitted) builds ``data/n50.jsonl``: the 50 HotpotQA rows KAG's promoted
  baseline was scored on. The question set is defined by KAG's per-row evidence file
  (``data/kag_n50_20260902.jsonl``, copied from kag
  ``eval/baselines_evidence/n50-20260902-RUN35268554903.scores.jsonl``): its 50 distinct
  ``example_id`` values. KAG's ``load_hotpotqa(limit=50)`` took them, in order, from HF
  ``hotpotqa/hotpot_qa`` config ``distractor`` split ``validation``.

* **Decision-set mode** (``--n`` given) builds a larger set by POSITION in the same split:
  ``--offset`` rows are skipped, then ``--n`` rows are taken, and any id in ``--exclude``
  (default ``data/n50.jsonl``, so the two sets are disjoint by construction) is skipped first.
  n=50 cannot resolve a four-question answer arm (the measured run-to-run noise is one
  question), so an arm that lands in the 3–5 net-win band is escalated here.

The split is STREAMED (``streaming=True``) and iteration stops as soon as the wanted rows are
seen, so the full HotpotQA dump is never downloaded. The output holds the raw rows (id, question,
answer, type, level, context, supporting_facts) in dataset order.

Run (one-off; ``datasets`` is only in the ``fetch`` extra)::

    uv run --extra fetch python fetch_dataset.py
    uv run --extra fetch python fetch_dataset.py --n 150 --offset 50 --out data/n150.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
KAG_ROWS = DATA / "kag_n50_20260902.jsonl"
OUT = DATA / "n50.jsonl"
KEEP = ("id", "question", "answer", "type", "level", "context", "supporting_facts")
# KAG took the first 50 usable rows; a generous cap stops a wrong id set from streaming forever.
MAX_SCAN = 2000


def kag_example_ids(path: Path = KAG_ROWS) -> set[str]:
    with path.open(encoding="utf-8") as fh:
        return {json.loads(line)["example_id"] for line in fh if line.strip()}


def question_ids(path: Path) -> set[str]:
    """Ids of a question file, whichever key its rows carry.

    ``data/n50.jsonl`` holds raw dataset rows under ``id``; KAG's evidence file uses
    ``example_id``. ``--exclude`` must read either, because the default is n50.jsonl.
    """
    ids: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            value = row.get("example_id") or row.get("id")
            if not value:
                raise ValueError(f"{path}: a row carries neither example_id nor id")
            ids.add(value)
    return ids


def keep_fields(raw: dict[str, Any]) -> dict[str, Any]:
    """One dataset row reduced to the fields every consumer reads."""
    return {k: raw[k] for k in KEEP}


def select_positional(
    rows: Any,
    *,
    n: int,
    offset: int = 0,
    exclude: frozenset[str] | set[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Take ``n`` rows at positions ``[offset, offset+n)`` of the usable stream.

    "Usable" excludes any row whose id is in ``exclude``, so ``offset`` counts positions in the
    set that actually remains — the decision set is disjoint from n50 by construction, and its
    start does not drift with how many of the first rows were already used.

    Pure and stream-shaped (``rows`` is any iterable of raw dataset dicts) so the selection is
    testable without the dataset. Stops pulling as soon as ``n`` rows are collected; returns
    fewer only when the stream ends first.
    """
    picked: list[dict[str, Any]] = []
    pos = -1
    for raw in rows:
        row = keep_fields(raw)
        if row["id"] in exclude:
            continue
        pos += 1
        if pos < offset:
            continue
        picked.append(row)
        if len(picked) == n:
            break
    return picked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a HotpotQA question file (streamed)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--n",
        type=int,
        default=None,
        help="decision-set size: take rows by position instead of KAG's 50 ids",
    )
    ap.add_argument("--offset", type=int, default=0, help="usable rows to skip (--n mode)")
    ap.add_argument(
        "--exclude",
        type=Path,
        default=None,
        help="a question file whose ids must not be repeated (default: data/n50.jsonl)",
    )
    args = ap.parse_args(argv)
    if args.n is not None and args.n < 1:
        print("--n must be positive", file=sys.stderr)
        return 2
    if args.offset < 0:
        print("--offset must not be negative", file=sys.stderr)
        return 2

    from datasets import load_dataset  # pyright: ignore[reportMissingImports]

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.n is not None:
        exclude_path = args.exclude or OUT
        exclude = question_ids(exclude_path) if exclude_path.exists() else set()
        rows = select_positional(ds, n=args.n, offset=args.offset, exclude=exclude)
        if len(rows) != args.n:
            print(
                f"wanted {args.n} rows at offset {args.offset}, got {len(rows)} "
                f"(excluded {len(exclude)} ids from {exclude_path})",
                file=sys.stderr,
            )
            return 1
        if {r["id"] for r in rows} & exclude:
            print("selected rows collide with the excluded set", file=sys.stderr)
            return 1
        with args.out.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"wrote {len(rows)} rows to {args.out} "
            f"(positions {args.offset}..{args.offset + args.n - 1}, {len(exclude)} ids excluded)"
        )
        return 0

    wanted = kag_example_ids()
    if len(wanted) != 50:
        print(f"expected 50 KAG example ids, found {len(wanted)}", file=sys.stderr)
        return 2

    rows = []
    scanned = 0
    for raw in ds:
        scanned += 1
        row = dict(raw)
        if row["id"] in wanted:
            rows.append({k: row[k] for k in KEEP})
        if len(rows) == len(wanted) or scanned >= MAX_SCAN:
            break

    got = {r["id"] for r in rows}
    if got != wanted:
        print(
            f"id set mismatch after scanning {scanned} rows: missing={sorted(wanted - got)}",
            file=sys.stderr,
        )
        return 1
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {args.out} (scanned {scanned} rows of the split)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
