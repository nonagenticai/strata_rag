"""Freeze the fixed dev set (``data/dev120.jsonl``) from a scored full-500 run.

Every campaign experiment is judged on one fixed stratified sample of the v11 scored rows
(``docs/design/erb-quality-plan.md`` §3.1, ``docs/design/erb-quality-plan-2.md`` §3 S0): the
same 120 questions every time, drawn deterministically from the baseline's per-question buckets.
The other 380 rows are the holdout — never tuned on, used only for the final full-500 proof.

Buckets (mutually exclusive, from the baseline ``score.json`` + ``results.jsonl``):

=====================  ===========================================================  ======  ====
bucket                 definition                                                   v11     dev
=====================  ===========================================================  ======  ====
zero_recall_wrong      has gold, cited recall 0, answer wrong                        50      30
full_recall_wrong      has gold, cited recall 1.0, answer wrong                      16      16
full_incomplete        has gold, cited recall 1.0, correct, completeness < 100       45      20
partial_recall         has gold, 0 < cited recall < 1 (correct or not)              44      20
control                has gold, cited recall 1.0, correct, complete                311      20
no_gold                high_level / info_not_found (no gold documents)                30      10
zero_recall_correct    has gold, cited recall 0, answer correct                       4       4
=====================  ===========================================================  ======  ====

Sampling is deterministic: each bucket's rows are ordered by
``sha256(f"{seed}:{question_id}")`` and the first ``n`` taken (buckets smaller than ``n`` are
taken whole). The output is a ``questions.jsonl``-shaped file (so ``run.py --data`` reads it
directly) plus a manifest that records the seed, the bucket of every selected question and the
baseline's numbers for it, which ``paired.py`` uses for per-bucket deltas.

    uv run python devset.py \\
        --v11-dir results/2026-12-26-v11/full-500 \\
        --out data/dev120.jsonl --manifest data/dev120.manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from constants import DATA_DIR, QUESTIONS_FILE

DEFAULT_V11_DIR = Path("results/2026-12-26-v11/full-500")
DEFAULT_OUT = DATA_DIR / "dev120.jsonl"
DEFAULT_MANIFEST = DATA_DIR / "dev120.manifest.json"
DEFAULT_SEED = 20261227

# (bucket, requested dev rows, population in the v11 baseline)
BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("zero_recall_wrong", 30, 50),
    ("full_recall_wrong", 16, 16),
    ("full_incomplete", 20, 45),
    ("partial_recall", 20, 44),
    ("control", 20, 311),
    ("no_gold", 10, 30),
    ("zero_recall_correct", 4, 4),
)


class DevSetError(RuntimeError):
    """The baseline run is incomplete or inconsistent with the questions file."""


@dataclass(frozen=True)
class BaselineRow:
    question_id: str
    question_type: str
    n_gold: int
    doc_recall: float | None
    correct: bool
    completeness_pct: float

    @property
    def combined(self) -> float:
        return self.completeness_pct if self.correct else 0.0


def load_baseline(run_dir: Path) -> dict[str, BaselineRow]:
    """Join ``score.json`` (correctness/completeness) with ``results.jsonl`` (n_gold/recall)."""
    score_path = run_dir / "score.json"
    results_path = run_dir / "results.jsonl"
    if not score_path.is_file():
        raise DevSetError(f"{score_path} does not exist")
    if not results_path.is_file():
        raise DevSetError(f"{results_path} does not exist")
    scores = json.loads(score_path.read_text(encoding="utf-8")).get("question_scores") or []
    by_id: dict[str, dict[str, Any]] = {}
    for row in scores:
        qid = row.get("question_id")
        if isinstance(qid, str) and qid:
            by_id[qid] = row
    results: dict[str, dict[str, Any]] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row.get("question_id")
        if isinstance(qid, str) and qid:
            results[qid] = row
    out: dict[str, BaselineRow] = {}
    for qid, score in by_id.items():
        res = results.get(qid)
        if res is None:
            raise DevSetError(f"{qid}: scored but missing from results.jsonl")
        correct = score.get("answer_correct")
        completeness = score.get("completeness_pct")
        if not isinstance(correct, bool) or not isinstance(completeness, int | float):
            raise DevSetError(f"{qid}: score.json row lacks answer_correct/completeness_pct")
        n_gold = res.get("n_gold")
        if not isinstance(n_gold, int):
            raise DevSetError(f"{qid}: results.jsonl row lacks n_gold")
        recall = res.get("doc_recall")
        out[qid] = BaselineRow(
            question_id=qid,
            question_type=str(score.get("question_type") or res.get("question_type") or ""),
            n_gold=n_gold,
            doc_recall=float(recall) if isinstance(recall, int | float) else None,
            correct=correct,
            completeness_pct=float(completeness),
        )
    if not out:
        raise DevSetError(f"{score_path} has no question_scores")
    return out


def bucket_of(row: BaselineRow) -> str:
    """The one bucket a baseline row belongs to (see the module docstring)."""
    if row.n_gold == 0:
        return "no_gold"
    recall = row.doc_recall
    if recall is None:
        raise DevSetError(f"{row.question_id}: has gold but doc_recall is null")
    if recall == 0:
        return "zero_recall_correct" if row.correct else "zero_recall_wrong"
    if recall == 1.0:
        if not row.correct:
            return "full_recall_wrong"
        return "full_incomplete" if row.completeness_pct < 100 else "control"
    return "partial_recall"


def _sample_key(seed: int, question_id: str) -> str:
    return hashlib.sha256(f"{seed}:{question_id}".encode()).hexdigest()


def select(
    baseline: Mapping[str, BaselineRow],
    *,
    seed: int = DEFAULT_SEED,
    sizes: Mapping[str, int] | None = None,
) -> dict[str, list[str]]:
    """Deterministic per-bucket selection: sha256(seed:qid) order, first n."""
    wanted = {name: n for name, n, _ in BUCKETS}
    if sizes:
        wanted.update(sizes)
    by_bucket: dict[str, list[str]] = {}
    for row in baseline.values():
        by_bucket.setdefault(bucket_of(row), []).append(row.question_id)
    chosen: dict[str, list[str]] = {}
    for name, _n, _pop in BUCKETS:
        ids = sorted(by_bucket.get(name, []), key=lambda q: (_sample_key(seed, q), q))
        chosen[name] = ids[: wanted[name]]
    unknown = set(by_bucket) - {name for name, _, _ in BUCKETS}
    if unknown:
        raise DevSetError(f"unclassified baseline rows: {sorted(unknown)}")
    return chosen


def build_manifest(
    baseline: Mapping[str, BaselineRow],
    chosen: Mapping[str, list[str]],
    *,
    seed: int,
    source_run: str,
) -> dict[str, Any]:
    qids = [qid for name, _, _ in BUCKETS for qid in chosen[name]]
    if len(set(qids)) != len(qids):
        raise DevSetError("a question was selected into two buckets")
    buckets: dict[str, Any] = {}
    for name, _n, _pop in BUCKETS:
        ids = chosen[name]
        buckets[name] = {
            "requested": _n,
            "selected": len(ids),
            "question_ids": ids,
            "mean_combined": round(sum(baseline[q].combined for q in ids) / len(ids), 4)
            if ids
            else None,
            "mean_doc_recall": round(sum(baseline[q].doc_recall or 0.0 for q in ids) / len(ids), 4)
            if ids
            else None,
        }
    return {
        "version": 1,
        "source_run": source_run,
        "seed": seed,
        "size": len(qids),
        "buckets": buckets,
        "questions": {
            qid: {
                "bucket": name,
                "question_type": baseline[qid].question_type,
                "v11_correct": baseline[qid].correct,
                "v11_completeness_pct": baseline[qid].completeness_pct,
                "v11_doc_recall": baseline[qid].doc_recall,
            }
            for name, _, _ in BUCKETS
            for qid in chosen[name]
        },
    }


def write_devset(
    questions_path: Path,
    out_path: Path,
    chosen: Mapping[str, list[str]],
) -> int:
    """Write the selected question rows (original order) in questions.jsonl shape."""
    selected = {qid for ids in chosen.values() for qid in ids}
    rows: list[str] = []
    seen: set[str] = set()
    for line in questions_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row.get("question_id")
        if qid in selected:
            rows.append(json.dumps(row, ensure_ascii=False))
            seen.add(qid)
    missing = selected - seen
    if missing:
        raise DevSetError(f"{len(missing)} selected question(s) missing from {questions_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Freeze the stratified dev set from a scored run")
    ap.add_argument("--v11-dir", type=Path, default=DEFAULT_V11_DIR, help="baseline run directory")
    ap.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        baseline = load_baseline(args.v11_dir)
        chosen = select(baseline, seed=args.seed)
        manifest = build_manifest(baseline, chosen, seed=args.seed, source_run=str(args.v11_dir))
        n = write_devset(args.questions, args.out, chosen)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except DevSetError as e:
        print(f"devset: {e}", file=sys.stderr)
        return 1
    print(f"devset: {n} questions -> {args.out} (manifest {args.manifest})")
    for name, _n, _pop in BUCKETS:
        b = manifest["buckets"][name]
        print(f"  {name:22s} {b['selected']:3d}/{b['requested']:3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
