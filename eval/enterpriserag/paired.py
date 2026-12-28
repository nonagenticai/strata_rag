"""Paired per-question comparison of two scored runs (``score.json`` vs ``score.json``).

Every gate in the quality campaign is a paired comparison against the v11 baseline
(``docs/design/erb-quality-plan-2.md``): the same questions, scored by the official ERB scorer,
reported as W/L/T (candidate better / worse / tie) and mean delta, overall and per dev-set bucket
(``devset.py``'s manifest).

    uv run python paired.py --candidate runs/pilot/score.json
    uv run python paired.py --candidate runs/pilot/score.json \\
        --manifest data/dev120.manifest.json --json runs/pilot/paired.json

Metrics per question, all from ERB's ``question_scores`` projection:

* ``combined`` — the leaderboard Overall Score per question: completeness when correct, else 0.
* ``correct`` — the binary answer-correctness verdict (0/1).
* ``completeness`` — ERB's ``completeness_pct`` (raw, whether or not the answer is correct).
* ``recall`` — ERB's ``document_recall_pct`` over the answer's ``document_ids``; only rows with
  gold documents carry it, so no-gold rows are excluded from the recall comparison.

``--manifest`` restricts the comparison to the manifest's questions and adds one row per bucket;
``--ids`` restricts it to an explicit id list instead (a JSON list, a JSONL file of rows with
``question_id``, or a ``questions.jsonl``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASELINE = Path("results/2026-12-26-v11/full-500/score.json")
METRICS: tuple[str, ...] = ("combined", "correct", "completeness", "recall")
_EPS = 1e-6


class PairedError(RuntimeError):
    """A score file or the id/manifest input is unusable."""


@dataclass(frozen=True)
class QuestionScore:
    question_id: str
    correct: bool
    completeness_pct: float
    recall_pct: float | None

    @property
    def combined(self) -> float:
        return self.completeness_pct if self.correct else 0.0

    def metric(self, name: str) -> float | None:
        if name == "combined":
            return self.combined
        if name == "correct":
            return 1.0 if self.correct else 0.0
        if name == "completeness":
            return self.completeness_pct
        if name == "recall":
            return self.recall_pct
        raise PairedError(f"unknown metric {name!r}")


def load_scores(path: Path) -> dict[str, QuestionScore]:
    if not path.is_file():
        raise PairedError(f"{path} does not exist")
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("question_scores") or []
    out: dict[str, QuestionScore] = {}
    for row in rows:
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid:
            continue
        correct = row.get("answer_correct")
        completeness = row.get("completeness_pct")
        if not isinstance(correct, bool) or not isinstance(completeness, int | float):
            raise PairedError(f"{path}: {qid} lacks answer_correct/completeness_pct")
        recall = row.get("document_recall_pct")
        out[qid] = QuestionScore(
            question_id=qid,
            correct=correct,
            completeness_pct=float(completeness),
            recall_pct=float(recall) if isinstance(recall, int | float) else None,
        )
    if not out:
        raise PairedError(f"{path} has no question_scores")
    return out


def load_manifest(path: Path) -> tuple[list[str], dict[str, str]]:
    """The manifest's question ids (in bucket order) and each id's bucket."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    buckets = raw.get("buckets")
    if not isinstance(buckets, dict) or not buckets:
        raise PairedError(f"{path}: manifest has no buckets")
    ids: list[str] = []
    bucket_of: dict[str, str] = {}
    for name, info in buckets.items():
        for qid in info.get("question_ids") or []:
            ids.append(qid)
            bucket_of[qid] = name
    return ids, bucket_of


def load_ids(path: Path) -> list[str]:
    """Question ids from a JSON list, a JSONL file of rows, or a questions.jsonl."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise PairedError(f"{path} is empty")
    if text.startswith("["):
        raw = json.loads(text)
        if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
            raise PairedError(f"{path}: expected a JSON list of question ids")
        return raw
    ids: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row.get("question_id") if isinstance(row, dict) else row
        if not isinstance(qid, str):
            raise PairedError(f"{path}: line without a question_id")
        ids.append(qid)
    return ids


def compare_metric(
    baseline: Mapping[str, QuestionScore],
    candidate: Mapping[str, QuestionScore],
    ids: list[str],
    metric: str,
) -> dict[str, Any]:
    """Paired W/L/T + mean delta over the ids where both runs carry the metric."""
    wins = losses = ties = 0
    base_vals: list[float] = []
    cand_vals: list[float] = []
    deltas: list[float] = []
    for qid in ids:
        b = baseline[qid].metric(metric)
        c = candidate[qid].metric(metric)
        if b is None or c is None:
            continue
        base_vals.append(b)
        cand_vals.append(c)
        d = c - b
        deltas.append(d)
        if d > _EPS:
            wins += 1
        elif d < -_EPS:
            losses += 1
        else:
            ties += 1
    n = len(deltas)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "baseline_mean": round(sum(base_vals) / n, 4),
        "candidate_mean": round(sum(cand_vals) / n, 4),
        "delta": round(sum(cand_vals) / n - sum(base_vals) / n, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_delta": round(sum(deltas) / n, 4),
    }


def compare(
    baseline: Mapping[str, QuestionScore],
    candidate: Mapping[str, QuestionScore],
    *,
    ids: list[str] | None = None,
    bucket_of: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if ids is None:
        common = [q for q in baseline if q in candidate]
    else:
        common = [q for q in ids if q in baseline and q in candidate]
    missing_baseline = [q for q in (ids or []) if q not in baseline]
    missing_candidate = [q for q in (ids or []) if q not in candidate]
    overall = {m: compare_metric(baseline, candidate, common, m) for m in METRICS}
    report: dict[str, Any] = {
        "n_common": len(common),
        "missing_baseline": missing_baseline,
        "missing_candidate": missing_candidate,
        "overall": overall,
    }
    if bucket_of:
        by_bucket: dict[str, Any] = {}
        names = list(dict.fromkeys(bucket_of[q] for q in common if q in bucket_of))
        for name in names:
            b_ids = [q for q in common if bucket_of.get(q) == name]
            by_bucket[name] = {
                "n_common": len(b_ids),
                **{m: compare_metric(baseline, candidate, b_ids, m) for m in METRICS},
            }
        report["buckets"] = by_bucket
    return report


def _fmt_metric(name: str, row: Mapping[str, Any]) -> str:
    if not row or row.get("n", 0) == 0:
        return f"  {name:13s} (no comparable rows)"
    return (
        f"  {name:13s} n={row['n']:3d}  base={row['baseline_mean']:8.2f}  "
        f"cand={row['candidate_mean']:8.2f}  delta={row['delta']:+7.2f}  "
        f"W/L/T={row['wins']}/{row['losses']}/{row['ties']}"
    )


def format_report(report: Mapping[str, Any]) -> str:
    lines = [f"paired rows: {report['n_common']}"]
    if report["missing_baseline"]:
        lines.append(f"  missing from baseline: {len(report['missing_baseline'])}")
    if report["missing_candidate"]:
        lines.append(f"  missing from candidate: {len(report['missing_candidate'])}")
    lines.append("overall:")
    for m in METRICS:
        lines.append(_fmt_metric(m, report["overall"][m]))
    for name, bucket in (report.get("buckets") or {}).items():
        lines.append(f"bucket {name} (n={bucket['n_common']}):")
        for m in METRICS:
            lines.append(_fmt_metric(m, bucket[m]))
    return "\n".join(lines)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paired W/L/T comparison of two scored runs")
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None, help="dev-set manifest with buckets")
    ap.add_argument("--ids", type=Path, default=None, help="restrict to these question ids")
    ap.add_argument("--json", type=Path, default=None, help="write the full report as JSON")
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        baseline = load_scores(args.baseline)
        candidate = load_scores(args.candidate)
        ids: list[str] | None = None
        bucket_of: dict[str, str] | None = None
        if args.manifest is not None:
            ids, bucket_of = load_manifest(args.manifest)
        if args.ids is not None:
            ids = load_ids(args.ids)
        report = compare(baseline, candidate, ids=ids, bucket_of=bucket_of)
    except (PairedError, OSError, json.JSONDecodeError) as e:
        print(f"paired: {e}", file=sys.stderr)
        return 1
    print(format_report(report))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
