"""Positive / negative controls on ERB's official judge, before any score is trusted.

    uv run python judge_controls.py --erb-repo ~/src/EnterpriseRAG-Bench --out runs/controls.json

Every control goes through ERB's own ``metrics_based_eval`` subprocess (via ``score.score_run``)
on a generated answers file, with no question text or judge reasoning written to the output:

* ``positive`` - ANSWER is each question's own gold answer.        bound: >= n-2 correct
* ``negative`` - ANSWER is the NEXT question's gold answer.        bound: <=  2 correct
* ``citation_only`` - ANSWER is the bare marker ``[1]``.           bound: ==  0 correct

``--repeat`` scores the positive arm a second time and reports per-question agreement (the
judge-drift control). Exit status 3 when positive or negative misses its bound: the instrument
is broken and no run judged with it means anything. An unscored control counts against the bound.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import score
from constants import QUESTIONS_FILE
from questions import Question, load_questions

CITATION_ONLY = "[1]"


def select_questions(questions: Sequence[Question], limit: int) -> list[Question]:
    """Deterministic evenly spaced selection of questions that have gold documents."""
    with_docs = [q for q in questions if q.has_gold_docs]
    if limit <= 0 or limit >= len(with_docs):
        return with_docs
    step = len(with_docs) / limit
    return [with_docs[int(i * step)] for i in range(limit)]


def control_answers(questions: Sequence[Question]) -> dict[str, list[dict[str, Any]]]:
    golds = [q.gold_answer for q in questions]
    n = len(golds)
    rows: dict[str, list[dict[str, Any]]] = {
        "positive": [],
        "negative": [],
        "citation_only": [],
    }
    for i, q in enumerate(questions):
        rows["positive"].append(
            {
                "question_id": q.question_id,
                "answer": q.gold_answer,
                "document_ids": list(q.expected_doc_ids),
            }
        )
        rows["negative"].append(
            {
                "question_id": q.question_id,
                "answer": golds[(i + 1) % n],
                "document_ids": [],
            }
        )
        rows["citation_only"].append(
            {"question_id": q.question_id, "answer": CITATION_ONLY, "document_ids": []}
        )
    return rows


def bounds(n: int) -> dict[str, tuple[str, int]]:
    """(comparison, threshold) on the number judged correct. n=20 gives 18 / 2 / 0."""
    return {"positive": (">=", max(n - 2, 0)), "negative": ("<=", 2), "citation_only": ("<=", 0)}


def summarize_controls(
    scores_by_kind: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    n = max((len(v) for v in scores_by_kind.values()), default=0)
    out: dict[str, dict[str, Any]] = {}
    for kind, (op, thr) in bounds(n).items():
        rows = scores_by_kind.get(kind, [])
        correct = sum(1 for r in rows if r.get("answer_correct") is True)
        unscored = sum(1 for r in rows if not isinstance(r.get("answer_correct"), bool))
        passed = correct >= thr if op == ">=" else correct + unscored <= thr
        out[kind] = {
            "n": len(rows),
            "correct": correct,
            "unscored": unscored,
            "bound": f"{op} {thr}",
            "passed": passed,
        }
    return out


def repeat_agreement(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-question agreement between two judge passes of the same answers."""
    b = {str(r.get("question_id")): r for r in second}
    pairs = [(r, b[str(r["question_id"])]) for r in first if str(r.get("question_id")) in b]
    if not pairs:
        return {"n": 0, "agree_correct": None, "mean_abs_completeness_delta": None}
    agree = sum(
        1
        for a, c in pairs
        if isinstance(a.get("answer_correct"), bool)
        and a.get("answer_correct") == c.get("answer_correct")
    )
    deltas: list[float] = []
    for a, c in pairs:
        ca, cc = a.get("completeness_pct"), c.get("completeness_pct")
        if isinstance(ca, int | float) and isinstance(cc, int | float):
            deltas.append(abs(float(ca) - float(cc)))
    return {
        "n": len(pairs),
        "agree_correct": agree / len(pairs),
        "mean_abs_completeness_delta": (sum(deltas) / len(deltas)) if deltas else None,
    }


ScoreFn = Callable[..., dict[str, Any]]


def run_controls(
    *,
    erb_repo: Path,
    questions_file: Path,
    out: Path,
    limit: int = 20,
    repeat: bool = False,
    score_fn: ScoreFn = score.score_run,
) -> dict[str, Any]:
    questions = select_questions(load_questions(questions_file), limit)
    if not questions:
        raise score.ScoreError("no questions with gold documents to build controls from")
    out.mkdir(parents=True, exist_ok=True)
    answers_by_kind = control_answers(questions)
    scores_by_kind: dict[str, list[dict[str, Any]]] = {}
    for kind, rows in answers_by_kind.items():
        ans_path = out / f"answers-{kind}.jsonl"
        ans_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        summary = score_fn(
            erb_repo=erb_repo,
            answers_file=ans_path,
            questions_file=questions_file,
            out_dir=out / kind,
            no_correction=True,
            skip_citation_stripping=True,
        )
        scores_by_kind[kind] = list(summary.get("question_scores") or [])
        print(f"[controls] {kind} done", file=sys.stderr, flush=True)
    result: dict[str, Any] = {
        "at": datetime.now(UTC).isoformat(),
        "erb_repo": str(erb_repo),
        "questions_file": str(questions_file),
        "n_questions": len(questions),
        "summary": summarize_controls(scores_by_kind),
        "items": [
            {
                "control": kind,
                "question_id": r.get("question_id"),
                "answer_correct": r.get("answer_correct"),
                "completeness_pct": r.get("completeness_pct"),
            }
            for kind, rows in scores_by_kind.items()
            for r in rows
        ],
    }
    if repeat:
        repeat_ans = out / "answers-positive-repeat.jsonl"
        repeat_ans.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in answers_by_kind["positive"]),
            encoding="utf-8",
        )
        second = score_fn(
            erb_repo=erb_repo,
            answers_file=repeat_ans,
            questions_file=questions_file,
            out_dir=out / "positive-repeat",
            no_correction=True,
            skip_citation_stripping=True,
        )
        result["repeat"] = repeat_agreement(
            scores_by_kind["positive"], list(second.get("question_scores") or [])
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "controls.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ERB judge positive/negative controls")
    ap.add_argument(
        "--erb-repo",
        type=Path,
        required=True,
        help="path to a pinned EnterpriseRAG-Bench checkout",
    )
    ap.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    ap.add_argument("--out", type=Path, default=Path("runs/controls"))
    ap.add_argument("--limit", type=int, default=20, help="questions per control arm")
    ap.add_argument(
        "--repeat",
        action="store_true",
        help="score the positive arm twice and report per-question agreement",
    )
    args = ap.parse_args(argv)
    if args.limit < 1:
        ap.error("--limit must be >= 1")
    try:
        result = run_controls(
            erb_repo=args.erb_repo,
            questions_file=args.questions,
            out=args.out,
            limit=args.limit,
            repeat=args.repeat,
        )
    except score.ScoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result["summary"], indent=2))
    s = result["summary"]
    if not (s["positive"]["passed"] and s["negative"]["passed"]):
        print("JUDGE CONTROLS FAILED: the instrument is broken", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
