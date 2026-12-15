"""judge_controls.py: answer generation, bounds, pass/fail and repeat-agreement (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import judge_controls
from constants import QUESTIONS_FILE
from questions import Question, load_questions


def _questions(n: int = 3) -> list[Question]:
    return [q for q in load_questions(QUESTIONS_FILE) if q.has_gold_docs][:n]


def test_select_questions_is_deterministic_and_prefers_gold_doc_questions() -> None:
    all_q = load_questions(QUESTIONS_FILE)
    picked = judge_controls.select_questions(all_q, 20)
    assert len(picked) == 20
    assert all(q.has_gold_docs for q in picked)
    assert picked == judge_controls.select_questions(all_q, 20)
    assert len({q.question_id for q in picked}) == 20


def test_control_answers_shapes() -> None:
    qs = _questions(3)
    answers = judge_controls.control_answers(qs)
    assert set(answers) == {"positive", "negative", "citation_only"}
    assert [r["answer"] for r in answers["positive"]] == [q.gold_answer for q in qs]
    assert [r["document_ids"] for r in answers["positive"]] == [
        list(q.expected_doc_ids) for q in qs
    ]
    # negative rotates the gold answers by one question
    assert [r["answer"] for r in answers["negative"]] == [
        qs[1].gold_answer,
        qs[2].gold_answer,
        qs[0].gold_answer,
    ]
    assert all(r["answer"] == "[1]" for r in answers["citation_only"])
    assert all(r["document_ids"] == [] for r in answers["citation_only"])


def test_summarize_controls_bounds_and_unscored_count_against() -> None:
    ok = judge_controls.summarize_controls(
        {
            "positive": [{"answer_correct": True}] * 19 + [{"answer_correct": False}],
            "negative": [{"answer_correct": True}] * 2 + [{"answer_correct": False}] * 18,
            "citation_only": [{"answer_correct": False}] * 20,
        }
    )
    assert ok["positive"] == {
        "n": 20,
        "correct": 19,
        "unscored": 0,
        "bound": ">= 18",
        "passed": True,
    }
    assert ok["negative"]["passed"] is True
    assert ok["citation_only"]["passed"] is True

    # an unscored row (judge failure) fails the citation-only bound
    bad = judge_controls.summarize_controls(
        {
            "positive": [{"answer_correct": True}] * 20,
            "negative": [{"answer_correct": False}] * 20,
            "citation_only": [{"answer_correct": False}] * 19 + [{"completeness_pct": 0.0}],
        }
    )
    assert bad["citation_only"]["unscored"] == 1
    assert bad["citation_only"]["passed"] is False


def test_repeat_agreement_counts_verdict_and_completeness_delta() -> None:
    first = [
        {"question_id": "qst_0001", "answer_correct": True, "completeness_pct": 100.0},
        {"question_id": "qst_0002", "answer_correct": False, "completeness_pct": 50.0},
    ]
    second = [
        {"question_id": "qst_0001", "answer_correct": True, "completeness_pct": 90.0},
        {"question_id": "qst_0002", "answer_correct": True, "completeness_pct": 50.0},
    ]
    out = judge_controls.repeat_agreement(first, second)
    assert out["n"] == 2
    assert out["agree_correct"] == 0.5
    assert out["mean_abs_completeness_delta"] == 5.0


def test_run_controls_writes_answers_controls_json_and_repeat(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def fake_score_fn(**kw: Any) -> dict[str, Any]:
        calls.append(kw)
        rows = [
            json.loads(line)
            for line in Path(kw["answers_file"]).read_text().splitlines()
            if line.strip()
        ]
        kind = Path(kw["out_dir"]).name
        is_positive = kind.startswith("positive")
        scores = []
        for r in rows:
            if is_positive:
                scores.append(
                    {
                        "question_id": r["question_id"],
                        "answer_correct": True,
                        "completeness_pct": 100.0,
                    }
                )
            elif kind == "negative":
                scores.append(
                    {
                        "question_id": r["question_id"],
                        "answer_correct": False,
                        "completeness_pct": 0.0,
                    }
                )
            else:
                scores.append(
                    {
                        "question_id": r["question_id"],
                        "answer_correct": False,
                        "completeness_pct": 0.0,
                    }
                )
        return {"question_scores": scores}

    out = tmp_path / "controls"
    result = judge_controls.run_controls(
        erb_repo=tmp_path,
        questions_file=QUESTIONS_FILE,
        out=out,
        limit=4,
        repeat=True,
        score_fn=fake_score_fn,
    )
    assert len(calls) == 4  # positive, negative, citation_only, positive repeat
    assert result["summary"]["positive"]["passed"] is True
    assert result["summary"]["negative"]["passed"] is True
    assert result["summary"]["citation_only"]["passed"] is True
    assert result["repeat"]["agree_correct"] == 1.0
    saved = json.loads((out / "controls.json").read_text())
    assert saved["summary"]["positive"]["correct"] == 4
    assert "text" not in json.dumps(saved["items"])
    for kind in ("positive", "negative", "citation_only"):
        rows = [
            json.loads(line) for line in (out / f"answers-{kind}.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 4
        assert set(rows[0]) == {"question_id", "answer", "document_ids"}
