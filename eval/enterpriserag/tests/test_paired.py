"""paired.py: W/L/T, mean deltas, buckets and id/manifest loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import paired


def _score(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"question_scores": rows}))
    return path


def _row(
    qid: str,
    *,
    correct: bool,
    completeness: float,
    recall: float | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "question_id": qid,
        "answer_correct": correct,
        "completeness_pct": completeness,
    }
    if recall is not None:
        row["document_recall_pct"] = recall
    return row


def test_compare_reports_wins_losses_ties_and_delta(tmp_path: Path) -> None:
    base = {
        "qst_0001": paired.QuestionScore("qst_0001", False, 40.0, 0.0),
        "qst_0002": paired.QuestionScore("qst_0002", True, 100.0, 100.0),
        "qst_0003": paired.QuestionScore("qst_0003", True, 50.0, 100.0),
    }
    cand = {
        "qst_0001": paired.QuestionScore("qst_0001", True, 80.0, 100.0),
        "qst_0002": paired.QuestionScore("qst_0002", True, 100.0, 100.0),
        "qst_0003": paired.QuestionScore("qst_0003", False, 40.0, 100.0),
    }
    report = paired.compare(base, cand)
    comb = report["overall"]["combined"]
    assert comb["n"] == 3
    assert comb["wins"] == 1 and comb["losses"] == 1 and comb["ties"] == 1
    assert comb["baseline_mean"] == round((0 + 100 + 50) / 3, 4)
    assert comb["candidate_mean"] == round((80 + 100 + 0) / 3, 4)
    assert report["overall"]["correct"]["wins"] == 1
    assert report["overall"]["correct"]["losses"] == 1
    assert report["overall"]["completeness"]["wins"] == 1
    assert report["overall"]["completeness"]["losses"] == 1
    assert report["overall"]["recall"]["n"] == 3


def test_compare_skips_rows_without_recall(tmp_path: Path) -> None:
    base = {
        "qst_0001": paired.QuestionScore("qst_0001", True, 100.0, None),
        "qst_0002": paired.QuestionScore("qst_0002", True, 100.0, 50.0),
    }
    cand = {
        "qst_0001": paired.QuestionScore("qst_0001", True, 100.0, None),
        "qst_0002": paired.QuestionScore("qst_0002", True, 100.0, 100.0),
    }
    report = paired.compare(base, cand)
    assert report["overall"]["recall"]["n"] == 1
    assert report["overall"]["recall"]["wins"] == 1
    assert report["overall"]["combined"]["n"] == 2


def test_compare_restricts_to_ids_and_groups_by_bucket(tmp_path: Path) -> None:
    base = {
        "qst_0001": paired.QuestionScore("qst_0001", False, 10.0, 0.0),
        "qst_0002": paired.QuestionScore("qst_0002", True, 100.0, 100.0),
        "qst_0003": paired.QuestionScore("qst_0003", True, 100.0, 100.0),
    }
    cand = {
        "qst_0001": paired.QuestionScore("qst_0001", True, 60.0, 100.0),
        "qst_0002": paired.QuestionScore("qst_0002", True, 100.0, 100.0),
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "buckets": {
                    "zero_recall_wrong": {"question_ids": ["qst_0001"]},
                    "control": {"question_ids": ["qst_0002"]},
                }
            }
        )
    )
    ids, bucket_of = paired.load_manifest(manifest)
    report = paired.compare(base, cand, ids=ids, bucket_of=bucket_of)
    assert report["n_common"] == 2
    assert report["missing_candidate"] == []
    assert report["buckets"]["zero_recall_wrong"]["n_common"] == 1
    assert report["buckets"]["zero_recall_wrong"]["combined"]["wins"] == 1
    assert report["buckets"]["control"]["combined"]["ties"] == 1
    text = paired.format_report(report)
    assert "bucket zero_recall_wrong" in text
    assert "W/L/T=1/0/0" in text


def test_load_ids_accepts_list_jsonl_and_questions(tmp_path: Path) -> None:
    list_file = tmp_path / "ids.json"
    list_file.write_text('["qst_0001", "qst_0002"]')
    assert paired.load_ids(list_file) == ["qst_0001", "qst_0002"]

    jsonl = tmp_path / "rows.jsonl"
    jsonl.write_text('{"question_id": "qst_0003"}\n\n{"question_id": "qst_0004"}\n')
    assert paired.load_ids(jsonl) == ["qst_0003", "qst_0004"]

    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"question_id": "qst_0005", "question": "?"}) + "\n")
    assert paired.load_ids(questions) == ["qst_0005"]


def test_load_scores_rejects_missing_file_and_empty_scores(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(paired.PairedError, match="does not exist"):
        paired.load_scores(tmp_path / "nope.json")
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"question_scores": []}))
    with pytest.raises(paired.PairedError, match="no question_scores"):
        paired.load_scores(empty)


def test_main_writes_json_report(tmp_path: Path) -> None:
    base = _score(
        tmp_path, "base.json", [_row("qst_0001", correct=False, completeness=20.0, recall=0.0)]
    )
    cand = _score(
        tmp_path, "cand.json", [_row("qst_0001", correct=True, completeness=90.0, recall=100.0)]
    )
    out = tmp_path / "paired.json"
    rc = paired.main(["--baseline", str(base), "--candidate", str(cand), "--json", str(out)])
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["overall"]["combined"]["wins"] == 1
    assert report["overall"]["combined"]["delta"] == 90.0
