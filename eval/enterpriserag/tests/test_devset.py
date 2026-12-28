"""devset.py: bucket classification, deterministic selection, the frozen dev120 fixture."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import devset
from constants import QUESTIONS_FILE
from questions import load_questions

HERE = Path(__file__).resolve().parents[1]
DEV120 = HERE / "data" / "dev120.jsonl"
MANIFEST = HERE / "data" / "dev120.manifest.json"
V11 = HERE / "results" / "2026-12-26-v11" / "full-500"


def _row(
    qid: str,
    *,
    n_gold: int,
    recall: float | None,
    correct: bool,
    completeness: float,
) -> devset.BaselineRow:
    return devset.BaselineRow(
        question_id=qid,
        question_type="basic",
        n_gold=n_gold,
        doc_recall=recall,
        correct=correct,
        completeness_pct=completeness,
    )


def test_bucket_of_every_bucket() -> None:
    assert devset.bucket_of(_row("a", n_gold=0, recall=None, correct=False, completeness=0)) == (
        "no_gold"
    )
    assert devset.bucket_of(_row("a", n_gold=1, recall=0.0, correct=False, completeness=20)) == (
        "zero_recall_wrong"
    )
    assert devset.bucket_of(_row("a", n_gold=1, recall=0.0, correct=True, completeness=60)) == (
        "zero_recall_correct"
    )
    assert devset.bucket_of(_row("a", n_gold=1, recall=1.0, correct=False, completeness=80)) == (
        "full_recall_wrong"
    )
    assert devset.bucket_of(_row("a", n_gold=1, recall=1.0, correct=True, completeness=60)) == (
        "full_incomplete"
    )
    assert devset.bucket_of(_row("a", n_gold=1, recall=1.0, correct=True, completeness=100)) == (
        "control"
    )
    assert devset.bucket_of(_row("a", n_gold=2, recall=0.5, correct=True, completeness=100)) == (
        "partial_recall"
    )


def _baseline_dir(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    rows: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    # Two rows per bucket is enough to exercise sampling and the manifest.
    spec = [
        ("zero_recall_wrong", 1, 0.0, False, 20.0),
        ("zero_recall_wrong", 1, 0.0, False, 30.0),
        ("full_recall_wrong", 1, 1.0, False, 80.0),
        ("full_incomplete", 1, 1.0, True, 60.0),
        ("partial_recall", 2, 0.5, True, 100.0),
        ("control", 1, 1.0, True, 100.0),
        ("control", 1, 1.0, True, 100.0),
        ("no_gold", 0, None, True, 90.0),
        ("zero_recall_correct", 1, 0.0, True, 50.0),
    ]
    for i, (_bucket, n_gold, recall, correct, completeness) in enumerate(spec, 1):
        qid = f"qst_{i:04d}"
        rows.append(
            {"question_id": qid, "question_type": "basic", "n_gold": n_gold, "doc_recall": recall}
        )
        scores.append(
            {
                "question_id": qid,
                "question_type": "basic",
                "answer_correct": correct,
                "completeness_pct": completeness,
            }
        )
    (run / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (run / "score.json").write_text(json.dumps({"question_scores": scores}))
    return run


def test_load_baseline_joins_score_and_results(tmp_path: Path) -> None:
    baseline = devset.load_baseline(_baseline_dir(tmp_path))
    assert len(baseline) == 9
    assert baseline["qst_0001"].n_gold == 1 and baseline["qst_0001"].doc_recall == 0.0
    assert baseline["qst_0008"].doc_recall is None
    assert baseline["qst_0001"].combined == 0.0
    assert baseline["qst_0006"].combined == 100.0


def test_load_baseline_rejects_missing_results_row(tmp_path: Path) -> None:
    run = _baseline_dir(tmp_path)
    (run / "results.jsonl").write_text("")
    with pytest.raises(devset.DevSetError, match=r"missing from results\.jsonl"):
        devset.load_baseline(run)


def test_select_is_deterministic_and_seed_sensitive(tmp_path: Path) -> None:
    baseline = devset.load_baseline(_baseline_dir(tmp_path))
    sizes = {
        "zero_recall_wrong": 1,
        "control": 1,
        "no_gold": 1,
        "full_recall_wrong": 1,
        "full_incomplete": 1,
        "partial_recall": 1,
        "zero_recall_correct": 1,
    }
    a = devset.select(baseline, seed=7, sizes=sizes)
    # Same selection regardless of the input mapping's insertion order.
    reversed_baseline = dict(reversed(list(baseline.items())))
    b = devset.select(reversed_baseline, seed=7, sizes=sizes)
    assert a == b
    assert sum(len(v) for v in a.values()) == 7
    # A bucket smaller than its requested size is taken whole.
    assert len(a["full_incomplete"]) == 1
    # Different seeds explore the population (not guaranteed for n=1 of 2, but with the sha256
    # order over 2 rows the two seeds pick differently in practice).
    picks = {tuple(devset.select(baseline, seed=s, sizes=sizes)["control"]) for s in range(10)}
    assert len(picks) >= 2


def test_write_devset_preserves_questions_file_order_and_rows(tmp_path: Path) -> None:
    questions = tmp_path / "questions.jsonl"
    rows = [
        {
            "question_id": "qst_0002",
            "question_type": "basic",
            "source_types": [],
            "question": "second?",
            "expected_doc_ids": [],
            "gold_answer": "b",
            "answer_facts": [],
        },
        {
            "question_id": "qst_0001",
            "question_type": "basic",
            "source_types": [],
            "question": "first?",
            "expected_doc_ids": [],
            "gold_answer": "a",
            "answer_facts": [],
        },
    ]
    questions.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "dev.jsonl"
    n = devset.write_devset(questions, out, {"control": ["qst_0001", "qst_0002"]})
    assert n == 2
    written = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["question_id"] for r in written] == ["qst_0002", "qst_0001"]
    assert written[0] == rows[0]


def test_write_devset_rejects_unknown_question(tmp_path: Path) -> None:
    questions = tmp_path / "questions.jsonl"
    questions.write_text(
        json.dumps(
            {
                "question_id": "qst_0001",
                "question_type": "basic",
                "source_types": [],
                "question": "q?",
                "expected_doc_ids": [],
                "gold_answer": "a",
                "answer_facts": [],
            }
        )
        + "\n"
    )
    with pytest.raises(devset.DevSetError, match="missing from"):
        devset.write_devset(questions, tmp_path / "dev.jsonl", {"control": ["qst_9999"]})


def test_build_manifest_records_buckets_and_baseline_numbers(tmp_path: Path) -> None:
    baseline = devset.load_baseline(_baseline_dir(tmp_path))
    chosen = devset.select(baseline, seed=1)
    manifest = devset.build_manifest(baseline, chosen, seed=1, source_run="r")
    assert manifest["size"] == sum(len(v) for v in chosen.values())
    assert manifest["buckets"]["control"]["selected"] == 2
    assert manifest["buckets"]["control"]["mean_combined"] == 100.0
    assert manifest["questions"]["qst_0001"]["bucket"] == "zero_recall_wrong"
    assert manifest["questions"]["qst_0001"]["v11_doc_recall"] == 0.0


def test_committed_dev120_matches_manifest_and_v11_baseline() -> None:
    """The frozen fixture is consistent with the committed v11 run it was drawn from."""
    if not DEV120.is_file() or not MANIFEST.is_file():
        pytest.skip("dev set not generated")
    manifest = json.loads(MANIFEST.read_text())
    dev_ids = [q.question_id for q in load_questions(DEV120)]
    assert len(dev_ids) == 120
    assert manifest["size"] == 120
    selected = [qid for info in manifest["buckets"].values() for qid in info["question_ids"]]
    assert sorted(selected) == sorted(dev_ids)
    assert len(set(selected)) == 120
    # Every dev row exists in the committed 500-question fixture.
    all_ids = {q.question_id for q in load_questions(QUESTIONS_FILE)}
    assert set(dev_ids) <= all_ids
    # Re-deriving the selection from the committed v11 run reproduces the frozen file exactly.
    baseline = devset.load_baseline(V11)
    chosen = devset.select(baseline, seed=manifest["seed"])
    rebuilt = devset.build_manifest(
        baseline, chosen, seed=manifest["seed"], source_run=manifest["source_run"]
    )
    assert rebuilt["buckets"] == manifest["buckets"]
    assert rebuilt["questions"] == manifest["questions"]
