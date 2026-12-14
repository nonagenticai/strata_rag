"""Integrity of the committed EnterpriseRAG-Bench question fixture and schema validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import constants
from fetch_questions import sha256_hex
from questions import QuestionError, load_questions, type_counts, validate_row

DATA_FILE = constants.QUESTIONS_FILE


def test_fixture_has_500_questions_with_exact_type_counts() -> None:
    rows = [json.loads(line) for line in DATA_FILE.read_text().splitlines() if line.strip()]
    assert len(rows) == constants.EXPECTED_QUESTION_COUNT == 500
    ids = [r["question_id"] for r in rows]
    assert len(set(ids)) == 500
    assert all(i == f"qst_{n:04d}" for n, i in enumerate(ids, 1))
    counts = type_counts(load_questions(DATA_FILE))
    assert dict(counts) == dict(constants.QUESTION_TYPES)
    assert dict(counts) == {
        "basic": 175,
        "semantic": 125,
        "intra_document_reasoning": 40,
        "project_related": 40,
        "constrained": 30,
        "conflicting_info": 20,
        "completeness": 20,
        "miscellaneous": 20,
        "high_level": 10,
        "info_not_found": 20,
    }


def test_fixture_sha256_matches_pinned_constant() -> None:
    digest = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
    assert digest == constants.QUESTIONS_SHA256 == sha256_hex(DATA_FILE.read_bytes())


def test_schema_and_thirty_rows_without_gold_docs() -> None:
    rows = [json.loads(line) for line in DATA_FILE.read_text().splitlines() if line.strip()]
    expected_keys = {
        "question_id",
        "question_type",
        "source_types",
        "question",
        "expected_doc_ids",
        "gold_answer",
        "answer_facts",
    }
    for r in rows:
        assert set(r) == expected_keys
        assert isinstance(r["question"], str) and r["question"]
        assert isinstance(r["gold_answer"], str) and r["gold_answer"]
        assert isinstance(r["answer_facts"], list)
        assert all(isinstance(f, str) for f in r["answer_facts"])
        assert isinstance(r["source_types"], list)
        assert all(d.startswith("dsid_") for d in r["expected_doc_ids"])
    empty = [r for r in rows if not r["expected_doc_ids"]]
    assert len(empty) == constants.EXPECTED_NO_GOLD_COUNT == 30
    assert {r["question_type"] for r in empty} == {"high_level", "info_not_found"}


def test_load_questions_preserves_order_and_optional_gold_docs() -> None:
    qs = load_questions(DATA_FILE)
    assert qs[0].question_id == "qst_0001"
    assert qs[-1].question_id == "qst_0500"
    assert any(q.has_gold_docs for q in qs)
    assert any(not q.has_gold_docs for q in qs)


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "question_id": "qst_0001",
        "question_type": "basic",
        "source_types": ["github"],
        "question": "What?",
        "expected_doc_ids": ["dsid_abc"],
        "gold_answer": "That.",
        "answer_facts": ["That"],
    }
    row.update(overrides)
    return row


def test_validation_rejects_malformed_rows() -> None:
    assert validate_row(_row()).question_id == "qst_0001"
    with pytest.raises(QuestionError, match="missing fields"):
        bad = _row()
        bad.pop("gold_answer")
        validate_row(bad)
    with pytest.raises(QuestionError, match="question_id"):
        validate_row(_row(question_id="q1"))
    with pytest.raises(QuestionError, match="dsid_"):
        validate_row(_row(expected_doc_ids=["doc-1"]))
    with pytest.raises(QuestionError, match="question_type"):
        validate_row(_row(question_type=""))
    with pytest.raises(QuestionError, match="question"):
        validate_row(_row(question="   "))


def test_load_questions_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "dup.jsonl"
    line = json.dumps(_row())
    path.write_text(line + "\n" + line + "\n")
    with pytest.raises(QuestionError, match="duplicate"):
        load_questions(path)
