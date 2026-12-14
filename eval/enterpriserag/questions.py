"""Load and validate EnterpriseRAG-Bench ``questions.jsonl`` rows.

Row schema (all 500 leaderboard rows carry the same seven fields)::

    {
      "question_id": "qst_0001",
      "question_type": "basic",
      "source_types": ["github"],
      "question": "...",
      "expected_doc_ids": ["dsid_<hex>"],
      "gold_answer": "...",
      "answer_facts": ["...", "must not ..."]
    }

``expected_doc_ids`` is empty for the 30 high_level / info_not_found questions: their
``gold_answer``/``answer_facts`` describe an abstention or caveated answer instead of a document.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from constants import QUESTIONS_FILE

_REQUIRED_KEYS = frozenset(
    {
        "question_id",
        "question_type",
        "source_types",
        "question",
        "expected_doc_ids",
        "gold_answer",
        "answer_facts",
    }
)
_QID = re.compile(r"^qst_\d{4}$")
_DSID = re.compile(r"^dsid_[0-9a-f]+$")


class QuestionError(ValueError):
    """A questions file row is malformed or repeated."""


@dataclass(frozen=True)
class Question:
    question_id: str
    question_type: str
    source_types: tuple[str, ...]
    question: str
    expected_doc_ids: tuple[str, ...]
    gold_answer: str
    answer_facts: tuple[str, ...]

    @property
    def has_gold_docs(self) -> bool:
        return bool(self.expected_doc_ids)


def _string_list(row: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = row.get(key)
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise QuestionError(f"{key} must be a list of strings")
    return tuple(value)


def validate_row(raw: object, *, line: int = 0) -> Question:
    where = f"line {line}: " if line else ""
    if not isinstance(raw, dict):
        raise QuestionError(f"{where}a question row must be a JSON object")
    missing = _REQUIRED_KEYS - raw.keys()
    if missing:
        raise QuestionError(f"{where}missing fields: {', '.join(sorted(missing))}")
    qid = raw.get("question_id")
    if not isinstance(qid, str) or not _QID.match(qid):
        raise QuestionError(f"{where}question_id must match qst_NNNN, got {qid!r}")
    qtype = raw.get("question_type")
    if not isinstance(qtype, str) or not qtype:
        raise QuestionError(f"{where}{qid}: question_type must be a non-empty string")
    question = raw.get("question")
    if not isinstance(question, str) or not question.strip():
        raise QuestionError(f"{where}{qid}: question must be a non-empty string")
    gold_answer = raw.get("gold_answer")
    if not isinstance(gold_answer, str) or not gold_answer.strip():
        raise QuestionError(f"{where}{qid}: gold_answer must be a non-empty string")
    source_types = _string_list(raw, "source_types")
    expected = _string_list(raw, "expected_doc_ids")
    for dsid in expected:
        if not _DSID.match(dsid):
            raise QuestionError(f"{where}{qid}: expected_doc_id {dsid!r} does not match dsid_<hex>")
    facts = _string_list(raw, "answer_facts")
    return Question(
        question_id=qid,
        question_type=qtype,
        source_types=source_types,
        question=question,
        expected_doc_ids=expected,
        gold_answer=gold_answer,
        answer_facts=facts,
    )


def load_questions(path: Path | str = QUESTIONS_FILE) -> list[Question]:
    """Read and validate every non-blank line, preserving file order."""
    path = Path(path)
    out: list[Question] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise QuestionError(f"line {lineno}: invalid JSON: {e}") from e
            q = validate_row(raw, line=lineno)
            if q.question_id in seen:
                raise QuestionError(f"line {lineno}: duplicate question_id {q.question_id}")
            seen.add(q.question_id)
            out.append(q)
    return out


def type_counts(questions: Iterable[Question]) -> Counter[str]:
    return Counter(q.question_type for q in questions)
