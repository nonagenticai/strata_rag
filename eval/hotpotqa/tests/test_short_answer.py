"""Official EM/F1 is scored on the short-answer span, with a documented fallback order."""

from __future__ import annotations

import asyncio

import qa
from examples import Example

EX = Example(id="x", benchmark="hotpotqa", question="Which city?", gold_answer="Shanghai")


def test_server_short_answer_is_preferred() -> None:
    row = asyncio.run(
        qa.score(
            EX,
            "The sources say the city is Shanghai [1].",
            judge=None,
            abstained=False,
            short_answer="Shanghai",
        )
    )
    assert row["scored_on"] == "short_answer"
    assert row["em"] == 1.0
    assert row["f1"] == 1.0


def test_trailing_short_answer_line_is_parsed() -> None:
    row = asyncio.run(
        qa.score(
            EX,
            "The sources say the city is Shanghai [1].\nShort answer: Shanghai [1].",
            judge=None,
            abstained=False,
        )
    )
    assert row["scored_on"] == "answer_line"
    assert row["em"] == 1.0
    assert row["f1"] == 1.0


def test_prose_answer_falls_back_to_full_text() -> None:
    row = asyncio.run(
        qa.score(
            EX, "A long prose answer about Shanghai [1] and more.", judge=None, abstained=False
        )
    )
    assert row["scored_on"] == "answer"
    assert row["em"] == 0.0
    assert row["f1"] < 1.0
