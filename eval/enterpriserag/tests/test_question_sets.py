"""The committed question sets: reproducible, and nothing tuned on proves anything."""

from __future__ import annotations

import json

import pytest

import question_sets
from devset import DevSetError
from questions import load_questions


def _sets() -> dict[str, set[str]]:
    return {
        path.stem: set(json.loads(path.read_text()))
        for path in question_sets.SETS_DIR.glob("*.json")
    }


def test_the_committed_files_are_what_the_draw_gives() -> None:
    assert question_sets.main(["--check"]) == 0


def test_development_and_held_out_split_all_questions() -> None:
    sets = _sets()
    assert not sets["development"] & sets["held_out"]
    assert sets["development"] | sets["held_out"] == {q.question_id for q in load_questions()}


def test_hard_and_easy_questions_are_on_both_sides() -> None:
    sets = _sets()
    assert len(sets["hard50"]) == 50
    assert len(sets["easy_controls"]) >= 60
    assert not sets["hard50"] & sets["easy_controls"]
    both = sets["hard50"] | sets["easy_controls"]
    assert sets["quick_development"] == both & sets["development"]
    assert sets["quick_held_out"] == both & sets["held_out"]
    for side in ("quick_development", "quick_held_out"):
        assert len(sets[side] & sets["hard50"]) >= 20
        assert len(sets[side] & sets["easy_controls"]) >= 30


def test_easy_controls_cover_every_question_type() -> None:
    types = {q.question_id: q.question_type for q in load_questions()}
    easy = _sets()["easy_controls"]
    assert {types[q] for q in easy} == set(types.values())


def test_a_draw_takes_types_in_turn_and_refuses_to_come_up_short() -> None:
    types = {f"b{i}": "basic" for i in range(9)} | {"s0": "semantic"}
    drawn = question_sets.draw_evenly(types, types, 4, seed=1)
    assert "s0" in drawn and len(set(drawn)) == 4
    assert drawn == question_sets.draw_evenly(reversed(list(types)), types, 4, seed=1)
    with pytest.raises(DevSetError):
        question_sets.draw_evenly(types, types, 11, seed=1)
