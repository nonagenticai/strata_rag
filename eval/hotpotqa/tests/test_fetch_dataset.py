"""Selection logic for a larger decision set (no network: the stream is a list)."""

from __future__ import annotations

from typing import Any

from fetch_dataset import KEEP, keep_fields, select_positional


def row(i: int) -> dict[str, Any]:
    """A raw dataset row with every kept field plus one that must be dropped."""
    return {
        "id": f"id-{i:03d}",
        "question": f"q{i}?",
        "answer": f"a{i}",
        "type": "bridge",
        "level": "hard",
        "context": [["title", [f"p{i}"]]],
        "supporting_facts": [["title", 0]],
        "distractor_extra": "not kept",
    }


def test_keep_fields_is_exactly_the_contract() -> None:
    assert set(keep_fields(row(0))) == set(KEEP)
    assert "distractor_extra" not in keep_fields(row(0))


def test_takes_n_rows_at_the_offset() -> None:
    got = select_positional([row(i) for i in range(10)], n=3, offset=2)
    assert [r["id"] for r in got] == ["id-002", "id-003", "id-004"]


def test_excluded_ids_do_not_consume_a_position() -> None:
    # ids 0-2 are the "n50" set: the offset must count the rows that REMAIN, so position 0 of the
    # decision set is id-003, not id-005.
    got = select_positional(
        [row(i) for i in range(10)], n=2, offset=0, exclude={"id-000", "id-001", "id-002"}
    )
    assert [r["id"] for r in got] == ["id-003", "id-004"]
    got = select_positional(
        [row(i) for i in range(10)], n=2, offset=2, exclude={"id-000", "id-001", "id-002"}
    )
    assert [r["id"] for r in got] == ["id-005", "id-006"]


def test_stops_pulling_once_it_has_n() -> None:
    pulled: list[int] = []

    def stream() -> Any:
        for i in range(1000):
            pulled.append(i)
            yield row(i)

    got = select_positional(stream(), n=3)
    assert len(got) == 3
    assert len(pulled) == 3, "the dataset is streamed: it must not read past the last needed row"


def test_a_short_stream_returns_short_and_says_so_by_length() -> None:
    assert len(select_positional([row(i) for i in range(2)], n=5)) == 2
    assert select_positional([], n=5) == []


def test_the_store_name_follows_the_question_file() -> None:
    """The decision set must not land in — or collide with — the n50 leaf."""
    from pathlib import Path

    from run import store_name

    assert store_name(Path("data/n50.jsonl")) == "hotpotqa-n50"
    assert store_name(Path("data/n150.jsonl")) == "hotpotqa-n150"
