"""Dev-subset selection: ``--example-ids-file`` narrows the asked examples reproducibly."""

from __future__ import annotations

from pathlib import Path

import pytest

import run
from examples import DATA_FILE, load_examples


def test_select_examples_keeps_dataset_order_and_only_named_ids(tmp_path: Path) -> None:
    examples = load_examples()
    ids = [examples[3].id, examples[0].id]
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(f"{ids[0]}\n{ids[1]}\n")
    asked = run.select_examples(examples, 0, ids_file)
    assert [ex.id for ex in asked] == [examples[0].id, examples[3].id]


def test_select_examples_reads_commas_and_whitespace(tmp_path: Path) -> None:
    examples = load_examples()
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(f"{examples[0].id}, {examples[1].id}\n\n{examples[2].id}\n")
    assert [ex.id for ex in run.select_examples(examples, 0, ids_file)] == [
        examples[0].id,
        examples[1].id,
        examples[2].id,
    ]


def test_select_examples_without_file_keeps_limit_behaviour() -> None:
    examples = load_examples()
    assert run.select_examples(examples, 0, None) == examples
    assert run.select_examples(examples, 2, None) == examples[:2]


def test_select_examples_rejects_unknown_id_and_empty_file(tmp_path: Path) -> None:
    examples = load_examples()
    unknown = tmp_path / "unknown.txt"
    unknown.write_text("no-such-example-id\n")
    with pytest.raises(RuntimeError, match="not in the requested examples"):
        run.select_examples(examples, 0, unknown)
    empty = tmp_path / "empty.txt"
    empty.write_text("\n  \n")
    with pytest.raises(ValueError, match="no example ids"):
        run.select_examples(examples, 0, empty)


def test_parse_args_accepts_example_ids_file(tmp_path: Path) -> None:
    out = tmp_path / "out"
    args = run.parse_args(["--out", str(out), "--example-ids-file", str(tmp_path / "ids.txt")])
    assert args.example_ids_file == tmp_path / "ids.txt"
    assert args.data == DATA_FILE
