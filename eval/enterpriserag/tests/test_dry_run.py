"""``run.py --dry-run``: passes on a sound command and catches the errors it exists for."""

from __future__ import annotations

from pathlib import Path

import pytest

import run


def _dry_run(tmp_path: Path, *extra: str) -> int:
    corpus = tmp_path / "corpus.zip"
    corpus.touch()
    argv = ["--dry-run", "--no-score", "--limit", "4", "--corpus", str(corpus)]
    return run.main([*argv, "--out", str(tmp_path / "out"), *extra])


def test_a_sound_command_passes_and_leaves_nothing_behind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _dry_run(tmp_path, "--tree", "--cited-docs-only", "--concurrency", "2") == 0
    out = capsys.readouterr().out
    assert out.count("ok  ") == 5 and "FAIL" not in out
    assert not (tmp_path / "out").exists()


def test_it_fails_when_the_harness_cannot_survive_a_restart_or_a_torn_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "_drop_torn_tail", lambda _path: None)
    assert _dry_run(tmp_path, "--retries", "0") == 1
    out = capsys.readouterr().out
    assert "ok    clean run" in out
    assert "FAIL  interruption and resume" in out
    assert "FAIL  server restart" in out


def test_it_names_wrong_inputs_of_the_real_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = str(tmp_path / "missing.zip")
    assert _dry_run(tmp_path, "--corpus", missing, "--reuse-store") == 1
    out = capsys.readouterr().out
    assert missing in out
    assert "would be sent again" in out
