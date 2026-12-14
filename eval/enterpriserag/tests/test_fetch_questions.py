"""Deterministic, sha256-verified question download (network mocked)."""

from __future__ import annotations

from pathlib import Path

import constants
import fetch_questions


def test_write_verified_writes_atomically_and_matches_sha(tmp_path: Path) -> None:
    data = b'{"question_id": "qst_0001"}\n'
    out = tmp_path / "nested" / "questions.jsonl"
    digest = fetch_questions.sha256_hex(data)
    fetch_questions.write_verified(data, out, digest)
    assert out.read_bytes() == data
    assert not list(out.parent.glob(".*.tmp")) and list(out.parent.iterdir()) == [out]


def test_write_verified_refuses_sha_mismatch(tmp_path: Path) -> None:
    out = tmp_path / "questions.jsonl"
    try:
        fetch_questions.write_verified(b"wrong", out, "0" * 64)
    except ValueError as e:
        assert "sha256 mismatch" in str(e)
    else:
        raise AssertionError("expected ValueError")
    assert not out.exists()


def test_main_fetches_pinned_questions_and_verifies(tmp_path: Path, monkeypatch: object) -> None:
    committed = constants.QUESTIONS_FILE.read_bytes()
    seen: list[str] = []

    def fake_fetch(url: str, *, timeout_s: float = 60.0) -> bytes:
        seen.append(url)
        return committed

    monkeypatch.setattr(fetch_questions, "fetch_bytes", fake_fetch)  # type: ignore[attr-defined]
    out = tmp_path / "questions.jsonl"
    assert fetch_questions.main(["--out", str(out)]) == 0
    assert out.read_bytes() == committed
    assert seen == [constants.QUESTIONS_URL]
    assert constants.ERB_COMMIT in constants.QUESTIONS_URL


def test_main_returns_nonzero_on_bad_sha(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setattr(fetch_questions, "fetch_bytes", lambda url, **kw: b"not it")
    out = tmp_path / "questions.jsonl"
    assert fetch_questions.main(["--out", str(out)]) == 1
    assert not out.exists()


def test_extra_flag_fetches_extra_questions_with_its_sha(
    tmp_path: Path, monkeypatch: object
) -> None:
    main_bytes = constants.QUESTIONS_FILE.read_bytes()
    extra_bytes = b'{"question_id": "qst_0001", "question_type": "metadata"}\n'
    extra_sha = fetch_questions.sha256_hex(extra_bytes)
    seen: list[str] = []

    def fake_fetch(url: str, *, timeout_s: float = 60.0) -> bytes:
        seen.append(url)
        return extra_bytes if url == constants.EXTRA_QUESTIONS_URL else main_bytes

    monkeypatch.setattr(fetch_questions, "fetch_bytes", fake_fetch)  # type: ignore[attr-defined]
    monkeypatch.setattr(fetch_questions, "EXTRA_QUESTIONS_SHA256", extra_sha)  # type: ignore[attr-defined]
    out = tmp_path / "q.jsonl"
    extra_out = tmp_path / "extra.jsonl"
    rc = fetch_questions.main(["--out", str(out), "--extra", "--extra-out", str(extra_out)])
    assert rc == 0
    assert out.read_bytes() == main_bytes
    assert extra_out.read_bytes() == extra_bytes
    assert seen == [constants.QUESTIONS_URL, constants.EXTRA_QUESTIONS_URL]
