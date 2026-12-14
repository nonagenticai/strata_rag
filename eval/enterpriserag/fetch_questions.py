"""Download the pinned EnterpriseRAG-Bench question files (deterministic, sha256-verified).

    uv run python fetch_questions.py
    uv run python fetch_questions.py --extra

``questions.jsonl`` (500 leaderboard rows, 764,927 bytes) is committed at ``data/questions.jsonl``
so tests and runs need no network; this script rebuilds it from the pinned ERB commit and refuses
a byte-identical-looking download whose sha256 does not match. ``--extra`` fetches ERB's
``extra_questions.jsonl`` (100 metadata-dependent questions, excluded from the leaderboard).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

from constants import (
    EXTRA_QUESTIONS_FILE,
    EXTRA_QUESTIONS_SHA256,
    EXTRA_QUESTIONS_URL,
    QUESTIONS_FILE,
    QUESTIONS_SHA256,
    QUESTIONS_URL,
)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_bytes(url: str, *, timeout_s: float = 60.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        data: bytes = resp.read()
    return data


def write_verified(data: bytes, out: Path, expected_sha256: str) -> None:
    """Verify ``data`` and atomically write it to ``out``; raise ValueError on mismatch."""
    got = sha256_hex(data)
    if got != expected_sha256:
        raise ValueError(f"sha256 mismatch: expected {expected_sha256}, got {got}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", dir=out.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _fetch_one(*, url: str, expected_sha256: str, out: Path) -> int:
    try:
        data = fetch_bytes(url)
        write_verified(data, out, expected_sha256)
    except Exception as e:
        print(f"error: {url}: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out} ({len(data)} bytes, sha256 {expected_sha256[:12]}...)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch pinned EnterpriseRAG-Bench questions")
    ap.add_argument("--out", type=Path, default=QUESTIONS_FILE)
    ap.add_argument(
        "--extra",
        action="store_true",
        help="also fetch extra_questions.jsonl (100 metadata-dependent questions)",
    )
    ap.add_argument("--extra-out", type=Path, default=EXTRA_QUESTIONS_FILE)
    args = ap.parse_args(argv)
    rc = _fetch_one(url=QUESTIONS_URL, expected_sha256=QUESTIONS_SHA256, out=args.out)
    if rc != 0:
        return rc
    if args.extra:
        rc = _fetch_one(
            url=EXTRA_QUESTIONS_URL,
            expected_sha256=EXTRA_QUESTIONS_SHA256,
            out=args.extra_out,
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
