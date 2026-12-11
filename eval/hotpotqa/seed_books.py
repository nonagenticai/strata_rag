"""Seed a real store tree (one root router + one leaf per Gutenberg book) for ``--scope tree``.

The HotpotQA runner creates its benchmark leaf under the existing root router, and on an EMPTY
server it becomes the root itself - so tree scope would route through a single store and measure
nothing but the leaf. Seed this first:

    uv run python seed_books.py --base-url http://127.0.0.1:8092 --tenant <uuid>

The subtree is deliberately NOT deleted: with it gone, tree scope has no routing choice either.
Delete the root store (``DELETE /api/stores/<root_id>?recursive=true``) when the benchmark host is
torn down.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from strata_client import StrataClient

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "corpus"
ROOT_NAME = "bench-books"
ROOT_DESCRIPTION = "Gutenberg topic leaves so tree routing has a real choice"


def book_pieces(path: Path, chars: int, keep: int) -> list[str]:
    """The book cut at paragraph boundaries into ~``chars``-sized pieces, first ``keep``."""
    out: list[str] = []
    cur = ""
    for para in path.read_text(errors="replace").split("\n\n"):
        cur += para + "\n\n"
        if len(cur) >= chars:
            out.append(cur)
            cur = ""
            if len(out) >= keep:
                break
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="seed a root router + one leaf per Gutenberg book")
    ap.add_argument("--base-url", default="http://127.0.0.1:8092")
    ap.add_argument(
        "--token", default=os.environ.get("STRATA_API_TOKEN") or None, help="service bearer"
    )
    ap.add_argument(
        "--tenant",
        default=os.environ.get("STRATA_TENANT_ID") or None,
        help="tenant uuid sent as X-Tenant-Id",
    )
    ap.add_argument("--per-book", type=int, default=12, help="documents ingested per book")
    ap.add_argument("--doc-chars", type=int, default=6000, help="approximate document size")
    ap.add_argument("--root-name", default=ROOT_NAME)
    return ap.parse_args(argv)


async def seed(args: argparse.Namespace) -> dict[str, object]:
    books = sorted(CORPUS.glob("pg*.txt"))
    if not books:
        raise SystemExit(f"no books under {CORPUS}")
    async with StrataClient(args.base_url, token=args.token, tenant=args.tenant) as client:
        stores = await client.list_stores()
        root = next((s for s in stores if s.get("parent_id") is None), None)
        if root is not None and root.get("name") != args.root_name:
            raise SystemExit(
                f"the server already has a root store {root.get('name')!r}; "
                "seed onto an empty server or reuse that tree"
            )
        if root is None:
            root = await client.create_store(
                args.root_name, kind="router", description=ROOT_DESCRIPTION
            )
            print(f"created root router {root['id']}", file=sys.stderr)
        root_id = str(root["id"])

        # A re-run after a failed seed finds the root and some leaves; names are unique (409
        # duplicate_name), so reuse each existing leaf instead of re-creating it.
        existing = {s.get("name"): s for s in stores if s.get("parent_id") == root_id}
        leaves = 0
        documents = 0
        for book in books:
            leaf = existing.get(book.stem)
            if leaf is None:
                leaf = await client.create_store(
                    book.stem, kind="leaf", parent_id=root_id, description=f"Gutenberg {book.stem}"
                )
            leaves += 1
            for i, text in enumerate(book_pieces(book, args.doc_chars, args.per_book)):
                await client.ingest(
                    str(leaf["id"]), text=text, source=f"gutenberg:{book.stem}:{i}", title=book.stem
                )
                documents += 1
        return {"root_id": root_id, "leaves": leaves, "documents": documents}


def main(argv: list[str] | None = None) -> int:
    result = asyncio.run(seed(parse_args(argv)))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
