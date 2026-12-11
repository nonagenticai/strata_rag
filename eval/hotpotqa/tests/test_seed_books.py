"""seed_books.py builds a root router plus one leaf per book, with the auth headers."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import respx

import seed_books

BASE = "http://strata.test"
TENANT = "00000000-0000-7000-8000-000000000002"
ROOT = "00000000-0000-7000-8000-000000000010"
LEAF_A = "00000000-0000-7000-8000-000000000011"
LEAF_B = "00000000-0000-7000-8000-000000000012"


def test_seed_creates_a_root_and_one_leaf_per_book(
    tmp_path: Path, monkeypatch: object, capsys: object
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "pg1-alpha.txt").write_text("alpha one.\n\nalpha two.\n\n" * 200)
    (corpus / "pg2-beta.txt").write_text("beta one.\n\nbeta two.\n\n" * 200)
    monkeypatch.setattr(seed_books, "CORPUS", corpus)  # type: ignore[attr-defined]

    created: list[dict[str, object]] = []
    seen: list[httpx.Request] = []
    leaf_ids = iter([LEAF_A, LEAF_B])

    def create(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        created.append(body)
        if body["parent_id"] is None:
            return httpx.Response(201, json={"id": ROOT, **body})
        return httpx.Response(201, json={"id": next(leaf_ids), **body})

    def ingest(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json={"status": "created", "id": "doc"})

    with respx.mock(base_url=BASE) as mock:
        mock.get("/api/stores").respond(200, json={"stores": []})
        mock.post("/api/stores").mock(side_effect=create)
        mock.post(f"/api/stores/{LEAF_A}/documents").mock(side_effect=ingest)
        mock.post(f"/api/stores/{LEAF_B}/documents").mock(side_effect=ingest)

        rc = seed_books.main(
            [
                "--base-url",
                BASE,
                "--tenant",
                TENANT,
                "--per-book",
                "1",
                "--doc-chars",
                "200",
            ]
        )

    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {  # type: ignore[attr-defined]
        "root_id": ROOT,
        "leaves": 2,
        "documents": 2,
    }
    assert [(c["kind"], c["parent_id"]) for c in created] == [
        ("router", None),
        ("leaf", ROOT),
        ("leaf", ROOT),
    ]
    assert len(seen) == 2
    assert all(r.headers["x-tenant-id"] == TENANT for r in seen)


def test_seed_reuses_leaves_after_a_failed_run(
    tmp_path: Path, monkeypatch: object, capsys: object
) -> None:
    """A retry finds the root and some leaves; names are unique, so it must reuse, not 409."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "pg1-alpha.txt").write_text("alpha one.\n\nalpha two.\n\n" * 200)
    (corpus / "pg2-beta.txt").write_text("beta one.\n\nbeta two.\n\n" * 200)
    monkeypatch.setattr(seed_books, "CORPUS", corpus)  # type: ignore[attr-defined]

    created: list[dict[str, object]] = []

    def create(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        created.append(body)
        return httpx.Response(201, json={"id": LEAF_B, **body})

    with respx.mock(base_url=BASE) as mock:
        mock.get("/api/stores").respond(
            200,
            json={
                "stores": [
                    {"id": ROOT, "parent_id": None, "kind": "router", "name": "bench-books"},
                    {
                        "id": LEAF_A,
                        "parent_id": ROOT,
                        "kind": "leaf",
                        "name": "pg1-alpha",
                    },
                ]
            },
        )
        mock.post("/api/stores").mock(side_effect=create)
        mock.post(f"/api/stores/{LEAF_A}/documents").respond(201, json={"id": "doc"})
        mock.post(f"/api/stores/{LEAF_B}/documents").respond(201, json={"id": "doc"})

        rc = seed_books.main(
            ["--base-url", BASE, "--tenant", TENANT, "--per-book", "1", "--doc-chars", "200"]
        )

    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {  # type: ignore[attr-defined]
        "root_id": ROOT,
        "leaves": 2,
        "documents": 2,
    }
    assert [(c["kind"], c["name"]) for c in created] == [("leaf", "pg2-beta")]
