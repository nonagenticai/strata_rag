"""--retrieval-only: recall through POST /api/query, without generation or the judge."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

import run
from examples import Example, Passage, ext_id
from strata_client import DocIndex, StrataClient

BASE = "http://strata.test"
TENANT = "00000000-0000-7000-8000-000000000002"
LEAF = "00000000-0000-7000-8000-0000000000aa"
OTHER = "00000000-0000-7000-8000-0000000000bb"


def _capture(seen: list[httpx.Request], body: dict[str, object]) -> object:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=body)

    return handler


def test_query_sends_leaf_ids_and_retrieval_knobs() -> None:
    seen: list[httpx.Request] = []
    with respx.mock(base_url=BASE) as mock:
        mock.post("/api/query").mock(
            side_effect=_capture(seen, {"results": [], "routing": {"leaves": []}})
        )

        async def go() -> None:
            async with StrataClient(BASE, tenant=TENANT) as client:
                await client.query(
                    "q",
                    top_k=10,
                    route_mode="hybrid",
                    root_id=None,
                    leaf_ids=[LEAF, OTHER],
                    max_chunks_per_document=0,
                    rerank_candidates=20,
                )

        asyncio.run(go())

    (req,) = seen
    body = json.loads(req.content)
    assert body["query"] == "q"
    assert body["leaf_ids"] == [LEAF, OTHER]
    assert "root_id" not in body
    assert body["max_chunks_per_document"] == 0
    assert body["rerank_candidates"] == 20
    assert req.headers["x-tenant-id"] == TENANT


def test_query_sends_root_id_without_leaf_ids() -> None:
    seen: list[httpx.Request] = []
    with respx.mock(base_url=BASE) as mock:
        mock.post("/api/query").mock(side_effect=_capture(seen, {"results": []}))

        async def go() -> None:
            async with StrataClient(BASE, tenant=TENANT) as client:
                await client.query("q", top_k=5, route_mode="embed", root_id=LEAF)

        asyncio.run(go())

    body = json.loads(seen[0].content)
    assert body["root_id"] == LEAF
    assert "leaf_ids" not in body
    assert "max_chunks_per_document" not in body


def test_leaf_targets_require_retrieval_only(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run.parse_args(["--all-leaves", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        run.parse_args(["--leaf-ids", LEAF, "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        run.parse_args(
            ["--retrieval-only", "--all-leaves", "--leaf-ids", LEAF, "--out", str(tmp_path)]
        )


def test_instructions_need_generation_and_are_not_blank(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run.parse_args(
            ["--retrieval-only", "--instructions", "answer first", "--out", str(tmp_path)]
        )
    with pytest.raises(SystemExit):
        run.parse_args(["--instructions", "   ", "--out", str(tmp_path)])
    args = run.parse_args(["--instructions", "answer first", "--out", str(tmp_path)])
    assert args.instructions == "answer first"


class _FakeClient:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.called: dict[str, Any] | None = None

    async def query(self, question: str, **kw: Any) -> dict[str, Any]:
        self.called = {"question": question, **kw}
        return self.response


def test_score_one_retrieval_only_has_recall_and_no_answer_metrics(tmp_path: Path) -> None:
    ex = Example(
        id="e1",
        benchmark="hotpotqa",
        question="q?",
        passages=[Passage(text="gold", is_gold=True), Passage(text="other")],
    )
    gold = ext_id("hotpotqa", ex.id, 0)
    index = DocIndex()
    index.add("doc-gold", gold, "created")
    response = {
        "results": [{"document_id": "doc-gold", "store_path": ["root", "bench"]}],
        "routing": {"leaves": [LEAF], "laya_consulted": False},
        "timings_ms": {"embed": 1.0, "route": 0.5, "search": 2.0, "rerank": 3.0, "total": 6.5},
    }
    client = _FakeClient(response)
    args = run.parse_args(
        ["--retrieval-only", "--beam", "6", "--min-score", "0.2", "--out", str(tmp_path)]
    )

    row, answer_row = asyncio.run(
        run.score_one(
            client,  # type: ignore[arg-type]
            None,
            ex,
            args=args,
            root_id=None,
            index=index,
            leaf_ids=[LEAF],
            bench_store_id=LEAF,
        )
    )

    assert row["recall_at_5"] == 1.0
    assert row["abstained"] is None
    assert "judge_correct" not in row
    assert "em" not in row
    assert row["routing_leaves"] == [LEAF]
    assert row["gold_leaf_selected"] is True
    assert row["latency_ms_query"] == 6.5
    assert row["answer_chars"] is None
    assert answer_row["answer"] == ""
    assert client.called is not None
    assert client.called["leaf_ids"] == [LEAF]
    assert client.called["beam"] == 6
    assert client.called["min_score"] == 0.2
    assert client.called["rerank_candidates"] is None


def test_gold_leaf_selected_is_null_without_a_routing_block() -> None:
    ex = Example(id="e1", benchmark="hotpotqa", question="q?", passages=[])
    client = _FakeClient({"results": []})
    args = run.parse_args(["--retrieval-only", "--out", "/tmp/x"])

    row, _ = asyncio.run(
        run.score_one(
            client,  # type: ignore[arg-type]
            None,
            ex,
            args=args,
            root_id=None,
            index=DocIndex(),
            bench_store_id=LEAF,
        )
    )

    assert row["gold_leaf_selected"] is None
    assert row["routing_leaves"] is None
