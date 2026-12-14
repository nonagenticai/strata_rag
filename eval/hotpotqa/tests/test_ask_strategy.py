"""AskRequest.strategy: sent only when given, and recorded as the effective strategy."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

import run
from examples import DATA_FILE
from strata_client import StrataClient

BASE = "http://strata.test"
TENANT = "00000000-0000-7000-8000-000000000002"
ROOT = "00000000-0000-7000-8000-000000000001"
STORE = "00000000-0000-7000-8000-0000000000aa"


def _ask(**kw: object) -> dict[str, object]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"answer": "", "results": []})

    with respx.mock(base_url=BASE) as mock:
        mock.post("/api/ask").mock(side_effect=handler)

        async def go() -> None:
            async with StrataClient(BASE, tenant=TENANT) as client:
                await client.ask(
                    "q",
                    top_k=5,
                    route_mode="hybrid",
                    root_id=None,
                    max_tokens=10,
                    **kw,  # type: ignore[arg-type]
                )

        asyncio.run(go())

    (req,) = seen
    return json.loads(req.content)  # type: ignore[no-any-return]


def test_strategy_absent_by_default() -> None:
    assert "strategy" not in _ask()


def test_strategy_sent_when_given() -> None:
    assert _ask(strategy="scaffold")["strategy"] == "scaffold"


def test_multi_hop_strategy_sent_when_given() -> None:
    assert _ask(strategy="multi_hop")["strategy"] == "multi_hop"


def test_parser_defaults_strategy_to_none() -> None:
    assert run.parse_args(["--out", "x"]).strategy is None


def test_parser_accepts_strategy() -> None:
    assert run.parse_args(["--out", "x", "--strategy", "scaffold"]).strategy == "scaffold"


def test_parser_accepts_multi_hop_strategy() -> None:
    assert run.parse_args(["--out", "x", "--strategy", "multi_hop"]).strategy == "multi_hop"


def test_parser_rejects_unknown_strategy() -> None:
    with pytest.raises(SystemExit):
        run.parse_args(["--out", "x", "--strategy", "bogus"])


def _run_once(
    tmp_path: Path, *extra: str, server_strategy: str | None = "multi_hop"
) -> tuple[Path, list[dict[str, Any]]]:
    """One mocked run over the first example; returns the output dir and every ask body."""
    data = tmp_path / "n1.jsonl"
    data.write_text(DATA_FILE.read_text().splitlines()[0] + "\n")
    out = tmp_path / "out"
    counter = {"n": 0}
    bodies: list[dict[str, Any]] = []

    def ingest(request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        body = json.loads(request.content)
        return httpx.Response(
            201,
            json={"status": "created", "id": f"doc-{counter['n']}", "source": body["source"]},
        )

    def ask(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        payload: dict[str, Any] = {
            "answer": "A [1].",
            "citations": ["c1"],
            "results": [],
            "scaffold": {"fallback": "step_timeout", "steps": 3},
            "timings_ms": {"total": 9, "generate": 5, "plan": 12},
        }
        # Mirror the server: it reports the effective strategy, not the request echo alone.
        effective = body.get("strategy") or server_strategy
        if effective is not None:
            payload["strategy"] = effective
        return httpx.Response(200, json=payload)

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        mock.get("/health").respond(200, json={"status": "ok"})
        mock.get("/api/stores").respond(
            200,
            json={"stores": [{"id": ROOT, "parent_id": None, "kind": "router", "name": "library"}]},
        )
        mock.post("/api/stores").respond(201, json={"id": STORE, "parent_id": ROOT, "kind": "leaf"})
        mock.post(f"/api/stores/{STORE}/documents").mock(side_effect=ingest)
        mock.post("/api/ask").mock(side_effect=ask)
        mock.delete(f"/api/stores/{STORE}").respond(204)
        assert (
            run.main(
                ["--base-url", BASE, "--no-judge", "--data", str(data), "--out", str(out), *extra]
            )
            == 0
        )
    return out, bodies


def test_meta_records_the_server_default_when_the_ask_omits_strategy(tmp_path: Path) -> None:
    out, bodies = _run_once(tmp_path)
    assert "strategy" not in bodies[0]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["strategy_requested"] is None
    assert meta["strategy"] == "multi_hop"
    row = json.loads((out / "results.jsonl").read_text())
    assert row["strategy"] == "multi_hop"


def test_meta_reports_unreported_when_the_server_omits_its_strategy(tmp_path: Path) -> None:
    out, _ = _run_once(tmp_path, server_strategy=None)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["strategy"] == "unreported"
    row = json.loads((out / "results.jsonl").read_text())
    assert row["strategy"] is None


def test_meta_falls_back_to_the_requested_strategy_on_an_older_server(tmp_path: Path) -> None:
    out, _ = _run_once(tmp_path, "--strategy", "single", server_strategy=None)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["strategy_requested"] == "single"
    assert meta["strategy"] == "single"


def test_meta_records_scaffold_and_row_carries_scaffold_facts(tmp_path: Path) -> None:
    out, bodies = _run_once(tmp_path, "--strategy", "scaffold")
    assert bodies[0]["strategy"] == "scaffold"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["strategy"] == "scaffold"
    row = json.loads((out / "results.jsonl").read_text())
    assert row["strategy"] == "scaffold"
    assert row["scaffold_fallback"] == "step_timeout"
    assert row["scaffold_steps"] == 3
    assert row["latency_ms_scaffold"] == 12


def test_scaffold_steps_counts_the_response_list() -> None:
    """The server returns the steps themselves; a mocked run may supply a plain count."""
    assert run._steps([{"question": "q", "answer": "a"}, {"question": "q2", "answer": None}]) == 2
    assert run._steps([]) == 0
    assert run._steps(3) == 3
    assert run._steps(None) is None
    assert run._steps("nope") is None
