"""AskRequest.instructions: sent only when given, never on /api/query."""

from __future__ import annotations

import asyncio
import json

import httpx
import respx

from strata_client import StrataClient

BASE = "http://strata.test"
TENANT = "00000000-0000-7000-8000-000000000002"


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


def test_instructions_absent_by_default() -> None:
    assert "instructions" not in _ask()


def test_instructions_sent_when_given() -> None:
    assert _ask(instructions="State the answer first.")["instructions"] == (
        "State the answer first."
    )
