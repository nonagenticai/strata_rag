"""The harness can address an authenticated, tenant-scoped strata instance."""

from __future__ import annotations

import asyncio

import httpx
import respx

from strata_client import StrataClient, delete_store_sync

BASE = "http://strata.test"
TOKEN = "svc-token-0123456789"
TENANT = "00000000-0000-7000-8000-000000000002"
STORE = "00000000-0000-7000-8000-0000000000aa"


def _capture(seen: list[httpx.Request], status: int, body: dict[str, object]) -> object:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=body)

    return handler


def test_ask_and_delete_send_both_headers() -> None:
    seen: list[httpx.Request] = []
    with respx.mock(base_url=BASE) as mock:
        mock.post("/api/ask").mock(
            side_effect=_capture(seen, 200, {"answer": "", "citations": [], "results": []})
        )
        mock.delete(f"/api/stores/{STORE}").mock(side_effect=_capture(seen, 204, {}))

        async def go() -> None:
            async with StrataClient(BASE, token=TOKEN, tenant=TENANT) as client:
                await client.ask("q", top_k=5, route_mode="hybrid", root_id=None, max_tokens=10)
                assert await client.delete_store(STORE) is True

        asyncio.run(go())

    assert [r.method for r in seen] == ["POST", "DELETE"]
    for req in seen:
        assert req.headers["authorization"] == f"Bearer {TOKEN}"
        assert req.headers["x-tenant-id"] == TENANT


def test_delete_store_sync_sends_both_headers() -> None:
    seen: list[httpx.Request] = []
    with respx.mock(base_url=BASE) as mock:
        mock.delete(f"/api/stores/{STORE}").mock(side_effect=_capture(seen, 204, {}))
        assert delete_store_sync(BASE, STORE, token=TOKEN, tenant=TENANT) is True

    (req,) = seen
    assert req.headers["authorization"] == f"Bearer {TOKEN}"
    assert req.headers["x-tenant-id"] == TENANT


def test_no_auth_headers_without_credentials() -> None:
    seen: list[httpx.Request] = []
    with respx.mock(base_url=BASE) as mock:
        mock.get("/health").mock(side_effect=_capture(seen, 200, {"status": "ok"}))

        async def go() -> None:
            async with StrataClient(BASE) as client:
                await client.health()

        asyncio.run(go())

    (req,) = seen
    assert "authorization" not in req.headers
    assert "x-tenant-id" not in req.headers
