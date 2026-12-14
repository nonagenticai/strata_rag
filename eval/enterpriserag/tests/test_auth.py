"""Auth headers and dsid mapping for the strata client."""

from __future__ import annotations

import asyncio

import httpx
import respx

from strata_client import (
    DocIndex,
    StrataClient,
    delete_store_sync,
    map_results_to_dsids,
)

BASE = "http://strata.test"
TOKEN = "svc-token-0123456789"
TENANT = "00000000-0000-7000-8000-000000000002"
STORE = "00000000-0000-7000-8000-0000000000aa"


def _capture(seen: list[httpx.Request], status: int, body: dict[str, object]) -> object:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=body)

    return handler


def test_every_call_sends_both_auth_headers_including_cleanup() -> None:
    seen: list[httpx.Request] = []
    with respx.mock(base_url=BASE) as mock:
        mock.get("/health").mock(side_effect=_capture(seen, 200, {"status": "ok"}))
        mock.get("/api/stores").mock(
            side_effect=_capture(seen, 200, {"stores": []}),
        )
        mock.post("/api/stores").mock(
            side_effect=_capture(seen, 201, {"id": STORE, "parent_id": None, "kind": "leaf"}),
        )
        mock.post(f"/api/stores/{STORE}/documents").mock(
            side_effect=_capture(
                seen, 201, {"status": "created", "id": "doc-1", "source_id": "dsid_a"}
            )
        )
        mock.post("/api/ask").mock(
            side_effect=_capture(seen, 200, {"answer": "a", "citations": [], "results": []})
        )
        mock.post("/api/query").mock(
            side_effect=_capture(seen, 200, {"results": [], "routing": {"leaves": []}})
        )
        mock.delete(f"/api/stores/{STORE}").mock(side_effect=_capture(seen, 204, {}))

        async def go() -> None:
            async with StrataClient(BASE, token=TOKEN, tenant=TENANT) as client:
                await client.health()
                created = await client.create_leaf("enterpriserag-questions", "desc")
                assert created["id"] == STORE
                await client.ingest(STORE, text="t", source="slack", title="T", source_id="dsid_a")
                await client.ask("q", top_k=5, route_mode="hybrid", root_id=STORE, max_tokens=10)
                await client.query("q", top_k=5, route_mode="hybrid", root_id=STORE)
                assert await client.delete_store(STORE) is True

        asyncio.run(go())

    assert len(seen) == 7
    for req in seen:
        assert req.headers["authorization"] == f"Bearer {TOKEN}"
        assert req.headers["x-tenant-id"] == TENANT
    ingest_req = next(r for r in seen if r.url.path.endswith("/documents"))
    assert httpx.Response(201, content=ingest_req.content).json()["source_id"] == "dsid_a"


def test_ingest_sets_source_id_to_dsid_and_ask_omits_unset_knobs() -> None:
    seen: list[httpx.Request] = []
    with respx.mock(base_url=BASE) as mock:
        mock.post(f"/api/stores/{STORE}/documents").mock(
            side_effect=_capture(seen, 201, {"status": "created", "id": "doc-1"})
        )
        mock.post("/api/ask").mock(
            side_effect=_capture(seen, 200, {"answer": "", "citations": [], "results": []})
        )
        mock.post("/api/query").mock(side_effect=_capture(seen, 200, {"results": []}))

        async def go() -> None:
            async with StrataClient(BASE, tenant=TENANT) as client:
                await client.ingest(
                    STORE,
                    text="body",
                    source="gmail",
                    title="Subject",
                    source_id="dsid_0123",
                )
                await client.ask(
                    "q",
                    top_k=10,
                    route_mode="hybrid",
                    root_id=STORE,
                    max_tokens=1024,
                    instructions="answer briefly",
                    strategy="scaffold",
                )
                await client.query("q", top_k=10, route_mode="embed", root_id=STORE)

        asyncio.run(go())

    ingest_body = httpx.Response(200, content=seen[0].content).json()
    assert ingest_body["source_id"] == "dsid_0123"
    assert ingest_body["source"] == "gmail"
    ask_body = httpx.Response(200, content=seen[1].content).json()
    assert ask_body["instructions"] == "answer briefly"
    assert ask_body["strategy"] == "scaffold"
    query_body = httpx.Response(200, content=seen[2].content).json()
    assert "max_tokens" not in query_body and "instructions" not in query_body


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


def test_map_results_prefers_source_id_and_falls_back_to_inverse() -> None:
    index = DocIndex()
    index.add("doc-1", "dsid_a", "created")
    index.add("doc-1", "dsid_b", "existing")
    index.add("doc-2", "dsid_c", "created")
    results = [
        {"document_id": "doc-9", "source_id": "dsid_direct"},
        {"document_id": "doc-9", "source_id": "dsid_direct"},  # same doc chunk twice
        {"document_id": "doc-1"},  # collision: prefer gold dsid_b
        {"document_id": "doc-1"},  # same document must not fill a second slot
        {"document_id": "doc-2", "source_id": None},
        {"document_id": "doc-unknown"},
    ]
    got = map_results_to_dsids(results, index, gold=["dsid_b", "dsid_c"])
    assert got == ["dsid_direct", "dsid_b", "dsid_c", "doc:doc-unknown"]
    # Without a gold preference the first source is used.
    assert map_results_to_dsids(results[2:3], index, gold=[]) == ["dsid_a"]
