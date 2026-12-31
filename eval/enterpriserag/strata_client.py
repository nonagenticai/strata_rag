"""Async httpx client for the strata HTTP API, plus the document_id -> dsid mapping.

Contract relied on (the same endpoints eval/hotpotqa uses):

* ``POST /api/stores`` ``{parent_id, kind, name, description}`` -> 201 StoreView. Strata allows
  exactly one root store (``parent_id: null``); the benchmark leaf is created under the existing
  root router, or becomes the root on an empty server.
* ``POST /api/stores/{id}/documents`` JSON ``{text, source, title, source_id, ...}`` -> 201
  created or 200 existing (the text's normalised sha256 already exists in that store). The
  benchmark sets ``source_id = dsid``; a retrieval result carries that back as
  ``results[].source_id``. When a dedup collision returns another dsid's document id, the
  inverse ``document_id -> dsids`` index recovers every dsid that shares the document.
* ``POST /api/stores/{id}/documents/batch`` ``{documents: [{text, source, title, source_id}]}``
  -> ``{documents: [{status: created|existing, id, ...}]}`` (one outcome per document, in order).
* ``POST /api/ask`` ``{query, top_k, route_mode, root_id, max_tokens, strategy?, instructions?}``
  -> ``{answer, citations, results, documents, routing, timings_ms, trace?}``. ``documents`` are
  the numbered prompt sources. ``trace`` (``src/funnel/trace.rs``) comes only when the request says
  ``trace: true``; a server that predates it ignores the field and sends none.
* ``POST /api/query`` the same retrieval without generation.
* ``DELETE /api/stores/{id}`` -> 204 (404 when already gone).
* Auth: ``Authorization: Bearer <token>`` when a token is set, and always ``X-Tenant-Id`` when a
  tenant is given.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

ROUTE_MODES = ("embed", "laya", "hybrid", "hierarchical", "flat")
ASK_STRATEGIES = ("single", "scaffold", "multi_hop")


class StrataApiError(RuntimeError):
    def __init__(self, method: str, path: str, status: int, body: str) -> None:
        self.status = status
        self.code = ""
        try:
            err = httpx.Response(status, content=body.encode()).json().get("error") or {}
            self.code = str(err.get("code") or "")
            msg = str(err.get("message") or body)
        except (ValueError, AttributeError):
            msg = body
        super().__init__(f"{method} {path} -> HTTP {status} {self.code}: {msg[:300]}")


def _auth_headers(token: str | None, tenant: str | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if tenant:
        headers["X-Tenant-Id"] = tenant
    return headers


class StrataClient:
    """HTTP client with the two auth headers attached to every request."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float | None = None,
        token: str | None = None,
        tenant: str | None = None,
    ) -> None:
        if timeout_s is None:
            timeout_s = float(os.environ.get("STRATA_CLIENT_TIMEOUT_S", "900"))
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(
            base_url=self.base_url, timeout=timeout_s, headers=_auth_headers(token, tenant)
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> StrataClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _req(self, method: str, path: str, **kw: Any) -> httpx.Response:
        resp = await self._http.request(method, path, **kw)
        if resp.status_code >= 400:
            raise StrataApiError(method, path, resp.status_code, resp.text)
        return resp

    async def health(self) -> dict[str, Any]:
        return (await self._req("GET", "/health")).json()

    async def list_stores(self) -> list[dict[str, Any]]:
        return list((await self._req("GET", "/api/stores")).json().get("stores") or [])

    async def find_store(self, name: str) -> dict[str, Any] | None:
        stores = await self.list_stores()
        root = next((s for s in stores if s.get("parent_id") is None), None)
        for s in stores:
            if s.get("name") != name:
                continue
            if s.get("parent_id") is None or (root and s.get("parent_id") == root["id"]):
                return s
        return None

    async def create_store(
        self,
        name: str,
        *,
        kind: str,
        parent_id: str | None = None,
        description: str = "",
    ) -> dict[str, Any]:
        body = {
            "parent_id": parent_id,
            "kind": kind,
            "name": name,
            "description": description,
        }
        return (await self._req("POST", "/api/stores", json=body)).json()

    async def create_leaf(self, name: str, description: str) -> dict[str, Any]:
        stores = await self.list_stores()
        root = next((s for s in stores if s.get("parent_id") is None), None)
        if root is not None and root.get("kind") != "router":
            raise RuntimeError(
                f"the strata root store {root.get('name')!r} is a leaf; a second top-level store "
                "cannot be created. Use an empty server or one whose root is a router."
            )
        return await self.create_store(
            name,
            kind="leaf",
            parent_id=root["id"] if root else None,
            description=description,
        )

    async def ingest(
        self,
        store_id: str,
        *,
        text: str,
        source: str,
        title: str | None,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"text": text, "source": source, "title": title}
        if source_id is not None:
            body["source_id"] = source_id
        return (await self._req("POST", f"/api/stores/{store_id}/documents", json=body)).json()

    async def ingest_batch(
        self,
        store_id: str,
        documents: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Ingest several documents in one request; one outcome per document, in order."""
        resp = await self._req(
            "POST", f"/api/stores/{store_id}/documents/batch", json={"documents": list(documents)}
        )
        return list(resp.json().get("documents") or [])

    async def ask(
        self,
        question: str,
        *,
        top_k: int,
        route_mode: str,
        root_id: str | None,
        max_tokens: int,
        beam: int | None = None,
        min_score: float | None = None,
        min_rerank_score: float | None = None,
        max_chunks_per_document: int | None = None,
        rerank_candidates: int | None = None,
        candidate_pool: int | None = None,
        expand: bool = False,
        llm_rerank: bool = False,
        research: bool = False,
        graph: bool = False,
        max_leaves: int | None = None,
        trace: bool = False,
        instructions: str | None = None,
        strategy: str | None = None,
        answer_mode: str | None = None,
        sources: list[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "query": question,
            "top_k": top_k,
            "route_mode": route_mode,
            "root_id": root_id,
            "max_tokens": max_tokens,
        }
        if sources:
            body["sources"] = list(sources)
        _retrieval_knobs(
            body,
            beam,
            min_score,
            max_chunks_per_document,
            rerank_candidates,
            max_leaves,
            candidate_pool,
        )
        if min_rerank_score is not None:
            body["min_rerank_score"] = min_rerank_score
        if expand:
            body["expand"] = True
        if llm_rerank:
            body["llm_rerank"] = True
        if research:
            body["research"] = True
        if graph:
            body["graph"] = True
        if trace:
            body["trace"] = True
        if instructions is not None:
            body["instructions"] = instructions
        if strategy is not None:
            body["strategy"] = strategy
        if answer_mode is not None:
            body["answer_mode"] = answer_mode
        return (await self._req("POST", "/api/ask", json=body)).json()

    async def query(
        self,
        question: str,
        *,
        top_k: int,
        route_mode: str,
        root_id: str | None,
        beam: int | None = None,
        min_score: float | None = None,
        min_rerank_score: float | None = None,
        max_chunks_per_document: int | None = None,
        rerank_candidates: int | None = None,
        candidate_pool: int | None = None,
        expand: bool = False,
        llm_rerank: bool = False,
        research: bool = False,
        graph: bool = False,
        max_leaves: int | None = None,
        trace: bool = False,
        sources: list[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "query": question,
            "top_k": top_k,
            "route_mode": route_mode,
            "root_id": root_id,
        }
        if sources:
            body["sources"] = list(sources)
        _retrieval_knobs(
            body,
            beam,
            min_score,
            max_chunks_per_document,
            rerank_candidates,
            max_leaves,
            candidate_pool,
        )
        if min_rerank_score is not None:
            body["min_rerank_score"] = min_rerank_score
        if expand:
            body["expand"] = True
        if llm_rerank:
            body["llm_rerank"] = True
        if research:
            body["research"] = True
        if graph:
            body["graph"] = True
        if trace:
            body["trace"] = True
        return (await self._req("POST", "/api/query", json=body)).json()

    async def update_store(
        self,
        store_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        """PATCH a store's name/description (the server re-embeds desc_vec and rolls up)."""
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if description is not None:
            body["description"] = description
        return (await self._req("PATCH", f"/api/stores/{store_id}", json=body)).json()

    async def delete_store(self, store_id: str, *, recursive: bool = False) -> bool:
        path = f"/api/stores/{store_id}"
        if recursive:
            path += "?recursive=true"
        try:
            await self._req("DELETE", path)
        except StrataApiError as e:
            if e.status == 404:
                return False
            raise
        return True


def _retrieval_knobs(
    body: dict[str, Any],
    beam: int | None,
    min_score: float | None,
    max_chunks_per_document: int | None,
    rerank_candidates: int | None,
    max_leaves: int | None = None,
    candidate_pool: int | None = None,
) -> None:
    """Add the optional query knobs. Omitted means the server's deployment default; the server
    clamps them downwards, so these can only tighten."""
    if beam is not None:
        body["beam"] = beam
    if min_score is not None:
        body["min_score"] = min_score
    if max_chunks_per_document is not None:
        body["max_chunks_per_document"] = max_chunks_per_document
    if rerank_candidates is not None:
        body["rerank_candidates"] = rerank_candidates
    if max_leaves is not None:
        body["max_leaves"] = max_leaves
    if candidate_pool is not None:
        body["candidate_pool"] = candidate_pool


def delete_store_sync(
    base_url: str,
    store_id: str,
    *,
    timeout_s: float = 60.0,
    token: str | None = None,
    tenant: str | None = None,
    recursive: bool = False,
) -> bool:
    """Blocking delete for ``finally`` / KeyboardInterrupt paths, where the event loop is gone."""
    path = f"/api/stores/{store_id}"
    if recursive:
        path += "?recursive=true"
    with httpx.Client(
        base_url=base_url.rstrip("/"), timeout=timeout_s, headers=_auth_headers(token, tenant)
    ) as http:
        resp = http.delete(path)
    if resp.status_code == 404:
        return False
    if resp.status_code >= 400:
        raise StrataApiError("DELETE", path, resp.status_code, resp.text)
    return True


# ---------------------------------------------------------------------------
# document_id -> dsid mapping
# ---------------------------------------------------------------------------


@dataclass
class DocIndex:
    """strata ``document_id`` -> every dsid ingested as it.

    Strata dedups by the normalised text hash within a store, so two ERB documents with identical
    text become one strata document: the second POST answers ``existing`` carrying the first
    document's id. Recording every dsid per document_id lets a retrieved document stand for a
    gold dsid even when its first source was another dsid.
    """

    sources: dict[str, list[str]] = field(default_factory=dict)
    created: int = 0
    existing: int = 0

    def add(self, document_id: str, dsid: str, status: str, *, count: bool = True) -> None:
        if not document_id:
            return
        dsids = self.sources.setdefault(document_id, [])
        if dsid not in dsids:
            dsids.append(dsid)
        if count:
            if status == "created":
                self.created += 1
            else:
                self.existing += 1

    def collision_docs(self) -> int:
        return sum(1 for s in self.sources.values() if len(s) > 1)

    def collided_dsids(self) -> int:
        return sum(len(s) for s in self.sources.values() if len(s) > 1)


def map_results_to_dsids(
    results: Sequence[Mapping[str, Any]],
    index: DocIndex,
    gold: Iterable[str],
    *,
    doc_dsids: dict[str, str] | None = None,
) -> list[str]:
    """Map retrieved ``results[]`` (rank order) to unique ERB dsids.

    Strata deduplicates identical documents and stores the first ingest's ``source_id``, so a
    ``document_id`` can stand for several collided dsids. Resolve every result through the
    ``document_id -> dsids`` inverse first and prefer a not-yet-credited gold dsid for that
    document; otherwise keep the server's ``source_id`` when it belongs to the document, then the
    first uncredited dsid. Results without a mapped document fall back to ``source_id``. One
    document fills at most one slot; chunks of the same document are deduplicated.

    When ``doc_dsids`` is given, it is filled with the chosen ``document_id -> dsid`` for every
    credited document, so callers (the snapshot builder) can attribute collided aliases by the
    same mapping instead of the raw ``source_id``.
    """
    gold_set = set(gold)
    out: list[str] = []
    credited: set[str] = set()
    seen_docs: set[str] = set()
    for r in results:
        raw_src = r.get("source_id")
        src = raw_src.strip() if isinstance(raw_src, str) and raw_src.strip() else None
        doc = str(r.get("document_id") or "")
        if doc:
            if doc in seen_docs:
                continue
            seen_docs.add(doc)
            dsids = index.sources.get(doc) or []
        else:
            dsids = []
        if dsids:
            dsid = next((d for d in dsids if d in gold_set and d not in credited), None)
            if dsid is None and src in dsids and src not in credited:
                dsid = src
            if dsid is None:
                dsid = next((d for d in dsids if d not in credited), dsids[0])
        elif src is not None:
            dsid = src
        elif doc:
            dsid = f"doc:{doc}"
        else:
            continue
        if dsid in credited:
            continue
        credited.add(dsid)
        out.append(dsid)
        if doc_dsids is not None and doc:
            doc_dsids[doc] = dsid
    return out
