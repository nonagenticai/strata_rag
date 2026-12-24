"""The judge preflight must ask the way the scorer asks.

Measured 2026-12-11: the old probe (`'Reply with ONLY this JSON: {"ok": true}'` / `ping`) was
answered `pong` by `local-llm`, while the REAL grading prompts parse fine. A preflight that
fails a working judge blocks the benchmark; these tests pin the grading-role prompt and keep the
non-JSON rejection honest.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

import run
from config import BenchConfig
from judge import PROJECT_HEADER, JudgeUnavailable, tenant_level_project_id
from judge_vllm import make_judge

ROUTER = "https://router.test/inference-router"
TENANT = "0195f48b-d000-7000-8000-000000000100"
TENANT_PROJECT = "00100000-0000-0008-0007-000db84f5910"
# A literal copy on purpose: the mock answers JSON ONLY for this exact system prompt, so a
# change to PREFLIGHT_SYSTEM makes the first test fail (pong -> JudgeUnavailable) instead of
# comparing the constant with itself.
GRADING_PROMPT = 'You are a grading API. Reply with one JSON object and nothing else: {"ok": true}'


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> BenchConfig:
    token = tmp_path / "licenses.env"
    token.write_text("VLLM_LICENSE_TOKEN=tok\n")
    monkeypatch.setenv("STRATA_BENCH_JUDGE_PROTOCOL", "router")
    monkeypatch.setenv("STRATA_BENCH_JUDGE_URL", ROUTER)
    monkeypatch.setenv("STRATA_BENCH_JUDGE_TOKEN_FILE", str(token))
    monkeypatch.setenv("STRATA_BENCH_JUDGE_RETRIES", "0")
    return BenchConfig()


def _in_one_loop(coro: Coroutine[Any, Any, None]) -> None:
    """Judge + its AsyncClient live in one event loop (an httpx client is loop-affine)."""
    asyncio.run(coro)


def test_preflight_asks_in_the_grading_role(cfg: BenchConfig) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        system = body["messages"][0]["content"]
        content = '{"ok": true}' if system == GRADING_PROMPT else "pong"
        return httpx.Response(
            200, json={"model": "local-llm", "choices": [{"message": {"content": content}}]}
        )

    async def go() -> None:
        judge, http = make_judge(cfg)
        try:
            await run.preflight_judge(judge)
        finally:
            await http.aclose()

    with respx.mock(base_url=ROUTER) as mock:
        mock.get("/api/whoami").respond(200, json={"active": True, "tenant_id": TENANT})
        mock.post("/api/chat/completions").mock(side_effect=handler)
        _in_one_loop(go())

    assert seen, "the preflight made no call"
    assert seen[0]["messages"][0]["content"] == run.PREFLIGHT_SYSTEM


def test_preflight_still_rejects_a_non_json_reply(cfg: BenchConfig) -> None:
    """A word association is not a verdict: the pass above must not come from a laxer gate."""
    seen: list[dict[str, Any]] = []

    def pong_only(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"model": "local-llm", "choices": [{"message": {"content": "pong"}}]}
        )

    last_error: list[str | None] = []

    async def go() -> None:
        judge, http = make_judge(cfg)
        try:
            with pytest.raises(JudgeUnavailable):
                await run.preflight_judge(judge)
            last_error.append(judge.last_error)
        finally:
            await http.aclose()

    with respx.mock(base_url=ROUTER) as mock:
        mock.get("/api/whoami").respond(200, json={"active": True, "tenant_id": TENANT})
        mock.post("/api/chat/completions").mock(side_effect=pong_only)
        _in_one_loop(go())

    assert seen, "the call never reached the judge transport"
    assert last_error and "unparseable" in (last_error[0] or "")


def _reply(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={"model": "local-llm", "choices": [{"message": {"content": "yes"}}]},
    )


def test_router_completion_sends_the_tenant_level_project_header(cfg: BenchConfig) -> None:
    """The judge derives X-Project-Id once from the router's verified licence tenant."""
    seen: list[httpx.Request] = []

    def post(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _reply(request)

    async def go() -> None:
        judge, http = make_judge(cfg)
        try:
            await asyncio.gather(judge.complete("SYS", "USER"), judge.complete("SYS", "USER"))
        finally:
            await http.aclose()

    with respx.mock(base_url=ROUTER) as mock:
        whoami = mock.get("/api/whoami").respond(200, json={"active": True, "tenant_id": TENANT})
        mock.post("/api/chat/completions").mock(side_effect=post)
        _in_one_loop(go())

    assert whoami.call_count == 1, "whoami is resolved once per judge, not per call"
    assert len(seen) == 2
    for request in seen:
        assert request.headers[PROJECT_HEADER] == TENANT_PROJECT


def test_explicit_project_id_skips_whoami(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    token = tmp_path / "licenses.env"
    token.write_text("VLLM_LICENSE_TOKEN=tok\n")
    monkeypatch.setenv("STRATA_BENCH_JUDGE_PROTOCOL", "router")
    monkeypatch.setenv("STRATA_BENCH_JUDGE_URL", ROUTER)
    monkeypatch.setenv("STRATA_BENCH_JUDGE_TOKEN_FILE", str(token))
    monkeypatch.setenv("STRATA_BENCH_JUDGE_PROJECT_ID", TENANT_PROJECT)
    cfg = BenchConfig()
    assert cfg.judge_project_id == TENANT_PROJECT
    seen: list[httpx.Request] = []

    def post(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _reply(request)

    async def go() -> None:
        judge, http = make_judge(cfg)
        try:
            await judge.complete("SYS", "USER")
        finally:
            await http.aclose()

    with respx.mock(base_url=ROUTER, assert_all_called=False) as mock:
        whoami = mock.get("/api/whoami").respond(200, json={"active": True, "tenant_id": TENANT})
        mock.post("/api/chat/completions").mock(side_effect=post)
        _in_one_loop(go())

    assert whoami.call_count == 0
    assert seen[0].headers[PROJECT_HEADER] == TENANT_PROJECT


def test_whoami_failure_keeps_grading_without_a_project_header(
    cfg: BenchConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[httpx.Request] = []

    def post(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _reply(request)

    async def go() -> None:
        judge, http = make_judge(cfg)
        try:
            await judge.complete("SYS", "USER")
        finally:
            await http.aclose()

    with respx.mock(base_url=ROUTER) as mock:
        mock.get("/api/whoami").respond(503, json={"error": "unavailable"})
        mock.post("/api/chat/completions").mock(side_effect=post)
        _in_one_loop(go())

    assert "x-project-id" not in seen[0].headers
    assert "X-Project-Id not attached" in capsys.readouterr().err


def test_explicit_project_id_must_be_a_uuid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    token = tmp_path / "licenses.env"
    token.write_text("VLLM_LICENSE_TOKEN=tok\n")
    monkeypatch.setenv("STRATA_BENCH_JUDGE_PROTOCOL", "router")
    monkeypatch.setenv("STRATA_BENCH_JUDGE_URL", ROUTER)
    monkeypatch.setenv("STRATA_BENCH_JUDGE_TOKEN_FILE", str(token))
    monkeypatch.setenv("STRATA_BENCH_JUDGE_PROJECT_ID", "not-a-uuid")
    with pytest.raises(ValueError, match="STRATA_BENCH_JUDGE_PROJECT_ID"):
        BenchConfig()
    monkeypatch.setenv("STRATA_BENCH_JUDGE_PROJECT_ID", "00000000-0000-0000-0000-000000000000")
    with pytest.raises(ValueError, match="nil"):
        BenchConfig()


def test_tenant_level_project_id_matches_the_billing_vector() -> None:
    assert tenant_level_project_id(TENANT) == TENANT_PROJECT
    assert tenant_level_project_id(TENANT_PROJECT) == TENANT, "an involution"
    assert tenant_level_project_id("not-a-uuid") is None
    assert tenant_level_project_id("00000000-0000-0000-0000-000000000000") is None
