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
from judge import JudgeUnavailable
from judge_vllm import make_judge

ROUTER = "https://router.test/inference-router"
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
        mock.post("/api/chat/completions").mock(side_effect=pong_only)
        _in_one_loop(go())

    assert seen, "the call never reached the judge transport"
    assert last_error and "unparseable" in (last_error[0] or "")
