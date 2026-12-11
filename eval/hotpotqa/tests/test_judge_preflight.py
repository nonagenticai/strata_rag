"""The judge preflight must ask the way the scorer asks.

Measured 2026-12-11: the old probe (`'Reply with ONLY this JSON: {"ok": true}'` / `ping`) was
answered `pong` by `local-llm`, while the REAL grading prompts parse fine. A preflight that
fails a working judge blocks the benchmark; these tests pin the grading-role prompt and keep the
non-JSON rejection honest.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import respx

import run
from config import BenchConfig
from judge import JudgeUnavailable
from judge_vllm import make_judge

ROUTER = "https://router.test/inference-router"


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> BenchConfig:
    token = tmp_path / "licenses.env"
    token.write_text("VLLM_LICENSE_TOKEN=tok\n")
    monkeypatch.setenv("STRATA_BENCH_JUDGE_PROTOCOL", "router")
    monkeypatch.setenv("STRATA_BENCH_JUDGE_URL", ROUTER)
    monkeypatch.setenv("STRATA_BENCH_JUDGE_TOKEN_FILE", str(token))
    monkeypatch.setenv("STRATA_BENCH_JUDGE_RETRIES", "0")
    return BenchConfig()


def _reply(seen: list[dict[str, object]]) -> object:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        system = body["messages"][0]["content"]
        content = '{"ok": true}' if "grading" in system.lower() else "pong"
        return httpx.Response(
            200, json={"model": "local-llm", "choices": [{"message": {"content": content}}]}
        )

    return handler


def test_preflight_asks_in_the_grading_role(cfg: BenchConfig) -> None:
    seen: list[dict[str, object]] = []
    with respx.mock(base_url=ROUTER) as mock:
        mock.post("/api/chat/completions").mock(side_effect=_reply(seen))
        judge, http = make_judge(cfg)
        asyncio.run(run.preflight_judge(judge))
        asyncio.run(http.aclose())

    assert seen, "the preflight made no call"
    system = seen[0]["messages"][0]["content"]  # type: ignore[index]
    assert system == run.PREFLIGHT_SYSTEM
    assert "grading" in system.lower() and "json" in system.lower()


def test_preflight_still_rejects_a_non_json_reply(cfg: BenchConfig) -> None:
    """A word association is not a verdict: the pass above must not come from a laxer gate."""
    seen: list[dict[str, object]] = []

    def pong_only(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"model": "local-llm", "choices": [{"message": {"content": "pong"}}]}
        )

    with respx.mock(base_url=ROUTER) as mock:
        mock.post("/api/chat/completions").mock(side_effect=pong_only)
        judge, http = make_judge(cfg)
        with pytest.raises(JudgeUnavailable):
            asyncio.run(run.preflight_judge(judge))
        asyncio.run(http.aclose())
