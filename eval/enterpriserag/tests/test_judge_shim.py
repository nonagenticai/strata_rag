"""judge_shim.py: Anthropic-Messages bridge over the estate's OpenAI chat completions."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

import judge_shim
from judge_shim import (
    ShimConfig,
    ShimConfigError,
    anthropic_message,
    anthropic_to_chat,
    encode_sse,
    make_server,
    parse_licences_file,
    sse_events,
)


def _cfg(**overrides: Any) -> ShimConfig:
    base: dict[str, Any] = {
        "upstream_url": "http://127.0.0.1:1",
        "model": "local-llm",
        "token": "test-token",
        "max_tokens": 2048,
        "temperature": 0.0,
        "timeout_s": 5.0,
    }
    base.update(overrides)
    return ShimConfig(**base)


class _Upstream:
    """A tiny OpenAI /v1/chat/completions stand-in that records each request."""

    def __init__(
        self,
        *,
        status: int = 200,
        content: str = "yes",
        fail: bool = False,
        whoami_tenant: str | None = None,
        whoami_status: int = 200,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers_seen: list[dict[str, str]] = []
        self.get_requests: list[str] = []
        self.get_headers: list[dict[str, str]] = []
        self.status = status
        self.content = content
        self.fail = fail
        self.whoami_tenant = whoami_tenant
        self.whoami_status = whoami_status
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                upstream.get_requests.append(self.path)
                upstream.get_headers.append(dict(self.headers))
                if self.path != "/api/whoami" or upstream.whoami_tenant is None:
                    body = b'{"error":"not found"}'
                    code = 404
                elif upstream.whoami_status != 200:
                    body = b'{"error":"unavailable"}'
                    code = upstream.whoami_status
                else:
                    body = json.dumps(
                        {"active": True, "tenant_id": upstream.whoami_tenant}
                    ).encode()
                    code = 200
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                upstream.requests.append(json.loads(raw.decode("utf-8")))
                upstream.headers_seen.append(dict(self.headers))
                if upstream.fail:
                    body = json.dumps({"error": {"message": "boom"}}).encode()
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                reply = {
                    "id": "chatcmpl-1",
                    "model": "local-llm",
                    "choices": [{"message": {"role": "assistant", "content": upstream.content}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3},
                }
                body = json.dumps(reply).encode()
                self.send_response(upstream.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _shim(cfg: ShimConfig) -> tuple[ThreadingHTTPServer, judge_shim.JudgeShim, str]:
    server, shim = make_server(cfg, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, shim, f"http://127.0.0.1:{server.server_address[1]}"


def test_parse_licences_file_reads_key_and_ignores_comments(tmp_path: Path) -> None:
    path = tmp_path / "licenses.env"
    path.write_text(
        "# comment\nOTHER=nope\nexport VLLM_LICENSE_TOKEN='abc-123'\nEMPTY=\n",
        encoding="utf-8",
    )
    assert parse_licences_file(path, "VLLM_LICENSE_TOKEN") == "abc-123"
    with pytest.raises(ShimConfigError, match="MISSING not found"):
        parse_licences_file(path, "MISSING")


def test_anthropic_to_chat_flattens_blocks_and_clamps_max_tokens() -> None:
    body = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 64000,
        "temperature": 1.0,
        "system": [{"type": "text", "text": "sys"}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "final"},
        ],
    }
    chat = anthropic_to_chat(body, _cfg(max_tokens=2048))
    assert chat["model"] == "local-llm"
    assert chat["max_tokens"] == 2048
    assert chat["temperature"] == 0.0
    assert chat["chat_template_kwargs"] == {"enable_thinking": False}
    assert chat["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "final"},
    ]


def test_anthropic_to_chat_keeps_a_smaller_max_tokens() -> None:
    body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 500}
    assert anthropic_to_chat(body, _cfg(max_tokens=2048))["max_tokens"] == 500


def test_anthropic_to_chat_rejects_empty_messages() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        anthropic_to_chat({"messages": []}, _cfg())


def test_sse_events_carry_anthropic_stream_shape() -> None:
    payload = encode_sse(sse_events("msg_1", "local-llm", "yes", 11, 3)).decode("utf-8")
    events = [block for block in payload.split("\n\n") if block.strip()]
    kinds = [block.splitlines()[0].split(": ", 1)[1] for block in events]
    assert kinds == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    data = [json.loads(block.splitlines()[1].split(": ", 1)[1]) for block in events]
    assert data[0]["message"]["usage"] == {"input_tokens": 11, "output_tokens": 0}
    assert data[0]["message"]["role"] == "assistant"
    assert data[2]["delta"] == {"type": "text_delta", "text": "yes"}
    assert data[4]["usage"]["output_tokens"] == 3
    assert data[5] == {"type": "message_stop"}


def test_http_stream_roundtrip_and_upstream_body() -> None:
    upstream = _Upstream(content="verdict text")
    server, shim, base = _shim(_cfg(upstream_url=upstream.url, max_tokens=2048))
    try:
        resp = httpx.post(
            f"{base}/v1/messages",
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 64000,
                "stream": True,
                "system": "be a judge",
                "messages": [{"role": "user", "content": "grade this"}],
            },
            timeout=5.0,
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/event-stream"
        assert "verdict text" in resp.text
        assert "event: message_stop" in resp.text
        assert len(upstream.requests) == 1
        sent = upstream.requests[0]
        assert sent["model"] == "local-llm"
        assert sent["max_tokens"] == 2048
        assert sent["temperature"] == 0.0
        assert sent["chat_template_kwargs"] == {"enable_thinking": False}
        assert sent["messages"] == [
            {"role": "system", "content": "be a judge"},
            {"role": "user", "content": "grade this"},
        ]
        assert upstream.headers_seen[0]["Authorization"] == "Bearer test-token"
        assert shim.requests == 1
    finally:
        server.shutdown()
        server.server_close()
        shim.close()
        upstream.close()


def test_http_non_stream_returns_anthropic_message() -> None:
    upstream = _Upstream(content="json body")
    server, shim, base = _shim(_cfg(upstream_url=upstream.url))
    try:
        resp = httpx.post(
            f"{base}/v1/messages",
            json={"messages": [{"role": "user", "content": "q"}], "max_tokens": 64},
            timeout=5.0,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "message"
        assert data["content"] == [{"type": "text", "text": "json body"}]
        assert data["usage"] == {"input_tokens": 11, "output_tokens": 3}
    finally:
        server.shutdown()
        server.server_close()
        shim.close()
        upstream.close()


def test_http_upstream_failure_is_502() -> None:
    upstream = _Upstream(fail=True)
    server, shim, base = _shim(_cfg(upstream_url=upstream.url))
    try:
        resp = httpx.post(
            f"{base}/v1/messages",
            json={"messages": [{"role": "user", "content": "q"}], "max_tokens": 64},
            timeout=5.0,
        )
        assert resp.status_code == 502
        assert resp.json()["type"] == "error"
        assert shim.errors == 1
    finally:
        server.shutdown()
        server.server_close()
        shim.close()
        upstream.close()


def test_http_rejects_bad_json_and_health_answers() -> None:
    server, shim, base = _shim(_cfg())
    try:
        bad = httpx.post(f"{base}/v1/messages", content=b"not json", timeout=5.0)
        assert bad.status_code == 400
        missing = httpx.post(f"{base}/v1/messages", json={"messages": []}, timeout=5.0)
        assert missing.status_code == 400
        health = httpx.get(f"{base}/health", timeout=5.0)
        assert health.status_code == 200
        assert health.json()["ok"] is True
    finally:
        server.shutdown()
        server.server_close()
        shim.close()


def test_anthropic_message_shape() -> None:
    msg = anthropic_message("msg_1", "local-llm", "hi", 2, 1)
    assert msg["type"] == "message"
    assert msg["content"] == [{"type": "text", "text": "hi"}]
    assert msg["stop_reason"] == "end_turn"


def test_upstream_url_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ERB_JUDGE_UPSTREAM_URL", raising=False)
    with pytest.raises(SystemExit):
        judge_shim.parse_args(["--port", "18096"])
    with pytest.raises(ShimConfigError, match="upstream URL"):
        ShimConfig(upstream_url="")


def test_upstream_url_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ERB_JUDGE_UPSTREAM_URL", "https://router.test/api/chat/completions")
    args = judge_shim.parse_args(["--port", "18096"])
    assert args.upstream_url == "https://router.test/api/chat/completions"


TENANT = "0195f48b-d000-7000-8000-000000000100"
TENANT_PROJECT = "00100000-0000-0008-0007-000db84f5910"


def _chat(upstream: _Upstream, cfg: ShimConfig) -> tuple[int, dict[str, str]]:
    server, shim, base = _shim(cfg)
    try:
        resp = httpx.post(
            f"{base}/v1/messages",
            json={"messages": [{"role": "user", "content": "grade"}], "max_tokens": 64},
            timeout=5.0,
        )
        assert resp.status_code == 200, resp.text
    finally:
        server.shutdown()
        server.server_close()
        shim.close()
    return len(upstream.requests), dict(upstream.headers_seen[-1])


def test_router_upstream_derives_project_id_from_whoami() -> None:
    upstream = _Upstream(content="verdict", whoami_tenant=TENANT)
    try:
        cfg = _cfg(upstream_url=f"{upstream.url}/api/chat/completions")
        assert cfg.whoami_url() == f"{upstream.url}/api/whoami"
        server, shim, base = _shim(cfg)
        try:
            for question in ("grade one", "grade two"):
                resp = httpx.post(
                    f"{base}/v1/messages",
                    json={"messages": [{"role": "user", "content": question}]},
                    timeout=5.0,
                )
                assert resp.status_code == 200, resp.text
        finally:
            server.shutdown()
            server.server_close()
            shim.close()
        assert upstream.get_requests == ["/api/whoami"], "whoami is resolved once per shim"
        assert upstream.get_headers[0]["Authorization"] == "Bearer test-token"
        assert upstream.headers_seen[0]["X-Project-Id"] == TENANT_PROJECT
        assert upstream.headers_seen[1]["X-Project-Id"] == TENANT_PROJECT
    finally:
        upstream.close()


def test_explicit_project_id_is_sent_without_whoami() -> None:
    upstream = _Upstream(content="verdict", whoami_tenant=TENANT)
    try:
        cfg = _cfg(
            upstream_url=f"{upstream.url}/api/chat/completions",
            project_id=TENANT_PROJECT,
        )
        _chat(upstream, cfg)
        assert upstream.get_requests == [], "an explicit project id needs no whoami call"
        assert upstream.headers_seen[0]["X-Project-Id"] == TENANT_PROJECT
    finally:
        upstream.close()


def test_whoami_failure_leaves_the_judge_working_without_a_project() -> None:
    upstream = _Upstream(content="verdict", whoami_tenant=TENANT, whoami_status=503)
    try:
        cfg = _cfg(upstream_url=f"{upstream.url}/api/chat/completions")
        _chat(upstream, cfg)
        assert upstream.get_requests == ["/api/whoami"]
        assert "X-Project-Id" not in upstream.headers_seen[0]
    finally:
        upstream.close()


def test_plain_openai_upstream_sends_no_project_header() -> None:
    upstream = _Upstream(content="verdict")
    try:
        cfg = _cfg(upstream_url=upstream.url)
        assert cfg.whoami_url() is None
        _chat(upstream, cfg)
        assert upstream.get_requests == []
        assert "X-Project-Id" not in upstream.headers_seen[0]
    finally:
        upstream.close()


def test_project_id_must_be_a_uuid() -> None:
    with pytest.raises(ShimConfigError, match="UUID"):
        _cfg(project_id="not-a-uuid")
    with pytest.raises(ShimConfigError, match="nil"):
        _cfg(project_id="00000000-0000-0000-0000-000000000000")


def test_project_id_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ERB_JUDGE_UPSTREAM_URL", "https://router.test/api/chat/completions")
    monkeypatch.setenv("ERB_JUDGE_PROJECT_ID", TENANT_PROJECT)
    args = judge_shim.parse_args(["--port", "18096"])
    assert args.project_id == TENANT_PROJECT
    with pytest.raises(SystemExit):
        judge_shim.parse_args(["--port", "18096", "--project-id", "nope"])


def test_tenant_level_project_id_matches_the_billing_vector() -> None:
    assert judge_shim.tenant_level_project_id(TENANT) == TENANT_PROJECT
    assert judge_shim.tenant_level_project_id(TENANT_PROJECT) == TENANT
    assert judge_shim.tenant_level_project_id("not-a-uuid") is None
