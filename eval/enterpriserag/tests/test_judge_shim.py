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

    def __init__(self, *, status: int = 200, content: str = "yes", fail: bool = False) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers_seen: list[dict[str, str]] = []
        self.status = status
        self.content = content
        self.fail = fail
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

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
