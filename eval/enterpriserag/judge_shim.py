"""Local Anthropic-Messages bridge for ERB's official scorer (no external provider key).

EnterpriseRAG-Bench's scorer picks its LLM through ``LLM_PROVIDER`` and its own SDK client:
``LLM_PROVIDER=anthropic`` builds ``anthropic.Anthropic(api_key=...)`` and calls
``client.messages.stream(...)``, and the Anthropic SDK honors ``ANTHROPIC_BASE_URL``. This module
serves the small slice of ``POST /v1/messages`` that ERB uses (streaming SSE and non-streaming
JSON) and translates each call to one non-streaming ``POST <upstream>/v1/chat/completions`` — the
estate inference-router (``model: local-llm``, thinking off) that every HotpotQA record's judge
used — so the official scorer runs with no OpenAI/Anthropic key and the judge model is an estate
model, recorded as such in the results. The upstream base is supplied by the caller through
``--upstream-url`` or ``ERB_JUDGE_UPSTREAM_URL``; no default is checked in because this
repository is public.

ERB's Anthropic client hardcodes ``max_tokens = 64000``; the shim clamps it to ``--max-tokens``
(default 2048) because the served model rejects a request larger than its context.

Billing attribution: the router records a cost event's `project_id` from `X-Project-Id`, and an
upstream call without it bills to NULL_PROJECT_ID. Give the shim an explicit project id with
``--project-id`` or ``ERB_JUDGE_PROJECT_ID`` (a canonical non-nil UUID); otherwise, when the
upstream chat URL is the router's ``/api/chat/completions``, the shim asks the router's
``GET /api/whoami`` for the licence's tenant and sends billing's tenant-level project id (the
tenant uuid's 32 hex digits reversed). A whoami failure warns on stderr and the judge keeps
working without the header; no project id is invented.

Run the shim beside the scorer:

    cd eval/enterpriserag
    export ERB_JUDGE_UPSTREAM_URL=https://<internal-router-host>/api/chat/completions
    uv run python judge_shim.py --port 18096 &
    LLM_PROVIDER=anthropic LLM_API_KEY=shim LLM_MODEL_NAME=local-llm \\
    CHEAP_LLM_MODEL_NAME=local-llm ANTHROPIC_BASE_URL=http://127.0.0.1:18096 \\
    uv run python score.py --erb-repo ~/src/EnterpriseRAG-Bench \\
        --answers runs/full/answers.jsonl --out runs/full/score.json

The bearer licence token is read from a file (strata's ``KEY=value`` licences format, default
``~/.config/strata-rag/licenses.env`` key ``VLLM_LICENSE_TOKEN``), never from argv and never
printed. The shim listens on loopback only; it is a benchmark utility, not a service.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18096
DEFAULT_MODEL = "local-llm"
DEFAULT_TOKEN_FILE = "~/.config/strata-rag/licenses.env"
DEFAULT_TOKEN_KEY = "VLLM_LICENSE_TOKEN"
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT_S = 180.0
CHAT_PATH = "/v1/chat/completions"
WHOAMI_PATH = "/api/whoami"
PROJECT_HEADER = "X-Project-Id"


class ShimConfigError(RuntimeError):
    """The shim cannot be configured (missing token, bad upstream URL)."""


def tenant_level_project_id(tenant_id: str) -> str | None:
    """Billing's tenant-level project id for a project-less caller (owner ruling 2026-10-07).

    The tenant uuid's 32 hex digits reversed, re-formatted 8-4-4-4-12. An involution, and a
    canonical non-nil uuid, or ``None`` when the input is not a usable tenant uuid. Fixed
    vector: ``0195f48b-d000-7000-8000-000000000100`` ->
    ``00100000-0000-0008-0007-000db84f5910``.
    """
    try:
        tenant = uuid.UUID(tenant_id)
    except (ValueError, AttributeError, TypeError):
        return None
    if tenant.int == 0:
        return None
    return str(uuid.UUID(hex=tenant.hex[::-1]))


def validate_project_id(value: str) -> str:
    """Reject a malformed explicit project id at configuration time."""
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise ShimConfigError(f"project id {value!r} must be a canonical UUID") from exc
    if parsed.int == 0:
        raise ShimConfigError("project id must not be the nil UUID")
    return value


@dataclass(frozen=True)
class ShimConfig:
    upstream_url: str
    model: str = DEFAULT_MODEL
    token: str = ""
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    timeout_s: float = DEFAULT_TIMEOUT_S
    verbose: bool = False
    project_id: str = ""

    def __post_init__(self) -> None:
        if not self.upstream_url.strip():
            raise ShimConfigError(
                "an upstream URL is required: pass --upstream-url or set ERB_JUDGE_UPSTREAM_URL"
            )
        if self.project_id:
            validate_project_id(self.project_id)

    def chat_url(self) -> str:
        base = self.upstream_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + CHAT_PATH

    def whoami_url(self) -> str | None:
        """The router's ``/api/whoami`` URL when the upstream is the router chat route."""
        parsed = urlparse(self.chat_url())
        suffix = "/api/chat/completions"
        path = parsed.path.rstrip("/")
        if not path.endswith(suffix):
            return None
        return parsed._replace(path=path[: -len(suffix)] + WHOAMI_PATH).geturl()


def parse_licences_file(path: Path, key: str) -> str:
    """Read ``key`` from a strata-format licences file (``KEY=value`` lines, # comments)."""
    try:
        text = path.expanduser().read_text(encoding="utf-8")
    except OSError as exc:
        raise ShimConfigError(f"cannot read token file {path}: {exc}") from exc
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if value:
            return value
    raise ShimConfigError(f"{key} not found in {path}")


def resolve_token(token_file: str, token_key: str) -> str:
    env_token = os.environ.get("ERB_JUDGE_TOKEN", "").strip()
    if env_token:
        return env_token
    path = Path(os.environ.get("ERB_JUDGE_TOKEN_FILE", token_file))
    key = os.environ.get("ERB_JUDGE_TOKEN_KEY", token_key)
    return parse_licences_file(path, key)


def _content_text(content: Any) -> str:
    """Flatten an Anthropic content field (string or block list) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def anthropic_to_chat(body: dict[str, Any], cfg: ShimConfig) -> dict[str, Any]:
    """Translate an Anthropic /v1/messages request body to an OpenAI chat body."""
    messages: list[dict[str, str]] = []
    system = body.get("system")
    if system is not None:
        text = _content_text(system)
        if text:
            messages.append({"role": "system", "content": text})
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages must be a non-empty list")
    for item in raw_messages:
        if not isinstance(item, dict):
            raise ValueError("each message must be an object")
        role = item.get("role")
        if role not in ("user", "assistant"):
            raise ValueError(f"unsupported role: {role!r}")
        messages.append({"role": role, "content": _content_text(item.get("content", ""))})

    requested = body.get("max_tokens")
    max_tokens = cfg.max_tokens
    if isinstance(requested, int) and requested > 0:
        max_tokens = min(requested, cfg.max_tokens)

    return {
        "model": cfg.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": cfg.temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _usage(data: dict[str, Any]) -> tuple[int, int]:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return (0, 0)
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    return (
        prompt if isinstance(prompt, int) and prompt >= 0 else 0,
        completion if isinstance(completion, int) and completion >= 0 else 0,
    )


def extract_reply(data: dict[str, Any]) -> tuple[str, int, int]:
    """Return ``(text, input_tokens, output_tokens)`` from an OpenAI chat reply."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("upstream reply has no choices")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    text = content if isinstance(content, str) else ""
    prompt_tokens, completion_tokens = _usage(data)
    return text, prompt_tokens, completion_tokens


def anthropic_message(
    message_id: str, model: str, text: str, input_tokens: int, output_tokens: int
) -> dict[str, Any]:
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


def sse_events(
    message_id: str, model: str, text: str, input_tokens: int, output_tokens: int
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Anthropic Messages streaming events for one complete text reply."""
    yield (
        "message_start",
        {
            "type": "message_start",
            "message": anthropic_message(message_id, model, "", input_tokens, 0),
        },
    )
    yield (
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    )
    if text:
        yield (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        )
    yield ("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield (
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        },
    )
    yield ("message_stop", {"type": "message_stop"})


def encode_sse(events: Iterator[tuple[str, dict[str, Any]]]) -> bytes:
    chunks: list[str] = []
    for event, payload in events:
        chunks.append(f"event: {event}\ndata: {json.dumps(payload)}\n\n")
    return "".join(chunks).encode("utf-8")


class JudgeShim:
    """Upstream-calling core shared by the HTTP handler and tests."""

    def __init__(self, cfg: ShimConfig, http: httpx.Client | None = None) -> None:
        self.cfg = cfg
        self._http = http or httpx.Client(timeout=cfg.timeout_s)
        self._owns_http = http is None
        self._lock = threading.Lock()
        self._attr_lock = threading.Lock()
        self._attribution_headers: dict[str, str] | None = None
        self.requests = 0
        self.errors = 0

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def attribution_headers(self) -> dict[str, str]:
        """The billing attribution headers for an upstream call, resolved once."""
        with self._attr_lock:
            if self._attribution_headers is not None:
                return self._attribution_headers
            headers: dict[str, str] = {}
            if self.cfg.project_id:
                headers[PROJECT_HEADER] = self.cfg.project_id
            else:
                url = self.cfg.whoami_url()
                if url is not None and self.cfg.token:
                    try:
                        resp = self._http.get(
                            url,
                            headers={"Authorization": f"Bearer {self.cfg.token}"},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        if not isinstance(data, dict) or data.get("active") is not True:
                            raise ValueError("whoami did not report an active licence")
                        raw_tenant = data.get("tenant_id")
                        project = (
                            tenant_level_project_id(raw_tenant)
                            if isinstance(raw_tenant, str)
                            else None
                        )
                        if project is None:
                            raise ValueError("whoami returned no usable tenant_id")
                        headers[PROJECT_HEADER] = project
                    except Exception as exc:  # attribution must not break the judge
                        print(
                            f"[judge_shim] {PROJECT_HEADER} not attached: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
            self._attribution_headers = headers
            return headers

    def call_upstream(self, chat_body: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.token}",
        }
        headers.update(self.attribution_headers())
        resp = self._http.post(self.cfg.chat_url(), json=chat_body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("upstream reply is not a JSON object")
        return data

    def handle_messages(self, body: dict[str, Any]) -> tuple[int, bytes, str]:
        """Return ``(status, payload, content_type)`` for one /v1/messages request."""
        try:
            chat_body = anthropic_to_chat(body, self.cfg)
        except ValueError as exc:
            return self._error(400, "invalid_request_error", str(exc))
        with self._lock:
            self.requests += 1
        if self.cfg.verbose:
            requested_model = body.get("model")
            print(
                f"[judge_shim] request #{self.requests} model={requested_model!r} "
                f"-> {self.cfg.model!r} messages={len(chat_body['messages'])} "
                f"max_tokens={chat_body['max_tokens']}",
                file=sys.stderr,
                flush=True,
            )
        try:
            data = self.call_upstream(chat_body)
            text, input_tokens, output_tokens = extract_reply(data)
        except Exception as exc:
            with self._lock:
                self.errors += 1
            return self._error(502, "api_error", f"upstream failed: {exc}")

        message_id = f"msg_{uuid.uuid4().hex[:24]}"
        model = self.cfg.model
        if body.get("stream"):
            payload = encode_sse(sse_events(message_id, model, text, input_tokens, output_tokens))
            return 200, payload, "text/event-stream"
        message = anthropic_message(message_id, model, text, input_tokens, output_tokens)
        return 200, json.dumps(message).encode("utf-8"), "application/json"

    @staticmethod
    def _error(status: int, kind: str, message: str) -> tuple[int, bytes, str]:
        payload = {"type": "error", "error": {"type": kind, "message": message}}
        return status, json.dumps(payload).encode("utf-8"), "application/json"


def _handler_class(shim: JudgeShim) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "erb-judge-shim/1"
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if shim.cfg.verbose:
                super().log_message(format, *args)

        def _send(self, status: int, payload: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/health":
                body = json.dumps({"ok": True, "requests": shim.requests}).encode("utf-8")
                self._send(200, body, "application/json")
                return
            self._send(404, b'{"error":"not found"}', "application/json")

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/v1/messages":
                self._send(404, b'{"error":"not found"}', "application/json")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                status, payload, content_type = JudgeShim._error(
                    400, "invalid_request_error", "body must be JSON"
                )
                self._send(status, payload, content_type)
                return
            if not isinstance(body, dict):
                status, payload, content_type = JudgeShim._error(
                    400, "invalid_request_error", "body must be a JSON object"
                )
                self._send(status, payload, content_type)
                return
            status, payload, content_type = shim.handle_messages(body)
            self._send(status, payload, content_type)

    return Handler


def make_server(cfg: ShimConfig, host: str, port: int) -> tuple[ThreadingHTTPServer, JudgeShim]:
    shim = JudgeShim(cfg)
    server = ThreadingHTTPServer((host, port), _handler_class(shim))
    server.daemon_threads = True
    return server, shim


def _build_config(args: argparse.Namespace) -> ShimConfig:
    token = resolve_token(args.token_file, args.token_key)
    return ShimConfig(
        upstream_url=args.upstream_url,
        model=args.model,
        token=token,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout_s=args.timeout_s,
        verbose=args.verbose,
        project_id=args.project_id,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Anthropic-Messages judge bridge for ERB scoring")
    ap.add_argument("--host", default=DEFAULT_HOST, help="listen address (default loopback)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument(
        "--upstream-url",
        default=os.environ.get("ERB_JUDGE_UPSTREAM_URL", "").strip(),
        help=(
            "OpenAI-compatible base URL for the estate inference-router (required; or set "
            "ERB_JUDGE_UPSTREAM_URL; no default is checked in)"
        ),
    )
    ap.add_argument("--model", default=os.environ.get("ERB_JUDGE_MODEL", DEFAULT_MODEL))
    ap.add_argument("--token-file", default=DEFAULT_TOKEN_FILE)
    ap.add_argument("--token-key", default=DEFAULT_TOKEN_KEY)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument(
        "--project-id",
        default=os.environ.get("ERB_JUDGE_PROJECT_ID", "").strip(),
        help=(
            "billing project UUID to send as X-Project-Id (or set ERB_JUDGE_PROJECT_ID); when "
            "unset, the router's /api/whoami derives the tenant-level project id from the token"
        ),
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if not args.upstream_url:
        ap.error("--upstream-url is required unless ERB_JUDGE_UPSTREAM_URL is set")
    if args.port < 1 or args.port > 65535:
        ap.error("--port must be 1..65535")
    if args.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    if args.project_id:
        try:
            validate_project_id(args.project_id)
        except ShimConfigError as exc:
            ap.error(f"--project-id: {exc}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = _build_config(args)
    except ShimConfigError as exc:
        print(f"judge_shim: {exc}", file=sys.stderr)
        return 2
    server, shim = make_server(cfg, args.host, args.port)
    host, port = server.server_address[0], server.server_address[1]
    parsed = urlparse(cfg.chat_url())
    print(
        f"judge_shim listening on http://{host}:{port}/v1/messages -> "
        f"{parsed.scheme}://{parsed.netloc}{parsed.path} model={cfg.model} "
        f"max_tokens<={cfg.max_tokens}",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        shim.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
