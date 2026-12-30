"""Answer-only replay: recorded sources -> the server's synthesis prompt -> chat -> ERB answers.

The answer stage is replayed without retrieval: each question's prompt is rendered from a
*snapshot* (``snapshot.py``: the documents that would be in the answer prompt, with their chunks)
using the exact prompt format the strata server builds (``src/ask.rs``), sent to the same chat
model, and post-processed the same way the server does (the trailing ``Short answer:`` line is
split off; citations are read from the ``[n]`` markers). The output is an ERB ``answers.jsonl``
that ``score.py`` scores with the official scorer.

Two snapshot sources:

* ``--snapshot FILE`` — a recorded snapshot JSONL (from ``replay_retrieval.py --snapshot-out`` or
  built by hand): the documents a run's retrieval put in the answer prompt.
* ``--gold-only`` — the oracle: each question's gold document(s) (``expected_doc_ids``), fetched
  from the bench corpus Postgres, as the only prompt source. It measures the answer-stage ceiling
  of a bucket with perfect retrieval: how much of the loss retrieval can never fix.

    uv run python replay_answer.py --gold-only --ids zero50.json \\
        --prompt v11 --out runs/oracle_v11

    uv run python replay_answer.py --snapshot runs/pilot/snapshot.jsonl \\
        --prompt v11 --out runs/answer_pilot
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from constants import QUESTIONS_FILE
from prompts import (
    FACT_QUOTES_PROMPT,
    PROMPTS,
    SOURCE_MATCH_PROMPT,
    VERIFY_CHECKLIST_PROMPT,
    VERIFY_PROMPTS,
    resolve_prompt,
)
from questions import Question, load_questions
from snapshot import (
    DEFAULT_CONTEXT_MAX_CHARS,
    DEFAULT_EXPANSION_FAIR,
    Chunk,
    Doc,
    PgCorpus,
    PgCorpusError,
    SnapshotRow,
    extract_citations,
    gold_snapshot_rows,
    included_chunks_for_documents,
    limit_snapshot_rows,
    load_snapshot,
    render_messages,
    source_budget_stats,
    split_short_answer,
)

DEFAULT_CHAT_URL = "http://127.0.0.1:18099/v1"
DEFAULT_TOKEN_FILE = Path("~/.config/strata-rag/licenses.env")
DEFAULT_TOKEN_KEY = "VLLM_LICENSE_TOKEN"
DEFAULT_MODEL = "local-llm"
DEFAULT_RETRY_BACKOFF = (5.0, 20.0, 60.0)
TRANSIENT_STATUSES = frozenset({429, 502, 503, 504})


def log(msg: str) -> None:
    print(f"[replay_answer {datetime.now(UTC):%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


class ReplayError(RuntimeError):
    """The replay cannot run (missing token, unusable snapshot, bad arguments)."""


def load_token(token_file: Path, key: str) -> str:
    """Read ``KEY=value`` from the licences env file (never from argv, never printed)."""
    path = token_file.expanduser()
    if not path.is_file():
        raise ReplayError(f"token file {path} does not exist")
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(f"{key}="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                return value
    raise ReplayError(f"{path} has no non-empty {key}= line")


def tenant_level_project_id(tenant_id: str) -> str | None:
    """Billing's tenant-level project id: the tenant uuid's 32 hex digits reversed.

    The same rule as ``judge_shim.tenant_level_project_id`` and the server's routed-call
    identity (``crate::metering::tenant_level_project_id``).
    """
    try:
        tenant = uuid.UUID(tenant_id)
    except (ValueError, AttributeError, TypeError):
        return None
    if tenant.int == 0:
        return None
    return str(uuid.UUID(hex=tenant.hex[::-1]))


def _chat_headers(token: str, tenant: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    if tenant:
        headers["X-Effective-Tenant-Id"] = tenant
        project = tenant_level_project_id(tenant)
        if project:
            headers["X-Project-Id"] = project
    return headers


def _message_text(content: Any) -> str:
    """The completion's content: a string or an array of ``{type: "text", text}`` parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("text")
        )
    return ""


def _response_text(data: Any) -> tuple[str, str | None]:
    """(trimmed content, finish_reason) from an OpenAI-dialect chat completion."""
    if not isinstance(data, dict):
        raise ReplayError("chat response is not a JSON object")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ReplayError("chat response has no choices")
    raw_first = choices[0]
    first: dict[str, Any] = raw_first if isinstance(raw_first, dict) else {}
    raw_message = first.get("message")
    message: dict[str, Any] = raw_message if isinstance(raw_message, dict) else {}
    text = _message_text(message.get("content")).strip()
    finish = first.get("finish_reason")
    return text, (str(finish) if finish is not None else None)


@dataclass
class ChatResult:
    text: str
    finish_reason: str | None
    attempts: int
    latency_ms: float


# Mirrors ``verify_max_tokens`` in ``src/ask.rs``: a verify / checklist-repair call's output budget
# is the draft's budget floored at 4096 tokens and capped at ``MAX_ANSWER_TOKENS`` (8192), so a
# small synthesis ``--max-tokens`` never truncates the verify reply.
VERIFY_MIN_TOKENS = 4096
MAX_ANSWER_TOKENS = 8192

# Server-equivalent wall-clock bounds (src/ask.rs): verify/aggregate/checklist/fact-quotes 180 s,
# source-match 60 s. A timed-out pass is fail-soft and keeps the draft exactly like the server.
SUPPLEMENT_VERIFY_TIMEOUT_S = 180.0
AGGREGATE_VERIFY_TIMEOUT_S = 180.0
CHECKLIST_VERIFY_TIMEOUT_S = 180.0
FACT_QUOTES_TIMEOUT_S = 180.0
SOURCE_MATCH_TIMEOUT_S = 60.0


def verify_max_tokens(draft_max_tokens: int) -> int:
    """The verify / checklist token budget (mirror of ``verify_max_tokens`` in src/ask.rs)."""
    return min(max(draft_max_tokens, VERIFY_MIN_TOKENS), MAX_ANSWER_TOKENS)


async def chat_complete(
    http: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    enable_reasoning: bool,
    retries: int,
    backoff: Sequence[float],
) -> ChatResult:
    """One chat completion with the same request body the server's routed chat lane sends."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "enable_reasoning": enable_reasoning,
    }
    attempts = 0
    t0 = time.perf_counter()
    while True:
        attempts += 1
        try:
            resp = await http.post(url, json=body, headers=headers)
            if resp.status_code >= 400:
                transient = resp.status_code in TRANSIENT_STATUSES
                err = ReplayError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                if transient and attempts <= retries:
                    raise _Transient(err)
                raise err
            text, finish = _response_text(resp.json())
            return ChatResult(
                text=text,
                finish_reason=finish,
                attempts=attempts,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except _Transient as e:
            log(f"transient {e}: retrying ({attempts}/{retries})")
            delay = backoff[min(attempts - 1, len(backoff) - 1)] if backoff else 0.0
            await asyncio.sleep(delay)
        except httpx.TransportError as e:
            if attempts > retries:
                raise ReplayError(f"{type(e).__name__}: {e}") from e
            log(f"transient {type(e).__name__}: retrying ({attempts}/{retries})")
            delay = backoff[min(attempts - 1, len(backoff) - 1)] if backoff else 0.0
            await asyncio.sleep(delay)


class _Transient(Exception):
    def __init__(self, inner: Exception) -> None:
        super().__init__(str(inner))
        self.inner = inner


def postprocess_answer(
    raw_reply: str, documents: Sequence[Doc]
) -> tuple[str, str | None, list[str]]:
    """(answer body, short answer, document_ids) exactly as the server's /api/ask returns them.

    ``document_ids`` are the cited documents' dsids in first-mention order; when the answer cites
    nothing, every snapshot document is recorded (the server's ``cited_docs_only`` fallback).
    Citations are parsed from the full raw reply BEFORE ``split_short_answer`` removes the
    trailing ``Short answer:`` line (mirrors ``finish_ask`` in src/ask.rs: a citation written
    only in that line still counts).
    """
    numbers = extract_citations(raw_reply, len(documents))
    body, span = split_short_answer(raw_reply)
    cited: list[str] = []
    for n in numbers:
        dsid = documents[n - 1].dsid
        if dsid not in cited:
            cited.append(dsid)
    if not cited:
        cited = list(dict.fromkeys(d.dsid for d in documents))
    return body, span, cited


def _with_short_answer(text: str, span: str | None) -> str:
    """Re-attach the draft's ``Short answer:`` line after a verify pass (src/ask.rs)."""
    return f"{text}\nShort answer: {span}" if span is not None else text


def _is_bullet_line(line: str) -> bool:
    """True when ``line`` is a bullet line (``- ...``, ``* ...``, ``• ...`` or an exact ``-``).
    A markdown horizontal rule (``---``, ``--``) or a negative number (``-5``) is not a bullet."""
    return (
        line.startswith("- ")
        or line.startswith("* ")
        or line.startswith("• ")
        or line.strip() == "-"
    )


def _is_ticked_bullet(line: str) -> bool:
    """A ticked checklist item (``… ✓`` / ``… ✔``) is not a fact: the verification prompts
    forbid check marks and a ticked line is a checklist item, never a fact."""
    return line.rstrip().endswith(("✓", "✔"))


def _is_slack_emoji_only(s: str) -> bool:
    tokens = s.split()
    return bool(tokens) and all(
        len(t) >= 3
        and t.startswith(":")
        and t.endswith(":")
        and all(ch.isascii() and (ch.isalnum() or ch in "_+-") for ch in t[1:-1])
        for t in tokens
    )


def _is_clock(candidate: str) -> bool:
    chars = candidate[:5]
    return (
        len(chars) == 5
        and chars[0].isascii()
        and chars[0].isdigit()
        and chars[1].isascii()
        and chars[1].isdigit()
        and chars[2] == ":"
        and chars[3].isascii()
        and chars[3].isdigit()
        and chars[4].isascii()
        and chars[4].isdigit()
    )


def _starts_with_timestamp(s: str) -> bool:
    """Chat timestamp: a bracketed clock (``[09:00]``, ``(09:00)``) or a dash-led clock
    (``09:00 -``). A fact sentence beginning with a bare clock is prose, not a timestamp."""
    t = s.lstrip()
    for open_, close in (("[", "]"), ("(", ")")):
        if t.startswith(open_):
            rest = t[1:]
            if _is_clock(rest) and len(rest) > 5 and rest[5] == close:
                return True
    if _is_clock(t):
        after = t[5:].lstrip()
        if after.startswith(("-", "\u2013", "\u2014")):
            return True
    return False


def _is_table_row(s: str) -> bool:
    """A pipe-delimited table row: two or more non-empty cells with no backticks and short cell
    widths (a backticked shell pipeline is prose)."""
    if "`" in s:
        return False
    cells = [cell.strip() for cell in s.split("|") if cell.strip()]
    return len(cells) >= 2 and all(len(cell) <= 40 for cell in cells)


def _is_reaction_payload(rest: str) -> bool:
    """Non-word reaction payload after a chat speaker: empty, ``+1``/``-1`` or emoji-only."""
    r = rest.strip()
    if not r or _is_slack_emoji_only(r) or not any(c.isalnum() for c in r):
        return True
    first = r.split()[0].rstrip(".,!?")
    return first in ("+1", "-1")


def _is_speaker_reaction(s: str) -> bool:
    if ":" not in s:
        return False
    speaker, rest = s.split(":", 1)
    speaker = speaker.strip()
    handle_like = (
        bool(speaker)
        and len(speaker) <= 32
        and all(
            (ch.isascii() and ch.islower()) or (ch.isascii() and ch.isdigit()) or ch in "_.-"
            for ch in speaker
        )
    )
    return handle_like and _is_reaction_payload(rest)


def _is_chat_noise(sentence: str) -> bool:
    """Chat/system noise rather than source prose (mirrors ``is_chat_noise`` in
    ``src/ask_checklist.rs``): horizontal rules, pipe-delimited table rows, emoji/Slack-emoji,
    bracketed/dash-led chat timestamps and chat speaker reactions. Backticked shell pipelines,
    clock-led facts, year-led sentences and lowercase speakers with word payloads are kept."""
    s = sentence.strip()
    if not s:
        return True
    rule_chars = sum(1 for c in s if c in "-*_=")
    if rule_chars >= 3 and all(c in "-*_=" or c.isspace() for c in s):
        return True
    if _is_table_row(s):
        return True
    if not any(c.isalnum() for c in s) or _is_slack_emoji_only(s):
        return True
    if _starts_with_timestamp(s):
        return True
    return _is_speaker_reaction(s)


def _starts_with_numbering(s: str) -> bool:
    """A short numbered-list ordinal (``1. ...``, ``2) ...``, ``(2) ...``); years such as
    ``2024. ...`` and ``(2024) ...`` are not ordinals."""
    i = 1 if s.startswith("(") else 0
    start = i
    while i < len(s) and s[i].isascii() and s[i].isdigit():
        i += 1
    digits = i - start
    if digits == 0 or digits > 3 or i >= len(s) or s[i] not in ".)":
        return False
    after = s[i + 1 :]
    return not after or after[0].isspace()


def _is_noise_line(line: str) -> bool:
    """True when ``line`` is a markdown/table/numbering/chat-noise artifact (mirrors
    ``is_noise_line`` in ``src/ask.rs``)."""
    s = line.strip()
    return _is_chat_noise(s) or _starts_with_numbering(s)


# Hardening caps for the verify/merge passes (mirror src/ask.rs): at most 6 appended lines, each
# at most 240 chars, at most 1500 chars added in total; a raw line over 400 chars is rejected.
MERGE_MAX_LINES = 6
MERGE_MAX_LINE_CHARS = 240
MERGE_REJECT_LINE_CHARS = 400
MERGE_MAX_ADDED_CHARS = 1500


def _strip_bullet_marker(line: str) -> str:
    for marker in ("- ", "* ", "• "):
        if line.startswith(marker):
            return line[len(marker) :].lstrip()
    return line


def _trailing_citation_suffix(line: str) -> str | None:
    trimmed = line.rstrip()
    body = trimmed[:-1] if trimmed.endswith(".") else trimmed
    if not body.endswith("]"):
        return None
    open_ = body.rfind("[")
    if open_ < 0:
        return None
    inner = body[open_ + 1 : -1]
    if not inner:
        return None
    for part in inner.split(","):
        part = part.strip()
        if not part or not all(c.isascii() and c.isdigit() for c in part):
            return None
    return trimmed[open_:]


def _truncate_merge_line(line: str, max_chars: int) -> str:
    if len(line) <= max_chars:
        return line
    citation = _trailing_citation_suffix(line)
    body_limit = max(max_chars - (len(citation) + 1), 0) if citation else max_chars
    body = line[:body_limit].rstrip()
    if citation and body:
        return f"{body} {citation}"
    return body


def _sanitize_merge_line(line: str) -> str | None:
    trimmed = line.strip()
    if not trimmed:
        return None
    if len(trimmed) > MERGE_REJECT_LINE_CHARS:
        return None
    body = _strip_bullet_marker(trimmed).strip()
    if not body or _is_noise_line(body) or _is_noise_line(trimmed):
        return None
    text = _truncate_merge_line(trimmed, MERGE_MAX_LINE_CHARS)
    if not text.strip():
        return None
    return text


_KV_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "from",
        "as",
        "and",
        "or",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "has",
        "have",
        "had",
        "set",
        "equals",
        "equal",
        "using",
        "per",
        "over",
        "under",
        "about",
        "into",
        "than",
        "then",
        "there",
        "their",
        "they",
        "we",
        "you",
        "can",
        "should",
        "must",
        "will",
        "would",
        "may",
        "might",
        "also",
        "not",
        "no",
        "only",
        "all",
        "each",
        "every",
        "more",
        "most",
        "one",
        "two",
        "other",
        "another",
        "such",
        "so",
        "if",
        "when",
        "which",
        "what",
        "who",
        "where",
        "how",
    }
)


def _merge_tokens(text: str) -> list[str]:
    """Tokenize a merge line for key/value and near-duplicate comparison (mirrors
    ``merge_tokens`` in ``src/ask.rs``)."""
    chars = list(text)
    out: list[str] = []
    cur: list[str] = []
    for i, c in enumerate(chars):
        if (
            c == ","
            and 0 < i < len(chars) - 1
            and chars[i - 1].isascii()
            and chars[i - 1].isdigit()
            and chars[i + 1].isascii()
            and chars[i + 1].isdigit()
        ):
            continue
        if c.isalnum() or c in "_.-$%/":
            cur.append(c)
        elif cur:
            tok = "".join(cur).strip(".-/$%").lower()
            cur = []
            if tok:
                out.append(tok)
    if cur:
        tok = "".join(cur).strip(".-/$%").lower()
        if tok:
            out.append(tok)
    return out


def _normalize_kv_value(token: str) -> str:
    v = token.strip(".,;:()").lstrip("$").rstrip("%").lower()
    core = v.rstrip("abcdefghijklmnopqrstuvwxyz")
    if core != v and core and all(c.isascii() and (c.isdigit() or c == ".") for c in core):
        v = core
    if all(c.isascii() and (c.isdigit() or c == ".") for c in v) and v.count(".") == 1:
        int_part, frac = v.split(".", 1)
        frac = frac.rstrip("0")
        v = int_part if not frac else f"{int_part}.{frac}"
    return v


def _is_value_token(token: str) -> bool:
    return any(c.isascii() and c.isdigit() for c in token) or (
        "_" in token and any(c.isalpha() for c in token)
    )


def _strip_citation_markers_for_span(text: str) -> str:
    """Strip bracketed citation markers such as ``[1]``, ``[2, 5]``, ``[G1]``."""
    out: list[str] = []
    rest = text
    while True:
        open_ = rest.find("[")
        if open_ < 0:
            out.append(rest)
            break
        out.append(rest[:open_])
        after = rest[open_ + 1 :]
        close = after.find("]")
        if close < 0:
            out.append("[")
            out.append(after)
            break
        inner = after[:close]
        numeric = bool(inner)
        for part in inner.split(","):
            part = part.strip()
            if part[:1] in ("G", "g"):
                part = part[1:]
            if not part or not all(c.isascii() and c.isdigit() for c in part):
                numeric = False
                break
        if not numeric:
            out.append("[" + inner + "]")
        rest = after[close + 1 :]
    return "".join(out)


def _extract_key_values(line: str) -> list[tuple[str, str, str]]:
    """``(key, value, scope)`` triples from a line (mirrors ``extract_key_values`` in
    ``src/ask.rs``): the last 3 content tokens before the value, the normalised value and the
    trailing scope (the immediate unit token and any trailing scope words after the value)."""
    stripped = _strip_citation_markers_for_span(line)
    out: list[tuple[str, str, str]] = []
    for clause in re.split(r"[.,;\n]", stripped):
        clause = clause.replace(":", " is ").replace("=", " is ")
        tokens = _merge_tokens(clause)
        idx = next((i for i, t in enumerate(tokens) if _is_value_token(t)), None)
        if idx is None:
            continue
        value = _normalize_kv_value(tokens[idx])
        if not value:
            continue
        key_tokens = [t for t in tokens[:idx] if t not in _KV_STOPWORDS and len(t) >= 2]
        if not key_tokens:
            continue
        start = max(len(key_tokens) - 3, 0)
        out.append((" ".join(key_tokens[start:]), value, " ".join(tokens[idx + 1 :])))
    return out


def _conflicts_with_draft(line: str, draft_kvs: Sequence[tuple[str, str, str]]) -> bool:
    return any(
        d_key == b_key and d_scope == b_scope and d_value != b_value
        for b_key, b_value, b_scope in _extract_key_values(line)
        for d_key, d_value, d_scope in draft_kvs
    )


def _near_identical_key(text: str) -> list[str]:
    stripped = _strip_citation_markers_for_span(text)
    body = _strip_bullet_marker(stripped.strip())
    return _merge_tokens(body)


def _near_identical(a: Sequence[str], b: Sequence[str]) -> bool:
    if not a or not b:
        return False
    if list(a) == list(b):
        return True
    shared = sum(1 for w in a if w in b)
    union = list(a)
    for w in b:
        if w not in union:
            union.append(w)
    if shared >= 4 and shared * 5 >= len(union) * 4:
        return True
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) >= 2 and all(w in long for w in short)


def _normalized_line_key(text: str) -> str:
    stripped = _strip_citation_markers_for_span(text)
    body = _strip_bullet_marker(stripped.strip())
    return _collapse_whitespace(body).lower()


def _collect_merge_lines(
    lines: Sequence[str],
    draft: str,
    check_draft_conflict: bool,
    dedupe_against_draft: bool = True,
) -> list[str]:
    """Filter and cap merge candidate lines (mirrors ``collect_merge_lines`` in src/ask.rs).
    ``dedupe_against_draft=False`` is used by the ``Aggregate:`` correction branch, whose items
    replace the old draft."""
    draft_kvs: list[tuple[str, str, str]] = []
    if check_draft_conflict:
        for line in draft.splitlines():
            draft_kvs.extend(_extract_key_values(line))
    draft_keys: list[list[str]] = []
    draft_flat = ""
    if dedupe_against_draft:
        for line in draft.splitlines():
            key = _near_identical_key(line)
            if key:
                draft_keys.append(key)
        draft_flat = _normalized_line_key(draft)
    out: list[str] = []
    seen: list[list[str]] = []
    added_chars = 0
    for raw in lines:
        if len(out) >= MERGE_MAX_LINES:
            break
        line = _sanitize_merge_line(raw)
        if line is None:
            continue
        key = _near_identical_key(line)
        if not key:
            continue
        if dedupe_against_draft:
            flat = _normalized_line_key(line)
            if len(flat) >= 12 and flat in draft_flat:
                continue
            if any(_near_identical(k, key) for k in draft_keys):
                continue
        if any(_near_identical(k, key) for k in seen):
            continue
        if check_draft_conflict and _conflicts_with_draft(line, draft_kvs):
            continue
        cost = len(line) + 1
        if added_chars + cost > MERGE_MAX_ADDED_CHARS:
            break
        added_chars += cost
        seen.append(key)
        out.append(line)
    return out


def merge_supplement(draft: str, reply: str) -> str:
    """Append a supplement-pass reply (only missing facts) to the draft answer.

    The draft is kept verbatim: the supplement can only add lines. A reply of ``NONE`` only (or
    one with no bullet lines and no text) leaves the draft unchanged; a ``NONE`` first line does
    not discard bullets or prose that follow it (``NONE\\n- fact [1]`` appends the fact, mirroring
    ``merge_aggregate``), and ``NONE`` lines are skipped. When the reply carries bullet lines
    (``- ...``, ``* ...``, ``• ...``), only those lines are appended, so any stray preamble or
    reasoning the model emitted is dropped; a prose-only reply is appended whole. Ticked
    checklist bullets (``… ✓`` / ``… ✔``) are dropped, and when the reply had bullet lines but
    every one was ticked nothing is appended. Hardened by ``_collect_merge_lines`` (mirrors
    ``merge_supplement`` in ``src/ask.rs``): caps, noise rejection, near-duplicate rejection and
    conflicting numeric/identifier value rejection against the draft.
    """
    text = reply.strip()
    if not text:
        return draft
    bullet_lines = [line.strip() for line in text.splitlines() if _is_bullet_line(line.strip())]
    bullets = [line for line in bullet_lines if not _is_ticked_bullet(line)]
    if bullet_lines and not bullets:
        # A bulleted checklist whose every line was ticked: no fact to append.
        return draft
    prose = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not _is_none_line(line.strip())
    ]
    raw = bullets if bullets else prose
    kept = _collect_merge_lines(raw, draft, True)
    if not kept:
        return draft
    return draft.rstrip() + "\n\nAdditional details from the sources:\n" + "\n".join(kept)


def _classify_aggregate_line(line: str) -> tuple[str, str]:
    """Classify one aggregation-checklist reply line: (kind, text).

    ``kind`` is ``aggregate`` (a corrected count or winner), ``unavailable`` (the exact asked
    value is not in the sources), ``bullet`` (a missing item) or ``other``. Markdown around the
    label is accepted (``**Aggregate:** 16 items``, ``### Aggregate: 16``, ``- **Aggregate:**``,
    ``**Unavailable:** ...``): heading marks, a bullet marker and ``*`` / backtick emphasis are
    stripped from a special line's text (``_`` is kept: identifiers such as
    ``overall_timeout_ms``). The ``Aggregate:`` label itself is stripped from the correction's
    text so the user-visible answer does not keep the reply's protocol label.
    """
    trimmed = line.strip()
    if not trimmed:
        return ("other", "")
    s = trimmed.lstrip("#").lstrip()
    for marker in ("- ", "* ", "• "):
        if s.startswith(marker):
            s = s[len(marker) :].lstrip()
            break
    cleaned = "".join(c for c in s if c not in "*`").strip()
    lower = cleaned.lower()
    if lower.startswith("aggregate:"):
        rest = cleaned[len("aggregate:") :].strip()
        if not rest:
            # A bare `Aggregate:` label with no correction text is not a replacement answer.
            return ("other", trimmed)
        return ("aggregate", rest)
    if lower.startswith("unavailable:"):
        return ("unavailable", cleaned)
    if _is_bullet_line(trimmed):
        return ("bullet", trimmed)
    return ("other", trimmed)


def _is_none_line(line: str) -> bool:
    s = "".join(c for c in line.strip() if c not in "*_`#").strip().rstrip(".")
    return s.upper() == "NONE"


def reply_has_aggregate_correction(reply: str) -> bool:
    """True when an aggregation reply carries an ``Aggregate:`` correction (any markdown form)."""
    return any(kind == "aggregate" for kind, _ in map(_classify_aggregate_line, reply.splitlines()))


def merge_aggregate(draft: str, reply: str) -> str:
    """Merge an aggregation-checklist reply into the draft answer (mirrors ``merge_aggregate``
    in ``src/ask.rs``).

    - An ``Aggregate:`` correction means the draft's count or winner is wrong: the reply is the
      corrected answer (corrected sentence first, then the enumerated items) and **replaces**
      the draft, so the draft's old figure is not kept beside the corrected one. The
      ``Aggregate:`` protocol label is stripped from the corrected sentence. The correction is
      exempt from the conflicting-value rule.
    - An ``Unavailable:`` note is **prepended** so the answer leads with the caveat that the
      sources do not state the exact asked value; the draft follows.
    - Missing-item bullets are appended under "Additional items from the sources:"; ticked
      checklist bullets (… ✓ / … ✔) are dropped, and a bulleted reply whose every bullet was
      ticked adds nothing.
    Bullets and prose go through ``_collect_merge_lines`` (caps, noise, dedupe and conflicting
    value rejection against the draft). A ``NONE`` line leaves the draft unchanged unless the
    reply also carries bullets or a special line (``NONE\\nAggregate: ...`` is a correction); a
    prose-only reply is appended whole.
    """
    text = reply.strip()
    if not text:
        return draft
    bullets: list[str] = []
    bullet_lines = 0
    aggregate: str | None = None
    unavailable: str | None = None
    prose: list[str] = []
    for line in text.splitlines():
        kind, cleaned = _classify_aggregate_line(line)
        if kind == "aggregate":
            if aggregate is None:
                aggregate = cleaned
        elif kind == "unavailable":
            if unavailable is None:
                unavailable = cleaned
        elif kind == "bullet":
            bullet_lines += 1
            if not _is_ticked_bullet(cleaned):
                bullets.append(cleaned)
        else:
            trimmed = line.strip()
            if trimmed and not _is_none_line(trimmed):
                prose.append(trimmed)
    if aggregate is not None:
        out = aggregate
        # The corrected reply replaces the draft, so its items are neither checked against the
        # draft's old values nor deduped against the old draft's lines.
        kept = _collect_merge_lines(bullets, draft, False, False)
        if kept:
            out += "\n\n" + "\n".join(kept)
        if unavailable is not None:
            out += "\n\n" + unavailable
        return out
    if unavailable is not None:
        out = unavailable + "\n\n" + draft.rstrip()
        kept = _collect_merge_lines(bullets, draft, True)
        if kept:
            out += "\n\nAdditional items from the sources:\n" + "\n".join(kept)
        return out
    if bullets:
        kept = _collect_merge_lines(bullets, draft, True)
        if not kept:
            return draft
        return draft.rstrip() + "\n\nAdditional items from the sources:\n" + "\n".join(kept)
    if bullet_lines:
        return draft
    if not prose:
        return draft
    kept = _collect_merge_lines(prose, draft, True)
    if not kept:
        return draft
    return draft.rstrip() + "\n\n" + "\n".join(kept)


def citation_numbers(text: str) -> list[int]:
    """The ``[n]`` / ``[n, m]`` citation numbers in ``text``, in first-mention order — the
    marker syntax ``extract_citations`` parses (mirrors ``citation_numbers`` in src/ask.rs)."""
    out: list[int] = []
    i = 0
    while True:
        open_ = text.find("[", i)
        if open_ < 0:
            break
        close = text.find("]", open_ + 1)
        if close < 0:
            break
        inner = text[open_ + 1 : close]
        nums: list[int] = []
        ok = True
        for part in inner.split(","):
            part = part.strip()
            # Rust parses each part with usize::from_str (ASCII digits only); str.isdigit()
            # accepts Unicode digits such as superscripts that int() then rejects.
            if not (part and part.isascii() and part.isdigit()):
                ok = False
                break
            nums.append(int(part))
        if not ok:
            i = open_ + 1
            continue
        for n in nums:
            if n not in out:
                out.append(n)
        i = close + 1
    return out


def preserve_draft_citations(draft: str, reply: str) -> str:
    """Re-attach the draft's ``[n]`` citations that a rewriting verify pass dropped (mirrors
    ``preserve_draft_citations`` in ``src/ask.rs``): any draft citation number missing from
    ``reply`` is appended as a trailing ``Also cited: [n] …`` line; a reply that keeps every
    draft citation is returned unchanged."""
    kept = citation_numbers(reply)
    missing = [n for n in citation_numbers(draft) if n not in kept]
    if not missing:
        return reply
    return reply + "\n\nAlso cited: " + " ".join(f"[{n}]" for n in missing)


def question_clause_count(question: str) -> int:
    """Mirror of ``question_clause_count`` in ``src/ask.rs``: the number of interrogative-led
    question clauses (split on ``?``, ``;``, ``. ``, `` and `` and ``, ``; a clause counts when
    its first word is what/which/how/why/when/who/where)."""
    normalized = question.lower()
    for pat in (", and ", " and ", ". ", ", ", "?", ";"):
        normalized = normalized.replace(pat, "\n")
    count = 0
    for line in normalized.splitlines():
        words = re.findall(r"\w+", line)
        if words and words[0] in ("what", "which", "how", "why", "when", "who", "where"):
            count += 1
    return count


def is_aggregation_question(question: str) -> bool:
    """Mirror of ``is_aggregation_question`` in ``src/ask.rs``: gates the aggregate pass.

    True when the question asks for several items spread across the sources: a count or
    superlative ("how many", "how much", "the most/fewest/least", "highest/largest/greatest
    number"), an explicit enumeration phrase ("list all/every/the", "name all/every", "across
    all", "enumerate all/every", "what are all ", "list all/every ", "summarize all/every "), a
    plural-customer exception question ("which customers/accounts/clients/users were"), a
    complete-procedure phrase ("the complete ...", "complete SOP/procedure/list", "end-to-end
    process", "procedure for"), or a multi-part question (two or more interrogative-led question
    clauses). Bare ``all``/``each``/``every``, generic ``which <plural>`` and bare
    ``complete``/``procedure``/``workflow`` are not cues.
    """
    lower = question.lower()
    words = re.findall(r"\w+", lower)

    def has_pair(a: str, b: str) -> bool:
        return any(words[i] == a and words[i + 1] == b for i in range(len(words) - 1))

    if any(
        has_pair(a, b)
        for a, b in (
            ("how", "many"),
            ("how", "much"),
            ("the", "most"),
            ("the", "fewest"),
            ("the", "least"),
            ("highest", "number"),
            ("largest", "number"),
            ("greatest", "number"),
            ("list", "all"),
            ("list", "every"),
            ("list", "the"),
            ("name", "all"),
            ("name", "every"),
            ("across", "all"),
            ("enumerate", "all"),
            ("enumerate", "every"),
        )
    ):
        return True
    # Complete-procedure and enumeration phrases (phrase patterns, not bare words).
    if any(
        phrase in lower
        for phrase in (
            "the complete ",
            "complete sop",
            "complete procedure",
            "complete list",
            "end-to-end process",
            "procedure for",
            "what are all ",
            "summarize every ",
            "summarize all ",
            "list all ",
            "list every ",
            "which customers were",
            "which accounts were",
            "which clients were",
            "which users were",
        )
    ):
        return True
    return question_clause_count(question) >= 2


# --- Source-match commitment + single-fact document cap (mirrors src/ask.rs) ----------------

SOURCE_MATCH_EXCERPT_CHARS = 160
SOURCE_MATCH_MAX_TOKENS = 200
SOURCE_MATCH_MAX_DOCS = 50
SOURCE_MATCH_DEFAULT_DOCS = 20

_QUESTION_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "am",
        "an",
        "and",
        "answer",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "but",
        "by",
        "can",
        "could",
        "describe",
        "did",
        "do",
        "does",
        "done",
        "during",
        "each",
        "every",
        "explain",
        "find",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "less",
        "list",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "name",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "over",
        "per",
        "please",
        "question",
        "questions",
        "shall",
        "she",
        "show",
        "so",
        "some",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "yes",
        "you",
        "your",
    }
)


@dataclass(frozen=True)
class QuestionTerms:
    """Rare question terms (numbers/dates, identifiers, capitalised tokens, quoted strings) and
    literal phrases; mirrors ``QuestionTerms`` / ``question_terms`` in ``src/ask.rs``."""

    terms: tuple[str, ...]
    phrases: tuple[str, ...]


def _is_question_token_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_-./:+"


def _trim_question_token(raw: str) -> str:
    return raw.strip(".-:/+")


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _normalize_space_lower(text: str) -> str:
    return _collapse_whitespace(text).lower()


def _split_quoted_strings(question: str) -> tuple[list[str], str]:
    chars = list(question)
    quoted: list[str] = []
    masked: list[str] = []
    i = 0
    while i < len(chars):
        c = chars[i]
        starts_quote = c in ('"', "`") or (
            c == "'"
            and (i == 0 or not chars[i - 1].isalnum())
            and i + 1 < len(chars)
            and not chars[i + 1].isspace()
            and chars[i + 1] != "'"
        )
        if starts_quote:
            close = next((j for j in range(i + 1, len(chars)) if chars[j] == c), None)
            if close is not None:
                content = "".join(chars[i + 1 : close])
                cleaned = _collapse_whitespace(content.strip()).lower()
                if cleaned:
                    quoted.append(cleaned)
                masked.extend(" " for _ in range(i, close + 1))
                i = close + 1
                continue
        masked.append(c)
        i += 1
    return quoted, "".join(masked)


def _tokenize_question(text: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    for ch in text:
        if _is_question_token_char(ch):
            current.append(ch)
        elif current:
            trimmed = _trim_question_token("".join(current))
            if trimmed:
                tokens.append(trimmed)
            current = []
    if current:
        trimmed = _trim_question_token("".join(current))
        if trimmed:
            tokens.append(trimmed)
    return tokens


def question_terms(question: str) -> QuestionTerms:
    """Mirror of ``question_terms`` in ``src/ask.rs``: extract the question's rare terms and
    literal phrases (pure, deterministic)."""
    quoted, masked = _split_quoted_strings(question)
    terms: list[str] = []
    phrases: list[str] = []

    def push_unique(values: list[str], value: str) -> None:
        if value and value not in values:
            values.append(value)

    for q in quoted:
        push_unique(terms, q)
        if len(phrases) < 64:
            push_unique(phrases, q)
    words: list[tuple[str, bool]] = []
    for token in _tokenize_question(masked):
        lower = token.lower()
        has_digit = any(ch in "0123456789" for ch in token)
        has_identifier_char = any(ch in "_/.:" for ch in token)
        capitalised = bool(token) and token[0].isupper()
        if (
            has_digit
            or has_identifier_char
            or (capitalised and len(token) >= 2 and lower not in _QUESTION_STOPWORDS)
        ):
            push_unique(terms, lower)
        alphabetic = bool(token) and all(ch.isalnum() for ch in token)
        is_content = alphabetic and len(lower) >= 2 and lower not in _QUESTION_STOPWORDS
        words.append((lower, is_content))
    collected: list[str] = []
    for n in (3, 2):
        for start in range(len(words) - n + 1):
            window = words[start : start + n]
            if all(content for _, content in window):
                phrase = " ".join(word for word, _ in window)
                if phrase not in collected:
                    collected.append(phrase)
    for phrase in collected:
        if len(phrases) >= 64:
            break
        push_unique(phrases, phrase)
    return QuestionTerms(tuple(terms), tuple(phrases))


def contains_rare_term(haystack: str, term: str) -> bool:
    """Mirror of ``contains_rare_term`` in ``src/ask.rs`` (word-boundary aware)."""
    if not term:
        return False

    def is_boundary_char(ch: str) -> bool:
        return ch.isalnum() or ch == "_"

    first_bound = is_boundary_char(term[0])
    last_bound = is_boundary_char(term[-1])
    start = 0
    while True:
        idx = haystack.find(term, start)
        if idx < 0:
            return False
        end = idx + len(term)
        before_ok = not first_bound or idx == 0 or not is_boundary_char(haystack[idx - 1])
        after_ok = not last_bound or end == len(haystack) or not is_boundary_char(haystack[end])
        if before_ok and after_ok:
            return True
        start = idx + 1


def source_match_line(terms: QuestionTerms, title: str | None, text: str) -> str:
    """Mirror of ``source_match_line`` in ``src/ask.rs``: ``N/M question terms`` plus the literal
    question phrases found in the title; empty when the question has no terms/phrases."""
    parts: list[str] = []
    if terms.terms:
        hay = _normalize_space_lower(f"{title or ''}\n{text}")
        matched = sum(1 for term in terms.terms if contains_rare_term(hay, term))
        parts.append(f"{matched}/{len(terms.terms)} question terms")
    if title is not None:
        hay = _normalize_space_lower(title)
        found: list[str] = []
        for phrase in terms.phrases:
            if any(other != phrase and phrase in other for other in found):
                continue
            if contains_rare_term(hay, phrase) and phrase not in found:
                found.append(phrase)
        cleaned = [p for p in found if not any(other != p and p in other for other in found)]
        if cleaned:
            quoted = ", ".join(f'"{p}"' for p in cleaned[:3])
            parts.append(f"title phrases: {quoted}")
    return "; ".join(parts)


def _strip_json_fence(text: str) -> str | None:
    trimmed = text.strip()
    if not trimmed.startswith("```"):
        return trimmed
    lines = trimmed.splitlines()
    if len(lines) < 2:
        return None
    open_tag = lines[0].lstrip()[3:]
    if open_tag.strip() and open_tag.strip().lower() != "json":
        return None
    if lines[-1].strip() != "```":
        return None
    inner = "\n".join(lines[1:-1])
    if not inner.strip() or "```" in inner:
        return None
    return inner


def parse_source_match(reply: str, n_docs: int) -> list[int] | None:
    """Mirror of ``parse_source_match`` in ``src/ask.rs``: accept a JSON object with ``match``, a
    fenced JSON object, or a bare JSON list; reject prose, non-integers, out-of-range numbers and
    duplicates."""
    trimmed = reply.strip()
    if not trimmed:
        return None
    body = _strip_json_fence(trimmed)
    if body is None:
        return None
    try:
        value = json.loads(body.strip())
    except (ValueError, TypeError):
        return None
    if isinstance(value, dict):
        raw = value.get("match")
        if not isinstance(raw, list):
            return None
        numbers = raw
    elif isinstance(value, list):
        numbers = value
    else:
        return None
    out: list[int] = []
    seen: set[int] = set()
    for n in numbers:
        if isinstance(n, bool) or not isinstance(n, int):
            return None
        if n == 0 or n > n_docs or n in seen:
            return None
        seen.add(n)
        out.append(n)
    return out


def reorder_documents(documents: Sequence[Doc], matched: Sequence[int]) -> list[Doc]:
    """Move the 1-based ``matched`` documents to the front, stable, keeping every document and
    the relative order of the matched and unmatched groups; empty/invalid is a no-op. Mirrors
    ``reorder_documents`` in ``src/ask.rs``."""
    docs = list(documents)
    order: list[str] = []
    by_dsid: dict[str, list[Doc]] = {}
    for doc in docs:
        if doc.dsid not in by_dsid:
            order.append(doc.dsid)
            by_dsid[doc.dsid] = []
        by_dsid[doc.dsid].append(doc)
    matched_set = {k for k in matched if 1 <= k <= len(order)}
    if not matched_set:
        return docs
    reordered = [d for i, d in enumerate(order, 1) if i in matched_set] + [
        d for i, d in enumerate(order, 1) if i not in matched_set
    ]
    out: list[Doc] = []
    for dsid in reordered:
        out.extend(by_dsid[dsid])
    return out


def cap_documents(documents: Sequence[Doc], max_docs: int) -> list[Doc]:
    """Keep the first ``max_docs`` distinct documents in order; ``max_docs <= 0`` is off and
    ``n_docs <= max_docs`` is unchanged. Mirrors ``cap_documents`` in ``src/ask.rs``."""
    if max_docs <= 0:
        return list(documents)
    kept: list[str] = []
    for doc in documents:
        if doc.dsid not in kept:
            if len(kept) >= max_docs:
                break
            kept.append(doc.dsid)
    if len(kept) == len({doc.dsid for doc in documents}):
        return list(documents)
    return [doc for doc in documents if doc.dsid in kept]


def cap_documents_for_question(documents: Sequence[Doc], question: str, max_docs: int) -> list[Doc]:
    """``cap_documents`` gated to single-fact questions (aggregation questions are exempt);
    mirrors ``cap_documents_for_question`` in ``src/ask.rs``."""
    if max_docs <= 0 or is_aggregation_question(question):
        return list(documents)
    return cap_documents(documents, max_docs)


def _find_term_char_index(chars: Sequence[str], term: str) -> int | None:
    """First char index of ``term`` in ``chars`` (case-insensitive, word-boundary at the
    alphanumeric/underscore ends of the term; mirrors ``find_term_char_index`` in src/ask.rs)."""
    term_chars = list(term.lower())
    if not term_chars or len(term_chars) > len(chars):
        return None
    lower = [(c.lower() or c)[0] for c in chars]

    def is_boundary(ch: str) -> bool:
        return ch.isalnum() or ch == "_"

    first_bound = is_boundary(term_chars[0])
    last_bound = is_boundary(term_chars[-1])
    for start in range(len(lower) - len(term_chars) + 1):
        if lower[start : start + len(term_chars)] != term_chars:
            continue
        before_ok = not first_bound or start == 0 or not is_boundary(lower[start - 1])
        end = start + len(term_chars)
        after_ok = not last_bound or end >= len(lower) or not is_boundary(lower[end])
        if before_ok and after_ok:
            return start
    return None


def _question_centered_excerpt(
    text: str, terms: QuestionTerms, limit: int = SOURCE_MATCH_EXCERPT_CHARS
) -> str:
    """A bounded excerpt of ``text`` (whitespace collapsed, at most ``limit`` chars) centred on
    the first occurrence of a rare question term; the leading chars when none occurs (mirrors
    ``question_centered_excerpt`` in src/ask.rs)."""
    flat = _collapse_whitespace(text)
    chars = list(flat)
    if len(chars) <= limit:
        return flat
    hits = [idx for term in terms.terms if (idx := _find_term_char_index(chars, term)) is not None]
    if not hits:
        return "".join(chars[:limit])
    pos = min(hits)
    start = max(pos - limit // 3, 0)
    if start + limit > len(chars):
        start = max(len(chars) - limit, 0)
    end = min(start + limit, len(chars))
    return "".join(chars[start:end])


def _best_chunk(doc: Doc, chunks: Sequence[Chunk] | None = None) -> Chunk | None:
    pool = list(doc.chunks if chunks is None else chunks)
    by_ord = {c.ord: c for c in pool}
    for ranked in doc.ranked_ords:
        if ranked in by_ord:
            return by_ord[ranked]
    ordered = sorted(pool, key=lambda c: c.ord)
    return ordered[0] if ordered else None


def source_match_candidates(
    terms: QuestionTerms,
    documents: Sequence[Doc],
    max_docs: int,
    *,
    included: Sequence[Sequence[Chunk]] | None = None,
) -> list[tuple[int, str, str]]:
    """The compact top-``max_docs`` source list for the source-match call: ``(k, dsid, line)``
    with ``line`` ``[k] source · title · deterministic match line · question-centered excerpt``
    (mirrors ``source_match_candidates`` in ``src/ask.rs``). ``included`` (aligned with
    ``documents``) restricts the scanned text to the chunks the context budget kept."""
    if included is not None and len(included) != len(documents):
        raise ValueError("included chunks must align with documents")
    out: list[tuple[int, str, str]] = []
    for i, doc in enumerate(documents[:max_docs]):
        chunks = list(included[i] if included is not None else doc.chunks)
        parts: list[str] = []
        source = doc.source.strip()
        if source:
            parts.append(source)
        title = (doc.title or "").strip()
        if title:
            parts.append(title)
        combined = "\n".join(c.text for c in sorted(chunks, key=lambda c: c.ord))
        match_line = source_match_line(terms, doc.title, combined)
        if match_line:
            parts.append(match_line)
        chunk = _best_chunk(doc, chunks)
        if chunk is not None:
            excerpt = _question_centered_excerpt(chunk.text, terms)
            if excerpt:
                parts.append(excerpt)
        line = (f"[{i + 1}] " + " · ".join(parts)).rstrip()
        out.append((i + 1, doc.dsid, line))
    return out


def match_lines_for_documents(
    terms: QuestionTerms,
    documents: Sequence[Doc],
    max_docs: int,
    *,
    included: Sequence[Sequence[Chunk]] | None = None,
) -> dict[str, str]:
    """Deterministic match lines for the top-``max_docs`` documents keyed by dsid (mirrors
    ``match_lines_for_results`` in ``src/ask.rs``).

    The server computes these on the expanded results, so ``included`` (aligned with
    ``documents``) restricts the scanned text to the chunks the context budget kept; absent,
    every chunk of the document is scanned.
    """
    lines: dict[str, str] = {}
    if included is not None and len(included) != len(documents):
        raise ValueError("included chunks must align with documents")
    for i, doc in enumerate(documents[:max_docs]):
        chunks = included[i] if included is not None else doc.chunks
        text = "\n".join(c.text for c in sorted(chunks, key=lambda c: c.ord))
        line = source_match_line(terms, doc.title, text)
        if line:
            lines[doc.dsid] = line
    return lines


def source_match_chat_messages(
    question: str, candidates: Sequence[tuple[int, str, str]]
) -> list[dict[str, str]]:
    """The source-match chat messages (mirrors ``source_match_user_message`` in ``src/ask.rs``)."""
    if candidates:
        lines = "".join(f"{line}\n" for _, _, line in candidates)
    else:
        lines = "(no sources found)\n"
    return [
        {"role": "system", "content": SOURCE_MATCH_PROMPT},
        {"role": "user", "content": f"Question: {question}\n\nSources:\n{lines}"},
    ]


# ---------------------------------------------------------------------------------------------
# Deterministic evidence checklist (src/ask_checklist.rs; STRATA_ASK_CHECKLIST)
# ---------------------------------------------------------------------------------------------

CHECKLIST_HEADER = "Additional details from the sources:"
EVIDENCE_PER_SOURCE = 2
EVIDENCE_MAX = 6
_SENTENCE_MIN_CHARS = 40
_SENTENCE_MAX_CHARS = 400

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "al",
        "all",
        "almost",
        "along",
        "already",
        "also",
        "although",
        "always",
        "am",
        "among",
        "an",
        "and",
        "another",
        "any",
        "anyone",
        "anything",
        "are",
        "around",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "down",
        "during",
        "each",
        "either",
        "else",
        "enough",
        "etc",
        "even",
        "ever",
        "every",
        "everything",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "however",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "least",
        "less",
        "many",
        "may",
        "me",
        "might",
        "more",
        "most",
        "much",
        "must",
        "my",
        "myself",
        "near",
        "neither",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "others",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "per",
        "perhaps",
        "quite",
        "rather",
        "really",
        "same",
        "she",
        "should",
        "since",
        "so",
        "some",
        "someone",
        "something",
        "sometimes",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "therefore",
        "these",
        "they",
        "this",
        "those",
        "though",
        "through",
        "thus",
        "to",
        "too",
        "under",
        "unless",
        "until",
        "up",
        "upon",
        "us",
        "very",
        "via",
        "vs",
        "was",
        "we",
        "were",
        "what",
        "whatever",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "yet",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

_UNIT_SUFFIXES = (
    "milliseconds",
    "millisecond",
    "msecs",
    "msec",
    "seconds",
    "second",
    "secs",
    "sec",
    "ms",
    "s",
)
_UNIT_WORDS = {
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "ms": "ms",
    "msec": "ms",
    "msecs": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
}


@dataclass(frozen=True)
class ChecklistSource:
    number: int
    title: str | None
    text: str


@dataclass(frozen=True)
class Evidence:
    number: int
    sentence: str


def _normalize_dashes(text: str) -> str:
    return text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")


def _strip_possessives(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if (
            c in ("'", "\u2019")
            and i + 1 < n
            and text[i + 1] in ("s", "S")
            and i > 0
            and text[i - 1].isalnum()
            and (i + 2 >= n or not text[i + 2].isalnum())
        ):
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _is_ascii_digit(c: str) -> bool:
    return "0" <= c <= "9"


def _strip_thousands(text: str) -> str:
    out: list[str] = []
    n = len(text)
    for i, c in enumerate(text):
        if (
            c == ","
            and 0 < i < n - 1
            and _is_ascii_digit(text[i - 1])
            and _is_ascii_digit(text[i + 1])
        ):
            continue
        out.append(c)
    return "".join(out)


def _is_token_char(c: str) -> bool:
    return c.isalnum() or c in "_.-$%"


def _raw_token_spans(text: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []

    def push_trimmed(start: int, end: int) -> None:
        raw = text[start:end]
        s = 0
        e = len(raw)
        while s < e and raw[s] in ".-":
            s += 1
        while e > s and raw[e - 1] in ".-":
            e -= 1
        if s < e:
            out.append((start + s, start + e, raw[s:e]))

    start: int | None = None
    for i, c in enumerate(text):
        if _is_token_char(c):
            if start is None:
                start = i
        elif start is not None:
            push_trimmed(start, i)
            start = None
    if start is not None:
        push_trimmed(start, len(text))
    return out


def _normalize_decimal(token: str) -> str:
    if (
        token.count(".") == 1
        and all(c == "." or (c.isascii() and c.isdigit()) for c in token)
        and "." in token
    ):
        int_part, frac = token.split(".")
        if int_part and frac:
            frac = frac.rstrip("0")
            return int_part if not frac else f"{int_part}.{frac}"
    return token


def _split_number_unit(token: str) -> tuple[str, str] | None:
    for suffix in _UNIT_SUFFIXES:
        if token.endswith(suffix):
            prefix = token[: -len(suffix)]
            if (
                not prefix
                or not any(c.isascii() and c.isdigit() for c in prefix)
                or not all(c == "." or (c.isascii() and c.isdigit()) for c in prefix)
                or prefix.count(".") > 1
                or prefix.startswith(".")
                or prefix.endswith(".")
            ):
                continue
            unit = "ms" if suffix.startswith("m") else "s"
            return prefix, unit
    return None


def _canonicalize_token(raw: str) -> list[str]:
    core = raw.lower()
    percent = False
    while core.endswith("%"):
        percent = True
        core = core[:-1]
    dollar = False
    while core.startswith("$"):
        dollar = True
        core = core[1:]
    if not core:
        return []
    split = _split_number_unit(core)
    if split is not None:
        num, unit = split
        out = ["usd"] if dollar else []
        out.append(_normalize_decimal(num))
        out.append("percent" if percent else unit)
        return out
    out = ["usd"] if dollar else []
    unit_word = _UNIT_WORDS.get(core)
    out.append(unit_word if unit_word is not None else _normalize_decimal(core))
    if percent:
        out.append("percent")
    return out


def canonical_tokens(text: str) -> list[str]:
    """Canonical tokens of ``text`` (mirrors ``canonical_tokens`` in src/ask_checklist.rs)."""
    cleaned = _strip_thousands(_strip_possessives(_normalize_dashes(text)).lower())
    out: list[str] = []
    for _start, _end, raw in _raw_token_spans(cleaned):
        out.extend(_canonicalize_token(raw))
    return out


def _quoted_ranges(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in ("`", '"', "'"):
            prev_alnum = i > 0 and text[i - 1].isalnum()
            if c == "'" and prev_alnum:
                i += 1
                continue
            j = i + 1
            found: int | None = None
            while j < n:
                if text[j] == c:
                    next_alnum = j + 1 < n and text[j + 1].isalnum()
                    if c == "'" and next_alnum:
                        j += 1
                        continue
                    found = j
                    break
                j += 1
            if found is not None:
                if found > i + 1:
                    out.append((i + 1, found))
                i = found + 1
                continue
        i += 1
    return out


def salient_tokens(text: str) -> list[str]:
    """Salient (rare, exact) canonical tokens of ``text`` (mirrors ``salient_tokens``)."""
    cleaned = _strip_possessives(_strip_thousands(_normalize_dashes(text)))
    quotes = _quoted_ranges(cleaned)
    entries: list[dict[str, object]] = []
    for start, end, raw in _raw_token_spans(cleaned):
        pieces = _canonicalize_token(raw)
        if not pieces:
            continue
        has_digit = any(c.isascii() and c.isdigit() for c in raw)
        quoted = any(start < qe and end > qs for qs, qe in quotes)
        letters = [c for c in raw if c.isalpha()]
        starts_upper = bool(letters) and letters[0].isupper()
        is_first = not entries
        primary = pieces[0]
        proper = starts_upper and not is_first and len(raw) > 1 and primary not in _STOPWORDS
        unit_only = all(p in ("s", "ms", "percent", "usd") for p in pieces)
        mark = has_digit or ("_" in raw) or quoted or proper
        entries.append(
            {"pieces": pieces, "has_digit": has_digit, "unit_only": unit_only, "mark": mark}
        )
    flags = [bool(e["mark"]) for e in entries]
    for i, entry in enumerate(entries):
        if entry["unit_only"] and (
            (i > 0 and bool(entries[i - 1]["has_digit"]))
            or (i + 1 < len(entries) and bool(entries[i + 1]["has_digit"]))
        ):
            flags[i] = True
    seen: set[str] = set()
    out: list[str] = []
    for entry, rare in zip(entries, flags, strict=True):
        if not rare:
            continue
        for piece in entry["pieces"]:  # type: ignore[union-attr]
            if piece not in seen:
                seen.add(piece)
                out.append(piece)
    return out


def _has_content_term(text: str) -> bool:
    return any(
        token not in _STOPWORDS
        and not (len(token) == 1 and not (token.isascii() and token.isdigit()))
        for token in canonical_tokens(text)
    )


_SUBPART_SEPARATORS = (", and ", " and ", ". ", ", ", "?", ";", "! ")


def question_subparts(question: str) -> list[str]:
    """Split ``question`` into its subparts (mirrors ``question_subparts`` in src/ask.rs)."""
    trimmed = question.strip()
    if not trimmed:
        return []

    def push_subpart(raw: str) -> None:
        cleaned = raw.strip().strip(",;?!.:").strip()
        if not cleaned or not _has_content_term(cleaned):
            return
        if any(p.lower() == cleaned.lower() for p in parts):
            return
        parts.append(cleaned)

    parts: list[str] = []
    start = 0
    i = 0
    n = len(trimmed)
    while i < n:
        matched: str | None = None
        for sep in _SUBPART_SEPARATORS:
            if trimmed[i : i + len(sep)].lower() == sep:
                matched = sep
                break
        if matched is not None:
            push_subpart(trimmed[start:i])
            i += len(matched)
            start = i
        else:
            i += 1
    push_subpart(trimmed[start:])
    return parts if parts else [trimmed]


_ABBREVIATIONS = frozenset(
    {
        "e.g",
        "i.e",
        "etc",
        "vs",
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "inc",
        "ltd",
        "co",
        "corp",
        "no",
        "fig",
        "approx",
        "dept",
        "est",
        "al",
        "u.s",
        "u.k",
        "u.n",
        "a.m",
        "p.m",
    }
)


def _is_abbreviation_dot(text: str, dot_pos: int) -> bool:
    start = dot_pos
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "."):
        start -= 1
    word = text[start:dot_pos]
    if "." in word:
        return True
    if word.lower() in _ABBREVIATIONS:
        return True
    return len(word) == 1 and word.isupper()


def _is_checklist_noise(sentence: str) -> bool:
    s = sentence.strip()
    if s.endswith(("✓", "✔")):
        return True
    if _is_chat_noise(s):
        return True
    s = s.lstrip("-*• ")
    return s.startswith(("[ ]", "[x]", "[X]", "☐", "☑"))


def _push_sentence(text: str, start: int, end: int, out: list[str]) -> None:
    trimmed = text[start:end].strip().lstrip("-*•#> \t\n\r\v\f").strip()
    count = len(trimmed)
    if _SENTENCE_MIN_CHARS <= count <= _SENTENCE_MAX_CHARS:
        out.append(trimmed)


def split_sentences(text: str) -> list[str]:
    """Sentence candidates of ``text`` (mirrors ``split_sentences`` in src/ask_checklist.rs)."""
    out: list[str] = []
    start = 0
    n = len(text)
    for i, ch in enumerate(text):
        nxt = text[i + 1] if i + 1 < n else None
        boundary: tuple[int, int] | None = None
        if ch in ("\n", "\r", ";"):
            boundary = (i, i + 1)
        elif ch in ("!", "?"):
            if nxt is None or nxt.isspace():
                boundary = (i + 1, i + 1)
        elif ch == "." and (nxt is None or nxt.isspace()) and not _is_abbreviation_dot(text, i):
            boundary = (i + 1, i + 1)
        if boundary is not None:
            _push_sentence(text, start, boundary[0], out)
            start = boundary[1]
    _push_sentence(text, start, n, out)
    return out


def _content_terms(text: str) -> list[tuple[str, int, bool]]:
    rare = set(salient_tokens(text))
    seen: set[str] = set()
    out: list[tuple[str, int, bool]] = []
    for token in canonical_tokens(text):
        if token in _STOPWORDS or (len(token) == 1 and not (token.isascii() and token.isdigit())):
            continue
        if token in seen:
            continue
        seen.add(token)
        is_rare = token in rare
        out.append((token, 3 if is_rare else 1, is_rare))
    return out


def evidence_sentences(
    sources: Sequence[ChecklistSource], subparts: Sequence[str]
) -> list[Evidence]:
    """Covering source sentences per source (mirrors ``evidence_sentences`` in
    ``src/ask_checklist.rs``): a sentence is eligible with >=1 rare/numeric term or at least 2
    of the subpart's content terms; chat/markdown noise is excluded; at most
    ``EVIDENCE_PER_SOURCE`` sentences per source and ``EVIDENCE_MAX`` total, deduplicated by
    ``(source, sentence)``."""
    out: list[Evidence] = []
    seen: set[tuple[int, str]] = set()
    subpart_terms = [_content_terms(s) for s in subparts]
    for source in sources:
        if len(out) >= EVIDENCE_MAX:
            break
        title_tokens = set(canonical_tokens(source.title)) if source.title else set()
        sentences = split_sentences(source.text)
        sentence_tokens = [set(canonical_tokens(s)) for s in sentences]
        chosen: set[int] = set()
        taken_in_source = 0
        for terms in subpart_terms:
            if len(out) >= EVIDENCE_MAX or taken_in_source >= EVIDENCE_PER_SOURCE:
                break
            if not terms:
                continue
            scored: list[tuple[int, int]] = []
            for idx, tokens in enumerate(sentence_tokens):
                if _is_checklist_noise(sentences[idx]):
                    continue
                matched_content = 0
                matched_rare = 0
                score = 0
                for token, weight, is_rare in terms:
                    if token in tokens:
                        matched_content += 1
                        if is_rare:
                            matched_rare += 1
                        score += weight * 2 if token in title_tokens else weight
                if not (matched_rare >= 1 or matched_content >= 2):
                    continue
                scored.append((score, idx))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            for _score, idx in scored:
                if taken_in_source >= EVIDENCE_PER_SOURCE or len(out) >= EVIDENCE_MAX:
                    break
                if idx in chosen:
                    continue
                sentence = sentences[idx].strip()
                if (source.number, sentence) in seen:
                    continue
                seen.add((source.number, sentence))
                chosen.add(idx)
                out.append(Evidence(source.number, sentence))
                taken_in_source += 1
    return out


def uncovered_evidence(draft: str, evidence: Sequence[Evidence]) -> list[Evidence]:
    """Evidence sentences the draft does not cover (mirrors ``uncovered_evidence``): a sentence
    is covered when every salient token is in the draft or the draft contains it verbatim."""
    draft_tokens = set(canonical_tokens(draft))
    out: list[Evidence] = []
    seen: set[str] = set()
    for ev in evidence:
        sentence = ev.sentence.strip()
        if not sentence or _is_checklist_noise(sentence):
            continue
        if sentence in draft:
            continue
        salient = salient_tokens(sentence)
        if not salient:
            continue
        if all(token in draft_tokens for token in salient):
            continue
        if sentence in seen:
            continue
        seen.add(sentence)
        out.append(Evidence(ev.number, sentence))
    return out


def render_checklist(evidence: Sequence[Evidence]) -> str:
    """Render the checklist section (mirrors ``render_checklist`` in src/ask_checklist.rs)."""
    lines: list[str] = []
    seen: set[str] = set()
    for ev in evidence:
        sentence = ev.sentence.strip()
        if not sentence or _is_checklist_noise(sentence):
            continue
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- {sentence} [{ev.number}]")
    if not lines:
        return ""
    return CHECKLIST_HEADER + "\n" + "\n".join(lines)


def _cited_numbers(text: str) -> set[int]:
    out: set[int] = set()
    rest = text
    while True:
        open_ = rest.find("[")
        if open_ < 0:
            break
        after = rest[open_ + 1 :]
        close = after.find("]")
        if close < 0:
            break
        inner = after[:close]
        parts = [p.strip() for p in inner.split(",")]
        if all(p and p.isascii() and p.isdigit() for p in parts):
            for p in parts:
                out.add(int(p))
            rest = after[close + 1 :]
        else:
            rest = after
    return out


def checklist_sources(documents: Sequence[Doc]) -> list[ChecklistSource]:
    """The numbered sources for the checklist and fact-quotes stages from snapshot documents.

    Mirrors ``checklist_sources`` in src/ask.rs: every chunk of each document (not only the
    chunks the prompt context budget kept), in ``ord`` order, joined by newlines.
    """
    out: list[ChecklistSource] = []
    for n, doc in enumerate(documents, 1):
        chunks = sorted(doc.chunks, key=lambda c: c.ord)
        text = "\n".join(c.text.strip() for c in chunks)
        out.append(ChecklistSource(number=n, title=doc.title, text=text))
    return out


def checklist_uncovered(
    question: str, draft_body: str, sources: Sequence[ChecklistSource]
) -> list[Evidence]:
    """Uncovered evidence for a draft (single-fact: cited sources only; aggregation: all)."""
    if is_aggregation_question(question):
        filtered = list(sources)
    else:
        allowed = _cited_numbers(draft_body)
        filtered = [s for s in sources if s.number in allowed]
    if not filtered:
        return []
    subparts = question_subparts(question)
    evidence = evidence_sentences(filtered, subparts)
    return uncovered_evidence(draft_body, evidence)


def apply_checklist_quotes(
    question: str, raw_answer: str, sources: Sequence[ChecklistSource]
) -> tuple[str, bool]:
    """``STRATA_ASK_CHECKLIST=quotes`` (mirrors ``apply_checklist_quotes`` in src/ask.rs)."""
    body, span = split_short_answer(raw_answer)
    if not body.strip():
        return raw_answer, False
    uncovered = checklist_uncovered(question, body, sources)
    if not uncovered:
        return raw_answer, False
    rendered = render_checklist(uncovered)
    if not rendered:
        return raw_answer, False
    merged = body.rstrip() + "\n\n" + rendered
    out = f"{merged}\nShort answer: {span}" if span is not None else merged
    return out, True


def checklist_user_message(question: str, draft_body: str, uncovered: Sequence[Evidence]) -> str:
    """The repair call's user message (mirrors ``checklist_user_message`` in src/ask.rs)."""
    out = (
        f"Question: {question}\n\nDraft answer:\n{draft_body}\n\n"
        "Uncovered source sentences (numbered by source):\n"
    )
    for ev in uncovered:
        out += f"- {ev.sentence.strip()} [{ev.number}]\n"
    return out


# ---------------------------------------------------------------------------------------------
# Validated fact-quote completeness pass (src/ask.rs FACT_QUOTES_PROMPT; STRATA_ASK_FACT_QUOTES)
# ---------------------------------------------------------------------------------------------

FACT_QUOTES_MAX = 8
FACT_QUOTES_MAX_ADDED_CHARS = 1500
FACT_QUOTE_MAX_CHARS = 400


def is_refusal_like_reply(reply: str) -> bool:
    """True when a verify reply is a ``NONE`` sentinel or a refusal rather than a rewritten
    answer (mirrors ``is_refusal_like_reply`` in src/ask.rs)."""
    text = reply.strip()
    if not text:
        return True
    if all(_is_none_line(line) for line in text.splitlines()):
        return True
    lower = _collapse_whitespace(text).lower()
    prefixes = (
        "i'm sorry",
        "i am sorry",
        "sorry",
        "i apologize",
        "apologies",
        "i cannot",
        "i can't",
        "i am unable",
        "i'm unable",
        "i am not able",
        "i don't know",
        "i do not know",
        "as an ai",
        "unable to answer",
        "cannot answer",
    )
    return any(lower.startswith(prefix) for prefix in prefixes)


@dataclass(frozen=True)
class FactQuote:
    subpart: int
    source: int
    quote: str
    attribute: str


def _json_number_to_index(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def parse_fact_quotes(reply: str) -> list[FactQuote] | None:
    """Parse a fact-quotes reply (mirrors ``parse_fact_quotes`` in src/ask.rs): JSON object
    ``{"facts":[...]}`` (optionally fenced) or a bare JSON array; ``NONE`` is an empty list;
    malformed shapes return ``None``."""
    trimmed = reply.strip()
    if not trimmed:
        return None
    if _is_none_line(trimmed):
        return []
    body = _strip_json_fence(trimmed)
    if body is None:
        return None
    try:
        value = json.loads(body.strip())
    except (ValueError, TypeError):
        return None
    items: object
    if isinstance(value, dict):
        items = value.get("facts")
        if not isinstance(items, list):
            return None
    elif isinstance(value, list):
        items = value
    else:
        return None
    out: list[FactQuote] = []
    for item in items:
        if not isinstance(item, dict):
            return None
        subpart = _json_number_to_index(item.get("subpart"))
        source = _json_number_to_index(item.get("source"))
        quote = item.get("quote")
        attribute = item.get("attribute")
        if subpart is None or source is None:
            return None
        if not isinstance(quote, str) or not isinstance(attribute, str):
            return None
        out.append(FactQuote(subpart, source, quote, attribute))
    return out


def validate_fact_quotes(
    parsed: Sequence[FactQuote],
    draft_body: str,
    sources: Sequence[ChecklistSource],
    n_subparts: int,
) -> list[FactQuote]:
    """Validate parsed fact quotes against the draft and numbered sources (mirrors
    ``validate_fact_quotes`` in src/ask.rs): in-range source/subpart, whitespace-normalised
    verbatim substring of the cited source's text, non-noise and <=400 chars, not already in
    the draft, at least one salient token absent from the draft, deduped, and capped at
    ``FACT_QUOTES_MAX`` quotes and ``FACT_QUOTES_MAX_ADDED_CHARS`` rendered chars (header,
    bullet prefixes and newlines included)."""
    draft_tokens = set(canonical_tokens(draft_body))
    draft_flat = _collapse_whitespace(draft_body).lower()
    normalized_sources = {s.number: _collapse_whitespace(s.text) for s in sources}
    header_chars = len(CHECKLIST_HEADER)
    out: list[FactQuote] = []
    seen: set[str] = set()
    added_chars = 0
    for fact in parsed:
        if len(out) >= FACT_QUOTES_MAX:
            break
        if fact.subpart == 0 or fact.subpart > n_subparts:
            continue
        source_text = normalized_sources.get(fact.source)
        if source_text is None:
            continue
        quote = _collapse_whitespace(fact.quote.strip())
        quote_chars = len(quote)
        if not quote or quote_chars > FACT_QUOTE_MAX_CHARS or _is_noise_line(quote):
            continue
        if quote not in source_text:
            continue
        if quote.lower() in draft_flat:
            continue
        salient = salient_tokens(quote)
        if not salient or not any(token not in draft_tokens for token in salient):
            continue
        key = quote.lower()
        if key in seen:
            continue
        seen.add(key)
        bullet_len = quote_chars + len(str(fact.source)) + 5
        rendered_len = header_chars + 1 + bullet_len if not out else 1 + bullet_len
        if added_chars + rendered_len > FACT_QUOTES_MAX_ADDED_CHARS:
            break
        added_chars += rendered_len
        out.append(FactQuote(fact.subpart, fact.source, quote, fact.attribute))
    return out


def render_fact_quotes(quotes: Sequence[FactQuote]) -> str:
    """Render validated fact quotes as deterministic ``- <quote> [n]`` bullets under the shared
    checklist header; empty when there is nothing to append."""
    if not quotes:
        return ""
    lines = [f"- {q.quote} [{q.source}]" for q in quotes]
    return CHECKLIST_HEADER + "\n" + "\n".join(lines)


def merge_fact_quotes(
    draft_body: str,
    reply: str,
    sources: Sequence[ChecklistSource],
    n_subparts: int,
) -> str | None:
    """Parse, validate and append fact-quote bullets to ``draft_body`` (mirrors
    ``merge_fact_quotes`` in src/ask.rs); ``None`` when the reply is malformed or nothing
    validates."""
    parsed = parse_fact_quotes(reply)
    if parsed is None:
        return None
    validated = validate_fact_quotes(parsed, draft_body, sources, n_subparts)
    if not validated:
        return None
    rendered = render_fact_quotes(validated)
    return draft_body.rstrip() + "\n\n" + rendered


def fact_quotes_user_message(
    question: str,
    subparts: Sequence[str],
    draft_body: str,
    sources: Sequence[ChecklistSource],
) -> str:
    """The fact-quotes call's user message (mirrors ``fact_quotes_user_message`` in src/ask.rs)."""
    out = f"Question: {question}\n\nSubparts:\n"
    for i, subpart in enumerate(subparts, 1):
        out += f"{i}. {subpart.strip()}\n"
    out += f"\nDraft answer:\n{draft_body}\n\nSources:\n"
    for source in sources:
        out += f"[{source.number}]"
        title = (source.title or "").strip()
        if title:
            out += " " + title
        out += "\n" + source.text.strip() + "\n\n"
    return out


def parse_backoff(raw: str) -> tuple[float, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    try:
        values = tuple(float(p) for p in parts)
    except ValueError as e:
        raise ReplayError(f"--retry-backoff must be comma-separated seconds, got {raw!r}") from e
    if any(v < 0 for v in values):
        raise ReplayError("--retry-backoff values must be >= 0")
    return values


def select_questions(
    questions: list[Question], ids_path: Path | None, limit: int
) -> list[Question]:
    if ids_path is not None:
        text = ids_path.read_text(encoding="utf-8").strip()
        if text.startswith("["):
            wanted = set(json.loads(text))
        else:
            wanted = set()
            for line in text.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = row.get("question_id") if isinstance(row, dict) else row
                if isinstance(qid, str):
                    wanted.add(qid)
        questions = [q for q in questions if q.question_id in wanted]
    if limit > 0:
        questions = questions[:limit]
    return questions


def build_snapshot(
    args: argparse.Namespace, questions: list[Question]
) -> tuple[dict[str, SnapshotRow], dict[str, Any]]:
    """The per-question prompt documents: a snapshot file, or the gold documents (oracle)."""
    if args.gold_only and args.snapshot is not None:
        raise ReplayError("--gold-only and --snapshot are mutually exclusive")
    info: dict[str, Any]
    if args.gold_only:
        corpus = PgCorpus(
            host=args.pg_host,
            port=args.pg_port,
            user=args.pg_user,
            database=args.pg_db,
            psql=args.psql,
        )
        rows, missing = gold_snapshot_rows(questions, corpus)
        if missing:
            log(f"WARNING: {len(missing)} gold dsid(s) not found in the bench corpus")
        info = {"mode": "gold-only", "gold_dsids_missing": missing}
        snap = {r.question_id: r for r in rows}
    else:
        if args.snapshot is None:
            raise ReplayError("pass --snapshot FILE or --gold-only")
        snap = load_snapshot(args.snapshot)
        missing_q = [q.question_id for q in questions if q.question_id not in snap]
        if missing_q:
            raise ReplayError(
                f"{len(missing_q)} question(s) missing from the snapshot: "
                f"{', '.join(missing_q[:5])}"
            )
        info = {"mode": "snapshot", "snapshot": str(args.snapshot)}
    top_docs = getattr(args, "top_docs", 0)
    if top_docs > 0:
        snap = limit_snapshot_rows(snap, top_docs)
        info["top_docs"] = top_docs
    return snap, info


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Answer-only replay from a recorded snapshot")
    ap.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    ap.add_argument("--ids", type=Path, default=None, help="restrict to these question ids")
    ap.add_argument("--snapshot", type=Path, default=None, help="snapshot JSONL")
    ap.add_argument(
        "--gold-only",
        action="store_true",
        help="oracle: the gold document(s) as the only prompt source (needs the bench Postgres)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="v11")
    ap.add_argument("--system-prompt-file", type=Path, default=None)
    ap.add_argument(
        "--verify",
        choices=sorted(set(VERIFY_PROMPTS) | {"checklist-quotes"}),
        default=None,
        help="second chat pass over the draft with the same sources: 'strict' reviews and "
        "corrects the answer, 'additive' rewrites the answer adding facts the draft omits, "
        "'supplement' returns only the missing facts and the caller appends them to the draft, "
        "'aggregate' is the source-by-source checklist pass on aggregation questions only "
        "(is_aggregation_question; mirrors STRATA_ASK_VERIFY=aggregate), 'checklist' is the "
        "deterministic evidence-checklist repair call over only the uncovered source sentences "
        "(mirrors STRATA_ASK_CHECKLIST=repair), and 'checklist-quotes' appends the uncovered "
        "sentences verbatim with no chat call (mirrors STRATA_ASK_CHECKLIST=quotes) "
        "(prompts.VERIFY_PROMPTS plus checklist-quotes)",
    )
    ap.add_argument("--verify-prompt-file", type=Path, default=None)
    ap.add_argument(
        "--max-docs",
        type=int,
        default=0,
        help="cap single-fact (non-aggregation) questions to the first this-many snapshot "
        "documents (mirrors STRATA_ASK_MAX_DOCUMENTS; 0 = off, aggregation questions exempt)",
    )
    ap.add_argument(
        "--source-match",
        choices=["off", "rank", "select"],
        default="off",
        help="mirror STRATA_ASK_SOURCE_MATCH: 'rank' appends the deterministic match line and "
        "moves matched sources to the front via one chat call; 'select' also drops documents "
        "beyond --max-docs on single-fact questions",
    )
    ap.add_argument(
        "--source-match-docs",
        type=int,
        default=SOURCE_MATCH_DEFAULT_DOCS,
        help="top-N documents considered by the source-match line/call (mirrors "
        "STRATA_ASK_SOURCE_MATCH_DOCS, default 20, 1..=50)",
    )
    ap.add_argument(
        "--fact-quotes",
        action="store_true",
        help="mirror STRATA_ASK_FACT_QUOTES (default false): one bounded chat call asks for up "
        "to 8 missing facts as strict JSON; each quote is validated as a verbatim substring of "
        "the cited source and appended as `- <quote> [n]` bullets after verify/checklist",
    )
    ap.add_argument(
        "--continue-truncated",
        action="store_true",
        help="mirror STRATA_ASK_CONTINUE_TRUNCATED (default false): when a synthesis reply ends "
        "with finish_reason=length and --max-tokens < 8192, retry once at 8192 tokens and keep "
        "the reply that did not hit length (or the longer text if both did); not applied with "
        "--draft-from (no synthesis call)",
    )
    ap.add_argument(
        "--draft-from",
        type=Path,
        default=None,
        help="reuse each row's recorded draft_reply from <dir>/replay.jsonl (or answers.jsonl) "
        "as a fixed synthesis draft, skipping the synthesis chat call so variants are compared "
        "on the identical draft",
    )
    ap.add_argument("--chat-url", default=os.environ.get("REPLAY_CHAT_URL", DEFAULT_CHAT_URL))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument(
        "--enable-reasoning",
        action="store_true",
        help="send enable_reasoning=true (default false, the bench server's thinking=false)",
    )
    ap.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN_FILE)
    ap.add_argument("--token-key", default=DEFAULT_TOKEN_KEY)
    ap.add_argument("--token", default=os.environ.get("REPLAY_CHAT_TOKEN") or None)
    ap.add_argument("--tenant", default=os.environ.get("STRATA_TENANT_ID") or None)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry-backoff", default=",".join(str(int(s)) for s in DEFAULT_RETRY_BACKOFF))
    ap.add_argument(
        "--context-max-chars",
        type=int,
        default=DEFAULT_CONTEXT_MAX_CHARS,
        help="mirror STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS: the single global character budget "
        "for all documents' prompt chunks (ranked plus expanded; default 160000, the server "
        "default)",
    )
    ap.add_argument(
        "--expansion-fair",
        action="store_true",
        default=DEFAULT_EXPANSION_FAIR,
        help="mirror STRATA_ASK_EXPANSION_FAIR: fair-share document expansion before rank-1 "
        "surplus, partial passage labels and chunk-overlap stripping (default off, the server "
        "default)",
    )
    ap.add_argument(
        "--top-docs",
        type=int,
        default=0,
        help="limit each snapshot row to its first this-many documents in retrieval rank order "
        "(0 = off; cannot pad a snapshot that holds fewer documents, e.g. a cited-docs-only "
        "snapshot)",
    )
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    # Bench corpus Postgres (only for --gold-only), read through psql.
    ap.add_argument("--pg-host", default=os.environ.get("PGHOST", "127.0.0.1"))
    ap.add_argument("--pg-port", type=int, default=int(os.environ.get("PGPORT", "15432")))
    ap.add_argument("--pg-user", default=os.environ.get("PGUSER", "postgres"))
    ap.add_argument("--pg-db", default=os.environ.get("PGDATABASE", "postgres"))
    ap.add_argument("--psql", default="psql")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if args.retries < 0:
        ap.error("--retries must be >= 0")
    if args.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    if args.max_docs < 0:
        ap.error("--max-docs must be >= 0")
    if args.source_match_docs < 1 or args.source_match_docs > SOURCE_MATCH_MAX_DOCS:
        ap.error(f"--source-match-docs must be between 1 and {SOURCE_MATCH_MAX_DOCS}")
    if args.context_max_chars < 0:
        ap.error("--context-max-chars must be >= 0")
    if args.top_docs < 0:
        ap.error("--top-docs must be >= 0")
    return args


def _load_draft_from(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Question-id -> source replay row with a recorded ``draft_reply`` from a previous run.

    Reads ``<run_dir>/replay.jsonl`` and ``<run_dir>/answers.jsonl``; per question the replay
    row carrying a non-empty ``draft_reply`` wins, otherwise the answers row carrying one is
    used. Raises ``ReplayError`` when no file exists or no row carries a non-empty
    ``draft_reply``.
    """
    replay_path = run_dir / "replay.jsonl"
    answers_path = run_dir / "answers.jsonl"
    existing = [p for p in (replay_path, answers_path) if p.is_file()]
    if not existing:
        raise ReplayError(f"--draft-from {run_dir}: no replay.jsonl or answers.jsonl")
    by_file: dict[Path, dict[str, dict[str, Any]]] = {}
    for path in existing:
        rows: dict[str, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise ReplayError(f"--draft-from {path}: invalid JSON line: {e}") from e
            if isinstance(row, dict) and isinstance(row.get("question_id"), str):
                rows[row["question_id"]] = row
        by_file[path] = rows

    def has_draft(row: dict[str, Any] | None) -> bool:
        return bool(row) and isinstance(row.get("draft_reply"), str) and bool(row["draft_reply"])

    replay_rows = by_file.get(replay_path, {})
    answers_rows = by_file.get(answers_path, {})
    merged: dict[str, dict[str, Any]] = {}
    for qid in set(replay_rows) | set(answers_rows):
        replay_row = replay_rows.get(qid)
        answers_row = answers_rows.get(qid)
        chosen: dict[str, Any] | None
        if has_draft(replay_row):
            chosen = replay_row
        elif has_draft(answers_row):
            chosen = answers_row
        else:
            chosen = replay_row if replay_row is not None else answers_row
        if chosen is not None:
            merged[qid] = chosen
    if any(has_draft(row) for row in merged.values()):
        return merged
    raise ReplayError(f"--draft-from {run_dir}: no row carries draft_reply")


async def run_async(args: argparse.Namespace) -> dict[str, Any]:
    started_at = datetime.now(UTC).isoformat()
    questions = select_questions(load_questions(args.questions), args.ids, args.limit)
    if not questions:
        raise ReplayError("no questions selected")
    system_prompt = resolve_prompt(args.prompt, args.system_prompt_file)
    checklist_mode = args.verify if args.verify in ("checklist", "checklist-quotes") else None
    verify_prompt = (
        resolve_prompt("v11", args.verify_prompt_file) if args.verify_prompt_file else None
    ) or (VERIFY_PROMPTS.get(args.verify) if args.verify else None)
    # The verify mode recorded in meta.json: off / additive / supplement / aggregate, or
    # "custom" for a --verify-prompt-file without --verify.
    # A --verify-prompt-file overrides the named variant's prompt, so the mode is "custom".
    verify_mode = (
        "custom" if args.verify_prompt_file is not None else (args.verify if args.verify else "off")
    )
    backoff = parse_backoff(args.retry_backoff)
    # Verify passes and checklist repair share the server's floored/capped budget.
    verify_budget = verify_max_tokens(args.max_tokens)
    snap, snap_info = build_snapshot(args, questions)
    draft_from: Path | None = getattr(args, "draft_from", None)
    draft_rows: dict[str, dict[str, Any]] | None = None
    draft_source = "synthesis"
    if draft_from is not None:
        draft_rows = _load_draft_from(draft_from)
        draft_source = str(draft_from)
        log(f"draft-from {draft_source}: {len(draft_rows)} recorded row(s)")

    token = args.token or load_token(args.token_file, args.token_key)
    headers = _chat_headers(token, args.tenant)
    url = args.chat_url.rstrip("/") + "/chat/completions"

    args.out.mkdir(parents=True, exist_ok=True)
    answers_path = args.out / "answers.jsonl"
    replay_path = args.out / "replay.jsonl"

    done: dict[str, dict[str, Any]] = {}
    if args.resume and answers_path.is_file() and replay_path.is_file():
        prev_ans = {}
        for line in answers_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                prev_ans[row["question_id"]] = row
        for line in replay_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                qid = row.get("question_id")
                if qid in prev_ans and "error" not in row:
                    done[qid] = {"answer": prev_ans[qid], "replay": row}

    remaining = [q for q in questions if q.question_id not in done]
    log(f"{len(questions)} questions, {len(done)} resumed, {len(remaining)} to replay")

    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency * 2, max_keepalive_connections=8)
    timeout = httpx.Timeout(args.timeout_s)
    results: dict[str, dict[str, Any]] = dict(done)
    errors = 0

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as http:

        async def one(q: Question) -> dict[str, Any]:
            nonlocal errors
            async with sem:
                row = snap.get(q.question_id)
                documents = list(row.documents) if row else []
                # The server's document-evidence expansion (one global budget, fair-share when
                # STRATA_ASK_EXPANSION_FAIR) runs on the full retrieval results before
                # source-match reordering and the document cap: allocate first and carry each
                # document's included chunks with it.
                included_by_dsid = {
                    doc.dsid: chunks
                    for doc, chunks in zip(
                        documents,
                        included_chunks_for_documents(
                            documents,
                            context_max_chars=args.context_max_chars,
                            fair=args.expansion_fair,
                        ),
                        strict=True,
                    )
                }
                aggregate_question = is_aggregation_question(q.question)
                meta: dict[str, Any] = {
                    "question_id": q.question_id,
                    "question_type": q.question_type,
                    "prompt": args.prompt,
                    "draft_source": draft_source,
                }
                draft_reply: str | None = None
                draft_finish_reason: str | None = None
                if draft_rows is not None:
                    draft_row = draft_rows.get(q.question_id)
                    raw_draft = draft_row.get("draft_reply") if draft_row else None
                    if not isinstance(raw_draft, str) or not raw_draft:
                        errors += 1
                        meta["error"] = f"draft_from: no draft_reply for {q.question_id}"
                        return {
                            "answer": {
                                "question_id": q.question_id,
                                "answer": "",
                                "document_ids": [],
                            },
                            "replay": meta,
                        }
                    draft_reply = raw_draft
                    raw_finish = (
                        draft_row.get("draft_finish_reason") if draft_row is not None else None
                    )
                    if raw_finish is None and draft_row is not None:
                        raw_finish = draft_row.get("finish_reason")
                    draft_finish_reason = str(raw_finish) if raw_finish is not None else None
                match_lines: dict[str, str] = {}
                matched: list[int] = []
                if args.source_match != "off":
                    terms = question_terms(q.question)
                    included_for_sm = [included_by_dsid[d.dsid] for d in documents]
                    match_lines = match_lines_for_documents(
                        terms,
                        documents,
                        args.source_match_docs,
                        included=included_for_sm,
                    )
                    candidates = source_match_candidates(
                        terms,
                        documents,
                        args.source_match_docs,
                        included=included_for_sm,
                    )
                    if candidates:
                        sm_start = time.perf_counter()
                        try:
                            sm_res = await asyncio.wait_for(
                                chat_complete(
                                    http,
                                    url,
                                    headers,
                                    model=args.model,
                                    messages=source_match_chat_messages(q.question, candidates),
                                    max_tokens=SOURCE_MATCH_MAX_TOKENS,
                                    temperature=args.temperature,
                                    enable_reasoning=args.enable_reasoning,
                                    retries=args.retries,
                                    backoff=backoff,
                                ),
                                timeout=SOURCE_MATCH_TIMEOUT_S,
                            )
                            if sm_res.finish_reason == "length":
                                # Mirrors match_sources_with_timeout in src/ask.rs: a truncated
                                # reply is rejected and the original source order is kept.
                                meta["source_match_error"] = "truncated reply"
                                meta["source_match_truncated"] = True
                            else:
                                parsed = parse_source_match(sm_res.text, len(candidates))
                                if parsed is None:
                                    meta["source_match_error"] = "invalid JSON reply"
                                else:
                                    matched = parsed
                            meta["source_match_latency_ms"] = round(sm_res.latency_ms, 1)
                            meta["source_match_attempts"] = sm_res.attempts
                        except TimeoutError:
                            # Mirrors SOURCE_MATCH_TIMEOUT=60 s: fail-soft, original order.
                            meta["source_match_timeout"] = True
                            meta["source_match_error"] = "timeout"
                            meta["source_match_latency_ms"] = round(
                                (time.perf_counter() - sm_start) * 1000.0, 1
                            )
                        except Exception as e:
                            meta["source_match_error"] = f"{type(e).__name__}: {e}"[:300]
                    if matched:
                        documents = reorder_documents(documents, matched)
                    meta["source_match_mode"] = args.source_match
                    meta["source_match_matched"] = matched
                # `select` caps only when the source-match model named at least one matching
                # source; when it matched none (empty/failed/invalid reply) every source is kept.
                if args.source_match != "select" or matched:
                    documents = cap_documents_for_question(documents, q.question, args.max_docs)
                included = [included_by_dsid[doc.dsid] for doc in documents]
                messages = render_messages(
                    system_prompt,
                    q.question,
                    documents,
                    context_max_chars=args.context_max_chars,
                    fair=args.expansion_fair,
                    match_lines=match_lines or None,
                    included=included,
                )
                budget = source_budget_stats(
                    documents,
                    context_max_chars=args.context_max_chars,
                    fair=args.expansion_fair,
                    included=included,
                )
                meta["n_documents"] = len(documents)
                meta["prompt_chars"] = sum(len(m["content"]) for m in messages)
                # The budget/mode used and whether the global cap truncated the prompt sources
                # (or the always-kept ranked chunks alone exceed the budget).
                meta["context_max_chars"] = args.context_max_chars
                meta["expansion_fair"] = args.expansion_fair
                meta["source_chars"] = budget.source_chars
                meta["source_chars_available"] = budget.source_chars_available
                meta["prompt_truncated"] = budget.prompt_truncated
                meta["prompt_over_budget"] = budget.prompt_over_budget
                checklist_fired = False
                fact_quotes_fired = False
                answer_row = {"question_id": q.question_id, "answer": "", "document_ids": []}
                try:
                    if draft_reply is not None:
                        # --draft-from: reuse the recorded synthesis draft; no synthesis call.
                        res = ChatResult(
                            text=draft_reply,
                            finish_reason=draft_finish_reason,
                            attempts=0,
                            latency_ms=0.0,
                        )
                    else:
                        res = await chat_complete(
                            http,
                            url,
                            headers,
                            model=args.model,
                            messages=messages,
                            max_tokens=args.max_tokens,
                            temperature=args.temperature,
                            enable_reasoning=args.enable_reasoning,
                            retries=args.retries,
                            backoff=backoff,
                        )
                        if (
                            args.continue_truncated
                            and res.finish_reason == "length"
                            and args.max_tokens < MAX_ANSWER_TOKENS
                        ):
                            # Mirrors generate_answer + STRATA_ASK_CONTINUE_TRUNCATED in
                            # src/ask.rs: retry once at MAX_ANSWER_TOKENS, keep the reply that
                            # did not hit length (or the longer text if both did).
                            meta["continue_truncated_retried"] = True
                            first_res = res
                            try:
                                retry = await chat_complete(
                                    http,
                                    url,
                                    headers,
                                    model=args.model,
                                    messages=messages,
                                    max_tokens=MAX_ANSWER_TOKENS,
                                    temperature=args.temperature,
                                    enable_reasoning=args.enable_reasoning,
                                    retries=args.retries,
                                    backoff=backoff,
                                )
                                retry_truncated = retry.finish_reason == "length"
                                if not retry_truncated or len(retry.text) > len(first_res.text):
                                    chosen = retry
                                    meta["continue_truncated_outcome"] = "retry"
                                else:
                                    chosen = first_res
                                    meta["continue_truncated_outcome"] = "first"
                                res = ChatResult(
                                    text=chosen.text,
                                    finish_reason=chosen.finish_reason,
                                    attempts=first_res.attempts + retry.attempts,
                                    latency_ms=first_res.latency_ms + retry.latency_ms,
                                )
                            except Exception as e:
                                meta["continue_truncated_error"] = f"{type(e).__name__}: {e}"[:300]
                                res = first_res
                except Exception as e:
                    errors += 1
                    meta["error"] = f"{type(e).__name__}: {e}"[:500]
                    return {"answer": answer_row, "replay": meta}
                meta["draft_reply"] = res.text
                meta["draft_finish_reason"] = res.finish_reason
                draft_body, draft_span, _draft_docs = postprocess_answer(res.text, documents)
                raw_final = res.text
                latency_ms = res.latency_ms
                attempts = res.attempts
                finish = res.finish_reason
                if args.verify == "aggregate":
                    meta["aggregate_question"] = aggregate_question
                if (
                    verify_prompt is not None
                    and checklist_mode is None
                    and not (args.verify == "aggregate" and not aggregate_question)
                ):
                    # The review pass reads the same numbered sources and the draft, and returns
                    # the corrected final answer. A failed review keeps the draft.
                    verify_messages = [
                        {"role": "system", "content": verify_prompt},
                        {
                            "role": "user",
                            # Same rendering as the server's verify user message in
                            # src/ask.rs ("{sources}Question: {question}\n\nDraft
                            # answer:\n{body}\n"), including the trailing newline.
                            "content": messages[1]["content"]
                            + "\n\nDraft answer:\n"
                            + draft_body
                            + "\n",
                        },
                    ]
                    verify_timeout_s = (
                        AGGREGATE_VERIFY_TIMEOUT_S
                        if args.verify == "aggregate"
                        else SUPPLEMENT_VERIFY_TIMEOUT_S
                    )
                    try:
                        v_start = time.perf_counter()
                        vres: ChatResult | None
                        try:
                            vres = await asyncio.wait_for(
                                chat_complete(
                                    http,
                                    url,
                                    headers,
                                    model=args.model,
                                    messages=verify_messages,
                                    max_tokens=verify_budget,
                                    temperature=args.temperature,
                                    enable_reasoning=args.enable_reasoning,
                                    retries=args.retries,
                                    backoff=backoff,
                                ),
                                timeout=verify_timeout_s,
                            )
                        except TimeoutError:
                            vres = None
                            meta["verify_timeout"] = True
                            meta["verify_error"] = "timeout"
                            meta["verify_latency_ms"] = round(
                                (time.perf_counter() - v_start) * 1000.0, 1
                            )
                        if vres is not None:
                            latency_ms += vres.latency_ms
                            attempts += vres.attempts
                            meta["verify_latency_ms"] = round(vres.latency_ms, 1)
                            meta["verify_chars"] = len(vres.text)
                            # The answer's own finish_reason is the synthesis reply's; the
                            # verify reply's is recorded separately.
                            meta["verify_finish_reason"] = vres.finish_reason
                            if vres.finish_reason == "length":
                                # Mirrors verify_chat in src/ask.rs: a truncated verify reply
                                # is corrupt and is never applied; keep the draft.
                                meta["verify_truncated"] = True
                            elif not vres.text.strip():
                                # A blank verify reply keeps the draft (verify_chat).
                                raw_final = res.text
                            elif args.verify == "additive" and is_refusal_like_reply(vres.text):
                                # A NONE/refusal reply must never replace the draft (mirrors
                                # refine_additive_answer_with_timeout in src/ask.rs).
                                meta["verify_refusal_rejected"] = True
                                raw_final = res.text
                            elif args.verify == "supplement":
                                merged = merge_supplement(draft_body, vres.text)
                                # An unchanged draft keeps the original text verbatim
                                # (including its Short answer line); an applied supplement
                                # re-attaches the cleaned draft span.
                                raw_final = (
                                    res.text
                                    if merged == draft_body
                                    else _with_short_answer(merged, draft_span)
                                )
                            elif args.verify == "aggregate":
                                merged = merge_aggregate(draft_body, vres.text)
                                if merged == draft_body:
                                    raw_final = res.text
                                elif reply_has_aggregate_correction(vres.text):
                                    # A correction replaces the draft and drops its stale Short
                                    # answer span; keep the draft's [n] citations the
                                    # correction does not repeat.
                                    raw_final = preserve_draft_citations(draft_body, merged)
                                else:
                                    raw_final = _with_short_answer(merged, draft_span)
                            else:
                                # additive / strict rewrite the draft: keep the draft's [n]
                                # citations the rewrite dropped and re-attach the draft's
                                # Short answer span (refine_additive_answer in src/ask.rs).
                                raw_final = _with_short_answer(
                                    preserve_draft_citations(draft_body, vres.text),
                                    draft_span,
                                )
                    except Exception as e:
                        meta["verify_error"] = f"{type(e).__name__}: {e}"[:300]
                cl_sources: list[ChecklistSource] = []
                if checklist_mode is not None or args.fact_quotes:
                    cl_sources = checklist_sources(documents)
                if checklist_mode is not None:
                    # Mirrors STRATA_ASK_CHECKLIST (src/ask.rs + src/ask_checklist.rs) run after
                    # the verify stage: quotes appends uncovered source sentences verbatim with
                    # no chat call; checklist (repair) sends only those sentences to one bounded
                    # chat call and merges the bullets append-only (merge_supplement).
                    answer_body, answer_span = split_short_answer(raw_final)
                    if checklist_mode == "checklist-quotes":
                        raw_final, checklist_fired = apply_checklist_quotes(
                            q.question, raw_final, cl_sources
                        )
                    else:
                        cl_uncovered = checklist_uncovered(q.question, answer_body, cl_sources)
                        if cl_uncovered:
                            cl_messages = [
                                {"role": "system", "content": VERIFY_CHECKLIST_PROMPT},
                                {
                                    "role": "user",
                                    "content": checklist_user_message(
                                        q.question, answer_body, cl_uncovered
                                    ),
                                },
                            ]
                            try:
                                c_start = time.perf_counter()
                                cres: ChatResult | None
                                try:
                                    cres = await asyncio.wait_for(
                                        chat_complete(
                                            http,
                                            url,
                                            headers,
                                            model=args.model,
                                            messages=cl_messages,
                                            max_tokens=verify_budget,
                                            temperature=args.temperature,
                                            enable_reasoning=args.enable_reasoning,
                                            retries=args.retries,
                                            backoff=backoff,
                                        ),
                                        timeout=CHECKLIST_VERIFY_TIMEOUT_S,
                                    )
                                except TimeoutError:
                                    cres = None
                                    meta["checklist_timeout"] = True
                                    meta["checklist_error"] = "timeout"
                                    meta["checklist_latency_ms"] = round(
                                        (time.perf_counter() - c_start) * 1000.0, 1
                                    )
                                if cres is not None:
                                    meta["checklist_latency_ms"] = round(cres.latency_ms, 1)
                                    meta["checklist_chars"] = len(cres.text)
                                    meta["checklist_finish_reason"] = cres.finish_reason
                                    if cres.finish_reason == "length":
                                        meta["checklist_truncated"] = True
                                    elif cres.text.strip():
                                        merged = merge_supplement(answer_body, cres.text)
                                        if merged != answer_body:
                                            raw_final = (
                                                f"{merged}\nShort answer: {answer_span}"
                                                if answer_span is not None
                                                else merged
                                            )
                                            checklist_fired = True
                                            latency_ms += cres.latency_ms
                                            attempts += cres.attempts
                            except Exception as e:
                                meta["checklist_error"] = f"{type(e).__name__}: {e}"[:300]
                    meta["checklist_fired"] = checklist_fired
                if args.fact_quotes:
                    # Mirrors STRATA_ASK_FACT_QUOTES (src/ask.rs refine_fact_quotes_answer):
                    # runs after verify and checklist; fail-soft keeps the draft unchanged.
                    fq_body, fq_span = split_short_answer(raw_final)
                    fq_subparts = question_subparts(q.question)
                    if fq_body.strip() and cl_sources and fq_subparts:
                        fq_messages = [
                            {"role": "system", "content": FACT_QUOTES_PROMPT},
                            {
                                "role": "user",
                                "content": fact_quotes_user_message(
                                    q.question, fq_subparts, fq_body, cl_sources
                                ),
                            },
                        ]
                        try:
                            fq_start = time.perf_counter()
                            fq_res: ChatResult | None
                            try:
                                fq_res = await asyncio.wait_for(
                                    chat_complete(
                                        http,
                                        url,
                                        headers,
                                        model=args.model,
                                        messages=fq_messages,
                                        max_tokens=verify_budget,
                                        temperature=args.temperature,
                                        enable_reasoning=args.enable_reasoning,
                                        retries=args.retries,
                                        backoff=backoff,
                                    ),
                                    timeout=FACT_QUOTES_TIMEOUT_S,
                                )
                            except TimeoutError:
                                fq_res = None
                                meta["fact_quotes_timeout"] = True
                                meta["fact_quotes_error"] = "timeout"
                                meta["fact_quotes_latency_ms"] = round(
                                    (time.perf_counter() - fq_start) * 1000.0, 1
                                )
                            if fq_res is not None:
                                meta["fact_quotes_latency_ms"] = round(fq_res.latency_ms, 1)
                                meta["fact_quotes_chars"] = len(fq_res.text)
                                meta["fact_quotes_finish_reason"] = fq_res.finish_reason
                                if fq_res.finish_reason == "length":
                                    meta["fact_quotes_truncated"] = True
                                else:
                                    merged_fq = merge_fact_quotes(
                                        fq_body, fq_res.text, cl_sources, len(fq_subparts)
                                    )
                                    if merged_fq is not None:
                                        raw_final = (
                                            f"{merged_fq}\nShort answer: {fq_span}"
                                            if fq_span is not None
                                            else merged_fq
                                        )
                                        fact_quotes_fired = True
                                        latency_ms += fq_res.latency_ms
                                        attempts += fq_res.attempts
                        except Exception as e:
                            meta["fact_quotes_error"] = f"{type(e).__name__}: {e}"[:300]
                    meta["fact_quotes_fired"] = fact_quotes_fired
                body, span, doc_ids = postprocess_answer(raw_final, documents)
                answer_row["answer"] = body
                answer_row["document_ids"] = doc_ids
                meta.update(
                    {
                        "answer_chars": len(body),
                        "short_answer": span,
                        "n_citations": len(extract_citations(raw_final, len(documents))),
                        "document_ids": doc_ids,
                        "raw_chars": len(raw_final),
                        "finish_reason": finish,
                        "latency_ms": round(latency_ms, 1),
                        "attempts": attempts,
                        "verify": verify_prompt is not None,
                        "verify_mode": verify_mode,
                        "checklist": checklist_mode is not None,
                        "checklist_fired": checklist_fired,
                        "fact_quotes": bool(getattr(args, "fact_quotes", False)),
                        "fact_quotes_fired": fact_quotes_fired,
                    }
                )
                return {"answer": answer_row, "replay": meta}

        tasks = [asyncio.create_task(one(q)) for q in remaining]
        n_done = len(done)
        # Rows are appended as they complete: an interrupted run keeps every finished question
        # and --resume picks up from there. The final pass rewrites both files in question order.
        with (
            answers_path.open("a", encoding="utf-8") as af,
            replay_path.open("a", encoding="utf-8") as rf,
        ):
            for fut in asyncio.as_completed(tasks):
                out = await fut
                qid = out["answer"]["question_id"]
                results[qid] = out
                af.write(json.dumps(out["answer"], ensure_ascii=False) + "\n")
                rf.write(json.dumps(out["replay"], ensure_ascii=False) + "\n")
                af.flush()
                rf.flush()
                n_done += 1
                log(
                    f"{n_done}/{len(questions)} {qid} "
                    f"chars={out['replay'].get('answer_chars')} err={'error' in out['replay']}"
                )

    ordered = [results[q.question_id] for q in questions if q.question_id in results]
    with (
        answers_path.open("w", encoding="utf-8") as af,
        replay_path.open("w", encoding="utf-8") as rf,
    ):
        for out in ordered:
            af.write(json.dumps(out["answer"], ensure_ascii=False) + "\n")
            rf.write(json.dumps(out["replay"], ensure_ascii=False) + "\n")

    replay_rows = [out["replay"] for out in ordered]
    source_chars_values = [
        r["source_chars"] for r in replay_rows if isinstance(r.get("source_chars"), int)
    ]
    prompt_chars_values = [
        r["prompt_chars"] for r in replay_rows if isinstance(r.get("prompt_chars"), int)
    ]
    meta = {
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "questions": str(args.questions),
        "n_questions": len(questions),
        "n_errors": errors,
        "prompt": args.prompt,
        "prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
        "prompt_chars": len(system_prompt),
        "snapshot": snap_info,
        "chat_url": args.chat_url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "enable_reasoning": args.enable_reasoning,
        "verify": verify_prompt is not None,
        "verify_mode": verify_mode,
        "checklist": checklist_mode is not None,
        "fact_quotes": bool(getattr(args, "fact_quotes", False)),
        "continue_truncated": bool(getattr(args, "continue_truncated", False)),
        "draft_source": draft_source,
        "context_max_chars": args.context_max_chars,
        "expansion_fair": getattr(args, "expansion_fair", DEFAULT_EXPANSION_FAIR),
        "top_docs": getattr(args, "top_docs", 0),
        "max_docs": args.max_docs,
        "source_match_mode": args.source_match,
        "source_match_docs": args.source_match_docs,
        "n_prompt_truncated": sum(1 for r in replay_rows if r.get("prompt_truncated") is True),
        "n_prompt_over_budget": sum(1 for r in replay_rows if r.get("prompt_over_budget") is True),
        "max_source_chars": max(source_chars_values, default=0),
        "max_replayed_prompt_chars": max(prompt_chars_values, default=0),
        "concurrency": args.concurrency,
        "retries": args.retries,
        "tenant": args.tenant,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        meta = asyncio.run(run_async(args))
    except (ReplayError, PgCorpusError) as e:
        print(f"replay_answer: {e}", file=sys.stderr)
        return 1
    log(f"done: {meta['n_questions']} questions, {meta['n_errors']} errors -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
