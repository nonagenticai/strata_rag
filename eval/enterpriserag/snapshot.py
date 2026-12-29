"""Retrieval snapshots and answer-prompt rendering for the answer-only replay tools.

``replay_answer.py`` re-runs only the answer stage: a recorded set of prompt documents (a
*snapshot*) is rendered into the exact prompt the strata server builds (``src/ask.rs``:
``source_block`` + ``assemble_user`` + ``build_prompt_mode``) and sent to the chat model. That
makes prompt and source-selection experiments take minutes instead of a full retrieval run, and
lets a prompt variant be A/B'd on identical sources without rebuilding the server image.

Snapshot row (JSONL, one per question)::

    {"question_id": "qst_0178",
     "documents": [
       {"dsid": "dsid_…", "source": "github", "title": "…",
        "store_path": ["enterpriserag-questions", "group-g3", "leaf-g3-0093"],
        "page_start": null, "page_end": null,
        "ranked_ords": [3],
        "chunks": [{"ord": 0, "text": "…", "page_start": null, "page_end": null}, …]}]}

``chunks`` are all the document's chunks in ``ord`` order; ``ranked_ords`` are the chunks the
retrieval ranked for this document (they always fit the document-context budget, as in the
server's ``expand_document_evidence``). The gold-only snapshot builder (``--gold-only`` in
``replay_answer.py``) reads the bench corpus straight from its Postgres (``pg-bench``): a
``documents`` row per ``source_id`` (the ERB ``dsid``) with its ``chunks`` in order and the store
path from the ``stores`` parent chain.

The server's prompt post-processing is replicated too so the replay output matches an
``/api/ask`` answer: the trailing ``Short answer:`` line is split off (``split_short_answer``)
and citations are parsed from the ``[n]`` / ``[n, m]`` markers (``extract_citations``). The
sources in the ERB corpus are source types (slack, gmail, …), not http(s) URLs, so the server's
``with_source_urls`` rewrite is a no-op for them and is not replicated.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The bench server's STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS: the whole-document expansion budget.
DEFAULT_CONTEXT_MAX_CHARS = 160_000
SHORT_ANSWER_MAX_CHARS = 300


@dataclass(frozen=True)
class Chunk:
    ord: int
    text: str
    page_start: int | None = None
    page_end: int | None = None

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Chunk:
        return cls(
            ord=int(raw["ord"]),
            text=str(raw["text"]),
            page_start=raw.get("page_start"),
            page_end=raw.get("page_end"),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "ord": self.ord,
            "text": self.text,
            "page_start": self.page_start,
            "page_end": self.page_end,
        }


@dataclass(frozen=True)
class Doc:
    dsid: str
    source: str
    title: str | None
    store_path: tuple[str, ...]
    chunks: tuple[Chunk, ...]
    ranked_ords: tuple[int, ...] = ()
    page_start: int | None = None
    page_end: int | None = None

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Doc:
        return cls(
            dsid=str(raw["dsid"]),
            source=str(raw.get("source") or ""),
            title=raw.get("title"),
            store_path=tuple(str(p) for p in raw.get("store_path") or ()),
            chunks=tuple(Chunk.from_json(c) for c in raw.get("chunks") or ()),
            ranked_ords=tuple(int(o) for o in raw.get("ranked_ords") or ()),
            page_start=raw.get("page_start"),
            page_end=raw.get("page_end"),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "dsid": self.dsid,
            "source": self.source,
            "title": self.title,
            "store_path": list(self.store_path),
            "page_start": self.page_start,
            "page_end": self.page_end,
            "ranked_ords": list(self.ranked_ords),
            "chunks": [c.to_json() for c in self.chunks],
        }


@dataclass(frozen=True)
class SnapshotRow:
    question_id: str
    documents: tuple[Doc, ...]

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> SnapshotRow:
        return cls(
            question_id=str(raw["question_id"]),
            documents=tuple(Doc.from_json(d) for d in raw.get("documents") or ()),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "documents": [d.to_json() for d in self.documents],
        }


def load_snapshot(path: Path) -> dict[str, SnapshotRow]:
    out: dict[str, SnapshotRow] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = SnapshotRow.from_json(json.loads(line))
        out[row.question_id] = row
    return out


def write_snapshot(path: Path, rows: Iterable[SnapshotRow]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row.to_json(), ensure_ascii=False) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------------------------------------
# Prompt rendering (src/ask.rs: source_block / assemble_user / build_prompt_mode)
# ---------------------------------------------------------------------------------------------


def source_label(
    doc: Doc,
    page_start: int | None,
    page_end: int | None,
    match_line: str | None = None,
) -> str:
    """``source_label`` in src/ask.rs: store path, source type, title, merged page span, then the
    optional deterministic source-match line appended after the existing parts."""
    label = " / ".join(doc.store_path)
    source = doc.source.strip()
    if source:
        label = f"{label} · {source}" if label else source
    title = (doc.title or "").strip()
    if title:
        label = f"{label} · {title}" if label else title
    if page_start is not None and page_end is not None and page_end > page_start:
        label += f" · p. {page_start}–{page_end}"
    elif page_start is not None:
        label += f" · p. {page_start}"
    if match_line:
        label += f" · {match_line}"
    return label


def included_chunks(doc: Doc, budget: int) -> list[Chunk]:
    """The document's chunks that fit the context budget, in ``ord`` order.

    Mirrors ``Engine::expand_document_evidence``: the ranked chunks are always kept, then the
    remaining chunks in ``ord`` order while the running character count stays within ``budget``
    (a chunk that does not fit ends the document's expansion).
    """
    ranked = set(doc.ranked_ords)
    ordered = sorted(doc.chunks, key=lambda c: c.ord)
    kept: dict[int, Chunk] = {}
    used = 0
    for c in ordered:
        if c.ord in ranked:
            kept[c.ord] = c
            used += len(c.text)
    for c in ordered:
        if c.ord in kept:
            continue
        if used + len(c.text) > budget:
            break
        kept[c.ord] = c
        used += len(c.text)
    return [kept[o] for o in sorted(kept)]


def source_block(
    documents: Sequence[Doc],
    *,
    context_max_chars: int,
    match_lines: Mapping[str, str] | None = None,
) -> str:
    """``Sources:`` block: one ``[n] (label)`` per document, its chunks blank-line separated.

    ``match_lines`` maps a document's ``dsid`` to its deterministic source-match line; absent or
    empty keeps the historical byte-identical block.
    """
    lines = match_lines or {}
    user = "Sources:\n\n"
    if not documents:
        user += "(no sources found)\n\n"
    for n, doc in enumerate(documents, 1):
        chunks = included_chunks(doc, context_max_chars)
        starts = [c.page_start for c in chunks if c.page_start is not None]
        ends = [c.page_end for c in chunks if c.page_end is not None]
        page_start = (
            doc.page_start if doc.page_start is not None else (min(starts) if starts else None)
        )
        page_end = doc.page_end if doc.page_end is not None else (max(ends) if ends else None)
        match_line = lines.get(doc.dsid)
        user += f"[{n}] ({source_label(doc, page_start, page_end, match_line)})\n"
        user += "\n\n".join(c.text.rstrip() for c in chunks)
        user += "\n\n"
    return user


def render_messages(
    system_prompt: str,
    question: str,
    documents: Sequence[Doc],
    *,
    context_max_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    match_lines: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """The exact ``[system, user]`` messages the server's synthesis prompt builds."""
    user = source_block(
        documents, context_max_chars=context_max_chars, match_lines=match_lines
    )
    user += "Question: "
    user += question
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------------------------
# Answer post-processing (src/ask.rs: split_short_answer / extract_citations)
# ---------------------------------------------------------------------------------------------

_SHORT_ANSWER_LABEL = "short answer:"
_LINE_STRIP = " \t>*_#-"


def split_short_answer(text: str) -> tuple[str, str | None]:
    """Split the trailing ``Short answer:`` line off the answer body.

    Same rules as ``split_short_answer`` in src/ask.rs: the last matching line wins, it is
    removed from the body, and an over-long span leaves the text untouched. The span cleanup
    only strips citation markers and surrounding quotes (the span is informational here; the
    scored answer is the body).
    """
    found: tuple[int, str] | None = None
    for i, line in enumerate(text.splitlines()):
        trimmed = line.lstrip(_LINE_STRIP)
        if trimmed[: len(_SHORT_ANSWER_LABEL)].lower() == _SHORT_ANSWER_LABEL:
            found = (i, trimmed[len(_SHORT_ANSWER_LABEL) :])
    if found is None:
        return text, None
    line_idx, raw_span = found
    span = "".join(_strip_markers(raw_span)).strip().strip("*_`\"'").strip()
    if len(span) > SHORT_ANSWER_MAX_CHARS:
        return text, None
    lines = text.splitlines()
    body = "\n".join(line for i, line in enumerate(lines) if i != line_idx).strip()
    if not body:
        body = text
    return body, (span or None)


def _is_ascii_uint(text: str) -> bool:
    return bool(text) and text.isascii() and text.isdigit()


def _strip_markers(text: str) -> list[str]:
    """Drop ``[n]`` / ``[n, m]`` citation markers (keeping every other character)."""
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "[":
            close = text.find("]", i + 1)
            if close != -1:
                inner = text[i + 1 : close]
                if all(_is_ascii_uint(p.strip()) for p in inner.split(",") if p.strip()):
                    i = close + 1
                    continue
        out.append(ch)
        i += 1
    return out


def extract_citations(answer: str, n_documents: int) -> list[int]:
    """1-based prompt source numbers cited by ``[n]`` / ``[n, m]`` markers, first-mention order.

    Mirrors ``extract_citations`` in src/ask.rs: a bracket whose comma-parts are not all positive
    integers is not a citation and scanning resumes just past its ``[`` (so ``[[2]]`` cites 2);
    numbers outside ``1..=n_documents`` are ignored.
    """
    out: list[int] = []
    rest = answer
    while True:
        open_idx = rest.find("[")
        if open_idx == -1:
            break
        after = rest[open_idx + 1 :]
        close = after.find("]")
        if close == -1:
            break
        inner = after[:close]
        parts = [p.strip() for p in inner.split(",")]
        if not all(_is_ascii_uint(p) for p in parts):
            rest = after  # not a citation: resume just past this '['
            continue
        for p in parts:
            n = int(p)
            if 1 <= n <= n_documents and n not in out:
                out.append(n)
        rest = after[close + 1 :]
    return out


# ---------------------------------------------------------------------------------------------
# Bench corpus access (pg-bench) for gold-only snapshots
# ---------------------------------------------------------------------------------------------


class PgCorpusError(RuntimeError):
    """The bench Postgres could not be queried (psql missing, unreachable, bad SQL)."""


@dataclass
class PgCorpus:
    """Read-only access to the bench store's Postgres through ``psql`` (no extra Python deps)."""

    host: str = "127.0.0.1"
    port: int = 15432
    user: str = "postgres"
    database: str = "postgres"
    psql: str = "psql"
    _store_names: dict[str, tuple[str | None, str]] = field(default_factory=dict)

    def _query(self, sql: str) -> str:
        env = dict(os.environ)
        cmd = [
            self.psql,
            "-X",
            "-q",
            "-A",
            "-t",
            "-v",
            "ON_ERROR_STOP=1",
            "-h",
            self.host,
            "-p",
            str(self.port),
            "-U",
            self.user,
            "-d",
            self.database,
        ]
        try:
            proc = subprocess.run(
                cmd, input=sql, capture_output=True, text=True, env=env, timeout=300
            )
        except FileNotFoundError as e:
            raise PgCorpusError(f"psql not found: {self.psql}") from e
        if proc.returncode != 0:
            raise PgCorpusError(proc.stderr.strip()[:500] or f"psql exited {proc.returncode}")
        return proc.stdout.strip()

    def _load_stores(self) -> dict[str, tuple[str | None, str]]:
        if not self._store_names:
            raw = self._query(
                "select coalesce(json_agg(json_build_object('id', id, 'parent_id', parent_id,"
                " 'name', name)), '[]'::json) from stores;"
            )
            for row in json.loads(raw):
                self._store_names[str(row["id"])] = (row.get("parent_id"), str(row["name"]))
        return self._store_names

    def store_path(self, store_id: str) -> tuple[str, ...]:
        stores = self._load_stores()
        names: list[str] = []
        seen: set[str] = set()
        current: str | None = store_id
        while current is not None and current in stores and current not in seen:
            seen.add(current)
            parent, name = stores[current]
            names.append(name)
            current = parent
        names.reverse()
        return tuple(names)

    def documents_by_source_id(self, source_ids: Sequence[str]) -> dict[str, Doc]:
        """The corpus document for each ERB ``dsid`` (``documents.source_id``), with all chunks."""
        if not source_ids:
            return {}
        literals = ",".join("'" + s.replace("'", "''") + "'" for s in source_ids)
        sql = f"""
select coalesce(json_agg(json_build_object(
    'dsid', d.source_id,
    'store_id', d.store_id,
    'source', d.source,
    'title', d.title,
    'chunks', coalesce((
        select json_agg(json_build_object(
            'ord', c.ord, 'text', c.text,
            'page_start', c.page_start, 'page_end', c.page_end) order by c.ord)
        from chunks c where c.document_id = d.id), '[]'::json)
)), '[]'::json)
from documents d
where d.source_id in ({literals});
"""
        rows = json.loads(self._query(sql))
        out: dict[str, Doc] = {}
        for row in rows:
            chunks = tuple(Chunk.from_json(c) for c in row.get("chunks") or [])
            out[str(row["dsid"])] = Doc(
                dsid=str(row["dsid"]),
                source=str(row.get("source") or ""),
                title=row.get("title"),
                store_path=self.store_path(str(row["store_id"])),
                chunks=chunks,
                ranked_ords=(chunks[0].ord,) if chunks else (),
            )
        return out

    def source_ids_by_document_id(self, document_ids: Sequence[str]) -> dict[str, str]:
        """``documents.id`` (uuid) -> ``source_id`` (dsid), for mapping selector log ids."""
        if not document_ids:
            return {}
        literals = ",".join("'" + s.replace("'", "''") + "'" for s in document_ids)
        sql = "select coalesce(json_agg(json_build_object('id', id, 'source_id', source_id)),"
        sql += f" '[]'::json) from documents where id in ({literals});"
        rows = json.loads(self._query(sql))
        return {str(r["id"]): str(r["source_id"]) for r in rows if r.get("source_id") is not None}


def gold_snapshot_rows(
    questions: Sequence[Any], corpus: PgCorpus
) -> tuple[list[SnapshotRow], list[str]]:
    """One gold-only snapshot row per question (its ``expected_doc_ids`` as the prompt sources).

    Returns the rows (in question order) and the dsids the corpus did not contain.
    """
    wanted: list[str] = []
    for q in questions:
        for dsid in q.expected_doc_ids:
            if dsid not in wanted:
                wanted.append(dsid)
    docs = corpus.documents_by_source_id(wanted)
    missing = [d for d in wanted if d not in docs]
    rows: list[SnapshotRow] = []
    for q in questions:
        rows.append(
            SnapshotRow(
                question_id=q.question_id,
                documents=tuple(docs[d] for d in q.expected_doc_ids if d in docs),
            )
        )
    return rows, missing
