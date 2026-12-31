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
retrieval ranked for this document (as in the server's ``expand_document_evidence``: ranked
chunks are always kept and counted against the ``ask_document_context_max_chars`` budget). The
gold-only snapshot builder (``--gold-only`` in ``replay_answer.py``) reads the bench corpus
straight from its Postgres (``pg-bench``): a ``documents`` row per ``source_id`` (the ERB
``dsid``) with its ``chunks`` in order and the store path from the ``stores`` parent chain.

The source rendering mirrors the server's ``expand_document_evidence`` + ``source_block_full``
(``src/ask.rs``): one **global** ``context_max_chars`` budget across all documents (default
160,000, ``STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS``), ranked chunks pre-counted, then expansion
in document (rank) order; with ``fair`` (``STRATA_ASK_EXPANSION_FAIR``, default false) the
fair-share two-pass allocation, the ``partial (k of m passages; not the whole document)`` label
suffix and chunk-overlap stripping are replicated.

Snapshot caveat: the committed ``results/2026-12-28-dev120-answer`` snapshot was built from the
documents the v11 full run **cited** (``cited_docs_only``; median 4 docs, mean 6.9, max 50) —
not the real 50-document prompt the server sees (``top_k=50``, ``max_chunks_per_document=1``).
A faithful 50-doc snapshot comes from ``replay_retrieval.py --snapshot-out`` (it records the
pre-filter ``/api/query`` results) while the bench stack is up; ``replay_answer.py --top-docs N``
trims a larger snapshot to its first N ranked documents per question.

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

# The bench server's STRATA_ASK_DOCUMENT_CONTEXT_MAX_CHARS: the whole-document expansion budget
# (ranked chunks plus every expanded chunk added, counted globally across all documents).
DEFAULT_CONTEXT_MAX_CHARS = 160_000
# The bench server's STRATA_ASK_EXPANSION_FAIR default: false (off is byte-identical).
DEFAULT_EXPANSION_FAIR = False
# src/ask.rs EXPANSION_FAIR_MIN_CHARS: minimum per-document fair share of added characters.
EXPANSION_FAIR_MIN_CHARS = 1_000
# src/ask.rs overlap_suffix_prefix_len MIN_OVERLAP_CHARS.
OVERLAP_MIN_CHARS = 20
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


def append_snapshot(path: Path, row: SnapshotRow) -> None:
    """Add one row as soon as it exists, so an interrupted run keeps it."""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row.to_json(), ensure_ascii=False) + "\n")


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


def overlap_suffix_prefix_len(previous: str, next_text: str) -> int:
    """Longest suffix of ``previous`` that is an exact prefix of ``next_text`` (in characters).

    Mirrors ``overlap_suffix_prefix_len`` in src/ask.rs: an overlap shorter than 20 characters
    is ignored (returns 0); otherwise the longest exact shared boundary is returned.
    """
    max_overlap = min(len(previous), len(next_text))
    if max_overlap < OVERLAP_MIN_CHARS:
        return 0
    for chars in range(max_overlap, OVERLAP_MIN_CHARS - 1, -1):
        if previous.endswith(next_text[:chars]):
            return chars
    return 0


def included_chunks_for_documents(
    documents: Sequence[Doc],
    *,
    context_max_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    fair: bool = DEFAULT_EXPANSION_FAIR,
) -> list[list[Chunk]]:
    """Per-document chunks included in the prompt under the server's global context budget.

    Mirrors ``Engine::expand_document_evidence`` + ``allocate_extra_chunks`` in ``src/ask.rs``:

    * every ranked chunk is kept and counted against ``context_max_chars`` (even when the ranked
      chunks alone exceed the cap);
    * without ``fair``, unranked chunks are added in document (rank) order, each document's
      chunks in ``ord`` order, while the running total fits ``context_max_chars``; the first
      chunk that does not fit ends that document's expansion;
    * with ``fair`` (``STRATA_ASK_EXPANSION_FAIR``), pass 1 gives every document in rank order up
      to the equal share ``remaining / n_docs`` of added characters (``remaining`` is the budget
      left after the ranked chunks), floored at ``EXPANSION_FAIR_MIN_CHARS`` only when
      ``remaining >= n_docs * EXPANSION_FAIR_MIN_CHARS``: below that the floor would hand an
      early document more than the equal share and starve the later ones; pass 2 distributes the
      remaining global budget in rank order for the remaining chunks. The global cap is never
      exceeded.

    Returned chunks per document are in ``ord`` order (as ``group_documents`` renders them).
    """
    included_lists: list[list[Chunk]] = []
    candidate_lists: list[list[Chunk]] = []
    chars = 0
    for doc in documents:
        ranked = set(doc.ranked_ords)
        ordered = sorted(doc.chunks, key=lambda c: c.ord)
        seen_ords: set[int] = set()
        included: list[Chunk] = []
        for c in ordered:
            if c.ord in ranked and c.ord not in seen_ords:
                seen_ords.add(c.ord)
                included.append(c)
                chars += len(c.text)
        candidates: list[Chunk] = []
        for c in ordered:
            if c.ord in seen_ords:
                continue
            seen_ords.add(c.ord)
            candidates.append(c)
        included_lists.append(included)
        candidate_lists.append(candidates)
    if not fair:
        for included, candidates in zip(included_lists, candidate_lists, strict=True):
            idx = 0
            while idx < len(candidates):
                length = len(candidates[idx].text)
                if chars + length > context_max_chars:
                    break
                chars += length
                included.append(candidates[idx])
                idx += 1
    else:
        n_docs = max(len(documents), 1)
        remaining = max(context_max_chars - chars, 0)
        equal_share = remaining // n_docs
        # Mirrors allocate_extra_chunks in src/ask.rs: below n_docs * floor the floor would hand
        # an early document more than the equal share and starve the later ones.
        if remaining < n_docs * EXPANSION_FAIR_MIN_CHARS:
            share = equal_share
        else:
            share = max(equal_share, EXPANSION_FAIR_MIN_CHARS)
        cursors: list[int] = []
        for included, candidates in zip(included_lists, candidate_lists, strict=True):
            idx = 0
            spent = 0
            while idx < len(candidates):
                length = len(candidates[idx].text)
                if spent + length > share:
                    break
                if chars + length > context_max_chars:
                    break
                spent += length
                chars += length
                included.append(candidates[idx])
                idx += 1
            cursors.append(idx)
        for included, candidates, start in zip(
            included_lists, candidate_lists, cursors, strict=True
        ):
            idx = start
            while idx < len(candidates):
                length = len(candidates[idx].text)
                if chars + length > context_max_chars:
                    break
                chars += length
                included.append(candidates[idx])
                idx += 1
    return [sorted(chunks, key=lambda c: c.ord) for chunks in included_lists]


def included_chunks(
    doc: Doc,
    budget: int = DEFAULT_CONTEXT_MAX_CHARS,
    *,
    fair: bool = DEFAULT_EXPANSION_FAIR,
) -> list[Chunk]:
    """Single-document convenience wrapper around ``included_chunks_for_documents``.

    One document gets the whole global ``budget``; across several documents they share one.
    """
    return included_chunks_for_documents([doc], context_max_chars=budget, fair=fair)[0]


@dataclass(frozen=True)
class SourceBudgetStats:
    """Prompt-source budget usage: whether the global cap dropped chunks or was exceeded."""

    context_max_chars: int
    expansion_fair: bool
    source_chars: int
    source_chars_available: int
    prompt_truncated: bool
    prompt_over_budget: bool


def source_budget_stats(
    documents: Sequence[Doc],
    *,
    context_max_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    fair: bool = DEFAULT_EXPANSION_FAIR,
    included: Sequence[Sequence[Chunk]] | None = None,
) -> SourceBudgetStats:
    """Budget usage of the rendered documents (mirrors the server's global ``chars`` counter).

    ``source_chars`` is the raw chunk-text length the server counts against
    ``context_max_chars``; ``source_chars_available`` is every chunk of the rendered documents.
    ``prompt_truncated`` is true when the budget excluded at least one chunk (the server would
    truncate this snapshot); ``prompt_over_budget`` is true when the always-kept ranked chunks
    alone exceed the cap.
    """
    if included is None:
        included = included_chunks_for_documents(
            documents, context_max_chars=context_max_chars, fair=fair
        )
    elif len(included) != len(documents):
        raise ValueError("included chunks must align with documents")
    source_chars = sum(len(c.text) for chunks in included for c in chunks)
    available = sum(len(c.text) for doc in documents for c in doc.chunks)
    return SourceBudgetStats(
        context_max_chars=context_max_chars,
        expansion_fair=fair,
        source_chars=source_chars,
        source_chars_available=available,
        prompt_truncated=source_chars < available,
        prompt_over_budget=source_chars > context_max_chars,
    )


def source_block(
    documents: Sequence[Doc],
    *,
    context_max_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    fair: bool = DEFAULT_EXPANSION_FAIR,
    match_lines: Mapping[str, str] | None = None,
    included: Sequence[Sequence[Chunk]] | None = None,
) -> str:
    """``Sources:`` block: one ``[n] (label)`` per document, its chunks blank-line separated.

    Mirrors ``source_block_full`` in src/ask.rs. ``match_lines`` maps a document's ``dsid`` to
    its deterministic source-match line; with ``fair`` a document whose expansion was truncated
    gets the `` · partial (k of m passages; not the whole document)`` label suffix and
    consecutive chunks are stitched without repeating an exact suffix/prefix overlap of at least
    20 characters. ``included`` supplies precomputed ``included_chunks_for_documents`` output
    aligned with ``documents`` (used when the server expanded before reordering/limiting the
    documents). Absent or empty options keep the historical byte-identical block.
    """
    if included is None:
        included = included_chunks_for_documents(
            documents, context_max_chars=context_max_chars, fair=fair
        )
    elif len(included) != len(documents):
        raise ValueError("included chunks must align with documents")
    lines = match_lines or {}
    user = "Sources:\n\n"
    if not documents:
        user += "(no sources found)\n\n"
    for n, (doc, chunks) in enumerate(zip(documents, included, strict=True), 1):
        starts = [c.page_start for c in chunks if c.page_start is not None]
        ends = [c.page_end for c in chunks if c.page_end is not None]
        page_start = (
            doc.page_start if doc.page_start is not None else (min(starts) if starts else None)
        )
        page_end = doc.page_end if doc.page_end is not None else (max(ends) if ends else None)
        match_line = lines.get(doc.dsid)
        label = source_label(doc, page_start, page_end, match_line)
        total_chunks = len(doc.chunks)
        if fair and total_chunks > len(chunks):
            label += (
                f" · partial ({len(chunks)} of {total_chunks} passages; not the whole document)"
            )
        user += f"[{n}] ({label})\n"
        previous: str | None = None
        rendered: list[str] = []
        for c in chunks:
            text = c.text.rstrip()
            if fair and previous is not None:
                overlap = overlap_suffix_prefix_len(previous, text)
                rendered.append(text[overlap:])
            else:
                rendered.append(text)
            previous = text
        user += "\n\n".join(rendered)
        user += "\n\n"
    return user


def render_messages(
    system_prompt: str,
    question: str,
    documents: Sequence[Doc],
    *,
    context_max_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    fair: bool = DEFAULT_EXPANSION_FAIR,
    match_lines: Mapping[str, str] | None = None,
    included: Sequence[Sequence[Chunk]] | None = None,
) -> list[dict[str, str]]:
    """The exact ``[system, user]`` messages the server's synthesis prompt builds."""
    user = source_block(
        documents,
        context_max_chars=context_max_chars,
        fair=fair,
        match_lines=match_lines,
        included=included,
    )
    user += "Question: "
    user += question
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]


def limit_snapshot_rows(snap: Mapping[str, SnapshotRow], top_docs: int) -> dict[str, SnapshotRow]:
    """Keep the first ``top_docs`` documents of every snapshot row (``<= 0`` is off).

    Snapshots record documents in retrieval rank order. Trimming a larger snapshot to the
    server's real prompt size (``top_k = 50``) uses ``top_docs=50``; a snapshot that holds
    fewer documents (e.g. only the cited docs) cannot be padded by this helper.
    """
    if top_docs <= 0:
        return dict(snap)
    return {
        qid: SnapshotRow(row.question_id, row.documents[:top_docs]) for qid, row in snap.items()
    }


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
    """Drop ``[n]`` / ``[n, m]`` / ``[G1]`` citation markers (keeping every other character).

    Mirrors ``strip_citation_markers_for_span`` in src/ask.rs: the bracket's inner text must be
    non-empty and every comma-part (after trimming, with an optional G/g prefix) must be a
    non-empty ASCII unsigned integer; an empty ``[]`` or a blank part stays in the span.
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "[":
            close = text.find("]", i + 1)
            if close != -1:
                inner = text[i + 1 : close]
                if inner:
                    parts = [p.strip() for p in inner.split(",")]
                    numeric = True
                    for part in parts:
                        if part[:1] in ("G", "g"):
                            part = part[1:]
                        if not _is_ascii_uint(part):
                            numeric = False
                            break
                    if numeric:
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
