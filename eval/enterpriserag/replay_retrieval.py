"""Retrieval-only replay: ``POST /api/query`` per question + the selector funnel from the log.

Retrieval experiments need to know *where* a gold document is lost: the returned top-k (from the
response itself), and — when the server runs with ``RUST_LOG=strata::selector=debug`` — the
documents handed to the LLM selector (``shortlist``) and the documents it chose (``chosen``),
plus the full per-part cross-encoder screen ranking (``cross-encoder screen ranked``) and final
cross-encoder ranking (``cross-encoder final ranked``) with scores. ``--server-log`` parses
those debug lines (ANSI stripped) and maps the logged document uuids to ERB dsids through the
bench corpus Postgres, giving each question's gold position (and cross-encoder score) at every
stage the server logs.

Capture the pod log by streaming (``kubectl logs -f <pod> > podlog.txt``): the 50-row debug log
is ~10.5 MB for a full run and exceeds kubelet's 10 MiB log rotation, so a post-hoc
``kubectl logs`` can be truncated or rotated away (the ``parts``/``parts_seen`` funnel fields
show whether every ranked part line of a question was captured).

    uv run python replay_retrieval.py --ids zero50.json --out runs/retrieval \\
        --server-log podlog.txt --snapshot-out runs/retrieval/snapshot.jsonl

``--snapshot-out`` writes the answer-prompt snapshot for ``replay_answer.py``: the documents the
retrieval returned, in result order, with every chunk of each document (from the bench corpus
Postgres) — what the server's answer prompt would carry for this retrieval.

The response's ``results[]`` map to ERB dsids through the collision-aware
``document_id -> dsids`` index + ``results[].source_id`` (the ``dsid`` set at ingest); text-dedup
collisions (0.06 % of the corpus) resolve through that mapping, and the snapshot attributes each
result's chunks by the same chosen dsid.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from constants import QUESTIONS_FILE
from questions import Question, load_questions
from snapshot import (
    Doc,
    PgCorpus,
    PgCorpusError,
    SnapshotRow,
    write_snapshot,
)
from strata_client import (
    ROUTE_MODES,
    DocIndex,
    StrataApiError,
    StrataClient,
    map_results_to_dsids,
)

DEFAULT_BASE_URL = "http://127.0.0.1:8092"
DEFAULT_STORE_NAME = "enterpriserag-questions"
DEFAULT_RETRY_BACKOFF = (5.0, 20.0, 60.0)
TRANSIENT_STATUSES = frozenset({502, 503, 504})

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SHORTLIST_RE = re.compile(
    r"strata::selector: llm selector shortlist question=(?P<q>.*?) "
    r"shortlist=\[(?P<sl>[^\]]*)\] chosen=\[(?P<ch>[^\]]*)\]"
)
_SCREEN_RE = re.compile(
    r"strata::selector: cross-encoder screen question=(?P<q>.*?) "
    r"screened=(?P<n>\d+) top=\[(?P<top>[^\]]*)\]"
)
# The full per-part rankings emitted by src/search.rs (parts of up to 100 documents each):
#   strata::selector: cross-encoder screen ranked question=... part=i parts=N ranked=uuid:score,...
#   strata::selector: cross-encoder final ranked question=... part=i parts=N ranked=uuid:score,...
_SCREEN_RANKED_RE = re.compile(
    r"strata::selector: cross-encoder screen ranked "
    r"question=(?P<q>.*?) part=(?P<part>\d+) parts=(?P<parts>\d+) ranked=(?P<ranked>\S+)\s*$"
)
_FINAL_RANKED_RE = re.compile(
    r"strata::selector: cross-encoder final ranked "
    r"question=(?P<q>.*?) part=(?P<part>\d+) parts=(?P<parts>\d+) ranked=(?P<ranked>\S+)\s*$"
)
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def log(msg: str) -> None:
    print(f"[replay_retrieval {datetime.now(UTC):%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


class ReplayError(RuntimeError):
    """The replay cannot run (missing store, bad ids, unusable log)."""


@dataclass
class SelectorTrace:
    """The selector debug records seen for one question text.

    ``shortlist`` / ``chosen`` come from the ``llm selector shortlist`` line; ``screened`` /
    ``screen_top`` from the legacy single-line ``cross-encoder screen`` summary. ``screen_ranked``
    / ``screen_scores`` concatenate the per-part ``cross-encoder screen ranked`` lines in part
    order, and ``final_ce_ranked`` / ``final_ce_scores`` the ``cross-encoder final ranked`` lines;
    ``*_parts`` is the declared part count and ``*_parts_seen`` the distinct part lines observed
    (a mismatch means the captured log was truncated/rotated).
    """

    shortlist: list[str] = field(default_factory=list)
    chosen: list[str] = field(default_factory=list)
    screened: int | None = None
    screen_top: list[str] | None = None
    screen_ranked: list[str] = field(default_factory=list)
    screen_scores: dict[str, float] = field(default_factory=dict)
    screen_parts: int | None = None
    screen_parts_seen: int = 0
    final_ce_ranked: list[str] = field(default_factory=list)
    final_ce_scores: dict[str, float] = field(default_factory=dict)
    final_ce_parts: int | None = None
    final_ce_parts_seen: int = 0


def _parse_ranked(raw: str) -> list[tuple[str, float]]:
    """Parse ``uuid:score,uuid:score,...`` (skipping malformed tokens)."""
    out: list[tuple[str, float]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        uid, sep, score = item.rpartition(":")
        if not sep or not _UUID_RE.fullmatch(uid):
            continue
        try:
            value = float(score)
        except ValueError:
            continue
        out.append((uid, value))
    return out


def _apply_ranked_parts(
    trace: SelectorTrace,
    parts: Mapping[int, list[tuple[str, float]]],
    total: int | None,
    *,
    final_ce: bool,
) -> None:
    ordered = [item for part in sorted(parts) for item in parts[part]]
    ranked = [u for u, _ in ordered]
    scores = {u: s for u, s in ordered}
    if final_ce:
        trace.final_ce_ranked = ranked
        trace.final_ce_scores = scores
        trace.final_ce_parts = total
        trace.final_ce_parts_seen = len(parts)
    else:
        trace.screen_ranked = ranked
        trace.screen_scores = scores
        trace.screen_parts = total
        trace.screen_parts_seen = len(parts)


def parse_selector_log(path: Path) -> dict[str, SelectorTrace]:
    """Question text -> last ``strata::selector`` debug records in a server log."""
    text = _ANSI.sub("", path.read_text(encoding="utf-8", errors="replace"))
    traces: dict[str, SelectorTrace] = {}
    screen_parts: dict[str, dict[int, list[tuple[str, float]]]] = {}
    screen_totals: dict[str, int] = {}
    final_parts: dict[str, dict[int, list[tuple[str, float]]]] = {}
    final_totals: dict[str, int] = {}
    for line in text.splitlines():
        if "strata::selector" not in line:
            continue
        m = _SHORTLIST_RE.search(line)
        if m:
            q = m.group("q").strip()
            trace = traces.setdefault(q, SelectorTrace())
            trace.shortlist = _UUID_RE.findall(m.group("sl"))
            trace.chosen = _UUID_RE.findall(m.group("ch"))
            continue
        m = _SCREEN_RANKED_RE.search(line)
        if m:
            q = m.group("q").strip()
            traces.setdefault(q, SelectorTrace())
            part = int(m.group("part"))
            screen_totals[q] = int(m.group("parts"))
            screen_parts.setdefault(q, {})[part] = _parse_ranked(m.group("ranked"))
            continue
        m = _FINAL_RANKED_RE.search(line)
        if m:
            q = m.group("q").strip()
            traces.setdefault(q, SelectorTrace())
            part = int(m.group("part"))
            final_totals[q] = int(m.group("parts"))
            final_parts.setdefault(q, {})[part] = _parse_ranked(m.group("ranked"))
            continue
        m = _SCREEN_RE.search(line)
        if m:
            q = m.group("q").strip()
            trace = traces.setdefault(q, SelectorTrace())
            trace.screened = int(m.group("n"))
            trace.screen_top = _UUID_RE.findall(m.group("top"))
    for q, parts in screen_parts.items():
        _apply_ranked_parts(traces[q], parts, screen_totals.get(q), final_ce=False)
    for q, parts in final_parts.items():
        _apply_ranked_parts(traces[q], parts, final_totals.get(q), final_ce=True)
    return traces


def _first_pos(ids: Sequence[str | None], wanted: set[str]) -> int | None:
    for i, x in enumerate(ids):
        if x is not None and x in wanted:
            return i
    return None


def _first_gold_ranked(
    ranked: Sequence[str],
    scores: Mapping[str, float],
    uuid_to_dsid: Mapping[str, str],
    gold: set[str],
) -> tuple[int | None, float | None]:
    """(position, score) of the first gold document in a uuid ranking (unmapped ids keep slots)."""
    for i, uid in enumerate(ranked):
        if uuid_to_dsid.get(uid) in gold:
            return i, scores.get(uid)
    return None, None


def _gold_positions(doc_ids: Sequence[str], gold: Sequence[str]) -> dict[str, int | None]:
    return {g: (doc_ids.index(g) if g in doc_ids else None) for g in gold}


def _error_kind(e: BaseException) -> str:
    if isinstance(e, StrataApiError):
        return f"http_{e.status}" + (f"_{e.code}" if e.code else "")
    if isinstance(e, httpx.TimeoutException):
        return "timeout"
    return type(e).__name__


def _is_transient(e: BaseException) -> bool:
    if isinstance(e, StrataApiError):
        return e.status in TRANSIENT_STATUSES
    return isinstance(e, httpx.TransportError)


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


def snapshot_from_results(
    question: Question,
    results: Sequence[Mapping[str, Any]],
    doc_ids: Sequence[str],
    corpus: PgCorpus | None,
    doc_dsids: Mapping[str, str] | None = None,
) -> SnapshotRow | None:
    """The answer-prompt snapshot for one question's retrieval results.

    Documents in result order; each document's chunks are all its chunks from the corpus, with
    ``ranked_ords`` set to the ords the retrieval returned for it. ``doc_dsids`` is the
    collision-aware ``document_id -> dsid`` chosen by ``map_results_to_dsids``; when given, a
    result's chunks are attributed to the chosen dsid rather than its raw ``source_id`` (a
    collided alias otherwise loses its order and ranked ords).
    """
    if corpus is None:
        return None
    by_dsid: dict[str, list[int]] = {}
    for r in results:
        src = r.get("source_id")
        doc = r.get("document_id")
        chosen = doc_dsids.get(doc) if doc_dsids is not None and isinstance(doc, str) else None
        dsid = chosen or (src if isinstance(src, str) and src else None)
        if dsid:
            ord_ = r.get("ord")
            if isinstance(ord_, int):
                by_dsid.setdefault(dsid, []).append(ord_)
    ordered = [d for d in doc_ids if d in by_dsid] or list(doc_ids)
    fetched = corpus.documents_by_source_id(ordered)
    docs: list[Doc] = []
    for dsid in ordered:
        base = fetched.get(dsid)
        if base is None:
            continue
        ranked = tuple(sorted(set(by_dsid.get(dsid, []))))
        docs.append(
            Doc(
                dsid=base.dsid,
                source=base.source,
                title=base.title,
                store_path=base.store_path,
                chunks=base.chunks,
                ranked_ords=ranked or base.ranked_ords,
            )
        )
    return SnapshotRow(question_id=question.question_id, documents=tuple(docs))


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Retrieval-only replay + selector funnel")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--tenant", default=os.environ.get("STRATA_TENANT_ID") or None)
    ap.add_argument("--token", default=os.environ.get("STRATA_API_TOKEN") or None)
    ap.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    ap.add_argument("--ids", type=Path, default=None)
    ap.add_argument("--store-name", default=DEFAULT_STORE_NAME)
    ap.add_argument("--store-id", default=None, help="query this store directly (skips lookup)")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--route-mode", choices=ROUTE_MODES, default="flat")
    ap.add_argument("--max-chunks-per-document", type=int, default=1)
    ap.add_argument("--rerank-candidates", type=int, default=None)
    ap.add_argument("--candidate-pool", type=int, default=None)
    ap.add_argument("--expand", action="store_true")
    ap.add_argument("--llm-rerank", action="store_true")
    ap.add_argument("--research", action="store_true")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument(
        "--oracle-sources",
        action="store_true",
        help=(
            "DIAGNOSTIC UPPER BOUND ONLY: filter by the question's source_types, a gold label "
            "describing the expected documents. Results are not a retrieval score."
        ),
    )
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry-backoff", default=",".join(str(int(s)) for s in DEFAULT_RETRY_BACKOFF))
    ap.add_argument("--timeout-s", type=float, default=1800.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--server-log", type=Path, default=None, help="server stdout log (selector debug)"
    )
    ap.add_argument(
        "--snapshot-out", type=Path, default=None, help="write the answer snapshot here"
    )
    ap.add_argument("--pg-host", default=os.environ.get("PGHOST", "127.0.0.1"))
    ap.add_argument("--pg-port", type=int, default=int(os.environ.get("PGPORT", "15432")))
    ap.add_argument("--pg-user", default=os.environ.get("PGUSER", "postgres"))
    ap.add_argument("--pg-db", default=os.environ.get("PGDATABASE", "postgres"))
    ap.add_argument("--psql", default="psql")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if args.retries < 0:
        ap.error("--retries must be >= 0")
    return args


async def run_async(args: argparse.Namespace) -> dict[str, Any]:
    started_at = datetime.now(UTC).isoformat()
    questions = select_questions(load_questions(args.questions), args.ids, args.limit)
    if not questions:
        raise ReplayError("no questions selected")
    backoff = parse_backoff(args.retry_backoff)
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "results.jsonl"
    funnel_path = args.out / "funnel.jsonl"

    traces: dict[str, SelectorTrace] = {}
    if args.server_log is not None:
        traces = parse_selector_log(args.server_log)
        log(f"selector log: {len(traces)} question(s) traced")

    # Previous rows for --resume: the last row per question (a retried error row wins over the
    # error). Rows are appended as they complete, so an interrupted run loses nothing.
    done: dict[str, dict[str, Any]] = {}
    extra_rows: list[dict[str, Any]] = []
    selected_ids = {q.question_id for q in questions}
    if args.resume and results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("question_id")
            if qid in selected_ids:
                if "error" not in row:
                    done[qid] = row
            else:
                extra_rows.append(row)
    remaining = [q for q in questions if q.question_id not in done]

    corpus: PgCorpus | None = None
    if args.snapshot_out is not None:
        corpus = PgCorpus(
            host=args.pg_host,
            port=args.pg_port,
            user=args.pg_user,
            database=args.pg_db,
            psql=args.psql,
        )

    sem = asyncio.Semaphore(args.concurrency)
    rows: dict[str, dict[str, Any]] = dict(done)
    snapshots: dict[str, SnapshotRow] = {}
    errors = 0

    async with StrataClient(
        args.base_url, timeout_s=args.timeout_s, token=args.token, tenant=args.tenant
    ) as client:
        health = await client.health()
        store_id = args.store_id
        if store_id is None:
            existing = await client.find_store(args.store_name)
            if existing is None:
                raise ReplayError(f"store {args.store_name!r} not found on {args.base_url}")
            store_id = str(existing["id"])
        index = DocIndex()
        knobs: dict[str, Any] = {
            "beam": None,
            "min_score": None,
            "min_rerank_score": None,
            "max_chunks_per_document": args.max_chunks_per_document,
            "rerank_candidates": args.rerank_candidates,
            "candidate_pool": args.candidate_pool,
            "expand": args.expand,
            "llm_rerank": args.llm_rerank,
            "research": args.research,
            "graph": args.graph,
            "max_leaves": None,
        }

        async def one(q: Question) -> dict[str, Any]:
            nonlocal errors
            async with sem:
                row: dict[str, Any] = {
                    "question_id": q.question_id,
                    "question_type": q.question_type,
                    "source_types": list(q.source_types),
                    "route_mode": args.route_mode,
                    "top_k": args.top_k,
                }
                attempts = 0
                stage_errors: list[str] = []
                t0 = time.perf_counter()
                resp: dict[str, Any] = {}
                while True:
                    attempts += 1
                    try:
                        resp = await client.query(
                            q.question,
                            top_k=args.top_k,
                            route_mode=args.route_mode,
                            root_id=store_id,
                            sources=(
                                list(q.source_types)
                                if args.oracle_sources and q.source_types
                                else None
                            ),
                            **knobs,
                        )
                        break
                    except Exception as e:
                        kind = _error_kind(e)
                        if attempts <= args.retries and _is_transient(e):
                            stage_errors.append(f"attempt {attempts}: {kind}")
                            delay = backoff[min(attempts - 1, len(backoff) - 1)]
                            log(f"{q.question_id}: transient {kind}; retrying in {delay:g}s")
                            await asyncio.sleep(delay)
                            continue
                        errors += 1
                        row["error"] = f"{type(e).__name__}: {e}"[:500]
                        row["error_kind"] = kind
                        row["attempts"] = attempts
                        row["stage_errors"] = stage_errors
                        row["latency_ms_e2e"] = (time.perf_counter() - t0) * 1000.0
                        return row
                row["latency_ms_e2e"] = (time.perf_counter() - t0) * 1000.0
                row["attempts"] = attempts
                results = list(resp.get("results") or [])
                gold = list(q.expected_doc_ids)
                doc_dsids: dict[str, str] = {}
                doc_ids = map_results_to_dsids(results, index, gold, doc_dsids=doc_dsids)
                gold_set = set(gold)
                matched = len(gold_set & set(doc_ids))
                timings = resp.get("timings_ms") or {}
                routing = resp.get("routing") if isinstance(resp.get("routing"), dict) else None
                expansion = resp.get("expansion")
                if isinstance(expansion, dict) and expansion.get("fallback"):
                    stage_errors.append(f"expansion_fallback: {str(expansion['fallback'])[:200]}")
                row.update(
                    {
                        "n_results": len(results),
                        "n_documents_retrieved": len(doc_ids),
                        "n_gold": len(gold),
                        "n_gold_retrieved": matched,
                        "doc_recall": matched / len(gold_set) if gold_set else None,
                        "gold_positions": _gold_positions(doc_ids, gold),
                        "invalid_extra_docs": len(set(doc_ids) - gold_set) if gold_set else None,
                        "stage_errors": stage_errors,
                        "leaves_used": len(routing.get("leaves") or []) if routing else None,
                        "latency_ms_query": timings.get("total"),
                        "timings_ms": {
                            k: timings.get(k)
                            for k in ("embed", "route", "search", "rerank", "total")
                        },
                    }
                )
                if corpus is not None:
                    snap = snapshot_from_results(q, results, doc_ids, corpus, doc_dsids)
                    if snap is not None:
                        snapshots[q.question_id] = snap
                return row

        tasks = [asyncio.create_task(one(q)) for q in remaining]
        n_done = len(done)
        # Rows are appended as they complete: an interrupted run keeps every finished question
        # and --resume picks up from there. The final pass rewrites the file in question order.
        with results_path.open("a", encoding="utf-8") as append_fh:
            for fut in asyncio.as_completed(tasks):
                row = await fut
                rows[row["question_id"]] = row
                append_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                append_fh.flush()
                n_done += 1
                log(
                    f"{n_done}/{len(questions)} {row['question_id']} "
                    f"recall={row.get('doc_recall')} err={'error' in row}"
                )

    ordered = [rows[q.question_id] for q in questions if q.question_id in rows]
    with results_path.open("w", encoding="utf-8") as fh:
        for row in ordered:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        for row in extra_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Funnel: gold position at each logged stage (shortlist / chosen / screen top) when the log
    # was given. Document uuids are mapped to dsids through the bench corpus Postgres.
    funnel_rows: list[dict[str, Any]] = []
    if traces:
        pg = corpus or PgCorpus(
            host=args.pg_host,
            port=args.pg_port,
            user=args.pg_user,
            database=args.pg_db,
            psql=args.psql,
        )
        try:
            uuid_to_dsid: dict[str, str] = {}
            all_uuids: list[str] = []
            for q in questions:
                t = traces.get(q.question.strip())
                if t is None:
                    continue
                all_uuids.extend(t.shortlist)
                all_uuids.extend(t.chosen)
                all_uuids.extend(t.screen_top or [])
                all_uuids.extend(t.screen_ranked)
                all_uuids.extend(t.final_ce_ranked)
            all_uuids = sorted(set(all_uuids))
            for start in range(0, len(all_uuids), 2000):
                chunk = all_uuids[start : start + 2000]
                uuid_to_dsid.update(pg.source_ids_by_document_id(chunk))
        except PgCorpusError as e:
            log(f"WARNING: cannot map selector log ids to dsids ({e}); funnel incomplete")
            uuid_to_dsid = {}
        for q in questions:
            t = traces.get(q.question.strip())
            gold = set(q.expected_doc_ids)
            if t is None:
                funnel_rows.append({"question_id": q.question_id, "traced": False})
                continue
            sl = [uuid_to_dsid.get(u) for u in t.shortlist]
            ch = [uuid_to_dsid.get(u) for u in t.chosen]
            top = [uuid_to_dsid.get(u) for u in (t.screen_top or [])]
            gold_screen_pos, gold_screen_score = _first_gold_ranked(
                t.screen_ranked, t.screen_scores, uuid_to_dsid, gold
            )
            gold_final_pos, gold_final_score = _first_gold_ranked(
                t.final_ce_ranked, t.final_ce_scores, uuid_to_dsid, gold
            )
            funnel_rows.append(
                {
                    "question_id": q.question_id,
                    "traced": True,
                    "shortlist_size": len(t.shortlist),
                    "gold_shortlist_pos": _first_pos(sl, gold),
                    "chosen_size": len(t.chosen),
                    "gold_chosen_pos": _first_pos(ch, gold),
                    "screened": t.screened,
                    "gold_screen_top10_pos": _first_pos(top, gold),
                    # Full per-part cross-encoder rankings (screen + final) with scores; the
                    # positions are indices into the full logged order (unmapped uuids keep their
                    # slot). parts/parts_seen is the screen ranking's declared part count vs the
                    # distinct part lines actually captured.
                    "gold_screen_pos": gold_screen_pos,
                    "gold_screen_score": gold_screen_score,
                    "gold_final_ce_pos": gold_final_pos,
                    "gold_final_ce_score": gold_final_score,
                    "parts": t.screen_parts,
                    "parts_seen": t.screen_parts_seen,
                    "screen_parts": t.screen_parts,
                    "screen_parts_seen": t.screen_parts_seen,
                    "final_ce_parts": t.final_ce_parts,
                    "final_ce_parts_seen": t.final_ce_parts_seen,
                }
            )
        with funnel_path.open("w", encoding="utf-8") as fh:
            for row in funnel_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.snapshot_out is not None and snapshots:
        n = write_snapshot(
            args.snapshot_out,
            [snapshots[q.question_id] for q in questions if q.question_id in snapshots],
        )
        log(f"wrote {n} snapshot rows -> {args.snapshot_out}")

    meta = {
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "store_id": store_id,
        "store_name": args.store_name,
        "questions": str(args.questions),
        "n_questions": len(questions),
        "n_errors": errors,
        "health": health,
        "config": {
            "top_k": args.top_k,
            "route_mode": args.route_mode,
            "max_chunks_per_document": args.max_chunks_per_document,
            "rerank_candidates": args.rerank_candidates,
            "candidate_pool": args.candidate_pool,
            "expand": args.expand,
            "llm_rerank": args.llm_rerank,
            "research": args.research,
            "graph": args.graph,
            "oracle_sources": args.oracle_sources,
            "concurrency": args.concurrency,
            "retries": args.retries,
        },
        "server_log": str(args.server_log) if args.server_log else None,
        "n_funnel_rows": len(funnel_rows),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        meta = asyncio.run(run_async(args))
    except (ReplayError, StrataApiError) as e:
        print(f"replay_retrieval: {e}", file=sys.stderr)
        return 1
    log(f"done: {meta['n_questions']} questions, {meta['n_errors']} errors -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
