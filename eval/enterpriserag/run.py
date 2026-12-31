"""Run the EnterpriseRAG-Bench benchmark against a live strata server.

    uv run python run.py --corpus ~/data/erb/all_documents.zip --ingest corpus \\
        --erb-repo ~/src/EnterpriseRAG-Bench --out runs/full

Flow: create (or reuse) the deterministic leaf store ``enterpriserag-<data stem>``, stream-ingest
documents (``--ingest corpus`` = the real measurement; ``--ingest gold`` = only the selected
questions' ``expected_doc_ids``, a fast pipeline smoke that is NOT a quality measurement), ask
each question through ``POST /api/ask`` (or ``POST /api/query`` with ``--retrieval-only``), map
``results[].source_id`` back to ERB dsids, and write:

* ``answers.jsonl`` — ERB schema, one row per question: ``{question_id, answer, document_ids}``
* ``results.jsonl`` — text-free per-question metrics (timings, counts, doc recall, error rows)
* ``meta.json``     — configuration, ingest statistics, store id, counts, score summary
* ``ingest_checkpoint.jsonl`` — ``{dsid, document_id, status}`` for resumable ingest
* ``score.json``    — ERB scorer summary (unless ``--no-score``; requires ``--erb-repo``)
* ``--snapshot-out PATH`` — answer-prompt ``SnapshotRow`` JSONL (same shape as
  ``replay_retrieval.py --snapshot-out``) from each successful ask response's top-k results
* ``traces/<question_id>.json.gz`` — what every retrieval stage saw and kept (``trace_store.py``),
  for ``funnel_report.py``

``--ids FILE`` asks only the questions of a committed set (``data/sets/``); ``--dry-run`` rehearses
the same command against a small fake server first (``dry_run.py``).

The store is DELETED at the end — also on error and Ctrl-C — unless ``--keep-store``: a leftover
leaf under the root changes routing for every other strata query.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

import paired
import score
from constants import QUESTIONS_FILE
from corpus import (
    CorpusError,
    Document,
    iter_corpus_specs,
)
from questions import Question, load_questions
from replay_retrieval import snapshot_from_results
from snapshot import (
    PgCorpus,
    SnapshotRow,
    append_snapshot,
    load_snapshot,
    write_snapshot,
)
from strata_client import (
    ASK_STRATEGIES,
    ROUTE_MODES,
    DocIndex,
    StrataApiError,
    StrataClient,
    delete_store_sync,
    map_results_to_dsids,
)
from trace_store import build_row, documents_of, save_trace, trace_path

DEFAULT_BASE_URL = "http://127.0.0.1:8092"
STORE_DESCRIPTION = "EnterpriseRAG-Bench documents for benchmarking"
TREE_DESCRIPTION = "EnterpriseRAG-Bench corpus tree"
CHECKPOINT_FILE = "ingest_checkpoint.jsonl"
DEFAULT_LEAF_CHAR_BUDGET = 3_500_000


def store_name(data_file: Path) -> str:
    """Deterministic leaf name for a question file: ``enterpriserag-<stem>``."""
    return f"enterpriserag-{data_file.stem}"


def log(msg: str) -> None:
    print(f"[enterpriserag {datetime.now(UTC):%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="strata EnterpriseRAG-Bench benchmark")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument(
        "--tenant",
        default=os.environ.get("STRATA_TENANT_ID") or None,
        help="tenant uuid sent as X-Tenant-Id (default: $STRATA_TENANT_ID)",
    )
    ap.add_argument(
        "--token",
        default=os.environ.get("STRATA_API_TOKEN") or None,
        help="service bearer (default: $STRATA_API_TOKEN)",
    )
    ap.add_argument("--data", type=Path, default=QUESTIONS_FILE)
    ap.add_argument(
        "--corpus",
        action="append",
        default=None,
        metavar="PATH_OR_GLOB",
        help="corpus path or glob (repeatable): parquet file/dir, ERB all_documents.zip, or an "
        "ERB clone directory containing generated_data/",
    )
    ap.add_argument(
        "--erb-repo",
        type=Path,
        default=None,
        help="path to a pinned EnterpriseRAG-Bench checkout for official scoring",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--route-mode", choices=ROUTE_MODES, default="hybrid")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument(
        "--max-chunks-per-document",
        type=int,
        default=None,
        help="diversity cap override (0 = no cap); default: the server's",
    )
    ap.add_argument(
        "--rerank-candidates",
        type=int,
        default=None,
        help="rerank budget override; the server clamps it down to STRATA_RERANK_CANDIDATES "
        "(or STRATA_HIERARCHICAL_RERANK_CANDIDATES on a multi-leaf hierarchical route)",
    )
    ap.add_argument(
        "--candidate-pool",
        type=int,
        default=None,
        help="fused candidate-pool override (clamped down to the server's STRATA_CANDIDATE_POOL)",
    )
    ap.add_argument(
        "--min-rerank-score",
        type=float,
        default=None,
        help="drop results whose rerank score is below this value (0..1; server default 0)",
    )
    ap.add_argument(
        "--expand",
        action="store_true",
        help="query expansion (HyDE + rewrites) on /api/query and /api/ask",
    )
    ap.add_argument(
        "--llm-rerank",
        action="store_true",
        help="listwise LLM document selection on /api/query and /api/ask",
    )
    ap.add_argument(
        "--research",
        action="store_true",
        help="research queries (QueryRequest.research) on /api/query and /api/ask",
    )
    ap.add_argument(
        "--graph",
        action="store_true",
        help="query-time graph augmentation (QueryRequest.graph) on /api/query and /api/ask",
    )
    ap.add_argument(
        "--beam",
        type=int,
        default=None,
        help="router beam override (leaves selected per level); default: the server's 3",
    )
    ap.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="router minimum cosine for an admitted child; default: the server's 0.35",
    )
    ap.add_argument(
        "--max-leaves",
        type=int,
        default=None,
        help="leaf budget for --route-mode hierarchical (default: the server's 10)",
    )
    ap.add_argument(
        "--strategy",
        choices=ASK_STRATEGIES,
        default=None,
        help="ask-only: opt-in answer strategy (AskRequest.strategy)",
    )
    ap.add_argument(
        "--instructions",
        default=None,
        help="ask-only: instructions prepended to the server's system prompt",
    )
    ap.add_argument(
        "--answer-mode",
        choices=("synthesis", "span"),
        default=None,
        help="ask-only: answer contract (AskRequest.answer_mode)",
    )
    ap.add_argument(
        "--cited-docs-only",
        action="store_true",
        help=(
            "ask-only: submit only documents cited in the answer "
            "(falls back to all results when nothing is cited)"
        ),
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="documents per POST /documents/batch request (1 = the single-document endpoint)",
    )
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument(
        "--retries",
        type=int,
        default=3,
        help="retries of a transient ask/query failure (HTTP 502/503/504, timeout, transport "
        "error); default 3, so up to 4 attempts per question",
    )
    ap.add_argument(
        "--retry-backoff",
        default=",".join(str(int(s)) for s in DEFAULT_RETRY_BACKOFF),
        help="seconds to wait before each retry (comma-separated; default 5,20,60)",
    )
    ap.add_argument("--limit", type=int, default=0, help="ask only the first N questions")
    ap.add_argument(
        "--ids",
        type=Path,
        action="append",
        default=None,
        metavar="FILE",
        help="ask only the questions of this id list, e.g. data/sets/quick_development.json "
        "(repeatable); the store stays the one of --data",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="rehearse this command against a small fake server on this machine: a clean run, an "
        "interruption, a server restart and missing fields. Contacts nothing else",
    )
    ap.add_argument(
        "--ingest",
        choices=("corpus", "gold"),
        default="corpus",
        help="corpus: ingest every document (real measurement); gold: ingest only the selected "
        "questions' expected_doc_ids (fast pipeline smoke, NOT a quality measurement)",
    )
    ap.add_argument(
        "--tree",
        action="store_true",
        help="store the corpus as a multi-leaf tree: root router -> one router per source_type -> "
        "leaves of roughly --leaf-char-budget chars, with root-routed asks (routing exercised)",
    )
    ap.add_argument(
        "--leaf-char-budget",
        type=int,
        default=DEFAULT_LEAF_CHAR_BUDGET,
        help="approximate character budget per leaf in --tree mode (default 3.5M chars, about the "
        "default 1M-token leaf guard); only with --tree",
    )
    ap.add_argument(
        "--leaf-manifest",
        type=Path,
        default=None,
        help="JSONL {dsid, router, leaf} semantic assignment (from semantic_shards.py); with "
        "--tree, "
        "creates routers/leaves from the manifest instead of source_type char-budget sharding",
    )
    ap.add_argument(
        "--reuse-store",
        action="store_true",
        help="reuse an existing benchmark store (POSTs dedup; resume skips checkpointed dsids)",
    )
    ap.add_argument("--keep-store", action="store_true", help="do not delete the store at the end")
    ap.add_argument(
        "--ingest-only",
        action="store_true",
        help="ingest and exit without asking (keeps the store for a later --reuse-store run)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="resume ingest from ingest_checkpoint.jsonl and skip question_ids already answered",
    )
    ap.add_argument(
        "--retrieval-only",
        action="store_true",
        help="POST /api/query instead of /api/ask (no generated answer)",
    )
    ap.add_argument("--no-score", action="store_true", help="skip the ERB scorer subprocess")
    ap.add_argument(
        "--snapshot-out",
        type=Path,
        default=None,
        help="write the answer-prompt snapshot JSONL (SnapshotRow, from each successful ask "
        "response's top-k results) for replay_answer.py; chunks come from the bench corpus "
        "Postgres (--pg-*)",
    )
    ap.add_argument("--pg-host", default=os.environ.get("PGHOST", "127.0.0.1"))
    ap.add_argument("--pg-port", type=int, default=int(os.environ.get("PGPORT", "15432")))
    ap.add_argument("--pg-user", default=os.environ.get("PGUSER", "postgres"))
    ap.add_argument("--pg-db", default=os.environ.get("PGDATABASE", "postgres"))
    ap.add_argument("--psql", default="psql")
    ap.add_argument(
        "--erb-args",
        default="",
        help="extra arguments appended to ERB's metrics_based_eval command (shell-split)",
    )
    args = ap.parse_args(argv)
    if not args.corpus:
        ap.error("--corpus is required (parquet path/dir, ERB zip, or ERB clone directory)")
    if not 1 <= args.top_k <= 50:
        ap.error("--top-k must be 1..50 (strata's MAX_TOP_K)")
    if args.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    if args.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if args.retries < 0:
        ap.error("--retries must be >= 0")
    try:
        args.retry_backoff_s = _parse_backoff(args.retry_backoff)
    except ValueError as e:
        ap.error(str(e))
    if not 1 <= args.batch_size <= 128:
        ap.error("--batch-size must be 1..128")
    if args.limit < 0:
        ap.error("--limit must be >= 0")
    if args.max_chunks_per_document is not None and args.max_chunks_per_document < 0:
        ap.error("--max-chunks-per-document must be >= 0")
    if args.rerank_candidates is not None and args.rerank_candidates < 1:
        ap.error("--rerank-candidates must be >= 1")
    if args.candidate_pool is not None and args.candidate_pool < 1:
        ap.error("--candidate-pool must be >= 1")
    if args.beam is not None and not 1 <= args.beam <= 256:
        ap.error("--beam must be 1..256")
    if args.min_rerank_score is not None and not 0.0 <= args.min_rerank_score <= 1.0:
        ap.error("--min-rerank-score must be 0..1")
    if args.min_score is not None and not 0.0 <= args.min_score <= 1.0:
        ap.error("--min-score must be 0..1")
    if args.max_leaves is not None and not 1 <= args.max_leaves <= 256:
        ap.error("--max-leaves must be 1..256")
    if args.instructions is not None:
        if args.retrieval_only:
            ap.error("--instructions needs generation; /api/query has no instructions field")
        if not args.instructions.strip():
            ap.error("--instructions must not be blank")
    if args.strategy is not None and args.retrieval_only:
        ap.error("--strategy needs generation; /api/query has no strategy field")
    if not args.no_score and args.erb_repo is None:
        ap.error("--erb-repo is required unless --no-score (or pass --no-score for a no-score run)")
    if args.leaf_char_budget < 10:
        ap.error("--leaf-char-budget must be >= 10")
    if args.leaf_manifest is not None and not args.tree:
        ap.error("--leaf-manifest requires --tree")
    return args


@dataclass
class RunState:
    """Shared with the sync ``finally`` so cleanup survives a dead event loop."""

    store_id: str | None = None
    created_store: bool = False
    index: DocIndex = field(default_factory=DocIndex)


@dataclass
class IngestStats:
    n_documents_seen: int = 0
    n_unique_dsids: int = 0
    resumed: int = 0
    created: int = 0
    existing: int = 0


def _f(x: Any) -> float | None:
    return float(x) if isinstance(x, int | float) else None


# Transient failures the ask/query call retries (quality plan §3.3): upstream 5xx shed and
# transport timeouts. A retry turns a service hiccup into a slower row instead of a lost row;
# every retried attempt is recorded on the row so a degraded run stays visible.
TRANSIENT_STATUSES = frozenset({502, 503, 504})
DEFAULT_RETRY_BACKOFF = (5.0, 20.0, 60.0)


def _error_kind(e: BaseException) -> str:
    """A short, stable kind for an ask/query exception (recorded on the row)."""
    if isinstance(e, StrataApiError):
        return f"http_{e.status}" + (f"_{e.code}" if e.code else "")
    if isinstance(e, httpx.TimeoutException):
        return "timeout"
    if isinstance(e, httpx.RemoteProtocolError):
        return "remote_protocol"
    if isinstance(e, httpx.ConnectError):
        return "connect"
    return type(e).__name__


def _is_transient(e: BaseException) -> bool:
    """Whether a failed ask/query call is worth retrying (plan §3.3: 502/503/ReadTimeout)."""
    if isinstance(e, StrataApiError):
        return e.status in TRANSIENT_STATUSES
    return isinstance(e, httpx.TransportError)


def _parse_backoff(raw: str) -> tuple[float, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    try:
        values = tuple(float(p) for p in parts)
    except ValueError as e:
        raise ValueError(f"--retry-backoff must be comma-separated seconds, got {raw!r}") from e
    if any(v < 0 for v in values):
        raise ValueError("--retry-backoff values must be >= 0")
    return values


def _response_stage_errors(resp: dict[str, Any]) -> list[str]:
    """Server-reported degradations in an otherwise successful response.

    A failed expansion (`expansion.fallback`) or scaffold plan (`scaffold.fallback`) is returned
    inside a 200 response: the row is kept, but flagged here so a degraded row is never averaged
    in as a clean result (quality plan §2 principle 3).
    """
    out: list[str] = []
    expansion = resp.get("expansion")
    if isinstance(expansion, dict) and expansion.get("fallback"):
        out.append(f"expansion_fallback: {str(expansion['fallback'])[:200]}")
    scaffold = resp.get("scaffold")
    if isinstance(scaffold, dict) and scaffold.get("fallback"):
        out.append(f"scaffold_fallback: {str(scaffold['fallback'])[:200]}")
    return out


def _drop_torn_tail(path: Path) -> None:
    """Cut a last line that a killed run left half written.

    Reading it would fail the resume, and appending after it would spoil the next row too.
    """
    if not path.is_file():
        return
    with path.open("rb+") as fh:
        end = fh.seek(0, os.SEEK_END)
        tail = b""
        while end > 0 and b"\n" not in tail:
            step = min(end, 1 << 16)
            end = fh.seek(end - step)
            tail = fh.read(step) + tail
        fh.truncate(end + tail.rfind(b"\n") + 1)


def _load_checkpoint(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(f"{path}:{lineno}: invalid checkpoint JSON: {e}") from e
            if not isinstance(raw, dict):
                raise RuntimeError(f"{path}:{lineno}: checkpoint row must be an object")
            dsid = raw.get("dsid")
            document_id = raw.get("document_id")
            status = raw.get("status") or "existing"
            if not isinstance(dsid, str) or not dsid or not isinstance(document_id, str):
                raise RuntimeError(f"{path}:{lineno}: checkpoint row needs dsid and document_id")
            rows.append({"dsid": dsid, "document_id": document_id, "status": str(status)})
    return rows


@dataclass
class LeafStats:
    name: str
    group: str
    leaf_id: str
    titles: list[str] = field(default_factory=list)


class TreeSharder:
    """Deterministic streaming shard assignment for ``--tree``.

    Documents are grouped by ERB source_type (one router per group) and packed sequentially into
    leaves of roughly ``char_budget`` characters. Leaf names depend only on the corpus order, so a
    resumed run re-derives the same leaf for every document without a separate shard manifest.
    """

    def __init__(
        self,
        client: StrataClient,
        root_id: str,
        char_budget: int,
        manifest: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self.client = client
        self.root_id = root_id
        self.char_budget = char_budget
        self.manifest = manifest
        self._groups: dict[str, str] = {}
        self._leaves: dict[str, LeafStats] = {}
        self._cursor: dict[str, list[int]] = {}
        self._touched: dict[str, LeafStats] = {}
        self._touched_groups: dict[str, list[str]] = {}
        self.created_leaves = 0

    @classmethod
    async def build(
        cls,
        client: StrataClient,
        root_id: str,
        char_budget: int,
        manifest_path: Path | None = None,
    ) -> TreeSharder:
        manifest: dict[str, tuple[str, str]] | None = None
        if manifest_path is not None:
            manifest = {}
            with manifest_path.open(encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as e:
                        raise RuntimeError(f"{manifest_path}:{lineno}: invalid JSON: {e}") from e
                    dsid, router, leaf = rec.get("dsid"), rec.get("router"), rec.get("leaf")
                    if not (
                        isinstance(dsid, str)
                        and dsid
                        and isinstance(router, str)
                        and router
                        and isinstance(leaf, str)
                        and leaf
                    ):
                        raise RuntimeError(
                            f"{manifest_path}:{lineno}: manifest row needs dsid, router, leaf"
                        )
                    manifest[dsid] = (router, leaf)
            if not manifest:
                raise RuntimeError(f"{manifest_path}: empty leaf manifest")
        sh = cls(client, root_id, char_budget, manifest)
        stores = await client.list_stores()
        group_by_id: dict[str, str] = {}
        for store in stores:
            if store.get("parent_id") == root_id and store.get("kind") == "router":
                name = str(store.get("name") or "")
                group = name.removeprefix("group-")
                sh._groups[group] = str(store["id"])
                group_by_id[str(store["id"])] = group
        for store in stores:
            if store.get("kind") != "leaf":
                continue
            group = group_by_id.get(str(store.get("parent_id")))
            if group is not None:
                name = str(store.get("name") or "")
                sh._leaves[name] = LeafStats(name=name, group=group, leaf_id=str(store["id"]))
        return sh

    async def _group_id(self, group: str) -> str:
        gid = self._groups.get(group)
        if gid is None:
            created = await self.client.create_store(
                f"group-{group}",
                kind="router",
                parent_id=self.root_id,
                description=f"{group} source documents",
            )
            gid = str(created["id"])
            self._groups[group] = gid
        return gid

    async def leaf_for(self, doc: Document) -> str:
        if self.manifest is not None:
            assigned = self.manifest.get(doc.dsid)
            if assigned is None:
                raise RuntimeError(f"document {doc.dsid} is not in the leaf manifest")
            group, name = assigned
            leaf = self._leaves.get(name)
            if leaf is None:
                gid = await self._group_id(group)
                created = await self.client.create_store(
                    name,
                    kind="leaf",
                    parent_id=gid,
                    description=f"semantic cluster {name}",
                )
                leaf = LeafStats(name=name, group=group, leaf_id=str(created["id"]))
                self._leaves[name] = leaf
                self.created_leaves += 1
            self._touched[name] = leaf
            group_titles = self._touched_groups.setdefault(group, [])
            if doc.title:
                title = " ".join(str(doc.title).split())[:90]
                if title and title not in leaf.titles and len(leaf.titles) < 6:
                    leaf.titles.append(title)
                if title and title not in group_titles and len(group_titles) < 8:
                    group_titles.append(title)
            return leaf.leaf_id
        group = doc.source_type or "enterpriserag"
        state = self._cursor.setdefault(group, [0, 0])
        n = len(doc.text)
        if state[1] > 0 and state[1] + n > self.char_budget:
            state[0] += 1
            state[1] = 0
        index = state[0]
        state[1] += n
        name = f"leaf-{group}-{index:04d}"
        leaf = self._leaves.get(name)
        if leaf is None:
            gid = await self._group_id(group)
            created = await self.client.create_store(
                name,
                kind="leaf",
                parent_id=gid,
                description=f"{group} documents, part {index + 1}",
            )
            leaf = LeafStats(name=name, group=group, leaf_id=str(created["id"]))
            self._leaves[name] = leaf
            self.created_leaves += 1
        self._touched[name] = leaf
        if doc.title and len(leaf.titles) < 6:
            title = " ".join(str(doc.title).split())[:90]
            if title and title not in leaf.titles:
                leaf.titles.append(title)
        return leaf.leaf_id

    async def finalize(self) -> None:
        """Give each touched leaf a description built from sampled document titles.

        The server re-embeds the description and rolls the new profile up to the ancestors, so
        tree routing scores leaves against their actual content.
        """
        for leaf in self._touched.values():
            if not leaf.titles:
                continue
            desc = f"{leaf.group} documents: " + "; ".join(leaf.titles)
            await self.client.update_store(leaf.leaf_id, description=desc[:500])
        for group, titles in self._touched_groups.items():
            gid = self._groups.get(group)
            if gid and titles:
                await self.client.update_store(
                    gid, description=("semantic group: " + "; ".join(titles))[:500]
                )

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "root_id": self.root_id,
            "leaf_char_budget": self.char_budget,
            "n_groups": len(self._groups),
            "n_leaves": len(self._leaves),
            "created_leaves": self.created_leaves,
            "leaf_names": sorted(self._leaves),
        }
        if self.manifest is not None:
            out["manifest"] = True
            out["manifest_docs"] = len(self.manifest)
        return out


def _empty_after_normalisation(text: str) -> bool:
    """True when Rust normalize() would reduce the text to empty (only whitespace/controls/BOM)."""
    for c in text:
        if not c.isspace() and c != "\ufeff" and not unicodedata.category(c).startswith("C"):
            return False
    return True


async def ingest_documents(
    client: StrataClient,
    store_id: str,
    documents: Iterable[Document],
    index: DocIndex,
    *,
    concurrency: int,
    resume_map: dict[str, str],
    checkpoint_fh: Any,
    sharder: TreeSharder | None = None,
    batch_size: int = 1,
) -> IngestStats:
    """Bounded-concurrency streaming ingest with a resumable checkpoint line per document.

    ``batch_size > 1`` groups the documents assigned to one leaf into
    ``POST /documents/batch`` requests (up to ``concurrency`` in flight).
    """
    stats = IngestStats()
    sem = asyncio.Semaphore(concurrency)
    seen: set[str] = set()
    pending: set[asyncio.Task[Any]] = set()
    buffers: dict[str, list[tuple[Document, str]]] = {}

    async def one(doc: Document, target_id: str) -> tuple[Document, dict[str, Any]]:
        async with sem:
            out = await client.ingest(
                target_id,
                text=doc.text,
                source=doc.source_type or "enterpriserag",
                title=doc.title,
                source_id=doc.dsid,
            )
            return doc, out

    async def one_batch(batch: list[tuple[Document, str]]) -> list[tuple[Document, dict[str, Any]]]:
        async with sem:
            payload = [
                {
                    "text": doc.text,
                    "source": doc.source_type or "enterpriserag",
                    "title": doc.title,
                    "source_id": doc.dsid,
                }
                for doc, _ in batch
            ]
            outcomes = await client.ingest_batch(batch[0][1], payload)
            if len(outcomes) != len(batch):
                raise RuntimeError(
                    f"batch ingest returned {len(outcomes)} outcomes for {len(batch)} documents"
                )
            return [(doc, out) for (doc, _), out in zip(batch, outcomes, strict=True)]

    def record(doc: Document, out: dict[str, Any]) -> None:
        document_id = str(out.get("id") or "")
        raw_status = str(out.get("status") or "")
        status = "created" if raw_status == "created" else "existing"
        index.add(document_id, doc.dsid, status)
        if status == "created":
            stats.created += 1
        else:
            stats.existing += 1
        rec = {"dsid": doc.dsid, "document_id": document_id, "status": status}
        checkpoint_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        checkpoint_fh.flush()

    def dispatch(target_id: str) -> None:
        batch = buffers.pop(target_id)
        pending.add(asyncio.create_task(one_batch(batch)))

    it: Iterator[Document] = iter(documents)
    exhausted = False
    try:
        while not exhausted or pending or buffers:
            while not exhausted and len(pending) < max(concurrency * 2, 1):
                try:
                    doc = next(it)
                except StopIteration:
                    exhausted = True
                    break
                if _empty_after_normalisation(doc.text or ""):
                    # The store rejects a document that normalises to empty (422); skip it
                    # rather than aborting the whole benchmark ingest.
                    continue
                stats.n_documents_seen += 1
                if doc.dsid in seen:
                    continue
                seen.add(doc.dsid)
                stats.n_unique_dsids += 1
                target_id = await sharder.leaf_for(doc) if sharder else store_id
                if doc.dsid in resume_map:
                    stats.resumed += 1
                    continue
                if batch_size > 1:
                    buf = buffers.setdefault(target_id, [])
                    buf.append((doc, target_id))
                    if len(buf) >= batch_size:
                        dispatch(target_id)
                else:
                    pending.add(asyncio.create_task(one(doc, target_id)))
            if exhausted and batch_size > 1 and buffers:
                for target_id in list(buffers):
                    dispatch(target_id)
            if pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if batch_size > 1:
                        for doc, out in task.result():
                            record(doc, out)
                    else:
                        doc, out = task.result()
                        record(doc, out)
    except BaseException:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        raise
    return stats


async def answer_one(
    client: StrataClient,
    question: Question,
    *,
    args: argparse.Namespace,
    store_id: str,
    index: DocIndex,
    gold_documents: dict[str, set[str]],
    snapshot_corpus: PgCorpus | None = None,
    snapshots: dict[str, SnapshotRow] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    row: dict[str, Any] = {
        "question_id": question.question_id,
        "question_type": question.question_type,
        "source_types": list(question.source_types),
        "route_mode": args.route_mode,
        "top_k": args.top_k,
        "ingest": args.ingest,
    }
    answer_row: dict[str, Any] = {
        "question_id": question.question_id,
        "answer": "",
        "document_ids": [],
    }
    t0 = time.perf_counter()
    retries = max(0, int(getattr(args, "retries", 0)))
    backoff = getattr(args, "retry_backoff_s", None) or DEFAULT_RETRY_BACKOFF
    attempts = 0
    stage_errors: list[str] = []
    resp: dict[str, Any] = {}
    while True:
        attempts += 1
        try:
            knobs = {
                "beam": args.beam,
                "min_score": args.min_score,
                "min_rerank_score": args.min_rerank_score,
                "max_chunks_per_document": args.max_chunks_per_document,
                "rerank_candidates": args.rerank_candidates,
                "candidate_pool": args.candidate_pool,
                "expand": args.expand,
                "llm_rerank": args.llm_rerank,
                "research": args.research,
                "graph": args.graph,
                "max_leaves": args.max_leaves,
                "trace": True,
            }
            if args.retrieval_only:
                resp = await client.query(
                    question.question,
                    top_k=args.top_k,
                    route_mode=args.route_mode,
                    root_id=store_id,
                    **knobs,
                )
            else:
                resp = await client.ask(
                    question.question,
                    top_k=args.top_k,
                    route_mode=args.route_mode,
                    root_id=store_id,
                    max_tokens=args.max_tokens,
                    instructions=args.instructions,
                    strategy=args.strategy,
                    answer_mode=getattr(args, "answer_mode", None),
                    **knobs,
                )
            break
        except Exception as e:
            kind = _error_kind(e)
            if attempts <= retries and _is_transient(e):
                stage_errors.append(f"attempt {attempts}: {kind}")
                delay = backoff[min(attempts - 1, len(backoff) - 1)] if backoff else 0.0
                log(
                    f"{question.question_id}: transient {kind} on attempt {attempts}; "
                    f"retrying in {delay:g}s"
                )
                await asyncio.sleep(delay)
                continue
            # one failed question is a counted error row, never dropped
            row["error"] = f"{type(e).__name__}: {e}"[:500]
            row["error_kind"] = kind
            row["attempts"] = attempts
            row["stage_errors"] = stage_errors
            row["latency_ms_e2e"] = (time.perf_counter() - t0) * 1000.0
            return row, answer_row
    row["latency_ms_e2e"] = (time.perf_counter() - t0) * 1000.0
    row["attempts"] = attempts
    stage_errors.extend(_response_stage_errors(resp))

    results = list(resp.get("results") or [])
    gold = list(question.expected_doc_ids)
    doc_dsids: dict[str, str] = {}
    doc_ids = map_results_to_dsids(results, index, gold, doc_dsids=doc_dsids)
    if snapshot_corpus is not None and snapshots is not None and not args.retrieval_only:
        snap = snapshot_from_results(question, results, doc_ids, snapshot_corpus, doc_dsids)
        if snap is not None:
            snapshots[question.question_id] = snap
            append_snapshot(args.snapshot_out, snap)
    # Before the row is written: a row in results.jsonl then always has its trace.
    traced = build_row(
        question,
        resp,
        gold_documents=gold_documents,
        final_dsids=doc_dsids,
        latency_ms_e2e=row["latency_ms_e2e"],
        generated=not args.retrieval_only,
    )
    save_trace(args.out, traced)
    gold_set = set(gold)
    retrieved_set = set(doc_ids)
    # Pre-citation-filter recall: whether the gold document was in the retrieved results at all,
    # before `cited_docs_only` narrows to the documents the answer cited. Recorded beside the
    # cited recall so "not retrieved" and "retrieved but not cited" are never conflated
    # (quality plan v2 §2.5).
    if gold_set:
        matched_prefilter = len(gold_set & retrieved_set)
        recall_prefilter: float | None = matched_prefilter / len(gold_set)
        extra_prefilter: int | None = len(retrieved_set - gold_set)
    else:
        matched_prefilter = 0
        recall_prefilter = None
        extra_prefilter = None
    n_docs_prefilter = len(doc_ids)
    if gold_set:
        matched = len(gold_set & retrieved_set)
        recall: float | None = matched / len(gold_set)
        invalid_extra: int | None = len(retrieved_set - gold_set)
    else:
        matched = 0
        recall = None
        invalid_extra = None

    if args.retrieval_only:
        answer = ""
        citations: list[Any] = []
    else:
        answer = str(resp.get("answer") or "")
        citations = list(resp.get("citations") or [])
    if not args.retrieval_only and getattr(args, "cited_docs_only", False) and citations:
        cited = set(citations)
        filtered = [r for r in results if r.get("chunk_id") in cited]
        if filtered:
            results = filtered
            doc_ids = map_results_to_dsids(results, index, gold)
            retrieved_set = set(doc_ids)
            if gold_set:
                matched = len(gold_set & retrieved_set)
                recall = matched / len(gold_set)
                invalid_extra = len(retrieved_set - gold_set)
            else:
                matched = 0
                recall = None
                invalid_extra = None
    timings = resp.get("timings_ms") or {}
    routing = resp.get("routing") if isinstance(resp.get("routing"), dict) else None
    row.update(
        {
            # The strategy the server reports it ran (`AskResponse.strategy`); None in
            # retrieval-only mode or from a server that predates the field.
            "strategy": (
                resp.get("strategy")
                if not args.retrieval_only and isinstance(resp.get("strategy"), str)
                else None
            ),
            # The answer contract and verify pass the server reports it ran
            # (`AskResponse.answer_mode`, `AskResponse.verify`), and the synthesis reply's
            # finish_reason ("length" = truncated); None from a server that predates the fields.
            "answer_mode": (
                resp.get("answer_mode")
                if not args.retrieval_only and isinstance(resp.get("answer_mode"), str)
                else None
            ),
            "verify": (
                resp.get("verify")
                if not args.retrieval_only and isinstance(resp.get("verify"), str)
                else None
            ),
            # The deterministic evidence-checklist stage (`AskResponse.checklist` /
            # `checklist_fired`); None from a server that predates the fields or when off.
            "checklist": (
                resp.get("checklist")
                if not args.retrieval_only and isinstance(resp.get("checklist"), str)
                else None
            ),
            "checklist_fired": (
                resp.get("checklist_fired")
                if not args.retrieval_only and isinstance(resp.get("checklist_fired"), bool)
                else None
            ),
            "finish_reason": (
                resp.get("finish_reason")
                if not args.retrieval_only and isinstance(resp.get("finish_reason"), str)
                else None
            ),
            # Source-match mode and matched source numbers (`AskResponse.source_match`); None
            # when the server flag is off or the server predates the field.
            "source_match": (
                resp.get("source_match")
                if not args.retrieval_only and isinstance(resp.get("source_match"), dict)
                else None
            ),
            "answer_chars": len(answer) if not args.retrieval_only else None,
            "n_citations": len(citations),
            "n_results": len(results),
            "n_documents_retrieved": len(doc_ids),
            "n_gold": len(gold),
            "n_gold_retrieved": matched,
            "doc_recall": recall,
            "invalid_extra_docs": invalid_extra,
            # Before `cited_docs_only` narrows results to the cited documents (same as the cited
            # fields when no filter ran or nothing was cited).
            "n_gold_retrieved_prefilter": matched_prefilter,
            "doc_recall_retrieved": recall_prefilter,
            "invalid_extra_docs_prefilter": extra_prefilter,
            "n_documents_retrieved_prefilter": n_docs_prefilter,
            "attempts": attempts,
            "stage_errors": stage_errors,
            # Whether the server sent a stage trace; the document lists are saved either way.
            "traced": traced["trace"] is not None,
            "leaves_used": len(routing.get("leaves") or []) if routing else None,
            "laya_consulted": routing.get("laya_consulted") if routing else None,
            "latency_ms_query": _f(timings.get("total")),
            "latency_ms_generate": _f(timings.get("generate")),
            "timings_ms": {
                k: _f(timings.get(k))
                for k in ("embed", "route", "search", "rerank", "total", "generate")
            },
        }
    )
    answer_row["answer"] = answer
    answer_row["document_ids"] = doc_ids
    return row, answer_row


def annotate_erb_scores(results_path: Path, question_scores: Iterable[dict[str, Any]]) -> int:
    """Merge ERB's per-question numeric scores into results.jsonl (text-free).

    ``score.score_run`` returns a per-question projection with no judge text; copying the numeric
    fields onto each result row makes paired significance tests possible across runs/arms.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for row in question_scores:
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid:
            continue
        correct = row.get("answer_correct")
        completeness = row.get("completeness_pct")
        entry: dict[str, Any] = {}
        if isinstance(correct, bool):
            entry["erb_answer_correct"] = correct
        if isinstance(completeness, int | float) and not isinstance(completeness, bool):
            entry["erb_completeness_pct"] = float(completeness)
            if isinstance(correct, bool):
                entry["erb_combined"] = float(completeness) if correct else 0.0
        doc_recall = row.get("document_recall_pct")
        if isinstance(doc_recall, int | float) and not isinstance(doc_recall, bool):
            entry["erb_document_recall_pct"] = float(doc_recall)
        extra = row.get("invalid_extra_docs")
        if isinstance(extra, int) and not isinstance(extra, bool):
            entry["erb_invalid_extra_docs"] = extra
        if entry:
            by_id[qid] = entry
    if not by_id or not results_path.is_file():
        return 0
    rows = [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    annotated = 0
    for row in rows:
        fields = by_id.get(str(row.get("question_id")))
        if fields:
            row.update(fields)
            annotated += 1
    results_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return annotated


def _resume_rows(
    results_path: Path, answers_path: Path, selected_ids: set[str]
) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """Previously answered question_ids (error rows are retried, never skipped)."""
    results: dict[str, dict[str, Any]] = {}
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("question_id")
            if isinstance(qid, str) and qid in selected_ids and "error" not in row:
                results[qid] = row
    answers: dict[str, dict[str, Any]] = {}
    if answers_path.is_file():
        for line in answers_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("question_id")
            if isinstance(qid, str) and qid in selected_ids:
                answers[qid] = row
    return {qid: (row, answers[qid]) for qid, row in results.items() if qid in answers}


def select_questions(args: argparse.Namespace, questions: list[Question]) -> list[Question]:
    """The questions ``--ids`` and ``--limit`` leave, in file order."""
    selected = questions
    if args.ids:
        wanted = {qid for path in args.ids for qid in paired.load_ids(path)}
        unknown = wanted - {q.question_id for q in questions}
        if unknown:
            raise RuntimeError(f"--ids: not in {args.data}: {', '.join(sorted(unknown))}")
        selected = [q for q in questions if q.question_id in wanted]
    return selected[: args.limit] if args.limit > 0 else selected


async def run_async(
    args: argparse.Namespace,
    state: RunState,
    *,
    documents: Iterable[Document] | None = None,
    gold_ids: set[str] | None = None,
) -> dict[str, Any]:
    questions = load_questions(args.data)
    selected = select_questions(args, questions)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.no_score:
        score.validate_erb_repo(args.erb_repo)

    meta: dict[str, Any] = {
        "started_at": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "data": str(args.data),
        "corpus": list(args.corpus),
        "ingest": args.ingest,
        "quality_measurement": args.ingest == "corpus",
        "top_k": args.top_k,
        "route_mode": args.route_mode,
        "max_tokens": args.max_tokens,
        "beam": args.beam,
        "min_score": args.min_score,
        "min_rerank_score": args.min_rerank_score,
        "max_chunks_per_document": args.max_chunks_per_document,
        "rerank_candidates": args.rerank_candidates,
        "candidate_pool": args.candidate_pool,
        "expand": args.expand,
        "llm_rerank": args.llm_rerank,
        "research": args.research,
        "graph": args.graph,
        "max_leaves": args.max_leaves,
        # The strategy the request named (None = the server's configured default). The effective
        # strategy is read from every AskResponse.strategy and recorded below.
        "strategy_requested": args.strategy,
        # The answer contract the request named (None = the server's default); the effective
        # values are read from every AskResponse and recorded below.
        "answer_mode_requested": getattr(args, "answer_mode", None),
        "instructions": args.instructions,
        "retrieval_only": args.retrieval_only,
        "concurrency": args.concurrency,
        "retries": args.retries,
        "retry_backoff": args.retry_backoff,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "ids": [str(path) for path in args.ids or []],
        "n_questions_total": len(questions),
        "n_questions_selected": len(selected),
        "erb_repo": str(args.erb_repo) if args.erb_repo and not args.no_score else None,
        "auth": {"bearer": args.token is not None, "tenant": args.tenant},
    }

    selected_gold_ids = {d for q in selected for d in q.expected_doc_ids}
    snapshot_corpus: PgCorpus | None = None
    snapshots: dict[str, SnapshotRow] = {}
    if args.snapshot_out is not None:
        snapshot_corpus = PgCorpus(
            host=args.pg_host,
            port=args.pg_port,
            user=args.pg_user,
            database=args.pg_db,
            psql=args.psql,
        )
        meta["snapshot_out"] = str(args.snapshot_out)
    try:
        async with StrataClient(args.base_url, token=args.token, tenant=args.tenant) as client:
            meta["health"] = await client.health()
            name = store_name(args.data)
            existing = await client.find_store(name)
            if existing and not args.reuse_store:
                raise RuntimeError(
                    f"store {name!r} ({existing['id']}) already exists; pass --reuse-store "
                    "or delete it (DELETE /api/stores/<id>) first"
                )
            sharder: TreeSharder | None = None
            if args.tree:
                if existing and existing.get("kind") != "router":
                    raise RuntimeError(
                        f"store {name!r} ({existing['id']}) is a leaf, not a tree root; "
                        "use a different --data stem or delete it first"
                    )
                if existing:
                    state.store_id = str(existing["id"])
                    log(f"reusing tree root {state.store_id}")
                else:
                    created = await client.create_store(
                        name,
                        kind="router",
                        parent_id=None,
                        description=TREE_DESCRIPTION,
                    )
                    state.store_id = str(created["id"])
                    state.created_store = True
                    log(f"created tree root {state.store_id}")
                sharder = await TreeSharder.build(
                    client,
                    state.store_id,
                    args.leaf_char_budget,
                    args.leaf_manifest,
                )
            else:
                if existing and existing.get("kind") == "router":
                    raise RuntimeError(
                        f"store {name!r} ({existing['id']}) is a tree root; pass --tree to use it"
                    )
                if existing:
                    state.store_id = str(existing["id"])
                    log(f"reusing store {state.store_id}")
                else:
                    created = await client.create_leaf(name, STORE_DESCRIPTION)
                    state.store_id = str(created["id"])
                    state.created_store = True
                    log(f"created store {state.store_id} (parent {created.get('parent_id')})")
            meta["store_id"] = state.store_id
            meta["store_name"] = name
            meta["store_reused"] = bool(existing)
            meta["tree"] = args.tree
            meta["leaf_manifest"] = str(args.leaf_manifest) if args.leaf_manifest else None

            checkpoint_path = args.out / CHECKPOINT_FILE
            resume_map: dict[str, str] = {}
            active_checkpoint_resume = bool(args.resume and existing and checkpoint_path.is_file())
            if active_checkpoint_resume:
                _drop_torn_tail(checkpoint_path)
                for rec in _load_checkpoint(checkpoint_path):
                    if rec["dsid"] in resume_map:
                        continue
                    resume_map[rec["dsid"]] = rec["document_id"]
                    state.index.add(rec["document_id"], rec["dsid"], rec["status"], count=False)

            if documents is not None:
                doc_iter: Iterable[Document] = documents
                gold_found: set[str] = set()
            elif args.ingest == "gold":
                wanted = gold_ids if gold_ids is not None else selected_gold_ids
                gold_found = set()

                def tracked_gold() -> Iterator[Document]:
                    for doc in iter_corpus_specs(args.corpus, only=wanted):
                        gold_found.add(doc.dsid)
                        yield doc

                doc_iter = tracked_gold()
            else:
                doc_iter = iter_corpus_specs(args.corpus)
                gold_found = set()

            checkpoint_mode = "a" if active_checkpoint_resume else "w"
            t_ingest = time.perf_counter()
            with checkpoint_path.open(checkpoint_mode, encoding="utf-8") as ckpt:
                istats = await ingest_documents(
                    client,
                    state.store_id,
                    doc_iter,
                    state.index,
                    concurrency=args.concurrency,
                    resume_map=resume_map,
                    checkpoint_fh=ckpt,
                    sharder=sharder,
                    batch_size=args.batch_size,
                )
            if sharder is not None:
                await sharder.finalize()
                meta["tree_summary"] = sharder.summary()
                log(f"tree: {sharder.summary()}")
            ingest_meta: dict[str, Any] = {
                "mode": args.ingest,
                "n_documents_seen": istats.n_documents_seen,
                "n_unique_dsids": istats.n_unique_dsids,
                "resumed": istats.resumed,
                "created": istats.created,
                "existing": istats.existing,
                "n_documents_indexed": len(state.index.sources),
                "collision_docs": state.index.collision_docs(),
                "collided_dsids": state.index.collided_dsids(),
                "seconds": round(time.perf_counter() - t_ingest, 1),
                "checkpoint_file": str(checkpoint_path),
            }
            if args.ingest == "gold":
                wanted = gold_ids if gold_ids is not None else selected_gold_ids
                ingest_meta["gold_docs_expected"] = len(wanted)
                ingest_meta["gold_docs_found"] = len(gold_found)
                ingest_meta["gold_docs_missing"] = len(wanted - gold_found)
                if wanted - gold_found:
                    log(f"WARNING: {len(wanted - gold_found)} gold dsid(s) not found in corpus")
            meta["ingest_stats"] = ingest_meta
            log(f"ingest: {ingest_meta}")

            if args.ingest_only:
                meta["n_rows"] = 0
                meta["n_errors"] = 0
                return meta

            res_path = args.out / "results.jsonl"
            ans_path = args.out / "answers.jsonl"
            selected_ids = {q.question_id for q in selected}
            resume_ok: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
            if args.resume:
                _drop_torn_tail(res_path)
                _drop_torn_tail(ans_path)
                resume_ok = _resume_rows(res_path, ans_path, selected_ids)
            remaining = [q for q in selected if q.question_id not in resume_ok]
            for q in remaining:
                # An earlier run in this directory must not speak for a question that now fails.
                trace_path(args.out, q.question_id).unlink(missing_ok=True)
            if args.snapshot_out is not None:
                if args.resume and args.snapshot_out.is_file():
                    _drop_torn_tail(args.snapshot_out)
                    earlier = load_snapshot(args.snapshot_out)
                    snapshots.update({q: s for q, s in earlier.items() if q in resume_ok})
                write_snapshot(args.snapshot_out, snapshots.values())
            gold_documents = documents_of(state.index.sources, selected_gold_ids)
            sem = asyncio.Semaphore(args.concurrency)
            n_errors = 0
            strategies_seen: set[str] = set()
            answer_modes_seen: set[str] = set()
            verify_seen: set[str] = set()
            source_match_modes_seen: set[str] = set()
            checklist_seen: set[str] = set()

            async def one(q: Question) -> tuple[dict[str, Any], dict[str, Any]]:
                async with sem:
                    return await answer_one(
                        client,
                        q,
                        args=args,
                        store_id=state.store_id or "",
                        index=state.index,
                        gold_documents=gold_documents,
                        snapshot_corpus=snapshot_corpus,
                        snapshots=snapshots,
                    )

            # The resumed rows replace the old files in one step: a second interruption right here
            # must not lose the answers of the first run.
            res_part, ans_part = (p.with_suffix(".part") for p in (res_path, ans_path))
            n_traced = 0
            with (
                res_part.open("w", encoding="utf-8") as rf,
                ans_part.open("w", encoding="utf-8") as af,
            ):
                for q in selected:
                    pair = resume_ok.get(q.question_id)
                    if pair is None:
                        continue
                    row, ans = pair
                    rf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    af.write(json.dumps(ans, ensure_ascii=False) + "\n")
                    if "error" in row:
                        n_errors += 1
                    n_traced += bool(row.get("traced"))
                    if isinstance(row.get("strategy"), str):
                        strategies_seen.add(row["strategy"])
                    if isinstance(row.get("answer_mode"), str):
                        answer_modes_seen.add(row["answer_mode"])
                    if isinstance(row.get("verify"), str):
                        verify_seen.add(row["verify"])
                    if isinstance(row.get("source_match"), dict) and isinstance(
                        row["source_match"].get("mode"), str
                    ):
                        source_match_modes_seen.add(row["source_match"]["mode"])
                    if isinstance(row.get("checklist"), str):
                        checklist_seen.add(row["checklist"])
                rf.flush()
                af.flush()
                # The answers first: a result row without its answer is asked again, never lost.
                os.replace(ans_part, ans_path)
                os.replace(res_part, res_path)
                done_count = len(resume_ok)
                tasks = [asyncio.create_task(one(q)) for q in remaining]
                try:
                    for fut in asyncio.as_completed(tasks):
                        row, ans = await fut
                        done_count += 1
                        n_errors += "error" in row
                        n_traced += bool(row.get("traced"))
                        if isinstance(row.get("strategy"), str):
                            strategies_seen.add(row["strategy"])
                        if isinstance(row.get("answer_mode"), str):
                            answer_modes_seen.add(row["answer_mode"])
                        if isinstance(row.get("verify"), str):
                            verify_seen.add(row["verify"])
                        if isinstance(row.get("source_match"), dict) and isinstance(
                            row["source_match"].get("mode"), str
                        ):
                            source_match_modes_seen.add(row["source_match"]["mode"])
                        if isinstance(row.get("checklist"), str):
                            checklist_seen.add(row["checklist"])
                        rf.write(json.dumps(row, ensure_ascii=False) + "\n")
                        af.write(json.dumps(ans, ensure_ascii=False) + "\n")
                        rf.flush()
                        af.flush()
                        log(
                            f"{done_count}/{len(selected)} {row['question_id']} "
                            f"recall={row.get('doc_recall')} err={'error' in row}"
                        )
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
            meta["n_rows"] = len(selected)
            meta["n_errors"] = n_errors
            meta["n_resumed_questions"] = len(resume_ok)
            meta["n_traced"] = n_traced
            if n_traced < len(selected) - n_errors:
                log(
                    f"WARNING: only {n_traced} of {len(selected) - n_errors} answers carried a "
                    "stage trace; the server may predate it"
                )
            if args.snapshot_out is not None:
                n_snap = write_snapshot(
                    args.snapshot_out,
                    [snapshots[q.question_id] for q in selected if q.question_id in snapshots],
                )
                meta["n_snapshot_rows"] = n_snap
                log(f"wrote {n_snap} snapshot rows -> {args.snapshot_out}")
            seen = sorted(strategies_seen)
            if len(seen) == 1:
                meta["strategy"] = seen[0]
            elif seen:
                meta["strategy"] = "mixed"
                meta["strategies_seen"] = seen
            elif args.strategy is not None:
                meta["strategy"] = args.strategy
            else:
                meta["strategy"] = "unreported"
            if answer_modes_seen:
                meta["answer_modes_seen"] = sorted(answer_modes_seen)
            if verify_seen:
                meta["verify_seen"] = sorted(verify_seen)
            if source_match_modes_seen:
                meta["source_match_modes_seen"] = sorted(source_match_modes_seen)
            if checklist_seen:
                meta["checklist_seen"] = sorted(checklist_seen)

            if not args.no_score:
                summary = score.score_run(
                    erb_repo=args.erb_repo,
                    answers_file=ans_path,
                    questions_file=args.data,
                    out_dir=args.out,
                    erb_args=args.erb_args,
                )
                q_scores = summary.get("question_scores") or []
                n_annotated = annotate_erb_scores(res_path, q_scores)
                meta["scoring"] = {
                    "score_file": str(args.out / "score.json"),
                    "results_file": summary.get("results_file"),
                    "command": summary.get("command"),
                    "aggregate_stats": summary.get("aggregate_stats"),
                    "question_type_stats": summary.get("question_type_stats"),
                    "n_question_scores": len(q_scores),
                    "annotated_rows": n_annotated,
                }
                print(score.format_summary(summary))
    finally:
        meta["finished_at"] = datetime.now(UTC).isoformat()
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        import dry_run  # it drives this module, so it cannot be imported at the top

        return dry_run.rehearse(args)
    return execute(args)


def execute(args: argparse.Namespace, documents: Iterable[Document] | None = None) -> int:
    """One run and its cleanup. ``documents`` stands in for ``--corpus`` in a rehearsal."""
    state = RunState()
    rc = 1
    try:
        meta = asyncio.run(run_async(args, state, documents=documents))
        log(f"done: {meta.get('n_rows')} rows, {meta.get('n_errors')} errors -> {args.out}")
        rc = 0
    except KeyboardInterrupt:
        log("interrupted")
        rc = 130
    except CorpusError as e:
        log(f"corpus error: {e}")
        raise
    finally:
        if state.store_id and args.ingest_only:
            log(f"ingest-only: kept store {state.store_id} for reuse")
        elif state.store_id and not args.keep_store:
            try:
                gone = delete_store_sync(
                    args.base_url,
                    state.store_id,
                    token=args.token,
                    tenant=args.tenant,
                    recursive=args.tree,
                )
                log(f"deleted store {state.store_id}" if gone else "store already gone")
            except Exception as e:
                log(f"FAILED to delete store {state.store_id}: {e} - delete it by hand")
                rc = rc or 1
        elif state.store_id:
            log(f"kept store {state.store_id} (--keep-store)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
