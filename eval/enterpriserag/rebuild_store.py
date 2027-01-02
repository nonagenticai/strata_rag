"""Rebuild the EnterpriseRAG-Bench store (512k documents, 2.5M chunks) from its inputs.

    uv run --extra corpus python rebuild_store.py run --out runs/rebuild \\
        --saved ~/bench/erb_v17_full --corpus ~/data/erb/test.parquet \\
        --embed-url http://127.0.0.1:18011/v1 --lexical-index-dir /var/lib/strata/lexical
    uv run python rebuild_store.py verify --out runs/check --saved ... --embed-url ...

``run`` needs a strata server on an EMPTY database, `psql` access to that database and the `strata`
command with the server's environment. Steps, each recorded in ``state.json`` when it is finished:

1. ``inputs``  copy the inputs into ``--out`` and check them against the pinned sha256;
2. ``corpus``  check the counts and sort the documents by leaf into local files;
3. ``schema``  claim the empty database, note its vector indexes and drop them (loading is faster);
4. ``tree``    root, routers and leaves by manifest name, described by their documents' titles;
5. ``ingest``  leaf by leaf through ``POST /documents/batch``;
6. everything in ``POST_INGEST``;
7. ``index``   build the vector indexes again, then ``strata ensure-indexes``;
8. ``verify``  compare the store with the inputs and write ``verify.json``.

The same command again continues after a kill at any point: a step either is recorded, or does only
what it finds missing. One document is stored once however often it is sent, because the server
deduplicates by text within a leaf. ``verify`` reads only, also against a store this script did not
build. Exit status: 0 done, 1 the store does not match, 2 stopped before that was known.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import gzip
import hashlib
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import time
import uuid
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import httpx

from constants import QUESTIONS_FILE
from corpus import CorpusError, Document, iter_corpus
from questions import load_questions
from run import (
    CHECKPOINT_FILE,
    TREE_DESCRIPTION,
    _drop_torn_tail,
    _empty_after_normalisation,
    _load_checkpoint,
    store_name,
)
from strata_client import StrataApiError, StrataClient

T = TypeVar("T")
Row = dict[str, Any]

MANIFEST = "leaf_manifest.jsonl.gz"
CHECKPOINT = "ingest_checkpoint.jsonl.gz"
CORPUS = "corpus"
STATE = "state.json"
LOCK = "lock"


@dataclass(frozen=True)
class Pins:
    """The inputs and the store they gave."""

    sha256: dict[str, str]
    corpus_rows: int
    corpus_ids: int
    documents: int
    chunks: int
    routers: int
    leaves: int


# CORPUS is data/documents/test.parquet of huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench
# at 69916e31c68aa5963c00248fd7f0bc12d04fd235 (1,409,893,131 bytes; the hash is its LFS object id).
# One corpus document is empty and has no manifest row; four rows repeat an id; 163 ids repeat the
# text of another document in their leaf.
PINS = Pins(
    sha256={
        MANIFEST: "eabca32d5c3024237ef3a515d9e0a77280a81bc5f4004f4fc91c954821893293",
        CHECKPOINT: "04e3522ab3f90e02ac29e362b78cab8345ac02c457156241191dbb8ddba34292",
        CORPUS: "6b0747bf160af9427b12101537d53056ac592ada9831c1a98ae01fa50a8d2a9f",
    },
    corpus_rows=511_962,
    corpus_ids=511_958,
    documents=511_794,
    chunks=2_511_180,
    routers=8,
    leaves=1_772,
)

ROOT_NAME = store_name(QUESTIONS_FILE)
SAVED_MATERIAL_DIR = "strata-bench"
SHARDS = 64
# The server refuses a body over 16 MiB; JSON escaping can grow a text.
MAX_BATCH_BYTES = 4 << 20
TRANSIENT = frozenset({429, 500, 502, 503, 504})
TOO_SLOW = frozenset({408, 413})
MAX_PAUSE_S = 60.0
# How long nothing at all may succeed before the script stops and leaves the rest to a rerun.
GIVE_UP_S = 1800.0
PROGRESS_EVERY_S = 30.0
RATE_WINDOW_S = 900.0
MIN_RATE_S = 60.0
POLL_S = 5.0

VECTOR_SAMPLE = 200
MIN_COSINE = 0.999
RECALL_QUESTIONS = 25
RECALL_FLOORS = {50: 0.98, 1000: 0.97}
EMBED_BATCH = 32
MAX_EXAMPLES = 10


class RebuildError(RuntimeError):
    """The rebuild cannot go on; the message says what to do."""


def log(msg: str) -> None:
    print(f"[rebuild {datetime.now(UTC):%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# What runs after the ingest, and how each part is verified
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """SQL giving one number that must be 0: what is still missing or wrong.

    It may read ``tree(id, kind)``, the stores under the root, and the psql variables ``:'root'``
    and ``:'tenant'``. While a command runs, the number is also its progress.
    """

    name: str
    sql: str


@dataclass(frozen=True)
class PostIngest:
    """One step after the ingest: a ``strata`` command line, or a function for work that only the
    HTTP API offers. It must be safe to run again after a kill. Its checks run when it ends and
    again in ``verify``."""

    name: str
    run: tuple[str, ...] | Callable[[Rebuild], Awaitable[None]]
    checks: tuple[Check, ...] = ()


STORES_WITHOUT_SUMMARY = (
    "FROM tree t WHERE NOT EXISTS (SELECT 1 FROM store_summaries s WHERE s.store_id = t.id)"
)


async def generate_summaries(rebuild: Rebuild) -> None:
    """The server's own summary passages for every store that has none."""
    rows = await rebuild.db.rows(
        "stores to summarise",
        f"SELECT t.id {STORES_WITHOUT_SUMMARY} ORDER BY t.id",
        root=rebuild.root_id,
    )

    async def one(store: str) -> None:
        path = f"/api/stores/{store}/summaries/generate"
        await rebuild.gate.call(lambda: rebuild.client._req("POST", path))

    await rebuild.gate.each([row["id"] for row in rows], one, "stores summarised")


async def build_graph(rebuild: Rebuild) -> None:
    """The entity graph. The server does the work, so a killed script only stops watching it."""
    base = f"/api/stores/{rebuild.root_id}/graph"
    resumed = 0
    while True:
        rows = await rebuild.db.rows(
            "graph job",
            "SELECT id, state FROM graph_jobs WHERE store_id = :'root'"
            " ORDER BY created_at DESC, id DESC LIMIT 1",
            root=rebuild.root_id,
        )
        if not rows:
            await rebuild.gate.call(lambda: rebuild.client._req("POST", base))
            continue
        if rows[0]["state"] == "done":
            return
        # Reading the job is also what makes the server notice that its worker died.
        path = f"{base}/{rows[0]['id']}"
        job = (await rebuild.gate.call(lambda path=path: rebuild.client._req("GET", path))).json()
        if job["state"] in ("failed", "interrupted"):
            resumed += 1
            if resumed > 3:
                raise RebuildError(f"the graph job keeps stopping: {job.get('error')}")
            resume = f"{path}/resume"
            await rebuild.gate.call(lambda path=resume: rebuild.client._req("POST", path))
        elif job["state"] != "done":
            log(f"graph: {job['phase']}, {job['documents_done']}/{job['documents_total']} read")
            await asyncio.sleep(POLL_S)


# The lead's list: add a command and its checks here, before `strata ensure-indexes` runs.
POST_INGEST: tuple[PostIngest, ...] = (
    PostIngest(
        "titles",
        ("backfill-titles", "--tenant", "{tenant}", "--store", "{root}"),
        (
            Check(
                "documents without a title vector",
                "SELECT count(*) AS n FROM documents d JOIN tree t ON t.id = d.store_id"
                " WHERE d.title_embedding IS NULL"
                " AND btrim(concat_ws(' ', d.title, d.source)) <> ''",
            ),
        ),
    ),
    PostIngest(
        "profiles",
        ("backfill-profiles", "--tenant", "{tenant}", "--store", "{root}"),
        (
            Check(
                "documents without a profile vector",
                "SELECT count(*) AS n FROM documents d JOIN tree t ON t.id = d.store_id"
                " WHERE d.profile_embedding IS NULL",
            ),
        ),
    ),
    PostIngest(
        "chunk-vectors",
        ("backfill-chunk-vectors",),
        (
            Check(
                "chunks without a compact vector",
                "SELECT count(*) AS n FROM chunks c JOIN tree t ON t.id = c.store_id"
                " WHERE NOT EXISTS (SELECT 1 FROM chunk_vectors v WHERE v.chunk_id = c.id)",
            ),
            Check(
                "compact vectors not marked complete",
                "SELECT 1 - count(*) AS n FROM chunk_vectors_complete",
            ),
        ),
    ),
    # No check: a document whose text names no origin has no row, like one not read yet.
    PostIngest("origins", ("backfill-origins", "--tenant", "{tenant}", "--store", "{root}")),
    PostIngest(
        "summaries",
        generate_summaries,
        (Check("stores without a summary", f"SELECT count(*) AS n {STORES_WITHOUT_SUMMARY}"),),
    ),
    PostIngest(
        "graph",
        build_graph,
        (
            Check(
                "documents outside the entity graph",
                "SELECT abs((SELECT count(*) FROM documents d JOIN tree t ON t.id = d.store_id)"
                " - coalesce((SELECT documents_total FROM graph_jobs WHERE store_id = :'root'"
                " AND state = 'done' ORDER BY created_at DESC, id DESC LIMIT 1), 0)) AS n",
            ),
        ),
    ),
)

CORE_CHECKS: tuple[Check, ...] = (
    Check(
        "documents without chunks",
        "SELECT count(*) AS n FROM documents d JOIN tree t ON t.id = d.store_id"
        " WHERE NOT EXISTS (SELECT 1 FROM chunks c WHERE c.document_id = d.id)",
    ),
    Check(
        "leaves whose chunk count is wrong",
        "SELECT count(*) AS n FROM stores s JOIN tree t ON t.id = s.id LEFT JOIN"
        " (SELECT store_id, count(*) AS n FROM chunks GROUP BY store_id) c ON c.store_id = s.id"
        " WHERE t.kind = 'leaf' AND (s.content_chunks <> coalesce(c.n, 0)"
        " OR s.chunk_count <> coalesce(c.n, 0))",
    ),
    Check(
        "embedding models beyond the first",
        "SELECT greatest(count(DISTINCT s.embed_model) - 1, 0) AS n"
        " FROM stores s JOIN tree t ON t.id = s.id",
    ),
)

# Every vector column that must have a valid HNSW index, as (table, column).
HNSW_COLUMNS: tuple[tuple[str, str], ...] = (
    ("chunks", "embedding"),
    ("documents", "title_embedding"),
    ("documents", "profile_embedding"),
)
# The dense search the recall check compares with and without its index: table and distance.
RECALL_TABLE = "chunks"
RECALL_SQL = "SELECT embedding <=> '{vector}'::vector AS d FROM chunks ORDER BY 1 LIMIT {k}"


# ---------------------------------------------------------------------------
# Postgres
# ---------------------------------------------------------------------------

TREE_SQL = (
    "WITH RECURSIVE tree AS (SELECT id, kind FROM stores WHERE id = :'root'"
    " UNION ALL SELECT s.id, s.kind FROM stores s JOIN tree p ON s.parent_id = p.id) "
)


@dataclass
class Database:
    """The store's Postgres through ``psql``, like the rest of this harness. The password comes from
    ``PGPASSWORD`` or ``~/.pgpass``."""

    host: str
    port: int
    user: str
    database: str
    psql: str
    tenant: str
    lock_fd: int

    async def text(
        self, name: str, sql: str, *, root: str = "", settings: dict[str, str] | None = None
    ) -> str:
        """The unformatted output. ``settings`` hold for this statement only."""
        cmd = [self.psql, "-XqAt", "-v", "ON_ERROR_STOP=1", "-v", f"tenant={self.tenant}"]
        cmd += ["-v", f"root={root}", "-h", self.host, "-p", str(self.port)]
        cmd += ["-U", self.user, "-d", self.database]
        script = f"/* {name} */ {sql};\n"
        if settings:
            local = "".join(f"SET LOCAL {key} = '{value}';\n" for key, value in settings.items())
            script = f"BEGIN;\n{local}{script}COMMIT;\n"
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(self.lock_fd,),
            )
        except FileNotFoundError as e:
            raise RebuildError(f"psql not found: {self.psql}") from e
        out, err = await proc.communicate(script.encode())
        if proc.returncode:
            raise RebuildError(f"psql, {name}: {err.decode(errors='replace').strip()[:500]}")
        return out.decode()

    async def rows(
        self, name: str, sql: str, *, root: str = "", settings: dict[str, str] | None = None
    ) -> list[Row]:
        prefix = TREE_SQL if re.search(r"\btree\b", sql) else ""
        wrapped = f"SELECT row_to_json(q) FROM ({prefix}{sql}) q"
        out = await self.text(name, wrapped, root=root, settings=settings)
        return [json.loads(line) for line in out.split("\n") if line]

    async def number(self, check: Check, root: str) -> int:
        return int((await self.rows(check.name, check.sql, root=root))[0]["n"])


# ---------------------------------------------------------------------------
# Calls that reach the embedding host
# ---------------------------------------------------------------------------


class TooSlow(Exception):
    """The server ran out of time or refused the size: send less at once."""


class Gate:
    """At most ``concurrency`` calls at a time. A failure pauses every caller, not only the one that
    met it: the host behind them is the same."""

    def __init__(self, concurrency: int) -> None:
        self.concurrency = concurrency
        self._slots = asyncio.Semaphore(concurrency)
        self._open_at = 0.0
        self._pauses = 0
        self._failing_since: float | None = None

    async def call(self, request: Callable[[], Awaitable[T]], *, can_split: bool = False) -> T:
        while True:
            async with self._slots:
                while (wait := self._open_at - time.monotonic()) > 0:
                    await asyncio.sleep(wait)
                try:
                    result = await request()
                except (StrataApiError, httpx.HTTPStatusError, httpx.TransportError) as e:
                    self._failed(e, can_split=can_split)
                else:
                    self._pauses = 0
                    self._failing_since = None
                    return result

    def _failed(self, error: Exception, *, can_split: bool) -> None:
        status = None
        if isinstance(error, StrataApiError):
            status = error.status
        elif isinstance(error, httpx.HTTPStatusError):
            status = error.response.status_code
        slow = status in TOO_SLOW or isinstance(error, httpx.ReadTimeout)
        if slow and can_split:
            raise TooSlow from error
        if status is not None and status != 408 and status not in TRANSIENT:
            raise error
        now = time.monotonic()
        if self._failing_since is None:
            self._failing_since = now
        if now - self._failing_since > GIVE_UP_S:
            raise RebuildError(
                f"nothing succeeded for {GIVE_UP_S / 60:.0f} minutes; run the same command again "
                f"when the host is back. Last error: {error}"
            ) from error
        # Calls that were under way together fail together; that is one failure, not several.
        if now >= self._open_at:
            self._pauses += 1
            pause = min(MAX_PAUSE_S, 2.0 ** (self._pauses - 1)) * random.uniform(0.75, 1.0)
            self._open_at = now + pause
            log(f"pausing {pause:.0f} s: {type(error).__name__}: {str(error)[:200]}")

    async def each(
        self, items: Sequence[T], work: Callable[[T], Awaitable[None]], label: str
    ) -> None:
        """``work`` over ``items`` by ``concurrency`` workers, with progress."""
        progress = Progress(label, len(items))
        todo = iter(items)

        async def worker() -> None:
            for item in todo:
                await work(item)
                progress.add(1)

        async with asyncio.TaskGroup() as group:
            for _ in range(min(self.concurrency, len(items))):
                group.create_task(worker())


def duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "under a minute"
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


class Progress:
    """Progress in units of work, with the time left at the rate of the last minutes.

    The rate counts this process only and includes its pauses, so an estimate after a restart or
    during trouble with the host is not better than what is really happening.
    """

    def __init__(
        self, label: str, total: int, done: int = 0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.label, self.total, self.done, self.clock = label, total, done, clock
        self._marks: deque[tuple[float, int]] = deque([(clock(), done)])
        self._logged = clock()

    def add(self, amount: int, note: str = "") -> None:
        self.done += amount
        now = self.clock()
        self._marks.append((now, self.done))
        while len(self._marks) > 2 and now - self._marks[1][0] >= RATE_WINDOW_S:
            self._marks.popleft()
        if now - self._logged >= PROGRESS_EVERY_S:
            self._logged = now
            log(f"{self.label}: {self.describe()}{note}")

    def describe(self) -> str:
        share = f"{100 * self.done / self.total:.1f}%" if self.total else "100%"
        since, before = self._marks[0]
        elapsed = self._marks[-1][0] - since
        if elapsed < MIN_RATE_S or self.done <= before:
            return f"{share}, too early to say how long it takes"
        left = (self.total - self.done) * elapsed / (self.done - before)
        return f"{share}, {duration(left)} left at the rate of the last {duration(elapsed)}"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Replace ``path`` in one step, so a kill leaves the old or the new file."""
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as fh:
        json.dump(value, fh, indent=1, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    partial.replace(path)


def copy_input(source: Path, target: Path, sha256: str) -> None:
    """Copy ``source`` and check the copy. ``source`` is only ever opened for reading."""
    if target.is_file() and sha256_of(target) == sha256:
        return
    if not source.is_file():
        raise RebuildError(f"input not found: {source}")
    target.parent.mkdir(exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    digest = hashlib.sha256()
    with source.open("rb") as src, partial.open("wb") as dst:
        while block := src.read(1 << 20):
            digest.update(block)
            dst.write(block)
    if digest.hexdigest() != sha256:
        partial.unlink()
        raise RebuildError(f"{source}: sha256 is {digest.hexdigest()}, expected {sha256}")
    partial.replace(target)


def check_output_dir(out: Path, inputs: Iterable[Path]) -> Path:
    """Refuse a directory whose files this script did not write. The saved material holds a file
    with the name of our own checkpoint."""
    out = out.expanduser().resolve()
    if SAVED_MATERIAL_DIR in (part.lower() for part in out.parts):
        raise RebuildError(f"--out {out} is inside the saved bench material; choose another place")
    for path in inputs:
        home = path.expanduser().resolve().parent
        if out == home or home in out.parents:
            raise RebuildError(f"--out {out} is inside {home}, which holds an input")
    if out.exists() and not out.is_dir():
        raise RebuildError(f"--out {out} is not a directory")
    if out.is_dir() and not (out / STATE).is_file():
        # A kill in the first moments can leave these before the state exists.
        first = {LOCK, ".gitignore", f"{STATE}.partial"}
        if {path.name for path in out.iterdir()} - first:
            raise RebuildError(f"--out {out} holds files this script did not write")
    return out


@dataclass(frozen=True)
class Leaf:
    name: str
    router: str


@dataclass
class Plan:
    """Which document goes where: the manifest, cut to the first ``limit`` leaves."""

    leaves: list[Leaf]
    dsids: list[str]
    leaf_of: list[int]
    # Documents with the same number were one document in the original store.
    group_of: dict[str, int]
    position: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.position = {dsid: i for i, dsid in enumerate(self.dsids)}

    @property
    def routers(self) -> list[str]:
        return sorted({leaf.router for leaf in self.leaves})

    def documents_per_leaf(self) -> Counter[str]:
        pairs = {
            (self.leaves[leaf].name, self.group_of[dsid])
            for dsid, leaf in zip(self.dsids, self.leaf_of, strict=True)
        }
        return Counter(name for name, _ in pairs)


def read_jsonl(path: Path) -> Iterator[Row]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def load_plan(manifest: Path, checkpoint: Path, limit: int) -> Plan:
    stored_as = {row["dsid"]: row["document_id"] for row in read_jsonl(checkpoint)}
    leaves: dict[Leaf, int] = {}
    dsids: list[str] = []
    leaf_of: list[int] = []
    for row in read_jsonl(manifest):
        leaf = Leaf(row["leaf"], row["router"])
        if leaf not in leaves:
            leaves[leaf] = len(leaves)
        if not limit or leaves[leaf] < limit:
            dsids.append(row["dsid"])
            leaf_of.append(leaves[leaf])
    if len(leaves) != PINS.leaves or len({leaf.router for leaf in leaves}) != PINS.routers:
        raise RebuildError(f"the manifest names {len(leaves)} leaves, expected {PINS.leaves}")
    if len(set(stored_as.values())) != PINS.documents:
        raise RebuildError(f"the saved checkpoint does not name {PINS.documents} documents")
    number: dict[str, int] = {}
    group_of = {dsid: number.setdefault(stored_as[dsid], len(number)) for dsid in dsids}
    return Plan(list(leaves)[: limit or None], dsids, leaf_of, group_of)


def described(titles: Iterable[str], prefix: str, most: int) -> str:
    """The description ``run.py --tree`` gives a store: a few of its documents' titles."""
    chosen: list[str] = []
    for title in titles:
        short = " ".join(title.split())[:90]
        if short and short not in chosen:
            chosen.append(short)
            if len(chosen) == most:
                break
    # The server trims what it stores, and a rerun compares with what it stored.
    return (prefix + "; ".join(chosen))[:500].strip() if chosen else ""


def sort_corpus(documents: Iterable[Document], plan: Plan, target: Path) -> None:
    """Write the plan's documents to files that each hold some whole leaves, so that the ingest can
    go leaf by leaf without holding 3.7 GB of text. ``target`` appears only when it is complete."""
    partial = target.with_name(target.name + ".partial")
    partial.mkdir(exist_ok=True)
    seen: set[str] = set()
    rows = 0
    written = 0
    sizes = [0] * len(plan.dsids)
    titles = [""] * len(plan.dsids)
    without_leaf = 0
    with contextlib.ExitStack() as files:
        shards = [
            files.enter_context((partial / f"shard-{i:02d}.jsonl").open("w", encoding="utf-8"))
            for i in range(SHARDS)
        ]
        for doc in documents:
            rows += 1
            if doc.dsid in seen:
                continue
            seen.add(doc.dsid)
            empty = _empty_after_normalisation(doc.text)
            position = plan.position.get(doc.dsid)
            if position is None:
                without_leaf += not empty
                continue
            if empty:
                raise RebuildError(f"{doc.dsid} is in the manifest but has no text")
            leaf = plan.leaf_of[position]
            row = [position, doc.source_type, doc.title, doc.text]
            shard = shards[leaf * SHARDS // len(plan.leaves)]
            shard.write(json.dumps(row, ensure_ascii=False) + "\n")
            sizes[position] = len(doc.text.encode())
            titles[position] = doc.title
            written += 1
        for shard in shards:
            shard.flush()
            os.fsync(shard.fileno())
    if (rows, len(seen)) != (PINS.corpus_rows, PINS.corpus_ids):
        raise RebuildError(
            f"the corpus has {rows} rows and {len(seen)} ids, "
            f"expected {PINS.corpus_rows} and {PINS.corpus_ids}"
        )
    if written != len(plan.dsids):
        raise RebuildError(f"{len(plan.dsids) - written} manifest documents are not in the corpus")
    if len(plan.leaves) == PINS.leaves and without_leaf:
        raise RebuildError(f"{without_leaf} corpus documents with text have no leaf")

    by_leaf: dict[int, list[str]] = {}
    by_router: dict[str, list[str]] = {}
    for leaf, title in zip(plan.leaf_of, titles, strict=True):
        by_leaf.setdefault(leaf, []).append(title)
        by_router.setdefault(plan.leaves[leaf].router, []).append(title)
    descriptions = {ROOT_NAME: TREE_DESCRIPTION}
    for router, found in by_router.items():
        descriptions[f"group-{router}"] = (
            described(found, "semantic group: ", 8) or f"{router} source documents"
        )
    for index, leaf in enumerate(plan.leaves):
        descriptions[leaf.name] = (
            described(by_leaf[index], f"{leaf.router} documents: ", 6)
            or f"semantic cluster {leaf.name}"
        )
    write_json(partial / "sizes.json", sizes)
    write_json(partial / "descriptions.json", descriptions)
    partial.replace(target)


# ---------------------------------------------------------------------------
# The rebuild
# ---------------------------------------------------------------------------


class Rebuild:
    def __init__(self, args: argparse.Namespace, out: Path, lock_fd: int) -> None:
        self.args = args
        self.out = out
        self.lock_fd = lock_fd
        self.state_path = out / STATE
        self.state: Row = {}
        self.plan: Plan
        self.gate = Gate(args.concurrency)
        self.client = StrataClient(args.base_url, token=args.token, tenant=args.tenant)
        self.db = Database(
            args.pg_host, args.pg_port, args.pg_user, args.pg_db, args.psql, args.tenant, lock_fd
        )

    @property
    def root_id(self) -> str:
        return self.state["root_id"]

    def save(self, **changes: Any) -> None:
        self.state.update(changes)
        write_json(self.state_path, self.state)

    def load_state(self) -> None:
        """Start or continue. The settings that decide what is built may not change on the way."""
        fixed = {"inputs": PINS.sha256, "limit": self.args.limit, "tenant": self.args.tenant}
        if self.state_path.is_file():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
            for key, value in fixed.items():
                if self.state[key] != value:
                    raise RebuildError(
                        f"{self.out} was started with {key} {self.state[key]!r}, not {value!r}; "
                        "use another --out"
                    )
        else:
            # The copied corpus must not reach a commit of this public repository.
            (self.out / ".gitignore").write_text("*\n", encoding="utf-8")
            self.save(**fixed, steps={})

    async def step(self, name: str, work: Callable[[], Awaitable[None]]) -> None:
        if name in self.state["steps"]:
            log(f"{name}: already done")
            return
        log(f"{name}: started")
        started = time.monotonic()
        await work()
        seconds = round(time.monotonic() - started, 1)
        finished = {"finished_at": datetime.now(UTC).isoformat(), "seconds": seconds}
        self.save(steps={**self.state["steps"], name: finished})
        log(f"{name}: done in {duration(seconds)}")

    async def run(self) -> bool:
        await self.step("inputs", self.copy_inputs)
        self.load_plan()
        await self.step("corpus", self.sort_corpus)
        await self.step("schema", self.prepare_schema)
        await self.step("tree", self.create_tree)
        await self.check_database()
        await self.step("ingest", self.ingest)
        for entry in POST_INGEST:
            await self.step(entry.name, lambda entry=entry: self.post_ingest(entry))
        if self.args.lexical_index_dir:
            await self.step("bm25", self.wait_for_lexical_index)
        await self.step("index", self.build_indexes)
        return await self.verify()

    # -- inputs and corpus --------------------------------------------------

    def _input(self, name: str) -> Path:
        return self.out / "inputs" / name

    async def copy_inputs(self) -> None:
        self.copy_saved()
        target = self._input(CORPUS + self.args.corpus.suffix)
        copy_input(self.args.corpus.expanduser(), target, PINS.sha256[CORPUS])

    def copy_saved(self) -> None:
        for name in (MANIFEST, CHECKPOINT):
            copy_input(self.args.saved.expanduser() / name, self._input(name), PINS.sha256[name])

    def load_plan(self) -> None:
        self.plan = load_plan(self._input(MANIFEST), self._input(CHECKPOINT), self.args.limit)

    async def sort_corpus(self) -> None:
        if (self.out / "corpus").is_dir():
            return
        corpus = self._input(CORPUS + self.args.corpus.suffix)
        sort_corpus(iter_corpus(corpus), self.plan, self.out / "corpus")

    def _corpus_json(self, name: str) -> Any:
        return json.loads((self.out / "corpus" / name).read_text(encoding="utf-8"))

    # -- database and tree --------------------------------------------------

    async def _stores(self) -> list[Row]:
        return await self.db.rows(
            "stores", "SELECT id, parent_id, kind, name, description, tenant FROM stores"
        )

    async def _identity(self) -> Row:
        rows = await self.db.rows(
            "database identity",
            "SELECT (SELECT system_identifier::text FROM pg_control_system()) AS cluster,"
            " oid::text AS database FROM pg_database WHERE datname = current_database()",
        )
        return rows[0]

    def _expected_stores(self) -> dict[str, str]:
        """The kind of every store of the plan, by its path (root/router/leaf)."""
        out = {ROOT_NAME: "router"}
        for leaf in self.plan.leaves:
            out[f"{ROOT_NAME}/group-{leaf.router}"] = "router"
            out[f"{ROOT_NAME}/group-{leaf.router}/{leaf.name}"] = "leaf"
        return out

    @staticmethod
    def _paths(stores: list[Row]) -> dict[str, Row]:
        by_id = {store["id"]: store for store in stores}
        out: dict[str, Row] = {}
        for store in stores:
            names = [store["name"]]
            parent = store["parent_id"]
            while parent is not None:
                names.append(by_id[parent]["name"])
                parent = by_id[parent]["parent_id"]
            out["/".join(reversed(names))] = store
        return out

    async def check_database(self) -> list[Row]:
        """The database is the one this directory claimed, and holds nothing but its stores."""
        if await self._identity() != self.state.get("database"):
            raise RebuildError(f"{self.out} belongs to another database; use an empty --out")
        stores = await self._stores()
        expected = self._expected_stores()
        foreign = [
            store["name"]
            for path, store in self._paths(stores).items()
            if store["tenant"] != self.args.tenant or expected.get(path) != store["kind"]
        ]
        if foreign:
            raise RebuildError(f"the database holds stores of someone else: {foreign[:5]}")
        if "tree" in self.state["steps"] and len(stores) != len(expected):
            raise RebuildError(
                f"the database lost stores this rebuild made ({len(stores)} of {len(expected)}); "
                "start again with an empty database and an empty --out"
            )
        return stores

    async def prepare_schema(self) -> None:
        table = await self.db.rows(
            "schema", "SELECT to_regclass('stores') IS NOT NULL AS stores_exist"
        )
        if not table[0]["stores_exist"]:
            raise RebuildError("the database has no strata schema; start the strata server on it")
        listed = await self.gate.call(self.client.list_stores)
        if listed or await self._stores():
            raise RebuildError("this store already holds data; a rebuild needs an empty database")
        self.save(database=await self._identity())
        # Noted before the first drop, and never forgotten: after a kill between the two, the
        # indexes that are already gone are only known from here.
        indexes = dict(self.state.get("indexes", {}))
        indexes.update({row["name"]: row["definition"] for row in await self._vector_indexes()})
        self.save(indexes=indexes)
        for name in indexes:
            await self.db.text("drop index", f'DROP INDEX IF EXISTS "{name}"')

    async def _vector_indexes(self) -> list[Row]:
        return await self.db.rows(
            "vector indexes",
            "SELECT c.relname AS name, t.relname AS table, m.amname AS method,"
            " i.indisvalid AND i.indisready AS valid, pg_get_indexdef(i.indexrelid) AS definition,"
            " pg_relation_size(i.indexrelid) AS bytes"
            " FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid"
            " JOIN pg_class t ON t.oid = i.indrelid JOIN pg_am m ON m.oid = c.relam"
            " WHERE m.amname IN ('hnsw', 'ivfflat')"
            " AND c.relnamespace = current_schema()::regnamespace"
            " ORDER BY c.relname",
        )

    async def create_tree(self) -> None:
        descriptions = self._corpus_json("descriptions.json")
        have = self._paths(await self.check_database())
        expected = self._expected_stores()
        ids = {path: store["id"] for path, store in have.items()}

        async def ensure(path: str) -> None:
            above, _, name = path.rpartition("/")
            description = descriptions[name]
            if path not in ids:
                parent = ids[above] if above else None
                try:
                    made = await self.gate.call(
                        lambda: self.client.create_store(
                            name, kind=expected[path], parent_id=parent, description=description
                        )
                    )
                    ids[path] = str(made["id"])
                except StrataApiError as e:
                    # Made by a request whose answer was lost.
                    if e.status != 409:
                        raise
                    ids[path] = self._paths(await self._stores())[path]["id"]
            elif have[path]["description"] != description:
                await self.gate.call(
                    lambda: self.client.update_store(ids[path], description=description)
                )

        await ensure(ROOT_NAME)
        if ids[ROOT_NAME] not in {store["id"] for store in await self._stores()}:
            raise RebuildError("the strata server and the --pg-* options name different databases")
        self.save(root_id=ids[ROOT_NAME])
        for depth, label in ((1, "routers"), (2, "leaves")):
            paths = [path for path in expected if path.count("/") == depth]
            await self.gate.each(paths, ensure, label)

    # -- ingest -------------------------------------------------------------

    def _leaf_documents(self, done: set[str]) -> Iterator[tuple[str, list[Row]]]:
        """Each leaf with the documents it still needs, in manifest order. That order decides which
        of several documents with one text gives its title and id, so it must not vary."""
        for path in sorted((self.out / "corpus").glob("shard-*.jsonl")):
            by_leaf: dict[int, list[Row]] = {}
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    position, source, title, text = json.loads(line)
                    dsid = self.plan.dsids[position]
                    if dsid not in done:
                        document = {"text": text, "source": source, "title": title}
                        row = {"position": position, "body": {**document, "source_id": dsid}}
                        by_leaf.setdefault(self.plan.leaf_of[position], []).append(row)
            for leaf in sorted(by_leaf):
                rows = sorted(by_leaf[leaf], key=lambda row: row["position"])
                yield self.plan.leaves[leaf].name, rows

    async def ingest(self) -> None:
        checkpoint = self.out / CHECKPOINT_FILE
        _drop_torn_tail(checkpoint)
        done = {row["dsid"] for row in _load_checkpoint(checkpoint)}
        sizes: list[int] = self._corpus_json("sizes.json")
        finished = sum(sizes[self.plan.position[dsid]] for dsid in done)
        log(f"ingest: {len(done)} of {len(self.plan.dsids)} documents are already in")
        progress = Progress("ingest", sum(sizes), finished)
        leaf_ids = {
            store["name"]: store["id"] for store in await self._stores() if store["kind"] == "leaf"
        }
        batch_size = self.args.batch_size
        leaves = self._leaf_documents(done)
        reading = asyncio.Lock()

        def record(rows: list[Row], outcomes: list[Row]) -> None:
            for row, outcome in zip(rows, outcomes, strict=True):
                dsid = row["body"]["source_id"]
                line = {"dsid": dsid, "document_id": outcome["id"], "status": outcome["status"]}
                fh.write(json.dumps(line) + "\n")
                done.add(dsid)
            fh.flush()
            os.fsync(fh.fileno())
            note = f"; {len(done)}/{len(self.plan.dsids)} documents, later steps not counted"
            progress.add(sum(sizes[row["position"]] for row in rows), note)

        async def one_leaf(store: str, rows: list[Row]) -> None:
            nonlocal batch_size
            while rows:
                batch: list[Row] = []
                size = 0
                for row in rows[:batch_size]:
                    size += sizes[row["position"]]
                    if batch and size > MAX_BATCH_BYTES:
                        break
                    batch.append(row)
                bodies = [row["body"] for row in batch]
                try:
                    outcomes = await self.gate.call(
                        lambda bodies=bodies: self.client.ingest_batch(store, bodies),
                        can_split=len(batch) > 1,
                    )
                except TooSlow:
                    batch_size = min(batch_size, max(1, len(batch) // 2))
                    log(f"the server ran out of time; {batch_size} documents per request from now")
                    continue
                record(batch, outcomes)
                rows = rows[len(batch) :]

        async def worker() -> None:
            # One worker per leaf: requests for the same leaf keep their order.
            while True:
                async with reading:
                    item = await asyncio.to_thread(next, leaves, None)
                if item is None:
                    return
                await one_leaf(leaf_ids[item[0]], item[1])

        with checkpoint.open("a", encoding="utf-8") as fh:
            async with asyncio.TaskGroup() as group:
                for _ in range(self.args.concurrency):
                    group.create_task(worker())
        if len(done) != len(self.plan.dsids):
            raise RebuildError(f"only {len(done)} of {len(self.plan.dsids)} documents are recorded")

    # -- after the ingest ---------------------------------------------------

    async def post_ingest(self, entry: PostIngest) -> None:
        if callable(entry.run):
            await entry.run(self)
        else:
            await self.strata(entry.name, entry.run, entry.checks[0] if entry.checks else None)
        for check in entry.checks:
            if wrong := await self.db.number(check, self.root_id):
                raise RebuildError(f"{entry.name} ended, but {check.name}: {wrong}")

    async def strata(self, name: str, command: Sequence[str], check: Check | None = None) -> None:
        values = {"root": self.root_id, "tenant": self.args.tenant}
        argv = [*shlex.split(self.args.strata), *(part.format(**values) for part in command)]
        log_path = self.out / f"{name}.log"
        with log_path.open("ab") as out:
            try:
                # The command holds our lock too: if only this script is killed, a rerun waits for
                # the command instead of starting a second one beside it.
                proc = await asyncio.create_subprocess_exec(
                    *argv, stdout=out, stderr=out, pass_fds=(self.lock_fd,)
                )
            except FileNotFoundError as e:
                raise RebuildError(f"command not found: {argv[0]}") from e
        progress = None
        while True:
            try:
                code = await asyncio.wait_for(proc.wait(), PROGRESS_EVERY_S)
                break
            except TimeoutError:
                if check is not None:
                    left = await self.db.number(check, self.root_id)
                    if progress is None:
                        progress = Progress(name, left)
                    progress.add(progress.total - left - progress.done, f"; {check.name}: {left}")
        if code:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
            raise RebuildError(f"`{shlex.join(argv)}` exited {code}; {log_path} ends with:\n{tail}")

    def _lexical_documents(self) -> int | None:
        """Documents in the server's BM25 index, from tantivy's own ``meta.json``; None without one.
        The server builds the index by itself and announces it nowhere else."""
        path = self.args.lexical_index_dir / self.args.tenant / "meta.json"
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return sum(
            segment["max_doc"] - (segment.get("deletes") or {}).get("num_deleted_docs", 0)
            for segment in meta["segments"]
        )

    async def _tenant_documents(self) -> int:
        """The index covers a tenant, not a tree."""
        rows = await self.db.rows(
            "documents of the tenant",
            "SELECT count(*) AS n FROM documents d JOIN stores s ON s.id = d.store_id"
            " WHERE s.tenant = :'tenant'",
        )
        return int(rows[0]["n"])

    async def wait_for_lexical_index(self) -> None:
        wanted = await self._tenant_documents()
        progress = Progress("bm25", wanted)
        last_change = time.monotonic()
        while (found := self._lexical_documents()) != wanted:
            if (found or 0) != progress.done:
                last_change = time.monotonic()
            progress.add((found or 0) - progress.done)
            if time.monotonic() - last_change > GIVE_UP_S:
                raise RebuildError(
                    f"the BM25 index holds {found} of {wanted} documents and does not change; is "
                    "the server running with STRATA_LEXICAL_INDEX_DIR set to this directory?"
                )
            await asyncio.sleep(POLL_S)

    async def build_indexes(self) -> None:
        valid = {row["name"]: row["valid"] for row in await self._vector_indexes()}
        for name, definition in self.state["indexes"].items():
            if valid.get(name):
                continue
            if name in valid:
                await self.db.text("drop index", f'DROP INDEX IF EXISTS "{name}"')
            log(f"index: building {name}; this gives no progress")
            await self.db.text("create index", definition)
        await self.strata("ensure-indexes", ("ensure-indexes",))
        await self.db.text("analyze", "ANALYZE")

    # -- verify -------------------------------------------------------------

    async def verify(self) -> bool:
        """Compare the store with the inputs. Reads only."""
        log("verify: started")
        results: list[Row] = []

        def report(name: str, expected: Any, actual: Any, *, ok: bool, **more: Any) -> None:
            status = "ok" if ok else "mismatch"
            results.append(
                {"name": name, "expected": expected, "actual": actual, "status": status, **more}
            )
            log(f"verify: {status}: {name}: {actual}")

        def not_checked(name: str, reason: str, actual: Any = None) -> None:
            results.append(
                {"name": name, "actual": actual, "status": "not_checked", "reason": reason}
            )
            log(f"verify: NOT CHECKED: {name}: {reason}")

        stores = await self._stores()
        root = next(
            (
                store["id"]
                for path, store in self._paths(stores).items()
                if path == ROOT_NAME and store["tenant"] == self.args.tenant
            ),
            None,
        )
        if root is None:
            raise RebuildError(f"tenant {self.args.tenant} has no root store {ROOT_NAME!r}")
        self._verify_tree(stores, report, not_checked)
        await self._verify_documents(root, report)

        chunks = await self.db.number(
            Check("chunks", "SELECT count(*) AS n FROM chunks c JOIN tree t ON t.id = c.store_id"),
            root,
        )
        if self.args.limit:
            not_checked("chunks", "the inputs record only the whole store's number", chunks)
        else:
            report("chunks", PINS.chunks, chunks, ok=chunks == PINS.chunks)
        for check in (*CORE_CHECKS, *(check for entry in POST_INGEST for check in entry.checks)):
            wrong = await self.db.number(check, root)
            report(check.name, 0, wrong, ok=wrong == 0)
        if self.args.lexical_index_dir:
            wanted, found = await self._tenant_documents(), self._lexical_documents()
            report("documents in the BM25 index", wanted, found, ok=found == wanted)
        else:
            not_checked("documents in the BM25 index", "no --lexical-index-dir given")

        indexes = await self._vector_indexes()
        self._verify_indexes(indexes, report)
        await self._verify_vectors(root, report)
        await self._verify_recall(indexes, report)

        matches = all(result["status"] != "mismatch" for result in results)
        verdict = {
            "finished_at": datetime.now(UTC).isoformat(),
            "matches": matches,
            "limit": self.args.limit,
            "root_id": root,
            "checks": results,
            "facts": await self._facts(root, indexes),
        }
        write_json(self.out / "verify.json", verdict)
        log(f"verify: the store {'matches' if matches else 'DOES NOT MATCH'}; see verify.json")
        return matches

    def _verify_tree(
        self,
        stores: list[Row],
        report: Callable[..., None],
        not_checked: Callable[..., None],
    ) -> None:
        own = [store for store in stores if store["tenant"] == self.args.tenant]
        # Only the tree under our root: an existing database may hold others.
        found = {
            path: store
            for path, store in self._paths(own).items()
            if path == ROOT_NAME or path.startswith(f"{ROOT_NAME}/")
        }
        expected = self._expected_stores()
        kinds = {path: store["kind"] for path, store in found.items()}
        differences = sorted(
            path for path in expected.keys() | kinds.keys() if expected.get(path) != kinds.get(path)
        )
        report(
            "stores of the manifest",
            len(expected),
            len(found),
            ok=not differences,
            differences=len(differences),
            examples=differences[:MAX_EXAMPLES],
        )
        if not (self.out / "corpus").is_dir():
            not_checked("store descriptions", "needs the corpus, which only `run` reads")
            return
        descriptions = self._corpus_json("descriptions.json")
        wrong = [
            path
            for path, store in found.items()
            if store["description"] != descriptions.get(path.rpartition("/")[2])
        ]
        report(
            "stores with another description",
            0,
            len(wrong),
            ok=not wrong,
            examples=sorted(wrong)[:MAX_EXAMPLES],
        )

    async def _verify_documents(self, root: str, report: Callable[..., None]) -> None:
        rows = await self.db.rows(
            "documents",
            "SELECT d.source_id, s.name AS leaf FROM documents d JOIN tree t ON t.id = d.store_id"
            " JOIN stores s ON s.id = d.store_id",
            root=root,
        )
        expected = self.plan.documents_per_leaf()
        report("documents", expected.total(), len(rows), ok=len(rows) == expected.total())
        actual = Counter(row["leaf"] for row in rows)
        wrong = sorted(
            leaf for leaf in expected.keys() | actual.keys() if expected[leaf] != actual[leaf]
        )
        report(
            "leaves with another number of documents",
            0,
            len(wrong),
            ok=not wrong,
            examples=wrong[:MAX_EXAMPLES],
        )
        # Which of several ids with one text a document carries depends on who came first, so the
        # comparison is by the group of ids that shared a document in the original store.
        want = {
            (self.plan.leaves[leaf].name, self.plan.group_of[dsid])
            for dsid, leaf in zip(self.plan.dsids, self.plan.leaf_of, strict=True)
        }
        have = Counter((row["leaf"], self.plan.group_of.get(row["source_id"])) for row in rows)
        missing = want - have.keys()
        surplus = sum(count - (key in want) for key, count in have.items())
        report(
            "documents missing, misplaced or doubled",
            0,
            len(missing) + surplus,
            ok=not missing and not surplus,
        )

    def _verify_indexes(self, indexes: list[Row], report: Callable[..., None]) -> None:
        broken = [index["name"] for index in indexes if not index["valid"]]
        report("invalid vector indexes", [], broken, ok=not broken)
        for table, column in HNSW_COLUMNS:
            names = [
                index["name"]
                for index in indexes
                if index["valid"]
                and index["method"] == "hnsw"
                and index["table"] == table
                and re.search(rf"\b{column}\b", index["definition"].partition(" USING ")[2])
            ]
            report(f"HNSW index on {table}.{column}", "one or more", names, ok=bool(names))

    async def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        """The request the server itself makes (src/clients/embed.rs)."""
        headers = {"Authorization": f"Bearer {self.args.embed_key}"} if self.args.embed_key else {}
        url = f"{self.args.embed_url.rstrip('/')}/embeddings"
        out: list[list[float]] = []
        async with httpx.AsyncClient(timeout=120.0, headers=headers) as http:

            async def post(batch: list[str]) -> Any:
                body = {"model": self.args.embed_model, "input": batch, "dimensions": 1024}
                body |= {"encoding_format": "float", "input_type": input_type}
                response = await http.post(url, json=body)
                response.raise_for_status()
                return response.json()["data"]

            for start in range(0, len(texts), EMBED_BATCH):
                batch = texts[start : start + EMBED_BATCH]
                data = await self.gate.call(lambda batch=batch: post(batch))
                if len(data) != len(batch):
                    raise RebuildError(f"{len(data)} embeddings for {len(batch)} texts")
                out += [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]
        return out

    async def _verify_vectors(self, root: str, report: Callable[..., None]) -> None:
        rows = await self.db.rows(
            "chunk sample",
            "SELECT c.id, c.text, c.embedding::text AS embedding FROM chunks c"
            f" JOIN tree t ON t.id = c.store_id ORDER BY md5(c.id::text) LIMIT {VECTOR_SAMPLE}",
            root=root,
        )
        fresh = await self._embed([row["text"] for row in rows], "document")
        cosines = [
            cosine(json.loads(row["embedding"]), vector)
            for row, vector in zip(rows, fresh, strict=True)
        ]
        good = sum(value >= MIN_COSINE for value in cosines)
        report(
            f"sampled chunks whose fresh embedding agrees (cosine {MIN_COSINE} or more)",
            len(rows),
            good,
            ok=bool(rows) and good == len(rows),
            lowest=min(cosines, default=None),
        )

    async def _verify_recall(self, indexes: list[Row], report: Callable[..., None]) -> None:
        questions = [question.question for question in load_questions(QUESTIONS_FILE)]
        questions = questions[:: max(1, len(questions) // RECALL_QUESTIONS)][:RECALL_QUESTIONS]
        vectors = [json.dumps(vector) for vector in await self._embed(questions, "query")]
        indexed = {
            "enable_seqscan": "off",
            "hnsw.iterative_scan": "relaxed_order",
            "hnsw.ef_search": "400",
            "hnsw.max_scan_tuples": "200000",
            "hnsw.scan_mem_multiplier": "4",
        }
        names = [index["name"] for index in indexes if index["table"] == RECALL_TABLE]
        plan = await self.db.text(
            "recall plan",
            f"EXPLAIN {RECALL_SQL.format(vector=vectors[0], k=50)}",
            settings=indexed,
        )
        used = [name for name in names if name in plan]
        report("vector index the search uses", "one", used, ok=len(used) == 1)

        found: dict[int, list[float]] = {k: [] for k in RECALL_FLOORS}
        progress = Progress("verify: recall", len(vectors))
        for vector in vectors:
            exact = await self.db.rows(
                "recall exact",
                RECALL_SQL.format(vector=vector, k=max(RECALL_FLOORS)),
                settings={"enable_indexscan": "off"},
            )
            for k in RECALL_FLOORS:
                near = await self.db.rows(
                    "recall indexed", RECALL_SQL.format(vector=vector, k=k), settings=indexed
                )
                found[k].append(recall([r["d"] for r in exact[:k]], [r["d"] for r in near]))
            progress.add(1)
        for k, floor in RECALL_FLOORS.items():
            mean = sum(found[k]) / len(found[k])
            report(
                f"recall of the vector index at {k}",
                f"{floor} or more",
                round(mean, 4),
                ok=mean >= floor,
                questions=len(vectors),
                lowest=min(found[k]),
            )

    async def _facts(self, root: str, indexes: list[Row]) -> Row:
        rows = await self.db.rows(
            "facts",
            "SELECT current_setting('server_version') AS postgres,"
            " (SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector,"
            " (SELECT max(version) FROM _sqlx_migrations) AS migration,"
            " (SELECT array_agg(DISTINCT s.embed_model) FROM stores s JOIN tree t ON t.id = s.id)"
            " AS embed_models",
            root=root,
        )
        return {**rows[0], "vector_indexes": indexes, "inputs": PINS.sha256}


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    norm = math.sqrt(math.sumprod(a, a) * math.sumprod(b, b))
    return math.sumprod(a, b) / norm if norm else 0.0


def recall(exact: list[float], near: list[float]) -> float:
    """The share of the true nearest rows that were found, by distance: equal texts in different
    leaves have equal distances, and either one is a right answer."""
    if not exact:
        return 0.0
    farthest = exact[-1] + 1e-6
    return min(sum(d <= farthest for d in near), len(exact)) / len(exact)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    env = os.environ.get
    ap = argparse.ArgumentParser(description="Rebuild or verify the EnterpriseRAG-Bench store")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True, help="this rebuild's own directory")
    common.add_argument(
        "--saved", type=Path, required=True, help=f"directory with {MANIFEST} and {CHECKPOINT}"
    )
    common.add_argument(
        "--limit", type=int, default=0, help="only the first N leaves of the manifest (0 = all)"
    )
    common.add_argument("--base-url", default="http://127.0.0.1:8092")
    common.add_argument("--tenant", default=env("STRATA_TENANT_ID"), help="$STRATA_TENANT_ID")
    common.add_argument("--embed-url", required=True, help="embeddings base URL, ending in /v1")
    common.add_argument("--embed-model", default="BAAI/bge-m3")
    common.add_argument(
        "--concurrency", type=int, default=4, help="requests at a time towards the embedding host"
    )
    common.add_argument(
        "--lexical-index-dir",
        type=Path,
        help="the server's STRATA_LEXICAL_INDEX_DIR as seen from here; without it the BM25 index "
        "is neither awaited nor checked",
    )
    common.add_argument("--pg-host", default=env("PGHOST", "127.0.0.1"))
    common.add_argument("--pg-port", type=int, default=int(env("PGPORT", "15432")))
    common.add_argument("--pg-user", default=env("PGUSER", "postgres"))
    common.add_argument("--pg-db", default=env("PGDATABASE", "postgres"))
    common.add_argument("--psql", default="psql")
    commands = ap.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", parents=[common], help="build, or go on building")
    run.add_argument("--corpus", type=Path, required=True, help="data/documents/test.parquet")
    run.add_argument(
        "--strata", default="strata", help="the strata command, with the server's environment"
    )
    run.add_argument("--batch-size", type=int, default=16, help="documents per request")
    commands.add_parser("verify", parents=[common], help="check a store; changes nothing in it")
    args = ap.parse_args(argv)
    # Never on the command line, where every user of the machine can read them.
    args.token = env("STRATA_API_TOKEN")
    args.embed_key = env("STRATA_EMBED_API_KEY")
    if not args.tenant:
        ap.error("--tenant or $STRATA_TENANT_ID is required")
    try:
        args.tenant = str(uuid.UUID(args.tenant))
    except ValueError:
        ap.error(f"--tenant {args.tenant} is not a uuid")
    if args.concurrency < 1 or args.limit < 0:
        ap.error("--concurrency must be 1 or more and --limit 0 or more")
    if args.command == "run" and not 1 <= args.batch_size <= 128:
        ap.error("--batch-size must be 1..128")
    return args


async def execute(args: argparse.Namespace, out: Path, lock_fd: int) -> bool:
    rebuild = Rebuild(args, out, lock_fd)
    rebuild.load_state()
    async with rebuild.client:
        if args.command == "run":
            return await rebuild.run()
        rebuild.copy_saved()
        rebuild.load_plan()
        return await rebuild.verify()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        inputs = [args.saved / MANIFEST]
        if args.command == "run":
            inputs.append(args.corpus)
        out = check_output_dir(args.out, inputs)
        out.mkdir(parents=True, exist_ok=True)
        with (out / LOCK).open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RebuildError(
                    f"another rebuild, or a command it started, is still working in {out}"
                ) from None
            return 0 if asyncio.run(execute(args, out, lock.fileno())) else 1
    except* (RebuildError, CorpusError, StrataApiError, OSError, httpx.HTTPError) as group:
        error: BaseException = group
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        log(f"stopped: {error}")
    except* KeyboardInterrupt:
        log("interrupted; the same command goes on from here")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
