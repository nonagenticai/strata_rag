"""``run.py --dry-run``: rehearse a benchmark command before it gets the real window.

The command's own arguments run against a small fake strata on this machine, with invented
documents, a few of the selected questions and a temporary output directory. Four rehearsals:

* a clean run, and ``funnel_report.py`` on what it saved;
* an interruption: the run is killed (SIGKILL) between two answers, its last lines are torn as a
  crash would leave them, and ``--resume --reuse-store`` finishes it;
* a server restart in the middle of the questions;
* a server that sends none of the optional fields, the trace included.

Nothing here reaches the real server, a model or the bench database, so three things stay
unrehearsed, and the output says so: the scorer, ``--snapshot-out`` and reading the real corpus.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import multiprocessing
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import funnel_report
import paired
import run
from corpus import CorpusError, Document, resolve_corpus_paths
from questions import Question, load_questions
from score import ScoreError, validate_erb_repo
from trace_store import load_traces

QUESTIONS = 12
OPTIONAL_FIELDS = ("trace", "documents", "timings_ms", "routing", "citations", "strategy")
RESTART_S = 0.5


class FakeStrata:
    """The few endpoints ``run.py`` calls. Its state outlives a restart, as a database would."""

    def __init__(self, questions: list[Question], *, omit: tuple[str, ...] = ()) -> None:
        self.gold = {q.question: q.expected_doc_ids for q in questions}
        self.omit = omit
        self.stores: dict[str, dict[str, Any]] = {}
        self.documents: dict[str, str] = {}
        self.posted: Counter[str] = Counter()
        self.asked: Counter[str] = Counter()
        self.unexpected: list[str] = []
        self.lock = threading.Lock()
        # Asks from the n-th on wait here, so a run can be killed at a known point.
        self.hold_from: int | None = None
        self.release = threading.Event()
        self.restart_at: int | None = None
        self.port = 0
        self._start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _start(self) -> None:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _serve(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else {}
                reply = fake.handle(self.command, self.path.partition("?")[0], body)
                if reply is None:  # the server went down under this request
                    self.close_connection = True
                    return
                status, payload = reply
                data = json.dumps(payload).encode() if status != 204 else b""
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PATCH = do_DELETE = _serve

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request: Any, client_address: Any) -> None:
                pass  # a killed client leaves a broken pipe

        self.server = Server(("127.0.0.1", self.port), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _restart(self) -> None:
        self.stop()
        time.sleep(RESTART_S)
        self._start()

    def handle(self, method: str, path: str, body: dict[str, Any]) -> tuple[int, Any] | None:
        parts = path.strip("/").split("/")
        if path == "/health":
            return 200, {"status": "ok"}
        if path in ("/api/ask", "/api/query"):
            return self._ask(body, generate=path == "/api/ask")
        with self.lock:
            if path == "/api/stores" and method == "GET":
                return 200, {"stores": list(self.stores.values())}
            if path == "/api/stores" and method == "POST":
                store = {"id": str(uuid.uuid4()), **body}
                self.stores[store["id"]] = store
                return 201, store
            if parts[:2] == ["api", "stores"] and len(parts) == 3:
                if method == "DELETE":
                    self.stores.clear()
                    return 204, None
                return 200, {"id": parts[2]}
            if path.endswith("/documents"):
                return 201, self._ingest(body)
            if path.endswith("/documents/batch"):
                return 201, {"documents": [self._ingest(doc) for doc in body["documents"]]}
        self.unexpected.append(f"{method} {path}")
        return 404, {"error": {"code": "not_found", "message": path}}

    def _ingest(self, doc: dict[str, Any]) -> dict[str, Any]:
        dsid = doc["source_id"]
        self.posted[dsid] += 1
        status = "existing" if dsid in self.documents else "created"
        document_id = self.documents.setdefault(dsid, str(uuid.uuid4()))
        return {"status": status, "id": document_id, "source_id": dsid}

    def _ask(self, body: dict[str, Any], *, generate: bool) -> tuple[int, Any] | None:
        with self.lock:
            question = body["query"]
            self.asked[question] += 1
            n = self.asked.total()
            restart = n == self.restart_at
        if restart:
            threading.Thread(target=self._restart, daemon=True).start()
            return None
        if self.hold_from is not None and n >= self.hold_from:
            self.release.wait(30)
        return 200, self._answer(question, body, generate=generate)

    def _answer(self, question: str, body: dict[str, Any], *, generate: bool) -> dict[str, Any]:
        gold = [self.documents[d] for d in self.gold[question] if d in self.documents]
        # Two others above the gold documents: some gold is then past a small --top-k, as in life.
        others = [d for d in self.documents.values() if d not in gold][:2]
        dsids = {document_id: dsid for dsid, document_id in self.documents.items()}
        found = [*others, *gold]
        final = found[: body["top_k"]]
        chunk = {d: str(uuid.uuid5(uuid.UUID(d), "chunk")) for d in found}
        places = list(range(len(found)))
        reply: dict[str, Any] = {
            "results": [
                {"chunk_id": chunk[d], "document_id": d, "source_id": dsids[d], "ord": 0}
                for d in final
            ],
            "routing": {"leaves": [], "laya_consulted": False},
            "timings_ms": {"embed": 1, "route": 0, "search": 2, "rerank": 3, "total": 6},
        }
        if generate:
            reply |= {
                "answer": "Rehearsal answer [1].",
                "citations": [chunk[d] for d in final if d in gold],
                "documents": [
                    {"number": i, "document_id": d, "chunk_ids": [chunk[d]]}
                    for i, d in enumerate(final, 1)
                ],
                "strategy": body.get("strategy") or "single",
            }
            reply["timings_ms"]["generate"] = 4
        if body.get("trace"):
            # The shape of QueryTrace in src/funnel/trace.rs.
            reply["trace"] = {
                "version": 1,
                "intent": "single",
                "rewrites": [],
                "parts": [],
                "documents": found,
                "signals": [
                    {
                        "signal": "chunk",
                        "variant": 0,
                        "found": len(found),
                        "documents": places,
                        "scores": [0.5] * len(found),
                    }
                ],
                "candidates": places,
                "passages": [
                    {"document": i, "chunk": chunk[d], "start": 0, "end": 9, "score": 0.5}
                    for i, d in enumerate(found)
                ],
                "scored": [
                    {"document": i, "chunk": chunk[d], "score": 0.5, "fused": 0.5}
                    for i, d in enumerate(found)
                ],
                "judged": {
                    "shown": places,
                    "verdicts": ["full" if i < len(final) else "none" for i in places],
                    "kept": places[: len(final)],
                },
                "prompt": [
                    {"document": i, "placement": "whole", "chars": 9} for i in range(len(final))
                ],
                "degraded": [],
                "replies": [],
                "budget_ms": 90000,
                "skipped": [],
                "times": [{"step": "candidates", "us": 2000}, {"step": "answer", "us": 4000}],
                "total_us": 6000,
            }
        for name in self.omit:
            reply.pop(name, None)
        return reply


def _pick(args: argparse.Namespace) -> list[Question]:
    """A few of the questions the command selects, one type after the other."""
    selected = run.select_questions(args, load_questions(args.data))
    by_type: dict[str, list[Question]] = {}
    for q in selected:
        by_type.setdefault(q.question_type, []).append(q)
    picked: list[Question] = []
    while len(picked) < min(QUESTIONS, len(selected)):
        for queue in by_type.values():
            if queue and len(picked) < QUESTIONS:
                picked.append(queue.pop(0))
    return picked


def _rehearsal_args(args: argparse.Namespace, out: Path, picked: list[Question]) -> Any:
    ids = out.parent / "ids.json"
    ids.write_text(json.dumps([q.question_id for q in picked]), encoding="utf-8")
    changed = copy.copy(args)
    changed.out = out
    changed.token = "rehearsal"
    changed.ids, changed.limit = [ids], 0
    changed.no_score, changed.snapshot_out = True, None
    changed.ingest_only = changed.resume = changed.reuse_store = False
    changed.keep_store = False
    # The real waits are 5 s and up; only their number is the command's.
    changed.retry_backoff_s = (RESTART_S, 2 * RESTART_S, 4 * RESTART_S)
    return changed


def _documents(args: argparse.Namespace, picked: list[Question]) -> list[Document]:
    """Invented text under the ids of the picked questions' documents and a few others'.

    Real ids, because a leaf manifest only places documents it knows.
    """
    dsids = [d for q in picked for d in q.expected_doc_ids]
    others = [d for q in load_questions(args.data) for d in q.expected_doc_ids if d not in dsids]
    unique = dict.fromkeys([*others[:5], *dsids])
    return [
        Document(dsid=d, source_type="slack", title=f"Rehearsal {i}", text=f"Rehearsal text {i}.")
        for i, d in enumerate(unique)
    ]


def _rows(out: Path) -> list[dict[str, Any]]:
    path = out / "results.jsonl"
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    return [json.loads(line) for line in lines]


def _complete(out: Path, picked: list[Question], problems: list[str], *, traced: bool) -> None:
    """Every question has one clean row, one answer and one saved trace."""
    wanted = sorted(q.question_id for q in picked)
    rows = _rows(out)
    answers = paired.load_ids(out / "answers.jsonl")
    traces = load_traces(out)
    for name, ids in (
        ("results.jsonl", [row["question_id"] for row in rows]),
        ("answers.jsonl", answers),
        ("traces", list(traces)),
    ):
        if sorted(ids) != wanted:
            problems.append(f"{name} has {len(ids)} rows for {len(wanted)} questions")
    problems.extend(f"{r['question_id']}: {r['error']}" for r in rows if "error" in r)
    if any((row["trace"] is not None) != traced for row in traces.values()):
        problems.append(f"traces should {'' if traced else 'not '}carry the server's stages")


def _reported(argv: list[str], problems: list[str]) -> str:
    text = io.StringIO()
    with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
        code = funnel_report.main(argv)
    if code != 0:
        problems.append(f"funnel_report.py {' '.join(argv)} failed: {text.getvalue().strip()}")
    return text.getvalue()


Rehearsal = tuple[argparse.Namespace, list[Question], list[Document]]


def clean_run(rehearsal: Rehearsal, problems: list[str]) -> None:
    args, picked, documents = rehearsal
    fake = FakeStrata(picked)
    args.base_url = fake.url
    try:
        if run.execute(args, documents) != 0:
            problems.append("the run failed")
    finally:
        fake.stop()
    _complete(args.out, picked, problems, traced=True)
    if fake.stores:
        problems.append("the store was not deleted")
    problems.extend(f"the harness called {call}" for call in fake.unexpected)
    known = {d.dsid for d in documents}
    for row in load_traces(args.out).values():
        if any(d in known and not ids for d, ids in row["gold_documents"].items()):
            problems.append(f"{row['question_id']}: a gold document has no document id")
    _reported([str(args.out)], problems)


def interrupted_run(rehearsal: Rehearsal, problems: list[str]) -> None:
    args, picked, documents = rehearsal
    fake = FakeStrata(picked)
    args.base_url = fake.url
    answered = max(1, len(picked) // 2)
    fake.hold_from = answered + 1
    try:
        child = multiprocessing.get_context("spawn").Process(
            target=run.execute, args=(args, documents)
        )
        child.start()
        deadline = time.monotonic() + 60
        while len(_rows(args.out)) < answered and child.is_alive():
            if time.monotonic() > deadline:
                problems.append("the run did not get to its first answers in 60 s")
                break
            time.sleep(0.02)
        child.kill()
        child.join()
        fake.release.set()
        fake.hold_from = None

        done = {row["question_id"] for row in _rows(args.out)}
        if not done:
            problems.append("nothing was saved before the interruption")
        for name in ("results.jsonl", "answers.jsonl", run.CHECKPOINT_FILE):
            with (args.out / name).open("a", encoding="utf-8") as fh:
                fh.write('{"question_id": "qst_')
        fake.asked.clear()
        fake.posted.clear()
        args.resume = args.reuse_store = True
        if run.execute(args, documents) != 0:
            problems.append("the resumed run failed")
        repeated = [
            q.question_id for q in picked if q.question_id in done and fake.asked[q.question]
        ]
        if repeated:
            problems.append(f"asked again after the resume: {', '.join(repeated)}")
        if fake.posted:
            problems.append(f"{len(fake.posted)} documents were ingested again after the resume")
    finally:
        fake.stop()
    _complete(args.out, picked, problems, traced=True)


def restarted_server(rehearsal: Rehearsal, problems: list[str]) -> None:
    args, picked, documents = rehearsal
    fake = FakeStrata(picked)
    args.base_url = fake.url
    fake.restart_at = max(1, len(picked) // 2)
    try:
        if run.execute(args, documents) != 0:
            problems.append("the run failed")
    finally:
        fake.stop()
    _complete(args.out, picked, problems, traced=True)
    if all(row.get("attempts") == 1 for row in _rows(args.out)):
        problems.append("no question was tried again, so the restart was not rehearsed")


def missing_fields(rehearsal: Rehearsal, problems: list[str]) -> None:
    args, picked, documents = rehearsal
    fake = FakeStrata(picked, omit=OPTIONAL_FIELDS)
    args.base_url = fake.url
    try:
        if run.execute(args, documents) != 0:
            problems.append("the run failed")
    finally:
        fake.stop()
    _complete(args.out, picked, problems, traced=False)
    # A run without traces must still compare with one that has them.
    _reported([str(args.out), "--baseline", str(args.out.parent.parent / "0" / "out")], problems)


REHEARSALS: tuple[tuple[str, Callable[[Rehearsal, list[str]], None]], ...] = (
    ("clean run", clean_run),
    ("interruption and resume", interrupted_run),
    ("server restart", restarted_server),
    ("missing fields", missing_fields),
)


def _inputs(args: argparse.Namespace, problems: list[str]) -> None:
    """The parts of the real command that can be checked without running it."""
    try:
        resolve_corpus_paths(args.corpus)
    except CorpusError as e:
        problems.append(str(e))
    if not args.no_score:
        try:
            validate_erb_repo(args.erb_repo)
        except ScoreError as e:
            problems.append(str(e))
    if (
        args.reuse_store
        and args.ingest == "corpus"
        and not (args.resume and (args.out / run.CHECKPOINT_FILE).is_file())
    ):
        problems.append(
            f"--reuse-store without --resume and {args.out / run.CHECKPOINT_FILE}: every document "
            "of the corpus would be sent again"
        )


def rehearse(args: argparse.Namespace) -> int:
    failed = False

    def verdict(name: str, problems: list[str]) -> None:
        nonlocal failed
        failed |= bool(problems)
        print(f"{'FAIL' if problems else 'ok  '}  {name}")
        for problem in problems:
            print(f"        {problem}")

    problems: list[str] = []
    _inputs(args, problems)
    verdict("inputs of the real command", problems)

    picked = _pick(args)
    documents = _documents(args, picked)
    with tempfile.TemporaryDirectory(prefix="erb-dry-run-") as tmp:
        for i, (name, rehearsal) in enumerate(REHEARSALS):
            out = Path(tmp) / str(i) / "out"
            out.parent.mkdir()
            problems = []
            try:
                rehearsal((_rehearsal_args(args, out, picked), picked, documents), problems)
            except Exception as e:  # a crash of the harness is a finding of the rehearsal
                problems.append(f"{type(e).__name__}: {e}")
            verdict(name, problems)
    print("not rehearsed: the ERB scorer, --snapshot-out, reading the real corpus")
    return 1 if failed else 0
