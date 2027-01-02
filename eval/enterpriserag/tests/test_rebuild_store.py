"""``rebuild_store.py`` against a small fake server that kills it. Every document is invented."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import signal
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import rebuild_store
from rebuild_store import PostIngest, RebuildError

HERE = Path(__file__).resolve().parent.parent
TENANT = "00000000-0000-7000-8000-00000000abcd"
LEAVES = 12
PER_LEAF = 16
INDEXES = {
    "chunks_embedding_hnsw": ("chunks", "embedding vector_cosine_ops"),
    "documents_title_embedding_hnsw": ("documents", "title_embedding vector_cosine_ops"),
    "documents_profile_embedding_hnsw": ("documents", "profile_embedding halfvec_cosine_ops"),
}


def definition(name: str) -> str:
    table, column = INDEXES[name]
    return f"CREATE INDEX {name} ON public.{table} USING hnsw ({column})"


def vector_of(text: str) -> list[float]:
    return [byte - 127.5 for byte in hashlib.sha256(text.encode()).digest()]


class Fake:
    """strata, its database, its command line and the embedding host, in one process.

    ``psql`` and ``strata`` are two-line scripts that send their input here.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.stores: dict[str, dict[str, Any]] = {}
        self.documents: dict[tuple[str, str], dict[str, Any]] = {}
        self.summaries: set[str] = set()
        self.jobs: list[dict[str, Any]] = []
        self.indexes = {name: definition(name) for name in INDEXES}
        self.cluster = "7001"
        self.commands: list[str] = []
        self.requests: list[str] = []
        self.posted: Counter[str] = Counter()
        self.busy = 0
        self.max_batch = 128
        self.graph_deaths = 0
        self.in_flight = self.most_in_flight = 0
        self.lexical_dir: Path | None = None
        # Kill this process at its n-th request, before or after the request did its work.
        self.victim: subprocess.Popen[bytes] | None = None
        self.countdown = 0
        self.hold_command = threading.Event()
        self.hold_command.set()
        self.command_started = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _serve(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
                status, data = fake.answer(self.command, self.path, body)
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PATCH = _serve

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request: Any, client_address: Any) -> None:
                pass  # the killed client's broken pipe

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def answer(self, method: str, path: str, body: str) -> tuple[int, bytes]:
        with self.lock:
            self.requests.append(f"{method} {path}")
            self.countdown -= 1
            kill = self.countdown == 0
            if kill and len(self.requests) % 2:
                self._kill()
                return 500, b""
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            if path == "/strata":
                self.command_started.set()
                self.hold_command.wait(20)
            elif path.endswith("/documents/batch"):
                time.sleep(0.002)
            with self.lock:
                reply = self._handle(method, path, body)
                if kill:
                    self._kill()
        finally:
            with self.lock:
                self.in_flight -= 1
        status, payload = reply
        return status, payload.encode() if isinstance(payload, str) else json.dumps(
            payload
        ).encode()

    def _kill(self) -> None:
        assert self.victim is not None
        self.victim.send_signal(signal.SIGKILL)
        self.victim.wait()

    def _handle(self, method: str, path: str, body: str) -> tuple[int, Any]:
        if path == "/psql":
            return self._psql(body)
        if path == "/strata":
            return self._command(body)
        if path == "/v1/embeddings":
            texts = json.loads(body)["input"]
            data = [{"index": i, "embedding": vector_of(t)} for i, t in enumerate(texts)]
            return 200, {"data": data[::-1]}
        if self.busy:
            self.busy -= 1
            return 503, {"error": {"code": "provider_unavailable", "message": "busy"}}
        parts = path.strip("/").split("/")
        data = json.loads(body) if body else {}
        if path == "/api/stores":
            if method == "GET":
                return 200, {"stores": list(self.stores.values())}
            return self._create_store(data)
        store = parts[2]
        if method == "PATCH":
            self.stores[store].update(data)
            return 200, self.stores[store]
        if path.endswith("/documents/batch"):
            return self._ingest(store, data["documents"])
        if path.endswith("/summaries/generate"):
            self.summaries.add(store)
            return 200, {}
        return self._graph(method, parts)

    def _create_store(self, data: dict[str, Any]) -> tuple[int, Any]:
        key = (data["parent_id"], data["name"])
        if key in {(s["parent_id"], s["name"]) for s in self.stores.values()}:
            return 409, {"error": {"code": "duplicate_name", "message": "exists"}}
        store = {**data, "id": str(uuid.uuid4()), "tenant": TENANT}
        self.stores[store["id"]] = store
        return 201, store

    def _ingest(self, store: str, documents: list[dict[str, Any]]) -> tuple[int, Any]:
        if len(documents) > self.max_batch:
            return 408, {"error": {"code": "timeout", "message": "too slow"}}
        out = []
        for doc in documents:
            self.posted[doc["source_id"]] += 1
            key = (store, doc["text"])
            status = "existing" if key in self.documents else "created"
            row = {**doc, "id": str(uuid.uuid4()), "profile": False}
            out.append({"status": status, "id": self.documents.setdefault(key, row)["id"]})
        return 200, {"documents": out}

    def _graph(self, method: str, parts: list[str]) -> tuple[int, Any]:
        if len(parts) == 4:
            total = len(self.documents)
            self.jobs.append({"id": "job-1", "state": "running", "documents_total": total})
            return 202, self.jobs[-1]
        job = self.jobs[-1]
        if parts[-1] == "resume":
            job["state"] = "running"
        elif self.graph_deaths:
            self.graph_deaths -= 1
            job["state"] = "interrupted"
        else:
            job["state"] = "done"
        return 200, {**job, "phase": "extract", "documents_done": 0}

    def _command(self, line: str) -> tuple[int, Any]:
        self.commands.append(line)
        if line.startswith("backfill-profiles"):
            for doc in self.documents.values():
                doc["profile"] = True
        return 200, "done\n"

    def _psql(self, script: str) -> tuple[int, Any]:
        name, end, sql = script.partition("/* ")[2].partition(" */ ")
        sql, terminator, _ = sql.rpartition(";\n")
        assert end and terminator, script
        if name == "drop index":
            self.indexes.pop(sql.split('"')[1], None)
            return 200, ""
        if name == "create index":
            self.indexes[sql.split()[2]] = sql
            return 200, ""
        if name == "analyze":
            return 200, ""
        if name == "recall plan":
            return 200, "Index Scan using chunks_embedding_hnsw on chunks"
        rows = self._rows(name)
        if isinstance(rows, int):
            rows = [{"n": rows}]
        return 200, "".join(json.dumps(row) + "\n" for row in rows)

    def _rows(self, name: str) -> list[dict[str, Any]] | int:
        leaf = {store["id"]: store["name"] for store in self.stores.values()}
        docs = [{**doc, "leaf": leaf[store]} for (store, _), doc in self.documents.items()]
        distances = [{"d": i / 100} for i in range(5)]
        answers: dict[str, Callable[[], list[dict[str, Any]] | int]] = {
            "schema": lambda: [{"stores_exist": True}],
            "stores": lambda: list(self.stores.values()),
            "database identity": lambda: [{"cluster": self.cluster, "database": "5"}],
            "vector indexes": lambda: [
                {
                    "name": index,
                    "table": INDEXES[index][0],
                    "method": "hnsw",
                    "valid": True,
                    "definition": text,
                    "bytes": 1,
                }
                for index, text in self.indexes.items()
            ],
            "documents": lambda: docs,
            "documents of the tenant": lambda: len(docs),
            "chunks": lambda: 2 * len(docs),
            "documents without a title vector": lambda: 0,
            "documents without a profile vector": lambda: sum(not d["profile"] for d in docs),
            "stores to summarise": lambda: [{"id": s} for s in self.stores.keys() - self.summaries],
            "stores without a summary": lambda: len(self.stores.keys() - self.summaries),
            "graph job": lambda: self.jobs[-1:],
            "documents outside the entity graph": lambda: abs(
                len(docs) - sum(j["documents_total"] for j in self.jobs if j["state"] == "done")
            ),
            "documents without chunks": lambda: 0,
            "leaves whose chunk count is wrong": lambda: 0,
            "embedding models beyond the first": lambda: 0,
            "chunk sample": lambda: [
                {"id": d["id"], "text": d["text"], "embedding": json.dumps(vector_of(d["text"]))}
                for d in docs[:5]
            ],
            "recall exact": lambda: distances,
            "recall indexed": lambda: distances,
            "facts": lambda: [{"postgres": "19"}],
            "chunks without a compact vector": lambda: (
                0 if "backfill-chunk-vectors" in self.commands else 7
            ),
            "compact vectors not marked complete": lambda: (
                0 if "backfill-chunk-vectors" in self.commands else 1
            ),
            "rows the lead wants": lambda: 0 if "backfill-new" in self.commands else 7,
        }
        return answers[name]()

    def contents(self) -> dict[str, Any]:
        """What a rebuild leaves behind, without the ids the server drew."""
        name = {store["id"]: store["name"] for store in self.stores.values()}
        return {
            "stores": sorted(
                (s["name"], s["kind"], name.get(s["parent_id"]), s["description"])
                for s in self.stores.values()
            ),
            "documents": sorted(
                (name[store], doc["source_id"], doc["title"], doc["source"], text, doc["profile"])
                for (store, text), doc in self.documents.items()
            ),
            "summaries": sorted(name[store] for store in self.summaries),
            "graph": [job["state"] for job in self.jobs],
            "indexes": self.indexes,
        }


@pytest.fixture
def fake() -> Iterator[Fake]:
    server = Fake()
    yield server
    server.server.shutdown()
    server.server.server_close()


class Bench:
    """An invented corpus with the peculiarities of the real one, and the commands to use it."""

    def __init__(self, tmp: Path, fake: Fake) -> None:
        self.tmp, self.fake = tmp, fake
        self.saved = tmp / "saved"
        self.saved.mkdir()
        self.corpus = tmp / "download" / "corpus.zip"
        self.corpus.parent.mkdir()
        self.out = tmp / "out"
        manifest: list[dict[str, str]] = []
        checkpoint: list[dict[str, str]] = []
        entries: list[tuple[str, str]] = []
        for i in range(LEAVES * PER_LEAF):
            leaf = i % LEAVES
            dsid = f"dsid_{i:04d}"
            # Two ids in each of the first three leaves carry one text.
            same_as = i - LEAVES if leaf < 3 and i // LEAVES == 1 else i
            text = f"Invented note {same_as}. " + "The kettle is on the second shelf. " * 3
            entries.append((f"{dsid}__slack_{i}.txt", f"Kettle report {i}\n\n{text}"))
            manifest.append({"dsid": dsid, "router": f"g{leaf % 3}", "leaf": f"leaf-{leaf:02d}"})
            checkpoint.append({"dsid": dsid, "document_id": f"old-{same_as}", "status": "existing"})
        rows = [*entries, ("dsid_0005__slack_again.txt", "Again\n\nAn id used a second time.")]
        rows.append(("dsid_empty__slack_x.txt", "Nothing\n\n \n"))
        with zipfile.ZipFile(self.corpus, "w") as archive:
            # Not in manifest order, like the real corpus.
            for name, text in reversed(rows):
                archive.writestr(name, text)
        for name, lines in (
            (rebuild_store.MANIFEST, manifest),
            (rebuild_store.CHECKPOINT, checkpoint),
        ):
            with gzip.open(self.saved / name, "wt", encoding="utf-8") as fh:
                fh.writelines(json.dumps(line) + "\n" for line in lines)
        documents = LEAVES * PER_LEAF - 3
        self.pins = rebuild_store.Pins(
            sha256={
                rebuild_store.CORPUS: rebuild_store.sha256_of(self.corpus),
                **{
                    name: rebuild_store.sha256_of(self.saved / name)
                    for name in (rebuild_store.MANIFEST, rebuild_store.CHECKPOINT)
                },
            },
            corpus_rows=LEAVES * PER_LEAF + 2,
            corpus_ids=LEAVES * PER_LEAF + 1,
            documents=documents,
            chunks=2 * documents,
            routers=3,
            leaves=LEAVES,
        )
        self.settings = {"POLL_S": 0.01, "RECALL_QUESTIONS": 2, "MAX_PAUSE_S": 0.02}
        self.psql = self._script("psql", f"exec curl -sSf --data-binary @- {fake.url}/psql")
        self.strata = self._script("strata", f'exec curl -sSf --data-raw "$*" {fake.url}/strata')
        self.driver = tmp / "driver.py"
        self.driver.write_text(
            f"import json, sys\nsys.path.insert(0, {str(HERE)!r})\nimport rebuild_store as r\n"
            f"r.PINS = r.Pins(**json.loads({json.dumps(asdict(self.pins))!r}))\n"
            f"vars(r).update({self.settings!r})\nsys.exit(r.main(sys.argv[1:]))\n"
        )

    def _script(self, name: str, line: str) -> Path:
        path = self.tmp / name
        path.write_text(f"#!/bin/sh\n{line}\n")
        path.chmod(0o755)
        return path

    def argv(self, command: str, *extra: str) -> list[str]:
        argv = [command, "--out", str(self.out), "--saved", str(self.saved)]
        argv += ["--base-url", self.fake.url, "--embed-url", f"{self.fake.url}/v1"]
        argv += ["--tenant", TENANT, "--psql", str(self.psql)]
        if command == "run":
            argv += ["--corpus", str(self.corpus), "--strata", str(self.strata)]
            argv += ["--batch-size", "4"]
        return [*argv, *extra]

    def start(self, *extra: str) -> subprocess.Popen[bytes]:
        """In a process of its own, which can be killed."""
        argv = [sys.executable, str(self.driver), *self.argv("run", *extra)]
        return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def verdict(self) -> dict[str, Any]:
        return json.loads((self.out / "verify.json").read_text())

    def mismatches(self) -> list[str]:
        return [c["name"] for c in self.verdict()["checks"] if c["status"] == "mismatch"]


@pytest.fixture
def bench(tmp_path: Path, fake: Fake, monkeypatch: pytest.MonkeyPatch) -> Bench:
    made = Bench(tmp_path, fake)
    monkeypatch.setattr(rebuild_store, "PINS", made.pins)
    for name, value in made.settings.items():
        monkeypatch.setattr(rebuild_store, name, value)
    return made


def test_a_rebuild_gives_the_store_the_inputs_describe(bench: Bench, fake: Fake) -> None:
    inputs = [bench.corpus, *bench.saved.iterdir()]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in inputs}

    assert rebuild_store.main(bench.argv("run")) == 0

    assert bench.verdict()["matches"] and not bench.mismatches()
    contents = fake.contents()
    assert len(contents["stores"]) == 1 + 3 + LEAVES
    assert len(contents["documents"]) == bench.pins.documents
    # The first id in manifest order gives a repeated text its id and title.
    ids = {row[1] for row in contents["documents"]}
    assert "dsid_0000" in ids and "dsid_0012" not in ids
    leaf = next(row for row in contents["stores"] if row[0] == "leaf-01")
    assert leaf[2:] == (
        "group-g1",
        "g1 documents: " + "; ".join(f"Kettle report {i}" for i in range(1, 73, 12)),
    )
    assert set(fake.indexes) == set(INDEXES) and "ensure-indexes" in fake.commands
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in inputs} == before
    # The checkpoint maps every id, so that `run.py --reuse-store --resume` can use it.
    lines = (bench.out / "ingest_checkpoint.jsonl").read_text().splitlines()
    assert {json.loads(line)["dsid"] for line in lines} == {
        f"dsid_{i:04d}" for i in range(LEAVES * PER_LEAF)
    }


def test_a_rebuild_killed_at_every_point_gives_the_same_store(
    bench: Bench, fake: Fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run n is killed at its n-th request, with the request done or not done, until one ends."""
    checkpoint = bench.out / "ingest_checkpoint.jsonl"
    kills = 0
    for n in range(1, 200):
        with fake.lock:
            fake.victim = bench.start()
            fake.countdown = n
        _, err = fake.victim.communicate(timeout=60)
        if fake.victim.returncode != -signal.SIGKILL:
            assert fake.victim.returncode == 0, err.decode()
            break
        kills += 1
        if checkpoint.is_file():
            with checkpoint.open("a") as fh:
                fh.write('{"dsid": "dsid_00')  # a line cut short by a crash
    assert kills > 20
    fake.countdown = 0

    other = Fake()
    (tmp_path / "clean").mkdir()
    clean = Bench(tmp_path / "clean", other)
    monkeypatch.setattr(rebuild_store, "PINS", clean.pins)
    assert rebuild_store.main(clean.argv("run")) == 0
    assert fake.contents() == other.contents()
    other.server.shutdown()
    # A kill costs at most the requests that were under way: four workers of four documents.
    assert sum(fake.posted.values()) - LEAVES * PER_LEAF <= kills * 16


def test_a_rerun_waits_for_a_command_that_outlived_the_script(bench: Bench, fake: Fake) -> None:
    fake.hold_command.clear()
    first = bench.start()
    assert fake.command_started.wait(30)
    first.kill()
    first.communicate()

    second = bench.start()
    _, err = second.communicate(timeout=30)
    assert second.returncode == 2 and b"is still working in" in err

    fake.hold_command.set()
    deadline = time.monotonic() + 10
    while (code := rebuild_store.main(bench.argv("run"))) == 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert code == 0


@pytest.mark.parametrize("where", ["server", "database"])
def test_a_store_with_data_is_refused_untouched(bench: Bench, fake: Fake, where: str) -> None:
    fake.stores["x"] = {"id": "x", "parent_id": None, "kind": "router", "name": "library"}
    fake.stores["x"] |= {"description": "", "tenant": TENANT}
    if where == "database":  # another tenant's, which the API does not show
        fake.stores["x"]["tenant"] = "00000000-0000-7000-8000-00000000ffff"
    assert rebuild_store.main(bench.argv("run")) == 2
    assert len(fake.stores) == 1 and not fake.documents and set(fake.indexes) == set(INDEXES)


def test_a_database_that_changed_under_the_rebuild_is_refused(
    bench: Bench, fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    assert rebuild_store.main(bench.argv("run")) == 0
    foreign = {"id": "x", "parent_id": None, "kind": "router", "name": "library"}
    fake.stores["x"] = foreign | {"description": "", "tenant": TENANT}
    assert rebuild_store.main(bench.argv("run")) == 2
    assert "stores of someone else: ['library']" in capsys.readouterr().err
    del fake.stores["x"]
    fake.cluster = "7002"
    assert rebuild_store.main(bench.argv("run")) == 2
    assert "belongs to another database" in capsys.readouterr().err


def test_output_among_the_saved_material_or_foreign_files_is_refused(
    bench: Bench, tmp_path: Path, fake: Fake
) -> None:
    link = tmp_path / "link"
    link.symlink_to(bench.saved)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "ingest_checkpoint.jsonl").write_text("precious\n")
    material = tmp_path / "Strata-Bench" / "erb" / "new"
    for out in (bench.saved, bench.saved / "new", link / "new", material, foreign):
        bench.out = out
        assert rebuild_store.main(bench.argv("run")) == 2, out
    assert sorted(path.name for path in bench.saved.iterdir()) == sorted(
        [rebuild_store.MANIFEST, rebuild_store.CHECKPOINT]
    )
    assert (foreign / "ingest_checkpoint.jsonl").read_text() == "precious\n"
    assert not material.exists() and not fake.requests


def test_a_changed_input_stops_before_any_request(
    bench: Bench, fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    with gzip.open(bench.saved / rebuild_store.MANIFEST, "at") as fh:
        fh.write("\n")
    assert rebuild_store.main(bench.argv("run")) == 2
    assert "sha256 is" in capsys.readouterr().err
    assert not fake.requests


def test_a_limit_builds_the_first_leaves_and_cannot_change(
    bench: Bench, fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    assert rebuild_store.main(bench.argv("run", "--limit", "2")) == 0
    names = {store["name"] for store in fake.stores.values()}
    assert names == {rebuild_store.ROOT_NAME, "group-g0", "group-g1", "leaf-00", "leaf-01"}
    assert len(fake.documents) == 2 * PER_LEAF - 2
    chunks = next(c for c in bench.verdict()["checks"] if c["name"] == "chunks")
    assert chunks["status"] == "not_checked"
    assert rebuild_store.main(bench.argv("run")) == 2
    assert "was started with limit 2, not 0" in capsys.readouterr().err


def _lose_document(fake: Fake) -> None:
    fake.documents.popitem()


def _swap_document(fake: Fake) -> None:
    fake.documents[next(iter(fake.documents))]["source_id"] = "dsid_unknown"


def _lose_index(fake: Fake) -> None:
    del fake.indexes["documents_profile_embedding_hnsw"]


def _rename_leaf(fake: Fake) -> None:
    next(s for s in fake.stores.values() if s["name"] == "leaf-03")["name"] = "leaf-x"


def _forget_summary(fake: Fake) -> None:
    fake.summaries.pop()


DAMAGE: tuple[tuple[Callable[[Fake], None], str], ...] = (
    (_lose_document, "documents"),
    (_swap_document, "documents missing, misplaced or doubled"),
    (_lose_index, "HNSW index on documents.profile_embedding"),
    (_rename_leaf, "stores of the manifest"),
    (_forget_summary, "stores without a summary"),
)


def test_verify_alone_finds_each_difference_and_only_reads(
    bench: Bench, fake: Fake, tmp_path: Path
) -> None:
    assert rebuild_store.main(bench.argv("run")) == 0
    bench.out = tmp_path / "check"
    assert rebuild_store.main(bench.argv("verify")) == 0
    sound = copy.deepcopy((fake.documents, fake.indexes, fake.stores, fake.summaries))
    for damage, named in DAMAGE:
        damage(fake)
        contents = fake.contents()
        fake.requests.clear()
        assert rebuild_store.main(bench.argv("verify")) == 1, named
        assert named in bench.mismatches() and bench.verdict()["matches"] is False
        assert fake.contents() == contents
        assert set(fake.requests) <= {"POST /psql", "POST /v1/embeddings"}
        fake.documents, fake.indexes, fake.stores, fake.summaries = copy.deepcopy(sound)


def test_other_vectors_or_lost_neighbours_fail_the_verification(
    bench: Bench, fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rebuild_store.main(bench.argv("run")) == 0
    rows = fake._rows

    def worse(name: str) -> list[dict[str, Any]] | int:
        if name == "chunk sample":
            return [{"id": "c", "text": "a", "embedding": json.dumps(vector_of("b"))}]
        return [{"d": 0.0}] if name == "recall indexed" else rows(name)

    monkeypatch.setattr(fake, "_rows", worse)
    assert rebuild_store.main(bench.argv("verify")) == 1
    assert bench.mismatches() == [
        "sampled chunks whose fresh embedding agrees (cosine 0.999 or more)",
        "recall of the vector index at 50",
        "recall of the vector index at 1000",
    ]


def test_a_busy_or_slow_host_is_given_time_and_never_more_than_allowed(
    bench: Bench, fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.busy, fake.max_batch, fake.graph_deaths = 5, 1, 2
    assert rebuild_store.main(bench.argv("run", "--concurrency", "3")) == 0
    err = capsys.readouterr().err
    assert "pausing" in err and "1 documents per request from now" in err
    assert fake.most_in_flight <= 3
    assert len(fake.documents) == bench.pins.documents


def test_a_host_that_stays_away_ends_the_run_and_a_later_one_goes_on(
    bench: Bench, fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.busy = 10**6
    monkeypatch.setattr(rebuild_store, "GIVE_UP_S", 0.05)
    assert rebuild_store.main(bench.argv("run")) == 2
    fake.busy = 0
    assert rebuild_store.main(bench.argv("run")) == 0


def test_the_bm25_index_is_awaited_and_verified(bench: Bench, fake: Fake, tmp_path: Path) -> None:
    meta = tmp_path / "lexical" / TENANT / "meta.json"
    meta.parent.mkdir(parents=True)

    def write(documents: int) -> None:
        segments = [{"max_doc": 7, "deletes": {"num_deleted_docs": 2}}]
        meta.write_text(json.dumps({"segments": [*segments, {"max_doc": documents - 5}]}))

    write(9)
    threading.Timer(1.0, write, (bench.pins.documents,)).start()
    extra = ("--lexical-index-dir", str(tmp_path / "lexical"))
    assert rebuild_store.main(bench.argv("run", *extra)) == 0
    write(bench.pins.documents - 1)
    assert rebuild_store.main(bench.argv("verify", *extra)) == 1
    assert bench.mismatches() == ["documents in the BM25 index"]


def test_an_entry_in_the_list_is_run_checked_and_verified(
    bench: Bench,
    fake: Fake,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    check = rebuild_store.Check("rows the lead wants", "SELECT 0 AS n FROM tree")
    before = rebuild_store.POST_INGEST
    wrong = PostIngest("new", ("backfill-old",), (check,))
    monkeypatch.setattr(rebuild_store, "POST_INGEST", (*before, wrong))
    assert rebuild_store.main(bench.argv("run")) == 2
    assert "new ended, but rows the lead wants: 7" in capsys.readouterr().err

    right = PostIngest("new", ("backfill-new",), (check,))
    monkeypatch.setattr(rebuild_store, "POST_INGEST", (*before, right))
    assert rebuild_store.main(bench.argv("run")) == 0
    assert "rows the lead wants" in {c["name"] for c in bench.verdict()["checks"]}


def test_the_time_left_follows_the_measured_rate() -> None:
    now = 0.0
    progress = rebuild_store.Progress("x", 1000, 400, clock=lambda: now)
    now = 30.0
    progress.add(100)
    assert "too early" in progress.describe()
    now = 600.0
    progress.add(100)
    # 200 in 10 minutes by this process; what earlier ones did does not count towards the rate.
    assert progress.describe() == "60.0%, 20 min left at the rate of the last 10 min"
    now = 4200.0
    progress.add(0)
    now = 5200.0
    progress.add(0)
    assert "too early" in progress.describe()  # nothing moved: no rate, so no estimate


def test_a_corpus_that_does_not_fit_the_manifest_is_refused(bench: Bench, tmp_path: Path) -> None:
    plan = rebuild_store.load_plan(
        bench.saved / rebuild_store.MANIFEST, bench.saved / rebuild_store.CHECKPOINT, 0
    )
    documents = list(rebuild_store.iter_corpus(bench.corpus))
    with pytest.raises(RebuildError, match="the corpus has"):
        rebuild_store.sort_corpus(documents[1:], plan, tmp_path / "sorted")
    assert not (tmp_path / "sorted").exists()
