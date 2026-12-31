"""run.py against a mocked strata (respx): schema, cleanup, ingest modes, resume, retrieval."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

import run
from constants import QUESTIONS_FILE
from questions import load_questions
from snapshot import Chunk, Doc, load_snapshot
from trace_store import load_traces, save_trace

BASE = "http://strata.test"
ROOT = "00000000-0000-7000-8000-000000000001"
STORE = "00000000-0000-7000-8000-0000000000aa"
GROUP = "00000000-0000-7000-8000-0000000000bb"


def _subset_questions(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    p = tmp_path / "questions.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def _first_rows(n: int) -> list[dict[str, Any]]:
    lines = QUESTIONS_FILE.read_text().splitlines()[:n]
    return [json.loads(line) for line in lines]


def _make_corpus(tmp_path: Path, gold_dsids: list[str], extra: list[str] = ()) -> Path:
    zip_path = tmp_path / "corpus.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i, dsid in enumerate([*gold_dsids, *extra]):
            zf.writestr(
                f"{dsid}__slack_doc_{i}.txt",
                f"Title {dsid}\n\nBody for {dsid}",
            )
    return zip_path


def _mock_tree(mock: respx.MockRouter, *, existing_name: str | None = None) -> respx.Route:
    mock.get("/health").respond(200, json={"status": "ok"})
    stores: list[dict[str, Any]] = [
        {"id": ROOT, "parent_id": None, "kind": "router", "name": "library"}
    ]
    if existing_name is not None:
        stores.append({"id": STORE, "parent_id": ROOT, "kind": "leaf", "name": existing_name})
    mock.get("/api/stores").respond(200, json={"stores": stores})
    if existing_name is None:
        mock.post("/api/stores").respond(201, json={"id": STORE, "parent_id": ROOT, "kind": "leaf"})
    return mock.delete(f"/api/stores/{STORE}").respond(204)


def _ingest_recorder(mock: respx.MockRouter, *, collision: bool = False) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    ids_by_source: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        source_id = body.get("source_id")
        if collision and len(seen) == 2:
            # identical-text dedup: second dsid gets the first document's id
            document_id = next(iter(ids_by_source.values()))
            return httpx.Response(
                200, json={"status": "existing", "id": document_id, "source_id": source_id}
            )
        document_id = f"doc-{len(seen)}"
        if source_id:
            ids_by_source[source_id] = document_id
        return httpx.Response(
            201,
            json={"status": "created", "id": document_id, "source_id": source_id},
        )

    mock.post(f"/api/stores/{STORE}/documents").mock(side_effect=handler)
    return seen


def _args(data: Path, corpus: Path, out: Path, *extra: str) -> list[str]:
    return [
        "--base-url",
        BASE,
        "--no-score",
        "--data",
        str(data),
        "--corpus",
        str(corpus),
        "--out",
        str(out),
        *extra,
    ]


def _ask_responder(
    rows: list[dict[str, Any]], *, fail_on_call: int | None = None
) -> tuple[Any, list[dict[str, Any]]]:
    bodies: list[dict[str, Any]] = []
    by_question = {r["question"]: r for r in rows}
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content)
        bodies.append(body)
        if fail_on_call is not None and calls["n"] == fail_on_call:
            return httpx.Response(502, json={"error": {"code": "upstream_unavailable"}})
        q = by_question.get(body["query"])
        gold = q["expected_doc_ids"] if q else []
        results = [
            {
                "chunk_id": f"c{i}",
                "document_id": f"doc-x{i}",
                "source_id": dsid,
                "store_path": ["library", "enterpriserag-questions"],
                "text": "retrieved text must never appear in results.jsonl",
            }
            for i, dsid in enumerate(gold)
        ]
        return httpx.Response(
            200,
            json={
                "answer": f"Answer for {q['question_id']} [1]." if q else "Answer [1].",
                "citations": ["c1"] if gold else [],
                "results": results,
                "routing": {"leaves": [STORE], "laya_consulted": False},
                # Mirror the server: the effective strategy (the request's, else the default).
                "strategy": body.get("strategy") or "multi_hop",
                "timings_ms": {
                    "embed": 1,
                    "route": 0,
                    "search": 2,
                    "rerank": 3,
                    "total": 7,
                    "generate": 40,
                },
            },
        )

    return handler, bodies


def test_store_name_is_deterministic() -> None:
    assert run.store_name(Path("data/questions.jsonl")) == "enterpriserag-questions"
    assert run.store_name(Path("/x/custom.jsonl")) == "enterpriserag-custom"


def test_full_run_writes_erb_schema_text_free_results_meta_and_deletes_store(
    tmp_path: Path,
) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    gold = [d for r in rows for d in r["expected_doc_ids"]]
    corpus = _make_corpus(tmp_path, gold, extra=["dsid_unrelated"])
    out = tmp_path / "out"

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        delete = _mock_tree(mock)
        ingest = _ingest_recorder(mock)
        ask_handler, ask_bodies = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        rc = run.main(
            _args(
                data,
                corpus,
                out,
                "--ingest",
                "gold",
                "--instructions",
                "Answer directly.",
                "--strategy",
                "scaffold",
            )
        )
    assert rc == 0
    assert delete.call_count == 1
    # --ingest gold posts only the selected questions' gold documents
    assert [b["source_id"] for b in ingest] == sorted(gold) or {
        b["source_id"] for b in ingest
    } == set(gold)
    assert "dsid_unrelated" not in {b["source_id"] for b in ingest}
    assert all("text" in b and "title" in b and "source" in b for b in ingest)
    assert {b["source"] for b in ingest} <= {"slack"}
    # ask request is flat and pins root_id to the benchmark leaf
    assert len(ask_bodies) == 2
    for body in ask_bodies:
        assert body["root_id"] == STORE
        assert body["top_k"] == 10
        assert body["route_mode"] == "hybrid"
        assert body["max_tokens"] == 1024
        assert body["instructions"] == "Answer directly."
        assert body["strategy"] == "scaffold"

    # answers.jsonl is exactly ERB's schema, no question text
    answers = [json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines()]
    assert len(answers) == 2
    for a in answers:
        assert set(a) == {"question_id", "answer", "document_ids"}
        assert a["question_id"].startswith("qst_")
        assert a["answer"].startswith("Answer for")
        assert isinstance(a["document_ids"], list)
    assert answers[0]["document_ids"] == [rows[0]["expected_doc_ids"][0]]
    assert answers[1]["document_ids"] == [rows[1]["expected_doc_ids"][0]]

    # results.jsonl is text-free and carries per-question metrics
    res_text = (out / "results.jsonl").read_text()
    for r in rows:
        assert r["question"] not in res_text
        assert r["gold_answer"] not in res_text
    assert "Answer for qst_" not in res_text
    assert "retrieved text must never appear" not in res_text
    results = [json.loads(x) for x in res_text.splitlines()]
    assert [r["question_id"] for r in results] == [r["question_id"] for r in rows]
    r0 = results[0]
    assert r0["doc_recall"] == 1.0
    assert r0["invalid_extra_docs"] == 0
    assert r0["n_gold"] == 1 and r0["n_gold_retrieved"] == 1
    assert r0["n_results"] == 1 and r0["n_documents_retrieved"] == 1
    assert r0["n_citations"] == 1 and r0["answer_chars"] == len(answers[0]["answer"])
    assert r0["latency_ms_query"] == 7.0 and r0["latency_ms_generate"] == 40.0
    assert r0["leaves_used"] == 1 and r0["laya_consulted"] is False

    meta = json.loads((out / "meta.json").read_text())
    assert meta["store_id"] == STORE and meta["store_name"] == "enterpriserag-questions"
    assert meta["ingest"] == "gold" and meta["quality_measurement"] is False
    assert meta["ingest_stats"]["created"] == 2
    assert meta["ingest_stats"]["gold_docs_found"] == 2
    assert meta["ingest_stats"]["gold_docs_missing"] == 0
    assert meta["n_rows"] == 2 and meta["n_errors"] == 0
    assert meta["instructions"] == "Answer directly."
    assert meta["strategy"] == "scaffold"
    # checkpoint lines are {dsid, document_id, status}
    ckpt = [json.loads(x) for x in (out / "ingest_checkpoint.jsonl").read_text().splitlines()]
    assert len(ckpt) == 2
    assert all(set(c) == {"dsid", "document_id", "status"} for c in ckpt)
    assert {c["dsid"] for c in ckpt} == set(gold)


def test_run_snapshot_out_writes_answer_prompt_snapshot_rows(
    tmp_path: Path, monkeypatch: Any
) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    gold = [d for r in rows for d in r["expected_doc_ids"]]
    corpus = _make_corpus(tmp_path, gold)
    out = tmp_path / "out"
    snap_path = tmp_path / "snapshot.jsonl"

    def fake_docs(self: Any, ids: list[str]) -> dict[str, Doc]:
        return {
            dsid: Doc(
                dsid=dsid,
                source="slack",
                title="Doc",
                store_path=("library", "enterpriserag-questions"),
                chunks=(Chunk(0, "first"), Chunk(1, "second")),
                ranked_ords=(0,),
            )
            for dsid in ids
        }

    monkeypatch.setattr(run.PgCorpus, "documents_by_source_id", fake_docs)
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, _ = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        rc = run.main(
            _args(
                data,
                corpus,
                out,
                "--ingest",
                "gold",
                "--snapshot-out",
                str(snap_path),
            )
        )
    assert rc == 0
    snapshot = load_snapshot(snap_path)
    assert set(snapshot) == {r["question_id"] for r in rows}
    for r in rows:
        snap = snapshot[r["question_id"]]
        assert [d.dsid for d in snap.documents] == r["expected_doc_ids"]
        assert snap.documents[0].ranked_ords == (0,)
        assert [c.text for c in snap.documents[0].chunks] == ["first", "second"]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["snapshot_out"] == str(snap_path)
    assert meta["n_snapshot_rows"] == 2


def test_no_gold_questions_have_null_recall(tmp_path: Path) -> None:
    row = _first_rows(1)[0]
    no_gold = {
        "question_id": "qst_0999",
        "question_type": "info_not_found",
        "source_types": [],
        "question": "Is this answerable?",
        "expected_doc_ids": [],
        "gold_answer": "The answer must say it is not found.",
        "answer_facts": ["The answer must state the query is not answerable."],
    }
    rows = [row, no_gold]
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, row["expected_doc_ids"])
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, _ = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert run.main(_args(data, corpus, out, "--ingest", "gold")) == 0
    results = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    by_id = {r["question_id"]: r for r in results}
    assert by_id["qst_0999"]["doc_recall"] is None
    assert by_id["qst_0999"]["invalid_extra_docs"] is None
    assert by_id["qst_0999"]["n_gold"] == 0
    assert by_id[row["question_id"]]["doc_recall"] == 1.0


def test_error_rows_are_preserved_in_both_outputs(tmp_path: Path) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    gold = [d for r in rows for d in r["expected_doc_ids"]]
    corpus = _make_corpus(tmp_path, gold)
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        delete = _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, _ = _ask_responder(rows, fail_on_call=2)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        # --retries 0: a single 502 is the error row here (the retry contract is tested below).
        assert run.main(_args(data, corpus, out, "--ingest", "gold", "--retries", "0")) == 0
        assert delete.call_count == 1
    results = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert len(results) == 2
    errs = [r for r in results if "error" in r]
    assert len(errs) == 1 and "HTTP 502" in errs[0]["error"]
    assert errs[0]["error_kind"] == "http_502_upstream_unavailable"
    assert errs[0]["attempts"] == 1
    answers = [json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines()]
    assert len(answers) == 2
    assert {a["question_id"] for a in answers} == {r["question_id"] for r in rows}
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_errors"] == 1 and meta["n_rows"] == 2
    assert meta["retries"] == 0


def test_corpus_ingest_sends_every_document(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    gold = rows[0]["expected_doc_ids"]
    corpus = _make_corpus(tmp_path, gold, extra=["dsid_unrelated"])
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        ingest = _ingest_recorder(mock)
        ask_handler, _ = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert run.main(_args(data, corpus, out, "--ingest", "corpus")) == 0
    assert {b["source_id"] for b in ingest} == {*gold, "dsid_unrelated"}
    meta = json.loads((out / "meta.json").read_text())
    assert meta["ingest"] == "corpus" and meta["quality_measurement"] is True
    assert meta["ingest_stats"]["n_unique_dsids"] == 2


def test_corpus_ingest_skips_document_that_normalises_to_empty(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    gold = rows[0]["expected_doc_ids"]
    zip_path = tmp_path / "corpus.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i, dsid in enumerate(gold):
            zf.writestr(f"{dsid}__slack_doc_{i}.txt", f"Title {dsid}\n\nBody for {dsid}")
        zf.writestr("dsid_empty__slack_doc_9.txt", "   \n\t\n\x00\ufeff  \n")
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        ingest = _ingest_recorder(mock)
        ask_handler, _ = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert run.main(_args(data, zip_path, out, "--ingest", "corpus")) == 0
    assert {b["source_id"] for b in ingest} == set(gold)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["ingest_stats"]["n_unique_dsids"] == len(gold)
    assert meta["ingest_stats"]["n_documents_seen"] == len(gold)


def test_collision_falls_back_to_document_id_inverse(tmp_path: Path) -> None:
    row = _first_rows(1)[0]
    gold_dsid = row["expected_doc_ids"][0]
    # Add a second question whose gold dsid shares the same text (simulated collision).
    other_dsid = "dsid_c0ffee"
    row2 = dict(row)
    row2["question_id"] = "qst_0002"
    row2["question"] = "Second question?"
    row2["expected_doc_ids"] = [other_dsid]
    rows = [row, row2]
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, [gold_dsid, other_dsid])
    out = tmp_path / "out"

    def ask(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        target = gold_dsid if body["query"] == row["question"] else other_dsid
        if target == other_dsid:
            # the server stores the first ingest's source_id for a deduplicated document; the
            # inverse document_id -> dsids must still credit the collided gold dsid
            return httpx.Response(
                200,
                json={
                    "answer": "Second [1].",
                    "citations": ["c1"],
                    "results": [{"chunk_id": "c1", "document_id": "doc-1", "source_id": gold_dsid}],
                    "timings_ms": {"total": 1, "generate": 1},
                },
            )
        return httpx.Response(
            200,
            json={
                "answer": "First [1].",
                "citations": ["c1"],
                "results": [{"chunk_id": "c1", "document_id": "doc-1", "source_id": gold_dsid}],
                "timings_ms": {"total": 1, "generate": 1},
            },
        )

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock, collision=True)
        mock.post("/api/ask").mock(side_effect=ask)
        assert run.main(_args(data, corpus, out, "--ingest", "gold")) == 0
    answers = {
        a["question_id"]: a
        for a in (json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines())
    }
    assert answers["qst_0002"]["document_ids"] == [other_dsid]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["ingest_stats"]["collision_docs"] == 1
    assert meta["ingest_stats"]["existing"] == 1


def test_store_deleted_when_ingest_fails(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        delete = _mock_tree(mock)
        mock.post(f"/api/stores/{STORE}/documents").respond(
            500, json={"error": {"code": "internal", "message": "boom"}}
        )
        with pytest.raises(Exception, match="HTTP 500"):
            run.main(_args(data, corpus, tmp_path / "out", "--ingest", "gold"))
        assert delete.call_count == 1


def test_store_deleted_on_keyboard_interrupt(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        delete = _mock_tree(mock)
        _ingest_recorder(mock)

        def interrupt(request: httpx.Request) -> httpx.Response:
            raise KeyboardInterrupt

        mock.post("/api/ask").mock(side_effect=interrupt)
        assert run.main(_args(data, corpus, tmp_path / "out", "--ingest", "gold")) == 130
        assert delete.call_count == 1


def test_keep_store_skips_delete(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        delete = _mock_tree(mock)
        mock.post(f"/api/stores/{STORE}/documents").respond(500, json={})
        with pytest.raises(Exception, match="HTTP 500"):
            run.main(_args(data, corpus, tmp_path / "out", "--keep-store", "--ingest", "gold"))
        assert delete.call_count == 0


def test_existing_store_without_reuse_is_refused_and_not_deleted(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        mock.get("/health").respond(200, json={})
        mock.get("/api/stores").respond(
            200,
            json={
                "stores": [
                    {"id": ROOT, "parent_id": None, "kind": "router", "name": "library"},
                    {
                        "id": STORE,
                        "parent_id": ROOT,
                        "kind": "leaf",
                        "name": "enterpriserag-questions",
                    },
                ]
            },
        )
        delete = mock.delete(f"/api/stores/{STORE}").respond(204)
        with pytest.raises(RuntimeError, match="already exists"):
            run.main(_args(data, corpus, tmp_path / "out", "--ingest", "gold"))
        assert delete.call_count == 0


def test_ingest_checkpoint_resume_skips_done_dsids(tmp_path: Path) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    gold = [d for r in rows for d in r["expected_doc_ids"]]
    resumed_dsid, remaining_dsid = gold[0], gold[1]
    corpus = _make_corpus(tmp_path, gold)
    out = tmp_path / "out"
    out.mkdir()
    (out / "ingest_checkpoint.jsonl").write_text(
        json.dumps({"dsid": resumed_dsid, "document_id": "doc-resumed", "status": "created"}) + "\n"
    )
    ask_bodies: list[dict[str, Any]] = []

    def ask(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        ask_bodies.append(body)
        if body["query"] == rows[0]["question"]:
            # no source_id: resolves through the checkpoint-populated inverse index
            results = [{"chunk_id": "c1", "document_id": "doc-resumed"}]
        else:
            results = [{"chunk_id": "c2", "document_id": "doc-2", "source_id": remaining_dsid}]
        return httpx.Response(
            200,
            json={
                "answer": "A [1].",
                "citations": ["c1"],
                "results": results,
                "timings_ms": {"total": 2, "generate": 3},
            },
        )

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        delete = _mock_tree(mock, existing_name="enterpriserag-questions")
        ingest = _ingest_recorder(mock)
        mock.post("/api/ask").mock(side_effect=ask)
        rc = run.main(
            _args(
                data,
                corpus,
                out,
                "--ingest",
                "gold",
                "--resume",
                "--reuse-store",
            )
        )
        assert rc == 0
        assert delete.call_count == 1
    # only the not-yet-checkpointed dsid was POSTed
    assert [b["source_id"] for b in ingest] == [remaining_dsid]
    answers = {
        a["question_id"]: a
        for a in (json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines())
    }
    assert answers[rows[0]["question_id"]]["document_ids"] == [resumed_dsid]
    assert answers[rows[1]["question_id"]]["document_ids"] == [remaining_dsid]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["ingest_stats"]["resumed"] == 1
    assert meta["ingest_stats"]["created"] == 1
    assert meta["store_reused"] is True


def test_resume_by_question_id_skips_completed_and_retries_errors(tmp_path: Path) -> None:
    rows = _first_rows(3)
    data = _subset_questions(tmp_path, rows)
    gold = [d for r in rows for d in r["expected_doc_ids"]]
    corpus = _make_corpus(tmp_path, gold)
    out = tmp_path / "out"
    out.mkdir()
    # qst_0001 completed; qst_0002 errored last time -> both parts of the contract
    done_row = {
        "question_id": rows[0]["question_id"],
        "question_type": "basic",
        "doc_recall": 1.0,
    }
    err_row = {
        "question_id": rows[1]["question_id"],
        "question_type": "basic",
        "error": "StrataApiError: HTTP 502",
    }
    (out / "results.jsonl").write_text(json.dumps(done_row) + "\n" + json.dumps(err_row) + "\n")
    (out / "answers.jsonl").write_text(
        json.dumps(
            {
                "question_id": rows[0]["question_id"],
                "answer": "Old answer [1].",
                "document_ids": [rows[0]["expected_doc_ids"][0]],
            }
        )
        + "\n"
        + json.dumps({"question_id": rows[1]["question_id"], "answer": "", "document_ids": []})
        + "\n"
    )

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, ask_bodies = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert run.main(_args(data, corpus, out, "--ingest", "gold", "--resume")) == 0

    asked_queries = {b["query"] for b in ask_bodies}
    assert rows[0]["question"] not in asked_queries  # already completed
    assert rows[1]["question"] in asked_queries  # error row is retried
    assert rows[2]["question"] in asked_queries
    answers = [json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines()]
    by_id = {a["question_id"]: a for a in answers}
    assert len(answers) == 3
    assert by_id[rows[0]["question_id"]]["answer"] == "Old answer [1]."
    assert by_id[rows[1]["question_id"]]["answer"].startswith("Answer for")
    results = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert len(results) == 3
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_resumed_questions"] == 1
    assert meta["n_rows"] == 3 and meta["n_errors"] == 0


def test_retrieval_only_uses_query_without_generation(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    out = tmp_path / "out"
    query_bodies: list[dict[str, Any]] = []

    def query(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        query_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "chunk_id": "c1",
                        "document_id": "doc-1",
                        "source_id": rows[0]["expected_doc_ids"][0],
                    }
                ],
                "routing": {"leaves": [STORE], "laya_consulted": False},
                "timings_ms": {"total": 5, "rerank": 2},
            },
        )

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        delete = _mock_tree(mock)
        _ingest_recorder(mock)
        ask_route = mock.post("/api/ask").respond(500, json={})
        mock.post("/api/query").mock(side_effect=query)
        assert run.main(_args(data, corpus, out, "--ingest", "gold", "--retrieval-only")) == 0
        assert ask_route.call_count == 0
        assert delete.call_count == 1

    (body,) = query_bodies
    assert body["query"] == rows[0]["question"]
    assert body["top_k"] == 10 and body["route_mode"] == "hybrid"
    assert body["root_id"] == STORE
    assert "max_tokens" not in body
    assert "instructions" not in body and "strategy" not in body
    answers = [json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines()]
    assert answers[0]["answer"] == ""
    assert answers[0]["document_ids"] == [rows[0]["expected_doc_ids"][0]]
    res = json.loads((out / "results.jsonl").read_text())
    assert res["answer_chars"] is None and res["n_citations"] == 0
    assert res["doc_recall"] == 1.0
    assert res["latency_ms_query"] == 5.0


def test_parser_rejects_generation_knobs_in_retrieval_only(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run.parse_args(
            ["--corpus", "x.zip", "--retrieval-only", "--instructions", "hi", "--out", "o"]
        )
    with pytest.raises(SystemExit):
        run.parse_args(
            ["--corpus", "x.zip", "--retrieval-only", "--strategy", "scaffold", "--out", "o"]
        )
    with pytest.raises(SystemExit):
        run.parse_args(["--corpus", "x.zip", "--out", "o"])  # no --no-score / --erb-repo
    args = run.parse_args(["--corpus", "x.zip", "--no-score", "--out", "o"])
    assert args.top_k == 10 and args.max_tokens == 1024
    assert args.route_mode == "hybrid" and args.concurrency == 1
    assert args.ingest == "corpus"


def test_default_scoring_invokes_score_run_and_requires_valid_erb_repo(
    tmp_path: Path, monkeypatch: object
) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    out = tmp_path / "out"
    erb = tmp_path / "erb"
    scorer = erb / "src" / "scripts" / "answer_evaluation" / "metrics_based_eval.py"
    scorer.parent.mkdir(parents=True)
    scorer.write_text("# fake\n")

    calls: list[dict[str, Any]] = []

    def fake_score_run(**kw: Any) -> dict[str, Any]:
        calls.append(kw)
        return {
            "results_file": str(kw["out_dir"] / "erb_results.json"),
            "command": ["python", "-m", "metrics"],
            "aggregate_stats": {"average_recall_pct": 100.0},
            "question_type_stats": {"basic": {"count": 1}},
        }

    import score

    monkeypatch.setattr(score, "score_run", fake_score_run)  # type: ignore[attr-defined]
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, _ = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        rc = run.main(
            [
                "--base-url",
                BASE,
                "--data",
                str(data),
                "--corpus",
                str(corpus),
                "--out",
                str(out),
                "--ingest",
                "gold",
                "--erb-repo",
                str(erb),
            ]
        )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["answers_file"] == out / "answers.jsonl"
    assert calls[0]["questions_file"] == data
    meta = json.loads((out / "meta.json").read_text())
    assert meta["scoring"]["aggregate_stats"]["average_recall_pct"] == 100.0

    # Missing ERB checkout fails before any strata call.
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        mock.get("/health").respond(200, json={})
        with pytest.raises(score.ScoreError, match="EnterpriseRAG-Bench"):
            run.main(
                [
                    "--base-url",
                    BASE,
                    "--data",
                    str(data),
                    "--corpus",
                    str(corpus),
                    "--out",
                    str(tmp_path / "bad"),
                    "--erb-repo",
                    str(tmp_path / "nope"),
                ]
            )


def test_instructions_and_strategy_are_sent_only_when_given(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, bodies = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert run.main(_args(data, corpus, tmp_path / "o", "--ingest", "gold")) == 0
    (body,) = bodies
    assert "instructions" not in body and "strategy" not in body
    meta = json.loads((tmp_path / "o" / "meta.json").read_text())
    assert meta["strategy_requested"] is None
    assert meta["strategy"] == "multi_hop"
    row = json.loads((tmp_path / "o" / "results.jsonl").read_text())
    assert row["strategy"] == "multi_hop"
    # questions file is loadable through the same validation
    assert [q.question_id for q in load_questions(data)] == [rows[0]["question_id"]]


def test_batch_size_uses_the_batch_endpoint(tmp_path: Path) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, [d for r in rows for d in r["expected_doc_ids"]])
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        mock.get("/health").respond(200, json={"status": "ok"})
        mock.get("/api/stores").respond(
            200,
            json={"stores": [{"id": ROOT, "parent_id": None, "kind": "router", "name": "library"}]},
        )
        mock.post("/api/stores").respond(201, json={"id": STORE, "parent_id": ROOT, "kind": "leaf"})
        mock.delete(f"/api/stores/{STORE}").respond(204)
        seen: list[dict[str, Any]] = []

        def batch_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen.append(body)
            docs = body["documents"]
            return httpx.Response(
                200,
                json={
                    "documents": [
                        {"status": "created", "id": f"doc-{i}", "source_id": d.get("source_id")}
                        for i, d in enumerate(docs)
                    ]
                },
            )

        mock.post(f"/api/stores/{STORE}/documents/batch").mock(side_effect=batch_handler)
        ask_handler, _ = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert (
            run.main(
                _args(data, corpus, tmp_path / "batch", "--ingest", "gold", "--batch-size", "2")
            )
            == 0
        )
    assert len(seen) == 1
    assert len(seen[0]["documents"]) == 2
    assert {d["source_id"] for d in seen[0]["documents"]} == {
        d for r in rows for d in r["expected_doc_ids"]
    }
    meta = json.loads((tmp_path / "batch" / "meta.json").read_text())
    assert meta["batch_size"] == 2
    assert meta["ingest_stats"]["created"] == 2


def test_retrieval_knobs_are_sent_only_when_given_and_recorded(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, bodies = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert (
            run.main(
                _args(
                    data,
                    corpus,
                    tmp_path / "knobs",
                    "--ingest",
                    "gold",
                    "--beam",
                    "4",
                    "--min-score",
                    "0.2",
                    "--max-chunks-per-document",
                    "1",
                    "--rerank-candidates",
                    "6",
                    "--min-rerank-score",
                    "0.75",
                )
            )
            == 0
        )
    (body,) = bodies
    assert body["beam"] == 4
    assert body["min_score"] == 0.2
    assert body["min_rerank_score"] == 0.75
    assert body["max_chunks_per_document"] == 1
    assert body["rerank_candidates"] == 6
    meta = json.loads((tmp_path / "knobs" / "meta.json").read_text())
    assert meta["beam"] == 4 and meta["min_score"] == 0.2
    assert meta["min_rerank_score"] == 0.75
    assert meta["max_chunks_per_document"] == 1 and meta["rerank_candidates"] == 6

    # Absent flags send no knob keys at all.
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, bodies = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert run.main(_args(data, corpus, tmp_path / "default", "--ingest", "gold")) == 0
    (body,) = bodies
    assert not (
        {
            "beam",
            "min_score",
            "min_rerank_score",
            "max_chunks_per_document",
            "rerank_candidates",
            "max_leaves",
        }
        & body.keys()
    )


def test_scored_run_never_sends_gold_labels(tmp_path: Path) -> None:
    """`source_types` describes the gold documents: a scored run must not leak it to the server."""
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, bodies = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert run.main(_args(data, corpus, tmp_path / "out", "--ingest", "gold")) == 0
    (body,) = bodies
    gold_keys = {"sources", "source_ids", "source_types", "question_type", "expected_doc_ids"}
    assert not gold_keys & body.keys()
    with pytest.raises(SystemExit):
        run.main(_args(data, corpus, tmp_path / "leak", "--sources-filter"))


def test_hierarchical_route_mode_and_max_leaves_are_sent_and_recorded(
    tmp_path: Path,
) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, bodies = _ask_responder(rows)
        mock.post("/api/query").mock(side_effect=ask_handler)
        assert (
            run.main(
                _args(
                    data,
                    corpus,
                    tmp_path / "hier",
                    "--ingest",
                    "gold",
                    "--route-mode",
                    "hierarchical",
                    "--max-leaves",
                    "5",
                    "--retrieval-only",
                )
            )
            == 0
        )
    (body,) = bodies
    assert body["route_mode"] == "hierarchical"
    assert body["max_leaves"] == 5
    meta = json.loads((tmp_path / "hier" / "meta.json").read_text())
    assert meta["route_mode"] == "hierarchical" and meta["max_leaves"] == 5


def test_parser_rejects_out_of_range_knobs() -> None:
    base = ["--corpus", "x.zip", "--no-score", "--out", "o"]
    for extra in (
        ["--beam", "0"],
        ["--beam", "257"],
        ["--min-score", "-0.1"],
        ["--min-score", "1.1"],
        ["--max-chunks-per-document", "-1"],
        ["--rerank-candidates", "0"],
        ["--max-leaves", "0"],
        ["--max-leaves", "257"],
    ):
        with pytest.raises(SystemExit):
            run.parse_args([*base, *extra])


def test_scoring_annotates_results_with_text_free_erb_question_scores(
    tmp_path: Path, monkeypatch: object
) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, [d for r in rows for d in r["expected_doc_ids"]])
    out = tmp_path / "out"
    erb = tmp_path / "erb"
    scorer = erb / "src" / "scripts" / "answer_evaluation" / "metrics_based_eval.py"
    scorer.parent.mkdir(parents=True)
    scorer.write_text("# fake\n")

    def fake_score_run(**kw: Any) -> dict[str, Any]:
        return {
            "results_file": str(kw["out_dir"] / "erb_results.json"),
            "command": ["python", "-m", "metrics"],
            "aggregate_stats": {},
            "question_type_stats": {},
            "question_scores": [
                {
                    "question_id": rows[0]["question_id"],
                    "answer_correct": True,
                    "completeness_pct": 100.0,
                    "document_recall_pct": 100.0,
                    "invalid_extra_docs": 0,
                },
                {
                    "question_id": rows[1]["question_id"],
                    "answer_correct": False,
                    "completeness_pct": 50.0,
                    "document_recall_pct": 50.0,
                    "invalid_extra_docs": 2,
                },
            ],
        }

    import score

    monkeypatch.setattr(score, "score_run", fake_score_run)  # type: ignore[attr-defined]
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_handler, _ = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        assert (
            run.main(
                [
                    "--base-url",
                    BASE,
                    "--data",
                    str(data),
                    "--corpus",
                    str(corpus),
                    "--out",
                    str(out),
                    "--ingest",
                    "gold",
                    "--erb-repo",
                    str(erb),
                ]
            )
            == 0
        )
    results = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    by_id = {r["question_id"]: r for r in results}
    r0 = by_id[rows[0]["question_id"]]
    assert r0["erb_answer_correct"] is True
    assert r0["erb_completeness_pct"] == 100.0
    assert r0["erb_combined"] == 100.0
    r1 = by_id[rows[1]["question_id"]]
    assert r1["erb_answer_correct"] is False
    assert r1["erb_completeness_pct"] == 50.0
    assert r1["erb_combined"] == 0.0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["scoring"]["annotated_rows"] == 2


def test_tree_mode_shards_by_source_type_routes_from_root_and_deletes_recursively(
    tmp_path: Path,
) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    gold = [d for r in rows for d in r["expected_doc_ids"]]
    corpus = _make_corpus(tmp_path, gold)  # both docs have source_type "slack"
    out = tmp_path / "out"
    created_stores: list[dict[str, Any]] = []
    patched: list[tuple[str, dict[str, Any]]] = []
    ingest_targets: list[tuple[str, str]] = []

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        mock.get("/health").respond(200, json={"status": "ok"})
        mock.get("/api/stores").respond(200, json={"stores": []})

        def create_store(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            created_stores.append(body)
            if body["kind"] == "router" and body["parent_id"] is None:
                store_id = ROOT
            elif body["kind"] == "router":
                store_id = GROUP
            else:
                store_id = f"leaf-{len(created_stores)}"
            return httpx.Response(
                201, json={"id": store_id, "parent_id": body["parent_id"], "kind": body["kind"]}
            )

        mock.post("/api/stores").mock(side_effect=create_store)

        def ingest(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            assert path.startswith("/api/stores/") and path.endswith("/documents")
            target = path.split("/")[3]
            body = json.loads(request.content)
            ingest_targets.append((target, body.get("source_id") or ""))
            return httpx.Response(
                201, json={"status": "created", "id": f"doc-{len(ingest_targets)}"}
            )

        mock.post(url__regex=rf"{BASE}/api/stores/[^/]+/documents").mock(side_effect=ingest)

        def patch_store(request: httpx.Request) -> httpx.Response:
            store_id = request.url.path.rsplit("/", 1)[-1]
            patched.append((store_id, json.loads(request.content)))
            return httpx.Response(200, json={"id": store_id})

        mock.patch(url__regex=rf"{BASE}/api/stores/[^/]+").mock(side_effect=patch_store)

        ask_handler, ask_bodies = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=ask_handler)
        delete = mock.delete(url__regex=rf"{BASE}/api/stores/{ROOT}\?recursive=true").respond(204)

        rc = run.main(
            _args(
                data,
                corpus,
                out,
                "--ingest",
                "gold",
                "--tree",
                "--leaf-char-budget",
                "30",
            )
        )
    assert rc == 0
    # root router -> group router -> leaves, all created under the right parents
    assert created_stores[0] == {
        "parent_id": None,
        "kind": "router",
        "name": "enterpriserag-questions",
        "description": run.TREE_DESCRIPTION,
    }
    assert created_stores[1]["kind"] == "router"
    assert created_stores[1]["parent_id"] == ROOT
    assert created_stores[1]["name"] == "group-slack"
    leaf_creates = [s for s in created_stores[2:] if s["kind"] == "leaf"]
    assert len(leaf_creates) == 2  # budget 30 splits the two ~25-char documents
    assert all(s["parent_id"] == GROUP for s in leaf_creates)
    assert [s["name"] for s in leaf_creates] == ["leaf-slack-0000", "leaf-slack-0001"]
    # documents were posted to the leaves, never to the root
    targets = {t for t, _ in ingest_targets}
    assert ROOT not in targets and len(targets) == 2
    assert {dsid for _, dsid in ingest_targets} == set(gold)
    # leaf descriptions come from sampled titles so routing scores against content
    assert len(patched) == 2
    assert all("slack documents:" in body["description"] for _, body in patched)
    # asks route from the root router
    assert ask_bodies and all(b["root_id"] == ROOT for b in ask_bodies)
    assert delete.call_count == 1
    meta = json.loads((out / "meta.json").read_text())
    assert meta["tree"] is True
    assert meta["tree_summary"]["n_leaves"] == 2
    assert meta["tree_summary"]["n_groups"] == 1


def test_tree_mode_reuses_existing_root_and_refuses_kind_mismatch(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    with (
        pytest.raises(RuntimeError, match="is a leaf, not a tree root"),
        respx.mock(base_url=BASE, assert_all_called=False) as mock,
    ):
        mock.get("/health").respond(200, json={"status": "ok"})
        mock.get("/api/stores").respond(
            200,
            json={
                "stores": [
                    {
                        "id": STORE,
                        "parent_id": None,
                        "kind": "leaf",
                        "name": "enterpriserag-questions",
                    }
                ]
            },
        )
        run.main(_args(data, corpus, tmp_path / "o", "--ingest", "gold", "--tree", "--reuse-store"))

    # a router root is refused in single mode when it is actually a tree
    with (
        pytest.raises(RuntimeError, match="is a tree root"),
        respx.mock(base_url=BASE, assert_all_called=False) as mock,
    ):
        mock.get("/health").respond(200, json={"status": "ok"})
        mock.get("/api/stores").respond(
            200,
            json={
                "stores": [
                    {
                        "id": ROOT,
                        "parent_id": None,
                        "kind": "router",
                        "name": "enterpriserag-questions",
                    }
                ]
            },
        )
        run.main(_args(data, corpus, tmp_path / "o2", "--ingest", "gold", "--reuse-store"))


def test_ingest_only_skips_asks_scoring_and_cleanup(tmp_path: Path) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, [d for r in rows for d in r["expected_doc_ids"]])
    out = tmp_path / "ingest"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        ask_route = mock.post("/api/ask").respond(500, json={})
        assert (
            run.main(_args(data, corpus, out, "--ingest", "gold", "--ingest-only", "--no-score"))
            == 0
        )
        assert ask_route.call_count == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_rows"] == 0
    assert meta["ingest_stats"]["created"] == 2
    assert not (out / "results.jsonl").exists()


def test_leaf_manifest_assigns_documents_and_validates_rows(tmp_path: Path) -> None:
    from corpus import Document

    class FakeClient:
        def __init__(self) -> None:
            self.created: list[dict[str, Any]] = []
            self.patched: list[tuple[str, str]] = []

        async def list_stores(self) -> list[dict[str, Any]]:
            return []

        async def create_store(
            self, name: str, *, kind: str, parent_id: str | None = None, description: str = ""
        ) -> dict[str, Any]:
            self.created.append(
                {"name": name, "kind": kind, "parent_id": parent_id, "description": description}
            )
            return {"id": f"id-{name}"}

        async def update_store(
            self, store_id: str, *, name: str | None = None, description: str | None = None
        ) -> dict[str, Any]:
            self.patched.append((store_id, description or ""))
            return {"id": store_id}

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"dsid": "d1", "router": "g0", "leaf": "leaf-g0-0000"})
        + "\n"
        + json.dumps({"dsid": "d2", "router": "g1", "leaf": "leaf-g1-0000"})
        + "\n"
    )

    async def scenario() -> None:
        client = FakeClient()
        sharder = await run.TreeSharder.build(client, "root-id", 10, manifest)
        d1 = Document(dsid="d1", source_type="slack", title="First title", text="hello")
        d2 = Document(dsid="d2", source_type="email", title="Second title", text="world")
        leaf1 = await sharder.leaf_for(d1)
        leaf1_again = await sharder.leaf_for(d1)
        leaf2 = await sharder.leaf_for(d2)
        await sharder.finalize()
        assert leaf1 == leaf1_again == "id-leaf-g0-0000"
        assert leaf2 == "id-leaf-g1-0000"
        names = [c["name"] for c in client.created]
        assert names == ["group-g0", "leaf-g0-0000", "group-g1", "leaf-g1-0000"]
        assert any("First title" in desc for _, desc in client.patched)
        assert sharder.summary()["n_leaves"] == 2
        assert sharder.summary()["manifest_docs"] == 2

    import asyncio

    asyncio.run(scenario())

    import asyncio as _asyncio

    bad = manifest.with_name("bad")
    bad.write_text('{"dsid":"x"}\n')
    with pytest.raises(RuntimeError, match="needs dsid, router, leaf"):
        _asyncio.run(run.TreeSharder.build(FakeClient(), "root-id", 10, bad))


def _retry_ask_handler(
    rows: list[dict[str, Any]],
    fail: dict[str, int | str],
) -> tuple[Any, dict[str, int]]:
    """Ask responder whose first ``fail[question]`` attempts fail (HTTP status or "timeout")."""
    by_question = {r["question"]: r for r in rows}
    calls: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        q = by_question[body["query"]]
        n = calls.get(q["question_id"], 0) + 1
        calls[q["question_id"]] = n
        mode = fail.get(q["question_id"], 0)
        failures = int(mode) if mode != "timeout" else 1
        if n <= failures:
            if mode == "timeout":
                raise httpx.ReadTimeout("read timed out", request=request)
            status = 503 if n == 1 else 502
            return httpx.Response(status, json={"error": {"code": "generation_unavailable"}})
        return httpx.Response(
            200,
            json={
                "answer": f"Answer for {q['question_id']} [1].",
                "citations": ["c1"],
                "results": [
                    {
                        "chunk_id": "c1",
                        "document_id": "doc-1",
                        "source_id": q["expected_doc_ids"][0],
                        "text": "text",
                    }
                ],
                "routing": {"leaves": [STORE], "laya_consulted": False},
                "strategy": "single",
                "timings_ms": {"total": 7, "generate": 40},
            },
        )

    return handler, calls


def test_transient_503_is_retried_and_recorded_on_the_row(tmp_path: Path) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, [d for r in rows for d in r["expected_doc_ids"]])
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        handler, calls = _retry_ask_handler(rows, {rows[0]["question_id"]: 1})
        mock.post("/api/ask").mock(side_effect=handler)
        rc = run.main(_args(data, corpus, out, "--ingest", "gold", "--retry-backoff", "0,0,0"))
    assert rc == 0
    results = {
        r["question_id"]: r
        for r in (json.loads(x) for x in (out / "results.jsonl").read_text().splitlines())
    }
    first = results[rows[0]["question_id"]]
    assert first["attempts"] == 2
    assert first["stage_errors"] == ["attempt 1: http_503_generation_unavailable"]
    assert "error" not in first
    assert results[rows[1]["question_id"]]["attempts"] == 1
    assert results[rows[1]["question_id"]]["stage_errors"] == []
    assert calls[rows[0]["question_id"]] == 2
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_errors"] == 0 and meta["retry_backoff"] == "0,0,0"


def test_read_timeout_is_retried(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        handler, calls = _retry_ask_handler(rows, {rows[0]["question_id"]: "timeout"})
        mock.post("/api/ask").mock(side_effect=handler)
        assert (
            run.main(_args(data, corpus, out, "--ingest", "gold", "--retry-backoff", "0,0,0")) == 0
        )
    row = json.loads((out / "results.jsonl").read_text())
    assert row["attempts"] == 2
    assert row["stage_errors"] == ["attempt 1: timeout"]
    assert calls[rows[0]["question_id"]] == 2


def test_retries_exhausted_records_error_kind_and_attempts(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        handler, calls = _retry_ask_handler(rows, {rows[0]["question_id"]: 5})
        mock.post("/api/ask").mock(side_effect=handler)
        assert (
            run.main(
                _args(
                    data,
                    corpus,
                    out,
                    "--ingest",
                    "gold",
                    "--retries",
                    "1",
                    "--retry-backoff",
                    "0,0",
                )
            )
            == 0
        )
    row = json.loads((out / "results.jsonl").read_text())
    assert "error" in row and "HTTP 502" in row["error"]
    assert row["attempts"] == 2
    assert row["error_kind"] == "http_502_generation_unavailable"
    assert row["stage_errors"] == ["attempt 1: http_503_generation_unavailable"]
    assert calls[rows[0]["question_id"]] == 2
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_errors"] == 1


def test_non_transient_http_error_is_not_retried(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        mock.post("/api/ask").respond(422, json={"error": {"code": "invalid_input"}})
        assert (
            run.main(_args(data, corpus, out, "--ingest", "gold", "--retry-backoff", "0,0,0")) == 0
        )
    row = json.loads((out / "results.jsonl").read_text())
    assert row["attempts"] == 1
    assert row["error_kind"] == "http_422_invalid_input"
    assert row["stage_errors"] == []


def test_response_expansion_fallback_is_recorded_in_stage_errors(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        handler, _ = _retry_ask_handler(rows, {})
        base = handler

        def with_fallback(request: httpx.Request) -> httpx.Response:
            resp = base(request)
            payload = json.loads(resp.content)
            payload["expansion"] = {"fallback": "expansion: no JSON object in reply"}
            return httpx.Response(200, json=payload)

        mock.post("/api/ask").mock(side_effect=with_fallback)
        assert run.main(_args(data, corpus, out, "--ingest", "gold")) == 0
    row = json.loads((out / "results.jsonl").read_text())
    assert row["stage_errors"] == ["expansion_fallback: expansion: no JSON object in reply"]
    assert row["attempts"] == 1


def test_prefilter_recall_is_recorded_beside_cited_recall(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    gold = rows[0]["expected_doc_ids"][0]
    corpus = _make_corpus(tmp_path, [gold])
    out = tmp_path / "out"
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "answer": "Answered from the other document [2].",
                    "citations": ["c2"],
                    "results": [
                        {
                            "chunk_id": "c1",
                            "document_id": "doc-gold",
                            "source_id": gold,
                            "text": "gold text",
                        },
                        {
                            "chunk_id": "c2",
                            "document_id": "doc-other",
                            "source_id": "dsid_other",
                            "text": "other text",
                        },
                    ],
                    "routing": {"leaves": [STORE], "laya_consulted": False},
                    "strategy": "single",
                    "timings_ms": {"total": 7, "generate": 40},
                },
            )

        mock.post("/api/ask").mock(side_effect=handler)
        assert run.main(_args(data, corpus, out, "--ingest", "gold", "--cited-docs-only")) == 0
    row = json.loads((out / "results.jsonl").read_text())
    # cited recall: only the cited document counts
    assert row["doc_recall"] == 0.0
    assert row["n_gold_retrieved"] == 0
    assert row["n_documents_retrieved"] == 1
    # pre-filter recall: the gold document was retrieved before the citation filter
    assert row["doc_recall_retrieved"] == 1.0
    assert row["n_gold_retrieved_prefilter"] == 1
    assert row["n_documents_retrieved_prefilter"] == 2
    assert row["invalid_extra_docs_prefilter"] == 1


def test_retry_arguments_are_validated() -> None:
    with pytest.raises(SystemExit):
        run.parse_args(["--corpus", "x.zip", "--no-score", "--out", "o", "--retries", "-1"])
    with pytest.raises(SystemExit):
        run.parse_args(["--corpus", "x.zip", "--no-score", "--out", "o", "--retry-backoff", "x"])
    with pytest.raises(SystemExit):
        run.parse_args(["--corpus", "x.zip", "--no-score", "--out", "o", "--retry-backoff", "-1"])
    args = run.parse_args(["--corpus", "x.zip", "--no-score", "--out", "o"])
    assert args.retries == 3
    assert args.retry_backoff_s == (5.0, 20.0, 60.0)


def test_every_question_saves_its_trace_and_document_lists(tmp_path: Path) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    gold = [d for r in rows for d in r["expected_doc_ids"]]
    corpus = _make_corpus(tmp_path, gold)
    out = tmp_path / "out"
    ids: dict[str, str] = {}
    bodies: list[dict[str, Any]] = []

    def ask(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if body["query"] == rows[1]["question"]:
            return httpx.Response(200, json={"answer": "A.", "results": []})
        document = ids[gold[0]]
        return httpx.Response(
            200,
            json={
                "answer": "A [2].",
                "citations": ["c2"],
                "results": [
                    {"chunk_id": "c1", "document_id": document, "text": "never stored"},
                    {"chunk_id": "c2", "document_id": "other"},
                ],
                "documents": [{"number": 1, "document_id": "other", "title": "never stored"}],
                "trace": {"version": 1},
            },
        )

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        seen = _ingest_recorder(mock)
        mock.post("/api/ask").mock(side_effect=ask)

        class Ids(dict[str, str]):
            def __missing__(self, dsid: str) -> str:
                return f"doc-{[b['source_id'] for b in seen].index(dsid) + 1}"

        ids = Ids()
        assert run.main(_args(data, corpus, out, "--ingest", "gold", "--cited-docs-only")) == 0

    assert all(body["trace"] is True for body in bodies)
    traces = load_traces(out)
    first, second = (traces[r["question_id"]] for r in rows)
    assert first["gold_documents"] == {gold[0]: [ids[gold[0]]]}
    # The whole final list, though only the second document was cited.
    assert first["final_documents"] == [ids[gold[0]], "other"]
    assert first["prompt_documents"] == ["other"]
    assert first["cited_documents"] == ["other"]
    assert first["trace"] == {"version": 1}
    assert "never stored" not in json.dumps(first)
    # A server that sends neither the trace nor the prompt documents is recorded as silent.
    assert second["trace"] is None and second["prompt_documents"] is None
    assert second["gold_documents"] == {gold[1]: [ids[gold[1]]]}
    results = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert [r["traced"] for r in results] == [True, False]
    assert json.loads((out / "meta.json").read_text())["n_traced"] == 1


def test_a_failed_question_does_not_keep_an_earlier_runs_trace(tmp_path: Path) -> None:
    rows = _first_rows(1)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, rows[0]["expected_doc_ids"])
    out = tmp_path / "out"
    save_trace(out, {"question_id": rows[0]["question_id"]})
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        mock.post("/api/ask").respond(422, json={"error": {"code": "invalid_input"}})
        assert run.main(_args(data, corpus, out, "--ingest", "gold")) == 0
    assert load_traces(out) == {}


def test_ids_select_questions_and_keep_the_store_of_the_data_file(tmp_path: Path) -> None:
    rows = _first_rows(3)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, [d for r in rows for d in r["expected_doc_ids"]])
    ids = tmp_path / "set.json"
    ids.write_text(json.dumps([rows[2]["question_id"], rows[0]["question_id"]]))
    args = _args(data, corpus, tmp_path / "out", "--ingest", "gold", "--ids", str(ids))
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_tree(mock)
        _ingest_recorder(mock)
        handler, bodies = _ask_responder(rows)
        mock.post("/api/ask").mock(side_effect=handler)
        assert run.main(args) == 0
    assert [b["query"] for b in bodies] == [rows[0]["question"], rows[2]["question"]]
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert meta["store_name"] == "enterpriserag-questions" and meta["ids"] == [str(ids)]

    ids.write_text('["qst_9999"]')
    with pytest.raises(RuntimeError, match="qst_9999"):
        run.select_questions(run.parse_args(args), load_questions(data))


def test_drop_torn_tail_keeps_every_complete_line(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    whole = "".join(json.dumps({"n": i, "pad": "x" * 50_000}) + "\n" for i in range(3))
    for tail in ("", '{"n": 3', '{"n": 3, "pad": "' + "y" * 200_000):
        path.write_text(whole + tail)
        run._drop_torn_tail(path)
        assert path.read_text() == whole
    path.write_text('{"n": 0')
    run._drop_torn_tail(path)
    assert path.read_text() == ""
    run._drop_torn_tail(tmp_path / "absent.jsonl")


def test_resume_keeps_the_snapshot_rows_of_the_first_run(tmp_path: Path, monkeypatch: Any) -> None:
    rows = _first_rows(2)
    data = _subset_questions(tmp_path, rows)
    corpus = _make_corpus(tmp_path, [d for r in rows for d in r["expected_doc_ids"]])
    snap = tmp_path / "snapshot.jsonl"
    monkeypatch.setattr(run.PgCorpus, "documents_by_source_id", lambda _self, _ids: {})
    args = _args(data, corpus, tmp_path / "out", "--ingest", "gold", "--snapshot-out", str(snap))
    for fail_on_call, extra in ((2, ["--retries", "0"]), (None, ["--resume"])):
        with respx.mock(base_url=BASE, assert_all_called=False) as mock:
            _mock_tree(mock)
            _ingest_recorder(mock)
            handler, _ = _ask_responder(rows, fail_on_call=fail_on_call)
            mock.post("/api/ask").mock(side_effect=handler)
            assert run.main([*args, *extra]) == 0
        assert len(load_snapshot(snap)) == (1 if fail_on_call else 2)
