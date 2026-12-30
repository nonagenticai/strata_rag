"""replay_retrieval.py: selector-log parsing, query-only replay, funnel, snapshot building."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import respx

import replay_retrieval
from snapshot import Chunk, Doc
from strata_client import DocIndex, map_results_to_dsids

BASE = "http://strata.test"
ROOT = "00000000-0000-7000-8000-000000000001"
STORE = "00000000-0000-7000-8000-0000000000aa"
DOC_A = "11111111-1111-7111-8111-111111111111"
DOC_B = "22222222-2222-7222-8222-222222222222"
DOC_C = "33333333-3333-7333-8333-333333333333"
GOLD = "dsid_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
OTHER = "dsid_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"


def _questions(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def _q(qid: str, question: str, gold: str = GOLD) -> dict[str, Any]:
    return {
        "question_id": qid,
        "question_type": "semantic",
        "source_types": ["slack"],
        "question": question,
        "expected_doc_ids": [gold],
        "gold_answer": "gold",
        "answer_facts": ["fact"],
    }


def test_parse_selector_log_reads_ansi_colored_shortlist_chosen_and_screen(
    tmp_path: Path,
) -> None:
    log = (
        "\x1b[2m2026-12-26T11:12:34Z\x1b[0m \x1b[34mDEBUG\x1b[0m "
        "\x1b[2mstrata::selector\x1b[0m: llm selector shortlist question=What is X? "
        f"shortlist=[{DOC_A}, {DOC_B}] chosen=[{DOC_B}]\n"
        "\x1b[2m2026-12-26T11:12:35Z\x1b[0m \x1b[34mDEBUG\x1b[0m "
        "\x1b[2mstrata::selector\x1b[0m: cross-encoder screen question=What is X? "
        f"screened=20 top=[{DOC_A}, {DOC_B}]\n"
        "some unrelated log line\n"
    )
    path = tmp_path / "selector.log"
    path.write_text(log)
    traces = replay_retrieval.parse_selector_log(path)
    t = traces["What is X?"]
    assert t.shortlist == [DOC_A, DOC_B]
    assert t.chosen == [DOC_B]
    assert t.screened == 20 and t.screen_top == [DOC_A, DOC_B]


def test_parse_selector_log_reads_per_part_rankings_with_scores(tmp_path: Path) -> None:
    log = (
        "\x1b[2m2026-12-30T02:00:45Z\x1b[0m \x1b[34mDEBUG\x1b[0m "
        "\x1b[2mstrata::selector\x1b[0m: cross-encoder screen ranked "
        "question=What is X? part=0 parts=2 "
        f"ranked={DOC_A}:0.9651,{DOC_B}:0.4713\n"
        "\x1b[2m2026-12-30T02:00:45Z\x1b[0m \x1b[34mDEBUG\x1b[0m "
        "\x1b[2mstrata::selector\x1b[0m: cross-encoder screen ranked "
        "question=What is X? part=1 parts=2 "
        f"ranked={DOC_C}:0.0508\n"
        "\x1b[2m2026-12-30T02:00:45Z\x1b[0m \x1b[34mDEBUG\x1b[0m "
        "\x1b[2mstrata::selector\x1b[0m: cross-encoder final ranked "
        "question=What is X? part=0 parts=1 "
        f"ranked={DOC_B}:0.9500,{DOC_A}:0.4200\n"
    )
    path = tmp_path / "podlog.txt"
    path.write_text(log, encoding="utf-8")
    t = replay_retrieval.parse_selector_log(path)["What is X?"]
    assert t.screen_ranked == [DOC_A, DOC_B, DOC_C]
    assert t.screen_scores == {DOC_A: 0.9651, DOC_B: 0.4713, DOC_C: 0.0508}
    assert t.screen_parts == 2 and t.screen_parts_seen == 2
    assert t.final_ce_ranked == [DOC_B, DOC_A]
    assert t.final_ce_scores == {DOC_B: 0.95, DOC_A: 0.42}
    assert t.final_ce_parts == 1 and t.final_ce_parts_seen == 1


def test_parse_selector_log_reports_missing_parts_from_a_truncated_log(tmp_path: Path) -> None:
    # A rotated/truncated capture can hold only some of the declared parts.
    log = (
        "DEBUG strata::selector: cross-encoder screen ranked question=What is X? "
        f"part=0 parts=25 ranked={DOC_A}:0.9\n"
    )
    path = tmp_path / "podlog.txt"
    path.write_text(log, encoding="utf-8")
    t = replay_retrieval.parse_selector_log(path)["What is X?"]
    assert t.screen_parts == 25 and t.screen_parts_seen == 1
    assert t.screen_ranked == [DOC_A]


def test_first_pos_finds_the_first_matching_id() -> None:
    assert replay_retrieval._first_pos(["a", "b", "c"], {"c", "b"}) == 1
    assert replay_retrieval._first_pos(["a"], {"z"}) is None
    # Unmapped (None) entries keep their slot: the returned index is the original position.
    assert replay_retrieval._first_pos(["a", None, "b"], {"b"}) == 2
    assert replay_retrieval._first_pos([None, "a"], {"a"}) == 1
    assert replay_retrieval._first_pos([None], {"a"}) is None


def _mock_strata(mock: respx.MockRouter, results: list[dict[str, Any]]) -> None:
    mock.get("/health").respond(200, json={"status": "ok"})
    mock.get("/api/stores").respond(
        200,
        json={
            "stores": [
                {"id": ROOT, "parent_id": None, "kind": "router", "name": "library"},
                {"id": STORE, "parent_id": ROOT, "kind": "leaf", "name": "enterpriserag-questions"},
            ]
        },
    )
    mock.post("/api/query").respond(
        200,
        json={
            "results": results,
            "routing": {"leaves": [STORE], "laya_consulted": False},
            "timings_ms": {"embed": 1, "route": 0, "search": 2, "rerank": 3, "total": 6},
        },
    )


def test_replay_writes_results_with_gold_positions(tmp_path: Path) -> None:
    questions = _questions(tmp_path, [_q("qst_0001", "What is X?")])
    out = tmp_path / "out"
    results = [
        {
            "chunk_id": "c1",
            "document_id": DOC_B,
            "source_id": OTHER,
            "ord": 0,
            "text": "other",
            "source": "slack",
            "title": "t",
            "store_path": ["r", "l"],
            "page_start": None,
            "page_end": None,
        },
        {
            "chunk_id": "c2",
            "document_id": DOC_A,
            "source_id": GOLD,
            "ord": 2,
            "text": "gold",
            "source": "slack",
            "title": "t",
            "store_path": ["r", "l"],
            "page_start": None,
            "page_end": None,
        },
    ]
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_strata(mock, results)
        rc = replay_retrieval.main(
            [
                "--base-url",
                BASE,
                "--questions",
                str(questions),
                "--out",
                str(out),
                "--retry-backoff",
                "0,0,0",
                "--expand",
                "--llm-rerank",
            ]
        )
    assert rc == 0
    row = json.loads((out / "results.jsonl").read_text())
    assert row["question_id"] == "qst_0001"
    assert row["n_gold"] == 1 and row["n_gold_retrieved"] == 1
    assert row["doc_recall"] == 1.0
    assert row["gold_positions"] == {GOLD: 1}
    assert row["n_results"] == 2 and row["n_documents_retrieved"] == 2
    assert row["attempts"] == 1 and row["stage_errors"] == []
    meta = json.loads((out / "meta.json").read_text())
    assert meta["store_id"] == STORE and meta["n_questions"] == 1
    assert meta["config"]["expand"] is True and meta["config"]["llm_rerank"] is True


def test_replay_oracle_sources_sends_gold_source_types_and_is_recorded(tmp_path: Path) -> None:
    questions = _questions(tmp_path, [_q("qst_0001", "What is X?")])
    out = tmp_path / "out"
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "results": [],
                "routing": {"leaves": [STORE], "laya_consulted": False},
                "timings_ms": {"embed": 1, "route": 0, "search": 2, "rerank": 3, "total": 6},
            },
        )

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        mock.get("/health").respond(200, json={"status": "ok"})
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
        mock.post("/api/query").mock(side_effect=handler)
        rc = replay_retrieval.main(
            [
                "--base-url",
                BASE,
                "--questions",
                str(questions),
                "--out",
                str(out),
                "--retry-backoff",
                "0,0,0",
                "--oracle-sources",
            ]
        )
    assert rc == 0
    (body,) = bodies
    assert body["sources"] == ["slack"]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["config"]["oracle_sources"] is True


def test_replay_records_errors_and_retries(tmp_path: Path) -> None:
    questions = _questions(tmp_path, [_q("qst_0001", "What is X?")])
    out = tmp_path / "out"
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"code": "upstream_unavailable"}})
        return httpx.Response(422, json={"error": {"code": "invalid_input"}})

    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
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
        mock.post("/api/query").mock(side_effect=handler)
        assert (
            replay_retrieval.main(
                [
                    "--base-url",
                    BASE,
                    "--questions",
                    str(questions),
                    "--out",
                    str(out),
                    "--retry-backoff",
                    "0,0,0",
                ]
            )
            == 0
        )
    row = json.loads((out / "results.jsonl").read_text())
    assert "error" in row
    assert row["attempts"] == 2
    assert row["error_kind"] == "http_422_invalid_input"
    assert row["stage_errors"] == ["attempt 1: http_503_upstream_unavailable"]
    assert calls["n"] == 2


def test_funnel_maps_log_uuids_to_dsids(tmp_path: Path, monkeypatch: Any) -> None:
    questions = _questions(tmp_path, [_q("qst_0001", "What is X?")])
    out = tmp_path / "out"
    log = tmp_path / "podlog.txt"
    log.write_text(
        "2026-12-26T11:12:34Z DEBUG strata::selector: llm selector shortlist question=What is X? "
        f"shortlist=[{DOC_B}, {DOC_A}] chosen=[{DOC_A}]\n"
    )
    results = [
        {
            "chunk_id": "c1",
            "document_id": DOC_A,
            "source_id": GOLD,
            "ord": 0,
            "text": "gold",
            "source": "slack",
            "title": "t",
            "store_path": ["r", "l"],
            "page_start": None,
            "page_end": None,
        },
    ]
    mapping = {DOC_A: GOLD, DOC_B: OTHER}

    def fake_mapping(self: Any, ids: list[str]) -> dict[str, str]:
        return {i: mapping[i] for i in ids if i in mapping}

    monkeypatch.setattr(replay_retrieval.PgCorpus, "source_ids_by_document_id", fake_mapping)
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_strata(mock, results)
        rc = replay_retrieval.main(
            [
                "--base-url",
                BASE,
                "--questions",
                str(questions),
                "--out",
                str(out),
                "--server-log",
                str(log),
            ]
        )
    assert rc == 0
    funnel = json.loads((out / "funnel.jsonl").read_text())
    assert funnel["question_id"] == "qst_0001" and funnel["traced"] is True
    assert funnel["shortlist_size"] == 2 and funnel["gold_shortlist_pos"] == 1
    assert funnel["chosen_size"] == 1 and funnel["gold_chosen_pos"] == 0
    assert funnel["screened"] is None
    assert funnel["gold_screen_pos"] is None and funnel["gold_final_ce_pos"] is None
    assert funnel["parts"] is None and funnel["parts_seen"] == 0


def test_funnel_records_screen_and_final_ce_rankings_with_scores(
    tmp_path: Path, monkeypatch: Any
) -> None:
    questions = _questions(tmp_path, [_q("qst_0001", "What is X?")])
    out = tmp_path / "out"
    log = tmp_path / "podlog.txt"
    log.write_text(
        "2026-12-30T02:00:45Z DEBUG strata::selector: cross-encoder screen ranked "
        f"question=What is X? part=0 parts=2 ranked={DOC_B}:0.9000,{DOC_A}:0.5000\n"
        "2026-12-30T02:00:45Z DEBUG strata::selector: cross-encoder screen ranked "
        f"question=What is X? part=1 parts=2 ranked={DOC_C}:0.1000\n"
        "2026-12-30T02:00:45Z DEBUG strata::selector: cross-encoder final ranked "
        f"question=What is X? part=0 parts=1 ranked={DOC_A}:0.8000,{DOC_B}:0.2000\n"
        "2026-12-30T02:00:45Z DEBUG strata::selector: llm selector shortlist "
        f"question=What is X? shortlist=[{DOC_C}, {DOC_A}] chosen=[{DOC_A}]\n"
    )
    results = [
        {
            "chunk_id": "c1",
            "document_id": DOC_A,
            "source_id": GOLD,
            "ord": 0,
            "text": "gold",
            "source": "slack",
            "title": "t",
            "store_path": ["r", "l"],
            "page_start": None,
            "page_end": None,
        },
    ]
    mapping = {DOC_A: GOLD, DOC_B: OTHER}

    def fake_mapping(self: Any, ids: list[str]) -> dict[str, str]:
        return {i: mapping[i] for i in ids if i in mapping}

    monkeypatch.setattr(replay_retrieval.PgCorpus, "source_ids_by_document_id", fake_mapping)
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        _mock_strata(mock, results)
        rc = replay_retrieval.main(
            [
                "--base-url",
                BASE,
                "--questions",
                str(questions),
                "--out",
                str(out),
                "--server-log",
                str(log),
            ]
        )
    assert rc == 0
    funnel = json.loads((out / "funnel.jsonl").read_text())
    # DOC_C is unmapped and keeps slot 0 in the shortlist: the gold position is 1, not 0.
    assert funnel["gold_shortlist_pos"] == 1
    assert funnel["gold_chosen_pos"] == 0
    assert funnel["gold_screen_pos"] == 1
    assert funnel["gold_screen_score"] == 0.5
    assert funnel["gold_final_ce_pos"] == 0
    assert funnel["gold_final_ce_score"] == 0.8
    assert funnel["parts"] == 2 and funnel["parts_seen"] == 2
    assert funnel["screen_parts"] == 2 and funnel["screen_parts_seen"] == 2
    assert funnel["final_ce_parts"] == 1 and funnel["final_ce_parts_seen"] == 1


def test_snapshot_from_results_expands_document_chunks(tmp_path: Path) -> None:
    class FakeCorpus:
        def documents_by_source_id(self, ids: list[str]) -> dict[str, Doc]:
            return {
                GOLD: Doc(
                    dsid=GOLD,
                    source="github",
                    title="Issue",
                    store_path=("root", "leaf"),
                    chunks=(Chunk(0, "c0"), Chunk(1, "c1"), Chunk(2, "c2")),
                    ranked_ords=(0,),
                )
            }

    results = [
        {"chunk_id": "c", "document_id": DOC_A, "source_id": GOLD, "ord": 1, "text": "c1"},
    ]
    from questions import load_questions

    q = load_questions(_questions(tmp_path, [_q("qst_0001", "What is X?")]))[0]
    snap = replay_retrieval.snapshot_from_results(q, results, [GOLD], FakeCorpus())
    assert snap is not None
    assert [d.dsid for d in snap.documents] == [GOLD]
    assert snap.documents[0].ranked_ords == (1,)
    assert [c.text for c in snap.documents[0].chunks] == ["c0", "c1", "c2"]


def test_snapshot_from_results_uses_the_chosen_collision_alias(tmp_path: Path) -> None:
    class FakeCorpus:
        def documents_by_source_id(self, ids: list[str]) -> dict[str, Doc]:
            return {
                i: Doc(
                    dsid=i,
                    source="github",
                    title="Issue",
                    store_path=("root", "leaf"),
                    chunks=(Chunk(0, "c0"), Chunk(1, "c1"), Chunk(2, "c2")),
                    ranked_ords=(0,),
                )
                for i in ids
            }

    # Two ERB dsids collide on the same strata document (same document_id DOC_A); the raw
    # result carries the first ingest's source_id (GOLD) while the collision-aware mapping
    # credits the gold alias (OTHER).
    results = [
        {"chunk_id": "c", "document_id": DOC_A, "source_id": GOLD, "ord": 2, "text": "c2"},
    ]
    index = DocIndex()
    index.add(DOC_A, GOLD, "created")
    index.add(DOC_A, OTHER, "existing")
    chosen: dict[str, str] = {}
    doc_ids = map_results_to_dsids(results, index, [OTHER], doc_dsids=chosen)
    assert doc_ids == [OTHER]
    assert chosen == {DOC_A: OTHER}

    from questions import load_questions

    q = load_questions(_questions(tmp_path, [_q("qst_0001", "What is X?", gold=OTHER)]))[0]
    snap = replay_retrieval.snapshot_from_results(q, results, doc_ids, FakeCorpus(), chosen)
    assert snap is not None
    assert [d.dsid for d in snap.documents] == [OTHER]
    # The collided alias keeps the order and the ranked ord the retrieval returned.
    assert snap.documents[0].ranked_ords == (2,)
