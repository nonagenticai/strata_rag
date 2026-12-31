"""ann_recall.py: comparing the half-precision scan with the float32 scan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

import ann_recall

TRUTH = [("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)]


class FakeDb:
    """Answers the float32 scan with TRUTH and the half-precision scan with ``half``."""

    def __init__(self, half: list[tuple[str, float]], vectors: int = 9, ms: float = 12.5) -> None:
        self.half = half
        self.vectors = vectors
        self.ms = ms
        self.statements: list[str] = []

    def _query(self, sql: str) -> str:
        self.statements.append(sql)
        if "EXPLAIN" in sql:
            return json.dumps([{"Execution Time": self.ms}])
        if "json_build_object" in sql:
            return json.dumps({"chunks": 9, "vectors": self.vectors})
        rows = self.half if "chunk_vectors" in sql else TRUTH
        questions = sql.count("max(1 - (")
        return "\n".join(f"{q}|{d}|{s}" for q in range(questions) for d, s in rows)


def _measure(db: FakeDb, questions: int = 1, **options: Any) -> dict[str, Any]:
    vectors = {f"q{i}": [1.0, 0.0] for i in range(questions)}
    return ann_recall.measure(
        db, vectors, **{"depths": [2, 4], "together": 4, "workers": None, **options}
    )


def test_a_swap_inside_the_depth_costs_nothing_and_a_lost_document_does() -> None:
    swapped = [("b", 0.8001), ("a", 0.8), ("c", 0.7), ("x", 0.65)]
    report = _measure(FakeDb(swapped))
    assert report["overlap"]["2"]["mean"] == 1.0
    assert report["overlap"]["4"] == {"mean": 0.75, "min": 0.75, "worst_question": "q0"}
    assert report["largest_similarity_change"] == pytest.approx(0.1)
    assert ann_recall.failures(report, 0.999, None) == ["overlap at 4 is 0.75000, below 0.999"]


def test_every_question_is_compared_and_only_full_groups_are_timed() -> None:
    db = FakeDb(TRUTH)
    report = _measure(db, questions=6, together=4, workers=3)
    assert report["questions"] == 6
    explained = [s for s in db.statements if "EXPLAIN" in s]
    assert len(explained) == 2  # half and float32 of the group of four
    assert all(s.count("max(1 - (") == 4 for s in explained)
    assert all("max_parallel_workers_per_gather = 3" in s for s in db.statements)
    assert ann_recall.failures(report, 0.999, 3000) == []


def test_an_unfinished_backfill_and_a_slow_scan_fail() -> None:
    report = _measure(FakeDb(TRUTH, vectors=5, ms=4000.0))
    reasons = ann_recall.failures(report, 0.999, 3000)
    assert reasons == [
        "5 vectors for 9 chunks: backfill first",
        "the median scan took 4000 ms, above 3000",
    ]


def test_the_scan_ends_every_order_in_the_document_id() -> None:
    sql = ann_recall.scan_sql(ann_recall.HALF, "halfvec", [[1.0, 0.5], [0.0, 1.0]], 7)
    assert sql.count("'[1.0, 0.5]'::halfvec(1024)") == 1
    assert sql.count("DESC, document_id LIMIT 7)") == 2
    assert sql.endswith("ORDER BY q, sim DESC, document_id")


@respx.mock
def test_embed_keeps_the_question_order_whatever_order_the_server_answers_in() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        rows = [{"index": i, "embedding": [float(t)]} for i, t in enumerate(texts)]
        return httpx.Response(200, json={"data": rows[::-1]})

    route = respx.post("http://embed.test/v1/embeddings").mock(side_effect=answer)
    texts = {f"q{i}": str(i) for i in range(40)}
    vectors = ann_recall.embed("http://embed.test", "m", texts, "secret")
    assert vectors == {f"q{i}": [float(i)] for i in range(40)}
    assert route.call_count == 2
    assert route.calls[0].request.headers["authorization"] == "Bearer secret"


def test_main_writes_the_report_and_exits_with_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vectors = tmp_path / "v.jsonl"
    vectors.write_text('{"id": "q", "vector": [1, 0]}\n')
    out = tmp_path / "out.json"
    args = ["--vectors", str(vectors), "--depths", "4", "--out", str(out)]
    monkeypatch.setattr(ann_recall, "PgCorpus", lambda **_: FakeDb(TRUTH))
    assert ann_recall.main(args) == 0
    assert json.loads(out.read_text())["overlap"]["4"]["mean"] == 1.0
    monkeypatch.setattr(ann_recall, "PgCorpus", lambda **_: FakeDb(TRUTH[:2]))
    assert ann_recall.main(args) == 1
