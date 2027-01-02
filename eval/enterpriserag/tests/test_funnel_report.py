"""funnel_report.py: the stage that lost a document, and differences that are only noise."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

import funnel_report
from trace_store import save_trace

TRACE = json.loads((Path(__file__).parent / "fixtures" / "query_trace.json").read_text())
D7, D8, D9 = TRACE["documents"]


def _row(qid: str = "qst_0001", **changes: Any) -> dict[str, Any]:
    row = {
        "question_id": qid,
        "question_type": "basic",
        "gold_documents": {"dsid_a": [D8]},
        "final_documents": [D8, D7],
        "final_dsids": {},
        "prompt_documents": [D8, D7],
        "cited_documents": [D8],
        "latency_ms_e2e": 1000.0,
        "timings_ms": None,
        "trace": TRACE,
    }
    return row | changes


def _lost(document_id: str, **changes: Any) -> str:
    return funnel_report.lost_at(funnel_report.read_funnel(_row(**changes)), {document_id})


def test_each_document_is_charged_to_the_cut_that_lost_it() -> None:
    assert _lost(D8) == "not lost"
    # Kept by the judge and returned, but left out of the prompt: the trace overrules `documents`.
    assert _lost(D7) == "prompt"
    assert _lost(D9) == "passages"
    assert _lost("never seen") == "search"


def test_a_trace_of_before_the_scores_and_verdicts_gives_the_same_report() -> None:
    def without(entry: dict[str, Any], *names: str) -> dict[str, Any]:
        return {name: value for name, value in entry.items() if name not in names}

    old = without(TRACE, "rewrites", "parts", "replies") | {
        "signals": [without(signal, "scores") for signal in TRACE["signals"]],
        "passages": [without(p, "start", "end", "score") for p in TRACE["passages"]],
        "judged": without(TRACE["judged"], "verdicts"),
    }
    assert funnel_report.report_run({"q": _row(trace=old)}) == funnel_report.report_run(
        {"q": _row()}
    )


def test_a_document_missing_from_a_cut_signal_list_may_still_have_been_found() -> None:
    signals = [{**TRACE["signals"][0], "found": 5000}]
    cut = {**TRACE, "signals": signals}
    assert _lost("never seen", trace=cut) == "search, or below the traced depth"


def test_a_document_a_later_stage_brought_back_is_not_lost_earlier() -> None:
    # As a second retrieval round would: absent from the scored list, cited in the end.
    scored = [entry for entry in TRACE["scored"] if entry["document"] != 1]
    assert _lost(D8, trace={**TRACE, "scored": scored}) == "not lost"


def test_a_stage_that_did_not_run_loses_nothing() -> None:
    trace = {**TRACE, "judged": None, "scored": None}
    funnel = funnel_report.read_funnel(_row(trace=trace))
    assert "judge_read" not in funnel.cuts and "scored" not in funnel.cuts
    assert funnel_report.lost_at(funnel, {D8}) == "not lost"


def test_without_a_trace_the_saved_lists_still_place_the_loss() -> None:
    assert _lost(D7, trace=None) == "cited"
    assert _lost(D9, trace=None) == "final"
    assert _lost(D9, trace=None, prompt_documents=None, cited_documents=None) == "final"


def test_the_summary_counts_losses_recall_depth_and_time() -> None:
    rows = [
        _row(gold_documents={"dsid_a": [D8], "dsid_b": [D9]}),
        _row("qst_0002", gold_documents={"dsid_c": []}),
        _row("qst_0003", gold_documents={}, question_type="high_level"),
    ]
    report = funnel_report.report_run({row["question_id"]: row for row in rows})
    total = report["all"]
    assert total["lost_at"] == {"not lost": 1, "passages": 1, "unknown id": 1}
    # A gold document with no known id is no evidence of recall, so only the first row counts.
    assert total["recall"]["candidates"] == {"questions": 1, "mean": 1.0}
    assert total["recall"]["passages"]["mean"] == 0.5
    assert total["recall_at_depth"]["candidates"]["10"] == 1.0
    assert total["seconds"]["candidates"]["median"] == 0.002
    assert total["seconds"]["total"]["median"] == 0.006
    assert total["times_not_adding_up"] == 0
    assert total["degraded_questions"] == {"judge": 3}
    assert report["high_level"]["gold_documents"] == 0
    text = funnel_report.format_run(report)
    assert "unknown id" in text and "judge_kept" in text


def test_the_time_budget_and_what_it_skipped_are_shown() -> None:
    before_budgets = {k: v for k, v in TRACE.items() if k not in ("budget_ms", "skipped")}
    rows = [
        _row(),
        _row("qst_0002", trace={**TRACE, "budget_ms": 600_000, "skipped": []}),
        _row("qst_0003", trace=before_budgets),
        _row("qst_0004", trace=None),
    ]
    report = funnel_report.report_run({row["question_id"]: row for row in rows})
    assert report["all"]["budget_ms"] == {"90000": 1, "600000": 1}
    assert report["all"]["skipped_questions"] == {"extra round": 1}
    text = funnel_report.format_run(report)
    assert "time budget (questions): 90 s (1), 600 s (1)" in text
    assert "left no time for a stage: extra round 1" in text

    old = funnel_report.format_run(funnel_report.report_run({"qst_0003": rows[2]}))
    assert "budget" not in old


def test_t_quantile_matches_the_tables() -> None:
    assert funnel_report.t_quantile_975(9) == pytest.approx(2.2622, abs=2e-3)
    assert funnel_report.t_quantile_975(59) == pytest.approx(2.0010, abs=1e-3)
    assert funnel_report.t_quantile_975(499) == pytest.approx(1.9647, abs=1e-3)


def test_a_redraft_of_500_answers_is_within_noise_and_a_real_gain_is_not() -> None:
    rng = random.Random(7)
    noise = [rng.gauss(0, funnel_report.REDRAFT_SD) for _ in range(500)]
    mean = sum(noise) / len(noise)
    centred = [d - mean for d in noise]

    small = funnel_report.paired_difference([d + 1.0 for d in centred])
    assert 0.7 < small["standard_error"] < 1.0
    assert small["verdict"] == "within noise"
    assert funnel_report.paired_difference([d + 4.0 for d in centred])["verdict"] == "better"
    assert funnel_report.paired_difference([d - 4.0 for d in centred])["verdict"] == "worse"
    slower = funnel_report.paired_difference([d + 4.0 for d in centred], higher_is_better=False)
    assert slower["verdict"] == "worse"


def test_few_or_equal_questions_never_claim_a_difference() -> None:
    assert "too few" in funnel_report.paired_difference([100.0] * 9)["verdict"]
    assert funnel_report.paired_difference([0.0] * 20)["verdict"] == "identical on every question"
    one_flip = funnel_report.paired_difference([100.0] + [0.0] * 59)
    assert one_flip["verdict"] == "within noise"


def _save_run(path: Path, rows: list[dict[str, Any]], scores: dict[str, float]) -> None:
    for row in rows:
        save_trace(path, row)
    scored = [
        {"question_id": q, "answer_correct": s > 0, "completeness_pct": s}
        for q, s in scores.items()
    ]
    (path / "score.json").write_text(json.dumps({"question_scores": scored}))


def test_two_runs_compare_on_the_questions_both_answered(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = [f"qst_{i:04d}" for i in range(1, 13)]
    before = [_row(q, final_documents=[D7], cited_documents=[]) for q in ids]
    after = [_row(q, latency_ms_e2e=500.0) for q in ids[:-1]]
    _save_run(tmp_path / "before", before, dict.fromkeys(ids, 0.0))
    _save_run(tmp_path / "after", after, dict.fromkeys(ids[:-1], 100.0))
    (tmp_path / "after" / "results.jsonl").write_text(
        json.dumps({"question_id": ids[-1], "error": "x"}) + "\n"
    )
    out = tmp_path / "report.json"
    argv = [str(tmp_path / "after"), "--baseline", str(tmp_path / "before"), "--json", str(out)]
    assert funnel_report.main(argv) == 0

    comparison = json.loads(out.read_text())["comparison"]
    assert comparison["questions"] == 11 and comparison["only_before"] == [ids[-1]]
    difference = comparison["difference"]["all"]
    assert difference["score"]["mean"] == 100.0 and difference["score"]["verdict"] == "better"
    assert difference["recall final"]["verdict"] == "better"
    assert difference["recall search"]["verdict"] == "identical on every question"
    assert difference["seconds"]["mean"] == -0.5 and difference["seconds"]["verdict"] == "better"
    text = capsys.readouterr().out
    assert "left out, only in the run before: 1" in text
    assert "1 failed questions" in text


def test_a_run_without_traces_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert funnel_report.main([str(tmp_path)]) == 1
    assert "no saved traces" in capsys.readouterr().err
