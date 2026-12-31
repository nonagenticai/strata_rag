"""Where each gold document was lost, from the traces ``run.py`` saved, and whether two runs differ.

    uv run python funnel_report.py runs/funnel
    uv run python funnel_report.py runs/funnel --baseline runs/before --ids data/sets/held_out.json

For one run, per question type:

* the stage at which each gold document was lost: the first cut it did not pass after the last one
  it did. A document that a later stage brought back is therefore not counted as lost earlier;
* recall at every cut: the mean share of a question's gold documents that passed it;
* recall at fixed depths of each ranked list, which says how deep the next stage must read;
* the time of each stage, the time budget, and the stages it left no time for.

The cuts, in order (a cut the trace does not carry is left out, never counted as a loss):

=============  =====================================================================================
``search``      in the list of any signal
``candidates``  among the fused candidates
``passages``    a passage went to the cross-encoder
``scored``      in the scored order
``judge_read``  the judge read it
``judge_kept``  the judge kept it
``final``       in the response's results, before the citation filter
``prompt``      in the answer prompt, whole or reduced
``cited``       cited by the answer
=============  =====================================================================================

Two runs are compared on the questions both answered, question by question, each difference with its
95 % confidence interval. An interval that contains zero is reported as noise.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import paired
from trace_store import load_traces

CUTS = (
    "search",
    "candidates",
    "passages",
    "scored",
    "judge_read",
    "judge_kept",
    "final",
    "prompt",
    "cited",
)
DEPTHS = (10, 40, 100, 200, 600, 1500, 4000)
KEPT = "not lost"
UNKNOWN = "unknown id"
ALL = "all"
# Rewriting 120 answers from the same prompt and documents moved a question's score by this much
# (standard deviation, 2026-12-28). It is the noise two runs differ by when nothing changed.
REDRAFT_SD = 20.6
# Below this many pairs the spread of the differences is itself a guess.
MIN_PAIRS = 10


class ReportError(RuntimeError):
    """A run directory cannot be reported on."""


@dataclass(frozen=True)
class Funnel:
    """One question's lists by document id. A stage the trace does not carry is absent."""

    cuts: dict[str, set[str]]
    """Which documents passed each cut."""
    ranked: dict[str, list[list[str]]]
    """Ranked lists by name; a signal has one per form of the question."""
    search_truncated: bool
    """A signal found more than the trace holds, so "not in search" is not certain."""


def read_funnel(row: Mapping[str, Any]) -> Funnel:
    cuts: dict[str, set[str]] = {}
    ranked: dict[str, list[list[str]]] = {}
    truncated = False
    trace = row.get("trace") or {}
    table = trace.get("documents") or []

    def ids(places: Iterable[int]) -> list[str]:
        return [table[place] for place in places]

    signals = trace.get("signals")
    if signals:
        cuts["search"] = set()
        for signal in signals:
            found = ids(signal["documents"])
            cuts["search"].update(found)
            ranked.setdefault(f"signal {signal['signal']}", []).append(found)
            truncated |= signal.get("found", 0) > len(found)
    if trace.get("candidates") is not None:
        found = ids(trace["candidates"])
        cuts["candidates"] = set(found)
        ranked["candidates"] = [found]
    for cut in ("passages", "scored"):
        if trace.get(cut) is not None:
            cuts[cut] = set(ids(entry["document"] for entry in trace[cut]))
    if "scored" in cuts:
        ranked["scored"] = [ids(entry["document"] for entry in trace["scored"])]
    if trace.get("judged") is not None:
        cuts["judge_read"] = set(ids(trace["judged"]["shown"]))
        cuts["judge_kept"] = set(ids(trace["judged"]["kept"]))
    cuts["final"] = set(row["final_documents"])
    ranked["final"] = [row["final_documents"]]
    if trace.get("prompt") is not None:
        cuts["prompt"] = set(
            ids(entry["document"] for entry in trace["prompt"] if entry["placement"] != "left_out")
        )
    elif row.get("prompt_documents") is not None:
        cuts["prompt"] = set(row["prompt_documents"])
    if row.get("cited_documents") is not None:
        cuts["cited"] = set(row["cited_documents"])
    return Funnel(cuts, ranked, truncated)


def lost_at(funnel: Funnel, document_ids: set[str]) -> str:
    """The cut that lost the gold document known by any of ``document_ids``."""
    if not document_ids:
        return UNKNOWN
    ran = [cut for cut in CUTS if cut in funnel.cuts]
    passed = [i for i, cut in enumerate(ran) if document_ids & funnel.cuts[cut]]
    lost = passed[-1] + 1 if passed else 0
    if lost == len(ran):
        return KEPT
    if ran[lost] == "search" and funnel.search_truncated:
        return "search, or below the traced depth"
    return ran[lost]


def _share(gold: Sequence[set[str]], passed: set[str]) -> float:
    return sum(bool(ids & passed) for ids in gold) / len(gold)


def _known_gold(row: Mapping[str, Any]) -> list[set[str]]:
    return [set(ids) for ids in row["gold_documents"].values() if ids]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def step_seconds(row: Mapping[str, Any]) -> dict[str, float]:
    trace = row.get("trace") or {}
    return {time["step"]: time["us"] / 1e6 for time in trace.get("times") or []}


def _p90(values: Sequence[float]) -> float:
    return sorted(values)[math.ceil(0.9 * len(values)) - 1]


def summarise(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The report of one group of questions (one type, or all)."""
    lost: Counter[str] = Counter()
    recall: dict[str, list[float]] = defaultdict(list)
    depth: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    seconds: dict[str, list[float]] = defaultdict(list)
    degraded: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    budgets: Counter[int] = Counter()
    n_gold = 0
    unbalanced = 0
    for row in rows:
        funnel = read_funnel(row)
        for ids in row["gold_documents"].values():
            n_gold += 1
            lost[lost_at(funnel, set(ids))] += 1
        gold = _known_gold(row)
        if gold:
            for cut, passed in funnel.cuts.items():
                recall[cut].append(_share(gold, passed))
            for name, lists in funnel.ranked.items():
                for k in DEPTHS:
                    head = {d for found in lists for d in found[:k]}
                    depth[name][k].append(_share(gold, head))
        for step, spent in step_seconds(row).items():
            seconds[step].append(spent)
        trace = row.get("trace") or {}
        if trace and sum(t["us"] for t in trace["times"]) != trace["total_us"]:
            unbalanced += 1
        if trace:
            seconds["total"].append(trace["total_us"] / 1e6)
        degraded.update({d["stage"] for d in trace.get("degraded") or []})
        # A trace of before the time budget carries neither.
        skipped.update(set(trace.get("skipped") or []))
        if trace.get("budget_ms") is not None:
            budgets[trace["budget_ms"]] += 1
    return {
        "questions": len(rows),
        "traced": sum(row.get("trace") is not None for row in rows),
        "gold_documents": n_gold,
        "lost_at": dict(lost.most_common()),
        "recall": {
            cut: {"questions": len(recall[cut]), "mean": _mean(recall[cut])}
            for cut in CUTS
            if cut in recall
        },
        "recall_at_depth": {
            name: {str(k): _mean(values) for k, values in by_k.items()}
            for name, by_k in depth.items()
        },
        "seconds": {
            step: {"median": statistics.median(values), "p90": _p90(values)}
            for step, values in seconds.items()
        },
        "times_not_adding_up": unbalanced,
        "degraded_questions": dict(degraded.most_common()),
        "skipped_questions": dict(skipped.most_common()),
        "budget_ms": {str(ms): n for ms, n in sorted(budgets.items())},
    }


def by_type(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = {ALL: []}
    for row in rows:
        groups[ALL].append(row)
        groups.setdefault(str(row["question_type"]), []).append(row)
    return groups


def report_run(traces: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {name: summarise(rows) for name, rows in by_type(traces.values()).items()}


# ---------------------------------------------------------------------------------------------
# Two runs
# ---------------------------------------------------------------------------------------------


def t_quantile_975(df: int) -> float:
    """The 97.5 % point of Student's t (Cornish-Fisher expansion; within 0.001 from df 9 up)."""
    z = statistics.NormalDist().inv_cdf(0.975)
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def paired_difference(deltas: Sequence[float], *, higher_is_better: bool = True) -> dict[str, Any]:
    """Mean difference with its 95 % interval, and what it says in words."""
    n = len(deltas)
    if n < MIN_PAIRS:
        return {"n": n, "verdict": f"too few questions to tell (under {MIN_PAIRS})"}
    mean = _mean(deltas)
    error = statistics.stdev(deltas) / math.sqrt(n)
    margin = t_quantile_975(n - 1) * error
    if not any(deltas):
        verdict = "identical on every question"
    elif abs(mean) <= margin:
        verdict = "within noise"
    else:
        verdict = "better" if (mean > 0) == higher_is_better else "worse"
    return {
        "n": n,
        "mean": mean,
        "standard_error": error,
        "low": mean - margin,
        "high": mean + margin,
        "verdict": verdict,
    }


def _scores(run_dir: Path) -> dict[str, float]:
    path = run_dir / "score.json"
    if not path.is_file():
        return {}
    return {qid: score.combined for qid, score in paired.load_scores(path).items()}


def compare_runs(
    before: Mapping[str, Mapping[str, Any]],
    after: Mapping[str, Mapping[str, Any]],
    scores_before: Mapping[str, float],
    scores_after: Mapping[str, float],
) -> dict[str, Any]:
    common = [qid for qid in after if qid in before]
    metrics: list[tuple[str, bool, Callable[[str], float | None]]] = []

    def score_delta(qid: str) -> float | None:
        if qid not in scores_before or qid not in scores_after:
            return None
        return scores_after[qid] - scores_before[qid]

    def recall_delta(cut: str) -> Callable[[str], float | None]:
        def delta(qid: str) -> float | None:
            shares = []
            for row in (before[qid], after[qid]):
                gold, cuts = _known_gold(row), read_funnel(row).cuts
                if not gold or cut not in cuts:
                    return None
                shares.append(100.0 * _share(gold, cuts[cut]))
            return shares[1] - shares[0]

        return delta

    def seconds_delta(qid: str) -> float:
        return (after[qid]["latency_ms_e2e"] - before[qid]["latency_ms_e2e"]) / 1000.0

    metrics.append(("score", True, score_delta))
    metrics.extend((f"recall {cut}", True, recall_delta(cut)) for cut in CUTS)
    metrics.append(("seconds", False, seconds_delta))

    def differences(qids: Sequence[str]) -> dict[str, Any]:
        out = {}
        for name, higher_is_better, delta in metrics:
            deltas = [d for d in map(delta, qids) if d is not None]
            if deltas:
                out[name] = paired_difference(deltas, higher_is_better=higher_is_better)
        return out

    groups = by_type(after[qid] for qid in common)
    return {
        "questions": len(common),
        "only_before": sorted(set(before) - set(after)),
        "only_after": sorted(set(after) - set(before)),
        "difference": {
            name: differences([str(row["question_id"]) for row in rows])
            for name, rows in groups.items()
        },
    }


# ---------------------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------------------


def _table(corner: str, columns: Sequence[str], rows: Mapping[str, Sequence[str]]) -> list[str]:
    first = max(len(corner), *(len(name) for name in rows))
    widths = [
        max(len(column), *(len(cells[i]) for cells in rows.values()))
        for i, column in enumerate(columns)
    ]
    lines = []
    for name, cells in {corner: columns, **rows}.items():
        padded = (cell.rjust(width) for cell, width in zip(cells, widths, strict=True))
        lines.append("  ".join([name.ljust(first), *padded]).rstrip())
    return lines


def _columns(report: Mapping[str, Any], key: str) -> list[str]:
    return list(report[ALL][key])


def format_run(report: Mapping[str, Any]) -> str:
    total = report[ALL]
    lines = [
        f"{total['questions']} questions, {total['traced']} with a stage trace, "
        f"{total['gold_documents']} gold documents",
        "",
        "gold documents by the stage that lost them",
    ]
    stages = [s for s in (*CUTS, *total["lost_at"]) if s in total["lost_at"]]
    stages = list(dict.fromkeys(stages))
    with_gold = {name: group for name, group in report.items() if group["gold_documents"]}
    if with_gold:
        lines += _table(
            "type",
            stages,
            {
                name: [str(group["lost_at"].get(stage, 0)) for stage in stages]
                for name, group in with_gold.items()
            },
        )
        cuts = _columns(report, "recall")
        lines += ["", "recall at every cut, % (mean over questions)"]
        lines += _table(
            "type",
            cuts,
            {
                name: [
                    f"{100 * group['recall'][cut]['mean']:.1f}" if cut in group["recall"] else "-"
                    for cut in cuts
                ]
                for name, group in with_gold.items()
            },
        )
        lines += ["", "recall in the first k of each list, %"]
        lines += _table(
            "list",
            [str(k) for k in DEPTHS],
            {
                name: [f"{100 * by_k[str(k)]:.1f}" for k in DEPTHS]
                for name, by_k in total["recall_at_depth"].items()
            },
        )
    if total["seconds"]:
        steps = _columns(report, "seconds")
        lines += ["", "seconds per stage, median / 90th percentile"]
        lines += _table(
            "type",
            steps,
            {
                name: [
                    f"{group['seconds'][s]['median']:.1f} / {group['seconds'][s]['p90']:.1f}"
                    if s in group["seconds"]
                    else "-"
                    for s in steps
                ]
                for name, group in report.items()
            },
        )
    if total["times_not_adding_up"]:
        lines.append(f"WARNING: stage times miss the total on {total['times_not_adding_up']}")
    if total["degraded_questions"]:
        counts = ", ".join(f"{stage} {n}" for stage, n in total["degraded_questions"].items())
        lines += ["", f"questions with a degraded stage: {counts}"]
    if total["budget_ms"]:
        counts = ", ".join(f"{int(ms) / 1000:g} s ({n})" for ms, n in total["budget_ms"].items())
        lines += ["", f"time budget (questions): {counts}"]
    if total["skipped_questions"]:
        counts = ", ".join(f"{what} {n}" for what, n in total["skipped_questions"].items())
        lines.append(f"WARNING: questions where the budget left no time for a stage: {counts}")
    return "\n".join(lines)


def format_comparison(comparison: Mapping[str, Any]) -> str:
    lines = [f"{comparison['questions']} questions in both runs; after minus before"]
    for key, label in (("only_before", "before"), ("only_after", "after")):
        if comparison[key]:
            lines.append(f"left out, only in the run {label}: {len(comparison[key])}")
    for name, metrics in comparison["difference"].items():
        lines += ["", name]
        for metric, d in metrics.items():
            if "mean" not in d:
                lines.append(f"  {metric:18s} n={d['n']:3d}  {d['verdict']}")
                continue
            lines.append(
                f"  {metric:18s} n={d['n']:3d}  {d['mean']:+7.2f}  "
                f"95% [{d['low']:+.2f}, {d['high']:+.2f}]  {d['verdict']}"
            )
    score = comparison["difference"][ALL].get("score")
    if score:
        margin = 1.96 * REDRAFT_SD / math.sqrt(score["n"])
        lines += [
            "",
            f"Rewriting the same answers from the same documents moves a mean score over "
            f"{score['n']} questions by up to {margin:.1f} points (95 %).",
        ]
    lines.append(
        "The verdicts per type are many tests at once: expect 1 in 20 to be a false alarm."
    )
    return "\n".join(lines)


def _load(run_dir: Path, ids: set[str] | None) -> dict[str, dict[str, Any]]:
    traces = load_traces(run_dir)
    if ids is not None:
        traces = {qid: row for qid, row in traces.items() if qid in ids}
    if not traces:
        raise ReportError(f"{run_dir}: no saved traces for these questions")
    return traces


def count_errors(run_dir: Path, ids: set[str] | None) -> int:
    """Questions that failed. They have no trace, so every table leaves them out."""
    path = run_dir / "results.jsonl"
    if not path.is_file():
        return 0
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return sum("error" in row and (ids is None or row["question_id"] in ids) for row in rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Where a run lost its gold documents")
    ap.add_argument("run", type=Path, help="run directory with traces/")
    ap.add_argument("--baseline", type=Path, default=None, help="run directory to compare with")
    ap.add_argument("--ids", type=Path, action="append", default=None, help="only these questions")
    ap.add_argument("--json", type=Path, default=None, help="also write the numbers here")
    args = ap.parse_args(argv)
    try:
        ids = {q for path in args.ids for q in paired.load_ids(path)} if args.ids else None
        traces = _load(args.run, ids)
        out: dict[str, Any] = {"run": report_run(traces)}
        text = [format_run(out["run"])]
        for run_dir in filter(None, (args.run, args.baseline)):
            if errors := count_errors(run_dir, ids):
                text.append(f"WARNING: {errors} failed questions of {run_dir} are in no table")
        if args.baseline is not None:
            out["comparison"] = compare_runs(
                _load(args.baseline, ids), traces, _scores(args.baseline), _scores(args.run)
            )
            text.append(format_comparison(out["comparison"]))
    except (ReportError, paired.PairedError, OSError, json.JSONDecodeError) as e:
        print(f"funnel_report: {e}", file=sys.stderr)
        return 1
    print("\n\n".join(text))
    if args.json is not None:
        args.json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
