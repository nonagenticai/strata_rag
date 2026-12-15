"""Run EnterpriseRAG-Bench's official metrics-based scorer against a finished answers file.

ERB's scorer is invoked as a subprocess from a user-supplied pinned ERB checkout (``--erb-repo``);
this harness never reimplements its LLM judge. Defaults:

* ``--no-correction`` — skip the 3-judge gold-correction flow. That flow rewrites gold answers and
  facts and needs the full 3.7 GB corpus, so it is not repeatable across machines. Without it the
  score is reproducible against the committed ``questions.jsonl`` and needs no corpus.
* ``--skip-citation-stripping`` — strata answers carry ``[n]`` citation markers, not ``dsid_``
  strings; the LLM citation-stripping pass exists to remove ERB-style doc ids and would only add
  judge calls and noise.

The scorer's own LLM provider is configured entirely by ERB's environment (``LLM_PROVIDER``,
``LLM_API_KEY``, ``LLM_MODEL_NAME``); it is passed through untouched.

    uv run python score.py --erb-repo ~/src/EnterpriseRAG-Bench \\
        --answers runs/full/answers.jsonl --out runs/full/score.json
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from constants import (
    ERB_SCORER_MODULE,
    ERB_SCORER_PATH,
    QUESTIONS_FILE,
)

AGGREGATE_KEYS: tuple[str, ...] = (
    "completed_questions",
    "total_questions",
    "skipped_rows",
    "num_corrected_questions",
    "average_correctness_pct",
    "average_completeness_pct",
    "combined_correctness_completeness_score",
    "average_recall_pct",
    "average_invalid_extra_docs",
)


class ScoreError(RuntimeError):
    """The ERB checkout, the answers file, or the scorer run is unusable."""


def validate_erb_repo(path: Path | str) -> Path:
    repo = Path(path).expanduser()
    if not repo.is_dir():
        raise ScoreError(
            f"--erb-repo {repo} does not exist or is not a directory "
            "(expected an EnterpriseRAG-Bench checkout)"
        )
    script = repo / ERB_SCORER_PATH
    if not script.is_file():
        raise ScoreError(
            f"--erb-repo {repo} does not look like an EnterpriseRAG-Bench checkout: "
            f"missing {ERB_SCORER_PATH}"
        )
    return repo.resolve()


def resolve_python(erb_repo: Path) -> str:
    """Interpreter that can import ERB's scorer and its LLM dependencies.

    ERB has its own Python dependencies; this harness's venv does not. Preference order:
    ``$ERB_PYTHON``, ``<erb_repo>/.venv/bin/python``, ``<erb_repo>/venv/bin/python``, then
    ``sys.executable`` (the caller's interpreter).
    """
    env = os.environ.get("ERB_PYTHON", "").strip()
    if env:
        return env
    for rel in (".venv/bin/python", "venv/bin/python", ".venv/bin/python3"):
        candidate = erb_repo / rel
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def parse_erb_args(raw: str | Sequence[str] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return shlex.split(raw)
    return list(raw)


def build_command(
    *,
    erb_repo: Path,
    answers_file: Path,
    questions_file: Path,
    results_file: Path,
    updated_questions_file: Path,
    python: str | None = None,
    no_correction: bool = True,
    skip_citation_stripping: bool = True,
    parallelism: int = 1,
    resume: bool = False,
    question_id: str | None = None,
    erb_args: Sequence[str] = (),
) -> list[str]:
    cmd = [
        python or resolve_python(erb_repo),
        "-m",
        ERB_SCORER_MODULE,
        "--answers-file",
        str(answers_file),
        "--questions-file",
        str(questions_file),
        "--results-file",
        str(results_file),
        "--updated-questions-file",
        str(updated_questions_file),
    ]
    if no_correction:
        cmd.append("--no-correction")
    if skip_citation_stripping:
        cmd.append("--skip-citation-stripping")
    if parallelism != 1:
        cmd.extend(["--parallelism", str(parallelism)])
    if resume:
        cmd.append("--resume")
    if question_id:
        cmd.extend(["--question-id", question_id])
    cmd.extend(erb_args)
    return cmd


def format_summary(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    agg = summary.get("aggregate_stats") or {}
    lines.append("EnterpriseRAG-Bench score")
    lines.append(f"  completed_questions: {agg.get('completed_questions')}")
    lines.append(f"  total_questions:     {agg.get('total_questions')}")
    lines.append(f"  average_correctness_pct:                {agg.get('average_correctness_pct')}")
    lines.append(f"  average_completeness_pct:               {agg.get('average_completeness_pct')}")
    lines.append(
        "  combined_correctness_completeness_score: "
        f"{agg.get('combined_correctness_completeness_score')}"
    )
    lines.append(f"  average_recall_pct:                     {agg.get('average_recall_pct')}")
    lines.append(
        f"  average_invalid_extra_docs:             {agg.get('average_invalid_extra_docs')}"
    )
    if agg.get("skipped_rows") is not None:
        lines.append(f"  skipped_rows:        {agg.get('skipped_rows')}")
    if agg.get("num_corrected_questions") is not None:
        lines.append(f"  num_corrected_questions: {agg.get('num_corrected_questions')}")

    qstats = summary.get("question_type_stats") or {}
    if isinstance(qstats, dict) and qstats:
        lines.append("")
        header = (
            f"{'question_type':<28} {'n':>4} {'correct%':>9} {'complete%':>10} "
            f"{'combined':>9} {'recall%':>8} {'extra_docs':>10}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for qtype, stats in qstats.items():
            if not isinstance(stats, dict):
                continue
            lines.append(
                f"{qtype!s:<28} {stats.get('count', 0)!s:>4} "
                f"{stats.get('average_correctness_pct', 0.0)!s:>9} "
                f"{stats.get('average_completeness_pct', 0.0)!s:>10} "
                f"{stats.get('combined_correctness_completeness_score', 0.0)!s:>9} "
                f"{stats.get('average_recall_pct', 0.0)!s:>8} "
                f"{stats.get('average_invalid_extra_docs', 0.0)!s:>10}"
            )
    return "\n".join(lines)


def _run_subprocess(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)


def extract_question_scores(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Text-free per-question projection of ERB's ``questions`` list.

    Only numeric/boolean fields are kept (the judge's ``correctness_reasoning`` is text and is
    deliberately dropped), so the output can be committed and used for paired tests.
    """
    questions = results.get("questions")
    if not isinstance(questions, list):
        return []
    out: list[dict[str, Any]] = []
    for raw in questions:
        if not isinstance(raw, dict):
            continue
        qid = raw.get("question_id")
        if not isinstance(qid, str) or not qid:
            continue
        row: dict[str, Any] = {"question_id": qid}
        qtype = raw.get("question_type")
        if isinstance(qtype, str):
            row["question_type"] = qtype
        correct = raw.get("answer_correct")
        if isinstance(correct, bool):
            row["answer_correct"] = correct
        completeness = raw.get("completeness_pct")
        if isinstance(completeness, int | float) and not isinstance(completeness, bool):
            row["completeness_pct"] = float(completeness)
        doc_recall = raw.get("document_recall_pct")
        if isinstance(doc_recall, int | float) and not isinstance(doc_recall, bool):
            row["document_recall_pct"] = float(doc_recall)
        extra = raw.get("invalid_extra_docs")
        if isinstance(extra, int) and not isinstance(extra, bool):
            row["invalid_extra_docs"] = extra
        out.append(row)
    out.sort(key=lambda r: str(r["question_id"]))
    return out


def summarize_results(
    results: dict[str, Any],
    *,
    results_file: Path,
    command: list[str],
    erb_repo: Path,
) -> dict[str, Any]:
    aggregate = results.get("aggregate_stats")
    qstats = results.get("question_type_stats")
    questions = results.get("questions")
    return {
        "erb_repo": str(erb_repo),
        "command": command,
        "results_file": str(results_file),
        "aggregate_stats": aggregate if isinstance(aggregate, dict) else {},
        "question_type_stats": qstats if isinstance(qstats, dict) else {},
        "question_scores": extract_question_scores(results),
        "n_questions": len(questions) if isinstance(questions, list) else 0,
        "finished_at": datetime.now(UTC).isoformat(),
    }


def score_run(
    *,
    erb_repo: Path | str,
    answers_file: Path | str,
    out_dir: Path | str,
    questions_file: Path | str = QUESTIONS_FILE,
    results_file: Path | str | None = None,
    updated_questions_file: Path | str | None = None,
    score_file: Path | str | None = None,
    no_correction: bool = True,
    skip_citation_stripping: bool = True,
    parallelism: int = 1,
    resume: bool = False,
    question_id: str | None = None,
    erb_args: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    repo = validate_erb_repo(erb_repo)
    answers = Path(answers_file).expanduser().resolve()
    questions = Path(questions_file).expanduser().resolve()
    if not answers.is_file():
        raise ScoreError(f"answers file not found: {answers}")
    if not questions.is_file():
        raise ScoreError(f"questions file not found: {questions}")
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = (
        Path(results_file).expanduser().resolve()
        if results_file is not None
        else out / "erb_results.json"
    )
    updated = (
        Path(updated_questions_file).expanduser().resolve()
        if updated_questions_file is not None
        else out / "questions_updated.jsonl"
    )
    cmd = build_command(
        erb_repo=repo,
        answers_file=answers,
        questions_file=questions,
        results_file=results,
        updated_questions_file=updated,
        no_correction=no_correction,
        skip_citation_stripping=skip_citation_stripping,
        parallelism=parallelism,
        resume=resume,
        question_id=question_id,
        erb_args=parse_erb_args(erb_args),
    )
    proc = _run_subprocess(cmd, repo)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-1000:]
        raise ScoreError(f"ERB scorer exited {proc.returncode}: {tail}")
    if not results.is_file():
        raise ScoreError(f"ERB scorer finished but wrote no results file: {results}")
    try:
        raw = json.loads(results.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ScoreError(f"cannot parse ERB results file {results}: {e}") from e
    if not isinstance(raw, dict):
        raise ScoreError(f"ERB results file {results} is not a JSON object")
    summary = summarize_results(raw, results_file=results, command=cmd, erb_repo=repo)
    summary["no_correction"] = no_correction
    summary["skip_citation_stripping"] = skip_citation_stripping
    score_path = (
        Path(score_file).expanduser().resolve() if score_file is not None else out / "score.json"
    )
    summary["score_file"] = str(score_path)
    write_score_json(score_path, summary)
    return summary


def write_score_json(out: Path, summary: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Score an ERB answers.jsonl with ERB's own scorer")
    ap.add_argument("--answers", type=Path, required=True, help="answers.jsonl from run.py")
    ap.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    ap.add_argument(
        "--erb-repo",
        type=Path,
        required=True,
        help="path to a pinned EnterpriseRAG-Bench checkout (MIT)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="score.json path (default: <answers dir>/score.json)",
    )
    ap.add_argument("--results-file", type=Path, default=None)
    ap.add_argument("--updated-questions-file", type=Path, default=None)
    ap.add_argument("--parallelism", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--question-id", default=None)
    ap.add_argument(
        "--erb-args",
        default="",
        help="extra arguments appended to ERB's metrics_based_eval command (shell-split)",
    )
    ap.add_argument(
        "--with-correction",
        action="store_true",
        help="enable ERB's 3-judge gold-correction flow (needs the 3.7 GB corpus; default off)",
    )
    ap.add_argument(
        "--with-citation-stripping",
        action="store_true",
        help="enable ERB's LLM citation stripping (default off: strata uses [n] markers)",
    )
    args = ap.parse_args(argv)
    if args.parallelism < 1:
        ap.error("--parallelism must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_path = (
        (args.out if args.out is not None else args.answers.parent / "score.json")
        .expanduser()
        .resolve()
    )
    try:
        summary = score_run(
            erb_repo=args.erb_repo,
            answers_file=args.answers,
            questions_file=args.questions,
            out_dir=out_path.parent,
            results_file=args.results_file,
            updated_questions_file=args.updated_questions_file,
            score_file=out_path,
            no_correction=not args.with_correction,
            skip_citation_stripping=not args.with_citation_stripping,
            parallelism=args.parallelism,
            resume=args.resume,
            question_id=args.question_id,
            erb_args=args.erb_args,
        )
    except ScoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(format_summary(summary))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
