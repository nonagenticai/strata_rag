"""score.py: command construction, subprocess invocation (mocked), summary parsing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

import score
from constants import ERB_SCORER_MODULE, ERB_SCORER_PATH


def _fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "EnterpriseRAG-Bench"
    script = repo / ERB_SCORER_PATH
    script.parent.mkdir(parents=True)
    script.write_text("# pinned ERB scorer stub\n")
    return repo


def _fake_subprocess(results: dict[str, Any] | None = None, *, returncode: int = 0) -> Any:
    payload = (
        results
        if results is not None
        else {
            "aggregate_stats": {
                "completed_questions": 2,
                "total_questions": 2,
                "skipped_rows": 0,
                "num_corrected_questions": 0,
                "average_correctness_pct": 50.0,
                "average_completeness_pct": 75.0,
                "combined_correctness_completeness_score": 37.5,
                "average_recall_pct": 80.0,
                "average_invalid_extra_docs": 1.5,
            },
            "question_type_stats": {
                "basic": {
                    "count": 1,
                    "average_correctness_pct": 100.0,
                    "average_completeness_pct": 100.0,
                    "combined_correctness_completeness_score": 100.0,
                    "average_recall_pct": 100.0,
                    "average_invalid_extra_docs": 0.0,
                },
                "semantic": {
                    "count": 1,
                    "average_correctness_pct": 0.0,
                    "average_completeness_pct": 50.0,
                    "combined_correctness_completeness_score": 0.0,
                    "average_recall_pct": 60.0,
                    "average_invalid_extra_docs": 3.0,
                },
            },
            "questions": [{"question_id": "qst_0001"}, {"question_id": "qst_0002"}],
        }
    )
    calls: list[dict[str, Any]] = []

    def runner(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"cmd": cmd, "kw": kw})
        if returncode == 0:
            results_file = Path(cmd[cmd.index("--results-file") + 1])
            results_file.write_text(json.dumps(payload))
        return subprocess.CompletedProcess(
            cmd, returncode, stdout="", stderr="boom" if returncode else ""
        )

    runner.calls = calls  # type: ignore[attr-defined]
    return runner


def test_build_command_defaults_to_no_correction_and_skip_citation_stripping(
    tmp_path: Path,
) -> None:
    cmd = score.build_command(
        erb_repo=tmp_path,
        answers_file=tmp_path / "answers.jsonl",
        questions_file=tmp_path / "questions.jsonl",
        results_file=tmp_path / "results.json",
        updated_questions_file=tmp_path / "updated.jsonl",
    )
    assert cmd[:3] == [cmd[0], "-m", ERB_SCORER_MODULE]
    assert cmd[cmd.index("--answers-file") + 1] == str(tmp_path / "answers.jsonl")
    assert cmd[cmd.index("--questions-file") + 1] == str(tmp_path / "questions.jsonl")
    assert cmd[cmd.index("--results-file") + 1] == str(tmp_path / "results.json")
    assert cmd[cmd.index("--updated-questions-file") + 1] == str(tmp_path / "updated.jsonl")
    assert "--no-correction" in cmd
    assert "--skip-citation-stripping" in cmd
    assert "--parallelism" not in cmd
    assert "--resume" not in cmd and "--question-id" not in cmd


def test_build_command_options_and_erb_args_pass_through(tmp_path: Path) -> None:
    cmd = score.build_command(
        erb_repo=tmp_path,
        answers_file=tmp_path / "a.jsonl",
        questions_file=tmp_path / "q.jsonl",
        results_file=tmp_path / "r.json",
        updated_questions_file=tmp_path / "u.jsonl",
        no_correction=False,
        skip_citation_stripping=False,
        parallelism=4,
        resume=True,
        question_id="qst_0007",
        erb_args=score.parse_erb_args("--limit 3 --foo bar"),
    )
    assert "--no-correction" not in cmd
    assert "--skip-citation-stripping" not in cmd
    assert cmd[cmd.index("--parallelism") + 1] == "4"
    assert "--resume" in cmd
    assert cmd[cmd.index("--question-id") + 1] == "qst_0007"
    assert cmd[-4:] == ["--limit", "3", "--foo", "bar"]


def _answers(tmp_path: Path) -> Path:
    path = tmp_path / "answers.jsonl"
    path.write_text(
        json.dumps({"question_id": "qst_0001", "answer": "A", "document_ids": ["dsid_1"]}) + "\n"
    )
    return path


def test_score_run_parses_results_writes_score_json_and_prints_table(
    tmp_path: Path, monkeypatch: object, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _fake_repo(tmp_path)
    answers = _answers(tmp_path)
    runner = _fake_subprocess()
    monkeypatch.setattr(score.subprocess, "run", runner)  # type: ignore[attr-defined]
    out = tmp_path / "out"
    rc = score.main(
        [
            "--erb-repo",
            str(repo),
            "--answers",
            str(answers),
            "--out",
            str(out / "my-score.json"),
        ]
    )
    assert rc == 0
    assert len(runner.calls) == 1
    call = runner.calls[0]
    assert call["kw"]["cwd"] == str(repo.resolve())
    cmd = call["cmd"]
    assert "--no-correction" in cmd and "--skip-citation-stripping" in cmd
    assert cmd[cmd.index("--questions-file") + 1] == str(score.QUESTIONS_FILE)
    summary = json.loads((out / "my-score.json").read_text())
    assert summary["aggregate_stats"]["combined_correctness_completeness_score"] == 37.5
    assert summary["question_type_stats"]["basic"]["count"] == 1
    assert summary["n_questions"] == 2
    assert summary["no_correction"] is True and summary["skip_citation_stripping"] is True
    assert summary["erb_repo"] == str(repo.resolve())
    assert (out / "my-score.json").is_file()
    assert not (out / "score.json").exists()
    captured = capsys.readouterr().out
    assert "EnterpriseRAG-Bench score" in captured
    assert "combined_correctness_completeness_score" in captured
    assert "question_type" in captured and "semantic" in captured
    assert "37.5" in captured and "semantic" in captured


def test_score_main_flags_disable_defaults(tmp_path: Path, monkeypatch: object) -> None:
    repo = _fake_repo(tmp_path)
    answers = _answers(tmp_path)
    runner = _fake_subprocess()
    monkeypatch.setattr(score.subprocess, "run", runner)  # type: ignore[attr-defined]
    out = tmp_path / "out"
    rc = score.main(
        [
            "--erb-repo",
            str(repo),
            "--answers",
            str(answers),
            "--out",
            str(out / "score.json"),
            "--with-correction",
            "--with-citation-stripping",
            "--parallelism",
            "3",
            "--resume",
            "--erb-args",
            "--limit 5",
        ]
    )
    assert rc == 0
    cmd = runner.calls[0]["cmd"]
    assert "--no-correction" not in cmd
    assert "--skip-citation-stripping" not in cmd
    assert cmd[cmd.index("--parallelism") + 1] == "3"
    assert "--resume" in cmd
    assert cmd[-2:] == ["--limit", "5"]


def test_score_run_rejects_bad_erb_repo_answers_and_scorer_failure(
    tmp_path: Path, monkeypatch: object, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = _answers(tmp_path)
    # missing checkout directory
    assert score.main(["--erb-repo", str(tmp_path / "missing"), "--answers", str(answers)]) == 2
    assert "does not exist" in capsys.readouterr().err
    # directory without the scorer script
    empty = tmp_path / "empty"
    empty.mkdir()
    assert score.main(["--erb-repo", str(empty), "--answers", str(answers)]) == 2
    assert str(ERB_SCORER_PATH) in capsys.readouterr().err
    # missing answers file
    repo = _fake_repo(tmp_path)
    assert score.main(["--erb-repo", str(repo), "--answers", str(tmp_path / "nope.jsonl")]) == 2
    assert "answers file not found" in capsys.readouterr().err
    # scorer exits non-zero
    monkeypatch.setattr(score.subprocess, "run", _fake_subprocess(returncode=1))  # type: ignore[attr-defined]
    assert score.main(["--erb-repo", str(repo), "--answers", str(answers)]) == 2
    assert "exited 1" in capsys.readouterr().err

    # scorer exits 0 but writes no results file
    def no_results(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(score.subprocess, "run", no_results)  # type: ignore[attr-defined]
    assert score.main(["--erb-repo", str(repo), "--answers", str(answers)]) == 2
    assert "wrote no results file" in capsys.readouterr().err


def test_summarize_results_handles_missing_sections(tmp_path: Path) -> None:
    summary = score.summarize_results(
        {}, results_file=tmp_path / "r.json", command=["x"], erb_repo=tmp_path
    )
    assert summary["aggregate_stats"] == {}
    assert summary["question_type_stats"] == {}
    assert summary["n_questions"] == 0
    text = score.format_summary({})
    assert "combined_correctness_completeness_score" in text


def test_resolve_python_prefers_env_then_repo_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ERB_PYTHON", raising=False)
    repo = tmp_path / "erb"
    repo.mkdir()
    assert score.resolve_python(repo) == score.sys.executable
    venv_py = repo / ".venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("#!/bin/sh\n")
    assert score.resolve_python(repo) == str(venv_py)
    monkeypatch.setenv("ERB_PYTHON", "/custom/python")
    assert score.resolve_python(repo) == "/custom/python"
    cmd = score.build_command(
        erb_repo=repo,
        answers_file=tmp_path / "a.jsonl",
        questions_file=tmp_path / "q.jsonl",
        results_file=tmp_path / "r.json",
        updated_questions_file=tmp_path / "u.jsonl",
    )
    assert cmd[0] == "/custom/python"


def test_extract_question_scores_keeps_only_numeric_text_free_fields() -> None:
    rows = score.extract_question_scores(
        {
            "questions": [
                {
                    "question_id": "qst_0002",
                    "question_type": "basic",
                    "answer_correct": True,
                    "correctness_reasoning": "secret judge text",
                    "completeness_pct": 90.0,
                    "document_recall_pct": None,
                    "invalid_extra_docs": 1,
                    "corrected": False,
                },
                {
                    "question_id": "qst_0001",
                    "question_type": "semantic",
                    "answer_correct": False,
                    "correctness_reasoning": "more secret text",
                    "completeness_pct": 40.0,
                },
                {"no_id": True},
            ]
        }
    )
    assert [r["question_id"] for r in rows] == ["qst_0001", "qst_0002"]
    assert rows[0] == {
        "question_id": "qst_0001",
        "question_type": "semantic",
        "answer_correct": False,
        "completeness_pct": 40.0,
    }
    assert rows[1]["invalid_extra_docs"] == 1
    assert "document_recall_pct" not in rows[1]
    assert "secret" not in json.dumps(rows)
    assert "correctness_reasoning" not in json.dumps(rows)
