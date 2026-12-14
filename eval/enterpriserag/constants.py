"""Pinned EnterpriseRAG-Bench facts: repository commit, question fixture, corpus layout.

EnterpriseRAG-Bench is MIT-licensed (github.com/onyx-dot-app/EnterpriseRAG-Bench). Everything
here is pinned to one commit so a run, a fixture rebuild and a score are reproducible.
"""

from __future__ import annotations

from pathlib import Path

ERB_REPO_URL = "https://github.com/onyx-dot-app/EnterpriseRAG-Bench"
ERB_COMMIT = "d36685e273713975ee20299bbf1ab64165575b3c"
_RAW = f"https://raw.githubusercontent.com/onyx-dot-app/EnterpriseRAG-Bench/{ERB_COMMIT}"

QUESTIONS_URL = f"{_RAW}/questions.jsonl"
QUESTIONS_SHA256 = "f9524b9157cd43aae36b99333a124738804306ea6d07f332d49faa6d3d147905"
EXTRA_QUESTIONS_URL = f"{_RAW}/extra_questions.jsonl"
EXTRA_QUESTIONS_SHA256 = "26e23e5ade467512433e0fc012b30ea14b079dde11ad6f93cf380eed1bd96807"

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
QUESTIONS_FILE = DATA_DIR / "questions.jsonl"
EXTRA_QUESTIONS_FILE = DATA_DIR / "extra_questions.jsonl"

# (type, expected count) in the 500-question leaderboard set.
QUESTION_TYPES: tuple[tuple[str, int], ...] = (
    ("basic", 175),
    ("semantic", 125),
    ("intra_document_reasoning", 40),
    ("project_related", 40),
    ("constrained", 30),
    ("conflicting_info", 20),
    ("completeness", 20),
    ("miscellaneous", 20),
    ("high_level", 10),
    ("info_not_found", 20),
)
QUESTION_TYPE_COUNTS: dict[str, int] = dict(QUESTION_TYPES)
EXPECTED_QUESTION_COUNT = 500
# high_level (10) + info_not_found (20): questions with no gold documents.
EXPECTED_NO_GOLD_COUNT = 30

# Source types present in the global 511,962-document corpus (title/content per source differs).
SOURCE_TYPES: tuple[str, ...] = (
    "slack",
    "gmail",
    "linear",
    "google_drive",
    "hubspot",
    "fireflies",
    "github",
    "jira",
    "confluence",
)

# ERB's own scoring entry point, invoked as a subprocess in a user-supplied --erb-repo checkout.
ERB_SCORER_MODULE = "src.scripts.answer_evaluation.metrics_based_eval"
ERB_SCORER_PATH = Path("src/scripts/answer_evaluation/metrics_based_eval.py")
