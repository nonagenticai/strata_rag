"""The answer prompts must not embed benchmark answers as few-shot examples."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ASK_RS = ROOT / "src" / "ask.rs"
FIXTURES = [
    ROOT / "eval" / "hotpotqa" / "data" / "n150.jsonl",
    ROOT / "eval" / "hotpotqa" / "data" / "n50.jsonl",
]


def _gold_answers() -> set[str]:
    out: set[str] = set()
    for path in FIXTURES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                answer = str(json.loads(line).get("answer") or "").strip()
                if len(answer) >= 4:
                    out.add(answer)
    return out


def test_prompts_do_not_contain_benchmark_gold_answers() -> None:
    source = ASK_RS.read_text(encoding="utf-8").lower()
    leaked = sorted(a for a in _gold_answers() if a.lower() in source)
    assert leaked == [], f"benchmark gold answers appear in src/ask.rs: {leaked}"
