"""Draw the question sets the funnel is tuned and proved on (``data/sets/*.json``).

Each file is a JSON list of question ids and nothing else; ``run.py --ids``, ``paired.py --ids`` and
``funnel_report.py --ids`` read it. Everything is drawn from the committed scored runs with a fixed
seed, so running this again writes the same files.

=====================  =============================================================================
``hard50``             the v11 run cited none of the gold documents and answered wrong
                       (``devset.py``'s ``zero_recall_wrong`` bucket, whole)
``easy_controls``      answered correctly and completely in each of the last five full runs, spread
                       evenly over the question types: ``EASY_DEVELOPMENT`` + ``EASY_HELD_OUT``
``development``        tune on these: the ``dev120`` questions, which earlier work already tuned on,
                       plus the development share of the easy controls
``held_out``           every other question: never choose a setting on them
``quick_development``  the hard questions and easy controls inside ``development``
``quick_held_out``     the hard questions and easy controls inside ``held_out``
=====================  =============================================================================

    uv run python question_sets.py           # rewrite the files
    uv run python question_sets.py --check   # exit 1 when a committed file differs
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import devset
import paired
from constants import DATA_DIR, HERE, QUESTION_TYPES, QUESTIONS_FILE
from questions import load_questions

SETS_DIR = DATA_DIR / "sets"
SEED = 20261231
RESULTS = HERE / "results"
V11_RUN = RESULTS / "2026-12-26-v11" / "full-500"
# The three full runs before these scored 41 to 54 points. Asking for a perfect answer there too
# leaves no project_related, high_level or info_not_found question to draw.
EASY_RUNS: tuple[Path, ...] = (
    RESULTS / "2026-12-18-final" / "full-500",
    RESULTS / "2026-12-18-v2" / "full-500",
    RESULTS / "2026-12-23-v3" / "full-500",
    RESULTS / "2026-12-24-v8" / "full-500",
    V11_RUN,
)
EASY_DEVELOPMENT = 30
EASY_HELD_OUT = 40


def always_answered(runs: Sequence[Mapping[str, paired.QuestionScore]]) -> set[str]:
    """Questions every run scored in full. One a run never scored does not count as answered."""
    common = set(runs[0]).intersection(*runs[1:])
    return {q for q in common if all(run[q].combined == 100.0 for run in runs)}


def draw_evenly(pool: Iterable[str], types: Mapping[str, str], n: int, *, seed: int) -> list[str]:
    """``n`` ids, one question type after the other until each runs out, seeded order within one."""
    queues: dict[str, list[str]] = {name: [] for name, _ in QUESTION_TYPES}
    for qid in sorted(pool, key=lambda q: (devset._sample_key(seed, q), q), reverse=True):
        queues[types[qid]].append(qid)
    drawn: list[str] = []
    while len(drawn) < n and any(queues.values()):
        for queue in queues.values():
            if queue and len(drawn) < n:
                drawn.append(queue.pop())
    if len(drawn) < n:
        raise devset.DevSetError(f"only {len(drawn)} of {n} questions to draw from")
    return drawn


def draw_sets() -> dict[str, list[str]]:
    types = {q.question_id: q.question_type for q in load_questions(QUESTIONS_FILE)}
    baseline = devset.load_baseline(V11_RUN)
    hard = {q for q, row in baseline.items() if devset.bucket_of(row) == "zero_recall_wrong"}
    dev120 = {q for ids in devset.select(baseline).values() for q in ids}

    easy = always_answered([paired.load_scores(run / "score.json") for run in EASY_RUNS])
    # Held out first: it proves, so it gets first pick where a type has few questions.
    easy_held_out = set(draw_evenly(easy - dev120, types, EASY_HELD_OUT, seed=SEED))
    easy_development = set(draw_evenly(easy - easy_held_out, types, EASY_DEVELOPMENT, seed=SEED))

    development = dev120 | easy_development
    held_out = set(types) - development
    controls = easy_development | easy_held_out
    sets = {
        "hard50": hard,
        "easy_controls": controls,
        "development": development,
        "held_out": held_out,
        "quick_development": (hard | controls) & development,
        "quick_held_out": (hard | controls) & held_out,
    }
    return {name: sorted(ids) for name, ids in sets.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Draw the committed question sets")
    ap.add_argument("--out", type=Path, default=SETS_DIR)
    ap.add_argument("--check", action="store_true", help="compare with the files, write nothing")
    args = ap.parse_args(argv)
    stale = []
    for name, ids in draw_sets().items():
        path = args.out / f"{name}.json"
        text = json.dumps(ids, indent=1) + "\n"
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"{name}: {len(ids)} questions -> {path}")
    if stale:
        print(f"question_sets: not what the draw gives: {', '.join(stale)}", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
