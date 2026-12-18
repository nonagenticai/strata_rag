"""Run the HotpotQA n=50 benchmark against a live strata server.

    uv run python run.py --scope leaf --route-mode hybrid --out runs/leaf-hybrid

Ingests every passage of all 50 examples (the same ~500-passage corpus KAG ingested) into one
leaf store ``hotpotqa-n50``, asks each question through ``POST /api/ask``, scores it with the
copied KAG scorers + judge, and writes:

* ``results.jsonl`` - one text-free row per question (metrics, latency, counts)
* ``answers.jsonl`` - question, gold and answer text (kept apart so results stay text-free)
* ``meta.json``     - run configuration, ingest stats, judge provenance/failure counters

``--retrieval-only`` asks ``POST /api/query`` instead: the same ranked results without a
generated answer or the judge, so recall is measured at ~1 s/question. It also enables
``--leaf-ids`` / ``--all-leaves`` (search exact leaves, e.g. the routing ceiling) and the
``--max-chunks-per-document`` / ``--rerank-candidates`` knobs.

The store is DELETED at the end - also on error and Ctrl-C - unless ``--keep-store``: a leftover
leaf under the root changes routing for every other strata query, including ``strata eval``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import metrics
import qa
from abstention import persisted
from config import BenchConfig
from examples import DATA_FILE, Example, load_examples
from judge import Judge
from judge_vllm import make_judge
from strata_client import (
    ROUTE_MODES,
    DocIndex,
    StrataClient,
    delete_store_sync,
    predicted_ranking,
)


def read_example_ids(path: Path) -> set[str]:
    """Example ids from a file: comma- or whitespace-separated tokens (blank lines ignored)."""
    tokens = [t for t in re.split(r"[\s,]+", path.read_text(encoding="utf-8")) if t]
    if not tokens:
        raise ValueError(f"{path}: no example ids")
    return set(tokens)


def select_examples(examples: list[Example], limit: int, ids_file: Path | None) -> list[Example]:
    """The examples to ask: the first ``limit`` (0 = all), narrowed to ``ids_file`` when given."""
    asked = examples[:limit] if limit > 0 else examples
    if ids_file is None:
        return asked
    wanted = read_example_ids(ids_file)
    missed = wanted - {ex.id for ex in asked}
    if missed:
        raise RuntimeError(
            f"{len(missed)} example id(s) in {ids_file} are not in the requested examples: "
            f"{sorted(missed)[:5]}"
        )
    selected = [ex for ex in asked if ex.id in wanted]
    if not selected:
        raise RuntimeError(f"{ids_file} selected no example")
    return selected


def store_name(data_file: Path) -> str:
    """The leaf a question file is ingested into: ``hotpotqa-<stem>``.

    Derived, not fixed: the 150-row decision set is its own store, so running it can never
    collide with — or route into — the n50 leaf.
    """
    return f"hotpotqa-{data_file.stem}"


STORE_DESCRIPTION = "HotpotQA distractor passages (Wikipedia paragraphs) for benchmarking"
DEFAULT_BASE_URL = "http://127.0.0.1:8092"


def log(msg: str) -> None:
    print(f"[hotpotqa {datetime.now(UTC):%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="strata HotpotQA n=50 benchmark")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument(
        "--scope",
        choices=("leaf", "tree"),
        default="leaf",
        help="leaf: root_id = the benchmark store (retrieval core only, comparable to KAG); "
        "tree: root_id null, routed through the whole store tree",
    )
    ap.add_argument("--route-mode", choices=ROUTE_MODES, default="hybrid")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument(
        "--expand",
        action="store_true",
        help="query expansion (HyDE passage + 3 rewrites, KAG's FULL-mode technique)",
    )
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument(
        "--answer-mode",
        choices=("synthesis", "span"),
        default=None,
        help="answer contract sent as AskRequest.answer_mode",
    )
    ap.add_argument(
        "--instructions",
        default=None,
        help="ask-only: instruction text prepended to the server's system prompt "
        "(AskRequest.instructions); requires generation, so not with --retrieval-only",
    )
    ap.add_argument(
        "--strategy",
        choices=("single", "scaffold", "multi_hop"),
        default=None,
        help="ask-only: opt-in answer strategy (AskRequest.strategy); default: the server's "
        "'single', recorded in meta as the effective strategy",
    )
    ap.add_argument("--keep-store", action="store_true", help="do not delete the store at the end")
    ap.add_argument(
        "--reuse-store",
        action="store_true",
        help="reuse an existing benchmark store (re-POSTs passages; dedup makes it cheap)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="ask only the first N questions")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    ap.add_argument(
        "--retrieval-only",
        action="store_true",
        help="POST /api/query instead of /api/ask: recall without generation or the judge",
    )
    ap.add_argument(
        "--leaf-ids",
        default=None,
        help="comma-separated leaf uuids to search exactly, bypassing routing "
        "(requires --retrieval-only)",
    )
    ap.add_argument(
        "--all-leaves",
        action="store_true",
        help="search every leaf in the tree (the routing ceiling); requires --retrieval-only",
    )
    ap.add_argument(
        "--max-chunks-per-document",
        type=int,
        default=None,
        help="diversity cap override (0 = no cap); default: the server's",
    )
    ap.add_argument(
        "--rerank-candidates",
        type=int,
        default=None,
        help="rerank budget override; the server clamps it down to STRATA_RERANK_CANDIDATES "
        "(or STRATA_HIERARCHICAL_RERANK_CANDIDATES on a multi-leaf hierarchical route)",
    )
    ap.add_argument(
        "--beam",
        type=int,
        default=None,
        help="router beam override (leaves selected per level); default: the server's 3",
    )
    ap.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="router minimum cosine for an admitted child; default: the server's 0.35",
    )
    ap.add_argument(
        "--token",
        default=os.environ.get("STRATA_API_TOKEN") or None,
        help="service bearer for a server with STRATA_API_TOKENS set (default: $STRATA_API_TOKEN)",
    )
    ap.add_argument(
        "--tenant",
        default=os.environ.get("STRATA_TENANT_ID") or None,
        help="tenant uuid sent as X-Tenant-Id (default: $STRATA_TENANT_ID); required by an "
        "auth-off server and by a *:<token> token",
    )
    ap.add_argument("--data", type=Path, default=DATA_FILE)
    ap.add_argument(
        "--example-ids-file",
        type=Path,
        default=None,
        help="ask only the examples whose ids are named in this file (comma/whitespace "
        "separated), e.g. a dev subset rebuilt from a committed text-free results file; "
        "the subset's passages are ingested and no other example is asked",
    )
    args = ap.parse_args(argv)
    if not 1 <= args.top_k <= 50:
        ap.error("--top-k must be 1..50 (strata's MAX_TOP_K)")
    if args.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if args.all_leaves and args.leaf_ids:
        ap.error("--all-leaves and --leaf-ids are mutually exclusive")
    if (args.all_leaves or args.leaf_ids) and not args.retrieval_only:
        ap.error("--all-leaves/--leaf-ids need --retrieval-only (ask has no leaf_ids field)")
    if args.instructions is not None:
        if args.retrieval_only:
            ap.error("--instructions needs generation; /api/query has no instructions field")
        if not args.instructions.strip():
            ap.error("--instructions must not be blank")
    if args.max_chunks_per_document is not None and args.max_chunks_per_document < 0:
        ap.error("--max-chunks-per-document must be >= 0")
    if args.rerank_candidates is not None and args.rerank_candidates < 1:
        ap.error("--rerank-candidates must be >= 1")
    if args.beam is not None and not 1 <= args.beam <= 256:
        ap.error("--beam must be 1..256")
    if args.min_score is not None and not 0.0 <= args.min_score <= 1.0:
        ap.error("--min-score must be 0..1")
    return args


@dataclass
class RunState:
    """Shared with the sync ``finally`` so cleanup survives a dead event loop."""

    store_id: str | None = None
    created_store: bool = False
    index: DocIndex = field(default_factory=DocIndex)


def _f(x: Any) -> float | None:
    return float(x) if isinstance(x, int | float) else None


def _i(x: Any) -> int | None:
    return int(x) if isinstance(x, int | float) else None


def _steps(x: Any) -> int | None:
    """The scaffold step count: the response carries the steps themselves, a test mock an int."""
    if isinstance(x, list):
        return len(x)
    return _i(x)


async def ingest_corpus(
    client: StrataClient, store_id: str, examples: list[Example], index: DocIndex
) -> int:
    n = 0
    for i, ex in enumerate(examples, 1):
        for pid, p in zip(ex.passage_ext_ids(), ex.passages, strict=True):
            out = await client.ingest(store_id, text=p.text, source=pid, title=p.title)
            index.add(str(out["id"]), pid, str(out.get("status") or ""))
            n += 1
        if i % 10 == 0:
            log(f"ingested {n} passages ({i}/{len(examples)} examples)")
    return n


async def resolve_leaf_ids(client: StrataClient, args: argparse.Namespace) -> list[str] | None:
    """The exact leaves a retrieval-only run searches: every leaf for the ceiling run, the
    caller's list for a probe, or ``None`` to let the server route."""
    if args.all_leaves:
        stores = await client.list_stores()
        return [str(s["id"]) for s in stores if s.get("kind") == "leaf"]
    if args.leaf_ids:
        return [x.strip() for x in str(args.leaf_ids).split(",") if x.strip()]
    return None


async def score_one(
    client: StrataClient,
    judge: Judge | None,
    ex: Example,
    *,
    args: argparse.Namespace,
    root_id: str | None,
    index: DocIndex,
    leaf_ids: list[str] | None = None,
    bench_store_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    row: dict[str, Any] = {
        "example_id": ex.id,
        "scope": args.scope,
        "route_mode": args.route_mode,
        "question_type": ex.question_type,
    }
    answer_row: dict[str, Any] = {
        "example_id": ex.id,
        "scope": args.scope,
        "route_mode": args.route_mode,
        "question": ex.question,
        "gold": ex.all_gold_answers(),
    }
    # getattr: tests build a partial Namespace; the defaults are the server's own.
    retrieval_only = getattr(args, "retrieval_only", False)
    max_chunks = getattr(args, "max_chunks_per_document", None)
    rerank_candidates = getattr(args, "rerank_candidates", None)
    beam = getattr(args, "beam", None)
    min_score = getattr(args, "min_score", None)
    instructions = getattr(args, "instructions", None)
    strategy = getattr(args, "strategy", None)
    answer_mode = getattr(args, "answer_mode", None)
    t0 = time.perf_counter()
    try:
        if retrieval_only:
            resp = await client.query(
                ex.question,
                top_k=args.top_k,
                route_mode=args.route_mode,
                root_id=root_id,
                leaf_ids=leaf_ids,
                beam=beam,
                min_score=min_score,
                expand=args.expand,
                max_chunks_per_document=max_chunks,
                rerank_candidates=rerank_candidates,
            )
        else:
            resp = await client.ask(
                ex.question,
                top_k=args.top_k,
                route_mode=args.route_mode,
                root_id=root_id,
                max_tokens=args.max_tokens,
                beam=beam,
                min_score=min_score,
                expand=args.expand,
                max_chunks_per_document=max_chunks,
                rerank_candidates=rerank_candidates,
                instructions=instructions,
                strategy=strategy,
                answer_mode=answer_mode,
            )
    except Exception as e:  # one failed ask is a counted error row, never a dropped row
        row["error"] = f"{type(e).__name__}: {e}"[:500]
        row["latency_ms_e2e"] = (time.perf_counter() - t0) * 1000.0
        answer_row["error"] = row["error"]
        return row, answer_row
    row["latency_ms_e2e"] = (time.perf_counter() - t0) * 1000.0

    if retrieval_only:
        answer = ""
        citations: list[Any] = []
        abstained, reason = None, None
        short_answer = None
    else:
        answer = str(resp.get("answer") or "")
        citations = list(resp.get("citations") or [])
        abstained, reason = persisted(answer, len(citations))
        raw_short = resp.get("short_answer")
        short_answer = raw_short if isinstance(raw_short, str) and raw_short.strip() else None
    results = list(resp.get("results") or [])
    timings = resp.get("timings_ms") or {}
    gold = ex.gold_external_ids()
    ranking = predicted_ranking(results, index, gold)

    routing = resp.get("routing") if isinstance(resp.get("routing"), dict) else None
    expansion = resp.get("expansion") if isinstance(resp.get("expansion"), dict) else None
    # The scaffold block, present only when the answer used the opt-in scaffold strategy.
    scaffold = resp.get("scaffold") if isinstance(resp.get("scaffold"), dict) else None
    row.update(
        {
            "n_gold": len(gold),
            "recall_at_5": metrics.recall_at_k(ranking.passage_ids, gold, 5),
            "recall_at_10": metrics.recall_at_k(ranking.passage_ids, gold, 10),
            "ndcg_at_10": metrics.ndcg_at_k(ranking.passage_ids, gold, 10),
            "mrr": metrics.mrr(ranking.passage_ids, gold),
            "n_results": len(results),
            "n_docs_retrieved": len(ranking.passage_ids),
            "dedup_collisions_top5": ranking.collisions_top5,
            "collision_gold_credits_top5": ranking.collision_gold_credits_top5,
            "unmapped_docs": ranking.unmapped_docs,
            "abstained": abstained,
            "abstain_reason": reason,
            "n_citations": len(citations),
            # Answer size: the truncation signal (`--max-tokens`) and the verbosity control for a
            # prompt arm. None in retrieval-only mode, where nothing was generated.
            "answer_chars": len(answer) if not retrieval_only else None,
            # The strategy the server reports it ran (`AskResponse.strategy`); None in
            # retrieval-only mode or from a server that predates the field.
            "strategy": (
                resp.get("strategy")
                if not retrieval_only and isinstance(resp.get("strategy"), str)
                else None
            ),
            # The ask reply's routing block; a server without it yields None.
            "leaves_used": len(routing.get("leaves") or []) if routing else None,
            "laya_consulted": routing.get("laya_consulted") if routing else None,
            # Retrieval diagnostics: which leaves routing picked, and whether the benchmark
            # leaf was one of them (tree scope only; None elsewhere).
            "routing_leaves": list(routing.get("leaves") or []) if routing else None,
            "gold_leaf_selected": (
                bench_store_id in (routing.get("leaves") or [])
                if routing is not None and bench_store_id is not None
                else None
            ),
            "leaves_in_results": len({tuple(r.get("store_path") or []) for r in results}),
            "latency_ms_query": _f(timings.get("total")),
            "latency_ms_generate": _f(timings.get("generate")),
            # null when not requested; a fallback string means this row ran UNexpanded
            "expansion_fallback": expansion.get("fallback") if expansion else None,
            "latency_ms_expand": _f(expansion.get("ms")) if expansion else None,
            # Scaffold facts: the fallback reason and step count the server reported, plus the
            # planner's wall time; all None unless this row answered with the scaffold strategy.
            "scaffold_fallback": scaffold.get("fallback") if scaffold else None,
            "scaffold_steps": _steps(scaffold.get("steps")) if scaffold else None,
            "latency_ms_scaffold": _i(timings.get("plan")),
            "timings_ms": {
                k: _f(timings.get(k))
                for k in ("embed", "route", "search", "rerank", "total", "generate")
            },
        }
    )
    if not retrieval_only:
        assert abstained is not None  # the non-retrieval branch always sets it
        try:
            row.update(
                await qa.score(
                    ex,
                    answer,
                    judge=judge,
                    abstained=abstained,
                    abstain_reason=reason,
                    short_answer=short_answer,
                )
            )
        except Exception as e:
            row["error"] = f"score: {type(e).__name__}: {e}"[:500]
        if judge is not None and "judge_correct" not in row:
            row["judge_error"] = judge.last_error
    answer_row["answer"] = answer
    answer_row["short_answer"] = short_answer
    return row, answer_row


# The preflight asks for the JSON shape the scorer needs, as a grading task — not a word
# association. Measured 2026-12-11 against `local-llm` via the router: the old prompt
# ('Reply with ONLY this JSON: {"ok": true}' / 'ping') was answered 'pong', which aborted a run
# against a judge that grades the REAL prompts correctly. This one parks the model in the
# grading role the scorer uses.
PREFLIGHT_SYSTEM = (
    'You are a grading API. Reply with one JSON object and nothing else: {"ok": true}'
)


async def preflight_judge(judge: Judge) -> None:
    """One cheap call before any ingest: a 401/403, a dead router, or a model that cannot return
    the JSON object the scorer parses (`{"ok": true}`) aborts the run up front."""
    await judge.judge_json_strict(PREFLIGHT_SYSTEM, "ping", require=("ok",))


async def run_async(args: argparse.Namespace, state: RunState) -> dict[str, Any]:
    examples = load_examples(args.data)
    asked = select_examples(examples, args.limit, args.example_ids_file)
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = BenchConfig()
    judge: Judge | None = None
    judge_http = None
    if not args.no_judge and not args.retrieval_only:
        judge, judge_http = make_judge(cfg)

    meta: dict[str, Any] = {
        "started_at": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "scope": args.scope,
        "route_mode": args.route_mode,
        "expand": args.expand,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "instructions": args.instructions,
        # The strategy the request named (None = the server's configured default). The effective
        # strategy is read from every AskResponse.strategy and recorded below.
        "strategy_requested": args.strategy,
        "retrieval_only": args.retrieval_only,
        "max_chunks_per_document": args.max_chunks_per_document,
        "rerank_candidates": args.rerank_candidates,
        "concurrency": args.concurrency,
        "n_examples_corpus": len(examples),
        "n_examples_asked": len(asked),
        "judge": cfg.describe() if judge else None,
        # Provenance, never the token: whose tree the benchmark wrote to, and whether auth was on.
        "auth": {"bearer": args.token is not None, "tenant": args.tenant},
    }
    try:
        async with StrataClient(args.base_url, token=args.token, tenant=args.tenant) as client:
            meta["health"] = await client.health()
            if judge is not None:
                await preflight_judge(judge)
                log("judge preflight ok")

            name = store_name(args.data)
            existing = await client.find_store(name)
            if existing and not args.reuse_store:
                raise RuntimeError(
                    f"store {name!r} ({existing['id']}) already exists; pass --reuse-store "
                    "or delete it (DELETE /api/stores/<id>) first"
                )
            if existing:
                state.store_id = str(existing["id"])
                log(f"reusing store {state.store_id}")
            else:
                created = await client.create_leaf(name, STORE_DESCRIPTION)
                state.store_id = str(created["id"])
                state.created_store = True
                log(f"created store {state.store_id} (parent {created.get('parent_id')})")
            meta["store_id"] = state.store_id

            t0 = time.perf_counter()
            corpus = asked if args.example_ids_file is not None else examples
            n_passages = await ingest_corpus(client, state.store_id, corpus, state.index)
            meta["ingest"] = {
                "n_passages": n_passages,
                "n_documents": len(state.index.sources),
                "created": state.index.created,
                "existing": state.index.existing,
                "collision_docs": state.index.collision_docs(),
                "collided_passages": state.index.collided_passages(),
                "seconds": round(time.perf_counter() - t0, 1),
            }
            log(f"ingest: {meta['ingest']}")

            root_id = state.store_id if args.scope == "leaf" else None
            leaf_ids = await resolve_leaf_ids(client, args) if args.retrieval_only else None
            if leaf_ids is not None:
                if not leaf_ids:
                    raise RuntimeError("--all-leaves/--leaf-ids selected no leaves")
                # leaf_ids is the whole target set: routing (and root_id) do not apply.
                root_id = None
            meta["targets"] = (
                {"leaf_ids": leaf_ids} if leaf_ids is not None else {"root_id": root_id}
            )
            sem = asyncio.Semaphore(args.concurrency)

            async def one(ex: Example) -> tuple[dict[str, Any], dict[str, Any]]:
                async with sem:
                    return await score_one(
                        client,
                        judge,
                        ex,
                        args=args,
                        root_id=root_id,
                        index=state.index,
                        leaf_ids=leaf_ids,
                        bench_store_id=state.store_id,
                    )

            res_path, ans_path = args.out / "results.jsonl", args.out / "answers.jsonl"
            n_err = n_unexpanded = 0
            strategies_seen: set[str] = set()
            with (
                res_path.open("w", encoding="utf-8") as rf,
                ans_path.open("w", encoding="utf-8") as af,
            ):
                for i, fut in enumerate(asyncio.as_completed([one(ex) for ex in asked]), 1):
                    row, ans = await fut
                    n_err += "error" in row
                    n_unexpanded += row.get("expansion_fallback") is not None
                    if isinstance(row.get("strategy"), str):
                        strategies_seen.add(row["strategy"])
                    rf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    af.write(json.dumps(ans, ensure_ascii=False) + "\n")
                    rf.flush()
                    af.flush()
                    log(
                        f"{i}/{len(asked)} {row['example_id']} r@5={row.get('recall_at_5')} "
                        f"judge={row.get('judge_correct')} err={'error' in row}"
                    )
            meta["n_rows"] = len(asked)
            meta["n_errors"] = n_err
            # rows that asked for expansion but ran without it (vLLM error / unparseable reply)
            meta["n_expansion_fallbacks"] = n_unexpanded
            seen = sorted(strategies_seen)
            if len(seen) == 1:
                meta["strategy"] = seen[0]
            elif seen:
                meta["strategy"] = "mixed"
                meta["strategies_seen"] = seen
            elif args.strategy is not None:
                meta["strategy"] = args.strategy
            else:
                meta["strategy"] = "unreported"
    finally:
        if judge is not None:
            meta["judge_counters"] = {
                "failures": judge.failures,
                "failed_attempts": judge.failed_attempts,
                "served_models": sorted(judge.served_models),
                "served_providers": sorted(judge.served_providers),
                "last_error": judge.last_error,
            }
        if judge_http is not None:
            await judge_http.aclose()
        meta["finished_at"] = datetime.now(UTC).isoformat()
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    state = RunState()
    rc = 1
    try:
        meta = asyncio.run(run_async(args, state))
        log(f"done: {meta.get('n_rows')} rows, {meta.get('n_errors')} errors -> {args.out}")
        rc = 0
    except KeyboardInterrupt:
        log("interrupted")
        rc = 130
    finally:
        if state.store_id and not args.keep_store:
            try:
                gone = delete_store_sync(
                    args.base_url,
                    state.store_id,
                    token=args.token,
                    tenant=args.tenant,
                )
                log(f"deleted store {state.store_id}" if gone else "store already gone")
            except Exception as e:
                log(f"FAILED to delete store {state.store_id}: {e} - delete it by hand")
                rc = rc or 1
        elif state.store_id:
            log(f"kept store {state.store_id} (--keep-store)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
