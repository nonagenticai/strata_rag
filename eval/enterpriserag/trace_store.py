"""One saved trace per question: ``<run>/traces/<question_id>.json.gz``.

A file holds what is needed to say where each gold document was lost, as ids and numbers. The only
text in it is in ``trace``: the server's rewrites and parts of the question, and replies of its chat
model that it could not read. Do not publish a trace of questions that are not public::

    {"question_id": "qst_0178", "question_type": "basic",
     "gold_documents": {"dsid_…": ["<strata document id>"]},
     "final_documents": ["<document id>", …],     # results[] before the citation filter, in order
     "final_dsids": {"<document id>": "dsid_…"},
     "prompt_documents": ["<document id>", …],    # null: the server did not say
     "cited_documents": ["<document id>", …],     # null: nothing was generated
     "latency_ms_e2e": 1234.5, "timings_ms": {…},
     "trace": {…}}                                # src/funnel/trace.rs QueryTrace; null: none sent

``gold_documents`` maps a gold dsid to an empty list when nothing in the run told us its document
id. That document's fate is then unknown, which is not the same as lost.

A file per question, replaced in one step, means an interrupted run keeps every finished trace and
a repeated question replaces its own.
"""

from __future__ import annotations

import gzip
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from questions import Question

TRACE_DIR = "traces"


def trace_path(run_dir: Path, question_id: str) -> Path:
    return run_dir / TRACE_DIR / f"{question_id}.json.gz"


def save_trace(run_dir: Path, row: Mapping[str, Any]) -> None:
    path = trace_path(run_dir, str(row["question_id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(gzip.compress(json.dumps(row).encode(), mtime=0))
    os.replace(partial, path)


def load_traces(run_dir: Path) -> dict[str, dict[str, Any]]:
    rows = (
        json.loads(gzip.decompress(path.read_bytes()))
        for path in sorted((run_dir / TRACE_DIR).glob("*.json.gz"))
    )
    return {str(row["question_id"]): row for row in rows}


def documents_of(
    sources: Mapping[str, Sequence[str]], wanted: Iterable[str]
) -> dict[str, set[str]]:
    """The document ids of the wanted dsids, from ``DocIndex.sources`` (document id -> dsids)."""
    out: dict[str, set[str]] = {dsid: set() for dsid in wanted}
    for document_id, dsids in sources.items():
        for dsid in dsids:
            if dsid in out:
                out[dsid].add(document_id)
    return out


def _document_ids(rows: Iterable[Any]) -> list[str]:
    """The document ids of result or prompt rows, each once, in order."""
    ids = (row.get("document_id") for row in rows if isinstance(row, Mapping))
    return list(dict.fromkeys(str(i) for i in ids if i))


def build_row(
    question: Question,
    resp: Mapping[str, Any],
    *,
    gold_documents: Mapping[str, set[str]],
    final_dsids: Mapping[str, str],
    latency_ms_e2e: float,
    generated: bool,
) -> dict[str, Any]:
    results = [r for r in resp.get("results") or [] if isinstance(r, Mapping)]
    gold = {dsid: set(gold_documents.get(dsid, ())) for dsid in question.expected_doc_ids}
    for result in results:
        # A store the harness did not fill itself is known only by what it returns.
        dsid, document_id = result.get("source_id"), result.get("document_id")
        if dsid in gold and document_id:
            gold[dsid].add(str(document_id))
    cited = set(resp.get("citations") or [])
    prompt = resp.get("documents")
    trace = resp.get("trace")
    return {
        "question_id": question.question_id,
        "question_type": question.question_type,
        "gold_documents": {dsid: sorted(ids) for dsid, ids in gold.items()},
        "final_documents": _document_ids(results),
        "final_dsids": dict(final_dsids),
        "prompt_documents": _document_ids(prompt) if isinstance(prompt, list) else None,
        "cited_documents": (
            _document_ids(r for r in results if r.get("chunk_id") in cited) if generated else None
        ),
        "latency_ms_e2e": latency_ms_e2e,
        "timings_ms": resp.get("timings_ms"),
        "trace": trace if isinstance(trace, Mapping) else None,
    }
