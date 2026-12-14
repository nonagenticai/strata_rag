"""Streaming loaders for the EnterpriseRAG-Bench document corpus.

Three layouts are accepted, all producing ``Document(dsid, source_type, title, text)`` and never
materialising the 511,962-document corpus:

* **HF parquet** — ``documents/test.parquet`` with columns ``doc_id, source_type, title,
  content`` (or a directory of parquet files). Requires the ``corpus`` extra (pyarrow).
* **ERB release zip** — flat ``all_documents.zip`` (or a ``<source>_slice_N.zip``); each entry is
  ``{dsid}__{name}.txt`` whose body is ``title`` + blank line + ``content``.
* **ERB clone JSON layout** — ``generated_data/uuid_index.json`` mapping
  ``dsid -> relative path`` under ``generated_data/sources/**/*.json``; each doc follows ERB's
  ``title_field_name`` / ``content_field_names`` convention.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from constants import SOURCE_TYPES


class CorpusError(RuntimeError):
    """A corpus path is missing, unrecognised or malformed."""


@dataclass(frozen=True)
class Document:
    dsid: str
    source_type: str
    title: str
    text: str


# ---------------------------------------------------------------------------
# Format detection and multi-path dispatch
# ---------------------------------------------------------------------------


def _find_generated_data(path: Path) -> Path | None:
    for candidate in (path, path / "generated_data"):
        if (candidate / "uuid_index.json").is_file() and (candidate / "sources").is_dir():
            return candidate
    return None


def _parquet_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    direct = sorted(path.glob("*.parquet"))
    if direct:
        return direct
    nested = sorted(path.glob("documents/*.parquet"))
    if nested:
        return nested
    return []


def detect_format(path: Path) -> str:
    """``parquet``, ``zip`` or ``erb_clone``; raises CorpusError otherwise."""
    if not path.exists():
        raise CorpusError(f"corpus path does not exist: {path}")
    if path.is_dir():
        if _find_generated_data(path) is not None:
            return "erb_clone"
        if _parquet_files(path):
            return "parquet"
        raise CorpusError(
            f"unrecognised corpus directory {path}: expected a parquet directory or an ERB "
            "clone with generated_data/uuid_index.json + generated_data/sources/"
        )
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return "parquet"
    if suffix == ".zip":
        return "zip"
    raise CorpusError(f"unrecognised corpus file {path}: expected .parquet, .zip or an ERB clone")


# ---------------------------------------------------------------------------
# Parquet
# ---------------------------------------------------------------------------


def iter_parquet(
    path: Path, *, batch_size: int = 2048, only: set[str] | None = None
) -> Iterator[Document]:
    try:
        import pyarrow.parquet as pq  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise CorpusError(
            "reading parquet needs pyarrow; run `uv sync --extra corpus` (or use the ERB zip / "
            "clone layout)"
        ) from e
    files = _parquet_files(path)
    if not files:
        raise CorpusError(f"no .parquet files found under {path}")
    columns = ["doc_id", "source_type", "title", "content"]
    for file in files:
        pf = pq.ParquetFile(str(file))
        for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
            data = batch.to_pydict()
            n = len(data["doc_id"])
            for i in range(n):
                dsid = data["doc_id"][i]
                if dsid is None or str(dsid) == "":
                    continue
                if only is not None and str(dsid) not in only:
                    continue
                yield Document(
                    dsid=str(dsid),
                    source_type=str(data["source_type"][i] or "unknown"),
                    title=str(data["title"][i] or ""),
                    text=str(data["content"][i] or ""),
                )


# ---------------------------------------------------------------------------
# ERB release zip
# ---------------------------------------------------------------------------


def parse_zip_entry_name(entry_name: str) -> tuple[str, str] | None:
    """``{dsid}__{name}.txt`` -> ``(dsid, name)``; None for a non-document entry."""
    base = PurePosixPath(entry_name).name
    if not base or base.startswith("."):
        return None
    stem = base[:-4] if base.lower().endswith(".txt") else base
    dsid, sep, rest = stem.partition("__")
    if not sep or not dsid:
        return None
    return dsid, rest


def split_zip_document(body: str) -> tuple[str, str]:
    """Title + blank line + content -> ``(title, content)``."""
    text = body.replace("\r\n", "\n").replace("\r", "\n")
    if "\n\n" in text:
        title, content = text.split("\n\n", 1)
        return title.strip(), content
    return "", text


def _source_type_from_name(name: str) -> str:
    low = name.lower()
    for source in SOURCE_TYPES:
        if low == source or low.startswith((f"{source}_", f"{source}-", f"{source}.")):
            return source
    return "unknown"


def iter_zip(path: Path, *, only: set[str] | None = None) -> Iterator[Document]:
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise CorpusError(f"{path}: not a valid zip archive: {e}") from e
    with zf:
        infos = sorted(zf.infolist(), key=lambda info: info.filename)
        for info in infos:
            if info.is_dir():
                continue
            parsed = parse_zip_entry_name(info.filename)
            if parsed is None:
                continue
            dsid, name = parsed
            if only is not None and dsid not in only:
                continue
            raw = zf.read(info)
            body = raw.decode("utf-8", errors="replace")
            title, content = split_zip_document(body)
            yield Document(
                dsid=dsid,
                source_type=_source_type_from_name(name),
                title=title,
                text=content,
            )


# ---------------------------------------------------------------------------
# ERB clone JSON layout
# ---------------------------------------------------------------------------


def extract_clone_document(doc: Mapping[str, Any]) -> tuple[str, str]:
    """ERB's ``extract_document_content`` convention -> ``(title, content)``."""
    title_field = doc.get("title_field_name")
    if isinstance(title_field, str) and title_field in doc:
        title = str(doc.get(title_field) or "")
    else:
        title = str(doc.get("title") or "")
    content_fields = doc.get("content_field_names")
    if (
        isinstance(content_fields, list)
        and content_fields
        and all(isinstance(f, str) and f in doc for f in content_fields)
    ):
        if len(content_fields) == 1:
            content = str(doc[content_fields[0]] or "")
        else:
            parts: list[str] = []
            for field in content_fields:
                value = doc[field]
                if isinstance(value, list):
                    value = "\n".join(str(v) for v in value)
                parts.append(f"{field}:\n{value}")
            content = "\n\n".join(parts)
        return title, content
    for fallback in ("content", "body", "text"):
        if fallback in doc:
            return title, str(doc[fallback] or "")
    raise CorpusError(
        "document JSON has neither content_field_names + fields nor a content/body/text field"
    )


def _clone_source_type(rel_path: str, doc: Mapping[str, Any]) -> str:
    head = rel_path.replace("\\", "/").split("/", 1)[0]
    if head in SOURCE_TYPES:
        return head
    declared = doc.get("source_type")
    if isinstance(declared, str) and declared:
        return declared
    source = str(doc.get("source") or "").lower()
    for known in SOURCE_TYPES:
        if source.startswith(known):
            return known
    return source or "unknown"


def iter_erb_clone(path: Path, *, only: set[str] | None = None) -> Iterator[Document]:
    gd = _find_generated_data(path)
    if gd is None:
        raise CorpusError(f"{path}: expected generated_data/uuid_index.json + sources/")
    sources = gd / "sources"
    try:
        index = json.loads((gd / "uuid_index.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise CorpusError(f"{gd / 'uuid_index.json'}: cannot read index: {e}") from e
    if not isinstance(index, dict):
        raise CorpusError(f"{gd / 'uuid_index.json'}: index must be a JSON object")
    selected = sorted(index) if only is None else sorted(set(index) & only)
    for dsid in selected:
        rel = index[dsid]
        if not isinstance(rel, str) or not rel:
            raise CorpusError(f"{dsid}: invalid relative path {rel!r} in uuid_index.json")
        doc_path = sources / rel
        try:
            doc = json.loads(doc_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise CorpusError(f"{dsid}: cannot read {doc_path}: {e}") from e
        if not isinstance(doc, dict):
            raise CorpusError(f"{doc_path}: document JSON must be an object")
        title, content = extract_clone_document(doc)
        yield Document(
            dsid=dsid,
            source_type=_clone_source_type(rel, doc),
            title=title,
            text=content,
        )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def iter_corpus(path: Path | str, *, only: set[str] | None = None) -> Iterator[Document]:
    p = Path(path)
    fmt = detect_format(p)
    if fmt == "parquet":
        yield from iter_parquet(p, only=only)
    elif fmt == "zip":
        yield from iter_zip(p, only=only)
    else:
        yield from iter_erb_clone(p, only=only)


def _expand_spec(spec: str) -> list[Path]:
    import glob

    if any(ch in spec for ch in "*?["):
        matches = sorted(Path(m) for m in glob.glob(spec))
        if not matches:
            raise CorpusError(f"corpus glob {spec!r} matched nothing")
        return matches
    p = Path(spec).expanduser()
    if not p.exists():
        raise CorpusError(f"corpus path does not exist: {spec}")
    return [p]


def resolve_corpus_paths(specs: Sequence[str]) -> list[Path]:
    """Expand globs and reject an empty or duplicate-free selection that is empty."""
    paths: list[Path] = []
    for spec in specs:
        paths.extend(_expand_spec(spec))
    if not paths:
        raise CorpusError("no corpus path given")
    return paths


def iter_corpus_specs(specs: Sequence[str], *, only: set[str] | None = None) -> Iterator[Document]:
    for path in resolve_corpus_paths(specs):
        yield from iter_corpus(path, only=only)


def filter_documents(docs: Iterable[Document], wanted: set[str]) -> Iterator[Document]:
    """Yield only documents whose dsid is in ``wanted`` without materialising the stream."""
    for doc in docs:
        if doc.dsid in wanted:
            yield doc


def find_generated_data(path: Path) -> Path | None:
    """Public alias for tests and callers inspecting an ERB clone."""
    return _find_generated_data(path)
