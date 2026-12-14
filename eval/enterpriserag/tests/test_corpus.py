"""Corpus loaders: zip, ERB clone JSON layout, format detection and gold filtering."""

from __future__ import annotations

import json
import sys
import types
import zipfile
from pathlib import Path

import pytest

from corpus import (
    CorpusError,
    Document,
    detect_format,
    extract_clone_document,
    filter_documents,
    iter_corpus,
    iter_erb_clone,
    iter_parquet,
    iter_zip,
    parse_zip_entry_name,
    resolve_corpus_paths,
    split_zip_document,
)


def _make_zip(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("README.txt", "not a document")
        zf.writestr("dsid_bbb__slack_general.txt", "Channel Title\n\nSecond body\nmore")
        zf.writestr("dsid_aaa__jira_ticket.txt", "Ticket Title\n\nTicket body")
    return path


def test_zip_loader_streams_documents_in_sorted_dsid_order(tmp_path: Path) -> None:
    zip_path = _make_zip(tmp_path / "all_documents.zip")
    assert detect_format(zip_path) == "zip"
    docs = list(iter_zip(zip_path))
    assert [d.dsid for d in docs] == ["dsid_aaa", "dsid_bbb"]
    first = docs[0]
    assert first == Document(
        dsid="dsid_aaa",
        source_type="jira",
        title="Ticket Title",
        text="Ticket body",
    )
    assert docs[1].source_type == "slack"
    assert docs[1].title == "Channel Title"
    assert docs[1].text == "Second body\nmore"


def test_zip_entry_and_body_parsing() -> None:
    assert parse_zip_entry_name("dir/dsid_abc__name.txt") == ("dsid_abc", "name")
    assert parse_zip_entry_name("README.txt") is None
    assert parse_zip_entry_name("__junk.txt") is None
    assert split_zip_document("Title\r\n\r\nBody\r\nline") == ("Title", "Body\nline")
    assert split_zip_document("No separator here") == ("", "No separator here")


def _make_clone(root: Path) -> Path:
    gd = root / "generated_data"
    sources = gd / "sources"
    (sources / "slack" / "general").mkdir(parents=True)
    (sources / "fireflies" / "calls").mkdir(parents=True)
    doc_a = {
        "title_field_name": "title",
        "content_field_names": ["body"],
        "title": "Slack Thread",
        "body": "Hello from slack",
        "dataset_doc_uuid": "dsid_aaa",
    }
    doc_b = {
        "title_field_name": "title",
        "content_field_names": ["summary", "action_items"],
        "title": "Call Notes",
        "summary": "Short summary",
        "action_items": ["one", "two"],
        "dataset_doc_uuid": "dsid_bbb",
    }
    (sources / "slack" / "general" / "a.json").write_text(json.dumps(doc_a))
    (sources / "fireflies" / "calls" / "b.json").write_text(json.dumps(doc_b))
    index = {
        "dsid_bbb": "fireflies/calls/b.json",
        "dsid_aaa": "slack/general/a.json",
    }
    (gd / "uuid_index.json").write_text(json.dumps(index))
    return root


def test_erb_clone_loader_uses_uuid_index_and_erb_content_rules(tmp_path: Path) -> None:
    root = _make_clone(tmp_path / "erb")
    assert detect_format(root) == "erb_clone"
    docs = list(iter_erb_clone(root))
    # sorted by dsid despite the index ordering
    assert [d.dsid for d in docs] == ["dsid_aaa", "dsid_bbb"]
    assert docs[0].source_type == "slack"
    assert docs[0].title == "Slack Thread"
    assert docs[0].text == "Hello from slack"
    assert docs[1].source_type == "fireflies"
    assert docs[1].title == "Call Notes"
    assert docs[1].text == "summary:\nShort summary\n\naction_items:\none\ntwo"


def test_extract_clone_document_fallbacks_and_errors() -> None:
    assert extract_clone_document({"title": "T", "content": "C"}) == ("T", "C")
    assert extract_clone_document({"content_field_names": ["body"], "body": "B"}) == ("", "B")
    with pytest.raises(CorpusError, match="content"):
        extract_clone_document({"title": "T"})


def test_detect_format_rejects_unknown_and_missing_paths(tmp_path: Path) -> None:
    with pytest.raises(CorpusError, match="does not exist"):
        detect_format(tmp_path / "missing")
    (tmp_path / "plain.txt").write_text("x")
    with pytest.raises(CorpusError, match="unrecognised"):
        detect_format(tmp_path / "plain.txt")
    (tmp_path / "empty-dir").mkdir()
    with pytest.raises(CorpusError, match="unrecognised"):
        detect_format(tmp_path / "empty-dir")
    parquet = tmp_path / "documents" / "test.parquet"
    parquet.parent.mkdir()
    parquet.write_bytes(b"parquet")
    assert detect_format(parquet) == "parquet"
    assert detect_format(parquet.parent.parent) == "parquet"


def test_filter_documents_and_glob_resolution(tmp_path: Path) -> None:
    zip1 = _make_zip(tmp_path / "a.zip")
    docs = iter_corpus(zip1)
    got = list(filter_documents(docs, {"dsid_bbb"}))
    assert [d.dsid for d in got] == ["dsid_bbb"]
    assert resolve_corpus_paths([str(tmp_path / "*.zip")]) == [zip1]
    with pytest.raises(CorpusError, match="matched nothing"):
        resolve_corpus_paths([str(tmp_path / "*.nope")])
    with pytest.raises(CorpusError, match="no corpus"):
        resolve_corpus_paths([])


def test_parquet_loader_streams_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeBatch:
        def to_pydict(self) -> dict[str, list[object]]:
            return {
                "doc_id": ["dsid_1", None, "dsid_3"],
                "source_type": ["slack", None, "gmail"],
                "title": ["T1", "T2", None],
                "content": ["C1", "C2", "C3"],
            }

    class FakeParquetFile:
        def __init__(self, path: str) -> None:
            self.path = path
            self.columns: list[str] = []

        def iter_batches(self, *, batch_size: int, columns: list[str]) -> object:
            assert batch_size > 0
            self.columns = columns
            yield FakeBatch()

    fake_pq = types.ModuleType("pyarrow.parquet")
    fake_pq.ParquetFile = FakeParquetFile  # type: ignore[attr-defined]
    fake_pyarrow = types.ModuleType("pyarrow")
    fake_pyarrow.parquet = fake_pq  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pyarrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)

    path = tmp_path / "test.parquet"
    path.write_bytes(b"not parsed by the fake")
    docs = list(iter_parquet(path))
    assert [d.dsid for d in docs] == ["dsid_1", "dsid_3"]
    assert docs[0].source_type == "slack" and docs[0].title == "T1" and docs[0].text == "C1"
    assert docs[1].source_type == "gmail" and docs[1].title == "" and docs[1].text == "C3"


def test_only_filter_reads_exactly_the_requested_documents(tmp_path: Path) -> None:
    """Gold-scope ingest must not read the whole corpus: a wanted dsid is the only file opened."""
    root = _make_clone(tmp_path / "erb")
    # Break the other document's file: with only={'dsid_bbb'} it must never be read.
    (root / "generated_data" / "sources" / "slack" / "general" / "a.json").unlink()
    docs = list(iter_erb_clone(root, only={"dsid_bbb"}))
    assert [d.dsid for d in docs] == ["dsid_bbb"]
    zip_path = _make_zip(tmp_path / "all_documents.zip")
    assert [d.dsid for d in iter_zip(zip_path, only={"dsid_aaa"})] == ["dsid_aaa"]
