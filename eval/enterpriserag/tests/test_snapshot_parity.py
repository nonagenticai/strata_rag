"""Rust-vs-Python parity for snapshot.py's source renderer (src/ask.rs expand/source_block).

The synthetic fixtures mirror the Rust unit tests in src/ask.rs:
``overlap_suffix_prefix_len_finds_the_longest_shared_boundary``,
``source_block_fair_mode_marks_partial_documents_and_strips_overlap``,
``allocate_extra_chunks_fair_share_precedes_the_rank_one_surplus`` and
``allocate_extra_chunks_without_fair_fills_rank_one_first``, plus the F7 global-budget case.
"""

from __future__ import annotations

import replay_answer
import snapshot
from snapshot import Chunk, Doc


def _chunks(texts: list[str], *, start: int = 0) -> tuple[Chunk, ...]:
    return tuple(Chunk(start + i, text) for i, text in enumerate(texts))


def _doc(
    dsid: str,
    chunks: tuple[Chunk, ...],
    *,
    ranked_ords: tuple[int, ...] = (0,),
    store_path: tuple[str, ...] = ("library",),
    source: str = "src",
    title: str | None = None,
) -> Doc:
    return Doc(
        dsid=dsid,
        source=source,
        title=title,
        store_path=store_path,
        chunks=chunks,
        ranked_ords=ranked_ords,
    )


def test_defaults_match_the_server_settings() -> None:
    assert snapshot.DEFAULT_CONTEXT_MAX_CHARS == 160_000
    assert snapshot.DEFAULT_EXPANSION_FAIR is False
    assert snapshot.EXPANSION_FAIR_MIN_CHARS == 1_000
    assert snapshot.OVERLAP_MIN_CHARS == 20


def test_overlap_suffix_prefix_len_matches_rust_cases() -> None:
    shared = "four five six seven eight"  # 25 chars
    previous = f"one two three {shared}"
    next_text = f"{shared} nine ten"
    k = snapshot.overlap_suffix_prefix_len(previous, next_text)
    assert next_text[:k] == shared
    assert next_text[k:] == " nine ten"
    # Short overlaps (< 20 chars) are ignored.
    assert snapshot.overlap_suffix_prefix_len("ends with ABCDEFGHIJ", "ABCDEFGHIJ next") == 0
    # No overlap at all.
    assert snapshot.overlap_suffix_prefix_len("aaaa", "bbbb") == 0
    # The next chunk repeats the whole previous chunk.
    full = "x" * 25
    assert snapshot.overlap_suffix_prefix_len(full, full) == len(full)
    # Unicode text: the returned length is a character count, valid to slice next_text.
    uni = "héllo wörld — èté automne hiver printemps"
    previous = f"prefix {uni}"
    next_text = f"{uni} suffix"
    k = snapshot.overlap_suffix_prefix_len(previous, next_text)
    assert next_text[:k] == uni
    assert next_text[k:] == " suffix"


def test_source_block_budget_is_global_not_per_document() -> None:
    # F7: 2 documents, each 4 chunks x 10 chars, ranked chunk ord 0; budget 50.
    # Ranked chars = 20; the remaining 30 goes to rank 1 (3 chunks) -> 5 chunks in all,
    # not 4 per document (which the old per-document 160k budget produced).
    docs = [
        _doc("dsid_a", _chunks(["a" * 10, "b" * 10, "c" * 10, "d" * 10])),
        _doc("dsid_b", _chunks(["e" * 10, "f" * 10, "g" * 10, "h" * 10])),
    ]
    included = snapshot.included_chunks_for_documents(docs, context_max_chars=50)
    assert [[c.ord for c in chunks] for chunks in included] == [[0, 1, 2, 3], [0]]
    block = snapshot.source_block(docs, context_max_chars=50)
    assert block == (
        "Sources:\n\n"
        "[1] (library · src)\n"
        "aaaaaaaaaa\n\nbbbbbbbbbb\n\ncccccccccc\n\ndddddddddd\n\n"
        "[2] (library · src)\n"
        "eeeeeeeeee\n\n"
    )


def _fair_fixture() -> list[Doc]:
    # Rust fair_fixture: 3 documents, ranked ord 0 (100 chars) and 9 unranked chunks of 1,000.
    docs: list[Doc] = []
    for di in range(3):
        chunks = tuple(
            Chunk(
                ord,
                (f"d{di}o{ord}-" + "x" * 1_100)[: (100 if ord == 0 else 1_000)],
            )
            for ord in range(10)
        )
        docs.append(_doc(f"dsid_{di}", chunks))
    return docs


def test_allocation_matches_rust_fair_and_rank_ordered_fixtures() -> None:
    docs = _fair_fixture()
    # Fair on, cap 10,300 = 300 ranked + 10,000 expansion. Share = 3,333/doc: pass 1 adds 3
    # chunks to every doc (9,000), pass 2 gives the 1,000 left to rank 1.
    fair = snapshot.included_chunks_for_documents(docs, context_max_chars=10_300, fair=True)
    assert [[c.ord for c in chunks] for chunks in fair] == [
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3],
        [0, 1, 2, 3],
    ]
    assert sum(len(c.text) for chunks in fair for c in chunks) == 10_300
    # Historical rank-ordered allocation: rank 1 takes its 9 chunks, rank 2 one, rank 3 none.
    off = snapshot.included_chunks_for_documents(docs, context_max_chars=10_300, fair=False)
    assert [[c.ord for c in chunks] for chunks in off] == [
        list(range(10)),
        [0, 1],
        [0],
    ]
    assert sum(len(c.text) for chunks in off for c in chunks) == 10_300
    # Totals come from the document's chunks (10 each).
    assert [len(d.chunks) for d in docs] == [10, 10, 10]


def test_source_block_fair_fixture_marks_partial_and_fair_off_does_not() -> None:
    docs = _fair_fixture()
    fair_block = snapshot.source_block(docs, context_max_chars=10_300, fair=True)
    assert "partial (5 of 10 passages; not the whole document)" in fair_block
    assert fair_block.count("partial (4 of 10 passages; not the whole document)") == 2
    assert "[1] (library · src · partial (5 of 10 passages; not the whole document))" in fair_block
    off_block = snapshot.source_block(docs, context_max_chars=10_300, fair=False)
    assert "partial" not in off_block
    assert "[1] (library · src)\n" in off_block
    # The system prompt is unaffected: only the source block carries the marker.
    assert snapshot.source_block([], context_max_chars=100) == "Sources:\n\n(no sources found)\n\n"


def test_source_block_fair_mode_marks_partial_documents_and_strips_overlap() -> None:
    shared = "shared boundary phrase here ok"  # 30 chars (>= 20)
    first = f"alpha first passage {shared}"
    second = f"{shared} and the tail of the second passage"
    third = "third passage that does not fit the tight budget"
    doc = _doc("dsid_a", _chunks([first, second, third]), ranked_ords=(0,))
    budget = len(first) + len(second)
    # Off: byte-identical to the historical block, no marker, overlap repeated.
    off = snapshot.source_block([doc], context_max_chars=budget, fair=False)
    assert off == f"Sources:\n\n[1] (library · src)\n{first}\n\n{second}\n\n"
    assert "partial" not in off
    assert off.count(shared) == 2
    # On: partial marker and the shared boundary text appears once.
    fair = snapshot.source_block([doc], context_max_chars=budget, fair=True)
    assert fair == (
        "Sources:\n\n"
        "[1] (library · src · partial (2 of 3 passages; not the whole document))\n"
        f"{first}\n\n and the tail of the second passage\n\n"
    )
    assert fair.count(shared) == 1
    assert "and the tail of the second passage" in fair
    # A complete document (included == total) gets no marker.
    complete = snapshot.source_block(
        [doc], context_max_chars=len(first) + len(second) + len(third), fair=True
    )
    assert "partial" not in complete
    assert complete.count(shared) == 1
    assert third in complete
    # match_lines still come before the partial marker (src/ask.rs source_block_full order).
    matched = snapshot.source_block(
        [doc],
        context_max_chars=budget,
        fair=True,
        match_lines={"dsid_a": "2/3 question terms"},
    )
    assert (
        "[1] (library · src · 2/3 question terms · partial (2 of 3 passages; "
        "not the whole document))\n" in matched
    )


def test_fair_small_budget_uses_equal_share_before_the_floor() -> None:
    # Mirrors allocate_extra_chunks_fair_small_budget_shares_before_rank_one in src/ask.rs:
    # 3 documents, 5 chunks of 400 chars each, ranked ord 0, cap 2,800 (ranked 1,200, remaining
    # 1,600 < 3 * 1,000 floor). With the floor the share would be 1,000 and rank 3 would starve;
    # the equal share (533) gives every document one extra chunk, then rank 1 takes the surplus.
    docs = [
        _doc(
            f"dsid_{di}",
            tuple(Chunk(ord_, "x" * 400) for ord_ in range(5)),
            ranked_ords=(0,),
        )
        for di in range(3)
    ]
    included = snapshot.included_chunks_for_documents(docs, context_max_chars=2_800, fair=True)
    assert [[c.ord for c in chunks] for chunks in included] == [
        [0, 1, 2],
        [0, 1],
        [0, 1],
    ]
    added = [sum(1 for c in chunks if c.ord != 0) for chunks in included]
    assert added == [2, 1, 1]
    assert sum(len(c.text) for chunks in included for c in chunks) == 2_800


def test_strip_markers_requires_a_non_empty_numeric_inner() -> None:
    assert "".join(snapshot._strip_markers("a [1] b [2, 3] c [G1] d")) == "a  b  c  d"
    # An empty bracket or a blank part is not a citation marker and stays in the span.
    assert "".join(snapshot._strip_markers("[] [1, ] [,] [x] [1a]")) == ("[] [1, ] [,] [x] [1a]")
    body, span = snapshot.split_short_answer("Answer [1].\nShort answer: [] item [2]")
    assert body == "Answer [1]."
    assert span == "[] item"


def test_source_block_keeps_ranked_chunks_even_when_they_exceed_the_cap() -> None:
    docs = [
        _doc("dsid_a", _chunks(["a" * 10, "b" * 10])),
        _doc("dsid_b", _chunks(["c" * 10, "d" * 10])),
    ]
    included = snapshot.included_chunks_for_documents(docs, context_max_chars=15)
    assert [[c.ord for c in chunks] for chunks in included] == [[0], [0]]
    block = snapshot.source_block(docs, context_max_chars=15, fair=True)
    assert "aaaaaaaaaa" in block and "cccccccccc" in block
    assert "bbbbbbbbbb" not in block and "dddddddddd" not in block
    # Fair mode marks the ranked-only documents partial (1 of 2 passages).
    assert block.count("partial (1 of 2 passages; not the whole document)") == 2
    stats = snapshot.source_budget_stats(docs, context_max_chars=15, fair=True)
    assert stats.source_chars == 20
    assert stats.source_chars_available == 40
    assert stats.prompt_truncated is True
    assert stats.prompt_over_budget is True


def test_source_budget_stats_reports_truncation_and_over_budget() -> None:
    docs = [
        _doc("dsid_a", _chunks(["a" * 10, "b" * 10, "c" * 10, "d" * 10])),
        _doc("dsid_b", _chunks(["e" * 10, "f" * 10, "g" * 10, "h" * 10])),
    ]
    tight = snapshot.source_budget_stats(docs, context_max_chars=50)
    assert tight.source_chars == 50
    assert tight.source_chars_available == 80
    assert tight.prompt_truncated is True
    assert tight.prompt_over_budget is False
    assert tight.context_max_chars == 50 and tight.expansion_fair is False

    roomy = snapshot.source_budget_stats(docs, context_max_chars=10_000, fair=True)
    assert roomy.source_chars == 80
    assert roomy.source_chars_available == 80
    assert roomy.prompt_truncated is False
    assert roomy.prompt_over_budget is False
    assert roomy.expansion_fair is True

    # Ranked chunks alone exceed a cap smaller than their length: the prompt still carries them.
    over = snapshot.source_budget_stats(docs, context_max_chars=15)
    assert over.source_chars == 20
    assert over.prompt_truncated is True
    assert over.prompt_over_budget is True


def test_checklist_sources_use_the_global_budget_and_fair_mode() -> None:
    docs = [
        _doc("dsid_a", _chunks(["a" * 10, "b" * 10, "c" * 10, "d" * 10])),
        _doc("dsid_b", _chunks(["e" * 10, "f" * 10, "g" * 10, "h" * 10])),
    ]
    sources = replay_answer.checklist_sources(docs, context_max_chars=50)
    assert [s.number for s in sources] == [1, 2]
    assert sources[0].text == "\n".join(["a" * 10, "b" * 10, "c" * 10, "d" * 10])
    assert sources[1].text == "e" * 10
    # Precomputed included chunks (the server expands before source-match/cap) are honoured.
    included = snapshot.included_chunks_for_documents(docs, context_max_chars=50)
    precomputed = replay_answer.checklist_sources(docs, context_max_chars=50, included=included)
    assert [s.text for s in precomputed] == [s.text for s in sources]


def test_source_match_lines_scan_only_the_included_chunks() -> None:
    doc = _doc(
        "dsid_a",
        _chunks(["Project Orion config", "Project Orion archive"]),
        ranked_ords=(0,),
        title="Thread",
    )
    terms = replay_answer.question_terms('What is the "archive" of Project Orion?')
    all_line = replay_answer.match_lines_for_documents(terms, [doc], 20)
    assert all_line["dsid_a"] == "3/3 question terms"
    included = snapshot.included_chunks_for_documents(
        [doc], context_max_chars=len("Project Orion config")
    )
    assert [[c.ord for c in chunks] for chunks in included] == [[0]]
    # With only the ranked chunk kept, the dropped chunk's text is not scanned.
    line = replay_answer.match_lines_for_documents(terms, [doc], 20, included=included)
    assert line["dsid_a"] == "2/3 question terms"
