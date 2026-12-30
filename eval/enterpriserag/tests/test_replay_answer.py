"""replay_answer.py + snapshot.py + prompts.py: prompt rendering, post-processing, replay loop."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path

import httpx
import pytest
import respx

import prompts
import replay_answer
import snapshot
from snapshot import Chunk, Doc, SnapshotRow, render_messages

HERE = Path(__file__).resolve().parents[1]
ASK_RS = HERE.parents[1] / "src" / "ask.rs"
CHAT_URL = "http://chat.test/v1"
ASK_URL = f"{CHAT_URL}/chat/completions"


def _doc(
    dsid: str = "dsid_aaa",
    *,
    source: str = "slack",
    title: str | None = "Thread title",
    path: tuple[str, ...] = ("root", "group-slack", "leaf-1"),
    chunks: tuple[Chunk, ...] = (Chunk(0, "first chunk"), Chunk(1, "second chunk")),
    ranked_ords: tuple[int, ...] = (0,),
) -> Doc:
    return Doc(
        dsid=dsid,
        source=source,
        title=title,
        store_path=path,
        chunks=chunks,
        ranked_ords=ranked_ords,
    )


def _chat_response(content: str, finish: str = "stop") -> dict[str, object]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]
    }


# --- prompts ---------------------------------------------------------------------------------


def _extract_ask_rs_prompt() -> str | None:
    if not ASK_RS.is_file():
        return None
    src = ASK_RS.read_text(encoding="utf-8")
    m = re.search(r'const SYNTHESIS_SYSTEM_PROMPT: &str = "(.*?)";\n', src, re.S)
    if not m:
        return None
    return re.sub(r"\\\n\s*", "", m.group(1))


def test_prompt_variants_match_the_server_source() -> None:
    """The server's synthesis prompt is one of the named variants (no silent drift)."""
    literal = _extract_ask_rs_prompt()
    if literal is None:
        pytest.skip("src/ask.rs not available in this checkout")
    assert literal in prompts.PROMPTS.values()


def _extract_ask_rs_const(name: str) -> str | None:
    if not ASK_RS.is_file():
        return None
    src = ASK_RS.read_text(encoding="utf-8")
    m = re.search(rf'const {name}: &str = "(.*?)";\n', src, re.S)
    if not m:
        return None
    joined = re.sub(r"\\\n\s*", "", m.group(1))
    # Decode the Rust string escapes (e.g. \" in the JSON contract of SOURCE_MATCH_PROMPT).
    return json.loads(f'"{joined}"')


def test_verify_prompts_match_the_server_source() -> None:
    """The server's additive, supplement and aggregate verify prompts equal the replay variants."""
    additive = _extract_ask_rs_const("VERIFY_ADDITIVE_PROMPT")
    supplement = _extract_ask_rs_const("VERIFY_SUPPLEMENT_PROMPT")
    aggregate = _extract_ask_rs_const("VERIFY_AGGREGATE_PROMPT")
    if additive is None or supplement is None or aggregate is None:
        pytest.skip("src/ask.rs not available in this checkout")
    assert additive == prompts.VERIFY_ADDITIVE_PROMPT
    assert supplement == prompts.VERIFY_SUPPLEMENT_PROMPT
    assert aggregate == prompts.VERIFY_AGGREGATE_PROMPT
    assert additive == prompts.VERIFY_PROMPTS["additive"]
    assert supplement == prompts.VERIFY_PROMPTS["supplement"]
    assert aggregate == prompts.VERIFY_PROMPTS["aggregate"]


def test_verify_max_tokens_mirrors_the_server_budget() -> None:
    """Mirror of src/ask.rs verify_max_tokens: clamp(4096, MAX_ANSWER_TOKENS=8192)."""
    assert replay_answer.MAX_ANSWER_TOKENS == 8192
    assert replay_answer.VERIFY_MIN_TOKENS == 4096
    assert replay_answer.verify_max_tokens(512) == 4096
    assert replay_answer.verify_max_tokens(2048) == 4096
    assert replay_answer.verify_max_tokens(4096) == 4096
    assert replay_answer.verify_max_tokens(7000) == 7000
    assert replay_answer.verify_max_tokens(8192) == 8192
    assert replay_answer.verify_max_tokens(12000) == 8192


def test_source_match_prompt_matches_the_server_source() -> None:
    """The server's source-match prompt equals the replay variant (strict JSON contract)."""
    literal = _extract_ask_rs_const("SOURCE_MATCH_PROMPT")
    if literal is None:
        pytest.skip("src/ask.rs not available in this checkout")
    assert literal == prompts.SOURCE_MATCH_PROMPT
    assert '{"match":[k,...],"reason":"..."}' in literal
    assert "strict JSON only" in literal


def test_merge_aggregate_matches_the_server_contract() -> None:
    merge_aggregate = replay_answer.merge_aggregate

    draft = "The Platform team has 15 items [1]."
    assert merge_aggregate(draft, "NONE") == draft
    assert merge_aggregate(draft, "") == draft
    # An Aggregate: correction replaces the draft (the old figure is not kept beside it); the
    # `Aggregate:` protocol label is stripped from the user-visible replacement.
    merged = merge_aggregate(
        draft, "- One more item [4].\nAggregate: 16 items for Platform [1][4]."
    )
    assert merged == "16 items for Platform [1][4].\n\n- One more item [4]."
    assert "15 items" not in merged
    assert "Aggregate:" not in merged
    assert merge_aggregate(draft, "Aggregate: 16 items [1].") == "16 items [1]."
    # An Unavailable: note is prepended; the draft follows.
    unavail = merge_aggregate(draft, "Unavailable: the sources do not state the rate.")
    assert unavail == "Unavailable: the sources do not state the rate.\n\n" + draft
    # Bullets only: appended to the draft.
    bullets = merge_aggregate(draft, "- One more item [4].")
    assert bullets == draft + "\n\nAdditional items from the sources:\n- One more item [4]."
    prose = merge_aggregate(draft, "The sources also state the 50 MiB cap [2].")
    assert prose == draft + "\n\nThe sources also state the 50 MiB cap [2]."


def test_merge_aggregate_parses_markdown_and_none_followed_by_special_lines() -> None:
    merge_aggregate = replay_answer.merge_aggregate
    draft = "The Platform team has 15 items [1]."
    for reply in (
        "**Aggregate:** 16 items for Platform [1][4].",
        "### Aggregate: 16 items for Platform [1][4].",
        "- **Aggregate:** 16 items for Platform [1][4].",
    ):
        merged = merge_aggregate(draft, reply)
        assert merged == "16 items for Platform [1][4].", reply
        assert "Aggregate:" not in merged, reply
    unavail = merge_aggregate(draft, "**Unavailable:** the sources do not state the rate.")
    assert unavail == "Unavailable: the sources do not state the rate.\n\n" + draft
    assert merge_aggregate(draft, "NONE\nAggregate: 16 items [1].") == "16 items [1]."
    assert replay_answer.reply_has_aggregate_correction("NONE\n**Aggregate:** 16 items [1].")
    assert not replay_answer.reply_has_aggregate_correction("NONE\n- an item [1].")


def test_is_aggregation_question_matches_the_server_cues() -> None:
    is_aggregation_question = replay_answer.is_aggregation_question

    assert is_aggregation_question(
        "Across all incident postmortems, which Redwood team was assigned the most "
        "follow-up action items?"
    )
    assert is_aggregation_question(
        "How many weekly status updates for Project Orion marked the project as 'At Risk'?"
    )
    assert is_aggregation_question(
        "For the Proxima Bank 429 spike, what caused the throttling and what temporary "
        "policy exception did we apply?"
    )
    assert not is_aggregation_question("What is the default stream_idle_timeout_ms?")
    assert not is_aggregation_question("Which region hosts the billing ledger?")
    # An interrogative word inside a subordinate clause is not a second question clause.
    assert not is_aggregation_question(
        "What is the name of the new metric added so SRE can track when server-side "
        "streaming sessions get finalized due to hitting the time limit?"
    )
    # Bare process / sop / steps words are not aggregation cues.
    assert not is_aggregation_question(
        "What is the expected turnaround time for security to approve access to a high risk "
        "internal tool role in Redwood's tool access governance process?"
    )
    # Complete-procedure phrases, enumerate pairs and phrase cues fire.
    for q in (
        "What is the complete SOP for enabling customer-managed audit log export?",
        "What is Redwood Inference's end-to-end process for making a production change?",
        "What is the procedure for rotating a tenant signing key across regions?",
        "Enumerate every team that owns a deployment pipeline.",
        "List the regions that host the billing ledger.",
        "What are all the retention periods?",
        "Summarize every incident in RMT.",
        "Summarize all incidents in RMT.",
        "List all retention policies.",
        "List every customer exception.",
        "Which customers were granted an exception to the default retention policy?",
        "Which users were granted an exception?",
    ):
        assert is_aggregation_question(q), q
    # Bare all/each/every and generic which-plural are not cues (the new rule).
    for q in (
        "What happened at the all-hands meeting for the engineering team?",
        "What does each entry in the contract conformance results ledger contain?",
        "Which items are listed in the hiring workflow document for managers?",
        "Which customers have been granted an exception to the default retention policy?",
    ):
        assert not is_aggregation_question(q), q
    assert replay_answer.question_clause_count("What is the capital of France?") == 1


def test_v11_prompt_lacks_the_v13_clauses_and_v16_has_them() -> None:
    assert "the sources are numbered in relevance order" not in prompts.SYNTHESIS_V11
    assert "answer from that source alone" not in prompts.SYNTHESIS_V11
    assert "the sources are numbered in relevance order" in prompts.SYNTHESIS_V16
    assert "answer from that source alone" in prompts.SYNTHESIS_V16
    assert len(prompts.SYNTHESIS_V11) < len(prompts.SYNTHESIS_V16)


def test_resolve_prompt_variants_and_file(tmp_path: Path) -> None:
    assert prompts.resolve_prompt("v11") == prompts.SYNTHESIS_V11
    assert prompts.resolve_prompt("v16") == prompts.SYNTHESIS_V16
    with pytest.raises(ValueError, match="unknown prompt variant"):
        prompts.resolve_prompt("nope")
    custom = tmp_path / "sys.txt"
    custom.write_text("You answer from the sources.")
    assert prompts.resolve_prompt("v11", custom) == "You answer from the sources."
    custom.write_text("   ")
    with pytest.raises(ValueError, match="empty"):
        prompts.resolve_prompt("v11", custom)


# --- prompt rendering ------------------------------------------------------------------------


def test_source_label_matches_server_format() -> None:
    doc = _doc()
    assert (
        snapshot.source_label(doc, None, None)
        == "root / group-slack / leaf-1 · slack · Thread title"
    )
    assert (
        snapshot.source_label(doc, 2, 2)
        == "root / group-slack / leaf-1 · slack · Thread title · p. 2"
    )
    assert (
        snapshot.source_label(doc, 2, 5)
        == "root / group-slack / leaf-1 · slack · Thread title · p. 2–5"
    )
    no_title = Doc(dsid="d", source="gmail", title=None, store_path=("r",), chunks=())
    assert snapshot.source_label(no_title, None, None) == "r · gmail"


def test_source_block_lists_each_document_once_with_chunks_in_ord_order() -> None:
    docs = [
        _doc(chunks=(Chunk(1, "second"), Chunk(0, "first")), ranked_ords=(1,)),
        _doc("dsid_bbb", source="github", title="Issue", chunks=(Chunk(0, "issue body"),)),
    ]
    block = snapshot.source_block(docs, context_max_chars=10_000)
    assert block == (
        "Sources:\n\n"
        "[1] (root / group-slack / leaf-1 · slack · Thread title)\n"
        "first\n\nsecond\n\n"
        "[2] (root / group-slack / leaf-1 · github · Issue)\n"
        "issue body\n\n"
    )


def test_source_block_empty_says_no_sources() -> None:
    assert snapshot.source_block([], context_max_chars=100) == "Sources:\n\n(no sources found)\n\n"


def test_source_label_and_block_append_match_lines_only_when_given() -> None:
    doc = _doc()
    assert snapshot.source_label(doc, None, None) == (
        "root / group-slack / leaf-1 · slack · Thread title"
    )
    assert snapshot.source_label(doc, None, None, "2/3 question terms") == (
        "root / group-slack / leaf-1 · slack · Thread title · 2/3 question terms"
    )
    block = snapshot.source_block(
        [doc], context_max_chars=10_000, match_lines={"dsid_aaa": "2/3 question terms"}
    )
    assert block.startswith(
        "Sources:\n\n[1] (root / group-slack / leaf-1 · slack · Thread title · "
        "2/3 question terms)\n"
    )


def test_source_match_helpers_mirror_the_server() -> None:
    terms = replay_answer.question_terms(
        'What is the "Retention Policy" for Project Orion in 2026-02-14?'
    )
    assert terms.terms == ("retention policy", "project", "orion", "2026-02-14")
    assert "retention policy" in terms.phrases
    assert "project orion" in terms.phrases
    assert (
        replay_answer.source_match_line(
            terms, "Retention Policy for Project Orion", "Effective 2026-02-14."
        )
        == '4/4 question terms; title phrases: "retention policy", "project orion"'
    )
    assert (
        replay_answer.source_match_line(terms, "Retention Policy", "Effective 2026-03-01.")
        == '1/4 question terms; title phrases: "retention policy"'
    )
    five = replay_answer.question_terms("What is 5?")
    assert five.terms == ("5",)
    assert replay_answer.source_match_line(five, None, "The limit is 50.") == ("0/1 question terms")
    assert replay_answer.source_match_line(five, None, "The limit is 5.") == ("1/1 question terms")
    # Candidates and match lines.
    docs = [
        _doc("dsid_a", source="slack", title="Thread A"),
        _doc("dsid_b", source="gmail", title="Thread B"),
    ]
    cands = replay_answer.source_match_candidates(terms, docs, 20)
    assert cands[0][0] == 1 and cands[0][1] == "dsid_a"
    assert cands[0][2] == "[1] slack · Thread A · 0/4 question terms · first chunk"
    # The candidate line carries the deterministic match line and an excerpt centred on a rare
    # question term; the max considers 50 docs and the chat call uses 200 tokens.
    assert replay_answer.SOURCE_MATCH_MAX_TOKENS == 200
    assert replay_answer.SOURCE_MATCH_MAX_DOCS == 50
    assert replay_answer.SOURCE_MATCH_DEFAULT_DOCS == 20
    prefix = "general filler text about the platform and its services " * 8
    centred = f"{prefix}the retention policy for Project Orion applies. {prefix}"
    doc = _doc(
        "dsid_orion",
        title="Retention Policy for Project Orion",
        chunks=(Chunk(0, centred),),
        ranked_ords=(0,),
    )
    orion_terms = replay_answer.question_terms("What is the retention policy for Project Orion?")
    line = replay_answer.source_match_candidates(orion_terms, [doc], 20)[0][2]
    assert "question terms" in line and "title phrases" in line
    excerpt = line.rsplit(" · ", 1)[-1]
    assert len(excerpt) <= replay_answer.SOURCE_MATCH_EXCERPT_CHARS
    assert "Project Orion" in excerpt
    lines = replay_answer.match_lines_for_documents(
        replay_answer.question_terms("What is Thread?"), docs, 20
    )
    assert set(lines) == {"dsid_a", "dsid_b"}
    # Parser: JSON object, fenced JSON, bare list; rejects prose/out-of-range/dupes.
    parse = replay_answer.parse_source_match
    assert parse('{"match":[2,4],"reason":"same"}', 5) == [2, 4]
    assert parse('```json\n{"match":[1],"reason":"ok"}\n```', 3) == [1]
    assert parse("[1, 3]", 3) == [1, 3]
    assert parse('{"match":[]}', 3) == []
    for bad in (
        "",
        "Sources 2 and 3 match.",
        '{"match":[0]}',
        '{"match":[4]}',
        '{"match":[2,2]}',
        '{"match":["2"]}',
        '{"match":[1]} because it matches',
        "not json",
    ):
        assert parse(bad, 3) is None, bad
    # Reorder / cap.
    docs3 = [_doc("a"), _doc("b"), _doc("c")]
    assert [d.dsid for d in replay_answer.reorder_documents(docs3, [2])] == ["b", "a", "c"]
    assert [d.dsid for d in replay_answer.reorder_documents(docs3, [3, 1])] == [
        "a",
        "c",
        "b",
    ]
    assert [d.dsid for d in replay_answer.reorder_documents(docs3, [])] == ["a", "b", "c"]
    assert [d.dsid for d in replay_answer.cap_documents(docs3, 0)] == ["a", "b", "c"]
    assert [d.dsid for d in replay_answer.cap_documents(docs3, 2)] == ["a", "b"]
    assert [d.dsid for d in replay_answer.cap_documents(docs3, 5)] == ["a", "b", "c"]
    assert [
        d.dsid for d in replay_answer.cap_documents_for_question(docs3, "How many incidents?", 1)
    ] == ["a", "b", "c"]
    assert [
        d.dsid for d in replay_answer.cap_documents_for_question(docs3, "What is the limit?", 1)
    ] == ["a"]


def test_included_chunks_uses_one_global_budget_across_documents() -> None:
    # Both documents share the single global budget, as in the server's expand_document_evidence.
    chunks_a = tuple(Chunk(i, chr(ord("a") + i) * 10) for i in range(4))
    chunks_b = tuple(Chunk(i, chr(ord("e") + i) * 10) for i in range(4))
    doc_a = _doc("dsid_a", chunks=chunks_a, ranked_ords=(0,))
    doc_b = _doc("dsid_b", chunks=chunks_b, ranked_ords=(0,))
    # Ranked chunks: 10 + 10 = 20; budget 50 leaves room for 3 more in rank order.
    # Rank 1 takes all its unranked chunks (30 chars); rank 2 gets none.
    included = snapshot.included_chunks_for_documents([doc_a, doc_b], context_max_chars=50)
    assert [[c.ord for c in chunks] for chunks in included] == [[0, 1, 2, 3], [0]]
    # The per-document budget trap would have included all four chunks of both documents.
    assert sum(len(chunks) for chunks in included) == 5
    # The ranked chunk always survives, even when it is last and the budget is tight.
    doc = _doc(chunks=tuple(Chunk(i, "x" * 10) for i in range(4)), ranked_ords=(2,))
    kept = snapshot.included_chunks(doc, 10)
    assert [c.ord for c in kept] == [2]


def test_render_messages_is_the_server_prompt_shape() -> None:
    msgs = render_messages("SYS", "What is X?", [_doc()])
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[1]["content"] == (
        "Sources:\n\n[1] (root / group-slack / leaf-1 · slack · Thread title)\n"
        "first chunk\n\nsecond chunk\n\nQuestion: What is X?"
    )


# --- post-processing -------------------------------------------------------------------------


def test_split_short_answer_strips_trailing_line_and_keeps_last() -> None:
    body, span = replay_answer.split_short_answer(
        "The answer is 42 [1].\nShort answer: forty-two\n"
    )
    assert body == "The answer is 42 [1]."
    assert span == "forty-two"

    body, span = replay_answer.split_short_answer(
        "A [1].\nShort answer: first\nmore prose\nShort answer: **second** [2]\n"
    )
    # Only the last matching line is removed (the earlier one stays in the body, as in the server).
    assert body == "A [1].\nShort answer: first\nmore prose"
    assert span == "second"


def test_split_short_answer_leaves_text_without_a_line_or_with_an_overlong_span() -> None:
    text = "Plain answer with no trailing line [1]."
    assert replay_answer.split_short_answer(text) == (text, None)
    long_span = "Short answer: " + "word " * 100
    text = f"Body.\n{long_span}"
    body, span = replay_answer.split_short_answer(text)
    assert span is None and body == text


def test_extract_citations_matches_the_server_parser() -> None:
    assert replay_answer.extract_citations("a [1] b [2, 3] c [1]", 5) == [1, 2, 3]
    assert replay_answer.extract_citations("[[2]] cites", 5) == [2]
    assert replay_answer.extract_citations("[0] [9] out of range", 5) == []
    assert replay_answer.extract_citations("[abc] and [2026]", 5) == []
    assert replay_answer.extract_citations("no markers", 5) == []
    assert replay_answer.extract_citations("[1, x] broken", 5) == []


def test_postprocess_answer_maps_citations_to_dsids_with_fallback() -> None:
    docs = [_doc("dsid_a"), _doc("dsid_b")]
    body, span, doc_ids = replay_answer.postprocess_answer("Answer [2] then [1].", docs)
    assert body == "Answer [2] then [1]." and span is None
    assert doc_ids == ["dsid_b", "dsid_a"]
    _body, _span, doc_ids = replay_answer.postprocess_answer("No citation here.", docs)
    assert doc_ids == ["dsid_a", "dsid_b"]


def test_postprocess_answer_extracts_citations_from_the_span_line_too() -> None:
    # Mirrors src/ask.rs finish_ask: citations are parsed from the raw reply BEFORE
    # split_short_answer removes the trailing Short answer line.
    docs = [_doc("dsid_a"), _doc("dsid_b")]
    body, span, doc_ids = replay_answer.postprocess_answer(
        "The limit is 10 MB [1].\nShort answer: 10 MB [2]", docs
    )
    assert body == "The limit is 10 MB [1]."
    assert span == "10 MB"
    assert doc_ids == ["dsid_a", "dsid_b"]
    _body, _span, only_span = replay_answer.postprocess_answer(
        "No marker in the body.\nShort answer: value [2]", docs
    )
    assert only_span == ["dsid_b"]


def test_citation_numbers_rejects_non_ascii_digits() -> None:
    # Rust parses each part with usize::from_str (ASCII only); str.isdigit() accepts Unicode
    # digits such as superscript 2 that int() then rejects.
    assert replay_answer.citation_numbers("[²] and [1] and [٢]") == [1]
    assert replay_answer.citation_numbers("[] [1, ]") == []


def test_tenant_level_project_id_is_the_reversed_uuid() -> None:
    import judge_shim

    tenant = "0195f48b-d000-7000-8000-000000000100"
    assert replay_answer.tenant_level_project_id(tenant) == (
        judge_shim.tenant_level_project_id(tenant)
    )
    assert replay_answer.tenant_level_project_id("not-a-uuid") is None
    assert replay_answer.tenant_level_project_id("00000000-0000-0000-0000-000000000000") is None


# --- chat call -------------------------------------------------------------------------------


def test_chat_complete_sends_the_server_body_and_retries_transient() -> None:
    import asyncio

    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(503, json={"error": {"code": "generation_unavailable"}})
        return httpx.Response(200, json=_chat_response("  OK  "))

    async def scenario() -> replay_answer.ChatResult:
        async with httpx.AsyncClient() as http:
            return await replay_answer.chat_complete(
                http,
                ASK_URL,
                {"Authorization": "Bearer t"},
                model="local-llm",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=2048,
                temperature=0.0,
                enable_reasoning=False,
                retries=2,
                backoff=(0.0,),
            )

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        res = asyncio.run(scenario())
    assert res.text == "OK" and res.attempts == 2
    body = calls[0]
    assert body["model"] == "local-llm" and body["max_tokens"] == 2048
    assert body["temperature"] == 0.0 and body["enable_reasoning"] is False
    assert body["messages"] == [{"role": "user", "content": "hi"}]


def test_chat_complete_does_not_retry_a_400() -> None:
    import asyncio

    async def scenario() -> None:
        async with httpx.AsyncClient() as http:
            await replay_answer.chat_complete(
                http,
                ASK_URL,
                {},
                model="m",
                messages=[],
                max_tokens=10,
                temperature=0.0,
                enable_reasoning=False,
                retries=3,
                backoff=(0.0,),
            )

    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(ASK_URL).respond(400, json={"error": {"code": "bad"}})
        with pytest.raises(replay_answer.ReplayError, match="HTTP 400"):
            asyncio.run(scenario())
    assert route.call_count == 1


# --- replay loop -----------------------------------------------------------------------------


def _questions(tmp_path: Path, ids: list[str]) -> Path:
    path = tmp_path / "questions.jsonl"
    rows = [
        {
            "question_id": qid,
            "question_type": "basic",
            "source_types": ["slack"],
            "question": f"Question {qid}?",
            "expected_doc_ids": ["dsid_" + hashlib.sha256(qid.encode()).hexdigest()[:16]],
            "gold_answer": "gold",
            "answer_facts": ["fact"],
        }
        for qid in ids
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_merge_supplement_keeps_the_draft_and_appends_only_bullets() -> None:
    draft = "The limit is 10 MiB [1]."
    assert replay_answer.merge_supplement(draft, "NONE") == draft
    assert replay_answer.merge_supplement(draft, " none. ") == draft
    assert replay_answer.merge_supplement(draft, "") == draft
    reply = (
        "Here is what I found:\n"
        "- The total request limit is 50 MiB [1].\n"
        "- max_file_size is the key [2]."
    )
    merged = replay_answer.merge_supplement(draft, reply)
    assert merged.startswith(draft)
    assert "Additional details from the sources:" in merged
    assert "The total request limit is 50 MiB [1]." in merged
    assert "Here is what I found" not in merged
    prose = replay_answer.merge_supplement(draft, "The timeout is 30 s [2].")
    assert prose.endswith("The timeout is 30 s [2].")
    # A NONE first line does not discard bullets that follow it (mirrors merge_aggregate).
    none_bullets = replay_answer.merge_supplement(draft, "NONE\n- The total limit is 50 MiB [2].")
    assert none_bullets.startswith(draft)
    assert "Additional details from the sources:" in none_bullets
    assert "- The total limit is 50 MiB [2]." in none_bullets
    assert "NONE" not in none_bullets
    # NONE followed by prose keeps the prose.
    none_prose = replay_answer.merge_supplement(draft, "NONE\nThe timeout is 30 s [2].")
    assert none_prose.endswith("The timeout is 30 s [2].")
    assert "NONE" not in none_prose
    # NONE-only replies leave the draft unchanged.
    assert replay_answer.merge_supplement(draft, "NONE\nNONE") == draft


def test_merge_supplement_drops_ticked_bullets() -> None:
    draft = "The limit is 10 MiB [1]."
    # Ticked checklist bullets are not facts: drop them, keep the real bullets.
    mixed = replay_answer.merge_supplement(
        draft, "- covered item ✓\n- The total limit is 50 MiB [1]."
    )
    assert "- The total limit is 50 MiB [1]." in mixed
    assert "✓" not in mixed and "covered item" not in mixed
    # A checklist whose every bullet is ticked appends nothing (not the whole reply).
    all_ticked = "- covered item ✓\n- another covered item ✔"
    assert replay_answer.merge_supplement(draft, all_ticked) == draft


def test_merge_aggregate_drops_ticked_bullets() -> None:
    draft = "The Platform team has 15 items [1]."
    mixed = replay_answer.merge_aggregate(
        draft, "- covered item ✓\n- One more item [4].\nAggregate: 16 items [1][4]."
    )
    assert mixed == "16 items [1][4].\n\n- One more item [4]."
    assert "✓" not in mixed
    assert replay_answer.merge_aggregate(draft, "- covered item ✓\n- another ✔") == draft
    kept = replay_answer.merge_aggregate(draft, "- covered item ✓\n- Real item [4].")
    assert kept == draft + "\n\nAdditional items from the sources:\n- Real item [4]."


def test_replay_with_supplement_verify_keeps_draft_and_appends(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (_doc("dsid_a"), _doc("dsid_b")))])
    out = tmp_path / "out"
    calls: list[str] = []
    user_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body["messages"][0]["content"])
        user_calls.append(body["messages"][1]["content"])
        if len(calls) == 1:
            return httpx.Response(200, json=_chat_response("The limit is 10 MiB [1]."))
        return httpx.Response(
            200, json=_chat_response("Thinking...\n- The total limit is 50 MiB [2].")
        )

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "supplement",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(calls) == 2
    assert calls[1] == prompts.VERIFY_SUPPLEMENT_PROMPT
    # The verify user message is the prompt's user message + the draft + a trailing newline
    # (the same rendering as src/ask.rs's verify message).
    assert user_calls[1] == user_calls[0] + "\n\nDraft answer:\nThe limit is 10 MiB [1].\n"
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"].startswith("The limit is 10 MiB [1].")
    assert "The total limit is 50 MiB [2]." in answer["answer"]
    assert "Thinking..." not in answer["answer"]
    assert answer["document_ids"] == ["dsid_a", "dsid_b"]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["verify"] is True
    assert replay["verify_mode"] == "supplement"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["verify"] is True
    assert meta["verify_mode"] == "supplement"


def test_replay_verify_floored_budget_rejects_truncation_and_keeps_finish(
    tmp_path: Path,
) -> None:
    """A verify call uses max(4096, --max-tokens) <= 8192; a truncated verify keeps the draft;
    the recorded finish_reason is the synthesis reply's, with the verify one stored separately."""
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (_doc("dsid_a"), _doc("dsid_b")))])
    out = tmp_path / "out"
    bodies: list[dict[str, object]] = []
    draft = "The limit is 10 MiB [1]."

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            # Synthesis reply is truncated at the small --max-tokens (512).
            return httpx.Response(200, json=_chat_response(draft, "length"))
        return httpx.Response(
            200, json=_chat_response("- The total limit is 50 MiB [2].", "length")
        )

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "supplement",
                "--max-tokens",
                "512",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(bodies) == 2
    assert bodies[0]["max_tokens"] == 512, "synthesis uses --max-tokens"
    assert bodies[1]["max_tokens"] == 4096, "verify floors at 4096"
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"] == draft, "a truncated verify reply is not applied"
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["finish_reason"] == "length", "the synthesis finish_reason is preserved"
    assert replay["verify_finish_reason"] == "length"
    assert replay["verify_truncated"] is True


def test_replay_verify_does_not_clobber_the_answer_finish_reason(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (_doc("dsid_a"), _doc("dsid_b")))])
    out = tmp_path / "out"
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=_chat_response("The limit is 10 MiB [1].", "length"))
        return httpx.Response(200, json=_chat_response("- The total limit is 50 MiB [2].", "stop"))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "supplement",
                "--max-tokens",
                "9000",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["finish_reason"] == "length", (
        "the verify reply's finish_reason is not recorded here"
    )
    assert replay["verify_finish_reason"] == "stop"
    assert replay.get("verify_truncated") is None
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert "50 MiB" in answer["answer"], "a non-truncated verify reply is applied"

    # An oversized --max-tokens is capped at MAX_ANSWER_TOKENS for the verify call.
    bodies: list[int] = []

    def capped(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body["max_tokens"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    out2 = tmp_path / "out2"
    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=capped)
        assert (
            replay_answer.main(
                [
                    "--questions",
                    str(questions),
                    "--snapshot",
                    str(snap_path),
                    "--prompt",
                    "v11",
                    "--verify",
                    "supplement",
                    "--max-tokens",
                    "9000",
                    "--chat-url",
                    CHAT_URL,
                    "--token",
                    "test-token",
                    "--out",
                    str(out2),
                    "--concurrency",
                    "1",
                ]
            )
            == 0
        )
    assert bodies == [9000, 8192], bodies


def test_replay_with_additive_verify_replaces_the_draft(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (_doc("dsid_a"), _doc("dsid_b")))])
    out = tmp_path / "out"
    calls: list[str] = []
    user_calls: list[str] = []
    draft = "The limit is 10 MiB [1] and the cap is 50 MiB [2]."

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body["messages"][0]["content"])
        user_calls.append(body["messages"][1]["content"])
        if len(calls) == 1:
            return httpx.Response(200, json=_chat_response(draft))
        # The additive rewrite drops the draft's [2] citation.
        return httpx.Response(200, json=_chat_response("The limit is 10 MiB [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "additive",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(calls) == 2
    assert calls[1] == prompts.VERIFY_ADDITIVE_PROMPT
    assert user_calls[1] == user_calls[0] + "\n\nDraft answer:\n" + draft + "\n"
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    # The additive pass replaces the draft with the rewritten answer, and the draft's dropped
    # [2] citation is re-attached (same as src/ask.rs refine_additive_answer).
    assert answer["answer"] == "The limit is 10 MiB [1].\n\nAlso cited: [2]"
    assert answer["document_ids"] == ["dsid_a", "dsid_b"]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["verify"] is True
    assert replay["verify_mode"] == "additive"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["verify"] is True
    assert meta["verify_mode"] == "additive"


def _run_verify_span_case(
    tmp_path: Path, verify: str, draft: str, reply: str, question: str = "What is the limit?"
) -> tuple[dict[str, object], dict[str, object]]:
    questions = _single_question(tmp_path, question)
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (_doc("dsid_a"), _doc("dsid_b")))])
    out = tmp_path / "out"
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json=_chat_response(draft))
        return httpx.Response(200, json=_chat_response(reply))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                verify,
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert calls["n"] == 2
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    return answer, replay


def test_replay_supplement_verify_reattaches_the_short_answer_span(tmp_path: Path) -> None:
    answer, replay = _run_verify_span_case(
        tmp_path,
        "supplement",
        "The limit is 10 MiB [1].\nShort answer: 10 MiB [1]",
        "- The total limit is 50 MiB [2].",
    )
    assert answer["answer"] == (
        "The limit is 10 MiB [1].\n\nAdditional details from the sources:\n"
        "- The total limit is 50 MiB [2]."
    )
    assert replay["short_answer"] == "10 MiB"


def test_replay_additive_verify_reattaches_the_short_answer_span(tmp_path: Path) -> None:
    answer, replay = _run_verify_span_case(
        tmp_path,
        "additive",
        "The limit is 10 MiB [1] and the cap is 50 MiB [2].\nShort answer: 10 MiB",
        "The limit is 10 MiB [1].",
    )
    assert answer["answer"] == "The limit is 10 MiB [1].\n\nAlso cited: [2]"
    assert replay["short_answer"] == "10 MiB"


def test_replay_aggregate_correction_drops_the_stale_short_answer_span(tmp_path: Path) -> None:
    question = (
        "Across all incident postmortems, which Redwood team was assigned "
        "the most follow-up action items?"
    )
    answer, replay = _run_verify_span_case(
        tmp_path,
        "aggregate",
        "The Platform team has 15 items [1].\nShort answer: Platform",
        "Aggregate: 16 items for Platform [1].",
        question,
    )
    assert answer["answer"] == "16 items for Platform [1]."
    assert replay["short_answer"] is None


def test_replay_aggregate_bullets_reattach_the_short_answer_span(tmp_path: Path) -> None:
    question = (
        "Across all incident postmortems, which Redwood team was assigned "
        "the most follow-up action items?"
    )
    answer, replay = _run_verify_span_case(
        tmp_path,
        "aggregate",
        "The Platform team has 15 items [1].\nShort answer: Platform",
        "- One more item [2].",
        question,
    )
    assert answer["answer"] == (
        "The Platform team has 15 items [1].\n\nAdditional items from the sources:\n"
        "- One more item [2]."
    )
    assert replay["short_answer"] == "Platform"


def test_preserve_draft_citations_mirrors_the_server() -> None:
    assert replay_answer.citation_numbers("a [1] b [2, 5] c [1] [x] [3]") == [1, 2, 5, 3]
    assert replay_answer.citation_numbers("no markers") == []
    draft = "The limit is 10 MiB [1] and the cap is 50 MiB [2]."
    assert (
        replay_answer.preserve_draft_citations(
            draft, "The limit is 10 MiB [1] and the cap is 50 MiB [2]."
        )
        == "The limit is 10 MiB [1] and the cap is 50 MiB [2]."
    )
    assert (
        replay_answer.preserve_draft_citations(draft, "The limit is 10 MiB [1].")
        == "The limit is 10 MiB [1].\n\nAlso cited: [2]"
    )
    assert (
        replay_answer.preserve_draft_citations(draft, "The limit is 10 MiB [1] and the cap [7].")
        == "The limit is 10 MiB [1] and the cap [7].\n\nAlso cited: [2]"
    )


def test_replay_verify_prompt_file_records_custom_mode(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (_doc("dsid_a"),))])
    prompt_file = tmp_path / "verify_prompt.txt"
    prompt_file.write_text("Custom verify prompt.", encoding="utf-8")
    out = tmp_path / "out"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_response("The limit is 10 MiB [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "additive",
                "--verify-prompt-file",
                str(prompt_file),
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["verify"] is True
    assert replay["verify_mode"] == "custom"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["verify"] is True
    assert meta["verify_mode"] == "custom"


def test_replay_with_aggregate_verify_correction_keeps_draft_citations(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps(
            {
                "question_id": "qst_0001",
                "question_type": "completeness",
                "source_types": ["slack"],
                "question": "Across all incident postmortems, which Redwood team was assigned "
                "the most follow-up action items?",
                "expected_doc_ids": ["dsid_a"],
                "gold_answer": "gold",
                "answer_facts": ["fact"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (_doc("dsid_a"), _doc("dsid_b")))])
    out = tmp_path / "out"
    calls: list[str] = []
    draft = "The Platform team has 15 items [1] and 16 follow-ups [2]."

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body["messages"][0]["content"])
        if len(calls) == 1:
            return httpx.Response(200, json=_chat_response(draft))
        # The correction replaces the draft and cites only [1].
        return httpx.Response(200, json=_chat_response("Aggregate: 16 items for Platform [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(path),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "aggregate",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(calls) == 2
    assert calls[1] == prompts.VERIFY_AGGREGATE_PROMPT
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    # The correction replaces the draft and the draft's dropped [2] is re-attached
    # (mirrors src/ask.rs refine_aggregate_answer_with_timeout).
    assert answer["answer"] == "16 items for Platform [1].\n\nAlso cited: [2]"
    assert answer["document_ids"] == ["dsid_a", "dsid_b"]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["verify_mode"] == "aggregate"
    assert replay["aggregate_question"] is True


def test_replay_without_verify_records_off(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (_doc("dsid_a"),))])
    out = tmp_path / "out"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_response("The limit is 10 MiB [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["verify"] is False
    assert replay["verify_mode"] == "off"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["verify"] is False
    assert meta["verify_mode"] == "off"


def test_replay_from_snapshot_writes_erb_answers_and_meta(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001", "qst_0002"])
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(
        snap_path,
        [
            SnapshotRow("qst_0001", (_doc("dsid_a"),)),
            SnapshotRow("qst_0002", (_doc("dsid_b"), _doc("dsid_c"))),
        ],
    )
    out = tmp_path / "out"
    seen_questions: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        user = body["messages"][1]["content"]
        seen_questions.append(user.split("Question: ", 1)[1])
        if "qst_0001" in user:
            return httpx.Response(200, json=_chat_response("First answer [1].\nShort answer: one"))
        return httpx.Response(200, json=_chat_response("Second answer [2]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    answers = [json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines()]
    assert [a["question_id"] for a in answers] == ["qst_0001", "qst_0002"]
    assert answers[0]["answer"] == "First answer [1]."
    assert answers[0]["document_ids"] == ["dsid_a"]
    assert answers[1]["answer"] == "Second answer [2]."
    assert answers[1]["document_ids"] == ["dsid_c"]
    replay = [json.loads(x) for x in (out / "replay.jsonl").read_text().splitlines()]
    assert replay[0]["prompt"] == "v11"
    assert replay[0]["short_answer"] == "one"
    assert replay[0]["n_documents"] == 1 and replay[1]["n_documents"] == 2
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_questions"] == 2 and meta["n_errors"] == 0
    assert meta["prompt"] == "v11" and meta["prompt_chars"] == len(prompts.SYNTHESIS_V11)
    assert meta["snapshot"]["mode"] == "snapshot"
    assert set(seen_questions) == {"Question qst_0001?", "Question qst_0002?"}


def test_replay_records_an_error_row_and_resume_skips_completed(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001", "qst_0002"])
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(
        snap_path,
        [
            SnapshotRow("qst_0001", (_doc("dsid_a"),)),
            SnapshotRow("qst_0002", (_doc("dsid_b"),)),
        ],
    )
    out = tmp_path / "out"
    base = [
        "--questions",
        str(questions),
        "--snapshot",
        str(snap_path),
        "--chat-url",
        CHAT_URL,
        "--token",
        "t",
        "--out",
        str(out),
        "--concurrency",
        "1",
    ]

    def failing(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "qst_0002" in body["messages"][1]["content"]:
            return httpx.Response(422, json={"error": {"code": "invalid"}})
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=failing)
        assert replay_answer.main(base) == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_errors"] == 1
    replay = {
        r["question_id"]: r
        for r in (json.loads(x) for x in (out / "replay.jsonl").read_text().splitlines())
    }
    assert "error" in replay["qst_0002"]
    assert replay["qst_0001"]["answer_chars"] > 0

    resumed: list[str] = []

    def ok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        resumed.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Second answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=ok)
        assert replay_answer.main([*base, "--resume"]) == 0
    assert len(resumed) == 1 and "Question qst_0002?" in resumed[0]
    answers = {
        a["question_id"]: a
        for a in (json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines())
    }
    assert answers["qst_0002"]["answer"] == "Second answer [1]."
    assert answers["qst_0001"]["answer"] == "Answer [1]."


def _three_doc_snapshot(tmp_path: Path) -> Path:
    snap_path = tmp_path / "snapshot.jsonl"
    snapshot.write_snapshot(
        snap_path,
        [
            SnapshotRow(
                "qst_0001",
                (
                    _doc("dsid_a", title="Title A"),
                    _doc("dsid_b", title="Title B"),
                    _doc("dsid_c", title="Title C"),
                ),
            )
        ],
    )
    return snap_path


def _aggregation_question_file(tmp_path: Path) -> Path:
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps(
            {
                "question_id": "qst_0001",
                "question_type": "completeness",
                "source_types": ["slack"],
                "question": "How many reports mention Project Orion?",
                "expected_doc_ids": ["dsid_a"],
                "gold_answer": "gold",
                "answer_facts": ["fact"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_replay_max_docs_caps_single_fact_documents(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    prompts_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompts_seen.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--max-docs",
                "2",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(prompts_seen) == 1
    assert "Title A" in prompts_seen[0] and "Title B" in prompts_seen[0]
    assert "Title C" not in prompts_seen[0]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["n_documents"] == 2
    meta = json.loads((out / "meta.json").read_text())
    assert meta["max_docs"] == 2


def test_replay_max_docs_is_exempt_for_aggregation_questions(tmp_path: Path) -> None:
    questions = _aggregation_question_file(tmp_path)
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    prompts_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompts_seen.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--max-docs",
                "1",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(prompts_seen) == 1
    assert "Title A" in prompts_seen[0]
    assert "Title B" in prompts_seen[0]
    assert "Title C" in prompts_seen[0]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["n_documents"] == 3


def test_replay_source_match_rank_reorders_and_appends_match_lines(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        user = body["messages"][1]["content"]
        calls.append((system, user))
        if system == prompts.SOURCE_MATCH_PROMPT:
            return httpx.Response(200, json=_chat_response('{"match":[2],"reason":"same entity"}'))
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--source-match",
                "rank",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(calls) == 2
    assert calls[0][0] == prompts.SOURCE_MATCH_PROMPT
    assert "Question: Question qst_0001?" in calls[0][1]
    assert "[1] slack · Title A · 0/1 question terms · first chunk" in calls[0][1]
    assert "[2] slack · Title B · 0/1 question terms · first chunk" in calls[0][1]
    synth = calls[1][1]
    assert synth.index("Title B") < synth.index("Title A") < synth.index("Title C")
    assert re.search(r"\[1\] \([^\n]*Title B[^\n]*0/1 question terms", synth)
    assert re.search(r"\[2\] \([^\n]*Title A[^\n]*0/1 question terms", synth)
    assert "0/1 question terms" in synth
    answers = [json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines()]
    # Renumbered in prompt order: [1] is doc B after the rank reorder.
    assert answers[0]["document_ids"] == ["dsid_b"]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["source_match_mode"] == "rank"
    assert replay["source_match_matched"] == [2]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["source_match_mode"] == "rank"


def test_replay_source_match_truncated_reply_is_rejected(tmp_path: Path) -> None:
    """Mirrors match_sources_with_timeout in src/ask.rs: finish_reason=length discards the reply."""
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    synth_prompt: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["messages"][0]["content"] == prompts.SOURCE_MATCH_PROMPT:
            return httpx.Response(
                200,
                json=_chat_response('{"match":[2],"reason":"same entity"}', "length"),
            )
        synth_prompt.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--source-match",
                "rank",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(synth_prompt) == 1
    # Original order kept: Title A is still before Title B.
    assert synth_prompt[0].index("Title A") < synth_prompt[0].index("Title B")
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["source_match_matched"] == []
    assert replay["source_match_error"] == "truncated reply"


def test_replay_source_match_select_caps_and_invalid_reply_falls_back(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)

    # select + max-docs 2 with a valid match: doc C is moved first, then doc A; doc B drops.
    out = tmp_path / "out_select"
    synth_prompts: list[str] = []
    sm_calls = 0

    def select_handler(request: httpx.Request) -> httpx.Response:
        nonlocal sm_calls
        body = json.loads(request.content)
        if body["messages"][0]["content"] == prompts.SOURCE_MATCH_PROMPT:
            sm_calls += 1
            return httpx.Response(200, json=_chat_response('{"match":[3],"reason":"same"}'))
        synth_prompts.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=select_handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--source-match",
                "select",
                "--max-docs",
                "2",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert sm_calls == 1
    assert "Title C" in synth_prompts[0] and "Title A" in synth_prompts[0]
    assert "Title B" not in synth_prompts[0]
    assert synth_prompts[0].index("Title C") < synth_prompts[0].index("Title A")
    answers = [json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines()]
    assert answers[0]["document_ids"] == ["dsid_c"]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["n_documents"] == 2
    assert replay["source_match_matched"] == [3]

    # Invalid reply: fail-soft, matched is empty, so select keeps every source (no cap).
    out2 = tmp_path / "out_bad"
    synth_prompts.clear()

    def bad_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["messages"][0]["content"] == prompts.SOURCE_MATCH_PROMPT:
            return httpx.Response(200, json=_chat_response("I think source 2 matches."))
        synth_prompts.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=bad_handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--source-match",
                "select",
                "--max-docs",
                "2",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out2),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert "Title A" in synth_prompts[0]
    assert "Title B" in synth_prompts[0]
    assert "Title C" in synth_prompts[0]
    replay2 = json.loads((out2 / "replay.jsonl").read_text().splitlines()[0])
    assert replay2["source_match_matched"] == []
    assert replay2["n_documents"] == 3
    assert "source_match_error" in replay2


def test_replay_rejects_missing_snapshot_row_and_bad_arguments(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = tmp_path / "snapshot.jsonl"
    snap_path.write_text("")
    rc = replay_answer.main(
        [
            "--questions",
            str(questions),
            "--snapshot",
            str(snap_path),
            "--chat-url",
            CHAT_URL,
            "--token",
            "t",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1
    with pytest.raises(SystemExit):
        replay_answer.parse_args(["--out", "o", "--concurrency", "0"])
    with pytest.raises(SystemExit):
        replay_answer.parse_args(["--out", "o", "--retries", "-1"])
    with pytest.raises(SystemExit):
        replay_answer.parse_args(["--out", "o", "--max-docs", "-1"])
    with pytest.raises(SystemExit):
        replay_answer.parse_args(["--out", "o", "--source-match-docs", "0"])
    with pytest.raises(SystemExit):
        replay_answer.parse_args(["--out", "o", "--source-match-docs", "51"])
    assert (
        replay_answer.parse_args(["--out", "o", "--source-match-docs", "50"]).source_match_docs
        == 50
    )
    with pytest.raises(SystemExit):
        replay_answer.parse_args(["--out", "o", "--context-max-chars", "-1"])
    with pytest.raises(SystemExit):
        replay_answer.parse_args(["--out", "o", "--top-docs", "-1"])


def test_replay_parse_args_budget_and_fair_defaults_match_the_server() -> None:
    args = replay_answer.parse_args(["--out", "o"])
    assert args.context_max_chars == 160_000
    assert args.expansion_fair is False
    assert args.top_docs == 0
    args = replay_answer.parse_args(
        ["--out", "o", "--context-max-chars", "5000", "--expansion-fair", "--top-docs", "50"]
    )
    assert args.context_max_chars == 5000
    assert args.expansion_fair is True
    assert args.top_docs == 50


def test_replay_records_budget_mode_and_prompt_truncation(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = tmp_path / "snapshot.jsonl"
    doc = _doc(
        "dsid_a",
        chunks=(Chunk(0, "a" * 10), Chunk(1, "b" * 10), Chunk(2, "c" * 10), Chunk(3, "d" * 10)),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc,))])

    def run(out: Path, *extra: str) -> tuple[dict[str, object], dict[str, object], str]:
        prompts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            prompts.append(body["messages"][1]["content"])
            return httpx.Response(200, json=_chat_response("Answer [1]."))

        with respx.mock(assert_all_called=False) as mock:
            mock.post(ASK_URL).mock(side_effect=handler)
            rc = replay_answer.main(
                [
                    "--questions",
                    str(questions),
                    "--snapshot",
                    str(snap_path),
                    "--chat-url",
                    CHAT_URL,
                    "--token",
                    "t",
                    "--out",
                    str(out),
                    "--concurrency",
                    "1",
                    *extra,
                ]
            )
        assert rc == 0
        replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
        meta = json.loads((out / "meta.json").read_text())
        return replay, meta, prompts[0]

    # Tight cap: ranked 10 + one unranked 10 = 20 of the 40 available chars.
    replay, meta, prompt = run(tmp_path / "tight", "--context-max-chars", "20")
    assert replay["context_max_chars"] == 20
    assert replay["expansion_fair"] is False
    assert replay["source_chars"] == 20
    assert replay["source_chars_available"] == 40
    assert replay["prompt_truncated"] is True
    assert replay["prompt_over_budget"] is False
    assert "aaaaaaaaaa" in prompt and "bbbbbbbbbb" in prompt
    assert "cccccccccc" not in prompt and "dddddddddd" not in prompt
    assert "partial" not in prompt
    assert meta["context_max_chars"] == 20
    assert meta["expansion_fair"] is False
    assert meta["n_prompt_truncated"] == 1
    assert meta["n_prompt_over_budget"] == 0
    assert meta["max_source_chars"] == 20
    assert meta["max_replayed_prompt_chars"] == replay["prompt_chars"]

    # Roomy cap: every chunk fits, so there is nothing to truncate.
    replay, meta, prompt = run(tmp_path / "roomy", "--context-max-chars", "1000")
    assert replay["source_chars"] == 40
    assert replay["source_chars_available"] == 40
    assert replay["prompt_truncated"] is False
    assert "dddddddddd" in prompt
    assert meta["n_prompt_truncated"] == 0

    # Fair mode on: same tight cap, plus the partial marker in the label.
    replay, meta, prompt = run(tmp_path / "fair", "--context-max-chars", "20", "--expansion-fair")
    assert replay["expansion_fair"] is True
    assert meta["expansion_fair"] is True
    assert replay["source_chars"] == 20
    assert replay["prompt_truncated"] is True
    assert "partial (2 of 4 passages; not the whole document)" in prompt
    assert "cccccccccc" not in prompt


def test_replay_top_docs_limits_snapshot_rows(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    prompts_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompts_seen.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--top-docs",
                "2",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert "Title A" in prompts_seen[0] and "Title B" in prompts_seen[0]
    assert "Title C" not in prompts_seen[0]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["n_documents"] == 2
    meta = json.loads((out / "meta.json").read_text())
    assert meta["top_docs"] == 2
    assert meta["snapshot"]["top_docs"] == 2


def test_replay_expands_before_source_match_reorder_and_cap(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = tmp_path / "snapshot.jsonl"
    doc_a = _doc(
        "dsid_a",
        title="Title A",
        chunks=(Chunk(0, "a" * 10), Chunk(1, "b" * 10), Chunk(2, "c" * 10), Chunk(3, "d" * 10)),
        ranked_ords=(0,),
    )
    doc_b = _doc(
        "dsid_b",
        title="Title B",
        chunks=(Chunk(0, "e" * 10), Chunk(1, "f" * 10), Chunk(2, "g" * 10), Chunk(3, "h" * 10)),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc_a, doc_b))])
    out = tmp_path / "out"
    synth_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["messages"][0]["content"] == prompts.SOURCE_MATCH_PROMPT:
            return httpx.Response(200, json=_chat_response('{"match":[2],"reason":"same"}'))
        synth_prompts.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--context-max-chars",
                "50",
                "--source-match",
                "rank",
                "--max-docs",
                "1",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    prompt = synth_prompts[0]
    assert "Title B" in prompt and "Title A" not in prompt
    # Expansion ran on the full retrieval order before source-match moved doc B first and the
    # cap dropped doc A: doc B keeps only its ranked chunk (doc A took the extra budget).
    assert "eeeeeeeeee" in prompt
    assert "ffffffffff" not in prompt
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["n_documents"] == 1
    assert replay["source_chars"] == 10
    assert replay["source_chars_available"] == 40
    assert replay["prompt_truncated"] is True


# --- deterministic evidence checklist (STRATA_ASK_CHECKLIST) ---------------------------------


def _single_question(tmp_path: Path, question: str, qid: str = "qst_0001") -> Path:
    path = tmp_path / "questions.jsonl"
    row = {
        "question_id": qid,
        "question_type": "basic",
        "source_types": ["slack"],
        "question": question,
        "expected_doc_ids": ["dsid_a"],
        "gold_answer": "gold",
        "answer_facts": ["fact"],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def test_checklist_prompt_matches_the_server_source() -> None:
    """The server's checklist repair prompt equals the replay literal (no silent drift)."""
    checklist = _extract_ask_rs_const("VERIFY_CHECKLIST_PROMPT")
    if checklist is None:
        pytest.skip("src/ask.rs not available in this checkout")
    assert checklist == prompts.VERIFY_CHECKLIST_PROMPT
    assert checklist == prompts.VERIFY_PROMPTS["checklist"]


def test_checklist_question_subparts_and_sentences_match_the_server() -> None:
    assert replay_answer.question_subparts(
        "What are the timeout, the retry limit and the backoff policy?"
    ) == ["What are the timeout", "the retry limit", "the backoff policy"]
    assert replay_answer.question_subparts(
        "For the Proxima Bank 429 spike, what caused the throttling and what temporary "
        "policy exception did we apply, and how do we verify it?"
    ) == [
        "For the Proxima Bank 429 spike",
        "what caused the throttling",
        "what temporary policy exception did we apply",
        "how do we verify it",
    ]
    assert replay_answer.question_subparts("What is the capital of France?") == [
        "What is the capital of France"
    ]
    # Abbreviations and initials do not end a sentence; newlines and `;` do; 40-400 chars kept.
    sentences = replay_answer.split_sentences(
        "Configure the timeout in the client, e.g. 30 seconds for the default profile. "
        "The service also retries twice before returning an error to the caller."
    )
    assert len(sentences) == 2, sentences
    assert "e.g. 30 seconds" in sentences[0]
    sentences = replay_answer.split_sentences(
        "The document was signed by Dr. Jane Smith on behalf of the Platform team. "
        "It takes effect on the first day of the next quarter.\n"
        "This one is far too short."
    )
    assert len(sentences) == 2, sentences
    assert sentences[0].endswith("Platform team.")
    assert sentences[1].startswith("It takes effect")


def test_checklist_salient_tokens_normalise_units_and_values() -> None:
    salient = replay_answer.salient_tokens
    assert salient("The latency is 2.80s.") == ["2.8", "s"]
    assert salient("The latency is 2.8 seconds.") == ["2.8", "s"]
    assert salient("The window is 4\u20136 weeks.") == ["4-6"]
    assert salient("It runs on h200\u201380.") == ["h200-80"]
    assert salient("It runs on h200-80.") == ["h200-80"]
    assert salient("The error rate is 0.5%.") == ["0.5", "percent"]
    assert salient("The error rate is 0.5 percent.") == ["0.5", "percent"]
    assert salient("The timeout is 500ms.") == ["500", "ms"]
    assert salient("The timeout is 500 milliseconds.") == ["500", "ms"]
    assert salient("The budget is $1,200 per month.") == ["usd", "1200"]
    assert salient("The budget is 1200 USD per month.") == ["1200", "usd"]
    assert salient("The limit is 10 MiB.") == ["10", "mib"]


def test_checklist_coverage_render_and_source_restriction() -> None:
    sources = [
        replay_answer.ChecklistSource(
            1,
            "Plan A",
            "The retention window is 30 days for all workspace backups and the archive "
            "is purged after 45 days in the primary region.",
        ),
        replay_answer.ChecklistSource(
            2,
            "Plan B",
            "The retention window is 90 days for all workspace backups and the archive "
            "is purged after 180 days in the primary region.",
        ),
    ]
    # Single-fact: only the cited source's uncovered sentence is appended.
    out, fired = replay_answer.apply_checklist_quotes(
        "What is the retention window?", "The retention window is 30 days [1].", sources
    )
    assert fired
    assert "45 days" in out and "90 days" not in out and "180 days" not in out
    assert "[1]" in out and "[2]" not in out
    # Idempotent: the appended answer now covers every salient token.
    again, fired_again = replay_answer.apply_checklist_quotes(
        "What is the retention window?", out, sources
    )
    assert not fired_again and again == out
    # Normalised coverage: 2.80s vs 2.8 seconds etc. cover the sentence.
    ev = [
        replay_answer.Evidence(1, "The request timeout is 2.80s for every production workspace."),
    ]
    assert replay_answer.uncovered_evidence("The request timeout is 2.8 seconds [1].", ev) == []
    assert len(replay_answer.uncovered_evidence("Nothing relevant here.", ev)) == 1
    # Aggregation questions use every source.
    agg, fired = replay_answer.apply_checklist_quotes(
        "How many days is the retention window?",
        "The retention window is 30 days [1].",
        sources,
    )
    assert fired and "90 days" in agg and "[2]" in agg
    # Render: header + `- sentence [n]`, deduped, ticked lines skipped.
    evidence = [
        replay_answer.Evidence(1, "A fact with 45 days."),
        replay_answer.Evidence(1, "A fact with 45 days."),
        replay_answer.Evidence(2, "A ticked checklist line ✓"),
    ]
    assert replay_answer.render_checklist(evidence) == (
        "Additional details from the sources:\n- A fact with 45 days. [1]"
    )


def test_checklist_evidence_caps_and_dedupes() -> None:
    many = [
        replay_answer.ChecklistSource(
            n,
            "Guide",
            f"The service quota is {n}0 requests per minute for the production cluster.",
        )
        for n in range(1, 31)
    ]
    ev = replay_answer.evidence_sentences(many, ["What is the service quota?"])
    assert replay_answer.EVIDENCE_PER_SOURCE == 2
    assert replay_answer.EVIDENCE_MAX == 6
    assert len(ev) == 6
    assert ev[0].number == 1 and ev[5].number == 6
    # One source, two subparts: at most 2 sentences per source (not 3 per subpart).
    text = (
        "The scheduler timeout is 45 seconds for the queue. "
        "The scheduler timeout also applies to the 30-second background sweep. "
        "The scheduler timeout for the batch path is 90 seconds by default. "
        "The scheduler timeout for the interactive path is 15 seconds by default. "
        "The scheduler timeout for the streaming path is 120 seconds by default."
    )
    ev = replay_answer.evidence_sentences(
        [replay_answer.ChecklistSource(1, "Guide", text)],
        ["What is the scheduler timeout?", "What is the batch path timeout?"],
    )
    assert len(ev) == 2, ev
    assert ev[0].sentence.endswith("for the queue.")
    assert ev[1].sentence.endswith("background sweep.")


def test_replay_with_checklist_quotes_appends_without_a_second_chat_call(
    tmp_path: Path,
) -> None:
    questions = _single_question(tmp_path, "What is the retention window?")
    snap_path = tmp_path / "snapshot.jsonl"
    doc = _doc(
        "dsid_a",
        title="Plan A",
        chunks=(
            Chunk(
                0,
                "The retention window is 30 days for all workspace backups and the archive "
                "is purged after 45 days in the primary region.",
            ),
        ),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc,))])
    out = tmp_path / "out"
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            json=_chat_response("The retention window is 30 days [1].\nShort answer: 30 days"),
        )

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "checklist-quotes",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(calls) == 1, "quotes mode makes no extra chat call"
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert "The retention window is 30 days [1]." in answer["answer"]
    assert "Additional details from the sources:" in answer["answer"]
    assert "45 days" in answer["answer"]
    assert answer["document_ids"] == ["dsid_a"]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["verify_mode"] == "checklist-quotes"
    assert replay["checklist"] is True
    assert replay["checklist_fired"] is True
    meta = json.loads((out / "meta.json").read_text())
    assert meta["checklist"] is True


def test_replay_with_checklist_repair_sends_only_uncovered_sentences(
    tmp_path: Path,
) -> None:
    question = "What is the request timeout and the backoff policy?"
    questions = _single_question(tmp_path, question)
    snap_path = tmp_path / "snapshot.jsonl"
    doc = _doc(
        "dsid_a",
        title="Guide",
        chunks=(
            Chunk(
                0,
                "The request timeout is 45 seconds for every production workspace. "
                "The backoff policy starts at 250 ms and doubles after each failure in the "
                "retry loop.",
            ),
        ),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc,))])
    out = tmp_path / "out"
    system_calls: list[str] = []
    user_calls: list[str] = []
    token_budgets: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        token_budgets.append(body["max_tokens"])
        system_calls.append(body["messages"][0]["content"])
        user_calls.append(body["messages"][1]["content"])
        if len(system_calls) == 1:
            return httpx.Response(
                200,
                json=_chat_response(
                    "The request timeout is 45 seconds [1].\nShort answer: 45 seconds"
                ),
            )
        return httpx.Response(
            200,
            json=_chat_response(
                "- The backoff policy starts at 250 ms and doubles after each failure [1]."
            ),
        )

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "checklist",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(system_calls) == 2
    assert token_budgets[0] == 2048, "synthesis uses the default --max-tokens"
    assert token_budgets[1] == 4096, "checklist repair floors at 4096 tokens"
    assert system_calls[1] == prompts.VERIFY_CHECKLIST_PROMPT
    assert user_calls[1].startswith(
        f"Question: {question}\n\nDraft answer:\nThe request timeout is 45 seconds [1]."
        "\n\nUncovered source sentences (numbered by source):\n"
    ), user_calls[1]
    assert (
        "- The backoff policy starts at 250 ms and doubles after each failure in the retry "
        "loop. [1]\n" in user_calls[1]
    )
    assert "request timeout is 45 seconds for every production workspace" not in user_calls[1]
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"].startswith("The request timeout is 45 seconds [1].")
    assert "Additional details from the sources:" in answer["answer"]
    assert "250 ms" in answer["answer"]
    assert answer["document_ids"] == ["dsid_a"]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["verify_mode"] == "checklist"
    assert replay["checklist"] is True
    assert replay["checklist_fired"] is True
    assert replay["short_answer"] == "45 seconds"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["checklist"] is True


@pytest.mark.parametrize(
    ("reply", "finish", "status"),
    [
        ("NONE", "stop", 200),
        (
            "- The backoff policy starts at 250 ms and doubles after each failure [1].",
            "length",
            200,
        ),
        ("bad", "stop", 422),
    ],
)
def test_replay_checklist_repair_is_fail_soft(
    tmp_path: Path, reply: str, finish: str, status: int
) -> None:
    question = "What is the request timeout and the backoff policy?"
    questions = _single_question(tmp_path, question)
    snap_path = tmp_path / "snapshot.jsonl"
    doc = _doc(
        "dsid_a",
        title="Guide",
        chunks=(
            Chunk(
                0,
                "The request timeout is 45 seconds for every production workspace. "
                "The backoff policy starts at 250 ms and doubles after each failure in the "
                "retry loop.",
            ),
        ),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc,))])
    out = tmp_path / "out"
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200, json=_chat_response("The request timeout is 45 seconds [1].")
            )
        if status >= 400:
            return httpx.Response(status, json={"error": {"code": "bad"}})
        return httpx.Response(200, json=_chat_response(reply, finish))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "checklist",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"] == "The request timeout is 45 seconds [1]."
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["checklist_fired"] is False
    if status >= 400:
        assert "checklist_error" in replay
    if finish == "length":
        assert replay.get("checklist_truncated") is True
        assert replay["checklist_finish_reason"] == "length"
    if status < 400:
        assert replay["checklist_finish_reason"] == finish
    assert replay["finish_reason"] == "stop", "the synthesis finish_reason is preserved"


# --- 304b5a4 mirror: hardened merges, refusal rejection, aggregation detector ------------------


def test_is_bullet_line_requires_a_real_bullet_marker() -> None:
    is_bullet = replay_answer._is_bullet_line
    assert is_bullet("- a fact")
    assert is_bullet("* a fact")
    assert is_bullet("• a fact")
    assert is_bullet("-")
    assert not is_bullet("---")
    assert not is_bullet("-5")
    assert not is_bullet("-- note")
    assert not is_bullet("•fact")
    draft = "The limit is 10 MiB [1]."
    assert replay_answer.merge_supplement(draft, "---") == draft
    assert replay_answer.merge_aggregate(draft, "---") == draft


def test_merge_supplement_hardens_noise_conflicts_dedupe_and_caps() -> None:
    merge = replay_answer.merge_supplement
    draft = "The limit is 10 MiB [1]."
    noise = (
        "---\n"
        "| key | value |\n"
        "3. [4] - age: 2 business days.\n"
        ":hourglass_flowing_sand:\n"
        "mike: +1 to pushing full SSO to v1.\n"
        "[09:30] A stray line about the quota for the production workspace.\n"
        "- 1. numbered bullet item [1]."
    )
    assert merge(draft, noise) == draft
    huge = "- " + "word " * 100 + "[1]."
    assert merge(draft, huge) == draft
    long_line = "- " + "detail " * 45 + "[2]."
    merged = merge(draft, long_line)
    appended = merged.split("Additional details from the sources:\n", 1)[1]
    assert len(appended) <= replay_answer.MERGE_MAX_LINE_CHARS
    assert appended.strip().endswith("[2].")
    many = "".join(
        f"- Extra fact number {n} about the tenant {n}0 units [2].\n" for n in range(1, 10)
    )
    merged = merge(draft, many)
    assert merged.count("\n- ") == replay_answer.MERGE_MAX_LINES
    dup = (
        "- The retry window is 45 seconds for the queue [2].\n"
        "- The retry window is 45 seconds for the queue [3]."
    )
    merged = merge(draft, dup)
    assert merged.count("retry window is 45 seconds") == 1
    assert merge(draft, "- The limit is 50 MiB [2].") == draft
    assert "retry window is 30 seconds" in merge(
        draft, "- The retry window is 30 seconds for the queue [2]."
    )
    # Different unit/scope with the same key is not a conflict.
    diff_unit = "- The limit is 50 uploads per minute [2]."
    assert diff_unit in merge(draft, diff_unit)
    code_draft = "The CLI exits with code 2 on failure [1]."
    diff_scope = "- The CLI exits with code 0 on success [2]."
    assert diff_scope in merge(code_draft, diff_scope)
    # Same key, unit and scope with a different value is still a conflict.
    timeout_draft = "The default timeout is 30 seconds [1]."
    assert merge(timeout_draft, "- The default timeout is 60 seconds [2].") == timeout_draft
    # Valid fact lines that resemble noise artifacts are kept.
    for valid in (
        "- Run `psql | grep x | sort` to inspect the queue [2].",
        "- 09:00 UTC is the backup window [2].",
        "- (2024) The retention review runs in March [2].",
        "- 2024. The retention review runs in March [2].",
        "- total: +12% increase in traffic this quarter [2].",
    ):
        assert valid in merge(draft, valid), valid


def test_noise_line_keeps_valid_facts_and_rejects_chat_junk() -> None:
    is_noise_line = replay_answer._is_noise_line
    for valid in (
        "Run `psql | grep x | sort` to inspect the queue.",
        "09:00 UTC is the backup window.",
        "(2024) The retention review runs in March.",
        "2024. The retention review runs in March.",
        "total: +12% increase in traffic this quarter.",
    ):
        assert not is_noise_line(valid), valid
    for junk in (
        "---",
        "| key | value |",
        "| quota | 45 GiB | workspace |",
        "1. A numbered list item.",
        "2) A numbered list item.",
        "(2) A parenthesized ordinal.",
        "[09:00] The backup window starts.",
        "(09:00) The backup window starts.",
        "09:00 - The backup window starts.",
        ":hourglass_flowing_sand:",
        "mike: +1 to pushing full SSO to v1.",
        "mike: \U0001f44d",
    ):
        assert is_noise_line(junk), junk


def test_merge_aggregate_hardens_bullets_but_keeps_aggregate_corrections() -> None:
    merge = replay_answer.merge_aggregate
    draft = "The Platform team has 15 items [1]."
    assert merge(draft, "- The Platform team has 16 items [2].") == draft
    corrected = merge(draft, "Aggregate: 16 items for Platform [1][4].")
    assert corrected == "16 items for Platform [1][4]."
    lines = ["Aggregate: 16 items for Platform [1]."] + [
        f"- Extra item number {n} for Platform [2]." for n in range(1, 10)
    ]
    merged = merge(draft, "\n".join(lines))
    assert merged.count("\n- ") == replay_answer.MERGE_MAX_LINES
    assert merge(draft, "---\n- | x | y |") == draft
    # A correction bullet identical to an old-draft line is kept (the correction replaces the
    # old draft, so it is not deduped against it).
    replaced = merge(
        draft, "Aggregate: 16 items for Platform [1].\n- The Platform team has 15 items [1]."
    )
    assert "- The Platform team has 15 items [1]." in replaced


def test_is_refusal_like_reply_mirrors_the_server() -> None:
    refusal = replay_answer.is_refusal_like_reply
    for reply in (
        "",
        "NONE",
        " none. ",
        "I'm sorry, but I cannot answer that from the provided sources.",
        "As an AI language model, I cannot verify this.",
        "I cannot find that information in the sources.",
    ):
        assert refusal(reply), reply
    assert not refusal("The limit is 10 MiB [1].")


@pytest.mark.parametrize(
    "reply",
    [
        "NONE",
        " none. ",
        "I'm sorry, but I cannot answer that from the provided sources.",
        "As an AI language model, I cannot verify this.",
        "I cannot find that information in the sources.",
    ],
)
def test_replay_additive_verify_rejects_none_and_refusal_replies(
    tmp_path: Path, reply: str
) -> None:
    draft = "The limit is 10 MiB [1]."
    answer, replay = _run_verify_span_case(tmp_path, "additive", draft, reply)
    assert answer["answer"] == draft
    assert replay["verify_refusal_rejected"] is True


# --- 304b5a4 mirror: checklist evidence, noise, semantic coverage ----------------------------


def test_checklist_evidence_requires_a_rare_term_or_two_content_terms() -> None:
    text = (
        "The alpha process runs every morning before the team review. "
        "The alpha and beta stages happen before the gamma check. "
        "The alpha limit is 42 requests for every tenant."
    )
    sources = [replay_answer.ChecklistSource(1, None, text)]
    ev = replay_answer.evidence_sentences(sources, ["alpha beta gamma delta 42"])
    assert not ev or all("runs every morning" not in e.sentence for e in ev), ev
    assert any("42 requests" in e.sentence for e in ev), ev
    assert len(ev) <= replay_answer.EVIDENCE_PER_SOURCE, ev
    # An ordinary four-term subpart with no rare term accepts a sentence matching two of its
    # content terms ("deleted", "workspaces").
    ev = replay_answer.evidence_sentences(
        [
            replay_answer.ChecklistSource(
                1, "Workspace Guide", "Deleted workspaces are retained for 30 days."
            )
        ],
        ["What is the retention policy for deleted workspaces?"],
    )
    assert len(ev) == 1, ev
    assert "30 days" in ev[0].sentence


def test_checklist_evidence_skips_chat_and_markdown_noise() -> None:
    text = (
        "---\n"
        "mike: +1 to pushing full SSO to v1 for the storage quota rollout.\n"
        ":hourglass_flowing_sand:\n"
        "[09:30] The storage quota is 45 GiB per workspace for the production tenant.\n"
        "| quota | 45 GiB | workspace |\n"
        "The storage quota is 45 GiB per workspace for the production tenant.\n"
    )
    sources = [replay_answer.ChecklistSource(1, None, text)]
    ev = replay_answer.evidence_sentences(sources, ["storage quota"])
    assert len(ev) == 1, ev
    assert "45 GiB" in ev[0].sentence
    assert "mike" not in ev[0].sentence
    assert "hourglass" not in ev[0].sentence


def test_checklist_uncovered_keeps_a_sentence_missing_a_salient_value() -> None:
    evidence = [
        replay_answer.Evidence(
            1,
            "The export timeout is 45 seconds for the shared staging workspace and the shared "
            "staging workspace logs are kept for 30 days in the export bucket.",
        )
    ]
    draft = (
        "The export timeout is 45 seconds for the shared staging workspace and the logs are "
        "kept in the export bucket."
    )
    out = replay_answer.uncovered_evidence(draft, evidence)
    assert len(out) == 1, out
    assert "30 days" in out[0].sentence
    draft_with_value = (
        "The export timeout is 45 seconds and the logs are kept for 30 days in the export bucket."
    )
    assert replay_answer.uncovered_evidence(draft_with_value, evidence) == []


# --- 304b5a4 mirror: source-match ------------------------------------------------------------


def test_replay_source_match_uses_200_tokens_and_empty_match_keeps_all(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    sm_max_tokens: list[int] = []
    synth_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["messages"][0]["content"] == prompts.SOURCE_MATCH_PROMPT:
            sm_max_tokens.append(body["max_tokens"])
            return httpx.Response(200, json=_chat_response('{"match":[],"reason":"none"}'))
        synth_prompts.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--source-match",
                "select",
                "--max-docs",
                "1",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert sm_max_tokens == [200]
    assert len(synth_prompts) == 1
    assert "Title A" in synth_prompts[0]
    assert "Title B" in synth_prompts[0]
    assert "Title C" in synth_prompts[0]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["source_match_matched"] == []
    assert replay["n_documents"] == 3


# --- 304b5a4 mirror: fact-quotes pass --------------------------------------------------------


def test_fact_quotes_prompt_matches_the_server_source() -> None:
    literal = _extract_ask_rs_const("FACT_QUOTES_PROMPT")
    if literal is None:
        pytest.skip("src/ask.rs not available in this checkout")
    assert literal == prompts.FACT_QUOTES_PROMPT
    assert '{"facts":[]}' in literal


def test_parse_fact_quotes_parses_json_and_rejects_malformed_replies() -> None:
    reply = (
        '{"facts":[{"subpart":1,"source":2,"quote":"The quota is 45 GiB.","attribute":"quota"}]}'
    )
    parsed = replay_answer.parse_fact_quotes(reply)
    assert parsed is not None and len(parsed) == 1
    assert parsed[0] == replay_answer.FactQuote(1, 2, "The quota is 45 GiB.", "quota")
    fenced = f"```json\n{reply}\n```"
    assert replay_answer.parse_fact_quotes(fenced) == parsed
    bare = '[{"subpart":1,"source":1,"quote":"Q.","attribute":"a"}]'
    bare_parsed = replay_answer.parse_fact_quotes(bare)
    assert bare_parsed is not None and bare_parsed[0].source == 1
    assert replay_answer.parse_fact_quotes("NONE") == []
    for bad in (
        "",
        "not json",
        '{"facts":"nope"}',
        '{"facts":[{"subpart":"1","source":1,"quote":"Q.","attribute":"a"}]}',
        '{"facts":[{"subpart":1,"source":1,"quote":"Q."}]}',
        '{"facts":[{"subpart":1,"source":1,"attribute":"a"}]}',
        '{"facts":[1,2]}',
    ):
        assert replay_answer.parse_fact_quotes(bad) is None, bad


def test_validate_fact_quotes_requires_verbatim_novel_and_dedupes() -> None:
    sources = [
        replay_answer.ChecklistSource(
            1,
            "Guide A",
            "The retention window is 30 days for the primary region. "
            "The export limit is 45 GiB per workspace. "
            "The retry ceiling is 7 attempts per job.",
        )
    ]
    draft = "The retention window is 30 days [1]."

    def q(subpart: int, source: int, quote: str) -> replay_answer.FactQuote:
        return replay_answer.FactQuote(subpart, source, quote, "quota")

    parsed = [
        q(1, 1, "The export limit is 45 GiB per workspace."),
        q(1, 1, "The export limit is 50 GiB per workspace."),
        q(1, 1, "The retention window is 30 days for the primary region."),
        q(1, 2, "The retry ceiling is 7 attempts per job."),
        q(2, 1, "The retry ceiling is 7 attempts per job."),
        q(0, 1, "The retry ceiling is 7 attempts per job."),
        q(1, 1, "The retry ceiling is 7 attempts per job."),
        q(1, 1, "The retry ceiling is 7 attempts per job."),
    ]
    kept = replay_answer.validate_fact_quotes(parsed, draft, sources, 1)
    assert [k.quote for k in kept] == [
        "The export limit is 45 GiB per workspace.",
        "The retry ceiling is 7 attempts per job.",
    ]
    rendered = replay_answer.render_fact_quotes(kept)
    assert rendered.startswith("Additional details from the sources:\n")
    assert "- The export limit is 45 GiB per workspace. [1]" in rendered
    assert "- The retry ceiling is 7 attempts per job. [1]" in rendered
    assert replay_answer.merge_fact_quotes(draft, "NONE", sources, 1) is None
    assert replay_answer.merge_fact_quotes(draft, "not json", sources, 1) is None


def test_validate_fact_quotes_caps_count_and_added_chars() -> None:
    text = "\n".join(f"The metric{i} ceiling is {i}0 units per node." for i in range(1, 11))
    sources = [replay_answer.ChecklistSource(1, None, text)]
    parsed = [
        replay_answer.FactQuote(1, 1, f"The metric{i} ceiling is {i}0 units per node.", "ceiling")
        for i in range(1, 11)
    ]
    kept = replay_answer.validate_fact_quotes(parsed, "A short draft.", sources, 1)
    assert len(kept) == replay_answer.FACT_QUOTES_MAX == 8
    filler = "alpha " * 45
    long_text = "\n".join(
        f"The configured {filler}limit value is {i}0 requests per minute for production tenants."
        for i in range(1, 6)
    )
    long_sources = [replay_answer.ChecklistSource(1, None, long_text)]
    long_parsed = [
        replay_answer.FactQuote(
            1,
            1,
            f"The configured {filler}limit value is {i}0 requests per minute for production "
            "tenants.",
            "limit",
        )
        for i in range(1, 6)
    ]
    kept_long = replay_answer.validate_fact_quotes(long_parsed, "A short draft.", long_sources, 1)
    assert 1 <= len(kept_long) < 5
    rendered = replay_answer.render_fact_quotes(kept_long)
    assert len(rendered) <= replay_answer.FACT_QUOTES_MAX_ADDED_CHARS


def test_replay_fact_quotes_validates_quotes_from_chunks_beyond_context_budget(
    tmp_path: Path,
) -> None:
    question = "What is the retention window?"
    questions = _single_question(tmp_path, question)
    snap_path = tmp_path / "snapshot.jsonl"
    doc = _doc(
        "dsid_a",
        title="Guide",
        chunks=(
            Chunk(0, "The retention window is 30 days [1]."),
            Chunk(1, "The export limit is 45 GiB per workspace for the primary region."),
        ),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc,))])
    out = tmp_path / "out"
    synthesis_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["messages"][0]["content"] == prompts.FACT_QUOTES_PROMPT:
            return httpx.Response(
                200,
                json=_chat_response(
                    '{"facts":[{"subpart":1,"source":1,'
                    '"quote":"The export limit is 45 GiB per workspace for the primary region.",'
                    '"attribute":"limit"}]}'
                ),
            )
        synthesis_prompts.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("The retention window is 30 days [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--fact-quotes",
                "--context-max-chars",
                "25",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(synthesis_prompts) == 1
    assert "45 GiB" not in synthesis_prompts[0], "chunk 1 was excluded by the context budget"
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert (
        "- The export limit is 45 GiB per workspace for the primary region. [1]" in answer["answer"]
    )
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["fact_quotes_fired"] is True


def _setup_one_doc_question(tmp_path: Path, question: str) -> tuple[Path, Path]:
    questions = _single_question(tmp_path, question)
    snap_path = tmp_path / "snapshot.jsonl"
    doc = _doc(
        "dsid_a",
        title="Thread title",
        chunks=(
            Chunk(
                0,
                "The retention window is 30 days for the primary region. "
                "The export limit is 45 GiB per workspace.",
            ),
        ),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc,))])
    return questions, snap_path


def test_replay_with_fact_quotes_appends_validated_bullets(tmp_path: Path) -> None:
    question = "What is the retention window?"
    questions, snap_path = _setup_one_doc_question(tmp_path, question)
    out = tmp_path / "out"
    system_calls: list[str] = []
    user_calls: list[str] = []
    token_budgets: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        token_budgets.append(body["max_tokens"])
        system_calls.append(body["messages"][0]["content"])
        user_calls.append(body["messages"][1]["content"])
        if len(system_calls) == 1:
            return httpx.Response(
                200,
                json=_chat_response("The retention window is 30 days [1].\nShort answer: 30 days"),
            )
        return httpx.Response(
            200,
            json=_chat_response(
                '{"facts":[{"subpart":1,"source":1,'
                '"quote":"The export limit is 45 GiB per workspace.","attribute":"limit"}]}'
            ),
        )

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--fact-quotes",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(system_calls) == 2
    assert token_budgets == [2048, 4096]
    assert system_calls[1] == prompts.FACT_QUOTES_PROMPT
    assert user_calls[1].startswith(
        f"Question: {question}\n\nSubparts:\n1. What is the retention window\n\n"
        "Draft answer:\nThe retention window is 30 days [1].\n\nSources:\n[1] Thread title\n"
    ), user_calls[1]
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"] == (
        "The retention window is 30 days [1].\n\nAdditional details from the sources:\n"
        "- The export limit is 45 GiB per workspace. [1]"
    )
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["fact_quotes"] is True
    assert replay["fact_quotes_fired"] is True
    assert replay["fact_quotes_finish_reason"] == "stop"
    assert replay["short_answer"] == "30 days"
    assert "fact_quotes_latency_ms" in replay
    meta = json.loads((out / "meta.json").read_text())
    assert meta["fact_quotes"] is True


@pytest.mark.parametrize(
    ("reply", "finish", "status"),
    [
        ("NONE", "stop", 200),
        (
            '{"facts":[{"subpart":1,"source":1,'
            '"quote":"The export limit is 45 GiB per workspace.","attribute":"limit"}]}',
            "length",
            200,
        ),
        ("not json", "stop", 200),
        ("bad", "stop", 422),
    ],
)
def test_replay_fact_quotes_is_fail_soft(
    tmp_path: Path, reply: str, finish: str, status: int
) -> None:
    question = "What is the retention window?"
    questions, snap_path = _setup_one_doc_question(tmp_path, question)
    out = tmp_path / "out"
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=_chat_response("The retention window is 30 days [1]."))
        if status >= 400:
            return httpx.Response(status, json={"error": {"code": "bad"}})
        return httpx.Response(200, json=_chat_response(reply, finish))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--fact-quotes",
                "--chat-url",
                CHAT_URL,
                "--token",
                "test-token",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"] == "The retention window is 30 days [1]."
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["fact_quotes_fired"] is False
    if finish == "length":
        assert replay["fact_quotes_truncated"] is True
        assert replay["fact_quotes_finish_reason"] == "length"
    if status >= 400:
        assert "fact_quotes_error" in replay


# --- same-draft replay (--draft-from), draft recording, continue-truncated, timeouts --------


def test_replay_records_draft_reply_and_finish_reason(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    draft = "The limit is 10 MiB [1].\nShort answer: 10 MiB"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_response(draft, "stop"))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["draft_reply"] == draft
    assert replay["draft_finish_reason"] == "stop"
    assert replay["draft_source"] == "synthesis"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["draft_source"] == "synthesis"


def _write_draft_run(out_dir: Path, qid: str, draft_reply: str, finish: str = "stop") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "question_id": qid,
        "draft_reply": draft_reply,
        "draft_finish_reason": finish,
        "finish_reason": finish,
    }
    (out_dir / "replay.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return out_dir


def test_replay_draft_from_skips_synthesis_and_reuses_fixed_draft(tmp_path: Path) -> None:
    question = "What is the limit?"
    questions = _single_question(tmp_path, question)
    snap_path = tmp_path / "snapshot.jsonl"
    doc = _doc(
        "dsid_a",
        title="Plan A",
        chunks=(
            Chunk(
                0,
                "The limit is 10 MiB for the primary plan. "
                "The cap is 50 MiB for the enterprise plan. "
                "The export limit is 45 GiB per workspace.",
            ),
        ),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc,))])
    draft = "The limit is 10 MiB [1].\nShort answer: 10 MiB"
    source_dir = _write_draft_run(tmp_path / "src_run", "qst_0001", draft)
    out = tmp_path / "out"
    system_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        system_calls.append(system)
        if system == prompts.VERIFY_SUPPLEMENT_PROMPT:
            return httpx.Response(
                200,
                json=_chat_response("- The cap is 50 MiB for the enterprise plan [1]."),
            )
        return httpx.Response(
            200,
            json=_chat_response(
                '{"facts":[{"subpart":1,"source":1,'
                '"quote":"The export limit is 45 GiB per workspace.","attribute":"limit"}]}'
            ),
        )

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "supplement",
                "--fact-quotes",
                "--draft-from",
                str(source_dir),
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    # No synthesis call: the fixed draft is reused, then verify and fact-quotes run on it.
    assert system_calls == [prompts.VERIFY_SUPPLEMENT_PROMPT, prompts.FACT_QUOTES_PROMPT]
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"].startswith("The limit is 10 MiB [1].")
    assert "The cap is 50 MiB for the enterprise plan [1]." in answer["answer"]
    assert "- The export limit is 45 GiB per workspace. [1]" in answer["answer"]
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["draft_reply"] == draft
    assert replay["draft_finish_reason"] == "stop"
    assert replay["draft_source"] == str(source_dir)
    assert replay["fact_quotes_fired"] is True
    meta = json.loads((out / "meta.json").read_text())
    assert meta["draft_source"] == str(source_dir)


def test_replay_draft_from_missing_draft_row_is_a_recorded_error(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    source_dir = _write_draft_run(tmp_path / "src_run", "qst_other", "The limit is 10 MiB [1].")
    out = tmp_path / "out"
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.content.decode())
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--draft-from",
                str(source_dir),
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert calls == [], "a row without draft_reply makes no chat call"
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert "draft_reply" in replay["error"]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_errors"] == 1


def test_replay_draft_from_without_draft_reply_fails_clearly(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    source_dir = tmp_path / "no_reply"
    source_dir.mkdir()
    (source_dir / "replay.jsonl").write_text(
        json.dumps({"question_id": "qst_0001", "answer_chars": 10}) + "\n", encoding="utf-8"
    )
    rc = replay_answer.main(
        [
            "--questions",
            str(questions),
            "--snapshot",
            str(snap_path),
            "--prompt",
            "v11",
            "--draft-from",
            str(source_dir),
            "--chat-url",
            CHAT_URL,
            "--token",
            "t",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1
    rc = replay_answer.main(
        [
            "--questions",
            str(questions),
            "--snapshot",
            str(snap_path),
            "--prompt",
            "v11",
            "--draft-from",
            str(tmp_path / "missing_dir"),
            "--chat-url",
            CHAT_URL,
            "--token",
            "t",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1


def test_replay_continue_truncated_retries_once_and_keeps_better_reply(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            return httpx.Response(200, json=_chat_response("The limit is 10", "length"))
        return httpx.Response(200, json=_chat_response("The limit is 10 MiB [1].", "stop"))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--continue-truncated",
                "--max-tokens",
                "512",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert [b["max_tokens"] for b in bodies] == [512, 8192]
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"] == "The limit is 10 MiB [1]."
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["continue_truncated_retried"] is True
    assert replay["continue_truncated_outcome"] == "retry"
    assert replay["draft_reply"] == "The limit is 10 MiB [1]."
    assert replay["draft_finish_reason"] == "stop"


def test_replay_continue_truncated_keeps_first_when_retry_is_shorter_and_truncated(
    tmp_path: Path,
) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            return httpx.Response(200, json=_chat_response("The limit is 10 MiB [1].", "length"))
        return httpx.Response(200, json=_chat_response("The limit is 1", "length"))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--continue-truncated",
                "--max-tokens",
                "512",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(bodies) == 2
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"] == "The limit is 10 MiB [1]."
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["continue_truncated_outcome"] == "first"
    assert replay["finish_reason"] == "length"
    assert replay["draft_reply"] == "The limit is 10 MiB [1]."


def test_replay_continue_truncated_is_off_by_default(tmp_path: Path) -> None:
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_chat_response("The limit is 10", "length"))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--max-tokens",
                "512",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert calls == 1
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert "continue_truncated_retried" not in replay


def test_replay_verify_timeout_keeps_draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(replay_answer, "SUPPLEMENT_VERIFY_TIMEOUT_S", 0.05)
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    draft = "The limit is 10 MiB [1]."
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=_chat_response(draft))
        await asyncio.sleep(5)
        return httpx.Response(200, json=_chat_response("- The total limit is 50 MiB [2]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "supplement",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"] == draft
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["verify_timeout"] is True
    assert replay["verify_error"] == "timeout"
    assert "verify_latency_ms" in replay


def test_replay_source_match_timeout_keeps_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_answer, "SOURCE_MATCH_TIMEOUT_S", 0.05)
    questions = _questions(tmp_path, ["qst_0001"])
    snap_path = _three_doc_snapshot(tmp_path)
    out = tmp_path / "out"
    synth_prompts: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["messages"][0]["content"] == prompts.SOURCE_MATCH_PROMPT:
            await asyncio.sleep(5)
            return httpx.Response(200, json=_chat_response('{"match":[2],"reason":"same"}'))
        synth_prompts.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat_response("Answer [1]."))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--source-match",
                "rank",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    assert len(synth_prompts) == 1
    assert synth_prompts[0].index("Title A") < synth_prompts[0].index("Title B")
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["source_match_timeout"] is True
    assert replay["source_match_error"] == "timeout"
    assert replay["source_match_matched"] == []


def test_replay_checklist_timeout_keeps_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_answer, "CHECKLIST_VERIFY_TIMEOUT_S", 0.05)
    question = "What is the request timeout and the backoff policy?"
    questions = _single_question(tmp_path, question)
    snap_path = tmp_path / "snapshot.jsonl"
    doc = _doc(
        "dsid_a",
        title="Guide",
        chunks=(
            Chunk(
                0,
                "The request timeout is 45 seconds for every production workspace. "
                "The backoff policy starts at 250 ms and doubles after each failure in the "
                "retry loop.",
            ),
        ),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc,))])
    out = tmp_path / "out"
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200, json=_chat_response("The request timeout is 45 seconds [1].")
            )
        await asyncio.sleep(5)
        return httpx.Response(
            200,
            json=_chat_response(
                "- The backoff policy starts at 250 ms and doubles after each failure [1]."
            ),
        )

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--verify",
                "checklist",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"] == "The request timeout is 45 seconds [1]."
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["checklist_timeout"] is True
    assert replay["checklist_error"] == "timeout"
    assert replay["checklist_fired"] is False


def test_replay_fact_quotes_timeout_keeps_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_answer, "FACT_QUOTES_TIMEOUT_S", 0.05)
    question = "What is the retention window?"
    questions, snap_path = _setup_one_doc_question(tmp_path, question)
    out = tmp_path / "out"
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=_chat_response("The retention window is 30 days [1]."))
        await asyncio.sleep(5)
        return httpx.Response(
            200,
            json=_chat_response(
                '{"facts":[{"subpart":1,"source":1,'
                '"quote":"The export limit is 45 GiB per workspace.","attribute":"limit"}]}'
            ),
        )

    with respx.mock(assert_all_called=False) as mock:
        mock.post(ASK_URL).mock(side_effect=handler)
        rc = replay_answer.main(
            [
                "--questions",
                str(questions),
                "--snapshot",
                str(snap_path),
                "--prompt",
                "v11",
                "--fact-quotes",
                "--chat-url",
                CHAT_URL,
                "--token",
                "t",
                "--out",
                str(out),
                "--concurrency",
                "1",
            ]
        )
    assert rc == 0
    answer = json.loads((out / "answers.jsonl").read_text().splitlines()[0])
    assert answer["answer"] == "The retention window is 30 days [1]."
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["fact_quotes_timeout"] is True
    assert replay["fact_quotes_error"] == "timeout"
    assert replay["fact_quotes_fired"] is False


def test_pass_timeouts_match_the_server_constants() -> None:
    assert replay_answer.SUPPLEMENT_VERIFY_TIMEOUT_S == 180.0
    assert replay_answer.AGGREGATE_VERIFY_TIMEOUT_S == 180.0
    assert replay_answer.CHECKLIST_VERIFY_TIMEOUT_S == 180.0
    assert replay_answer.FACT_QUOTES_TIMEOUT_S == 180.0
    assert replay_answer.SOURCE_MATCH_TIMEOUT_S == 60.0


def test_load_draft_from_falls_back_to_answers_jsonl(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "answers.jsonl").write_text(
        json.dumps({"question_id": "qst_0001", "draft_reply": "The limit is 10 MiB [1]."}) + "\n",
        encoding="utf-8",
    )
    rows = replay_answer._load_draft_from(run_dir)
    assert rows["qst_0001"]["draft_reply"] == "The limit is 10 MiB [1]."


def test_load_draft_from_falls_back_to_answers_jsonl_per_question(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "replay.jsonl").write_text(
        json.dumps(
            {
                "question_id": "qst_0001",
                "draft_reply": "Replay draft [1].",
                "draft_finish_reason": None,
                "finish_reason": "stop",
            }
        )
        + "\n"
        + json.dumps({"question_id": "qst_0002", "draft_reply": None, "finish_reason": "stop"})
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "answers.jsonl").write_text(
        json.dumps({"question_id": "qst_0001", "draft_reply": "Answers draft [1]."})
        + "\n"
        + json.dumps({"question_id": "qst_0002", "draft_reply": "Answers draft two [1]."})
        + "\n",
        encoding="utf-8",
    )
    rows = replay_answer._load_draft_from(run_dir)
    # The replay row with a draft wins; the null/missing replay row falls back per question.
    assert rows["qst_0001"]["draft_reply"] == "Replay draft [1]."
    assert rows["qst_0002"]["draft_reply"] == "Answers draft two [1]."


def test_replay_draft_from_falls_back_when_draft_finish_reason_is_null(tmp_path: Path) -> None:
    questions = _single_question(tmp_path, "What is the limit?")
    snap_path = tmp_path / "snapshot.jsonl"
    doc = _doc(
        "dsid_a",
        title="Guide",
        chunks=(Chunk(0, "The limit is 10 MiB."),),
        ranked_ords=(0,),
    )
    snapshot.write_snapshot(snap_path, [SnapshotRow("qst_0001", (doc,))])
    source_dir = tmp_path / "src_run"
    source_dir.mkdir()
    (source_dir / "replay.jsonl").write_text(
        json.dumps(
            {
                "question_id": "qst_0001",
                "draft_reply": "The limit is 10 MiB [1].",
                "draft_finish_reason": None,
                "finish_reason": "stop",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    rc = replay_answer.main(
        [
            "--questions",
            str(questions),
            "--snapshot",
            str(snap_path),
            "--prompt",
            "v11",
            "--draft-from",
            str(source_dir),
            "--chat-url",
            CHAT_URL,
            "--token",
            "t",
            "--out",
            str(out),
            "--concurrency",
            "1",
        ]
    )
    assert rc == 0
    replay = json.loads((out / "replay.jsonl").read_text().splitlines()[0])
    assert replay["draft_finish_reason"] == "stop"
