"""Span addresses are resolved within the declared source and semantic role."""
import json
from dataclasses import replace

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.evidence_slots import RepairTrace
from app.services.grounded_answer import grounded_trace_metadata
from tests.test_lean_answer import planned, reviewer
from tests.test_lean_generation_retry import _mock_generation_transport


CASES = [
    ("Inventory snapshot", "Warehouse capacity is 17 crates."),
    ("Assay snapshot", "Laboratory retention is 23 days."),
]


def _draft(quote, span_id):
    evidence = {"source": 1, "quote": quote}
    if span_id is not None:
        evidence["span_id"] = span_id
    return json.dumps({"evidence": [evidence],
        "claims": [{"text": quote, "evidence": [1]}],
        "status": "answered", "missing_fields": []})


@pytest.mark.parametrize("header,quote", CASES)
@pytest.mark.parametrize("span_id", [None, "s1.b1", "s1.b999", "s2.b1"])
@pytest.mark.asyncio
async def test_generation_resolves_exact_quote_without_model_address_repair(monkeypatch, header, quote, span_id):
    p = planned(header + "\n\n" + quote)
    requests = _mock_generation_transport(monkeypatch, [{"message": {"content": _draft(quote, span_id)}}])
    trace = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    assert raw
    resolved = json.loads(raw)
    assert resolved["evidence"] == [{"source": 1, "quote": quote, "span_id": "s1.b2"}]
    assert len(requests) == 1
    assert "lean_generation_retry" not in trace
    assert trace["_lean_private_span_resolution"][0]["resolved_span_id"] == "s1.b2"
    assert "_lean_private_span_resolution" not in grounded_trace_metadata(
        p, claim_answer=None, repair_trace=RepairTrace(), generation_trace=trace)
    review = reviewer(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer == f"- {quote} [1]"
    assert review.call_args.args[1].evidence[0].span_id == "s1.b2"


@pytest.mark.parametrize("header,quote", CASES)
@pytest.mark.parametrize("duplicate", ["other_block", "same_block"])
@pytest.mark.asyncio
async def test_repeated_same_role_quotes_resolve_to_server_canonical_span(header, quote, duplicate):
    source = header + "\n\n" + (quote + "\n\n" + quote if duplicate == "other_block" else quote + " " + quote)
    p = planned(source)
    review = reviewer(True)
    raw = _draft(quote, "s1.b2")
    check = lean._check_generation_protocol(raw, source_count=1,
        request_payload=json.loads(lean._user_payload(p, p.rag_result.parent_chunks)))
    assert check.error_code is None
    assert check.draft.evidence[0].span_id == "s1.b2"
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer == f"- {quote} [1]"
    review.assert_awaited_once()


@pytest.mark.parametrize("header,quote", CASES)
@pytest.mark.asyncio
async def test_server_resolution_never_searches_another_source(monkeypatch, header, quote):
    p = planned(header, quote)
    raw = _draft(quote, "s2.b1")
    requests = _mock_generation_transport(monkeypatch, [{"message": {"content": raw}}] * 2)
    trace = {}
    generated = await lean.generate_lean_response(p, trace=trace)
    assert json.loads(generated)["evidence"][0]["span_id"] is None
    assert "lean_error_code" not in trace
    assert len(requests) == 1  # Grounding is handled claim by claim, without address repair.
    assert all(item["source"] == 1 and item["resolved_span_id"] is None
               for item in trace["_lean_private_span_resolution"])
    review = reviewer(True)
    assert (await lean.finalize_lean_response(raw, p, review_fn=review)).answer is None
    review.assert_not_awaited()


@pytest.mark.parametrize("header,quote", CASES)
@pytest.mark.asyncio
async def test_resolution_cannot_join_rows_or_paragraphs_or_invent_quotes(header, quote):
    sources = [header + "\n\n" + quote,
        f"[Table row r1]\n{header}\n[/Table row r1]\n[Table row r2]\n{quote}\n[/Table row r2]"]
    for source in sources:
        p = planned(source)
        review = reviewer(True)
        for wrong_quote in (header + " " + quote, quote.replace("17", "18").replace("23", "24"),
                            "[Table row empty]"):
            raw = _draft(wrong_quote, "s1.b1")
            check = lean._check_generation_protocol(raw, source_count=1,
                request_payload=json.loads(lean._user_payload(p, p.rag_result.parent_chunks)))
            assert check.error_code is None
            assert check.draft.evidence[0].span_id is None
            assert (await lean.finalize_lean_response(raw, p, review_fn=review)).answer is None
        review.assert_not_awaited()


@pytest.mark.parametrize("header,quote", CASES)
@pytest.mark.asyncio
async def test_resolved_span_keeps_role_and_document_checks(header, quote):
    p = planned(f"Reviewer: {quote}\n\nApprover: Release declined.")
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, scope={"role": "approver"})))
    review = reviewer(True)
    raw = _draft(quote, "s1.b2")
    assert (await lean.finalize_lean_response(raw, p, review_fn=review)).answer is None
    review.assert_not_awaited()
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, scope={"document": header + " policy"})))
    assert (await lean.finalize_lean_response(raw, p, review_fn=review)).answer is None
    review.assert_not_awaited()


@pytest.mark.parametrize("header,quote", CASES)
@pytest.mark.asyncio
async def test_direct_finalization_uses_same_server_span_resolver(header, quote):
    p = planned(header + "\n\n" + quote)
    review = reviewer(True)
    result = await lean.finalize_lean_response(_draft(quote, "s1.b1"), p, review_fn=review)
    assert result.answer == f"- {quote} [1]"
    assert review.call_args.args[1].evidence[0].span_id == "s1.b2"


@pytest.mark.parametrize("header,quote", CASES)
@pytest.mark.asyncio
async def test_bounded_reference_retry_also_returns_server_resolved_span(monkeypatch, header, quote):
    p = planned(header + "\n\n" + quote)
    raw = _draft(quote, "s1.b1")
    invalid = json.loads(raw)
    invalid["claims"][0]["evidence"] = [0]
    requests = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(invalid)}}, {"message": {"content": raw}},
    ])
    result = json.loads(await lean.generate_lean_response(p))
    assert result["evidence"][0]["span_id"] == "s1.b2"
    assert result["evidence"][0]["source"] == 1
    assert result["evidence"][0]["quote"] == quote
    assert result["claims"] == [{"text": quote, "evidence": [1]}]
    assert len(requests) == 2
