"""PLAN5 Phase 2 synthetic lean verification regressions."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.services import lean_answer as lean
from app.services.lean_verification import (
    LeanClaim,
    LeanDraft,
    LeanQuote,
    compact_review_draft,
)
from tests.test_lean_answer import draft, planned, reviewer
from tests.test_lean_generation_retry import _mock_generation_transport


@pytest.mark.asyncio
async def test_literal_ellipsis_is_tried_before_fragment_recovery():
    source = "Warehouse note: valve A ... remains isolated."
    review = reviewer(True)
    result = await lean.finalize_lean_response(
        draft("Valve A remains isolated.", source),
        planned(source),
        review_fn=review,
    )
    assert result.answer
    assert [item.quote for item in review.await_args.args[1].evidence] == [source]


@pytest.mark.asyncio
async def test_ordered_warehouse_ellipsis_becomes_independent_exact_evidence():
    source = (
        "Valve A may start only when the interlock is closed. "
        "Inspection records remain available. "
        "Emergency override is prohibited."
    )
    quote = "Valve A may start only when the interlock is closed … Emergency override is prohibited."
    review = reviewer(True)
    result = await lean.finalize_lean_response(
        draft("Valve A may start only when the interlock is closed; emergency override is prohibited.", quote),
        planned(source),
        review_fn=review,
    )
    assert result.answer
    reviewed = review.await_args.args[1]
    assert [item.quote for item in reviewed.evidence] == [
        "Valve A may start only when the interlock is closed",
        "Emergency override is prohibited.",
    ]
    assert reviewed.claims[0].evidence == [1, 2]
    assert all(item.source == 1 for item in reviewed.evidence)


@pytest.mark.asyncio
async def test_reversed_ellipsis_fragments_cannot_support_a_claim():
    source = "Bin Amber is inspected. Bin Cedar is sealed."
    review = reviewer(True)
    result = await lean.finalize_lean_response(
        draft("Bin Cedar is sealed after Amber is inspected.", "Bin Cedar is sealed … Bin Amber is inspected."),
        planned(source),
        review_fn=review,
    )
    assert result.rejection_reason == "lean_quote_not_in_source"
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_ellipsis_fragments_cannot_borrow_from_another_declared_source():
    review = reviewer(True)
    result = await lean.finalize_lean_response(
        draft("Warehouse release requires a laboratory assay.", "Warehouse release approved … Laboratory assay passed."),
        planned("Warehouse release approved.", "Laboratory assay passed."),
        review_fn=review,
    )
    assert result.rejection_reason == "lean_quote_not_in_source"
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_ellipsis_fragments_cannot_cross_reviewer_and_approver_roles():
    source = (
        "Reviewer:\nInspection completed.\n\n"
        "Approver:\nRelease authorized."
    )
    review = reviewer(True)
    result = await lean.finalize_lean_response(
        draft("Inspection completed and release authorized.", "Inspection completed … Release authorized."),
        planned(source),
        review_fn=review,
    )
    assert result.rejection_reason == "lean_quote_not_in_source"
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_unresolved_fragment_never_bypasses_review_and_context_keeps_qualifier():
    source = (
        "Laboratory release is authorized only after sterility review. "
        "Do not release the batch if the seal is broken."
    )
    quote = "Laboratory release is authorized … missing model wording … Do not release the batch if the seal is broken."
    captured = {}

    async def inspect(planned_value, reviewed):
        captured["source"] = planned_value.rag_result.parent_chunks[0].text
        captured["evidence"] = [item.quote for item in reviewed.evidence]
        return lean.SupportReview(
            supported=[False],
            query_satisfied=False,
            scope_complete=False,
        )

    result = await lean.finalize_lean_response(
        draft("The laboratory batch may be released.", quote),
        planned(source),
        review_fn=inspect,
    )
    assert result.rejection_reason == "lean_claim_unsupported"
    assert captured["evidence"] == [
        "Laboratory release is authorized",
        "Do not release the batch if the seal is broken.",
    ]
    assert "only after sterility review" in captured["source"]


def test_compaction_deduplicates_identical_evidence_and_preserves_reference_map():
    quote = LeanQuote(source=1, quote="Cedar bin is sealed.", span_id="s1.b1")
    value = LeanDraft(
        evidence=[quote, quote],
        claims=[
            LeanClaim(text="Cedar bin is sealed.", evidence=[1, 2]),
            LeanClaim(text="The sealed bin is Cedar.", evidence=[2]),
        ],
        status="answered",
        missing_fields=[],
    )
    compact = compact_review_draft(value, list(value.claims))
    assert len(compact.evidence) == 1
    assert [claim.evidence for claim in compact.claims] == [[1], [1]]
    assert lean.review_reference_mapping(compact) == {
        "evidence": [{"evidence": 1, "source": 1, "span_id": "s1.b1"}],
        "claims": [
            {"claim": 1, "evidence": [1]},
            {"claim": 2, "evidence": [1]},
        ],
    }


@pytest.mark.asyncio
async def test_review_budget_fails_before_http_with_distinct_reason(monkeypatch):
    value = LeanDraft(
        evidence=[LeanQuote(source=1, quote="Assay passed.", span_id="s1.b1")],
        claims=[LeanClaim(text="Assay passed.", evidence=[1])],
        status="answered",
        missing_fields=[],
    )
    settings = SimpleNamespace(ollama_num_ctx=100)
    monkeypatch.setattr(lean, "get_settings", lambda: settings)
    transport = AsyncMock()
    monkeypatch.setattr(lean, "_chat", transport)
    with pytest.raises(ValueError, match="lean_review_budget_exceeded"):
        await lean.review_lean_claims(planned("Assay passed."), value, trace={})
    transport.assert_not_awaited()


@pytest.mark.asyncio
async def test_successful_review_exposes_truthful_verification_flags():
    source = "Pump capacity is 2 litres."
    result = await lean.finalize_lean_response(
        draft(source, source),
        planned(source),
        review_fn=reviewer(True),
    )
    assert result.query_satisfied
    assert result.scope_complete
    assert result.semantic_reviewed
    assert result.grounded
    assert result.citation_valid


@pytest.mark.asyncio
async def test_review_off_flags_remain_conservative(monkeypatch):
    source = "Warehouse temperature is 4 degrees."
    base = lean.get_settings()
    monkeypatch.setattr(
        lean,
        "get_settings",
        lambda: SimpleNamespace(
            rag_lean_max_claims=12,
            rag_lean_semantic_review=False,
            ollama_num_ctx=base.ollama_num_ctx,
        ),
    )
    result = await lean.finalize_lean_response(
        draft(source, source),
        planned(source),
    )
    assert result.answer
    assert not result.query_satisfied
    assert not result.scope_complete
    assert not result.semantic_reviewed
    assert result.grounded
    assert result.citation_valid


@pytest.mark.asyncio
async def test_successful_retry_reports_recovery_without_a_final_error(monkeypatch):
    source = "Warehouse gate remains locked."
    complete = draft(source, source)
    _mock_generation_transport(monkeypatch, [
        {"message": {"content": "{\"evidence\":"}, "done_reason": "length"},
        {"message": {"content": complete}, "done_reason": "stop"},
    ])
    trace = {"lean_final_error": {"stage": "generation", "code": "stale"}}
    recovered = json.loads(
        await lean.generate_lean_response(planned(source), trace=trace)
    )
    assert recovered["claims"] == json.loads(complete)["claims"]
    assert recovered["evidence"][0]["quote"] == source
    assert recovered["evidence"][0]["span_id"] == "s1.b1"
    assert trace["lean_retry"] == {
        "attempts": 1,
        "reason": "truncation",
        "recovered": True,
    }
    assert "lean_final_error" not in trace
    assert "lean_error_code" not in trace
    assert trace["lean_stage_timings_ms"]["generation"] >= 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "code", "category"),
    [
        ([], "lean_invalid_model_response", "malformed"),
        (
            httpx.ConnectError("synthetic transport failure"),
            "lean_generation_transport_error",
            "transport",
        ),
    ],
)
async def test_generation_final_errors_distinguish_malformed_and_transport(
    monkeypatch, response, code, category,
):
    if isinstance(response, BaseException):
        async def fail():
            raise response

        item = fail
    else:
        item = response
    _mock_generation_transport(monkeypatch, [item])
    trace = {}
    assert await lean.generate_lean_response(
        planned("Laboratory sample is retained."),
        trace=trace,
    ) == ""
    assert trace["lean_error_code"] == code
    assert trace["lean_final_error"] == {
        "stage": "generation",
        "category": category,
        "code": code,
    }
    assert trace["lean_retry"]["attempts"] == 0
