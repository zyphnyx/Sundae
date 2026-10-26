"""Synthetic characterization tests for Action 1: Separate limitation notices from answer content.

Failure class: presentation mixes factual answers with generic operational commentary.
"""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import grounded_answer, lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.system_notices import SystemNotice, inline_notices, public_notices
from tests.test_lean_answer import planned


@pytest.mark.asyncio
async def test_supported_price_with_missing_delivery_time_separates_limitation_notice(monkeypatch):
    """Astra synthetic check: Price is supported but delivery time is missing.

    Delivered answer displays the clean price, while the limitation notice
    identifying the missing field is surfaced through the structured system_notices channel.
    """
    evidence_text = "The enterprise subscription price is $500 per month."
    p = planned(evidence_text, query="What is the price and delivery time for enterprise subscription?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORD,
                operation="extract",
                allow_partial=True,
                requested_fields=(
                    RequestedField("price", "price", required=True),
                    RequestedField("delivery_time", "delivery time", required=False),
                ),
            ),
        ),
    )

    payload = {
        "evidence": [{"source": 1, "quote": evidence_text}],
        "claims": [
            {"text": "The enterprise subscription price is $500 per month.", "evidence": [1]},
        ],
        "status": "partial",
        "missing_fields": ["delivery_time"],
    }

    review = lean.SupportReview(
        supported=[True],
        query_satisfied=True,
        scope_complete=False,
        field_support={"price": [1]},
    )
    monkeypatch.setattr(lean, "review_lean_claims", AsyncMock(return_value=review))

    trace = {}
    finalized = await grounded_answer.finalize_response_for_path(
        json.dumps(payload),
        p,
        generation_trace=trace,
    )

    # 1. Clean substantive answer delivered in finalized.answer without operational commentary
    assert finalized.answer is not None
    assert "$500 per month" in finalized.answer
    assert "Limitation:" not in finalized.answer
    assert "ข้อจำกัดของข้อมูล:" not in finalized.answer

    # 2. Structured limitation notice surfaced via system_notices channel
    assert len(finalized.system_notices) == 1
    notice = finalized.system_notices[0]
    assert isinstance(notice, SystemNotice)
    assert notice.code == "partial_answer_limitation"
    assert "delivery time" in notice.message
    assert "Limitation:" in notice.message

    # 3. Telemetry records the limitation notice
    assert trace.get("lean_limitation_notice") == notice.message

    # 4. Modern client channel preserves separated notice
    notices_dict = public_notices(finalized)
    assert len(notices_dict) == 1
    assert notices_dict[0]["code"] == "partial_answer_limitation"
    assert notices_dict[0]["message"] == notice.message

    # 5. Legacy text-only fallback joins notice into presentation
    legacy_text = inline_notices(finalized.answer, notices_dict)
    assert "$500 per month" in legacy_text
    assert "Limitation:" in legacy_text


@pytest.mark.asyncio
async def test_bounded_branch_coverage_separates_limited_coverage_notice(monkeypatch):
    """Astra synthetic check: Only some branches are covered; indicate limited coverage

    without implying an exhaustive answer.
    """
    evidence_text = "Branch Alpha operates in standard mode."
    p = planned(evidence_text, query="What are all the branch operating modes?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.SCALAR,
                operation="extract",
                allow_partial=True,
            ),
        ),
    )

    payload = {
        "evidence": [{"source": 1, "quote": evidence_text}],
        "claims": [
            {"text": "Branch Alpha operates in standard mode.", "evidence": [1]},
        ],
        "status": "partial",
        "missing_fields": [],
    }

    review = lean.SupportReview(
        supported=[True],
        query_satisfied=True,
        scope_complete=False,
    )
    monkeypatch.setattr(lean, "review_lean_claims", AsyncMock(return_value=review))

    trace = {}
    finalized = await grounded_answer.finalize_response_for_path(
        json.dumps(payload),
        p,
        generation_trace=trace,
    )

    assert finalized.answer is not None
    assert "Branch Alpha operates in standard mode." in finalized.answer
    assert "Limitation:" not in finalized.answer

    assert len(finalized.system_notices) == 1
    notice = finalized.system_notices[0]
    assert notice.code == "partial_answer_limitation"
    assert "covers only the retrieved parts" in notice.message


@pytest.mark.asyncio
async def test_unanswerable_refusal_negative_control_preserves_primary_refusal():
    """Negative control: Completely unanswerable requests deliver refusal notice

    as the primary answer text, not pushed to a secondary metadata notice.
    """
    evidence_text = "The manual only covers safety equipment specifications."
    p = planned(evidence_text, query="What is the internal financial budget for 2027?")

    payload = {
        "evidence": [],
        "claims": [],
        "status": "not_found",
        "missing_fields": [],
    }

    trace = {}
    finalized = await grounded_answer.finalize_response_for_path(
        json.dumps(payload),
        p,
        generation_trace=trace,
    )

    # Refusal remains in primary delivered answer
    assert finalized.answer is not None
    assert any(term in finalized.answer.lower() for term in ["could not find", "not found", "cannot", "no information", "ขออภัย", "ไม่พบ"])
    # Not converted into a partial_answer_limitation notice
    assert not any(n.code == "partial_answer_limitation" for n in finalized.system_notices)


@pytest.mark.asyncio
async def test_lean_answer_result_backwards_compatibility():
    """Verify that LeanAnswerResult.answer preserves legacy joined string

    for existing direct callers while exposing substantive_answer and limitation_notice.
    """
    evidence_text = "The pump pressure is 10 bar."
    p = planned(evidence_text, query="What is the pump pressure and flow rate?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORD,
                operation="extract",
                allow_partial=True,
                requested_fields=(
                    RequestedField("pressure", "pressure", required=True),
                    RequestedField("flow_rate", "flow rate", required=False),
                ),
            ),
        ),
    )

    payload = {
        "evidence": [{"source": 1, "quote": evidence_text}],
        "claims": [
            {"text": "The pump pressure is 10 bar.", "evidence": [1]},
        ],
        "status": "partial",
        "missing_fields": ["flow_rate"],
    }

    review = lean.SupportReview(
        supported=[True],
        query_satisfied=True,
        scope_complete=False,
        field_support={"pressure": [1]},
    )
    result = await lean.finalize_lean_response(
        json.dumps(payload),
        p,
        review_fn=AsyncMock(return_value=review),
    )

    # Legacy field includes joined limitation
    assert result.answer is not None
    assert "The pump pressure is 10 bar." in result.answer
    assert "Limitation:" in result.answer
    assert "flow rate" in result.answer

    # New dedicated channels
    assert result.substantive_answer is not None
    assert "The pump pressure is 10 bar." in result.substantive_answer
    assert "Limitation:" not in result.substantive_answer
    assert result.limitation_notice is not None
    assert "Limitation: the documents do not confirm flow rate." in result.limitation_notice


@pytest.mark.asyncio
async def test_thai_request_separates_thai_limitation_notice(monkeypatch):
    """Thai request separates limitation notice with Thai wording in system_notices channel."""
    evidence_text = "อัตราค่าธรรมเนียมรายปี 1,200 บาท"
    p = planned(evidence_text, query="อัตราค่าธรรมเนียมและกำหนดเวลาชำระเงินคืออะไร?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORD,
                operation="extract",
                allow_partial=True,
                requested_fields=(
                    RequestedField("fee", "อัตราค่าธรรมเนียม", required=True),
                    RequestedField("due_date", "กำหนดเวลาชำระเงิน", required=False),
                ),
            ),
        ),
    )

    payload = {
        "evidence": [{"source": 1, "quote": evidence_text}],
        "claims": [
            {"text": "อัตราค่าธรรมเนียมรายปี 1,200 บาท", "evidence": [1]},
        ],
        "status": "partial",
        "missing_fields": ["due_date"],
    }

    review = lean.SupportReview(
        supported=[True],
        query_satisfied=True,
        scope_complete=False,
        field_support={"fee": [1]},
    )
    monkeypatch.setattr(lean, "review_lean_claims", AsyncMock(return_value=review))

    trace = {}
    finalized = await grounded_answer.finalize_response_for_path(
        json.dumps(payload),
        p,
        generation_trace=trace,
    )

    assert finalized.answer is not None
    assert "1,200 บาท" in finalized.answer
    assert "ข้อจำกัดของข้อมูล:" not in finalized.answer

    assert len(finalized.system_notices) == 1
    notice = finalized.system_notices[0]
    assert notice.code == "partial_answer_limitation"
    assert "ข้อจำกัดของข้อมูล:" in notice.message
    assert "กำหนดเวลาชำระเงิน" in notice.message
