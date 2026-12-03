"""Synthetic Argon-compliant tests for CROSS_LINGUAL_EN_ON_TH_NEGATION_AND_CLAUSE_PARITY."""
from __future__ import annotations

import json

import httpx
import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import RequestedField
from tests.test_cross_lingual_negative_and_scope import _draft_json, _planned_with_fields
from tests.test_lean_generation_retry import _mock_generation_transport


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "claim", "query"),
    [
        (
            "ข้อกำหนด 19 วรรคสอง มิให้นำมาตรการจำกัดแรงดันตามประกาศ พ.ศ. 2567 มาใช้บังคับแก่ระบบสำรองไฟ",
            "Under Provision 19 paragraph 2, the 2024 pressure restriction rules do not apply to the backup power system.",
            "Do the 2024 pressure restriction rules apply to the backup power system?",
        ),
        (
            "ชุดควบคุมรุ่น K-4 มิใช่ชิ้นส่วนที่ต้องสอบเทียบซ้ำทุก 12 เดือน และให้ตรวจสอบสายไฟตามปกติ",
            "Control unit K-4 does not require recalibration every 12 months.",
            "Does control unit K-4 require recalibration every 12 months?",
        ),
    ],
)
async def test_formal_thai_negation_and_pre_negation_be_ce_numbers_route_to_semantic_review(
    monkeypatch, source: str, claim: str, query: str
) -> None:
    p = _planned_with_fields(source, query, (RequestedField("rule", "Applicable rule", True),))
    review = {
        "absence_claims": [],
        "supported": [True],
        "field_support": {"rule": [1]},
        "entities_complete": [True],
        "entity_mentions": [[]],
        "auxiliary_claims": [],
        "scope_complete": True,
        "query_satisfied": True,
        "auxiliary_drops": [],
    }
    captured = _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(review)}, "done_reason": "stop"}],
    )

    result = await lean.finalize_lean_response(_draft_json([claim]), p)

    assert len(captured) == 1
    assert result.rejection_reason is None
    assert result.answer is not None and claim in result.answer


@pytest.mark.asyncio
async def test_separate_positive_clause_after_connector_stays_blocked_pre_review(
    monkeypatch,
) -> None:
    source = "สายสัญญาณ A3 มิให้ใช้งานเกิน 45 โวลต์ และค่าความต้านทานมาตรฐานคือ 120 โอห์ม"
    claim = "Signal line A3 is not rated for 120 ohms standard resistance."
    query = "What is the standard resistance rule for signal line A3?"
    calls: list[dict] = []
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(500, json={"error": "should never be dispatched"})

    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    p = _planned_with_fields(source, query, (RequestedField("rule", "Resistance rule", True),))

    result = await lean.finalize_lean_response(_draft_json([claim]), p)

    assert len(calls) == 0
    assert result.answer is None
    assert result.rejection_reason == "lean_unsupported_negative_assertion"
