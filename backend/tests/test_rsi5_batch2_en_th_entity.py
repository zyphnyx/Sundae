"""Synthetic Argon-compliant tests for CROSS_LINGUAL_EN_ON_TH_GENERIC_ENTITY_PARITY."""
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
    ("source", "claim", "entity", "query"),
    [
        (
            "หน่วยงานที่รับผิดชอบต้องจัดทำรายงานความปลอดภัยประจำปีทุกปี",
            "The competent authority must prepare an annual safety report.",
            "competent authority",
            "Who must prepare an annual safety report?",
        ),
        (
            "ระบบคุ้มครองข้อมูลส่วนบุคคลกำหนดให้เข้ารหัสข้อมูลก่อนส่งออก",
            "The personal data protection rule requires encryption before export.",
            "personal data protection",
            "What does the rule require before export?",
        ),
    ],
)
async def test_en_on_th_authored_generic_institutional_entity_routes_to_review(
    monkeypatch, source: str, claim: str, entity: str, query: str
) -> None:
    p = _planned_with_fields(source, query, (RequestedField("rule", "Applicable rule", True),))
    payload = json.loads(_draft_json([claim]))
    payload["claims"][0]["entities"] = [entity]
    review = {
        "absence_claims": [],
        "supported": [True],
        "field_support": {"rule": [1]},
        "entities_complete": [True],
        "entity_mentions": [[entity]],
        "auxiliary_claims": [],
        "scope_complete": True,
        "query_satisfied": True,
        "auxiliary_drops": [],
    }
    captured = _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(review)}, "done_reason": "stop"}],
    )

    result = await lean.finalize_lean_response(json.dumps(payload), p)

    assert len(captured) == 1
    assert result.rejection_reason is None
    assert result.answer is not None and claim in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "claim", "entity"),
    [
        (
            "หน่วยงานด้านความปลอดภัยสาธารณะต้องตรวจรับระบบทุกไตรมาส",
            "The ministry of public safety must inspect the system quarterly.",
            "ministry of public safety",
        ),
        (
            "ระบบระบายความร้อนสำรองต้องมีแรงดัน 18 บาร์",
            "Beta Engineering specifies a 18 bar backup coolant pressure.",
            "Beta Engineering",
        ),
        (
            "ต้องปิดสวิตช์แยกวงจรหลักเมื่อใช้งาน",
            "The main power switch must be turned off during operation.",
            "main power switch",
        ),
    ],
)
async def test_en_on_th_unbacked_cue_or_proper_or_non_generic_still_rejects_pre_review(
    monkeypatch, source: str, claim: str, entity: str
) -> None:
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
    p = _planned_with_fields(
        source, "What requirement applies?", (RequestedField("rule", "Applicable rule", True),)
    )
    payload = json.loads(_draft_json([claim]))
    payload["claims"][0]["entities"] = [entity]

    result = await lean.finalize_lean_response(json.dumps(payload), p)

    assert len(calls) == 0
    assert result.answer is None
    assert result.rejection_reason == "lean_unsupported_entity"


@pytest.mark.asyncio
async def test_unsupported_entity_retry_instruction_emits_cross_lingual_rule_for_en_on_th(
    monkeypatch,
) -> None:
    source = "ระบบระบายความร้อนสำรองต้องมีแรงดัน 18 บาร์"
    query = "What pressure is required for the backup cooling loop?"
    p = _planned_with_fields(
        source,
        query,
        (RequestedField("rule", "Pressure requirement", True),),
    )
    first_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "Alpha Cooling Loop requires 18 bar pressure.",
                "spans": ["s1.b1"],
                "entities": ["Alpha Cooling Loop"],
            }
        ],
    }
    recovered_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "The backup cooling loop requires 18 bar pressure.",
                "spans": ["s1.b1"],
                "entities": [],
            }
        ],
    }
    captured = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(first_draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(recovered_draft)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)

    assert len(captured) == 2
    retry_msg = captured[1]["messages"][-1]["content"]
    assert "(4) For English claims over Thai sources, do NOT place translated English phrases" in retry_msg
    assert trace["lean_generation_retry"] == {
        "attempted": True,
        "reason": "unsupported_entity_claim",
    }
    assert "backup cooling loop" in raw
