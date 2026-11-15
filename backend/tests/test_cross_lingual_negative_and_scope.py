"""Synthetic characterization tests for cross-lingual negative delegation, cross-claim entity bleed repair, and scope prompts."""

from __future__ import annotations

from dataclasses import replace
import json

import httpx
import pytest

from app.services import lean_answer as lean
from app.services import semantic_query_planner as planner
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned


def _planned_with_fields(source: str, query: str, fields: tuple[RequestedField, ...]):
    p = planned(source, query=query)
    shape = AnswerShape.SCALAR if len(fields) == 1 else AnswerShape.RECORD
    return replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=shape,
                operation="extract",
                cardinality="one",
                requested_fields=fields,
            ),
        ),
    )


def _draft_json(claims: list[str], span_ids: list[str] | None = None) -> str:
    spans = span_ids or ["s1.b1"] * len(claims)
    return json.dumps(
        {
            "evidence": [{"source": 1, "span_id": "s1.b1"}],
            "claims": [{"text": txt, "evidence": [1], "entities": []} for txt in claims],
            "status": "answered",
            "missing_fields": [],
        }
        if all(s == "s1.b1" for s in spans)
        else {
            "evidence": [{"source": 1, "span_id": s} for s in spans],
            "claims": [{"text": txt, "evidence": [i + 1], "entities": []} for i, txt in enumerate(claims)],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,claim,query,field_key,field_desc",
    [
        (
            "The standard rating of 45 bar applies only when fluid temperature does not exceed 35 degrees Celsius and the temporary seal has been removed.",
            "ใช้ได้เมื่ออุณหภูมิของของเหลวไม่เกิน 35 องศาเซลเซียส และต้องถอดซีลชั่วคราวออก",
            "ค่าแรงดันมาตรฐานใช้ได้ภายใต้เงื่อนไขใดบ้าง",
            "operating_conditions",
            "เงื่อนไขการใช้งานที่กำหนด",
        ),
        (
            "กำลังจ่ายสูงสุด 12 กิโลวัตต์ใช้ได้เฉพาะเมื่ออุณหภูมิแวดล้อมไม่เกิน 30 องศาเซลเซียสและติดตั้งพัดลมคู่แล้วเท่านั้น",
            "The maximum output of 12 kilowatts applies when ambient temperature does not exceed 30 degrees Celsius and dual fans are installed.",
            "Under what conditions does the 12 kilowatt output apply?",
            "applicable_conditions",
            "Conditions under which the output rating applies",
        ),
        (
            "Visitors must not enter the inspection chamber.",
            "ผู้เยี่ยมชมห้ามเข้าห้องตรวจสอบ",
            "ผู้เยี่ยมชมเข้าห้องตรวจสอบได้หรือไม่",
            "access_rule",
            "กฎการเข้าพื้นที่",
        ),
    ],
)
async def test_cross_lingual_negative_condition_delegates_to_semantic_review_via_mock_transport(
    monkeypatch, source, claim, query, field_key, field_desc,
):
    """Cross-lingual negative propositions delegate to semantic review when opposite-script evidence carries matching negative polarity."""
    captured: list[dict] = []
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "supported": [True],
                            "field_support": {field_key: [1]},
                            "query_satisfied": True,
                            "scope_complete": True,
                            "entities_complete": [True],
                            "entity_mentions": [[]],
                            "auxiliary_claims": [],
                            "auxiliary_drops": [],
                        }
                    )
                }
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=transport, **kwargs))

    p = _planned_with_fields(source, query, (RequestedField(field_key, field_desc, True),))
    result = await lean.finalize_lean_response(_draft_json([claim]), p)

    assert len(captured) == 1
    req = captured[0]
    assert req["options"]["temperature"] == 0.0
    assert "properties" in req["format"] and "supported" in req["format"]["required"]
    user_payload = json.loads(req["messages"][1]["content"])
    assert user_payload["request"]["answer_specification"]["requested_fields"][0]["description"] == field_desc
    assert user_payload["draft"]["evidence"][0]["span_id"] == "s1.b1"
    assert result.answer is not None and claim in result.answer
    assert result.rejection_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,claim,query",
    [
        (
            "The storage cabinet has green metal walls.",
            "ห้ามเปิดตู้เก็บอุปกรณ์ระหว่างการตรวจ",
            "ตู้เก็บอุปกรณ์เปิดได้หรือไม่",
        ),
        (
            "Must not exceed 72 hours during transit. Fluid temperature is 35 degrees Celsius.",
            "ใช้ได้เมื่ออุณหภูมิไม่เกิน 35 องศาเซลเซียส",
            "เงื่อนไขอุณหภูมิเป็นอย่างไร",
        ),
        (
            "ห้ามเปิดประตูคลังเกิน 72 ชั่วโมง และอุณหภูมิมาตรฐาน 30 องศาเซลเซียส",
            "The standard rating applies when ambient temperature does not exceed 30 degrees Celsius.",
            "Under what conditions does it apply?",
        ),
    ],
)
async def test_cross_lingual_negative_without_matching_polarity_stays_blocked_pre_review(
    monkeypatch, source, claim, query,
):
    """Negative assertions without opposite-script negative polarity or matching numeric constraints fail deterministically before HTTP review."""
    calls: list[dict] = []
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(500, json={"error": "should never be dispatched"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=transport, **kwargs))

    p = _planned_with_fields(source, query, (RequestedField("rule", "Applicable rule", True),))
    result = await lean.finalize_lean_response(_draft_json([claim]), p)

    assert len(calls) == 0
    assert result.answer is None
    assert result.rejection_reason == "lean_unsupported_negative_assertion"


@pytest.mark.asyncio
async def test_multi_claim_cross_bleed_repair_recovers_while_invented_mentions_fail_closed(monkeypatch):
    """Pure cross-claim entity bleed across a multi-claim batch recovers via isolated extraction; fabricated names still fail closed."""
    source = (
        "ข้อกำหนดอุปกรณ์ NordStar X9\n"
        "ค่ามาตรฐานของ NordStar X9 คือ 18 ถึง 22 องศาเซลเซียส\n"
        "ค่านี้ใช้เฉพาะเมื่อระดับประจุ (SoC) อยู่ระหว่าง 40% ถึง 60%\n"
        "หากเก็บเกิน 72 ชั่วโมงต้องลดอุณหภูมิลงเหลือ 10 ถึง 14 องศาเซลเซียส"
    )
    claims = [
        "ค่ามาตรฐานของ NordStar X9 คือ 18 ถึง 22 องศาเซลเซียส",
        "ใช้ได้เฉพาะเมื่อระดับประจุ (SoC) อยู่ระหว่าง 40% ถึง 60%",
        "หากเก็บเกิน 72 ชั่วโมงต้องลดอุณหภูมิลงเหลือ 10 ถึง 14 องศาเซลเซียส",
    ]
    fields = (
        RequestedField("temperature", "ค่าอุณหภูมิมาตรฐาน", True),
        RequestedField("conditions", "เงื่อนไขที่ใช้", True),
    )
    p = _planned_with_fields(source, "ค่าอุณหภูมิและเงื่อนไขของ NordStar X9", fields)
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=replace(p.plan.answer_spec, scope={"subject": "NordStar X9"}),
        ),
    )
    real_async_client = httpx.AsyncClient
    captured: list[dict] = []

    def handler_bleed_recovery(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        required = set(body["format"].get("required", []))
        if "supported" in required:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "supported": [True, True, True],
                                "field_support": {"temperature": [1, 3], "conditions": [2, 3]},
                                "query_satisfied": True,
                                "scope_complete": True,
                                "entities_complete": [True, True, True],
                                "entity_mentions": [
                                    ["NordStar X9"],
                                    ["NordStar X9"],
                                    ["NordStar X9"],
                                ],
                                "auxiliary_claims": [],
                                "auxiliary_drops": [],
                            }
                        )
                    }
                },
            )
        req_claims = json.loads(body["messages"][1]["content"])["claims"]
        if len(req_claims) == 2:
            # Batch bleed: SoC copied from claim 2 into claim 3.
            return httpx.Response(200, json={"message": {"content": json.dumps({"entity_mentions": [["SoC"], ["SoC"]]})}})
        if "SoC" in req_claims[0]:
            return httpx.Response(200, json={"message": {"content": json.dumps({"entity_mentions": [["SoC"]]})}})
        return httpx.Response(200, json={"message": {"content": json.dumps({"entity_mentions": [[]]})}})

    transport = httpx.MockTransport(handler_bleed_recovery)
    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=transport, **kwargs))

    trace: dict = {}
    res_ok = await lean.finalize_lean_response(_draft_json(claims), p, trace=trace)
    assert res_ok.answer is not None and res_ok.rejection_reason is None
    assert len(captured) == 4  # 1 review + 1 batch repair + 2 isolated repairs
    assert trace["lean_entity_mention_repair"]["status"] == "extracted"
    assert trace["lean_entity_mention_repair"]["attempts"] == 3
    review_sys_prompt = captured[0]["messages"][0]["content"]
    assert "omits repeating" in review_sys_prompt
    assert "Conversely, ONE field" in review_sys_prompt

    # Negative control: multi-claim batch returning an invented outside name fails closed immediately (no isolated retry).
    neg_captured: list[dict] = []

    def handler_invented(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        neg_captured.append(body)
        required = set(body["format"].get("required", []))
        if "supported" in required:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "supported": [True, True, True],
                                "field_support": {"temperature": [1, 3], "conditions": [2, 3]},
                                "query_satisfied": True,
                                "scope_complete": True,
                                "entities_complete": [True, True, True],
                                "entity_mentions": [["NordStar X9"], ["NordStar X9"], ["NordStar X9"]],
                                "auxiliary_claims": [],
                                "auxiliary_drops": [],
                            }
                        )
                    }
                },
            )
        return httpx.Response(200, json={"message": {"content": json.dumps({"entity_mentions": [["SoC"], ["InventedLab"]]})}})

    transport_neg = httpx.MockTransport(handler_invented)
    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=transport_neg, **kwargs))

    trace_neg: dict = {}
    res_neg = await lean.finalize_lean_response(_draft_json(claims), p, trace=trace_neg)
    assert res_neg.answer is None
    assert res_neg.rejection_reason == "lean_support_review_failed"
    assert trace_neg["lean_final_error"]["code"] == "lean_review_malformed_response"
    assert trace_neg["lean_entity_mention_repair"]["status"] == "system_error"
    assert len(neg_captured) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,claim,mention,should_pass",
    [
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "This standard applies when State of Charge (SoC) is between 40% and 60%.",
            "State of Charge",
            True,
        ),
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "This standard applies when Fake Organization (XYZ) is between 40% and 60%.",
            "Fake Organization",
            False,
        ),
        (
            "Harbor Board (HBD) governs safe pressure limits.",
            "Fake Board (HBD) governs safe pressure limits.",
            "Fake Board",
            False,
        ),
    ],
)
async def test_cross_lingual_parenthetical_acronym_gloss_and_negative_controls(
    monkeypatch, source, claim, mention, should_pass,
):
    """Opposite-script `phrase (ACR)` gloss survives only when `ACR` is grounded in cited quotes and review supports the claim."""
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "supported": [True],
                            "field_support": {"cond": [1]},
                            "query_satisfied": True,
                            "scope_complete": True,
                            "entities_complete": [True],
                            "entity_mentions": [[mention]],
                            "auxiliary_claims": [],
                            "auxiliary_drops": [],
                        }
                    )
                }
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=transport, **kwargs))

    p = _planned_with_fields(source, "Conditions?", (RequestedField("cond", "Applicable condition", True),))
    draft = json.dumps(
        {
            "evidence": [{"source": 1, "span_id": "s1.b1"}],
            "claims": [{"text": claim, "evidence": [1], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    res = await lean.finalize_lean_response(draft, p)
    if should_pass:
        assert res.answer is not None and res.rejection_reason is None
    else:
        assert res.answer is None and res.rejection_reason == "lean_claim_unsupported"


def test_prompts_preserve_broad_criteria_conditions_and_independent_entity_mentions():
    assert "criteria, rules, requirements" in lean._GENERATION_PROMPT
    assert "applicability condition, qualifying threshold, derating/fallback limit, and exception" in lean._GENERATION_PROMPT
    assert "focused solely on the requested value" in planner._PROMPT
    assert "criteria, requirements, rules, standards, or guidelines" in planner._PROMPT
