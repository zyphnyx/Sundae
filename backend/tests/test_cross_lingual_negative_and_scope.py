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
                            "absence_claims": [],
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
        "เมื่อเก็บนานกว่า 72 ชั่วโมงให้ลดอุณหภูมิเหลือ 10 ถึง 14 องศาเซลเซียส",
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
                                "absence_claims": [],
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
                                "absence_claims": [],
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
async def test_unrelated_cross_lingual_prohibition_without_numbers_is_blocked_with_and_without_semantic_review(
    monkeypatch,
):
    """P1 unrelated-predicate control: literal-quote + partial + disabled semantic review MUST block cross-lingual negatives; enabled semantic review catches unrelated predicates."""
    from types import SimpleNamespace

    source = "Visitors must not enter the inspection chamber."
    claim = "ห้ามเก็บเอกสารในลิ้นชัก"
    query = "สามารถเก็บเอกสารในลิ้นชักได้หรือไม่"

    # Literal-quote draft (non-unit citation) with allow_partial=True and rag_lean_semantic_review=False
    literal_draft = json.dumps(
        {
            "evidence": [{"source": 1, "quote": source}],
            "claims": [{"text": claim, "evidence": [1], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    p = _planned_with_fields(source, query, (RequestedField("storage_rule", "กฎการเก็บเอกสาร", True),))
    p = replace(
        p,
        plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec, allow_partial=True)),
    )

    real_settings = lean.get_settings()
    monkeypatch.setattr(
        lean,
        "get_settings",
        lambda: SimpleNamespace(
            rag_lean_semantic_review=False,
            rag_lean_max_claims=real_settings.rag_lean_max_claims,
            ollama_num_ctx=real_settings.ollama_num_ctx,
        ),
    )
    calls_offline: list[dict] = []
    real_async_client = httpx.AsyncClient
    transport_offline = httpx.MockTransport(
        lambda req: (calls_offline.append(json.loads(req.content)), httpx.Response(500))[1]
    )
    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=transport_offline, **kwargs))

    res_disabled = await lean.finalize_lean_response(literal_draft, p)
    assert len(calls_offline) == 0
    assert res_disabled.answer is None
    assert res_disabled.rejection_reason == "lean_negative_review_required"

    # With semantic review enabled, HTTP dispatch exposes both EN quote and TH unrelated prohibition, and reviewer rejects.
    monkeypatch.setattr(lean, "get_settings", lambda: real_settings)
    captured: list[dict] = []

    def handler_reject(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "absence_claims": [],
                            "supported": [False],
                            "field_support": {"storage_rule": []},
                            "query_satisfied": False,
                            "scope_complete": False,
                            "entities_complete": [True],
                            "entity_mentions": [[]],
                            "auxiliary_claims": [],
                            "auxiliary_drops": [],
                        }
                    )
                }
            },
        )

    transport_review = httpx.MockTransport(handler_reject)
    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=transport_review, **kwargs))
    res_reviewed = await lean.finalize_lean_response(literal_draft, p)
    assert len(captured) == 1
    payload = json.loads(captured[0]["messages"][1]["content"])
    assert source in payload["draft"]["evidence"][0]["quote"]
    assert payload["draft"]["claims"][0]["text"] == claim
    assert res_reviewed.answer is None
    assert res_reviewed.rejection_reason == "lean_claim_unsupported"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,claim,mention,should_pass",
    [
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "This standard applies when SoC is between 40% and 60%.",
            "SoC",
            True,
        ),
        (
            "Glossary: State of Charge (SoC). ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "This standard applies when State of Charge (SoC) is between 40% and 60%.",
            "State of Charge",
            True,
        ),
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "This standard applies when Space of Cameras (SoC) is between 40% and 60%.",
            "Space of Cameras",
            False,
        ),
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "This standard applies when Space of Cameras (SoC) is between 40% and 60%.",
            "SoC",
            False,
        ),
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "This standard applies when space of cameras (SoC) is between 40% and 60%.",
            "SoC",
            False,
        ),
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "This standard applies when Space of Cameras (SoC) is between 40% and 60%.",
            None,
            False,
        ),
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "This standard applies when State of Charge (SoC) is between 40% and 60%.",
            "State of Charge",
            False,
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
    """P1 acronym expansion guard: grounded acronyms pass, expansions pass only with independent evidence, and invented expansions ('Space of Cameras (SoC)') fail closed even if reviewer lists only 'SoC' or []."""
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "absence_claims": [],
                            "supported": [True],
                            "field_support": {"cond": [1]},
                            "query_satisfied": True,
                            "scope_complete": True,
                            "entities_complete": [True],
                            "entity_mentions": [[mention] if mention is not None else []],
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lang,source,query,field_key,field_desc,claim",
    [
        (
            "en",
            "All personnel inside Workshop A must wear a visible photo ID badge at all times.",
            "What are the badge wearing rules for Workshop A?",
            "badge_wearing_rules",
            "Badge wearing rules for Workshop A including any stated applicability conditions or exceptions",
            "All personnel inside Workshop A must wear a visible photo ID badge at all times.",
        ),
        (
            "th",
            "ผู้ปฏิบัติงานทุกคนภายในโรงงาน A ต้องติดบัตรประจำตัวที่มีรูปถ่ายให้เห็นชัดเจนตลอดเวลา",
            "ข้อกำหนดการติดบัตรในโรงงาน A มีอะไรบ้าง",
            "badge_wearing_rules",
            "ข้อกำหนดการติดบัตรในโรงงาน A รวมถึงเงื่อนไขหรือข้อยกเว้นใดๆ หากระบุไว้ในเอกสาร",
            "ผู้ปฏิบัติงานทุกคนภายในโรงงาน A ต้องติดบัตรประจำตัวที่มีรูปถ่ายให้เห็นชัดเจนตลอดเวลา",
        ),
    ],
)
async def test_bilingual_unconditional_rule_control_avoids_false_refusal_and_planner_prompt_scope(
    monkeypatch, lang, source, query, field_key, field_desc, claim,
):
    """P2 unconditional-rule control: broad rules/guidelines over unconditional sources stay single-field complete and never acquire an unrequested applicable_conditions refusal."""
    real_async_client = httpx.AsyncClient
    captured_planner: list[dict] = []

    def planner_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_planner.append(body)
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "evidence_domains": ["document_content"],
                            "document_reference": {"kind": "none", "text": None},
                            "document_handles": [],
                            "intent": "fact_qa",
                            "operation": "extract",
                            "answer_shape": "scalar",
                            "cardinality": "one",
                            "subject": "Workshop A" if lang == "en" else "โรงงาน A",
                            "requested_fields": [{"key": field_key, "description": field_desc, "required": True}],
                            "qualifiers": [],
                            "comparison_terms": [],
                            "standalone_query": query,
                            "retrieval_query": query,
                            "confidence": 0.95,
                        },
                        ensure_ascii=False,
                    )
                }
            },
        )

    monkeypatch.setattr(planner.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=httpx.MockTransport(planner_handler), **kwargs))
    doc = planner.AuthorizedDocument("doc-1", "Rules.pdf", "ready", "run-1")
    decision = await planner.plan_semantic_query(user_query=query, previous_query=None, authorized_documents=(doc,))
    assert len(captured_planner) == 1
    assert "do NOT invent a separate required" in captured_planner[0]["messages"][0]["content"]
    assert [f.key for f in decision.requested_fields] == [field_key]

    p = _planned_with_fields(source, query, (RequestedField(field_key, field_desc, True),))
    captured_review: list[dict] = []

    def review_handler(request: httpx.Request) -> httpx.Response:
        captured_review.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "absence_claims": [],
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

    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=httpx.MockTransport(review_handler), **kwargs))
    res = await lean.finalize_lean_response(_draft_json([claim]), p)
    assert len(captured_review) == 1
    assert res.answer is not None and claim in res.answer
    assert res.rejection_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,claim,mentions,should_pass",
    [
        # P1 pair mismatch: Cedar Archive (CA) and Moss Library (ML) -> Cedar Archive (ML) MUST fail closed
        (
            "Access policy covers Cedar Archive (CA) and Moss Library (ML).",
            "Cedar Archive (ML) is covered by the access policy.",
            ["Cedar Archive"],
            False,
        ),
        (
            "Access policy covers Cedar Archive (CA) and Moss Library (ML).",
            "Cedar Archive (ML) is covered by the access policy.",
            ["ML"],
            False,
        ),
        (
            "Access policy covers Cedar Archive (CA) and Moss Library (ML).",
            "Cedar Archive (ML) is covered by the access policy.",
            [],
            False,
        ),
        (
            "Access policy covers Cedar Archive (CA) and Moss Archive (ML).",
            "Cedar Archive (ML) is covered by the access policy.",
            ["Cedar Archive"],
            False,
        ),
        # P1 invented Thai expansion before Latin acronym even when reviewer lists only acronym or []
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "เกณฑ์นี้ใช้เมื่อพื้นที่กล้องถ่ายภาพ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            ["SoC"],
            False,
        ),
        (
            "The standard rating applies only when State of Charge (SoC) is between 40% and 60%.",
            "เกณฑ์นี้ใช้เมื่อพื้นที่กล้องถ่ายภาพ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            ["SoC"],
            False,
        ),
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "เกณฑ์นี้ใช้เมื่อพื้นที่กล้องถ่ายภาพ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            [],
            False,
        ),
        (
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%",
            ["ระดับประจุคงเหลือ", "SoC"],
            True,
        ),
        # P2 word-order resilience via cited definition boundary: BOTH word orders must pass, fake name fails
        # P1 shared Thai suffix impersonating another org (ชายฝั่ง) MUST fail closed
        (
            "ประกาศจากศูนย์ตรวจอากาศชายฝั่ง (CR)",
            "ศูนย์ควบคุมเรือชายฝั่ง (CR) ออกประกาศนี้",
            ["ศูนย์ควบคุมเรือชายฝั่ง", "CR"],
            False,
        ),
        (
            "ประกาศจากศูนย์ตรวจอากาศชายฝั่ง (CR)",
            "ศูนย์ควบคุมเรือชายฝั่ง (CR) ออกประกาศนี้",
            ["CR"],
            False,
        ),
        (
            "ประกาศจากศูนย์ตรวจอากาศชายฝั่ง (CR)",
            "ใช้ตามประกาศของศูนย์ตรวจอากาศชายฝั่ง (CR)",
            ["CR"],
            True,
        ),
        (
            "ศูนย์ควบคุมการบินในประเทศ (ABC) กำหนดแนวทางนี้",
            "สถาบันการบินในประเทศ (ABC) กำหนดแนวทางนี้",
            ["ABC"],
            False,
        ),
        (
            "During startup, activate the Blue Relay (BR).",
            "Activate Blue Relay (BR) during startup.",
            ["Blue Relay", "BR"],
            True,
        ),
        (
            "During startup, activate the Blue Relay (BR).",
            "During startup, activate Blue Relay (BR).",
            ["Blue Relay", "BR"],
            True,
        ),
        (
            "During startup, activate the Blue Relay (BR).",
            "Activate Blue Relay (BR) during startup.",
            ["BR"],
            True,
        ),
        (
            "During startup, activate the Blue Relay (BR).",
            "Fake Blue Relay (BR) during startup.",
            ["BR"],
            False,
        ),
        # P2 spaced Thai organization names must match symmetrically while wrong orgs still fail closed
        (
            "ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน",
            "ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน",
            ["CR"],
            True,
        ),
        (
            "รายงานประจำปี ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่ทุกเดือน",
            "ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่ทุกเดือน",
            ["CR"],
            True,
        ),
        (
            "ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน",
            "ใช้ตามประกาศของ ศูนย์ตรวจอากาศ ภาคเหนือ (CR)",
            ["CR"],
            True,
        ),
        (
            "ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน",
            "ศูนย์ควบคุมเรือ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน",
            ["CR"],
            False,
        ),
        (
            "ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน",
            "ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน",
            ["CR"],
            False,
        ),
        (
            "ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน",
            "ศูนย์ควบคุมเรือ ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน",
            ["CR"],
            False,
        ),
    ],
)
async def test_inline_acronym_pair_binding_thai_gloss_and_word_order_boundary(
    monkeypatch, source, claim, mentions, should_pass,
):
    """Verify (name, acronym) pair binding, invented Thai expansion blocking, and cited-definition word-order boundaries."""
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "absence_claims": [],
                            "supported": [True],
                            "field_support": {"cond": [1]},
                            "query_satisfied": True,
                            "scope_complete": True,
                            "entities_complete": [True],
                            "entity_mentions": [mentions],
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


@pytest.mark.asyncio
async def test_invented_acronym_expansion_is_blocked_even_with_literal_quotes_and_disabled_review(monkeypatch):
    """Invented or mismatched acronym pairs fail closed and acronym-only survives under literal-quote + disabled review."""
    from types import SimpleNamespace

    source = "ค่ามาตรฐานใช้เฉพาะเมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%"
    p = _planned_with_fields(source, "Conditions?", (RequestedField("cond", "Applicable condition", True),))
    real_settings = lean.get_settings()
    monkeypatch.setattr(
        lean,
        "get_settings",
        lambda: SimpleNamespace(
            rag_lean_semantic_review=False,
            rag_lean_max_claims=real_settings.rag_lean_max_claims,
            ollama_num_ctx=real_settings.ollama_num_ctx,
        ),
    )
    invented_draft = json.dumps(
        {
            "evidence": [{"source": 1, "quote": source}],
            "claims": [{"text": "This standard applies when Space of Cameras (SoC) is between 40% and 60%.", "evidence": [1], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    res_invented = await lean.finalize_lean_response(invented_draft, p)
    assert res_invented.answer is None and res_invented.rejection_reason == "lean_unsupported_entity"

    mismatch_source = "Access policy covers Cedar Archive (CA) and Moss Library (ML)."
    p_mismatch = _planned_with_fields(mismatch_source, "Coverage?", (RequestedField("cond", "Coverage", True),))
    mismatch_draft = json.dumps(
        {
            "evidence": [{"source": 1, "quote": mismatch_source}],
            "claims": [{"text": "Cedar Archive (ML) is covered by the access policy.", "evidence": [1], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    res_mismatch = await lean.finalize_lean_response(mismatch_draft, p_mismatch)
    assert res_mismatch.answer is None and res_mismatch.rejection_reason == "lean_unsupported_entity"

    thai_suffix_source = "ประกาศจากศูนย์ตรวจอากาศชายฝั่ง (CR)"
    p_thai_suffix = _planned_with_fields(thai_suffix_source, "ใครออกประกาศ?", (RequestedField("org", "หน่วยงาน", True),))
    thai_suffix_draft = json.dumps(
        {
            "evidence": [{"source": 1, "quote": thai_suffix_source}],
            "claims": [{"text": "ศูนย์ควบคุมเรือชายฝั่ง (CR) ออกประกาศนี้", "evidence": [1], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    res_thai_suffix = await lean.finalize_lean_response(thai_suffix_draft, p_thai_suffix)
    assert res_thai_suffix.answer is None and res_thai_suffix.rejection_reason == "lean_unsupported_entity"

    spaced_thai_source = "ศูนย์ตรวจอากาศ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน"
    p_spaced_thai = _planned_with_fields(spaced_thai_source, "หน่วยงานใดเผยแพร่รายงาน?", (RequestedField("org", "หน่วยงาน", True),))
    spaced_ok_draft = json.dumps(
        {
            "evidence": [{"source": 1, "quote": spaced_thai_source}],
            "claims": [{"text": spaced_thai_source, "evidence": [1], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    res_spaced_ok = await lean.finalize_lean_response(spaced_ok_draft, p_spaced_thai)
    assert res_spaced_ok.answer is not None and res_spaced_ok.rejection_reason is None

    spaced_wrong_draft = json.dumps(
        {
            "evidence": [{"source": 1, "quote": spaced_thai_source}],
            "claims": [{"text": "ศูนย์ควบคุมเรือ ภาคเหนือ (CR) เผยแพร่รายงานทุกเดือน", "evidence": [1], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    res_spaced_wrong = await lean.finalize_lean_response(spaced_wrong_draft, p_spaced_thai)
    assert res_spaced_wrong.answer is None and res_spaced_wrong.rejection_reason == "lean_unsupported_entity"

    acronym_draft = json.dumps(
        {
            "evidence": [{"source": 1, "quote": source}],
            "claims": [{"text": "This standard applies when SoC is between 40% and 60%.", "evidence": [1], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    res_acronym = await lean.finalize_lean_response(acronym_draft, p)
    assert res_acronym.answer is not None and res_acronym.rejection_reason is None


def test_prompts_preserve_broad_criteria_conditions_and_independent_entity_mentions():
    assert "criteria, rules, requirements" in lean._GENERATION_PROMPT
    assert "applicability condition, qualifying threshold, derating/fallback limit, and exception" in lean._GENERATION_PROMPT
    assert "keep the bare abbreviation alone" in lean._GENERATION_PROMPT
    assert "focused solely on the requested value" in planner._PROMPT
    assert "criteria, requirements, rules, standards, or guidelines" in planner._PROMPT
    assert 'do NOT invent a separate required "applicable_conditions" field' in planner._PROMPT
    assert "Whether using a separate conditions field OR a combined value-and-conditions/criteria field" in planner._PROMPT
    assert "exceptions or fallback rules when conditions are not met" in planner._PROMPT
    assert "scoped factual extractions (intent=fact_qa, operation=extract), never" in planner._PROMPT
    assert "(not differing source language)" in lean._GENERATION_PROMPT


@pytest.mark.asyncio
async def test_numeric_percentages_in_entity_repair_filter_to_empty_instead_of_system_error(monkeypatch):
    """Bare percentages/numbers and standard measurement units filter cleanly into ignored[] without triggering SYSTEM_ERROR."""
    from app.services.lean_verification import is_generic_noun_entity

    assert is_generic_noun_entity("100%")
    assert is_generic_noun_entity("%")
    assert is_generic_noun_entity("40.5%")
    assert is_generic_noun_entity("องศาเซลเซียส")
    assert is_generic_noun_entity("ชั่วโมง")
    assert is_generic_noun_entity("celsius")
    assert is_generic_noun_entity("degrees Celsius")
    assert is_generic_noun_entity("10 to 14 degrees Celsius")
    assert is_generic_noun_entity("voltage")
    assert is_generic_noun_entity("temperature")
    assert not is_generic_noun_entity("catalytic cooling")
    assert not is_generic_noun_entity("HarborRack T9")

    source = "หากเก็บประจุเต็ม 100% เกิน 72 ชั่วโมง ต้องลดอุณหภูมิเหลือ 10 ถึง 14 องศาเซลเซียส"
    claim = "เมื่อเก็บที่ประจุเต็ม 100% นานกว่า 72 ชั่วโมง ให้ลดอุณหภูมิเหลือ 10 ถึง 14 องศาเซลเซียส"
    p = _planned_with_fields(source, "เงื่อนไขการจัดเก็บ", (RequestedField("conditions", "เงื่อนไข", True),))
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        required = set(body["format"].get("required", []))
        if "supported" in required:
            assert "literally spelled inside draft.claims[i].text" in body["messages"][0]["content"]
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "absence_claims": [],
                                "supported": [True],
                                "field_support": {"conditions": [1]},
                                "query_satisfied": True,
                                "scope_complete": True,
                                "entities_complete": [True],
                                "entity_mentions": [["OutsideSubjectEntity"]],
                                "auxiliary_claims": [],
                                "auxiliary_drops": [],
                            }
                        )
                    }
                },
            )
        assert "its array MUST be []" in body["messages"][0]["content"]
        return httpx.Response(200, json={"message": {"content": json.dumps({"entity_mentions": [["100%", "72", "10", "14"]]})}})

    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs))
    trace: dict = {}
    res = await lean.finalize_lean_response(_draft_json([claim]), p, trace=trace)
    assert res.answer is not None and res.rejection_reason is None
    assert trace["lean_entity_mention_repair"]["status"] == "extracted"
    assert trace["lean_entity_audit"][0]["mentions"] == []
    assert trace["lean_entity_audit"][0]["ignored_mentions"] == ["OutsideSubjectEntity", "100%", "72", "10", "14"]


@pytest.mark.asyncio
async def test_percent_prefixed_acronym_normalizes_to_acronym_while_fake_acronym_fails_closed(monkeypatch):
    """Leading percentage prefixes on acronyms ('100% SoC' -> 'SoC') verify independently while fabricated acronyms still fail."""
    thai_src = "หากเก็บประจุเต็ม 100% เกิน 72 ชั่วโมง ต้องลดอุณหภูมิเหลือ 10 องศาเซลเซียส; ค่ามาตรฐานใช้กับระดับประจุ (SoC)"
    claim_ok = "If storage at 100% SoC exceeds 72 hours, reduce temperature to 10 degrees Celsius."
    p = _planned_with_fields(thai_src, "What rule applies?", (RequestedField("cond", "Rule", True),))
    real_async_client = httpx.AsyncClient

    def handler_ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "absence_claims": [],
                            "supported": [True],
                            "field_support": {"cond": [1]},
                            "query_satisfied": True,
                            "scope_complete": True,
                            "entities_complete": [True],
                            "entity_mentions": [["100% SoC", "10 degrees Celsius"]],
                            "auxiliary_claims": [],
                            "auxiliary_drops": [],
                        }
                    )
                }
            },
        )

    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler_ok), **kwargs))
    trace_ok: dict = {}
    res_ok = await lean.finalize_lean_response(_draft_json([claim_ok]), p, trace=trace_ok)
    assert res_ok.answer is not None and res_ok.rejection_reason is None
    assert trace_ok["lean_entity_audit"][0]["mentions"] == ["SoC"]

    claim_fake = "If storage at 100% XYZ exceeds 72 hours, reduce temperature."
    def handler_fake(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "absence_claims": [],
                            "supported": [True],
                            "field_support": {"cond": [1]},
                            "query_satisfied": True,
                            "scope_complete": True,
                            "entities_complete": [True],
                            "entity_mentions": [["100% XYZ"]],
                            "auxiliary_claims": [],
                            "auxiliary_drops": [],
                        }
                    )
                }
            },
        )

    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler_fake), **kwargs))
    res_fake = await lean.finalize_lean_response(_draft_json([claim_fake]), p)
    assert res_fake.answer is None and res_fake.rejection_reason == "lean_claim_unsupported"


@pytest.mark.asyncio
async def test_generation_language_mismatch_bounded_retry_via_mock_transport(monkeypatch):
    """Cross-lingual prose mismatch triggers one bounded language regeneration retry while foreign proper names inside valid prose do not."""
    from tests.test_lean_generation_retry import _mock_generation_transport

    thai_src = "ข้อกำหนดคลังจัดเก็บ อุณหภูมิมาตรฐานคือ 18 ถึง 22 องศาเซลเซียส เมื่อค่าแรงดันสำรอง (BR) คงที่"
    p_en = _planned_with_fields(
        thai_src,
        "What is the standard storage temperature?",
        (RequestedField("temperature", "Standard storage temperature", True),),
    )
    thai_draft = json.dumps(
        {
            "claims": [{"text": "อุณหภูมิมาตรฐานในการเก็บรักษาคือ 18 ถึง 22 องศาเซลเซียส เมื่อค่าแรงดันสำรอง (BR) คงที่", "spans": ["s1.b1"], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    english_draft = json.dumps(
        {
            "claims": [{"text": "The standard storage temperature is 18 to 22 degrees Celsius when BR is stable.", "spans": ["s1.b1"], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    calls = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": thai_draft}, "done_reason": "stop"},
            {"message": {"content": english_draft}, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await lean.generate_lean_response(p_en, trace=trace)
    assert json.loads(raw)["claims"][0]["text"] == "The standard storage temperature is 18 to 22 degrees Celsius when BR is stable."
    assert len(calls) == 2
    assert trace["lean_generation_retry"] == {"attempted": True, "reason": "language_mismatch"}
    assert trace["lean_retry"] == {"attempts": 1, "reason": "language_mismatch", "recovered": True}
    assert "strictly in English prose" in calls[1]["messages"][-1]["content"]
    assert "For 'BR': use ONLY the bare acronym itself" in calls[1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_generation_valid_english_claim_naming_thai_org_makes_single_call(monkeypatch):
    """Negative check against over-triggering: valid English prose naming a Thai organization makes only 1 call."""
    from tests.test_lean_generation_retry import _mock_generation_transport

    org_src = "ประกาศจาก ศูนย์ตรวจอากาศชายฝั่ง (CR) กำหนดความสูงไว้ที่ 5 เมตร"
    p_org = _planned_with_fields(
        org_src,
        "What height does the coastal center require?",
        (RequestedField("height", "Required height", True),),
    )
    valid_mixed_draft = json.dumps(
        {
            "claims": [{"text": "The notice issued by ศูนย์ตรวจอากาศชายฝั่ง (CR) sets the height limit at 5 meters.", "spans": ["s1.b1"], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    calls_ok = _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": valid_mixed_draft}, "done_reason": "stop"}],
    )
    trace_ok: dict = {}
    raw_ok = await lean.generate_lean_response(p_org, trace=trace_ok)
    assert "ศูนย์ตรวจอากาศชายฝั่ง (CR)" in json.loads(raw_ok)["claims"][0]["text"]
    assert len(calls_ok) == 1
    assert trace_ok["lean_retry"]["attempts"] == 0


@pytest.mark.asyncio
async def test_generation_inline_acronym_expansion_bounded_retry_via_mock_transport(monkeypatch):
    """Translating a Thai phrase into English `Phrase (ACR)` triggers one bounded generation retry emitting bare `ACR`."""
    from tests.test_lean_generation_retry import _mock_generation_transport

    thai_src = "ค่ามาตรฐานใช้เมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%"
    p = _planned_with_fields(
        thai_src,
        "Under what conditions does the standard apply?",
        (RequestedField("applicable_conditions", "Conditions and limits", True),),
    )
    expanded_draft = json.dumps(
        {
            "claims": [{"text": "This standard applies when the State of Charge (SoC) is between 40% and 60%.", "spans": ["s1.b1"], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    bare_acronym_draft = json.dumps(
        {
            "claims": [{"text": "This standard applies when SoC is between 40% and 60%.", "spans": ["s1.b1"], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    calls = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": expanded_draft}, "done_reason": "stop"},
            {"message": {"content": bare_acronym_draft}, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    assert json.loads(raw)["claims"][0]["text"] == "This standard applies when SoC is between 40% and 60%."
    assert len(calls) == 2
    assert trace["lean_generation_retry"] == {"attempted": True, "reason": "inline_acronym_expansion"}
    assert trace["lean_retry"] == {"attempts": 1, "reason": "inline_acronym_expansion", "recovered": True}
    assert "'State of Charge (SoC)' -> 'SoC'" in calls[1]["messages"][-1]["content"]
    assert "strictly in English" in calls[1]["messages"][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("question", [
    "Under what conditions does the standard apply?",
    "At สถานีเมฆ, under what conditions does the standard apply?",
])
async def test_generation_language_mismatch_chained_with_inline_acronym_cleanup(monkeypatch, question):
    """If a language_mismatch retry translates a foreign acronym phrase into `Phrase (ACR)`, one bounded follow-up cleans it to `ACR`."""
    from tests.test_lean_generation_retry import _mock_generation_transport

    thai_src = "ค่ามาตรฐานใช้เมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%"
    p = _planned_with_fields(
        thai_src,
        question,
        (RequestedField("applicable_conditions", "Conditions and limits", True),),
    )
    p = replace(p, plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec, response_language="en")))
    thai_draft = json.dumps(
        {
            "claims": [{"text": "ค่ามาตรฐานใช้เมื่อระดับประจุคงเหลือ (SoC) อยู่ระหว่าง 40% ถึง 60%", "spans": ["s1.b1"], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    en_expanded_draft = json.dumps(
        {
            "claims": [{"text": "This standard applies when the remaining state of charge (SoC) is between 40% and 60%.", "spans": ["s1.b1"], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    en_clean_draft = json.dumps(
        {
            "claims": [{"text": "This standard applies when SoC is between 40% and 60%.", "spans": ["s1.b1"], "entities": []}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    calls = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": thai_draft}, "done_reason": "stop"},
            {"message": {"content": en_expanded_draft}, "done_reason": "stop"},
            {"message": {"content": en_clean_draft}, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    assert json.loads(raw)["claims"][0]["text"] == "This standard applies when SoC is between 40% and 60%."
    assert len(calls) == 3
    assert trace["lean_retry"] == {"attempts": 2, "reason": "inline_acronym_expansion", "recovered": True}
    assert "state of charge (SoC)" in calls[2]["messages"][-1]["content"]
    assert "strictly in English" in calls[2]["messages"][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("question,correct,other,language", [
    ("ที่ Willow Station ต้องล็อกอะไรบ้าง", "ต้องล็อกลิ้นชักด้านซ้าย", "The left drawer must be locked.", "Thai"),
    ("What must be locked at สถานีเมฆ?", "The left drawer must be locked.", "ต้องล็อกลิ้นชักด้านซ้าย", "English"),
    ("Describe the rule in Thai.", "ต้องล็อกลิ้นชักด้านซ้าย", "The left drawer must be locked.", "Thai"),
    ("ช่วยตอบเป็นภาษาอังกฤษ", "The left drawer must be locked.", "ต้องล็อกลิ้นชักด้านซ้าย", "English"),
])
@pytest.mark.parametrize("attempt", ["correct_first", "correct_after_retry", "still_wrong"])
async def test_generation_uses_question_prose_with_foreign_name(monkeypatch, question, correct, other, language, attempt):
    from tests.test_lean_generation_retry import _mock_generation_transport

    p = _planned_with_fields(correct, question, (RequestedField("rule", "Locking rule", True),))
    # A planner rewrite may use the source language; the user sets the reply language.
    spec = replace(p.plan.answer_spec, response_language={"English": "en", "Thai": "th"}[language])
    p = replace(p, plan=replace(p.plan, standalone_query=other, answer_spec=spec))
    answers = {"correct_first": [correct], "correct_after_retry": [other, correct], "still_wrong": [other, other]}
    responses = []
    for text in answers[attempt]:
        draft = {"claims": [{"text": text, "spans": ["s1.b1"], "entities": []}], "status": "answered", "missing_fields": []}
        responses.append({"message": {"content": json.dumps(draft, ensure_ascii=False)}, "done_reason": "stop"})
    calls = _mock_generation_transport(monkeypatch, responses)
    trace = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    assert f"The requested response language is {language}" in calls[0]["messages"][0]["content"]
    assert trace["lean_language_source"] == "planner"
    assert len(calls) == len(answers[attempt])
    if len(calls) == 2:
        assert f"strictly in {language}" in calls[1]["messages"][-1]["content"]
    assert trace["lean_retry"]["recovered"] == (attempt == "correct_after_retry")
    if attempt == "still_wrong":
        assert raw == "" and trace["lean_error_code"] == "lean_generation_language_mismatch"
    else:
        assert json.loads(raw)["claims"][0]["text"] == correct


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["Will", "Will Rowan"])
@pytest.mark.parametrize("body", [
    "ต้องปิด valve ทุกครั้งไหม?",
    "ควรตรวจ pump ก่อนใช้ไหม?",
    "ต้องตรวจ pump ก่อนใช้ไหม?",
])
async def test_ambiguous_modified_loanword_keeps_first_thai_answer(monkeypatch, name, body):
    from tests.test_lean_generation_retry import _mock_generation_transport

    answer = "ต้องตรวจอุปกรณ์ก่อนใช้งานทุกครั้ง"
    question = f"{name} {body}"
    planned = _planned_with_fields(answer, question, (RequestedField("rule", "Equipment rule", True),))
    draft = {"claims": [{"text": answer, "spans": ["s1.b1"], "entities": []}], "status": "answered", "missing_fields": []}
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(draft, ensure_ascii=False)}, "done_reason": "stop"}
    ])
    trace = {}
    raw = await lean.generate_lean_response(planned, trace=trace)
    assert len(calls) == 1 and trace["lean_retry"]["attempts"] == 0
    assert trace["lean_language_source"] == "skipped"
    assert json.loads(raw)["claims"][0]["text"] == answer


@pytest.mark.parametrize("question,code,expected", [
    ("Which drawer?", None, "English"),
    ("ลิ้นชักไหน", None, "Thai"),
    ("Which drawer at สถานีเมฆ?", None, None),
    ("123", None, None),
    ("Please answer in another language.", "und", None),
])
def test_response_language_without_a_supported_planner_decision(question, code, expected):
    spec = AnswerSpecification(answer_shape=AnswerShape.SCALAR, response_language=code)
    assert lean._response_language(question, spec) == (expected, "legacy_script" if expected else "skipped")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,wrong_language",
    [
        ("What must be locked?", "ต้องล็อกลิ้นชักด้านซ้ายทุกครั้ง"),
        ("ต้องล็อกอะไรบ้าง", "The left drawer must be locked."),
    ],
)
async def test_persistent_language_mismatch_exhausts_retry(monkeypatch, query, wrong_language):
    from app.services.answer_outcome import retry_metadata
    from tests.test_lean_generation_retry import _mock_generation_transport

    p = _planned_with_fields(wrong_language, query, (RequestedField("rule", "Locking rule", True),))
    draft = json.dumps({
        "status": "answered",
        "claims": [{"text": wrong_language, "spans": ["s1.b1"], "entities": []}],
        "missing_fields": [],
    }, ensure_ascii=False)
    response = {"message": {"content": draft}, "done_reason": "stop"}
    calls = _mock_generation_transport(monkeypatch, [response, response])
    trace = {}
    assert await lean.generate_lean_response(p, trace=trace) == ""
    assert len(calls) == 2
    assert trace["lean_retry"] == {"reason": "language_mismatch", "attempts": 1, "recovered": False}
    assert trace["lean_language_source"] == "legacy_script"
    metadata = retry_metadata(trace)
    assert metadata["recovered_attempts"] == 0
    assert metadata["final_error_code"] == "lean_generation_language_mismatch"


@pytest.mark.asyncio
async def test_cross_lingual_reviewed_lowercase_noun_phrase_vs_english_source_control(monkeypatch):
    """Reviewer-extracted lowercase translated English nouns pass only after cross-lingual Thai review, never on English sources or authored entities."""
    thai_src = "ต้องปิดสวิตช์แยกวงจรหลักเมื่อใช้งาน"
    claim_en = "The main power switch must be turned off during operation."
    p_th = _planned_with_fields(thai_src, "What switch rule applies?", (RequestedField("rule", "Switch rule", True),))
    real_async_client = httpx.AsyncClient

    def handler_th(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "absence_claims": [],
                            "supported": [True],
                            "field_support": {"rule": [1]},
                            "query_satisfied": True,
                            "scope_complete": True,
                            "entities_complete": [True],
                            "entity_mentions": [["main power switch"]],
                            "auxiliary_claims": [],
                            "auxiliary_drops": [],
                        }
                    )
                }
            },
        )

    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler_th), **kwargs))
    res_ok = await lean.finalize_lean_response(_draft_json([claim_en]), p_th)
    assert res_ok.answer is not None and res_ok.rejection_reason is None

    # Negative 1: generator-authored lowercase entity in claims[].entities still fails closed on Thai source.
    authored_draft = json.dumps(
        {
            "evidence": [{"source": 1, "span_id": "s1.b1"}],
            "claims": [{"text": claim_en, "evidence": [1], "entities": ["main power switch"]}],
            "status": "answered",
            "missing_fields": [],
        },
        ensure_ascii=False,
    )
    res_authored = await lean.finalize_lean_response(authored_draft, p_th)
    assert res_authored.answer is None and res_authored.rejection_reason == "lean_unsupported_entity"

    # Negative 2: same-language English source MUST still reject ungrounded lowercase phrase ("catalytic switch").
    en_src = "The magnetic switch must be turned off during operation."
    p_en = _planned_with_fields(en_src, "What switch rule applies?", (RequestedField("rule", "Switch rule", True),))
    claim_fake = "The catalytic switch must be turned off during operation."
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "message": {
                            "content": json.dumps(
                                {
                                    "absence_claims": [],
                                    "supported": [True],
                                    "field_support": {"rule": [1]},
                                    "query_satisfied": True,
                                    "scope_complete": True,
                                    "entities_complete": [True],
                                    "entity_mentions": [["catalytic switch"]],
                                    "auxiliary_claims": [],
                                    "auxiliary_drops": [],
                                }
                            )
                        }
                    },
                )
            ),
            **kwargs,
        ),
    )
    res_en_fail = await lean.finalize_lean_response(_draft_json([claim_fake]), p_en)
    assert res_en_fail.answer is None and res_en_fail.rejection_reason == "lean_claim_unsupported"
