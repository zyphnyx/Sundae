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
    assert "focused solely on the requested value" in planner._PROMPT
    assert "criteria, requirements, rules, standards, or guidelines" in planner._PROMPT
    assert 'do NOT invent a separate required "applicable_conditions" field' in planner._PROMPT
    assert "exceptions or fallback rules when conditions are not met" in planner._PROMPT
