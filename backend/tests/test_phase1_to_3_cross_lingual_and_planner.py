"""Synthetic unit and E2E tests for Phases 1-3:
1. SEMANTIC_PLANNER_CONSTRAINT_REPAIR_BENIGN_DRIFT
2. CROSS_LINGUAL_TH_ON_EN_ENTITY_AND_NUMBER_VERIFICATION
3. LEAN_SELF_CONTAINED_LEAD_CLAIM_FOR_RELEVANCY
"""
from __future__ import annotations

from dataclasses import replace
import json

import httpx
import pytest

from app.services import lean_answer as lean
from app.services import semantic_query_planner as planner
from app.services.answer_outcome import AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.grounded_answer import finalize_response_for_path
from app.services.lean_verification import english_word_numbers
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_semantic_query_planner import (
    READY_DOCUMENT,
    _planner_settings,
    _planner_wire_payload,
)


def _mock_planner_transport(monkeypatch, responses: list[dict]):
    requests: list[dict] = []
    remaining = list(responses)

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=remaining.pop(0))

    transport = httpx.MockTransport(respond)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(planner, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(
        planner.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=transport, **kwargs),
    )
    return requests


@pytest.mark.asyncio
async def test_constraint_repair_tolerates_confidence_and_whitespace_drift(monkeypatch) -> None:
    partial = {
        "kind": "period",
        "key": "season",
        "value": "",
        "description": "operating season",
        "excluded": False,
    }
    original = _planner_wire_payload(
        standalone_query="What is the winter turbine speed?",
        retrieval_query="winter  turbine speed",
        subject="Turbine-X",
        qualifiers=[partial],
        confidence=0.91,
    )
    repaired = _planner_wire_payload(
        standalone_query="What is the winter turbine speed?",
        retrieval_query="winter turbine speed",
        subject="Turbine-X",
        qualifiers=[{**partial, "value": "winter"}],
        confidence=0.96,
    )
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="What is the winter turbine speed?",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert [(q.key, q.value) for q in decision.qualifiers] == [("season", "winter")]
    # Preserves original confidence after validating benign drift.
    assert decision.confidence == pytest.approx(0.91)


@pytest.mark.asyncio
async def test_constraint_repair_still_blocks_semantic_field_or_handle_changes(monkeypatch) -> None:
    partial = {
        "kind": "period",
        "key": "season",
        "value": "",
        "description": "operating season",
        "excluded": False,
    }
    original = _planner_wire_payload(
        qualifiers=[partial],
        scope={"unit": "Turbine-X"},
    )
    repaired = _planner_wire_payload(
        qualifiers=[{**partial, "value": "winter"}],
        scope={"unit": "Turbine-Y"},
    )
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    with pytest.raises(planner.SemanticPlannerError, match="constraint_repair_changed_existing_data"):
        await planner.plan_semantic_query(
            user_query="What is the turbine speed?",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thai_phrase", "is_proper_noun"),
    [
        ("หม้อต้มแรงดันสูง", False),
        ("บริษัท อัลฟ่าเทค", True),
    ],
)
async def test_th_on_en_descriptive_phrase_accepted_while_proper_noun_fails_closed(
    monkeypatch, thai_phrase: str, is_proper_noun: bool
) -> None:
    source = "Steam Plant Guide\n\nA high-pressure boiler operates up to 180 bar."
    query = "หม้อต้มทำงานที่แรงดันสูงสุดเท่าไร"
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=(RequestedField("pressure", "Maximum pressure", True),),
        scope={},
        allow_partial=False,
        response_language="th",
    )
    p = replace(base, plan=replace(base.plan, standalone_query=query, answer_spec=spec))
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": f"{thai_phrase} ทำงานได้ที่แรงดันสูงสุด 180 บาร์",
                "spans": ["s1.b1", "s1.b2"],
                "entities": [],
            }
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [[thai_phrase]],
        "field_support": {"pressure": [1]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)

    if is_proper_noun:
        assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
        assert out.rejection_reason == "lean_claim_unsupported"
    else:
        assert out.outcome == AnswerOutcome.ANSWERED
        assert "180" in out.answer


def test_english_word_numbers_parses_hyphenated_compounds() -> None:
    assert english_word_numbers("twenty-four hours and thirty-five days") == {"24", "35"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "claim_text", "should_pass"),
    [
        (
            "Schedule Policy\n\nThis standard takes effect in 2024.",
            "มาตรฐานนี้มีผลบังคับใช้ในปี พ.ศ. 2567",
            True,
        ),
        (
            "Inspection Protocol\n\nOperators must verify stage second pressure seals.",
            "ผู้ปฏิบัติงานต้องตรวจซีลแรงดันในขั้นที่ 2",
            True,
        ),
        (
            "Inspection Protocol\n\nOperators must verify stage second pressure seals.",
            "ผู้ปฏิบัติงานต้องตรวจซีลแรงดันในขั้นที่ 3",
            False,
        ),
    ],
)
async def test_th_on_en_be_calendar_and_ordinal_numbers_e2e(
    monkeypatch, source: str, claim_text: str, should_pass: bool
) -> None:
    query = "ข้อกำหนดมีผลเมื่อไรหรือขั้นที่เท่าไร"
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=(RequestedField("rule", "Applicable rule", True),),
        scope={},
        allow_partial=False,
        response_language="th",
    )
    p = replace(base, plan=replace(base.plan, standalone_query=query, answer_spec=spec))
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": claim_text, "spans": ["s1.b1", "s1.b2"], "entities": []}],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [[]],
        "field_support": {"rule": [1]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)

    if should_pass:
        assert out.outcome == AnswerOutcome.ANSWERED
    else:
        assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
        assert out.rejection_reason == "lean_unsupported_number"


def test_generation_prompt_requests_self_contained_claims() -> None:
    p = planned("Pump-3 flow rate is 40 liters per minute.", query="What is Pump-3 flow rate?")
    prompt = lean._generation_prompt(p)
    assert "self-contained statement" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "claim_text", "mention", "should_pass"),
    [
        (
            "Dockyard Handbook\n\nSeal pressure checks run every 12 hours.",
            "ตามคู่มือท่าเรือปลอม ต้องตรวจวัดแรงดันซีลทุก 12 ชั่วโมง",
            "ตามคู่มือท่าเรือปลอม",
            False,
        ),
        (
            "Greenhouse Protocol\n\nHumidity vents open at 75% relative humidity.",
            "ภายใต้ระเบียบเรือนเพาะชำสมมติ ช่องระบายความชื้นจะเปิดที่ 75%",
            "ภายใต้ระเบียบเรือนเพาะชำสมมติ",
            False,
        ),
        (
            "Greenhouse Protocol\n\nOperators must complete pressure inspection before opening valves.",
            "ผู้ปฏิบัติงานต้องทำขั้นตอนการตรวจวัดความดันก่อนเปิดวาล์ว",
            "ขั้นตอนการตรวจวัดความดัน",
            True,
        ),
    ],
)
async def test_th_on_en_framed_invented_doc_bypass_is_blocked(
    monkeypatch, source: str, claim_text: str, mention: str, should_pass: bool
) -> None:
    query = "ข้อกำหนดที่ระบุคืออะไร"
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=(RequestedField("rule", "Applicable rule", True),),
        scope={},
        allow_partial=False,
        response_language="th",
    )
    p = replace(base, plan=replace(base.plan, standalone_query=query, answer_spec=spec))
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": claim_text, "spans": ["s1.b1", "s1.b2"], "entities": []}],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [[mention]],
        "field_support": {"rule": [1]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)

    if should_pass:
        assert out.outcome == AnswerOutcome.ANSWERED
    else:
        assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
        assert out.rejection_reason == "lean_claim_unsupported"
