"""Synthetic bilingual (EN/TH) tests for Commit 27: graceful PARTIAL delivery, caps, and plural pruning.

Failure classes covered (no evaluation data):
1. ALL_OR_NOTHING_MULTI_FIELD_WIPE (allow_partial=True delivers verified fields with limitation_notice naming missing required fields; 0 fields or strict contracts still fail closed).
2. PLANNER_FIELD_AND_CLAIM_CEILING (MAX_REQUESTED_FIELDS=12; rag_lean_max_claims default 18; _answer_spec_from_decision default allow_partial policy).
3. AUXILIARY_OVER_PRUNING_ON_PLURAL_COLLECTIONS (plural RECORDS keeps verified unmapped items when auxiliary_claims=[], while explicit auxiliary_claims=[4] still prunes).
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.core.config import Settings
from app.services import semantic_query_planner as planner
from app.services.answer_outcome import AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.grounded_answer import finalize_response_for_path
from app.services.query_orchestrator import _semantic_answer_spec
from app.services.semantic_query_planner import (
    MAX_REQUESTED_FIELDS,
    PlannedField,
    SemanticDecision,
    parse_semantic_decision,
)
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,query,fields,claims,field_support,expected_answer_part,expected_missing_label",
    [
        (
            "Solar Pump X1 has a flow rate of 40 L/min and operates at 24V DC.",
            "What are the flow rate, voltage, and warranty period of Solar Pump X1?",
            (
                RequestedField("flow_rate", "Flow rate", True),
                RequestedField("voltage", "Operating voltage", True),
                RequestedField("warranty", "Warranty period", True),
            ),
            [
                {"text": "Solar Pump X1 has a flow rate of 40 L/min.", "spans": ["s1.b1"], "entities": ["Solar Pump X1"]},
                {"text": "Solar Pump X1 operates at 24V DC.", "spans": ["s1.b1"], "entities": ["Solar Pump X1"]},
            ],
            {"flow_rate": [1], "voltage": [2], "warranty": []},
            "40 L/min",
            "Warranty period",
        ),
        (
            "ปั๊มน้ำโซลาร์ X1 มีอัตราการไหล 40 ลิตรต่อนาที และใช้แรงดันไฟฟ้า 24V DC",
            "ปั๊มน้ำโซลาร์ X1 มีอัตราการไหล แรงดันไฟฟ้า และระยะเวลารับประกันเท่าใด",
            (
                RequestedField("flow_rate", "อัตราการไหล", True),
                RequestedField("voltage", "แรงดันไฟฟ้า", True),
                RequestedField("warranty", "ระยะเวลารับประกัน", True),
            ),
            [
                {"text": "ปั๊มน้ำโซลาร์ X1 มีอัตราการไหล 40 ลิตรต่อนาที", "spans": ["s1.b1"], "entities": ["X1"]},
                {"text": "ปั๊มน้ำโซลาร์ X1 ใช้แรงดันไฟฟ้า 24V DC", "spans": ["s1.b1"], "entities": ["X1"]},
            ],
            {"flow_rate": [1], "voltage": [2], "warranty": []},
            "40 ลิตรต่อนาที",
            "ระยะเวลารับประกัน",
        ),
    ],
)
async def test_multi_field_partial_delivers_verified_subset_with_limitation_notice(
    monkeypatch,
    source,
    query,
    fields,
    claims,
    field_support,
    expected_answer_part,
    expected_missing_label,
):
    p = planned(source, query=query)
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORD,
                operation="extract",
                cardinality="one",
                allow_partial=True,
                requested_fields=fields,
            ),
        ),
    )
    payload = {"status": "answered", "missing_fields": [], "claims": claims}
    review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [[c["entities"][0]] if c["entities"] else [] for c in claims],
        "field_support": field_support,
        "auxiliary_claims": [],
    }
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(review, ensure_ascii=False)}, "done_reason": "stop"},
    ])
    trace: dict = {}
    result = await finalize_response_for_path(
        json.dumps(payload, ensure_ascii=False), p, generation_trace=trace,
    )
    assert len(calls) == 1
    assert result.outcome is AnswerOutcome.PARTIAL
    assert expected_answer_part in result.answer
    assert any(
        notice.code == "partial_answer_limitation" and expected_missing_label in notice.message
        for notice in result.system_notices
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("all_absence", [False, True])
async def test_multi_field_partial_still_fails_closed_when_zero_required_fields_matched(
    monkeypatch, all_absence,
):
    source = "The depot gate opens at 07:00."
    p = planned(source, query="What are the inspection fee and license number?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORD,
                operation="extract",
                cardinality="one",
                allow_partial=True,
                requested_fields=(
                    RequestedField("fee", "Inspection fee", True),
                    RequestedField("license", "License number", True),
                ),
            ),
        ),
    )
    claim_text = (
        "The documents do not state the inspection fee."
        if all_absence
        else "The depot gate opens at 07:00."
    )
    payload = {
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": claim_text, "spans": ["s1.b1"], "entities": []}],
    }
    if all_absence:
        # Pure absence phrase routes to REFUSED before review.
        calls = _mock_generation_transport(monkeypatch, [])
    else:
        calls = _mock_generation_transport(monkeypatch, [
            {"message": {"content": json.dumps({
                "absence_claims": [],
                "supported": [True],
                "entity_mentions": [[]],
                "field_support": {"fee": [], "license": []},
                "auxiliary_claims": [],
            })}, "done_reason": "stop"},
        ])
    result = await finalize_response_for_path(json.dumps(payload), p, generation_trace={})
    if all_absence:
        assert calls == []
        assert result.outcome is AnswerOutcome.REFUSED
    else:
        assert len(calls) == 1
        assert result.outcome is AnswerOutcome.INSUFFICIENT_EVIDENCE
        assert result.rejection_reason == "lean_query_unsatisfied"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape,operation,cardinality,allow_partial",
    [
        (AnswerShape.COMPARISON, "compare", "many", True),
        (AnswerShape.SCALAR, "count", "one", True),
        (AnswerShape.RECORDS, "extract", "all", True),
        (AnswerShape.RECORDS, "extract", "exact:2", True),
        (AnswerShape.RECORD, "extract", "one", False),
    ],
)
async def test_strict_contracts_remain_rejected_on_missing_required_field(
    monkeypatch, shape, operation, cardinality, allow_partial,
):
    source = "Cedar Pump operates at 10 bar."
    p = planned(source, query="Compare Cedar Pump and Harbor Pump pressure.")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=shape,
                operation=operation,
                cardinality=cardinality,
                allow_partial=allow_partial,
                requested_fields=(
                    RequestedField("cedar", "Cedar pressure", True),
                    RequestedField("harbor", "Harbor pressure", True),
                ),
            ),
        ),
    )
    payload = {
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": source, "spans": ["s1.b1"], "entities": ["Cedar Pump"]}],
    }
    review_payload = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Cedar Pump"]],
        "field_support": {"cedar": [1], "harbor": []},
        "auxiliary_claims": [],
    }
    if shape in {AnswerShape.RECORDS, AnswerShape.COMPARISON} or cardinality in {"many", "all"} or cardinality.startswith("exact:"):
        review_payload["collection_complete"] = False
    _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(review_payload)}, "done_reason": "stop"},
    ])
    result = await finalize_response_for_path(json.dumps(payload), p, generation_trace={})
    assert not result.outcome.answered
    assert result.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_aux", [(), (4,)])
async def test_plural_records_keeps_unmapped_verified_items_unless_explicitly_auxiliary(
    monkeypatch, explicit_aux,
):
    source = (
        "Checklist items:\n\n"
        "- Inspect intake valve.\n\n"
        "- Verify pressure gauge.\n\n"
        "- Flush filter housing.\n\n"
        "- Record meter reading."
    )
    p = planned(source, query="What inspection items are listed?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORDS,
                operation="extract",
                cardinality="many",
                allow_partial=True,
                requested_fields=(RequestedField("items", "Checklist items", True),),
            ),
        ),
    )
    claims = [
        {"text": "Inspect intake valve.", "spans": ["s1.b2"], "entities": []},
        {"text": "Verify pressure gauge.", "spans": ["s1.b3"], "entities": []},
        {"text": "Flush filter housing.", "spans": ["s1.b4"], "entities": []},
        {"text": "Record meter reading.", "spans": ["s1.b5"], "entities": []},
    ]
    _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps({
            "absence_claims": [],
            "supported": [True, True, True, True],
            "entity_mentions": [[], [], [], []],
            "field_support": {"items": [1, 2]},
            "auxiliary_claims": list(explicit_aux),
            "collection_complete": True,
        })}, "done_reason": "stop"},
    ])
    result = await finalize_response_for_path(
        json.dumps({"status": "answered", "missing_fields": [], "claims": claims}),
        p,
        generation_trace={},
    )
    assert result.outcome.answered
    assert "Inspect intake valve." in result.answer
    assert "Flush filter housing." in result.answer
    if explicit_aux:
        assert "Record meter reading." not in result.answer
    else:
        assert "Record meter reading." in result.answer


@pytest.mark.parametrize(
    "intent,operation,answer_shape,cardinality,query,field_count,expected_allow_partial",
    [
        ("fact_qa", "extract", "record", "one", "What are the voltage, flow, and warranty?", 3, True),
        ("fact_qa", "extract", "records", "many", "List the safety rules for the greenhouse.", 1, True),
        ("document_overview", "summarize", "summary", "many", "Summarize the greenhouse handbook.", 1, True),
        ("comparison", "compare", "comparison", "many", "Compare Unit A and Unit B.", 2, False),
        ("fact_qa", "count", "scalar", "one", "How many pumps are installed?", 1, False),
        ("fact_qa", "extract", "records", "all", "List all pumps.", 1, False),
        ("fact_qa", "extract", "records", "exact:2", "Name both pumps.", 1, False),
        ("fact_qa", "extract", "records", "many", "Quote the exact passage verbatim.", 1, False),
    ],
)
def test_answer_spec_from_decision_allow_partial_policy(
    intent, operation, answer_shape, cardinality, query, field_count, expected_allow_partial,
):
    fields = tuple(
        PlannedField(key=f"f{i}", description=f"Field {i}", required=True)
        for i in range(1, field_count + 1)
    )
    decision = SemanticDecision(
        intent=intent,
        operation=operation,
        answer_shape=answer_shape,
        cardinality=cardinality,
        evidence_domains=("document_content",),
        retrieval_query=query,
        standalone_query=query,
        subject="Unit",
        requested_fields=fields,
        scope={},
        qualifiers=(),
        relations=(),
        filters=(),
        document_ids=(),
        comparison_terms=("Unit A", "Unit B") if intent == "comparison" else (),
        clarification_reason=None,
        allow_partial=False,
        confidence=0.95,
    )
    spec = _semantic_answer_spec(decision)
    assert spec.allow_partial is expected_allow_partial


def test_planner_accepts_up_to_12_requested_fields_and_config_default_24_claims():
    assert MAX_REQUESTED_FIELDS == 12
    assert Settings().rag_lean_max_claims == 24
    raw_fields = [
        {"key": f"field_{i}", "description": f"Attribute {i}", "required": True}
        for i in range(1, 11)
    ]
    decision = parse_semantic_decision(
        {
            "intent": "fact_qa",
            "operation": "extract",
            "answer_shape": "records",
            "cardinality": "many",
            "evidence_domains": ["document_content"],
            "retrieval_query": "greenhouse specifications",
            "standalone_query": "What are all 10 specifications of the greenhouse?",
            "subject": "greenhouse",
            "requested_fields": raw_fields,
            "scope": {},
            "qualifiers": [],
            "relations": [],
            "filters": [],
            "document_reference": {"kind": "none", "text": None},
            "document_handles": [],
            "comparison_terms": [],
            "clarification_reason": None,
            "allow_partial": True,
            "confidence": 0.9,
        },
        user_query="What are all 10 specifications of the greenhouse?",
        authorized_documents=(),
        selected_document_ids=(),
    )
    assert len(decision.requested_fields) == 10


@pytest.mark.asyncio
async def test_partial_multi_field_prompts_include_independence_and_no_absence_prose_rules(monkeypatch):
    from app.services import lean_answer as lean

    p = planned(
        "Solar Pump X1 has a flow rate of 40 L/min.",
        query="What are the flow rate and warranty period of Solar Pump X1?",
    )
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORD,
                operation="extract",
                cardinality="many",
                allow_partial=True,
                requested_fields=(
                    RequestedField("flow_rate", "Flow rate", True),
                    RequestedField("warranty", "Warranty period", True),
                ),
            ),
        ),
    )
    gen_prompt = lean._generation_prompt(p)
    assert "put ONLY the proven factual claims in claims[]" in gen_prompt
    assert "NEVER add a 'not found'" in gen_prompt

    review_payload = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Solar Pump X1"]],
        "field_support": {"flow_rate": [1], "warranty": []},
        "auxiliary_claims": [],
    }
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(review_payload)}, "done_reason": "stop"},
    ])
    draft_json = json.dumps({
        "status": "partial",
        "missing_fields": ["warranty"],
        "claims": [{"text": "Solar Pump X1 has a flow rate of 40 L/min.", "spans": ["s1.b1"], "entities": ["Solar Pump X1"]}],
    })
    result = await finalize_response_for_path(draft_json, p, generation_trace={})
    assert len(calls) == 1
    assert "CRITICAL RULE FOR PARTIAL / MULTI-FIELD REQUESTS" in calls[0]["messages"][0]["content"]
    assert result.outcome is AnswerOutcome.PARTIAL

