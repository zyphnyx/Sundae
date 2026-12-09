"""Synthetic Argon-compliant E2E tests for LEAN_RETAINED_EXACT_AND_COMPARISON_BOUNDED_DELIVERY."""
from __future__ import annotations

from dataclasses import replace
import json

import httpx
import pytest

from app.services import lean_answer as lean
from app.services.answer_outcome import AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.grounded_answer import finalize_response_for_path
from app.utils.document_structure import build_locator_plan
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


@pytest.mark.asyncio
async def test_unlocated_exact_n_list_under_bounded_summary_delivers_partial_when_complete(
    monkeypatch,
) -> None:
    source = (
        "Pump Station Safety Checklist\n\n"
        "Inspect suction strainer differential pressure daily.\n\n"
        "Verify seal flush flow gauge before startup.\n\n"
        "Confirm bearing housing oil level reaches midpoint."
    )
    query = "List the 3 mandatory pre-start checks for the pump station."
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="list",
        cardinality="exact:3",
        requested_fields=(RequestedField("checks", "Pre-start checks", True),),
        scope={"subject": "pump station pre-start checks"},
        allow_partial=False,
        response_language="en",
    )
    p = replace(
        base,
        plan=replace(base.plan, standalone_query=query, answer_spec=spec),
        locator_plan=build_locator_plan(query),
        rag_result=replace(base.rag_result, coverage_mode="bounded_summary"),
    )
    assert not p.locator_plan.mentions

    draft_payload = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Suction strainer differential pressure must be inspected daily.", "spans": ["s1.b2"], "entities": []},
            {"text": "Seal flush flow gauge must be verified before startup.", "spans": ["s1.b3"], "entities": []},
            {"text": "Bearing housing oil level must reach midpoint.", "spans": ["s1.b4"], "entities": []},
        ],
    }
    review_payload = {
        "absence_claims": [],
        "supported": [True, True, True],
        "entity_mentions": [[], [], []],
        "collection_complete": True,
        "field_support": {"checks": [1, 2, 3]},
        "auxiliary_claims": [],
    }
    captured = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_payload)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review_payload)}, "done": True, "done_reason": "stop"},
        ],
    )

    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)

    assert len(captured) == 2
    assert out.outcome == AnswerOutcome.PARTIAL
    assert any(n.code == "partial_answer_limitation" for n in out.system_notices)
    assert "Suction strainer" in out.answer


@pytest.mark.asyncio
async def test_unlocated_exact_n_list_under_bounded_summary_still_rejects_when_incomplete(
    monkeypatch,
) -> None:
    source = (
        "Pump Station Safety Checklist\n\n"
        "Inspect suction strainer differential pressure daily.\n\n"
        "Verify seal flush flow gauge before startup."
    )
    query = "List the 3 mandatory pre-start checks for the pump station."
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="list",
        cardinality="exact:3",
        requested_fields=(RequestedField("checks", "Pre-start checks", True),),
        scope={"subject": "pump station pre-start checks"},
        allow_partial=False,
        response_language="en",
    )
    p = replace(
        base,
        plan=replace(base.plan, standalone_query=query, answer_spec=spec),
        locator_plan=build_locator_plan(query),
        rag_result=replace(base.rag_result, coverage_mode="bounded_summary"),
    )
    draft_payload = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Suction strainer differential pressure must be inspected daily.", "spans": ["s1.b2"], "entities": []},
            {"text": "Seal flush flow gauge must be verified before startup.", "spans": ["s1.b3"], "entities": []},
        ],
    }
    review_payload = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [[], []],
        "collection_complete": True,
        "field_support": {"checks": [1, 2]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(review_payload)}, "done": True, "done_reason": "stop"}],
    )

    res = await lean.finalize_lean_response(json.dumps(draft_payload), p, trace={})

    assert res.answer is None
    assert res.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
async def test_verified_comparison_under_bounded_summary_delivers_partial_while_drops_reject(
    monkeypatch,
) -> None:
    source = (
        "Valve Comparison Matrix\n\n"
        "Valve A operates at 18 bar standby pressure.\n\n"
        "Valve B operates at 24 bar standby pressure."
    )
    query = "Compare the standby operating pressure of Valve A and Valve B."
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        requested_fields=(
            RequestedField("valve_a_pressure", "Valve A standby pressure", True),
            RequestedField("valve_b_pressure", "Valve B standby pressure", True),
        ),
        scope={"subject": "Valve A vs Valve B standby pressure"},
        allow_partial=False,
        response_language="en",
    )
    p = replace(
        base,
        plan=replace(base.plan, standalone_query=query, answer_spec=spec),
        locator_plan=build_locator_plan(query),
        rag_result=replace(base.rag_result, coverage_mode="bounded_summary"),
    )
    draft_payload = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Valve A operates at 18 bar standby pressure.", "spans": ["s1.b2"], "entities": ["Valve A"]},
            {"text": "Valve B operates at 24 bar standby pressure.", "spans": ["s1.b3"], "entities": ["Valve B"]},
        ],
    }
    review_payload_ok = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["Valve A"], ["Valve B"]],
        "collection_complete": True,
        "field_support": {"valve_a_pressure": [1], "valve_b_pressure": [2]},
        "auxiliary_claims": [],
    }
    review_payload_incomplete = {
        "absence_claims": [],
        "supported": [True, False],
        "entity_mentions": [["Valve A"], ["Valve B"]],
        "collection_complete": False,
        "field_support": {"valve_a_pressure": [1], "valve_b_pressure": []},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_payload)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review_payload_ok)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review_payload_incomplete)}, "done": True, "done_reason": "stop"},
        ],
    )

    trace_ok: dict = {}
    raw_ok = await lean.generate_lean_response(p, trace=trace_ok)
    out_ok = await finalize_response_for_path(raw_ok, p, generation_trace=trace_ok)

    assert out_ok.outcome == AnswerOutcome.PARTIAL
    assert any(n.code == "partial_answer_limitation" for n in out_ok.system_notices)
    assert "Valve A" in out_ok.answer and "Valve B" in out_ok.answer

    res_fail = await lean.finalize_lean_response(json.dumps(draft_payload), p, trace={})

    assert res_fail.answer is None
    assert res_fail.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
async def test_verified_comparison_delivers_partial_when_extra_claim_dropped_but_required_fields_complete(
    monkeypatch,
) -> None:
    source = (
        "Valve Comparison Matrix\n\n"
        "Valve A operates at 18 bar standby pressure.\n\n"
        "Valve B operates at 24 bar standby pressure.\n\n"
        "Valve C note mentions optional coating."
    )
    query = "Compare the standby operating pressure of Valve A and Valve B."
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        requested_fields=(
            RequestedField("valve_a_pressure", "Valve A standby pressure", True),
            RequestedField("valve_b_pressure", "Valve B standby pressure", True),
        ),
        scope={"subject": "Valve A vs Valve B standby pressure"},
        allow_partial=False,
        response_language="en",
    )
    p = replace(
        base,
        plan=replace(base.plan, standalone_query=query, answer_spec=spec),
        locator_plan=build_locator_plan(query),
        rag_result=replace(base.rag_result, coverage_mode="complete"),
    )
    draft_payload = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Valve A operates at 18 bar standby pressure.", "spans": ["s1.b2"], "entities": ["Valve A"]},
            {"text": "Valve B operates at 24 bar standby pressure.", "spans": ["s1.b3"], "entities": ["Valve B"]},
            {"text": "Valve C uses an extra backup spring.", "spans": ["s1.b4"], "entities": ["Valve C"]},
        ],
    }
    review_payload = {
        "absence_claims": [],
        "supported": [True, True, False],
        "entity_mentions": [["Valve A"], ["Valve B"], ["Valve C"]],
        "collection_complete": True,
        "field_support": {"valve_a_pressure": [1], "valve_b_pressure": [2]},
        "auxiliary_claims": [],
    }
    captured = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_payload)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review_payload)}, "done": True, "done_reason": "stop"},
        ],
    )

    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)

    assert len(captured) == 2
    assert out.outcome == AnswerOutcome.PARTIAL
    assert any(n.code == "partial_answer_limitation" for n in out.system_notices)
    assert "Valve A" in out.answer and "Valve B" in out.answer


@pytest.mark.asyncio
async def test_verified_comparison_still_rejects_when_drop_breaks_required_field_coverage(
    monkeypatch,
) -> None:
    source = (
        "Valve Comparison Matrix\n\n"
        "Valve A operates at 18 bar standby pressure.\n\n"
        "Valve B operates at 24 bar standby pressure."
    )
    query = "Compare the standby operating pressure of Valve A and Valve B."
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        requested_fields=(
            RequestedField("valve_a_pressure", "Valve A standby pressure", True),
            RequestedField("valve_b_pressure", "Valve B standby pressure", True),
        ),
        scope={"subject": "Valve A vs Valve B standby pressure"},
        allow_partial=False,
        response_language="en",
    )
    p = replace(
        base,
        plan=replace(base.plan, standalone_query=query, answer_spec=spec),
        locator_plan=build_locator_plan(query),
        rag_result=replace(base.rag_result, coverage_mode="complete"),
    )
    draft_payload = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Valve A operates at 18 bar standby pressure.", "spans": ["s1.b2"], "entities": ["Valve A"]},
            {"text": "Valve B operates at 24 bar standby pressure.", "spans": ["s1.b3"], "entities": ["Valve B"]},
        ],
    }
    review_payload_incomplete = {
        "absence_claims": [],
        "supported": [True, False],
        "entity_mentions": [["Valve A"], ["Valve B"]],
        "collection_complete": True,
        "field_support": {"valve_a_pressure": [1], "valve_b_pressure": []},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(review_payload_incomplete)}, "done": True, "done_reason": "stop"},
        ],
    )

    res = await lean.finalize_lean_response(json.dumps(draft_payload), p, trace={})

    assert res.answer is None
    assert res.rejection_reason == "lean_required_scope_incomplete"
