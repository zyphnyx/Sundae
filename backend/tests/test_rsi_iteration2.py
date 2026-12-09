"""Synthetic unit and Argon-compliant E2E tests for RSI Iteration 2:
- PLANNER_CONSTRAINT_REPAIR_BENIGN_DRIFT_AND_DESCRIPTION_PROMOTION
- LEAN_REQUIRED_SCOPE_INCOMPLETE_NON_STRICT_COLLECTION
- CROSS_LINGUAL_RERANK_TAIL_PRECISION_PRUNING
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
from app.services.lean_retrieval import _prune_low_score_tail_chunks
from app.utils.document_structure import build_locator_plan
from tests.test_lean_answer import planned
from tests.test_planner_and_cross_lingual_fixes import _chunk, _mock_planner_transport
from tests.test_semantic_query_planner import (
    READY_DOCUMENT,
    _planner_wire_payload,
)


@pytest.mark.asyncio
async def test_constraint_repair_allows_incomplete_description_promotion_and_query_whitespace_drift(
    monkeypatch,
) -> None:
    incomplete_thai = {
        "kind": "condition",
        "key": "",
        "value": "",
        "description": "ช่วงซ่อมบำรุงฤดูร้อน",
        "excluded": False,
    }
    promoted_thai = {
        "kind": "condition",
        "key": "maintenance_season",
        "value": "summer shutdown",
        "description": "ช่วงซ่อมบำรุงฤดูร้อน (ปรับจูน)",
        "excluded": False,
    }
    original = _planner_wire_payload(
        standalone_query="ขั้นตอนตรวจเช็กวาล์วระบายความร้อน  มีอะไรบ้าง",
        retrieval_query="cooling valve inspection steps",
        qualifiers=[incomplete_thai],
    )
    repaired = _planner_wire_payload(
        standalone_query="ขั้นตอนตรวจเช็กวาล์วระบายความร้อน มีอะไรบ้าง",
        retrieval_query="cooling valve inspection steps",
        qualifiers=[promoted_thai],
    )
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="ขั้นตอนตรวจเช็กวาล์วระบายความร้อน มีอะไรบ้าง",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert decision.planner_retry["reason"] == "semantic_planner_constraint_repair"
    assert [(q.key, q.value) for q in decision.qualifiers] == [
        ("maintenance_season", "summer shutdown")
    ]


def test_constraint_repair_keeps_populated_description_anchored_and_blocks_security_drift() -> None:
    populated = {
        "kind": "threshold",
        "key": "coolant_temp",
        "value": "65 C",
        "description": "upper coolant warning temperature",
        "excluded": False,
    }
    excluded_rule = {
        "kind": "period",
        "key": "night_shift",
        "value": "",
        "description": "exclude night shift readings",
        "excluded": True,
    }
    original = _planner_wire_payload(qualifiers=[populated, excluded_rule])

    # Mutating description on an already-complete qualifier must stay rejected.
    changed_desc = {**populated, "description": "changed wording"}
    with pytest.raises(planner.SemanticPlannerError, match="constraint_repair_changed_existing_data"):
        planner._validate_constraint_repair(
            original,
            _planner_wire_payload(qualifiers=[changed_desc, excluded_rule]),
            label="qualifiers",
        )

    # Mutating document_handles must stay rejected.
    with pytest.raises(planner.SemanticPlannerError, match="constraint_repair_changed_existing_data"):
        planner._validate_constraint_repair(
            original,
            {**_planner_wire_payload(qualifiers=[populated, excluded_rule]), "document_handles": ["D99"]},
            label="qualifiers",
        )

    # Flipping excluded=True -> False must stay rejected.
    with pytest.raises(planner.SemanticPlannerError, match="constraint_repair_changed_existing_data"):
        planner._validate_constraint_repair(
            original,
            _planner_wire_payload(qualifiers=[populated, {**excluded_rule, "excluded": False}]),
            label="qualifiers",
        )


def _stage_http_transport(monkeypatch, responses: list[dict]):
    captured: list[tuple[httpx.Request, dict]] = []
    remaining = list(responses)

    async def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append((request, body))
        payload = remaining.pop(0)
        return httpx.Response(200, json=payload)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    return captured


@pytest.mark.asyncio
async def test_unlocated_all_list_delivers_safe_partial_with_limitation_notice(
    monkeypatch,
) -> None:
    source = (
        "Conveyor Belt Inspection Guide\n\n"
        "Inspect belt tension weekly before starting the sorting line.\n\n"
        "Verify emergency stop cords operate freely at every station."
    )
    query = "List all required conveyor belt inspection checks."
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="list",
        cardinality="all",
        requested_fields=(RequestedField("checks", "Required inspection checks", True),),
        scope={"subject": "conveyor belt inspection"},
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
            {
                "text": "Belt tension must be inspected weekly before starting the sorting line.",
                "spans": ["s1.b2"],
                "entities": [],
            },
            {
                "text": "Emergency stop cords must operate freely at every station.",
                "spans": ["s1.b3"],
                "entities": [],
            },
        ],
    }
    # Review confirms all cited claims & collection_complete=True, while bounded_summary keeps partial=True.
    review_payload = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [[], []],
        "collection_complete": True,
        "field_support": {"checks": [1, 2]},
        "auxiliary_claims": [],
    }
    captured = _stage_http_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_payload)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review_payload)}, "done": True, "done_reason": "stop"},
        ],
    )

    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.PARTIAL
    assert trace.get("lean_partial") is True
    assert trace.get("lean_limitation_notice")
    assert any(n.code == "partial_answer_limitation" for n in out.system_notices)
    assert "Belt tension" in out.answer

    # Assert outbound HTTP + schema + options + localized payload contracts (Argon Invariant #2).
    assert len(captured) == 2
    req, req_body = captured[1]
    assert req.method == "POST"
    assert req.url.path.endswith("/api/chat")
    assert req_body["options"]["temperature"] == 0.0
    assert "num_ctx" in req_body["options"]
    assert "field_support" in req_body["format"]["properties"]
    sent_msg = json.loads(req_body["messages"][-1]["content"])
    assert sent_msg["request"]["answer_specification"]["requested_fields"][0]["key"] == "checks"
    assert len(sent_msg["draft"]["evidence"]) >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case_mode", ["collection_incomplete", "structural_locator"])
async def test_strict_all_list_still_rejects_when_collection_false_or_located(
    monkeypatch, case_mode: str
) -> None:
    source = (
        "Conveyor Belt Inspection Guide\n\n"
        "Inspect belt tension weekly before starting the sorting line."
    )
    query = (
        "In Section 2, list all required conveyor belt inspection checks."
        if case_mode == "structural_locator"
        else "List all required conveyor belt inspection checks."
    )
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="list",
        cardinality="all",
        requested_fields=(RequestedField("checks", "Required inspection checks", True),),
        scope={"subject": "conveyor belt inspection"},
        allow_partial=False,
        response_language="en",
    )
    p = replace(
        base,
        plan=replace(base.plan, standalone_query=query, answer_spec=spec),
        locator_plan=build_locator_plan(query),
        rag_result=replace(base.rag_result, coverage_mode="bounded_summary"),
    )
    if case_mode == "structural_locator":
        assert p.locator_plan.mentions

    draft_payload = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "Belt tension must be inspected weekly before starting the sorting line.",
                "spans": ["s1.b1", "s1.b2"],
                "entities": [],
            }
        ],
    }
    review_payload = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [[]],
        "collection_complete": False if case_mode == "collection_incomplete" else True,
        "field_support": {"checks": [1]},
        "auxiliary_claims": [],
    }

    _stage_http_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(review_payload)}, "done": True, "done_reason": "stop"}],
    )

    res = await lean.finalize_lean_response(json.dumps(draft_payload), p, trace={})
    assert res.answer is None
    assert res.rejection_reason == "lean_required_scope_incomplete"


def test_tail_noise_pruner_high_confidence_keeps_top4_and_sole_carrier_and_prunes_extreme_noise() -> None:
    from app.services.evidence_slots import EvidenceSlot, SlotRequirement

    slot = EvidenceSlot(
        slot_id="slot-required",
        subject=None,
        property="checks",
        request_text="Inspection checks",
        retrieval_query="inspection checks",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    selected = [
        _chunk(1, 0.80),
        _chunk(2, 0.72),
        _chunk(3, 0.65),
        _chunk(4, 0.09),  # preserved by min_keep=4 and >= 0.08 floor
        _chunk(5, 0.05, slot_id="slot-required"),  # sole carrier kept
        _chunk(6, 0.05),  # < min(0.08, 0.80 * 0.10 = 0.08) dropped
    ]
    trace: dict = {}
    pruned = _prune_low_score_tail_chunks(
        selected,
        required_slots=(slot,),
        overview=False,
        is_toc_query=False,
        trace=trace,
    )
    assert [c.id for c in pruned] == ["chunk-1", "chunk-2", "chunk-3", "chunk-4", "chunk-5"]
    assert trace["lean_tail_noise_pruned_count"] == 1


def test_tail_noise_pruner_medium_confidence_preserves_top4_baseline() -> None:
    selected = [
        _chunk(1, 0.42),
        _chunk(2, 0.30),
        _chunk(3, 0.20),
        _chunk(4, 0.03),  # inside min_keep=4 for 0.35 <= max_score < 0.50
        _chunk(5, 0.02),  # < min(0.08, 0.42 * 0.10 = 0.042) -> dropped
    ]
    trace: dict = {}
    pruned = _prune_low_score_tail_chunks(
        selected,
        required_slots=(),
        overview=False,
        is_toc_query=False,
        trace=trace,
    )
    assert [c.id for c in pruned] == ["chunk-1", "chunk-2", "chunk-3", "chunk-4"]
    assert trace["lean_tail_noise_pruned_count"] == 1
