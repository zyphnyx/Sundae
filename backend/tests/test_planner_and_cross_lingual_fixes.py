"""Synthetic E2E and unit tests for Fixes 1-3:
1. SEMANTIC_PLANNER_NON_SECURITY_SCHEMA_RETRY
2. STRUCTURAL_FAILURE_UNDERLYING_REASON_AND_RETAINED_DELIVERY
3. CROSS_LINGUAL_RERANK_TAIL_NOISE_PRUNING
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
from app.services.citation_utils import GroundedAnswerStrategy
from app.services.evidence_slots import EvidenceSlot, SlotEvidenceBinding, SlotRequirement
from app.services.grounded_answer import finalize_response_for_path
from app.services.lean_retrieval import _prune_low_score_tail_chunks
from app.services.locator_navigation import (
    StructuralNavigationResult,
    StructuralNavigationStatus,
)
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import StructuralReasonCode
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
        item = remaining.pop(0)
        return httpx.Response(200, json=item)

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
@pytest.mark.parametrize(
    ("bad_overrides", "expected_error_snippet"),
    [
        ({"requested_fields": [{"key": "", "description": "bad"}]}, "missing_field_key"),
        ({"requested_fields": ["not-an-object"]}, "invalid_requested_field"),
        ({"document_reference": None}, "missing_document_reference"),
    ],
)
async def test_planner_recovers_non_security_schema_errors_via_single_repair(
    monkeypatch, bad_overrides, expected_error_snippet
) -> None:
    bad_payload = _planner_wire_payload(
        standalone_query="What is the kiln purge interval?",
        retrieval_query="kiln purge interval",
        subject="Rotary Kiln-B",
        **bad_overrides,
    )
    fixed_payload = _planner_wire_payload(
        standalone_query="What is the kiln purge interval?",
        retrieval_query="kiln purge interval",
        subject="Rotary Kiln-B",
    )
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(bad_payload)}},
            {"message": {"content": json.dumps(fixed_payload)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="What is the kiln purge interval?",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["attempts"] == 1
    assert decision.planner_retry["recovered"] is True
    assert expected_error_snippet in requests[1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_planner_security_handle_error_fails_closed_without_repair(monkeypatch) -> None:
    bad_payload = _planner_wire_payload(document_ids=["doc-unknown-handle"])
    requests = _mock_planner_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(bad_payload)}}],
    )

    with pytest.raises(planner.SemanticPlannerError, match="unauthorized_document_handle"):
        await planner.plan_semantic_query(
            user_query="What is the synthetic maintenance window?",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(requests) == 1


@pytest.mark.asyncio
async def test_verified_single_record_delivers_partial_when_bounded_summary_without_drops(
    monkeypatch,
) -> None:
    source = "Boiler-7 Operating Manual\n\nNormal feedwater pressure for Boiler-7 is 145 psi."
    base = planned(source, query="What is the normal feedwater pressure for Boiler-7?")
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=(RequestedField("pressure", "Normal feedwater pressure", True),),
        scope={},
        allow_partial=False,
        response_language="en",
    )
    p = replace(
        base,
        plan=replace(base.plan, answer_spec=spec),
        rag_result=replace(base.rag_result, coverage_mode="bounded_summary"),
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "Normal feedwater pressure for Boiler-7 is 145 psi.",
                "spans": ["s1.b1", "s1.b2"],
                "entities": ["Boiler-7", "145 psi"],
            }
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Boiler-7", "145 psi"]],
        "field_support": {"pressure": [1]},
        "auxiliary_claims": [],
    }
    requests = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)

    assert len(requests) == 2
    assert requests[1]["options"]["temperature"] == 0.0
    assert "format" in requests[1]
    assert out.outcome == AnswerOutcome.PARTIAL
    assert out.strategy == GroundedAnswerStrategy.LEAN_VALIDATED
    assert "145 psi" in out.answer
    assert out.rejection_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "query", "missing_field_support"),
    [
        ("compare", "Compare feedwater pressures across Boiler-7 and Boiler-8.", False),
        ("extract", "What is the normal feedwater pressure for Boiler-7?", True),
    ],
)
async def test_strict_operation_or_missing_field_still_rejects_and_records_underlying_reason(
    monkeypatch, operation: str, query: str, missing_field_support: bool
) -> None:
    source = "Boiler-7 Operating Manual\n\nNormal feedwater pressure for Boiler-7 is 145 psi."
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation=operation,
        cardinality="one",
        requested_fields=(RequestedField("pressure", "Normal feedwater pressure", True),),
        scope={},
        allow_partial=False,
        response_language="en",
    )
    parent = base.rag_result.parent_chunks[0]
    proof = {
        parent.id: {
            "accepted": True,
            "document_owned": True,
            "parent_id": parent.id,
            "document_id": parent.document_id,
            "ingestion_run_id": parent.ingestion_run_id,
            "scope": {},
        }
    }
    nav = StructuralNavigationResult(
        status=StructuralNavigationStatus.SUFFICIENT,
        reason_code=StructuralReasonCode.STRUCTURE_FOUND,
        parent_chunks=(parent,),
    )
    p = replace(
        base,
        plan=replace(base.plan, standalone_query=query, answer_spec=spec),
        rag_result=replace(base.rag_result, retrieval_trace={"ownership_proofs_by_parent_id": proof}),
        structural_navigation=nav,
    )
    claims = [
        {
            "text": "Normal feedwater pressure for Boiler-7 is 145 psi.",
            "spans": ["s1.b1", "s1.b2"],
            "entities": ["Boiler-7", "145 psi"],
        }
    ]
    draft = {
        "status": "partial" if operation == "compare" else "answered",
        "missing_fields": [],
        "claims": claims,
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Boiler-7", "145 psi"]],
        "field_support": {"pressure": [] if missing_field_support else [1]},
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

    assert out.outcome == AnswerOutcome.STRUCTURE_STATUS
    assert out.rejection_reason == StructuralReasonCode.GENERATION_VALIDATION_FAILED.value
    assert trace.get("lean_underlying_rejection_reason") == "lean_required_scope_incomplete"


def _chunk(idx: int, score: float, slot_id: str | None = None) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=f"chunk-{idx}",
        document_id="doc-a",
        ingestion_run_id="run-1",
        text=f"Synthetic section paragraph {idx}",
        reranker_score=score,
        evidence_slot_ids=(slot_id,) if slot_id else (),
        slot_evidence_bindings=(
            (
                SlotEvidenceBinding(
                    slot_id=slot_id,
                    evidence_id=f"chunk-{idx}",
                    source_unit_id=f"chunk-{idx}:span:0:10",
                ),
            )
            if slot_id
            else ()
        ),
    )


def test_tail_noise_pruner_drops_extreme_low_tail_while_keeping_top4_and_sole_slot_carrier() -> None:
    slot = EvidenceSlot(
        slot_id="slot-required",
        subject=None,
        property="pressure",
        request_text="Normal pressure",
        retrieval_query="normal pressure",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    selected = [
        _chunk(1, 0.91),
        _chunk(2, 0.84),
        _chunk(3, 0.77),
        _chunk(4, 0.65),
        _chunk(5, 0.02),
        _chunk(6, 0.01),
        _chunk(7, 0.02, slot_id="slot-required"),
        _chunk(8, 0.03),
    ]
    trace: dict = {}
    pruned = _prune_low_score_tail_chunks(
        selected,
        required_slots=(slot,),
        overview=False,
        is_toc_query=False,
        trace=trace,
    )
    assert [c.id for c in pruned] == ["chunk-1", "chunk-2", "chunk-3", "chunk-4", "chunk-7"]
    assert trace["lean_tail_noise_pruned_count"] == 3


@pytest.mark.parametrize(
    ("scores", "overview", "is_toc_query"),
    [
        ([0.28, 0.25, 0.20, 0.15, 0.02, 0.01], False, False),
        ([0.90, 0.85, 0.80, 0.75, 0.01, 0.01], True, False),
        ([0.90, 0.85, 0.80, 0.75, 0.01, 0.01], False, True),
    ],
)
def test_tail_noise_pruner_skips_low_max_confidence_or_overview_or_toc(
    scores: list[float], overview: bool, is_toc_query: bool
) -> None:
    selected = [_chunk(i + 1, s) for i, s in enumerate(scores)]
    trace: dict = {}
    pruned = _prune_low_score_tail_chunks(
        selected,
        required_slots=(),
        overview=overview,
        is_toc_query=is_toc_query,
        trace=trace,
    )
    assert [c.id for c in pruned] == [c.id for c in selected]
