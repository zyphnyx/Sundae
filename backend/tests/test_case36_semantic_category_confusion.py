"""Synthetic characterization tests for Case 36: Semantic category and property confusion.

Architecture:
- The field-support reviewer prompt in lean_answer.py explicitly instructs the model
  to distinguish requested property dimensions from orthogonal attributes (device family vs
  hazard class, service priority vs escalation severity, data categories vs confidentiality tiers,
  and container titles like chemical inventory or safety handbook).
- The server validates structural bounds of field_support mappings in verify_field_support.
"""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.lean_verification import LeanClaim, LeanDraft, LeanQuote, SupportReview, verify_field_support
from app.services.query_orchestrator import build_query_plan
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import AnswerContract, QueryClassification, QueryIntent
from tests.test_lean_answer import planned


def test_field_support_reviewer_prompt_instructs_property_distinction():
    """Verify that the reviewer prompt explicitly instructs the model to distinguish
    exact requested properties from orthogonal attributes and container/inventory titles.
    """
    p = planned("The inventory lists devices.", query="What is the hazard class?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                AnswerShape.RECORD,
                operation="extract",
                requested_fields=[
                    RequestedField(key="hazard_class", description="Medical device hazard classification", required=True),
                ],
            ),
        ),
    )
    draft = LeanDraft(
        claims=[LeanClaim(text="CardioPulse hazard class is Class II. [1]", evidence=[1])],
        evidence=[LeanQuote(source=1, quote="CardioPulse is rated Class II hazard.")],
        status="answered",
        missing_fields=[],
    )

    captured_prompt = []

    async def _mock_chat(messages, schema, **kwargs):
        captured_prompt.append(messages[0]["content"])
        return json.dumps({
            "supported": [True],
            "field_support": {"hazard_class": [1]},
            "entities_complete": [True],
            "items_supported": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        })

    # Run review with mocked chat to inspect generated system prompt
    import app.services.lean_answer as la
    monkeypatch_chat = la._chat
    try:
        la._chat = _mock_chat
        import asyncio
        asyncio.run(lean.review_lean_claims(p, draft))
    finally:
        la._chat = monkeypatch_chat

    assert len(captured_prompt) == 1
    prompt = captured_prompt[0]

    # Verify critical prompt guidelines
    assert "orthogonal" in prompt.lower()
    assert "hazard" in prompt.lower()
    assert "severity" in prompt.lower()
    assert "chemical inventory" in prompt.lower()
    assert "safety handbook" in prompt.lower()


@pytest.mark.asyncio
async def test_reviewer_distinguishes_orthogonal_properties_live():
    """Live / full reviewer evaluation: verifies that the model reviewer correctly
    distinguishes properties and rejects orthogonal attributes across counterexamples.
    """
    # 1. Chemical inventory lists device family -> hazard_class: REJECTED
    p1 = planned("The chemical inventory lists the device family as centrifuges.", query="What is the hazard class?")
    p1 = replace(p1, plan=replace(p1.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="hazard_class", description="Medical device hazard classification", required=True)],
    )))
    d1 = LeanDraft(
        claims=[LeanClaim(text="The chemical inventory lists the device family as centrifuges. [1]", evidence=[1])],
        evidence=[LeanQuote(source=1, quote="The chemical inventory lists the device family as centrifuges.")],
        status="answered",
        missing_fields=[],
    )
    r1 = await lean.review_lean_claims(p1, d1)
    assert r1.field_support.get("hazard_class") == []
    assert r1.supported == [False]

    # 2. Service priority -> escalation_severity: REJECTED
    p2 = planned("Service priority: Urgent.", query="What is the escalation severity?")
    p2 = replace(p2, plan=replace(p2.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="escalation_severity", description="Incident escalation severity", required=True)],
    )))
    d2 = LeanDraft(
        claims=[LeanClaim(text="Service priority: Urgent. [1]", evidence=[1])],
        evidence=[LeanQuote(source=1, quote="Service priority: Urgent.")],
        status="answered",
        missing_fields=[],
    )
    r2 = await lean.review_lean_claims(p2, d2)
    assert r2.field_support.get("escalation_severity") == []
    assert r2.supported == [False]

    # 3. Ticket category: Billing -> severity and escalation_severity (Field-key invariance): REJECTED
    for key in ("severity", "escalation_severity"):
        p3 = planned("Ticket category: Billing.", query="What is the severity?")
        p3 = replace(p3, plan=replace(p3.plan, answer_spec=AnswerSpecification(
            AnswerShape.RECORD, operation="extract",
            requested_fields=[RequestedField(key=key, description="How severe the incident is", required=True)],
        )))
        d3 = LeanDraft(
            claims=[LeanClaim(text="The incident severity is Billing. [1]", evidence=[1])],
            evidence=[LeanQuote(source=1, quote="Ticket category: Billing.")],
            status="answered",
            missing_fields=[],
        )
        r3 = await lean.review_lean_claims(p3, d3)
        assert r3.field_support.get(key) == []
        assert r3.supported == [False]

    # 4. Valid paraphrase: Escalation: Critical -> escalation_severity: ACCEPTED
    p4 = planned("Incident details: Escalation: Critical.", query="What is the escalation severity?")
    p4 = replace(p4, plan=replace(p4.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="escalation_severity", description="Incident escalation severity", required=True)],
    )))
    d4 = LeanDraft(
        claims=[LeanClaim(text="Incident details: Escalation: Critical. [1]", evidence=[1])],
        evidence=[LeanQuote(source=1, quote="Incident details: Escalation: Critical.")],
        status="answered",
        missing_fields=[],
    )
    r4 = await lean.review_lean_claims(p4, d4)
    assert r4.field_support.get("escalation_severity") == [1]
    assert r4.supported == [True]


@pytest.mark.asyncio
async def test_finalize_lean_response_rejects_when_reviewer_finds_orthogonal_property():
    """When the reviewer returns field_support with empty mapping because evidence describes
    an orthogonal property, finalize_lean_response rejects with lean_required_scope_incomplete.
    """
    plan = build_query_plan("What is the hazard class of CardioPulse?")
    plan = type("QP", (object,), {
        "standalone_query": "What is the hazard class of CardioPulse?",
        "effective_intent": QueryIntent.FACT_QA,
        "answer_spec": AnswerSpecification(
            answer_shape=AnswerShape.RECORD,
            operation="extract",
            cardinality="one",
            allow_partial=False,
            requested_fields=[
                RequestedField(key="hazard_class", description="Hazard classification level", required=True),
            ],
        ),
        "classification": QueryClassification(
            intent=QueryIntent.FACT_QA,
            confidence=0.95,
            reason="test",
            answer_contract=AnswerContract.DIRECT,
        ),
        "resolved_documents": [type("D", (), {"id": "doc1", "ready": True, "active_ingestion_run_id": "run1"})()],
    })()
    draft = LeanDraft(
        claims=[
            LeanClaim(text="The chemical inventory lists the device family as centrifuges. [1]", evidence=[1]),
        ],
        evidence=[
            LeanQuote(source=1, quote="The chemical inventory lists the device family as centrifuges."),
        ],
        status="answered",
        missing_fields=[],
    )
    # Reviewer correctly maps orthogonal property to []
    review = SupportReview(
        supported=[False],
        field_support={"hazard_class": []},
        collection_complete=True,
    )
    parents = [
        RetrievedParentChunk(
            id="p1",
            document_id="doc1",
            ingestion_run_id="run1",
            text="The chemical inventory lists the device family as centrifuges.",
            chunk_index=0,
            page_start=1,
            page_end=1,
        ),
    ]
    rag_result = type("RR", (), {"parent_chunks": parents, "retrieval_trace": {}})()
    planned_obj = type("Planned", (), {
        "plan": plan,
        "locator_plan": type("LP", (), {"mentions": [], "resolutions": []})(),
        "rag_result": rag_result,
    })()

    # 1. When claim is marked unsupported (supported=[False]), finalizer rejects with lean_claim_unsupported
    result = await lean.finalize_lean_response(
        draft.model_dump_json(),
        planned_obj,
        review_fn=AsyncMock(return_value=review),
    )
    assert result.rejection_reason == "lean_claim_unsupported"
    assert result.answer is None

    # 2. When claim is factually true (supported=[True]) but does not supply required field (field_support={key: []}),
    # in strict scope finalizer rejects with lean_required_scope_incomplete
    review_scope_incomplete = SupportReview(
        supported=[True],
        field_support={"hazard_class": []},
        collection_complete=True,
    )
    result_scope = await lean.finalize_lean_response(
        draft.model_dump_json(),
        planned_obj,
        review_fn=AsyncMock(return_value=review_scope_incomplete),
    )
    assert result_scope.rejection_reason == "lean_required_scope_incomplete"
    assert result_scope.answer is None


def test_verify_field_support_validates_structural_claim_indices():
    """verify_field_support performs server-side structural validation of claim indices
    without artificial keyword gates or domain-specific branching.
    """
    fields = [
        RequestedField(key="hazard_class", description="Hazard classification", required=True),
        RequestedField(key="owner", description="Document owner", required=True),
    ]
    claims = [
        LeanClaim(text="Claim 1. [1]", evidence=[1]),
        LeanClaim(text="Claim 2. [2]", evidence=[2]),
    ]
    evidence = [
        LeanQuote(source=1, quote="Evidence 1."),
        LeanQuote(source=2, quote="Evidence 2."),
    ]

    # Valid mapping passes through structurally
    valid_fs = {"hazard_class": [1], "owner": [2]}
    res = verify_field_support(
        field_support=valid_fs,
        requested_fields=fields,
        claims=claims,
        evidence=evidence,
    )
    assert res == {"hazard_class": [1], "owner": [2]}

    # Out of bounds index (> 2) is filtered structurally
    invalid_fs = {"hazard_class": [1, 99], "owner": [0, 2]}
    res_filtered = verify_field_support(
        field_support=invalid_fs,
        requested_fields=fields,
        claims=claims,
        evidence=evidence,
    )
    assert res_filtered == {"hazard_class": [1], "owner": [2]}
