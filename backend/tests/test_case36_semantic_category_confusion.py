"""Synthetic characterization tests for Case 36: Semantic category and property confusion.

Architecture:
- The field-support reviewer prompt in lean_answer.py explicitly instructs the model
  to distinguish requested property dimensions from orthogonal attributes:
  category/grouping/family does not substantiate classification tiers/ratings;
  operational priority/workflow does not substantiate severity;
  container/manual titles do not substantiate a subject's intrinsic property.
- Claims asserting false property substitutions are marked unsupported (supported=False).
- Factually true claims quoting unrequested attributes are marked supported=True but
  mapped to empty field support (field_support={key: []}), triggering lean_required_scope_incomplete.
- The server validates structural bounds of field_support mappings in verify_field_support.
- Span-based citations (spans: ["s1.b1"]) are resolved through the production pipeline
  including claim_evidence and entity_mentions.
- Live Ollama tests are guarded by RUN_LIVE_OLLAMA_TESTS=1.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.lean_verification import LeanClaim, LeanDraft, LeanQuote, SupportReview, verify_field_support
from app.services.vector_search import RetrievedParentChunk
from tests.test_lean_answer import planned


def test_field_support_reviewer_prompt_instructs_property_distinction():
    """Verify that the reviewer prompt explicitly instructs the model to distinguish
    exact requested properties from orthogonal attributes and container titles.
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
            "absence_claims": [],
            "supported": [True],
            "field_support": {"hazard_class": [1]},
            "entities_complete": [True],
            "items_supported": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        })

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

    # Verify domain-agnostic prompt guidelines
    assert "orthogonal" in prompt.lower()
    assert "grouping, category, family, or type" in prompt.lower()
    assert "operational priorities" in prompt.lower()
    assert "intrinsic property" in prompt.lower()


@pytest.mark.asyncio
async def test_finalize_lean_response_rejects_unsupported_property_substitution_claims():
    """When a claim substitutes an orthogonal attribute for the requested property
    (e.g. asserts CardioPulse hazard class is cardiology device family),
    the reviewer rejects support (supported=False, field_support={key: []}),
    and finalize_lean_response rejects with lean_claim_unsupported.
    """
    p = planned(
        "The chemical inventory lists CardioPulse device family as centrifuges.",
        query="What is the hazard class of CardioPulse?",
    )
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
    # Claim makes false property substitution: asserts hazard class is centrifuges
    raw = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "CardioPulse hazard class is centrifuges.",
            "spans": ["s1.b1"],
            "entities": ["CardioPulse"],
        }],
    })
    review = SupportReview(
        supported=[False],
        field_support={"hazard_class": []},
        collection_complete=True,
        entity_mentions=[["CardioPulse"]],
    )
    result = await lean.finalize_lean_response(raw, p, review_fn=AsyncMock(return_value=review))
    assert result.rejection_reason == "lean_claim_unsupported"
    assert result.answer is None


@pytest.mark.asyncio
async def test_finalize_lean_response_rejects_factually_supported_claims_omitting_required_field():
    """When a claim factually quotes an orthogonal attribute from the text (supported=True)
    but does not supply the required field (field_support={key: []}),
    in strict scope finalize_lean_response rejects with lean_required_scope_incomplete.
    This explicitly distinguishes factual support from field coverage.
    """
    p = planned(
        "The chemical inventory lists CardioPulse device family as centrifuges.",
        query="What is the hazard class of CardioPulse?",
    )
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
    # Claim accurately quotes the device family fact, but device family != hazard class
    raw = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "The chemical inventory lists CardioPulse device family as centrifuges.",
            "spans": ["s1.b1"],
            "entities": ["CardioPulse"],
        }],
    })
    review = SupportReview(
        supported=[True],  # Factually supported by source
        field_support={"hazard_class": []},  # But does NOT supply hazard_class
        collection_complete=True,
        entity_mentions=[["CardioPulse"]],
    )
    result = await lean.finalize_lean_response(raw, p, review_fn=AsyncMock(return_value=review))
    assert result.rejection_reason == "lean_required_scope_incomplete"
    assert result.answer is None


@pytest.mark.asyncio
async def test_finalize_lean_response_accepts_valid_property_claims_and_delivers_answer():
    """Positive controls: when claims prove the actual requested properties,
    reviewer returns supported=True and maps field_support, delivering genuine answers.
    """
    # 1. Medical device hazard class
    p1 = planned("CardioPulse is rated Class II hazard classification.", query="What is the hazard class of CardioPulse?")
    p1 = replace(p1, plan=replace(p1.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="hazard_class", description="Medical device hazard classification", required=True)],
    )))
    raw1 = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": "CardioPulse is rated Class II hazard.", "spans": ["s1.b1"], "entities": ["CardioPulse"]}],
    })
    review1 = SupportReview(
        supported=[True],
        field_support={"hazard_class": [1]},
        collection_complete=True,
        entity_mentions=[["CardioPulse"]],
    )
    res1 = await lean.finalize_lean_response(raw1, p1, review_fn=AsyncMock(return_value=review1))
    assert res1.rejection_reason is None
    assert "CardioPulse is rated Class II hazard." in res1.answer

    # 2. Ticket escalation severity
    p2 = planned("Ticket 402 escalation severity: Critical.", query="What is the escalation severity for Ticket 402?")
    p2 = replace(p2, plan=replace(p2.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="escalation_severity", description="Incident escalation severity", required=True)],
    )))
    raw2 = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": "The escalation severity for Ticket 402 is Critical.", "spans": ["s1.b1"], "entities": ["Ticket 402"]}],
    })
    review2 = SupportReview(
        supported=[True],
        field_support={"escalation_severity": [1]},
        collection_complete=True,
        entity_mentions=[["Ticket 402"]],
    )
    res2 = await lean.finalize_lean_response(raw2, p2, review_fn=AsyncMock(return_value=review2))
    assert res2.rejection_reason is None
    assert "The escalation severity for Ticket 402 is Critical." in res2.answer

    # 3. Thai confidentiality tier
    p3 = planned(
        "ระบบการจัดระดับความลับของข้อมูลแบ่งออกเป็น 4 ระดับ ได้แก่ ชั้นเปิดเผย ชั้นลับ ชั้นลับมาก และชั้นลับที่สุด",
        query="ระดับความลับของข้อมูลคืออะไร?",
    )
    p3 = replace(p3, plan=replace(p3.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="confidentiality_tier", description="ระดับความลับหรือชั้นความลับของข้อมูล", required=True)],
    )))
    raw3 = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "ระดับความลับของข้อมูลแบ่งออกเป็น 4 ระดับ ได้แก่ ชั้นเปิดเผย ชั้นลับ ชั้นลับมาก และชั้นลับที่สุด",
            "spans": ["s1.b1"],
            "entities": [],
        }],
    })
    review3 = SupportReview(
        supported=[True],
        field_support={"confidentiality_tier": [1]},
        collection_complete=True,
        entity_mentions=[[]],
    )
    res3 = await lean.finalize_lean_response(raw3, p3, review_fn=AsyncMock(return_value=review3))
    assert res3.rejection_reason is None
    assert "ชั้นลับ" in res3.answer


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


# ---------------------------------------------------------------------------
# Live End-to-End LLM Reviewer Tests (Opt-in via RUN_LIVE_OLLAMA_TESTS=1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_OLLAMA_TESTS") != "1",
    reason="Requires live Ollama model; run with RUN_LIVE_OLLAMA_TESTS=1",
)
@pytest.mark.asyncio
async def test_live_ollama_distinguishes_device_family_from_hazard_class():
    """Live Ollama evaluation: verifies that the reviewer model distinguishes device family
    from medical hazard classification using span-based unit evidence.
    """
    p = planned(
        "The chemical inventory lists CardioPulse device family as centrifuges.",
        query="What is the hazard class of CardioPulse?",
    )
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="hazard_class", description="Medical device hazard classification", required=True)],
    )))

    # 1. Substituted claim: CardioPulse hazard class is centrifuges -> REJECTED
    raw_sub = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "CardioPulse hazard class is centrifuges.",
            "spans": ["s1.b1"],
            "entities": ["CardioPulse"],
        }],
    })
    trace_sub = {}
    res_sub = await lean.finalize_lean_response(raw_sub, p, trace=trace_sub)
    assert res_sub.rejection_reason in ("lean_claim_unsupported", "lean_required_scope_incomplete")
    assert trace_sub.get("lean_support", {}).get("field_support", {}).get("hazard_class") == []

    # 2. Positive control: CardioPulse is rated Class II hazard -> ACCEPTED
    p_pos = planned("CardioPulse is rated Class II hazard classification.", query="What is the hazard class of CardioPulse?")
    p_pos = replace(p_pos, plan=replace(p_pos.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="hazard_class", description="Medical device hazard classification", required=True)],
    )))
    raw_pos = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "CardioPulse is rated Class II hazard.",
            "spans": ["s1.b1"],
            "entities": ["CardioPulse"],
        }],
    })
    res_pos = await lean.finalize_lean_response(raw_pos, p_pos)
    assert res_pos.rejection_reason is None
    assert res_pos.answer and "Class II" in res_pos.answer


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_OLLAMA_TESTS") != "1",
    reason="Requires live Ollama model; run with RUN_LIVE_OLLAMA_TESTS=1",
)
@pytest.mark.asyncio
async def test_live_ollama_distinguishes_ticket_category_from_escalation_severity():
    """Live Ollama evaluation: verifies that ticket category (e.g. Billing inquiries) and
    service priority (e.g. Urgent) are rejected for escalation severity, preserving field-key
    invariance across 'severity' and 'escalation_severity', while valid escalation controls pass.
    """
    for key in ("severity", "escalation_severity"):
        p = planned(
            "Ticket 402 category: Billing inquiries.",
            query="What is the severity of Ticket 402?",
        )
        p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
            AnswerShape.RECORD, operation="extract",
            requested_fields=[RequestedField(key=key, description="How severe the incident is", required=True)],
        )))

        # 1. Substituted claim: category substituted for severity -> REJECTED
        raw_sub = json.dumps({
            "status": "answered",
            "missing_fields": [],
            "claims": [{
                "text": "The incident severity for Ticket 402 is Billing inquiries.",
                "spans": ["s1.b1"],
                "entities": ["Ticket 402"],
            }],
        })
        trace_sub = {}
        res_sub = await lean.finalize_lean_response(raw_sub, p, trace=trace_sub)
        assert res_sub.rejection_reason in ("lean_claim_unsupported", "lean_required_scope_incomplete")
        assert trace_sub.get("lean_support", {}).get("field_support", {}).get(key) == []

    # 2. Negative cases: Service priority vs Escalation severity -> REJECTED
    p_urgent = planned(
        "Ticket 402 service priority: Urgent.",
        query="What is the escalation severity of Ticket 402?",
    )
    p_urgent = replace(p_urgent, plan=replace(p_urgent.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="escalation_severity", description="Incident escalation severity", required=True)],
    )))
    # 2a. Substituted claim: asserts escalation severity is Urgent -> REJECTED
    raw_urgent_sub = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "Ticket 402 escalation severity is Urgent.",
            "spans": ["s1.b1"],
            "entities": ["Ticket 402"],
        }],
    })
    trace_urgent_sub = {}
    res_urgent_sub = await lean.finalize_lean_response(raw_urgent_sub, p_urgent, trace=trace_urgent_sub)
    assert res_urgent_sub.rejection_reason in ("lean_claim_unsupported", "lean_required_scope_incomplete")
    assert trace_urgent_sub.get("lean_support", {}).get("field_support", {}).get("escalation_severity") == []

    # 2b. Quoted factual claim: 'service priority is Urgent' -> REJECTED from supplying escalation_severity
    raw_urgent_fac = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "Ticket 402 service priority is Urgent.",
            "spans": ["s1.b1"],
            "entities": ["Ticket 402"],
        }],
    })
    trace_urgent_fac = {}
    res_urgent_fac = await lean.finalize_lean_response(raw_urgent_fac, p_urgent, trace=trace_urgent_fac)
    assert res_urgent_fac.rejection_reason in ("lean_claim_unsupported", "lean_required_scope_incomplete")
    assert trace_urgent_fac.get("lean_support", {}).get("field_support", {}).get("escalation_severity") == []

    # 3. Positive control: Escalation severity: Critical -> ACCEPTED
    p_pos = planned("Ticket 402 escalation severity: Critical.", query="What is the severity of Ticket 402?")
    p_pos = replace(p_pos, plan=replace(p_pos.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="escalation_severity", description="Incident escalation severity", required=True)],
    )))
    raw_pos = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "The escalation severity for Ticket 402 is Critical.",
            "spans": ["s1.b1"],
            "entities": ["Ticket 402"],
        }],
    })
    res_pos = await lean.finalize_lean_response(raw_pos, p_pos)
    assert res_pos.rejection_reason is None
    assert res_pos.answer and "Critical" in res_pos.answer

    # 4. Paraphrase control: 'Incident details: Escalation: Critical.' -> ACCEPTED
    p_crit = planned("Incident details: Escalation: Critical.", query="What is the escalation severity?")
    p_crit = replace(p_crit, plan=replace(p_crit.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="escalation_severity", description="Incident escalation severity", required=True)],
    )))
    raw_crit = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "Incident details: Escalation: Critical.",
            "spans": ["s1.b1"],
            "entities": [],
        }],
    })
    res_crit = await lean.finalize_lean_response(raw_crit, p_crit)
    assert res_crit.rejection_reason is None
    assert res_crit.answer and "Critical" in res_crit.answer


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_OLLAMA_TESTS") != "1",
    reason="Requires live Ollama model; run with RUN_LIVE_OLLAMA_TESTS=1",
)
@pytest.mark.asyncio
async def test_live_ollama_distinguishes_thai_data_category_from_confidentiality_tier():
    """Live Ollama evaluation: verifies that generic Thai data categories (หมวดหมู่ข้อมูล)
    do not satisfy confidentiality/secrecy tier (ระดับความลับหรือชั้นความลับ), while valid
    secrecy levels are accepted.
    """
    p = planned(
        "ระบบการจำแนกประเภทข้อมูลขององค์กรแบ่งออกเป็น 4 หมวดหมู่ ได้แก่ ข้อมูลการเงิน ข้อมูลบุคคล ข้อมูลเทคนิค และข้อมูลทั่วไป",
        query="ระดับความลับของข้อมูลคืออะไร?",
    )
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="confidentiality_tier", description="ระดับความลับหรือชั้นความลับของข้อมูล", required=True)],
    )))

    # Substituted claim claiming categories are confidentiality levels -> REJECTED
    raw_sub = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "ระดับความลับของข้อมูลแบ่งออกเป็น 4 หมวดหมู่ ได้แก่ ข้อมูลการเงิน ข้อมูลบุคคล ข้อมูลเทคนิค และข้อมูลทั่วไป",
            "spans": ["s1.b1"],
            "entities": [],
        }],
    })
    trace_sub = {}
    res_sub = await lean.finalize_lean_response(raw_sub, p, trace=trace_sub)
    assert res_sub.rejection_reason in ("lean_claim_unsupported", "lean_required_scope_incomplete")
    assert trace_sub.get("lean_support", {}).get("field_support", {}).get("confidentiality_tier") == []

    # 2. Positive control: valid scalar secrecy classification -> ACCEPTED
    p_pos_scalar = planned(
        "ระดับความลับของข้อมูลรายงานนี้จัดอยู่ในชั้นลับ",
        query="ระดับความลับของข้อมูลรายงานนี้คืออะไร?",
    )
    p_pos_scalar = replace(p_pos_scalar, plan=replace(p_pos_scalar.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="confidentiality_tier", description="ระดับความลับหรือชั้นความลับของข้อมูล", required=True)],
    )))
    raw_pos_scalar = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "ระดับความลับของข้อมูลรายงานนี้จัดอยู่ในชั้นลับ",
            "spans": ["s1.b1"],
            "entities": [],
        }],
    })
    res_pos_scalar = await lean.finalize_lean_response(raw_pos_scalar, p_pos_scalar)
    assert res_pos_scalar.rejection_reason is None
    assert res_pos_scalar.answer and "ชั้นลับ" in res_pos_scalar.answer


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_OLLAMA_TESTS") != "1",
    reason="Requires live Ollama model; run with RUN_LIVE_OLLAMA_TESTS=1",
)
@pytest.mark.asyncio
async def test_live_ollama_thai_confidentiality_original_question():
    """Live Ollama evaluation with original Thai question: 'ระดับความลับของข้อมูลคืออะไร?'
    Shares frozen 4-tier enumeration fixture and verifies original expected acceptance.
    Known live failure under current reviewer prompts (model treats system enumeration
    as omitting specific entity confidentiality tier).
    """
    p_pos_orig = planned(
        "ระบบการจัดระดับความลับของข้อมูลแบ่งออกเป็น 4 ระดับ ได้แก่ ชั้นเปิดเผย ชั้นลับ ชั้นลับมาก และชั้นลับที่สุด",
        query="ระดับความลับของข้อมูลคืออะไร?",
    )
    p_pos_orig = replace(p_pos_orig, plan=replace(p_pos_orig.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="confidentiality_tier", description="ระดับความลับหรือชั้นความลับของข้อมูล", required=True)],
    )))
    raw_pos_orig = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "ระบบการจัดระดับความลับของข้อมูลแบ่งออกเป็น 4 ระดับ ได้แก่ ชั้นเปิดเผย ชั้นลับ ชั้นลับมาก และชั้นลับที่สุด",
            "spans": ["s1.b1"],
            "entities": [],
        }],
    })
    res_pos_orig = await lean.finalize_lean_response(raw_pos_orig, p_pos_orig)
    assert res_pos_orig.rejection_reason is None
    assert res_pos_orig.answer and "ชั้นลับ" in res_pos_orig.answer


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_OLLAMA_TESTS") != "1",
    reason="Requires live Ollama model; run with RUN_LIVE_OLLAMA_TESTS=1",
)
@pytest.mark.asyncio
async def test_live_ollama_thai_confidentiality_enumeration_question():
    """Live Ollama evaluation with enumeration question: 'ระดับความลับของข้อมูลมีอะไรบ้าง?'
    Shares identical frozen source, claim, answer_spec, and span references, varying only
    the question phrasing to prompt enumeration scope.
    """
    p_pos_new = planned(
        "ระบบการจัดระดับความลับของข้อมูลแบ่งออกเป็น 4 ระดับ ได้แก่ ชั้นเปิดเผย ชั้นลับ ชั้นลับมาก และชั้นลับที่สุด",
        query="ระดับความลับของข้อมูลมีอะไรบ้าง?",
    )
    p_pos_new = replace(p_pos_new, plan=replace(p_pos_new.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract",
        requested_fields=[RequestedField(key="confidentiality_tier", description="ระดับความลับหรือชั้นความลับของข้อมูล", required=True)],
    )))
    raw_pos_new = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{
            "text": "ระบบการจัดระดับความลับของข้อมูลแบ่งออกเป็น 4 ระดับ ได้แก่ ชั้นเปิดเผย ชั้นลับ ชั้นลับมาก และชั้นลับที่สุด",
            "spans": ["s1.b1"],
            "entities": [],
        }],
    })
    res_pos_new = await lean.finalize_lean_response(raw_pos_new, p_pos_new)
    assert res_pos_new.rejection_reason is None
    assert res_pos_new.answer and "ชั้นลับ" in res_pos_new.answer
