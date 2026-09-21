from __future__ import annotations

from app.services.answer_acceptance import (
    AnswerAcceptanceStatus,
    AnswerPresentationStatus,
    assess_answer_acceptance,
    assess_query_satisfaction,
)
from app.services.answer_spec import build_answer_spec
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    _acceptance_from_claim_state,
    _validate_intent_response_bounds,
    finalize_grounded_answer_detailed,
)
from app.services.evidence_slots import (
    ClaimEvidence,
    ClaimEvidenceAnswer,
    ClaimSupportState,
    EvidenceEdge,
)
from app.services.query_orchestrator import build_query_plan
from app.utils.query_intent import AnswerContract, QueryIntent, classify_query


def _acceptance(
    query: str,
    answer: str,
    *,
    response_bounds_satisfied: bool = True,
):
    spec = build_answer_spec(query, classify_query(query))
    return assess_answer_acceptance(
        query_text=query,
        answer=answer,
        source_texts=[answer],
        grounded=True,
        citation_valid=True,
        scope_covered=True,
        intent=QueryIntent.FACT_QA,
        answer_spec=spec,
        response_bounds_satisfied=response_bounds_satisfied,
        semantic_scope_validated=True,
    )


def _claim(slot_id: str, text: str) -> ClaimEvidence:
    edge = EvidenceEdge(
        evidence_id="parent-1",
        source_index=1,
        source_text=text,
    )
    return ClaimEvidence(
        claim_id=f"claim-{slot_id}",
        slot_id=slot_id,
        text=text,
        evidence_ids=(edge.evidence_id,),
        source_indices=(edge.source_index,),
        support_state=ClaimSupportState.SUPPORTED,
        evidence_edges=(edge,),
        slot_ids=(slot_id,),
    )


def test_over_limit_bullets_remain_grounded_and_query_satisfied() -> None:
    query = "What controls apply?"
    answer = "\n".join(
        f"- Control {index} requires approval [1]" for index in range(1, 8)
    )
    spec = build_answer_spec(query, classify_query(query))
    within_bounds = _validate_intent_response_bounds(
        answer,
        QueryIntent.FACT_QA,
        AnswerContract.DIRECT,
        spec,
    )

    result = _acceptance(
        query,
        answer,
        response_bounds_satisfied=within_bounds,
    )

    assert within_bounds is False
    assert result.grounded is True
    assert result.query_satisfied is True
    assert result.answer_coherent is True
    assert result.presentation_status is AnswerPresentationStatus.REPAIRABLE
    assert result.status is AnswerAcceptanceStatus.DEGRADED
    assert result.failure_reason == "presentation_repairable"


def test_long_grounded_answer_is_not_relabelled_as_no_evidence() -> None:
    query = "What is the incident retention policy?"
    source = "Incident retention policy requires approved storage " + "securely " * 75
    answer = f"- {source.strip()} [1]"
    plan = build_query_plan(query)

    finalized = finalize_grounded_answer_detailed(
        answer,
        [source.strip()],
        query_text=query,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
    )

    assert finalized.answer is not None
    assert finalized.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert finalized.acceptance is not None
    assert finalized.acceptance.grounded is True
    assert finalized.acceptance.presentation_status is AnswerPresentationStatus.REPAIRABLE
    assert finalized.acceptance.failure_reason == "presentation_repairable"


def test_harmless_terminal_punctuation_does_not_change_factual_support() -> None:
    result = _acceptance(
        "What is the approval status?",
        "Approved, [1]",
    )

    assert result.grounded is True
    assert result.query_satisfied is True
    assert result.answer_coherent is True
    assert result.status is AnswerAcceptanceStatus.PASS


def test_malformed_output_is_presentation_failure_not_grounding_failure() -> None:
    result = _acceptance(
        "What is the approval status?",
        "Approved (pending review [1]",
    )

    assert result.grounded is True
    assert result.query_satisfied is True
    assert result.answer_coherent is False
    assert result.presentation_status is AnswerPresentationStatus.MALFORMED
    assert result.status is AnswerAcceptanceStatus.FAIL
    assert result.failure_reason == "answer_malformed"


def test_typed_scope_allows_paraphrase_without_query_word_overlap() -> None:
    assert assess_query_satisfaction(
        "What is the launch code?",
        "ใช้โทเค็น AX-17 เพื่ออนุมัติการเริ่มระบบ",
        intent=QueryIntent.FACT_QA,
        answer_spec=None,
        grounded=True,
        scope_covered=True,
        answer_coherent=True,
        semantic_scope_validated=True,
    )


def test_wrong_requested_slot_fails_query_completeness_even_from_same_source() -> None:
    unrelated = _claim("slot-location", "The launch location is Bangkok")
    claim_answer = ClaimEvidenceAnswer(
        raw_answer="- The launch location is Bangkok [1]",
        claims=(unrelated,),
        required_slot_ids=("slot-launch-code",),
        citations_valid=True,
        scope_covered=False,
        response_bounds_satisfied=True,
    )

    acceptance = _acceptance_from_claim_state(
        claim_answer,
        ["Launch code AX-17. The launch location is Bangkok."],
    )

    assert claim_answer.supported is True
    assert claim_answer.accepted is False
    assert acceptance.grounded is True
    assert acceptance.query_satisfied is False
    assert acceptance.failure_reason == "query_not_satisfied"
    assert acceptance.status is AnswerAcceptanceStatus.FAIL
