from __future__ import annotations

from app.services.answer_acceptance import AnswerAcceptanceStatus
from app.services.citation_utils import _acceptance_from_claim_state
from app.services.evidence_slots import (
    ClaimEvidence,
    ClaimEvidenceAnswer,
    ClaimSupportState,
    EvidenceEdge,
)


def _claim(
    slot_id: str,
    text: str,
    *,
    state: ClaimSupportState = ClaimSupportState.SUPPORTED,
    result_identity: str | None = None,
) -> ClaimEvidence:
    edge = EvidenceEdge(
        source_index=1,
        evidence_id=f"evidence-{slot_id}",
        source_text=text,
    )
    supported = state is ClaimSupportState.SUPPORTED
    return ClaimEvidence(
        claim_id=f"claim-{slot_id}",
        slot_id=slot_id,
        text=text,
        evidence_ids=(edge.evidence_id,) if supported else (),
        source_indices=(1,) if supported else (),
        support_state=state,
        evidence_edges=(edge,) if supported else (),
        slot_ids=(slot_id,),
        result_identity=result_identity,
    )


def _answer(
    claims: tuple[ClaimEvidence, ...],
    *,
    required: tuple[str, ...],
    policy: str = "all_required",
    expected_result_count: int | None = None,
) -> ClaimEvidenceAnswer:
    return ClaimEvidenceAnswer(
        raw_answer="\n".join(
            f"- {claim.text} [1]"
            for claim in claims
            if claim.support_state is ClaimSupportState.SUPPORTED
        ),
        claims=claims,
        required_slot_ids=required,
        completeness_policy=policy,
        expected_result_count=expected_result_count,
        citations_valid=True,
        scope_covered=True,
        response_bounds_satisfied=True,
    )


def test_all_required_complete_is_accepted_and_rendered() -> None:
    answer = _answer(
        (
            _claim("slot-a", "Alpha is approved"),
            _claim("slot-b", "Beta is pending"),
        ),
        required=("slot-a", "slot-b"),
    )

    assert answer.completeness == "complete"
    assert answer.accepted is True
    assert answer.render() == "- Alpha is approved [1]\n- Beta is pending [1]"


def test_all_required_missing_slot_preserves_proof_but_cannot_render() -> None:
    answer = _answer(
        (_claim("slot-a", "Alpha is approved"),),
        required=("slot-a", "slot-b"),
    )

    assert answer.supported is True
    assert answer.completeness == "partial_supported"
    assert answer.missing_slot_ids == ("slot-b",)
    assert answer.accepted is False
    assert answer.render() is None


def test_explicit_partial_allowed_can_render_supported_subset() -> None:
    answer = _answer(
        (_claim("slot-a", "Alpha is approved"),),
        required=("slot-a", "slot-b"),
        policy="explicit_partial_allowed",
    )

    assert answer.completeness == "partial_supported"
    assert answer.partial_delivery_allowed is True
    assert answer.accepted is True
    assert answer.render() == "- Alpha is approved [1]"


def test_unsupported_claim_never_becomes_partial_output() -> None:
    answer = _answer(
        (
            _claim("slot-a", "Alpha is approved"),
            _claim(
                "slot-b",
                "Beta is approved",
                state=ClaimSupportState.UNSUPPORTED,
            ),
        ),
        required=("slot-a", "slot-b"),
        policy="explicit_partial_allowed",
    )

    assert answer.completeness == "partial_supported"
    assert answer.supported is False
    assert answer.partial_delivery_allowed is False
    assert answer.accepted is False
    assert answer.render() is None


def test_expected_result_count_shortfall_is_canonical_incompleteness() -> None:
    answer = _answer(
        (_claim("slot-results", "Result one", result_identity="result-1"),),
        required=("slot-results",),
        expected_result_count=2,
    )

    assert answer.completeness == "partial_supported"
    assert answer.missing_slot_ids == ("slot-results",)
    assert answer.accepted is False
    assert answer.render() is None


def test_expected_result_count_applies_without_required_slots() -> None:
    answer = _answer(
        (_claim("slot-results", "Result one", result_identity="result-1"),),
        required=(),
        expected_result_count=2,
    )

    assert answer.result_count_satisfied is False
    assert answer.completeness == "partial_supported"
    assert answer.accepted is False
    assert answer.render() is None


def test_acceptance_projection_cannot_override_canonical_completeness() -> None:
    all_required = _answer(
        (_claim("slot-a", "Alpha is approved"),),
        required=("slot-a", "slot-b"),
    )
    explicit_partial = _answer(
        (_claim("slot-a", "Alpha is approved"),),
        required=("slot-a", "slot-b"),
        policy="explicit_partial_allowed",
    )

    rejected = _acceptance_from_claim_state(all_required, ["Alpha is approved"])
    accepted = _acceptance_from_claim_state(explicit_partial, ["Alpha is approved"])

    assert rejected.grounded is True
    assert rejected.query_satisfied is False
    assert rejected.status is AnswerAcceptanceStatus.FAIL
    assert rejected.failure_reason == "query_not_satisfied"
    assert accepted.query_satisfied is True
    assert accepted.status is AnswerAcceptanceStatus.PASS
    assert accepted.failure_reason is None
