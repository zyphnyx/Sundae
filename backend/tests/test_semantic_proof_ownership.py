from __future__ import annotations

from dataclasses import replace

import pytest

import app.services.citation_utils as citation_utils
from app.services.citation_utils import (
    build_server_validated_canonical_draft,
    finalize_grounded_answer_detailed,
    validate_ordinary_semantic_grounded_claims,
)
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services.query_orchestrator import build_query_plan


def _finalize(
    answer: str,
    source: str,
    query: str,
    *,
    canonical_draft=None,
    slot_plan: EvidenceSlotPlan | None = None,
):
    plan = build_query_plan(query)
    return finalize_grounded_answer_detailed(
        answer,
        [source],
        query_text=query,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=slot_plan or plan.evidence_slot_plan,
        canonical_draft=canonical_draft,
    )


def test_ordinary_claim_computes_canonical_support_once(monkeypatch) -> None:
    query = "What is the incident retention period?"
    source = "Incident records must be retained for 18 months."
    answer = "- Incident records must be retained for 18 months [1]."
    original = citation_utils._canonical_supporting_spans
    calls: list[str] = []

    def counted(claim_text, *args, **kwargs):
        calls.append(claim_text)
        return original(claim_text, *args, **kwargs)

    monkeypatch.setattr(citation_utils, "_canonical_supporting_spans", counted)

    def unexpected_secondary_proof(*_args, **_kwargs):
        raise AssertionError("scope matcher attempted a second semantic proof")

    monkeypatch.setattr(
        citation_utils,
        "_scope_matching_source_units",
        unexpected_secondary_proof,
    )

    plan = build_query_plan(query)
    draft = build_server_validated_canonical_draft(
        answer,
        [source],
        query_text=query,
        slot_plan=plan.evidence_slot_plan,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        allow_source_owned_fallback=False,
    )

    assert draft is not None
    assert draft.rendered_answer == answer
    assert calls == ["Incident records must be retained for 18 months ."]


def test_direct_finalization_computes_canonical_support_once(monkeypatch) -> None:
    query = "What is the incident retention period?"
    source = "Incident records must be retained for 18 months."
    answer = "- Incident records must be retained for 18 months [1]."
    original = citation_utils._canonical_supporting_spans
    calls: list[str] = []

    def counted(claim_text, *args, **kwargs):
        calls.append(claim_text)
        return original(claim_text, *args, **kwargs)

    monkeypatch.setattr(citation_utils, "_canonical_supporting_spans", counted)

    finalized = _finalize(answer, source, query)

    assert finalized.answer == answer
    assert calls == ["Incident records must be retained for 18 months ."]


def test_canonical_draft_round_trip_consumes_proof_without_reproof(
    monkeypatch,
) -> None:
    query = "What is the incident retention period?"
    source = "Incident records must be retained for 18 months."
    answer = "- Incident records must be retained for 18 months [1]."
    plan = build_query_plan(query)
    draft = build_server_validated_canonical_draft(
        answer,
        [source],
        query_text=query,
        slot_plan=plan.evidence_slot_plan,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        allow_source_owned_fallback=False,
    )
    assert draft is not None

    def unexpected_reproof(*_args, **_kwargs):
        raise AssertionError("canonical draft attempted semantic re-proof")

    monkeypatch.setattr(
        citation_utils,
        "_canonical_supporting_spans",
        unexpected_reproof,
    )

    finalized = _finalize(
        answer,
        source,
        query,
        canonical_draft=draft.to_dict(),
    )

    assert finalized.answer == answer
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True


@pytest.mark.parametrize(
    "corruption",
    ["source_index", "source_text", "slot_ownership"],
)
def test_corrupt_ordinary_draft_proof_is_rejected(corruption: str) -> None:
    query = "What is the incident retention period?"
    source = "Incident records must be retained for 18 months."
    answer = "- Incident records must be retained for 18 months [1]."
    duration_slot = EvidenceSlot(
        slot_id="slot-duration",
        subject="incident records",
        property="duration",
        request_text=query,
        retrieval_query=query,
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    owner_slot = EvidenceSlot(
        slot_id="slot-owner",
        subject="policy owner",
        property="owner",
        request_text="Who owns the policy?",
        retrieval_query="policy owner",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
    )
    slot_plan = EvidenceSlotPlan(slots=(duration_slot, owner_slot))
    plan = build_query_plan(query)
    draft = build_server_validated_canonical_draft(
        answer,
        [source],
        query_text=query,
        slot_plan=slot_plan,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        allow_source_owned_fallback=False,
    )
    assert draft is not None
    claim = draft.claims[0]
    edge = claim.evidence_edges[0]
    if corruption == "source_index":
        edge = replace(edge, source_index=2)
        claim = replace(claim, evidence_edges=(edge,))
    elif corruption == "source_text":
        edge = replace(edge, source_text="Incident records are deleted immediately.")
        claim = replace(claim, evidence_edges=(edge,))
    else:
        claim = replace(claim, slot_ids=(owner_slot.slot_id,))
    corrupted = replace(draft, claims=(claim,))

    finalized = _finalize(
        answer,
        source,
        query,
        canonical_draft=corrupted,
        slot_plan=slot_plan,
    )

    assert finalized.answer is None
    assert finalized.claim_answer is None


@pytest.mark.parametrize(
    ("answer", "source"),
    [
        (
            "Policy POL-123 requires retention for 19 months. [1]",
            "Policy POL-123 requires retention for 18 months.",
        ),
        (
            "Policy POL-999 requires retention for 18 months. [1]",
            "Policy POL-123 requires retention for 18 months.",
        ),
        (
            "Friday production deployments are permitted. [1]",
            "Friday production deployments are prohibited.",
        ),
    ],
)
def test_carried_proof_still_rejects_factual_invariant_drift(
    answer: str,
    source: str,
) -> None:
    assert not validate_ordinary_semantic_grounded_claims(answer, [source])


def test_natural_thai_paraphrase_still_passes() -> None:
    source = "บริษัทต้องจัดเก็บข้อมูลลูกค้าเป็นเวลา 18 เดือน"
    answer = "บริษัทจำเป็นต้องเก็บข้อมูลลูกค้าไว้ 18 เดือน [1]"

    assert validate_ordinary_semantic_grounded_claims(answer, [source])


def test_harmless_english_terminology_is_not_an_independent_rejection() -> None:
    source = "Incident records must be retained for 18 months."
    answer = (
        "Incident records must be retained for 18 months (archival rule). [1]"
    )

    assert validate_ordinary_semantic_grounded_claims(answer, [source])


def test_invariant_empty_unrelated_claim_still_fails() -> None:
    source = "The incident handbook describes escalation contacts."
    answer = "The cafeteria serves breakfast every day. [1]"

    assert not validate_ordinary_semantic_grounded_claims(answer, [source])
