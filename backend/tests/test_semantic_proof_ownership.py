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
        "_scope_candidate_source_units",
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


@pytest.mark.parametrize(
    ("claim", "source", "query"),
    [
        (
            "Incident records must be retained for 18 months.",
            "Incident records must be retained for 18 months.",
            "What is the incident retention period?",
        ),
        (
            "บริษัทจำเป็นต้องเก็บข้อมูลลูกค้าไว้ 18 เดือน",
            "บริษัทต้องจัดเก็บข้อมูลลูกค้าเป็นเวลา 18 เดือน",
            "บริษัทต้องเก็บข้อมูลลูกค้านานเท่าไร",
        ),
        (
            "The cafeteria serves breakfast every day.",
            "The incident handbook describes escalation contacts.",
            "What does the incident handbook describe?",
        ),
    ],
)
def test_compatibility_adapter_matches_canonical_support(
    claim: str,
    source: str,
    query: str,
) -> None:
    canonical = bool(
        citation_utils._canonical_supporting_spans(
            claim,
            (1,),
            [source],
            query_text=query,
        )
    )

    assert validate_ordinary_semantic_grounded_claims(
        f"{claim} [1]",
        [source],
        query_text=query,
    ) is canonical


def test_compatibility_adapter_calls_canonical_support_once(monkeypatch) -> None:
    source = "Incident records must be retained for 18 months."
    original = citation_utils._canonical_supporting_spans
    calls: list[tuple[int, ...]] = []

    def counted(_claim_text, source_indices, *args, **kwargs):
        calls.append(tuple(source_indices))
        return original(_claim_text, source_indices, *args, **kwargs)

    monkeypatch.setattr(citation_utils, "_canonical_supporting_spans", counted)

    assert validate_ordinary_semantic_grounded_claims(
        "Incident records must be retained for 18 months. [1]",
        [source],
    )
    assert calls == [(1,)]


def test_scope_candidate_locator_cannot_support_an_ordinary_claim(
    monkeypatch,
) -> None:
    candidate_calls: list[str] = []

    monkeypatch.setattr(
        citation_utils,
        "_canonical_supporting_spans",
        lambda *_args, **_kwargs: (),
    )

    def fake_candidates(claim, *_args, **_kwargs):
        candidate_calls.append(claim)
        return ("The cafeteria serves breakfast every day.",)

    monkeypatch.setattr(
        citation_utils,
        "_scope_candidate_source_units",
        fake_candidates,
    )

    finalized = _finalize(
        "The cafeteria serves breakfast every day. [1]",
        "The incident handbook describes escalation contacts.",
        "What does the incident handbook describe?",
    )

    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.supported is False
    assert candidate_calls == []


def test_unambiguous_stale_citation_uses_only_canonical_reownership(
    monkeypatch,
) -> None:
    query = "What is the incident retention period?"
    sources = [
        "The office closes at 6 PM.",
        "Incident records must be retained for 18 months.",
    ]
    answer = "- Incident records must be retained for 18 months [1]."
    plan = build_query_plan(query)
    original = citation_utils._canonical_supporting_spans
    calls: list[tuple[int, ...]] = []

    def counted(claim_text, source_indices, *args, **kwargs):
        calls.append(tuple(source_indices))
        return original(claim_text, source_indices, *args, **kwargs)

    monkeypatch.setattr(citation_utils, "_canonical_supporting_spans", counted)

    finalized = finalize_grounded_answer_detailed(
        answer,
        sources,
        query_text=query,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
    )

    assert finalized.answer == "- Incident records must be retained for 18 months [2]."
    assert calls == [(1,), (2,)]
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.claims[0].evidence_edges[0].support_reason == (
        "canonical_citation_reownership"
    )


def test_competing_version_blocks_reownership_before_alternative_proof(
    monkeypatch,
) -> None:
    query = "What retention applies under policy revision 2026?"
    sources = [
        "Policy revision 2025 retains records for 24 months.",
        "Policy revision 2026 retains records for 36 months.",
    ]
    answer = "Policy revision 2026 retains records for 36 months. [1]"
    plan = build_query_plan(query)
    original = citation_utils._canonical_supporting_spans
    calls: list[tuple[int, ...]] = []

    def counted(claim_text, source_indices, *args, **kwargs):
        calls.append(tuple(source_indices))
        return original(claim_text, source_indices, *args, **kwargs)

    monkeypatch.setattr(citation_utils, "_canonical_supporting_spans", counted)

    draft = build_server_validated_canonical_draft(
        answer,
        sources,
        query_text=query,
        slot_plan=plan.evidence_slot_plan,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        allow_source_owned_fallback=False,
    )

    assert draft is None
    assert calls == [(1,)]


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
    # The baseline proof must satisfy its all-required contract. The owner
    # slot remains available solely as an invalid replacement ownership value.
    slot_plan = EvidenceSlotPlan(slots=(duration_slot,))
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
        (
            "Receipts must be submitted within 30 days. [1]",
            "Receipts must be submitted after 30 days.",
        ),
        (
            "The operator may file the notice. [1]",
            "The operator must file the notice.",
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
