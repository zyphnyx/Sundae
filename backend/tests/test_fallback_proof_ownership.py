from __future__ import annotations

from dataclasses import replace

import pytest

from app.services import citation_utils, grounded_answer
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    build_extractive_fallback_answer,
    build_server_validated_canonical_draft,
    canonical_candidate_fingerprint,
    finalize_grounded_answer_detailed,
    project_source_owned_reason,
    repair_cited_enumeration_modality,
)
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotEvidenceBinding, SlotRequirement
from app.services.grounded_answer import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    finalize_generated_answer,
)
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import TransformedQuery
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk


def _planned(
    query: str,
    sources: tuple[str, ...],
    *,
    authoritative: bool = True,
) -> PlannedRetrieval:
    plan = build_query_plan(query)
    parents: list[RetrievedParentChunk] = []
    for ordinal, source in enumerate(sources, start=1):
        parent = RetrievedParentChunk(
            id=f"parent-{ordinal}",
            document_id=f"document-{ordinal}",
            document_name=f"fixture-{ordinal}.pdf",
            chunk_index=ordinal - 1,
            text=source,
            page_start=ordinal,
            page_end=ordinal,
            best_child_similarity=0.9,
        )
        if authoritative:
            parent = replace(
                parent,
                slot_evidence_bindings=tuple(
                    SlotEvidenceBinding(
                        slot_id=slot.slot_id,
                        evidence_id=parent.id,
                        source_unit_id=f"{parent.id}:span:0:{len(source)}",
                        parent_id=parent.id,
                        raw_surface=source,
                        normalized_surface=source,
                        display_surface=source,
                        document_id=parent.document_id,
                        page_start=parent.page_start,
                        page_end=parent.page_end,
                        start_offset=0,
                        end_offset=len(source),
                        binding_kind="validated_parent_span",
                    )
                    for slot in plan.evidence_slot_plan.required_slots
                ),
            )
        parents.append(parent)
    return PlannedRetrieval(
        plan=plan,
        transformed_query=TransformedQuery(
            original_query=query,
            canonical_query=query,
            lexical_query=query,
            keywords=[],
            used_llm=False,
            transform_reason="test",
        ),
        query_embedding=[0.1],
        rag_result=RerankedResult(
            parent_chunks=parents,
            surviving_texts=list(sources),
            decision="reranked",
            retrieval_count=len(parents),
            evidence_count=len(parents),
        ),
    )


def _proof_attempt(candidate: str, status: str) -> dict[str, str]:
    return {
        "candidate_fingerprint": canonical_candidate_fingerprint(candidate),
        "status": status,
    }


def test_legal_enumeration_repair_requires_matching_cited_article() -> None:
    source = (
        "ข้อ ๑๑ มาตรการทางปกครองภายในอาจประกอบด้วย\n"
        "- การตักเตือนเป็นลายลักษณ์อักษร"
    )
    answer = "มาตรการทางปกครองภายในตามข้อ ๑๑ ประกอบด้วยการตักเตือน [1]"
    assert repair_cited_enumeration_modality(answer, [source]) == (
        "มาตรการทางปกครองภายในตามข้อ ๑๑ อาจประกอบด้วยการตักเตือน [1]"
    )
    assert repair_cited_enumeration_modality(answer, [source.replace("๑๑", "๑๒")]) is None
    assert repair_cited_enumeration_modality(answer.replace("[1]", "[2]"), [source]) is None


def test_reason_projection_requires_adjacent_source_cause_and_passes_final_proof() -> None:
    request = (
        "เหตุผลที่ระบบ LLM ในบริบทของภาครัฐต้องให้ความสำคัญกับ"
        "ความถูกต้องและการตรวจสอบย้อนกลับได้เป็นพิเศษ"
    )
    plan = EvidenceSlotPlan(slots=(EvidenceSlot(
        slot_id="reason-slot",
        subject="LLM",
        property="เหตุผล",
        request_text=request,
        retrieval_query=request,
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    ),))
    source = (
        "ปัญหานี้สำคัญในภาครัฐเนื่องจาก คำตอบที่คลาดเคลื่อนอาจกระทบสิทธิ"
        "ของประชาชนและการตัดสินใจของเจ้าหน้าที่ระบบ ที่ใช้LLMในบริบทนี้"
        "จึงต้องให้ความสำคัญกับความถูกต้องการตรวจ สอบย้อนกลับได้"
    )
    projected = project_source_owned_reason((source,), plan)
    assert projected is not None
    assert "คำตอบที่คลาดเคลื่อน" in projected
    finalized = finalize_grounded_answer_detailed(
        projected, [source], query_text=request, evidence_slot_plan=plan,
    )
    assert finalized.answer is not None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted
    assert project_source_owned_reason(
        (source.replace("เนื่องจาก", ""),), plan,
    ) is None


def test_rejected_candidate_and_literal_replacement_each_materialize_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = "What is the launch code?"
    source = "Launch code: AX-17."
    generated = "- Launch code: ZZ-99 [1]"
    planned = _planned(query, (source,))
    support_calls: list[str] = []
    materialization_calls: list[tuple[str, bool]] = []
    original_support = citation_utils._canonical_supporting_spans
    original_materialize = citation_utils._claim_evidence_answer

    def counted_support(claim, *args, **kwargs):
        support_calls.append(claim)
        return original_support(claim, *args, **kwargs)

    def counted_materialize(text, *args, **kwargs):
        materialization_calls.append((text, bool(kwargs.get("semantic"))))
        return original_materialize(text, *args, **kwargs)

    monkeypatch.setattr(citation_utils, "_canonical_supporting_spans", counted_support)
    monkeypatch.setattr(citation_utils, "_claim_evidence_answer", counted_materialize)
    draft = build_server_validated_canonical_draft(
        generated,
        [source],
        query_text=query,
        slot_plan=planned.plan.evidence_slot_plan,
        source_metadata=planned.rag_result.parent_chunks,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=planned.plan.answer_spec,
        allow_source_owned_fallback=False,
    )
    assert draft is None

    result = finalize_generated_answer(
        generated,
        planned,
        canonical_proof_attempt=_proof_attempt(generated, "rejected"),
    )

    assert result.strategy is GroundedAnswerStrategy.EXTRACTIVE_FALLBACK
    assert result.answer == "- Launch code: AX-17. [1]"
    assert len(support_calls) == 1
    assert materialization_calls == [
        (generated, True),
        ("- Launch code: AX-17. [1]", False),
    ]
    assert result.claim_answer is not None
    assert {
        edge.support_reason
        for claim in result.claim_answer.claims
        for edge in claim.evidence_edges
    } == {"exact_source_unit"}


def test_literal_fallback_uses_literal_proof_without_semantic_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = "What is the launch code?"
    source = "Launch code: AX-17."
    planned = _planned(query, (source,))
    fallback = build_extractive_fallback_answer(
        query,
        [source],
        answer_spec=planned.plan.answer_spec,
        evidence_slot_plan=planned.plan.evidence_slot_plan,
        source_metadata=planned.rag_result.parent_chunks,
    )
    assert fallback == "- Launch code: AX-17. [1]"
    monkeypatch.setattr(
        citation_utils,
        "_canonical_supporting_spans",
        lambda *_args, **_kwargs: pytest.fail("literal fallback used semantic proof"),
    )

    finalized = finalize_grounded_answer_detailed(
        fallback,
        [source],
        source_metadata=planned.rag_result.parent_chunks,
        query_text=query,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=planned.plan.answer_spec,
        evidence_slot_plan=planned.plan.evidence_slot_plan,
        literal_fallback=True,
    )

    assert finalized.answer == fallback
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert finalized.canonical_draft is not None
    assert finalized.canonical_draft.provenance_mode == "extractive_literal_fallback"


def test_unsupported_literal_fallback_still_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = "What is the launch code?"
    generated = "- Launch code: ZZ-99 [1]"
    planned = _planned(query, ("Launch code: AX-17.",))
    monkeypatch.setattr(
        grounded_answer,
        "build_extractive_fallback_answer",
        lambda *_args, **_kwargs: "- Launch code: INVENTED [1]",
    )

    result = finalize_generated_answer(
        generated,
        planned,
        canonical_proof_attempt=_proof_attempt(generated, "rejected"),
    )

    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.parent_chunks == ()


def test_wrong_source_literal_fallback_does_not_reown_citation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = "What is the launch code?"
    generated = "- Launch code: ZZ-99 [1]"
    sources = ("Launch code: AX-17.", "Cancellation code: CX-20.")
    planned = _planned(query, sources, authoritative=False)
    monkeypatch.setattr(
        grounded_answer,
        "build_extractive_fallback_answer",
        lambda *_args, **_kwargs: "- Cancellation code: CX-20. [1]",
    )

    result = finalize_generated_answer(
        generated,
        planned,
        canonical_proof_attempt=_proof_attempt(generated, "rejected"),
    )

    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.parent_chunks == ()


def test_invalid_draft_is_not_dropped_for_direct_semantic_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = "What is the launch code?"
    source = "Launch code: AX-17."
    answer = "- Launch code: AX-17 [1]"
    planned = _planned(query, (source,))
    draft = build_server_validated_canonical_draft(
        answer,
        [source],
        query_text=query,
        slot_plan=planned.plan.evidence_slot_plan,
        source_metadata=planned.rag_result.parent_chunks,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=planned.plan.answer_spec,
        allow_source_owned_fallback=False,
    )
    assert draft is not None
    edge = replace(draft.claims[0].evidence_edges[0], source_text="Launch code: ZZ-99.")
    corrupted = replace(
        draft,
        claims=(replace(draft.claims[0], evidence_edges=(edge,)),),
    )
    monkeypatch.setattr(
        citation_utils,
        "_canonical_supporting_spans",
        lambda *_args, **_kwargs: pytest.fail("invalid draft triggered semantic retry"),
    )

    finalized = finalize_grounded_answer_detailed(
        answer,
        [source],
        source_metadata=planned.rag_result.parent_chunks,
        query_text=query,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=planned.plan.answer_spec,
        evidence_slot_plan=planned.plan.evidence_slot_plan,
        canonical_draft=corrupted,
        prior_semantic_proof="supported",
    )

    assert finalized.answer is None
    assert finalized.rejection_reason == "invalid_canonical_draft"


def test_corrupt_proof_recovers_only_with_distinct_literal_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = "What is the launch code?"
    source = "Launch code: AX-17."
    generated = "Launch code: AX-17 [1]"
    planned = _planned(query, (source,))
    draft = build_server_validated_canonical_draft(
        generated,
        [source],
        query_text=query,
        slot_plan=planned.plan.evidence_slot_plan,
        source_metadata=planned.rag_result.parent_chunks,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=planned.plan.answer_spec,
        allow_source_owned_fallback=False,
    )
    assert draft is not None
    edge = replace(draft.claims[0].evidence_edges[0], source_index=2)
    corrupted = replace(
        draft,
        claims=(replace(draft.claims[0], evidence_edges=(edge,)),),
    )
    monkeypatch.setattr(
        citation_utils,
        "_canonical_supporting_spans",
        lambda *_args, **_kwargs: pytest.fail("corrupt proof re-proved generated candidate"),
    )

    result = finalize_generated_answer(
        generated,
        planned,
        canonical_draft=corrupted,
        canonical_proof_attempt=_proof_attempt(generated, "supported"),
    )

    assert result.strategy is GroundedAnswerStrategy.EXTRACTIVE_FALLBACK
    assert result.answer == "- Launch code: AX-17. [1]"
    assert result.answer != generated
