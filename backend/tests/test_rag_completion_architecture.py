from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.answer_spec import (
    AnswerShape,
    RenderedRecordProof,
    build_answer_spec,
)
from app.services.citation_utils import (
    _claim_evidence_answer,
    _latin_token_forms,
    build_extractive_fallback_answer,
    finalize_grounded_answer_detailed,
    validate_citation_coverage,
    validate_comparison_grounded_claims,
    validate_ordinary_semantic_grounded_claims,
)
from app.services.docling_parser import (
    DOCLING_FAILURE_MISSING_CANONICAL_PAGE,
    DoclingParseError,
    PageExtractionMetadata,
    ParsedDocument,
)
from app.services.evidence_slots import (
    ClaimEvidence,
    ClaimEvidenceAnswer,
    ClaimSupportState,
    RepairEligibility,
    RepairTrace,
    SlotAcquisitionTrace,
    SlotEvidenceBinding,
    SlotEvidenceState,
    SlotStatus,
)
from app.services.locator_resolver import (
    resolve_locator_plan_against_parents,
    resolve_locator_plan_with_kind_relaxation_against_parents,
)
from app.services.locator_navigation import (
    StructuralNavigationResult,
    StructuralNavigationStatus,
)
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.query_transformer import TransformedQuery
from app.services.rag_pipeline import (
    RerankedResult,
    _bind_parent_slots,
    _retrieve_comparison_evidence,
    _retrieve_planned_slot_evidence,
    _slot_binding_for_parent,
    annotate_result_with_slot_plan,
)
from app.services.vector_search import MatchedChildChunk, RetrievedParentChunk
from app.services.chunking import StructuredTextSegment
from app.utils.document_structure import (
    LocatorResolutionStatus,
    build_locator_plan,
)
from app.utils.query_intent import QueryIntent, classify_query
from app.utils.text_normalization import extract_normalized_identifiers


def _parent(parent_id: str, text: str, *, document_id: str = "doc-a") -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        document_id=document_id,
        document_name=f"{document_id}.pdf",
        ingestion_run_id="run-active",
        text=text,
        best_child_similarity=0.88,
        best_vector_similarity=0.88,
        best_hybrid_score=0.88,
    )


def test_slot_plan_is_stable_and_builds_subject_property_matrix() -> None:
    query = "Compare Amber service target and Birch service target including channel"

    first = build_query_plan(query).evidence_slot_plan
    second = build_query_plan(query).evidence_slot_plan

    assert first.to_dict() == second.to_dict()
    assert first.decomposition_reason == "comparison_subject_property_matrix"
    assert {(slot.subject, slot.property) for slot in first.slots} == {
        ("Amber", "service target"),
        ("Amber", "channel"),
        ("Birch", "service target"),
        ("Birch", "channel"),
    }
    assert len(set(first.required_slot_ids)) == 4
    assert first.requires_slot_acquisition is True


def test_three_way_comparison_is_bounded_to_six_slots() -> None:
    query = "Compare Amber, Birch, and Cedar including status and channel"
    plan = build_query_plan(query)

    assert plan.comparison_plan is not None
    assert plan.comparison_plan.is_valid is True
    assert plan.comparison_plan.terms == ("Amber", "Birch", "Cedar")
    assert len(plan.evidence_slot_plan.required_slots) == 6
    assert plan.evidence_slot_plan.overflowed is False


def test_collection_descriptor_is_not_part_of_comparison_identity() -> None:
    classification = classify_query("Compare storage and retention records")

    assert classification.comparison_plan is not None
    assert classification.comparison_plan.terms == ("storage", "retention")
    assert classification.comparison_plan.requested_properties == ()


def test_explicit_count_is_preserved_as_completeness_requirement() -> None:
    slot_plan = build_query_plan(
        "What are the 3 main rules for delegated access?"
    ).evidence_slot_plan

    assert slot_plan.expected_result_count == 3
    assert slot_plan.required_slots[0].expected_cardinality == "exact:3"


@pytest.mark.parametrize(
    ("query", "shape", "operation"),
    [
        ("Summarize the incident escalation policy", AnswerShape.SUMMARY, "summarize"),
        ("Compare the Amber and Birch workflows", AnswerShape.COMPARISON, "compare"),
    ],
)
def test_high_level_operations_take_precedence_over_record_nouns(
    query: str,
    shape: AnswerShape,
    operation: str,
) -> None:
    classification = classify_query(query)
    spec = build_answer_spec(query, classification)

    assert spec.answer_shape is shape
    assert spec.operation == operation


def test_which_record_is_singular_and_keeps_requested_fields() -> None:
    query = "Which staff record has quota 81 and what is its status?"
    spec = build_answer_spec(query, classify_query(query))

    assert spec.answer_shape is AnswerShape.RECORD
    assert spec.cardinality == "one"
    # The numeric quota is a record-selection predicate; only the explicitly
    # requested status remains an output field under the obligation contract.
    assert {field.key for field in spec.requested_fields} >= {"status"}
    assert "quota" not in {field.key for field in spec.requested_fields}


def test_false_prose_identifiers_are_rejected_but_real_aliases_survive() -> None:
    assert extract_normalized_identifiers(
        "quota 81, control 17, and records created in 2026"
    ) == set()
    assert extract_normalized_identifiers(
        "GE014 GE 01 4 GE-014 ge014 Ge-014"
    ) == {"GE014"}


def test_slot_owned_repair_renders_each_required_acquired_slot() -> None:
    query = "What is the launch date, and what is the delivery owner?"
    plan = build_query_plan(query).evidence_slot_plan
    source = "Launch date: 14 March. Delivery owner: Operations."
    surfaces = ("Launch date: 14 March", "Delivery owner: Operations")
    bindings = tuple(
        SlotEvidenceBinding(
            slot_id=slot.slot_id,
            evidence_id="shared-repair",
            source_unit_id=f"shared-repair:span:{source.index(surface)}:{source.index(surface) + len(surface)}",
            parent_id="shared-repair",
            raw_surface=surface,
            start_offset=source.index(surface),
            end_offset=source.index(surface) + len(surface),
            binding_kind="validated_parent_span",
        )
        for slot, surface in zip(plan.required_slots, surfaces)
    )
    parent = replace(
        _parent("shared-repair", source),
        evidence_slot_ids=plan.required_slot_ids,
        slot_evidence_bindings=bindings,
    )

    repaired = build_extractive_fallback_answer(
        query,
        [source],
        evidence_slot_plan=plan,
        source_metadata=[parent],
    )

    assert repaired is not None
    assert "Launch date: 14 March" in repaired
    assert "Delivery owner: Operations" in repaired
    assert validate_citation_coverage(repaired, 1) is True
    assert build_extractive_fallback_answer(
        query,
        [source],
        evidence_slot_plan=plan,
        source_metadata=[_parent("unowned", source)],
    ) is None


@pytest.mark.asyncio
async def test_coordinated_slot_acquisition_deduplicates_shared_evidence() -> None:
    plan = build_query_plan(
        "What is the launch date, and what is the delivery owner?"
    ).evidence_slot_plan
    shared = _parent(
        "shared",
        "Launch date: 14 March. Delivery owner: Operations.",
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        return_value=[[0.1, 0.2] for _ in plan.acquisition_queries]
    )

    async def retrieve(**_kwargs: object) -> RerankedResult:
        return RerankedResult(
            parent_chunks=[shared],
            surviving_texts=[shared.text],
            retrieval_count=2,
            evidence_count=1,
        )

    with (
        patch("app.services.rag_pipeline.get_embedding_service", return_value=embedder),
        patch("app.services.rag_pipeline.retrieve_and_rerank", side_effect=retrieve),
    ):
        result = await _retrieve_planned_slot_evidence(
            evidence_slot_plan=plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
        )

    assert result.decision == "slot_coverage_complete"
    assert [parent.id for parent in result.parent_chunks] == ["shared"]
    assert set(result.parent_chunks[0].evidence_slot_ids) == set(
        plan.required_slot_ids
    )
    assert result.slot_acquisition_trace is not None
    assert all(
        state.status is SlotStatus.ACQUIRED
        for state in result.slot_acquisition_trace.states
    )


@pytest.mark.asyncio
async def test_coordinated_slot_acquisition_fails_when_one_slot_is_missing() -> None:
    plan = build_query_plan(
        "What is the launch date, and what is the delivery owner?"
    ).evidence_slot_plan
    evidence = _parent("date", "Launch date: 14 March.")
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        return_value=[[0.1, 0.2] for _ in plan.acquisition_queries]
    )

    async def retrieve(**kwargs: object) -> RerankedResult:
        query = str(kwargs["query_text"])
        parents = [] if "delivery owner" in query.casefold() else [evidence]
        return RerankedResult(
            parent_chunks=parents,
            surviving_texts=[parent.text for parent in parents],
            retrieval_count=2,
            evidence_count=len(parents),
        )

    with (
        patch("app.services.rag_pipeline.get_embedding_service", return_value=embedder),
        patch("app.services.rag_pipeline.retrieve_and_rerank", side_effect=retrieve),
    ):
        result = await _retrieve_planned_slot_evidence(
            evidence_slot_plan=plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
        )

    assert result.decision == "required_slot_unavailable"
    assert result.parent_chunks == []
    assert result.slot_acquisition_trace is not None
    assert len(result.slot_acquisition_trace.unavailable_slot_ids) == 1
    assert len(result.slot_acquisition_trace.canonical_evidence_slices) == 1
    assert {
        binding.slot_id
        for binding in result.slot_acquisition_trace.canonical_evidence_slices
    } == {
        state.slot_id
        for state in result.slot_acquisition_trace.states
        if state.status is SlotStatus.ACQUIRED
    }
    trace_payload = result.slot_acquisition_trace.to_dict()
    missing_slot_id = result.slot_acquisition_trace.unavailable_slot_ids[0]
    assert trace_payload["per_slot_gated_parent_ids"][missing_slot_id] == []
    assert (
        trace_payload["per_slot_binding_rejection_reason"][missing_slot_id]
        == "no_gated_parent"
    )


@pytest.mark.asyncio
async def test_sibling_obligation_parent_can_supply_exact_missing_slot_binding() -> None:
    plan = build_query_plan(
        "What is the launch date, and what is the delivery owner?"
    ).evidence_slot_plan
    wrong_launch = _parent("wrong-launch", "Launch planning discussion only.")
    shared = _parent(
        "shared-record",
        "Launch date: 14 March.\nDelivery owner: Operations.",
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        return_value=[[0.1, 0.2] for _ in plan.acquisition_queries]
    )

    async def retrieve(**kwargs: object) -> RerankedResult:
        query_text = str(kwargs["query_text"])
        parents = [shared] if "delivery owner" in query_text.casefold() else [wrong_launch]
        return RerankedResult(
            parent_chunks=parents,
            surviving_texts=[parent.text for parent in parents],
            retrieval_count=2,
            evidence_count=len(parents),
        )

    with (
        patch("app.services.rag_pipeline.get_embedding_service", return_value=embedder),
        patch("app.services.rag_pipeline.retrieve_and_rerank", side_effect=retrieve),
    ):
        result = await _retrieve_planned_slot_evidence(
            evidence_slot_plan=plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
        )

    assert result.decision == "slot_coverage_complete"
    assert [parent.id for parent in result.parent_chunks] == ["shared-record"]
    assert result.slot_acquisition_trace is not None
    assert {
        state.slot_id
        for state in result.slot_acquisition_trace.states
        if state.status is SlotStatus.ACQUIRED
    } == set(plan.required_slot_ids)


def test_hydrated_siblings_prefer_exact_property_surface_over_other_typed_values() -> None:
    plan = build_query_plan(
        "What is the Project Atlas delivery window, and what is its status?"
    ).evidence_slot_plan
    delivery_slot = next(
        slot for slot in plan.required_slots if slot.property == "delivery_window"
    )
    parent = replace(
        _parent(
            "atlas-parent",
            "Project Atlas Delivery Brief\n"
            "The target delivery window is 14 calendar days.\n"
            "Review cadence is 7 days.",
        ),
        source_children=[
            MatchedChildChunk(
                id="delivery-child",
                parent_id="atlas-parent",
                document_id="doc-a",
                chunk_index=1,
                text="The target delivery window is 14 calendar days.",
            ),
            MatchedChildChunk(
                id="review-child",
                parent_id="atlas-parent",
                document_id="doc-a",
                chunk_index=2,
                text="Review cadence is 7 days.",
            ),
        ],
    )

    bindings = _slot_binding_for_parent(parent, delivery_slot)

    assert [binding.raw_surface for binding in bindings] == [
        "The target delivery window is 14 calendar days."
    ]


@pytest.mark.asyncio
async def test_binding_lineage_preserves_rejected_parent_children_without_changing_fail_closed_result() -> None:
    query = "What is the launch date, and what is the delivery owner?"
    plan = build_query_plan(query).evidence_slot_plan
    launch_slot, owner_slot = plan.required_slots
    launch = _bind_parent_slots(
        _parent("bound-date", "Launch date: 14 March."),
        (launch_slot,),
    )
    rejected = replace(
        _parent("rejected-owner", "Delivery planning notes."),
        matched_children=[
            MatchedChildChunk(
                id="matched-owner-child",
                parent_id="rejected-owner",
                document_id="doc-1",
                chunk_index=1,
                text="Delivery planning notes.",
                similarity=0.9,
            )
        ],
        source_children=[
            MatchedChildChunk(
                id="active-owner-child",
                parent_id="rejected-owner",
                document_id="doc-1",
                chunk_index=2,
                text="Planning notes continue.",
                similarity=0.0,
            )
        ],
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        return_value=[[0.1, 0.2] for _ in plan.acquisition_queries]
    )

    async def retrieve(**kwargs: object) -> RerankedResult:
        query_text = str(kwargs["query_text"])
        parents = [rejected] if "delivery owner" in query_text.casefold() else [launch]
        return RerankedResult(
            parent_chunks=parents,
            surviving_texts=[parent.text for parent in parents],
            retrieval_count=2,
            evidence_count=len(parents),
        )

    with (
        patch("app.services.rag_pipeline.get_embedding_service", return_value=embedder),
        patch("app.services.rag_pipeline.retrieve_and_rerank", side_effect=retrieve),
    ):
        result = await _retrieve_planned_slot_evidence(
            evidence_slot_plan=plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
        )

    assert result.decision == "required_slot_unavailable"
    assert result.parent_chunks == []
    assert result.surviving_texts == []
    assert result.slot_acquisition_trace is not None
    payload = result.slot_acquisition_trace.to_dict()
    assert payload["per_slot_gated_parent_ids"][owner_slot.slot_id] == [
        "rejected-owner"
    ]
    assert payload["per_parent_matched_child_ids"]["rejected-owner"] == [
        "matched-owner-child"
    ]
    assert payload["per_parent_active_source_child_ids"]["rejected-owner"] == [
        "active-owner-child"
    ]
    assert (
        payload["per_slot_binding_rejection_reason"][owner_slot.slot_id]
        == "source_units_failed_slot_contract"
    )


def test_reannotation_explains_partial_binding_removed_by_fail_closed_peer() -> None:
    plan = build_query_plan(
        "What is the launch date, and what is the delivery owner?"
    ).evidence_slot_plan
    bound_slot, missing_slot = plan.required_slots
    partial = SlotEvidenceBinding(
        slot_id=bound_slot.slot_id,
        evidence_id="parent-1",
        source_unit_id="child-1",
        parent_id="parent-1",
        raw_surface="Launch date: 14 March.",
    )
    prior_trace = SlotAcquisitionTrace(
        states=(
            SlotEvidenceState(
                slot_id=bound_slot.slot_id,
                status=SlotStatus.ACQUIRED,
                evidence_ids=("parent-1",),
            ),
            SlotEvidenceState(
                slot_id=missing_slot.slot_id,
                status=SlotStatus.UNAVAILABLE,
            ),
        ),
        canonical_evidence_slices=(partial,),
        per_slot_gated_parent_ids=(
            (bound_slot.slot_id, ("parent-1",)),
            (missing_slot.slot_id, ("parent-2",)),
        ),
        per_slot_binding_rejection_reason=(
            (missing_slot.slot_id, "source_units_failed_slot_contract"),
        ),
    )

    result = annotate_result_with_slot_plan(
        RerankedResult(
            parent_chunks=[],
            surviving_texts=[],
            decision="required_slot_unavailable",
            slot_acquisition_trace=prior_trace,
        ),
        plan,
    )

    assert result.parent_chunks == []
    assert result.decision == "required_slot_unavailable"
    assert result.slot_acquisition_trace is not None
    reasons = result.slot_acquisition_trace.to_dict()[
        "per_slot_binding_rejection_reason"
    ]
    assert reasons == {
        bound_slot.slot_id: "required_peer_slot_unavailable_fail_closed",
        missing_slot.slot_id: "source_units_failed_slot_contract",
    }


@pytest.mark.asyncio
async def test_high_ranked_unbound_parent_is_excluded_from_generation_context() -> None:
    query = "What is the launch date, and what is the delivery owner?"
    plan = build_query_plan(query).evidence_slot_plan
    source = "Launch date: 14 March. Delivery owner: Operations."
    bound = _bind_parent_slots(_parent("bound", source), plan.required_slots)
    unbound = replace(
        _parent(
            "unbound",
            "The requested launch and delivery discussion is in an unrelated note.",
        ),
        best_child_similarity=0.99,
        evidence_slot_ids=plan.required_slot_ids,
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        return_value=[[0.1, 0.2] for _ in plan.acquisition_queries]
    )

    async def retrieve(**_kwargs: object) -> RerankedResult:
        return RerankedResult(
            parent_chunks=[unbound, bound],
            surviving_texts=[unbound.text, bound.text],
            retrieval_count=2,
            evidence_count=2,
        )

    with (
        patch("app.services.rag_pipeline.get_embedding_service", return_value=embedder),
        patch("app.services.rag_pipeline.retrieve_and_rerank", side_effect=retrieve),
    ):
        result = await _retrieve_planned_slot_evidence(
            evidence_slot_plan=plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
        )

    assert result.decision == "slot_coverage_complete"
    assert [parent.id for parent in result.parent_chunks] == ["bound"]
    assert result.surviving_texts == [source]
    assert result.slot_acquisition_trace is not None
    assert all(
        binding.evidence_id == "bound"
        for binding in result.slot_acquisition_trace.canonical_evidence_slices
    )


@pytest.mark.asyncio
async def test_one_bound_slot_and_one_missing_slot_return_empty_fail_closed_context() -> None:
    query = "What is the launch date, and what is the delivery owner?"
    plan = build_query_plan(query).evidence_slot_plan
    bound = _bind_parent_slots(
        _parent("bound-date", "Launch date: 14 March."),
        plan.required_slots,
    )
    unbound = replace(
        _parent("unbound-owner", "The requested delivery discussion is mentioned here."),
        best_child_similarity=0.99,
        evidence_slot_ids=plan.required_slot_ids,
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        return_value=[[0.1, 0.2] for _ in plan.acquisition_queries]
    )

    async def retrieve(**kwargs: object) -> RerankedResult:
        query_text = str(kwargs["query_text"])
        parents = [unbound] if "delivery owner" in query_text.casefold() else [bound]
        return RerankedResult(
            parent_chunks=parents,
            surviving_texts=[parent.text for parent in parents],
            retrieval_count=1,
            evidence_count=len(parents),
        )

    with (
        patch("app.services.rag_pipeline.get_embedding_service", return_value=embedder),
        patch("app.services.rag_pipeline.retrieve_and_rerank", side_effect=retrieve),
    ):
        result = await _retrieve_planned_slot_evidence(
            evidence_slot_plan=plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
        )

    assert result.decision == "required_slot_unavailable"
    assert result.parent_chunks == []
    assert result.surviving_texts == []
    assert result.slot_acquisition_trace is not None
    assert len(result.slot_acquisition_trace.unavailable_slot_ids) == 1


@pytest.mark.asyncio
async def test_comparison_acquires_every_subject_property_slot() -> None:
    query = "Compare RX-101 and RX-202 including status and quota"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    sources = {
        "RX-101": _parent(
            "rx-101",
            "RX-101\nStatus: Approved\nQuota: 12",
            document_id="doc-rx-101",
        ),
        "RX-202": _parent(
            "rx-202",
            "RX-202\nStatus: Pending\nQuota: 18",
            document_id="doc-rx-202",
        ),
    }
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        return_value=[[0.2, 0.3] for _ in slot_plan.acquisition_queries]
    )
    observed_queries: list[str] = []

    async def retrieve(**kwargs: object) -> RerankedResult:
        retrieval_query = str(kwargs["query_text"])
        observed_queries.append(retrieval_query)
        subject = "RX-101" if "RX-101" in retrieval_query else "RX-202"
        parent = sources[subject]
        return RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
            retrieval_count=3,
            evidence_count=1,
        )

    with (
        patch("app.services.rag_pipeline.get_embedding_service", return_value=embedder),
        patch("app.services.rag_pipeline.retrieve_and_rerank", side_effect=retrieve),
    ):
        result = await _retrieve_comparison_evidence(
            comparison_terms=query_plan.comparison_plan.terms,
            comparison_plan=query_plan.comparison_plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
            evidence_slot_plan=slot_plan,
        )

    assert result.decision == "comparison_balanced"
    assert len(observed_queries) == 4
    assert all(any(field in item for field in ("status", "quota")) for item in observed_queries)
    assert result.slot_acquisition_trace is not None
    assert len(result.slot_acquisition_trace.states) == 4
    for subject, parent in sources.items():
        selected = next(item for item in result.parent_chunks if item.id == parent.id)
        assert set(selected.evidence_slot_ids) == set(
            slot_plan.slot_ids_for_subject(subject)
        )


@pytest.mark.asyncio
async def test_comparison_property_slot_does_not_accept_subject_only_evidence() -> None:
    query = "Compare RX-101 and RX-202 including status and quota"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    sources = {
        "RX-101": _parent("rx-101", "RX-101\nStatus: Approved"),
        "RX-202": _parent("rx-202", "RX-202\nStatus: Pending"),
    }
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        return_value=[[0.2, 0.3] for _ in slot_plan.acquisition_queries]
    )

    async def retrieve(**kwargs: object) -> RerankedResult:
        retrieval_query = str(kwargs["query_text"])
        subject = "RX-101" if "RX-101" in retrieval_query else "RX-202"
        parent = sources[subject]
        return RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
            retrieval_count=2,
            evidence_count=1,
        )

    with (
        patch("app.services.rag_pipeline.get_embedding_service", return_value=embedder),
        patch("app.services.rag_pipeline.retrieve_and_rerank", side_effect=retrieve),
    ):
        result = await _retrieve_comparison_evidence(
            comparison_terms=query_plan.comparison_plan.terms,
            comparison_plan=query_plan.comparison_plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
            evidence_slot_plan=slot_plan,
        )

    assert result.decision == "comparison_operand_not_grounded"
    assert result.parent_chunks == []
    assert result.slot_acquisition_trace is not None
    assert len(result.slot_acquisition_trace.unavailable_slot_ids) == 2


@pytest.mark.asyncio
async def test_comparison_rebinds_all_operands_from_shared_candidate_pool() -> None:
    query = "Compare Alert acknowledgement and Retention"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    shared = _parent(
        "service-table",
        "Alert acknowledgement: 30 minutes\nRetention: 18 months",
    )
    unrelated = _parent("unrelated", "Alert escalation notes only.")
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        return_value=[[0.2, 0.3] for _ in slot_plan.acquisition_queries]
    )

    async def retrieve(**kwargs: object) -> RerankedResult:
        retrieval_query = str(kwargs["query_text"])
        parents = [shared] if "Retention" in retrieval_query else [unrelated]
        return RerankedResult(
            parent_chunks=parents,
            surviving_texts=[parent.text for parent in parents],
            retrieval_count=2,
            evidence_count=len(parents),
        )

    with (
        patch("app.services.rag_pipeline.get_embedding_service", return_value=embedder),
        patch("app.services.rag_pipeline.retrieve_and_rerank", side_effect=retrieve),
    ):
        result = await _retrieve_comparison_evidence(
            comparison_terms=query_plan.comparison_plan.terms,
            comparison_plan=query_plan.comparison_plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
            evidence_slot_plan=slot_plan,
        )

    assert result.decision == "comparison_balanced"
    assert [parent.id for parent in result.parent_chunks] == ["service-table"]
    assert result.slot_acquisition_trace is not None
    assert result.slot_acquisition_trace.unavailable_slot_ids == ()


def test_structural_kind_recovery_requires_one_unique_candidate() -> None:
    plan = build_locator_plan("อธิบายหมวดที่ 4")
    unique = _parent("article-4", "ข้อ 4 การเก็บรักษาข้อมูล")

    recovered = resolve_locator_plan_with_kind_relaxation_against_parents(
        plan,
        [unique],
    )

    assert recovered.status is LocatorResolutionStatus.RESOLVED
    assert recovered.resolutions[0].mention.kind == "section"
    assert "kind_relaxed" in recovered.resolutions[0].reason
    assert recovered.resolutions[0].selected_scopes == ()


def test_section_locator_accepts_visible_section_identity_on_ordinal_heading() -> None:
    plan = build_locator_plan("What does section 12 say?")
    candidate = _parent(
        "governance-12",
        "12. Governance section 12\nControl 12 retains records for 18 months.",
    )

    resolved = resolve_locator_plan_against_parents(plan, [candidate])

    assert resolved.status is LocatorResolutionStatus.RESOLVED
    assert resolved.resolutions[0].mention.kind == "section"
    assert resolved.resolutions[0].selected[0].kind == "ordinal"
    assert resolved.resolutions[0].reason == "section_ordinal_visible_kind_relaxed"


def test_structural_kind_recovery_keeps_duplicate_ordinals_ambiguous() -> None:
    plan = build_locator_plan("อธิบายหมวดที่ 4")
    parents = [
        _parent("article-4", "ข้อ 4 การเก็บรักษาข้อมูล"),
        replace(
            _parent("chapter-4", "บทที่ 4 การทำลายข้อมูล"),
            document_id="doc-b",
        ),
    ]

    recovered = resolve_locator_plan_with_kind_relaxation_against_parents(
        plan,
        parents,
    )

    assert recovered.status is LocatorResolutionStatus.AMBIGUOUS
    assert len(recovered.resolutions[0].candidates) == 2


@pytest.mark.asyncio
async def test_orchestrator_recovers_one_kind_mismatched_semantic_candidate() -> None:
    candidate = _parent(
        "article-4",
        "ข้อ 4 การเก็บรักษาข้อมูลต้องใช้การเข้ารหัส",
    )

    async def resolve(plan, **_kwargs: object):
        return resolve_locator_plan_against_parents(plan, [])

    navigation_statuses: list[LocatorResolutionStatus] = []

    async def navigate(plan, **_kwargs: object) -> StructuralNavigationResult:
        navigation_statuses.append(plan.status)
        if plan.status is LocatorResolutionStatus.NOT_FOUND:
            return StructuralNavigationResult(
                status=StructuralNavigationStatus.NOT_FOUND,
                reason="exact_kind_not_found",
            )
        return StructuralNavigationResult(
            status=StructuralNavigationStatus.SUFFICIENT,
            parent_chunks=(candidate,),
            reason="unique_recovered_scope",
            context_chars=len(candidate.text),
            context_budget_chars=10_000,
        )

    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[candidate],
            surviving_texts=[candidate.text],
            retrieval_count=2,
            evidence_count=1,
        )
    )
    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1, 0.2])
    query = "อธิบายหมวดที่ 4 เรื่องการเก็บรักษาข้อมูล"
    query_plan = build_query_plan(query)
    candidate = replace(
        candidate,
        slot_evidence_bindings=tuple(
            SlotEvidenceBinding(
                slot_id=slot.slot_id,
                evidence_id=candidate.id,
                source_unit_id="validated-article-4",
                parent_id=candidate.id,
                document_id=candidate.document_id,
                raw_surface=candidate.text,
                structural_scope_surface=candidate.text,
                binding_kind="validated_structural_span",
            )
            for slot in query_plan.evidence_slot_plan.required_slots
        ),
    )
    retrieve.return_value = RerankedResult(
        parent_chunks=[candidate],
        surviving_texts=[candidate.text],
        retrieval_count=2,
        evidence_count=1,
    )

    transform = AsyncMock(
        side_effect=lambda value: TransformedQuery(
            original_query=value,
            canonical_query=value,
            lexical_query=value,
            keywords=[],
            used_llm=False,
            transform_reason="test",
        )
    )

    result = await plan_and_retrieve(
        user_query=query,
        organization_id="org-a",
        bot_id="bot-a",
        transform_fn=transform,
        embedding_service_factory=lambda: embedder,
        retrieve_fn=retrieve,
        locator_resolver_fn=AsyncMock(side_effect=resolve),
        locator_navigation_fn=AsyncMock(side_effect=navigate),
        context_budget_chars=10_000,
        rollout_mode="candidate",
        rollout_percent=100,
    )

    assert navigation_statuses == [
        LocatorResolutionStatus.NOT_FOUND,
        LocatorResolutionStatus.RESOLVED,
    ]
    assert result.rag_result.structural_recovery_status == "recovered"
    assert result.rag_result.parent_chunks
    assert "หมวดที่ 4" not in retrieve.call_args.kwargs["evidence_query_text"]
    assert " 4 " in f" {transform.await_args.args[0]} "
    assert "หมวดที่ 4" not in transform.await_args.args[0]


def test_inflection_forms_only_remove_a_genuinely_doubled_consonant() -> None:
    assert _latin_token_forms("pricing") == {"pricing", "pric"}
    assert _latin_token_forms("planning") == {"planning", "plann", "plan"}


def test_semantic_scalar_uses_query_framing_without_weakening_literals() -> None:
    query = "What is the retention limit?"
    source = "Retention window: 24 hours."
    answer = "- The retention limit is 24 hours. [1]"

    finalized = finalize_grounded_answer_detailed(
        answer,
        [source],
        query_text=query,
        query_intent=QueryIntent.FACT_QA,
    )

    assert finalized.answer == answer
    assert validate_ordinary_semantic_grounded_claims(
        "- The retention limit is 48 hours. [1]",
        [source],
        query_text=query,
    ) is False
    assert validate_ordinary_semantic_grounded_claims(
        "- The retention limit must not be 24 hours. [1]",
        [source],
        query_text=query,
    ) is False


def test_fact_qa_summary_accepts_supported_semantic_claims() -> None:
    query = "Summarize why the escalation path requires two approvals."
    source = "The escalation path requires two independent approvals before release."
    answer = "- Escalation requires two independent approvals before release. [1]"
    classification = classify_query(query)

    assert classification.intent is QueryIntent.FACT_QA
    finalized = finalize_grounded_answer_detailed(
        answer,
        [source],
        query_text=query,
        query_intent=classification.intent,
        answer_spec=build_answer_spec(query, classification),
    )

    assert finalized.answer == answer


def test_excluded_decision_basis_cannot_produce_a_positive_conclusion() -> None:
    query = "Can access be approved without the risk score?"
    source = "Access can be approved only when the risk score is Green."

    finalized = finalize_grounded_answer_detailed(
        "- Access can be approved. [1]",
        [source],
        query_text=query,
        query_intent=QueryIntent.FACT_QA,
    )

    assert finalized.answer is None


def test_comparison_claim_contract_tracks_each_requested_property() -> None:
    query = "Compare RX-101 and RX-202 including status and quota"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    source_a = "RX-101\nStatus: Approved\nQuota: 12"
    source_b = "RX-202\nStatus: Pending\nQuota: 18"
    parent_a = replace(
        _parent("parent-a", source_a),
        evidence_slot_ids=slot_plan.slot_ids_for_subject("RX-101"),
    )
    parent_b = replace(
        _parent("parent-b", source_b, document_id="doc-b"),
        evidence_slot_ids=slot_plan.slot_ids_for_subject("RX-202"),
    )
    trace = {
        "resolution_status": "comparison_coverage_complete",
        "relation": "general",
        "operands": ["RX-101", "RX-202"],
        "operand_evidence_ids": [[parent_a.id], [parent_b.id]],
        "operand_coverage": [True, True],
    }
    complete = (
        "- RX-101: Status Approved [1]\n"
        "- RX-101: Quota 12 [1]\n"
        "- RX-202: Status Pending [2]\n"
        "- RX-202: Quota 18 [2]"
    )

    finalized = finalize_grounded_answer_detailed(
        complete,
        [source_a, source_b],
        source_metadata=[parent_a, parent_b],
        query_text=query,
        query_intent=QueryIntent.COMPARISON,
        answer_spec=query_plan.answer_spec,
        evidence_slot_plan=slot_plan,
        comparison_trace=trace,
    )

    assert finalized.answer == complete
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.missing_slot_ids == ()

    partial = "- RX-101: Status Approved [1]\n- RX-202: Status Pending [2]"
    partial_validation = validate_comparison_grounded_claims(
        partial,
        [source_a, source_b],
        comparison_trace=trace,
        source_metadata=[parent_a, parent_b],
    )
    partial_claims = _claim_evidence_answer(
        partial,
        [source_a, source_b],
        query_text=query,
        slot_plan=slot_plan,
        source_metadata=[parent_a, parent_b],
        semantic=True,
        claims_prevalidated=bool(partial_validation["accepted"]),
        comparison_validation=partial_validation,
    )
    assert partial_claims is not None
    assert len(partial_claims.missing_slot_ids) == 2

    unsafe = complete.replace("Status Approved", "Status Rejected")
    unsafe_validation = validate_comparison_grounded_claims(
        unsafe,
        [source_a, source_b],
        comparison_trace=trace,
        source_metadata=[parent_a, parent_b],
    )
    assert unsafe_validation["accepted"] is False


def test_scoped_comparison_headings_assign_following_cited_claims() -> None:
    query = "Compare Alpha and Beta"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    source = "Alpha uses queued approval. Beta uses immediate approval."
    parent = replace(
        _parent("parent-comparison", source),
        evidence_slot_ids=slot_plan.required_slot_ids,
    )
    answer = (
        "Topic: Alpha\n"
        "Alpha uses queued approval. [1]\n\n"
        "Topic: Beta\n"
        "Beta uses immediate approval. [1]"
    )

    claims = _claim_evidence_answer(
        answer,
        [source],
        query_text=query,
        slot_plan=slot_plan,
        source_metadata=[parent],
        semantic=True,
        claims_prevalidated=True,
    )

    assert claims is not None
    assert claims.missing_slot_ids == ()
    assert len(claims.claims) == 2
    assert all(claim.support_state is ClaimSupportState.SUPPORTED for claim in claims.claims)

    comparison_validation = validate_comparison_grounded_claims(
        answer,
        [source],
        comparison_trace={
            "resolution_status": "comparison_coverage_complete",
            "relation": "general",
            "operands": ["Alpha", "Beta"],
            "operand_evidence_ids": [[parent.id], [parent.id]],
            "operand_coverage": [True, True],
        },
        source_metadata=[parent],
    )
    assert comparison_validation["accepted"] is True
    assert comparison_validation["operand_coverage"] == [True, True]
    assert validate_citation_coverage(answer, 1) is True
    assert validate_citation_coverage("Topic: Alpha\nUncited fact", 1) is False


def test_prevalidated_compound_record_credits_all_required_field_slots() -> None:
    query = "List each person and their role"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    assert slot_plan.decomposition_reason == "record_fields"
    source = "Avery Chen — Release manager"
    parent = _parent("parent-record", source)
    proof = RenderedRecordProof(
        claim_text="Avery Chen — Release manager",
        source_index=1,
        field_values=(
            ("name", "Avery Chen"),
            ("role", "Release manager"),
        ),
        supporting_values=(source,),
        identity="Avery Chen",
    )

    claims = _claim_evidence_answer(
        "- Avery Chen — Release manager [1]",
        [source],
        query_text=query,
        slot_plan=slot_plan,
        source_metadata=[parent],
        semantic=True,
        claims_prevalidated=True,
        record_validation=(proof,),
    )

    assert claims is not None
    assert claims.missing_slot_ids == ()
    assert set(claims.satisfied_slot_ids) == set(slot_plan.required_slot_ids)


def test_claim_rendering_requires_supported_complete_claims() -> None:
    claim = ClaimEvidence(
        claim_id="claim-a",
        slot_id="slot-a",
        text="Quota is 12",
        evidence_ids=("parent-a",),
        source_indices=(1,),
        support_state=ClaimSupportState.SUPPORTED,
    )
    answer = ClaimEvidenceAnswer(
        claims=(claim,),
        required_slot_ids=("slot-a",),
        satisfied_slot_ids=("slot-a",),
        completeness="complete",
    )

    assert answer.render() == "- Quota is 12 [1]"
    assert replace(
        answer,
        required_slot_ids=("slot-a", "slot-b"),
    ).render() is None


def test_repair_contract_allows_at_most_one_attempt() -> None:
    repair = RepairTrace(
        eligibility=RepairEligibility.ELIGIBLE,
        attempted=True,
        accepted=False,
        attempt_count=1,
        reason="citation_repair_failed",
    )

    assert repair.attempt_count == 1
    with pytest.raises(ValueError, match="bounded to one attempt"):
        RepairTrace(attempted=True, attempt_count=2)


def test_missing_evidence_is_not_repair_eligible() -> None:
    finalized = finalize_grounded_answer_detailed(
        "- The launch date is 14 March. [1]",
        ["The document describes archival categories only."],
        query_text="What is the launch date?",
        query_intent=QueryIntent.FACT_QA,
    )

    assert finalized.answer is None
    assert finalized.repair_trace.attempted is False
    assert finalized.repair_trace.attempt_count == 0


def test_extracted_nonempty_page_requires_canonical_segment_coverage() -> None:
    with pytest.raises(DoclingParseError) as exc_info:
        ParsedDocument(
            segments=[
                StructuredTextSegment(
                    text="Page one content",
                    page_start=1,
                    page_end=1,
                )
            ],
            text_char_count=len("Page one content"),
            page_count=2,
            extraction_profile=(
                PageExtractionMetadata(
                    page_number=1,
                    method="pymupdf_native",
                    quality_metrics={"canonical_block_count": 1},
                ),
                PageExtractionMetadata(
                    page_number=2,
                    method="pdfplumber_native_rescue",
                    quality_metrics={
                        "canonical_block_count": 2,
                        "source_block_ids": ["pdfplumber:p2:r0"],
                    },
                ),
            ),
        )

    assert exc_info.value.failure_kind == DOCLING_FAILURE_MISSING_CANONICAL_PAGE
    assert exc_info.value.failed_pages == (2,)


def test_genuinely_blank_profile_page_does_not_require_a_segment() -> None:
    parsed = ParsedDocument(
        segments=[
            StructuredTextSegment(
                text="Page one content",
                page_start=1,
                page_end=1,
            )
        ],
        text_char_count=len("Page one content"),
        page_count=2,
        extraction_profile=(
            PageExtractionMetadata(
                page_number=1,
                method="pymupdf_native",
                quality_metrics={"canonical_block_count": 1},
            ),
            PageExtractionMetadata(
                page_number=2,
                method="pymupdf_native",
                quality_metrics={"canonical_block_count": 0},
            ),
        ),
    )

    assert parsed.page_count == 2


def test_structural_value_preserves_explicit_property_owner() -> None:
    plan = build_query_plan(
        "ระบุ section 12 ในมาตรฐาน governance และบอกระยะเวลาของ control"
    ).evidence_slot_plan
    identity_slot = next(
        slot for slot in plan.required_slots if slot.property == "section_identity"
    )
    duration_slot = next(
        slot for slot in plan.required_slots if slot.property == "duration"
    )

    assert not any(
        constraint.kind == "owner.property"
        for constraint in identity_slot.source_constraints
    )
    assert [
        (constraint.kind, constraint.value)
        for constraint in duration_slot.source_constraints
        if constraint.kind == "owner.property"
    ] == [("owner.property", "control")]

    parent = RetrievedParentChunk(
        id="section-parent",
        document_id="governance-document",
        ingestion_run_id="active-run",
        text=(
            "12. Governance section 12\n\n"
            "12.1 Control objective\n\n"
            "Control 12: evidence must be retained for 18 months.\n\n"
            "ผู้รับผิดชอบหมวด 12 ต้องทบทวนผลทุก 12 วันทำการ\n\n"
            "12.2 Boundary note"
        ),
        structurally_required=True,
        structural_scope_id="section-12",
        structural_slice_id="section-12-slice",
    )

    bound = _bind_parent_slots(parent, plan.required_slots)
    duration_bindings = [
        binding
        for binding in bound.slot_evidence_bindings
        if binding.slot_id == duration_slot.slot_id
    ]

    assert [binding.raw_surface for binding in duration_bindings] == [
        "Control 12: evidence must be retained for 18 months."
    ]


def test_structural_heading_does_not_inherit_value_owner_phrase() -> None:
    plan = build_query_plan(
        "หา heading ของหน้าที่มี Control 7 และบอกจำนวนเดือน"
    ).evidence_slot_plan
    heading_slot = next(
        slot for slot in plan.required_slots if slot.property == "heading"
    )
    month_slot = next(
        slot for slot in plan.required_slots if slot.property == "month_count"
    )

    assert not any(
        constraint.kind == "owner.property"
        for constraint in heading_slot.source_constraints
    )

    parent = RetrievedParentChunk(
        id="section-parent",
        document_id="governance-document",
        ingestion_run_id="active-run",
        text=(
            "7. Governance section 7\n\n"
            "7.1 Control objective\n\n"
            "Control 7: evidence must be retained for 13 months.\n\n"
            "7.2 Boundary note"
        ),
        structurally_required=True,
        structural_scope_id="section-7",
        structural_slice_id="section-7-slice",
    )

    bound = _bind_parent_slots(parent, plan.required_slots)
    surfaces_by_slot = {
        binding.slot_id: binding.raw_surface
        for binding in bound.slot_evidence_bindings
    }

    assert surfaces_by_slot[heading_slot.slot_id] == "7. Governance section 7"
    assert surfaces_by_slot[month_slot.slot_id] == (
        "Control 7: evidence must be retained for 13 months."
    )


def test_structural_value_owner_can_select_local_thai_unit() -> None:
    plan = build_query_plan(
        "ระบุ section 12 และบอกระยะเวลาของผู้รับผิดชอบ"
    ).evidence_slot_plan
    duration_slot = next(
        slot for slot in plan.required_slots if slot.property == "duration"
    )
    parent = RetrievedParentChunk(
        id="section-parent",
        document_id="governance-document",
        ingestion_run_id="active-run",
        text=(
            "12. Governance section 12\n\n"
            "Control 12: evidence must be retained for 18 months.\n\n"
            "ผู้รับผิดชอบหมวด 12 ต้องทบทวนผลทุก 12 วันทำการ"
        ),
        structurally_required=True,
        structural_scope_id="section-12",
        structural_slice_id="section-12-slice",
    )

    bound = _bind_parent_slots(parent, plan.required_slots)
    duration_bindings = [
        binding
        for binding in bound.slot_evidence_bindings
        if binding.slot_id == duration_slot.slot_id
    ]

    assert [binding.raw_surface for binding in duration_bindings] == [
        "ผู้รับผิดชอบหมวด 12 ต้องทบทวนผลทุก 12 วันทำการ"
    ]


def test_unqualified_structural_duration_remains_ambiguous() -> None:
    plan = build_query_plan("ระบุ section 12 และบอกระยะเวลา").evidence_slot_plan
    duration_slot = next(
        slot for slot in plan.required_slots if slot.property == "duration"
    )
    parent = RetrievedParentChunk(
        id="section-parent",
        document_id="governance-document",
        ingestion_run_id="active-run",
        text=(
            "12. Governance section 12\n\n"
            "Control 12: evidence must be retained for 18 months.\n\n"
            "ผู้รับผิดชอบหมวด 12 ต้องทบทวนผลทุก 12 วันทำการ"
        ),
        structurally_required=True,
        structural_scope_id="section-12",
        structural_slice_id="section-12-slice",
    )

    assert not any(
        constraint.kind == "owner.property"
        for constraint in duration_slot.source_constraints
    )
    bound = _bind_parent_slots(parent, plan.required_slots)
    assert not any(
        binding.slot_id == duration_slot.slot_id
        for binding in bound.slot_evidence_bindings
    )
