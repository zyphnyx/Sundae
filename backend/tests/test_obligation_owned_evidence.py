from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification, build_answer_spec
from app.services.citation_utils import (
    _canonical_typed_edge_proves_slot,
    build_extractive_fallback_answer,
    build_slot_owned_canonical_draft,
    finalize_grounded_answer_detailed,
)
from app.services.grounded_answer import SOURCE_QUALITY_WARNING, finalize_generated_answer
from app.services.evidence_slots import (
    CanonicalAnswerDraft,
    CanonicalClaimDraft,
    EvidenceEdge,
    EvidenceSlot,
    EvidenceSlotPlan,
    SlotAcquisitionTrace,
    SlotEvidenceBinding,
    SlotInvariant,
    SlotRequirement,
    build_evidence_slot_plan,
)
from app.services.llm_generator import normalize_grounded_refusal
from app.services.query_orchestrator import build_query_plan
from app.services.rag_pipeline import (
    RerankedResult,
    _bind_parent_slots,
    _binder_operand_description_content_unit,
    _binder_span_has_explicit_proof,
    _binder_topic_overlap,
    _contains_comparison_property,
    _retrieve_comparison_evidence,
    annotate_result_with_slot_plan,
    retrieve_and_rerank,
)
from app.services.vector_search import MatchedChildChunk, RetrievedParentChunk
from app.utils.document_structure import build_locator_plan
from app.utils.query_intent import (
    ComparisonPlan,
    ComparisonPlanStatus,
    classify_query,
)


def _slot_plan(*properties: str) -> EvidenceSlotPlan:
    return EvidenceSlotPlan(
        slots=tuple(
            EvidenceSlot(
                slot_id=f"slot-{index}",
                subject="CI-101",
                property=property_name,
                request_text="CI-101",
                retrieval_query=f"CI-101 {property_name}",
                requirement=SlotRequirement.REQUIRED,
                ordinal=index,
                obligation_kind="record_field",
                invariants=(
                    SlotInvariant("entity", "CI-101"),
                    SlotInvariant("identifier", "CI-101"),
                ),
            )
            for index, property_name in enumerate(properties)
        )
    )


def _parent(bindings: tuple[SlotEvidenceBinding, ...]) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id="parent-1",
        document_id="doc-1",
        text="Status: Approved\nQuota: 10",
        slot_evidence_bindings=bindings,
    )


def test_compound_english_and_thai_requirements_compile_to_obligations() -> None:
    english = "What is the delivery window and status for Atlas?"
    english_plan = build_evidence_slot_plan(
        english,
        classify_query(english),
        AnswerSpecification(answer_shape=AnswerShape.SCALAR),
        build_locator_plan(english),
    )
    assert len(english_plan.required_slots) == 2
    assert {slot.property for slot in english_plan.required_slots} == {
        "delivery_window",
        "status",
    }
    assert all(slot.subject == "Atlas" for slot in english_plan.required_slots)
    assert all(slot.entity_key == "atlas" for slot in english_plan.required_slots)
    assert all(
        any(
            invariant.kind == "entity" and invariant.value == "Atlas"
            for invariant in slot.invariants
        )
        for slot in english_plan.required_slots
    )

    thai = "ขอชื่อ ภูมิภาค และโควตาของแต่ละรายการ"
    thai_plan = build_evidence_slot_plan(
        thai,
        classify_query(thai),
            build_answer_spec(thai, classify_query(thai)),
        build_locator_plan(thai),
    )
    assert thai_plan.completeness_policy == "all_required"
    assert len(thai_plan.required_slots) == 3
    assert {slot.property for slot in thai_plan.required_slots} == {
        "name",
        "region",
        "quota",
    }
    assert len({slot.slot_id for slot in thai_plan.required_slots}) == 3
    assert thai_plan.requires_slot_acquisition is True


def test_shared_subject_pronoun_inherits_exact_bounded_subject() -> None:
    query = "What is the Project Atlas delivery window, and what is its Thai status?"
    plan = build_query_plan(query)

    assert plan.answer_spec.answer_shape is not AnswerShape.RECORDS
    assert plan.evidence_slot_plan.decomposition_reason == "coordinated_requirements"
    assert [slot.property for slot in plan.evidence_slot_plan.required_slots] == [
        "delivery_window",
        "status",
    ]
    assert all(slot.subject == "Project Atlas" for slot in plan.evidence_slot_plan.required_slots)
    assert all(slot.entity_key == "projectatlas" for slot in plan.evidence_slot_plan.required_slots)
    assert all("Project Atlas" in slot.retrieval_query for slot in plan.evidence_slot_plan.required_slots)
    assert all(
        "delivery" not in value.casefold() and "status" not in value.casefold()
        for value in plan.answer_spec.scope.values()
    )


def test_named_entity_line_does_not_steal_a_later_coordinated_field_value() -> None:
    query = "What is the Project Atlas delivery window, and what is its Thai status?"
    plan = build_query_plan(query).evidence_slot_plan
    units = (
        "Project Atlas Delivery Brief",
        "Page 1",
        "Project Atlas / โครงการ Atlas",
        "สถานะโครงการ: Approved",
        "The target delivery window is 14 calendar days.",
    )
    parent = RetrievedParentChunk(
        id="parent-atlas",
        document_id="doc-atlas",
        document_name="Project Atlas Delivery Brief",
        text="\n".join(units),
        source_children=[
            MatchedChildChunk(
                id=f"child-atlas-{index}",
                parent_id="parent-atlas",
                document_id="doc-atlas",
                chunk_index=index,
                text=text,
            )
            for index, text in enumerate(units)
        ],
    )

    bound = _bind_parent_slots(parent, plan.required_slots)
    surfaces = {
        binding.slot_id: binding.effective_surface
        for binding in bound.slot_evidence_bindings
    }

    assert set(surfaces) == set(plan.required_slot_ids)
    assert surfaces[plan.required_slots[0].slot_id] == (
        "The target delivery window is 14 calendar days."
    )
    assert surfaces[plan.required_slots[1].slot_id] == "สถานะโครงการ: Approved"


def test_subject_owned_parent_scope_cannot_cross_from_atlas_to_beacon() -> None:
    query = "What is the delivery window and status for Atlas?"
    plan = build_query_plan(query).evidence_slot_plan
    beacon_parent = RetrievedParentChunk(
        id="parent-beacon",
        document_id="doc-projects",
        text=(
            "Project Beacon Delivery Brief\n"
            "Status: Approved\n"
            "Delivery window: 4 business days"
        ),
    )

    bound = _bind_parent_slots(beacon_parent, plan.required_slots)

    assert bound.slot_evidence_bindings == ()


def test_identifier_bound_multi_field_projection_is_record_owned() -> None:
    query = "Specify name, region, and quota of record ZX-701"
    plan = build_query_plan(query)

    assert plan.answer_spec.answer_shape is AnswerShape.RECORD
    assert plan.evidence_slot_plan.decomposition_reason == "record_fields"
    assert {slot.property for slot in plan.evidence_slot_plan.required_slots} == {
        "name",
        "region",
        "quota",
    }
    assert all(
        slot.obligation_kind == "record_field"
        and slot.subject == "ZX-701"
        and slot.entity_key == "zx701"
        for slot in plan.evidence_slot_plan.required_slots
    )


def test_identifier_bound_projection_requires_one_authoritative_row_identity() -> None:
    query = "Specify name, region, and quota of record ZX-701"
    plan = build_query_plan(query)
    properties = {slot.property: slot for slot in plan.evidence_slot_plan.required_slots}
    source = "Record ZX-701\nName: Nova\nRegion: West\nQuota: 11"

    def parent_with_row(record_id: str) -> RetrievedParentChunk:
        bindings = tuple(
            SlotEvidenceBinding(
                slot_id=properties[property_name].slot_id,
                evidence_id="parent-zx701",
                source_unit_id=f"row-zx701-{property_name}",
                parent_id="parent-zx701",
                document_id="doc-records",
                row_id="row-zx701",
                record_id=record_id,
                entity_key=record_id,
                raw_surface=surface,
            )
            for property_name, surface in (
                ("name", "Name: Nova"),
                ("region", "Region: West"),
                ("quota", "Quota: 11"),
            )
        )
        return RetrievedParentChunk(
            id="parent-zx701",
            document_id="doc-records",
            text=source,
            slot_evidence_bindings=bindings,
        )

    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=plan.evidence_slot_plan,
        source_metadata=[parent_with_row("ZX-701")],
        answer_spec=plan.answer_spec,
    )
    assert draft is not None
    assert all(value in draft.rendered_answer for value in ("Nova", "West", "11"))

    assert (
        build_slot_owned_canonical_draft(
            query_text=query,
            source_texts=[source],
            slot_plan=plan.evidence_slot_plan,
            source_metadata=[parent_with_row("ZX-702")],
            answer_spec=plan.answer_spec,
        )
        is None
    )


def test_policy_condition_and_period_are_three_distinct_scalar_obligations() -> None:
    query = "What is the archive policy, effective condition, and retention period?"
    plan = build_query_plan(query).evidence_slot_plan

    assert {slot.property for slot in plan.required_slots} == {
        "policy",
        "effective_condition",
        "retention_period",
    }
    assert len(plan.required_slots) == 3
    assert all(slot.requirement is SlotRequirement.REQUIRED for slot in plan.required_slots)


def test_north_south_comparison_is_an_exact_four_cell_matrix() -> None:
    query = "Compare North and South by status and quota"
    plan = build_query_plan(query).evidence_slot_plan

    assert {
        (slot.subject, slot.property)
        for slot in plan.required_slots
    } == {
        ("North", "status"),
        ("North", "quota"),
        ("South", "status"),
        ("South", "quota"),
    }
    assert all(
        any(invariant.kind == "entity" and invariant.value == slot.subject for invariant in slot.invariants)
        for slot in plan.required_slots
    )


def test_locator_ordinal_is_not_a_duration_value_invariant() -> None:
    query = "What is the heading and duration in section 2?"
    plan = build_query_plan(query)

    assert {slot.property for slot in plan.evidence_slot_plan.required_slots} == {
        "heading",
        "duration",
    }
    assert all(
        any(locator.kind == "section" and locator.ordinal == "2" for locator in slot.locator_constraints)
        for slot in plan.evidence_slot_plan.required_slots
    )
    assert not any(
        invariant.kind == "number" and invariant.value == "2"
        for slot in plan.evidence_slot_plan.required_slots
        for invariant in slot.invariants
    )

    properties = {slot.property: slot for slot in plan.evidence_slot_plan.required_slots}
    wrong_scope = "Section 3: Other\nDuration: 9 days"
    parent = RetrievedParentChunk(
        id="parent-section-3",
        document_id="doc-sections",
        text=wrong_scope,
        slot_evidence_bindings=tuple(
            SlotEvidenceBinding(
                slot_id=properties[property_name].slot_id,
                evidence_id="parent-section-3",
                source_unit_id=f"section-3-{property_name}",
                parent_id="parent-section-3",
                document_id="doc-sections",
                raw_surface=surface,
                structural_scope_surface="Section 3: Other",
            )
            for property_name, surface in (
                ("heading", "Section 3: Other"),
                ("duration", "Duration: 9 days"),
            )
        ),
    )
    assert (
        build_slot_owned_canonical_draft(
            query_text=query,
            source_texts=[wrong_scope],
            slot_plan=plan.evidence_slot_plan,
            source_metadata=[parent],
        )
        is None
    )


@pytest.mark.parametrize(
    ("word", "count"),
    [("one", 1), ("two", 2), ("three", 3), ("four", 4),
     ("five", 5), ("six", 6), ("seven", 7), ("eight", 8)],
)
def test_english_word_counts_compile_to_exact_collection_cardinality(
    word: str,
    count: int,
) -> None:
    plan = build_query_plan(f"Summarize {word} rules").evidence_slot_plan

    assert plan.expected_result_count == count
    assert len(plan.required_slots) == 1
    assert plan.required_slots[0].expected_cardinality == f"exact:{count}"


def test_parent_evidence_slot_ids_alone_cannot_materialize_canonical_answer() -> None:
    query = "What is the status for ZX-701?"
    plan = build_query_plan(query)
    parent = RetrievedParentChunk(
        id="legacy-parent",
        document_id="doc-records",
        text="ZX-701 Status: Ready",
        evidence_slot_ids=plan.evidence_slot_plan.required_slot_ids,
    )

    assert (
        build_slot_owned_canonical_draft(
            query_text=query,
            source_texts=[parent.text],
            slot_plan=plan.evidence_slot_plan,
            source_metadata=[parent],
        )
        is None
    )


def test_cross_language_locator_rendering_preserves_source_page_operand() -> None:
    query = "หน้าที่ระบุเงื่อนไขการทำลายในเอกสารสแกนคือหน้าใดและมีพยานกี่คน?"
    plan = build_query_plan(query)
    properties = {
        slot.property: slot for slot in plan.evidence_slot_plan.required_slots
    }
    source = "Page 2\nเงื่อนไขการทำลาย\nการทำลายต้องมีพยาน 2 คน"
    parent = RetrievedParentChunk(
        id="parent-locator-cross-language",
        document_id="doc-locator",
        text=source,
        slot_evidence_bindings=(
            SlotEvidenceBinding(
                slot_id=properties["page"].slot_id,
                evidence_id="parent-locator-cross-language",
                source_unit_id="page-2",
                parent_id="parent-locator-cross-language",
                document_id="doc-locator",
                raw_surface="Page 2",
                binding_kind="validated_source_unit_layout",
                structural_scope_surface=source,
            ),
            SlotEvidenceBinding(
                slot_id=properties["witness_count"].slot_id,
                evidence_id="parent-locator-cross-language",
                source_unit_id="witness-count-2",
                parent_id="parent-locator-cross-language",
                document_id="doc-locator",
                raw_surface="การทำลายต้องมีพยาน 2 คน",
                binding_kind="matched_child",
                structural_scope_surface=source,
            ),
        ),
    )

    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=plan.evidence_slot_plan,
        source_metadata=[parent],
        answer_spec=plan.answer_spec,
    )

    assert draft is not None
    assert "หน้า 2" in draft.rendered_answer
    assert "Page 2" in draft.rendered_answer
    assert "2 คน" in draft.rendered_answer


def test_active_plan_rejects_high_overlap_unbound_fallback_text() -> None:
    query = "What is the status for ZX-701?"
    plan = build_query_plan(query)
    parent = RetrievedParentChunk(
        id="unbound-parent",
        document_id="doc-records",
        text="ZX-701 status is discussed in an unrelated note.",
        evidence_slot_ids=plan.evidence_slot_plan.required_slot_ids,
    )

    assert build_extractive_fallback_answer(
        query,
        [parent.text],
        evidence_slot_plan=plan.evidence_slot_plan,
        source_metadata=[parent],
    ) is None


def test_default_or_forged_canonical_draft_provenance_fails_closed() -> None:
    query = "What is the status for ZX-701?"
    plan = build_query_plan(query)
    source = "ZX-701 Status: Ready"
    binding = SlotEvidenceBinding(
        slot_id=plan.evidence_slot_plan.required_slot_ids[0],
        evidence_id="parent-zx701",
        source_unit_id="unit-status-real",
        parent_id="parent-zx701",
        document_id="doc-records",
        raw_surface=source,
        entity_key="ZX-701",
    )
    parent = RetrievedParentChunk(
        id="parent-zx701",
        document_id="doc-records",
        text=source,
        slot_evidence_bindings=(binding,),
    )

    def draft_for(mode: str, *, source_unit_id: str = "unit-status-real") -> CanonicalAnswerDraft:
        edge = EvidenceEdge(
            evidence_id="parent-zx701",
            source_index=1,
            source_text=source,
            document_id="doc-records",
            parent_id="parent-zx701",
            source_unit_id=source_unit_id,
            entity_key="ZX-701",
            support_reason="obligation_owned_source_unit",
        )
        return CanonicalAnswerDraft(
            claims=(
                CanonicalClaimDraft(
                    text=source,
                    slot_ids=plan.evidence_slot_plan.required_slot_ids,
                    evidence_edges=(edge,),
                ),
            ),
            required_slot_ids=plan.evidence_slot_plan.required_slot_ids,
            rendered_answer=f"- {source} [1]",
            provenance_mode=mode,
        )

    for draft in (
        draft_for("server_validated"),
        draft_for("obligation_owned_source_unit", source_unit_id="forged-unit"),
        draft_for("invented_provenance_mode"),
    ):
        result = finalize_grounded_answer_detailed(
            draft.rendered_answer,
            [source],
            query_text=query,
            answer_spec=plan.answer_spec,
            evidence_slot_plan=plan.evidence_slot_plan,
            canonical_draft=draft,
            source_metadata=[parent],
        )
        assert result.answer is None


def test_more_than_eight_obligations_fail_closed_without_truncation() -> None:
    query = (
        "What are the name, status, quota, region, channel, duration, "
        "approval, exception and heading?"
    )
    plan = build_evidence_slot_plan(
        query,
        classify_query(query),
        AnswerSpecification(answer_shape=AnswerShape.SCALAR),
        build_locator_plan(query),
    )
    assert plan.overflowed is True
    assert len(plan.required_slots) > 8
    assert len(plan.required_slot_ids) == len(plan.slots)
    assert plan.requires_slot_acquisition is False


def test_same_parent_bindings_do_not_leak_slot_ownership() -> None:
    plan = _slot_plan("status", "quota")
    bindings = (
        SlotEvidenceBinding(
            slot_id="slot-0",
            evidence_id="parent-1",
            source_unit_id="child-status",
            parent_id="parent-1",
            raw_surface="Status: Approved",
            entity_key="CI-101",
        ),
        SlotEvidenceBinding(
            slot_id="slot-1",
            evidence_id="parent-1",
            source_unit_id="child-quota",
            parent_id="parent-1",
            raw_surface="Quota: 10",
            entity_key="CI-101",
        ),
    )
    parent = _parent(bindings)
    draft = build_slot_owned_canonical_draft(
        query_text="CI-101 status and quota",
        source_texts=[parent.text],
        slot_plan=plan,
        source_metadata=[parent],
    )
    assert draft is not None
    assert {slot_id for claim in draft.claims for slot_id in claim.slot_ids} == {
        "slot-0",
        "slot-1",
    }
    assert all(
        len(claim.evidence_edges) == 1
        and claim.evidence_edges[0].source_unit_id
        in {"child-status", "child-quota"}
        for claim in draft.claims
    )


def test_one_source_unit_merges_all_slots_it_validates() -> None:
    plan = _slot_plan("status", "quota")
    surface = "CI-101 Status: Approved; Quota: 10"
    bindings = tuple(
        SlotEvidenceBinding(
            slot_id=slot.slot_id,
            evidence_id="parent-merged",
            source_unit_id="record-ci-101",
            parent_id="parent-merged",
            raw_surface=surface,
            entity_key="CI-101",
        )
        for slot in plan.required_slots
    )
    parent = RetrievedParentChunk(
        id="parent-merged",
        document_id="doc-1",
        text=surface,
        slot_evidence_bindings=bindings,
    )

    draft = build_slot_owned_canonical_draft(
        query_text="CI-101 status and quota",
        source_texts=[surface],
        slot_plan=plan,
        source_metadata=[parent],
    )

    assert draft is not None
    assert len(draft.claims) == 1
    assert set(draft.claims[0].slot_ids) == set(plan.required_slot_ids)
    assert {
        edge.source_unit_id for edge in draft.claims[0].evidence_edges
    } == {"record-ci-101"}


def test_parent_expansion_resolves_heading_only_child_into_validated_spans() -> None:
    query = "What is the delivery window and status for Atlas?"
    plan = build_query_plan(query).evidence_slot_plan
    parent = RetrievedParentChunk(
        id="parent-atlas",
        document_id="doc-atlas",
        text=(
            "Project Atlas Delivery Brief\n"
            "Status: Approved\n"
            "Delivery window: 4 business days"
        ),
        matched_children=[
            MatchedChildChunk(
                id="child-heading",
                parent_id="parent-atlas",
                document_id="doc-atlas",
                chunk_index=0,
                text="Project Atlas Delivery Brief",
            )
        ],
    )

    bound = _bind_parent_slots(parent, plan.required_slots)

    assert {binding.slot_id for binding in bound.slot_evidence_bindings} == set(
        plan.required_slot_ids
    )
    assert {binding.raw_surface for binding in bound.slot_evidence_bindings} == {
        "Status: Approved",
        "Delivery window: 4 business days",
    }
    assert all(
        binding.binding_kind == "validated_parent_span"
        and binding.evidence_id == "parent-atlas"
        and binding.source_unit_id.startswith("parent-atlas:span:")
        and binding.start_offset is not None
        and binding.end_offset is not None
        for binding in bound.slot_evidence_bindings
    )
    assert "child-heading" not in {
        binding.source_unit_id for binding in bound.slot_evidence_bindings
    }


def test_wrong_row_or_missing_binding_fails_closed() -> None:
    plan = _slot_plan("status")
    wrong_row = SlotEvidenceBinding(
        slot_id="slot-0",
        evidence_id="parent-1",
        source_unit_id="row-b",
        row_id="row-b",
        record_id="CI-202",
        entity_key="CI-202",
        raw_surface="Status: Approved",
    )
    assert (
        build_slot_owned_canonical_draft(
            query_text="CI-101 status",
            source_texts=["CI-101 Status: Approved\nCI-202 Status: Approved"],
            slot_plan=plan,
            source_metadata=[_parent((wrong_row,))],
        )
        is None
    )
    assert (
        build_slot_owned_canonical_draft(
            query_text="CI-101 status",
            source_texts=["Status: Approved"],
            slot_plan=plan,
            source_metadata=[_parent(())],
        )
        is None
    )


def test_ocr_binding_preserves_raw_normalized_and_display_surfaces() -> None:
    binding = SlotEvidenceBinding(
        slot_id="slot-0",
        evidence_id="parent-1",
        source_unit_id="unit-1",
        raw_surface="POL\u00adARCH\u00ad2026",
    )
    assert binding.raw_surface == "POL\u00adARCH\u00ad2026"
    assert binding.display_surface == "POL-ARCH-2026"
    assert binding.normalized_surface


def test_source_owned_draft_requires_every_slot_and_preserves_answer() -> None:
    plan = _slot_plan("status", "quota")
    bindings = (
        SlotEvidenceBinding(
            slot_id="slot-0",
            evidence_id="parent-1",
            source_unit_id="child-status",
            raw_surface="Status: Approved",
            entity_key="CI-101",
        ),
        SlotEvidenceBinding(
            slot_id="slot-1",
            evidence_id="parent-1",
            source_unit_id="child-quota",
            raw_surface="Quota: 10",
            entity_key="CI-101",
        ),
    )
    parent = _parent(bindings)
    draft = build_slot_owned_canonical_draft(
        query_text="CI-101 status and quota",
        source_texts=[parent.text],
        slot_plan=plan,
        source_metadata=[parent],
    )
    assert draft is not None
    result = finalize_grounded_answer_detailed(
        "model prose is ignored",
        [parent.text],
        query_text="CI-101 status and quota",
        answer_spec=AnswerSpecification(answer_shape=AnswerShape.SCALAR),
        evidence_slot_plan=plan,
        canonical_draft=draft,
        source_metadata=[parent],
    )
    assert result.answer is not None
    assert "Status: Approved" in result.answer
    assert "Quota: 10" in result.answer
    assert result.acceptance is not None and result.acceptance.passed


def test_comparison_matrix_preserves_exact_operands_and_property_edges() -> None:
    query = "Compare RX-101 and RX-202 including status and quota"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan

    assert len(slot_plan.required_slots) == 4
    assert {
        (slot.subject, slot.property) for slot in slot_plan.required_slots
    } == {
        ("RX-101", "status"),
        ("RX-101", "quota"),
        ("RX-202", "status"),
        ("RX-202", "quota"),
    }

    source_texts = [
        "RX-101 Status: Approved\nRX-101 Quota: 12",
        "RX-202 Status: Pending\nRX-202 Quota: 18",
    ]
    bindings_by_source: list[list[SlotEvidenceBinding]] = [[], []]
    for slot in slot_plan.required_slots:
        source_index = 1 if slot.subject == "RX-101" else 2
        value = (
            "Status: Approved"
            if slot.property == "status" and slot.subject == "RX-101"
            else "Quota: 12"
            if slot.property == "quota" and slot.subject == "RX-101"
            else "Status: Pending"
            if slot.property == "status"
            else "Quota: 18"
        )
        bindings_by_source[source_index - 1].append(
            SlotEvidenceBinding(
                slot_id=slot.slot_id,
                evidence_id=f"parent-{source_index}",
                source_unit_id=f"{slot.subject}-{slot.property}",
                parent_id=f"parent-{source_index}",
                source_index=source_index,
                raw_surface=f"{slot.subject} {value}",
                record_id=slot.subject,
                entity_key=slot.subject,
            )
        )
    parents = [
        RetrievedParentChunk(
            id=f"parent-{index}",
            document_id=f"doc-{index}",
            text=text,
            slot_evidence_bindings=tuple(bindings),
        )
        for index, (text, bindings) in enumerate(
            zip(source_texts, bindings_by_source), start=1
        )
    ]

    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=source_texts,
        slot_plan=slot_plan,
        source_metadata=parents,
        answer_spec=query_plan.answer_spec,
    )

    assert draft is not None
    assert all(
        token in draft.rendered_answer
        for token in ("RX-101", "RX-202", "12", "18")
    )
    assert {
        edge.record_id
        for claim in draft.claims
        for edge in claim.evidence_edges
    } == {"RX-101", "RX-202"}


def test_policy_revision_condition_and_retention_are_distinct_obligations() -> None:
    query = (
        "Summarize the archive policy including revision, effective condition, "
        "and retention period"
    )
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan

    assert slot_plan.decomposition_reason == "summary_facets"
    assert {slot.property for slot in slot_plan.required_slots} == {
        "revision",
        "effective_condition",
        "retention_period",
    }
    assert len(slot_plan.required_slots) == 3
    assert slot_plan.requires_slot_acquisition is True


def test_summary_facets_keep_structural_ordinal_and_exact_cardinality() -> None:
    query = "Summarize section 4 including heading and duration, exactly 3 rules"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan

    assert slot_plan.decomposition_reason == "summary_facets"
    assert slot_plan.expected_result_count == 3
    assert all(
        slot.expected_cardinality == "exact:3"
        for slot in slot_plan.required_slots
    )
    assert any(
        locator.kind == "section" and locator.ordinal == "4"
        for slot in slot_plan.required_slots
        for locator in slot.locator_constraints
    )

    properties = {slot.property: slot for slot in slot_plan.required_slots}
    source = "Section 4: Risk controls\nDuration: 30 days\nRule one\nRule two\nRule three"
    bindings = tuple(
        SlotEvidenceBinding(
            slot_id=properties[property_name].slot_id,
            evidence_id="parent-section-4",
            source_unit_id=f"section-4-{property_name}",
            parent_id="parent-section-4",
            raw_surface=surface,
            source_index=1,
            structural_scope_surface="Section 4: Risk controls",
        )
        for property_name, surface in (
            ("heading", "Section 4: Risk controls"),
            ("duration", "Duration: 30 days"),
        )
    )
    parent = RetrievedParentChunk(
        id="parent-section-4",
        document_id="doc-policy",
        text=source,
        slot_evidence_bindings=bindings,
    )
    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[parent],
        answer_spec=query_plan.answer_spec,
    )

    assert draft is not None
    assert "Section 4: Risk controls" in draft.rendered_answer
    assert "Duration: 30 days" in draft.rendered_answer


def test_bounded_summary_count_is_not_reduced_to_claim_count() -> None:
    query = "Summarize section 4 exactly 3 rules"
    slot_plan = build_query_plan(query).evidence_slot_plan

    assert slot_plan.decomposition_reason == "bounded_summary_count"
    assert slot_plan.expected_result_count == 3
    assert slot_plan.required_slots[0].expected_cardinality == "exact:3"


def test_bounded_parent_binding_requires_n_distinct_units_and_is_deterministic() -> None:
    slot = EvidenceSlot(
        slot_id="slot-rules",
        subject=None,
        property="rule",
        request_text="three rules",
        retrieval_query="three rules",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        expected_cardinality="exact:3",
        obligation_kind="bounded_summary",
    )

    undercount_text = "Rule one\nRule two"
    undercount = RetrievedParentChunk(
        id="parent-undercount",
        document_id="doc-rules",
        text=undercount_text,
        matched_children=[
            MatchedChildChunk(
                id="child-rule-1",
                parent_id="parent-undercount",
                document_id="doc-rules",
                chunk_index=0,
                text="Rule one",
            ),
            MatchedChildChunk(
                id="child-rule-2",
                parent_id="parent-undercount",
                document_id="doc-rules",
                chunk_index=1,
                text="Rule two",
            ),
        ],
    )
    assert _bind_parent_slots(undercount, (slot,)).slot_evidence_bindings == ()

    overcount_text = "Rule one\nRule two\nRule three\nRule four"
    overcount = RetrievedParentChunk(
        id="parent-overcount",
        document_id="doc-rules",
        text=overcount_text,
        matched_children=[
            MatchedChildChunk(
                id=f"child-rule-{index}",
                parent_id="parent-overcount",
                document_id="doc-rules",
                chunk_index=index - 1,
                text=value,
            )
            for index, value in enumerate(
                ("Rule one", "Rule two", "Rule three", "Rule four"),
                start=1,
            )
        ],
    )
    bound = _bind_parent_slots(overcount, (slot,))

    assert [binding.raw_surface for binding in bound.slot_evidence_bindings] == [
        "Rule one",
        "Rule two",
        "Rule three",
    ]
    assert len(
        {binding.source_unit_id for binding in bound.slot_evidence_bindings}
    ) == 3


def test_source_owned_exact_n_rejects_undercount_and_renders_only_n() -> None:
    slot = EvidenceSlot(
        slot_id="slot-rules",
        subject=None,
        property="rule",
        request_text="three rules",
        retrieval_query="three rules",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        expected_cardinality="exact:3",
        obligation_kind="bounded_summary",
    )
    plan = EvidenceSlotPlan(
        slots=(slot,),
        operation="summarize",
        expected_result_count=3,
        decomposition_reason="bounded_summary_count",
    )
    values = ("Rule one", "Rule two", "Rule three", "Rule four")
    source = "\n".join(values)

    def parent_for(count: int) -> RetrievedParentChunk:
        return RetrievedParentChunk(
            id=f"parent-{count}",
            document_id="doc-rules",
            text=source,
            slot_evidence_bindings=tuple(
                SlotEvidenceBinding(
                    slot_id=slot.slot_id,
                    evidence_id=f"parent-{count}",
                    source_unit_id=f"rule-{index}",
                    parent_id=f"parent-{count}",
                    raw_surface=value,
                    source_index=1,
                )
                for index, value in enumerate(values[:count], start=1)
            ),
        )

    assert (
        build_slot_owned_canonical_draft(
            query_text="Summarize exactly 3 rules",
            source_texts=[source],
            slot_plan=plan,
            source_metadata=[parent_for(2)],
        )
        is None
    )
    draft = build_slot_owned_canonical_draft(
        query_text="Summarize exactly 3 rules",
        source_texts=[source],
        slot_plan=plan,
        source_metadata=[parent_for(4)],
    )
    assert draft is not None
    assert len(draft.claims) == 3
    assert all(value in draft.rendered_answer for value in values[:3])
    assert values[3] not in draft.rendered_answer


def test_parent_compatibility_hint_never_becomes_authority_and_can_upgrade() -> None:
    plan = build_query_plan("What is the status?").evidence_slot_plan
    diagnostic_parent = RetrievedParentChunk(
        id="parent-status",
        document_id="doc-status",
        text="Project heading only",
    )
    hinted = _bind_parent_slots(
        diagnostic_parent,
        plan.required_slots,
        allow_parent_compatibility=True,
    )
    assert hinted.slot_evidence_bindings[0].binding_kind == (
        "parent_chunk_compatibility"
    )
    assert (
        build_slot_owned_canonical_draft(
            query_text="What is the status?",
            source_texts=[diagnostic_parent.text],
            slot_plan=plan,
            source_metadata=[hinted],
        )
        is None
    )

    upgraded = _bind_parent_slots(
        replace(hinted, text="Status: Approved"),
        plan.required_slots,
    )
    assert len(upgraded.slot_evidence_bindings) == 1
    assert upgraded.slot_evidence_bindings[0].binding_kind == (
        "validated_parent_span"
    )


def test_condition_polarity_modality_and_exclusion_survive_source_rendering() -> None:
    query = (
        "What must Gate MX-07 not open unless operator Sigma approves, "
        "excluding emergency override?"
    )
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    kinds = {item.kind for item in slot_plan.required_slots[0].invariants}
    assert {"condition", "modality", "polarity", "exclusion"} <= kinds

    source = (
        "Gate MX-07 must not open unless operator Sigma approves; "
        "emergency override is excluded."
    )
    slot = slot_plan.required_slots[0]
    parent = RetrievedParentChunk(
        id="parent-gate",
        document_id="doc-gate",
        text=source,
        slot_evidence_bindings=(
            SlotEvidenceBinding(
                slot_id=slot.slot_id,
                evidence_id="parent-gate",
                source_unit_id="gate-rule-1",
                parent_id="parent-gate",
                raw_surface=source,
                source_index=1,
                entity_key="Gate MX-07",
            ),
        ),
    )
    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[parent],
        answer_spec=query_plan.answer_spec,
    )

    assert draft is not None
    assert "must not open" in draft.rendered_answer
    assert "unless operator Sigma approves" in draft.rendered_answer
    assert "excluded" in draft.rendered_answer


def test_exact_cardinality_is_recomputed_after_source_owned_rebuild() -> None:
    slot = EvidenceSlot(
        slot_id="slot-rules",
        subject=None,
        property="rule",
        request_text="three rules",
        retrieval_query="three rules",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        expected_cardinality="exact:3",
        obligation_kind="bounded_summary",
    )
    slot_plan = EvidenceSlotPlan(
        slots=(slot,),
        operation="summarize",
        expected_result_count=3,
        decomposition_reason="bounded_summary_count",
    )
    source = "Rule one\nRule two\nRule three"
    bindings = tuple(
        SlotEvidenceBinding(
            slot_id=slot.slot_id,
            evidence_id="parent-rules",
            source_unit_id=f"rule-{index}",
            parent_id="parent-rules",
            raw_surface=value,
            source_index=1,
        )
        for index, value in enumerate(
            ("Rule one", "Rule two", "Rule three"), start=1
        )
    )
    parent = RetrievedParentChunk(
        id="parent-rules",
        document_id="doc-rules",
        text=source,
        slot_evidence_bindings=bindings,
    )
    draft = build_slot_owned_canonical_draft(
        query_text="Summarize exactly 3 rules",
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[parent],
        answer_spec=AnswerSpecification(
            answer_shape=AnswerShape.SUMMARY,
            operation="summarize",
            cardinality="many",
        ),
    )
    assert draft is not None
    result = finalize_grounded_answer_detailed(
        "model prose is diagnostic",
        [source],
        query_text="Summarize exactly 3 rules",
        answer_spec=AnswerSpecification(
            answer_shape=AnswerShape.SUMMARY,
            operation="summarize",
            cardinality="many",
        ),
        evidence_slot_plan=slot_plan,
        canonical_draft=draft,
        source_metadata=[parent],
    )

    assert result.answer is not None
    assert result.claim_answer is not None
    assert result.claim_answer.expected_result_count == 3
    assert result.claim_answer.accepted is True


def test_degraded_source_warning_does_not_remove_supported_answer() -> None:
    query = "What is the beacon code for Relay Orion?"
    query_plan = build_query_plan(query)
    source = "\n".join(
        [
            "Relay Orion beacon code is QN-88.",
            "Sc4n artifact line 2 3 Q.A. 2041",
            "Sc4n artifact line 2 3 Q.A. 2041",
            "Sc4n artifact line 2 3 Q.A. 2041",
        ]
    )
    slot = query_plan.evidence_slot_plan.required_slots[0]
    parent = RetrievedParentChunk(
        id="parent-beacon",
        document_id="doc-scanned-register",
        text=source,
        slot_evidence_bindings=(
            SlotEvidenceBinding(
                slot_id=slot.slot_id,
                evidence_id="parent-beacon",
                source_unit_id="beacon-line",
                parent_id="parent-beacon",
                raw_surface=source,
                source_index=1,
            ),
        ),
    )
    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=query_plan.evidence_slot_plan,
        source_metadata=[parent],
        answer_spec=query_plan.answer_spec,
    )
    assert draft is not None
    planned = SimpleNamespace(
        plan=query_plan,
        rag_result=SimpleNamespace(
            surviving_texts=[source],
            parent_chunks=[parent],
            comparison_trace=None,
        ),
        structural_navigation=None,
    )
    delivered = finalize_generated_answer(
        "diagnostic model prose",
        planned,
        canonical_draft=draft,
    )

    assert delivered.answer.startswith(SOURCE_QUALITY_WARNING)
    assert "Relay Orion beacon code is QN-88" in delivered.answer


def test_old_trace_shape_deserializes_without_gaining_binding_authority() -> None:
    query_plan = build_query_plan("What is the status for CI-101?")
    parent = RetrievedParentChunk(
        id="legacy-parent",
        document_id="legacy-doc",
        text="CI-101 Status: Approved",
        evidence_slot_ids=query_plan.evidence_slot_plan.required_slot_ids,
    )
    old_draft = CanonicalAnswerDraft.from_dict(
        {
            "claims": [
                {
                    "text": "CI-101 Status: Approved",
                    "slot_ids": list(query_plan.evidence_slot_plan.required_slot_ids),
                    "evidence_edges": [],
                }
            ],
            "rendered_answer": "- CI-101 Status: Approved [1]",
        }
    )
    old_trace = SlotAcquisitionTrace(acquisition_path="legacy_single_query").to_dict()

    assert old_draft.provenance_mode == "server_validated"
    assert old_trace["canonical_evidence_slices"] == []
    assert parent.slot_evidence_bindings == ()
    assert (
        build_slot_owned_canonical_draft(
            query_text="What is the status for CI-101?",
            source_texts=[parent.text],
            slot_plan=query_plan.evidence_slot_plan,
            source_metadata=[parent],
        )
        is None
    )


def test_unbound_refusal_cannot_fall_back_to_arbitrary_context() -> None:
    query = "What is the unrelated cafeteria note?"
    plan = build_evidence_slot_plan(
        query,
        classify_query(query),
        AnswerSpecification(answer_shape=AnswerShape.SCALAR),
        build_locator_plan(query),
    )
    result = finalize_grounded_answer_detailed(
        "ไม่พบข้อมูลในเอกสารเกี่ยวกับ cafeteria note ที่ไม่เกี่ยวข้อง [1]",
        ["The archive retention period is 18 months."],
        query_text=query,
        answer_spec=AnswerSpecification(answer_shape=AnswerShape.SCALAR),
        evidence_slot_plan=plan,
    )
    assert result.answer is None


def test_scoped_refusal_is_safe_but_mixed_refusal_is_not() -> None:
    assert (
        normalize_grounded_refusal(
            "- ไม่พบข้อมูลในเอกสารเกี่ยวกับ cafeteria note ที่ไม่เกี่ยวข้อง [1], [2]",
            citation_count=2,
            query_text="cafeteria note ที่ไม่เกี่ยวข้อง",
        )
        == "ไม่พบข้อมูลในเอกสาร"
    )
    mixed = "ไม่พบข้อมูลในเอกสารเกี่ยวกับ cafeteria note แต่ retention คือ 18 เดือน [1]"
    assert normalize_grounded_refusal(mixed, citation_count=1) == mixed
    wrong_scope = "ไม่พบข้อมูลในเอกสารเกี่ยวกับ unrelated note [1]"
    assert (
        normalize_grounded_refusal(
            wrong_scope,
            citation_count=1,
            query_text="cafeteria note",
        )
        == wrong_scope
    )
    numeric_assertion = "ไม่พบข้อมูลในเอกสารเกี่ยวกับ retention 18 months [1]"
    assert (
        normalize_grounded_refusal(
            numeric_assertion,
            citation_count=1,
            query_text="retention 12 months",
        )
        == numeric_assertion
    )


@pytest.mark.parametrize(
    ("query", "source", "value", "property_name"),
    (
        (
            "What is the lunch allowance according to travel policy?",
            "Travel policy\nLunch allowance: 750 THB\nOther count: 99",
            "750 THB",
            "allowance",
        ),
        (
            "ระบบหลักเริ่มทำงานกี่โมง?",
            "ระบบหลัก\nเวลาเริ่มทำงาน: 09:30\nจำนวนเอกสาร: 99",
            "09:30",
            "time",
        ),
        (
            "How long is the Atlas delivery window?",
            "Atlas delivery window: 4 business days\nUnrelated count: 99",
            "4 business days",
            "delivery_window",
        ),
    ),
)
def test_scalar_value_shapes_bind_and_render_from_exact_source_units(
    query: str,
    source: str,
    value: str,
    property_name: str,
) -> None:
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    assert len(slot_plan.required_slots) == 1
    slot = slot_plan.required_slots[0]
    assert slot.property == property_name
    assert any(invariant.kind == "value_type" for invariant in slot.invariants)

    parent = RetrievedParentChunk(
        id=f"parent-scalar-{property_name}",
        document_id="doc-scalar-values",
        text=source,
    )
    bound = _bind_parent_slots(parent, slot_plan.required_slots)
    assert len(bound.slot_evidence_bindings) == 1
    assert value in bound.slot_evidence_bindings[0].raw_surface

    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[bound],
        answer_spec=query_plan.answer_spec,
    )
    assert draft is not None
    assert value in draft.rendered_answer


def test_contextual_policy_noun_cannot_replace_requested_numeric_property() -> None:
    query = "What is the lunch allowance according to travel policy?"
    plan = build_query_plan(query).evidence_slot_plan
    assert plan.required_slots[0].property == "allowance"
    assert plan.required_slots[0].property != "policy"

    parent = RetrievedParentChunk(
        id="parent-contextual-policy",
        document_id="doc-contextual-policy",
        text="Travel policy\nPolicy scope: all staff\nAnnual count: 99",
    )
    bound = _bind_parent_slots(parent, plan.required_slots)
    assert bound.slot_evidence_bindings == ()


def test_thai_interrogative_value_tail_is_not_entity_ownership() -> None:
    query = "ความยาวของระบบ Gamma คือกี่ตัวอักษร?"
    plan = build_query_plan(query).evidence_slot_plan
    assert len(plan.required_slots) == 1
    slot = plan.required_slots[0]
    assert slot.subject == "ระบบ Gamma"
    assert all(
        tail not in (slot.subject or "")
        for tail in ("กี่", "ตัวอักษร", "โมง", "จำนวน")
    )


def test_thai_scalar_subject_is_retained_only_with_explicit_ownership_grammar() -> None:
    safe = build_query_plan(
        "เวลาเริ่มต้นของระบบหลักคือกี่โมง?"
    ).evidence_slot_plan.required_slots[0]
    bare = build_query_plan(
        "ระบบหลักเริ่มทำงานกี่โมง?"
    ).evidence_slot_plan.required_slots[0]

    assert safe.subject == "ระบบหลัก"
    assert bare.subject is None
    assert "กี่โมง" not in (safe.subject or "")


@pytest.mark.parametrize(
    "query",
    (
        "North and South quota totals",
        "Central and South quota totals",
    ),
)
def test_plural_operands_without_compare_compile_owned_quota_slots(query: str) -> None:
    plan = build_query_plan(query).evidence_slot_plan
    assert {
        (slot.subject, slot.property)
        for slot in plan.required_slots
    } == {
        (query.split(" and ")[0], "quota"),
        (query.split(" and ")[1].split(" quota")[0], "quota"),
    }


def test_form_records_bind_distinct_rows_and_render_all_requested_values() -> None:
    query = "List three form records with ID and risk"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    assert slot_plan.expected_result_count == 3
    assert {slot.property for slot in slot_plan.required_slots} == {"item", "risk_tier"}
    source = "\n".join(
        (
            "Form ID: FM-101",
            "Risk: Low",
            "Name: Cedar",
            "Form ID: FM-102",
            "Risk: Medium",
            "Name: Birch",
            "Form ID: FM-103",
            "Risk: High",
            "Name: Maple",
        )
    )
    parent = RetrievedParentChunk(
        id="parent-forms",
        document_id="doc-forms",
        text=source,
    )
    bound = _bind_parent_slots(parent, slot_plan.required_slots)
    assert len(bound.slot_evidence_bindings) == 6
    assert {
        binding.record_id for binding in bound.slot_evidence_bindings
    } == {"FM-101", "FM-102", "FM-103"}
    assert {
        binding.row_id for binding in bound.slot_evidence_bindings
    }.__len__() == 3

    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[bound],
        answer_spec=query_plan.answer_spec,
    )
    assert draft is not None
    for value in ("FM-101", "Low", "FM-102", "Medium", "FM-103", "High"):
        assert value in draft.rendered_answer


def test_record_form_wrong_row_cannot_satisfy_identifier_bound_projection() -> None:
    query = "Specify ID and risk of record FM-101"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    source = "Form ID: FM-101\nRisk: Low\nForm ID: FM-202\nRisk: High"
    parent = RetrievedParentChunk(
        id="parent-wrong-form-row",
        document_id="doc-forms",
        text=source,
    )
    bound = _bind_parent_slots(parent, slot_plan.required_slots)
    assert bound.slot_evidence_bindings
    assert all(binding.record_id == "FM-101" for binding in bound.slot_evidence_bindings)
    assert not any(
        "High" in binding.raw_surface
        for binding in bound.slot_evidence_bindings
    )
    assert build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[bound],
        answer_spec=query_plan.answer_spec,
    ) is not None

    properties = {slot.property: slot for slot in slot_plan.required_slots}
    wrong_parent = RetrievedParentChunk(
        id="parent-forged-row-pair",
        document_id="doc-forms",
        text=source,
        slot_evidence_bindings=(
            SlotEvidenceBinding(
                slot_id=properties["item"].slot_id,
                evidence_id="parent-forged-row-pair",
                source_unit_id="row-101-id",
                parent_id="parent-forged-row-pair",
                raw_surface="FM-101",
                row_id="row-101",
                record_id="FM-101",
                entity_key="FM-101",
            ),
            SlotEvidenceBinding(
                slot_id=properties["risk_tier"].slot_id,
                evidence_id="parent-forged-row-pair",
                source_unit_id="row-202-risk",
                parent_id="parent-forged-row-pair",
                raw_surface="High",
                row_id="row-202",
                record_id="FM-202",
                entity_key="FM-202",
            ),
        ),
    )
    assert build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[wrong_parent],
        answer_spec=query_plan.answer_spec,
    ) is None


def test_table_fields_bind_header_owned_cells_and_isolate_other_rows() -> None:
    query = "List each record with status, queue, and target"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    source = "\n".join(
        (
            "| ID | Status | Queue | Target |",
            "|---|---|---|---|",
            "| T-1 | Ready | Q1 | 14 days |",
            "| T-2 | Pending | Q2 | 21 days |",
        )
    )
    parent = RetrievedParentChunk(
        id="parent-table",
        document_id="doc-table",
        text=source,
    )
    bound = _bind_parent_slots(parent, slot_plan.required_slots)
    assert len(bound.slot_evidence_bindings) == 8
    assert {
        binding.record_id for binding in bound.slot_evidence_bindings
    } == {"T-1", "T-2"}
    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[bound],
        answer_spec=query_plan.answer_spec,
    )
    assert draft is not None
    for value in ("T-1", "Ready", "Q1", "14 days", "T-2", "Pending", "Q2", "21 days"):
        assert value in draft.rendered_answer

    scoped_query = "What is the status for record T-1?"
    scoped_plan = build_query_plan(scoped_query).evidence_slot_plan
    scoped_bound = _bind_parent_slots(parent, scoped_plan.required_slots)
    assert scoped_bound.slot_evidence_bindings
    assert all(binding.record_id == "T-1" for binding in scoped_bound.slot_evidence_bindings)


def test_page_location_and_witness_count_are_typed_coordinated_obligations() -> None:
    query = "Which page lists the location, and how many witnesses are named?"
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    assert slot_plan.decomposition_reason == "coordinated_locator_requirements"
    assert {slot.property for slot in slot_plan.required_slots} == {
        "page",
        "witness_count",
    }
    assert not any(slot.property == "effective_condition" for slot in slot_plan.slots)
    source = "Page: 8\nLocation: Harbor Point\nWitness count: 3"
    parent = RetrievedParentChunk(
        id="parent-page-witness",
        document_id="doc-page-witness",
        text=source,
    )
    bound = _bind_parent_slots(parent, slot_plan.required_slots)
    assert any("8" in binding.raw_surface for binding in bound.slot_evidence_bindings)
    assert any("3" in binding.raw_surface for binding in bound.slot_evidence_bindings)
    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[bound],
        answer_spec=query_plan.answer_spec,
    )
    assert draft is not None
    assert "8" in draft.rendered_answer
    assert "3" in draft.rendered_answer


@pytest.mark.parametrize(
    ("query", "expected_property"),
    (
        ("How many characters must the access code contain?", "character_count"),
        ("รหัสผ่านต้องมีกี่ตัวอักษร?", "character_count"),
        ("What is the minimum password length?", "length"),
    ),
)
def test_interrogative_value_shape_precedes_identifier_and_context_aliases(
    query: str,
    expected_property: str,
) -> None:
    plan = build_query_plan(query).evidence_slot_plan

    assert len(plan.required_slots) == 1
    slot = plan.required_slots[0]
    assert slot.property == expected_property
    assert any(
        invariant.kind == "value_type" and invariant.value == "count"
        for invariant in slot.invariants
    )
    assert not any(
        invariant.kind == "value_type" and invariant.value == "identifier"
        for invariant in slot.invariants
    )


@pytest.mark.parametrize(
    ("query", "source", "value"),
    (
        (
            "How many characters must the access code contain?",
            "Access code character count: 12 characters",
            "12 characters",
        ),
        (
            "What is the minimum password length?",
            "Minimum password length: 14 characters",
            "14 characters",
        ),
    ),
)
def test_count_length_values_bind_and_render_the_source_unit(
    query: str,
    source: str,
    value: str,
) -> None:
    query_plan = build_query_plan(query)
    slot_plan = query_plan.evidence_slot_plan
    parent = RetrievedParentChunk(
        id="parent-value-shape",
        document_id="doc-value-shape",
        text=source,
    )

    bound = _bind_parent_slots(parent, slot_plan.required_slots)
    assert len(bound.slot_evidence_bindings) == 1
    assert value in bound.slot_evidence_bindings[0].raw_surface
    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=slot_plan,
        source_metadata=[bound],
        answer_spec=query_plan.answer_spec,
    )
    assert draft is not None
    assert value in draft.rendered_answer


def test_compound_risk_tier_is_one_canonical_record_field() -> None:
    plan = build_query_plan("List every case record with risk tier").evidence_slot_plan

    assert {slot.property for slot in plan.required_slots} == {"item", "risk_tier"}
    assert not any(slot.property == "risk" for slot in plan.required_slots)


def test_elapsed_deadline_time_is_duration_not_clock_time() -> None:
    query = "Within what time must a severity-one incident be acknowledged?"
    slot = build_query_plan(query).evidence_slot_plan.required_slots[0]

    assert slot.property == "time"
    assert any(
        invariant.kind == "value_type" and invariant.value == "duration"
        for invariant in slot.invariants
    )
    assert not any(
        invariant.kind == "value_type" and invariant.value == "time"
        for invariant in slot.invariants
    )
    contextual = build_query_plan(
        "Within how many days under the expense allowance policy?"
    ).evidence_slot_plan.required_slots[0]
    assert contextual.property == "duration"
    assert any(item.value == "duration" for item in contextual.invariants)
    assert contextual.property != "allowance"


def test_thai_duration_and_clock_predicates_do_not_promote_page_scope() -> None:
    duration = build_query_plan("ภายในกี่ชั่วโมง").evidence_slot_plan.required_slots[0]
    clock = build_query_plan("เวลา...ในหน้าสแกน...กี่โมง").evidence_slot_plan.required_slots[0]

    assert duration.property == "duration"
    assert any(item.value == "duration" for item in duration.invariants)
    assert clock.property == "time"
    assert any(item.value == "time" for item in clock.invariants)
    assert clock.property != "page"


def test_duration_questions_compile_unit_agnostic_duration_obligations() -> None:
    probation = build_query_plan(
        "ช่วงทดลองงานของพนักงานใหม่ใช้เวลากี่วัน?"
    ).evidence_slot_plan
    assert [slot.property for slot in probation.required_slots] == ["duration"]
    assert any(
        invariant.kind == "value_type" and invariant.value == "duration"
        for invariant in probation.required_slots[0].invariants
    )

    entitlement = build_query_plan(
        "พนักงานลาพักร้อนได้กี่วันต่อปี และต้องทำงานครบกี่เดือนก่อนใช้สิทธิ์?"
    ).evidence_slot_plan
    assert len(entitlement.required_slots) == 2
    assert [slot.property for slot in entitlement.required_slots] == [
        "duration",
        "duration",
    ]
    assert all(
        any(
            invariant.kind == "value_type" and invariant.value == "duration"
            for invariant in slot.invariants
        )
        for slot in entitlement.required_slots
    )
    topics = [
        tuple(
            constraint.value
            for constraint in slot.source_constraints
            if constraint.kind == "scope.topic"
        )
        for slot in entitlement.required_slots
    ]
    assert all(topics)
    assert topics[0] != topics[1]

    source = (
        "ข้อ 1. พนักงานมีสิทธิลาพักร้อน 10 วันต่อปี\n"
        "ข้อ 2. ต้องทำงานครบ 1 ปีจึงจะใช้สิทธิลาพักร้อนได้\n"
        "ข้อ 3. ช่วงทดลองงาน 119 วัน"
    )
    bound = _bind_parent_slots(
        RetrievedParentChunk(
            id="parent-entitlement",
            document_id="doc-entitlement",
            text=source,
        ),
        entitlement.required_slots,
    )
    surfaces = {
        binding.slot_id: binding.raw_surface
        for binding in bound.slot_evidence_bindings
    }
    assert "10 วัน" in surfaces[entitlement.required_slots[0].slot_id]
    assert "1 ปี" in surfaces[entitlement.required_slots[1].slot_id]
    assert all("119 วัน" not in surface for surface in surfaces.values())


def test_open_ended_comparison_compiles_operand_description_slots() -> None:
    plan = build_query_plan(
        "ขั้นตอนการเบิกค่าใช้จ่ายกับการเคลียร์เงินทดรองจ่ายต่างกันอย่างไร?"
    ).evidence_slot_plan

    assert len(plan.required_slots) == 2
    assert {slot.property for slot in plan.required_slots} == {
        "operand_description"
    }
    assert all(
        slot.obligation_kind == "comparison_operand_description"
        for slot in plan.required_slots
    )


def test_open_comparison_binds_split_vertical_label_value_units() -> None:
    plan = build_query_plan(
        "Compare the storage and retention rows in the service limit matrix."
    ).evidence_slot_plan
    parent = RetrievedParentChunk(
        id="parent-service-limits",
        document_id="doc-service-limits",
        document_name="Service Limit Matrix",
        text=(
            "Metric\nLimit\nOwner\nStorage\n50 GB\nPlatform\n"
            "Retention\n18 months\nCompliance"
        ),
        matched_children=[
            MatchedChildChunk(
                id="child-retention-label",
                parent_id="parent-service-limits",
                document_id="doc-service-limits",
                chunk_index=6,
                text="Retention",
            )
        ],
        source_children=[
            MatchedChildChunk(
                id=f"child-{index}",
                parent_id="parent-service-limits",
                document_id="doc-service-limits",
                chunk_index=index,
                text=text,
            )
            for index, text in enumerate(
                (
                    "Metric",
                    "Limit",
                    "Owner",
                    "Storage",
                    "50 GB",
                    "Platform",
                    "Retention",
                    "18 months",
                    "Compliance",
                )
            )
        ],
    )

    bound = _bind_parent_slots(parent, plan.required_slots)
    surfaces = {
        binding.slot_id: binding.effective_surface
        for binding in bound.slot_evidence_bindings
    }

    assert set(surfaces) == set(plan.required_slot_ids)
    assert "50 GB" in surfaces[plan.required_slots[0].slot_id]
    assert "18 months" in surfaces[plan.required_slots[1].slot_id]


def test_scalar_vertical_table_row_binds_only_declared_value_column() -> None:
    query = "What is the storage limit in the service limit table?"
    query_plan = build_query_plan(query)
    slot = query_plan.evidence_slot_plan.required_slots[0]
    source_lines = (
        "Metric",
        "Limit",
        "Owner",
        "Storage",
        "50 GB",
        "Platform",
        "Retention",
        "18 months",
        "Compliance",
    )
    parent = RetrievedParentChunk(
        id="parent-service-limit-table",
        document_id="doc-service-limit-table",
        document_name="Service Limit Table",
        text="\n".join(source_lines),
        source_children=[
            MatchedChildChunk(
                id=f"service-limit-child-{index}",
                parent_id="parent-service-limit-table",
                document_id="doc-service-limit-table",
                chunk_index=index,
                text=text,
            )
            for index, text in enumerate(source_lines)
        ],
    )

    bound = _bind_parent_slots(parent, (slot,))

    assert [
        binding.effective_surface for binding in bound.slot_evidence_bindings
    ] == ["Storage: 50 GB"]

    wrong_column_lines = (
        "Metric",
        "Owner",
        "Limit",
        "Storage",
        "50 GB",
        "Platform",
    )
    wrong_column = replace(
        parent,
        id="parent-service-limit-wrong-column",
        text="\n".join(wrong_column_lines),
        source_children=[
            MatchedChildChunk(
                id=f"wrong-column-child-{index}",
                parent_id="parent-service-limit-wrong-column",
                document_id="doc-service-limit-table",
                chunk_index=index,
                text=text,
            )
            for index, text in enumerate(wrong_column_lines)
        ],
    )
    assert _bind_parent_slots(wrong_column, (slot,)).slot_evidence_bindings == ()


def test_mixed_language_comparison_operand_identity_is_shared_by_binder_and_draft() -> None:
    query = "เปรียบเทียบเวลาตอบรับ Alert กับ Retention ในตารางบริการ"
    query_plan = build_query_plan(query)
    source = "Alert acknowledgement: 30 minutes\nRetention: 18 months"
    parent = RetrievedParentChunk(
        id="parent-mixed-language-comparison",
        document_id="doc-service-table",
        document_name="Service Table",
        text=source,
        source_children=[
            MatchedChildChunk(
                id="alert-acknowledgement-child",
                parent_id="parent-mixed-language-comparison",
                document_id="doc-service-table",
                chunk_index=0,
                text="Alert acknowledgement: 30 minutes",
            ),
            MatchedChildChunk(
                id="retention-child",
                parent_id="parent-mixed-language-comparison",
                document_id="doc-service-table",
                chunk_index=1,
                text="Retention: 18 months",
            ),
        ],
    )
    bound = _bind_parent_slots(parent, query_plan.evidence_slot_plan.required_slots)
    assert {
        binding.slot_id for binding in bound.slot_evidence_bindings
    } == set(query_plan.evidence_slot_plan.required_slot_ids)

    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=query_plan.evidence_slot_plan,
        source_metadata=[bound],
        answer_spec=query_plan.answer_spec,
    )

    assert draft is not None
    assert "30 minutes" in draft.rendered_answer
    assert "18 months" in draft.rendered_answer


@pytest.mark.asyncio
async def test_comparison_acquisition_binds_exact_units_before_property_prefilter() -> None:
    query = "เปรียบเทียบเวลาตอบรับ Alert กับ Retention ในตารางบริการ"
    query_plan = build_query_plan(query)
    assert query_plan.comparison_plan is not None
    assert query_plan.comparison_plan.is_valid
    source = "Alert acknowledgement: 30 minutes\nRetention: 18 months"
    parent = RetrievedParentChunk(
        id="parent-comparison-acquisition",
        document_id="doc-service-table",
        document_name="Service Table",
        text=source,
        source_children=[
            MatchedChildChunk(
                id="comparison-alert-child",
                parent_id="parent-comparison-acquisition",
                document_id="doc-service-table",
                chunk_index=0,
                text="Alert acknowledgement: 30 minutes",
            ),
            MatchedChildChunk(
                id="comparison-retention-child",
                parent_id="parent-comparison-acquisition",
                document_id="doc-service-table",
                chunk_index=1,
                text="Retention: 18 months",
            ),
        ],
    )
    sub_result = RerankedResult(
        parent_chunks=[parent],
        surviving_texts=[source],
        decision="reranked",
        retrieval_count=1,
        evidence_count=1,
    )
    embedder = SimpleNamespace(
        embed_texts=AsyncMock(
            return_value=[
                [0.1]
                for _slot in query_plan.evidence_slot_plan.required_slots
            ]
        )
    )

    with patch(
        "app.services.rag_pipeline.get_embedding_service",
        return_value=embedder,
    ), patch(
        "app.services.rag_pipeline.retrieve_and_rerank",
        new=AsyncMock(return_value=sub_result),
    ):
        result = await _retrieve_comparison_evidence(
            comparison_terms=query_plan.comparison_plan.terms,
            comparison_plan=query_plan.comparison_plan,
            organization_id="org-a",
            bot_id="bot-a",
            retrieval_top_k=10,
            rerank_top_k=5,
            retrieval_mode="hybrid",
            evidence_slot_plan=query_plan.evidence_slot_plan,
        )

    assert result.decision == "comparison_balanced"
    assert {
        binding.slot_id
        for item in result.parent_chunks
        for binding in item.slot_evidence_bindings
    } == set(query_plan.evidence_slot_plan.required_slot_ids)


def test_thai_negative_exclusion_does_not_create_total_qualifier() -> None:
    plan = build_query_plan(
        "เปรียบเทียบสถานะของ CI-101, CI-102 และ CI-103 โดยไม่รวมข้อมูลลูกค้า"
    ).evidence_slot_plan
    assert not any(
        invariant.kind == "qualifier" and invariant.value == "total"
        for slot in plan.required_slots
        for invariant in slot.invariants
    )
    parent = RetrievedParentChunk(
        id="parent-case-register",
        document_id="doc-case-register",
        text=(
            "Record ID: CI101\nCustomer: Siam North\nStatus: Approved\n"
            "Record ID: CI102\nCustomer: Blue Harbor\nStatus: Pending\n"
            "Record ID: CI103\nCustomer: Green Valley\nStatus: Rejected"
        ),
    )

    bound = _bind_parent_slots(parent, plan.required_slots)
    assert {
        binding.record_id: binding.effective_surface
        for binding in bound.slot_evidence_bindings
    } == {
        "CI101": "Approved",
        "CI102": "Pending",
        "CI103": "Rejected",
    }


def test_structural_deadline_binding_uses_line_local_topic_scope() -> None:
    plan = build_query_plan(
        "Which section states the 5 business-day review deadline?"
    ).evidence_slot_plan
    text = (
        "1. Incident records\n"
        "The retention period for incident records is 18 months.\n"
        "A severity-one incident must be acknowledged within 30 minutes.\n"
        "The incident owner must publish a review within 5 business days."
    )
    parent = RetrievedParentChunk(
        id="parent-incident-handbook",
        document_id="doc-incident-handbook",
        document_name="Incident Response Handbook",
        text=text,
        source_children=[
            MatchedChildChunk(
                id=f"incident-child-{index}",
                parent_id="parent-incident-handbook",
                document_id="doc-incident-handbook",
                chunk_index=index,
                text=line,
            )
            for index, line in enumerate(text.splitlines())
        ],
    )

    bound = _bind_parent_slots(parent, plan.required_slots)
    duration_slot = next(slot for slot in plan.required_slots if slot.property == "duration")
    duration_bindings = [
        binding
        for binding in bound.slot_evidence_bindings
        if binding.slot_id == duration_slot.slot_id
    ]

    assert len(duration_bindings) == 1
    assert "5 business days" in duration_bindings[0].effective_surface
    assert "18 months" not in duration_bindings[0].effective_surface
    assert "30 minutes" not in duration_bindings[0].effective_surface


def test_section_identity_binding_keeps_only_the_exact_heading_unit() -> None:
    plan = build_query_plan(
        "ระบุ section 12 ในมาตรฐาน governance และบอกระยะเวลาของ control"
    ).evidence_slot_plan
    text = (
        "Page 11\n"
        "11. Governance section 11\n"
        "Control 11: evidence must be retained for 17 months.\n"
        "Page 12\n"
        "12. Governance section 12\n"
        "12.1 Control objective\n"
        "Control 12: evidence must be retained for 18 months.\n"
        "12.2 Boundary note\n"
        "This section ends before the next numbered heading."
    )
    parent = RetrievedParentChunk(
        id="parent-governance",
        document_id="doc-governance",
        document_name="Long Governance Standard",
        text=text,
        source_children=[
            MatchedChildChunk(
                id=f"governance-child-{index}",
                parent_id="parent-governance",
                document_id="doc-governance",
                chunk_index=index,
                text=line,
            )
            for index, line in enumerate(text.splitlines())
        ],
    )

    bound = _bind_parent_slots(parent, plan.required_slots)
    by_property = {
        slot.property: [
            binding
            for binding in bound.slot_evidence_bindings
            if binding.slot_id == slot.slot_id
        ]
        for slot in plan.required_slots
    }

    assert [item.effective_surface for item in by_property["section_identity"]] == [
        "12. Governance section 12"
    ]
    assert len(by_property["duration"]) == 1
    assert "18 months" in by_property["duration"][0].effective_surface


@pytest.mark.asyncio
async def test_missing_comparison_operands_fall_back_to_valid_slot_acquisition() -> None:
    query = (
        "Which archive period applies to records created in 2026? "
        "Compare the two policy revisions."
    )
    slot_plan = build_query_plan(query).evidence_slot_plan
    planned_result = SimpleNamespace(decision="slot_coverage_complete")

    with patch(
        "app.services.rag_pipeline._retrieve_planned_slot_evidence",
        new=AsyncMock(return_value=planned_result),
    ) as acquire:
        result = await retrieve_and_rerank(
            query_text=query,
            query_embedding=[],
            organization_id="org-a",
            bot_id="bot-a",
            query_intent="COMPARISON",
            comparison_terms=(),
            comparison_plan=None,
            evidence_slot_plan=slot_plan,
        )

    assert result is planned_result
    acquire.assert_awaited_once()


@pytest.mark.asyncio
async def test_invalid_comparison_plan_does_not_preempt_valid_slot_acquisition() -> None:
    query = (
        "Which archive period applies to records created in 2026? "
        "Compare the two policy revisions."
    )
    slot_plan = build_query_plan(query).evidence_slot_plan
    invalid_plan = ComparisonPlan(
        status=ComparisonPlanStatus.MISSING_OPERANDS,
        reason="fewer_than_two_operands",
    )
    planned_result = SimpleNamespace(decision="slot_coverage_complete")

    with patch(
        "app.services.rag_pipeline._retrieve_planned_slot_evidence",
        new=AsyncMock(return_value=planned_result),
    ) as acquire, patch(
        "app.services.rag_pipeline._retrieve_comparison_evidence",
        new=AsyncMock(),
    ) as compare:
        result = await retrieve_and_rerank(
            query_text=query,
            query_embedding=[],
            organization_id="org-a",
            bot_id="bot-a",
            query_intent="COMPARISON",
            comparison_terms=(),
            comparison_plan=invalid_plan,
            evidence_slot_plan=slot_plan,
        )

    assert result is planned_result
    acquire.assert_awaited_once()
    compare.assert_not_awaited()


def test_old_current_policy_roles_bind_by_unique_effective_date_order() -> None:
    plan = build_query_plan(
        "Compare the old and current archive policies, including the effective dates."
    ).evidence_slot_plan
    assert [slot.property for slot in plan.required_slots] == [
        "operand_description",
        "effective dates",
        "operand_description",
        "effective dates",
    ]
    parents = [
        RetrievedParentChunk(
            id="policy-2025",
            document_id="doc-policy-2025",
            document_name="Archive Policy Revision 2025",
            text=(
                "Archive Policy Revision 2025\nPage 1\nPolicy ID: POL-ARCH-2025\n"
                "Effective date: 2025-01-01\nThe archival period is 24 months."
            ),
            matched_children=[
                MatchedChildChunk(
                    id="date-2025",
                    parent_id="policy-2025",
                    document_id="doc-policy-2025",
                    chunk_index=3,
                    text="Effective date: 2025-01-01",
                )
            ],
        ),
        RetrievedParentChunk(
            id="policy-2026",
            document_id="doc-policy-2026",
            document_name="Archive Policy Revision 2026",
            text=(
                "Archive Policy Revision 2026\nPage 1\nPolicy ID: POL-ARCH-2026\n"
                "Effective date: 2026-01-01\nThe archival period is 36 months."
            ),
            matched_children=[
                MatchedChildChunk(
                    id="date-2026",
                    parent_id="policy-2026",
                    document_id="doc-policy-2026",
                    chunk_index=3,
                    text="Effective date: 2026-01-01",
                )
            ],
        ),
    ]

    annotated = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=parents, surviving_texts=[item.text for item in parents]),
        plan,
    )
    bindings = [
        binding
        for parent in annotated.parent_chunks
        for binding in parent.slot_evidence_bindings
    ]
    old_slot_ids = {slot.slot_id for slot in plan.required_slots if slot.subject == "old"}
    current_slot_ids = {
        slot.slot_id for slot in plan.required_slots if slot.subject == "current"
    }

    assert old_slot_ids == {
        binding.slot_id for binding in bindings if binding.parent_id == "policy-2025"
    }
    assert current_slot_ids == {
        binding.slot_id for binding in bindings if binding.parent_id == "policy-2026"
    }
    assert any("24 months" in binding.effective_surface for binding in bindings)
    assert any("36 months" in binding.effective_surface for binding in bindings)


def test_open_ended_thai_comparison_binds_paraphrased_direct_operands() -> None:
    plan = build_query_plan(
        "ขั้นตอนการเบิกค่าใช้จ่ายกับการเคลียร์เงินทดรองจ่ายต่างกันอย่างไร?"
    ).evidence_slot_plan
    reimbursement = RetrievedParentChunk(
        id="parent-reimbursement",
        document_id="doc-policy",
        text=(
            "การเบิกค่าใช้จ่าย ให้พนักงานแนบใบเสร็จและส่งแบบคำขอให้"
            "ผู้จัดการอนุมัติก่อนส่งฝ่ายการเงิน"
        ),
        matched_children=[
            MatchedChildChunk(
                id="child-reimbursement",
                parent_id="parent-reimbursement",
                document_id="doc-policy",
                chunk_index=1,
                text=(
                    "การเบิกค่าใช้จ่าย ให้พนักงานแนบใบเสร็จและส่งแบบคำขอให้"
                    "ผู้จัดการอนุมัติก่อนส่งฝ่ายการเงิน"
                ),
            )
        ],
    )
    cash_advance = RetrievedParentChunk(
        id="parent-cash-advance",
        document_id="doc-policy",
        text=(
            "ผู้รับเงินทดรองต้องเคลียร์ยอดและส่งหลักฐานให้ฝ่ายการเงิน"
            "ภายใน 7 วันหลังเสร็จสิ้นภารกิจ"
        ),
        matched_children=[
            MatchedChildChunk(
                id="child-cash-advance",
                parent_id="parent-cash-advance",
                document_id="doc-policy",
                chunk_index=2,
                text=(
                    "ผู้รับเงินทดรองต้องเคลียร์ยอดและส่งหลักฐานให้ฝ่ายการเงิน"
                    "ภายใน 7 วันหลังเสร็จสิ้นภารกิจ"
                ),
            )
        ],
    )

    bound = [
        _bind_parent_slots(parent, plan.required_slots)
        for parent in (reimbursement, cash_advance)
    ]
    assert _binder_topic_overlap(plan.required_slots[0].subject or "", reimbursement.text)
    assert _binder_operand_description_content_unit(
        plan.required_slots[0], reimbursement.text
    )
    assert _binder_span_has_explicit_proof(
        plan.required_slots[0],
        reimbursement.text,
        allow_collection_unit=True,
        scope_text=reimbursement.text,
        source_scope_text=reimbursement.text,
        invariant_scope_text=reimbursement.text,
    )
    bindings = [
        binding
        for parent in bound
        for binding in parent.slot_evidence_bindings
    ]

    assert {binding.slot_id for binding in bindings} == set(
        plan.required_slot_ids
    )
    assert all(binding.source_unit_id for binding in bindings)
    assert {binding.slot_id for binding in bound[0].slot_evidence_bindings} == {
        plan.required_slot_ids[0]
    }
    assert {binding.slot_id for binding in bound[1].slot_evidence_bindings} == {
        plan.required_slot_ids[1]
    }


def test_open_ended_comparison_binds_exact_procedure_units_from_one_parent() -> None:
    plan = build_query_plan(
        "ขั้นตอนการเบิกค่าใช้จ่ายกับการเคลียร์เงินทดรองจ่ายต่างกันอย่างไร?"
    ).evidence_slot_plan
    reimbursement = (
        "ข้อ 6. ขั้นตอนคือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จ "
        "ส่งให้หัวหน้างานอนุมัติ แล้วส่งให้ฝ่ายการเงินดำเนินการ"
    )
    cash_advance = (
        "ข้อ 8. ต้องเคลียร์เงินทดรองจ่ายภายใน 7 วันทำการหลังจบงานหรือจบทริป"
    )
    parent_text = (
        "นโยบายการเงินและจัดซื้อ\nหน้า 1\n\n"
        f"นโยบายการเงินและจัดซื้อ\n{reimbursement}\n\n"
        "นโยบายการเงินและจัดซื้อ\n"
        "ข้อ 7. ต้องส่งใบเสร็จหรือหลักฐานค่าใช้จ่ายภายใน 30 วัน\n\n"
        "นโยบายการเงินและจัดซื้อ หน้า 2 "
        f"{cash_advance} ข้อ 9. รายการซื้อที่มีมูลค่าเกิน 5,000 บาทต้องได้รับอนุมัติ"
    )
    reimbursement_child = MatchedChildChunk(
        id="child-reimbursement-procedure",
        parent_id="parent-finance-policy",
        document_id="doc-finance-policy",
        ingestion_run_id="run-active",
        chunk_index=1,
        text=f"นโยบายการเงินและจัดซื้อ\n{reimbursement}",
    )
    cash_advance_child = MatchedChildChunk(
        id="child-cash-advance-procedure",
        parent_id="parent-finance-policy",
        document_id="doc-finance-policy",
        ingestion_run_id="run-active",
        chunk_index=3,
        text=(
            "นโยบายการเงินและจัดซื้อ หน้า 2 "
            f"{cash_advance} ข้อ 9. รายการซื้อที่มีมูลค่าเกิน 5,000 บาทต้องได้รับอนุมัติ"
        ),
    )
    parent = RetrievedParentChunk(
        id="parent-finance-policy",
        document_id="doc-finance-policy",
        ingestion_run_id="run-active",
        text=parent_text,
        matched_children=[reimbursement_child],
        source_children=[reimbursement_child, cash_advance_child],
    )

    assert all(
        _contains_comparison_property(parent.text, slot.property)
        for slot in plan.required_slots
    )
    bound = _bind_parent_slots(parent, plan.required_slots)
    bindings_by_slot = {
        slot.slot_id: [
            binding
            for binding in bound.slot_evidence_bindings
            if binding.slot_id == slot.slot_id
        ]
        for slot in plan.required_slots
    }

    assert all(bindings_by_slot.values())
    assert any(
        "แบบฟอร์มเบิกค่าใช้จ่าย" in binding.raw_surface
        for binding in bindings_by_slot[plan.required_slots[0].slot_id]
    )
    assert any(
        "เคลียร์เงินทดรองจ่าย" in binding.raw_surface
        for binding in bindings_by_slot[plan.required_slots[1].slot_id]
    )


def test_explicit_external_entity_topic_cannot_bind_unrelated_numeric_unit() -> None:
    plan = build_query_plan("ราคาหุ้น Apple วันนี้เท่าไหร่?").evidence_slot_plan
    reimbursement = (
        "นโยบายการเงินและจัดซื้อ\n"
        "ข้อ 6. ขั้นตอนคือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จ "
        "ส่งให้หัวหน้างานอนุมัติ แล้วส่งให้ฝ่ายการเงินดำเนินการ"
    )
    unrelated = (
        "นโยบายการเงินและจัดซื้อ หน้า 2 "
        "ข้อ 8. ต้องเคลียร์เงินทดรองจ่ายภายใน 7 วันทำการหลังจบงานหรือจบทริป "
        "ข้อ 9. รายการซื้อที่มีมูลค่าเกิน 5,000 บาทต้องได้รับอนุมัติ"
    )
    page = MatchedChildChunk(
        id="child-page-marker",
        parent_id="parent-finance-policy",
        document_id="doc-finance-policy",
        chunk_index=5,
        text="หน้า 3",
    )
    reimbursement_child = MatchedChildChunk(
        id="child-reimbursement",
        parent_id="parent-finance-policy",
        document_id="doc-finance-policy",
        chunk_index=1,
        text=reimbursement,
    )
    unrelated_child = MatchedChildChunk(
        id="child-finance-policy",
        parent_id="parent-finance-policy",
        document_id="doc-finance-policy",
        chunk_index=3,
        text=unrelated,
    )
    parent = RetrievedParentChunk(
        id="parent-finance-policy",
        document_id="doc-finance-policy",
        text=(
            f"นโยบายการเงินและจัดซื้อ\nหน้า 1\n{reimbursement}\n"
            "ข้อ 7. ต้องส่งใบเสร็จภายใน 30 วันนับจากวันที่เกิดค่าใช้จ่าย\n"
            f"{unrelated}\nหน้า 3\n"
            "ข้อ 10. หลักฐานการเดินทางต้องระบุวันที่ เส้นทาง และจำนวนเงิน"
        ),
        matched_children=[page, unrelated_child],
        source_children=[reimbursement_child, unrelated_child, page],
    )

    bound = _bind_parent_slots(parent, plan.required_slots)

    assert any(
        constraint.kind == "scope.topic" and "Apple" in constraint.value
        for constraint in plan.required_slots[0].source_constraints
    )
    assert bound.slot_evidence_bindings == ()


@pytest.mark.parametrize(
    "query",
    (
        "Does the old policy apply to records created in 2026 without using its effective date?",
        "ข้อมูลของนโยบายเก่ามีผลกับเอกสารที่สร้างปี 2026 หรือไม่ หากไม่ใช้วันที่มีผล?",
    ),
)
def test_excluded_property_is_not_compiled_as_positive_obligation(query: str) -> None:
    plan = build_query_plan(query).evidence_slot_plan

    assert "effective_date" not in {
        slot.property for slot in plan.required_slots
    }
    excluded_only_parent = RetrievedParentChunk(
        id="parent-old-policy",
        document_id="doc-old-policy",
        text="Old archive policy\nEffective date: 2025-01-01",
    )
    bound = _bind_parent_slots(excluded_only_parent, plan.required_slots)
    assert bound.slot_evidence_bindings == ()


def test_positive_effective_date_request_remains_a_required_obligation() -> None:
    query = "What is the policy effective date?"
    plan = build_query_plan(query).evidence_slot_plan

    assert {slot.property for slot in plan.required_slots} == {"effective_date"}


def test_hydrated_sibling_child_supplies_exact_binding_without_parent_ownership() -> None:
    slot = EvidenceSlot(
        slot_id="slot-vacation-duration",
        subject=None,
        property="duration",
        request_text="How many vacation days are available per year?",
        retrieval_query="vacation days per year",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        obligation_kind="scalar",
        invariants=(SlotInvariant("value_type", "duration"),),
    )
    unrelated = MatchedChildChunk(
        id="child-ranked",
        parent_id="parent-policy",
        document_id="doc-policy",
        chunk_index=1,
        text="Remote work requests require manager approval.",
        similarity=0.95,
    )
    exact = MatchedChildChunk(
        id="child-sibling",
        parent_id="parent-policy",
        document_id="doc-policy",
        ingestion_run_id="run-active",
        chunk_index=2,
        text="Employees receive 10 days of vacation per year.",
    )
    parent = RetrievedParentChunk(
        id="parent-policy",
        document_id="doc-policy",
        ingestion_run_id="run-active",
        text=f"{unrelated.text}\n{exact.text}",
        matched_children=[unrelated],
        source_children=[unrelated, exact],
    )

    bound = _bind_parent_slots(parent, (slot,))

    assert len(bound.slot_evidence_bindings) == 1
    binding = bound.slot_evidence_bindings[0]
    assert binding.source_unit_id == "child-sibling"
    assert binding.binding_kind == "hydrated_child"
    assert binding.raw_surface == exact.text


def test_entity_scoped_bullet_records_preserve_person_role_row_ownership() -> None:
    slots = (
        EvidenceSlot(
            slot_id="slot-name",
            subject="University Delta",
            property="name",
            request_text="who is listed",
            retrieval_query="University Delta people",
            requirement=SlotRequirement.REQUIRED,
            ordinal=0,
            obligation_kind="record_field",
            expected_cardinality="many",
        ),
        EvidenceSlot(
            slot_id="slot-role",
            subject="University Delta",
            property="role",
            request_text="what role does each person hold",
            retrieval_query="University Delta roles",
            requirement=SlotRequirement.REQUIRED,
            ordinal=1,
            obligation_kind="record_field",
            expected_cardinality="many",
        ),
    )
    source = "\n".join(
        (
            "[Table column 2] University Delta",
            "- Alice Example",
            "Dean of Research",
            "- Bob Example",
            "Director of Operations",
            "- Alice Example",
            "Dean of Research",
        )
    )
    parent = RetrievedParentChunk(
        id="parent-directory",
        document_id="doc-directory",
        text=source,
    )

    bound = _bind_parent_slots(parent, slots)
    by_row: dict[str, set[str]] = {}
    for binding in bound.slot_evidence_bindings:
        by_row.setdefault(binding.row_id or "", set()).add(binding.slot_id)

    assert len(by_row) == 2
    assert all(slot_ids == {"slot-name", "slot-role"} for slot_ids in by_row.values())
    assert all(
        binding.binding_kind == "validated_bullet_record_field"
        for binding in bound.slot_evidence_bindings
    )


def test_entity_scoped_bullet_records_accept_marker_then_heading_layout() -> None:
    slots = (
        EvidenceSlot(
            slot_id="slot-name",
            subject="University Delta",
            property="name",
            request_text="who is listed",
            retrieval_query="University Delta people",
            requirement=SlotRequirement.REQUIRED,
            ordinal=0,
            obligation_kind="record_field",
            expected_cardinality="many",
        ),
        EvidenceSlot(
            slot_id="slot-role",
            subject="University Delta",
            property="role",
            request_text="what role does each person hold",
            retrieval_query="University Delta roles",
            requirement=SlotRequirement.REQUIRED,
            ordinal=1,
            obligation_kind="record_field",
            expected_cardinality="many",
        ),
    )
    source = "\n".join(
        (
            "[Table column 2]",
            "University Delta",
            "• Alice Example",
            "Dean of Research",
            "• Bob Example",
            "Director of Operations",
            "[/Table column 2]",
            "Unrelated appendix",
        )
    )

    bound = _bind_parent_slots(
        RetrievedParentChunk(
            id="parent-directory-split-heading",
            document_id="doc-directory",
            text=source,
        ),
        slots,
    )
    by_row: dict[str, set[str]] = {}
    for binding in bound.slot_evidence_bindings:
        by_row.setdefault(binding.row_id or "", set()).add(binding.slot_id)

    assert len(by_row) == 2
    assert all(slot_ids == {"slot-name", "slot-role"} for slot_ids in by_row.values())
    assert all("appendix" not in binding.raw_surface for binding in bound.slot_evidence_bindings)


def test_ranked_temporal_children_bind_one_time_obligation_without_label() -> None:
    query = "Within what time must a severity-one incident be acknowledged?"
    slot = build_query_plan(query).evidence_slot_plan.required_slots[0]
    direct = "A severity-one incident must be acknowledged within 30 minutes."
    related = "An unresolved severity-one incident must be escalated after 2 hours."
    parent = RetrievedParentChunk(
        id="parent-temporal",
        document_id="doc-temporal",
        text=f"{direct}\n{related}",
        matched_children=(
            MatchedChildChunk(
                id="child-direct",
                parent_id="parent-temporal",
                document_id="doc-temporal",
                chunk_index=4,
                text=direct,
                similarity=0.90,
                hybrid_score=0.90,
            ),
            MatchedChildChunk(
                id="child-related",
                parent_id="parent-temporal",
                document_id="doc-temporal",
                chunk_index=9,
                text=related,
                similarity=0.60,
                hybrid_score=0.60,
            ),
        ),
    )

    bound = _bind_parent_slots(parent, (slot,))

    assert [binding.raw_surface for binding in bound.slot_evidence_bindings] == [
        direct
    ]


def test_form_record_identity_can_scope_an_unlabelled_month_count() -> None:
    query = "ระยะเวลาเก็บรักษาในแบบฟอร์ม TH-RET-17 คือกี่เดือน?"
    slot = build_query_plan(query).evidence_slot_plan.required_slots[0]
    source = (
        "แบบฟอร์มการเก็บรักษาเอกสาร\n"
        "รหัสแบบฟอร์ม: TH-RET-17\n"
        "ระยะเวลาเก็บรักษา: 24 เดือน"
    )

    bound = _bind_parent_slots(
        RetrievedParentChunk(
            id="parent-retention-form",
            document_id="doc-retention-form",
            text=source,
        ),
        (slot,),
    )

    assert len(bound.slot_evidence_bindings) == 1
    assert bound.slot_evidence_bindings[0].raw_surface == "ระยะเวลาเก็บรักษา: 24 เดือน"


@pytest.mark.parametrize(
    ("query", "source", "unit"),
    (
        (
            "What is the maximum lift weight?",
            "Maximum lift weight: 120 kg",
            "120 kg",
        ),
        (
            "What is the storage limit?",
            "Storage limit: 40 GB",
            "40 GB",
        ),
    ),
)
def test_quantitative_dimensions_require_and_render_numeric_units(
    query: str,
    source: str,
    unit: str,
) -> None:
    query_plan = build_query_plan(query)
    slot = query_plan.evidence_slot_plan.required_slots[0]
    assert any(item.value == "number" for item in slot.invariants)
    assert any(item.value == "quantity" for item in slot.invariants)

    parent = RetrievedParentChunk(
        id="parent-quantity",
        document_id="doc-quantity",
        text=source,
    )
    bound = _bind_parent_slots(parent, (slot,))
    assert len(bound.slot_evidence_bindings) == 1
    assert unit in bound.slot_evidence_bindings[0].raw_surface
    draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=[source],
        slot_plan=query_plan.evidence_slot_plan,
        source_metadata=[bound],
        answer_spec=query_plan.answer_spec,
    )
    assert draft is not None
    assert unit in draft.rendered_answer

    unrelated = RetrievedParentChunk(
        id="parent-quantity-unrelated",
        document_id="doc-quantity",
        text="The maximum lift weight is discussed. Unrelated count: 120",
    )
    assert _bind_parent_slots(unrelated, (slot,)).slot_evidence_bindings == ()


def test_source_scope_does_not_become_control_entity() -> None:
    query = "What is the retention requirement for control 17 in the long standard?"
    plan = build_query_plan(query).evidence_slot_plan
    slot = plan.required_slots[0]

    assert slot.subject == "control 17"
    assert slot.entity_key == "control17"
    assert slot.subject != "control 17 in the long standard"
    assert any(
        constraint.kind == "scope.document"
        and constraint.value == "the long standard"
        for constraint in plan.constraints
    )


def test_filter_predicates_do_not_become_projection_slots() -> None:
    id_plan = build_query_plan(
        "List Record ID for entries with status Active"
    ).evidence_slot_plan
    assert [slot.property for slot in id_plan.required_slots] == ["item"]
    assert all(
        any(
            constraint.kind == "filter.status"
            and constraint.value == "Active"
            for constraint in slot.source_constraints
        )
        for slot in id_plan.required_slots
    )

    date_plan = build_query_plan(
        "Which record has Pending status, and what is its effective date?"
    ).evidence_slot_plan
    assert {slot.property for slot in date_plan.required_slots} == {
        "item",
        "effective_date",
    }
    assert all(
        any(constraint.kind == "filter.status" for constraint in slot.source_constraints)
        for slot in date_plan.required_slots
    )


def test_source_scope_and_command_fragments_do_not_create_cartesian_subjects() -> None:
    command_plan = build_query_plan(
        "Identify the register in the 2026 table and report its retention period"
    ).evidence_slot_plan
    assert len(command_plan.required_slots) == 1
    assert command_plan.required_slots[0].subject is None
    assert any(
        constraint.kind == "scope.document"
        for constraint in command_plan.constraints
    )

    condition_plan = build_query_plan(
        "For a record created in 2026, what is its status?"
    ).evidence_slot_plan
    assert len(condition_plan.required_slots) == 1
    assert condition_plan.required_slots[0].subject is None
    assert any(
        constraint.kind == "scope.document"
        for constraint in condition_plan.constraints
    )


def test_heading_retention_and_month_count_keep_distinct_specific_properties() -> None:
    heading_retention = build_query_plan(
        "What is the heading and retention period in page 5?"
    ).evidence_slot_plan
    assert {slot.property for slot in heading_retention.required_slots} == {
        "heading",
        "retention_period",
    }
    heading_months = build_query_plan(
        "What is the heading and month count?"
    ).evidence_slot_plan
    assert [slot.property for slot in heading_months.required_slots] == [
        "heading",
        "month_count",
    ]

    section_plan = build_query_plan(
        "What is the section identity and control duration?"
    ).evidence_slot_plan
    assert [slot.property for slot in section_plan.required_slots] == [
        "section_identity",
        "duration",
    ]


def test_conditional_archive_policy_compiles_once_per_requested_property() -> None:
    query = (
        "What is the archive policy if condition Cobalt applies, including "
        "revision and retention period?"
    )
    plan = build_query_plan(query).evidence_slot_plan

    assert {slot.property for slot in plan.required_slots} == {
        "policy",
        "revision",
        "effective_condition",
        "retention_period",
    }
    assert len(plan.required_slots) == 4
    assert len({slot.subject for slot in plan.required_slots}) <= 1
    assert any(constraint.kind == "condition" for constraint in plan.constraints)


def test_eight_distinct_obligation_queries_are_not_truncated() -> None:
    slots = tuple(
        EvidenceSlot(
            slot_id=f"slot-eight-{index}",
            subject="Neutral Entity",
            property=f"property_{index}",
            request_text=f"property {index}",
            retrieval_query=f"Neutral Entity property {index}",
            requirement=SlotRequirement.REQUIRED,
            ordinal=index,
        )
        for index in range(8)
    )
    plan = EvidenceSlotPlan(
        slots=slots,
        decomposition_reason="coordinated_requirements",
    )

    assert len(plan.acquisition_queries) == 8
    assert plan.acquisition_queries[-1].endswith("property 7")
    assert plan.requires_slot_acquisition is True


def test_structured_typed_edge_validates_value_shape_not_marker_word() -> None:
    query_plan = build_query_plan("What is the minimum password length?")
    slot = query_plan.evidence_slot_plan.required_slots[0]
    source = "Minimum password length: 14 characters"
    edge = EvidenceEdge(
        evidence_id="typed-length-parent",
        source_index=1,
        source_text=source,
        source_unit_id="typed-length-unit",
        support_reason="structured_field_validation",
    )
    metadata = [{"id": "typed-length-parent", "document_id": "doc-length"}]

    assert _canonical_typed_edge_proves_slot(
        slot,
        edge,
        [source],
        metadata,
    ) is True

    bad_source = "Minimum password length is documented here"
    bad_edge = replace(edge, source_text=bad_source)
    assert _canonical_typed_edge_proves_slot(
        slot,
        bad_edge,
        [bad_source],
        metadata,
    ) is False


def test_more_than_eight_obligations_keeps_all_acquisition_queries_visible() -> None:
    query = (
        "What are the name, status, quota, region, channel, duration, "
        "approval, exception and heading?"
    )
    plan = build_evidence_slot_plan(
        query,
        classify_query(query),
        AnswerSpecification(answer_shape=AnswerShape.SCALAR),
        build_locator_plan(query),
    )

    assert plan.overflowed is True
    assert len(plan.acquisition_queries) == len(
        {slot.retrieval_query.casefold() for slot in plan.slots}
    )


def test_repeated_source_scope_alias_does_not_erase_requested_property() -> None:
    limit_plan = build_query_plan(
        "What is the storage limit in the service limit table?"
    ).evidence_slot_plan
    assert [slot.property for slot in limit_plan.required_slots] == ["limit"]
    assert any(
        constraint.kind == "scope.document"
        for constraint in limit_plan.constraints
    )

    status_plan = build_query_plan(
        "What is the status of Beacon in the budget status register?"
    ).evidence_slot_plan
    assert [slot.property for slot in status_plan.required_slots] == ["status"]


def test_value_shape_precedes_retention_context_and_temporal_scope() -> None:
    month_plan = build_query_plan(
        "In Governance section 12, how many months must Control 12 evidence be retained?"
    ).evidence_slot_plan
    assert [slot.property for slot in month_plan.required_slots] == ["duration"]

    retained_plan = build_query_plan(
        "How long are incident records retained?"
    ).evidence_slot_plan
    assert [slot.property for slot in retained_plan.required_slots] == [
        "retention_period"
    ]

    time_plan = build_query_plan(
        "Within what time must a severity-one incident be acknowledged?"
    ).evidence_slot_plan
    assert [slot.property for slot in time_plan.required_slots] == ["time"]


def test_temporal_policy_questions_compile_identity_and_period_obligations() -> None:
    plan = build_query_plan(
        "Which archive policy applies to records created on or after 2026-01-01, "
        "and what archival period does it set?"
    ).evidence_slot_plan
    assert [slot.property for slot in plan.required_slots] == [
        "policy",
        "archival_period",
    ]
    assert any(
        constraint.kind == "condition.record_temporal"
        for constraint in plan.constraints
    )


def test_comparison_property_aliases_remain_source_surface_and_operand_scoped() -> None:
    plan = build_query_plan(
        "Compare the Beacon and Cedar service targets and escalation channels."
    ).evidence_slot_plan
    assert [slot.property for slot in plan.required_slots] == [
        "service targets",
        "escalation channels",
        "service targets",
        "escalation channels",
    ]
    assert [slot.subject for slot in plan.required_slots] == [
        "Beacon",
        "Beacon",
        "Cedar",
        "Cedar",
    ]
    assert not any(
        constraint.kind.startswith("filter.")
        for constraint in plan.constraints
    )


def test_record_selector_status_is_a_filter_not_a_projection_field() -> None:
    plan = build_query_plan(
        "Which record has Pending status, and what is its effective date?"
    ).evidence_slot_plan
    assert [slot.property for slot in plan.required_slots] == [
        "item",
        "effective_date",
    ]
    assert [(constraint.kind, constraint.value) for constraint in plan.constraints] == [
        ("filter.status", "Pending")
    ]


def test_structural_section_question_preserves_identity_and_requested_deadline() -> None:
    plan = build_query_plan(
        "Which section states the 5 business-day review deadline?"
    ).evidence_slot_plan
    assert [slot.property for slot in plan.required_slots] == [
        "section_identity",
        "duration",
    ]
