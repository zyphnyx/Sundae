from __future__ import annotations

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.evidence_slots import (
    EvidenceSlot,
    SlotRequirement,
    build_evidence_slot_plan,
    build_semantic_evidence_slot_plan,
    operand_identity_proven,
)
from app.services.rag_pipeline import (
    _binder_entity_tokens,
    _binder_property_anchors,
    _binder_request_anchor_relevance,
)
from app.utils.document_structure import build_locator_plan
from app.utils.query_intent import classify_query


def test_thai_entity_terms_keep_negation_condition_and_mixed_identifier():
    tokens = _binder_entity_tokens(
        "กรณีไม่อนุมัติคำขอ ZX-42 ต้องแจ้งภายใน 7 วัน"
    )

    assert {"กรณี", "ไม่", "อนุมัติ", "zx-42", "7", "วัน"} <= tokens


def test_operand_identity_rejects_near_identifier_and_wrong_thai_condition():
    assert operand_identity_proven("รายการ ZX-42", "รายการ ZX-42 อนุมัติแล้ว")
    assert not operand_identity_proven("รายการ ZX-42", "รายการ ZX-420 อนุมัติแล้ว")
    assert operand_identity_proven(
        "กรณีไม่อนุมัติคำขอ",
        "กรณีที่คำขอไม่ได้รับการอนุมัติ",
    )
    assert not operand_identity_proven(
        "กรณีไม่อนุมัติคำขอ",
        "กรณีอนุมัติคำขอแล้ว",
    )
    assert not operand_identity_proven("กรณีไม่อนุมัติ ZX-42", "กรณีอนุมัติ ZX-42")


def test_unknown_property_anchors_use_bounded_request_terms_without_duplicates():
    slot = EvidenceSlot(
        slot_id="slot-dynamic-thai",
        subject=None,
        property="custom_response_rule",
        request_text="เงื่อนไข เงื่อนไข การตอบสนองฉุกเฉิน",
        retrieval_query="เงื่อนไข การตอบสนองฉุกเฉิน",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        obligation_kind="scalar",
    )

    anchors = _binder_property_anchors(slot)

    assert len(anchors) == len(set(anchors))
    assert any("ตอบสนอง" in anchor for anchor in anchors)
    assert "customresponserule" not in anchors
    assert _binder_request_anchor_relevance(
        slot,
        "เงื่อนไขการตอบสนองฉุกเฉิน: ต้องแจ้งภายใน 7 วัน",
    )
    assert not _binder_request_anchor_relevance(
        slot,
        "เงื่อนไขทั่วไป: ใช้กับคำขอทุกประเภท",
    )


def test_generic_request_anchor_relevance_rejects_wrong_value_condition_and_id():
    value_slot = EvidenceSlot(
        slot_id="slot-value-condition",
        subject=None,
        property="custom_condition",
        request_text="เงื่อนไข ZX-42 ที่กำหนดภายใน 7 วัน",
        retrieval_query="เงื่อนไข ZX-42 ภายใน 7 วัน",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        obligation_kind="scalar",
    )
    negated_slot = EvidenceSlot(
        slot_id="slot-negated-condition",
        subject=None,
        property="custom_condition",
        request_text="กรณีไม่อนุมัติ ZX-42",
        retrieval_query="กรณีไม่อนุมัติ ZX-42",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        obligation_kind="scalar",
    )

    assert _binder_request_anchor_relevance(
        value_slot,
        "เงื่อนไข ZX-42 กำหนดให้ดำเนินการภายใน 7 วัน",
    )
    assert not _binder_request_anchor_relevance(
        value_slot,
        "เงื่อนไข ZX-42 กำหนดให้ดำเนินการภายใน 8 วัน",
    )
    assert not _binder_request_anchor_relevance(
        value_slot,
        "เงื่อนไข ZX-420 กำหนดให้ดำเนินการภายใน 7 วัน",
    )
    assert not _binder_request_anchor_relevance(
        negated_slot,
        "กรณีอนุมัติ ZX-42 ให้ดำเนินการต่อ",
    )


@pytest.mark.parametrize("shape", [AnswerShape.SCALAR, AnswerShape.SUMMARY])
def test_heuristic_partial_policy_honors_explicit_non_record_shapes(shape):
    query = "Explain the available incident response guidance."
    plan = build_evidence_slot_plan(
        query,
        classify_query(query),
        AnswerSpecification(answer_shape=shape, operation="explain", allow_partial=True),
        build_locator_plan(query),
    )

    assert plan.completeness_policy == "explicit_partial_allowed"


def test_semantic_partial_policy_honors_summary_and_scalar_candidates():
    for shape, operation in (
        (AnswerShape.SCALAR, "explain"),
        (AnswerShape.SUMMARY, "summarize"),
    ):
        query = "Summarize the incident response guidance."
        plan = build_semantic_evidence_slot_plan(
            request_text=query,
            retrieval_query="incident response guidance",
            answer_spec=AnswerSpecification(
                answer_shape=shape,
                operation=operation,
                allow_partial=True,
            ),
            classification=classify_query(query),
            locator_plan=build_locator_plan(query),
        )

        assert plan.completeness_policy == "explicit_partial_allowed"


def test_partial_policy_stays_strict_for_count_comparison_and_locator_obligations():
    count_query = "Summarize three rules."
    count_plan = build_evidence_slot_plan(
        count_query,
        classify_query(count_query),
        AnswerSpecification(
            answer_shape=AnswerShape.SUMMARY,
            operation="summarize",
            allow_partial=True,
        ),
        build_locator_plan(count_query),
    )
    comparison_query = "Compare Beacon and Cedar response times."
    comparison_plan = build_semantic_evidence_slot_plan(
        request_text=comparison_query,
        retrieval_query=comparison_query,
        answer_spec=AnswerSpecification(
            answer_shape=AnswerShape.COMPARISON,
            operation="compare",
            allow_partial=True,
        ),
        classification=classify_query(comparison_query),
        locator_plan=build_locator_plan(comparison_query),
    )
    locator_query = "Explain section 5 of the incident policy."
    locator_plan = build_semantic_evidence_slot_plan(
        request_text=locator_query,
        retrieval_query=locator_query,
        answer_spec=AnswerSpecification(
            answer_shape=AnswerShape.SUMMARY,
            operation="explain",
            allow_partial=True,
        ),
        classification=classify_query(locator_query),
        locator_plan=build_locator_plan(locator_query),
    )

    assert count_plan.completeness_policy == "all_required"
    assert comparison_plan.completeness_policy == "all_required"
    assert locator_plan.completeness_policy == "all_required"


@pytest.mark.parametrize("operation,cardinality,retain", [
    ("explain", "one", True), ("summarize", "many", True),
    ("count", "one", False), ("compare", "one", False),
    ("extract", "all", False), ("extract", "exact:2", False),
])
def test_missing_slot_candidates_are_context_only_and_strict_requests_still_fail_closed(operation, cardinality, retain):
    from app.services.evidence_slots import EvidenceSlotPlan
    from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
    from app.services.vector_search import RetrievedParentChunk

    slot = EvidenceSlot(slot_id="approval", subject="ZX-42", property="custom_response_rule",
        request_text="เงื่อนไขการอนุมัติ ZX-42", retrieval_query="เงื่อนไขการอนุมัติ ZX-42",
        requirement=SlotRequirement.REQUIRED, ordinal=0, expected_cardinality=cardinality,
        obligation_kind="summary_facet" if operation == "summarize" else "scalar")
    parent = RetrievedParentChunk(id="p", document_id="d", text="เอกสาร ZX-42 อธิบายแนวทางการแจ้งเหตุฉุกเฉิน")
    result = annotate_result_with_slot_plan(RerankedResult([parent], [parent.text]),
        EvidenceSlotPlan(slots=(slot,), operation=operation, completeness_policy="all_required"))
    assert bool(result.parent_chunks) is retain
    assert result.slot_acquisition_trace.all_required_acquired is False
    assert result.slot_acquisition_trace.unavailable_slot_ids == ("approval",)
    assert not result.slot_acquisition_trace.canonical_evidence_slices


@pytest.mark.parametrize("operation,cardinality", [("count", "one"), ("calculate", "one"), ("extract", "all")])
def test_both_compilers_keep_custom_count_and_exhaustive_requests_strict(operation, cardinality):
    from app.services.answer_spec import RequestedField

    query = "Report the available inspection results."
    spec = AnswerSpecification(AnswerShape.RECORDS, operation=operation, cardinality=cardinality,
        allow_partial=True, requested_fields=(RequestedField("inspection_result", "inspection result"),))
    classification = classify_query(query)
    locator = build_locator_plan(query)
    heuristic = build_evidence_slot_plan(query, classification, spec, locator)
    semantic = build_semantic_evidence_slot_plan(request_text=query, retrieval_query=query,
        answer_spec=spec, classification=classification, locator_plan=locator)
    assert heuristic.completeness_policy == semantic.completeness_policy == "all_required"
