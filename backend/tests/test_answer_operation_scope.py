"""Operation and source-scope boundaries must survive evidence planning."""
import pytest
from dataclasses import replace

from app.services.query_orchestrator import build_query_plan
from app.services.evidence_slots import _obligation_property_matches
from app.services.rag_pipeline import _bind_parent_slots
from app.services.vector_search import RetrievedParentChunk
from app.services.citation_utils import build_slot_owned_canonical_draft


@pytest.mark.parametrize("query", [
    "คัดลอกข้อความข้อ 4 ในนโยบายการเดินทางตามต้นฉบับ",
    "แสดงข้อความข้อ 8 ตามนโยบายการรับสมัครตามต้นฉบับ",
    "Quote article 4 from the travel policy verbatim",
])
def test_source_title_is_not_a_quotation_field(query):
    plan = build_query_plan(query).evidence_slot_plan
    assert len(plan.required_slots) == 1
    assert plan.required_slots[0].property == "answer"
    assert plan.required_slots[0].obligation_kind == "structural_locator"
    assert plan.required_slots[0].locator_constraints


@pytest.mark.parametrize("query", [
    "สรุปข้อกำหนดการรับสมัครในนโยบายการรับสมัคร",
    "สรุปความร่วมมือระหว่างสถาบัน ก กับสมาคม ข ในรายงานการประชุม",
    "Summarize the application requirements in the admissions policy",
])
def test_unfaceted_summary_keeps_collection_operation(query):
    plan = build_query_plan(query).evidence_slot_plan
    assert plan.operation == "summarize"
    assert len(plan.required_slots) == 1
    assert plan.required_slots[0].property == "answer"
    assert plan.required_slots[0].obligation_kind == "summary_collection"
    assert plan.required_slots[0].expected_cardinality == "many"


@pytest.mark.parametrize("query,field", [
    ("What is the revision in the revision policy?", "revision"),
    ("นโยบายในนโยบายการรับสมัครคืออะไร", "policy"),
    ("เวลาในคู่มือการทำงานคือกี่โมง", "time"),
])
def test_requested_property_before_scope_is_not_removed(query, field):
    assert field in {p for p, _ in _obligation_property_matches(query)}


def test_explicit_summary_fields_are_retained():
    plan = build_query_plan("Summarize the status and owner of each record").evidence_slot_plan
    assert {s.property for s in plan.required_slots} >= {"status", "owner"}


def test_bounded_summary_keeps_exact_count():
    plan = build_query_plan("Summarize exactly three rules").evidence_slot_plan
    assert plan.expected_result_count == 3
    assert plan.required_slots[0].obligation_kind == "bounded_summary"


def test_quote_binds_authoritative_slice_and_keeps_exception():
    plan = build_query_plan("คัดลอกข้อความข้อ 4 ในนโยบายการเดินทางตามต้นฉบับ")
    text = "ข้อ 4. ห้ามเดินทาง เว้นแต่ได้รับอนุมัติจากหัวหน้างาน"
    parent = RetrievedParentChunk(id="p", document_id="d", text=text,
        structurally_required=True, structural_slice_id="slice-4",
        source_start_offset=40, source_end_offset=40 + len(text))
    bound = _bind_parent_slots(parent, plan.evidence_slot_plan.required_slots)
    assert len(bound.slot_evidence_bindings) == 1
    binding = bound.slot_evidence_bindings[0]
    assert binding.source_unit_id == "slice-4"
    assert binding.raw_surface == text
    assert (binding.start_offset, binding.end_offset) == (40, 40 + len(text))
    draft = build_slot_owned_canonical_draft(query_text=plan.standalone_query,
        source_texts=[text], source_metadata=[bound], slot_plan=plan.evidence_slot_plan,
        answer_spec=plan.answer_spec)
    assert draft is not None and text in draft.rendered_answer
    wrong = replace(parent, text="ข้อ 5. ต้องส่งใบเสร็จภายใน 30 วัน")
    assert not _bind_parent_slots(wrong, plan.evidence_slot_plan.required_slots).slot_evidence_bindings


@pytest.mark.parametrize("text", ["ข้อ 4", "ข้อ 4. การเดินทาง", "ข้อ 4. ต้องแจ้ง .... 7"])
def test_quote_slice_does_not_make_a_label_or_toc_substantive(text):
    plan = build_query_plan("คัดลอกข้อความข้อ 4 ในนโยบายการเดินทางตามต้นฉบับ")
    parent = RetrievedParentChunk(id="p", document_id="d", text=text,
        structurally_required=True, structural_slice_id="slice-4",
        source_start_offset=0, source_end_offset=len(text))
    assert not _bind_parent_slots(parent, plan.evidence_slot_plan.required_slots).slot_evidence_bindings


def test_summary_collection_cannot_borrow_a_different_topics_content():
    plan = build_query_plan("Summarize the application requirements in the admissions policy")
    source = "Section 4 Application requirements\nSubmit the form and attach proof of identity.\nSection 5 Travel reimbursement\nSubmit receipts within 7 days."
    parent = RetrievedParentChunk(id="p", document_id="d", document_name="Admissions policy", text=source)
    bound = _bind_parent_slots(parent, plan.evidence_slot_plan.required_slots)
    assert len(bound.slot_evidence_bindings) == 1
    binding = bound.slot_evidence_bindings[0]
    assert "proof of identity" in binding.raw_surface
    assert "receipts" not in binding.raw_surface
    assert source[binding.start_offset:binding.end_offset] == binding.raw_surface
    wrong = replace(parent, text="Section 5 Travel reimbursement\nSubmit receipts within 7 days.")
    assert not _bind_parent_slots(wrong, plan.evidence_slot_plan.required_slots).slot_evidence_bindings
