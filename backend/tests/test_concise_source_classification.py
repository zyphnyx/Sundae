from types import SimpleNamespace

import pytest

from app.services.query_orchestrator import build_query_plan
from app.services.rag_pipeline import _binder_summary_content_unit, _bind_parent_slots
from app.services.vector_search import RetrievedParentChunk, MatchedChildChunk
from app.utils.document_structure import extract_heading_locators


@pytest.mark.parametrize("text", [
    "ข้อ 21. ต้องตั้งค่า LINE access token และ channel secret เพื่อให้ LINE webhook ตรวจสอบและตอบกลับได้",
    "ข้อ 8. ห้ามเผยแพร่ข้อมูล เว้นแต่ได้รับอนุมัติ",
    "Article 4. Staff must retain receipts for 30 days unless exempt.",
    "Section 2. Requests may be rejected if approval is missing.",
])
def test_numbered_substantive_units_keep_their_structural_identity(text):
    before = extract_heading_locators(text)
    assert before
    assert _binder_summary_content_unit(SimpleNamespace(), text)
    assert extract_heading_locators(text) == before


@pytest.mark.parametrize("text", [
    "ข้อ 21", "ข้อ 21. LINE webhook", "Section 2. Security policy",
    "Article 4. Retention 30 days", "ข้อ 21. ต้องตั้งค่า LINE .... 12",
    "Section 2. Requests must be approved ... 8", "หน้า 2", "Page 3",
])
def test_numbered_labels_and_toc_are_not_substantive_units(text):
    assert not _binder_summary_content_unit(SimpleNamespace(), text)


@pytest.mark.parametrize("query", [
    "รหัสผ่านตามนโยบายความปลอดภัยต้องยาวอย่างน้อยเท่าไร",
    "รหัสผ่านต้องยาวเท่าไหร่",
    "รหัสผ่านต้องมีกี่ตัวอักษร",
    "What is the minimum password length?",
])
def test_password_length_remains_one_scalar_obligation(query):
    plan = build_query_plan(query).evidence_slot_plan
    assert plan.decomposition_reason == "simple_scalar"
    assert len(plan.required_slots) == 1
    assert plan.required_slots[0].property in {"length", "character_count"}


@pytest.mark.parametrize("query", [
    "แสดงรหัสรายการและสถานะของแต่ละรายการ",
    "List each record ID and status",
])
def test_genuine_record_identifiers_still_project_fields(query):
    plan = build_query_plan(query).evidence_slot_plan
    assert plan.decomposition_reason == "record_fields"
    assert len(plan.required_slots) >= 2


def test_numbered_clause_binds_original_child_and_offsets():
    text = "ข้อ 21. ต้องตั้งค่า LINE access token และ channel secret เพื่อให้ LINE webhook ตรวจสอบและตอบกลับ\nได้"
    plan = build_query_plan("อธิบายว่าต้องตั้งค่าอะไรเพื่อให้ LINE webhook ตรวจสอบและตอบกลับได้")
    child = MatchedChildChunk(id="child", parent_id="parent", document_id="doc",
                              chunk_index=0, text=text)
    parent = RetrievedParentChunk(id="parent", document_id="doc", text=text,
                                  matched_children=[child], source_children=[child])
    bound = _bind_parent_slots(parent, plan.evidence_slot_plan.required_slots)
    binding = next(b for b in bound.slot_evidence_bindings if b.source_unit_id == "child")
    assert binding.raw_surface == text
    assert binding.start_offset == 0
    assert binding.end_offset == len(text)
    assert bound.text == text


@pytest.mark.parametrize("prefix", ["", "ข้อ 42. "])
@pytest.mark.parametrize("body", [
    "การส่งเรื่องใช้ส่งคำขอให้ผู้รับผิดชอบตอบแทนระบบ",
    "การสมัครคือการยื่นคำขอให้เจ้าหน้าที่ตรวจสอบ",
])
def test_short_thai_predicate_is_content_with_or_without_ordinal(prefix, body):
    assert _binder_summary_content_unit(SimpleNamespace(), prefix + body)


@pytest.mark.parametrize("prefix", ["", "Section 42. "])
def test_action_sentence_is_content_with_or_without_ordinal(prefix):
    assert _binder_summary_content_unit(SimpleNamespace(), prefix + "Submit the form and attach receipts.")


@pytest.mark.parametrize("text", [
    "การส่งเรื่อง", "ข้อ 42. การส่งเรื่อง", "ข้อ 42. ระยะเวลา 7 วัน",
    "Section 42. Submit the form .... 19",
])
def test_labels_and_toc_do_not_gain_content_from_ordinal(text):
    assert not _binder_summary_content_unit(SimpleNamespace(), text)


def test_thai_function_definition_keeps_child_identity_and_full_qualification():
    text = "ข้อ 42. การส่งเรื่องใช้ส่งคำขอให้เจ้าหน้าที่ตอบแทนระบบเมื่อได้รับอนุมัติ"
    plan = build_query_plan("อธิบายการส่งเรื่อง")
    child = MatchedChildChunk(id="definition", parent_id="p", document_id="d", chunk_index=0, text=text)
    parent = RetrievedParentChunk(id="p", document_id="d", text=text, source_children=[child])
    bound = _bind_parent_slots(parent, plan.evidence_slot_plan.required_slots)
    binding = next(b for b in bound.slot_evidence_bindings if b.source_unit_id == child.id)
    assert binding.raw_surface == text
    assert binding.start_offset == 0 and binding.end_offset == len(text)
