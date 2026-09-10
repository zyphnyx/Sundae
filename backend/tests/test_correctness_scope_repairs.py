import pytest

from app.services.query_orchestrator import build_query_plan
from app.services.rag_pipeline import _bind_parent_slots
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import AnswerContract


@pytest.mark.parametrize("query", [
    "ต้องแจ้งล่วงหน้ากี่วัน", "ควรแจ้งล่วงหน้า นานเท่าไรคะ",
    "How much advance notice is required?", "How far in advance must I notify?",
])
def test_missing_notice_subject_requires_clarification(query):
    assert build_query_plan(query).answer_contract is AnswerContract.CLARIFY


@pytest.mark.parametrize("query", [
    "ทำงานจากบ้านต้องแจ้งล่วงหน้ากี่วัน", "ลาพักร้อนต้องแจ้งล่วงหน้ากี่วัน",
    "How much notice is required for vacation?",
])
def test_explicit_notice_subject_does_not_clarify(query):
    assert build_query_plan(query).answer_contract is AnswerContract.DIRECT


def test_notice_follow_up_uses_user_history_and_keeps_new_question():
    plan = build_query_plan("ต้องแจ้งล่วงหน้ากี่วัน", previous_query="ขอข้อมูลลาพักร้อน")
    assert plan.history_used
    assert "ลาพักร้อน" in plan.standalone_query
    assert "ล่วงหน้ากี่วัน" in plan.standalone_query
    assert plan.answer_contract is AnswerContract.DIRECT


@pytest.mark.parametrize("process", ["เบิกค่าใช้จ่าย", "ขอเงินทดรองจ่าย"])
def test_procedure_owns_steps_instead_of_amount_or_policy_title(process):
    plan = build_query_plan(f"อธิบายขั้นตอนการ{process}ตามนโยบายการเงินและจัดซื้อ")
    slots = plan.evidence_slot_plan.required_slots
    assert len(slots) == 1
    assert slots[0].property == "answer"
    source = (f"ข้อ 6. ขั้นตอนการ{process}คือกรอกแบบฟอร์ม แนบใบเสร็จ "
              "ส่งให้หัวหน้างานอนุมัติ แล้วส่งให้ฝ่ายการเงิน\n"
              "ข้อ 7. ต้องส่งใบเสร็จภายใน 30 วัน\n")
    bound = _bind_parent_slots(RetrievedParentChunk(id="p", document_id="d", text=source), slots)
    assert len(bound.slot_evidence_bindings) == 1
    binding = bound.slot_evidence_bindings[0]
    assert all(s in binding.raw_surface for s in ["กรอก", "แนบ", "หัวหน้างาน", "ฝ่ายการเงิน"])
    assert "30 วัน" not in binding.raw_surface
    assert source[binding.start_offset:binding.end_offset] == binding.raw_surface


@pytest.mark.parametrize("left,right", [("มหาวิทยาลัย ก", "สมาคม ข"), ("สถาบัน ค", "องค์กร ง")])
def test_meeting_next_steps_cannot_borrow_another_topics_scope(left, right):
    topic = f"Next Step ความร่วมมือระหว่าง {left} และ {right}"
    plan = build_query_plan(f"อธิบาย {topic} ในรายงานการประชุม")
    source = (f"{topic}\n• ประสานผู้เชี่ยวชาญ\n• พัฒนาหลักสูตร\n"
              "• ส่งเสริมการวิจัยและเครื่องมือแพทย์\nมติที่ประชุม รับทราบ\n"
              "Next Step โครงการอื่น\n• ส่งหนังสือขออนุมัติภาษี\n")
    bound = _bind_parent_slots(RetrievedParentChunk(id="p", document_id="d", text=source), plan.evidence_slot_plan.required_slots)
    assert len(bound.slot_evidence_bindings) == 1
    binding = bound.slot_evidence_bindings[0]
    assert "ประสาน" in binding.raw_surface and "เครื่องมือแพทย์" in binding.raw_surface
    assert "ภาษี" not in binding.raw_surface
    assert source[binding.start_offset:binding.end_offset] == binding.raw_surface
    wrong = RetrievedParentChunk(id="other", document_id="d", text="Next Step โครงการอื่น\n• ส่งหนังสือขออนุมัติภาษี")
    assert not _bind_parent_slots(wrong, plan.evidence_slot_plan.required_slots).slot_evidence_bindings


def test_english_procedure_treats_steps_as_operation_not_a_second_topic():
    plan = build_query_plan("Explain the steps for expense reimbursement under the finance policy")
    source = "Section 4 Expense reimbursement\nSubmit the form, attach receipts, obtain approval and forward to finance.\nSection 5 Travel advances\nClear advances within 7 days."
    parent = RetrievedParentChunk(id="p", document_id="d", document_name="Finance policy", text=source)
    bound = _bind_parent_slots(parent, plan.evidence_slot_plan.required_slots)
    assert len(bound.slot_evidence_bindings) == 1
    assert "attach receipts" in bound.slot_evidence_bindings[0].raw_surface
    assert "Travel advances" not in bound.slot_evidence_bindings[0].raw_surface
