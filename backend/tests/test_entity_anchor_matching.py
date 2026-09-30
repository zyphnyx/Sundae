"""Entity identity requires distinctive content rather than shared grammar."""
from types import SimpleNamespace

import pytest
from app.services import rag_pipeline as rag
from app.services.evidence_slots import EvidenceSlot, SlotRequirement
from app.services.vector_search import RetrievedParentChunk, MatchedChildChunk


@pytest.mark.parametrize("subject,source,expected", [
    ("ระบบบัญชีกลางของหน่วยงาน", "ระบบจัดซื้อจัดจ้างของหน่วยงานภาครัฐ", False),
    ("ระบบบัญชีกลาง", "ระบบบัญชีกลางของกรมตัวอย่าง", True),
    ("เวลาตอบรับ Alert", "Alert acknowledgement within 5 minutes", True),
    ("Payroll System 2026", "Procurement System 2026", False),
    ("North Payroll 2026", "South Payroll 2026", False),
    ("ปี 2026 ระบบบัญชีกลาง", "ปี 2026 ระบบจัดซื้อ", False),
    ("ZX-42 inspection", "ZX-420 inspection", False),
])
def test_distinctive_entity_overlap(subject, source, expected):
    assert rag._binder_entity_overlap(subject, source) is expected


def test_request_relevance_excludes_grammatical_connectors():
    query = "ค่าธรรมเนียมของหลักสูตรปริญญาโท"
    slot = SimpleNamespace(request_text=query, retrieval_query=query)
    assert not rag._binder_request_anchor_relevance(slot, "ค่าธรรมเนียมของการจอดรถในมหาวิทยาลัย วันละ 20 บาท")
    assert rag._binder_request_anchor_relevance(slot, "ค่าธรรมเนียมหลักสูตรปริญญาโท ภาคเรียนละ 45,000 บาท")


@pytest.mark.parametrize("child", ["Column A: Procurement System 2026 capacity: 30 litres", "Procurement System 2026 total capacity: 30 litres"])
def test_shared_year_and_system_cannot_transfer_child_ownership(child):
    parent = RetrievedParentChunk(id="p", document_id="d", text="Payroll System 2026 capacity unknown.\n"+child,
        source_children=[MatchedChildChunk(id="c",parent_id="p",document_id="d",text=child,chunk_index=0)])
    slot = EvidenceSlot(slot_id="capacity",subject="Payroll System 2026",property="capacity",
        request_text="Payroll System 2026 capacity",retrieval_query="Payroll System 2026 capacity",
        requirement=SlotRequirement.REQUIRED,ordinal=0)
    assert rag._slot_binding_for_parent(parent,slot) == ()
