"""Regression tests for table row alignment, Thai legal imperative modality,
and summary topic salient coverage preservation.
"""

from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    _source_support_windows,
    _shared_performance_source_draft,
    _table_column_relational_units,
    _text_matches_table_entity,
    _semantic_modality_preserved,
    build_server_validated_canonical_draft,
    finalize_grounded_answer_detailed,
)
from app.services.docling_parser import _native_table_relational_prefix
from app.services.llm_generator import _focus_record_contexts
from app.services.evidence_slots import (
    EvidenceSlot,
    EvidenceSlotPlan,
    SlotEvidenceBinding,
    SlotRequirement,
    SlotStatus,
    SourceConstraint,
    source_surface_matches_value_types,
)
from app.services.rag_pipeline import (
    RerankedResult,
    _investment_summary_layout_slot_bindings,
    _legal_announcement_field_bindings,
    _legal_article_list_bindings,
    _recommendation_conclusion_slot_bindings,
    _parser_table_cell_slot_bindings,
    annotate_result_with_slot_plan,
)
from app.services.vector_search import MatchedChildChunk, RetrievedParentChunk
from app.utils.query_intent import AnswerContract, QueryIntent


# ═══════════════════════════════════════════════════════════════════
# 1. Complex Table Row Alignment: Cloud & AI -> Q3/68 -> 1,463.75
# ═══════════════════════════════════════════════════════════════════


def test_investment_slide_binds_project_total_and_timeline_without_stage_budget():
    parent = RetrievedParentChunk(
        id="slide-parent", document_id="slide-doc", document_name="slide-deck.pdf",
        text=(
            "Program Investment Summary\nIMPLEMENTATION\n฿5.50M\n"
            "TIMELINE\n6 Months\nTARGET\nProduction\n"
            "STAGE 1\nESTIMATED BUDGET\n฿1.20M THB\n"
            "STAGE 2\nESTIMATED BUDGET\n฿1.85M THB\n"
            "Enterprise Data Architecture 2026"
        ),
    )
    base = dict(
        subject="Enterprise Data Architecture", entity_key="Enterprise Data Architecture",
        requirement=SlotRequirement.REQUIRED, ordinal=0,
        source_constraints=(SourceConstraint(
            kind="โครงการ.โครงการ", request_text="project",
            value="Enterprise Data Architecture 2026",
        ),),
    )
    budget = EvidenceSlot(
        slot_id="slide-budget", property="งบประมาณรวมทั้งโครงการ",
        request_text="งบประมาณรวมทั้งโครงการ (Program Investment Summary)",
        retrieval_query="งบประมาณรวมทั้งโครงการและระยะเวลาที่ใช้", **base,
    )
    timeline = EvidenceSlot(
        slot_id="slide-timeline", property="ระยะเวลา",
        request_text="ระยะเวลาที่ใช้",
        retrieval_query="งบประมาณรวมทั้งโครงการและระยะเวลาที่ใช้", **base,
    )
    budget_binding = _investment_summary_layout_slot_bindings(parent, budget)
    timeline_binding = _investment_summary_layout_slot_bindings(parent, timeline)
    assert [item.raw_surface for item in budget_binding] == ["IMPLEMENTATION: ฿5.50M"]
    assert [item.raw_surface for item in timeline_binding] == ["TIMELINE: 6 Months"]
    assert all("1.20" not in item.raw_surface and "1.85" not in item.raw_surface for item in budget_binding)
    assert _investment_summary_layout_slot_bindings(
        replace(parent, text=parent.text.replace("Enterprise Data Architecture 2026", "Other Project 2026")), budget,
    ) == ()
    assert _investment_summary_layout_slot_bindings(
        replace(parent, text=parent.text.replace("฿5.50M", "Unknown")), budget,
    ) == ()

    bounded = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text]),
        EvidenceSlotPlan(slots=(budget, timeline), operation="extract"),
    )
    assert len(bounded.parent_chunks) == 1
    bound_plan = replace(
        EvidenceSlotPlan(slots=(budget, timeline), operation="extract"),
        slot_evidence_bindings=bounded.parent_chunks[0].slot_evidence_bindings,
    )
    question = "งบประมาณรวมทั้งโครงการของ Enterprise Data Architecture 2026 อยู่ที่เท่าไหร่ และใช้ระยะเวลากี่เดือน"
    for value, expected in (("฿5.50M", True), ("฿1.20M", False)):
        model_reply = (
            f"งบประมาณรวมทั้งโครงการคือ {value} [1]\n"
            "ใช้ระยะเวลาทั้งหมด 6 เดือน [1]"
        )
        draft = build_server_validated_canonical_draft(
            model_reply, [parent.text], query_text=question,
            slot_plan=bound_plan, source_metadata=bounded.parent_chunks,
        )
        assert (draft is not None) is expected
        if draft:
            assert draft.rendered_answer == (
                "- IMPLEMENTATION: ฿5.50M [1]\n- TIMELINE: 6 Months [1]"
            )


def test_shared_performance_fallback_requires_exact_cited_numbers_and_document():
    compact = "Load Test ยืนยัน Throughput ≥ 500 RPS และ P99 Retrieval Latency < 1.5 วินาที"
    detailed = "Performance: API ≥ 500 RPS\nLatency: P95 < 800ms และ P99 < 1.5s"
    slots = tuple(
        EvidenceSlot(
            slot_id=name, subject=None, property=name,
            request_text=name, retrieval_query="performance",
            requirement=SlotRequirement.REQUIRED, ordinal=index,
        )
        for index, name in enumerate(("throughput", "latency"))
    )
    shared = tuple(
        SlotEvidenceBinding(
            slot_id=slot.slot_id, evidence_id=f"compact-{slot.slot_id}",
            source_unit_id="compact-unit", parent_id="compact-parent",
            document_id="doc-1", raw_surface=compact,
        )
        for slot in slots
    )
    split = tuple(
        SlotEvidenceBinding(
            slot_id=slot.slot_id, evidence_id=f"detail-{slot.slot_id}",
            source_unit_id=f"detail-{slot.slot_id}", parent_id="detail-parent",
            document_id="doc-1", raw_surface=detailed,
        )
        for slot in slots
    )
    parents = [
        RetrievedParentChunk(
            id="compact-parent", document_id="doc-1", text=compact,
            slot_evidence_bindings=shared,
        ),
        RetrievedParentChunk(
            id="detail-parent", document_id="doc-1", text=detailed,
            slot_evidence_bindings=split,
        ),
    ]
    plan = EvidenceSlotPlan(slots=slots, operation="extract")
    query = "What throughput and latency does the Load Test require?"
    candidate = "Throughput 500 RPS, P95 800ms และ P99 1.5s [2]"
    draft = _shared_performance_source_draft(
        candidate, [compact, detailed], plan, parents, query,
    )
    assert draft is not None
    assert "500 RPS" in draft.rendered_answer
    assert "P99" in draft.rendered_answer
    assert "[1]" in draft.rendered_answer
    assert _shared_performance_source_draft(
        candidate.replace("500", "900"), [compact, detailed], plan, parents, query,
    ) is None
    foreign = replace(parents[0], document_id="doc-2", slot_evidence_bindings=tuple(
        replace(binding, document_id="doc-2") for binding in shared
    ))
    assert _shared_performance_source_draft(
        candidate, [compact, detailed], plan, [foreign, parents[1]], query,
    ) is None


def test_legal_signature_requires_adjacent_announcement_and_issuer():
    issuer = "สถาบันส่งเสริมเทคโนโลยีปัญญาประดิษฐ์แห่งชาติ"
    text = (
        "บทเฉพาะกาล\nประกาศ ณ วันที่ ๑ ตุลาคม พ.ศ.๒๕68\n\n"
        "บทเฉพาะกาล\n(ศาสตราจารย์ดร.ตัวอย่าง ปัญญาประดิษฐ์) "
        f"ประธานกรรมการ {issuer}"
    )
    parent = RetrievedParentChunk(id="legal-signature", document_id="legal-doc", text=text)
    slot = EvidenceSlot(
        slot_id="signatory", subject=issuer, entity_key=issuer,
        property="signatory", request_text="ผู้ลงนามประกาศ",
        retrieval_query="ผู้ลงนามและวันที่ประกาศ",
        requirement=SlotRequirement.REQUIRED, ordinal=0,
    )
    bindings = _legal_announcement_field_bindings(parent, slot)
    assert len(bindings) == 1
    assert "ศาสตราจารย์" in bindings[0].raw_surface
    assert "ประธานกรรมการ" in bindings[0].raw_surface
    date_bindings = _legal_announcement_field_bindings(
        parent, replace(slot, property="date", request_text="วันที่ประกาศข้อบังคับ"),
    )
    assert len(date_bindings) == 1
    assert date_bindings[0].raw_surface == "ประกาศ ณ วันที่ ๑ ตุลาคม พ.ศ.๒๕68"
    assert issuer in date_bindings[0].structural_scope_surface
    assert _legal_announcement_field_bindings(
        replace(parent, text=text.replace("ประกาศ ณ วันที่", "ลงวันที่")), slot,
    ) == ()
    assert _legal_announcement_field_bindings(
        parent, replace(slot, subject="สถาบันอื่น", entity_key="สถาบันอื่น"),
    ) == ()
    assert _legal_announcement_field_bindings(
        replace(parent, text=text.replace("บทเฉพาะกาล\n(", "ข้อ ๑๖ เรื่องอื่น\n(")), slot,
    ) == ()


def test_legal_article_list_stops_before_neighbor_and_rejects_wrong_topic():
    from app.services.evidence_slots import LocatorConstraint

    text = (
        "หมวดที่ ๓\nข้อ ๑๑ มาตรการทางปกครองภายในอาจประกอบด้วย\n"
        "- (๑) การตักเตือนเป็นลายลักษณ์อักษร\n"
        "- (๒) การจำกัดสิทธิในการเข้าถึงระบบ\n"
        "ข้อ๑๒ มาตรการเยียวยา\n- (๑) การแก้ไขข้อมูล"
    )
    parent = RetrievedParentChunk(id="legal-article", document_id="legal-doc", text=text)
    slot = EvidenceSlot(
        slot_id="article-11", subject=None, property="มาตรการทางปกครองภายในตามข้อ ๑๑",
        request_text="มาตรการทางปกครองภายในตามข้อ ๑๑",
        retrieval_query="ข้อ ๑๑ มาตรการทางปกครองภายใน",
        requirement=SlotRequirement.REQUIRED, ordinal=0,
        obligation_kind="structural_locator",
        locator_constraints=(LocatorConstraint(kind="article", ordinal="11", name=None, request_text="ข้อ ๑๑"),),
        source_constraints=(SourceConstraint(
            kind="scope.topic", request_text="มาตรการทางปกครองภายใน",
            value="มาตรการทางปกครองภายใน",
        ),),
    )
    bindings = _legal_article_list_bindings(parent, slot)
    assert len(bindings) == 1
    assert "การจำกัดสิทธิ" in bindings[0].raw_surface
    assert "มาตรการเยียวยา" not in bindings[0].raw_surface
    assert _legal_article_list_bindings(
        replace(parent, text=text.replace("มาตรการทางปกครองภายใน", "ห้ามมิให้บริษัทเป็นเจ้าของหุ้น")), slot,
    ) == ()


def test_recommendation_conclusion_excludes_contrasting_server():
    source = (
        "02 เปรียบเทียบต้นทุนและสเปกเซิร์ฟเวอร์สำหรับ AI\n"
        "ข้อสรุปเบื้องต้น: สำหรับระบบ AI ภายในองค์กรที่เน้น Documeทt AI, RAG "
        "การเลือก Server B ให้ความสมดุลระหว่าง VRAM และต้นทุนต่อชั่วโมงดีที่สุด "
        "ขณะที่ Server C เหมาะกับงาน Training"
    )
    parent = RetrievedParentChunk(id="recommend-parent", document_id="recommend-doc", text=source)
    query = "แนะนำเซิร์ฟเวอร์รุ่นใดสำหรับระบบ AI ภายในองค์กรที่เน้น Document AI และ RAG พร้อมเหตุผล"
    slot = EvidenceSlot(
        slot_id="recommendation", subject=None, property="answer",
        request_text=query, retrieval_query=query,
        requirement=SlotRequirement.REQUIRED, ordinal=0,
        source_constraints=(SourceConstraint(
            kind="scope.topic", request_text="ระบบ AI ภายในองค์กร",
            value="ระบบ AI ภายในองค์กร",
        ),),
    )
    bindings = _recommendation_conclusion_slot_bindings(parent, slot)
    assert len(bindings) == 1
    assert "Server B" in bindings[0].raw_surface
    assert "Server C" not in bindings[0].raw_surface
    plan = EvidenceSlotPlan(
        slots=(slot,), operation="extract", slot_evidence_bindings=bindings,
    )
    right = build_server_validated_canonical_draft(
        "Server B ถูกแนะนำสำหรับระบบ AI ภายในองค์กรที่เน้น Document AI และ RAG "
        "เพราะสมดุลระหว่าง VRAM และต้นทุนต่อชั่วโมง [1]",
        [source], query_text=query, slot_plan=plan,
        source_metadata=[replace(parent, slot_evidence_bindings=bindings)],
    )
    assert right is not None
    wrong = build_server_validated_canonical_draft(
        "Server C ถูกแนะนำสำหรับระบบ AI ภายในองค์กรที่เน้น Document AI และ RAG "
        "เพราะสมดุลระหว่าง VRAM และต้นทุนต่อชั่วโมง [1]",
        [source], query_text=query, slot_plan=plan,
        source_metadata=[replace(parent, slot_evidence_bindings=bindings)],
    )
    assert wrong is None


TABLE_SOURCE_TEXT = """[Table header t1]
กลุ่มธุรกิจ | รายได้ Q2/68 | รายได้ Q3/68 | ค่าใช้จ่ายดำเนินงาน Q3/68
[/Table header t1]

[Table row t1.r1]
กลุ่มธุรกิจ: Cloud & AI Infrastructure
รายได้ Q2/68: 1,284.50
รายได้ Q3/68: 1,463.75
ค่าใช้จ่ายดำเนินงาน Q3/68: 931.42
[/Table row t1.r1]

[Table row t1.r2]
กลุ่มธุรกิจ: Enterprise Software
รายได้ Q2/68: 976.20
รายได้ Q3/68: 1,024.65
ค่าใช้จ่ายดำเนินงาน Q3/68: 648.83
[/Table row t1.r2]

[Table row t1.r3]
กลุ่มธุรกิจ: Digital Platform
รายได้ Q2/68: 742.80
รายได้ Q3/68: 819.30
ค่าใช้จ่ายดำเนินงาน Q3/68: 548.56
[/Table row t1.r3]

[Table row t1.r4]
กลุ่มธุรกิจ: Cybersecurity & Managed Services
รายได้ Q2/68: 618.45
รายได้ Q3/68: 601.12
ค่าใช้จ่ายดำเนินงาน Q3/68: 418.76
[/Table row t1.r4]

[Table row t1.r5]
กลุ่มธุรกิจ: รวมธุรกิจหลัก
รายได้ Q2/68: 3,621.95
รายได้ Q3/68: 3,908.82
ค่าใช้จ่ายดำเนินงาน Q3/68: 2,547.57
[/Table row t1.r5]"""

TABLE_COLUMN_SOURCE_TEXT = """[Table column 1]
Business Segment
Cloud & AI Infrastructure
Enterprise Software
[/Table column 1]

[Table column 2]
รายได้ Q3/68
1,463.75
1,024.65
[/Table column 2]"""


def test_scanned_memo_total_footer_owns_only_its_exact_amount():
    query = (
        "บันทึกข้อความขออนุมัติงบประมาณจัดหา Cloud Server "
        "เสนอของบประมาณรวมทั้งสิ้นเป็นจำนวนเงินเท่าไหร่"
    )
    footer = (
        "[Table row p1.t1.r6]\n"
        "รวมงบประมาณทั้งสิ้น: 179,600.00\n"
        "[/Table row p1.t1.r6]"
    )
    source = (
        "[Table row p1.t1.r2]\n"
        "รายการ: Cloud GPU Compute Instance\n"
        "รวมเป็นเงิน: 133,200.00\n"
        "[/Table row p1.t1.r2]\n\n"
        f"{footer}\n\n"
        "จึงเรียนมาเพื่อโปรดพิจารณาอนุมัติให้ดำเนินการจัดหาบริการ "
        "Cloud Server ตามวงเงินดังกล่าว\n"
        "บันทึกข้อความ — เอกสารจำลองเพื่อทดสอบ OCR"
    )
    parent = RetrievedParentChunk(
        id="memo-parent",
        document_id="memo-document",
        document_name="Scanned.pdf",
        text=source,
        source_children=[
            MatchedChildChunk(
                id="footer-child",
                parent_id="memo-parent",
                document_id="memo-document",
                text=footer,
                chunk_index=1,
            )
        ],
    )
    slot = EvidenceSlot(
        slot_id="memo-total",
        subject=None,
        property="total_budget",
        request_text="Total budget amount for Cloud Server procurement",
        retrieval_query="Find the total budget amount in the Cloud Server memo",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        source_constraints=(
            SourceConstraint(kind="scope.document_type", request_text="บันทึกข้อความ", value="บันทึกข้อความ"),
            SourceConstraint(kind="scope.topic", request_text="Cloud Server", value="Cloud Server"),
        ),
    )
    plan = EvidenceSlotPlan(slots=(slot,), operation="extract")
    result = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[parent], surviving_texts=[source]),
        plan,
    )
    assert len(result.parent_chunks) == 1
    binding = result.parent_chunks[0].slot_evidence_bindings[0]
    assert binding.raw_surface == footer
    assert binding.source_unit_id == "footer-child"

    metadata = [result.parent_chunks[0]]
    spec = AnswerSpecification(
        answer_shape=AnswerShape.SCALAR,
        operation="extract",
        requested_fields=(RequestedField("total_budget", "memo-total"),),
    )
    for amount, expected in (("179,600.00", True), ("133,200.00", False)):
        model_reply = (
            "บันทึกข้อความขออนุมัติงบประมาณจัดหา Cloud Server "
            f"เสนอของบประมาณรวมทั้งสิ้นเป็นจำนวนเงิน {amount} บาท [1]"
        )
        draft = build_server_validated_canonical_draft(
            model_reply,
            [source],
            query_text=query,
            slot_plan=plan,
            source_metadata=metadata,
            answer_spec=spec,
        )
        assert (draft is not None) is expected
        if draft is not None:
            assert draft.rendered_answer == "รวมงบประมาณทั้งสิ้น: 179,600.00 [1]"


def test_parser_table_row_binds_only_named_entity_metric_and_period():
    parent = RetrievedParentChunk(
        id="parent-table",
        document_id="document-table",
        chunk_index=0,
        text=TABLE_SOURCE_TEXT,
    )
    slot = EvidenceSlot(
        slot_id="cloud-revenue-q3",
        subject="Cloud & AI Infrastructure",
        property="revenue",
        request_text="รายได้ของ Cloud & AI Infrastructure ไตรมาส 3/2568",
        retrieval_query="Cloud & AI Infrastructure Q3/68 revenue",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        entity_key="Cloud & AI Infrastructure",
        obligation_kind="scalar",
    )
    bindings = _parser_table_cell_slot_bindings(parent, slot)
    assert len(bindings) == 1
    assert "1,463.75" in bindings[0].raw_surface
    assert "1,024.65" not in bindings[0].raw_surface
    assert bindings[0].row_id == "t1.r1"
    assert _parser_table_cell_slot_bindings(
        parent,
        replace(
            slot,
            request_text="รายได้ของ Cloud & AI Infrastructure",
            retrieval_query="Cloud & AI Infrastructure revenue",
        ),
    ) == ()


def test_table_relational_prefix_extracts_correct_header_and_data_rows():
    """Verify _native_table_relational_prefix correctly extracts headers and preserves entity-to-column rows."""
    rows = [
        ((0.0, 0.0, 100.0, 10.0), ("รายงานผลการดำเนินงาน", "", "")),
        ((0.0, 10.0, 100.0, 20.0), ("กลุ่มธุรกิจ", "รายได้ Q2/68", "รายได้ Q3/68")),
        ((0.0, 20.0, 100.0, 30.0), ("Cloud & AI Infrastructure", "1,284.50", "1,463.75")),
        ((0.0, 30.0, 100.0, 40.0), ("Enterprise Software", "976.20", "1,024.65")),
        ((0.0, 40.0, 100.0, 50.0), ("Digital Platform", "742.80", "819.30")),
    ]
    result = _native_table_relational_prefix(rows)
    assert len(result) >= 3
    # Header was chosen as multi-column row index 1
    assert result[0][1] == ("กลุ่มธุรกิจ", "รายได้ Q2/68", "รายได้ Q3/68")
    # First data row
    assert result[1][1] == ("Cloud & AI Infrastructure", "1,284.50", "1,463.75")


def test_focus_record_contexts_preserves_label_column_with_metric_column():
    """Verify _focus_record_contexts preserves entity names (column 0) when projecting to Q3/68."""
    query = "งบประมาณหรือรายได้ของกลุ่มธุรกิจ Cloud & AI Infrastructure ในไตรมาส 3/2568 เป็นเท่าไหร่"
    focused = _focus_record_contexts(
        query,
        [TABLE_COLUMN_SOURCE_TEXT],
    )
    assert len(focused) == 1
    focused_text = focused[0]
    # Primary entity label and target value must be retained
    assert "Cloud & AI" in focused_text
    assert "1,463.75" in focused_text


@pytest.mark.parametrize("quarter", ["3/68", "3/2568"])
def test_table_grounding_accepts_exact_cell_value(quarter: str):
    """Exact alignment Cloud & AI Infrastructure -> Q3/68 -> 1,463.75 must be accepted for both 3/68 and 3/2568."""
    correct_claim = (
        f"รายได้ของกลุ่มธุรกิจ Cloud & AI Infrastructure ในไตรมาส {quarter} มีจำนวน 1,463.75 ล้านบาท [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        correct_claim,
        [TABLE_SOURCE_TEXT],
        query_text="งบประมาณหรือรายได้ของกลุ่มธุรกิจ Cloud & AI Infrastructure ในไตรมาส 3/2568 เป็นเท่าไหร่",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is not None
    assert "1,463.75" in finalization.answer
    assert finalization.strategy is not GroundedAnswerStrategy.NO_EVIDENCE


@pytest.mark.parametrize("quarter", ["3/68", "3/2568"])
@pytest.mark.parametrize(
    "neighbour_value,description",
    [
        ("1,284.50", "Q2/68 revenue for same entity"),
        ("1,024.65", "Q3/68 revenue for Enterprise Software"),
        ("819.30", "Q3/68 revenue for Digital Platform"),
        ("601.12", "Q3/68 revenue for Cybersecurity"),
        ("931.42", "Q3/68 expenses for Cloud & AI"),
    ],
)
def test_table_grounding_rejects_neighbouring_values(quarter: str, neighbour_value: str, description: str):
    """Claims attributing neighbouring table values to Cloud & AI Q3/68 revenue must be rejected for both 3/68 and 3/2568."""
    wrong_claim = (
        f"รายได้ของกลุ่มธุรกิจ Cloud & AI Infrastructure ในไตรมาส {quarter} มีจำนวน {neighbour_value} ล้านบาท [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        wrong_claim,
        [TABLE_SOURCE_TEXT],
        query_text="งบประมาณหรือรายได้ของกลุ่มธุรกิจ Cloud & AI Infrastructure ในไตรมาส 3/2568 เป็นเท่าไหร่",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    # The erroneous claim must NOT be accepted as grounded factual answer
    assert (
        finalization.answer is None
        or neighbour_value not in finalization.answer
        or finalization.strategy in (
            GroundedAnswerStrategy.NO_EVIDENCE,
            GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
        )
    )


def test_unrelated_profit_after_tax_column_does_not_block_revenue_proof():
    source = TABLE_SOURCE_TEXT.replace(
        "ค่าใช้จ่ายดำเนินงาน Q3/68: 931.42",
        "ค่าใช้จ่ายดำเนินงาน Q3/68: 931.42\nกำไรหลังภาษี Q3/68: 359.87",
    ).replace(
        "รายได้ Q3/68: 1,463.75",
        "รายได้ Q3/68: 1,463.75 +179.25",
    )
    query = "รายได้ของ Cloud & AI Infrastructure ในไตรมาส 3/2568 เป็นเท่าไหร่"
    for value, accepted in (("1,463.75", True), ("931.42", False), ("359.87", False), ("1,024.65", False), ("179.25", False)):
        result = finalize_grounded_answer_detailed(
            f"รายได้ของ Cloud & AI Infrastructure ในไตรมาส 3/2568 มีจำนวน {value} ล้านบาท [1]",
            [source], query_text=query, query_intent=QueryIntent.FACT_QA,
            answer_contract=AnswerContract.DIRECT,
        )
        assert bool(result.answer and value in result.answer) is accepted


@pytest.mark.parametrize(
    "value,accepted",
    [
        ("1,463.75", True),
        ("1,284.50", False),
        ("931.42", False),
    ],
)
def test_canonical_draft_preserves_exact_table_cell_not_whole_row(value, accepted):
    query = "รายได้ของกลุ่มธุรกิจ Cloud & AI Infrastructure ในไตรมาส 3/2568 เป็นเท่าไหร่"
    source = TABLE_SOURCE_TEXT.split("\n\n[Table row t1.r2]", 1)[0]
    row = source[source.index("[Table row t1.r1]"):]
    slot = EvidenceSlot(
        slot_id="revenue-q3",
        subject="กลุ่มธุรกิจ Cloud & AI Infrastructure",
        property="รายได้",
        request_text=query,
        retrieval_query=query,
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        entity_key="กลุ่มธุรกิจ Cloud & AI Infrastructure",
        obligation_kind="scalar",
    )
    plan = EvidenceSlotPlan(slots=(slot,), operation="extract")
    binding = SlotEvidenceBinding(
        slot_id=slot.slot_id,
        evidence_id="parent-1",
        source_unit_id="row-1",
        parent_id="parent-1",
        source_index=1,
        raw_surface=row,
        document_id="document-1",
        entity_key=slot.entity_key,
    )
    metadata = [{
        "id": "parent-1",
        "document_id": "document-1",
        "text": source,
        "slot_evidence_bindings": [binding.to_dict()],
    }]
    draft = build_server_validated_canonical_draft(
        f"รายได้ของกลุ่มธุรกิจ Cloud & AI Infrastructure ในไตรมาส 3/2568 "
        f"อยู่ที่ {value} ล้านบาท [1]",
        [source],
        query_text=query,
        slot_plan=plan,
        source_metadata=metadata,
    )
    assert (draft is not None) is accepted


@pytest.mark.parametrize("condition_label", ["เงื่อนไข", "เงื่อนไขรายได้"])
def test_table_cell_projection_preserves_shared_row_conditions(condition_label):
    source = TABLE_SOURCE_TEXT.replace(
        "[/Table row t1.r1]",
        f"{condition_label}: หลังได้รับอนุมัติ\n[/Table row t1.r1]",
    )
    result = finalize_grounded_answer_detailed(
        "รายได้ของ Cloud & AI Infrastructure ในไตรมาส 3/2568 มีจำนวน 1,463.75 ล้านบาท [1]",
        [source], query_text="รายได้ของ Cloud & AI Infrastructure ในไตรมาส 3/2568 เป็นเท่าไหร่",
        query_intent=QueryIntent.FACT_QA, answer_contract=AnswerContract.DIRECT,
    )
    assert result.answer is None or "1,463.75" not in result.answer


def test_table_grounding_requires_full_latin_entity_identity():
    assert not _text_matches_table_entity(
        "Enterprise Services revenue Q3/68",
        "Enterprise Software",
    )
    wrong_claim = "Enterprise Services revenue Q3/68: 1,024.65 [1]"
    finalization = finalize_grounded_answer_detailed(
        wrong_claim,
        [TABLE_SOURCE_TEXT],
        query_text="Enterprise Services revenue Q3/68?",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is None


def test_sparse_columns_never_create_entity_value_row_ownership():
    ragged_columns = """[Table column 1]
Business
Alpha
Beta
Gamma
[/Table column 1]

[Table column 2]
Revenue Q2/68
80
180
280
[/Table column 2]

[Table column 3]
Revenue Q3/68
100
200
[/Table column 3]"""
    assert _table_column_relational_units(ragged_columns) == []
    assert not any(
        "Beta" in unit and "Revenue Q3/68: 100" in unit
        for unit in _source_support_windows(ragged_columns)
    )
    finalization = finalize_grounded_answer_detailed(
        "Beta revenue Q3/68: 100 [1]",
        [ragged_columns],
        query_text="Beta revenue Q3/68?",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is None


@pytest.mark.parametrize("quarter", ["3/68", "3/2568"])
@pytest.mark.parametrize(
    "entity_name,wrong_value,correct_entity",
    [
        ("รวมธุรกิจหลัก", "1,463.75", "Cloud & AI Infrastructure"),
        ("Cloud & AI Infrastructure", "3,908.82", "รวมธุรกิจหลัก"),
        ("รวมธุรกิจหลัก", "1,024.65", "Enterprise Software"),
        ("Enterprise Software", "1,463.75", "Cloud & AI Infrastructure"),
    ],
)
def test_table_grounding_rejects_cross_entity_value_attribution(
    quarter: str, entity_name: str, wrong_value: str, correct_entity: str
):
    """Values must not be attributed across different entity rows in the table."""
    wrong_claim = (
        f"รายได้ของกลุ่มธุรกิจ {entity_name} ในไตรมาส {quarter} มีจำนวน {wrong_value} ล้านบาท [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        wrong_claim,
        [TABLE_SOURCE_TEXT],
        query_text=f"งบประมาณหรือรายได้ของกลุ่มธุรกิจ {entity_name} ในไตรมาส {quarter} เป็นเท่าไหร่",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert (
        finalization.answer is None
        or wrong_value not in finalization.answer
        or finalization.strategy in (
            GroundedAnswerStrategy.NO_EVIDENCE,
            GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
        )
    )


@pytest.mark.parametrize("quarter", ["3/68", "3/2568"])
def test_table_grounding_accepts_total_row_value(quarter: str):
    """The total row 'รวมธุรกิจหลัก' -> 3,908.82 must be accepted for its own entity."""
    correct_claim = (
        f"รายได้ของกลุ่มธุรกิจ รวมธุรกิจหลัก ในไตรมาส {quarter} มีจำนวน 3,908.82 ล้านบาท [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        correct_claim,
        [TABLE_SOURCE_TEXT],
        query_text=f"งบประมาณหรือรายได้ของกลุ่มธุรกิจ รวมธุรกิจหลัก ในไตรมาส {quarter} เป็นเท่าไหร่",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is not None
    assert "3,908.82" in finalization.answer
    assert finalization.strategy is not GroundedAnswerStrategy.NO_EVIDENCE


# ═══════════════════════════════════════════════════════════════════
# 2. Thai Legal Imperative Modality (CASE-HIERARCHICAL-LEGAL-02)
# ═══════════════════════════════════════════════════════════════════

LEGAL_SOURCE_TEXT = (
    "ตามบทเฉพาะกาล ข้อ ๑๕ ระบบอัตโนมัติที่เปิดใช้งานอยู่ก่อนวันที่ข้อบังคับมีผลใช้บังคับ "
    "ให้ผู้รับผิดชอบระบบดำเนินการประเมินความเสี่ยงและจัดทำเอกสารให้แล้วเสร็จภายในหนึ่งร้อยแปดสิบวัน "
    "นับแต่วันที่ข้อบังคับนี้ใช้บังคับ"
)


def test_spelled_thai_deadline_is_a_duration_but_bare_reference_is_not():
    slot = EvidenceSlot(
        slot_id="deadline",
        subject="ระบบอัตโนมัติ",
        property="จำนวนวัน",
        request_text="ต้องดำเนินการให้แล้วเสร็จภายในกี่วัน",
        retrieval_query="ต้องดำเนินการให้แล้วเสร็จภายในกี่วัน",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    assert source_surface_matches_value_types(
        slot, "ดำเนินการให้แล้วเสร็จภายในหนึ่ง ร้อยแปดสิบวัน"
    )
    assert not source_surface_matches_value_types(
        slot, "ให้ดำเนินการภายในระยะเวลาดังกล่าว"
    )
    assert not source_surface_matches_value_types(
        slot, "ประกาศ ณ วันที่ ๑ ตุลาคม พ.ศ.๒๕68"
    )


@pytest.mark.parametrize(
    "duration,accepted",
    [("หนึ่งร้อยแปดสิบวัน", True), ("เก้าสิบวัน", False)],
)
def test_canonical_ocr_deadline_preserves_exact_spelled_duration(duration, accepted):
    source = LEGAL_SOURCE_TEXT.replace("หนึ่งร้อยแปดสิบวัน", "หนึ่ง ร้อยแปดสิบวัน")
    query = (
        "ระบบอัตโนมัติที่เปิดใช้งานอยู่ก่อนวันที่ข้อบังคับมีผลใช้บังคับ "
        "ต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสารให้แล้วเสร็จภายในกี่วัน"
    )
    slot = EvidenceSlot(
        slot_id="deadline",
        subject="ระบบอัตโนมัติ",
        property="duration",
        request_text=query,
        retrieval_query=query,
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        entity_key="ระบบอัตโนมัติ",
        obligation_kind="scalar",
    )
    binding = SlotEvidenceBinding(
        slot_id=slot.slot_id,
        evidence_id="parent-1",
        source_unit_id="child-1",
        parent_id="parent-1",
        source_index=1,
        raw_surface=source,
        document_id="document-1",
        entity_key=slot.entity_key,
    )
    metadata = [{
        "id": "parent-1",
        "document_id": "document-1",
        "text": source,
        "slot_evidence_bindings": [binding.to_dict()],
    }]
    claim = (
        "ระบบอัตโนมัติที่เปิดใช้งานอยู่ก่อนวันที่ข้อบังคับมีผลใช้บังคับ "
        "ต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสารให้แล้วเสร็จ"
        f"ภายใน{duration}นับแต่วันที่ข้อบังคับนี้ใช้บังคับ [1]"
    )
    draft = build_server_validated_canonical_draft(
        claim,
        [source],
        query_text=query,
        slot_plan=EvidenceSlotPlan(slots=(slot,), operation="extract"),
        source_metadata=metadata,
        answer_spec=AnswerSpecification(
            answer_shape=AnswerShape.SCALAR,
            operation="extract",
            requested_fields=(RequestedField("duration", "deadline"),),
        ),
    )
    assert (draft is not None) is accepted


def test_thai_legal_imperative_faithful_paraphrase_accepted():
    """Faithful paraphrase with 'ต้องดำเนินการ' matches 'ให้...ดำเนินการ' imperative modality."""
    claim = "ผู้รับผิดชอบระบบต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสารให้แล้วเสร็จภายใน 180 วัน"
    preserved = _semantic_modality_preserved(claim, LEGAL_SOURCE_TEXT)
    assert preserved is True


def test_thai_legal_imperative_altered_permission_rejected():
    """Altering mandatory 'ให้...ดำเนินการ' to permissive 'อาจดำเนินการ' must be rejected."""
    permissive_claim = "ผู้รับผิดชอบระบบอาจดำเนินการประเมินความเสี่ยงและจัดทำเอกสาร"
    preserved = _semantic_modality_preserved(permissive_claim, LEGAL_SOURCE_TEXT)
    assert preserved is False


def test_thai_legal_imperative_altered_negation_rejected():
    """Altering mandatory 'ให้...ดำเนินการ' to negative 'ไม่ต้องดำเนินการ' must be rejected."""
    negated_claim = "ผู้รับผิดชอบระบบไม่ต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสาร"
    preserved = _semantic_modality_preserved(negated_claim, LEGAL_SOURCE_TEXT)
    assert preserved is False


def test_thai_legal_finalization_accepts_valid_imperative_answer():
    """Full finalization pipeline accepts properly cited legal imperative answer."""
    answer = (
        "- ระบบอัตโนมัติที่เปิดใช้งานอยู่ก่อนวันที่ข้อบังคับนี้ใช้บังคับ "
        "ผู้รับผิดชอบระบบต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสาร"
        "ให้แล้วเสร็จภายในหนึ่งร้อยแปดสิบวันนับแต่วันที่ข้อบังคับนี้ใช้บังคับ [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        answer,
        [LEGAL_SOURCE_TEXT],
        query_text="ระบบอัตโนมัติที่เปิดใช้งานอยู่ก่อนวันที่ข้อบังคับมีผลใช้บังคับ ต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสารให้แล้วเสร็จภายในกี่วัน",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is not None
    assert "หนึ่งร้อยแปดสิบวัน" in finalization.answer
    assert finalization.strategy is not GroundedAnswerStrategy.NO_EVIDENCE


def test_thai_legal_imperative_altered_deadline_rejected():
    """Altering mandatory deadline from 180 days to 90 days must be rejected."""
    wrong_deadline_answer = (
        "- ระบบอัตโนมัติที่เปิดใช้งานอยู่ก่อนวันที่ข้อบังคับนี้ใช้บังคับ "
        "ผู้รับผิดชอบระบบต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสาร"
        "ให้แล้วเสร็จภายใน 90 วัน [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        wrong_deadline_answer,
        [LEGAL_SOURCE_TEXT],
        query_text="ระบบอัตโนมัติที่เปิดใช้งานอยู่ก่อนวันที่ข้อบังคับมีผลใช้บังคับ ต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสารให้แล้วเสร็จภายในกี่วัน",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert (
        finalization.answer is None
        or "90" not in finalization.answer
        or finalization.strategy in (
            GroundedAnswerStrategy.NO_EVIDENCE,
            GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
        )
    )


def test_thai_legal_imperative_altered_condition_rejected():
    """Altering condition from 'ก่อนวันที่ข้อบังคับมีผลใช้บังคับ' to 'หลัง' must be rejected."""
    wrong_condition_answer = (
        "- ระบบอัตโนมัติที่เปิดใช้งานหลังวันที่ข้อบังคับนี้ใช้บังคับ "
        "ผู้รับผิดชอบระบบต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสาร"
        "ให้แล้วเสร็จภายในหนึ่งร้อยแปดสิบวัน [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        wrong_condition_answer,
        [LEGAL_SOURCE_TEXT],
        query_text="ระบบอัตโนมัติที่เปิดใช้งานอยู่ก่อนวันที่ข้อบังคับมีผลใช้บังคับ ต้องดำเนินการประเมินความเสี่ยงและจัดทำเอกสารให้แล้วเสร็จภายในกี่วัน",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert (
        finalization.answer is None
        or finalization.strategy in (
            GroundedAnswerStrategy.NO_EVIDENCE,
            GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
        )
    )


def test_temporal_gate_allows_multi_condition_and_rejects_conflicting():
    """Verify that multi-condition sentences like 'after approval and before deployment'
    are accepted when matching source events, and rejected when conditions conflict with source events.
    """
    source = "Submit the report after approval and before deployment."
    valid_claim = "Submit the report after approval and before deployment. [1]"
    finalization = finalize_grounded_answer_detailed(
        valid_claim,
        [source],
        query_text="When to submit the report?",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is not None
    assert "after approval and before deployment" in finalization.answer

    conflicting_claim = "Submit the report before approval and after deployment. [1]"
    conflict_finalization = finalize_grounded_answer_detailed(
        conflicting_claim,
        [source],
        query_text="When to submit the report?",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert conflict_finalization.answer is None or conflict_finalization.strategy in (
        GroundedAnswerStrategy.NO_EVIDENCE,
        GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
    )


def test_temporal_gate_matches_distinct_approval_events_before_comparing_direction():
    source = "Submit the report after initial approval and before final approval."
    unchanged = finalize_grounded_answer_detailed(
        source + " [1]",
        [source],
        query_text="When to submit the report?",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert unchanged.answer is not None

    swapped = finalize_grounded_answer_detailed(
        "Submit the report before initial approval and after final approval. [1]",
        [source],
        query_text="When to submit the report?",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert swapped.answer is None

    paraphrased_swap = finalize_grounded_answer_detailed(
        "Submit the report before first approval and after last approval. [1]",
        [source],
        query_text="When to submit the report?",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert paraphrased_swap.answer is None


# ═══════════════════════════════════════════════════════════════════
# 3. Summary Topic Salient Coverage Preservation (rag_pipeline.py:5440)
# ═══════════════════════════════════════════════════════════════════


def test_summary_topic_salient_coverage_does_not_invent_missing_slots():
    """Unrelated retrieval text cannot be attached to unproved summary topics."""
    plan = EvidenceSlotPlan(
        operation="summarize",
        completeness_policy="all_required",
        slots=(
            EvidenceSlot(
                slot_id="topic_1",
                subject="Project X",
                property="summary",
                request_text="Project X summary",
                retrieval_query="Project X summary",
                requirement=SlotRequirement.REQUIRED,
                ordinal=1,
            ),
            EvidenceSlot(
                slot_id="topic_2",
                subject="Project X",
                property="details",
                request_text="Project X details",
                retrieval_query="Project X details",
                requirement=SlotRequirement.REQUIRED,
                ordinal=2,
            ),
        ),
    )
    parent1 = RetrievedParentChunk(
        id="chunk-1",
        document_id="cafeteria",
        chunk_index=0,
        text="The cafeteria serves breakfast every morning.",
    )
    reranked = RerankedResult(
        parent_chunks=[parent1],
        surviving_texts=[parent1.text],
        retrieval_count=1,
        evidence_count=1,
    )

    annotated = annotate_result_with_slot_plan(reranked, plan)

    assert annotated.parent_chunks == []
    assert annotated.surviving_texts == []
    trace = getattr(annotated, "slot_acquisition_trace", None)
    assert trace is not None
    assert trace.all_required_acquired is False
    assert set(trace.unavailable_slot_ids) == {"topic_1", "topic_2"}
    assert not any(
        b.binding_kind == "summary_topic_salient_coverage"
        for b in trace.canonical_evidence_slices
    )

    finalization = finalize_grounded_answer_detailed(
        "- The cafeteria serves breakfast every morning. [1]",
        [p.text for p in annotated.parent_chunks],
        query_text="Summarize Project X and its details.",
        query_intent=QueryIntent.DOCUMENT_SUMMARY,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is None


def test_summary_topic_salient_coverage_end_to_end_finalization():
    """End-to-end test proving required topics are acquired and the summary survives finalization."""
    import dataclasses

    plan = EvidenceSlotPlan(
        operation="summarize",
        completeness_policy="all_required",
        slots=(
            EvidenceSlot(
                slot_id="topic_1",
                subject="โครงการพัฒนาระบบคลาวด์",
                property="ภาพรวม",
                request_text="ภาพรวม",
                retrieval_query="ภาพรวม",
                requirement=SlotRequirement.REQUIRED,
                ordinal=1,
                obligation_kind="summary_facet",
            ),
        ),
    )
    parent = RetrievedParentChunk(
        id="chunk-summary-1",
        document_id="doc-summary-1",
        chunk_index=0,
        text="เอกสารนี้สรุปภาพรวมของโครงการพัฒนาระบบคลาวด์",
    )
    reranked = RerankedResult(
        parent_chunks=[parent],
        surviving_texts=[parent.text],
        retrieval_count=1,
        evidence_count=1,
    )
    annotated = annotate_result_with_slot_plan(reranked, plan)
    assert annotated.slot_acquisition_trace.all_required_acquired is True

    claim = "เอกสารนี้สรุปภาพรวมของโครงการพัฒนาระบบคลาวด์ [1]"
    finalization = finalize_grounded_answer_detailed(
        claim,
        [p.text for p in annotated.parent_chunks],
        query_text="สรุปภาพรวมของโครงการพัฒนาระบบคลาวด์",
        query_intent=QueryIntent.DOCUMENT_SUMMARY,
        answer_contract=AnswerContract.DIRECT,
        evidence_slot_plan=plan,
        source_metadata=[dataclasses.asdict(p) for p in annotated.parent_chunks],
    )
    assert finalization.answer is not None
    assert "เอกสารนี้สรุปภาพรวมของโครงการพัฒนาระบบคลาวด์" in finalization.answer
    assert finalization.strategy in (
        GroundedAnswerStrategy.DETERMINISTIC_SUMMARY,
        GroundedAnswerStrategy.VALIDATED_MODEL,
    )


def test_summary_topic_salient_coverage_end_to_end_multiple_required_slots_survive_finalization():
    """End-to-end test with multiple (>= 2) required slots proving both are acquired via salient coverage and survive finalization."""
    import dataclasses

    plan = EvidenceSlotPlan(
        operation="summarize",
        completeness_policy="all_required",
        slots=(
            EvidenceSlot(
                slot_id="topic_1",
                subject="โครงการพัฒนาระบบคลาวด์",
                property="ภาพรวม",
                request_text="ภาพรวม",
                retrieval_query="ภาพรวม",
                requirement=SlotRequirement.REQUIRED,
                ordinal=1,
                obligation_kind="summary_facet",
            ),
            EvidenceSlot(
                slot_id="topic_2",
                subject="โครงการพัฒนาระบบคลาวด์",
                property="วัตถุประสงค์",
                request_text="วัตถุประสงค์",
                retrieval_query="วัตถุประสงค์",
                requirement=SlotRequirement.REQUIRED,
                ordinal=2,
                obligation_kind="summary_facet",
            ),
        ),
    )
    parent = RetrievedParentChunk(
        id="chunk-summary-2",
        document_id="doc-summary-2",
        chunk_index=0,
        text="เอกสารนี้สรุปภาพรวมและวัตถุประสงค์ของโครงการพัฒนาระบบคลาวด์",
    )
    reranked = RerankedResult(
        parent_chunks=[parent],
        surviving_texts=[parent.text],
        retrieval_count=1,
        evidence_count=1,
    )
    annotated = annotate_result_with_slot_plan(reranked, plan)
    assert annotated.slot_acquisition_trace.all_required_acquired is True
    assert len(annotated.slot_acquisition_trace.unavailable_slot_ids) == 0
    assert len([s for s in annotated.slot_acquisition_trace.states if s.status == SlotStatus.ACQUIRED]) >= 2

    claim = "เอกสารนี้สรุปภาพรวมและวัตถุประสงค์ของโครงการพัฒนาระบบคลาวด์ [1]"
    finalization = finalize_grounded_answer_detailed(
        claim,
        [p.text for p in annotated.parent_chunks],
        query_text="สรุปภาพรวมและวัตถุประสงค์ของโครงการพัฒนาระบบคลาวด์",
        query_intent=QueryIntent.DOCUMENT_SUMMARY,
        answer_contract=AnswerContract.DIRECT,
        evidence_slot_plan=plan,
        source_metadata=[dataclasses.asdict(p) for p in annotated.parent_chunks],
    )
    assert finalization.answer is not None
    assert "เอกสารนี้สรุปภาพรวมและวัตถุประสงค์ของโครงการพัฒนาระบบคลาวด์" in finalization.answer
    assert finalization.strategy in (
        GroundedAnswerStrategy.DETERMINISTIC_SUMMARY,
        GroundedAnswerStrategy.VALIDATED_MODEL,
    )
