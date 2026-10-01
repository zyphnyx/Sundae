"""Synthetic regression tests for table alignment, imperative modality,
and summary topic coverage preservation.
"""

from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    _source_support_windows,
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
    _legal_article_list_bindings,
    _parser_table_cell_slot_bindings,
    annotate_result_with_slot_plan,
)
from app.services.vector_search import MatchedChildChunk, RetrievedParentChunk
from app.utils.query_intent import AnswerContract, QueryIntent


TABLE_SOURCE_TEXT = """[Table header t1]
หน่วยทดลอง | รายได้ Q1/42 | รายได้ Q2/42 | ต้นทุน Q2/42
[/Table header t1]

[Table row t1.r1]
หน่วยทดลอง: Orchid Habitat Lab
รายได้ Q1/42: 184.20
รายได้ Q2/42: 217.35
ต้นทุน Q2/42: 72.18
[/Table row t1.r1]

[Table row t1.r2]
หน่วยทดลอง: Fern Canopy Lab
รายได้ Q1/42: 149.80
รายได้ Q2/42: 163.40
ต้นทุน Q2/42: 54.62
[/Table row t1.r2]

[Table row t1.r3]
หน่วยทดลอง: Moss Terrace Lab
รายได้ Q1/42: 81.30
รายได้ Q2/42: 91.55
ต้นทุน Q2/42: 33.47
[/Table row t1.r3]

[Table row t1.r4]
หน่วยทดลอง: Lotus Basin Lab
รายได้ Q1/42: 79.25
รายได้ Q2/42: 84.20
ต้นทุน Q2/42: 29.36
[/Table row t1.r4]

[Table row t1.r5]
หน่วยทดลอง: รวมแปลงทดลอง
รายได้ Q1/42: 494.55
รายได้ Q2/42: 556.50
ต้นทุน Q2/42: 189.63
[/Table row t1.r5]"""

TABLE_COLUMN_SOURCE_TEXT = """[Table column 1]
Research Unit
Orchid Habitat Lab
Fern Canopy Lab
[/Table column 1]

[Table column 2]
รายได้ Q2/42
217.35
163.40
[/Table column 2]"""


# ═══════════════════════════════════════════════════════════════════
# 1. Synthetic Table Row Alignment: Orchid Lab -> Q2/42 -> 217.35
# ═══════════════════════════════════════════════════════════════════


def test_legal_article_list_stops_before_neighbor_and_rejects_wrong_topic():
    from app.services.evidence_slots import LocatorConstraint

    text = (
        "หมวดที่ ๗\nข้อ ๒๗ แนวทางการดูแลเรือนเพาะชำอาจประกอบด้วย\n"
        "- (๑) การตรวจความชื้นในช่วงเช้า\n"
        "- (๒) การบันทึกอุณหภูมิประจำวัน\n"
        "ข้อ๒๘ แนวทางการขนส่งต้นกล้า\n- (๑) การห่อรากด้วยวัสดุชื้น"
    )
    parent = RetrievedParentChunk(id="legal-article", document_id="legal-doc", text=text)
    slot = EvidenceSlot(
        slot_id="article-27", subject=None, property="แนวทางการดูแลเรือนเพาะชำตามข้อ ๒๗",
        request_text="แนวทางการดูแลเรือนเพาะชำตามข้อ ๒๗",
        retrieval_query="ข้อ ๒๗ แนวทางการดูแลเรือนเพาะชำ",
        requirement=SlotRequirement.REQUIRED, ordinal=0,
        obligation_kind="structural_locator",
        locator_constraints=(LocatorConstraint(kind="article", ordinal="27", name=None, request_text="ข้อ ๒๗"),),
        source_constraints=(SourceConstraint(
            kind="scope.topic", request_text="แนวทางการดูแลเรือนเพาะชำ",
            value="แนวทางการดูแลเรือนเพาะชำ",
        ),),
    )
    bindings = _legal_article_list_bindings(parent, slot)
    assert len(bindings) == 1
    assert "การบันทึกอุณหภูมิ" in bindings[0].raw_surface
    assert "แนวทางการขนส่ง" not in bindings[0].raw_surface
    assert _legal_article_list_bindings(
        replace(parent, text=text.replace("แนวทางการดูแลเรือนเพาะชำ", "ข้อกำหนดการใช้สีทาผนัง")), slot,
    ) == ()


def test_scanned_memo_total_footer_owns_only_its_exact_amount():
    query = (
        "บันทึกข้อความขออนุมัติงบประมาณจัดหาเครื่องอบเมล็ดพันธุ์ "
        "เสนอของบประมาณรวมทั้งสิ้นเป็นจำนวนเงินเท่าไหร่"
    )
    footer = (
        "[Table row p1.t1.r6]\n"
        "รวมงบประมาณทั้งสิ้น: 48,750.00\n"
        "[/Table row p1.t1.r6]"
    )
    source = (
        "[Table row p1.t1.r2]\n"
        "รายการ: ชุดถาดอบเมล็ดพันธุ์\n"
        "รวมเป็นเงิน: 31,250.00\n"
        "[/Table row p1.t1.r2]\n\n"
        f"{footer}\n\n"
        "จึงเรียนมาเพื่อโปรดพิจารณาอนุมัติให้ดำเนินการจัดหาบริการ "
        "เครื่องอบเมล็ดพันธุ์ตามวงเงินดังกล่าว\n"
        "บันทึกข้อความ — เอกสารจำลองเพื่อทดสอบ OCR"
    )
    parent = RetrievedParentChunk(
        id="memo-parent",
        document_id="memo-document",
        document_name="synthetic-memo.pdf",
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
        request_text="Total budget amount for seed dryer procurement",
        retrieval_query="Find the total budget amount in the seed dryer memo",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        source_constraints=(
            SourceConstraint(kind="scope.document_type", request_text="บันทึกข้อความ", value="บันทึกข้อความ"),
            SourceConstraint(kind="scope.topic", request_text="เครื่องอบเมล็ดพันธุ์", value="เครื่องอบเมล็ดพันธุ์"),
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
    for amount, expected in (("48,750.00", True), ("31,250.00", False)):
        model_reply = f"รวมงบประมาณทั้งสิ้น: {amount} [1]"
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
            assert draft.rendered_answer == "รวมงบประมาณทั้งสิ้น: 48,750.00 [1]"


def test_parser_table_row_binds_only_named_entity_metric_and_period():
    parent = RetrievedParentChunk(
        id="parent-table",
        document_id="document-table",
        chunk_index=0,
        text=TABLE_SOURCE_TEXT,
    )
    slot = EvidenceSlot(
        slot_id="orchid-yield-q2",
        subject="Orchid Habitat Lab",
        property="revenue",
        request_text="รายได้ของ Orchid Habitat Lab ไตรมาส 2/2542",
        retrieval_query="Orchid Habitat Lab Q2/42 revenue",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        entity_key="Orchid Habitat Lab",
        obligation_kind="scalar",
    )
    bindings = _parser_table_cell_slot_bindings(parent, slot)
    assert len(bindings) == 1
    assert "217.35" in bindings[0].raw_surface
    assert "163.40" not in bindings[0].raw_surface
    assert bindings[0].row_id == "t1.r1"
    assert _parser_table_cell_slot_bindings(
        parent,
        replace(
            slot,
            request_text="รายได้ของ Orchid Habitat Lab",
            retrieval_query="Orchid Habitat Lab revenue",
        ),
    ) == ()


def test_table_relational_prefix_extracts_correct_header_and_data_rows():
    """Verify _native_table_relational_prefix correctly extracts headers and preserves entity-to-column rows."""
    rows = [
        ((0.0, 0.0, 100.0, 10.0), ("รายงานผลการดำเนินงาน", "", "")),
        ((0.0, 10.0, 100.0, 20.0), ("หน่วยทดลอง", "รายได้ Q1/42", "รายได้ Q2/42")),
        ((0.0, 20.0, 100.0, 30.0), ("Orchid Habitat Lab", "184.20", "217.35")),
        ((0.0, 30.0, 100.0, 40.0), ("Fern Canopy Lab", "149.80", "163.40")),
        ((0.0, 40.0, 100.0, 50.0), ("Moss Terrace Lab", "81.30", "91.55")),
    ]
    result = _native_table_relational_prefix(rows)
    assert len(result) >= 3
    # Header was chosen as multi-column row index 1
    assert result[0][1] == ("หน่วยทดลอง", "รายได้ Q1/42", "รายได้ Q2/42")
    # First data row
    assert result[1][1] == ("Orchid Habitat Lab", "184.20", "217.35")


def test_focus_record_contexts_preserves_label_column_with_metric_column():
    """Verify _focus_record_contexts preserves entity names when projecting to Q2/42."""
    query = "รายได้ของหน่วยทดลอง Orchid Habitat Lab ในไตรมาส 2/2542 เป็นเท่าไหร่"
    focused = _focus_record_contexts(
        query,
        [TABLE_COLUMN_SOURCE_TEXT],
    )
    assert len(focused) == 1
    focused_text = focused[0]
    # Primary entity label and target value must be retained
    assert "Orchid Habitat" in focused_text
    assert "217.35" in focused_text


@pytest.mark.parametrize("quarter", ["2/42", "2/2542"])
def test_table_grounding_accepts_exact_cell_value(quarter: str):
    """Exact Orchid Lab -> Q2/42 -> 217.35 alignment must accept short and long years."""
    correct_claim = (
        f"รายได้ของหน่วยทดลอง Orchid Habitat Lab ในไตรมาส {quarter} มีจำนวน 217.35 ล้านบาท [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        correct_claim,
        [TABLE_SOURCE_TEXT],
        query_text="รายได้ของหน่วยทดลอง Orchid Habitat Lab ในไตรมาส 2/2542 เป็นเท่าไหร่",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is not None
    assert "217.35" in finalization.answer
    assert finalization.strategy is not GroundedAnswerStrategy.NO_EVIDENCE


@pytest.mark.parametrize("quarter", ["2/42", "2/2542"])
@pytest.mark.parametrize(
    "neighbour_value,description",
    [
        ("184.20", "Q1/42 yield for same unit"),
        ("163.40", "Q2/42 yield for Fern Canopy Lab"),
        ("91.55", "Q2/42 yield for Moss Terrace Lab"),
        ("84.20", "Q2/42 yield for Lotus Basin Lab"),
        ("72.18", "Q2/42 cost for Orchid Habitat Lab"),
    ],
)
def test_table_grounding_rejects_neighbouring_values(quarter: str, neighbour_value: str, description: str):
    """Claims attributing neighboring table values to the target cell must be rejected."""
    wrong_claim = (
        f"รายได้ของหน่วยทดลอง Orchid Habitat Lab ในไตรมาส {quarter} มีจำนวน {neighbour_value} ล้านบาท [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        wrong_claim,
        [TABLE_SOURCE_TEXT],
        query_text="รายได้ของหน่วยทดลอง Orchid Habitat Lab ในไตรมาส 2/2542 เป็นเท่าไหร่",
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
        "ต้นทุน Q2/42: 72.18",
        "ต้นทุน Q2/42: 72.18\nกำไรหลังภาษี Q2/42: 88.64",
    ).replace(
        "รายได้ Q2/42: 217.35",
        "รายได้ Q2/42: 217.35 +12.25",
    )
    query = "รายได้ของ Orchid Habitat Lab ในไตรมาส 2/2542 เป็นเท่าไหร่"
    for value, accepted in (("217.35", True), ("72.18", False), ("88.64", False), ("163.40", False), ("12.25", False)):
        result = finalize_grounded_answer_detailed(
            f"รายได้ของ Orchid Habitat Lab ในไตรมาส 2/2542 มีจำนวน {value} ล้านบาท [1]",
            [source], query_text=query, query_intent=QueryIntent.FACT_QA,
            answer_contract=AnswerContract.DIRECT,
        )
        assert bool(result.answer and value in result.answer) is accepted


@pytest.mark.parametrize(
    "value,accepted",
    [
        ("217.35", True),
        ("184.20", False),
        ("72.18", False),
    ],
)
def test_canonical_draft_preserves_exact_table_cell_not_whole_row(value, accepted):
    query = "รายได้ของหน่วยทดลอง Orchid Habitat Lab ในไตรมาส 2/2542 เป็นเท่าไหร่"
    source = TABLE_SOURCE_TEXT.split("\n\n[Table row t1.r2]", 1)[0]
    row = source[source.index("[Table row t1.r1]"):]
    slot = EvidenceSlot(
        slot_id="yield-q2",
        subject="หน่วยทดลอง Orchid Habitat Lab",
        property="รายได้",
        request_text=query,
        retrieval_query=query,
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        entity_key="หน่วยทดลอง Orchid Habitat Lab",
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
        f"รายได้ของหน่วยทดลอง Orchid Habitat Lab ในไตรมาส 2/2542 "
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
        "รายได้ของ Orchid Habitat Lab ในไตรมาส 2/2542 มีจำนวน 217.35 ล้านบาท [1]",
        [source], query_text="รายได้ของ Orchid Habitat Lab ในไตรมาส 2/2542 เป็นเท่าไหร่",
        query_intent=QueryIntent.FACT_QA, answer_contract=AnswerContract.DIRECT,
    )
    assert result.answer is None or "217.35" not in result.answer


def test_table_grounding_requires_full_latin_entity_identity():
    assert not _text_matches_table_entity(
        "Fern Field Lab yield Q2/42",
        "Fern Canopy Lab",
    )
    wrong_claim = "Fern Field Lab yield Q2/42: 163.40 [1]"
    finalization = finalize_grounded_answer_detailed(
        wrong_claim,
        [TABLE_SOURCE_TEXT],
        query_text="Fern Field Lab yield Q2/42?",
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
Yield Q1/42
80
180
280
[/Table column 2]

[Table column 3]
Yield Q2/42
100
200
[/Table column 3]"""
    assert _table_column_relational_units(ragged_columns) == []
    assert not any(
        "Beta" in unit and "Yield Q2/42: 100" in unit
        for unit in _source_support_windows(ragged_columns)
    )
    finalization = finalize_grounded_answer_detailed(
        "Beta yield Q2/42: 100 [1]",
        [ragged_columns],
        query_text="Beta yield Q2/42?",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is None


@pytest.mark.parametrize("quarter", ["2/42", "2/2542"])
@pytest.mark.parametrize(
    "entity_name,wrong_value,correct_entity",
    [
        ("รวมแปลงทดลอง", "217.35", "Orchid Habitat Lab"),
        ("Orchid Habitat Lab", "556.50", "รวมแปลงทดลอง"),
        ("รวมแปลงทดลอง", "163.40", "Fern Canopy Lab"),
        ("Fern Canopy Lab", "217.35", "Orchid Habitat Lab"),
    ],
)
def test_table_grounding_rejects_cross_entity_value_attribution(
    quarter: str, entity_name: str, wrong_value: str, correct_entity: str
):
    """Values must not be attributed across different entity rows in the table."""
    wrong_claim = (
        f"รายได้ของหน่วยทดลอง {entity_name} ในไตรมาส {quarter} มีจำนวน {wrong_value} ล้านบาท [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        wrong_claim,
        [TABLE_SOURCE_TEXT],
        query_text=f"รายได้ของหน่วยทดลอง {entity_name} ในไตรมาส {quarter} เป็นเท่าไหร่",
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


@pytest.mark.parametrize("quarter", ["2/42", "2/2542"])
def test_table_grounding_accepts_total_row_value(quarter: str):
    """The total row must be accepted for its own synthetic entity."""
    correct_claim = (
        f"รายได้ของหน่วยทดลอง รวมแปลงทดลอง ในไตรมาส {quarter} มีจำนวน 556.50 ล้านบาท [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        correct_claim,
        [TABLE_SOURCE_TEXT],
        query_text=f"รายได้ของหน่วยทดลอง รวมแปลงทดลอง ในไตรมาส {quarter} เป็นเท่าไหร่",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is not None
    assert "556.50" in finalization.answer
    assert finalization.strategy is not GroundedAnswerStrategy.NO_EVIDENCE


# ═══════════════════════════════════════════════════════════════════
# 2. Synthetic Thai Procedural Imperative Modality
# ═══════════════════════════════════════════════════════════════════

LEGAL_SOURCE_TEXT = (
    "ตามคู่มือเรือนเพาะชำ ข้อ ๒๙ ต้นกล้าที่นำเข้าเรือนเพาะชำก่อนวันที่คู่มือมีผลใช้บังคับ "
    "ให้ผู้ดูแลเรือนเพาะชำดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้นให้แล้วเสร็จภายในหกสิบวัน "
    "นับแต่วันที่คู่มือนี้ใช้บังคับ"
)


def test_spelled_thai_deadline_is_a_duration_but_bare_reference_is_not():
    slot = EvidenceSlot(
        slot_id="deadline",
        subject="ต้นกล้าในเรือนเพาะชำ",
        property="จำนวนวัน",
        request_text="ต้องดำเนินการให้แล้วเสร็จภายในกี่วัน",
        retrieval_query="ต้องดำเนินการให้แล้วเสร็จภายในกี่วัน",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    assert source_surface_matches_value_types(
        slot, "ดำเนินการให้แล้วเสร็จภายในหก สิบวัน"
    )
    assert not source_surface_matches_value_types(
        slot, "ให้ดำเนินการภายในระยะเวลาดังกล่าว"
    )
    assert not source_surface_matches_value_types(
        slot, "ประกาศ ณ วันที่ ๒ มกราคม พ.ศ.๒๕๔๒"
    )


@pytest.mark.parametrize(
    "duration,accepted",
    [("หกสิบวัน", True), ("สามสิบวัน", False)],
)
def test_canonical_ocr_deadline_preserves_exact_spelled_duration(duration, accepted):
    source = LEGAL_SOURCE_TEXT.replace("หกสิบวัน", "หก สิบวัน")
    query = (
        "ต้นกล้าที่นำเข้าเรือนเพาะชำก่อนวันที่คู่มือมีผลใช้บังคับ "
        "ต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้นให้แล้วเสร็จภายในกี่วัน"
    )
    slot = EvidenceSlot(
        slot_id="deadline",
        subject="ต้นกล้าในเรือนเพาะชำ",
        property="duration",
        request_text=query,
        retrieval_query=query,
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
        entity_key="ต้นกล้าในเรือนเพาะชำ",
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
        "ต้นกล้าที่นำเข้าเรือนเพาะชำก่อนวันที่คู่มือมีผลใช้บังคับ "
        "ต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้นให้แล้วเสร็จ"
        f"ภายใน{duration}นับแต่วันที่คู่มือนี้ใช้บังคับ [1]"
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
    claim = "ผู้ดูแลเรือนเพาะชำต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้นให้แล้วเสร็จภายใน 60 วัน"
    preserved = _semantic_modality_preserved(claim, LEGAL_SOURCE_TEXT)
    assert preserved is True


def test_thai_legal_imperative_altered_permission_rejected():
    """Altering mandatory 'ให้...ดำเนินการ' to permissive 'อาจดำเนินการ' must be rejected."""
    permissive_claim = "ผู้ดูแลเรือนเพาะชำอาจดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้น"
    preserved = _semantic_modality_preserved(permissive_claim, LEGAL_SOURCE_TEXT)
    assert preserved is False


def test_thai_legal_imperative_altered_negation_rejected():
    """Altering mandatory 'ให้...ดำเนินการ' to negative 'ไม่ต้องดำเนินการ' must be rejected."""
    negated_claim = "ผู้ดูแลเรือนเพาะชำไม่ต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้น"
    preserved = _semantic_modality_preserved(negated_claim, LEGAL_SOURCE_TEXT)
    assert preserved is False


def test_thai_legal_finalization_accepts_valid_imperative_answer():
    """Full finalization pipeline accepts properly cited legal imperative answer."""
    answer = (
        "- ต้นกล้าที่นำเข้าเรือนเพาะชำก่อนวันที่คู่มือนี้ใช้บังคับ "
        "ผู้ดูแลเรือนเพาะชำต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้น"
        "ให้แล้วเสร็จภายในหกสิบวันนับแต่วันที่คู่มือนี้ใช้บังคับ [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        answer,
        [LEGAL_SOURCE_TEXT],
        query_text="ต้นกล้าที่นำเข้าเรือนเพาะชำก่อนวันที่คู่มือมีผลใช้บังคับ ต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้นให้แล้วเสร็จภายในกี่วัน",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert finalization.answer is not None
    assert "หกสิบวัน" in finalization.answer
    assert finalization.strategy is not GroundedAnswerStrategy.NO_EVIDENCE


def test_thai_legal_imperative_altered_deadline_rejected():
    """Altering the mandatory 60-day deadline to 30 days must be rejected."""
    wrong_deadline_answer = (
        "- ต้นกล้าที่นำเข้าเรือนเพาะชำก่อนวันที่คู่มือนี้ใช้บังคับ "
        "ผู้ดูแลเรือนเพาะชำต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้น"
        "ให้แล้วเสร็จภายใน 30 วัน [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        wrong_deadline_answer,
        [LEGAL_SOURCE_TEXT],
        query_text="ต้นกล้าที่นำเข้าเรือนเพาะชำก่อนวันที่คู่มือมีผลใช้บังคับ ต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้นให้แล้วเสร็จภายในกี่วัน",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
    )
    assert (
        finalization.answer is None
        or "30" not in finalization.answer
        or finalization.strategy in (
            GroundedAnswerStrategy.NO_EVIDENCE,
            GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
        )
    )


def test_thai_legal_imperative_altered_condition_rejected():
    """Altering the condition from before the manual date to after it must be rejected."""
    wrong_condition_answer = (
        "- ต้นกล้าที่นำเข้าเรือนเพาะชำหลังวันที่คู่มือนี้ใช้บังคับ "
        "ผู้ดูแลเรือนเพาะชำต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้น"
        "ให้แล้วเสร็จภายในหกสิบวัน [1]"
    )
    finalization = finalize_grounded_answer_detailed(
        wrong_condition_answer,
        [LEGAL_SOURCE_TEXT],
        query_text="ต้นกล้าที่นำเข้าเรือนเพาะชำก่อนวันที่คู่มือมีผลใช้บังคับ ต้องดำเนินการตรวจสอบสุขภาพและจัดทำป้ายประจำต้นให้แล้วเสร็จภายในกี่วัน",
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
                subject="Atlas Orchard Study",
                property="summary",
                request_text="Atlas Orchard Study summary",
                retrieval_query="Atlas Orchard Study summary",
                requirement=SlotRequirement.REQUIRED,
                ordinal=1,
            ),
            EvidenceSlot(
                slot_id="topic_2",
                subject="Atlas Orchard Study",
                property="details",
                request_text="Atlas Orchard Study details",
                retrieval_query="Atlas Orchard Study details",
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

    assert annotated.parent_chunks == [parent1]
    assert annotated.surviving_texts == [parent1.text]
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
        query_text="Summarize Atlas Orchard Study and its details.",
        query_intent=QueryIntent.DOCUMENT_SUMMARY,
        answer_contract=AnswerContract.DIRECT,
        evidence_slot_plan=plan,
        source_metadata=annotated.parent_chunks,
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
                subject="โครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง",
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
        text="เอกสารนี้สรุปภาพรวมของโครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง",
    )
    reranked = RerankedResult(
        parent_chunks=[parent],
        surviving_texts=[parent.text],
        retrieval_count=1,
        evidence_count=1,
    )
    annotated = annotate_result_with_slot_plan(reranked, plan)
    assert annotated.slot_acquisition_trace.all_required_acquired is True

    claim = "เอกสารนี้สรุปภาพรวมของโครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง [1]"
    finalization = finalize_grounded_answer_detailed(
        claim,
        [p.text for p in annotated.parent_chunks],
        query_text="สรุปภาพรวมของโครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง",
        query_intent=QueryIntent.DOCUMENT_SUMMARY,
        answer_contract=AnswerContract.DIRECT,
        evidence_slot_plan=plan,
        source_metadata=[dataclasses.asdict(p) for p in annotated.parent_chunks],
    )
    assert finalization.answer is not None
    assert "เอกสารนี้สรุปภาพรวมของโครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง" in finalization.answer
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
                subject="โครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง",
                property="ภาพรวม",
                request_text="ภาพรวม",
                retrieval_query="ภาพรวม",
                requirement=SlotRequirement.REQUIRED,
                ordinal=1,
                obligation_kind="summary_facet",
            ),
            EvidenceSlot(
                slot_id="topic_2",
                subject="โครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง",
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
        text="เอกสารนี้สรุปภาพรวมและวัตถุประสงค์ของโครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง",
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

    claim = "เอกสารนี้สรุปภาพรวมและวัตถุประสงค์ของโครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง [1]"
    finalization = finalize_grounded_answer_detailed(
        claim,
        [p.text for p in annotated.parent_chunks],
        query_text="สรุปภาพรวมและวัตถุประสงค์ของโครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง",
        query_intent=QueryIntent.DOCUMENT_SUMMARY,
        answer_contract=AnswerContract.DIRECT,
        evidence_slot_plan=plan,
        source_metadata=[dataclasses.asdict(p) for p in annotated.parent_chunks],
    )
    assert finalization.answer is not None
    assert "เอกสารนี้สรุปภาพรวมและวัตถุประสงค์ของโครงการพัฒนาแหล่งเรียนรู้พฤกษศาสตร์จำลอง" in finalization.answer
    assert finalization.strategy in (
        GroundedAnswerStrategy.DETERMINISTIC_SUMMARY,
        GroundedAnswerStrategy.VALIDATED_MODEL,
    )
