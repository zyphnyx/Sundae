import pytest
from app.utils.document_structure import (
    extract_locator_mentions,
    LocatorMention,
    LocatorSpecificity,
    StructuralAnchor,
    DocumentStructureIndex,
)
from app.services.locator_resolver import resolve_locator_plan_against_indexes
from app.utils.document_structure import build_locator_plan


def test_parenthesized_section_heading_name_extraction():
    """Verify that 'Section 5.3 (Optimizer)' extracts both ordinal '5.3' and name 'Optimizer'."""
    text = "According to Section 5.3 (Optimizer), what optimizer was used?"
    mentions = extract_locator_mentions(text)
    assert len(mentions) >= 1
    m = mentions[0]
    assert m.ordinal == "5.3"
    assert m.name == "Optimizer"
    assert "Section 5.3" in m.raw_text


def test_thai_parenthesized_section_heading_name_extraction():
    """Verify that 'ข้อ ๓๔ (วิธีตลาดอิเล็กทรอนิกส์)' extracts ordinal '34' and name."""
    text = "ตามข้อ ๓๔ (วิธีตลาดอิเล็กทรอนิกส์) การจัดซื้อต้องดำเนินการอย่างไร"
    mentions = extract_locator_mentions(text)
    assert len(mentions) >= 1
    m = mentions[0]
    assert m.ordinal == "34"
    assert m.name == "วิธีตลาดอิเล็กทรอนิกส์"


def test_disambiguate_section_by_parenthesized_name():
    """Two manuals contain section 5.3; query specifies name in parens, resolving to the matching one."""
    plan = build_locator_plan("Check Section 5.3 (Calibration Protocol) for sensor setup")
    # If name was extracted:
    anchor_wrong = StructuralAnchor(
        document_id="doc-wrong", ingestion_run_id="run-1", parent_id="p-1",
        chunk_index=1, raw_heading="5.3 Bio-refinery Project", kind="ordinal",
        ordinal="5.3", title="Bio-refinery Project", document_name="annual_report.pdf",
        anchor_id="a-1", scope_id="s-1"
    )
    anchor_right = StructuralAnchor(
        document_id="doc-right", ingestion_run_id="run-1", parent_id="p-2",
        chunk_index=5, raw_heading="5.3 Calibration Protocol", kind="ordinal",
        ordinal="5.3", title="Calibration Protocol", document_name="sensor_manual.pdf",
        anchor_id="a-2", scope_id="s-2"
    )
    idx_wrong = DocumentStructureIndex(
        document_id="doc-wrong", ingestion_run_id="run-1", document_name="annual_report.pdf",
        anchors=(anchor_wrong,), scopes=()
    )
    idx_right = DocumentStructureIndex(
        document_id="doc-right", ingestion_run_id="run-1", document_name="sensor_manual.pdf",
        anchors=(anchor_right,), scopes=()
    )
    resolved = resolve_locator_plan_against_indexes(plan, (idx_wrong, idx_right))
    assert len(resolved.resolutions) == 1
    res = resolved.resolutions[0]
    assert res.status.value == "resolved"
    assert len(res.selected) == 1
    assert res.selected[0].document_id == "doc-right"


def test_clause_19_and_190_exact_identity():
    """Thai handbook contains clauses ๑๙ and ๑๙๐; preserve exact clause identity without substring bleed."""
    plan_19 = build_locator_plan("ตามข้อ ๑๙ มีหลักเกณฑ์อย่างไร")
    plan_190 = build_locator_plan("ตามข้อ ๑๙๐ มีหลักเกณฑ์อย่างไร")
    
    assert plan_19.mentions[0].ordinal == "19"
    assert plan_190.mentions[0].ordinal == "190"
    
    anchor_19 = StructuralAnchor(
        document_id="doc-legal", ingestion_run_id="run-1", parent_id="p-19",
        chunk_index=19, raw_heading="ข้อ ๑๙ การลาหยุดงาน", kind="article",
        ordinal="19", title="การลาหยุดงาน", document_name="handbook.pdf",
        anchor_id="a-19", scope_id="s-19"
    )
    anchor_190 = StructuralAnchor(
        document_id="doc-legal", ingestion_run_id="run-1", parent_id="p-190",
        chunk_index=190, raw_heading="ข้อ ๑๙๐ เบี้ยเลี้ยงและค่าพาหนะ", kind="article",
        ordinal="190", title="เบี้ยเลี้ยงและค่าพาหนะ", document_name="handbook.pdf",
        anchor_id="a-190", scope_id="s-190"
    )
    idx = DocumentStructureIndex(
        document_id="doc-legal", ingestion_run_id="run-1", document_name="handbook.pdf",
        anchors=(anchor_19, anchor_190), scopes=()
    )
    
    res_19 = resolve_locator_plan_against_indexes(plan_19, (idx,))
    assert res_19.resolutions[0].status.value == "resolved"
    assert res_19.resolutions[0].selected[0].ordinal == "19"
    
    res_190 = resolve_locator_plan_against_indexes(plan_190, (idx,))
    assert res_190.resolutions[0].status.value == "resolved"
    assert res_190.resolutions[0].selected[0].ordinal == "190"


def test_cross_language_dotted_ordinal_not_falsely_resolved():
    """An English query looking for 'Section 5.3' must not falsely resolve to a Thai-only heading when name conflicts."""
    plan = build_locator_plan("According to Section 5.3 (Optimizer), what is beta?")
    anchor_thai = StructuralAnchor(
        document_id="doc-thai", ingestion_run_id="run-1", parent_id="p-1",
        chunk_index=1, raw_heading="5.3) โครงการโรงกลั่นชีวภาพ", kind="ordinal",
        ordinal="5.3", title="โครงการโรงกลั่นชีวภาพ", document_name="thai_report.pdf",
        anchor_id="a-thai", scope_id="s-thai"
    )
    idx_thai = DocumentStructureIndex(
        document_id="doc-thai", ingestion_run_id="run-1", document_name="thai_report.pdf",
        anchors=(anchor_thai,), scopes=()
    )
    resolved = resolve_locator_plan_against_indexes(plan, (idx_thai,))
    # It must NOT resolve to doc-thai! It should be NOT_FOUND or AMBIGUOUS
    assert resolved.resolutions[0].status.value in {"not_found", "ambiguous"}


def test_two_manuals_both_contain_section_7_2_retrieve_from_requested_manual():
    """Astra synthetic check: Two invented manuals both contain section 7.2; retrieve the section from the requested manual."""
    # Scenario A: Disambiguated by parenthesized section heading title
    plan_pump = build_locator_plan("Check Section 7.2 (Pump Maintenance) for pressure relief settings")
    plan_filter = build_locator_plan("Check Section 7.2 (Filter Maintenance) for cleaning schedule")
    
    anchor_pump = StructuralAnchor(
        document_id="doc-pump", ingestion_run_id="run-1", parent_id="p-pump",
        chunk_index=12, raw_heading="Section 7.2 Pump Maintenance", kind="section",
        ordinal="7.2", title="Pump Maintenance", document_name="pump_manual.pdf",
        anchor_id="a-pump", scope_id="s-pump"
    )
    anchor_filter = StructuralAnchor(
        document_id="doc-filter", ingestion_run_id="run-1", parent_id="p-filter",
        chunk_index=15, raw_heading="Section 7.2 Filter Maintenance", kind="section",
        ordinal="7.2", title="Filter Maintenance", document_name="filter_manual.pdf",
        anchor_id="a-filter", scope_id="s-filter"
    )
    
    idx_pump = DocumentStructureIndex(
        document_id="doc-pump", ingestion_run_id="run-1", document_name="pump_manual.pdf",
        anchors=(anchor_pump,), scopes=()
    )
    idx_filter = DocumentStructureIndex(
        document_id="doc-filter", ingestion_run_id="run-1", document_name="filter_manual.pdf",
        anchors=(anchor_filter,), scopes=()
    )
    
    # Pump query resolves to pump manual
    res_pump = resolve_locator_plan_against_indexes(plan_pump, (idx_pump, idx_filter))
    assert res_pump.resolutions[0].status.value == "resolved"
    assert res_pump.resolutions[0].selected[0].document_id == "doc-pump"
    assert res_pump.resolutions[0].selected[0].title == "Pump Maintenance"
    
    # Filter query resolves to filter manual
    res_filter = resolve_locator_plan_against_indexes(plan_filter, (idx_pump, idx_filter))
    assert res_filter.resolutions[0].status.value == "resolved"
    assert res_filter.resolutions[0].selected[0].document_id == "doc-filter"
    assert res_filter.resolutions[0].selected[0].title == "Filter Maintenance"


def test_conversational_parenthetical_does_not_hijack_section_name():
    """Conversational parentheticals like '(in plain English)' must not become a heading name."""
    text = "Explain Section 7.2 (in plain English)"
    mentions = extract_locator_mentions(text)
    assert len(mentions) == 1
    m = mentions[0]
    assert m.kind == "section"
    assert m.ordinal == "7.2"
    assert m.name is None


def test_no_overlapping_mentions_in_paired_heading():
    """Paired heading locator must suppress overlapping provisional matches."""
    text = "ตรวจสอบหัวข้อ 7.2 (Calibration) สำหรับการตั้งค่า"
    mentions = extract_locator_mentions(text)
    assert len(mentions) == 1
    m = mentions[0]
    assert m.ordinal == "7.2"
    assert m.name == "Calibration"


def test_paired_locator_preserves_requested_structural_kind_mismatch():
    """Section 7.2 (Calibration) must not resolve to Article 7.2 Calibration."""
    plan = build_locator_plan("Check Section 7.2 (Calibration) for sensor settings")
    anchor_art = StructuralAnchor(
        document_id="doc-art",
        ingestion_run_id="run-1",
        parent_id="p-1",
        chunk_index=0,
        raw_heading="Article 7.2 Calibration",
        kind="article",
        ordinal="7.2",
        title="Calibration",
        document_name="treaty.pdf",
        anchor_id="a-art",
        scope_id="s-art",
    )
    idx = DocumentStructureIndex(
        document_id="doc-art",
        ingestion_run_id="run-1",
        document_name="treaty.pdf",
        anchors=(anchor_art,),
        scopes=(),
    )
    resolved = resolve_locator_plan_against_indexes(plan, (idx,))
    assert resolved.resolutions[0].status.value in {"not_found", "ambiguous"}


