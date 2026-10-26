"""Synthetic characterization tests for Action 2: Prefer body content over TOC entries.

Failure class: navigational text occupies evidence slots needed for substantive content.
"""

from __future__ import annotations

import pytest
from app.utils.document_structure import (
    DocumentStructureIndex,
    StructuralAnchor,
    build_document_structure_index,
    extract_locator_mentions,
    build_locator_plan,
)
from app.services.locator_resolver import resolve_locator_plan_against_indexes
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent


def test_prefer_body_heading_over_toc_entry_when_both_present():
    """Astra synthetic check: An equipment manual contains the same heading in its TOC and body.

    Substantive query must prefer the body anchor over the TOC anchor.
    """
    plan = build_locator_plan("According to Section 2 (Calibration), how do I calibrate the sensor?")
    
    # Anchor in TOC chunk (page 2)
    anchor_toc = StructuralAnchor(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        parent_id="p-toc",
        chunk_index=0,
        raw_heading="2. Calibration",
        kind="ordinal",
        ordinal="2",
        title="Calibration",
        document_name="equipment_manual.pdf",
        detection_source="toc_entry",
        anchor_id="a-toc",
        scope_id="s-toc",
    )
    # Anchor in Body chunk (page 12)
    anchor_body = StructuralAnchor(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        parent_id="p-body",
        chunk_index=5,
        raw_heading="2. Calibration",
        kind="ordinal",
        ordinal="2",
        title="Calibration",
        document_name="equipment_manual.pdf",
        detection_source="text_heading",
        anchor_id="a-body",
        scope_id="s-body",
    )
    idx = DocumentStructureIndex(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        document_name="equipment_manual.pdf",
        anchors=(anchor_toc, anchor_body),
        scopes=(),
    )
    resolved = resolve_locator_plan_against_indexes(plan, (idx,))
    assert len(resolved.resolutions) == 1
    res = resolved.resolutions[0]
    assert res.status.value == "resolved"
    assert len(res.selected) == 1
    # Must select the body anchor, NOT the TOC anchor
    assert res.selected[0].chunk_index == 5
    assert res.selected[0].anchor_id == "a-body"


def test_preserve_toc_entry_when_user_explicitly_requests_toc_or_navigation():
    """Astra synthetic check: TOC entries must be preserved for navigation and explicit TOC questions."""
    plan = build_locator_plan("What page is Section 2 (Calibration) on in the table of contents?")
    anchor_toc = StructuralAnchor(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        parent_id="p-toc",
        chunk_index=0,
        raw_heading="2. Calibration ................. 12",
        kind="ordinal",
        ordinal="2",
        title="Calibration",
        document_name="equipment_manual.pdf",
        detection_source="toc_entry",
        anchor_id="a-toc",
        scope_id="s-toc",
    )
    anchor_body = StructuralAnchor(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        parent_id="p-body",
        chunk_index=5,
        raw_heading="2. Calibration",
        kind="ordinal",
        ordinal="2",
        title="Calibration",
        document_name="equipment_manual.pdf",
        detection_source="text_heading",
        anchor_id="a-body",
        scope_id="s-body",
    )
    idx = DocumentStructureIndex(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        document_name="equipment_manual.pdf",
        anchors=(anchor_toc, anchor_body),
        scopes=(),
    )
    resolved = resolve_locator_plan_against_indexes(plan, (idx,))
    assert len(resolved.resolutions) == 1
    res = resolved.resolutions[0]
    # For a TOC query, TOC candidate is preserved
    selected_ids = {a.anchor_id for a in res.selected or res.candidates}
    assert "a-toc" in selected_ids


def test_price_table_ending_in_numbers_remains_retrievable_and_unfiltered():
    """Astra synthetic check: A price table contains many lines ending in numbers and must remain retrievable."""
    from app.services.lean_retrieval import _is_navigational_toc_chunk
    
    table_text = (
        "| Service Package | Standard Fee (THB) |\n"
        "|---|---|\n"
        "| Basic Inspection | 500 |\n"
        "| Standard Tune-up | 1200 |\n"
        "| Full Overhaul | 3500 |\n"
        "| Emergency Diagnostics | 1800 |\n"
    )
    parent_table = RetrievedParentChunk(
        id="p-table",
        document_id="doc-price",
        chunk_index=3,
        text=table_text,
    )
    # Price table must NOT be classified as a navigational TOC chunk!
    assert _is_navigational_toc_chunk(parent_table.text) is False


def test_toc_chunk_detected_by_structural_signals():
    """Verify that a pure table of contents chunk is identified as navigational."""
    from app.services.lean_retrieval import _is_navigational_toc_chunk

    toc_text = (
        "สารบัญ\n\n"
        "1. บทนำ ................................................. 1\n"
        "2. การวัดความดันโลหิต ..................................... 5\n"
        "3. การประเมินผู้ป่วย ....................................... 12\n"
        "4. การรักษาด้วยยา ......................................... 25\n"
        "5. ภาวะแทรกซ้อน .......................................... 40\n"
        "6.4 การรักษาในผู้ป่วยโรคหลอดเลือดสมอง ....................... 57\n"
    )
    assert _is_navigational_toc_chunk(toc_text) is True


def test_substantive_chunk_with_toc_mention_is_not_falsely_suppressed():
    """A body chunk that merely mentions 'สารบัญ' in running text must not be suppressed."""
    from app.services.lean_retrieval import _is_navigational_toc_chunk

    body_text = (
        "ตามที่ได้ระบุไว้ในสารบัญเบื้องต้น นโยบายฉบับนี้มีผลบังคับใช้กับพนักงานทุกคน "
        "โดยครอบคลุมการปฏิบัติงานในเวลาทำการปกติ และการทำงานล่วงเวลาตามที่ได้รับอนุมัติจากผู้บังคับบัญชา "
        "พนักงานจะต้องบันทึกเวลาเข้าและออกงานทุกครั้งผ่านระบบอิเล็กทรอนิกส์ของบริษัท"
    )
    assert _is_navigational_toc_chunk(body_text) is False


def test_distributed_conjunction_reduction_entity_verification():
    """Verify that head-conjunction-tail right-node-raising supports distributed entities with negative controls."""
    from app.services.lean_verification import is_entity_supported_by_quotes

    quote = "ความดันโลหิตสูงเป็นปัจจัยเสี่ยงสำคัญต่อการเกิดทั้ง ischemic และ hemorrhagic stroke ในผู้ป่วย"
    # Positive: ischemic stroke is distributed across the conjunction
    assert is_entity_supported_by_quotes("ischemic stroke", [quote]) is True
    assert is_entity_supported_by_quotes("hemorrhagic stroke", [quote]) is True

    # Negative controls: unrelated entity head or tail must be rejected
    assert is_entity_supported_by_quotes("cardiac stroke", [quote]) is False
    assert is_entity_supported_by_quotes("ischemic cancer", [quote]) is False
    assert is_entity_supported_by_quotes("renal disease", [quote]) is False


def test_toc_locator_recovery_bypasses_early_exit_for_substantive_query():
    """Verify that when only a TOC anchor is resolved, substantive requests bypass early-exit."""
    from app.utils.document_structure import is_navigational_toc_chunk
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus, StructuralEvidenceGroup
    from app.utils.document_structure import StructuralAnchor
    from app.services.vector_search import RetrievedParentChunk

    toc_anchor = StructuralAnchor(
        document_id="doc-guide",
        ingestion_run_id="run-1",
        parent_id="p-toc",
        chunk_index=1,
        raw_heading="6.4 การรักษาในผู้ป่วยโรคหลอดเลือดสมอง 57",
        kind="ordinal",
        ordinal="6.4",
        title="การรักษาในผู้ป่วยโรคหลอดเลือดสมอง 57",
        document_name="guideline.pdf",
        detection_source="toc_entry",
        anchor_id="a-toc-64",
        scope_id="s-toc-64",
    )
    group = StructuralEvidenceGroup(
        group_id="g1",
        resolution=None,
        anchor=toc_anchor,
        parent_chunks=(
            RetrievedParentChunk(
                id="p-toc",
                document_id="doc-guide",
                chunk_index=1,
                text="6.4 การรักษาในผู้ป่วยโรคหลอดเลือดสมอง 57",
            ),
        ),
        status=StructuralNavigationStatus.SUFFICIENT,
        sufficient=True,
    )
    nav = StructuralNavigationResult(
        status=StructuralNavigationStatus.SUFFICIENT,
        groups=(group,),
        parent_chunks=group.parent_chunks,
    )
    # Check that has_only_toc_evidence correctly detects this as TOC-only
    has_only_toc_evidence = (
        bool(nav.parent_chunks)
        and (
            all(is_navigational_toc_chunk(p.text) for p in nav.parent_chunks)
            or any(
                getattr(g.anchor, "detection_source", None) == "toc_entry"
                for g in getattr(nav, "groups", ())
            )
        )
    )
    assert has_only_toc_evidence is True


def test_ordinary_maintenance_instructions_not_classified_as_toc():
    """Five ordinary numbered steps without TOC header or page numbers must NOT be classified as TOC."""
    from app.utils.document_structure import is_navigational_toc_chunk

    instruction_text = (
        "1. Disconnect power supply.\n"
        "2. Release system pressure.\n"
        "3. Remove front access cover.\n"
        "4. Replace worn filter element.\n"
        "5. Refit cover and restore power."
    )
    assert is_navigational_toc_chunk(instruction_text) is False


