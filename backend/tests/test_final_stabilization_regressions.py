from __future__ import annotations

from app.services.locator_resolver import resolve_locator_plan_against_parents
from app.services.llm_generator import NO_EVIDENCE_MESSAGE
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import (
    LocatorResolutionStatus,
    build_locator_plan,
    canonical_structural_heading,
    extract_structural_anchors,
)
from evaluation.semantics import evaluation_disposition
from scripts.trace_question import _capture_generation_strategy


def _parent(
    parent_id: str,
    text: str,
    *,
    chunk_index: int,
    document_id: str = "doc-1",
) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        document_id=document_id,
        ingestion_run_id="run-active",
        document_name="policy.pdf",
        chunk_index=chunk_index,
        text=text,
        page_start=chunk_index + 1,
        page_end=chunk_index + 1,
    )


def test_ordinary_abstention_capture_preserves_production_disposition() -> None:
    captured = _capture_generation_strategy(
        "no_evidence",
        finalization_answer=None,
        record_mode=False,
    )

    assert captured == "no_evidence"
    assert evaluation_disposition(
        strategy=captured,
        answer=NO_EVIDENCE_MESSAGE,
        validation={},
        rejection_reason="missing_or_invalid_citation",
    ) == "abstained"


def test_insufficient_evidence_is_not_projected_as_ordinary_abstention() -> None:
    captured = _capture_generation_strategy(
        "insufficient_evidence",
        finalization_answer=None,
        record_mode=False,
    )

    assert captured == "insufficient_evidence"
    assert evaluation_disposition(
        strategy=captured,
        answer=NO_EVIDENCE_MESSAGE,
        validation={},
        rejection_reason="missing_or_invalid_citation",
    ) == "insufficient_evidence"


def test_explicit_section_outranks_bare_ordinal_collision() -> None:
    resolved = resolve_locator_plan_against_parents(
        build_locator_plan("สรุปหมวดที่ 1"),
        [
            _parent(
                "agenda",
                "1. รับทราบความคืบหน้าการดำเนินการ\nรายละเอียดวาระ",
                chunk_index=1,
            ),
            _parent(
                "section",
                "หมวดที่ 1 บททั่วไป\nข้อ 1 เนื้อหา",
                chunk_index=3,
            ),
        ],
    )

    assert resolved.status is LocatorResolutionStatus.RESOLVED
    assert [item.parent_id for item in resolved.resolutions[0].selected] == [
        "section"
    ]


def test_bare_ordinal_heading_is_not_a_section_anchor() -> None:
    anchors = extract_structural_anchors(
        "1. รับทราบความคืบหน้าการดำเนินการ\nรายละเอียดวาระ",
        document_id="doc-1",
        ingestion_run_id="run-active",
        parent_id="agenda",
        chunk_index=1,
    )

    assert len(anchors) == 1
    assert anchors[0].kind == "ordinal"
    assert anchors[0].structural_level is None
    assert canonical_structural_heading("1. หัวข้อกำหนดการ") == (
        "1. หัวข้อกำหนดการ"
    )


def test_two_genuine_same_marker_sections_remain_ambiguous() -> None:
    resolved = resolve_locator_plan_against_parents(
        build_locator_plan("สรุปหมวดที่ 1"),
        [
            _parent("first", "หมวดที่ 1 ส่วนแรก", chunk_index=1),
            _parent("middle", "หมวดที่ 2 ส่วนกลาง", chunk_index=2),
            _parent("second", "หมวดที่ 1 ส่วนที่สอง", chunk_index=3),
        ],
    )

    assert resolved.status is LocatorResolutionStatus.AMBIGUOUS
    assert resolved.resolutions[0].selected == ()


def test_article_marker_does_not_resolve_as_section() -> None:
    resolved = resolve_locator_plan_against_parents(
        build_locator_plan("สรุปข้อ 1"),
        [
            _parent("article", "ข้อ 1 รายละเอียดข้อกำหนด", chunk_index=1),
            _parent("section", "หมวดที่ 1 บททั่วไป", chunk_index=2),
        ],
    )

    assert resolved.status is LocatorResolutionStatus.RESOLVED
    assert [item.parent_id for item in resolved.resolutions[0].selected] == [
        "article"
    ]


def test_named_heading_mismatch_remains_unresolved() -> None:
    resolved = resolve_locator_plan_against_parents(
        build_locator_plan('อธิบายหัวข้อ "ความเสี่ยงที่ไม่มีอยู่"'),
        [_parent("present", "# หัวข้อที่มีอยู่\nรายละเอียด", chunk_index=1)],
    )

    assert resolved.status is LocatorResolutionStatus.NOT_FOUND
    assert resolved.resolutions[0].selected == ()


def test_same_section_across_documents_remains_ambiguous() -> None:
    resolved = resolve_locator_plan_against_parents(
        build_locator_plan("สรุปหมวดที่ 1"),
        [
            _parent("doc-a", "หมวดที่ 1 บททั่วไป", chunk_index=1, document_id="doc-a"),
            _parent("doc-b", "หมวดที่ 1 บททั่วไป", chunk_index=1, document_id="doc-b"),
        ],
    )

    assert resolved.status is LocatorResolutionStatus.AMBIGUOUS
    assert resolved.resolutions[0].selected == ()
