from __future__ import annotations

import pytest

from app.services.locator_resolver import resolve_locator_plan_against_indexes
from app.services.query_orchestrator import build_query_plan
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import (
    LocatorResolutionStatus,
    LocatorSpecificity,
    StructuralReasonCode,
    build_document_structure_index,
    build_document_structure_indexes,
    build_locator_plan,
    canonical_structural_heading,
    extract_heading_locators,
    extract_locator_mentions,
)
from app.utils.query_intent import QueryIntent


def test_underspecified_ordinal_is_extracted_independently_from_intent() -> None:
    plan = build_query_plan("สรุปข้อกำหนดที่ 2")

    assert plan.effective_intent is QueryIntent.FACT_QA
    assert plan.effective_classification.locators == ()
    assert len(plan.locator_plan.mentions) == 1
    mention = plan.locator_plan.mentions[0]
    assert mention.kind is None
    assert mention.ordinal == "2"
    assert mention.raw_text == "ข้อกำหนดที่ 2"
    assert mention.specificity is LocatorSpecificity.UNDERSPECIFIED
    assert plan.locator_plan.resolutions == ()
    assert plan.locator_plan.status is LocatorResolutionStatus.UNRESOLVED


def test_generic_heading_noun_does_not_infer_article_kind_from_substring() -> None:
    mentions = extract_locator_mentions("สรุปหัวข้อ 2")

    assert len(mentions) == 1
    assert mentions[0].raw_text == "หัวข้อ 2"
    assert mentions[0].kind is None
    assert mentions[0].ordinal == "2"
    assert mentions[0].specificity is LocatorSpecificity.UNDERSPECIFIED


def test_ordinal_and_named_heading_remain_one_paired_locator() -> None:
    mention, = extract_locator_mentions(
        "ขอข้อความทั้งหมดของหัวข้อ 2 การรับแขก ในคู่มือบ้านพัก"
    )

    assert mention.kind is None
    assert mention.ordinal == "2"
    assert mention.name == "การรับแขก"
    assert mention.specificity is LocatorSpecificity.UNDERSPECIFIED


def test_generic_ordinal_heading_is_indexed_only_at_the_start_of_a_line() -> None:
    headings = extract_heading_locators(
        "หัวข้อ 2 การรับแขก\nโปรดดูหัวข้อ 3 การรับพัสดุ"
    )

    assert [(heading.kind, heading.ordinal) for heading in headings] == [
        ("ordinal", "2")
    ]


def test_exact_locator_mentions_preserve_existing_query_classification() -> None:
    plan = build_query_plan("หมวดที่ 2 กล่าวถึงอะไร")

    assert plan.effective_intent is QueryIntent.SECTION_LOOKUP
    assert [(item.kind, item.ordinal) for item in plan.locator_plan.mentions] == [
        ("section", "2")
    ]
    assert plan.locator_plan.mentions[0].specificity is LocatorSpecificity.EXACT


def test_comparison_and_locator_are_both_preserved() -> None:
    plan = build_query_plan("เปรียบเทียบข้อ 6 กับข้อ 7")

    assert plan.effective_intent is QueryIntent.COMPARISON
    assert [(item.kind, item.ordinal) for item in plan.locator_plan.mentions] == [
        ("article", "6"),
        ("article", "7"),
    ]


def test_named_heading_mention_is_conservative_and_explicit() -> None:
    mentions = extract_locator_mentions('อธิบายหัวข้อ "การบริหารความเสี่ยง"')

    assert len(mentions) == 1
    assert mentions[0].kind is None
    assert mentions[0].name == "การบริหารความเสี่ยง"
    assert mentions[0].specificity is LocatorSpecificity.NAMED


@pytest.mark.parametrize(("query", "name"), [
    ("Quote the entire section 'Sensor cleaning' from the Harbor Instrument Guide verbatim.", "Sensor cleaning"),
    ("Quote all of 'Pump shutdown' in the Canal Station Manual exactly.", "Pump shutdown"),
    ("Quote the full 'Roof access' section in the Atrium Handbook.", "Roof access"),
    ("ขอคัดข้อความทั้งหัวข้อ การคืนอุปกรณ์ จากคู่มือห้องเสียง แบบคำต่อคำ", "การคืนอุปกรณ์"),
    ("คัดข้อความหัวข้อ การยกเลิกการจอง ของระเบียบห้องประชุมให้ครบทั้งหัวข้อ", "การยกเลิกการจอง"),
])
def test_literal_named_quotation_forms_extract_only_the_explicit_heading(query, name) -> None:
    mentions = extract_locator_mentions(query)

    assert len(mentions) == 1
    assert mentions[0].name == name
    assert mentions[0].specificity is LocatorSpecificity.NAMED


def test_shared_heading_parser_requires_marker_first_structure() -> None:
    headings = extract_heading_locators(
        "หมวดที่ 2 การออกหุ้น\nโปรดดูหมวดที่ 3 เพิ่มเติม\nข้อ 4 หุ้นของบริษัท"
    )

    assert [(item.kind, item.ordinal) for item in headings] == [
        ("section", "2"),
        ("article", "4"),
    ]


@pytest.mark.parametrize(("wrapped", "valid", "expected"), [
    ("Article 42; and", "Article 43 Independent duties", ("article", "43")),
    ("Section 8,", "Section 9 Oversight", ("section", "9")),
    ("Article 17, or", "Article 18 Final rule", ("article", "18")),
])
def test_wrapped_citation_continuations_are_not_structural_headings(wrapped, valid, expected):
    headings = extract_heading_locators(f"{wrapped}\n{valid}")

    assert [(item.kind, item.ordinal) for item in headings] == [expected]


def test_heading_with_internal_conjunction_remains_structural():
    headings = extract_heading_locators("Article 6 Rights and obligations")

    assert [(item.kind, item.ordinal) for item in headings] == [("article", "6")]


@pytest.mark.parametrize("line", [
    "Article 6(1) of Regulation provides that...",
    "Article 15, paragraph 2 requires notification.",
    "Section 4(b) applies to all contractors.",
])
def test_inline_subsection_citations_are_not_structural_headings(line: str) -> None:
    headings = extract_heading_locators(line)
    assert headings == ()


def test_line_anchor_occurrences_rejects_wrapped_and_subsection_citations() -> None:
    parent = _parent(
        "p0",
        "Article 42; and\nArticle 43 Scope of authority\nDetails in Article 43(1).\nEnd.",
        chunk_index=0,
    )
    index = build_document_structure_index([parent])
    assert [(anchor.kind, anchor.ordinal) for anchor in index.anchors] == [("article", "43")]


def _parent(
    parent_id: str,
    text: str,
    *,
    chunk_index: int,
    run_id: str = "run-active",
) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        document_id="doc-1",
        document_name="policy.pdf",
        ingestion_run_id=run_id,
        chunk_index=chunk_index,
        text=text,
        page_start=chunk_index + 1,
        page_end=chunk_index + 1,
    )


def _scope(index, kind: str, ordinal: str):
    return next(
        scope
        for scope in index.scopes
        if scope.anchor.kind == kind and scope.anchor.ordinal == ordinal
    )


def test_index_slices_two_sections_that_cross_the_same_parent() -> None:
    parents = [
        _parent(
            "p0",
            "หมวดที่ 2 การออกหุ้น\nข้อ 12 เนื้อหาสุดท้ายของหมวดสอง\n"
            "หมวดที่ 3 คณะกรรมการ\nข้อ 13 เนื้อหาแรกของหมวดสาม",
            chunk_index=0,
        ),
        _parent(
            "p1",
            "ข้อ 14 เนื้อหาต่อของหมวดสาม\nหมวดที่ 4 การประชุม\n"
            "ข้อ 20 เนื้อหาหมวดสี่",
            chunk_index=1,
        ),
    ]

    index = build_document_structure_index(parents)
    section_two = _scope(index, "section", "2")
    section_three = _scope(index, "section", "3")

    assert "ข้อ 12" in section_two.text
    assert "หมวดที่ 3" not in section_two.text
    assert section_two.span.end_parent_id == "p0"
    assert section_two.span.end_offset == parents[0].text.index("หมวดที่ 3")

    assert section_three.text.startswith("หมวดที่ 3")
    assert "ข้อ 14" in section_three.text
    assert "หมวดที่ 4" not in section_three.text
    assert section_three.span.start_offset == parents[0].text.index("หมวดที่ 3")
    assert section_three.span.end_offset == parents[1].text.index("หมวดที่ 4")
    assert all(
        item.reason_code is StructuralReasonCode.STRUCTURE_FOUND
        for item in (section_two, section_three)
    )


def test_repeated_continuation_heading_is_one_scope_but_noncontiguous_repeat_is_not() -> None:
    index = build_document_structure_index(
        [
            _parent("p0", "หมวดที่ 3 คณะกรรมการ\nข้อ 13 หนึ่ง", chunk_index=0),
            _parent("p1", "หมวดที่ 3 คณะกรรมการ\nข้อ 14 สอง", chunk_index=1),
            _parent("p2", "หมวดที่ 4 การประชุม\nข้อ 20 สาม", chunk_index=2),
            _parent("p3", "หมวดที่ 3 คณะกรรมการ\nข้อ 30 สี่", chunk_index=3),
        ]
    )

    section_threes = [
        anchor
        for anchor in index.anchors
        if anchor.kind == "section" and anchor.ordinal == "3"
    ]
    assert len(section_threes) == 2
    assert section_threes[0].continuation_count == 1
    assert section_threes[0].continuation_parent_ids == ("p1",)
    assert section_threes[1].continuation_count == 0


def test_every_discovered_container_resolves_to_one_nonempty_scope() -> None:
    index = build_document_structure_index(
        [
            _parent("p0", "บทที่ 1 หลัก\nหมวดที่ 1 ทั่วไป\nข้อ 1 เนื้อหา", chunk_index=0),
            _parent("p1", "หมวดที่ 2 เฉพาะ\nข้อ 2 เนื้อหา", chunk_index=1),
        ]
    )

    containers = [
        anchor for anchor in index.anchors if anchor.kind in {"chapter", "section"}
    ]
    assert containers
    for anchor in containers:
        plan = resolve_locator_plan_against_indexes(
            build_locator_plan(anchor.raw_heading),
            (index,),
        )
        assert plan.status is LocatorResolutionStatus.RESOLVED
        assert len(plan.resolutions[0].selected_scopes) == 1
        scope = plan.resolutions[0].selected_scopes[0]
        assert scope.text.strip()
        assert scope.boundary_complete


def test_final_scope_ends_at_document_end_and_malformed_title_keeps_locator() -> None:
    parent = _parent(
        "p0",
        "หมวดที่ 7 ก@รบร!หาร\nข้อ 31 ข้อความสุดท้าย",
        chunk_index=0,
    )
    index = build_document_structure_index([parent])
    scope = _scope(index, "section", "7")

    assert scope.anchor.ordinal == "7"
    assert scope.anchor.title == "ก@รบร!หาร"
    assert scope.span.boundary_reason == "document_end"
    assert scope.span.end_offset == len(parent.text)
    assert "ข้อ 31" in scope.text


def test_document_without_structural_headings_builds_empty_inventory() -> None:
    index = build_document_structure_index(
        [_parent("p0", "ข้อความบรรยายธรรมดาที่ไม่มีหัวข้อ", chunk_index=0)]
    )

    assert index.anchors == ()
    assert index.scopes == ()


def test_active_runs_are_isolated_and_mixed_single_index_is_rejected() -> None:
    active = _parent("active", "หมวดที่ 1 active", chunk_index=0)
    stale = _parent("stale", "หมวดที่ 1 stale", chunk_index=0, run_id="run-old")

    indexes = build_document_structure_indexes([stale, active])

    assert {index.ingestion_run_id for index in indexes} == {
        "run-active",
        "run-old",
    }
    assert all(
        {anchor.ingestion_run_id for anchor in index.anchors}
        == {index.ingestion_run_id}
        for index in indexes
    )
    with pytest.raises(ValueError, match="exactly one document and active run"):
        build_document_structure_index([stale, active])


def test_overview_display_uses_shared_canonical_heading_parser() -> None:
    assert canonical_structural_heading("• ทมวด ที่ ๓ คณะกรรมการ") == (
        "หมวดที่ 3 คณะกรรมการ"
    )
    assert canonical_structural_heading("โปรดดูหมวดที่ 3") is None


@pytest.mark.parametrize(
    ("source_text", "first_kind", "first_ord", "second_kind", "second_ord", "expected_first_tail", "second_heading"),
    [
        (
            "Section 1 Harbor Basin Scope\n"
            "Applies to feeder vessels, barges,\n"
            "and tugboats inside the channel.\n"
            "Section 2 Orchard Jetty Fees\n"
            "Standard docking fee is 500 THB.",
            "section",
            "1",
            "section",
            "2",
            "and tugboats inside the channel.",
            "Section 2 Orchard Jetty Fees",
        ),
        (
            "ข้อ 11 ขอบเขตการใช้ท่าเทียบเรือ\n"
            "บังคับใช้กับเรือบรรทุก และ\n"
            "เรือลากจูงในเขตท่าเรือทั้งหมด\n"
            "ข้อ 12 อัตราค่าธรรมเนียม\n"
            "อัตราค่าเทียบท่าคือ 500 บาท",
            "article",
            "11",
            "article",
            "12",
            "เรือลากจูงในเขตท่าเรือทั้งหมด",
            "ข้อ 12 อัตราค่าธรรมเนียม",
        ),
    ],
)
def test_comma_and_conjunction_lines_never_shift_subsequent_anchor_offsets(
    source_text: str,
    first_kind: str,
    first_ord: str,
    second_kind: str,
    second_ord: str,
    expected_first_tail: str,
    second_heading: str,
) -> None:
    parent = _parent("p-comma", source_text, chunk_index=0)
    index = build_document_structure_index([parent])
    first_scope = _scope(index, first_kind, first_ord)
    second_scope = _scope(index, second_kind, second_ord)

    expected_split = source_text.index(second_heading)
    assert first_scope.span.start_offset == 0
    assert first_scope.span.end_offset == expected_split
    assert expected_first_tail in first_scope.text
    assert second_heading not in first_scope.text

    assert second_scope.span.start_offset == expected_split
    assert second_scope.text.startswith(second_heading)
    assert expected_first_tail not in second_scope.text


def test_dotted_ordinal_scope_retains_subsections_and_lower_lists_until_sibling() -> None:
    text = (
        "5.3 Harbor Telemetry\n"
        "Calibration checks:\n"
        "5.3.1 Sensor Drift Calibration\n"
        "Measure zero offset hourly.\n"
        "1. Record baseline temperature.\n"
        "2. Verify barometer seal.\n"
        "5.4 Archival Retention\n"
        "Keep telemetry logs for 90 days.\n"
        "6. Decommissioning\n"
        "Purge sensor buffers before removal."
    )
    index = build_document_structure_index([_parent("p-ord", text, chunk_index=0)])
    scope_53 = _scope(index, "ordinal", "5.3")
    scope_54 = _scope(index, "ordinal", "5.4")

    assert "5.3.1 Sensor Drift Calibration" in scope_53.text
    assert "1. Record baseline temperature." in scope_53.text
    assert "2. Verify barometer seal." in scope_53.text
    assert "5.4 Archival Retention" not in scope_53.text
    assert scope_53.next_boundary_anchor_id == scope_54.anchor.anchor_id

    flat_text = "5. Refund Policy\nIssued within 14 days.\n6. Termination\nNotice is 30 days."
    flat_index = build_document_structure_index([_parent("p-flat", flat_text, chunk_index=0)])
    scope_5 = _scope(flat_index, "ordinal", "5")
    assert "6. Termination" not in scope_5.text
