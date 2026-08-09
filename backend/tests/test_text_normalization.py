"""Regression tests for identifier normalization and record boundaries."""

from __future__ import annotations

import pytest

from app.utils.text_normalization import (
    extract_normalized_identifiers,
    identifier_keys_share_record,
    normalize_extracted_text,
    normalize_identifier_spacing,
    normalize_known_ocr_artifacts,
    normalize_thai_layout_spacing,
    split_identifier_sections,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("GE014", "GE014"),
        ("GE 014", "GE014"),
        ("GE 01 4", "GE014"),
        ("ENL 2 31", "ENL231"),
        ("ศท. 0 1 4", "ศท.014"),
    ],
)
def test_normalize_layout_spaced_identifiers(raw: str, expected: str):
    assert normalize_identifier_spacing(raw) == expected


@pytest.mark.parametrize("raw", ["ABC-123", "ABC_123", "ABC/123"])
def test_normalization_preserves_meaningful_existing_separators(raw: str):
    assert normalize_identifier_spacing(raw) == raw


def test_normalization_never_joins_across_lines():
    assert normalize_identifier_spacing("AB\n12") == "AB\n12"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("บริษัท จ ำกัด", "บริษัท จำกัด"),
        ("ส ำนักงาน", "สำนักงาน"),
        ("จ ำนวน", "จำนวน"),
        ("เ ป็น", "เป็น"),
        ("เ ป ็น", "เป็น"),
    ],
)
def test_normalize_thai_layout_spacing_joins_only_intrasyllable_gaps(
    raw: str,
    expected: str,
):
    assert normalize_thai_layout_spacing(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "บริษัท เอกชน",
        "คน ละ 100 บาท",
        "ทุน และเงินสำรอง",
        "ข้อ 1 กรรมการ",
        # The source glyph is า, not ำ. Correcting it would require OCR or a
        # dictionary guess, so conservative normalization must fail closed.
        "บริษัท จ ากัด",
        "ก\n ำกับ",
    ],
)
def test_normalize_thai_layout_spacing_preserves_semantic_boundaries(raw: str):
    assert normalize_thai_layout_spacing(raw) == raw


def test_normalize_extracted_text_applies_identifier_and_thai_repairs():
    assert normalize_extracted_text("GE 01 4 บริษัท จ ำกัด") == (
        "GE014 บริษัท จำกัด"
    )


def test_normalize_known_ocr_artifacts_repairs_only_bounded_domain_terms():
    assert normalize_known_ocr_artifacts(
        "คู่มือ Suทdae: Soนrce ciเtatioท เชื่อมกับ chนทk_id "
        "และหลักฐานการเดินทางทีระบุวันที"
    ) == (
        "คู่มือ Sundae: Source citation เชื่อมกับ chunk_id "
        "และหลักฐานการเดินทางที่ระบุวันที่"
    )
    assert normalize_known_ocr_artifacts("ข้อความภาษาไทยและordinary_text") == (
        "ข้อความภาษาไทยและordinary_text"
    )
    assert normalize_known_ocr_artifacts("chนทk_idสำหรับตรวจย้อนกลับ") == (
        "chunk_idสำหรับตรวจย้อนกลับ"
    )


@pytest.mark.parametrize(
    "raw",
    ["GE014", "GE 01 4", "GE-014", "GE/014", "ge014", "Ge-014"],
)
def test_identifier_extraction_builds_safe_search_alias(raw: str):
    assert extract_normalized_identifiers(raw) == {"GE014"}


def test_identifier_extraction_does_not_collapse_digit_punctuation():
    assert "AB123" not in extract_normalized_identifiers("AB1.2.3")
    assert "AB1234" not in extract_normalized_identifiers("AB12/34")


def test_identifier_extraction_supports_thai_codes_and_ignores_page_numbers():
    assert extract_normalized_identifiers("ศท. 9 9 9") == {"ศท.999"}
    assert extract_normalized_identifiers("page 12") == set()


def test_course_boundary_keeps_preamble_and_bilingual_code_pair():
    text = (
        "Catalog heading\n"
        "GE013 Technology and Innovation for the Future\n"
        "Description for course 13\n"
        "ศท. 0 1 4 สุนทรียภาพและสุขภาวะเพื่อชีวิต\n"
        "GE 01 4 Aesthetics and Well-being for Life\n"
        "Description for course 14"
    )

    sections = split_identifier_sections(text)

    assert len(sections) == 2
    assert sections[0].startswith("Catalog heading\nGE013")
    assert "GE014" not in sections[0]
    assert sections[1].startswith("ศท.014")
    assert "GE014 Aesthetics and Well-being for Life" in sections[1]


def test_same_numeric_suffix_does_not_merge_unrelated_latin_codes():
    assert split_identifier_sections("CS101 First\nIT101 Different") == [
        "CS101 First",
        "IT101 Different",
    ]


def test_bilingual_keys_can_share_one_record_but_unrelated_codes_cannot():
    assert identifier_keys_share_record("ศท.014", "GE014") is True
    assert identifier_keys_share_record("CS101", "IT101") is False
