"""Regression tests for identifier normalization and record boundaries."""

from __future__ import annotations

from time import perf_counter

import pytest

from app.utils.text_normalization import (
    MAX_IDENTIFIER_STRUCTURAL_LINE_LENGTH,
    extract_normalized_identifiers,
    identifier_keys_share_record,
    normalize_extracted_text,
    normalize_identifier_spacing,
    normalize_known_ocr_artifacts,
    semantic_terms,
    normalize_thai_layout_spacing,
    split_identifier_sections,
)


def test_semantic_terms_preserve_thai_conditions_identifiers_and_units():
    terms = semantic_terms(
        "กรณีไม่อนุมัติ ZX-42 ต้องส่งภายใน 7 วัน"
    )

    assert "กรณี" in terms
    assert "ไม่" in terms
    assert "อนุมัติ" in terms
    assert "zx-42" in terms
    assert "7" in terms
    assert "วัน" in terms


def test_semantic_terms_do_not_merge_nearby_identifiers_or_numeric_units():
    terms = semantic_terms("ZX-42 ใช้เวลา 12 เดือน แต่ ZX-420 ใช้เวลา 12 วัน")

    assert "zx-42" in terms
    assert "zx-420" in terms
    assert terms.count("12") == 2
    assert "เดือน" in terms
    assert "วัน" in terms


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


@pytest.mark.parametrize("era", ["พ.ศ. ๒๕๖๘", "พ.ศ. 2568", "ค.ศ. 2026"])
def test_calendar_era_is_not_an_identifier(era: str):
    assert extract_normalized_identifiers(era) == set()
    assert extract_normalized_identifiers(f"ประกาศ {era} ตามหลักสูตร ศท. 014") == {"ศท.014"}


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
    assert normalize_known_ocr_artifacts("Documeทt AI, LLM Infereทce, GPU Intercoททect") == (
        "Document AI, LLM Inference, GPU Interconnect"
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


@pytest.mark.parametrize("marker", ["# ", "> ", "- ", "* ", "| "])
def test_identifier_sections_preserve_supported_marker_prefixes(marker: str):
    text = f"{marker}GE013 First\n{marker}GE014 Second"

    assert split_identifier_sections(text) == [
        f"{marker}GE013 First",
        f"{marker}GE014 Second",
    ]


def test_marker_only_line_is_content_and_does_not_backtrack():
    marker_line = "-" * 200
    text = f"{marker_line}\nGE013 First course\nGE014 Second course"

    assert split_identifier_sections(text) == [
        f"{marker_line}\nGE013 First course",
        "GE014 Second course",
    ]


def test_thousands_of_near_match_lines_complete_with_content_preserved():
    text = "\n".join("-" * 64 for _ in range(2_000))

    started = perf_counter()
    sections = split_identifier_sections(text)
    elapsed = perf_counter() - started

    assert sections == [text]
    assert elapsed < 2.0


def test_oversized_identifier_line_skips_structural_recognition_but_keeps_text():
    text = "-" * (MAX_IDENTIFIER_STRUCTURAL_LINE_LENGTH + 1) + " GE014 title"

    assert split_identifier_sections(text) == [text]


def test_repeated_punctuation_scaling_remains_bounded():
    runtimes = []
    for length in (32, 64, 128, 256):
        text = "-" * length
        started = perf_counter()
        assert split_identifier_sections(text) == [text]
        runtimes.append(perf_counter() - started)

    assert max(runtimes) < 1.0


def test_thai_pdf_pua_glyphs_normalize_in_ocr_and_quote_key():
    """THAI_PDF_PUA_GLYPHS: legacy U+F700..U+F71A glyphs normalize across text_normalization and quote_key."""
    from app.services.lean_verification import quote_key
    from app.utils.text_normalization import normalize_known_ocr_artifacts, normalize_thai_pdf_pua

    # Legacy Thai PDF glyph variants: U+F70A (\u0e48), U+F70B (\u0e49), U+F710 (\u0e31), U+F711 (\u0e4d),
    # U+F700 (\u0e10), U+F70F (\u0e0d), U+F718 (\u0e38), U+F701 (\u0e34)
    pua_sample_1 = "แผนปฏ\uf701บัต\uf701การคร\uf710\uf70bงท\uf702\uf70a ๑ ส\uf711าหร\uf710บเจ\uf70bาหน\uf70bาท\uf702\uf70a"
    assert normalize_thai_pdf_pua(pua_sample_1) == "แผนปฏิบัติการครั้งที่ ๑ ส\u0e4dาหรับเจ้าหน้าที่"
    assert normalize_known_ocr_artifacts(pua_sample_1) == "แผนปฏิบัติการครั้งที่ ๑ สำหรับเจ้าหน้าที่"
    assert quote_key(pua_sample_1) == quote_key("แผนปฏิบัติการครั้งที่ 1 สำหรับเจ้าหน้าที่")

    pua_sample_2 = "\uf700านข\uf70bอม\uf719ลส\uf718ขภาพของบ\uf718คคล และส\uf710\uf70fญาฉบับท\uf702\uf70a ๒ (PUA + English)"
    assert normalize_known_ocr_artifacts(pua_sample_2) == "ฐานข้อมูลสุขภาพของบุคคล และสัญญาฉบับที่ ๒ (PUA + English)"
    assert quote_key(pua_sample_2) == quote_key("ฐานข้อมูลสุขภาพของบุคคล และสัญญาฉบับที่ 2 (PUA + English)")


@pytest.mark.asyncio
async def test_e2e_pua_source_emits_ocr_normalized_quote_and_passes_finalize(monkeypatch):
    """Production finalize_lean_response sends PUA-repaired ocr_normalized_quote to reviewer via MockTransport."""
    import json
    import httpx
    from app.services import lean_answer as lean
    from tests.test_lean_answer import planned
    from tests.test_lean_unit_citations import unit_draft

    pua_source = "รายงานประจำปี ศ\uf719นย์วิจัยคร\uf710\uf70bงท\uf702\uf70a ๑ ส\uf711าหร\uf710บการตรวจ\uf70aอน"
    p = planned(pua_source, query="รายงานประจำปีศูนย์วิจัยจัดทำครั้งที่เท่าใด?")
    claim_ok = "รายงานประจำปี ศูนย์วิจัยจัดทำครั้งที่ 1"
    draft_json = unit_draft(claim_ok, [], address="s1.b1")
    captured_requests: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_requests.append(body)
        return httpx.Response(200, json={"message": {"content": json.dumps({
            "supported": [True], "absence_claims": [],
            "query_satisfied": True,
            "scope_complete": True,
            "entities_complete": [True],
            "entity_mentions": [[]],
        })}})

    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs))

    result = await lean.finalize_lean_response(draft_json, p)
    assert result.answer is not None
    assert claim_ok in result.answer
    assert len(captured_requests) == 1
    payload = json.loads(captured_requests[0]["messages"][-1]["content"])
    ev = payload["draft"]["evidence"][0]
    assert "ocr_normalized_quote" in ev
    assert "\uf70a" not in ev["ocr_normalized_quote"]
    assert "ครั้งที่" in ev["ocr_normalized_quote"]
    assert "สำหรับ" in ev["ocr_normalized_quote"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("กำหนด", "กำหนด"),
        ("ก\u0e4d\u0e32หนด", "กำหนด"),
        ("น\u0e4d\u0e49\u0e32", "น้ำ"),
        ("น\u0e49\u0e4d\u0e32", "น้ำ"),
        ("เเบบฟอร์ม", "แบบฟอร์ม"),
        ("ก\u0e48\u0e34ง", "กิ\u0e48ง"),
        ("ส\u200b\u0e33หร\u00adับ", "สำหรับ"),
        ("ส\uf711าหร\uf710บ", "สำหรับ"),
    ],
)
def test_normalize_thai_nfkc_preserves_canonical_sara_am_ae_and_mark_order(raw: str, expected: str):
    """THAI_UNICODE_NFKC: NFKC normalization must preserve canonical sara-am, sara-ae, combining order, and strip zero-width chars."""
    from app.utils.text_normalization import normalize_thai_nfkc

    assert normalize_thai_nfkc(raw) == expected

