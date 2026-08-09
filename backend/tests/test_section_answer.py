from __future__ import annotations

import re

from app.services.section_answer import (
    SECTION_LOOKUP_CONTRACT,
    build_section_lookup_response,
)


def _long_definition_article() -> str:
    return (
        'ข้อ 2. ในข้อบังคับนี้ เว้นแต่จะกำหนดไว้เป็นอย่างอื่น '
        '“บริษัท” หมายถึง บริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) '
        '“คณะกรรมการ” หมายถึง คณะกรรมการบริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) '
        '“กรรมการ” หมายถึง กรรมการบริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) '
        '“กรรมการผู้จัดการใหญ่” หมายถึง ผู้บริหารระดับสูงสุดของบริษัทและตำแหน่ง'
        'ที่เรียกชื่อเป็นอย่างอื่นในระดับเดียวกันด้วย ซึ่งมีรายละเอียดเพิ่มเติมตาม'
        'ข้อบังคับและเอกสารประกอบของบริษัทเพื่อให้บรรทัดหลักฐานยาวเกินขอบเขตคำตอบ'
    )


def test_section_renderer_handles_repeated_heading_and_long_definition_article():
    source = (
        "ข้อความจากหน้าก่อนซึ่งไม่เกี่ยวข้อง\n\n"
        "หมวดที่ 1 บททั่วไป\n"
        "ข้อ 1. ข้อบังคับนี้เรียกว่า ข้อบังคับของบริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน)\n\n"
        "หมวดที่ 1 บททั่วไป\n"
        f"{_long_definition_article()}\n\n"
        "หมวดที่ 1 บททั่วไป\n"
        "ข้อ 3.ข้อความอื่นที่มิได้กล่าวไว้ในข้อบังคับนี้ ให้ถือและบังคับตามกฎหมาย"
        "ว่าด้วยบริษัทมหาชนจำกัด\n\n"
        "หมวดที่ 2 การออกหุ้นและการโอนหุ้น\n"
        "ข้อ 4. หุ้นของบริษัทเป็นหุ้นสามัญ"
    )

    answer = build_section_lookup_response(
        "หมวดที่ 1 เกี่ยวกับอะไร",
        [source],
    )

    assert answer is not None
    assert answer.startswith("หมวดที่ 1 บททั่วไป [1]\n\n")
    assert "- ข้อ 1. ข้อบังคับนี้เรียกว่า" in answer
    assert (
        "- ข้อ 2: คำนิยาม 4 รายการ — “บริษัท”, “คณะกรรมการ”, "
        "“กรรมการ”, “กรรมการผู้จัดการใหญ่” [1]"
    ) in answer
    assert "- ข้อ 3. ข้อความอื่นที่มิได้กล่าวไว้" in answer
    assert "ข้อความจากหน้าก่อน" not in answer
    assert "หมวดที่ 2" not in answer
    assert "ข้อ 4" not in answer
    bullets = [line for line in answer.splitlines() if line.startswith("- ")]
    assert len(bullets) == 3
    for bullet in bullets:
        without_citation = re.sub(r"\s+\[\d+]$", "", bullet[2:])
        assert len(without_citation) <= SECTION_LOOKUP_CONTRACT.max_chars_per_bullet


def test_section_renderer_preserves_source_order_and_citations_across_chunks():
    answer = build_section_lookup_response(
        "หมวดที่ 5 กล่าวถึงอะไร",
        [
            "หมวดที่ 5 การบัญชี\nข้อ 40. ให้จัดทำบัญชีตามกฎหมาย",
            "หมวดที่ 5 การบัญชี\nข้อ 41. ให้แต่งตั้งผู้สอบบัญชีประจำปี\n"
            "หมวดที่ 6 เงินปันผล\nข้อ 42. ให้จ่ายเงินปันผลตามมติ",
        ],
    )

    assert answer == (
        "หมวดที่ 5 การบัญชี [1]\n\n"
        "- ข้อ 40. ให้จัดทำบัญชีตามกฎหมาย [1]\n"
        "- ข้อ 41. ให้แต่งตั้งผู้สอบบัญชีประจำปี [2]"
    )


def test_article_lookup_renders_only_the_requested_article():
    answer = build_section_lookup_response(
        "ข้อ 3 กล่าวไว้ว่าอย่างไร",
        [
            "หมวดที่ 1 บททั่วไป\n"
            "ข้อ 2. กำหนดคำนิยามของบริษัท\n"
            "ข้อ 3. ให้ใช้กฎหมายว่าด้วยบริษัทมหาชนจำกัด\n"
            "หมวดที่ 1 บททั่วไป\n"
            "และข้อกำหนดของตลาดหลักทรัพย์\n"
            "ข้อ 4. กำหนดเรื่องการออกหุ้น"
        ],
    )

    assert answer == (
        "- ข้อ 3. ให้ใช้กฎหมายว่าด้วยบริษัทมหาชนจำกัด "
        "และข้อกำหนดของตลาดหลักทรัพย์ [1]"
    )
    assert "ข้อ 2" not in answer
    assert "ข้อ 4" not in answer


def test_bare_section_marker_without_body_fails_closed():
    assert build_section_lookup_response(
        "หมวดที่ 9 เกี่ยวกับอะไร",
        ["หมวดที่ 9"],
    ) is None
