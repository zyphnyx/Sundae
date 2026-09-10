from __future__ import annotations

import re
from app.services.citation_utils import (
    validate_extractively_grounded_claims, finalize_grounded_answer_detailed,
)
from app.services.query_orchestrator import build_query_plan

from app.services.section_answer import (
    SECTION_LOOKUP_CONTRACT,
    SectionAnswerContract,
    build_paginated_section_lookup_response,
    build_section_lookup_response,
    build_section_summary_evidence_catalog,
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
        assert SECTION_LOOKUP_CONTRACT.max_chars_per_bullet is not None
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


def test_literal_article_keeps_all_repeated_heading_continuations_and_short_items():
    heading = "ข้อ 18. กรรมการพ้นจากตำแหน่งเมื่อ"
    body = ["(1) ตาย", "(2) ลาออก"] + [
        f"({number}) เงื่อนไขสาระสำคัญลำดับที่ {number} พร้อมรายละเอียดที่ต้องแสดงตามต้นฉบับ"
        for number in range(3, 10)
    ]
    source = (
        heading + "\n" + "\n".join(body[:6]) + "\n" + heading + "\n"
        + "\n".join(body[6:]) + "\n" + heading + "\n"
        + "สำหรับกรรมการผู้จัดการใหญ่ ให้พ้นจากตำแหน่งเพิ่มเติมเมื่อ\n"
        + heading + "\n(1) สัญญาจ้างสิ้นสุดลง\n(2) ถูกเลิกสัญญาจ้าง\n"
        + "ข้อ 19. ให้ยื่นใบลาออกต่อบริษัท"
    )
    answer = build_section_lookup_response("ข้อที่ 18 เขียนว่าอะไร", [source])
    assert answer is not None
    assert all(item in answer for item in body)
    assert "สำหรับกรรมการผู้จัดการใหญ่" in answer
    assert "(1) สัญญาจ้างสิ้นสุดลง" in answer
    assert "(2) ถูกเลิกสัญญาจ้าง" in answer
    assert answer.count(heading) == 1
    assert "ข้อ 19" not in answer
    assert "[1]" in answer
    assert validate_extractively_grounded_claims(answer, [source], allow_source_lines=True)
    plan = build_query_plan("ข้อที่ 18 เขียนว่าอะไร")
    final = finalize_grounded_answer_detailed(
        answer, [source], query_text=plan.standalone_query,
        query_intent=plan.effective_intent, answer_spec=plan.answer_spec,
    )
    assert final.answer == answer
    assert final.rejection_reason is None


def test_literal_article_preserves_continuations_with_their_source_citations():
    heading = "ข้อ 18. กรรมการพ้นจากตำแหน่งเมื่อ"
    answer = build_section_lookup_response("แสดงข้อที่ 18", [
        heading + "\n(1) ตาย\n(2) ลาออก",
        heading + "\n(3) ศาลมีคำสั่งให้ออก\nข้อ 19. ให้ยื่นใบลาออกต่อบริษัท",
    ])
    assert answer == (
        "- ข้อ 18. กรรมการพ้นจากตำแหน่งเมื่อ [1]\n"
        "- (1) ตาย [1]\n- (2) ลาออก [1]\n"
        "- (3) ศาลมีคำสั่งให้ออก [2]"
    )


def test_literal_article_does_not_replace_long_definitions_with_a_summary():
    source = _long_definition_article()
    answer = build_section_lookup_response("ข้อที่ 2 เขียนว่าอะไร", [source])
    assert answer == f"- {source} [1]"


def test_literal_article_fails_closed_instead_of_dropping_an_unsafe_continuation():
    assert build_section_lookup_response("ข้อที่ 18 เขียนว่าอะไร", [
        "ข้อ 18. กรรมการพ้นจากตำแหน่งเมื่อ\n(1) ลาออก\n"
        "ข้อ 18. กรรมการพ้นจากตำแหน่งเมื่อ\n(2) ข้อความเสียหาย \ufffd",
    ]) is None


def test_literal_article_budget_cannot_silently_shorten_the_source():
    assert build_section_lookup_response("ข้อที่ 2 เขียนว่าอะไร", [_long_definition_article()],
        contract=SectionAnswerContract(max_response_chars=120)) is None


def test_literal_line_grounding_still_rejects_substrings_and_wrong_sources():
    source = "ข้อ 18. กรรมการพ้นจากตำแหน่งเมื่อ\n(1) ตาย\n(2) ลาออกโดยยื่นหนังสือต่อบริษัท"
    assert validate_extractively_grounded_claims("- (1) ตาย [1]", [source], allow_source_lines=True)
    assert not validate_extractively_grounded_claims("- (2) ลาออก [1]", [source], allow_source_lines=True)
    assert not validate_extractively_grounded_claims("- (3) ตาย [1]", [source], allow_source_lines=True)
    assert not validate_extractively_grounded_claims("- (1) ตาย [2]", [source, "ข้อ 19. ให้ยื่นใบลาออก"], allow_source_lines=True)


def test_bare_section_marker_without_body_fails_closed():
    assert build_section_lookup_response(
        "หมวดที่ 9 เกี่ยวกับอะไร",
        ["หมวดที่ 9"],
    ) is None


def test_section_renderer_preserves_more_than_five_valid_articles():
    source = "หมวดที่ 2 การออกหุ้น\n" + "\n".join(
        f"ข้อ {number}. เนื้อหาสาระสำคัญลำดับที่ {number}"
        for number in range(4, 13)
    )

    answer = build_section_lookup_response("แสดงหมวดที่ 2", [source])

    assert answer is not None
    assert all(f"ข้อ {number}." in answer for number in range(4, 13))
    assert answer.count("\n- ") == 9


def test_substantive_registration_and_signature_terms_are_not_artifacts():
    source = (
        "หมวดที่ 2 การออกหุ้น\n"
        "ข้อ 5. นายทะเบียนหุ้นต้องจัดทำทะเบียนผู้ถือหุ้น\n"
        "ข้อ 7. การโอนต้องลงลายมือชื่อโดยผู้โอนและผู้รับโอน"
    )

    answer = build_section_lookup_response("แสดงหมวดที่ 2", [source])

    assert answer is not None
    assert "ข้อ 5." in answer
    assert "นายทะเบียนหุ้น" in answer
    assert "ข้อ 7." in answer
    assert "ลงลายมือชื่อ" in answer


def test_long_substantive_article_is_not_silently_dropped():
    long_article = "ข้อ 8. " + " ".join(
        f"เงื่อนไขสาระสำคัญลำดับที่ {number}" for number in range(30)
    )
    source = f"หมวดที่ 2 การออกหุ้น\n{long_article}\nข้อ 9. ข้อถัดไป"

    answer = build_section_lookup_response("แสดงหมวดที่ 2", [source])

    assert answer is not None
    assert "ข้อ 8." in answer
    assert "เงื่อนไขสาระสำคัญลำดับที่ 29" in answer
    assert len(long_article) > 320


def test_section_renderer_fails_closed_when_complete_scope_exceeds_budget():
    source = (
        "หมวดที่ 2 การออกหุ้น\n"
        "ข้อ 4. หุ้นของบริษัทเป็นหุ้นสามัญ\n"
        "ข้อ 5. นายทะเบียนหุ้นต้องจัดทำทะเบียนผู้ถือหุ้น"
    )

    answer = build_section_lookup_response(
        "แสดงหมวดที่ 2",
        [source],
        contract=SectionAnswerContract(max_response_chars=50),
    )

    assert answer is None


def test_long_literal_scope_explicitly_signals_paginated_continuation():
    source = "หมวดที่ 2 การออกหุ้น\n" + "\n".join(
        f"ข้อ {number}. ข้อความสาระสำคัญลำดับที่ {number} ซึ่งต้องแสดงตามต้นฉบับ"
        for number in range(1, 10)
    )

    answer = build_paginated_section_lookup_response(
        "แสดงหมวดที่ 2",
        [source],
        max_response_chars=260,
    )

    assert answer is not None
    assert "แสดงส่วนที่ 1 จาก" in answer
    assert "ไม่พบข้อมูล" not in answer
    assert len(answer) <= 260
    assert "[1]" in answer


def test_structural_summary_catalog_is_scoped_source_owned_and_artifact_free():
    catalog_text, catalog, coverage_bands = build_section_summary_evidence_catalog(
        "สรุปหมวดที่ 2",
        [
            "หมวดที่ 2 การออกหุ้น\n"
            "ข้อ 4. หุ้นของบริษัทเป็นหุ้นสามัญ\n\n"
            "รับจดทะเบียนเมื่อ 23 พ.ศ.2566\n"
            "ข้อ 5. นายทะเบียนหุ้นต้องจัดทำทะเบียนผู้ถือหุ้น\n\n"
            "ข้อ 6. การโอนต้องลงลายมือชื่อโดยผู้โอน\n\n"
            "ลงลายมือชื่อ\n"
            "กรรมการผู้ขอจดทะเบียน\n"
            "หมวดที่ 3 คณะกรรมการ\n"
            "ข้อ 7. ข้อความนอกขอบเขต"
        ],
    )

    rendered_units = [unit for _source, unit in catalog.values()]
    assert any("ข้อ 4." in unit for unit in rendered_units)
    assert any("นายทะเบียนหุ้น" in unit for unit in rendered_units)
    assert any("ลงลายมือชื่อโดยผู้โอน" in unit for unit in rendered_units)
    assert "รับจดทะเบียน" not in catalog_text
    assert "กรรมการผู้ขอจดทะเบียน" not in catalog_text
    assert "ข้อ 7." not in catalog_text
    assert coverage_bands
    assert set().union(*map(set, coverage_bands.values())) == set(catalog)
