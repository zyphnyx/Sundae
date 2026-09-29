from app.services.answer_acceptance import (
    AnswerAcceptanceStatus,
    SourceQuality,
    assess_answer_acceptance,
    assess_answer_coherence,
    assess_source_quality,
    direct_answer_relevance_score,
    extract_query_focus_phrases,
)
from app.services.answer_spec import AnswerShape, build_answer_spec
from app.services.citation_utils import _quality_scope_without_duplicate_lines
from app.utils.query_intent import QueryIntent, classify_query


def test_parser_repeated_scope_line_is_not_a_source_quality_failure() -> None:
    article = "- ข้อ ๑ข้อบังคับนี้เรียกว่าข้อบังคับสถาบันส่งเสริมเทคโนโลยีปัญญาประดิษฐ์แห่งชาติ"
    captured_scope = f"{article}\n{article}\nบททั่วไป"

    assert assess_source_quality((captured_scope,)).quality is SourceQuality.DEGRADED
    clean_scope = _quality_scope_without_duplicate_lines(captured_scope)
    assert assess_source_quality((clean_scope,)).quality is SourceQuality.ACCEPTABLE
    assert clean_scope.count(article) == 1


def test_repeated_ocr_prose_remains_visible_to_source_quality() -> None:
    artifact = "Sc4n artifact line 2 3 Q.A. 2041"
    captured_scope = f"Relay Orion beacon code is QN-88.\n{artifact}\n{artifact}"

    assert _quality_scope_without_duplicate_lines(captured_scope) == captured_scope


def _assessment(
    query: str,
    answer: str,
    sources: list[str],
    *,
    intent: QueryIntent = QueryIntent.FACT_QA,
    grounded: bool = True,
    citation_valid: bool = True,
    scope_covered: bool = True,
    literal: bool = False,
):
    return assess_answer_acceptance(
        query_text=query,
        answer=answer,
        source_texts=sources,
        grounded=grounded,
        citation_valid=citation_valid,
        scope_covered=scope_covered,
        intent=intent,
        answer_spec=build_answer_spec(query, classify_query(query)),
        literal=literal,
    )


def test_query_focus_extracts_requested_property_not_generic_subject():
    assert extract_query_focus_phrases(
        "กรรมการของบริษัทต้องมีสัญชาติอะไร"
    ) == ("สัญชาติ",)
    assert extract_query_focus_phrases(
        "บริษัทมีทุนจดทะเบียนเท่าไร"
    ) == ("ทุนจดทะเบียน",)
    assert extract_query_focus_phrases("บริษัท หมายถึงอะไร") == ("บริษัท",)


def test_definition_question_requires_term_relation_and_value_together():
    irrelevant = "กรรมการต้องกำกับดูแลมิให้บริษัทฝ่าฝืนกฎหมาย"
    direct = (
        'ในข้อบังคับนี้ "บริษัท" หมายถึง บริษัท โทรคมนาคมแห่งชาติ '
        "จำกัด (มหาชน)"
    )

    assert direct_answer_relevance_score("บริษัท หมายถึงอะไร", irrelevant) == 0.0
    assert direct_answer_relevance_score("บริษัท หมายถึงอะไร", direct) >= 0.90

    failed = _assessment(
        "บริษัท หมายถึงอะไร",
        f"{irrelevant} [1]",
        [irrelevant],
    )
    passed = _assessment(
        "บริษัท หมายถึงอะไร",
        f"{direct} [1]",
        [direct],
    )

    assert failed.status is AnswerAcceptanceStatus.FAIL
    assert failed.query_satisfied is False
    assert passed.status is AnswerAcceptanceStatus.PASS


def test_definition_question_rejects_unrelated_later_predicates():
    counterexamples = (
        (
            "บริษัท หมายถึงอะไร",
            "ไม่มีพฤติกรรมละเลยการตรวจสอบมิให้บริษัทฝ่าฝืนหรือปฏิบัติไม่เป็นไปตามกฎหมาย",
        ),
        (
            "คณะกรรมการ หมายถึงอะไร",
            "ให้คณะกรรมการแต่งตั้งกรรมการสามคนเป็นคณะกรรมการสรรหา",
        ),
        (
            "กรรมการ หมายถึงอะไร",
            "กรรมการต้องปฏิบัติหน้าที่ให้เป็นไปตามกฎหมายและข้อบังคับ",
        ),
        (
            "บริษัท หมายถึงอะไร",
            "หุ้นของบริษัทเป็นหุ้นสามัญชนิดระบุชื่อผู้ถือหุ้น",
        ),
    )

    for query, answer in counterexamples:
        assert direct_answer_relevance_score(query, answer) == 0.0


def test_isolated_spaced_date_does_not_degrade_otherwise_readable_source():
    source = (
        "ข้อ 11 บริษัทอาจซื้อหุ้นคืนตามเงื่อนไขที่กฎหมายกำหนด\n"
        "รับจดทะเบียนเมื่อ 2 3 พฤษภาคม 2566"
    )

    quality = assess_source_quality([source])

    assert quality.quality is SourceQuality.ACCEPTABLE


def test_long_summary_cannot_dilute_multiple_mixed_script_corruptions():
    source = " ".join(
        ["กรรมการ", "ต้อง", "ปฏิบัติ", "หน้าที่", "ตามกฎหมาย", "และข้อบังคับ"] * 30
        + ["Code of Coกdนct", "Nom่กลบกg Committeอ"]
    )

    quality = assess_source_quality([source])

    assert quality.suspicious_token_ratio < 0.035
    assert quality.quality is SourceQuality.DEGRADED
    assert "mixed_script_corruption" in quality.reasons


def test_bilingual_labels_separated_by_punctuation_are_not_corruption():
    source = (
        "เรื่องที่เรียน/กิจกรรม/Assignment: การจัดการเชิงกลยุทธ์ "
        "Case Study/กิจกรรมในห้องเรียน"
    )

    quality = assess_source_quality([source])

    assert quality.quality is SourceQuality.ACCEPTABLE
    assert "mixed_script_corruption" not in quality.reasons


def test_grounded_citation_valid_but_irrelevant_fact_answer_fails():
    answer = (
        "กรรมการต้องปฏิบัติหน้าที่ตามกฎหมายและข้อบังคับของบริษัท [1]"
    )
    result = _assessment(
        "กรรมการของบริษัทต้องมีสัญชาติอะไร",
        answer,
        ["กรรมการต้องปฏิบัติหน้าที่ตามกฎหมายและข้อบังคับของบริษัท"],
    )

    assert result.grounded is True
    assert result.citation_valid is True
    assert result.query_satisfied is False
    assert result.status is AnswerAcceptanceStatus.FAIL
    assert result.failure_reason == "query_not_satisfied"


def test_correct_concise_fact_answer_passes():
    answer = "บริษัทมีทุนจดทะเบียน 16,000,000,000 บาท [1]"
    result = _assessment(
        "บริษัทมีทุนจดทะเบียนเท่าไร",
        answer,
        ["บริษัทมีทุนจดทะเบียน 16,000,000,000 บาท"],
    )

    assert result.query_satisfied is True
    assert result.answer_coherent is True
    assert result.status is AnswerAcceptanceStatus.PASS


def test_coherent_structural_summary_passes():
    query = "สรุปหมวดที่ 3"
    answer = "สรุปสาระสำคัญ:\n- คณะกรรมการกำกับดูแลกิจการตามข้อบังคับ [1]"
    result = _assessment(
        query,
        answer,
        ["หมวดที่ 3 คณะกรรมการ\nคณะกรรมการกำกับดูแลกิจการตามข้อบังคับ"],
        intent=QueryIntent.SECTION_LOOKUP,
    )

    assert result.scope_covered is True
    assert result.answer_coherent is True
    assert result.status is AnswerAcceptanceStatus.PASS


def test_fragmented_structural_summary_fails_coherence():
    query = "สรุปหมวดที่ 3"
    answer = "สรุปสาระสำคัญ:\n- และการดำเนินการโดย"
    result = _assessment(
        query,
        answer,
        ["หมวดที่ 3 คณะกรรมการ\nการดำเนินการโดยคณะกรรมการ"],
        intent=QueryIntent.SECTION_LOOKUP,
    )

    assert result.answer_coherent is False
    assert result.status is AnswerAcceptanceStatus.FAIL


def test_structural_summary_rejects_unspaced_thai_dangling_suffixes():
    for fragment in (
        "กรรมการผู้จัดการใหญ่พ้นจากตำแหน่งเมื่อ",
        "อำนาจหน้าที่ให้รวมถึงเรื่องดังต่อไปนี้",
    ):
        result = _assessment(
            "สรุปหมวดที่ 3",
            f"สรุปสาระสำคัญ:\n- {fragment} [1]",
            [f"หมวดที่ 3 คณะกรรมการ\n{fragment}"],
            intent=QueryIntent.SECTION_LOOKUP,
        )

        assert result.answer_coherent is False
        assert result.status is AnswerAcceptanceStatus.FAIL


def test_clean_literal_extract_cannot_pass_with_dangling_list_introduction():
    source = "ข้อ 31. อำนาจหน้าที่ให้รวมถึงกิจการดังต่อไปนี้"
    result = _assessment(
        "ข้อ 31 เขียนว่าอย่างไร",
        f"- {source} [1]",
        [source],
        intent=QueryIntent.SECTION_LOOKUP,
        literal=True,
    )

    assert result.answer_coherent is False
    assert result.query_satisfied is True
    assert result.status is AnswerAcceptanceStatus.FAIL
    assert result.failure_reason == "answer_malformed"


def test_literal_list_introduction_is_complete_when_numbered_items_follow():
    for ending in ("เมื่อ", "ได้แก่", "ดังต่อไปนี้"):
        answer = f"- ข้อ 18. กรรมการพ้นจากตำแหน่ง{ending} [1]\n- (1) ตาย [1]\n- (2) ลาออก [1]"
        assert assess_answer_coherence(answer, operation="extract", literal=True)


def test_literal_list_introduction_cannot_borrow_unrelated_or_unfinished_text():
    for continuation in ("", "\n- ข้อ 19. ให้ยื่นใบลาออก [1]", "\n- (1) อำนาจหน้าที่ดังต่อไปนี้ [1]"):
        assert not assess_answer_coherence(
            "- ข้อ 18. กรรมการพ้นจากตำแหน่งเมื่อ [1]" + continuation,
            operation="extract", literal=True,
        )


def test_degraded_literal_fragment_remains_degraded_instead_of_clean_pass():
    source = "\n".join(
        [
            "ข้อ 54. ตราประทับของบริษัทเป็นดังต่อไปนี้",
            "Code of Coกdนct",
            "Nom่กลบกg Committeอ",
        ]
    )
    result = _assessment(
        "ข้อ 54 เขียนว่าอย่างไร",
        "- ข้อ 54. ตราประทับของบริษัทเป็นดังต่อไปนี้ [1]",
        [source],
        intent=QueryIntent.SECTION_LOOKUP,
        literal=True,
    )

    assert result.answer_coherent is False
    assert result.query_satisfied is True
    assert result.status is AnswerAcceptanceStatus.DEGRADED
    assert result.failure_reason == "source_quality_degraded"


def test_degraded_ocr_source_is_not_a_clean_pass():
    source = "\n".join(
        [
            "หมวดที่ 8 บทเพิ่มเติม",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "บริษัก โกรกบนาคมแห่อชาติ จำกัด Nationel Telecom",
            "Ref:11008664006188",
        ]
    )
    quality = assess_source_quality([source])
    result = _assessment(
        "สรุปหมวดที่ 8",
        "สรุปสาระสำคัญ:\n- บริษัก โกรกบนาคมแห่อชาติ จำกัด [1]",
        [source],
        intent=QueryIntent.SECTION_LOOKUP,
    )

    assert quality.quality is SourceQuality.DEGRADED
    assert "repeated_boilerplate_domination" in quality.reasons
    assert result.status is AnswerAcceptanceStatus.DEGRADED
    assert result.failure_reason == "source_quality_degraded"


def test_comparison_requires_an_actual_relation_not_excerpt_concatenation():
    query = "เปรียบเทียบข้อ 10 กับข้อ 11"
    sources = [
        "ข้อ 10 กำหนดให้แจ้งภายใน 14 วัน",
        "ข้อ 11 กำหนดให้ยื่นคำขอเป็นหนังสือ",
    ]
    concatenated = "- ข้อ 10 กำหนดให้แจ้งภายใน 14 วัน ข้อ 11 กำหนดให้ยื่นคำขอเป็นหนังสือ [1] [2]"
    compared = "- ข้อ 10 เน้นกำหนดเวลา ขณะที่ข้อ 11 เน้นรูปแบบคำขอ [1] [2]"

    failed = _assessment(
        query,
        concatenated,
        sources,
        intent=QueryIntent.COMPARISON,
    )
    passed = _assessment(
        query,
        compared,
        sources,
        intent=QueryIntent.COMPARISON,
    )

    assert failed.answer_coherent is True
    assert failed.query_satisfied is False
    assert failed.status is AnswerAcceptanceStatus.FAIL
    assert passed.answer_coherent is True
    assert passed.query_satisfied is True
    assert passed.status is AnswerAcceptanceStatus.PASS


def test_phase1_coherence_allows_multibullet_extract():
    # 5 bullets passes for extract operation (previously failed when > 3)
    five_bullets = "\n".join(
        f"- ข้อกำหนดที่ {i} ให้ถือปฏิบัติตามระเบียบ [1]"
        for i in range(1, 6)
    )
    assert assess_answer_coherence(five_bullets, operation="extract")

    # 10 bullets passes default max
    ten_bullets = "\n".join(
        f"- ข้อกำหนดที่ {i} ให้ถือปฏิบัติตามระเบียบ [1]"
        for i in range(1, 11)
    )
    assert assess_answer_coherence(ten_bullets, operation="extract")

    # Bullet count is presentation policy, not coherence/factual support.
    eleven_bullets = "\n".join(
        f"- ข้อกำหนดที่ {i} ให้ถือปฏิบัติตามระเบียบ [1]"
        for i in range(1, 12)
    )
    assert assess_answer_coherence(eleven_bullets, operation="extract")

    # When answer_spec specifies higher max_bullets, 11 bullets passes
    class MockSpec:
        max_bullets = 15
    assert assess_answer_coherence(eleven_bullets, operation="extract", answer_spec=MockSpec())


def test_phase1_acceptance_with_multibullet_spec():
    # Verify that an 8-bullet answer passes acceptance when answer_spec has max_bullets=10
    eight_bullets = "\n".join(
        f"- ข้อกำหนดที่ {i} ให้ถือปฏิบัติตามระเบียบ [1]"
        for i in range(1, 9)
    )
    class Spec:
        operation = "extract"
        max_bullets = 10
        answer_shape = AnswerShape.SUMMARY
        record_type = None
        qualifiers = ()
        relations = ()
        filters = ()
        allow_partial = False
        requested_fields = ()

    result = assess_answer_acceptance(
        query_text="ข้อกำหนดมีอะไรบ้าง",
        answer=eight_bullets,
        source_texts=["ข้อกำหนดการทำงาน"],
        grounded=True,
        citation_valid=True,
        scope_covered=True,
        intent=QueryIntent.FACT_QA,
        answer_spec=Spec(),
    )
    assert result.answer_coherent is True
    assert result.status is AnswerAcceptanceStatus.PASS
