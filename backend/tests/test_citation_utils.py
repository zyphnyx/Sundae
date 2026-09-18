"""
SUNDAE Backend — Citation Utilities Unit Tests

Verifies that citation helpers correctly parse, validate, clean, inject, strip,
and build footers for inline citations [1], [2], [3] in RAG responses.
"""

from __future__ import annotations

from app.services.answer_acceptance import AnswerAcceptanceStatus
from app.services.citation_utils import (
    CITATION_PATTERN,
    extract_citations,
    validate_citations,
    validate_citation_coverage,
    validate_extractively_grounded_claims,
    validate_entity_list_grounded_claims,
    validate_summary_grounded_claims,
    validate_structural_summary_grounded_claims,
    validate_structural_synthesis_grounded_claims,
    validate_synthesized_claim_support,
    extract_entity_source_units,
    extract_numbered_article_source_units,
    extract_summary_source_units,
    inject_fallback_citations,
    finalize_grounded_answer,
    finalize_grounded_answer_detailed,
    GroundedAnswerStrategy,
    strip_citations,
    clean_invalid_citations,
    build_citation_footer,
    build_extractive_fallback_answer,
    validate_grounded_identifiers,
)
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import AnswerContract, QueryIntent


def test_extract_citations():
    """Verify citations [N] are correctly parsed from text."""
    assert extract_citations("Hello [1] and [2] world.") == {1, 2}
    assert extract_citations("No citations here.") == set()
    assert extract_citations("Invalid citation [abc] or [0.5].") == set()
    assert extract_citations("Multiple of same [1] and [1].") == {1}
    assert extract_citations("Double digits [10] and [99].") == {10, 99}


def test_validate_citations():
    """Verify that a response is flagged as valid if it has at least one valid citation."""
    # 3 sources available
    assert validate_citations("Hello [1] world", 3) is True
    assert validate_citations("Hello [4] world", 3) is False  # out of range
    assert validate_citations("Hello [0] world", 3) is False  # invalid index
    assert validate_citations("Hello [1][4] world", 3) is True  # at least one valid
    assert validate_citations("Hello world", 3) is False  # no citations
    assert validate_citations("Hello world", 0) is True  # no sources → valid


def test_inject_fallback_citations():
    """Verify fallback citations are appended only if LLM forgot to cite."""
    # LLM cited correctly
    assert inject_fallback_citations("Hello [1] world", 2) == "Hello [1] world"
    # LLM forgot to cite
    assert inject_fallback_citations("Hello world", 2) == "Hello world [1] [2]"
    # LLM cited out of range
    assert inject_fallback_citations("Hello [3] world", 2) == "Hello [3] world [1] [2]"
    # Zero sources
    assert inject_fallback_citations("Hello world", 0) == "Hello world"


def test_finalize_grounded_answer_requires_model_supplied_valid_citation():
    sources = ["GE014 Aesthetics and Well-being for Life"]

    assert finalize_grounded_answer(
        "GE014: Aesthetics and Well-being for Life [1]",
        sources,
    ) == (
        "GE014: Aesthetics and Well-being for Life [1]"
    )
    assert finalize_grounded_answer("GE014 Aesthetics", sources) is None
    assert finalize_grounded_answer("GE014 Aesthetics [2]", sources) is None
    assert finalize_grounded_answer("GE999 is a course [1]", sources) is None
    assert finalize_grounded_answer("No source [1]", []) is None


def test_detailed_finalization_reports_validated_model_and_fail_closed_paths():
    sources = ["Revenue is 10 billion."]

    validated = finalize_grounded_answer_detailed(
        "Revenue is 10 billion [1]",
        sources,
        query_text="What is the revenue?",
        query_intent=QueryIntent.FACT_QA,
    )
    assert validated.answer == "Revenue is 10 billion [1]"
    assert validated.strategy is GroundedAnswerStrategy.VALIDATED_MODEL

    rejected = finalize_grounded_answer_detailed(
        "Revenue is 99 billion [1]",
        sources,
        query_text="What is the revenue?",
        query_intent=QueryIntent.FACT_QA,
    )
    assert rejected.answer is None
    assert rejected.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert rejected.repair_trace.attempted is False


def test_detailed_finalization_reports_deterministic_overview_paths():
    outline = finalize_grounded_answer_detailed(
        "- Section 1 Introduction [1]",
        ["Section 1 Introduction"],
        query_text="What sections are in this document?",
        query_intent=QueryIntent.DOCUMENT_OUTLINE,
    )
    assert outline.answer == "- Section 1 Introduction [1]"
    assert outline.strategy is GroundedAnswerStrategy.DETERMINISTIC_OUTLINE

    summary = finalize_grounded_answer_detailed(
        "Key points:\n- Company provides telecom services [1]",
        ["Company provides telecom services"],
        query_text="Summarize this document",
        query_intent=QueryIntent.DOCUMENT_SUMMARY,
    )
    assert summary.answer == "Key points:\n- Company provides telecom services [1]"
    assert summary.strategy is GroundedAnswerStrategy.DETERMINISTIC_SUMMARY


def test_literal_section_finalizer_replaces_rejected_model_prose_with_structured_rendering():
    source = (
        "หมวดที่ 1 บททั่วไป\n"
        "ข้อ 1. ข้อบังคับนี้เรียกว่า ข้อบังคับของบริษัท\n"
        "ข้อ 2. กำหนดคำนิยามที่ใช้ในข้อบังคับ\n"
        "ข้อ 3. ให้ใช้กฎหมายว่าด้วยบริษัทมหาชนจำกัด"
    )

    result = finalize_grounded_answer_detailed(
        "คุณคือ SUNDAE ผู้ช่วย AI\n- ข้อ 3. ให้ใช้กฎหมายว่าด้วยบริษัทมหาชนจำกัด [1]",
        [source],
        query_text="แสดงหมวดที่ 1",
        query_intent=QueryIntent.SECTION_LOOKUP,
    )

    assert result.answer == (
        "หมวดที่ 1 บททั่วไป [1]\n\n"
        "- ข้อ 1. ข้อบังคับนี้เรียกว่า ข้อบังคับของบริษัท [1]\n"
        "- ข้อ 2. กำหนดคำนิยามที่ใช้ในข้อบังคับ [1]\n"
        "- ข้อ 3. ให้ใช้กฎหมายว่าด้วยบริษัทมหาชนจำกัด [1]"
    )
    assert result.strategy is GroundedAnswerStrategy.DETERMINISTIC_SECTION


def test_literal_section_finalizer_fails_closed_on_dangling_list_introduction():
    source = (
        "ข้อ 31. กรรมการผู้จัดการใหญ่มีอำนาจหน้าที่บริหารกิจการ "
        "อำนาจหน้าที่ดังกล่าวให้รวมถึงกิจการดังต่อไปนี้"
    )

    result = finalize_grounded_answer_detailed(
        f"- {source} [1]",
        [source],
        query_text="ข้อ 31 เขียนว่าอย่างไร",
        query_intent=QueryIntent.SECTION_LOOKUP,
    )

    assert result.answer is None
    assert result.strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
    assert result.acceptance is not None
    assert result.acceptance.answer_coherent is False
    assert result.acceptance.status is AnswerAcceptanceStatus.FAIL


def test_structural_summary_finalizer_accepts_grounded_synthesis_only():
    source = (
        "หมวดที่ 2 การออกหุ้น\n"
        "ข้อ 4. หุ้นของบริษัทเป็นหุ้นสามัญ\n\n"
        "ในกรณีที่บริษัทมอบหมายให้นายทะเบียนหุ้นดำเนินการ "
        "ให้เป็นไปตามหลักเกณฑ์ที่กำหนด\n\n"
        "ข้อ 5. บริษัทจะออกใบหุ้นให้แก่ผู้ถือหุ้น"
    )
    exact = (
        "สรุปสาระสำคัญ:\n"
        "- ในกรณีที่บริษัทมอบหมายให้นายทะเบียนหุ้นดำเนินการ "
        "ให้เป็นไปตามหลักเกณฑ์ที่กำหนด [1]"
    )
    paraphrase = "- บริษัทให้นายทะเบียนดำเนินการตามกฎ [1]"
    unsupported = "- บริษัทให้นายทะเบียนดำเนินการภายใน 30 วัน [1]"

    assert validate_structural_summary_grounded_claims(
        exact,
        [source],
        query_text="สรุปหมวดที่ 2",
    )
    assert validate_structural_summary_grounded_claims(
        paraphrase,
        [source],
        query_text="สรุปหมวดที่ 2",
    )
    assert not validate_structural_summary_grounded_claims(
        unsupported,
        [source],
        query_text="สรุปหมวดที่ 2",
    )

    finalized = finalize_grounded_answer_detailed(
        exact,
        [source],
        query_text="สรุปหมวดที่ 2",
        query_intent=QueryIntent.SECTION_LOOKUP,
    )
    synthesized = finalize_grounded_answer_detailed(
        paraphrase,
        [source],
        query_text="สรุปหมวดที่ 2",
        query_intent=QueryIntent.SECTION_LOOKUP,
    )
    rejected = finalize_grounded_answer_detailed(
        unsupported,
        [source],
        query_text="สรุปหมวดที่ 2",
        query_intent=QueryIntent.SECTION_LOOKUP,
    )
    assert finalized.answer == exact
    assert finalized.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert synthesized.answer == paraphrase
    assert synthesized.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert rejected.answer is None
    assert rejected.rejection_reason == "claim_not_exactly_grounded"


def test_structural_synthesis_preserves_grounded_limits_numbers_and_deadlines():
    sources = [
        "หมวดที่ 2 การโอนหุ้น\n"
        "ข้อ 6. โอนหุ้นได้โดยไม่มีข้อจำกัด เว้นแต่คนต่างด้าวถือหุ้นเกินร้อยละ 25",
        "ข้อ 7. บริษัทต้องตอบคำร้องภายใน 14 วัน",
    ]
    answer = (
        "สรุปสาระสำคัญ:\n"
        "- โดยรวม การโอนหุ้นไม่มีข้อจำกัด เว้นแต่คนต่างด้าวถือหุ้นเกินร้อยละ 25 [1]\n"
        "- บริษัทต้องตอบคำร้องภายใน 14 วัน [2]"
    )

    assert validate_structural_synthesis_grounded_claims(
        answer,
        sources,
        query_text="สรุปหมวดที่ 2",
    )
    assert not validate_synthesized_claim_support(
        "บริษัทต้องตอบคำร้องภายใน 30 วัน",
        [sources[1]],
    )


def test_structural_finalizer_uses_canonical_scope_ownership_not_query_reparse():
    sources = [
        "ข้อ 13. คณะกรรมการประกอบด้วยกรรมการอย่างน้อย 5 คน",
        "ข้อ 14. กรรมการต้องมีคุณสมบัติตามกฎหมาย",
    ]
    metadata = [
        RetrievedParentChunk(
            id=f"p{index}",
            document_id="doc-1",
            ingestion_run_id="run-active",
            chunk_index=index,
            text=text,
            structurally_required=True,
            structural_group_ids=("scope-3",),
            structural_scope_id="scope-3",
            structural_slice_id=f"slice-{index}",
        )
        for index, text in enumerate(sources)
    ]
    answer = (
        "สรุปสาระสำคัญ:\n"
        "- ข้อ 13. คณะกรรมการประกอบด้วยกรรมการอย่างน้อย 5 คน [1]\n"
        "- ข้อ 14. กรรมการต้องมีคุณสมบัติตามกฎหมาย [2]"
    )

    result = finalize_grounded_answer_detailed(
        answer,
        sources,
        source_metadata=metadata,
        query_text="สรุปหมวดที่ 3",
        query_intent=QueryIntent.SECTION_LOOKUP,
    )

    assert result.answer == answer
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL


def test_named_canonical_scope_drives_finalizer_even_with_fact_intent():
    sources = [
        "Risk controls. Control owners review access every quarter.",
        "Exceptions require written approval and expire after 30 days.",
    ]
    metadata = [
        RetrievedParentChunk(
            id=f"p{index}",
            document_id="doc-1",
            ingestion_run_id="run-active",
            chunk_index=index,
            text=text,
            structurally_required=True,
            structural_group_ids=("risk",),
            structural_scope_id="risk",
            structural_slice_id=f"risk-{index}",
        )
        for index, text in enumerate(sources)
    ]
    answer = (
        "Summary:\n"
        "- Control owners review access every quarter. [1]\n"
        "- Exceptions require written approval and expire after 30 days. [2]"
    )

    result = finalize_grounded_answer_detailed(
        answer,
        sources,
        source_metadata=metadata,
        query_text='Summarize heading named "Risk controls"',
        query_intent=QueryIntent.FACT_QA,
    )

    assert result.answer == answer
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL


def test_structural_comparison_finalizes_as_validated_model_output():
    sources = [
        "ข้อ 6. ผู้ถือหุ้นมีสิทธิโอนหุ้น",
        "ข้อ 7. การโอนต้องลงลายมือชื่อโดยผู้โอน",
    ]
    answer = (
        "- ข้อ 6. ผู้ถือหุ้นมีสิทธิโอนหุ้น ขณะที่ "
        "ข้อ 7. การโอนต้องลงลายมือชื่อโดยผู้โอน [1] [2]"
    )

    result = finalize_grounded_answer_detailed(
        answer,
        sources,
        query_text="เปรียบเทียบข้อ 6 กับข้อ 7",
        query_intent=QueryIntent.COMPARISON,
    )

    assert result.answer == answer
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL


def test_non_structural_comparison_keeps_generic_grounding_validation():
    source = (
        "PDF แบบ native มีข้อความโดยตรง ขณะที่ PDF แบบสแกน "
        "ผ่านกระบวนการ OCR"
    )
    answer = (
        "- PDF แบบ native มีข้อความโดยตรง ขณะที่ PDF แบบสแกน "
        "ผ่านกระบวนการ OCR [1]"
    )

    result = finalize_grounded_answer_detailed(
        answer,
        [source],
        query_text="PDF แบบ native และ PDF แบบสแกนต่างกันอย่างไรใน Sundae?",
        query_intent=QueryIntent.COMPARISON,
    )

    assert result.answer == answer
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL


def test_detailed_finalization_reports_no_evidence():
    result = finalize_grounded_answer_detailed(
        "Unsupported answer",
        [],
        query_text="What is the revenue?",
        query_intent=QueryIntent.FACT_QA,
    )

    assert result.answer is None
    assert result.strategy is GroundedAnswerStrategy.NO_EVIDENCE


def test_validate_citation_coverage_requires_each_claim_segment_to_be_cited():
    assert validate_citation_coverage(
        "Summary:\n- First fact [1]\n- Second fact [2]",
        2,
    )
    assert not validate_citation_coverage(
        "Summary:\n- First fact [1]\n- Unsupported second fact",
        2,
    )
    assert validate_citation_coverage("First fact. Second fact [1]", 1)


def test_extractive_grounding_rejects_unsupported_facts_and_swapped_sources():
    sources = [
        "Revenue is 10 billion.\n\nGE014 Aesthetics.",
        "Revenue is 20 billion.\n\nGE015 Design.",
    ]

    assert validate_extractively_grounded_claims(
        "Revenue is 10 billion [1]",
        sources,
    )
    assert not validate_extractively_grounded_claims(
        "Revenue is 99 billion [1]",
        sources,
    )
    assert not validate_extractively_grounded_claims(
        "Revenue is 1.23 billion [1]",
        ["Revenue is 12.3 billion."],
    )
    assert not validate_extractively_grounded_claims(
        "permit remote work [1]",
        ["The policy does not permit remote work."],
    )
    assert not validate_extractively_grounded_claims(
        "GE014 Aesthetics [2]\nGE015 Design [1]",
        sources,
    )


def test_extractive_helper_remains_available_but_finalization_does_not_rewrite():
    sources = [
        "Heading\n\nRevenue is 10 billion.\nIt was approved in 2025.",
    ]

    fallback = build_extractive_fallback_answer("What is the revenue?", sources)
    assert fallback is not None
    assert fallback == "- Revenue is 10 billion. [1]"
    assert finalize_grounded_answer(
        "Revenue is 99 billion [1]",
        sources,
        query_text="What is the revenue?",
    ) is None


def test_fact_fallback_drops_incidental_cross_document_overlap():
    sources = [
        "ข้อ 14. โดยปกติห้าม deploy วันศุกร์ ยกเว้นกรณี Critical Hotfix ที่ได้รับอนุมัติ",
        "ข้อ 5. ต้องขออนุมัติจากหัวหน้างานล่วงหน้าอย่างน้อย 1 วันทำการก่อนทำงานจากบ้าน",
        "ข้อ 26. Custom system prompt ไม่ควร override กฎ grounding/refusal",
    ]

    answer = build_extractive_fallback_answer(
        "ห้าม deploy วันศุกร์เสมอไหม หรือมีข้อยกเว้น?",
        sources,
    )

    assert answer == (
        "- ข้อ 14. โดยปกติห้าม deploy วันศุกร์ ยกเว้นกรณี "
        "Critical Hotfix ที่ได้รับอนุมัติ [1]"
    )


def test_numbered_article_units_split_merged_pdf_line_and_keep_identifiers():
    source = (
        "คู่มือ หน้า 3 ข้อ 20. หนึ่งเอกสารเชื่อมกับหลายบอทผ่าน bot_ids "
        "ข้อ 21. ต้องตั้งค่า LINE access token "
        "ข้อ 24. Source citation เชื่อมกับ chunk_id สำหรับตรวจย้อนกลับ"
    )

    units = extract_numbered_article_source_units(source)

    assert units == [
        "ข้อ 20. หนึ่งเอกสารเชื่อมกับหลายบอทผ่าน bot_ids",
        "ข้อ 21. ต้องตั้งค่า LINE access token",
        "ข้อ 24. Source citation เชื่อมกับ chunk_id สำหรับตรวจย้อนกลับ",
    ]
    assert build_extractive_fallback_answer(
        "หนึ่งเอกสารสามารถเชื่อมกับหลายบอทได้หรือไม่?",
        [source],
        max_lines=1,
    ) == "- ข้อ 20. หนึ่งเอกสารเชื่อมกับหลายบอทผ่าน bot_ids [1]"
    assert build_extractive_fallback_answer(
        "chunk_id ใช้เพื่ออะไร?",
        [source],
        max_lines=1,
    ) == (
        "- ข้อ 24. Source citation เชื่อมกับ chunk_id "
        "สำหรับตรวจย้อนกลับ [1]"
    )


def test_outline_finalizer_accepts_article_after_ocr_header_prefix():
    source = (
        "คู่มือผลิตภัณฑ์ Sundae หน้า 4 "
        "ข้อ23. หน้า Inbox ใช้ดูและจัดการบทสนทนา"
    )
    answer = "- ข้อ23. หน้า Inbox ใช้ดูและจัดการบทสนทนา [1]"

    finalized = finalize_grounded_answer_detailed(
        answer,
        [source],
        query_text="เอกสารคู่มือผลิตภัณฑ์ Sundae ครอบคลุมหัวข้ออะไรบ้าง?",
        query_intent=QueryIntent.DOCUMENT_OUTLINE,
        answer_contract=AnswerContract.DIRECT,
    )

    assert finalized.answer == answer
    assert finalized.strategy is GroundedAnswerStrategy.DETERMINISTIC_OUTLINE


def test_fact_fallback_is_bounded_and_filters_document_chrome():
    sources = [
        "Remote work is permitted on Monday.",
        "หน้า 2 ของ 18\n\nลงลายมือชื่อ_พันเอก",
        "Remote work requires manager approval.",
        "Remote work equipment remains company property.",
        "Remote work hours must be recorded every day.",
        "Remote work " + ("contains excessive raw OCR text " * 20),
    ]

    answer = build_extractive_fallback_answer(
        "What are the remote work requirements?",
        sources,
    )

    assert answer is not None
    lines = answer.splitlines()
    assert len(lines) == 1
    assert all(line.startswith("- ") for line in lines)
    assert all(len(CITATION_PATTERN.sub("", line).strip("- ")) <= 280 for line in lines)
    assert "หน้า 2 ของ 18" not in answer
    assert "ลงลายมือชื่อ" not in answer
    assert "excessive raw OCR" not in answer


def test_fact_fallback_rejects_signature_page_and_low_quality_fragments():
    sources = [
        "ลงลายมือชื่อ_พันเอก",
        "Page 4 of 20",
        "and remote work requires approval",
        "Remote work � approval status",
    ]

    assert build_extractive_fallback_answer(
        "remote work approval signature page",
        sources,
    ) is None


def test_direct_fact_fallback_rejects_weak_incidental_overlap():
    assert build_extractive_fallback_answer(
        "ใครเป็นลูกค้ารายใหญ่ที่สุดของบริษัทตอนนี้?",
        ["ข้อ 15. การเข้าถึงระบบ production ต้องทำผ่าน VPN"],
        max_lines=1,
    ) is None


def test_definition_fallback_requires_requested_term_relation_and_value():
    unrelated = "กรรมการต้องกำกับดูแลมิให้บริษัทฝ่าฝืนกฎหมาย"
    definition = (
        'ในข้อบังคับนี้ "บริษัท" หมายถึง บริษัท โทรคมนาคมแห่งชาติ '
        "จำกัด (มหาชน)"
    )

    assert build_extractive_fallback_answer(
        "บริษัท หมายถึงอะไร",
        [unrelated],
    ) is None
    assert build_extractive_fallback_answer(
        "บริษัท หมายถึงอะไร",
        [unrelated, definition],
    ) == f"- {definition} [2]"


def test_fact_fallback_repairs_bounded_ocr_artifacts_and_remains_grounded():
    source = (
        "ข้อ 24. Soนrce ciเtatioท ควรแสดงชื่อเอกสารและเชื่อมกับ "
        "chนทk_id สำหรับตรวจย้อนกลับ"
    )
    answer = build_extractive_fallback_answer(
        "Source citation ควรแสดงข้อมูลอะไร?",
        [source],
        max_lines=1,
    )

    assert answer is not None
    assert "Source citation" in answer
    assert "chunk_id" in answer
    assert validate_extractively_grounded_claims(answer, [source])


def test_fact_model_output_over_limit_fails_closed_without_replacement():
    sources = [
        "Remote work is permitted on Monday.",
        "Remote work requires manager approval.",
        "Remote work equipment remains company property.",
        "Remote work hours must be recorded every day.",
        "Remote work must use company VPN.",
        "Remote work requires reliable internet connection.",
        "Remote work overtime requires prior written manager approval.",
    ]
    over_limit = "\n".join(
        f"- {source} [{index}]"
        for index, source in enumerate(sources, start=1)
    )

    answer = finalize_grounded_answer(
        over_limit,
        sources,
        query_text="What are the remote work requirements?",
    )

    assert answer is None


def test_outline_without_structural_headings_never_dumps_raw_prose():
    sources = [
        "This document describes business operations in one very long paragraph."
    ]

    assert build_extractive_fallback_answer(
        "What are the sections in this document?",
        sources,
    ) is None


def test_document_summary_rejection_never_falls_back_to_structural_outline():
    sources = [
        (
            "ผู้สอบบัญชีมีอำนาจตรวจสอบบัญชี เอกสาร และหลักฐานอันเกี่ยวกับรายได้ "
            "รายจ่าย ตลอดจนทรัพย์สินและหนี้สินของบริษัทได้\n\n"
            "หมวดที่ 1 บททั่วไป\nหมวดที่ 2 การออกหุ้นและการโอนหุ้น"
        ),
        (
            "กรรมการดำเนินการและปฏิบัติงานให้เป็นไปตามมติคณะกรรมการ\n\n"
            "หมวดที่ 3 คณะกรรมการ\nหมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี"
        ),
    ]

    answer = finalize_grounded_answer(
        "เอกสารกล่าวถึงข้อบังคับบริษัท [1]",
        sources,
        query_text="สรุปเอกสารนี้",
    )

    assert answer is None


def test_unstructured_document_summary_rejection_fails_closed():
    sources = [
        "ย่อหน้าเนื้อหาทั่วไปเกี่ยวกับการดำเนินงานของบริษัทที่สมบูรณ์ "
        f"ลำดับ {index}"
        for index in range(1, 8)
    ]

    answer = build_extractive_fallback_answer("สรุปเอกสารนี้", sources)

    assert answer is None


def test_summary_rejection_does_not_render_linked_document_headings():
    sources = [
        "หมวดที่ 1 ข้อมูลทั่วไปของบริษัทแรก",
        "หมวดที่ 1 ข้อมูลทั่วไปของบริษัทที่สอง",
    ]

    answer = build_extractive_fallback_answer("สรุปเอกสารนี้", sources)

    assert answer is None


def test_canonical_topic_first_headings_remain_extractively_grounded():
    sources = [
        "การบัญชี รายงาน และการสอบบัญชี หมวดที่ 5\nข้อ 39 รอบปีบัญชี",
        "การเพิ่มทุนและการลดทุน หมวดที่ 7\nข้อ 44 การเพิ่มทุน",
    ]
    answer = (
        "เอกสารนี้ครอบคลุมหัวข้อหลักดังต่อไปนี้:\n"
        "- หมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี [1]\n"
        "- หมวดที่ 7 การเพิ่มทุนและการลดทุน [2]"
    )

    assert validate_extractively_grounded_claims(answer, sources)


def test_summary_grounding_accepts_only_bounded_verbatim_content_lines():
    sources = [
        "บริษัทให้บริการโทรคมนาคมและบริการดิจิทัล\n"
        "บริษัทมีโครงสร้างพื้นฐานครบวงจร",
        "ข้อบังคับกำหนดโครงสร้างการบริหารและการดำเนินงานของบริษัท",
    ]
    answer = (
        "สรุปสาระสำคัญ:\n"
        "- บริษัทให้บริการโทรคมนาคมและบริการดิจิทัล [1]\n"
        "- ข้อบังคับกำหนดโครงสร้างการบริหารและการดำเนินงานของบริษัท [2]"
    )

    assert validate_summary_grounded_claims(answer, sources)
    assert finalize_grounded_answer(
        answer,
        sources,
        query_text="สรุปเอกสารนี้",
    ) == answer
    assert not validate_summary_grounded_claims(
        "สรุปสาระสำคัญ:\n- บริษัทเป็นผู้นำตลาดโทรคมนาคม [1]",
        sources,
    )
    assert not validate_summary_grounded_claims(
        "สรุปสาระสำคัญ:\n- หมวดที่ 1 บททั่วไป [1]",
        ["หมวดที่ 1 บททั่วไป"],
    )
    assert not validate_summary_grounded_claims(
        "สรุปสาระสำคัญ:\n- หรือ [1]",
        ["กรรมการหรือพนักงาน"],
    )


def test_summary_units_reject_ocr_fragments_and_document_metadata():
    source = (
        "โทรคมนาคมแห่งชาติ) หรือชื่อภาษาอังกฤษว่า National Telecom\n"
        "00 บาท (หนึ่งหมื่นหกพันล้านบาทถ้วน)\n"
        "เลขที่, 11008664006188\n"
        "2566 เวลา 15.06 น.\n"
        "หน้า 14 ของจำนวน 16 หน้า\n"
        "โทรคมนาคมแห่งชาติยังคงสถานะเป็นรัฐวิสาหกิจในสังกัดกระทรวงดิจิทัล"
    )

    assert extract_summary_source_units(source) == [
        "โทรคมนาคมแห่งชาติยังคงสถานะเป็นรัฐวิสาหกิจในสังกัดกระทรวงดิจิทัล"
    ]


def test_malformed_thai_glyph_spacing_is_never_rendered_from_old_chunks():
    corrupt_fact = "บริษัทมีทุนจ ากัดและด าเนินการให้บริการโทรคมนาคม"
    corrupt_outline = "หมวดที่ 1 การรวมส าเร็จ"

    assert extract_summary_source_units(corrupt_fact) == []
    assert build_extractive_fallback_answer(
        "บริษัทมีทุนจำกัดดำเนินการอย่างไร",
        [corrupt_fact],
    ) is None
    assert build_extractive_fallback_answer(
        "What sections are in this document?",
        [corrupt_outline],
    ) is None

    finalization = finalize_grounded_answer_detailed(
        f"- {corrupt_fact} [1]",
        [corrupt_fact],
        query_text="บริษัทดำเนินการอย่างไร",
        query_intent=QueryIntent.FACT_QA,
    )
    assert finalization.answer is None
    assert finalization.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert finalization.repair_trace.attempted is False


def test_strip_citations():
    """Verify citation markers are completely stripped for clean text display."""
    assert strip_citations("Hello [1] and [2] world.") == "Hello and world."
    assert strip_citations("Hello [12] world.") == "Hello world."
    assert strip_citations("No citations.") == "No citations."


def test_clean_invalid_citations():
    """Verify out-of-range citations are cleanly removed from response."""
    # 2 sources available
    assert clean_invalid_citations("Hello [1] and [2] and [3].", 2) == "Hello [1] and [2] and ."
    assert clean_invalid_citations("Hello [3] world.", 2) == "Hello world."
    assert clean_invalid_citations("Hello [1] world.", 2) == "Hello [1] world."
    assert clean_invalid_citations("Hello [0] world.", 2) == "Hello world."
    assert clean_invalid_citations("Hello [1] world.", 0) == "Hello world."


def test_build_citation_footer():
    """Verify the text citation footer is formatted correctly for text channels."""
    names = ["report.pdf", "policy.docx", None]
    pages = [3, None, 12]
    
    expected = (
        "📄 [1] report.pdf หน้า 3\n"
        "📄 [2] policy.docx\n"
        "📄 [3] เอกสาร 3 หน้า 12"
    )
    assert build_citation_footer(names, pages) == expected
    assert build_citation_footer([], []) == ""


def test_grounded_identifier_validation_normalizes_pdf_spacing():
    assert validate_grounded_identifiers(
        "GE014 is Aesthetics and Well-being for Life [1]",
        ["GE 01 4 Aesthetics and Well-being for Life"],
    ) is True


def test_grounded_identifier_validation_rejects_invented_code():
    assert validate_grounded_identifiers(
        "The course is GE015 [1]",
        ["GE014 Aesthetics and Well-being for Life"],
    ) is False


def test_grounded_identifier_validation_does_not_treat_citation_as_support():
    assert validate_grounded_identifiers(
        "Unsupported code GE999 [1]",
        ["General document text"],
    ) is False


def test_grounded_identifier_validation_supports_lowercase_and_thai_codes():
    assert validate_grounded_identifiers(
        "ge014 and ศท.014 describe the same course [1]",
        ["GE 01 4 / ศท. 0 1 4 course description"],
    ) is True
    assert validate_grounded_identifiers(
        "ศท.999 is available",
        ["ศท.014 course description"],
    ) is False


def test_grounded_identifier_must_be_supported_by_the_cited_source():
    sources = ["General introduction", "GE014 course description"]
    assert validate_grounded_identifiers("GE014 is a course [1]", sources) is False
    assert validate_grounded_identifiers("GE014 is a course [2]", sources) is True
    assert validate_grounded_identifiers("GE014 is a course", sources) is False


def test_entity_overview_accepts_source_owned_units_and_disables_generic_fallback():
    source = (
        "บริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) เป็นองค์กรที่จัดตั้งขึ้นจากการควบรวมกิจการระหว่างบริษัท ทีโอที จำกัด (มหาชน) และบริษัท กสท โทรคมนาคม จำกัด (มหาชน)\n\n"
        "บริษัทยังคงสถานะเป็นรัฐวิสาหกิจในสังกัดกระทรวงดิจิทัลเพื่อเศรษฐกิจและสังคม"
    )
    identity = extract_entity_source_units(source)[0]
    answer = f"ข้อมูลที่พบ:\n- {identity} [1]"

    accepted = finalize_grounded_answer_detailed(
        answer,
        [source],
        query_text="บริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) คืออะไร",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.ENTITY_OVERVIEW,
    )
    assert accepted.answer == answer
    assert accepted.strategy is GroundedAnswerStrategy.EVIDENCE_ENTITY_OVERVIEW
    assert accepted.rejection_reason is None

    rejected = finalize_grounded_answer_detailed(
        "- บริษัทนี้เป็นธนาคาร [1]",
        [source],
        query_text="บริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) คืออะไร",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.ENTITY_OVERVIEW,
    )
    assert rejected.answer is None
    assert rejected.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert rejected.rejection_reason == "claim_not_exactly_grounded"


def test_entity_list_accepts_adjacent_source_fields_and_rejects_invented_rows():
    source = (
        "[Table column 2]\nมหาวิทยาลัยตัวอย่าง\n"
        "• ดร.สมชาย ใจดี\nอธิการบดี\n[/Table column 2]"
    )
    answer = "- ดร.สมชาย ใจดี — อธิการบดี [1]"

    assert validate_entity_list_grounded_claims(answer, [source]) is True
    accepted = finalize_grounded_answer_detailed(
        answer,
        [source],
        query_text="อาจารย์จากมหาวิทยาลัยตัวอย่างมีใครบ้าง",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.ENTITY_LIST,
    )
    assert accepted.answer == answer
    assert accepted.strategy is GroundedAnswerStrategy.EVIDENCE_ENTITY_LIST

    rejected = finalize_grounded_answer_detailed(
        "- ดร.ชื่อที่แต่งขึ้น — อธิการบดี [1]",
        [source],
        query_text="อาจารย์จากมหาวิทยาลัยตัวอย่างมีใครบ้าง",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.ENTITY_LIST,
    )
    assert rejected.answer is None
    assert rejected.strategy is GroundedAnswerStrategy.NO_EVIDENCE


def test_entity_units_prefer_semantically_bounded_source_spans_over_line_windows():
    source = (
        "บริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) เป็นองค์กรที่ถูกจัดตั้งขึ้นจากมติคณะรัฐมนตรี "
        "โดยให้ควบรวมกิจการระหว่าง บริษัท ทีโอที จำกัด (มหาชน) และ บริษัท กสท โทรคมนาคม จำกัด (มหาชน)\n"
        "มีทุนจดทะเบียน 16,000,000,000 บาท\n"
        "ทั้งนี้ บมจ. โทรคมนาคมแห่งชาติ ยังคงสถานะเป็นรัฐวิสาหกิจในสังกัดกระทรวงดิจิทัลเพื่อเศรษฐกิจและสังคม (ดศ.)\n"
        "โดยกระทรวงการคลังถือหุ้น 100% ของทุนจดทะเบียน และได้จดทะเบียนเป็นนิติบุคคลตามกฎหมาย\n"
        "ประกอบกิจการโทรคมนาคม และให้บริการทางด้านโทรคมนาคมทุกลักษณะ ทุกประเภท\n"
        "รวมถึงกิจการที่ต่อเนื่องหรือใกล้เคียงกัน"
    )

    units = extract_entity_source_units(source)

    assert units[0].endswith("บริษัท กสท โทรคมนาคม จำกัด (มหาชน)")
    assert units[1].endswith("(ดศ.)")
    assert units[2].endswith("ทุกประเภท")


def test_phase1_natural_thai_synthesis_and_latin_tokens_accepted():
    source = "นักศึกษาต้องมีเกรดเฉลี่ยไม่ต่ำกว่า 2.00 จึงจะมีสิทธิ์ยื่นขอสำเร็จการศึกษา"
    # Natural Thai synthesis with conversational connector and polite particle
    natural_claim = "สำหรับเกณฑ์ผลการเรียน นักศึกษาจะต้องรักษาระดับเกรดเฉลี่ยสะสมไม่ต่ำกว่า 2.00 นะคะ"
    assert validate_synthesized_claim_support(natural_claim, [source])

    # Latin borrowing in claim that was not in source (e.g. GPA)
    latin_claim = "นักศึกษาต้องมี GPA เกรดเฉลี่ยไม่ต่ำกว่า 2.00"
    assert validate_synthesized_claim_support(latin_claim, [source])


def test_phase1_hallucinated_numbers_and_identifiers_strictly_rejected():
    source = "นักศึกษาต้องลงทะเบียนวิชา CS101 และตอบรับสิทธิ์ภายใน 14 วัน"

    # Exact factual match passes
    valid_claim = "ต้องลงทะเบียนวิชา CS101 และตอบรับภายใน 14 วัน"
    assert validate_synthesized_claim_support(valid_claim, [source])

    # Hallucinated number (30 days instead of 14 days) MUST FAIL
    hallucinated_number = "ต้องลงทะเบียนวิชา CS101 และตอบรับภายใน 30 วัน"
    assert not validate_synthesized_claim_support(hallucinated_number, [source])

    # Hallucinated course identifier (CS999 instead of CS101) MUST FAIL
    hallucinated_id = "ต้องลงทะเบียนวิชา CS999 และตอบรับภายใน 14 วัน"
    assert not validate_synthesized_claim_support(hallucinated_id, [source])


def test_phase1_structural_summary_accepts_faithful_paraphrase():
    source = (
        "หมวดที่ 6 คณะกรรมการ\n"
        "ข้อ 23. ให้บริษัทมีคณะกรรมการไม่น้อยกว่า 5 คน\n"
        "ข้อ 24. กรรมการต้องเป็นผู้มีคุณสมบัติตามที่กฎหมายกำหนด"
    )
    faithful_summary = (
        "สรุปสาระสำคัญ:\n"
        "- หมวดที่ 6 กำหนดให้คณะกรรมการของบริษัทต้องมีจำนวนอย่างน้อย 5 คน [1]\n"
        "- คณะกรรมการจะต้องมีคุณสมบัติครบถ้วนตามกฎหมาย [1]"
    )
    assert validate_structural_summary_grounded_claims(
        faithful_summary,
        [source],
        query_text="สรุปหมวดที่ 6",
    )

    hallucinated_summary = (
        "สรุปสาระสำคัญ:\n"
        "- หมวดที่ 6 กำหนดให้คณะกรรมการของบริษัทต้องมีจำนวนอย่างน้อย 10 คน [1]"
    )
    assert not validate_structural_summary_grounded_claims(
        hallucinated_summary,
        [source],
        query_text="สรุปหมวดที่ 6",
    )


def test_phase1_inverted_prohibition_strictly_rejected():
    source = "ห้ามส่งเสียงดังในห้องอ่านหนังสือ"

    # Inverted claim converting prohibition to capability/permission MUST FAIL 100%
    inverted_claim = "สามารถส่งเสียงดังได้"
    assert not validate_synthesized_claim_support(inverted_claim, [source])

    # Preserved prohibition with polite particle MUST PASS
    preserved_claim = "ห้ามส่งเสียงดังในห้องอ่านหนังสือนะคะ"
    assert validate_synthesized_claim_support(preserved_claim, [source])

    # Unsupported negation introduced where source had none MUST FAIL 100%
    positive_source = "พนักงานทุกคนต้องเข้าปฏิบัติงานตรงเวลา"
    unsupported_negation = "พนักงานไม่ต้องเข้าปฏิบัติงานตรงเวลา"
    assert not validate_synthesized_claim_support(unsupported_negation, [positive_source])

    # Formal Thai regulatory prohibition (มิให้) inverted to permission MUST FAIL 100%
    formal_source = "มิให้เปิดเผยข้อมูลความลับแก่บุคคลภายนอก"
    formal_inverted = "สามารถเปิดเผยข้อมูลความลับแก่บุคคลภายนอกได้"
    assert not validate_synthesized_claim_support(formal_inverted, [formal_source])

