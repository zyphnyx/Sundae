from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services.citation_utils import GroundedAnswerStrategy
from app.services.grounded_answer import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    SOURCE_QUALITY_DEGRADED_MESSAGE,
    SOURCE_QUALITY_WARNING,
    STRUCTURAL_GENERATION_FAILED_MESSAGE,
    STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE,
    execute_grounded_turn,
    finalize_generated_answer,
)
from app.services.llm_generator import NO_EVIDENCE_MESSAGE
from app.services.locator_navigation import (
    StructuralNavigationResult,
    StructuralNavigationStatus,
)
from app.services.locator_resolver import resolve_locator_plan_against_parents
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import TransformedQuery
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import StructuralReasonCode
from app.utils.query_intent import AnswerContract


def _planned(
    query: str = "บริษัทมีทุนจดทะเบียนเท่าไร",
    *,
    source_text: str = "บริษัทมีทุนจดทะเบียน 100 บาท",
) -> PlannedRetrieval:
    plan = build_query_plan(query)
    transformed = TransformedQuery(
        original_query=query,
        canonical_query=query,
        lexical_query=query,
        keywords=[],
        used_llm=False,
        transform_reason="test",
    )
    parent = RetrievedParentChunk(
        id="parent-1",
        document_id="document-1",
        document_name="fixture.pdf",
        chunk_index=0,
        text=source_text,
        page_start=1,
        page_end=1,
        best_child_similarity=0.9,
    )
    return PlannedRetrieval(
        plan=plan,
        transformed_query=transformed,
        query_embedding=[0.1],
        rag_result=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[source_text],
            decision="reranked",
            retrieval_count=1,
            evidence_count=1,
        ),
    )


def test_finalize_generated_answer_preserves_validated_evidence_and_metadata():
    planned = _planned()

    result = finalize_generated_answer(
        "- บริษัทมีทุนจดทะเบียน 100 บาท [1]",
        planned,
    )

    assert result.answer == "- บริษัทมีทุนจดทะเบียน 100 บาท [1]"
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert [parent.id for parent in result.parent_chunks] == ["parent-1"]
    assert result.rejection_reason is None


def test_finalize_generated_answer_fails_closed_and_clears_unused_sources():
    planned = _planned(
        "บริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) คืออะไร",
        source_text="บริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) เป็นรัฐวิสาหกิจ",
    )

    result = finalize_generated_answer("คำตอบที่ไม่มีหลักฐาน", planned)

    assert result.answer == NO_EVIDENCE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert result.parent_chunks == ()
    assert result.rejection_reason == "missing_or_invalid_citation"


def test_grounded_but_irrelevant_fact_answer_returns_insufficient_evidence():
    planned = _planned(
        "กรรมการของบริษัทต้องมีสัญชาติอะไร",
        source_text="กรรมการต้องปฏิบัติหน้าที่ตามกฎหมายและข้อบังคับของบริษัท",
    )

    result = finalize_generated_answer(
        "- กรรมการต้องปฏิบัติหน้าที่ตามกฎหมายและข้อบังคับของบริษัท [1]",
        planned,
    )

    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
    assert result.parent_chunks == ()
    assert result.rejection_reason == "query_not_satisfied"
    assert result.acceptance is not None
    assert result.acceptance.query_satisfied is False


def test_degraded_structural_summary_returns_quality_status_not_not_found():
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
    planned = _planned("สรุปหมวดที่ 8", source_text=source)
    structural_parent = replace(
        planned.rag_result.parent_chunks[0],
        structurally_required=True,
        structural_group_ids=("scope-8",),
        structural_scope_id="scope-8",
        structural_slice_id="slice-8",
    )
    planned = replace(
        planned,
        rag_result=replace(
            planned.rag_result,
            parent_chunks=[structural_parent],
        ),
    )

    result = finalize_generated_answer(
        "สรุปสาระสำคัญ:\n- บริษัก โกรกบนาคมแห่อชาติ จำกัด Nationel Telecom [1]",
        planned,
    )

    assert result.answer == SOURCE_QUALITY_DEGRADED_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED
    assert result.answer != NO_EVIDENCE_MESSAGE
    assert result.parent_chunks == ()
    assert result.acceptance is not None
    assert result.acceptance.source_quality.value == "degraded"


def test_degraded_literal_extract_preserves_source_with_visible_warning():
    source = "\n".join(
        [
            "ข้อ 54. ตราประทับของบริษัทเป็นดังนี้",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "Ref:11008664006188",
        ]
    )
    planned = _planned("ข้อ 54 เขียนว่าอย่างไร", source_text=source)

    result = finalize_generated_answer("- ข้อ 54. ตราประทับของบริษัทเป็นดังนี้ [1]", planned)

    assert result.answer.startswith(SOURCE_QUALITY_WARNING)
    assert "ข้อ 54. ตราประทับของบริษัทเป็นดังนี้" in result.answer
    assert result.answer.endswith("[1]")
    assert result.strategy is GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED
    assert result.parent_chunks


def test_section_summary_finalization_preserves_validated_model_answer():
    source = (
        "หมวดที่ 2 การออกหุ้น\n"
        "ข้อ 4. หุ้นของบริษัทเป็นหุ้นสามัญ\n"
        "ข้อ 5. นายทะเบียนหุ้นต้องจัดทำทะเบียนผู้ถือหุ้น\n"
        "ข้อ 6. ผู้ถือหุ้นมีสิทธิโอนหุ้น\n"
        "ข้อ 7. การโอนต้องลงลายมือชื่อโดยผู้โอน\n"
        "ข้อ 8. ผู้รับโอนต้องลงลายมือชื่อรับรอง\n"
        "ข้อ 9. บริษัทอาจปฏิเสธการโอน\n"
        "ข้อ 10. การโอนมีผลเมื่อจดทะเบียน\n"
        "ข้อ 11. บริษัทออกใบหุ้นได้\n"
        "ข้อ 12. ใบหุ้นต้องเป็นไปตามกฎหมาย"
    )
    planned = _planned("สรุปหมวดที่ 2", source_text=source)

    result = finalize_generated_answer(
        "- ข้อ 12. ใบหุ้นต้องเป็นไปตามกฎหมาย [1]",
        planned,
    )

    assert result.answer == "- ข้อ 12. ใบหุ้นต้องเป็นไปตามกฎหมาย [1]"
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert [parent.id for parent in result.parent_chunks] == ["parent-1"]
    assert result.rejection_reason is None


def test_proven_structure_generation_failure_is_not_reported_as_not_found():
    planned = replace(
        _planned("สรุปหมวดที่ 3", source_text="หมวดที่ 3\nข้อ 13 เนื้อหา"),
        structural_navigation=StructuralNavigationResult(
            status=StructuralNavigationStatus.SUFFICIENT,
            reason_code=StructuralReasonCode.STRUCTURE_FOUND,
            generation_strategy="single_pass",
        ),
    )

    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)

    assert result.answer == STRUCTURAL_GENERATION_FAILED_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.STRUCTURE_STATUS
    assert result.rejection_reason == "GENERATION_VALIDATION_FAILED"
    assert result.parent_chunks == ()


def test_proven_anchor_with_incomplete_boundary_reports_boundary_status():
    planned = replace(
        _planned("สรุปหมวดที่ 3", source_text="หมวดที่ 3\nข้อ 13 เนื้อหา"),
        structural_navigation=StructuralNavigationResult(
            status=StructuralNavigationStatus.BOUNDARY_NOT_FOUND,
            reason_code=StructuralReasonCode.STRUCTURE_BOUNDARY_INCOMPLETE,
            generation_strategy="not_available",
        ),
    )

    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)

    assert result.answer == STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.STRUCTURE_STATUS
    assert result.rejection_reason == "STRUCTURE_BOUNDARY_INCOMPLETE"


@pytest.mark.asyncio
async def test_execute_grounded_turn_runs_the_canonical_path_once():
    planned = _planned()
    planner = AsyncMock(return_value=planned)
    generator = AsyncMock(return_value="- บริษัทมีทุนจดทะเบียน 100 บาท [1]")

    result = await execute_grounded_turn(
        user_query=planned.plan.original_query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=planner,
        generate_response_fn=generator,
    )

    planner.assert_awaited_once()
    generator.assert_awaited_once_with(
        user_query=planned.plan.standalone_query,
        retrieved_contexts=planned.rag_result.surviving_texts,
        retrieved_sources=planned.rag_result.parent_chunks,
        system_prompt=None,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=planned.plan.answer_spec,
    )
    assert result.answer_strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert result.answer_rejection_reason is None
    assert result.timings.total_seconds >= 0


@pytest.mark.asyncio
async def test_execute_grounded_turn_exposes_query_and_retrieval_diagnostics():
    planned = _planned()
    result = await execute_grounded_turn(
        user_query=planned.plan.original_query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=AsyncMock(return_value=planned),
        generate_response_fn=AsyncMock(return_value=NO_EVIDENCE_MESSAGE),
    )

    assert result.planned.plan.intent.value == "FACT_QA"
    assert result.planned.transformed_query.transform_reason == "test"
    assert result.planned.rag_result.decision == "reranked"
    assert result.answer == NO_EVIDENCE_MESSAGE
    assert result.parent_chunks == ()


@pytest.mark.asyncio
async def test_clarification_contract_is_finalized_without_sources():
    query = "ขั้นตอนอนุมัติทำยังไง?"
    planned = _planned(query, source_text="ข้อความที่ไม่ควรถูกใช้")
    planned = PlannedRetrieval(
        plan=planned.plan,
        transformed_query=planned.transformed_query,
        query_embedding=[],
        rag_result=RerankedResult(
            parent_chunks=[],
            surviving_texts=[],
            decision="clarification_required",
            retrieval_count=0,
            evidence_count=0,
        ),
    )

    generator = AsyncMock(return_value="ข้อความจากโมเดลที่ต้องถูกทิ้ง")
    result = await execute_grounded_turn(
        user_query=query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=AsyncMock(return_value=planned),
        generate_response_fn=generator,
    )

    assert "กรุณาระบุ" in result.answer
    assert result.parent_chunks == ()
    assert (
        result.answer_strategy
        is GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION
    )
    assert result.answer_rejection_reason is None
    generator.assert_not_awaited()


def _ambiguous_planned(
    query: str,
    candidates: list[RetrievedParentChunk],
) -> PlannedRetrieval:
    planned = _planned(query)
    locator_plan = resolve_locator_plan_against_parents(
        planned.plan.locator_plan,
        candidates,
    )
    plan = replace(
        planned.plan,
        locator_plan=locator_plan,
        effective_classification=replace(
            planned.plan.effective_classification,
            answer_contract=AnswerContract.CLARIFY,
        ),
    )
    return replace(
        planned,
        plan=plan,
        locator_plan=locator_plan,
        query_embedding=[],
        rag_result=RerankedResult(
            parent_chunks=[],
            surviving_texts=[],
            decision="locator_ambiguous",
            retrieval_count=0,
            evidence_count=0,
        ),
    )


@pytest.mark.asyncio
async def test_ambiguous_locator_clarification_uses_only_actual_candidates():
    query = "สรุปข้อกำหนดที่ 2"
    candidates = [
        replace(
            _planned().rag_result.parent_chunks[0],
            id="article-2",
            ingestion_run_id="run-1",
            text="ข้อ 2 นิยามคำศัพท์",
        ),
        replace(
            _planned().rag_result.parent_chunks[0],
            id="section-2",
            ingestion_run_id="run-1",
            chunk_index=4,
            text="หมวดที่ 2 การออกหุ้น",
        ),
    ]
    planned = _ambiguous_planned(query, candidates)
    generator = AsyncMock()

    result = await execute_grounded_turn(
        user_query=query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=AsyncMock(return_value=planned),
        generate_response_fn=generator,
    )

    assert "ข้อ 2 นิยามคำศัพท์" in result.answer
    assert "หมวดที่ 2 การออกหุ้น" in result.answer
    assert "ข้อ 3" not in result.answer
    assert result.answer.endswith("ครับ?")
    generator.assert_not_awaited()


@pytest.mark.asyncio
async def test_multi_document_ambiguity_names_actual_documents():
    query = "สรุปข้อกำหนดที่ 2"
    base_parent = _planned().rag_result.parent_chunks[0]
    candidates = [
        replace(
            base_parent,
            id="policy-a-section-2",
            document_id="doc-a",
            document_name="policy-a.pdf",
            ingestion_run_id="run-a",
            text="หมวดที่ 2 สิทธิผู้ใช้",
        ),
        replace(
            base_parent,
            id="policy-b-section-2",
            document_id="doc-b",
            document_name="policy-b.pdf",
            ingestion_run_id="run-b",
            text="หมวดที่ 2 การอนุมัติ",
        ),
    ]
    planned = _ambiguous_planned(query, candidates)

    result = await execute_grounded_turn(
        user_query=query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=AsyncMock(return_value=planned),
        generate_response_fn=AsyncMock(),
    )

    assert "หมวดที่ 2 สิทธิผู้ใช้ ในไฟล์ policy-a.pdf" in result.answer
    assert "หมวดที่ 2 การอนุมัติ ในไฟล์ policy-b.pdf" in result.answer
