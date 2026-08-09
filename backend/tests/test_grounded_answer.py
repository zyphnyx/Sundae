from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from app.services.citation_utils import GroundedAnswerStrategy
from app.services.grounded_answer import (
    execute_grounded_turn,
    finalize_generated_answer,
)
from app.services.llm_generator import NO_EVIDENCE_MESSAGE
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import TransformedQuery
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk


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
        system_prompt=None,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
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

    result = await execute_grounded_turn(
        user_query=query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=AsyncMock(return_value=planned),
        generate_response_fn=AsyncMock(return_value="ข้อความจากโมเดลที่ต้องถูกทิ้ง"),
    )

    assert "กรุณาระบุ" in result.answer
    assert result.parent_chunks == ()
    assert (
        result.answer_strategy
        is GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION
    )
    assert result.answer_rejection_reason is None
