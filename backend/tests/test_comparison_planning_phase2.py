from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.answer_spec import build_answer_spec
from app.services.query_orchestrator import plan_and_retrieve
from app.services.rag_pipeline import RerankedResult, retrieve_and_rerank
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import (
    ComparisonPlanStatus,
    ComparisonRelation,
    QueryIntent,
    classify_query,
)


def _parent(
    parent_id: str,
    document_id: str,
    text: str,
) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        document_id=document_id,
        document_name=f"{document_id}.pdf",
        text=text,
        best_child_similarity=0.82,
        best_vector_similarity=0.82,
        best_hybrid_score=0.82,
    )


@pytest.mark.parametrize(
    ("query", "terms", "relation"),
    [
        (
            "ขั้นตอนการยื่นคำขอกับขั้นตอนการอนุมัติต่างกันอย่างไร?",
            ("ขั้นตอนการยื่นคำขอ", "ขั้นตอนการอนุมัติ"),
            ComparisonRelation.DIFFERENCE,
        ),
        ("A กับ B ต่างกันอย่างไร", ("A", "B"), ComparisonRelation.DIFFERENCE),
        ("A และ B แตกต่างกันอย่างไร", ("A", "B"), ComparisonRelation.DIFFERENCE),
        ("เปรียบเทียบ A กับ B", ("A", "B"), ComparisonRelation.GENERAL),
        ("เปรียบเทียบ A และ B", ("A", "B"), ComparisonRelation.GENERAL),
        ("A ต่างจาก B อย่างไร", ("A", "B"), ComparisonRelation.DIFFERENCE),
        ("A เทียบกับ B เป็นอย่างไร", ("A", "B"), ComparisonRelation.GENERAL),
        (
            "ระหว่าง A กับ B ต่างกันตรงไหน",
            ("A", "B"),
            ComparisonRelation.DIFFERENCE,
        ),
        ("A vs B", ("A", "B"), ComparisonRelation.GENERAL),
        (
            "ข้อแตกต่างระหว่าง A กับ B",
            ("A", "B"),
            ComparisonRelation.DIFFERENCE,
        ),
        ("Compare A and B", ("A", "B"), ComparisonRelation.GENERAL),
        ("Compare A with B", ("A", "B"), ComparisonRelation.GENERAL),
        (
            "What is the difference between A and B?",
            ("A", "B"),
            ComparisonRelation.DIFFERENCE,
        ),
        (
            "How does A differ from B?",
            ("A", "B"),
            ComparisonRelation.DIFFERENCE,
        ),
        (
            "Differences between A and B",
            ("A", "B"),
            ComparisonRelation.DIFFERENCE,
        ),
        (
            "ระหว่าง A กับ B มีข้อดีข้อเสียอะไรบ้าง",
            ("A", "B"),
            ComparisonRelation.PROS_CONS,
        ),
        (
            "ระหว่าง A กับ B เหมือนกันอย่างไร",
            ("A", "B"),
            ComparisonRelation.SIMILARITY,
        ),
        (
            "Which is better, A or B?",
            ("A", "B"),
            ComparisonRelation.WHICH_IS_MORE,
        ),
        (
            "Compare A and B: pros and cons",
            ("A", "B"),
            ComparisonRelation.PROS_CONS,
        ),
    ],
)
def test_phase2_comparison_forms_build_first_class_operands(
    query: str,
    terms: tuple[str, str],
    relation: ComparisonRelation,
):
    classification = classify_query(query)

    assert classification.intent is QueryIntent.COMPARISON
    assert classification.comparison_terms == terms
    assert classification.comparison_plan is not None
    assert classification.comparison_plan.status is ComparisonPlanStatus.VALID
    assert classification.comparison_plan.relation is relation
    assert classification.comparison_plan.terms == terms


@pytest.mark.parametrize(
    "query",
    [
        "สองแบบนี้ต่างกันยังไง?",
        "เทียบกับของเดิมต่างกันยังไง?",
        "เปรียบเทียบ A กับ",
    ],
)
def test_phase2_comparison_requires_explicit_binary_referents(query: str):
    classification = classify_query(query)

    assert classification.intent is QueryIntent.COMPARISON
    assert classification.comparison_terms is None
    assert classification.comparison_plan is not None
    assert classification.comparison_plan.status is ComparisonPlanStatus.MISSING_OPERANDS


def test_phase2_comparison_supports_three_explicit_operands_without_dropping_one():
    classification = classify_query("เปรียบเทียบ A กับ B กับ C ต่างกันอย่างไร")

    assert classification.intent is QueryIntent.COMPARISON
    assert classification.comparison_terms == ("A", "B", "C")
    assert classification.comparison_plan is not None
    assert (
        classification.comparison_plan.status
        is ComparisonPlanStatus.VALID
    )


def test_phase2_comparison_rejects_four_operands_without_dropping_the_fourth():
    classification = classify_query("เปรียบเทียบ A กับ B กับ C กับ D")

    assert classification.intent is QueryIntent.COMPARISON
    assert classification.comparison_terms is None
    assert classification.comparison_plan is not None
    assert (
        classification.comparison_plan.status
        is ComparisonPlanStatus.UNSUPPORTED_OPERAND_COUNT
    )


def test_phase2_conjunction_without_comparison_relation_stays_fact_qa():
    classification = classify_query("A และ B มีขั้นตอนอะไรบ้าง?")

    assert classification.intent is QueryIntent.FACT_QA
    assert classification.comparison_plan is None


def test_phase2_comparison_rejects_duplicate_operands():
    classification = classify_query("A vs A")

    assert classification.intent is QueryIntent.COMPARISON
    assert classification.comparison_terms is None
    assert classification.comparison_plan is not None
    assert classification.comparison_plan.status is ComparisonPlanStatus.DUPLICATE_OPERANDS


def test_phase2_grounding_accepts_safe_thai_word_boundaries_without_fuzzy_match():
    from app.services.rag_pipeline import _contains_comparison_operand

    source = "ขั้นตอนคือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แล้วส่งให้หัวหน้างานอนุมัติ"

    assert _contains_comparison_operand(source, "ขั้นตอนการเบิกค่าใช้จ่าย") is True
    assert _contains_comparison_operand(source, "ขั้นตอนการอนุมัติ") is False


def test_phase2_comparison_spec_keeps_empty_requested_fields_separate_from_operands():
    classification = classify_query("เปรียบเทียบ Alpha กับ Beta")
    spec = build_answer_spec("เปรียบเทียบ Alpha กับ Beta", classification)

    assert spec.operation == "compare"
    assert spec.requested_fields == ()
    assert classification.comparison_plan is not None
    assert classification.comparison_plan.terms == ("Alpha", "Beta")


@pytest.mark.asyncio
async def test_phase2_same_parent_covers_both_operands_and_is_deduplicated():
    shared = _parent(
        "shared-parent",
        "doc-shared",
        "Alpha process differs from Beta process: Alpha requires one approval; Beta requires two.",
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(return_value=[[0.1], [0.2]])

    async def search_side(**kwargs):
        return [shared]

    with patch(
        "app.services.rag_pipeline.get_embedding_service",
        return_value=embedder,
    ), patch(
        "app.services.rag_pipeline.search_parent_chunks_hybrid",
        new_callable=AsyncMock,
        side_effect=search_side,
    ):
        result = await retrieve_and_rerank(
            query_text="Compare Alpha process with Beta process",
            query_embedding=[],
            organization_id="org-test",
            bot_id="bot-test",
            query_intent=QueryIntent.COMPARISON,
            comparison_plan=classify_query(
                "Compare Alpha process with Beta process"
            ).comparison_plan,
        )

    assert result.decision == "comparison_balanced"
    assert [parent.id for parent in result.parent_chunks] == [shared.id]
    assert result.comparison_trace is not None
    trace = result.comparison_trace.to_dict()
    assert trace["operand_coverage"] == [True, True]
    assert trace["same_parent_evidence"] is True
    assert trace["different_parent_evidence"] is False
    assert trace["merged_evidence_ids"] == [shared.id]
    assert trace["operand_queries"] == ["Alpha process", "Beta process"]


@pytest.mark.asyncio
async def test_phase2_different_parents_and_documents_preserve_operand_provenance():
    left = _parent("left-parent", "doc-left", "Alpha process requires a signed form.")
    right = _parent("right-parent", "doc-right", "Beta process requires a manager review.")
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(return_value=[[0.1], [0.2]])

    async def search_side(**kwargs):
        return [left] if kwargs["query_text"] == "Alpha process" else [right]

    with patch(
        "app.services.rag_pipeline.get_embedding_service",
        return_value=embedder,
    ), patch(
        "app.services.rag_pipeline.search_parent_chunks_hybrid",
        new_callable=AsyncMock,
        side_effect=search_side,
    ):
        result = await retrieve_and_rerank(
            query_text="Alpha process vs Beta process",
            query_embedding=[],
            organization_id="org-test",
            bot_id="bot-test",
            query_intent=QueryIntent.COMPARISON,
            comparison_terms=("Alpha process", "Beta process"),
        )

    assert {parent.id for parent in result.parent_chunks} == {left.id, right.id}
    assert result.comparison_trace is not None
    trace = result.comparison_trace.to_dict()
    assert trace["operand_coverage"] == [True, True]
    assert trace["same_parent_evidence"] is False
    assert trace["different_parent_evidence"] is True
    assert trace["document_ids"] == ["doc-left", "doc-right"]
    assert trace["merged_evidence_ids"] == [left.id, right.id]


@pytest.mark.asyncio
async def test_phase2_missing_operand_blocks_full_comparison_and_records_partial_coverage():
    left = _parent("left-parent", "doc-left", "Alpha process requires a signed form.")
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(return_value=[[0.1], [0.2]])

    async def search_side(**kwargs):
        return [left] if kwargs["query_text"] == "Alpha process" else []

    with patch(
        "app.services.rag_pipeline.get_embedding_service",
        return_value=embedder,
    ), patch(
        "app.services.rag_pipeline.search_parent_chunks_hybrid",
        new_callable=AsyncMock,
        side_effect=search_side,
    ):
        result = await retrieve_and_rerank(
            query_text="Alpha process vs Beta process",
            query_embedding=[],
            organization_id="org-test",
            bot_id="bot-test",
            query_intent=QueryIntent.COMPARISON,
            comparison_terms=("Alpha process", "Beta process"),
        )

    assert result.decision == "comparison_operand_not_grounded"
    assert result.parent_chunks == []
    assert result.comparison_trace is not None
    assert result.comparison_trace.to_dict()["operand_coverage"] == [True, False]


@pytest.mark.asyncio
async def test_phase2_invalid_plan_reaches_retrieval_seam_without_primary_embedding():
    transform = AsyncMock()
    embedder = MagicMock()
    embedder.embed_query = AsyncMock()
    retrieve = AsyncMock(
        return_value=RerankedResult(parent_chunks=[], surviving_texts=[])
    )

    result = await plan_and_retrieve(
        user_query="สองแบบนี้ต่างกันยังไง?",
        organization_id="org-test",
        bot_id="bot-test",
        transform_fn=transform,
        embedding_service_factory=lambda: embedder,
        retrieve_fn=retrieve,
    )

    assert result.plan.comparison_plan is not None
    assert result.plan.comparison_plan.status is ComparisonPlanStatus.MISSING_OPERANDS
    transform.assert_not_awaited()
    embedder.embed_query.assert_not_awaited()
    assert retrieve.await_count == 1
    assert retrieve.call_args.kwargs["comparison_plan"].status is ComparisonPlanStatus.MISSING_OPERANDS
