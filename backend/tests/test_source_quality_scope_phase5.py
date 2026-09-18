from app.services.answer_spec import build_answer_spec
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    finalize_grounded_answer_detailed,
)
from app.services.grounded_answer import SOURCE_QUALITY_WARNING, finalize_generated_answer
from app.services.vector_search import MatchedChildChunk, RetrievedParentChunk
from app.utils.query_intent import QueryIntent, classify_query
from types import SimpleNamespace


def _parent(*, text: str, child_texts: list[str]) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id="parent-1",
        document_id="document-1",
        document_name="fixture.pdf",
        chunk_index=0,
        text=text,
        page_start=1,
        page_end=4,
        matched_children=[
            MatchedChildChunk(
                id=f"child-{index}",
                parent_id="parent-1",
                document_id="document-1",
                chunk_index=index,
                text=child_text,
                page_start=1,
                page_end=1,
            )
            for index, child_text in enumerate(child_texts)
        ],
    )


def test_clean_matched_child_is_not_downgraded_by_unrelated_parent_corruption() -> None:
    query = "What is the policy?"
    source = "The policy is active.\nCode of Coกdนct\nNom่กลบกg Committeอ"
    metadata = [_parent(text=source, child_texts=["The policy is active."])]
    result = finalize_grounded_answer_detailed(
        "- The policy is active. [1]",
        [source],
        source_metadata=metadata,
        query_text=query,
        query_intent=QueryIntent.FACT_QA,
        answer_spec=build_answer_spec(query, classify_query(query)),
    )
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL


def test_parent_corruption_outside_retained_edge_does_not_degrade_answer() -> None:
    query = "What is the policy?"
    source = "The policy is active.\nCode of Coกdนct\nNom่กลบกg Committeอ"
    metadata = [_parent(text=source, child_texts=[source])]
    result = finalize_grounded_answer_detailed(
        "- The policy is active. [1]",
        [source],
        source_metadata=metadata,
        query_text=query,
        query_intent=QueryIntent.FACT_QA,
        answer_spec=build_answer_spec(query, classify_query(query)),
    )
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL


def test_missing_child_provenance_does_not_downgrade_retained_edge() -> None:
    query = "What is the policy?"
    source = "The policy is active.\nCode of Coกdนct\nNom่กลบกg Committeอ"
    metadata = [_parent(text=source, child_texts=[])]
    result = finalize_grounded_answer_detailed(
        "- The policy is active. [1]",
        [source],
        source_metadata=metadata,
        query_text=query,
        query_intent=QueryIntent.FACT_QA,
        answer_spec=build_answer_spec(query, classify_query(query)),
    )
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL


def test_degraded_retained_edge_preserves_substantive_answer_with_warning() -> None:
    query = "What is the policy?"
    source = "The policy is aกctive under Coกd review."
    metadata = [_parent(text=source, child_texts=[source])]
    plan = SimpleNamespace(
        plan=SimpleNamespace(
            standalone_query=query,
            answer_contract=None,
            answer_spec=build_answer_spec(query, classify_query(query)),
            evidence_slot_plan=None,
            effective_intent=QueryIntent.FACT_QA,
        ),
        rag_result=SimpleNamespace(
            parent_chunks=metadata,
            surviving_texts=[source],
            comparison_trace=None,
        ),
        structural_navigation=None,
    )

    result = finalize_generated_answer(
        "- The policy is aกctive under Coกd review. [1]",
        plan,
    )

    assert result.strategy is GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED
    assert result.answer.startswith(SOURCE_QUALITY_WARNING)
    assert "The policy is aกctive under Coกd review." in result.answer
    assert result.acceptance is not None
    assert result.acceptance.status.value == "degraded"
