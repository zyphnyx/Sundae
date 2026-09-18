"""Generic correctness guards for grounding, citations, and finalization."""

from __future__ import annotations

import pytest

from app.services.answer_acceptance import (
    AnswerAcceptanceStatus,
    SourceQuality,
    assess_answer_acceptance,
    assess_source_quality,
    extract_query_focus_phrases,
)
from app.services.answer_spec import build_answer_spec
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    finalize_grounded_answer_detailed,
    validate_extractively_grounded_claims,
    validate_ordinary_semantic_grounded_claims,
)
from app.utils.query_intent import QueryIntent, classify_query


def test_standalone_page_markers_do_not_degrade_readable_evidence() -> None:
    assessment = assess_source_quality(
        ["Page 1\nReadable policy text.", "หน้า 2\nAnother readable fact."]
    )

    assert assessment.quality is SourceQuality.ACCEPTABLE


def test_compound_quantitative_questions_require_each_requested_operand() -> None:
    query = "บริการจัดส่งใช้เวลากี่วัน และต้องสั่งซื้อล่วงหน้ากี่วัน"
    source = "บริการจัดส่งใช้เวลา 2 วัน และต้องสั่งซื้อล่วงหน้า 1 วัน"
    answer = f"{source} [1]"

    assert extract_query_focus_phrases(query) == (
        "บริการจัดส่ง",
        "ต้องสั่งซื้อล่วงหน้า",
    )
    result = assess_answer_acceptance(
        query_text=query,
        answer=answer,
        source_texts=[source],
        grounded=True,
        citation_valid=True,
        scope_covered=True,
        intent=QueryIntent.FACT_QA,
        answer_spec=build_answer_spec(query, classify_query(query)),
    )
    assert result.status is AnswerAcceptanceStatus.PASS

    incomplete = assess_answer_acceptance(
        query_text=query,
        answer="บริการจัดส่งใช้เวลา 2 วัน [1]",
        source_texts=[source],
        grounded=True,
        citation_valid=True,
        scope_covered=True,
        intent=QueryIntent.FACT_QA,
        answer_spec=build_answer_spec(query, classify_query(query)),
    )
    assert incomplete.query_satisfied is False
    assert incomplete.failure_reason == "query_not_satisfied"


def test_ordinary_semantic_contract_allows_bounded_inflection() -> None:
    query = "What is this course about?"
    source = (
        "This course provides an introduction to basic safety concepts for daily work. "
        "It focuses on applying safety practices in operations."
    )
    answer = (
        "This course provides an introduction to basic safety concepts for daily work, "
        "focusing on applying safety practices in operations. [1]"
    )

    spec = build_answer_spec(query, classify_query(query))
    assert spec.operation == "explain"
    assert validate_ordinary_semantic_grounded_claims(answer, [source])

    finalized = finalize_grounded_answer_detailed(
        answer,
        [source],
        query_text=query,
        query_intent=QueryIntent.FACT_QA,
        answer_spec=spec,
    )
    assert finalized.answer == answer
    assert finalized.strategy is GroundedAnswerStrategy.VALIDATED_MODEL


@pytest.mark.parametrize(
    ("answer", "source"),
    [
        (
            "The policy requires 199 days for probation. [1]",
            "The policy requires 119 days for probation.",
        ),
        (
            "The policy requires 20 days for approval. [1]",
            "The policy requires 10 days for approval.",
        ),
        (
            "Remote work is permitted without approval. [1]",
            "Remote work is not permitted without approval.",
        ),
        (
            "Deployments are prohibited on Friday. [1]",
            "Deployments are prohibited on Friday except for approved critical fixes.",
        ),
        (
            "Submit receipts within 30 days after manager approval. [1]",
            "Submit receipts within 30 days.",
        ),
        (
            "The course covers microeconomics, macroeconomics, and medicine. [1]",
            "The course covers microeconomics and macroeconomics.",
        ),
    ],
)
def test_ordinary_semantic_grounding_rejects_unsupported_or_changed_facts(
    answer: str,
    source: str,
) -> None:
    assert not validate_ordinary_semantic_grounded_claims(answer, [source])


def test_citation_ownership_rejects_nonexistent_and_wrong_source_numbers() -> None:
    source = "Revenue is 10 billion."
    assert not validate_ordinary_semantic_grounded_claims(
        "Revenue is 10 billion. [2]",
        [source],
    )
    assert not validate_ordinary_semantic_grounded_claims(
        "Revenue is 10 billion. [1] [2]",
        [source, "The company employs 20 people."],
    )

    reranked_sources = ["Revenue is 20 billion.", source]
    assert not validate_extractively_grounded_claims(
        "Revenue is 10 billion. [1]",
        reranked_sources,
    )
    assert validate_extractively_grounded_claims(
        "Revenue is 10 billion. [2]",
        reranked_sources,
    )


def test_invalid_model_citation_is_canonically_reowned_without_answer_replacement() -> None:
    result = finalize_grounded_answer_detailed(
        "Revenue is 10 billion. [2]",
        ["Revenue is 10 billion."],
        query_text="What is the revenue?",
        query_intent=QueryIntent.FACT_QA,
    )

    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert result.answer == "Revenue is 10 billion [1]."
    assert result.rejection_reason is None
    assert result.repair_trace.attempted is False


def test_empty_evidence_fails_closed() -> None:
    assert not validate_ordinary_semantic_grounded_claims(
        "An answer with no evidence. [1]",
        [],
    )
    result = finalize_grounded_answer_detailed(
        "An answer with no evidence. [1]",
        [],
        query_text="What is the answer?",
        query_intent=QueryIntent.FACT_QA,
    )
    assert result.answer is None
    assert result.strategy is GroundedAnswerStrategy.NO_EVIDENCE
