from app.services.answer_spec import AnswerShape, AnswerSpecification, build_answer_spec
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    QueryScopeStatus,
    finalize_grounded_answer_detailed,
    validate_query_scope_claims,
)
from app.utils.query_intent import AnswerContract, QueryIntent, classify_query


def _finalize(query: str, answer: str, source_texts: list[str]):
    classification = classify_query(query)
    spec = build_answer_spec(query, classification)
    return finalize_grounded_answer_detailed(
        answer,
        source_texts,
        query_text=query,
        query_intent=classification.intent,
        answer_contract=classification.answer_contract,
        answer_spec=spec,
    )


def test_fact_scope_prunes_a_grounded_unrequested_claim():
    query = "What is the retention period?"
    answer = (
        "- The retention period is 30 days. [1]\n"
        "- The office closes at 6 PM. [1]"
    )
    sources = [
        "The retention period is 30 days.\nThe office closes at 6 PM."
    ]

    result = _finalize(query, answer, sources)

    assert result.answer == "- The retention period is 30 days. [1]"
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert result.scope_validation is not None
    assert result.scope_validation.status is QueryScopeStatus.PRUNED
    assert result.scope_validation.removed_claims == (
        "The office closes at 6 PM.",
    )


def test_fact_scope_keeps_a_material_condition_with_the_requested_claim():
    query = "What is the access window?"
    source = "The access window is available only after activation and expires at closing."
    result = _finalize(
        query,
        f"- {source} [1]",
        [source],
    )

    assert result.answer == f"- {source} [1]"
    assert result.scope_validation is not None
    assert result.scope_validation.status is QueryScopeStatus.IN_SCOPE
    assert "only after activation" in result.answer
    assert "expires at closing" in result.answer


def test_fact_scope_can_prune_an_independent_sentence_without_splitting_a_qualifier():
    query = "What is the retention period?"
    source = "The retention period is 30 days. The office closes at 6 PM."
    result = _finalize(
        query,
        f"- {source} [1]",
        [source],
    )

    assert result.answer == "- The retention period is 30 days. [1]"
    assert result.scope_validation is not None
    assert result.scope_validation.status is QueryScopeStatus.PRUNED


def test_canonical_scope_preserves_a_supported_dependent_qualifier():
    query = "What is the retention period?"
    source = "The retention period is 30 days. Except on holidays."
    raw_answer = f"- {source} [1]"
    classification = classify_query(query)
    spec = build_answer_spec(query, classification)
    raw_scope = validate_query_scope_claims(
        raw_answer,
        [source],
        query_text=query,
        intent=classification.intent,
        answer_contract=classification.answer_contract,
        answer_spec=spec,
    )
    result = _finalize(
        query,
        raw_answer,
        [source],
    )

    assert raw_scope.status is QueryScopeStatus.REJECTED
    assert raw_scope.reason == "pruning_would_break_claim_dependency"
    assert result.answer == raw_answer
    assert result.scope_validation is not None
    assert result.scope_validation.status is QueryScopeStatus.IN_SCOPE


def test_scope_guard_is_not_applied_to_summary_explain_compare_or_records():
    sources = ["The retention period is 30 days.\nThe office closes at 6 PM."]
    answer = "- The retention period is 30 days. [1]\n- The office closes at 6 PM. [1]"

    summary_query = "Summarize the policy."
    summary_classification = classify_query(summary_query)
    summary_spec = build_answer_spec(summary_query, summary_classification)
    summary_scope = validate_query_scope_claims(
        answer,
        sources,
        query_text=summary_query,
        intent=summary_classification.intent,
        answer_contract=summary_classification.answer_contract,
        answer_spec=summary_spec,
    )

    explain_query = "Explain the retention policy."
    explain_classification = classify_query(explain_query)
    explain_spec = build_answer_spec(explain_query, explain_classification)
    explain_scope = validate_query_scope_claims(
        answer,
        sources,
        query_text=explain_query,
        intent=explain_classification.intent,
        answer_contract=explain_classification.answer_contract,
        answer_spec=explain_spec,
    )

    compare_query = "Compare the retention period and office hours."
    compare_classification = classify_query(compare_query)
    compare_spec = build_answer_spec(compare_query, compare_classification)
    compare_scope = validate_query_scope_claims(
        answer,
        sources,
        query_text=compare_query,
        intent=compare_classification.intent,
        answer_contract=compare_classification.answer_contract,
        answer_spec=compare_spec,
    )

    record_spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="extract",
        cardinality="many",
    )
    record_scope = validate_query_scope_claims(
        answer,
        sources,
        query_text="Which policy records are present?",
        intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.ENTITY_LIST,
        answer_spec=record_spec,
    )

    assert summary_scope.status is QueryScopeStatus.NOT_APPLICABLE
    assert explain_scope.status is QueryScopeStatus.NOT_APPLICABLE
    assert compare_scope.status is QueryScopeStatus.NOT_APPLICABLE
    assert record_scope.status is QueryScopeStatus.NOT_APPLICABLE


def test_invalid_independent_claim_is_pruned_without_answer_replacement():
    query = "What is the retention period?"
    sources = ["The retention period is 30 days."]
    answer = (
        "- The retention period is 30 days. [1]\n"
        "- The office closes at 6 PM. [2]"
    )

    result = _finalize(query, answer, sources)

    assert result.answer == "- The retention period is 30 days. [1]"
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert "[2]" not in result.answer
    assert result.repair_trace.attempted is False
