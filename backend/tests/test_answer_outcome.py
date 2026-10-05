from types import SimpleNamespace

import pytest

from app.services.answer_outcome import (
    AnswerOutcome, classify_answer_outcome, delivery_outcome_metadata,
    outcome_from_record, retry_metadata,
)
from app.services.grounded_answer import FinalizedGeneratedAnswer
from app.services.citation_utils import GroundedAnswerStrategy
from evaluation.benchmark_reliability import judged_quality_outcome


@pytest.mark.parametrize("domain", ["Harbor safety", "Laboratory access"])
@pytest.mark.parametrize("acceptance", ["pass", "degraded", "fail"])
def test_delivered_facts_always_count_as_answered(domain, acceptance):
    result = outcome_from_record({"strategy": "lean_validated", "generated_answer": domain + " closes at noon [1]",
                                  "acceptance_status": acceptance, "generation_trace": {"lean_partial": True}})
    assert result is AnswerOutcome.PARTIAL
    assert result.answered and not result.refused
    assert not judged_quality_outcome(judge_status="completed", independent_passed=True,
                                     answered=result.answered, refused=result.refused, answerable=False)


@pytest.mark.parametrize("domain", ["Harbor safety", "Laboratory access"])
@pytest.mark.parametrize("reason", ["lean_invalid_schema", "lean_unknown_source_reference",
                                    "lean_generation_timeout", "lean_support_review_failed"])
def test_final_errors_cannot_pass_negative_cases(domain, reason):
    result = outcome_from_record({"strategy": "insufficient_evidence", "generated_answer": "Try again: " + domain,
                                  "rejection_reason": reason, "generation_trace": {"lean_error": "generation_failed"}})
    assert result is AnswerOutcome.SYSTEM_ERROR
    assert not result.answered and not result.refused
    assert not judged_quality_outcome(judge_status="completed", independent_passed=True,
                                     answered=False, refused=True, answerable=False, system_error=True)


def test_recovered_retry_keeps_final_answer_and_final_refusal():
    trace = {"lean_generation_retry": {"reason": "lean_invalid_schema", "recovered": True}}
    for strategy, expected in [("lean_validated", AnswerOutcome.ANSWERED), ("valid_refusal", AnswerOutcome.REFUSED)]:
        assert outcome_from_record({"strategy": strategy, "generated_answer": "Final result", "generation_trace": trace}) is expected
    assert retry_metadata(trace) == {"attempts": 1, "reason": "lean_invalid_schema", "recovered": True, "recovered_attempts": 1, "final_error_code": None}


@pytest.mark.parametrize("strategy, expected", [
    ("deterministic_clarification", AnswerOutcome.CLARIFICATION),
    ("structure_status", AnswerOutcome.STRUCTURE_STATUS),
    ("no_evidence", AnswerOutcome.REFUSED),
    ("insufficient_evidence", AnswerOutcome.INSUFFICIENT_EVIDENCE),
])
def test_channel_and_finalizer_share_contract(strategy, expected):
    result = FinalizedGeneratedAnswer(answer="A public status", parent_chunks=(), strategy=GroundedAnswerStrategy(strategy))
    assert result.outcome is expected
    assert delivery_outcome_metadata(result) == {"answer_outcome": expected.value}


def test_scope_partial_is_independent_of_acceptance_pass():
    assert classify_answer_outcome(answer="Fact [1]", strategy="validated_model",
        acceptance=SimpleNamespace(scope_covered=False, status="pass")) is AnswerOutcome.PARTIAL


def test_public_retry_projection_never_contains_attempt_payloads():
    trace = {"_lean_private_attempts": [{"raw": "private evidence"}], "lean_error": "generation_failed",
             "lean_error_code": "lean_generation_timeout", "lean_generation_retry": {"reason": "lean_output_truncated"}}
    public = retry_metadata(trace)
    assert public["attempts"] == 1 and not public["recovered"]
    assert "private" not in str(public)


@pytest.mark.parametrize("domain", ["Private harbor inspection", "Private laboratory release"])
def test_legacy_batch_retries_report_recovered_attempts_without_payloads(domain):
    trace = {"retry_count": 2, "batch_results": [
        {"attempt": "initial", "validation": {"validated_record_count": 1}},
        {"attempt": "retry", "raw": domain, "validation": {"validated_record_count": 1}},
        {"attempt": "retry", "raw": domain, "validation": {"validated_record_count": 0}},
    ]}
    public = retry_metadata(trace)
    assert public["attempts"] == 2 and public["recovered_attempts"] == 1
    assert public["reason"] == "legacy_structured_acquisition" and public["recovered"]
    assert domain not in str(public)
