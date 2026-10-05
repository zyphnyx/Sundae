"""Final delivery outcomes shared by channels and evaluation.

Strategy and claim rejection reasons remain separate. Only the final attempt
is classified: a recovered protocol error is not a failed user turn.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Mapping


class AnswerOutcome(str, Enum):
    ANSWERED = "ANSWERED"
    PARTIAL = "PARTIAL"
    REFUSED = "REFUSED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CLARIFICATION = "CLARIFICATION"
    STRUCTURE_STATUS = "STRUCTURE_STATUS"
    SYSTEM_ERROR = "SYSTEM_ERROR"

    @property
    def answered(self) -> bool:
        return self in {self.ANSWERED, self.PARTIAL}

    @property
    def refused(self) -> bool:
        return self in {self.REFUSED, self.INSUFFICIENT_EVIDENCE}


_OPERATIONAL_REASONS = frozenset({
    "lean_invalid_schema", "lean_unknown_source_reference",
    "lean_invalid_reference_protocol",
    "lean_unknown_evidence_reference", "lean_unknown_span_reference",
    "lean_protocol_repair_changed_facts", "lean_output_truncated",
    "lean_prompt_budget_exceeded", "lean_review_budget_exceeded",
    "lean_generation_timeout", "lean_review_timeout", "lean_transport_error",
    "lean_malformed_response", "lean_support_review_failed", "lean_claim_limit",
    "lean_unknown_missing_field", "lean_invalid_source_reference",
    "lean_invalid_evidence_reference", "lean_invalid_span_reference",
    "lean_context_budget_empty", "semantic_planner_unavailable",
    "lean_evidence_limit", "lean_generation_transport_error", "lean_review_transport_error",
    "lean_review_malformed_response", "lean_invalid_model_response", "lean_invalid_model_content",
})


def classify_answer_outcome(
    *, answer: str | None, strategy: Any = None, rejection_reason: str | None = None,
    acceptance: Any = None, partial: bool = False,
    operational_error: bool = False, outcome: str | AnswerOutcome | None = None,
) -> AnswerOutcome:
    """Classify final delivery independently from acceptance's PASS label."""
    if operational_error:
        return AnswerOutcome.SYSTEM_ERROR
    if outcome is not None:
        return AnswerOutcome(outcome)
    strategy_value = str(getattr(strategy, "value", strategy) or "")
    # A successful answer may have recovered an earlier protocol failure.
    if strategy_value in {"validated_model", "lean_validated", "extractive_fallback",
                          "deterministic_outline", "deterministic_summary",
                          "deterministic_section", "deterministic_comparison",
                          "deterministic_table_projection", "evidence_entity_overview",
                          "evidence_entity_list"} and answer and answer.strip():
        scope = getattr(acceptance, "scope_covered", True)
        return AnswerOutcome.PARTIAL if partial or not scope else AnswerOutcome.ANSWERED
    if rejection_reason in _OPERATIONAL_REASONS:
        return AnswerOutcome.SYSTEM_ERROR
    if strategy_value == "deterministic_clarification":
        return AnswerOutcome.CLARIFICATION
    if strategy_value == "structure_status":
        return AnswerOutcome.STRUCTURE_STATUS
    if strategy_value in {"no_evidence", "valid_refusal"}:
        return AnswerOutcome.REFUSED
    if strategy_value in {"insufficient_evidence", "source_quality_degraded"}:
        return AnswerOutcome.INSUFFICIENT_EVIDENCE
    if strategy_value == "presentation_repair_required":
        return AnswerOutcome.SYSTEM_ERROR
    if not answer or not answer.strip():
        return AnswerOutcome.SYSTEM_ERROR
    return AnswerOutcome.PARTIAL if partial else AnswerOutcome.ANSWERED


def outcome_from_record(record: Mapping[str, Any]) -> AnswerOutcome:
    """Read new outcomes or conservatively reclassify older private artifacts."""
    trace = record.get("generation_trace") or {}
    strategy = record.get("strategy") or record.get("answer_strategy")
    successful = strategy in {"validated_model", "lean_validated", "extractive_fallback"}
    # Old traces retain earlier errors. They must not override recovered answers.
    final_error = bool(record.get("error") or record.get("completed") is False or
                       (trace.get("lean_error") and not successful))
    reason = record.get("rejection_reason") or record.get("answer_rejection_reason")
    if not successful:
        reason = trace.get("lean_error_code") or reason
    return classify_answer_outcome(
        answer=record.get("generated_answer") or record.get("answer"), strategy=strategy,
        rejection_reason=reason, partial=bool(trace.get("lean_partial")),
        operational_error=final_error, outcome=record.get("outcome"),
    )


def planner_retry_metadata(value: Any) -> dict[str, Any] | None:
    """Project one real planner repair; reject unknown counters and raw fields."""
    if not isinstance(value, Mapping) or type(value.get("attempts")) is not int or value["attempts"] != 1:
        return None
    code = value.get("final_error_code")
    recovered = value.get("recovered") is True and code is None
    codes = {"semantic_planner_timeout", "semantic_planner_transport_error",
        "semantic_planner_malformed_response", "semantic_planner_constraint_repair_failed"}
    return {"attempts": 1, "reason": "semantic_planner_constraint_repair",
        "recovered": recovered, "recovered_attempts": int(recovered),
        "final_error_code": None if recovered else (code if isinstance(code, str) and code in codes else "semantic_planner_constraint_repair_failed")}


def retry_metadata(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Combine source-free planning and generation retry counters."""
    generation = _generation_retry_metadata(trace)
    planner = planner_retry_metadata(trace.get("planner_retry"))
    if planner is None:
        return generation
    reasons = {planner["reason"]: planner["attempts"]}
    if generation["attempts"]:
        reason = generation["reason"] or "unspecified"
        reasons[reason] = reasons.get(reason, 0) + generation["attempts"]
    recovered = planner["recovered_attempts"] + generation["recovered_attempts"]
    return {"attempts": planner["attempts"] + generation["attempts"],
        "reason": planner["reason"] if not generation["attempts"] else "multiple_stages",
        "recovered": recovered > 0, "recovered_attempts": recovered,
        "final_error_code": generation["final_error_code"] or planner["final_error_code"],
        "reasons": reasons}


def _generation_retry_metadata(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Source-free retry counters; never expose prompts or raw attempts."""
    retry = trace.get("lean_retry") or trace.get("lean_generation_retry") or {}
    legacy_attempts = trace.get("retry_count", 0)
    if not retry and type(legacy_attempts) is int and legacy_attempts > 0:
        recovered = sum(item.get("attempt") == "retry" and
            (item.get("validation") or {}).get("validated_record_count", 0) > 0
            for item in trace.get("batch_results", ()) if isinstance(item, Mapping))
        return {"attempts": legacy_attempts, "reason": "legacy_structured_acquisition",
            "recovered": recovered > 0, "recovered_attempts": recovered, "final_error_code": None}
    attempted = bool(retry)
    return {
        "attempts": int(retry.get("attempts", 1 if attempted else 0)),
        "reason": retry.get("reason") if attempted else None,
        "recovered": bool(retry.get("recovered", attempted and not trace.get("lean_error"))),
        "recovered_attempts": int(bool(retry.get("recovered", attempted and not trace.get("lean_error")))),
        "final_error_code": trace.get("lean_error_code") if trace.get("lean_error") else None,
    }


def delivery_outcome_metadata(result: Any) -> dict[str, str]:
    """Compatibility projection for channel callers and historical test doubles."""
    outcome = classify_answer_outcome(
        answer=getattr(result, "answer", None),
        strategy=getattr(result, "strategy", getattr(result, "answer_strategy", None)),
        rejection_reason=getattr(result, "rejection_reason", getattr(result, "answer_rejection_reason", None)),
        acceptance=getattr(result, "acceptance", getattr(result, "answer_acceptance", None)),
        outcome=getattr(result, "outcome", None),
    )
    return {"answer_outcome": outcome.value}
