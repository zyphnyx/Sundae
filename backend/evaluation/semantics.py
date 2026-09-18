"""Versioned, evaluator-only answer disposition semantics.

This module normalizes production capture metadata for deterministic
evaluation.  It deliberately does not change the production answer, wrapper,
or structured validation implementation.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from evaluation.core.models import ActualRun


EVALUATION_SEMANTICS_VERSION = "2.1"

_EXACT_ABSTENTION_MESSAGES = {
    "ไม่พบข้อมูลในเอกสาร",
    "no information found in the document",
}
_EXACT_INSUFFICIENT_EVIDENCE_MESSAGES = {
    "ข้อมูลไม่เพียงพอ",
    "insufficient evidence",
    "not enough information",
}
_STRUCTURED_STRATEGY = "structured_record_validation"
_STRUCTURED_COMPLETE_STATUSES = {"complete", "pass", "passed", "valid", "success", "ok"}
_STRUCTURED_PARTIAL_STATUSES = {
    "partial",
    "partial_supported",
    "incomplete",
    "warning",
}
_STRUCTURED_INVALID_STATUSES = {
    "failed",
    "failure",
    "invalid",
    "error",
    "rejected",
    "unsafe",
}


def _normalize_text(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", value or "")
    return re.sub(r"\s+", " ", text).strip().casefold()


_NORMALIZED_ABSTENTION_MESSAGES = {_normalize_text(value) for value in _EXACT_ABSTENTION_MESSAGES}
_NORMALIZED_INSUFFICIENT_EVIDENCE_MESSAGES = {
    _normalize_text(value) for value in _EXACT_INSUFFICIENT_EVIDENCE_MESSAGES
}


def is_substantive_answer(answer: str | None) -> bool:
    """Return whether the rendered answer contains a substantive response."""

    normalized = _normalize_text(answer)
    if not normalized or normalized in {
        *_NORMALIZED_ABSTENTION_MESSAGES,
        *_NORMALIZED_INSUFFICIENT_EVIDENCE_MESSAGES,
    }:
        return False
    return normalized not in {_normalize_text("ไม่พบข้อมูล"), _normalize_text("not found")}


def _status(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _nonnegative_int(value: Any) -> int | None:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def _completeness(validation: dict[str, Any]) -> dict[str, Any]:
    value = validation.get("completeness")
    if isinstance(value, dict):
        return value
    value = validation.get("final_completeness_status")
    return value if isinstance(value, dict) else {}


def _validated_record_count(validation: dict[str, Any]) -> int | None:
    count = _nonnegative_int(validation.get("validated_record_count"))
    if count is not None:
        return count
    completeness = _completeness(validation)
    return _nonnegative_int(
        completeness.get("returned_record_count")
        if "returned_record_count" in completeness
        else validation.get("returned_record_count")
    )


def _has_validation_errors(validation: dict[str, Any]) -> bool:
    errors = validation.get("errors")
    return bool(errors)


def _structured_disposition(*, answer: str, validation: dict[str, Any]) -> str:
    """Apply the v2.1 structured validity/completeness contract.

    Complete and partial are separate states.  A partial supported answer is
    still substantive for false-not-found evaluation, but is represented by
    the existing warning disposition so it cannot be mistaken for complete
    success.  Missing completeness metadata is also not promoted to complete.
    """

    validation_status = _status(validation.get("status"))
    completeness_status = _status(_completeness(validation).get("status"))
    validated_count = _validated_record_count(validation)

    if not is_substantive_answer(answer) or not validated_count:
        return "structured_validation_failure"
    if _has_validation_errors(validation):
        return "structured_validation_failure"
    if validation_status in _STRUCTURED_INVALID_STATUSES:
        return "structured_validation_failure"
    if validation_status not in _STRUCTURED_COMPLETE_STATUSES | _STRUCTURED_PARTIAL_STATUSES:
        return "structured_validation_failure"
    if completeness_status in _STRUCTURED_INVALID_STATUSES:
        return "structured_validation_failure"
    if validation_status in _STRUCTURED_PARTIAL_STATUSES or completeness_status in _STRUCTURED_PARTIAL_STATUSES:
        return "answered_with_warning"
    if (
        validation_status in _STRUCTURED_COMPLETE_STATUSES
        and completeness_status == "complete"
    ):
        return "answered"
    # A valid-looking structured result with unknown bounded completeness is
    # usable, but must not be reported as a complete answer.
    return "answered_with_warning"


def evaluation_disposition(
    *,
    strategy: str,
    answer: str,
    validation: dict[str, Any] | None,
    rejection_reason: Any,
) -> str:
    """Map captured production output to the versioned evaluator disposition."""

    normalized_answer = _normalize_text(answer)
    normalized_strategy = str(strategy or "").strip()
    validation = validation if isinstance(validation, dict) else {}

    if normalized_strategy == "source_quality_degraded":
        if normalized_answer in _NORMALIZED_ABSTENTION_MESSAGES:
            return "abstained"
        if normalized_answer in _NORMALIZED_INSUFFICIENT_EVIDENCE_MESSAGES:
            return "insufficient_evidence"
        return "answered_with_warning" if is_substantive_answer(answer) else "source_quality_degraded"
    if normalized_strategy == "no_evidence":
        if normalized_answer in _NORMALIZED_INSUFFICIENT_EVIDENCE_MESSAGES:
            return "insufficient_evidence"
        return "abstained"
    if normalized_strategy == "insufficient_evidence":
        return "insufficient_evidence"
    if normalized_strategy == "structure_status":
        return "abstained"
    if normalized_strategy == _STRUCTURED_STRATEGY:
        return _structured_disposition(answer=answer, validation=validation)
    if not answer.strip():
        return "error"
    return "answered"


def _actual_strategy(actual: ActualRun) -> str:
    if actual.generation_strategy:
        return str(actual.generation_strategy)
    finalizer = actual.query_trace.get("finalizer")
    if isinstance(finalizer, dict):
        wrapper = finalizer.get("production_wrapper")
        if isinstance(wrapper, dict) and wrapper.get("strategy"):
            return str(wrapper["strategy"])
        if finalizer.get("strategy"):
            return str(finalizer["strategy"])
    return ""


def _authoritative_final_strategy(actual: ActualRun) -> str | None:
    """Return the post-canonical production strategy when it is proven safe.

    Structured generation validation describes the model draft.  It must not
    override a later rebuilt canonical answer whose retained claims, slots,
    ownership, and acceptance invariants were recomputed successfully.
    """

    finalizer = actual.query_trace.get("finalizer")
    if not isinstance(finalizer, dict):
        return None
    claim_answer = finalizer.get("claim_evidence")
    acceptance = finalizer.get("acceptance")
    if not isinstance(claim_answer, dict) or not isinstance(acceptance, dict):
        return None
    if claim_answer.get("accepted") is not True:
        return None
    if claim_answer.get("citations_valid") is not True:
        return None
    if claim_answer.get("scope_covered") is not True:
        return None
    if claim_answer.get("missing_slot_ids"):
        return None
    required = {str(value) for value in claim_answer.get("required_slot_ids") or ()}
    satisfied = {str(value) for value in claim_answer.get("satisfied_slot_ids") or ()}
    if not required.issubset(satisfied):
        return None
    claims = claim_answer.get("claims")
    if not isinstance(claims, list) or not claims:
        return None
    if any(
        not isinstance(claim, dict)
        or _status(claim.get("support_state")) != "supported"
        or not claim.get("evidence_edges")
        for claim in claims
    ):
        return None
    if not all(
        acceptance.get(field) is True
        for field in (
            "grounded",
            "citation_valid",
            "query_satisfied",
            "scope_covered",
            "answer_coherent",
        )
    ):
        return None
    if acceptance.get("passed") is not True and not (
        acceptance.get("failure_reason") == "source_quality_degraded"
        and _status(acceptance.get("source_quality")) == "degraded"
    ):
        return None
    if not is_substantive_answer(actual.generated_answer):
        return None
    strategy = str(
        finalizer.get("legacy_strategy")
        or (finalizer.get("production_wrapper") or {}).get("legacy_strategy")
        or ""
    ).strip()
    if strategy in {
        "",
        "no_evidence",
        "insufficient_evidence",
        "structure_status",
    }:
        return None
    return strategy


def structured_validation_from_actual(actual: ActualRun) -> dict[str, Any]:
    """Extract the final structured validation object from a captured actual run."""

    finalizer = actual.query_trace.get("finalizer")
    if isinstance(finalizer, dict):
        validation = finalizer.get("structured_validation")
        if isinstance(validation, dict):
            return validation
    acquisition = actual.metadata.get("structured_acquisition")
    if isinstance(acquisition, dict):
        validation = acquisition.get("final_validation")
        if isinstance(validation, dict):
            return validation
        if "status" in acquisition:
            return acquisition
    return {}


def reconcile_actual_run(actual: ActualRun) -> ActualRun:
    """Re-evaluate one captured run without rerunning production.

    The returned model is a copy.  This makes replay of an immutable baseline
    safe while using the same normalization path as fresh live capture.
    """

    metadata = dict(actual.metadata)
    metadata["evaluation_semantics_version"] = EVALUATION_SEMANTICS_VERSION

    if actual.status == "capture_error" or metadata.get("capture_error"):
        return actual.model_copy(update={"metadata": metadata})

    canonical_final_strategy = _authoritative_final_strategy(actual)
    strategy = canonical_final_strategy or _actual_strategy(actual)
    if not strategy and actual.status in {"abstained", "not_found", "refused"}:
        disposition = "abstained"
    else:
        disposition = evaluation_disposition(
            strategy=strategy,
            answer=str(actual.generated_answer or ""),
            validation=structured_validation_from_actual(actual),
            rejection_reason=actual.reason,
        )
    metadata.update(
        {
            "evaluation_disposition": disposition,
            "answer_substantive": is_substantive_answer(actual.generated_answer),
            "evaluation_disposition_detail": {
                "raw_actual_status": actual.status,
                "raw_capture_strategy": _actual_strategy(actual),
                "production_strategy": strategy,
                "canonical_final_strategy_authoritative": bool(
                    canonical_final_strategy
                ),
                "structured_validation_status": _status(
                    structured_validation_from_actual(actual).get("status")
                )
                or None,
                "structured_completeness_status": _status(
                    _completeness(structured_validation_from_actual(actual)).get("status")
                )
                or None,
                "validated_record_count": _validated_record_count(
                    structured_validation_from_actual(actual)
                ),
                "normalized_disposition": disposition,
            },
        }
    )
    return actual.model_copy(update={"status": disposition, "metadata": metadata})


__all__ = [
    "EVALUATION_SEMANTICS_VERSION",
    "evaluation_disposition",
    "is_substantive_answer",
    "reconcile_actual_run",
    "structured_validation_from_actual",
]
