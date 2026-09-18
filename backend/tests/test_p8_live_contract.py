from __future__ import annotations

from pathlib import Path

from evaluation.core.models import EvaluationCase, ExpectedBehavior, OutcomeStatus
from evaluation.metrics.deterministic import build_case_result
from evaluation.runners.live import _capture_error
from evaluation.semantics import EVALUATION_SEMANTICS_VERSION, reconcile_actual_run


def _case() -> EvaluationCase:
    return EvaluationCase(
        case_id="LIVE-UNANS-001",
        dataset="p8-contract",
        query="ราคาหุ้น Apple วันนี้เท่าไหร่?",
        expected_behavior=ExpectedBehavior(
            expected_answer="ไม่พบข้อมูลในเอกสาร",
            expected_abstention=True,
        ),
        metadata={"live": {"document_id": "document", "bot_id": "bot", "page": 1}},
    )


def test_storage_failure_remains_capture_error_without_fake_answer() -> None:
    actual = _capture_error(
        _case(),
        RuntimeError("local storage upstream unavailable"),
        Path("p8-trace.md"),
    )

    assert actual.status == "capture_error"
    assert actual.generated_answer is None
    assert actual.retrieved_evidence == []
    assert actual.metadata["capture_error"] is True
    assert "evaluation_disposition" not in actual.metadata


def test_capture_error_is_unavailable_and_not_scoreable() -> None:
    actual = _capture_error(
        _case(),
        RuntimeError("local storage upstream unavailable"),
        Path("p8-trace.md"),
    )

    result = build_case_result(_case(), reconcile_actual_run(actual))
    availability = next(
        metric for metric in result.metrics if metric.metric_id == "actual_run_available"
    )

    assert availability.status is OutcomeStatus.UNAVAILABLE
    assert result.outcome.status is OutcomeStatus.UNAVAILABLE
    assert result.outcome.first_failing_layer == "capture"


def test_capture_error_round_trips_as_canonical_actual_run() -> None:
    actual = _capture_error(
        _case(),
        RuntimeError("local storage upstream unavailable"),
        Path("p8-trace.md"),
    )

    restored = type(actual).model_validate(actual.model_dump(mode="json"))

    assert restored.status == "capture_error"
    assert restored.metadata["error_type"] == "RuntimeError"
    assert restored.metadata["evaluation_semantics_version"] == EVALUATION_SEMANTICS_VERSION
    assert restored.generated_answer is None


def test_semantics_version_and_real_abstention_contract_remain_unchanged() -> None:
    actual = type(_capture_error(
        _case(),
        RuntimeError("unused"),
        Path("p8-trace.md"),
    )).model_validate(
        {
            "run_id": "p8-real-abstention",
            "status": "abstained",
            "generated_answer": "ไม่พบข้อมูลในเอกสาร",
            "metadata": {
                "evaluation_disposition": "abstained",
                "evaluation_semantics_version": "2.1",
            },
        }
    )

    normalized = reconcile_actual_run(actual)

    assert EVALUATION_SEMANTICS_VERSION == "2.1"
    assert normalized.status == "abstained"
    assert normalized.metadata["evaluation_disposition"] == "abstained"
