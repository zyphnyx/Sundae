"""Synthetic development diagnostics; no evaluation documents or model calls."""
import pytest

from evaluation.plan5_diagnostics import classify_development_records


@pytest.mark.parametrize("identity,trace,attempts,recovered,reason", [
    ("synthetic-harbor", {"lean_retry": {"attempts": 2, "reason": "protocol", "recovered": True}}, 2, 1, "protocol"),
    ("synthetic-laboratory", {"retry_count": 3, "batch_results": [
        {"attempt": "retry", "validation": {"validated_record_count": 1}},
        {"attempt": "retry", "validation": {"validated_record_count": 0}},
        {"attempt": "retry", "validation": {"validated_record_count": 2}},
    ]}, 3, 2, "legacy_structured_acquisition"),
])
def test_m1_counts_actual_serving_retry_attempts(identity, trace, attempts, recovered, reason):
    record = {"id": identity, "generation_provenance": {"split": "dev"},
        "answerable": True, "outcome": "ANSWERED", "generated_answer": "Supported response.",
        "judge_status": "completed", "passed": True, "generation_trace": trace}
    result = classify_development_records([record])
    assert result["retry_attempts"] == attempts
    assert result["retry_recovered_attempts"] == recovered
    assert result["retry_reasons"] == {reason: attempts}
    assert result["retry_recovery_rate_pct"] == round(100 * recovered / attempts, 1)
    assert result["buckets"] == {"answerable_judge_passing_answer": 1}
    assert result["qualification"] == "pending"


def test_m1_without_retries_has_no_invented_recovery_rate():
    record = {"id": "synthetic-observatory", "generation_provenance": {"split": "dev"},
        "answerable": False, "outcome": "REFUSED", "judge_status": "completed", "passed": True}
    result = classify_development_records([record])
    assert result["retry_attempts"] == result["retry_recovered_attempts"] == 0
    assert result["retry_reasons"] == {}
    assert result["retry_recovery_rate_pct"] is None
