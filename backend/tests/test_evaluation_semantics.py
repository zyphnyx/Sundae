from __future__ import annotations

from types import SimpleNamespace

import pytest

from evaluation.adapters.deepeval import DeepEvalAdapter
from evaluation.core.models import (
    ActualRun,
    CitationRecord,
    EvaluationCase,
    EvidenceExpectation,
    EvidenceRecord,
    ExpectedBehavior,
    ProvenanceRecord,
    OutcomeStatus,
)
from evaluation.metrics.deterministic import (
    active_ingestion_run_isolation,
    build_case_result,
    evidence_fragment_matches,
)
from evaluation.semantics import (
    EVALUATION_SEMANTICS_VERSION,
    reconcile_actual_run,
)
from evaluation.runners.live import _evaluation_disposition


def _case(
    *,
    case_id: str = "unit-case",
    document_ids: list[str] | None = None,
    expected_behavior: ExpectedBehavior | None = None,
    metadata: dict | None = None,
) -> EvaluationCase:
    return EvaluationCase(
        case_id=case_id,
        dataset="unit",
        document_ids=document_ids or [],
        expected_behavior=expected_behavior or ExpectedBehavior(),
        metadata=metadata or {},
    )


def _actual(
    evidence: list[EvidenceRecord] | None = None,
    *,
    status: str = "answered",
    answer: str = "มีคำตอบ",
    metadata: dict | None = None,
) -> ActualRun:
    return ActualRun(
        run_id="unit-run",
        status=status,
        generated_answer=answer,
        retrieved_evidence=evidence or [],
        metadata=metadata or {},
    )


def _evidence(document_id: str, run_id: str, text: str = "หลักฐาน") -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=f"{document_id}-{run_id}",
        text=text,
        provenance=ProvenanceRecord(document_id=document_id, ingestion_run_id=run_id),
    )


def _structured_actual(
    validation: dict,
    *,
    answer: str = "Alice, Analyst",
    evidence: list[EvidenceRecord] | None = None,
    citations: list[CitationRecord] | None = None,
) -> ActualRun:
    actual = _actual(
        evidence,
        status="structured_validation_failure",
        answer=answer,
        metadata={"evaluation_disposition": "structured_validation_failure"},
    )
    return actual.model_copy(
        update={
            "citations": citations or [],
            "generation_strategy": "structured_record_validation",
            "query_trace": {
                "finalizer": {
                    "strategy": "structured_record_validation",
                    "structured_validation": validation,
                }
            },
        }
    )


@pytest.mark.parametrize(
    ("fragment", "evidence", "expected"),
    [
        ("ภายใน 30 วัน", "ภายใน30 วัน", True),
        ("7 วัน", "7วัน", True),
        ("119 วัน", "199 วัน", False),
        ("50 MB", "500 MB", False),
        ("ข้อ 14", "ข้อ 15", False),
    ],
)
def test_evidence_normalization_only_relaxes_ocr_spacing(
    fragment: str, evidence: str, expected: bool
) -> None:
    assert evidence_fragment_matches(fragment, evidence) is expected


def test_evidence_expectation_uses_conservative_spacing_normalization() -> None:
    case = _case(
        expected_behavior=ExpectedBehavior(
            expected_evidence=[EvidenceExpectation(text_fragments=["ภายใน 30 วัน"])]
        )
    )
    actual = _actual([_evidence("doc", "run", "กำหนดภายใน30 วัน")])

    result = build_case_result(case, actual)

    metric = next(item for item in result.metrics if item.metric_id == "evidence_expectation_coverage")
    assert metric.status is OutcomeStatus.PASS


def test_warning_answer_is_not_an_abstention() -> None:
    case = _case(
        expected_behavior=ExpectedBehavior(
            expected_facts=["มีคำตอบ"], expected_abstention=False
        )
    )
    actual = _actual(
        status="answered_with_warning",
        metadata={"evaluation_disposition": "answered_with_warning"},
    )

    result = build_case_result(case, actual)

    statuses = {metric.metric_id: metric.status for metric in result.metrics}
    assert statuses["false_not_found"] is OutcomeStatus.PASS
    assert statuses["abstention_correctness"] is OutcomeStatus.PASS


def test_abstention_and_insufficient_evidence_are_distinct() -> None:
    abstained = _actual(
        status="abstained",
        answer="ไม่พบข้อมูลในเอกสาร",
        metadata={"evaluation_disposition": "abstained"},
    )
    insufficient = _actual(
        status="insufficient_evidence",
        answer="ข้อมูลไม่เพียงพอ",
        metadata={"evaluation_disposition": "insufficient_evidence"},
    )
    case = _case(expected_behavior=ExpectedBehavior(expected_abstention=True))

    abstention_result = build_case_result(case, abstained)
    insufficient_result = build_case_result(case, insufficient)

    abstention_metric = next(
        item for item in abstention_result.metrics if item.metric_id == "abstention_correctness"
    )
    insufficient_metric = next(
        item for item in insufficient_result.metrics if item.metric_id == "abstention_correctness"
    )
    assert abstention_metric.status is OutcomeStatus.PASS
    assert insufficient_metric.status is OutcomeStatus.FAIL


def test_live_disposition_requires_semantics_not_answer_length() -> None:
    assert (
        _evaluation_disposition(
            strategy="source_quality_degraded",
            answer="คำตอบที่มีข้อมูลอ้างอิง",
            validation={},
            rejection_reason=None,
        )
        == "answered_with_warning"
    )
    assert (
        _evaluation_disposition(
            strategy="source_quality_degraded",
            answer="ไม่พบข้อมูลในเอกสาร",
            validation={},
            rejection_reason=None,
        )
        == "abstained"
    )
    assert (
        _evaluation_disposition(
            strategy="source_quality_degraded",
            answer="ข้อมูลไม่เพียงพอ",
            validation={},
            rejection_reason=None,
        )
        == "insufficient_evidence"
    )
    assert (
        _evaluation_disposition(
            strategy="structured_record_validation",
            answer="ข้อมูลไม่เพียงพอ",
            validation={"status": "failed"},
            rejection_reason="ungrounded_field:name",
        )
        == "structured_validation_failure"
    )


def test_v21_structured_complete_is_answered_and_not_false_not_found() -> None:
    evidence = [_evidence("doc", "run", "Alice is an Analyst")]
    actual = _structured_actual(
        {
            "status": "complete",
            "validated_record_count": 3,
            "errors": [],
            "completeness": {"status": "complete", "returned_record_count": 3},
        },
        evidence=evidence,
        citations=[CitationRecord(citation_id="[1]", document_id="doc", evidence_ids=["doc-run"])],
    )

    normalized = reconcile_actual_run(actual)
    result = build_case_result(
        _case(
            expected_behavior=ExpectedBehavior(
                expected_facts=["Alice"], expected_abstention=False
            )
        ),
        normalized,
    )

    assert EVALUATION_SEMANTICS_VERSION == "2.1"
    assert normalized.status == "answered"
    assert normalized.metadata["evaluation_disposition"] == "answered"
    assert next(item for item in result.metrics if item.metric_id == "false_not_found").status is OutcomeStatus.PASS
    assert next(item for item in result.metrics if item.metric_id == "citation_source_ownership").status is OutcomeStatus.PASS
    assert result.outcome.status is OutcomeStatus.PASS


def test_v21_structured_complete_single_record_is_answered() -> None:
    assert (
        _evaluation_disposition(
            strategy="structured_record_validation",
            answer="Alice, Analyst",
            validation={
                "status": "complete",
                "validated_record_count": 1,
                "errors": [],
                "completeness": {"status": "complete", "returned_record_count": 1},
            },
            rejection_reason=None,
        )
        == "answered"
    )


def test_v21_unknown_bounded_completeness_is_not_promoted_to_complete() -> None:
    assert (
        _evaluation_disposition(
            strategy="structured_record_validation",
            answer="Alice, Analyst",
            validation={
                "status": "complete",
                "validated_record_count": 1,
                "errors": [],
            },
            rejection_reason=None,
        )
        == "answered_with_warning"
    )


def test_v21_structured_partial_is_warning_and_not_complete_success() -> None:
    actual = reconcile_actual_run(
        _structured_actual(
            {
                "status": "partial",
                "validated_record_count": 3,
                "errors": [],
                "completeness": {
                    "status": "partial_supported",
                    "expected_bounded_record_count": 5,
                    "returned_record_count": 3,
                },
            }
        )
    )
    result = build_case_result(
        _case(
            expected_behavior=ExpectedBehavior(
                expected_facts=["Alice", "Bob", "Cara", "Dee", "Eve"],
                expected_abstention=False,
            )
        ),
        actual,
    )

    assert actual.status == "answered_with_warning"
    assert next(item for item in result.metrics if item.metric_id == "false_not_found").status is OutcomeStatus.PASS
    assert next(item for item in result.metrics if item.metric_id == "required_operand_coverage").status is OutcomeStatus.FAIL
    assert result.outcome.status is OutcomeStatus.FAIL


@pytest.mark.parametrize(
    "validation",
    [
        {"status": "invalid", "validated_record_count": 0, "errors": []},
        {"status": "complete", "validated_record_count": 3, "errors": ["ungrounded_field:name"]},
    ],
)
def test_v21_structured_invalid_or_error_output_fails(validation: dict) -> None:
    actual = reconcile_actual_run(_structured_actual(validation))
    result = build_case_result(
        _case(expected_behavior=ExpectedBehavior(expected_facts=["Alice"], expected_abstention=False)),
        actual,
    )

    assert actual.status == "structured_validation_failure"
    assert next(item for item in result.metrics if item.metric_id == "false_not_found").status is OutcomeStatus.FAIL


def test_v21_structured_empty_answer_fails_closed() -> None:
    actual = reconcile_actual_run(
        _structured_actual(
            {
                "status": "complete",
                "validated_record_count": 3,
                "errors": [],
                "completeness": {"status": "complete"},
            },
            answer="",
        )
    )

    assert actual.status == "structured_validation_failure"


def test_final_canonical_strategy_outranks_stale_structured_validation() -> None:
    actual = _structured_actual(
        {
            "status": "invalid",
            "validated_record_count": 5,
            "errors": [],
            "completeness": {
                "status": "incomplete_unsafe",
                "expected_bounded_record_count": 6,
                "returned_record_count": 5,
            },
        },
        answer="Alice — Analyst [1]\nBob — Manager [1]",
    )
    finalizer = dict(actual.query_trace["finalizer"])
    finalizer.update(
        {
            "legacy_strategy": "source_quality_degraded",
            "claim_evidence": {
                "accepted": True,
                "citations_valid": True,
                "scope_covered": True,
                "required_slot_ids": ["slot-name", "slot-role"],
                "satisfied_slot_ids": ["slot-name", "slot-role"],
                "missing_slot_ids": [],
                "claims": [
                    {
                        "support_state": "supported",
                        "evidence_edges": [{"source_unit_id": "row-1:name"}],
                    },
                    {
                        "support_state": "supported",
                        "evidence_edges": [{"source_unit_id": "row-1:role"}],
                    },
                ],
            },
            "acceptance": {
                "grounded": True,
                "citation_valid": True,
                "query_satisfied": True,
                "scope_covered": True,
                "answer_coherent": True,
                "source_quality": "degraded",
                "passed": False,
                "failure_reason": "source_quality_degraded",
            },
        }
    )
    actual = actual.model_copy(
        update={"query_trace": {"finalizer": finalizer}}
    )

    normalized = reconcile_actual_run(actual)

    assert normalized.status == "answered_with_warning"
    assert normalized.metadata["evaluation_disposition_detail"][
        "canonical_final_strategy_authoritative"
    ] is True


def test_stale_structured_validation_still_fails_when_canonical_state_is_not_accepted() -> None:
    actual = _structured_actual(
        {
            "status": "invalid",
            "validated_record_count": 1,
            "errors": [],
        }
    )
    finalizer = dict(actual.query_trace["finalizer"])
    finalizer.update(
        {
            "legacy_strategy": "source_quality_degraded",
            "claim_evidence": {
                "accepted": False,
                "citations_valid": True,
                "required_slot_ids": ["slot-name", "slot-role"],
                "satisfied_slot_ids": ["slot-name"],
                "missing_slot_ids": ["slot-role"],
                "claims": [
                    {
                        "support_state": "supported",
                        "evidence_edges": [{"source_unit_id": "row-1:name"}],
                    }
                ],
            },
        }
    )
    actual = actual.model_copy(
        update={"query_trace": {"finalizer": finalizer}}
    )

    normalized = reconcile_actual_run(actual)

    assert normalized.status == "structured_validation_failure"


def test_accepted_flag_cannot_override_an_unsupported_canonical_claim() -> None:
    actual = _structured_actual(
        {"status": "invalid", "validated_record_count": 1, "errors": []}
    )
    finalizer = dict(actual.query_trace["finalizer"])
    finalizer.update(
        {
            "legacy_strategy": "source_quality_degraded",
            "claim_evidence": {
                "accepted": True,
                "citations_valid": True,
                "scope_covered": True,
                "required_slot_ids": ["slot-name"],
                "satisfied_slot_ids": ["slot-name"],
                "missing_slot_ids": [],
                "claims": [
                    {
                        "support_state": "unsupported",
                        "evidence_edges": [{"source_unit_id": "row-1:name"}],
                    }
                ],
            },
            "acceptance": {
                "grounded": True,
                "citation_valid": True,
                "query_satisfied": True,
                "scope_covered": True,
                "answer_coherent": True,
                "source_quality": "degraded",
                "passed": False,
                "failure_reason": "source_quality_degraded",
            },
        }
    )
    actual = actual.model_copy(
        update={"query_trace": {"finalizer": finalizer}}
    )

    normalized = reconcile_actual_run(actual)

    assert normalized.status == "structured_validation_failure"


def test_v21_invalid_citation_ownership_still_fails() -> None:
    actual = reconcile_actual_run(
        _structured_actual(
            {
                "status": "complete",
                "validated_record_count": 1,
                "errors": [],
                "completeness": {"status": "complete"},
            },
            evidence=[_evidence("doc", "run", "Alice is an Analyst")],
            citations=[
                CitationRecord(
                    citation_id="[1]",
                    document_id="other-doc",
                    evidence_ids=["doc-run"],
                    source_owned=False,
                )
            ],
        )
    )
    result = build_case_result(
        _case(expected_behavior=ExpectedBehavior(expected_facts=["Alice"], expected_abstention=False)),
        actual,
    )

    assert next(item for item in result.metrics if item.metric_id == "citation_source_ownership").status is OutcomeStatus.FAIL


def test_active_run_isolation_is_per_document_for_one_document() -> None:
    case = _case(document_ids=["doc-a"])
    actual = _actual(
        [_evidence("doc-a", "run-a")],
        metadata={"active_ingestion_runs_by_document": {"doc-a": "run-a"}},
    )

    metric = active_ingestion_run_isolation(case, actual)

    assert metric.status is OutcomeStatus.PASS
    assert metric.metadata["expected_by_document"] == {"doc-a": "run-a"}
    assert metric.metadata["observed_by_document"] == {"doc-a": ["run-a"]}


def test_active_run_isolation_fails_for_stale_same_document_run() -> None:
    case = _case(document_ids=["doc-a"])
    actual = _actual(
        [_evidence("doc-a", "stale-run")],
        metadata={"active_ingestion_runs_by_document": {"doc-a": "active-run"}},
    )

    metric = active_ingestion_run_isolation(case, actual)

    assert metric.status is OutcomeStatus.FAIL
    assert metric.metadata["mismatches"]["doc-a"] == {
        "expected": "active-run",
        "observed": ["stale-run"],
    }


def test_active_run_isolation_allows_distinct_valid_runs_per_document() -> None:
    case = _case(document_ids=["doc-a", "doc-b"])
    actual = _actual(
        [_evidence("doc-a", "run-a"), _evidence("doc-b", "run-b")],
        metadata={
            "active_ingestion_runs_by_document": {
                "doc-a": "run-a",
                "doc-b": "run-b",
            }
        },
    )

    metric = active_ingestion_run_isolation(case, actual)

    assert metric.status is OutcomeStatus.PASS


def test_active_run_isolation_fails_when_one_document_is_stale() -> None:
    case = _case(document_ids=["doc-a", "doc-b"])
    actual = _actual(
        [_evidence("doc-a", "run-a"), _evidence("doc-b", "stale-run")],
        metadata={
            "active_ingestion_runs_by_document": {
                "doc-a": "run-a",
                "doc-b": "run-b",
            }
        },
    )

    metric = active_ingestion_run_isolation(case, actual)

    assert metric.status is OutcomeStatus.FAIL
    assert "doc-b" in metric.metadata["mismatches"]


def test_active_run_isolation_skips_missing_document_mapping() -> None:
    case = _case(document_ids=["doc-a"])
    actual = _actual([_evidence("doc-a", "observed-run")])

    metric = active_ingestion_run_isolation(case, actual)

    assert metric.status is OutcomeStatus.SKIPPED
    assert metric.metadata["unavailable_documents"] == ["doc-a"]


def _metric(name: str, score: float | None, *, error: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        score=score,
        reason=None,
        success=score is not None,
        threshold=0.0,
        error=error,
    )


def test_deepeval_normalization_handles_duplicate_missing_error_and_reordered_rows() -> None:
    result = SimpleNamespace(
        test_results=[
            SimpleNamespace(
                name="test_case_2",
                metrics_data=[_metric("Faithfulness", 0.5)],
            ),
            SimpleNamespace(
                name="test_case_0",
                metrics_data=[
                    _metric(
                        "Faithfulness",
                        None,
                        error="ValueError: invalid JSON",
                    )
                ],
            ),
            SimpleNamespace(
                name="test_case_0",
                metrics_data=[_metric("Faithfulness", 0.25)],
            ),
            SimpleNamespace(
                name="test_case_3",
                metrics_data=[_metric("Faithfulness", 1.0)],
            ),
        ]
    )
    adapter = DeepEvalAdapter()
    case_ids = ["CASE-A", "CASE-B", "CASE-C", "CASE-D"]

    rows, accounting = adapter._normalize_case_scores(result, ["faithfulness"], case_ids)
    metric = adapter._extract_scores(result, ["faithfulness"], case_ids)

    assert [row["case_id"] for row in rows] == case_ids
    assert len(rows) == 4
    assert all(set(row["metrics"]) == {"faithfulness"} for row in rows)
    assert rows[0]["metrics"]["faithfulness"]["score"] == 0.25
    assert rows[1]["metrics"]["faithfulness"]["error"] == "metric result missing"
    assert rows[2]["metrics"]["faithfulness"]["score"] == 0.5
    assert accounting["faithfulness"]["case_count"] == 4
    assert accounting["faithfulness"]["raw_metric_row_count"] == 4
    assert accounting["faithfulness"]["duplicate_metric_row_count"] == 1
    assert accounting["faithfulness"]["numeric_case_count"] == 3
    assert accounting["faithfulness"]["missing_case_count"] == 1
    assert metric[0].metadata["case_count"] == 4
    assert metric[0].metadata["numeric_case_count"] == 3
    assert metric[0].metadata["missing_case_count"] == 1


def test_deepeval_live_and_calibration_partitions_do_not_mix_case_ids() -> None:
    result = SimpleNamespace(
        test_results=[
            SimpleNamespace(name="test_case_0", metrics_data=[_metric("Faithfulness", 1.0)]),
            SimpleNamespace(name="test_case_1", metrics_data=[_metric("Faithfulness", 0.0)]),
        ]
    )
    adapter = DeepEvalAdapter()

    live_rows = adapter._case_scores(result, ["faithfulness"], ["LIVE-001", "LIVE-002"])
    calibration_rows = adapter._case_scores(
        result, ["faithfulness"], ["LIVE-EMP-001::CAL::GOOD", "LIVE-EMP-001::CAL::BAD"]
    )

    assert [row["case_id"] for row in live_rows] == ["LIVE-001", "LIVE-002"]
    assert [row["case_id"] for row in calibration_rows] == [
        "LIVE-EMP-001::CAL::GOOD",
        "LIVE-EMP-001::CAL::BAD",
    ]
    assert not set(row["case_id"] for row in live_rows) & set(
        row["case_id"] for row in calibration_rows
    )
