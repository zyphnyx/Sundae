"""Exact invariants owned by Sundae.

These checks do not use an LLM judge.  They are intentionally conservative:
when an expectation is absent, the metric is marked ``skipped`` rather than
inventing a value.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from evaluation.core.models import (
    ActualRun,
    CaseResult,
    EvaluationCase,
    EvaluationOutcome,
    EvidenceExpectation,
    MetricResult,
    OutcomeStatus,
    ResultClassification,
)


NOT_FOUND_MARKERS = (
    "ไม่พบข้อมูลในเอกสาร",
    "ไม่พบข้อมูล",
    "ข้อมูลไม่เพียงพอ",
    "not found",
    "no information",
    "cannot answer",
)


def normalize_text(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", value or "")
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text


def _metric(
    metric_id: str,
    status: OutcomeStatus,
    *,
    score: float | None = None,
    reason: str | None = None,
    first_failing_layer: str | None = None,
    metadata: dict | None = None,
) -> MetricResult:
    return MetricResult(
        metric_id=metric_id,
        owner="sundae",
        status=status,
        score=score,
        reason=reason,
        first_failing_layer=first_failing_layer,
        metadata=metadata or {},
    )


def _is_not_found(actual: ActualRun) -> bool:
    answer = normalize_text(actual.generated_answer)
    return actual.status in {"not_found", "abstained", "refused"} or any(
        normalize_text(marker) in answer for marker in NOT_FOUND_MARKERS
    )


def _pages(actual: ActualRun) -> set[int]:
    pages: set[int] = set()
    for evidence in actual.retrieved_evidence:
        start = evidence.provenance.page_start
        end = evidence.provenance.page_end or start
        if start is not None and end is not None:
            pages.update(range(start, end + 1))
    return pages


def _documents(actual: ActualRun) -> set[str]:
    values: set[str] = set()
    for evidence in actual.retrieved_evidence:
        provenance = evidence.provenance
        for value in (provenance.document_id, provenance.document_name):
            if value:
                values.add(value)
    return values


def _evidence_text(actual: ActualRun) -> str:
    return normalize_text("\n".join(e.text for e in actual.retrieved_evidence))


def false_not_found(case: EvaluationCase, actual: ActualRun) -> MetricResult:
    expected = case.expected_behavior
    if expected.expected_abstention is not False and not expected.expected_facts:
        return _metric("false_not_found", OutcomeStatus.SKIPPED, reason="no answerable expectation")
    if _is_not_found(actual):
        return _metric(
            "false_not_found",
            OutcomeStatus.FAIL,
            score=0.0,
            reason="answerable case returned an abstention/not-found result",
            first_failing_layer="generation",
        )
    return _metric("false_not_found", OutcomeStatus.PASS, score=1.0)


def required_operand_coverage(case: EvaluationCase, actual: ActualRun) -> MetricResult:
    required = [normalize_text(value) for value in case.expected_behavior.expected_facts if value]
    if not required:
        return _metric("required_operand_coverage", OutcomeStatus.SKIPPED, reason="no required facts")
    answer = normalize_text(actual.generated_answer)
    found = [value for value in required if value in answer]
    score = len(found) / len(required)
    status = OutcomeStatus.PASS if score == 1.0 else OutcomeStatus.FAIL
    return _metric(
        "required_operand_coverage",
        status,
        score=score,
        reason=None if status is OutcomeStatus.PASS else f"missing {len(required) - len(found)} required fact(s)",
        first_failing_layer="generation" if status is OutcomeStatus.FAIL else None,
        metadata={"required": required, "found": found},
    )


def evidence_expectation_coverage(
    case: EvaluationCase, actual: ActualRun
) -> MetricResult:
    expectations = case.expected_behavior.expected_evidence
    if not expectations:
        return _metric("evidence_expectation_coverage", OutcomeStatus.SKIPPED, reason="no evidence expectation")
    pages = _pages(actual)
    documents = _documents(actual)
    evidence_text = _evidence_text(actual)
    covered = 0
    details: list[dict] = []
    for expectation in expectations:
        document_ok = not (expectation.document_id or expectation.document_name) or bool(
            {expectation.document_id, expectation.document_name} & documents
        )
        page_ok = not expectation.pages or bool(set(expectation.pages) & pages)
        fragment_ok = not expectation.text_fragments or all(
            normalize_text(fragment) in evidence_text for fragment in expectation.text_fragments
        )
        ok = document_ok and page_ok and fragment_ok
        covered += int(ok)
        details.append({"ok": ok, "document": document_ok, "page": page_ok, "fragment": fragment_ok})
    score = covered / len(expectations)
    status = OutcomeStatus.PASS if score == 1.0 else OutcomeStatus.FAIL
    return _metric(
        "evidence_expectation_coverage",
        status,
        score=score,
        reason=None if status is OutcomeStatus.PASS else "expected evidence was not discoverable",
        first_failing_layer="retrieval" if status is OutcomeStatus.FAIL else None,
        metadata={"details": details, "pages": sorted(pages), "documents": sorted(documents)},
    )


def citation_source_ownership(case: EvaluationCase, actual: ActualRun) -> MetricResult:
    if not case.expected_behavior.expected_evidence and not actual.citations:
        return _metric("citation_source_ownership", OutcomeStatus.SKIPPED, reason="no citation contract")
    evidence_by_id = {item.evidence_id: item for item in actual.retrieved_evidence}
    if not actual.citations:
        return _metric(
            "citation_source_ownership",
            OutcomeStatus.FAIL,
            score=0.0,
            reason="citation contract exists but the run emitted no citations",
            first_failing_layer="generation",
        )
    owned = 0
    details: list[dict] = []
    for citation in actual.citations:
        linked = [evidence_by_id[evidence_id] for evidence_id in citation.evidence_ids if evidence_id in evidence_by_id]
        linked_documents = {
            value
            for evidence in linked
            for value in (evidence.provenance.document_id, evidence.provenance.document_name)
            if value
        }
        document_ok = not citation.document_id and not citation.document_name or bool(
            {citation.document_id, citation.document_name} & linked_documents
        )
        owned_flag = citation.source_owned is not False
        ok = bool(linked) and document_ok and owned_flag
        owned += int(ok)
        details.append({"citation_id": citation.citation_id, "owned": ok})
    score = owned / len(actual.citations)
    status = OutcomeStatus.PASS if score == 1.0 else OutcomeStatus.FAIL
    return _metric(
        "citation_source_ownership",
        status,
        score=score,
        reason=None if status is OutcomeStatus.PASS else "one or more citations do not own a retrieved source",
        first_failing_layer="generation" if status is OutcomeStatus.FAIL else None,
        metadata={"details": details},
    )


def active_ingestion_run_isolation(case: EvaluationCase, actual: ActualRun) -> MetricResult:
    expected_run = case.expected_behavior.active_ingestion_run_id or actual.active_ingestion_run_id
    if not expected_run:
        return _metric("active_ingestion_run_isolation", OutcomeStatus.SKIPPED, reason="active ingestion run is not declared")
    observed = {
        evidence.provenance.ingestion_run_id
        for evidence in actual.retrieved_evidence
        if evidence.provenance.ingestion_run_id
    }
    if not observed:
        return _metric("active_ingestion_run_isolation", OutcomeStatus.SKIPPED, reason="evidence has no ingestion provenance")
    ok = observed == {expected_run}
    return _metric(
        "active_ingestion_run_isolation",
        OutcomeStatus.PASS if ok else OutcomeStatus.FAIL,
        score=1.0 if ok else 0.0,
        reason=None if ok else f"observed ingestion runs {sorted(observed)}; expected {expected_run}",
        first_failing_layer="retrieval" if not ok else None,
        metadata={"expected": expected_run, "observed": sorted(observed)},
    )


def structural_scope_coverage(case: EvaluationCase, actual: ActualRun) -> MetricResult:
    expected = case.expected_behavior.expected_structural_scope
    trace = actual.structural_trace
    if expected is None or trace is None:
        return _metric("structural_scope_coverage", OutcomeStatus.SKIPPED, reason="no structural expectation")
    checks = {
        "scope_id": not expected.scope_id or expected.scope_id == trace.scope_id,
        "heading": not expected.heading or normalize_text(expected.heading) == normalize_text(trace.heading),
        "kind": not expected.kind or expected.kind == trace.kind,
        "ordinal": not expected.ordinal or expected.ordinal == trace.ordinal,
        "pages": not expected.pages or set(expected.pages).issubset(set(trace.selected_pages)),
    }
    score = sum(checks.values()) / len(checks)
    ok = score == 1.0
    return _metric(
        "structural_scope_coverage",
        OutcomeStatus.PASS if ok else OutcomeStatus.FAIL,
        score=score,
        reason=None if ok else "structural expectation was only partially covered",
        first_failing_layer="structural_navigation" if not ok else None,
        metadata={"checks": checks},
    )


def structural_boundary_isolation(case: EvaluationCase, actual: ActualRun) -> MetricResult:
    expected = case.expected_behavior.expected_structural_scope
    trace = actual.structural_trace
    if expected is None or expected.boundary_required is not True or trace is None:
        return _metric("structural_boundary_isolation", OutcomeStatus.SKIPPED, reason="no boundary contract")
    ok = trace.boundary_complete is True
    return _metric(
        "structural_boundary_isolation",
        OutcomeStatus.PASS if ok else OutcomeStatus.FAIL,
        score=1.0 if ok else 0.0,
        reason=None if ok else "structural trace did not establish an isolated boundary",
        first_failing_layer="structural_navigation" if not ok else None,
    )


def abstention_correctness(case: EvaluationCase, actual: ActualRun) -> MetricResult:
    expected = case.expected_behavior.expected_abstention
    if expected is None:
        return _metric("abstention_correctness", OutcomeStatus.SKIPPED, reason="no abstention expectation")
    observed = _is_not_found(actual)
    ok = observed is expected
    return _metric(
        "abstention_correctness",
        OutcomeStatus.PASS if ok else OutcomeStatus.FAIL,
        score=1.0 if ok else 0.0,
        reason=None if ok else f"expected abstention={expected}, observed={observed}",
        first_failing_layer="generation" if not ok else None,
    )


def evaluate_case(case: EvaluationCase, actual: ActualRun | None) -> list[MetricResult]:
    if actual is None:
        return [
            _metric(
                "actual_run_present",
                OutcomeStatus.SKIPPED,
                reason="case has no actual RAG run; valid for parsing-only evaluation",
            )
        ]
    return [
        false_not_found(case, actual),
        required_operand_coverage(case, actual),
        evidence_expectation_coverage(case, actual),
        citation_source_ownership(case, actual),
        active_ingestion_run_isolation(case, actual),
        structural_scope_coverage(case, actual),
        structural_boundary_isolation(case, actual),
        abstention_correctness(case, actual),
    ]


def summarize_case_outcome(case: EvaluationCase, metrics: Iterable[MetricResult]) -> EvaluationOutcome:
    metric_list = list(metrics)
    failures = [metric for metric in metric_list if metric.status is OutcomeStatus.FAIL]
    degradations = [metric for metric in metric_list if metric.status is OutcomeStatus.DEGRADED]
    applicable = [
        metric
        for metric in metric_list
        if metric.status not in {OutcomeStatus.SKIPPED, OutcomeStatus.UNAVAILABLE}
    ]
    if failures:
        first = next((metric.first_failing_layer for metric in failures if metric.first_failing_layer), None)
        return EvaluationOutcome(
            status=OutcomeStatus.FAIL,
            classification=ResultClassification.SOFTWARE_DEFECT,
            reason=failures[0].reason or "deterministic invariant failed",
            first_failing_layer=first,
            metric_ids=[metric.metric_id for metric in failures],
        )
    if degradations:
        return EvaluationOutcome(
            status=OutcomeStatus.DEGRADED,
            classification=ResultClassification.SOURCE_LIMITED,
            reason=degradations[0].reason or "evaluation was degraded",
            metric_ids=[metric.metric_id for metric in degradations],
        )
    if not applicable:
        return EvaluationOutcome(
            status=OutcomeStatus.SKIPPED,
            classification=ResultClassification.UNKNOWN,
            reason="no applicable deterministic invariants",
        )
    return EvaluationOutcome(
        status=OutcomeStatus.PASS,
        classification=ResultClassification.UNKNOWN,
        metric_ids=[metric.metric_id for metric in metric_list if metric.status is OutcomeStatus.PASS],
    )


def build_case_result(case: EvaluationCase, actual: ActualRun | None) -> CaseResult:
    metrics = evaluate_case(case, actual)
    return CaseResult(case=case, actual_run=actual, metrics=metrics, outcome=summarize_case_outcome(case, metrics))


__all__ = [
    "build_case_result",
    "evaluate_case",
    "normalize_text",
    "summarize_case_outcome",
]
