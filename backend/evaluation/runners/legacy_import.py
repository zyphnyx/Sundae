"""Read-only import of current Sundae evaluation artifacts.

The importer lets the new artifact format preserve an existing baseline even
when the old runner did not record canonical evidence text.  It never calls
Supabase and never changes the legacy artifact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation.core.models import (
    ActualRun,
    CaseResult,
    CitationRecord,
    DataOrigin,
    EvaluationCase,
    EvaluationOutcome,
    EvidenceExpectation,
    EvidenceRecord,
    ExpectedBehavior,
    MetricResult,
    OutcomeStatus,
    ProvenanceRecord,
    ResultClassification,
    StructuralTrace,
)


def _read(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"legacy artifact {path} must be an object")
    return payload


def _safe_status(value: Any, *, fallback: OutcomeStatus = OutcomeStatus.SKIPPED) -> OutcomeStatus:
    if isinstance(value, OutcomeStatus):
        return value
    try:
        return OutcomeStatus(str(value))
    except ValueError:
        return fallback


def _latency_total(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("total")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _flatten_pages(value: Any) -> list[int]:
    """Flatten legacy page lists such as ``[[4, 4], [4, 5]]``."""

    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        pages: list[int] = []
        for item in value:
            pages.extend(_flatten_pages(item))
        return pages
    try:
        page = int(value)
    except (TypeError, ValueError):
        return []
    return [page] if page >= 1 else []


def _page_ranges(value: Any) -> list[tuple[int, int]]:
    """Preserve one page span per evidence item where the legacy shape allows it."""

    if isinstance(value, dict):
        start = _flatten_pages(value.get("start") or value.get("page_start"))
        end = _flatten_pages(value.get("end") or value.get("page_end"))
        if start or end:
            first = start[0] if start else end[0]
            last = end[-1] if end else first
            return [(first, last)]
        return []
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if not items:
            return []
        if all(not isinstance(item, (list, tuple, set, dict)) for item in items):
            pages = _flatten_pages(items)
            return [(pages[0], pages[-1])] if pages else []
        ranges: list[tuple[int, int]] = []
        for item in items:
            ranges.extend(_page_ranges(item))
        return ranges
    pages = _flatten_pages(value)
    return [(pages[0], pages[-1])] if pages else []


def _cloud_trace(group: str, raw: dict[str, Any], operation_payload: dict[str, Any]) -> dict[str, Any]:
    """Keep trace metadata useful without duplicating large legacy answers/evidence."""

    structural_keys = (
        "scope_id",
        "container_scope_id",
        "heading",
        "kind",
        "ordinal",
        "pages",
        "boundary_complete",
        "start",
        "end",
        "parent_count",
        "slice_count",
        "chars",
        "continuation_heading_count",
    )
    operation_keys = (
        "operation",
        "locator_status",
        "resolution_count",
        "navigation_status",
        "reason_code",
        "generation_strategy",
        "window_count",
        "context_chars",
        "group_count",
        "final_strategy",
        "citations",
        "grounded",
        "citation_valid",
        "query_satisfied",
        "scope_covered",
        "answer_coherent",
        "source_quality",
        "source_quality_score",
        "source_quality_reasons",
        "status",
        "passed",
        "failure_reason",
        "latency_seconds",
    )
    return {
        "legacy_group": group,
        "structural": {key: raw[key] for key in structural_keys if key in raw},
        "operation": {key: operation_payload[key] for key in operation_keys if key in operation_payload},
    }


def _legacy_case_result(
    case: EvaluationCase,
    actual: ActualRun,
    *,
    status: OutcomeStatus,
    metric_id: str,
    reason: str | None,
    metadata: dict[str, Any] | None = None,
) -> CaseResult:
    metric = MetricResult(
        metric_id=metric_id,
        owner="sundae",
        status=status,
        score=1.0 if status is OutcomeStatus.PASS else 0.0 if status is OutcomeStatus.FAIL else None,
        reason=reason,
        first_failing_layer="legacy_validator" if status is OutcomeStatus.FAIL else None,
        metadata=metadata or {},
    )
    classification = (
        ResultClassification.SOFTWARE_DEFECT
        if status is OutcomeStatus.FAIL
        else ResultClassification.SOURCE_LIMITED
        if status is OutcomeStatus.DEGRADED
        else ResultClassification.UNKNOWN
    )
    return CaseResult(
        case=case,
        actual_run=actual,
        metrics=[metric],
        outcome=EvaluationOutcome(
            status=status,
            classification=classification,
            reason=reason,
            first_failing_layer=metric.first_failing_layer,
            metric_ids=[metric_id],
        ),
    )


def _manifest_cases(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    payload = _read(path)
    return {
        str(item.get("id")): item
        for item in payload.get("cases", [])
        if isinstance(item, dict) and item.get("id")
    }


def import_quality_artifact(
    path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> list[CaseResult]:
    payload = _read(path)
    manifest_cases = _manifest_cases(manifest_path)
    corpus = {
        str(item.get("alias")): str(item.get("filename"))
        for item in (_read(manifest_path).get("corpus", []) if manifest_path else [])
        if isinstance(item, dict)
    }
    results: list[CaseResult] = []
    for raw in payload.get("results", []):
        if not isinstance(raw, dict):
            continue
        case_id = str(raw.get("id") or "legacy-case")
        expectation = manifest_cases.get(case_id, {})
        targets = expectation.get("evidence_targets", [])
        evidence_expectations = [
            EvidenceExpectation(
                document_name=corpus.get(str(target.get("document_alias"))),
                pages=[int(page) for page in target.get("pages", [])],
            )
            for target in targets
            if isinstance(target, dict)
        ]
        behavior = str(expectation.get("behavior") or raw.get("behavior") or "answer")
        expected_facts = [
            str(value)
            for value in (expectation.get("exact_identifiers") or expectation.get("required_keywords") or [])
        ]
        expected_documents = [
            item.document_name for item in evidence_expectations if item.document_name
        ]
        case = EvaluationCase(
            case_id=case_id,
            dataset=str(payload.get("suite_name") or "sundae-quality-v1"),
            origin=DataOrigin.REGRESSION,
            document_ids=expected_documents,
            query=str(raw.get("question") or ""),
            operation=str(raw.get("actual_intent") or "answer"),
            expected_behavior=ExpectedBehavior(
                answer_contract=expectation.get("expected_answer_contract"),
                expected_facts=expected_facts,
                expected_evidence=evidence_expectations,
                expected_relevant_documents=expected_documents,
                required_behaviors=[behavior],
                forbidden_behaviors=[str(value) for value in expectation.get("forbidden_keywords", [])],
                expected_abstention=behavior in {"refuse", "abstain"},
            ),
            metadata={"legacy_manifest_case": expectation},
        )
        evidence: list[EvidenceRecord] = []
        for index, source in enumerate(raw.get("retrieved_sources", []), start=1):
            if not isinstance(source, dict):
                continue
            evidence_id = f"{case_id}-legacy-evidence-{index}"
            evidence.append(
                EvidenceRecord(
                    evidence_id=evidence_id,
                    text="",
                    rank=index,
                    score=source.get("score"),
                    provenance=ProvenanceRecord(
                        document_id=source.get("document_id"),
                        document_name=source.get("document_name"),
                        page_start=source.get("page_start"),
                        page_end=source.get("page_end"),
                    ),
                )
            )
        citation_count = int((raw.get("checks") or {}).get("citation_count", 0) or 0)
        citation_ok = bool((raw.get("checks") or {}).get("citation_ok", False))
        citations = [
            CitationRecord(
                citation_id=f"[{index}]",
                evidence_ids=[evidence[0].evidence_id] if evidence else [],
                source_owned=citation_ok,
            )
            for index in range(1, citation_count + 1)
        ]
        actual = ActualRun(
            run_id=f"legacy-{case_id}",
            status="refused" if behavior in {"refuse", "abstain"} and raw.get("answer") == "ไม่พบข้อมูลในเอกสาร" else behavior,
            generated_answer=raw.get("answer"),
            retrieved_evidence=evidence,
            citations=citations,
            latency={
                "retrieval_seconds": (raw.get("timings") or {}).get("planning_seconds"),
                "generation_seconds": (raw.get("timings") or {}).get("generation_seconds"),
                "evaluation_seconds": (raw.get("timings") or {}).get("finalization_seconds"),
                "total_seconds": (raw.get("timings") or {}).get("total_seconds"),
            },
            metadata={"legacy_source_text_available": False},
        )
        status = _safe_status("pass" if raw.get("passed") else "fail")
        results.append(
            _legacy_case_result(
                case,
                actual,
                status=status,
                metric_id="legacy.quality_gate",
                reason=None if status is OutcomeStatus.PASS else "; ".join(raw.get("failure_codes", [])) or "legacy quality gate failed",
                metadata={"checks": raw.get("checks", {}), "legacy_artifact": str(path)},
            )
        )
    return results


def import_cloud_validator_artifact(path: str | Path) -> list[CaseResult]:
    payload = _read(path)
    document = payload.get("document") or {}
    results: list[CaseResult] = []
    operation_groups = (
        "container_matrix",
        "leaf_sweep",
        "comparison_sweep",
        "dynamic_fact_sweep",
        "regression_controls",
        "semantic_controls",
    )
    for group in operation_groups:
        for index, raw in enumerate(payload.get(group, []) or [], start=1):
            if not isinstance(raw, dict):
                continue
            case_id = f"cloud.{group}.{index}"
            nested_operation = raw.get("operation")
            operation_payload = nested_operation if isinstance(nested_operation, dict) else raw
            raw_status = operation_payload.get("status")
            raw_passed = operation_payload.get("passed")
            fallback = (
                OutcomeStatus.PASS
                if raw_passed is True
                else OutcomeStatus.FAIL
                if raw_passed is False
                else OutcomeStatus.SKIPPED
            )
            status = _safe_status(raw_status, fallback=fallback)
            if raw_passed is False and status is OutcomeStatus.PASS:
                status = OutcomeStatus.FAIL
            query = (
                operation_payload.get("query")
                or raw.get("query")
                or raw.get("heading")
                or group
                or case_id
            )
            evidence_ids = [str(value) for value in operation_payload.get("evidence_ids", raw.get("evidence_ids", []))]
            page_ranges = _page_ranges(
                operation_payload.get(
                    "evidence_pages",
                    raw.get("evidence_pages", raw.get("pages", [])),
                )
            )
            pages = [page for page_range in page_ranges for page in page_range]
            evidence = [
                EvidenceRecord(
                    evidence_id=evidence_id,
                    text="",
                    rank=idx,
                    provenance=ProvenanceRecord(
                        document_id=document.get("id"),
                        document_name=document.get("name"),
                        page_start=(page_ranges[idx - 1][0] if idx <= len(page_ranges) else page_ranges[-1][0]) if page_ranges else None,
                        page_end=(page_ranges[idx - 1][1] if idx <= len(page_ranges) else page_ranges[-1][1]) if page_ranges else None,
                        ingestion_run_id=document.get("active_ingestion_run_id"),
                    ),
                )
                for idx, evidence_id in enumerate(evidence_ids, start=1)
            ]
            structural = StructuralTrace(
                scope_id=raw.get("scope_id") or raw.get("container_scope_id"),
                heading=raw.get("heading"),
                kind=raw.get("kind"),
                ordinal=str(raw.get("ordinal")) if raw.get("ordinal") is not None else None,
                boundary_complete=raw.get("boundary_complete"),
                selected_pages=pages,
                selected_evidence_ids=evidence_ids,
                navigation_status=operation_payload.get("navigation_status") or raw.get("navigation_status"),
                trace=_cloud_trace(group, raw, operation_payload),
            )
            actual = ActualRun(
                run_id=f"legacy-cloud-{case_id}",
                status=status.value,
                reason=operation_payload.get("failure_reason")
                or operation_payload.get("reason_code")
                or raw.get("failure_reason")
                or raw.get("reason_code"),
                retrieved_evidence=evidence,
                structural_trace=structural,
                generated_answer=operation_payload.get("final_answer")
                or operation_payload.get("raw_answer")
                or raw.get("final_answer")
                or raw.get("raw_answer"),
                metadata={
                    "legacy_source": str(path),
                    "legacy_group": group,
                    "legacy_failure_evidence_present": bool(
                        operation_payload.get("failure_evidence") or raw.get("failure_evidence")
                    ),
                },
                latency={"total_seconds": _latency_total(operation_payload.get("latency_seconds", raw.get("latency_seconds")))},
            )
            case = EvaluationCase(
                case_id=case_id,
                dataset="cloud-structural-validator",
                origin=DataOrigin.REGRESSION,
                document_ids=[str(document.get("id"))] if document.get("id") else [],
                query=str(query),
                operation=str(operation_payload.get("operation") or group),
                expected_behavior=ExpectedBehavior(),
                metadata={"legacy_group": group},
            )
            results.append(
                _legacy_case_result(
                    case,
                    actual,
                    status=status,
                    metric_id="legacy.cloud_validator",
                    reason=actual.reason,
                    metadata={"legacy_group": group, "legacy_artifact": str(path)},
                )
            )
    return results


def import_legacy_artifact(
    path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> list[CaseResult]:
    payload = _read(path)
    if "results" in payload and "suite_name" in payload:
        return import_quality_artifact(path, manifest_path=manifest_path)
    if "summary" in payload and "container_matrix" in payload:
        return import_cloud_validator_artifact(path)
    raise ValueError(f"unsupported legacy evaluation artifact: {path}")


__all__ = ["import_cloud_validator_artifact", "import_legacy_artifact", "import_quality_artifact"]
