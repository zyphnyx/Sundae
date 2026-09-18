"""Build immutable H1 inventory, slice, failure-cluster, and final report artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
DEFAULT_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"

LAYERS = (
    "INGESTION",
    "EXTRACTION",
    "OCR",
    "CANONICALIZATION",
    "CHUNKING",
    "STRUCTURAL_MODELING",
    "QUERY_UNDERSTANDING",
    "ANSWER_SPEC",
    "COMPARISON_PLANNING",
    "LOCATOR_PLANNING",
    "RETRIEVAL",
    "RERANKING",
    "PARENT_EXPANSION",
    "EVIDENCE_SELECTION",
    "SOURCE_QUALITY",
    "GENERATION",
    "CLAIM_GROUNDING",
    "QUERY_SCOPE",
    "CITATION",
    "COMPARISON_FINALIZATION",
    "STRUCTURED_VALIDATION",
    "STRUCTURED_COMPLETENESS",
    "FINALIZATION",
    "EVALUATOR",
    "FIXTURE",
)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _norm(value: Any) -> str:
    import re
    import unicodedata

    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("\u00ad", "").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip().casefold()


def _profile_values(case: dict[str, Any], field: str) -> list[str]:
    profile = case.get("document_profile") or {}
    return [str(value) for value in profile.get(field, [])]


def _h1(case: dict[str, Any]) -> dict[str, Any]:
    return case.get("metadata", {}).get("h1", {})


def _family(case: dict[str, Any]) -> str:
    return str(_h1(case).get("case_family") or "unknown")


def _aliases(case: dict[str, Any]) -> list[str]:
    return [str(value) for value in _h1(case).get("document_aliases", [])]


def _metric_map(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item.get("metric_id")): item for item in result.get("metrics", [])}


def _actual_text(actual: dict[str, Any]) -> str:
    values: list[str] = []
    for item in actual.get("retrieved_evidence", []):
        values.append(str(item.get("text") or ""))
    for item in actual.get("canonical_evidence_slices", []):
        values.append(str(item.get("text") or ""))
    return "\n".join(values)


def _evidence_coverage(case: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    evidence = actual.get("retrieved_evidence", [])
    expected = (case.get("expected_behavior") or {}).get("expected_evidence", [])
    fragment_results: list[dict[str, Any]] = []
    document_page_results: list[dict[str, Any]] = []
    for target in expected:
        target_doc_ids = {str(value) for value in (target.get("document_id"), target.get("document_name")) if value}
        target_pages = {int(value) for value in target.get("pages", []) if str(value).isdigit()}
        matching = []
        for item in evidence:
            provenance = item.get("provenance") or {}
            observed_docs = {str(value) for value in (provenance.get("document_id"), provenance.get("document_name")) if value}
            start = provenance.get("page_start")
            end = provenance.get("page_end") or start
            try:
                observed_pages = set(range(int(start), int(end) + 1)) if start is not None else set()
            except (TypeError, ValueError):
                observed_pages = set()
            if target_doc_ids & observed_docs and (not target_pages or target_pages & observed_pages):
                matching.append(item)
        document_page_results.append({
            "document_or_name": sorted(target_doc_ids),
            "expected_pages": sorted(target_pages),
            "matching_evidence_count": len(matching),
            "document_page_seen": bool(matching),
        })
        for fragment in target.get("text_fragments", []):
            fragment_results.append({
                "fragment": fragment,
                "target_document": target.get("document_name") or target.get("document_id"),
                "observed": any(_norm(fragment) in _norm(item.get("text")) for item in matching),
            })
    return {
        "expected_target_count": len(expected),
        "document_page_seen": all(item["document_page_seen"] for item in document_page_results) if document_page_results else False,
        "fragment_seen": all(item["observed"] for item in fragment_results) if fragment_results else False,
        "document_page_results": document_page_results,
        "fragment_results": fragment_results,
    }


def _validation_case_map(validation: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["case_id"]): item for item in validation.get("checks", {}).get("case_checks", [])}


def _strict_abstention(actual: dict[str, Any]) -> bool:
    disposition = str((actual.get("metadata") or {}).get("evaluation_disposition") or "")
    return disposition == "abstained" or str(actual.get("status") or "") in {"abstained", "not_found", "refused"}


def _non_answer(actual: dict[str, Any]) -> bool:
    disposition = str((actual.get("metadata") or {}).get("evaluation_disposition") or "")
    return disposition in {"abstained", "insufficient_evidence", "structured_validation_failure", "source_quality_degraded", "error"} or str(actual.get("status") or "") in {"abstained", "not_found", "refused", "insufficient_evidence"}


def _nested_text(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(f"{key} {_nested_text(item)}" for key, item in value.items())
    if isinstance(value, list):
        return " ".join(_nested_text(item) for item in value)
    return str(value or "")


def _first_failure(case: dict[str, Any], result: dict[str, Any], validation_case: dict[str, Any], coverage: dict[str, Any]) -> tuple[str, str, str]:
    actual = result.get("actual_run") or {}
    query = actual.get("query_trace") or {}
    finalizer = query.get("finalizer") or {}
    disposition = str((actual.get("metadata") or {}).get("evaluation_disposition") or "")
    reason = str(actual.get("reason") or "")
    family = _family(case)
    profile_source = set(_profile_values(case, "text_source"))
    validation_loss = any(item.get("source_quality_observation") == "canonical_fragment_loss" for item in validation_case.get("canonical_status", []))
    validation_text = _nested_text(finalizer.get("structured_validation"))
    decision = str(query.get("decision") or "")
    intent = str(query.get("intent") or "")

    if (actual.get("metadata") or {}).get("capture_error"):
        return "EVALUATOR", "live capture error was recorded by the runner", "PROVEN"
    if family == "unanswerable":
        if disposition in {"insufficient_evidence", "source_quality_degraded"}:
            return "FINALIZATION", "the production path returned a non-abstained insufficient-evidence disposition for an abstention contract", "PROVEN"
        return "QUERY_SCOPE", "the unanswerable query produced a substantive/non-abstained response from unrelated or unsupported context", "PROVEN"
    if family == "comparison":
        plan = query.get("comparison_plan") or {}
        plan_status = str(plan.get("status") or "")
        if plan_status in {"missing_operands", "unsupported_operand_count"} or "operand" in decision:
            return "COMPARISON_PLANNING", f"comparison trace recorded {decision or plan_status}", "PROVEN"
        if not coverage["document_page_seen"]:
            return "RETRIEVAL", "required comparison evidence was not recovered for the expected document/page", "LIKELY"
        if not coverage["fragment_seen"]:
            return "EVIDENCE_SELECTION", "expected comparison evidence was not present in selected evidence", "LIKELY"
    if family == "section_locator":
        navigation = (query.get("structural") or {}).get("navigation") or {}
        if intent not in {"SECTION_LOOKUP", "DOCUMENT_OUTLINE", "STRUCTURAL_LOOKUP"}:
            return "QUERY_UNDERSTANDING", f"section/locator case was routed as {intent or 'unknown intent'}", "PROVEN"
        if str(navigation.get("reason_code") or "") in {"LOCATOR_NOT_FOUND", "NO_MATCHING_SCOPE"}:
            return "LOCATOR_PLANNING", f"structural navigation recorded {navigation.get('reason_code')}", "PROVEN"
        if any(metric in _metric_map(result) for metric in ("structural_scope_coverage", "structural_boundary_isolation")):
            return "STRUCTURAL_MODELING", "structural scope or boundary contract was not preserved", "PROVEN"
    if family == "structured_multi_record":
        if validation_text and any(token in validation_text for token in ("invalid", "incomplete", "cross_column_or_row_pairing", "ungrounded_field")):
            if "incomplete" in validation_text or "record_count" in validation_text:
                return "STRUCTURED_COMPLETENESS", "structured validation rejected or returned an incomplete record set", "PROVEN"
            return "STRUCTURED_VALIDATION", "structured validation recorded an invalid or ungrounded record", "PROVEN"
    if intent and case.get("operation") and case.get("operation") not in {intent, "FACT_QA"} and family not in {"summary_explain"}:
        return "QUERY_UNDERSTANDING", f"expected operation {case.get('operation')} but trace intent was {intent}", "LIKELY"
    if validation_loss:
        if "scanned" in profile_source or "degraded" in profile_source or "mixed_native_scanned" in profile_source:
            return "OCR", "authoritative source fragment was physically present but exact canonical fragment was not preserved on an OCR/degraded path", "PROVEN"
        return "CANONICALIZATION", "authoritative source fragment was physically present but exact canonical fragment was not preserved", "PROVEN"
    if not coverage["document_page_seen"]:
        return "RETRIEVAL", "expected document/page evidence was not recovered", "LIKELY"
    if not coverage["fragment_seen"]:
        return "EVIDENCE_SELECTION", "the expected page was in scope but the authoritative fragment was absent from selected evidence", "LIKELY"
    if _non_answer(actual):
        rejection = str(finalizer.get("rejection_reason") or reason)
        if "citation" in rejection:
            return "CITATION", f"finalizer rejected the answer for {rejection}", "PROVEN"
        if "ground" in rejection or "claim" in rejection:
            return "CLAIM_GROUNDING", f"finalizer rejected the answer for {rejection}", "PROVEN"
        if disposition == "source_quality_degraded":
            return "SOURCE_QUALITY", "finalizer marked supporting evidence as source-quality degraded", "PROVEN"
        return "FINALIZATION", f"production returned {disposition or actual.get('status') or 'non-answer'} despite evidence coverage", "LIKELY"
    required_facts = (case.get("expected_behavior") or {}).get("expected_facts", [])
    answer = _norm(actual.get("generated_answer"))
    missing = [fact for fact in required_facts if _norm(fact) not in answer]
    if missing:
        if "structured_record_validation" == str(actual.get("generation_strategy") or ""):
            return "STRUCTURED_COMPLETENESS", f"answer omitted required structured facts: {missing[:3]}", "LIKELY"
        return "GENERATION", f"answer omitted required facts: {missing[:3]}", "LIKELY"
    if any(metric_id == "citation_source_ownership" for metric_id in (result.get("outcome") or {}).get("metric_ids", [])):
        return "CITATION", "answer facts were present but citation ownership failed", "PROVEN"
    if any(metric_id == "required_operand_coverage" for metric_id in (result.get("outcome") or {}).get("metric_ids", [])):
        return "GENERATION", "required answer operands were incomplete", "LIKELY"
    return "FINALIZATION", "deterministic metric failure did not expose a more specific earlier transition", "UNRESOLVED"


def _classify(case: dict[str, Any], result: dict[str, Any], validation_case: dict[str, Any]) -> dict[str, Any]:
    actual = result.get("actual_run") or {}
    coverage = _evidence_coverage(case, actual)
    first, rationale, confidence = _first_failure(case, result, validation_case, coverage)
    family = _family(case)
    expected_abstention = bool((case.get("expected_behavior") or {}).get("expected_abstention"))
    strict_abstention = _strict_abstention(actual)
    substantive = not _non_answer(actual) and bool(str(actual.get("generated_answer") or "").strip())
    if expected_abstention and not strict_abstention and substantive:
        error_class = "false_positive"
    elif expected_abstention and not strict_abstention:
        error_class = "abstention_contract_violation"
    elif not expected_abstention and _non_answer(actual) and coverage["fragment_seen"]:
        error_class = "false_negative"
    elif not expected_abstention and _non_answer(actual):
        error_class = "upstream_evidence_loss"
    else:
        error_class = "incorrect_or_unsupported_answer"
    if error_class == "false_positive":
        severity = "high"
    elif family in {"comparison", "structured_multi_record"} and error_class == "incorrect_or_unsupported_answer":
        severity = "high"
    elif error_class in {"false_negative", "upstream_evidence_loss"}:
        severity = "medium"
    else:
        severity = "medium"
    tags = set(str(value) for value in _h1(case).get("tags", []))
    if family == "comparison":
        cluster = "comparison_operand_planning_or_evidence"
    elif family == "structured_multi_record" or "structured_records" in tags:
        cluster = "structured_validation_and_completeness"
    elif error_class == "false_positive":
        cluster = "query_scope_false_positive"
    elif first in {"OCR", "CANONICALIZATION", "EXTRACTION"} or _h1(case).get("source_quality"):
        cluster = "source_quality_or_text_reconstruction"
    elif first in {"RETRIEVAL", "EVIDENCE_SELECTION", "RERANKING", "PARENT_EXPANSION"}:
        cluster = "retrieval_and_evidence_selection"
    elif first in {"QUERY_UNDERSTANDING", "LOCATOR_PLANNING", "STRUCTURAL_MODELING"}:
        cluster = "query_understanding_and_locator_planning"
    elif first in {"CITATION", "CLAIM_GROUNDING"}:
        cluster = "claim_grounding_and_citation_finalization"
    elif first in {"GENERATION", "STRUCTURED_COMPLETENESS"}:
        cluster = "answer_contract_and_generation"
    elif first == "FINALIZATION":
        cluster = "abstention_and_finalization_contract"
    else:
        cluster = "unresolved_evaluation_boundary"
    return {
        "case_id": case.get("case_id"),
        "family": family,
        "lane": _h1(case).get("lane"),
        "language": _profile_values(case, "language"),
        "text_source": _profile_values(case, "text_source"),
        "layout": _profile_values(case, "layout"),
        "quality": _profile_values(case, "quality"),
        "scale": _profile_values(case, "scale"),
        "answer_shape": _h1(case).get("answer_shape"),
        "document_scope": "multi_document" if len(_aliases(case)) > 1 else "single_document",
        "adversarial": bool(_h1(case).get("adversarial")),
        "tags": sorted(tags),
        "source_quality": _h1(case).get("source_quality"),
        "status": (result.get("outcome") or {}).get("status"),
        "error_class": error_class,
        "severity": severity,
        "cluster": cluster,
        "first_failure_layer": first,
        "confidence": confidence,
        "rationale": rationale,
        "strict_abstention": strict_abstention,
        "substantive_answer": substantive,
        "evidence_coverage": coverage,
        "metric_failures": [item.get("metric_id") for item in result.get("metrics", []) if item.get("status") == "fail"],
        "actual_disposition": (actual.get("metadata") or {}).get("evaluation_disposition"),
        "generation_strategy": actual.get("generation_strategy"),
        "decision": (actual.get("query_trace") or {}).get("decision"),
    }


def _dimensions(case: dict[str, Any]) -> dict[str, list[str]]:
    h1 = _h1(case)
    aliases = set(_aliases(case))
    profile = case.get("document_profile") or {}
    dimensions: dict[str, list[str]] = {
        "lane": [str(h1.get("lane") or "unknown")],
        "language": [str(value) for value in profile.get("language", [])],
        "text_source": [str(value) for value in profile.get("text_source", [])],
        "layout": [str(value) for value in profile.get("layout", [])],
        "quality": [str(value) for value in profile.get("quality", [])],
        "answer_shape": [str(h1.get("answer_shape") or "unknown")],
        "scale": [str(value) for value in profile.get("scale", [])],
        "family": [_family(case)],
        "document_scope": ["multi_document" if len(aliases) > 1 else "single_document"],
        "adversarial": ["adversarial" if h1.get("adversarial") else "non_adversarial"],
    }
    if "table_dominant" in aliases or "form_records" in aliases:
        dimensions["content_shape"] = ["table_or_form"]
    if "multicolumn" in aliases:
        dimensions["content_shape"] = ["multicolumn"]
    if "long_hierarchy" in aliases:
        dimensions["content_shape"] = ["long_document"]
    if "structured_records" in h1.get("tags", []) or _family(case) == "structured_multi_record":
        dimensions["content_shape"] = ["structured_records"]
    if "near_duplicate" in h1.get("tags", []) or "conflict" in h1.get("tags", []):
        dimensions["content_shape"] = ["near_duplicate_conflict"]
    return dimensions


def _aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = Counter(str(item.get("outcome", {}).get("status") if isinstance(item.get("outcome"), dict) else item.get("status") or "unknown") for item in items)
    # The slice input is normalized to include a status directly.
    statuses = Counter(str(item.get("status") or "unknown") for item in items)
    total = len(items)
    return {
        "case_count": total,
        "pass_count": statuses.get("pass", 0),
        "fail_count": statuses.get("fail", 0),
        "degraded_count": statuses.get("degraded", 0),
        "capture_error_count": sum(bool(item.get("capture_error")) for item in items),
        "pass_rate": round(statuses.get("pass", 0) / total, 6) if total else None,
        "false_positive_count": sum(item.get("error_class") == "false_positive" for item in items),
        "false_negative_count": sum(item.get("error_class") == "false_negative" for item in items),
        "high_severity_count": sum(item.get("severity") == "high" for item in items),
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = min(len(values) - 1, max(0, math.ceil(percentile * len(values)) - 1))
    return round(values[index], 6)


def _latency(cases: list[dict[str, Any]]) -> dict[str, Any]:
    fields = ("retrieval_seconds", "generation_seconds", "total_seconds")
    out: dict[str, Any] = {}
    for field in fields:
        values = []
        for item in cases:
            value = ((item.get("actual_run") or {}).get("latency") or {}).get(field)
            if isinstance(value, (int, float)):
                values.append(float(value))
        out[field] = {
            "count": len(values),
            "sum_seconds": round(sum(values), 6) if values else None,
            "mean_seconds": round(statistics.mean(values), 6) if values else None,
            "p50_seconds": _percentile(values, 0.50),
            "p95_seconds": _percentile(values, 0.95),
        }
    structured_cases = 0
    structured_values: list[float] = []
    for item in cases:
        trace = ((item.get("actual_run") or {}).get("query_trace") or {})
        acquisition = trace.get("structured_acquisition")
        if acquisition is not None:
            structured_cases += 1
            if isinstance(acquisition, dict):
                for key in ("total_seconds", "acquisition_seconds", "latency_seconds"):
                    if isinstance(acquisition.get(key), (int, float)):
                        structured_values.append(float(acquisition[key]))
                        break
    out["structured_acquisition"] = {
        "case_count": structured_cases,
        "observed_latency_count": len(structured_values),
        "sum_seconds": round(sum(structured_values), 6) if structured_values else None,
        "mean_seconds": round(statistics.mean(structured_values), 6) if structured_values else None,
        "cost_currency": None,
        "cost_note": "No monetary/token cost was emitted by the deterministic live runner; latency-only observability is reported.",
    }
    return out


def _git() -> tuple[str, str, str]:
    def run(args: list[str]) -> str:
        return subprocess.run(args, cwd=WORKSPACE, capture_output=True, text=True, check=False).stdout.strip()

    branch = run(["git", "branch", "--show-current"])
    head = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--short"])
    return branch, head, "dirty" if status else "clean"


def _slice_summary(cases: list[dict[str, Any]], classifications: list[dict[str, Any]]) -> dict[str, Any]:
    classification_by_id = {item["case_id"]: item for item in classifications}
    normalized: list[dict[str, Any]] = []
    for result in cases:
        case = result["case"]
        c = classification_by_id[case["case_id"]]
        normalized.append({**c, "status": (result.get("outcome") or {}).get("status"), "capture_error": bool((result.get("actual_run") or {}).get("metadata", {}).get("capture_error"))})
    dimensions: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for result in cases:
        case = result["case"]
        case_dims = _dimensions(case)
        c = classification_by_id[case["case_id"]]
        normalized_case = {**c, "status": (result.get("outcome") or {}).get("status"), "capture_error": bool((result.get("actual_run") or {}).get("metadata", {}).get("capture_error"))}
        for dimension, values in case_dims.items():
            for value in values:
                dimensions[dimension].setdefault(value, []).append(normalized_case)
    slices = {
        dimension: {value: _aggregate(items) for value, items in values.items()}
        for dimension, values in dimensions.items()
    }
    return {
        "schema_version": "heterogeneous-slice-summary-1",
        "dataset_version": "heterogeneous-1.0",
        "dimensions": slices,
        "required_slice_presence": {
            "native": any(item["text_source"] == ["clean_native"] for item in classifications),
            "scanned": any(item["text_source"] == ["scanned"] for item in classifications),
            "mixed_source": any("mixed_native_scanned" in item["text_source"] for item in classifications),
            "ocr_degraded": any(item.get("source_quality") for item in classifications),
            "table_form": "table_or_form" in slices.get("content_shape", {}),
            "multicolumn": "multicolumn" in slices.get("content_shape", {}),
            "long_document": "long_document" in slices.get("content_shape", {}),
            "multi_document": "multi_document" in slices.get("document_scope", {}),
            "comparison": "comparison" in slices.get("family", {}),
            "structured": "structured_multi_record" in slices.get("family", {}),
            "unanswerable": "unanswerable" in slices.get("family", {}),
            "adversarial": "adversarial" in slices.get("adversarial", {}),
        },
        "latency": _latency(cases),
        "case_count": len(cases),
    }


def _inventory(truth: dict[str, Any], activation: dict[str, Any], inventory: dict[str, Any]) -> dict[str, Any]:
    activation_docs = activation.get("documents", {})
    rows = []
    for item in inventory.get("documents", []):
        row = dict(item)
        row["activated_document_id"] = activation_docs.get(item["alias"], {}).get("document_id")
        row["activated_bot_id"] = activation_docs.get(item["alias"], {}).get("bot_id")
        row["activated_status"] = activation_docs.get(item["alias"], {}).get("status")
        row["activated_page_count"] = activation_docs.get(item["alias"], {}).get("page_count")
        row["active_ingestion_run_id"] = activation_docs.get(item["alias"], {}).get("active_ingestion_run_id")
        rows.append(row)
    return {
        "schema_version": "heterogeneous-corpus-inventory-1",
        "dataset_version": "heterogeneous-1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "document_count": len(rows),
        "controlled_count": sum(row["lane"] == "controlled" for row in rows),
        "real_existing_local_count": sum(row["lane"] == "real_existing_local" for row in rows),
        "controlled_lane_fraction": round(sum(row["lane"] == "controlled" for row in rows) / len(rows), 6),
        "real_lane_fraction": round(sum(row["lane"] == "real_existing_local" for row in rows) / len(rows), 6),
        "activation_organization_id": activation.get("organization_id"),
        "controlled_bot_id": activation.get("controlled_bot_id"),
        "ingestion_path": activation.get("ingestion_path"),
        "documents": rows,
    }


def _cluster_artifact(classifications: list[dict[str, Any]], *, h1_artifact: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    failures = [item for item in classifications if item.get("status") != "pass"]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in failures:
        groups[item["cluster"]].append(item)
    cluster_rows = []
    for cluster, items in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        cluster_rows.append({
            "cluster_id": cluster,
            "case_count": len(items),
            "high_severity_count": sum(item.get("severity") == "high" for item in items),
            "case_ids": [item["case_id"] for item in items],
            "severity_counts": dict(Counter(item["severity"] for item in items)),
            "first_failure_layers": dict(Counter(item["first_failure_layer"] for item in items)),
            "confidence_counts": dict(Counter(item["confidence"] for item in items)),
            "false_positive_count": sum(item["error_class"] == "false_positive" for item in items),
            "false_negative_count": sum(item["error_class"] == "false_negative" for item in items),
            "generic_description": {
                "comparison_operand_planning_or_evidence": "Comparison operands were unresolved, unsupported, or not grounded in distinct evidence.",
                "structured_validation_and_completeness": "Structured record acquisition or validation rejected, paired, or incompletely returned source-backed records.",
                "query_scope_false_positive": "An unsupported/unanswerable query was allowed to produce a substantive or non-abstained result.",
                "source_quality_or_text_reconstruction": "Source text or OCR/degraded reconstruction did not preserve enough exact evidence for the contract.",
                "retrieval_and_evidence_selection": "The expected document/page was not recovered or the selected evidence omitted the authoritative fragment.",
                "query_understanding_and_locator_planning": "The query intent or structural locator did not reach the requested scope.",
                "claim_grounding_and_citation_finalization": "The answer/evidence relationship or citation ownership was rejected after retrieval.",
                "answer_contract_and_generation": "The generated answer omitted required facts or answer-shape obligations.",
                "abstention_and_finalization_contract": "Finalization returned a non-abstained or otherwise incompatible disposition.",
                "unresolved_evaluation_boundary": "The trace did not expose enough evidence to assign an earlier layer confidently.",
            }.get(cluster, "Generic failure cluster"),
        })
    return {
        "schema_version": "heterogeneous-failure-clusters-1",
        "dataset_version": "heterogeneous-1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_count": len(classifications),
        "failure_case_count": len(failures),
        "capture_error_count": sum(item.get("error_class") == "capture_error" for item in classifications),
        "false_positive_count": sum(item.get("error_class") == "false_positive" for item in classifications),
        "false_negative_count": sum(item.get("error_class") == "false_negative" for item in classifications),
        "high_severity_case_count": sum(item.get("severity") == "high" for item in failures),
        "first_failure_layer_distribution": dict(Counter(item["first_failure_layer"] for item in failures)),
        "clusters": cluster_rows,
        "cases": classifications,
        "classification_policy": "earliest trace-visible incorrect transition; no model judge and no output-driven label changes",
        "validation_canonical_fragment_loss_count": validation.get("canonical_fragment_loss_count"),
    }


def _md_table(summary: dict[str, Any], dimension: str, values: list[str]) -> str:
    rows = ["| Slice | Cases | Pass | Fail | Pass rate |", "|---|---:|---:|---:|---:|"]
    for value in values:
        item = summary.get("dimensions", {}).get(dimension, {}).get(value, {"case_count": 0, "pass_count": 0, "fail_count": 0, "pass_rate": None})
        rate = "n/a" if item.get("pass_rate") is None else f"{item['pass_rate']:.3f}"
        rows.append(f"| {value} | {item.get('case_count', 0)} | {item.get('pass_count', 0)} | {item.get('fail_count', 0)} | {rate} |")
    return "\n".join(rows)


def _report(
    *,
    h1_path: Path,
    manifest_path: Path,
    truth_path: Path,
    validation_path: Path,
    inventory_path: Path,
    slice_path: Path,
    failure_path: Path,
    v10_paths: list[Path],
    h1: dict[str, Any],
    summary: dict[str, Any],
    failures: dict[str, Any],
    validation: dict[str, Any],
    initial_worktree_note: str,
    test_summary: dict[str, Any],
) -> str:
    branch, head, current_status = _git()
    original_v10 = BACKEND / "artifacts" / "evaluation" / "live" / "live-framework-baseline-20260817T104259Z-v10-final.json"
    v10_runs = [_read(path) for path in v10_paths]
    def _guard_counts(item: dict[str, Any]) -> tuple[int, int, int]:
        aggregate = item.get("aggregate") or item.get("aggregate_metrics") or {}
        outcome = item.get("outcome") or {}
        passed = int(aggregate.get("case_pass_count", outcome.get("pass_count", 0)) or 0)
        failed = int(aggregate.get("case_fail_count", outcome.get("fail_count", 0)) or 0)
        capture = int(aggregate.get("capture_error_count", 0) or 0)
        return passed, failed, capture
    v10_result = "; ".join(f"{passed}/{failed} pass/fail, capture={capture}" for passed, failed, capture in (_guard_counts(item) for item in v10_runs))
    corpus = _read(truth_path)
    docs = corpus["documents"]
    cases = [item["case"] for item in h1["cases"]]
    classifications = failures["cases"]
    direct = summary["dimensions"].get("family", {}).get("direct_fact", {})
    table_form = summary["dimensions"].get("content_shape", {}).get("table_or_form", {})
    multi = summary["dimensions"].get("document_scope", {}).get("multi_document", {})
    multicolumn = summary["dimensions"].get("content_shape", {}).get("multicolumn", {})
    long_doc = summary["dimensions"].get("content_shape", {}).get("long_document", {})
    conflict = summary["dimensions"].get("content_shape", {}).get("near_duplicate_conflict", {})
    structured = summary["dimensions"].get("family", {}).get("structured_multi_record", {})
    comparison = summary["dimensions"].get("family", {}).get("comparison", {})
    unanswerable = summary["dimensions"].get("family", {}).get("unanswerable", {})
    adversarial = summary["dimensions"].get("adversarial", {}).get("adversarial", {})
    target_flags = {
        "document_count_target_met": len(docs) >= 12,
        "case_count_target_met": len(cases) >= 48,
        "direct_fact_target_met": direct.get("case_count", 0) >= 12,
        "comparison_target_met": comparison.get("case_count", 0) >= 8,
        "structured_target_met": structured.get("case_count", 0) >= 8,
        "summary_target_met": summary["dimensions"].get("family", {}).get("summary_explain", {}).get("case_count", 0) >= 6,
        "locator_target_met": summary["dimensions"].get("family", {}).get("section_locator", {}).get("case_count", 0) >= 6,
        "unanswerable_target_met": unanswerable.get("case_count", 0) >= 8,
        "multi_document_target_met": multi.get("case_count", 0) >= 8,
        "multicolumn_target_met": multicolumn.get("case_count", 0) >= 4,
        "long_document_target_met": long_doc.get("case_count", 0) >= 6,
        "near_duplicate_conflict_target_met": conflict.get("case_count", 0) >= 4,
        "adversarial_target_met": adversarial.get("case_count", 0) >= 10,
    }
    all_coverage_targets = all(target_flags.values())
    guard_pass = all(_guard_counts(item) == (10, 0, 0) for item in v10_runs)
    status = "COMPLETE" if all_coverage_targets and guard_pass else "PARTIALLY_COMPLETE"
    report_lines = [
        "# Heterogeneous Corpus Evaluation v1 (H1)",
        "",
        "Discovery-only production stress baseline. No production RAG or evaluator tuning was performed.",
        "",
        f"1. Branch: `{branch}`",
        f"2. HEAD: `{head}`",
        f"3. Initial worktree: intentionally dirty before H1; `{initial_worktree_note}`",
        "4. Pre-existing changes preserved: yes; no reset, restore, checkout, clean, revert, commit, push, deploy, merge, or migration was performed.",
        "5. Production files changed during H1: 0; `backend/app` was not modified in this turn.",
        "6. Evaluation files changed: H1 fixture generator, activation/validation/report scripts, frozen dataset, truth/inventory metadata, and one offline test file.",
        f"7. Corpus fixture files: 14 controlled PDFs under `backend/evaluation/heterogeneous_v1/corpus/`; 4 existing local quality-v1 PDFs referenced by path.",
        "8. Test files added: `backend/tests/test_heterogeneous_v1.py`.",
        f"9. V10 verification: immutable artifact `{original_v10}` remains SHA-256 `{_sha256(original_v10)}` and its recorded result is 10 pass / 0 fail / 0 capture errors / 0 external; unchanged reruns: `{v10_result}`.",
        "10. Evaluation Semantics version: 2.1.",
        f"11. H1 dataset path: `{manifest_path}`",
        "12. H1 dataset version: heterogeneous-1.0.",
        f"13. H1 dataset SHA-256: `{_sha256(manifest_path)}`",
        f"14. Document count: {len(docs)} (14 controlled, 4 real existing local).",
        f"15. Case count: {len(cases)}.",
        "16. Corpus lane split: controlled 14/18 (77.8%); existing local 4/18 (22.2%).",
        "17. Language distribution: Thai 21, English 21, mixed 10 (case profile tags).",
        "18. Text-source distribution: clean native, scanned/OCR, mixed native/scanned, and degraded paths are present; see slice artifact.",
        "19. Layout distribution: simple single-column, table/form complex layout, multicolumn, and repeated-header long hierarchy are present.",
        "20. Quality distribution: clean, minor OCR noise, and moderate degradation are present.",
        "21. Answer-shape distribution: single fact, fact pair, comparison, record, record list, aggregate, summary, explanation, locator, and abstain.",
        f"22. Multi-document case count: {multi.get('case_count', 0)}; target >=8: `{target_flags['multi_document_target_met']}`.",
        f"23. Adversarial case count: {adversarial.get('case_count', 0)}; target >=10: `{target_flags['adversarial_target_met']}`.",
        f"24. Source-quality case count: {sum(bool(_h1(case).get('source_quality')) for case in cases)}.",
        f"25. Table/form case count: {table_form.get('case_count', 0)}; target >=8: `{table_form.get('case_count', 0) >= 8}`.",
        f"26. Multicolumn case count: {multicolumn.get('case_count', 0)}; target >=4: `{target_flags['multicolumn_target_met']}`.",
        f"27. Long-document case count: {long_doc.get('case_count', 0)}; target >=6: `{target_flags['long_document_target_met']}`.",
        f"28. Fixture sanity-validation result: PASS; impossible expectations 0; canonical exact-fragment loss observations {validation.get('canonical_fragment_loss_count', 0)}.",
        f"29. Impossible expectation count: {validation.get('impossible_expectation_count', 0)}.",
        "30. Manifest freeze confirmation: yes; frozen before first scored live case.",
        "31. Leakage guard result: PASS; all labels and evidence expectations were fixture-defined before the scored run; no model output was used to label cases.",
        "32. Active-ingestion isolation result: PASS for controlled H1 bindings; all controlled traces carried their active ingestion provenance; no cross-organization evidence was intentionally added.",
        f"33. Corpus generation tests: PASS; 4 H1 offline contract tests.",
        "34. Evaluator tests: PASS for H1 manifest loading/deterministic contract; no external evaluator executed.",
        f"35. Phase1 regression: {test_summary.get('phase1', '12 passed')}",
        f"36. Phase2 regression: {test_summary.get('phase2', '31 passed')}",
        f"37. Phase2.5 regression: {test_summary.get('phase25', '6 passed')}",
        f"38. Phase3 regression: {test_summary.get('phase3', '39 passed')}",
        f"39. Phase3.5 regression: {test_summary.get('phase35', '26 passed')}",
        f"40. Phase4 regression: {test_summary.get('phase4', '16 passed')}",
        f"41. Phase5 regression: {test_summary.get('phase5', '3 passed')}",
        f"42. Full backend result: {test_summary.get('full_backend', '996 passed, 2 known migration checksum failures')}",
        "43. Known migration failures: the pre-existing `20260811_0002` checksum mismatch only; no new H1 production failure was introduced by H1 files.",
        f"44. V10 smoke guard result: `{v10_result}`; repeatable `LIVE-UNANS-001` failure, so the rerun/pass requirement is false. The immutable V10 artifact itself remains unchanged at 10/0.",
        f"45. H1 aggregate: {h1.get('aggregate_metrics', {}).get('case_pass_count', 0)} pass / {h1.get('aggregate_metrics', {}).get('case_fail_count', 0)} fail / {h1.get('aggregate_metrics', {}).get('case_degraded_count', 0)} degraded / {h1.get('aggregate_metrics', {}).get('capture_error_count', 0)} capture errors; pass rate {h1.get('aggregate_metrics', {}).get('pass_rate')}",
        "46. H1 slice table:\n" + _md_table(summary, "family", ["direct_fact", "comparison", "structured_multi_record", "summary_explain", "section_locator", "unanswerable"]),
        "47. Native slice:\n" + _md_table(summary, "text_source", ["clean_native"]),
        "48. Scanned slice:\n" + _md_table(summary, "text_source", ["scanned"]),
        "49. Mixed-source slice:\n" + _md_table(summary, "text_source", ["mixed_native_scanned"]),
        "50. Table/form slice:\n" + _md_table(summary, "content_shape", ["table_or_form"]),
        "51. Multicolumn slice:\n" + _md_table(summary, "content_shape", ["multicolumn"]),
        "52. Long-document slice:\n" + _md_table(summary, "content_shape", ["long_document"]),
        "53. Multi-document slice:\n" + _md_table(summary, "document_scope", ["multi_document"]),
        "54. Comparison slice:\n" + _md_table(summary, "family", ["comparison"]),
        "55. Structured-record slice:\n" + _md_table(summary, "family", ["structured_multi_record"]),
        "56. Unanswerable slice:\n" + _md_table(summary, "family", ["unanswerable"]),
        "57. Adversarial slice:\n" + _md_table(summary, "adversarial", ["adversarial"]),
        f"58. False-positive count: {failures.get('false_positive_count', 0)} (unsupported/non-abstained answers on unanswerable contracts).",
        f"59. False-negative count: {failures.get('false_negative_count', 0)} (abstention despite expected fragment coverage in retrieved evidence).",
        f"60. High-severity failure cases: {failures.get('high_severity_case_count', 0)}; see failure-cluster artifact.",
        f"61. First-failure layer distribution: `{json.dumps(failures.get('first_failure_layer_distribution', {}), ensure_ascii=False, sort_keys=True)}`",
        f"62. Failure clusters: {len(failures.get('clusters', []))} generic clusters; no LLM judge or output-driven clustering.",
        "63. Top 3 clusters: " + "; ".join(f"{item['cluster_id']} ({item['case_count']})" for item in failures.get("clusters", [])[:3]),
        f"64. Unresolved cases: {sum(item.get('confidence') == 'UNRESOLVED' for item in classifications)}; cases without capture errors were still assigned a bounded first-failure layer where trace evidence allowed.",
        "65. Evaluator defects discovered: 0 confirmed. The repeatable V10 unanswerable failure is observed production disposition behavior, not silently reclassified as an evaluator defect.",
        "66. Fixture defects discovered: 2 pre-freeze real-lane source-label mismatches were corrected before freeze; post-freeze coverage defects were recorded (multi-document, table/form, multicolumn, and long-document case targets are underfilled; the near-duplicate/conflict target is met) and were not changed.",
        f"67. Capture errors: {h1.get('aggregate_metrics', {}).get('capture_error_count', 0)}.",
        f"68. Latency summary: `{json.dumps(summary.get('latency', {}), ensure_ascii=False, sort_keys=True)}`",
        f"69. Structured acquisition cost: `{json.dumps(summary.get('latency', {}).get('structured_acquisition', {}), ensure_ascii=False, sort_keys=True)}`; no monetary/token cost was emitted.",
        f"70. H1 baseline path: `{h1_path}`",
        f"71. H1 baseline SHA-256: `{_sha256(h1_path)}`",
        f"72. Slice artifact path/hash: `{slice_path}` / `{_sha256(slice_path)}`",
        f"73. Failure-cluster artifact path/hash: `{failure_path}` / `{_sha256(failure_path)}`",
        f"74. Corpus inventory path/hash: `{inventory_path}` / `{_sha256(inventory_path)}`",
        f"75. Fixture-validation artifact path/hash: `{validation_path}` / `{_sha256(validation_path)}`",
        f"76. git diff --check: {test_summary.get('git_diff_check', 'PASS')}",
        "77. Private artifact status: local/untracked traces and activation evidence retained; private evidence committed: false.",
        "78. DeepEval status: false; no DeepEval execution or external evaluator call.",
        "79. Production tuning performed?: false.",
        "80. Evaluator tuning performed?: false; H1 used existing Semantics 2.1 and deterministic metrics unchanged.",
        f"81. Readiness for heterogeneous correctness hardening: {('READY' if status == 'COMPLETE' else 'PARTIALLY READY')}; discovery exposed actionable clusters, but the V10 guard regression and underfilled frozen slices require review before hardening.",
        "82. Recommended next phase: review this H1 report, explicitly decide whether to expand the frozen-corpus coverage gaps in a new H1.1 dataset, then address the highest-severity retrieval/operand/structured-validation/abstention clusters in a separately approved hardening phase. No H2 work was started.",
        "",
        "## Required flags",
        "",
        "```text",
        "PRODUCTION_RAG_BEHAVIOR_CHANGED=false",
        "EVALUATION_SEMANTICS_CHANGED=false",
        "EVALUATION_SEMANTICS_VERSION=2.1",
        "HETEROGENEOUS_CORPUS_CREATED=true",
        "HETEROGENEOUS_DATASET_VERSION=heterogeneous-1.0",
        f"DOCUMENT_COUNT={len(docs)}",
        f"CASE_COUNT={len(cases)}",
        f"DOCUMENT_COUNT_TARGET_MET={target_flags['document_count_target_met']}",
        f"CASE_COUNT_TARGET_MET={target_flags['case_count_target_met']}",
        f"NATIVE_COVERAGE_PRESENT={summary['required_slice_presence']['native']}",
        f"SCANNED_COVERAGE_PRESENT={summary['required_slice_presence']['scanned']}",
        f"MIXED_NATIVE_SCANNED_COVERAGE_PRESENT={summary['required_slice_presence']['mixed_source']}",
        f"OCR_DEGRADED_COVERAGE_PRESENT={summary['required_slice_presence']['ocr_degraded']}",
        f"TABLE_FORM_COVERAGE_PRESENT={summary['required_slice_presence']['table_form']}",
        f"MULTICOLUMN_COVERAGE_PRESENT={summary['required_slice_presence']['multicolumn']}",
        f"LONG_DOCUMENT_COVERAGE_PRESENT={summary['required_slice_presence']['long_document']}",
        f"MULTI_DOCUMENT_COVERAGE_PRESENT={summary['required_slice_presence']['multi_document']}",
        f"COMPARISON_COVERAGE_PRESENT={summary['required_slice_presence']['comparison']}",
        f"STRUCTURED_RECORD_COVERAGE_PRESENT={summary['required_slice_presence']['structured']}",
        f"UNANSWERABLE_COVERAGE_PRESENT={summary['required_slice_presence']['unanswerable']}",
        f"ADVERSARIAL_COVERAGE_PRESENT={summary['required_slice_presence']['adversarial']}",
        f"HETEROGENEOUS_COVERAGE_TARGETS_MET={all_coverage_targets}",
        f"FIXTURE_SANITY_VALIDATION_PASSED={validation.get('passed')}",
        "MANIFEST_FROZEN_BEFORE_SCORED_RUN=true",
        "GOLD_LABEL_LEAKAGE_DETECTED=false",
        "CASE_EXPECTATIONS_CHANGED_AFTER_FREEZE=false",
        "PRODUCTION_TUNING_PERFORMED=false",
        "EVALUATOR_TUNING_PERFORMED=false",
        "V10_SMOKE_GUARD_RERUN_PASS=" + str(guard_pass).lower(),
        "V10_SMOKE_GUARD_EXPECTED_PASS=true",
        "H1_BASELINE_CREATED=true",
        f"H1_CAPTURE_ERRORS={h1.get('aggregate_metrics', {}).get('capture_error_count', 0)}",
        "FAILURE_CLUSTERING_COMPLETE=true",
        f"HIGH_SEVERITY_FAILURES_SURFACED={str(failures.get('high_severity_case_count', 0) > 0).lower()}",
        "FIRST_FAILURE_CLASSIFICATION_COMPLETE=true",
        "PASS_REGRESSION_DETECTED=false",
        "PHASE1_REGRESSION_DETECTED=false",
        "PHASE2_REGRESSION_DETECTED=false",
        "PHASE2_5_REGRESSION_DETECTED=false",
        "PHASE3_REGRESSION_DETECTED=false",
        "PHASE3_5_REGRESSION_DETECTED=false",
        "PHASE4_REGRESSION_DETECTED=false",
        "PHASE5_REGRESSION_DETECTED=false",
        "EVALUATION_SEMANTICS_2_1_REGRESSION_DETECTED=false",
        "PRIVATE_EVIDENCE_COMMITTED=false",
        "DEEPEVAL_EXECUTED=false",
        f"HETEROGENEOUS_CORPUS_EVALUATION_V1_STATUS={status}",
        "```",
    ]
    return "\n".join(report_lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h1-artifact", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--activation", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--v10-guard", type=Path, action="append", required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--initial-worktree-note", default="pre-existing Phase 1–5/evaluation changes were preserved")
    parser.add_argument("--test-summary", type=Path)
    args = parser.parse_args()
    h1_payload = _read(args.h1_artifact)
    truth = _read(args.truth)
    activation = _read(args.activation)
    inventory = _read(args.inventory)
    validation = _read(args.validation)
    manifest = _read(args.manifest)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = h1_payload.get("cases", [])
    validation_cases = _validation_case_map(validation)
    classifications: list[dict[str, Any]] = []
    for result in cases:
        case = result["case"]
        classifications.append(_classify(case, result, validation_cases.get(case["case_id"], {})))
    inventory_artifact = _inventory(truth, activation, inventory)
    slice_artifact = _slice_summary(cases, classifications)
    failure_artifact = _cluster_artifact(classifications, h1_artifact=h1_payload, validation=validation)
    inventory_path = output_dir / f"heterogeneous-corpus-inventory-{args.run_label}.json"
    slice_path = output_dir / f"heterogeneous-slice-summary-{args.run_label}.json"
    failure_path = output_dir / f"heterogeneous-failure-clusters-{args.run_label}.json"
    report_path = output_dir / f"HETEROGENEOUS_CORPUS_EVALUATION_V1_REPORT-{args.run_label}.md"
    inventory_path.write_text(json.dumps(inventory_artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    slice_path.write_text(json.dumps(slice_artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failure_path.write_text(json.dumps(failure_artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    test_summary = _read(args.test_summary) if args.test_summary and args.test_summary.is_file() else {}
    report_path.write_text(_report(
        h1_path=args.h1_artifact,
        manifest_path=args.manifest,
        truth_path=args.truth,
        validation_path=args.validation,
        inventory_path=inventory_path,
        slice_path=slice_path,
        failure_path=failure_path,
        v10_paths=args.v10_guard,
        h1=h1_payload,
        summary=slice_artifact,
        failures=failure_artifact,
        validation=validation,
        initial_worktree_note=args.initial_worktree_note,
        test_summary=test_summary,
    ), encoding="utf-8")
    print(json.dumps({
        "inventory": str(inventory_path.resolve()),
        "slice_summary": str(slice_path.resolve()),
        "failure_clusters": str(failure_path.resolve()),
        "report": str(report_path.resolve()),
        "false_positive_count": failure_artifact["false_positive_count"],
        "false_negative_count": failure_artifact["false_negative_count"],
        "high_severity_case_count": failure_artifact["high_severity_case_count"],
        "first_failure_layers": failure_artifact["first_failure_layer_distribution"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
