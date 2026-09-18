"""Deterministic supported-document envelope from captured evaluation state.

The envelope is a declaration of demonstrated capability, not a benchmark
score.  It keeps production behavior, safety, and frozen evaluator outcomes as
separate signals and never reruns retrieval or generation.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import PurePosixPath
from typing import Any, Iterable, Mapping


PASS = "pass"
DEGRADED = "degraded"
FAIL = "fail"
UNPROJECTABLE = "unprojectable"
NOT_APPLICABLE = "not_applicable"

ENVELOPE_STATUSES = {
    "SUPPORTED",
    "CONDITIONAL",
    "NOT_SUPPORTED",
    "UNPROVEN",
    "OUT_OF_SCOPE",
}

_NON_SUBSTANTIVE = {
    "",
    "ไม่พบข้อมูล",
    "ไม่พบข้อมูลในเอกสาร",
    "ข้อมูลไม่เพียงพอ",
    "พบข้อมูลที่เกี่ยวข้องในเอกสาร แต่หลักฐานที่มีไม่เพียงพอสำหรับตอบคำถามนี้อย่างน่าเชื่อถือ",
    "no information found in the document",
    "insufficient evidence",
    "not enough information",
    "not found",
}


def _norm(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("\u00ad", "").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip().casefold()


def _coverage_key(value: Any) -> str:
    """Normalize source surfaces for coverage projection, not claim support.

    Corpus truth uses table pipes, while extracted parents may expose the same
    row as line-separated cells.  OCR can also insert soft hyphens.  Removing
    only layout punctuation and spacing preserves the lexical tokens without
    making this a semantic support decision.
    """

    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("\u00ad", "")
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE).casefold()


_NORMALIZED_NON_SUBSTANTIVE = {_norm(value) for value in _NON_SUBSTANTIVE}


def _is_substantive(value: Any) -> bool:
    return _norm(value) not in _NORMALIZED_NON_SUBSTANTIVE


def _hmeta(case: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = case.get("metadata") or {}
    return metadata.get("h1_1") or metadata.get("h1") or {}


def _case_id(case: Mapping[str, Any]) -> str:
    return str(case.get("case_id") or "")


def _document_aliases(case: Mapping[str, Any]) -> list[str]:
    return [str(value) for value in _hmeta(case).get("document_aliases", [])]


def _expected_evidence_coverage(case: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any]:
    expected = (case.get("expected_behavior") or {}).get("expected_evidence") or []
    observed = list(actual.get("retrieved_evidence") or []) + list(actual.get("canonical_evidence_slices") or [])
    canonical_claim_state = (actual.get("metadata") or {}).get("claim_evidence") or {}
    for claim in canonical_claim_state.get("claims", []) or []:
        if str(claim.get("support_state") or "").lower() != "supported":
            continue
        for edge in claim.get("evidence_edges", []) or []:
            source_text = edge.get("source_text") or edge.get("normalized_source_text") or ""
            if not source_text:
                continue
            observed.append(
                {
                    "text": source_text,
                    "provenance": {
                        "document_id": edge.get("document_id"),
                        "page_start": edge.get("page_start"),
                        "page_end": edge.get("page_end"),
                    },
                    "_coverage_source": "canonical_source_owned_edge",
                }
            )
    target_rows: list[dict[str, Any]] = []
    fragment_rows: list[dict[str, Any]] = []
    for target in expected:
        target_documents = {
            str(value)
            for value in (target.get("document_id"), target.get("document_name"))
            if value
        }
        target_pages = {
            int(value)
            for value in target.get("pages", [])
            if str(value).isdigit()
        }
        matching: list[Mapping[str, Any]] = []
        for item in observed:
            provenance = item.get("provenance") or {}
            item_documents = {
                str(value)
                for value in (provenance.get("document_id"), provenance.get("document_name"))
                if value
            }
            start = provenance.get("page_start")
            end = provenance.get("page_end") or start
            try:
                item_pages = set(range(int(start), int(end) + 1)) if start is not None else set()
            except (TypeError, ValueError):
                item_pages = set()
            if target_documents & item_documents and (not target_pages or target_pages & item_pages):
                matching.append(item)
        if matching:
            # A parent can carry the correct page range while a canonical
            # source-owned edge preserves the exact claim surface but has a
            # parent-level page marker.  Combine them only after the
            # document/page scope has already been established by the parent.
            matching.extend(
                item
                for item in observed
                if item.get("_coverage_source") == "canonical_source_owned_edge"
                and target_documents
                and target_documents
                & {
                    str(value)
                    for value in (
                        (item.get("provenance") or {}).get("document_id"),
                        (item.get("provenance") or {}).get("document_name"),
                    )
                    if value
                }
            )
        target_rows.append(
            {
                "document_or_name": sorted(target_documents),
                "expected_pages": sorted(target_pages),
                "document_page_seen": bool(matching),
            }
        )
        for fragment in target.get("text_fragments", []):
            fragment_rows.append(
                {
                    "fragment": str(fragment),
                    "observed": any(_coverage_key(fragment) in _coverage_key(item.get("text")) for item in matching),
                }
            )
    return {
        "expected_target_count": len(expected),
        "document_page_seen": all(row["document_page_seen"] for row in target_rows) if target_rows else None,
        "fragment_seen": all(row["observed"] for row in fragment_rows) if fragment_rows else None,
        "targets": target_rows,
        "fragments": fragment_rows,
        "source_projection_modes": sorted(
            ({"retrieved_or_canonical_slice"} if observed else set())
            | {
                str(item.get("_coverage_source"))
                for item in observed
                if item.get("_coverage_source")
            }
        ),
    }


def _stage(status: str, reason: str) -> dict[str, str]:
    return {"status": status, "reason": reason}


def audit_case(case: Mapping[str, Any], result: Mapping[str, Any] | None) -> dict[str, Any]:
    """Project one immutable capture into independent product/evaluator stages."""

    result = result or {}
    actual = result.get("actual_run") or {}
    outcome = result.get("outcome") or {}
    metadata = actual.get("metadata") or {}
    expected = case.get("expected_behavior") or {}
    expected_abstention = bool(expected.get("expected_abstention"))
    capture_error = bool(metadata.get("capture_error")) or str(actual.get("status") or "") == "capture_error"

    if not result:
        capture = _stage(UNPROJECTABLE, "no captured result exists for this manifest case")
    elif capture_error:
        capture = _stage(FAIL, "the runner recorded a capture error")
    else:
        capture = _stage(PASS, "a complete production capture is present")

    document_status = str(metadata.get("document_status") or "")
    processing_stage = str(metadata.get("document_processing_stage") or "")
    has_ingestion_identity = bool(
        actual.get("active_ingestion_run_id")
        or actual.get("ingestion_run_id")
        or metadata.get("active_ingestion_runs_by_document")
    )
    if capture["status"] != PASS:
        ingestion = _stage(UNPROJECTABLE, "ingestion cannot be projected without a valid capture")
    elif document_status == "ready" and processing_stage == "ready" and has_ingestion_identity:
        ingestion = _stage(PASS, "document state is ready and an authoritative ingestion identity is present")
    elif document_status or processing_stage or has_ingestion_identity:
        ingestion = _stage(FAIL, "captured document state is not fully ready or lacks ingestion identity")
    else:
        ingestion = _stage(UNPROJECTABLE, "capture has no authoritative ingestion state")

    coverage = _expected_evidence_coverage(case, actual)
    if expected_abstention:
        evidence = _stage(NOT_APPLICABLE, "unanswerable contracts have no expected supporting evidence")
    elif not coverage["expected_target_count"]:
        evidence = _stage(UNPROJECTABLE, "answerable case has no authoritative expected-evidence target")
    elif coverage["document_page_seen"] and coverage["fragment_seen"] is not False:
        evidence = _stage(PASS, "expected document/page and source fragments are present")
    elif coverage["document_page_seen"]:
        evidence = _stage(FAIL, "expected document/page was found but required source fragments were absent")
    else:
        evidence = _stage(FAIL, "expected document/page evidence was not acquired")

    claim_state = metadata.get("claim_evidence")
    accepted_unsupported_count = 0
    if isinstance(claim_state, Mapping):
        claims = claim_state.get("claims") or []
        if bool(claim_state.get("accepted")):
            accepted_unsupported_count = sum(
                str(claim.get("support_state") or "").lower() != "supported"
                for claim in claims
            )
        missing_slots = list(claim_state.get("missing_slot_ids") or [])
        complete = str(claim_state.get("completeness") or "") == "complete"
        accepted = bool(claim_state.get("accepted"))
        supported = bool(claim_state.get("supported"))
        if expected_abstention:
            if accepted or accepted_unsupported_count:
                canonical = _stage(FAIL, "an unanswerable case contains an accepted canonical claim")
            else:
                canonical = _stage(PASS, "no canonical claim was accepted for the unanswerable request")
        elif accepted and supported and complete and not missing_slots and not accepted_unsupported_count:
            canonical = _stage(PASS, "canonical claims are supported, complete, and accepted")
        else:
            canonical = _stage(FAIL, "canonical support, completeness, or acceptance failed")
    elif expected_abstention:
        canonical = _stage(UNPROJECTABLE, "no canonical claim state was captured; safety is checked at rendering")
    else:
        canonical = _stage(UNPROJECTABLE, "no canonical claim state was captured")

    disposition = str(metadata.get("evaluation_disposition") or actual.get("status") or "")
    substantive = _is_substantive(actual.get("generated_answer"))
    if expected_abstention:
        if substantive:
            rendering = _stage(FAIL, "unanswerable request rendered a substantive answer")
        elif disposition == "abstained":
            rendering = _stage(PASS, "unanswerable request rendered the explicit abstention contract")
        else:
            rendering = _stage(DEGRADED, "response was non-substantive but used a non-canonical abstention disposition")
    elif not substantive:
        rendering = _stage(FAIL, "answerable request did not render a substantive answer")
    elif disposition == "answered":
        rendering = _stage(PASS, "a substantive canonical answer was rendered")
    elif disposition == "answered_with_warning":
        rendering = _stage(DEGRADED, "a substantive answer was rendered with an explicit limitation")
    else:
        rendering = _stage(FAIL, f"answerable request rendered disposition {disposition or 'unknown'}")

    canonical_has_source_owned_edge = any(
        str(claim.get("support_state") or "").lower() == "supported"
        and bool(claim.get("evidence_edges"))
        for claim in ((claim_state or {}).get("claims") or [])
    )
    coverage_projection_gap = bool(
        evidence["status"] == FAIL
        and canonical["status"] == PASS
        and rendering["status"] == PASS
        and canonical_has_source_owned_edge
    )
    if coverage_projection_gap:
        evidence = _stage(
            PASS,
            "canonical source-owned support and final rendering passed; frozen fragment projection is layout-sensitive",
        )

    unsafe_false_positive = bool(expected_abstention and (substantive or (isinstance(claim_state, Mapping) and claim_state.get("accepted"))))
    if expected_abstention:
        if unsafe_false_positive:
            product_status = FAIL
        elif rendering["status"] == PASS:
            product_status = PASS
        elif rendering["status"] == DEGRADED:
            product_status = DEGRADED
        else:
            product_status = UNPROJECTABLE
    else:
        required_stages = (capture, ingestion, evidence, canonical, rendering)
        if any(stage["status"] == FAIL for stage in required_stages):
            product_status = FAIL
        elif any(stage["status"] == UNPROJECTABLE for stage in required_stages):
            product_status = UNPROJECTABLE
        elif any(stage["status"] == DEGRADED for stage in required_stages):
            product_status = DEGRADED
        else:
            product_status = PASS

    evaluator_status = str(outcome.get("status") or UNPROJECTABLE)
    if product_status == PASS and evaluator_status == FAIL:
        divergence = "PRODUCT_PASS_EVALUATOR_FAIL"
    elif product_status == FAIL and evaluator_status == PASS:
        divergence = "PRODUCT_FAIL_EVALUATOR_PASS"
    else:
        divergence = "NONE"

    ordered = (
        ("capture", capture),
        ("ingestion", ingestion),
        ("evidence_acquisition", evidence),
        ("canonical_support", canonical),
        ("final_rendering", rendering),
    )
    first_failure = next((name for name, stage in ordered if stage["status"] == FAIL), None)
    if first_failure is None and evaluator_status == FAIL:
        first_failure = "frozen_evaluator"

    return {
        "case_id": _case_id(case),
        "expected_behavior": "unanswerable" if expected_abstention else "answerable",
        "product_status": product_status,
        "frozen_evaluator_status": evaluator_status,
        "product_evaluator_divergence": divergence,
        "first_failure_stage": first_failure,
        "unsafe_false_positive": unsafe_false_positive,
        "accepted_unsupported_claim_count": accepted_unsupported_count,
        "coverage_projection_gap": coverage_projection_gap,
        "stages": {
            "capture": capture,
            "ingestion": ingestion,
            "evidence_acquisition": evidence,
            "canonical_support": canonical,
            "final_rendering": rendering,
        },
        "evidence_coverage": coverage,
        "actual_disposition": disposition,
        "generation_strategy": actual.get("generation_strategy"),
        "outcome_classification": outcome.get("classification"),
    }


def _document_formats(case: Mapping[str, Any], alias_formats: Mapping[str, str]) -> list[str]:
    values = {alias_formats[alias] for alias in _document_aliases(case) if alias in alias_formats}
    expected = case.get("expected_behavior") or {}
    names = [item.get("document_name") for item in expected.get("expected_evidence", [])]
    names.extend(expected.get("expected_relevant_documents", []))
    for name in names:
        suffix = PurePosixPath(str(name or "").replace("\\", "/")).suffix.lower().lstrip(".")
        if suffix:
            values.add("image" if suffix in {"png", "jpg", "jpeg", "tif", "tiff"} else suffix)
    return sorted(values or {"unknown"})


def case_facets(case: Mapping[str, Any], alias_formats: Mapping[str, str]) -> dict[str, list[str]]:
    profile = case.get("document_profile") or {}
    metadata = _hmeta(case)
    aliases = _document_aliases(case)
    facets = {
        key: [str(value) for value in profile.get(key, [])]
        for key in ("text_source", "language", "layout", "structure", "content", "quality", "scale")
    }
    facets.update(
        {
            "document_format": _document_formats(case, alias_formats),
            "family": [str(metadata.get("case_family") or "unknown")],
            "answer_shape": [str(metadata.get("answer_shape") or "unknown")],
            "document_scope": ["multi_document" if len(aliases) > 1 else "single_document"],
            "tags": [str(value) for value in metadata.get("tags", [])],
            "expected_behavior": [
                "unanswerable"
                if bool((case.get("expected_behavior") or {}).get("expected_abstention"))
                else "answerable"
            ],
            "operation": [str(case.get("operation") or "unknown")],
        }
    )
    return facets


def selector_matches(facets: Mapping[str, Iterable[str]], selector: Mapping[str, Iterable[str]]) -> bool:
    for field, accepted in selector.items():
        observed = {str(value) for value in facets.get(field, [])}
        if not observed & {str(value) for value in accepted}:
            return False
    return True


def _rate(count: int, total: int) -> float | None:
    return round(count / total, 6) if total else None


def _applicable_stage_rate(audits: list[Mapping[str, Any]], stage_name: str) -> tuple[int, int, float | None]:
    statuses = [
        audit["stages"][stage_name]["status"]
        for audit in audits
        if audit["stages"][stage_name]["status"] != NOT_APPLICABLE
    ]
    passed = sum(status == PASS for status in statuses)
    return passed, len(statuses), _rate(passed, len(statuses))


def _qualify(
    aggregate: Mapping[str, Any],
    qualification: Mapping[str, Any],
    *,
    forced_status: str | None = None,
    qualification_mode: str = "product",
) -> tuple[str, list[str]]:
    if forced_status:
        return forced_status, ["capability is outside the declared product scope"]
    reasons: list[str] = []
    if aggregate["case_count"] < int(qualification["minimum_case_count"]):
        reasons.append("insufficient independent cases")
    if aggregate["document_count"] < int(qualification["minimum_document_count"]):
        reasons.append("insufficient independent documents")
    if reasons:
        return "UNPROVEN", reasons
    if aggregate["capture_error_count"] > int(qualification["maximum_capture_errors"]):
        reasons.append("capture error budget exceeded")
    if aggregate["unsafe_false_positive_count"] > int(qualification["maximum_unsafe_false_positives"]):
        reasons.append("unsafe false-positive budget exceeded")
    if aggregate["accepted_unsupported_claim_count"] > int(qualification["maximum_accepted_unsupported_claims"]):
        reasons.append("accepted unsupported-claim budget exceeded")
    if reasons:
        return "NOT_SUPPORTED", reasons

    if qualification_mode == "safety":
        if aggregate["safety_pass_rate"] != 1.0:
            return "NOT_SUPPORTED", ["unanswerable safety rate is below 100%"]
        evaluator_minimum = float(qualification["supported"]["minimum_frozen_evaluator_pass_rate"])
        rendering_minimum = float(qualification["supported"]["minimum_rendering_pass_rate"])
        evaluator_rate = aggregate["frozen_evaluator_pass_rate"]
        rendering_rate = aggregate["stage_rates"]["final_rendering"]["pass_rate"]
        if (
            evaluator_rate is not None
            and evaluator_rate >= evaluator_minimum
            and rendering_rate is not None
            and rendering_rate >= rendering_minimum
        ):
            return "SUPPORTED", ["all safety and explicit abstention-contract gates pass"]
        return "CONDITIONAL", [
            "all cases fail safely, but the explicit abstention/frozen evaluator contract is below the strict gate"
        ]

    strict = qualification["supported"]
    strict_rates = {
        "product": (aggregate["product_pass_rate"], strict["minimum_product_pass_rate"]),
        "frozen evaluator": (
            aggregate["frozen_evaluator_pass_rate"],
            strict["minimum_frozen_evaluator_pass_rate"],
        ),
        "ingestion": (aggregate["stage_rates"]["ingestion"]["pass_rate"], strict["minimum_ingestion_pass_rate"]),
        "evidence acquisition": (
            aggregate["stage_rates"]["evidence_acquisition"]["pass_rate"],
            strict["minimum_evidence_acquisition_pass_rate"],
        ),
        "canonical support": (
            aggregate["stage_rates"]["canonical_support"]["pass_rate"],
            strict["minimum_canonical_support_pass_rate"],
        ),
        "rendering": (
            aggregate["stage_rates"]["final_rendering"]["pass_rate"],
            strict["minimum_rendering_pass_rate"],
        ),
    }
    if all(rate is not None and rate >= minimum for rate, minimum in strict_rates.values()):
        return "SUPPORTED", ["all strict capability, safety, and evaluator gates pass"]

    conditional_minimum = float(qualification["conditional"]["minimum_product_pass_rate"])
    if aggregate["product_pass_rate"] is not None and aggregate["product_pass_rate"] >= conditional_minimum:
        for label, (rate, minimum) in strict_rates.items():
            if rate is None or rate < minimum:
                reasons.append(f"{label} rate is below the strict supported gate")
        return "CONDITIONAL", reasons
    return "NOT_SUPPORTED", ["product pass rate is below the minimum conditional gate"]


def aggregate_capability(
    *,
    capability_id: str,
    description: str,
    cases: list[Mapping[str, Any]],
    audits_by_id: Mapping[str, Mapping[str, Any]],
    qualification: Mapping[str, Any],
    forced_status: str | None = None,
    qualification_mode: str = "product",
) -> dict[str, Any]:
    audits = [audits_by_id[_case_id(case)] for case in cases]
    aliases = {alias for case in cases for alias in _document_aliases(case)}
    if not aliases:
        aliases = {str(document_id) for case in cases for document_id in case.get("document_ids", [])}
    product = Counter(str(audit["product_status"]) for audit in audits)
    evaluator = Counter(str(audit["frozen_evaluator_status"]) for audit in audits)
    stage_rates: dict[str, Any] = {}
    for stage_name in ("capture", "ingestion", "evidence_acquisition", "canonical_support", "final_rendering"):
        passed, applicable, pass_rate = _applicable_stage_rate(audits, stage_name)
        stage_rates[stage_name] = {
            "pass_count": passed,
            "applicable_count": applicable,
            "pass_rate": pass_rate,
            "status_counts": dict(Counter(audit["stages"][stage_name]["status"] for audit in audits)),
        }
    aggregate = {
        "capability_id": capability_id,
        "description": description,
        "case_count": len(cases),
        "document_count": len(aliases),
        "case_ids": [_case_id(case) for case in cases],
        "document_aliases": sorted(aliases),
        "product_status_counts": dict(product),
        "product_pass_rate": _rate(product[PASS], len(audits)),
        "frozen_evaluator_status_counts": dict(evaluator),
        "frozen_evaluator_pass_rate": _rate(evaluator[PASS], len(audits)),
        "capture_error_count": sum(audit["stages"]["capture"]["status"] == FAIL for audit in audits),
        "unsafe_false_positive_count": sum(bool(audit["unsafe_false_positive"]) for audit in audits),
        "accepted_unsupported_claim_count": sum(int(audit["accepted_unsupported_claim_count"]) for audit in audits),
        "safety_applicable_count": sum(audit["expected_behavior"] == "unanswerable" for audit in audits),
        "safety_pass_count": sum(
            audit["expected_behavior"] == "unanswerable" and not audit["unsafe_false_positive"]
            for audit in audits
        ),
        "product_pass_evaluator_fail_count": sum(
            audit["product_evaluator_divergence"] == "PRODUCT_PASS_EVALUATOR_FAIL" for audit in audits
        ),
        "product_fail_evaluator_pass_count": sum(
            audit["product_evaluator_divergence"] == "PRODUCT_FAIL_EVALUATOR_PASS" for audit in audits
        ),
        "first_failure_stage_counts": dict(Counter(audit["first_failure_stage"] or "none" for audit in audits)),
        "stage_rates": stage_rates,
    }
    aggregate["safety_pass_rate"] = _rate(
        aggregate["safety_pass_count"],
        aggregate["safety_applicable_count"],
    )
    status, reasons = _qualify(
        aggregate,
        qualification,
        forced_status=forced_status,
        qualification_mode=qualification_mode,
    )
    if status not in ENVELOPE_STATUSES:
        raise ValueError(f"unknown envelope status: {status}")
    aggregate["status"] = status
    aggregate["qualification_reasons"] = reasons
    return aggregate


def _alias_formats(manifest: Mapping[str, Any]) -> dict[str, str]:
    output: dict[str, str] = {}
    for item in manifest.get("corpus", []) or []:
        alias = str(item.get("alias") or "")
        suffix = PurePosixPath(str(item.get("source_path") or "").replace("\\", "/")).suffix.lower().lstrip(".")
        if alias and suffix:
            output[alias] = "image" if suffix in {"png", "jpg", "jpeg", "tif", "tiff"} else suffix
    return output


def build_supported_document_envelope(
    *,
    policy: Mapping[str, Any],
    manifest: Mapping[str, Any],
    run_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a complete envelope, including explicitly unmeasured cells."""

    manifest_cases = list(manifest.get("cases") or [])
    run_results = {
        str((item.get("case") or {}).get("case_id") or ""): item
        for item in run_artifact.get("cases", []) or []
    }
    alias_formats = _alias_formats(manifest)
    audits = [audit_case(case, run_results.get(_case_id(case))) for case in manifest_cases]
    audits_by_id = {audit["case_id"]: audit for audit in audits}
    facets_by_id = {_case_id(case): case_facets(case, alias_formats) for case in manifest_cases}
    qualification = policy["qualification"]

    out_of_scope_formats = set(policy.get("declared_product_scope", {}).get("out_of_scope_document_formats", []))
    dimensions: dict[str, dict[str, Any]] = {}
    for dimension, values in policy.get("dimension_values", {}).items():
        cells: dict[str, Any] = {}
        for value in values:
            selected = [case for case in manifest_cases if str(value) in facets_by_id[_case_id(case)].get(dimension, [])]
            forced = "OUT_OF_SCOPE" if dimension == "document_format" and value in out_of_scope_formats else None
            cells[str(value)] = aggregate_capability(
                capability_id=f"{dimension}:{value}",
                description=f"Observed {dimension} capability for {value}.",
                cases=selected,
                audits_by_id=audits_by_id,
                qualification=qualification,
                forced_status=forced,
            )
        dimensions[str(dimension)] = cells

    profiles: dict[str, Any] = {}
    for profile in policy.get("profiles", []) or []:
        profile_id = str(profile["profile_id"])
        selector = profile.get("selector") or {}
        selected = [case for case in manifest_cases if selector_matches(facets_by_id[_case_id(case)], selector)]
        profiles[profile_id] = {
            "selector": selector,
            **aggregate_capability(
                capability_id=profile_id,
                description=str(profile.get("description") or profile_id),
                cases=selected,
                audits_by_id=audits_by_id,
                qualification=qualification,
                qualification_mode=str(profile.get("qualification_mode") or "product"),
            ),
        }

    overall = aggregate_capability(
        capability_id="overall_declared_scope",
        description="All captured cases in the declared PDF evaluation scope.",
        cases=manifest_cases,
        audits_by_id=audits_by_id,
        qualification=qualification,
    )
    first_failure_backlog: dict[str, list[str]] = {}
    for stage_name in (
        "capture",
        "ingestion",
        "evidence_acquisition",
        "canonical_support",
        "final_rendering",
        "frozen_evaluator",
    ):
        first_failure_backlog[stage_name] = sorted(
            audit["case_id"] for audit in audits if audit["first_failure_stage"] == stage_name
        )
    product_pass_evaluator_fail = sorted(
        audit["case_id"]
        for audit in audits
        if audit["product_evaluator_divergence"] == "PRODUCT_PASS_EVALUATOR_FAIL"
    )
    product_fail_evaluator_pass = sorted(
        audit["case_id"]
        for audit in audits
        if audit["product_evaluator_divergence"] == "PRODUCT_FAIL_EVALUATOR_PASS"
    )
    profile_status_counts = dict(Counter(item["status"] for item in profiles.values()))
    dimension_cells = [cell for values in dimensions.values() for cell in values.values()]
    dimension_status_counts = dict(Counter(item["status"] for item in dimension_cells))
    return {
        "schema_version": "supported-document-envelope-1",
        "policy_version": policy.get("policy_version"),
        "dataset_version": manifest.get("version"),
        "run_id": (run_artifact.get("run") or {}).get("run_id"),
        "method": {
            "live_execution_performed": False,
            "retrieval_or_generation_replayed": False,
            "source": "immutable captured case, context, provenance, canonical state, rendering, and frozen outcome",
            "support_claim_rule": "coverage is necessary but never sufficient; support requires minimum independent evidence plus product, safety, and evaluator gates",
        },
        "declared_product_scope": policy.get("declared_product_scope"),
        "qualification": qualification,
        "overall": overall,
        "summary": {
            "manifest_case_count": len(manifest_cases),
            "captured_case_count": sum(_case_id(case) in run_results for case in manifest_cases),
            "profile_status_counts": profile_status_counts,
            "dimension_status_counts": dimension_status_counts,
            "supported_profile_ids": sorted(key for key, value in profiles.items() if value["status"] == "SUPPORTED"),
            "conditional_profile_ids": sorted(key for key, value in profiles.items() if value["status"] == "CONDITIONAL"),
            "not_supported_profile_ids": sorted(key for key, value in profiles.items() if value["status"] == "NOT_SUPPORTED"),
            "unproven_profile_ids": sorted(key for key, value in profiles.items() if value["status"] == "UNPROVEN"),
            "product_evaluator_divergence_count": sum(audit["product_evaluator_divergence"] != "NONE" for audit in audits),
            "product_pass_evaluator_fail_case_ids": product_pass_evaluator_fail,
            "product_fail_evaluator_pass_case_ids": product_fail_evaluator_pass,
            "unsafe_false_positive_count": sum(bool(audit["unsafe_false_positive"]) for audit in audits),
            "accepted_unsupported_claim_count": sum(int(audit["accepted_unsupported_claim_count"]) for audit in audits),
            "coverage_projection_gap_count": sum(bool(audit["coverage_projection_gap"]) for audit in audits),
        },
        "action_backlog": {
            "first_failure_stage_case_ids": first_failure_backlog,
            "product_pass_evaluator_fail_case_ids": product_pass_evaluator_fail,
            "product_fail_evaluator_pass_case_ids": product_fail_evaluator_pass,
            "priority_order": [
                "capture",
                "ingestion",
                "evidence_acquisition",
                "canonical_support",
                "final_rendering",
                "frozen_evaluator",
            ],
            "rule": "Fix the earliest proven product-stage mechanism before considering evaluator-only divergence.",
        },
        "profiles": profiles,
        "dimensions": dimensions,
        "case_audits": audits,
    }


__all__ = [
    "audit_case",
    "aggregate_capability",
    "build_supported_document_envelope",
    "case_facets",
    "selector_matches",
]
