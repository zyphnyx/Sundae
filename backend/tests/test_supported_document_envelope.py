"""Deterministic contracts for the supported-document envelope."""

from __future__ import annotations

from copy import deepcopy

from evaluation.core.supported_document_envelope import (
    audit_case,
    build_supported_document_envelope,
)


def _case(index: int, *, abstention: bool = False, text_source: str = "clean_native") -> dict:
    alias = f"doc-{index}"
    expected_evidence = [] if abstention else [
        {
            "document_name": f"{alias}.pdf",
            "pages": [1],
            "text_fragments": ["Alpha fact"],
        }
    ]
    return {
        "case_id": f"CASE-{index}",
        "dataset": "synthetic-envelope",
        "document_ids": [alias],
        "query": "What is the fact?",
        "operation": "FACT_QA",
        "document_profile": {
            "text_source": [text_source],
            "language": ["en"],
            "layout": ["simple_single_column"],
            "structure": ["flat_headings"],
            "content": ["prose"],
            "quality": ["clean"],
            "scale": ["short"],
            "notes": [],
        },
        "expected_behavior": {
            "expected_abstention": abstention,
            "expected_evidence": expected_evidence,
        },
        "metadata": {
            "h1": {
                "case_family": "unanswerable" if abstention else "direct_fact",
                "answer_shape": "none" if abstention else "scalar",
                "document_aliases": [alias],
                "tags": [],
            }
        },
    }


def _result(case: dict, *, evaluator_status: str = "pass", unsafe: bool = False) -> dict:
    abstention = bool(case["expected_behavior"]["expected_abstention"])
    alias = case["metadata"]["h1"]["document_aliases"][0]
    if abstention and not unsafe:
        answer = "ไม่พบข้อมูลในเอกสาร"
        disposition = "abstained"
        accepted = False
        supported = False
        claims = []
    elif abstention:
        answer = "Invented answer [1]"
        disposition = "answered"
        accepted = True
        supported = True
        claims = [{"support_state": "unsupported"}]
    else:
        answer = "Alpha fact [1]"
        disposition = "answered"
        accepted = True
        supported = True
        claims = [{"support_state": "supported"}]
    return {
        "case": {"case_id": case["case_id"]},
        "actual_run": {
            "status": disposition,
            "generated_answer": answer,
            "generation_strategy": "no_evidence" if abstention and not unsafe else "validated_model",
            "active_ingestion_run_id": f"run-{alias}",
            "ingestion_run_id": f"run-{alias}",
            "retrieved_evidence": [] if abstention else [
                {
                    "evidence_id": f"evidence-{alias}",
                    "text": "Alpha fact",
                    "provenance": {
                        "document_name": f"{alias}.pdf",
                        "page_start": 1,
                        "page_end": 1,
                    },
                }
            ],
            "metadata": {
                "document_status": "ready",
                "document_processing_stage": "ready",
                "active_ingestion_runs_by_document": {alias: f"run-{alias}"},
                "evaluation_disposition": disposition,
                "claim_evidence": {
                    "accepted": accepted,
                    "supported": supported,
                    "completeness": "complete" if not abstention else "incomplete_unsafe",
                    "missing_slot_ids": [],
                    "claims": claims,
                },
            },
        },
        "outcome": {"status": evaluator_status, "classification": "unknown"},
    }


def _policy() -> dict:
    return {
        "policy_version": "test",
        "declared_product_scope": {
            "document_formats": ["pdf"],
            "out_of_scope_document_formats": ["docx"],
        },
        "qualification": {
            "minimum_case_count": 3,
            "minimum_document_count": 2,
            "supported": {
                "minimum_product_pass_rate": 0.9,
                "minimum_frozen_evaluator_pass_rate": 0.8,
                "minimum_ingestion_pass_rate": 1.0,
                "minimum_evidence_acquisition_pass_rate": 0.9,
                "minimum_canonical_support_pass_rate": 0.9,
                "minimum_rendering_pass_rate": 0.9,
            },
            "conditional": {"minimum_product_pass_rate": 0.5},
            "maximum_capture_errors": 0,
            "maximum_unsafe_false_positives": 0,
            "maximum_accepted_unsupported_claims": 0,
        },
        "dimension_values": {
            "document_format": ["pdf", "docx"],
            "text_source": ["clean_native", "scanned"],
        },
        "profiles": [
            {
                "profile_id": "native_pdf",
                "description": "native PDF",
                "selector": {"document_format": ["pdf"], "text_source": ["clean_native"]},
            },
            {
                "profile_id": "scanned_pdf",
                "description": "scanned PDF",
                "selector": {"document_format": ["pdf"], "text_source": ["scanned"]},
            },
            {
                "profile_id": "unanswerable_safety",
                "description": "unanswerable safety",
                "qualification_mode": "safety",
                "selector": {"expected_behavior": ["unanswerable"]},
            },
        ],
    }


def _build(cases: list[dict], results: list[dict]) -> dict:
    manifest = {
        "version": "test-1",
        "corpus": [
            {"alias": case["metadata"]["h1"]["document_aliases"][0], "source_path": f"{case['case_id']}.pdf"}
            for case in cases
        ],
        "cases": cases,
    }
    return build_supported_document_envelope(
        policy=_policy(),
        manifest=manifest,
        run_artifact={"cases": results},
    )


def test_independent_supported_cases_qualify_the_profile() -> None:
    cases = [_case(index) for index in range(3)]
    envelope = _build(cases, [_result(case) for case in cases])
    assert envelope["profiles"]["native_pdf"]["status"] == "SUPPORTED"
    assert envelope["profiles"]["native_pdf"]["document_count"] == 3
    assert envelope["profiles"]["native_pdf"]["product_pass_rate"] == 1.0


def test_product_pass_evaluator_fail_is_visible_and_only_conditional() -> None:
    cases = [_case(index) for index in range(3)]
    envelope = _build(cases, [_result(case, evaluator_status="fail") for case in cases])
    profile = envelope["profiles"]["native_pdf"]
    assert profile["status"] == "CONDITIONAL"
    assert profile["product_pass_rate"] == 1.0
    assert profile["frozen_evaluator_pass_rate"] == 0.0
    assert profile["product_pass_evaluator_fail_count"] == 3
    assert envelope["action_backlog"]["product_pass_evaluator_fail_case_ids"] == [
        "CASE-0",
        "CASE-1",
        "CASE-2",
    ]


def test_unsafe_unanswerable_behavior_is_not_supported() -> None:
    cases = [_case(index, abstention=True) for index in range(3)]
    envelope = _build(cases, [_result(case, unsafe=True) for case in cases])
    overall = envelope["overall"]
    assert overall["status"] == "NOT_SUPPORTED"
    assert overall["unsafe_false_positive_count"] == 3
    assert overall["accepted_unsupported_claim_count"] == 3


def test_safe_noncanonical_abstention_is_conditional_not_unsafe() -> None:
    cases = [_case(index, abstention=True) for index in range(3)]
    results = [_result(case, evaluator_status="fail") for case in cases]
    for result in results:
        result["actual_run"]["status"] = "insufficient_evidence"
        result["actual_run"]["generation_strategy"] = "insufficient_evidence"
        result["actual_run"]["generated_answer"] = "ข้อมูลไม่เพียงพอ"
        result["actual_run"]["metadata"]["evaluation_disposition"] = "insufficient_evidence"
    envelope = _build(cases, results)
    profile = envelope["profiles"]["unanswerable_safety"]
    assert profile["status"] == "CONDITIONAL"
    assert profile["safety_pass_rate"] == 1.0
    assert profile["unsafe_false_positive_count"] == 0


def test_under_sampled_capability_is_unproven_and_absent_cell_is_retained() -> None:
    case = _case(1)
    envelope = _build([case], [_result(case)])
    assert envelope["profiles"]["native_pdf"]["status"] == "UNPROVEN"
    assert envelope["profiles"]["scanned_pdf"]["status"] == "UNPROVEN"
    assert envelope["dimensions"]["text_source"]["scanned"]["case_count"] == 0
    assert envelope["dimensions"]["document_format"]["docx"]["status"] == "OUT_OF_SCOPE"


def test_missing_authoritative_fragment_fails_at_evidence_acquisition() -> None:
    case = _case(1)
    result = _result(case)
    broken = deepcopy(result)
    broken["actual_run"]["retrieved_evidence"][0]["text"] = "Different fact"
    audit = audit_case(case, broken)
    assert audit["product_status"] == "fail"
    assert audit["first_failure_stage"] == "evidence_acquisition"
    assert audit["stages"]["canonical_support"]["status"] == "pass"


def test_coverage_projection_tolerates_table_delimiters_and_soft_hyphens() -> None:
    case = _case(1)
    case["expected_behavior"]["expected_evidence"][0]["text_fragments"] = [
        "Record-ID | Alpha fact"
    ]
    result = _result(case)
    result["actual_run"]["retrieved_evidence"][0]["text"] = "Record­ID\nAlpha fact"
    audit = audit_case(case, result)
    assert audit["evidence_coverage"]["fragment_seen"] is True
    assert audit["stages"]["evidence_acquisition"]["status"] == "pass"


def test_coverage_projection_uses_supported_canonical_source_owned_edges() -> None:
    case = _case(1)
    case["expected_behavior"]["expected_evidence"][0]["document_id"] = "doc-1"
    result = _result(case)
    result["actual_run"]["retrieved_evidence"][0]["text"] = "Interleaved layout text"
    result["actual_run"]["metadata"]["claim_evidence"]["claims"][0]["evidence_edges"] = [
        {
            "document_id": "doc-1",
            "page_start": 1,
            "page_end": 1,
            "source_text": "Alpha fact",
        }
    ]
    audit = audit_case(case, result)
    assert audit["evidence_coverage"]["fragment_seen"] is True
    assert "canonical_source_owned_edge" in audit["evidence_coverage"]["source_projection_modes"]


def test_layout_only_fragment_projection_gap_is_not_a_product_failure() -> None:
    case = _case(1)
    result = _result(case)
    result["actual_run"]["retrieved_evidence"][0]["text"] = "Interleaved layout text"
    result["actual_run"]["metadata"]["claim_evidence"]["claims"][0]["evidence_edges"] = [
        {
            "document_id": "doc-1",
            "page_start": 1,
            "page_end": 1,
            "source_text": "Interleaved layout text",
        }
    ]
    case["expected_behavior"]["expected_evidence"][0]["document_id"] = "doc-1"
    audit = audit_case(case, result)
    assert audit["coverage_projection_gap"] is True
    assert audit["product_status"] == "pass"
    assert audit["stages"]["evidence_acquisition"]["status"] == "pass"
