"""E1 frozen-capture adapter contract tests."""

from __future__ import annotations

from evaluation.e1.foundation import (
    build_calibration_subset,
    build_eligibility_matrix,
    build_interchange,
    load_frozen_inputs,
    validate_contracts,
    verify_frozen_inputs,
)


def _prepared():
    baseline, clusters = load_frozen_inputs()
    interchange = build_interchange(baseline, clusters)
    eligibility = build_eligibility_matrix(interchange)
    subset = build_calibration_subset(interchange)
    return baseline, interchange, eligibility, subset


def test_e1_frozen_hashes_and_shape() -> None:
    baseline, _clusters = load_frozen_inputs()
    checks = verify_frozen_inputs(baseline)
    assert all(item.get("immutable", True) for item in checks.values())
    assert checks["baseline_shape"]["valid"] is True


def test_e1_adapter_contracts() -> None:
    baseline, interchange, eligibility, subset = _prepared()
    result = validate_contracts(baseline, interchange, eligibility, subset)
    assert result["passed"] is True
    assert result["assertion_count"] == 19


def test_e1_reference_authority_and_eligibility() -> None:
    _baseline, interchange, eligibility, _subset = _prepared()
    assert len(interchange["cases"]) == 63
    assert sum(case["reference_answer"] is not None for case in interchange["cases"]) == 63
    assert sum(bool(case["retrieval_context_ordered"]) for case in interchange["cases"]) == 43
    assert all(
        not (case["reference_provenance"] or {}).get("semantics_invented")
        for case in interchange["cases"]
    )
    statuses = {row["eligibility"] for row in eligibility["rows"]}
    assert statuses <= {
        "ELIGIBLE",
        "NOT_APPLICABLE_MISSING_REFERENCE",
        "NOT_APPLICABLE_MISSING_CONTEXT",
        "NOT_APPLICABLE_OTHER",
    }


def test_e1_calibration_subset_is_deterministic_and_stratified() -> None:
    _baseline, interchange, _eligibility, first = _prepared()
    second = build_calibration_subset(interchange)
    assert first == second
    assert len(first["case_ids"]) == len(set(first["case_ids"])) == 16
    clusters = first["cluster_coverage"]
    assert clusters["INTERNAL_PASS"] >= 3
    assert clusters["SR3-GENERATION-ANSWERABLE-ABSTENTION"] >= 4
    assert clusters["SR3-GENERATION-UNANSWERABLE-OVERANSWER"] >= 2
    assert clusters["SR3-GENERATION-REQUIRED-FACT-OMISSION"] >= 1
    assert clusters["SR3-RETRIEVAL-EVIDENCE-MISS"] == 1
    assert set(first["language_coverage"]) == {"en", "mixed", "th"}
    assert "HET-UNANS-008" in first["case_ids"]
