from __future__ import annotations

from evaluation.adapters.ragas import RagasAdapter
from evaluation.datasets.loader import DATASETS_DIR, load_case_bundle
from evaluation.e1.foundation import build_eligibility_matrix, build_interchange
from scripts.prepare_ragas_v10 import _validate_capture


def test_ragas_reference_uses_expected_facts_without_inventing_missing_reference() -> None:
    bundle = load_case_bundle(DATASETS_DIR / "sundae_smoke.json")[0]
    expected = bundle.case.expected_behavior.model_copy(
        update={"expected_answer": None, "expected_facts": ["authoritative fact"]}
    )
    case = bundle.case.model_copy(update={"expected_behavior": expected})
    sample = RagasAdapter.to_sample(case, bundle.actual_run)

    assert sample["reference"] == "authoritative fact"
    assert sample["ground_truth"] == "authoritative fact"

    no_reference = expected.model_copy(update={"expected_facts": []})
    case_without_reference = case.model_copy(update={"expected_behavior": no_reference})
    sample_without_reference = RagasAdapter.to_sample(case_without_reference, bundle.actual_run)
    assert "reference" not in sample_without_reference
    assert "ground_truth" not in sample_without_reference


def test_v10_interchange_preserves_source_identity_and_reference_eligibility() -> None:
    payload = {
        "aggregate_metrics": {"capture_error_count": 0},
        "external_evaluations": [],
        "cases": [
            {
                "case": {
                    "case_id": "V10-001",
                    "query": "What is the value?",
                    "document_profile": {"language": ["en"]},
                    "expected_behavior": {
                        "expected_answer": "42",
                        "expected_facts": ["42"],
                        "expected_abstention": False,
                    },
                },
                "actual_run": {
                    "generated_answer": "42 [1]",
                    "raw_generated_answer": "42 [1]",
                    "retrieved_evidence": [
                        {
                            "evidence_id": "e-1",
                            "text": "The value is 42.",
                            "provenance": {"document_id": "doc-1"},
                        }
                    ],
                    "citations": [
                        {
                            "citation_id": "[1]",
                            "evidence_ids": ["e-1"],
                            "source_owned": True,
                        }
                    ],
                    "metadata": {},
                    "status": "answered",
                },
                "outcome": {"status": "pass"},
            }
        ],
    }

    capture = _validate_capture(payload)
    interchange = build_interchange(
        payload,
        {"clusters": []},
        source_artifact="v10.json",
        source_sha256="ABC",
    )
    eligibility = build_eligibility_matrix(interchange)

    assert capture["case_count"] == 1
    assert interchange["construction"]["source_artifact"] == "v10.json"
    assert interchange["construction"]["source_sha256"] == "ABC"
    assert interchange["cases"][0]["actual_output"] == "42 [1]"
    assert interchange["cases"][0]["retrieval_context_ordered"][0]["evidence_id"] == "e-1"
    assert eligibility["summary"]["ragas"]["answer_accuracy"] == {"ELIGIBLE": 1}


def test_v10_capture_rejects_external_evaluation_or_capture_errors() -> None:
    base = {
        "cases": [{"case": {"case_id": "x", "query": "q"}, "actual_run": {"generated_answer": "a"}}],
        "aggregate_metrics": {"capture_error_count": 1},
        "external_evaluations": [],
    }
    try:
        _validate_capture(base)
    except ValueError as exc:
        assert "capture errors" in str(exc)
    else:
        raise AssertionError("capture errors must fail closed")

    base["aggregate_metrics"]["capture_error_count"] = 0
    base["cases"] = [{"case": {}, "actual_run": {}}]
    base["external_evaluations"] = [{"adapter": "ragas"}]
    try:
        _validate_capture(base)
    except ValueError as exc:
        assert "external evaluations" in str(exc)
    else:
        raise AssertionError("pre-scored input must fail closed")
