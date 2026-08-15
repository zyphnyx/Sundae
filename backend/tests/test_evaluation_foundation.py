from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from jsonschema import validate

from evaluation.adapters import DeepEvalAdapter, DoclingEvalAdapter, RAGCheckerAdapter, RagasAdapter
from evaluation.benchmarks import all_benchmarks
from evaluation.core.capabilities import capability_matrix, matrix_tags
from evaluation.core.io import load_artifact, schema_payload
from evaluation.core.models import DocumentCapabilityMatrix, EvaluationArtifact, EvaluationCase, OutcomeStatus
from evaluation.datasets.loader import DATASETS_DIR, load_case_bundle
from evaluation.metrics.deterministic import build_case_result
from evaluation.mutations import apply_mutation, compare_invariants
from evaluation.runners.legacy_import import import_cloud_validator_artifact
from evaluation.runners.runner import _english_pairs, run_evaluation


BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_smoke_fixture_uses_canonical_deterministic_metrics() -> None:
    bundles = load_case_bundle(DATASETS_DIR / "sundae_smoke.json")

    results = [build_case_result(bundle.case, bundle.actual_run) for bundle in bundles]

    assert [result.case.case_id for result in results] == ["ANS-001", "ANS-004", "UNANS-001"]
    assert all(result.outcome.status is OutcomeStatus.PASS for result in results)
    assert all(result.metrics for result in results)


def test_parsing_only_case_is_valid_without_actual_run() -> None:
    case = EvaluationCase(case_id="parse-only", dataset="unit", query=None)

    result = build_case_result(case, None)

    assert result.actual_run is None
    assert result.outcome.status is OutcomeStatus.SKIPPED
    assert result.metrics[0].metric_id == "actual_run_present"


def test_capability_matrix_keeps_dimensions_independent() -> None:
    profile = capability_matrix(
        text_source=["scanned"],
        language=["th", "en"],
        layout=["multi_column"],
        content=["tables", "prose"],
    )

    assert matrix_tags(profile) == {
        "text_source": ["scanned"],
        "language": ["th", "en"],
        "layout": ["multi_column"],
        "content": ["tables", "prose"],
    }


def test_runner_writes_machine_checkable_artifact() -> None:
    destination = BACKEND_DIR / "tmp" / "evaluation-foundation-test.json"
    destination.parent.mkdir(parents=True, exist_ok=True)

    artifact = run_evaluation(profile="smoke", output=destination)
    payload = json.loads(destination.read_text(encoding="utf-8"))

    validate(instance=payload, schema=schema_payload())
    loaded = load_artifact(destination)
    imported = run_evaluation(profile="smoke", input_artifacts=[destination])
    assert isinstance(loaded, EvaluationArtifact)
    assert artifact.aggregate_metrics["total_cases"] == 3
    assert artifact.outcome.status is OutcomeStatus.PASS
    assert imported.aggregate_metrics["total_cases"] == 3


def test_optional_adapters_are_lazy_and_convert_real_fixture_cases() -> None:
    bundle = load_case_bundle(DATASETS_DIR / "sundae_smoke.json")[0]
    assert bundle.actual_run is not None
    case = bundle.case
    actual = bundle.actual_run

    deep_eval_payload = DeepEvalAdapter.to_payload(case, actual)
    ragchecker_payload = RAGCheckerAdapter.to_payload(case, actual)
    ragas_sample = RagasAdapter.to_sample(case, actual)

    assert deep_eval_payload["input"] == case.query
    assert deep_eval_payload["retrieval_context"]
    assert ragchecker_payload["query_id"] == case.case_id
    assert ragas_sample["user_input"] == case.query
    assert isinstance(DeepEvalAdapter().run([(case, actual)], execute=False).status, str)
    assert isinstance(RAGCheckerAdapter().run([(case, actual)], execute=False).status, str)
    assert isinstance(RagasAdapter().run([(case, actual)], execute=False).status, str)
    assert isinstance(DoclingEvalAdapter().run(execute=False).status, str)


def test_ragchecker_default_path_requires_explicit_english_capability() -> None:
    bundle = load_case_bundle(DATASETS_DIR / "sundae_smoke.json")[0]
    assert bundle.actual_run is not None
    english_case = EvaluationCase(
        case_id="english-only",
        dataset="unit",
        query="What is the answer?",
        document_profile=DocumentCapabilityMatrix(language=["en"]),
    )

    assert _english_pairs([(bundle.case, bundle.actual_run)]) == []
    assert _english_pairs([(english_case, bundle.actual_run)]) == [(english_case, bundle.actual_run)]


def test_benchmark_registry_is_metadata_only() -> None:
    names = {benchmark.name for benchmark in all_benchmarks()}

    assert names == {"OmniDocBench", "MIRACL", "RAGBench"}
    assert all(benchmark.bundled is False for benchmark in all_benchmarks())
    assert all(benchmark.manual_only is True for benchmark in all_benchmarks())


def test_mutations_copy_actual_run_and_preserve_explicit_answer_contract() -> None:
    bundle = load_case_bundle(DATASETS_DIR / "sundae_smoke.json")[0]
    assert bundle.actual_run is not None
    baseline = bundle.actual_run

    variant = apply_mutation(baseline, "header_footer_insertion")
    checks = compare_invariants(bundle.case, baseline, variant)

    assert variant is not baseline
    assert baseline.retrieved_evidence[0].text.startswith("ข้อ 1.")
    assert variant.retrieved_evidence[0].text.startswith("บริษัทซันเดย์")
    assert checks["answer_status_preserved"] is True
    assert checks["answer_text_preserved"] is True


def test_cloud_legacy_import_preserves_nested_operation_statuses() -> None:
    results = import_cloud_validator_artifact(
        BACKEND_DIR / "artifacts" / "cloud-rag-release-validation-20260814T101749Z.json"
    )
    counts = Counter(result.outcome.status.value for result in results)

    assert len(results) == 42
    assert counts == {"pass": 24, "degraded": 8, "fail": 10}
    first = results[0]
    assert first.outcome.status is OutcomeStatus.PASS
    assert first.actual_run is not None
    assert first.actual_run.structural_trace is not None
    assert first.actual_run.structural_trace.selected_pages == [4, 4]
    assert first.actual_run.latency.total_seconds is not None
