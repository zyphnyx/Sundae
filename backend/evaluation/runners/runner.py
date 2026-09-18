"""Unified Sundae evaluation runner.

The default runner is offline and read-only.  Executing the production RAG
path is intentionally not implicit; callers may import precomputed outputs or
provide a separately owned executor in a future integration.
"""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from evaluation import __version__
from evaluation.adapters import DeepEvalAdapter, DoclingEvalAdapter, RAGCheckerAdapter, RagasAdapter
from evaluation.benchmarks import get_benchmark
from evaluation.core.io import dump_json
from evaluation.core.models import (
    ActualRun,
    AggregateOutcome,
    BenchmarkManifest,
    CaseResult,
    EvaluationArtifact,
    ExternalEvaluation,
    LatencyBreakdown,
    OutcomeStatus,
    RunMetadata,
)
from evaluation.datasets.loader import DATASETS_DIR, load_case_bundle
from evaluation.metrics.deterministic import build_case_result

from .legacy_import import import_legacy_artifact


BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE = DATASETS_DIR / "sundae_smoke.json"
DEFAULT_MANIFEST = BACKEND_DIR / "evaluation" / "quality_v1" / "manifest.json"


def _git_metadata() -> tuple[str | None, str | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=BACKEND_DIR.parent,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip() or None
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=BACKEND_DIR.parent,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return commit, "dirty" if status else "clean"
    except OSError:
        return None, None


def _installed_versions() -> dict[str, str | None]:
    names = ("deepeval", "ragchecker", "ragas", "docling-eval", "docling")
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _status_counts(cases: Iterable[CaseResult]) -> dict[str, int]:
    counts = {status.value: 0 for status in OutcomeStatus}
    for case in cases:
        counts[case.outcome.status.value] += 1
    return counts


def _aggregate_outcome(cases: list[CaseResult]) -> AggregateOutcome:
    counts = _status_counts(cases)
    if counts[OutcomeStatus.UNAVAILABLE.value]:
        status = OutcomeStatus.UNAVAILABLE
        reason = "one or more evaluation cases were unavailable for scoring"
    elif counts[OutcomeStatus.FAIL.value]:
        status = OutcomeStatus.FAIL
        reason = "one or more evaluation cases failed"
    elif counts[OutcomeStatus.DEGRADED.value]:
        status = OutcomeStatus.DEGRADED
        reason = "one or more evaluation cases were degraded"
    elif not cases or counts[OutcomeStatus.SKIPPED.value] + counts[OutcomeStatus.UNAVAILABLE.value] == len(cases):
        status = OutcomeStatus.SKIPPED
        reason = "no applicable evaluation case executed"
    else:
        status = OutcomeStatus.PASS
        reason = None
    return AggregateOutcome(
        status=status,
        pass_count=counts[OutcomeStatus.PASS.value],
        fail_count=counts[OutcomeStatus.FAIL.value],
        degraded_count=counts[OutcomeStatus.DEGRADED.value],
        skipped_count=counts[OutcomeStatus.SKIPPED.value],
        unavailable_count=counts[OutcomeStatus.UNAVAILABLE.value],
        reason=reason,
    )


def _performance(cases: list[CaseResult]) -> LatencyBreakdown:
    values = [case.actual_run.latency for case in cases if case.actual_run is not None]
    def total(name: str) -> float | None:
        numbers = [getattr(value, name) for value in values if getattr(value, name) is not None]
        return round(sum(numbers), 6) if numbers else None
    return LatencyBreakdown(
        ingestion_seconds=total("ingestion_seconds"),
        retrieval_seconds=total("retrieval_seconds"),
        generation_seconds=total("generation_seconds"),
        evaluation_seconds=total("evaluation_seconds"),
        total_seconds=total("total_seconds"),
    )


def _legacy_cases(paths: list[Path], manifest_path: Path) -> list[CaseResult]:
    output: list[CaseResult] = []
    for path in paths:
        output.extend(import_legacy_artifact(path, manifest_path=manifest_path))
    return output


def _load_unified_cases(path: Path) -> list[CaseResult] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or "cases" not in payload or "run" not in payload:
        return None
    try:
        return EvaluationArtifact.model_validate(payload).cases
    except Exception:
        return None


def _english_pairs(
    pairs: list[tuple[Any, ActualRun]],
) -> list[tuple[Any, ActualRun]]:
    """Select only explicitly English cases for the English-first diagnostic."""

    eligible: list[tuple[Any, ActualRun]] = []
    for case, actual in pairs:
        profile = case.document_profile
        languages = {
            value.value if hasattr(value, "value") else str(value)
            for value in (profile.language if profile is not None else ())
        }
        if languages == {"en"}:
            eligible.append((case, actual))
    return eligible


def _external_evaluations(
    cases: list[CaseResult],
    *,
    profile: str,
    execute_external: bool,
) -> list[ExternalEvaluation]:
    pairs = [
        (case.case, case.actual_run)
        for case in cases
        if case.actual_run is not None and case.case.query
    ]
    results = [
        DeepEvalAdapter().run(
            pairs,
            profile="full" if profile in {"regression", "deep", "baseline"} else "smoke",
            execute=execute_external and profile in {"smoke", "regression", "deep"},
        )
    ]
    if profile in {"deep", "baseline"}:
        english_pairs = _english_pairs(pairs)
        ragchecker_result = RAGCheckerAdapter().run(
            english_pairs,
            execute=execute_external,
            language="en",
        )
        ragchecker_result.metadata.update(
            {
                "eligible_case_count": len(english_pairs),
                "candidate_case_count": len(pairs),
                "excluded_non_english_or_unclassified_case_count": len(pairs) - len(english_pairs),
            }
        )
        results.extend(
            [
                ragchecker_result,
                RagasAdapter().run(pairs, execute=execute_external),
                DoclingEvalAdapter().run(execute=execute_external),
            ]
        )
    return [result.as_external() for result in results]


def _benchmark_manifest(name: str | None) -> BenchmarkManifest | None:
    if not name:
        return None
    return get_benchmark(name)


def run_evaluation(
    *,
    profile: str = "smoke",
    benchmark: str | None = None,
    input_artifacts: Iterable[str | Path] = (),
    manifest_path: str | Path = DEFAULT_MANIFEST,
    output: str | Path | None = None,
    execute_external: bool = False,
) -> EvaluationArtifact:
    """Run deterministic evaluation and optional adapters into one artifact."""

    if profile not in {"smoke", "regression", "deep", "baseline"}:
        raise ValueError(f"unknown evaluation profile: {profile}")
    benchmark_manifest = _benchmark_manifest(benchmark)
    input_paths = [Path(path) for path in input_artifacts]
    source_artifacts = [str(path) for path in input_paths]

    cases: list[CaseResult] = []
    if input_paths:
        for path in input_paths:
            unified = _load_unified_cases(path)
            if unified is not None:
                cases.extend(unified)
            else:
                cases.extend(_legacy_cases(paths=[path], manifest_path=Path(manifest_path)))
    elif benchmark_manifest is None:
        bundles = load_case_bundle(DEFAULT_FIXTURE)
        cases = [build_case_result(bundle.case, bundle.actual_run) for bundle in bundles]
        source_artifacts.append(str(DEFAULT_FIXTURE))

    external = _external_evaluations(
        cases,
        profile=profile,
        execute_external=execute_external,
    )
    commit, worktree = _git_metadata()
    now = datetime.now(timezone.utc)
    run_id = f"eval-{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    dependency_versions = _installed_versions()
    benchmark_versions = {benchmark_manifest.name: benchmark_manifest.version} if benchmark_manifest else {}
    all_latency = _performance(cases)
    aggregate_metrics: dict[str, float | int | str | None] = {
        "total_cases": len(cases),
        "pass_rate": round(sum(case.outcome.status is OutcomeStatus.PASS for case in cases) / len(cases), 6) if cases else None,
        "case_pass_count": sum(case.outcome.status is OutcomeStatus.PASS for case in cases),
        "case_fail_count": sum(case.outcome.status is OutcomeStatus.FAIL for case in cases),
        "case_degraded_count": sum(case.outcome.status is OutcomeStatus.DEGRADED for case in cases),
        "case_skipped_count": sum(case.outcome.status is OutcomeStatus.SKIPPED for case in cases),
        "external_evaluation_count": len(external),
    }
    if input_paths:
        aggregate_metrics.update({
            "source_artifact_count": len(input_paths),
            "baseline_is_imported": True,
        })
    artifact = EvaluationArtifact(
        run=RunMetadata(
            run_id=run_id,
            started_at_utc=now.isoformat(),
            git_commit=commit,
            worktree_status=worktree,
            runner_version=__version__,
            profile=profile,
            evaluator_dependencies=dependency_versions,
            evaluator_models={
                "deepeval": None,
                "ragchecker": None,
                "ragas": None,
                "docling-eval": None,
            },
            benchmark_versions=benchmark_versions,
            metadata={
                "read_only": True,
                "production_rag_execution": False,
                "external_execution_enabled": execute_external,
            },
        ),
        benchmark=benchmark_manifest,
        source_artifacts=source_artifacts,
        cases=cases,
        external_evaluations=external,
        aggregate_metrics=aggregate_metrics,
        outcome=_aggregate_outcome(cases),
        performance=all_latency,
    )
    if output is not None:
        dump_json(artifact, output)
    return artifact


__all__ = ["DEFAULT_FIXTURE", "DEFAULT_MANIFEST", "run_evaluation"]
