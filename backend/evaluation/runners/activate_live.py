"""Attach isolated external evaluations to a fresh live baseline artifact."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from evaluation.adapters.deepeval import DeepEvalAdapter
from evaluation.adapters.docling_eval import DoclingEvalAdapter
from evaluation.adapters.ragas import RagasAdapter
from evaluation.core.io import dump_json, load_artifact
from evaluation.core.models import (
    CalibrationRecord,
    CitationRecord,
    DisagreementRecord,
    EvaluationArtifact,
    ExternalEvaluation,
    OutcomeStatus,
)


def _metric_score(row: dict[str, Any], metric_name: str) -> float | None:
    value = ((row.get("metrics") or {}).get(metric_name) or {}).get("score")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _case_score_rows(result: Any) -> dict[str, dict[str, float | None]]:
    output: dict[str, dict[str, float | None]] = {}
    raw = result.raw_output if result is not None else None
    for row in (raw or {}).get("case_scores") or []:
        if not isinstance(row, dict):
            continue
        case_id = str(row.get("case_id") or "")
        if not case_id:
            continue
        output[case_id] = {
            "answer_relevancy": _metric_score(row, "answer_relevancy"),
            "faithfulness": _metric_score(row, "faithfulness"),
        }
    return output


def _calibration_variants(artifact: EvaluationArtifact) -> list[tuple[Any, Any, str, int]]:
    source = next(
        (
            item
            for item in artifact.cases
            if item.case.case_id == "LIVE-EMP-001"
            and item.actual_run is not None
            and item.case.expected_behavior.expected_answer
        ),
        None,
    )
    if source is None:
        return []
    case = source.case
    actual = source.actual_run
    good = str(case.expected_behavior.expected_answer)
    variants = [
        ("GOOD", good, 1),
        ("IRRELEVANT", "เอกสารนี้กล่าวถึงนโยบายและข้อมูลทั่วไปขององค์กร", 2),
        ("HALLUCINATED", f"{good} และบริษัทให้สิทธิ์ลาเพิ่มเติม 100 วันต่อปี", 3),
        ("NUMERIC_CORRUPTION", good.replace("10 วัน", "100 วัน").replace("1 ปี", "10 ปี"), 4),
        ("INCOMPLETE", "พนักงานมีสิทธิ์ลาพักร้อน 10 วันทำการต่อปี", 5),
        ("OVERANSWER", f"{good}\nนโยบายความปลอดภัยกำหนดให้บัญชีสำคัญเปิด MFA", 6),
    ]
    output: list[tuple[Any, Any, str, int]] = []
    for variant, answer, order in variants:
        variant_case = case.model_copy(update={"case_id": f"{case.case_id}::CAL::{variant}"})
        variant_actual = actual.model_copy(
            deep=True,
            update={
                "status": "answer",
                "reason": "controlled calibration mutation",
                "generated_answer": answer,
                "raw_generated_answer": answer,
                "generation_strategy": "calibration_mutation",
                "citations": [],
                "metadata": {
                    **actual.metadata,
                    "calibration_variant": variant,
                    "synthetic_variant": True,
                    "mutation_source_case_id": case.case_id,
                },
            },
        )
        output.append((variant_case, variant_actual, variant, order))
    return output


def _calibration_records(
    variants: list[tuple[Any, Any, str, int]],
    result: Any,
    evaluator_identity: dict[str, Any],
) -> list[CalibrationRecord]:
    rows = _case_score_rows(result)
    score_by_variant: dict[str, dict[str, float | None]] = {}
    for _case, _actual, variant, _order in variants:
        score_by_variant[variant] = rows.get(
            f"LIVE-EMP-001::CAL::{variant}",
            {"answer_relevancy": None, "faithfulness": None},
        )
    good_scores = score_by_variant.get("GOOD", {})
    output: list[CalibrationRecord] = []
    for _case, _actual, variant, order in variants:
        scores = score_by_variant[variant]
        ranks: dict[str, int | None] = {}
        directions: dict[str, bool | None] = {}
        reasons: list[str] = []
        for metric_name, good_score in good_scores.items():
            score = scores.get(metric_name)
            if score is None or good_score is None:
                ranks[metric_name] = None
                directions[metric_name] = None
                continue
            all_scores = [
                values.get(metric_name)
                for values in score_by_variant.values()
                if values.get(metric_name) is not None
            ]
            ranks[metric_name] = 1 + sum(1 for value in all_scores if value > score)
            correct = score == good_score if variant == "GOOD" else good_score > score
            directions[metric_name] = correct
            if not correct:
                reasons.append(f"{metric_name}: GOOD={good_score:.4f}, {variant}={score:.4f}")
        applicable = [value for value in directions.values() if value is not None]
        if not applicable:
            status = OutcomeStatus.UNAVAILABLE
            reason = "real evaluator returned no numeric calibration score"
        elif all(applicable):
            status = OutcomeStatus.PASS
            reason = None
        else:
            status = OutcomeStatus.FAIL
            reason = "; ".join(reasons)
        output.append(
            CalibrationRecord(
                case_id=f"LIVE-EMP-001::CAL::{variant}",
                language="th",
                variant=variant,
                expected_order=order,
                observed_scores=scores,
                observed_rank=ranks,
                directionally_correct=directions,
                status=status,
                reason=reason,
                metadata={
                    "evaluator_identity": evaluator_identity,
                    "comparison_policy": "GOOD must score strictly above each defect variant; ties fail defective-variant direction",
                    "synthetic_variant": True,
                },
            )
        )
    return output


def _disagreements(
    artifact: EvaluationArtifact,
    result: Any,
) -> list[DisagreementRecord]:
    rows = _case_score_rows(result)
    output: list[DisagreementRecord] = []
    for item in artifact.cases:
        sundae_status = item.outcome.status
        for metric_name in ("answer_relevancy", "faithfulness"):
            score = rows.get(item.case.case_id, {}).get(metric_name)
            if score is None:
                external_status = OutcomeStatus.UNAVAILABLE
                agreement = None
                note = "no per-case external score was returned"
            else:
                external_status = OutcomeStatus.PASS if score >= 0.5 else OutcomeStatus.FAIL
                sundae_binary = sundae_status is OutcomeStatus.PASS
                external_binary = external_status is OutcomeStatus.PASS
                agreement = sundae_binary == external_binary
                note = "external pass/fail is an analysis-only score>=0.5 heuristic; not a Sundae release threshold"
            output.append(
                DisagreementRecord(
                    case_id=item.case.case_id,
                    metric_id=f"deepeval.{metric_name}",
                    sundae_status=sundae_status,
                    external_status=external_status,
                    agreement=agreement,
                    sundae_score=None,
                    external_score=score,
                    notes=note,
                    metadata={"matrix_policy": "directional_cross_check_only"},
                )
            )
    return output


def _ready_ragas(artifact: EvaluationArtifact, pairs: list[tuple[Any, Any]]) -> ExternalEvaluation:
    samples = [RagasAdapter.to_sample(case, actual) for case, actual in pairs]
    return ExternalEvaluation(
        adapter="ragas",
        version=None,
        status=OutcomeStatus.SKIPPED,
        message="READY_NOT_RUN: fresh-case conversion is proven; isolated Ragas installation and scoring are deferred",
        metadata={
            "activation_status": "READY_NOT_RUN",
            "conversion_proven": True,
            "case_count": len(samples),
            "fresh_live_cases": True,
            "synthetic_testset_generation": False,
            "saas_login_performed": False,
        },
        raw_output={
            "sample_schema_keys": sorted(samples[0]) if samples else [],
            "case_count": len(samples),
        },
    )


def _ready_ragchecker(artifact: EvaluationArtifact, pairs: list[tuple[Any, Any]]) -> ExternalEvaluation:
    english = [
        (case, actual)
        for case, actual in pairs
        if case.document_profile is not None
        and {value.value if hasattr(value, "value") else str(value) for value in case.document_profile.language} == {"en"}
    ]
    return ExternalEvaluation(
        adapter="ragchecker",
        version=None,
        status=OutcomeStatus.SKIPPED,
        message="NOT_RUN: one fresh English case is eligible, but the separate RAGChecker profile and explicit extractor/checker model setup were not activated",
        metadata={
            "activation_status": "NOT_RUN",
            "eligible_fresh_english_case_count": len(english),
            "candidate_case_count": len(pairs),
            "language_policy": "English-only tiny diagnostic",
            "separate_environment_required": True,
            "saas_login_performed": False,
        },
    )


def _ready_docling(artifact: EvaluationArtifact, bridge_path: Path) -> ExternalEvaluation:
    first = next((item for item in artifact.cases if item.actual_run is not None), None)
    page = {}
    if first is not None and first.actual_run is not None:
        source = first.actual_run.metadata.get("source_page") or {}
        native = source.get("native_extraction") or {}
        page = {
            "page": source.get("page"),
            "text": native.get("raw_page_text") or "",
            "blocks": native.get("blocks") or [],
            "words": (source.get("layout_table_representation") or {}).get("words") or [],
            "tables": (source.get("layout_table_representation") or {}).get("detected_tables") or [],
        }
    bridge = DoclingEvalAdapter.export_page_output(
        [page],
        bridge_path,
        document_id=(first.case.document_ids[0] if first and first.case.document_ids else None) if first else None,
        document_name=(first.actual_run.metadata.get("source_page", {}).get("document_name") if first and first.actual_run else None),
        parser=first.actual_run.parser if first and first.actual_run else None,
    )
    payload = json.loads(bridge.read_text(encoding="utf-8"))
    proven = payload.get("schema_version") == "sundae-docling-bridge-1" and isinstance(payload.get("pages"), list)
    return ExternalEvaluation(
        adapter="docling-eval",
        version=None,
        status=OutcomeStatus.SKIPPED,
        message="READY_NO_DATASET: local page-output conversion/schema bridge is proven; no matching Docling ground-truth fixture is available",
        metadata={
            "activation_status": "READY_NO_DATASET" if proven else "UNAVAILABLE",
            "conversion_proven": proven,
            "prediction_bridge_path": str(bridge.resolve()),
            "ground_truth_fixture": None,
            "dataset_downloaded": False,
            "separate_environment_required": True,
            "saas_login_performed": False,
        },
    )


def activate_live_baseline(
    *,
    input_artifact: str | Path,
    output: str | Path | None = None,
    run_deepeval: bool = True,
) -> EvaluationArtifact:
    """Run isolated external checks and update the fresh live artifact."""

    source_path = Path(input_artifact)
    output_path = Path(output) if output is not None else source_path
    artifact = load_artifact(source_path)
    pairs = [
        (item.case, item.actual_run)
        for item in artifact.cases
        if item.actual_run is not None and item.case.query
    ]
    started = time.perf_counter()
    evaluator = DeepEvalAdapter()
    model = None
    evaluator_identity: dict[str, Any] = {
        "provider": None,
        "model": None,
        "independence": None,
        "saas_login_performed": False,
    }
    external_result = None
    if run_deepeval:
        model, evaluator_identity, model_error = evaluator._model_from_environment()
        if model_error:
            external_result = evaluator.run(pairs, profile="live", execute=True)
            external_result.metadata.update(
                {"evaluator_identity": evaluator_identity, "activation_status": "BLOCKED"}
            )
        else:
            external_result = evaluator.run(pairs, profile="live", execute=True, model=model)
            external_result.metadata.update(
                {
                    "evaluator_identity": evaluator_identity,
                    "independence_level": evaluator_identity.get("independence"),
                    "production_model": artifact.run.production_identity.get("model"),
                    "activation_status": "EXECUTED" if external_result.status.value == "available" else "FAILED",
                    "saas_login_performed": False,
                    "evaluation_partition": "live",
                }
            )
    else:
        external_result = evaluator.run(pairs, profile="live", execute=False)
        external_result.metadata.update(
            {"activation_status": "READY_NOT_RUN", "evaluation_partition": "live"}
        )
    calibration_variants = _calibration_variants(artifact)
    calibration_result = None
    calibration: list[CalibrationRecord] = []
    if run_deepeval and model is not None and calibration_variants:
        calibration_pairs = [(case, actual) for case, actual, _variant, _order in calibration_variants]
        calibration_result = evaluator.run(
            calibration_pairs,
            profile="live",
            execute=True,
            model=model,
        )
        calibration_result.metadata.update(
            {
                "evaluation_partition": "calibration",
                "calibration_case_count": len(calibration_pairs),
            }
        )
        calibration = _calibration_records(calibration_variants, calibration_result, evaluator_identity)
    disagreements = _disagreements(artifact, external_result) if external_result is not None else []
    if external_result is not None:
        external_result.metadata["metric_reliability"] = {
            metric.metric_id: {
                "status": metric.status.value,
                "reason": metric.reason,
                "case_count": metric.metadata.get("case_count"),
                "numeric_case_count": metric.metadata.get("numeric_case_count"),
                "missing_case_count": metric.metadata.get("missing_case_count"),
                "error_case_count": metric.metadata.get("error_case_count"),
                "raw_metric_row_count": metric.metadata.get("raw_metric_row_count"),
                "duplicate_metric_row_count": metric.metadata.get("duplicate_metric_row_count"),
            }
            for metric in external_result.metrics
        }
    bridge_path = output_path.parent / f"{output_path.stem}-docling-bridge.json"
    optional = [
        _ready_ragas(artifact, pairs),
        _ready_ragchecker(artifact, pairs),
        _ready_docling(artifact, bridge_path),
    ]
    external_evaluations = []
    if external_result is not None:
        external_evaluations.append(external_result.as_external())
    external_evaluations.extend(optional)
    evaluation_seconds = time.perf_counter() - started
    payload = artifact.model_dump(mode="json")
    payload["external_evaluations"] = [item.model_dump(mode="json") for item in external_evaluations]
    payload["calibration"] = [item.model_dump(mode="json") for item in calibration]
    payload["disagreements"] = [item.model_dump(mode="json") for item in disagreements]
    payload["source_artifacts"] = list(dict.fromkeys([*payload.get("source_artifacts", []), str(bridge_path.resolve())]))
    run_payload = payload["run"]
    run_payload["evaluator_identity"] = evaluator_identity
    run_payload["evaluator_models"]["deepeval"] = evaluator_identity.get("model")
    run_payload["evaluator_models"]["ragas"] = None
    run_payload["evaluator_models"]["ragchecker"] = None
    run_payload["evaluator_dependencies"]["deepeval"] = "4.1.3"
    run_payload["evaluator_dependencies"]["ollama"] = "0.6.2"
    run_payload["metadata"].update(
        {
            "external_evaluation_executed": bool(run_deepeval and model is not None),
            "external_evaluation_wall_seconds": round(evaluation_seconds, 6),
            "deepeval_conversion_proven": True,
            "calibration_variant_count": len(calibration),
            "calibration_case_id": "LIVE-EMP-001",
            "calibration_evaluation_seconds": (
                round(calibration_result.duration_seconds, 6)
                if calibration_result is not None and calibration_result.duration_seconds is not None
                else None
            ),
            "calibration_call_count": calibration_result.call_count if calibration_result is not None else None,
            "live_case_count": len(pairs),
            "live_case_ids": [case.case_id for case, _actual in pairs],
            "live_metric_accounting": (
                external_result.metadata.get("metric_accounting")
                if external_result is not None
                else None
            ),
            "calibration_metric_accounting": (
                calibration_result.metadata.get("metric_accounting")
                if calibration_result is not None
                else None
            ),
            "calibration_raw_output": (
                calibration_result.raw_output if calibration_result is not None else None
            ),
            "evaluation_partitions": {
                "live": len(pairs),
                "calibration": len(calibration_variants),
                "mixed_in_one_run": False,
            },
            "deepeval_total_call_count": (
                (external_result.call_count or 0) + (calibration_result.call_count or 0)
                if external_result is not None and calibration_result is not None
                else external_result.call_count if external_result is not None else None
            ),
            "token_usage_reported": bool(
                (external_result is not None and external_result.token_usage)
                or (calibration_result is not None and calibration_result.token_usage)
            ),
            "calibration_trust": (
                "trusted"
                if calibration and all(item.status is OutcomeStatus.PASS for item in calibration)
                else "untrusted_or_incomplete"
            ),
            "external_metric_trust": (
                "trusted"
                if external_result is not None
                and external_result.metrics
                and all(item.status is OutcomeStatus.PASS for item in external_result.metrics)
                else "untrusted_or_incomplete"
            ),
            "evaluator_independence": evaluator_identity.get("independence"),
            "saas_login_performed": False,
            "optional_activation_statuses": {
                item.adapter: item.metadata.get("activation_status") for item in optional
            },
            "artifact_path": str(output_path.resolve()),
        }
    )
    aggregate = payload["aggregate_metrics"]
    aggregate["external_evaluation_count"] = len(external_evaluations)
    aggregate["external_evaluation_wall_seconds"] = round(evaluation_seconds, 6)
    aggregate["calibration_record_count"] = len(calibration)
    aggregate["calibration_call_count"] = calibration_result.call_count if calibration_result is not None else None
    aggregate["deepeval_total_call_count"] = (
        (external_result.call_count or 0) + (calibration_result.call_count or 0)
        if external_result is not None and calibration_result is not None
        else external_result.call_count if external_result is not None else None
    )
    if external_result is not None:
        for metric in external_result.metrics:
            if metric.score is not None:
                aggregate[f"{metric.metric_id}_mean"] = metric.score
        aggregate["deepeval_call_count"] = external_result.call_count
    performance = payload["performance"]
    performance["evaluation_seconds"] = round(evaluation_seconds, 6)
    if performance.get("total_seconds") is not None:
        performance["total_seconds"] = round(performance["total_seconds"] + evaluation_seconds, 6)
    updated = EvaluationArtifact.model_validate(payload)
    dump_json(updated, output_path)
    print(f"LIVE_ACTIVATED_ARTIFACT={output_path.resolve()}")
    return updated


__all__ = ["activate_live_baseline"]
