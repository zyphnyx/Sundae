"""Reduce three frozen E1 calibration repetitions and freeze thresholds."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.e1.execution import RUNS_ROOT, load_execution_inputs, sha256_file, write_new_json  # noqa: E402
from evaluation.e1.foundation import BASELINES, METRIC_SPECS, read_json, verify_frozen_inputs, load_frozen_inputs  # noqa: E402


FRAMEWORKS = ("deepeval", "ragas", "ragchecker")
GRID = tuple(round(index / 10, 1) for index in range(11))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", required=True)
    return parser.parse_args()


def safe_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def binary_metrics(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    tp = sum(predicted and actual for predicted, actual in pairs)
    fp = sum(predicted and not actual for predicted, actual in pairs)
    tn = sum(not predicted and not actual for predicted, actual in pairs)
    fn = sum(not predicted and actual for predicted, actual in pairs)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    balanced = (
        (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "eligible_pairs": len(pairs),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced,
        "f1": f1,
        "accuracy": safe_div(tp + tn, len(pairs)),
        "internal_positive": tp + fn,
        "internal_negative": tn + fp,
        "external_positive": tp + fp,
        "external_negative": tn + fn,
    }


def verdict(value: float, threshold: float, higher_is_better: bool) -> bool:
    return value >= threshold if higher_is_better else value <= threshold


def load_runs(timestamp: str) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    runs: dict[str, list[dict[str, Any]]] = {}
    manifest: dict[str, Any] = {}
    for framework in FRAMEWORKS:
        paths = [
            RUNS_ROOT / timestamp / f"{framework}-calibration-r{repetition}.json"
            for repetition in (1, 2, 3)
        ]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"missing calibration runs: {missing}")
        framework_runs = [read_json(path) for path in paths]
        for repetition, run in enumerate(framework_runs, start=1):
            if run.get("phase") != "calibration" or run.get("repetition") != repetition:
                raise RuntimeError(f"invalid calibration identity: {paths[repetition - 1]}")
            if run.get("case_count") != 16 or run.get("production_rag_executed") is not False:
                raise RuntimeError(f"invalid calibration scope: {paths[repetition - 1]}")
            if run.get("remote_private_data_egress") is not False:
                raise RuntimeError(f"remote egress flag failed: {paths[repetition - 1]}")
        runs[framework] = framework_runs
        manifest[framework] = [
            {"path": str(path), "sha256": sha256_file(path)} for path in paths
        ]
    return runs, manifest


def normalize_reason(value: Any) -> str | None:
    if value is None:
        return None
    return " ".join(str(value).split())


def repeatability_rows(
    framework: str,
    runs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    indexed = [
        {(row["metric"], row["case_id"]): row for row in run["rows"]}
        for run in runs
    ]
    if not (set(indexed[0]) == set(indexed[1]) == set(indexed[2])):
        raise RuntimeError(f"{framework} calibration row keys changed between repetitions")
    rows: list[dict[str, Any]] = []
    for metric, case_id in sorted(indexed[0]):
        source = [index[(metric, case_id)] for index in indexed]
        values = [
            float(row["value"])
            for row in source
            if isinstance(row.get("value"), (int, float))
        ]
        reasons = [normalize_reason(row.get("reason")) for row in source]
        spec = METRIC_SPECS[framework][metric]
        default = float(spec["default_threshold"])
        verdicts = [verdict(value, default, bool(spec["higher_is_better"])) for value in values]
        adjacent = [abs(values[index] - values[index - 1]) for index in range(1, len(values))]
        rows.append(
            {
                "framework": framework,
                "metric": metric,
                "case_id": case_id,
                "language": source[0].get("language"),
                "internal_status": source[0].get("internal_status"),
                "internal_failure_cluster": source[0].get("internal_failure_cluster"),
                "eligibility": source[0].get("eligibility"),
                "runs": [
                    {
                        "repetition": index + 1,
                        "status": row.get("status"),
                        "value": row.get("value"),
                        "reason": row.get("reason"),
                        "error": row.get("error"),
                    }
                    for index, row in enumerate(source)
                ],
                "completed_run_count": len(values),
                "mean": statistics.fmean(values) if values else None,
                "median": statistics.median(values) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "population_standard_deviation": statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None,
                "range": max(values) - min(values) if values else None,
                "absolute_adjacent_run_deltas": adjacent,
                "mean_absolute_run_to_run_delta": statistics.fmean(adjacent) if adjacent else None,
                "maximum_run_to_run_delta": max(adjacent) if adjacent else None,
                "default_threshold": default,
                "binary_verdicts_at_default": verdicts,
                "binary_verdict_changed": len(set(verdicts)) > 1,
                "reason_unique_count": len({reason for reason in reasons if reason is not None}),
                "reason_text_changed": len({reason for reason in reasons if reason is not None}) > 1,
                "framework_exception_count": sum(row.get("status") == "FRAMEWORK_EXCEPTION" for row in source),
            }
        )

    summaries: dict[str, Any] = {}
    by_metric: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_metric[row["metric"]].append(row)
    for metric, metric_rows in sorted(by_metric.items()):
        eligible = [row for row in metric_rows if row["eligibility"] == "ELIGIBLE"]
        complete = [row for row in eligible if row["completed_run_count"] == 3]
        deltas = [
            float(row["mean_absolute_run_to_run_delta"])
            for row in complete
            if row["mean_absolute_run_to_run_delta"] is not None
        ]
        maximums = [
            float(row["maximum_run_to_run_delta"])
            for row in complete
            if row["maximum_run_to_run_delta"] is not None
        ]
        flip_count = sum(bool(row["binary_verdict_changed"]) for row in complete)
        reason_changed = sum(bool(row["reason_text_changed"]) for row in complete)
        completion_rate = safe_div(len(complete), len(eligible)) or 0.0
        mean_delta = statistics.fmean(deltas) if deltas else None
        flip_percentage = safe_div(flip_count, len(complete)) or 0.0
        if completion_rate < 0.95 or (mean_delta is not None and mean_delta > 0.15) or flip_percentage > 0.20:
            stability = "UNSTABLE"
        elif (mean_delta is not None and mean_delta > 0.05) or flip_percentage > 0:
            stability = "MODERATE_VARIANCE"
        else:
            stability = "STABLE"
        summaries[metric] = {
            "eligible_case_count": len(eligible),
            "complete_triplet_count": len(complete),
            "completion_rate": completion_rate,
            "mean_absolute_run_to_run_delta": mean_delta,
            "maximum_run_to_run_delta": max(maximums) if maximums else None,
            "binary_verdict_flip_case_count": flip_count,
            "binary_verdict_flip_percentage": flip_percentage,
            "reason_text_variability_case_count": reason_changed,
            "reason_text_variability_percentage": safe_div(reason_changed, len(complete)),
            "framework_exception_row_count": sum(row["framework_exception_count"] for row in eligible),
            "stability_classification": stability,
        }
    return rows, summaries


def threshold_result(
    framework: str,
    metric: str,
    case_rows: list[dict[str, Any]],
    case_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    spec = METRIC_SPECS[framework][metric]
    dimension = spec["target_dimension"]
    default = float(spec["default_threshold"])
    result: dict[str, Any] = {
        "framework": framework,
        "metric": metric,
        "target_internal_dimension": dimension,
        "higher_is_better": bool(spec["higher_is_better"]),
        "framework_default_threshold": default,
        "threshold_grid": list(GRID),
        "score_source": "mean_of_three_calibration_repetitions",
        "calibration_subset_only": True,
        "calibrated_threshold": None,
        "calibration_disposition": None,
    }
    if dimension is None:
        result["calibration_disposition"] = "NOT_CALIBRATED_NO_MEANINGFUL_INTERNAL_PREDICATE"
        result["grid_results"] = []
        result["default_threshold_metrics"] = None
        return result

    scored: list[tuple[float, bool]] = []
    for row in case_rows:
        if row["metric"] != metric or row["eligibility"] != "ELIGIBLE" or row["completed_run_count"] != 3:
            continue
        internal = case_index[row["case_id"]]["internal_dimensions"].get(dimension)
        if isinstance(internal, bool) and isinstance(row.get("mean"), (int, float)):
            scored.append((float(row["mean"]), internal))
    internal_classes = sorted({internal for _, internal in scored})
    grid_results: list[dict[str, Any]] = []
    for threshold in GRID:
        pairs = [
            (verdict(value, threshold, bool(spec["higher_is_better"])), internal)
            for value, internal in scored
        ]
        grid_results.append({"threshold": threshold, **binary_metrics(pairs)})
    default_metrics = next(row for row in grid_results if row["threshold"] == default)
    result.update(
        {
            "eligible_complete_case_count": len(scored),
            "internal_class_values": internal_classes,
            "grid_results": grid_results,
            "default_threshold_metrics": default_metrics,
        }
    )
    if internal_classes != [False, True]:
        result["calibration_disposition"] = "DEFAULT_RETAINED_INSUFFICIENT_INTERNAL_CLASS_DIVERSITY"
        result["effective_frozen_threshold"] = default
        result["calibrated_threshold_metrics"] = None
        return result

    def rank(item: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
        return (
            float(item["balanced_accuracy"] if item["balanced_accuracy"] is not None else -1),
            float(item["f1"] if item["f1"] is not None else -1),
            float(item["specificity"] if item["specificity"] is not None else -1),
            float(item["recall"] if item["recall"] is not None else -1),
            -abs(float(item["threshold"]) - default),
            -float(item["threshold"]),
        )

    selected = max(grid_results, key=rank)
    result["calibrated_threshold"] = selected["threshold"]
    result["effective_frozen_threshold"] = selected["threshold"]
    result["calibrated_threshold_metrics"] = selected
    result["calibration_disposition"] = "CALIBRATED_ON_FROZEN_SUBSET"
    return result


def framework_gate(
    framework: str,
    summary: dict[str, Any],
    runs: list[dict[str, Any]],
    adapter_passed: bool,
    judge_available: bool,
) -> dict[str, Any]:
    optional = {
        metric for metric, spec in METRIC_SPECS[framework].items() if spec.get("optional")
    }
    required = [values for metric, values in summary.items() if metric not in optional]
    exceptions = sum(item["framework_exception_row_count"] for item in required)
    incomplete = sum(
        item["eligible_case_count"] - item["complete_triplet_count"] for item in required
    )
    unstable = [metric for metric, item in summary.items() if item["stability_classification"] == "UNSTABLE"]
    remote_calls = sum(int(run.get("judge", {}).get("remote_calls") or 0) for run in runs)
    structured_success = exceptions == 0 and incomplete == 0
    ready = adapter_passed and judge_available and remote_calls == 0 and structured_success
    limitations: list[str] = []
    if framework == "deepeval":
        limitations.append("Optional CitationFaithfulnessMetric is not exposed by DeepEval 4.1.5.")
    if framework == "ragchecker":
        limitations.append("Legacy diagnostic comparator; Thai/mixed claim extraction validity requires language-slice interpretation.")
    if unstable:
        limitations.append(f"Unstable calibration metrics: {', '.join(unstable)}")
    if not ready:
        classification = "NOT_READY"
    elif limitations:
        classification = "READY_WITH_LIMITATIONS"
    else:
        classification = "READY_FOR_FULL_E1"
    return {
        "framework": framework,
        "classification": classification,
        "ready_for_full_e1": ready,
        "checks": {
            "adapter_correctness_pass": adapter_passed,
            "no_remote_calls": remote_calls == 0,
            "judge_available": judge_available,
            "structured_output_success_acceptable": structured_success,
            "repeatability_artifact_complete": True,
            "metric_eligibility_known": True,
            "framework_exceptions_understood": exceptions == 0,
        },
        "required_framework_exception_rows": exceptions,
        "required_incomplete_triplets": incomplete,
        "unstable_metrics": unstable,
        "limitations": limitations,
    }


def main() -> int:
    args = parse_args()
    repeatability_path = BASELINES / f"e1-repeatability-{args.timestamp}.json"
    thresholds_path = BASELINES / f"e1-threshold-calibration-{args.timestamp}.json"
    for path in (repeatability_path, thresholds_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite E1 artifact: {path}")
    full_paths = [RUNS_ROOT / args.timestamp / f"{framework}-full.json" for framework in FRAMEWORKS]
    if any(path.exists() for path in full_paths):
        raise RuntimeError("threshold calibration must precede every full E1 run")

    interchange, _eligibility, subset = load_execution_inputs(args.timestamp)
    if subset.get("frozen_before_external_scoring") is not True:
        raise RuntimeError("calibration subset does not carry the pre-score freeze assertion")
    case_index = {case["case_id"]: case for case in interchange["cases"]}
    runs_by_framework, run_manifest = load_runs(args.timestamp)
    contract = read_json(BASELINES / f"e1-adapter-contract-tests-{args.timestamp}.json")
    judge = read_json(BASELINES / f"e1-judge-fingerprint-{args.timestamp}.json")

    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for framework in FRAMEWORKS:
        rows, summary = repeatability_rows(framework, runs_by_framework[framework])
        all_rows.extend(rows)
        summaries[framework] = summary
        gates[framework] = framework_gate(
            framework,
            summary,
            runs_by_framework[framework],
            bool(contract.get("passed")),
            bool(judge.get("judge_available")),
        )

    repeatability = {
        "schema_version": "e1-repeatability-1",
        "timestamp": args.timestamp,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_subset_case_ids": subset["case_ids"],
        "calibration_subset_size": len(subset["case_ids"]),
        "repetition_count": 3,
        "configuration_identical_by_framework": True,
        "run_artifacts": run_manifest,
        "stability_rules": {
            "stable": "completion >= 95%, mean absolute adjacent-run delta <= 0.05, zero default-verdict flips",
            "moderate_variance": "completion >= 95% and not unstable, but delta > 0.05 or at least one verdict flip",
            "unstable": "completion < 95%, mean absolute adjacent-run delta > 0.15, or verdict flips > 20%",
        },
        "framework_summary": summaries,
        "framework_gates": gates,
        "rows": all_rows,
        "production_rag_executed": False,
        "remote_private_data_egress": False,
    }
    write_new_json(repeatability_path, repeatability)

    threshold_rows: list[dict[str, Any]] = []
    by_framework_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        by_framework_rows[row["framework"]].append(row)
    for framework in FRAMEWORKS:
        for metric in METRIC_SPECS[framework]:
            threshold_rows.append(
                threshold_result(
                    framework,
                    metric,
                    by_framework_rows[framework],
                    case_index,
                )
            )
    thresholds = {
        "schema_version": "e1-threshold-calibration-1",
        "timestamp": args.timestamp,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds_frozen_before_full_run": True,
        "full_run_artifacts_present_at_freeze": [],
        "calibration_subset_only": True,
        "calibration_subset_case_ids": subset["case_ids"],
        "repetition_score_reduction": "arithmetic mean of three completed repetitions",
        "grid": list(GRID),
        "selection_rule": [
            "maximize balanced accuracy",
            "then maximize F1",
            "then maximize specificity",
            "then maximize recall",
            "then minimize distance from framework default threshold",
            "then choose the lower threshold",
        ],
        "class_diversity_rule": "retain default when eligible calibration cases do not contain both target classes",
        "framework_gates": gates,
        "rows": threshold_rows,
        "production_rag_executed": False,
        "remote_private_data_egress": False,
    }
    write_new_json(thresholds_path, thresholds)
    baseline, _clusters = load_frozen_inputs()
    verify_frozen_inputs(baseline)
    print(
        json.dumps(
            {
                "repeatability": str(repeatability_path),
                "repeatability_sha256": sha256_file(repeatability_path),
                "thresholds": str(thresholds_path),
                "thresholds_sha256": sha256_file(thresholds_path),
                "gates": {name: gate["classification"] for name, gate in gates.items()},
                "unstable_metrics": {
                    name: gate["unstable_metrics"] for name, gate in gates.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
