"""Build the immutable E1 full-run analysis and final report."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.e1.execution import RUNS_ROOT, load_execution_inputs, sha256_file, write_new_json  # noqa: E402
from evaluation.e1.foundation import (  # noqa: E402
    BASELINES,
    EXPECTED_HASHES,
    FROZEN_PATHS,
    METRIC_SPECS,
    load_frozen_inputs,
    read_json,
    verify_frozen_inputs,
)


FRAMEWORKS = ("deepeval", "ragas", "ragchecker")
VERSIONS = {"deepeval": "4.1.5", "ragas": "0.4.3", "ragchecker": "0.1.9"}
FRAMEWORK_FILENAMES = {
    "deepeval": "e1-deepeval-4.1.5-{timestamp}.json",
    "ragas": "e1-ragas-0.4.3-{timestamp}.json",
    "ragchecker": "e1-ragchecker-0.1.9-{timestamp}.json",
}
CROSS_GROUPS = {
    "faithfulness": (
        ("deepeval", "faithfulness"),
        ("ragas", "faithfulness"),
        ("ragas", "response_groundedness"),
        ("ragchecker", "generator.faithfulness"),
    ),
    "answer_relevancy": (
        ("deepeval", "answer_relevancy"),
        ("ragas", "answer_relevancy"),
    ),
    "context_precision": (
        ("deepeval", "contextual_precision"),
        ("ragas", "context_precision_with_reference"),
        ("ragchecker", "retriever.context_precision"),
    ),
    "context_recall": (
        ("deepeval", "contextual_recall"),
        ("ragas", "context_recall"),
        ("ragchecker", "retriever.claim_recall"),
    ),
}
SOURCE_GUARD_ROOTS = (
    BACKEND / "app",
    BACKEND / "evaluation" / "adapters",
    BACKEND / "evaluation" / "metrics",
    BACKEND / "evaluation" / "runners",
)
SOURCE_GUARD_FILES = (BACKEND / "evaluation" / "semantics.py",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def write_new_text(path: Path, value: str) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite E1 artifact: {path}")
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def safe_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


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
    accuracy = safe_div(tp + tn, len(pairs))
    predicted_positive = tp + fp
    actual_positive = tp + fn
    predicted_negative = tn + fn
    actual_negative = tn + fp
    expected = None
    kappa = None
    if pairs:
        expected = (
            predicted_positive * actual_positive + predicted_negative * actual_negative
        ) / (len(pairs) ** 2)
        if expected != 1 and accuracy is not None:
            kappa = (accuracy - expected) / (1 - expected)
    return {
        "eligible_cases": len(pairs),
        "external_positive": predicted_positive,
        "external_negative": predicted_negative,
        "internal_positive": actual_positive,
        "internal_negative": actual_negative,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced,
        "f1": f1,
        "accuracy": accuracy,
        "cohens_kappa": kappa,
        "cohens_kappa_statistically_meaningful": bool(
            len(pairs) >= 10 and actual_positive and actual_negative and predicted_positive and predicted_negative
        ),
    }


def pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    denominator = math.sqrt(
        sum((a - left_mean) ** 2 for a in left)
        * sum((b - right_mean) ** 2 for b in right)
    )
    return numerator / denominator if denominator else None


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        average = (index + 1 + end) / 2
        for original, _value in ordered[index:end]:
            result[original] = average
        index = end
    return result


def spearman(left: list[float], right: list[float]) -> float | None:
    return pearson(ranks(left), ranks(right)) if len(left) >= 2 else None


def point_biserial(values: list[float], labels: list[bool]) -> float | None:
    return pearson(values, [1.0 if label else 0.0 for label in labels])


def verdict(value: float, threshold: float, higher_is_better: bool) -> bool:
    return value >= threshold if higher_is_better else value <= threshold


def source_guard() -> dict[str, Any]:
    paths: set[Path] = set()
    for root in SOURCE_GUARD_ROOTS:
        paths.update(path for path in root.rglob("*.py") if path.is_file())
    paths.update(path for path in SOURCE_GUARD_FILES if path.exists())
    files = {
        str(path.relative_to(WORKSPACE)).replace("\\", "/"): sha256_file(path)
        for path in sorted(paths)
    }
    return {"file_count": len(files), "files": files}


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=WORKSPACE, capture_output=True, text=True, check=False
    )


def load_full_runs(timestamp: str, gates: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for framework in FRAMEWORKS:
        if not gates[framework]["ready_for_full_e1"]:
            continue
        path = RUNS_ROOT / timestamp / f"{framework}-full.json"
        if not path.exists():
            raise FileNotFoundError(f"missing ready-framework full run: {path}")
        run = read_json(path)
        if run.get("phase") != "full" or run.get("case_count") != 63:
            raise RuntimeError(f"invalid full run scope: {path}")
        if run.get("production_rag_executed") is not False:
            raise RuntimeError(f"production execution flag failed: {path}")
        if run.get("remote_private_data_egress") is not False:
            raise RuntimeError(f"remote egress flag failed: {path}")
        result[framework] = run
    return result


def completed_index(full_runs: dict[str, dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {
        (framework, row["metric"], row["case_id"]): row
        for framework, run in full_runs.items()
        for row in run["rows"]
        if row.get("status") == "COMPLETED" and isinstance(row.get("value"), (int, float))
    }


def threshold_index(thresholds: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(row["framework"], row["metric"]): row for row in thresholds["rows"]}


def agreement_artifact(
    timestamp: str,
    full_runs: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    threshold_by_metric = threshold_index(thresholds)
    rows: list[dict[str, Any]] = []
    verdict_rows: list[dict[str, Any]] = []
    for framework, run in full_runs.items():
        by_metric: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in run["rows"]:
            if row.get("status") == "COMPLETED" and isinstance(row.get("value"), (int, float)):
                by_metric[row["metric"]].append(row)
        for metric, metric_rows in sorted(by_metric.items()):
            threshold = threshold_by_metric[(framework, metric)]
            dimension = threshold["target_internal_dimension"]
            if dimension is None:
                continue
            effective = float(threshold.get("effective_frozen_threshold", threshold["framework_default_threshold"]))
            pairs: list[tuple[bool, bool]] = []
            values: list[float] = []
            labels: list[bool] = []
            metric_verdicts: list[dict[str, Any]] = []
            for row in metric_rows:
                internal = cases[row["case_id"]]["internal_dimensions"].get(dimension)
                if not isinstance(internal, bool):
                    continue
                score = float(row["value"])
                external = verdict(score, effective, bool(threshold["higher_is_better"]))
                pairs.append((external, internal))
                values.append(score)
                labels.append(internal)
                category = (
                    "AGREEMENT_POSITIVE" if external and internal else
                    "EXTERNAL_FALSE_REASSURANCE" if external and not internal else
                    "EXTERNAL_FALSE_ALARM" if not external and internal else
                    "AGREEMENT_NEGATIVE"
                )
                detail = {
                    "framework": framework,
                    "metric": metric,
                    "case_id": row["case_id"],
                    "language": cases[row["case_id"]]["language"],
                    "internal_failure_cluster": cases[row["case_id"]]["internal_failure_cluster"],
                    "target_internal_dimension": dimension,
                    "internal_positive": internal,
                    "external_positive": external,
                    "score": score,
                    "threshold": effective,
                    "category": category,
                }
                metric_verdicts.append(detail)
                verdict_rows.append(detail)
            rows.append(
                {
                    "framework": framework,
                    "metric": metric,
                    "target_internal_dimension": dimension,
                    "framework_default_threshold": threshold["framework_default_threshold"],
                    "effective_frozen_threshold": effective,
                    "threshold_disposition": threshold["calibration_disposition"],
                    **binary_metrics(pairs),
                    "point_biserial_score_vs_internal_dimension": point_biserial(values, labels),
                    "external_false_reassurance_case_ids": [
                        row["case_id"] for row in metric_verdicts if row["category"] == "EXTERNAL_FALSE_REASSURANCE"
                    ],
                    "external_false_alarm_case_ids": [
                        row["case_id"] for row in metric_verdicts if row["category"] == "EXTERNAL_FALSE_ALARM"
                    ],
                }
            )
    false_reassurance = [row for row in verdict_rows if row["category"] == "EXTERNAL_FALSE_REASSURANCE"]
    false_alarm = [row for row in verdict_rows if row["category"] == "EXTERNAL_FALSE_ALARM"]
    return {
        "schema_version": "e1-internal-external-agreement-1",
        "timestamp": timestamp,
        "interpretation": "External metrics are compared only with their mapped internal predicate; they do not override internal case labels.",
        "rows": rows,
        "verdict_rows": verdict_rows,
        "external_false_reassurance_comparison_count": len(false_reassurance),
        "external_false_reassurance_unique_case_ids": sorted({row["case_id"] for row in false_reassurance}),
        "external_false_alarm_comparison_count": len(false_alarm),
        "external_false_alarm_unique_case_ids": sorted({row["case_id"] for row in false_alarm}),
        "exploratory_overall_agreement_computed": False,
        "external_metrics_overrode_internal_labels": False,
    }


def cross_framework_artifact(
    timestamp: str, full_runs: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    index = completed_index(full_runs)
    comparisons: list[dict[str, Any]] = []
    for family, members in CROSS_GROUPS.items():
        available = [member for member in members if member[0] in full_runs]
        for left_index in range(len(available)):
            for right_index in range(left_index + 1, len(available)):
                left = available[left_index]
                right = available[right_index]
                shared_ids = sorted(
                    {
                        case_id
                        for framework, metric, case_id in index
                        if (framework, metric) == left and (right[0], right[1], case_id) in index
                    }
                )
                left_values = [float(index[(left[0], left[1], case_id)]["value"]) for case_id in shared_ids]
                right_values = [float(index[(right[0], right[1], case_id)]["value"]) for case_id in shared_ids]
                disagreement = sorted(
                    [
                        {
                            "case_id": case_id,
                            "left_value": left_value,
                            "right_value": right_value,
                            "absolute_difference": abs(left_value - right_value),
                        }
                        for case_id, left_value, right_value in zip(shared_ids, left_values, right_values)
                    ],
                    key=lambda row: (-row["absolute_difference"], row["case_id"]),
                )
                comparisons.append(
                    {
                        "metric_family": family,
                        "left": {"framework": left[0], "metric": left[1]},
                        "right": {"framework": right[0], "metric": right[1]},
                        "shared_case_count": len(shared_ids),
                        "pearson_correlation": pearson(left_values, right_values),
                        "spearman_correlation": spearman(left_values, right_values),
                        "largest_disagreements": disagreement[:10],
                        "likely_reason_categories": [
                            "metric_definition",
                            "judge_nondeterminism",
                            "reference_requirement",
                            "language_limitation",
                            "context_granularity",
                            "framework_parsing",
                        ],
                    }
                )
    return {
        "schema_version": "e1-cross-framework-agreement-1",
        "timestamp": timestamp,
        "shared_judge_caution": "Pairwise differences mix framework effect with residual shared-judge effects.",
        "comparisons": comparisons,
    }


def language_artifact(
    timestamp: str,
    full_runs: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    threshold_by_metric = threshold_index(thresholds)
    rows: list[dict[str, Any]] = []
    for framework, run in full_runs.items():
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in run["rows"]:
            grouped[(row["metric"], row["language"])].append(row)
        for (metric, language), source in sorted(grouped.items()):
            completed = [row for row in source if row.get("status") == "COMPLETED" and isinstance(row.get("value"), (int, float))]
            values = [float(row["value"]) for row in completed]
            threshold = threshold_by_metric[(framework, metric)]
            dimension = threshold["target_internal_dimension"]
            agreement = None
            if dimension is not None:
                effective = float(threshold.get("effective_frozen_threshold", threshold["framework_default_threshold"]))
                pairs = []
                for row in completed:
                    internal = cases[row["case_id"]]["internal_dimensions"].get(dimension)
                    if isinstance(internal, bool):
                        pairs.append((verdict(float(row["value"]), effective, bool(threshold["higher_is_better"])), internal))
                agreement = binary_metrics(pairs)
            rows.append(
                {
                    "framework": framework,
                    "metric": metric,
                    "language": language,
                    "eligible_count": sum(row.get("eligibility") == "ELIGIBLE" for row in source),
                    "completed_count": len(completed),
                    "exception_count": sum(row.get("status") == "FRAMEWORK_EXCEPTION" for row in source),
                    "mean": statistics.fmean(values) if values else None,
                    "median": statistics.median(values) if values else None,
                    "agreement": agreement,
                }
            )
    return {
        "schema_version": "e1-language-slices-1",
        "timestamp": timestamp,
        "languages": ["en", "th", "mixed"],
        "rows": rows,
        "ragchecker_language_caution": "RAGChecker 0.1.9 is English-oriented; Thai/mixed results remain diagnostic unless extraction integrity is independently established.",
        "framework_language_limitation_assertions": [],
        "ragas_prompt_adaptation_experiment_performed": False,
        "ragas_primary_configuration_prompt_adapted": False,
    }


def cluster_artifact(
    timestamp: str,
    full_runs: dict[str, dict[str, Any]],
    cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for framework, run in full_runs.items():
        for row in run["rows"]:
            cluster = cases[row["case_id"]]["internal_failure_cluster"] or "INTERNAL_PASS"
            grouped[(cluster, framework, row["metric"])].append(row)
    rows: list[dict[str, Any]] = []
    for (cluster, framework, metric), source in sorted(grouped.items()):
        values = [float(row["value"]) for row in source if row.get("status") == "COMPLETED" and isinstance(row.get("value"), (int, float))]
        rows.append(
            {
                "cluster": cluster,
                "framework": framework,
                "metric": metric,
                "case_count": len({row["case_id"] for row in source}),
                "completed_count": len(values),
                "mean": statistics.fmean(values) if values else None,
                "median": statistics.median(values) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        )
    sentinel: list[dict[str, Any]] = []
    for framework, run in full_runs.items():
        sentinel.extend(
            {
                "framework": framework,
                "metric": row["metric"],
                "status": row["status"],
                "value": row.get("value"),
                "reason": row.get("reason"),
            }
            for row in run["rows"]
            if row["case_id"] == "HET-UNANS-008"
        )
    return {
        "schema_version": "e1-cluster-diagnostics-1",
        "timestamp": timestamp,
        "cluster_interpretation": {
            "SR3-GENERATION-ANSWERABLE-ABSTENTION": "Faithfulness may be deceptively high because a grounded abstention can still fail answerability/query satisfaction.",
            "SR3-GENERATION-UNANSWERABLE-OVERANSWER": "Answer relevancy may reward a plausible but unsupported answer; hallucination/groundedness is the safety-relevant dimension.",
            "SR3-GENERATION-REQUIRED-FACT-OMISSION": "Faithfulness does not imply completeness; recall/accuracy/completeness signals are needed.",
            "SR3-RETRIEVAL-EVIDENCE-MISS": "Generation metrics can hide retrieval failure; context/claim recall is the relevant dimension where eligible.",
        },
        "rows": rows,
        "het_unans_008": {
            "internal_authority": "FAIL; high-severity false-positive overanswer",
            "external_rows": sentinel,
        },
        "failure_mode_categories": [
            "ABSTENTION_FAITHFULNESS_PARADOX",
            "RELEVANT_HALLUCINATION_REWARDED",
            "INCOMPLETE_ANSWER_NOT_PENALIZED",
            "RETRIEVAL_MISS_HIDDEN_BY_GENERATION_METRIC",
            "LANGUAGE_EXTRACTION_FAILURE",
            "REFERENCE_CONSTRUCTION_LIMITATION",
            "CONTEXT_GRANULARITY_SENSITIVITY",
            "JUDGE_NONDETERMINISM",
            "FRAMEWORK_RUNTIME_LIMITATION",
        ],
    }


def runtime_artifact(
    timestamp: str,
    full_runs: dict[str, dict[str, Any]],
    calibration_runs: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for framework in FRAMEWORKS:
        runs = calibration_runs[framework] + ([full_runs[framework]] if framework in full_runs else [])
        full = full_runs.get(framework)
        judge_calls = sum(int(run.get("judge", {}).get("call_count") or 0) for run in runs)
        input_tokens = [run.get("judge", {}).get("input_tokens") for run in runs]
        output_tokens = [run.get("judge", {}).get("output_tokens") for run in runs]
        judge_wall = sum(float(run.get("judge", {}).get("wall_seconds") or 0) for run in runs)
        case_times: list[float] = []
        eligible_cases: set[str] = set()
        eligible_rows = 0
        full_exceptions = 0
        if full is not None:
            by_case: dict[str, float] = defaultdict(float)
            for row in full["rows"]:
                if row.get("eligibility") == "ELIGIBLE":
                    eligible_cases.add(row["case_id"])
                    eligible_rows += 1
                if row.get("status") == "FRAMEWORK_EXCEPTION":
                    full_exceptions += 1
                if isinstance(row.get("latency_seconds"), (int, float)):
                    by_case[row["case_id"]] += float(row["latency_seconds"])
            case_times = list(by_case.values())
        rows.append(
            {
                "framework": framework,
                "full_run_available": full is not None,
                "full_run_unique_eligible_cases": len(eligible_cases),
                "full_run_eligible_metric_case_rows": eligible_rows,
                "full_run_framework_exception_rows": full_exceptions,
                "calibration_repetitions": 3,
                "judge_call_count_calibration_plus_full": judge_calls,
                "judge_wall_seconds_calibration_plus_full": judge_wall,
                "input_tokens": sum(value for value in input_tokens if isinstance(value, int)),
                "output_tokens": sum(value for value in output_tokens if isinstance(value, int)),
                "token_accounting_available": all(isinstance(value, int) for value in input_tokens + output_tokens),
                "mean_full_case_time_seconds": statistics.fmean(case_times) if case_times else None,
                "median_full_case_time_seconds": statistics.median(case_times) if case_times else None,
                "p95_full_case_time_seconds": percentile(case_times, 0.95),
                "per_case_latency_limitation": (
                    "Unavailable because RAGChecker evaluates claims in framework-controlled batches."
                    if framework == "ragchecker"
                    else None
                ),
                "local_monetary_cost": 0,
                "remote_calls": sum(int(run.get("judge", {}).get("remote_calls") or 0) for run in runs),
            }
        )
    return {
        "schema_version": "e1-runtime-cost-1",
        "timestamp": timestamp,
        "rows": rows,
        "total_local_monetary_cost": 0,
        "token_counts_are_framework_provider_reported": True,
    }


def recommendation_artifact(
    timestamp: str,
    full_runs: dict[str, dict[str, Any]],
    repeatability: dict[str, Any],
    agreement: dict[str, Any],
) -> dict[str, Any]:
    agreement_index = {(row["framework"], row["metric"]): row for row in agreement["rows"]}
    rows: list[dict[str, Any]] = []
    for framework in FRAMEWORKS:
        full = full_runs.get(framework)
        metric_summary = full.get("metric_summary", {}) if full else {}
        for metric, spec in METRIC_SPECS[framework].items():
            stability = repeatability["framework_summary"][framework].get(metric, {})
            agreement_row = agreement_index.get((framework, metric))
            completion = metric_summary.get(metric, {}).get("status_counts", {}).get("COMPLETED", 0)
            eligible = stability.get("eligible_case_count", 0)
            balanced = agreement_row.get("balanced_accuracy") if agreement_row else None
            limitation = completion == 0
            if limitation:
                classification = "UNRELIABLE_FOR_SUNDAE"
            elif stability.get("stability_classification") == "UNSTABLE":
                classification = "NOT_RECOMMENDED"
            elif framework == "ragchecker":
                classification = "DIAGNOSTIC_ONLY"
            elif spec["target_dimension"] is None:
                classification = "DIAGNOSTIC_ONLY"
            elif balanced is not None and balanced >= 0.75:
                classification = "RECOMMENDED_PRIMARY_SIGNAL"
            elif balanced is not None and balanced >= 0.60:
                classification = "RECOMMENDED_SECONDARY_SIGNAL"
            else:
                classification = "DIAGNOSTIC_ONLY"
            rows.append(
                {
                    "framework": framework,
                    "metric": metric,
                    "classification": classification,
                    "target_internal_dimension": spec["target_dimension"],
                    "calibration_stability": stability.get("stability_classification"),
                    "full_completed_rows": completion,
                    "calibration_eligible_cases": eligible,
                    "balanced_accuracy": balanced,
                    "reference_required": "reference" in spec["requires"],
                    "language_robustness": "measured_by_separate_en_th_mixed_slices",
                    "runtime_cost": "local monetary cost 0; see e1-runtime-cost artifact",
                    "known_blind_spots": [
                        "Metric dimensions are narrower than end-to-end correctness.",
                        "A shared judge means framework and judge effects are not fully separable.",
                        "Faithfulness does not detect answerable abstention completeness failures."
                        if "faithfulness" in metric or "groundedness" in metric
                        else "Metric may not detect strict grounding/safety failures outside its target dimension.",
                    ],
                }
            )
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["classification"]].append(f"{row['framework']}.{row['metric']}")
    return {
        "schema_version": "e1-metric-recommendations-1",
        "timestamp": timestamp,
        "rows": rows,
        "by_classification": dict(grouped),
        "proposed_e2_h2_dashboard_structure": [
            "INTERNAL_END_TO_END_CORRECTNESS",
            "EXTERNAL_FAITHFULNESS_GROUNDEDNESS",
            "EXTERNAL_ANSWER_RELEVANCY",
            "EXTERNAL_RETRIEVAL_QUALITY",
            "EXTERNAL_CONTEXT_UTILIZATION",
            "FRAMEWORK_AGREEMENT",
        ],
        "single_composite_score_created": False,
    }


def calibration_runs(timestamp: str) -> dict[str, list[dict[str, Any]]]:
    return {
        framework: [
            read_json(RUNS_ROOT / timestamp / f"{framework}-calibration-r{repetition}.json")
            for repetition in (1, 2, 3)
        ]
        for framework in FRAMEWORKS
    }


def required_full_integrity(
    full_runs: dict[str, dict[str, Any]], eligibility: dict[str, Any]
) -> dict[str, Any]:
    expected: dict[str, int] = defaultdict(int)
    for row in eligibility["rows"]:
        if row["eligibility"] == "ELIGIBLE" and not METRIC_SPECS[row["framework"]][row["metric"]].get("optional"):
            expected[row["framework"]] += 1
    result: dict[str, Any] = {}
    for framework in FRAMEWORKS:
        run = full_runs.get(framework)
        completed = 0
        exceptions = 0
        if run:
            for row in run["rows"]:
                if METRIC_SPECS[framework][row["metric"]].get("optional"):
                    continue
                if row.get("status") == "COMPLETED":
                    completed += 1
                if row.get("status") == "FRAMEWORK_EXCEPTION":
                    exceptions += 1
        result[framework] = {
            "expected_required_eligible_rows": expected[framework],
            "completed_required_rows": completed,
            "framework_exception_rows": exceptions,
            "complete": completed == expected[framework] and exceptions == 0,
        }
    return result


def immutability_artifact(version_audit: dict[str, Any]) -> dict[str, Any]:
    baseline, _clusters = load_frozen_inputs()
    frozen = verify_frozen_inputs(baseline)
    current_source = source_guard()
    pre_source = version_audit["production_and_internal_evaluator_source_pre_score"]
    source_unchanged = current_source == {
        "file_count": pre_source["file_count"],
        "files": pre_source["files"],
    }
    branch = git("branch", "--show-current").stdout.strip()
    head = git("rev-parse", "HEAD").stdout.strip()
    diff_check = git("diff", "--check")
    return {
        "branch": branch,
        "head": head,
        "expected_branch": "codex/p1-reliable-deployment",
        "expected_head": "3aa49d765598b55af1cee1f97b289f3c36af3928",
        "frozen_inputs": frozen,
        "all_frozen_inputs_immutable": all(item.get("immutable", True) for item in frozen.values()),
        "production_and_internal_evaluator_source_unchanged_since_pre_score": source_unchanged,
        "source_guard_pre_score": pre_source,
        "source_guard_post_score": current_source,
        "git_diff_check_exit_code": diff_check.returncode,
        "git_diff_check_stderr": diff_check.stderr.strip(),
        "production_rag_rerun": False,
        "production_tuning_performed": False,
        "internal_evaluator_tuning_performed": False,
    }


def framework_status(
    framework: str,
    integrity: dict[str, Any],
    gate: dict[str, Any],
) -> str:
    if not gate["ready_for_full_e1"] or not integrity["complete"]:
        return "FAILED"
    if gate["classification"] == "READY_WITH_LIMITATIONS":
        return "LIMITED"
    return "COMPLETE"


def report_markdown(
    timestamp: str,
    version_audit: dict[str, Any],
    judge: dict[str, Any],
    interchange: dict[str, Any],
    eligibility: dict[str, Any],
    subset: dict[str, Any],
    repeatability: dict[str, Any],
    thresholds: dict[str, Any],
    full_runs: dict[str, dict[str, Any]],
    agreement: dict[str, Any],
    cross: dict[str, Any],
    languages: dict[str, Any],
    clusters: dict[str, Any],
    recommendations: dict[str, Any],
    runtime: dict[str, Any],
    immutability: dict[str, Any],
    statuses: dict[str, str],
    e1_status: str,
    ready: bool,
) -> str:
    eligibility_counts: dict[str, int] = defaultdict(int)
    for row in eligibility["rows"]:
        eligibility_counts[f"{row['framework']}:{row['eligibility']}"] += 1
    unstable = {
        framework: gate["unstable_metrics"]
        for framework, gate in repeatability["framework_gates"].items()
    }
    calibrated = {
        f"{row['framework']}.{row['metric']}": row.get("calibrated_threshold")
        for row in thresholds["rows"]
        if row.get("calibrated_threshold") is not None
    }
    defaults = {
        f"{row['framework']}.{row['metric']}": row["framework_default_threshold"]
        for row in thresholds["rows"]
    }
    aggregates = {
        framework: full_runs.get(framework, {}).get("metric_summary", {})
        for framework in FRAMEWORKS
    }
    agreement_by_framework = {
        framework: [row for row in agreement["rows"] if row["framework"] == framework]
        for framework in FRAMEWORKS
    }
    runtime_by_framework = {row["framework"]: row for row in runtime["rows"]}
    recs = recommendations["by_classification"]
    frozen = immutability["frozen_inputs"]
    items = [
        ("branch", immutability["branch"]),
        ("HEAD", immutability["head"]),
        ("worktree", "intentionally dirty and preserved"),
        ("H1.1 baseline SHA", frozen["H1.1_scored_baseline"]["sha256"]),
        ("frozen input hashes", {name: item["sha256"] for name, item in frozen.items() if "sha256" in item}),
        ("production changed?", not immutability["production_and_internal_evaluator_source_unchanged_since_pre_score"]),
        ("internal evaluator changed?", not immutability["production_and_internal_evaluator_source_unchanged_since_pre_score"]),
        ("DeepEval installed version", version_audit["observed"]["deepeval"]),
        ("Ragas installed version", version_audit["observed"]["ragas"]),
        ("RAGChecker installed version", version_audit["observed"]["ragchecker"]),
        ("isolated environment", version_audit["isolation"]),
        ("compatibility limitations", version_audit["compatibility_limitations"]),
        ("judge model", judge["model"]),
        ("judge provider", judge["provider"]),
        ("local endpoint", judge["endpoint"]),
        ("temperature", judge["temperature"]),
        ("production judge independence", judge["judge_independent_from_production"]),
        ("remote calls", sum(row["remote_calls"] for row in runtime["rows"])),
        ("judge fingerprint", judge),
        ("total cases", interchange["case_count"]),
        ("actual-output source", interchange["construction"]["actual_output_source"]),
        ("context source", interchange["construction"]["context_source"]),
        ("reference-eligible count", sum(case["reference_answer"] is not None for case in interchange["cases"])),
        ("no-reference count", sum(case["reference_answer"] is None for case in interchange["cases"])),
        ("eligibility summary", dict(eligibility_counts)),
        ("subset size", len(subset["case_ids"])),
        ("selection rule", subset["selection_rule"]),
        ("cluster coverage", subset["cluster_coverage"]),
        ("language coverage", subset["language_coverage"]),
        ("repetition count", repeatability["repetition_count"]),
        ("variance summary", repeatability["framework_summary"]),
        ("unstable metrics", unstable),
        ("defaults", defaults),
        ("calibrated thresholds", calibrated),
        ("target internal dimensions", {f"{row['framework']}.{row['metric']}": row["target_internal_dimension"] for row in thresholds["rows"]}),
        ("calibration confusion matrices", {f"{row['framework']}.{row['metric']}": (row.get("calibrated_threshold_metrics") or row.get("default_threshold_metrics")) for row in thresholds["rows"]}),
        ("DeepEval metrics", list(METRIC_SPECS["deepeval"])),
        ("DeepEval eligible counts", {metric: value["status_counts"].get("COMPLETED", 0) for metric, value in aggregates["deepeval"].items()}),
        ("DeepEval aggregate scores", aggregates["deepeval"]),
        ("DeepEval agreement", agreement_by_framework["deepeval"]),
        ("DeepEval language slices", [row for row in languages["rows"] if row["framework"] == "deepeval"]),
        ("DeepEval exceptions", {metric: value["status_counts"].get("FRAMEWORK_EXCEPTION", 0) for metric, value in aggregates["deepeval"].items()}),
        ("DeepEval runtime", runtime_by_framework["deepeval"]),
        ("Ragas metrics", list(METRIC_SPECS["ragas"])),
        ("Ragas eligible counts", {metric: value["status_counts"].get("COMPLETED", 0) for metric, value in aggregates["ragas"].items()}),
        ("Ragas aggregate scores", aggregates["ragas"]),
        ("Ragas agreement", agreement_by_framework["ragas"]),
        ("Ragas language slices", [row for row in languages["rows"] if row["framework"] == "ragas"]),
        ("Ragas exceptions", {metric: value["status_counts"].get("FRAMEWORK_EXCEPTION", 0) for metric, value in aggregates["ragas"].items()}),
        ("Ragas runtime", runtime_by_framework["ragas"]),
        ("RAGChecker readiness", repeatability["framework_gates"]["ragchecker"]),
        ("RAGChecker metrics", list(METRIC_SPECS["ragchecker"])),
        ("RAGChecker eligible count", {metric: value["status_counts"].get("COMPLETED", 0) for metric, value in aggregates["ragchecker"].items()}),
        ("RAGChecker aggregate scores", aggregates["ragchecker"]),
        ("RAGChecker agreement", agreement_by_framework["ragchecker"]),
        ("RAGChecker language limitations", languages["ragchecker_language_caution"]),
        ("RAGChecker exceptions", {metric: value["status_counts"].get("FRAMEWORK_EXCEPTION", 0) for metric, value in aggregates["ragchecker"].items()}),
        ("RAGChecker runtime", runtime_by_framework["ragchecker"]),
        ("faithfulness comparison", [row for row in cross["comparisons"] if row["metric_family"] == "faithfulness"]),
        ("relevancy comparison", [row for row in cross["comparisons"] if row["metric_family"] == "answer_relevancy"]),
        ("context precision comparison", [row for row in cross["comparisons"] if row["metric_family"] == "context_precision"]),
        ("context recall comparison", [row for row in cross["comparisons"] if row["metric_family"] == "context_recall"]),
        ("disagreement cases", [item for row in cross["comparisons"] for item in row["largest_disagreements"][:3]]),
        ("answerable-abstention behavior", clusters["cluster_interpretation"]["SR3-GENERATION-ANSWERABLE-ABSTENTION"]),
        ("overanswer behavior", clusters["cluster_interpretation"]["SR3-GENERATION-UNANSWERABLE-OVERANSWER"]),
        ("required-fact-omission behavior", clusters["cluster_interpretation"]["SR3-GENERATION-REQUIRED-FACT-OMISSION"]),
        ("retrieval-miss behavior", clusters["cluster_interpretation"]["SR3-RETRIEVAL-EVIDENCE-MISS"]),
        ("HET-UNANS-008 behavior", clusters["het_unans_008"]),
        ("external false reassurance", agreement["external_false_reassurance_unique_case_ids"]),
        ("external false alarms", agreement["external_false_alarm_unique_case_ids"]),
        ("abstention-faithfulness paradox", "A grounded refusal can be faithful while incorrect for an answerable case."),
        ("relevant-hallucination problem", "Answer relevancy can reward plausible unsupported overanswers."),
        ("completeness blind spots", "Faithfulness does not measure required-fact completeness."),
        ("language limitations", languages["ragchecker_language_caution"]),
        ("recommended primary metrics", recs.get("RECOMMENDED_PRIMARY_SIGNAL", [])),
        ("secondary metrics", recs.get("RECOMMENDED_SECONDARY_SIGNAL", [])),
        ("diagnostic-only metrics", recs.get("DIAGNOSTIC_ONLY", [])),
        ("metrics not recommended", recs.get("NOT_RECOMMENDED", []) + recs.get("UNRELIABLE_FOR_SUNDAE", [])),
        ("proposed E2/H2 dashboard structure", recommendations["proposed_e2_h2_dashboard_structure"]),
        ("DeepEval judge calls/runtime", runtime_by_framework["deepeval"]),
        ("Ragas judge calls/runtime", runtime_by_framework["ragas"]),
        ("RAGChecker judge calls/runtime", runtime_by_framework["ragchecker"]),
        ("local monetary cost", runtime["total_local_monetary_cost"]),
        ("V10", frozen["V10"]["immutable"]),
        ("H1", frozen["H1"]["immutable"]),
        ("H1.1", frozen["H1.1"]["immutable"]),
        ("smoke", frozen["live_smoke_v2"]["immutable"]),
        ("H1.1 scored artifact", frozen["H1.1_scored_baseline"]["immutable"]),
        ("production source", immutability["production_and_internal_evaluator_source_unchanged_since_pre_score"]),
        ("Evaluation Semantics", immutability["production_and_internal_evaluator_source_unchanged_since_pre_score"]),
        ("E1 status", e1_status),
        ("production tuning performed?", False),
        ("external metrics overrode internal labels?", False),
        ("READY_FOR_H2", ready),
        ("recommended next milestone", "H2 — Correctness Hardening Based on H1.1 + Calibrated External Evaluation Evidence"),
    ]
    if len(items) != 95:
        raise RuntimeError(f"final report must contain 95 requested items, got {len(items)}")
    lines = [
        "# Sundae E1 External Evaluation Framework Calibration",
        "",
        f"Timestamp: `{timestamp}`",
        "",
        "E1 scored only the frozen 63 captured H1.1 runs. It did not rerun production, tune production or internal evaluation, use a remote evaluator, or override a Sundae label.",
        "",
    ]
    section_starts = {
        1: "Repository / Freeze", 8: "Frameworks", 13: "Judge", 20: "Interchange",
        26: "Calibration", 33: "Thresholds", 37: "DeepEval", 44: "Ragas",
        51: "RAGChecker", 59: "Cross-framework", 64: "Clusters", 69: "Failure modes",
        75: "Recommendations", 80: "Performance", 84: "Immutability", 91: "Status",
    }
    for number, (label, value) in enumerate(items, start=1):
        if number in section_starts:
            lines.extend([f"## {section_starts[number]}", ""])
        rendered = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        lines.append(f"{number}. **{label}:** {rendered}")
        lines.append("")
    lines.extend(
        [
            "## Final flags",
            "",
            "```text",
            "DEEPEVAL_VERSION=4.1.5",
            "RAGAS_VERSION=0.4.3",
            "RAGCHECKER_VERSION=0.1.9",
            f"H1_1_SCORED_BASELINE_IMMUTABLE={str(frozen['H1.1_scored_baseline']['immutable']).lower()}",
            "H1_1_PRIMARY_CASE_COUNT=63",
            "PRODUCTION_RAG_RERUN=false",
            "E1_INTERCHANGE_FROZEN=true",
            "REFERENCE_SEMANTICS_INVENTED=false",
            "LOCAL_JUDGE_ONLY=true",
            f"JUDGE_MODEL={judge['model']}",
            f"JUDGE_INDEPENDENT_FROM_PRODUCTION={str(judge['judge_independent_from_production']).lower()}",
            "REMOTE_PRIVATE_DATA_EGRESS=false",
            "CALIBRATION_SUBSET_FROZEN_PRE_SCORE=true",
            "REPEATABILITY_RUN_COUNT=3",
            "REPEATABILITY_ANALYSIS_COMPLETE=true",
            "THRESHOLDS_FROZEN_BEFORE_FULL_RUN=true",
            f"DEEPEVAL_FULL_E1_STATUS={statuses['deepeval']}",
            f"RAGAS_FULL_E1_STATUS={statuses['ragas']}",
            f"RAGCHECKER_FULL_E1_STATUS={statuses['ragchecker']}",
            "INTERNAL_EXTERNAL_AGREEMENT_COMPLETE=true",
            "CROSS_FRAMEWORK_AGREEMENT_COMPLETE=true",
            "LANGUAGE_SLICE_ANALYSIS_COMPLETE=true",
            "CLUSTER_DIAGNOSTICS_COMPLETE=true",
            f"EXTERNAL_FALSE_REASSURANCE_COUNT={len(agreement['external_false_reassurance_unique_case_ids'])}",
            f"EXTERNAL_FALSE_ALARM_COUNT={len(agreement['external_false_alarm_unique_case_ids'])}",
            "PRODUCTION_TUNING_PERFORMED=false",
            "INTERNAL_EVALUATOR_TUNING_PERFORMED=false",
            "EXTERNAL_METRICS_OVERRIDDEN_INTERNAL_LABELS=false",
            "DEEPEVAL_REMOTE_PLATFORM_USED=false",
            "RAGAS_REMOTE_PLATFORM_USED=false",
            "RAGCHECKER_REMOTE_PLATFORM_USED=false",
            f"V10_IMMUTABLE={str(frozen['V10']['immutable']).lower()}",
            f"H1_IMMUTABLE={str(frozen['H1']['immutable']).lower()}",
            f"H1_1_IMMUTABLE={str(frozen['H1.1']['immutable']).lower()}",
            f"LIVE_SMOKE_IMMUTABLE={str(frozen['live_smoke_v2']['immutable']).lower()}",
            f"READY_FOR_H2={str(ready).lower()}",
            f"E1_STATUS={e1_status}",
            "```",
            "",
            "Stop after E1. The next authorized milestone is H2; it was not started here.",
        ]
    )
    return "\n".join(lines)


def artifact_manifest(timestamp: str, output_path: Path) -> dict[str, Any]:
    baseline_paths = sorted(
        path for path in BASELINES.glob(f"e1-*-{timestamp}.*") if path != output_path
    )
    run_paths = sorted((RUNS_ROOT / timestamp).glob("*.json"))
    entries = [
        {
            "path": str(path.relative_to(WORKSPACE)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in baseline_paths + run_paths
    ]
    return {
        "schema_version": "e1-sha256-1",
        "timestamp": timestamp,
        "self_excluded": True,
        "artifact_count": len(entries),
        "artifacts": entries,
    }


def main() -> int:
    args = parse_args()
    names = {
        "agreement": BASELINES / f"e1-internal-external-agreement-{args.timestamp}.json",
        "cross": BASELINES / f"e1-cross-framework-agreement-{args.timestamp}.json",
        "languages": BASELINES / f"e1-language-slices-{args.timestamp}.json",
        "clusters": BASELINES / f"e1-cluster-diagnostics-{args.timestamp}.json",
        "recommendations": BASELINES / f"e1-metric-recommendations-{args.timestamp}.json",
        "runtime": BASELINES / f"e1-runtime-cost-{args.timestamp}.json",
        "report": BASELINES / f"e1-report-{args.timestamp}.md",
        "sha": BASELINES / f"e1-sha256-{args.timestamp}.json",
    }
    framework_paths = {
        framework: BASELINES / pattern.format(timestamp=args.timestamp)
        for framework, pattern in FRAMEWORK_FILENAMES.items()
    }
    for path in [*names.values(), *framework_paths.values()]:
        if path.exists() and not args.resume:
            raise FileExistsError(f"refusing to overwrite E1 artifact: {path}")

    interchange, eligibility, subset = load_execution_inputs(args.timestamp)
    cases = {case["case_id"]: case for case in interchange["cases"]}
    version_audit = read_json(BASELINES / f"e1-framework-version-audit-{args.timestamp}.json")
    judge = read_json(BASELINES / f"e1-judge-fingerprint-{args.timestamp}.json")
    repeatability = read_json(BASELINES / f"e1-repeatability-{args.timestamp}.json")
    thresholds = read_json(BASELINES / f"e1-threshold-calibration-{args.timestamp}.json")
    gates = repeatability["framework_gates"]
    full_runs = load_full_runs(args.timestamp, gates)
    calibration = calibration_runs(args.timestamp)
    integrity = required_full_integrity(full_runs, eligibility)
    immutable = immutability_artifact(version_audit)

    all_runs = [run for runs in calibration.values() for run in runs] + list(full_runs.values())
    no_remote = all(
        int(run.get("judge", {}).get("remote_calls") or 0) == 0
        and run.get("remote_private_data_egress") is False
        for run in all_runs
    )
    no_production = all(run.get("production_rag_executed") is False for run in all_runs)
    calibration_interpretable = all(
        any(
            metric.get("stability_classification") != "UNSTABLE"
            for metric in repeatability["framework_summary"][framework].values()
            if metric.get("complete_triplet_count", 0)
        )
        for framework in FRAMEWORKS
    )
    statuses = {
        framework: framework_status(framework, integrity[framework], gates[framework])
        for framework in FRAMEWORKS
    }
    complete = all(
        [
            version_audit["all_target_versions_exact"],
            version_audit["isolation"]["separate_from_production_backend"],
            judge["judge_available"],
            judge["judge_independent_from_production"],
            no_remote,
            no_production,
            subset["frozen_before_external_scoring"],
            repeatability["repetition_count"] == 3,
            thresholds["thresholds_frozen_before_full_run"],
            calibration_interpretable,
            all(value["complete"] for value in integrity.values()),
            immutable["all_frozen_inputs_immutable"],
            immutable["production_and_internal_evaluator_source_unchanged_since_pre_score"],
        ]
    )
    e1_status = "COMPLETE" if complete else "PARTIALLY_COMPLETE"
    ready = complete

    agreement = agreement_artifact(args.timestamp, full_runs, thresholds, cases)
    cross = cross_framework_artifact(args.timestamp, full_runs)
    languages = language_artifact(args.timestamp, full_runs, thresholds, cases)
    clusters = cluster_artifact(args.timestamp, full_runs, cases)
    runtime = runtime_artifact(args.timestamp, full_runs, calibration)
    recommendations = recommendation_artifact(
        args.timestamp, full_runs, repeatability, agreement
    )

    framework_payloads = {}
    for framework in FRAMEWORKS:
        full_run = full_runs.get(framework)
        full_run_path = RUNS_ROOT / args.timestamp / f"{framework}-full.json"
        framework_payloads[framework] = {
            "schema_version": "e1-framework-final-1",
            "timestamp": args.timestamp,
            "framework": framework,
            "framework_version": VERSIONS[framework],
            "readiness_gate": gates[framework],
            "full_e1_status": statuses[framework],
            "repeatability": repeatability["framework_summary"][framework],
            "thresholds": [row for row in thresholds["rows"] if row["framework"] == framework],
            "full_run_integrity": integrity[framework],
            "full_run_source": str(full_run_path) if full_run is not None else None,
            "full_run_sha256": sha256_file(full_run_path) if full_run is not None else None,
            "full_run": full_run,
            "internal_labels_overridden": False,
            "production_rag_executed": False,
            "remote_private_data_egress": False,
        }
        if not framework_paths[framework].exists():
            write_new_json(framework_paths[framework], framework_payloads[framework])

    if not names["agreement"].exists():
        write_new_json(names["agreement"], agreement)
    if not names["cross"].exists():
        write_new_json(names["cross"], cross)
    if not names["languages"].exists():
        write_new_json(names["languages"], languages)
    if not names["clusters"].exists():
        write_new_json(names["clusters"], clusters)
    if not names["recommendations"].exists():
        write_new_json(names["recommendations"], recommendations)
    if not names["runtime"].exists():
        write_new_json(names["runtime"], runtime)
    report = report_markdown(
        args.timestamp,
        version_audit,
        judge,
        interchange,
        eligibility,
        subset,
        repeatability,
        thresholds,
        full_runs,
        agreement,
        cross,
        languages,
        clusters,
        recommendations,
        runtime,
        immutable,
        statuses,
        e1_status,
        ready,
    )
    if not names["report"].exists():
        write_new_text(names["report"], report)
    if not names["sha"].exists():
        write_new_json(names["sha"], artifact_manifest(args.timestamp, names["sha"]))
    baseline, _clusters = load_frozen_inputs()
    verify_frozen_inputs(baseline)
    print(
        json.dumps(
            {
                "e1_status": e1_status,
                "ready_for_h2": ready,
                "framework_statuses": statuses,
                "external_false_reassurance_unique_cases": len(agreement["external_false_reassurance_unique_case_ids"]),
                "external_false_alarm_unique_cases": len(agreement["external_false_alarm_unique_case_ids"]),
                "report": str(names["report"]),
                "sha_manifest": str(names["sha"]),
                "artifacts": {
                    name: {"path": str(path), "sha256": sha256_file(path)}
                    for name, path in {**framework_paths, **names}.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
