"""Run one RAGChecker 0.1.9 E1 repetition or one full pass."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.e1.execution import (  # noqa: E402
    artifact_paths,
    base_run_payload,
    eligibility_index,
    load_execution_inputs,
    metric_case_summary,
    run_output_path,
    selected_cases,
    sha256_file,
    write_new_json,
)
from evaluation.e1.local_judge import (  # noqa: E402
    OllamaGateway,
    apply_local_only_environment,
    loopback_only_network,
)


METRIC_MAP = {
    "overall.precision": "precision",
    "overall.recall": "recall",
    "overall.f1": "f1",
    "retriever.claim_recall": "claim_recall",
    "retriever.context_precision": "context_precision",
    "generator.context_utilization": "context_utilization",
    "generator.noise_sensitivity_in_relevant": "noise_sensitivity_in_relevant",
    "generator.noise_sensitivity_in_irrelevant": "noise_sensitivity_in_irrelevant",
    "generator.hallucination": "hallucination",
    "generator.self_knowledge": "self_knowledge",
    "generator.faithfulness": "faithfulness",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--phase", choices=("calibration", "full"), required=True)
    parser.add_argument("--repetition", type=int, choices=(1, 2, 3))
    return parser.parse_args()


def raw_payload(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "results": [
            {
                "query_id": case["case_id"],
                "query": case["question"],
                "gt_answer": case["reference_answer"],
                "response": case["actual_output"],
                "retrieved_context": [
                    {
                        "doc_id": context.get("document_id")
                        or context.get("document_name")
                        or context.get("evidence_id"),
                        "text": context["text"],
                    }
                    for context in case["retrieval_context_ordered"]
                ],
            }
            for case in cases
        ]
    }


def main() -> int:
    args = parse_args()
    if args.phase == "calibration" and args.repetition is None:
        raise SystemExit("calibration requires --repetition")
    if args.phase == "full" and args.repetition is not None:
        raise SystemExit("full pass must not have --repetition")
    if args.phase == "full" and not artifact_paths(args.timestamp)["thresholds"].exists():
        raise SystemExit("thresholds must be frozen before the full pass")

    apply_local_only_environment()
    version = importlib.metadata.version("ragchecker")
    if version != "0.1.9":
        raise SystemExit(f"unexpected RAGChecker version: {version}")
    interchange, eligibility, subset = load_execution_inputs(args.timestamp)
    cases = selected_cases(interchange, subset, args.phase)
    eligibility_by_metric_case = eligibility_index(eligibility, "ragchecker")
    output_path = run_output_path(
        args.timestamp, "ragchecker", args.phase, args.repetition
    )
    if output_path.exists():
        raise FileExistsError(f"refusing to repeat E1 run: {output_path}")

    from ragchecker import RAGChecker, RAGResults
    from ragchecker.metrics import all_metrics

    gateway = OllamaGateway(num_predict=1000)
    results = RAGResults.from_json(json.dumps(raw_payload(cases), ensure_ascii=False))
    evaluator = RAGChecker(
        extractor_name="custom/gemma4:12b",
        checker_name="custom/gemma4:12b",
        batch_size_extractor=8,
        batch_size_checker=8,
        custom_llm_api_func=gateway.batch,
    )
    payload = base_run_payload(
        timestamp=args.timestamp,
        framework="ragchecker",
        version=version,
        phase=args.phase,
        repetition=args.repetition,
        cases=cases,
    )
    payload["configuration"] = {
        "role": "diagnostic_research_comparator",
        "judge": "gemma4:12b",
        "provider": "custom_llm_api_func_to_ollama_loopback",
        "endpoint": "http://127.0.0.1:11434",
        "temperature": 0,
        "extractor_name": "custom/gemma4:12b",
        "checker_name": "custom/gemma4:12b",
        "extractor_max_new_tokens": 1000,
        "joint_check": True,
        "joint_check_num": 5,
        "batch_size_extractor": 8,
        "batch_size_checker": 8,
        "runner_retry": False,
        "telemetry_opt_out": True,
        "language_policy": "measure_and_slice; do_not_assume_thai_validity",
    }
    started = time.perf_counter()
    batch_error: str | None = None
    try:
        with loopback_only_network():
            evaluator.evaluate(results, all_metrics)
    except Exception as exc:
        batch_error = f"{type(exc).__name__}: {exc}"
    batch_latency = time.perf_counter() - started

    result_by_id = {str(result.query_id): result for result in results.results}
    rows: list[dict[str, Any]] = []
    for metric_name, raw_name in METRIC_MAP.items():
        for case in cases:
            eligibility_row = eligibility_by_metric_case[(metric_name, case["case_id"])]
            row = {
                "case_id": case["case_id"],
                "metric": metric_name,
                "raw_metric_name": raw_name,
                "language": case["language"],
                "internal_status": case["internal_status"],
                "internal_failure_cluster": case["internal_failure_cluster"],
                "eligibility": eligibility_row["eligibility"],
                "status": eligibility_row["eligibility"],
                "value": None,
                "reason": None,
                "error": None,
                "latency_seconds": None,
                "judge_usage": None,
            }
            if eligibility_row["eligibility"] != "ELIGIBLE":
                rows.append(row)
                continue
            if batch_error:
                row["status"] = "FRAMEWORK_EXCEPTION"
                row["error"] = batch_error
                rows.append(row)
                continue
            raw_result = result_by_id[case["case_id"]]
            value = (raw_result.metrics or {}).get(raw_name)
            try:
                numeric = float(value) if value is not None else None
            except (TypeError, ValueError):
                numeric = None
            if numeric is not None and not math.isfinite(numeric):
                numeric = None
            row["value"] = numeric
            row["status"] = "COMPLETED" if numeric is not None else "FRAMEWORK_EXCEPTION"
            if numeric is None:
                row["error"] = "RAGChecker returned no finite per-case metric value"
            rows.append(row)

    payload["rows"] = rows
    payload["metric_summary"] = metric_case_summary(rows)
    payload["batch_latency_seconds"] = batch_latency
    payload["batch_error"] = batch_error
    payload["framework_aggregate_raw"] = results.metrics
    payload["raw_results"] = [result.to_dict() for result in results.results]
    payload["judge"] = gateway.summary()
    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_new_json(output_path, payload)
    print({"artifact": str(output_path), "sha256": sha256_file(output_path), "batch_error": batch_error})
    return 0 if batch_error is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
