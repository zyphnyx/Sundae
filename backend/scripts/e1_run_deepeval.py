"""Run one DeepEval E1 calibration repetition or one full pass."""

from __future__ import annotations

import argparse
import importlib.metadata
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
    build_deepeval_model,
    loopback_only_network,
)


METRICS = (
    "faithfulness",
    "answer_relevancy",
    "contextual_relevancy",
    "contextual_precision",
    "contextual_recall",
    "citation_faithfulness",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--phase", choices=("calibration", "full"), required=True)
    parser.add_argument("--repetition", type=int, choices=(1, 2, 3))
    return parser.parse_args()


def metric_class(name: str) -> Any | None:
    from deepeval import metrics

    names = {
        "faithfulness": "FaithfulnessMetric",
        "answer_relevancy": "AnswerRelevancyMetric",
        "contextual_relevancy": "ContextualRelevancyMetric",
        "contextual_precision": "ContextualPrecisionMetric",
        "contextual_recall": "ContextualRecallMetric",
        "citation_faithfulness": "CitationFaithfulnessMetric",
    }
    return getattr(metrics, names[name], None)


def test_case(case: dict[str, Any]) -> Any:
    from deepeval.test_case import LLMTestCase

    return LLMTestCase(
        input=case["question"],
        actual_output=case["actual_output"],
        expected_output=case["reference_answer"],
        retrieval_context=[context["text"] for context in case["retrieval_context_ordered"]],
    )


def call_usage(calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "call_count": len(calls),
        "input_tokens": sum(call.get("prompt_tokens") or 0 for call in calls),
        "output_tokens": sum(call.get("output_tokens") or 0 for call in calls),
        "wall_seconds": sum(float(call.get("wall_seconds") or 0) for call in calls),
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
    version = importlib.metadata.version("deepeval")
    if version != "4.1.5":
        raise SystemExit(f"unexpected DeepEval version: {version}")
    interchange, eligibility, subset = load_execution_inputs(args.timestamp)
    cases = selected_cases(interchange, subset, args.phase)
    eligibility_by_metric_case = eligibility_index(eligibility, "deepeval")
    output_path = run_output_path(
        args.timestamp, "deepeval", args.phase, args.repetition
    )
    if output_path.exists():
        raise FileExistsError(f"refusing to repeat E1 run: {output_path}")

    gateway = OllamaGateway(num_predict=1024)
    model = build_deepeval_model(gateway)
    payload = base_run_payload(
        timestamp=args.timestamp,
        framework="deepeval",
        version=version,
        phase=args.phase,
        repetition=args.repetition,
        cases=cases,
    )
    payload["configuration"] = {
        "judge": "gemma4:12b",
        "provider": "ollama",
        "endpoint": "http://127.0.0.1:11434",
        "temperature": 0,
        "async_mode": False,
        "cache": False,
        "include_reason": True,
        "retry_policy": "no_runner_retry",
        "telemetry_opt_out": True,
    }
    payload["capabilities"] = {}
    rows: list[dict[str, Any]] = []

    with loopback_only_network():
        for metric_name in METRICS:
            cls = metric_class(metric_name)
            payload["capabilities"][metric_name] = {
                "available": cls is not None,
                "limitation": None if cls is not None else "metric_not_exposed_by_deepeval_4.1.5",
            }
            for case in cases:
                eligibility_row = eligibility_by_metric_case[(metric_name, case["case_id"])]
                row = {
                    "case_id": case["case_id"],
                    "metric": metric_name,
                    "language": case["language"],
                    "internal_status": case["internal_status"],
                    "internal_failure_cluster": case["internal_failure_cluster"],
                    "eligibility": eligibility_row["eligibility"],
                    "status": eligibility_row["eligibility"],
                    "value": None,
                    "reason": None,
                    "error": None,
                    "latency_seconds": 0.0,
                    "judge_usage": {"call_count": 0, "input_tokens": 0, "output_tokens": 0, "wall_seconds": 0.0},
                }
                if eligibility_row["eligibility"] != "ELIGIBLE":
                    rows.append(row)
                    continue
                if cls is None:
                    row["status"] = "FRAMEWORK_RUNTIME_LIMITATION"
                    row["error"] = "CitationFaithfulnessMetric is not exposed by DeepEval 4.1.5"
                    rows.append(row)
                    continue

                before_calls = len(gateway.calls)
                started = time.perf_counter()
                try:
                    metric = cls(
                        threshold=0.5,
                        model=model,
                        include_reason=True,
                        async_mode=False,
                    )
                    value = metric.measure(test_case(case))
                    numeric = float(value) if value is not None else None
                    if numeric is not None and not math.isfinite(numeric):
                        numeric = None
                    row.update(
                        {
                            "status": "COMPLETED" if numeric is not None else "FRAMEWORK_EXCEPTION",
                            "value": numeric,
                            "reason": getattr(metric, "reason", None),
                            "framework_success": getattr(metric, "success", None),
                            "framework_threshold": getattr(metric, "threshold", None),
                            "error": getattr(metric, "error", None),
                        }
                    )
                except Exception as exc:
                    row["status"] = "FRAMEWORK_EXCEPTION"
                    row["error"] = f"{type(exc).__name__}: {exc}"
                row["latency_seconds"] = time.perf_counter() - started
                row["judge_usage"] = call_usage(gateway.calls[before_calls:])
                rows.append(row)
                print(
                    f"DEEPEVAL {args.phase} r={args.repetition} "
                    f"{metric_name} {case['case_id']} {row['status']} {row['value']}",
                    flush=True,
                )

    payload["rows"] = rows
    payload["metric_summary"] = metric_case_summary(rows)
    payload["judge"] = gateway.summary()
    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_new_json(output_path, payload)
    print({"artifact": str(output_path), "sha256": sha256_file(output_path)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
