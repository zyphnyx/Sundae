"""Run one Ragas 0.4.3 collections E1 repetition or one full pass."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import math
import os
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
from evaluation.e1.foundation import read_json  # noqa: E402
from evaluation.e1.local_judge import (  # noqa: E402
    OllamaGateway,
    apply_local_only_environment,
    build_ragas_direct_llm,
    loopback_only_network,
)


BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_M3_SNAPSHOT = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3" / "snapshots" / BGE_M3_REVISION
METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_relevance",
    "response_groundedness",
    "context_precision_with_reference",
    "context_recall",
    "factual_correctness",
    "answer_accuracy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--phase", choices=("calibration", "full"), required=True)
    parser.add_argument("--repetition", type=int, choices=(1, 2, 3))
    parser.add_argument(
        "--interchange",
        type=Path,
        help="Use an explicit frozen interchange dataset instead of the historical E1 timestamp inputs",
    )
    parser.add_argument("--eligibility", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def build_metrics(llm: Any, embeddings: Any) -> dict[str, Any]:
    from ragas.metrics.collections import (
        AnswerAccuracy,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        ContextRelevance,
        FactualCorrectness,
        Faithfulness,
        ResponseGroundedness,
    )

    return {
        "faithfulness": Faithfulness(llm),
        "answer_relevancy": AnswerRelevancy(llm, embeddings, strictness=3),
        "context_relevance": ContextRelevance(llm),
        "response_groundedness": ResponseGroundedness(llm),
        "context_precision_with_reference": ContextPrecisionWithReference(llm),
        "context_recall": ContextRecall(llm),
        "factual_correctness": FactualCorrectness(llm, mode="f1"),
        "answer_accuracy": AnswerAccuracy(llm),
    }


def score_kwargs(metric: str, case: dict[str, Any]) -> dict[str, Any]:
    contexts = [context["text"] for context in case["retrieval_context_ordered"]]
    values = {
        "user_input": case["question"],
        "response": case["actual_output"],
        "retrieved_contexts": contexts,
        "reference": case["reference_answer"],
    }
    required = {
        "faithfulness": ("user_input", "response", "retrieved_contexts"),
        "answer_relevancy": ("user_input", "response"),
        "context_relevance": ("user_input", "retrieved_contexts"),
        "response_groundedness": ("response", "retrieved_contexts"),
        "context_precision_with_reference": ("user_input", "reference", "retrieved_contexts"),
        "context_recall": ("user_input", "retrieved_contexts", "reference"),
        "factual_correctness": ("response", "reference"),
        "answer_accuracy": ("user_input", "response", "reference"),
    }
    return {name: values[name] for name in required[metric]}


def ledger_usage(calls: list[dict[str, Any]]) -> dict[str, Any]:
    def input_tokens(call: dict[str, Any]) -> Any:
        return call.get("input_tokens") if call.get("input_tokens") is not None else call.get("prompt_tokens")

    def output_tokens(call: dict[str, Any]) -> Any:
        return call.get("output_tokens")

    return {
        "call_count": len(calls),
        "input_tokens": sum(input_tokens(call) or 0 for call in calls),
        "output_tokens": sum(output_tokens(call) or 0 for call in calls),
        "wall_seconds": sum(float(call.get("wall_seconds") or 0) for call in calls),
        "token_accounting_available": all(
            isinstance(input_tokens(call), int) and isinstance(output_tokens(call), int)
            for call in calls
        ),
    }


async def async_main() -> int:
    args = parse_args()
    explicit_inputs = args.interchange is not None or args.eligibility is not None
    if explicit_inputs and (args.interchange is None or args.eligibility is None):
        raise SystemExit("--interchange and --eligibility must be supplied together")
    if explicit_inputs and args.phase != "full":
        raise SystemExit("explicit interchange mode only supports one full pass")
    if explicit_inputs and args.repetition is not None:
        raise SystemExit("explicit interchange mode does not support repetitions")
    if args.phase == "calibration" and args.repetition is None:
        raise SystemExit("calibration requires --repetition")
    if args.phase == "full" and args.repetition is not None:
        raise SystemExit("full pass must not have --repetition")
    if args.phase == "full" and not explicit_inputs and not artifact_paths(args.timestamp)["thresholds"].exists():
        raise SystemExit("thresholds must be frozen before the full pass")

    apply_local_only_environment()
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    version = importlib.metadata.version("ragas")
    if version != "0.4.3":
        raise SystemExit(f"unexpected Ragas version: {version}")
    if not BGE_M3_SNAPSHOT.exists():
        raise SystemExit(f"locked local embedding snapshot is unavailable: {BGE_M3_SNAPSHOT}")

    if explicit_inputs:
        interchange = read_json(args.interchange.resolve())
        eligibility = read_json(args.eligibility.resolve())
        subset = {"case_ids": []}
    else:
        interchange, eligibility, subset = load_execution_inputs(args.timestamp)
    cases = selected_cases(interchange, subset, args.phase)
    eligibility_by_metric_case = eligibility_index(eligibility, "ragas")
    if args.output is not None:
        output_path = args.output if args.output.is_absolute() else BACKEND.parent / args.output
    else:
        output_path = run_output_path(args.timestamp, "ragas", args.phase, args.repetition)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite prior Ragas run: {output_path}")

    from ragas.embeddings import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model=str(BGE_M3_SNAPSHOT),
        device="cpu",
        batch_size=8,
        local_files_only=True,
        normalize_embeddings=True,
    )
    gateway = OllamaGateway(num_predict=1024)
    llm = build_ragas_direct_llm(gateway)
    metrics = build_metrics(llm, embeddings)
    payload = base_run_payload(
        timestamp=args.timestamp,
        framework="ragas",
        version=version,
        phase=args.phase,
        repetition=args.repetition,
        cases=cases,
    )
    payload["input_mode"] = "explicit_interchange" if explicit_inputs else "historical_e1_timestamp"
    payload["source_interchange"] = (
        str(args.interchange.resolve()) if explicit_inputs else payload["source"]
    )
    payload["source_eligibility"] = str(args.eligibility.resolve()) if explicit_inputs else None
    payload["configuration"] = {
        "api_family": "ragas.metrics.collections",
        "result_api": ["MetricResult.value", "MetricResult.reason"],
        "judge": "gemma4:12b",
        "provider": "custom_instructor_llm_to_ollama_loopback",
        "endpoint": "http://127.0.0.1:11434",
        "temperature": 0,
        "ollama_think": False,
        "prompt_language_adaptation": False,
        "cache": False,
        "runner_retry": False,
        "framework_internal_retries": "framework defaults; actual calls recorded",
        "embedding_model": "BAAI/bge-m3",
        "embedding_revision": BGE_M3_REVISION,
        "embedding_snapshot": str(BGE_M3_SNAPSHOT),
        "embedding_remote": False,
        "embedding_shared_with_production_retrieval": True,
        "telemetry_opt_out": True,
        "reference_policy": "reference-dependent metrics are skipped when reference_answer is absent",
        "production_rag_executed": False,
    }
    rows: list[dict[str, Any]] = []

    with loopback_only_network():
        for metric_name in METRICS:
            metric = metrics[metric_name]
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
                before_calls = len(gateway.calls)
                started = time.perf_counter()
                try:
                    result = await metric.ascore(**score_kwargs(metric_name, case))
                    value = getattr(result, "value", None)
                    numeric = float(value) if value is not None else None
                    if numeric is not None and not math.isfinite(numeric):
                        numeric = None
                    row.update(
                        {
                            "status": "COMPLETED" if numeric is not None else "FRAMEWORK_EXCEPTION",
                            "value": numeric,
                            "reason": getattr(result, "reason", None),
                            "metadata": getattr(result, "metadata", None),
                        }
                    )
                    if numeric is None:
                        row["error"] = "Ragas returned no finite MetricResult.value"
                except Exception as exc:
                    row["status"] = "FRAMEWORK_EXCEPTION"
                    row["error"] = f"{type(exc).__name__}: {exc}"
                row["latency_seconds"] = time.perf_counter() - started
                row["judge_usage"] = ledger_usage(gateway.calls[before_calls:])
                rows.append(row)
                print(
                    f"RAGAS {args.phase} r={args.repetition} "
                    f"{metric_name} {case['case_id']} {row['status']} {row['value']}",
                    flush=True,
                )

    payload["rows"] = rows
    payload["metric_summary"] = metric_case_summary(rows)
    payload["judge"] = {
        "provider": "ollama",
        "runtime": "custom_instructor_llm_loopback",
        "endpoint": "http://127.0.0.1:11434",
        "model": "gemma4:12b",
        "temperature": 0,
        **gateway.summary(),
    }
    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_new_json(output_path, payload)
    print({"artifact": str(output_path), "sha256": sha256_file(output_path)})
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
