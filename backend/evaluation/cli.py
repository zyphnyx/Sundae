"""Command-line interface for the unified evaluation runner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from evaluation.core.io import dump_json, write_schema
from evaluation.runners.runner import DEFAULT_MANIFEST, run_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run deterministic and optional evaluation adapters")
    run_parser.add_argument("--profile", choices=("smoke", "regression", "deep", "baseline"), default="smoke")
    run_parser.add_argument("--benchmark", help="registered on-demand benchmark name")
    run_parser.add_argument(
        "--input-artifact",
        action="append",
        default=[],
        help="read-only legacy or unified artifact; may be supplied more than once",
    )
    run_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    run_parser.add_argument("--output", type=Path, default=Path("evaluation-output.json"))
    run_parser.add_argument(
        "--execute-external",
        action="store_true",
        help="explicitly execute configured external LLM/document evaluators",
    )

    live_parser = subparsers.add_parser(
        "live",
        help="execute a small read-only corpus through the current Sundae app path",
    )
    live_parser.add_argument("--manifest", type=Path)
    live_parser.add_argument("--output", type=Path)
    live_parser.add_argument(
        "--trace-directory",
        type=Path,
        help="directory for complete per-case forensic trace artifacts",
    )

    activation_parser = subparsers.add_parser(
        "activate-live",
        help="run isolated external evaluators against a fresh live artifact",
    )
    activation_parser.add_argument("--input-artifact", type=Path, required=True)
    activation_parser.add_argument("--output", type=Path)
    activation_parser.add_argument(
        "--skip-deepeval",
        action="store_true",
        help="only attach explicit READY_NOT_RUN/READY_NO_DATASET optional statuses",
    )
    activation_parser.add_argument("--evaluator-provider")
    activation_parser.add_argument("--evaluator-model")
    activation_parser.add_argument("--evaluator-base-url")
    activation_parser.add_argument("--evaluator-temperature", type=float)
    activation_parser.add_argument("--evaluator-num-predict", type=int)

    schema_parser = subparsers.add_parser("schema", help="write the canonical artifact JSON schema")
    schema_parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/core/schema/evaluation-artifact.schema.json"),
    )
    subparsers.add_parser("list-benchmarks", help="list registered external benchmark metadata")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "schema":
        write_schema(args.output)
        print(f"SCHEMA_ARTIFACT={args.output.resolve()}")
        return 0
    if args.command == "list-benchmarks":
        from evaluation.benchmarks import all_benchmarks

        print(json.dumps([item.model_dump(mode="json") for item in all_benchmarks()], ensure_ascii=False, indent=2))
        return 0
    if args.command == "live":
        from evaluation.runners.live import DEFAULT_LIVE_MANIFEST, run_live_evaluation

        try:
            artifact = run_live_evaluation(
                manifest_path=args.manifest or DEFAULT_LIVE_MANIFEST,
                output=args.output,
                trace_directory=args.trace_directory,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"LIVE_EVALUATION_INVALID={exc}")
            return 2
        print(json.dumps({
            "artifact": artifact.run.metadata.get("artifact_path"),
            "status": artifact.outcome.status,
            "execution_valid": artifact.aggregate_metrics.get("execution_valid"),
            "execution_status": artifact.aggregate_metrics.get("execution_status"),
            "total_cases": artifact.aggregate_metrics.get("total_cases"),
            "case_pass_count": artifact.aggregate_metrics.get("case_pass_count"),
            "case_fail_count": artifact.aggregate_metrics.get("case_fail_count"),
            "scored_case_count": artifact.aggregate_metrics.get("scored_case_count"),
            "capture_error_count": artifact.aggregate_metrics.get("capture_error_count"),
            "coverage_gaps": [item.model_dump(mode="json") for item in artifact.coverage_gaps],
        }, ensure_ascii=False, indent=2))
        if artifact.aggregate_metrics.get("execution_valid") is not True:
            return 2
        status = artifact.outcome.status.value if hasattr(artifact.outcome.status, "value") else str(artifact.outcome.status)
        return 1 if status == "fail" else 0
    if args.command == "activate-live":
        from evaluation.runners.activate_live import activate_live_baseline

        evaluator_env = {
            "SUNDAE_EVAL_PROVIDER": args.evaluator_provider,
            "SUNDAE_EVAL_MODEL": args.evaluator_model,
            "SUNDAE_EVAL_BASE_URL": args.evaluator_base_url,
            "SUNDAE_EVAL_TEMPERATURE": str(args.evaluator_temperature) if args.evaluator_temperature is not None else None,
            "SUNDAE_EVAL_NUM_PREDICT": str(args.evaluator_num_predict) if args.evaluator_num_predict is not None else None,
        }
        for key, value in evaluator_env.items():
            if value is not None:
                os.environ[key] = value
        if args.evaluator_model and not os.getenv("SUNDAE_EVAL_INDEPENDENCE"):
            os.environ["SUNDAE_EVAL_INDEPENDENCE"] = "level_b_same_runtime_different_model_family"
        try:
            artifact = activate_live_baseline(
                input_artifact=args.input_artifact,
                output=args.output,
                run_deepeval=not args.skip_deepeval,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"LIVE_ACTIVATION_INVALID={exc}")
            return 2
        print(json.dumps({
            "artifact": artifact.run.metadata.get("artifact_path") or str((args.output or args.input_artifact).resolve()),
            "evaluator_identity": artifact.run.evaluator_identity,
            "external_evaluations": [
                {"adapter": item.adapter, "status": item.status, "message": item.message, "activation_status": item.metadata.get("activation_status")}
                for item in artifact.external_evaluations
            ],
            "calibration_records": len(artifact.calibration),
            "disagreement_records": len(artifact.disagreements),
        }, ensure_ascii=False, indent=2))
        return 0
    try:
        artifact = run_evaluation(
            profile=args.profile,
            benchmark=args.benchmark,
            input_artifacts=args.input_artifact,
            manifest_path=args.manifest,
            output=args.output,
            execute_external=args.execute_external,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"EVALUATION_INVALID={exc}")
        return 2
    print(json.dumps({
        "artifact": str(args.output.resolve()),
        "status": artifact.outcome.status,
        "total_cases": artifact.aggregate_metrics.get("total_cases"),
        "case_pass_count": artifact.aggregate_metrics.get("case_pass_count"),
        "case_fail_count": artifact.aggregate_metrics.get("case_fail_count"),
        "external_evaluations": [
            {"adapter": item.adapter, "status": item.status, "version": item.version, "message": item.message}
            for item in artifact.external_evaluations
        ],
    }, ensure_ascii=False, indent=2))
    status = artifact.outcome.status.value if hasattr(artifact.outcome.status, "value") else str(artifact.outcome.status)
    return 1 if status == "fail" else 0


__all__ = ["build_parser", "main"]
