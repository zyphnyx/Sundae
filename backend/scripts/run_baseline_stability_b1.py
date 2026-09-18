"""Capture the B1 LIVE-UNANS stability target with canonicalization evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.services.llm_generator import NO_EVIDENCE_MESSAGE, normalize_grounded_refusal
from evaluation.runners.live import run_live_evaluation
from scripts.run_live_unans_forensic import (
    CASE_ID,
    _case_result,
    _make_single_case_manifest,
    _read_json,
    summarize,
)


BACKEND = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
DEFAULT_OUTPUT = (
    BACKEND
    / "artifacts"
    / "evaluation"
    / "baseline_stability_hardening_b1"
    / "baseline-stability-hardening-b1-live-unans-runs.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _canonicalization(summary: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    result = _case_result(artifact)
    actual = result.get("actual_run") or {}
    raw = summary["generation"].get("raw_model_output") or ""
    evidence_count = len(actual.get("retrieved_evidence") or [])
    canonical = normalize_grounded_refusal(raw, citation_count=evidence_count)
    finalizer = summary.get("finalizer") or {}
    disposition = summary.get("disposition") or {}
    return {
        "raw_model_output": raw,
        "canonicalized_output": canonical,
        "changed": canonical != raw,
        "semantic_abstention": canonical == NO_EVIDENCE_MESSAGE,
        "citation_context_count": evidence_count,
        "final_output": finalizer.get("finalized_answer"),
        "generation_strategy": disposition.get("generation_strategy"),
        "actual_status": disposition.get("actual_status"),
        "evaluation_disposition": disposition.get("evaluation_disposition"),
        "evaluator_status": (summary.get("evaluator") or {}).get("status"),
    }


def _capture_error_summary(
    *,
    index: int,
    artifact_path: Path,
    trace_path: Path,
    artifact: dict[str, Any],
) -> dict[str, Any]:
    """Keep an external-state failure as evidence instead of aborting the batch."""
    result = _case_result(artifact)
    actual = result.get("actual_run") or {}
    metadata = actual.get("metadata") or {}
    error = metadata.get("error") or actual.get("reason") or "capture failed"
    error_type = metadata.get("error_type")
    return {
        "label": f"b1_live_unans_run_{index}",
        "case_id": CASE_ID,
        "artifact": str(artifact_path.resolve()),
        "trace": str(trace_path.resolve()),
        "capture_error": True,
        "error": error,
        "error_type": error_type,
        "environment": {
            "git_commit": (artifact.get("run") or {}).get("git_commit"),
            "evaluation_semantics_version": (
                (artifact.get("run") or {}).get("metadata", {}).get(
                    "evaluation_semantics_version"
                )
            ),
        },
        "generation": {
            "raw_model_output": None,
            "raw_model_output_hash": None,
        },
        "finalizer": {},
        "disposition": {
            "actual_status": actual.get("status"),
            "evaluation_disposition": None,
            "reason": actual.get("reason"),
            "generation_strategy": actual.get("generation_strategy"),
        },
        "evaluator": {
            "status": "blocked",
            "metric_ids": [],
            "reason": error,
            "first_failing_layer": None,
        },
        "latency": {
            "artifact": actual.get("latency") or {},
            "trace": {},
            "wall_seconds": None,
        },
        "canonicalization": {
            "raw_model_output": None,
            "canonicalized_output": None,
            "changed": False,
            "semantic_abstention": False,
            "citation_context_count": 0,
            "final_output": None,
            "generation_strategy": actual.get("generation_strategy"),
            "actual_status": actual.get("status"),
            "evaluation_disposition": None,
            "evaluator_status": "blocked",
        },
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    source = _read_json(args.manifest)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    root = output.parent / f"{output.stem}-captures"
    root.mkdir(parents=True, exist_ok=True)
    single_manifest = root / "live-unans-001-manifest.json"
    _make_single_case_manifest(source, single_manifest)

    runs: list[dict[str, Any]] = []
    for index in range(1, args.runs + 1):
        artifact_path = root / f"live-unans-001-run-{index}.json"
        trace_directory = root / f"traces-run-{index}"
        run_live_evaluation(
            manifest_path=single_manifest,
            output=artifact_path,
            trace_directory=trace_directory,
        )
        artifact = _read_json(artifact_path)
        result = _case_result(artifact)
        trace_path = Path(
            (result.get("actual_run") or {}).get("metadata", {}).get("source_trace_path", "")
        )
        if not trace_path.is_file():
            trace_path = trace_directory / f"{CASE_ID}.md"
        if not trace_path.is_file():
            metadata = (result.get("actual_run") or {}).get("metadata") or {}
            if metadata.get("capture_error"):
                runs.append(
                    _capture_error_summary(
                        index=index,
                        artifact_path=artifact_path,
                        trace_path=trace_path,
                        artifact=artifact,
                    )
                )
                continue
            raise RuntimeError(f"missing trace for B1 run {index}: {trace_path}")
        summary = summarize(
            label=f"b1_live_unans_run_{index}",
            artifact_path=artifact_path,
            trace_path=trace_path,
        )
        summary["canonicalization"] = _canonicalization(summary, artifact)
        runs.append(summary)

    dispositions = [item["canonicalization"]["evaluation_disposition"] for item in runs]
    strategies = [item["canonicalization"]["generation_strategy"] for item in runs]
    final_outputs = [item["canonicalization"]["final_output"] for item in runs]
    raw_outputs = [item["canonicalization"]["raw_model_output"] for item in runs]
    canonicalized_outputs = [
        item["canonicalization"]["canonicalized_output"] for item in runs
    ]
    artifact = {
        "schema_version": "baseline-stability-hardening-b1-live-unans-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_id": CASE_ID,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": _sha256(args.manifest),
        "runs": runs,
        "summary": {
            "run_count": len(runs),
            "strict_abstention_count": sum(
                item["canonicalization"]["evaluation_disposition"] == "abstained"
                for item in runs
            ),
            "raw_output_variants": sorted(set(raw_outputs)),
            "raw_output_variant_count": len(set(raw_outputs)),
            "canonical_outputs": sorted(set(final_outputs)),
            "canonical_output_count": len(set(final_outputs)),
            "canonicalized_output_variants": sorted(set(canonicalized_outputs)),
            "canonicalized_output_variant_count": len(set(canonicalized_outputs)),
            "successful_run_count": sum(not item.get("capture_error") for item in runs),
            "capture_error_count": sum(item.get("capture_error", False) for item in runs),
            "strategies": sorted(set(strategies)),
            "dispositions": sorted(set(dispositions)),
            "canonical_outcome_stable": (
                len(set(final_outputs)) == 1
                and set(final_outputs) == {NO_EVIDENCE_MESSAGE}
                and set(strategies) == {"no_evidence"}
                and set(dispositions) == {"abstained"}
            ),
            "latency_seconds": [item.get("latency", {}) for item in runs],
        },
        "no_production_state_change_between_runs": True,
        "evaluation_semantics_version": "2.1",
        "external_evaluation_count": 0,
        "no_secrets_recorded": True,
    }
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output.resolve()),
        "run_count": len(runs),
        "strict_abstention_count": artifact["summary"]["strict_abstention_count"],
        "canonical_outcome_stable": artifact["summary"]["canonical_outcome_stable"],
    }, ensure_ascii=False))
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 5:
        raise SystemExit("--runs must be at least 5")
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
