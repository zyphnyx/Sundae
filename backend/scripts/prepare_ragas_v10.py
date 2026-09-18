"""Prepare a read-only Ragas interchange dataset from an immutable V10 capture."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
OUTPUT_ROOT = BACKEND / "evaluation" / "rag_completion" / "ragas"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.e1.foundation import (  # noqa: E402
    build_eligibility_matrix,
    build_interchange,
    read_json,
    sha256_file,
)


def _resolve(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else WORKSPACE / path


def _source_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(WORKSPACE.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _write_new(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite prior Ragas artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _validate_capture(payload: dict[str, Any]) -> dict[str, Any]:
    cases = payload.get("cases") or []
    aggregate = payload.get("aggregate_metrics") or payload.get("aggregate") or {}
    capture_errors = int(aggregate.get("capture_error_count") or 0)
    if not cases:
        raise ValueError("V10 capture has no cases")
    if capture_errors:
        raise ValueError(f"V10 capture has {capture_errors} capture errors")
    if payload.get("external_evaluations"):
        raise ValueError("V10 source already contains external evaluations")

    missing: list[str] = []
    incomplete_contexts: list[str] = []
    for item in cases:
        case = item.get("case") or {}
        actual = item.get("actual_run") or {}
        case_id = str(case.get("case_id") or "<missing-case-id>")
        if not str(case.get("query") or "").strip():
            missing.append(f"{case_id}:question")
        if not str(actual.get("generated_answer") or "").strip():
            missing.append(f"{case_id}:final_answer")
        for evidence in actual.get("retrieved_evidence") or []:
            provenance = evidence.get("provenance") or {}
            if not str(evidence.get("evidence_id") or "").strip() or not str(
                evidence.get("text") or ""
            ).strip() or not str(provenance.get("document_id") or "").strip():
                incomplete_contexts.append(case_id)
                break
    if missing:
        raise ValueError(f"V10 capture is missing required fields: {missing}")
    if incomplete_contexts:
        raise ValueError(f"V10 evidence ownership/text is incomplete: {sorted(set(incomplete_contexts))}")
    return {
        "case_count": len(cases),
        "capture_error_count": capture_errors,
        "external_evaluation_count": len(payload.get("external_evaluations") or []),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-artifact", required=True, type=Path)
    parser.add_argument("--timestamp", help="UTC artifact timestamp; defaults to now")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = _resolve(str(args.input_artifact))
    if not source.exists():
        raise SystemExit(f"V10 source artifact not found: {source}")
    payload = read_json(source)
    if not isinstance(payload, dict):
        raise SystemExit("V10 source artifact must be a JSON object")
    capture = _validate_capture(payload)
    source_hash = sha256_file(source)
    interchange = build_interchange(
        payload,
        {"clusters": []},
        source_artifact=_source_label(source),
        source_sha256=source_hash,
    )
    eligibility = build_eligibility_matrix(interchange)
    timestamp = args.timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = args.output_root if args.output_root.is_absolute() else WORKSPACE / args.output_root
    interchange_path = output_root / f"ragas-v10-interchange-{timestamp}.json"
    eligibility_path = output_root / f"ragas-v10-eligibility-{timestamp}.json"
    preflight_path = output_root / f"ragas-v10-preflight-{timestamp}.json"

    ragas_summary = eligibility["summary"]["ragas"]
    preflight = {
        "schema_version": "sundae-ragas-v10-preflight-1",
        "timestamp": timestamp,
        "source_artifact": _source_label(source),
        "source_sha256": source_hash,
        "capture": capture,
        "interchange_sha256": None,
        "case_count": interchange["case_count"],
        "reference_count": sum(case["reference_answer"] is not None for case in interchange["cases"]),
        "context_count": sum(bool(case["retrieval_context_ordered"]) for case in interchange["cases"]),
        "ragas_eligibility_summary": ragas_summary,
        "inference_used": False,
        "production_rag_executed": False,
        "retrieval_executed": False,
        "generation_executed": False,
        "external_evaluator_executed": False,
    }
    _write_new(interchange_path, interchange)
    preflight["interchange_sha256"] = sha256_file(interchange_path)
    _write_new(eligibility_path, eligibility)
    _write_new(preflight_path, preflight)
    print(
        json.dumps(
            {
                "timestamp": timestamp,
                "source": str(source.resolve()),
                "source_sha256": source_hash,
                "interchange": str(interchange_path.resolve()),
                "eligibility": str(eligibility_path.resolve()),
                "preflight": str(preflight_path.resolve()),
                "case_count": interchange["case_count"],
                "reference_count": preflight["reference_count"],
                "context_count": preflight["context_count"],
                "ragas_eligibility_summary": ragas_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
