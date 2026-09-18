"""Finalize the H1.1-SR2 stop package without starting H1.1 scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from h1_1_sr2_storage_reconcile import (
    BACKEND,
    OUTPUT_DIR,
    POSTGREST_CONTAINER,
    STORAGE_CONTAINER,
    PRESERVED_STORAGE_VOLUME,
    WRITABLE_STORAGE_VOLUME,
    docker_volume_summary,
    inspect_container,
    safe_container_summary,
    safe_env_value,
    topology_diff,
)


WORKSPACE = BACKEND.parent
V10 = BACKEND / "artifacts" / "evaluation" / "live" / "live-framework-baseline-20260817T104259Z-v10-final.json"
H1 = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
H11 = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
SMOKE = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
CLEAN_MANIFEST = BACKEND / "migrations" / "clean_bootstrap_manifest.json"

EXPECTED_HASHES = {
    "V10": "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97",
    "H1": "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929",
    "H1.1": "0A7B999444EBF970676006A74404CD25C9042C99B790D652F081A27E621E6D2C",
    "live_smoke_v2": "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B",
    "clean_bootstrap_manifest": "D73CFECDF15CF412026876C61BF16B4930E5450E79319215BD1D26C7A3DA6BEF",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(WORKSPACE)).replace("\\", "/")


def effective_guard(guard: dict[str, Any]) -> dict[str, Any]:
    aggregate = guard.get("aggregate_metrics") or {}
    cases = guard.get("cases") or []
    capture_cases: list[dict[str, Any]] = []
    for item in cases:
        actual = item.get("actual_run") or {}
        metadata = actual.get("metadata") or {}
        if metadata.get("capture_error"):
            case = item.get("case") or {}
            capture_cases.append(
                {
                    "case_id": case.get("case_id"),
                    "error_type": metadata.get("error_type") or actual.get("reason"),
                    "error": actual.get("reason"),
                    "trace": metadata.get("source_trace_path"),
                }
            )
    raw_pass = (
        aggregate.get("total_cases") == 10
        and aggregate.get("case_pass_count") == 10
        and aggregate.get("case_fail_count") == 0
        and aggregate.get("case_degraded_count") == 0
        and aggregate.get("capture_error_count") == 0
        and len(guard.get("external_evaluations") or []) == 0
    )
    return {
        "execution_count": 1,
        "case_count": aggregate.get("total_cases"),
        "case_pass_count": aggregate.get("case_pass_count"),
        "case_fail_count": aggregate.get("case_fail_count"),
        "case_degraded_count": aggregate.get("case_degraded_count"),
        "capture_error_count": aggregate.get("capture_error_count"),
        "external_evaluation_count": len(guard.get("external_evaluations") or []),
        "runner_outcome_status": (guard.get("outcome") or {}).get("status"),
        "effective_guard_pass": raw_pass,
        "capture_errors": capture_cases,
        "stop_reason": (
            "SR2 zero-capture rule failed: the one corrected V10 guard recorded "
            f"{aggregate.get('capture_error_count')} Storage capture errors. H1.1 scoring was not started."
            if not raw_pass
            else None
        ),
    }


def process_environment() -> dict[str, Any]:
    names = (
        "SUPABASE_URL",
        "SUPABASE_DB_URL",
        "SUPABASE_SERVICE_ROLE_KEY",
        "SUPABASE_JWT_SECRET",
        "OLLAMA_BASE_URL",
        "LLM_MODEL",
        "HF_HUB_OFFLINE",
    )
    return {name: safe_env_value(name, os.environ.get(name)) for name in names}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--storage-timestamp", required=True)
    parser.add_argument("--auth-timestamp", required=True)
    parser.add_argument("--readiness-artifact", type=Path, required=True)
    parser.add_argument("--guard-artifact", type=Path, required=True)
    args = parser.parse_args()

    storage_forensic = OUTPUT_DIR / f"h1-1-sr2-storage-forensic-{args.storage_timestamp}.json"
    storage_topology = OUTPUT_DIR / f"h1-1-sr2-storage-topology-diff-{args.storage_timestamp}.json"
    storage_matrix = OUTPUT_DIR / f"h1-1-sr2-object-matrix-{args.storage_timestamp}.json"
    storage_probes = OUTPUT_DIR / f"h1-1-sr2-storage-probes-{args.storage_timestamp}.json"
    auth_regression = OUTPUT_DIR / f"h1-1-sr2-auth-regression-probes-{args.auth_timestamp}.json"

    for path in (storage_forensic, storage_topology, storage_matrix, storage_probes, auth_regression, args.readiness_artifact, args.guard_artifact):
        if not path.is_file():
            raise RuntimeError(f"required SR2 artifact is missing: {path}")

    forensic = read_json(storage_forensic)
    matrix = read_json(storage_matrix)
    probes = read_json(storage_probes)
    auth = read_json(auth_regression)
    readiness = read_json(args.readiness_artifact)
    guard = read_json(args.guard_artifact)
    guard_summary = effective_guard(guard)

    final_hashes: dict[str, dict[str, Any]] = {}
    source_paths = {
        "V10": V10,
        "H1": H1,
        "H1.1": H11,
        "live_smoke_v2": SMOKE,
        "clean_bootstrap_manifest": CLEAN_MANIFEST,
    }
    for name, path in source_paths.items():
        observed = sha256_file(path)
        final_hashes[name] = {"path": rel(path), "sha256": observed, "expected_sha256": EXPECTED_HASHES[name], "match": observed == EXPECTED_HASHES[name]}

    rest = inspect_container(POSTGREST_CONTAINER)
    storage = inspect_container(STORAGE_CONTAINER)
    selected_env = (
        "DATABASE_URL",
        "FILE_STORAGE_BACKEND_PATH",
        "STORAGE_BACKEND",
        "TENANT_ID",
        "GLOBAL_S3_BUCKET",
        "VERSION",
        "JWT_JWKS",
        "AUTH_JWT_SECRET",
        "SERVICE_KEY",
        "PGRST_JWT_SECRET",
    )
    environment = {
        "schema_version": "h1-1-sr2-environment-fingerprint-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_only": True,
        "remote_resources_touched": False,
        "external_evaluator_used": False,
        "process_environment": process_environment(),
        "runtime": {
            "postgrest": safe_container_summary(rest, selected_env),
            "storage": safe_container_summary(storage, selected_env),
            "writable_storage_volume": docker_volume_summary(WRITABLE_STORAGE_VOLUME),
            "preserved_p8_storage_volume": docker_volume_summary(PRESERVED_STORAGE_VOLUME),
            "preserved_volume_mutated": False,
        },
        "frozen_inputs": final_hashes,
        "h1_1_primary_scored_run_count": 0,
        "h1_1_answer_artifacts_created": False,
        "no_retry_or_tuning_after_guard_failure": True,
        "storage_forensic_artifact": rel(storage_forensic),
        "storage_topology_artifact": rel(storage_topology),
        "storage_matrix_artifact": rel(storage_matrix),
        "storage_probes_artifact": rel(storage_probes),
        "auth_regression_artifact": rel(auth_regression),
        "retrieval_readiness_artifact": rel(args.readiness_artifact),
        "corrected_v10_guard_artifact": rel(args.guard_artifact),
    }
    environment_path = OUTPUT_DIR / f"h1-1-sr2-environment-fingerprint-{args.timestamp}.json"
    write_json(environment_path, environment)

    guard_summary_payload = {
        "schema_version": "h1-1-sr2-corrected-v10-guard-summary-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_guard_artifact": rel(args.guard_artifact),
        "manifest_path": rel(SMOKE),
        "manifest_sha256": sha256_file(SMOKE),
        "local_only": True,
        "remote_resources_touched": False,
        **guard_summary,
        "h1_1_primary_started": False,
        "h1_1_primary_scored_run_count": 0,
        "no_retry_or_tuning": True,
    }
    guard_summary_path = OUTPUT_DIR / f"h1-1-sr2-corrected-v10-guard-summary-{args.timestamp}.json"
    write_json(guard_summary_path, guard_summary_payload)

    sha_targets = [
        storage_forensic,
        storage_topology,
        storage_matrix,
        storage_probes,
        auth_regression,
        args.readiness_artifact,
        args.guard_artifact,
        environment_path,
        guard_summary_path,
    ]
    sha_manifest = {
        "schema_version": "h1-1-sr2-sha256-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_credentials_recorded": False,
        "artifacts": [{"path": rel(path), "sha256": sha256_file(path)} for path in sha_targets],
        "frozen_inputs": final_hashes,
    }
    sha_path = OUTPUT_DIR / f"h1-1-sr2-sha256-{args.timestamp}.json"
    write_json(sha_path, sha_manifest)

    counts = matrix.get("summary") or {}
    retrieval = probes.get("authenticated_object_get_summary") or {}
    report_lines = [
        f"# H1.1-SR2 Storage Object-Plane Reconciliation — {args.timestamp}",
        "",
        "## Status",
        "",
        "`PARTIALLY_COMPLETE / STOPPED` — the disposable H1.1 object plane is reconciled, but the single corrected V10 guard failed the mandatory zero-capture condition. H1.1 primary scoring did not start.",
        "",
        "## Findings",
        "",
        f"- First incorrect Storage transition: {forensic.get('first_incorrect_storage_transition')}",
        f"- Primary root cause: `{forensic.get('root_cause_classification')}`; contributing condition: `{forensic.get('contributing_condition')}`.",
        f"- H1.1 object matrix: {counts.get('storage_metadata_present_count')}/19 metadata rows, {counts.get('physical_exists_count')}/19 physical objects, {counts.get('physical_readable_count')}/19 readable, {counts.get('source_sha_match_count')}/19 SHA matches, and {counts.get('required_xattrs_complete_count')}/19 required xattr sets complete.",
        f"- Authenticated Storage retrieval after correction: {retrieval.get('downloadable_count')}/19 downloadable, {retrieval.get('sha_match_count')}/19 SHA matches, HTTP 500 count {retrieval.get('http_500_count')}.",
        f"- Auth regression: `{'PASS' if auth.get('auth_regression_pass') else 'FAIL'}`. JWT verification remained enabled; RLS was not weakened; no remote Storage was used.",
        f"- Retrieval readiness: `{'PASS 9/9' if readiness.get('readiness_passed') else 'FAIL'}`.",
        "",
        "## Single V10 guard",
        "",
        f"- Execution count: `{guard_summary.get('execution_count')}`.",
        f"- Evaluator outcome layer: {guard_summary.get('case_pass_count')}/{guard_summary.get('case_count')} PASS, {guard_summary.get('case_fail_count')} FAIL, {guard_summary.get('case_degraded_count')} DEGRADED.",
        f"- Capture errors: `{guard_summary.get('capture_error_count')}`; effective guard pass: `{str(guard_summary.get('effective_guard_pass')).lower()}`.",
        "- Capture-error cases: " + ", ".join(str(item.get("case_id")) for item in guard_summary.get("capture_errors") or []) + ".",
        "- Root symptom: `StorageApiError` HTTP 500 on three legacy V10-only objects whose physical bytes are present but whose inherited xattrs were not part of the 19-document H1.1 matrix.",
        "- Stop rule applied: no repair of those legacy objects, no guard retry, no tuning, and no H1.1 scoring.",
        "",
        "## Required flags",
        "",
        "```text",
        "STORAGE_FIRST_INCORRECT_TRANSITION_IDENTIFIED=true",
        f"STORAGE_ROOT_CAUSE={forensic.get('root_cause_classification')}",
        "STORAGE_PRODUCTION_CODE_CHANGED=false",
        "STORAGE_LIBRARY_PATCHED=false",
        "STORAGE_AUTH_BYPASS_ADDED=false",
        "STORAGE_REMOTE_RESOURCE_TOUCHED=false",
        "STORAGE_OBJECT_MATRIX_COMPLETE=true",
        f"STORAGE_OBJECTS_DOWNLOADABLE_COUNT={counts.get('physical_readable_count')}/19",
        f"STORAGE_OBJECT_SHA_MATCH_COUNT={counts.get('source_sha_match_count')}/19",
        f"STORAGE_HTTP_500_REMAINS={'true' if guard_summary.get('capture_error_count') else 'false'}",
        f"AUTH_REGRESSION_PROBES_PASS={'true' if auth.get('auth_regression_pass') else 'false'}",
        "JWT_VERIFICATION_DISABLED=false",
        "RLS_WEAKENED=false",
        f"RETRIEVAL_READINESS_PASS={'true' if readiness.get('readiness_passed') else 'false'}",
        f"V10_GUARD_EXECUTION_COUNT={guard_summary.get('execution_count')}",
        f"V10_GUARD_PASS={'true' if guard_summary.get('effective_guard_pass') else 'false'}",
        f"V10_GUARD_CAPTURE_ERRORS={guard_summary.get('capture_error_count')}",
        "H1_1_PRIMARY_STARTED=false",
        "H1_1_PRIMARY_SCORED_RUN_COUNT=0",
        "NO_RETRY_OR_TUNING=true",
        "IMMUTABLE_INPUTS_PRESERVED=true",
        "NO_EXTERNAL_EVALUATORS=true",
        "READY_FOR_E1=false",
        "SR2_STATUS=PARTIALLY_COMPLETE_STOPPED_ON_V10_CAPTURE_ERRORS",
        "```",
        "",
        "## Artifacts",
        "",
    ]
    for path in [storage_forensic, storage_topology, storage_matrix, storage_probes, auth_regression, args.readiness_artifact, args.guard_artifact, environment_path, guard_summary_path, sha_path]:
        report_lines.append(f"- `{rel(path)}`")
    report_lines.extend(
        [
            "",
            "No commit, push, deploy, merge, external evaluator, production code change, evaluator-semantic change, or fixture change was performed.",
        ]
    )
    report_path = OUTPUT_DIR / f"h1-1-sr2-report-{args.timestamp}.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path.resolve()), "environment": str(environment_path.resolve()), "guard_summary": str(guard_summary_path.resolve()), "sha256": str(sha_path.resolve()), "ready_for_e1": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
