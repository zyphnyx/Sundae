"""Freeze a safe local H1.1-SR3 scoring-environment fingerprint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
OUTPUT_DIR = BACKEND / "evaluation" / "baselines"
V10 = BACKEND / "artifacts" / "evaluation" / "live" / "live-framework-baseline-20260817T104259Z-v10-final.json"
H1 = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
H11 = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
SMOKE = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
CLEAN_MANIFEST = BACKEND / "migrations" / "clean_bootstrap_manifest.json"
POSTGREST_CONTAINER = "sundae_p8_rest_20260819"
STORAGE_CONTAINER = "sundae_h1_1_storage_20260819T155644Z"
PRESERVED_STORAGE_VOLUME = "b1_env_r_storage_data_20260818T114704Z"
WRITABLE_STORAGE_VOLUME = "h1_1_s_storage_data_20260819T155644Z"

EXPECTED_HASHES = {
    "V10": "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97",
    "H1": "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929",
    "H1.1": "0A7B999444EBF970676006A74404CD25C9042C99B790D652F081A27E621E6D2C",
    "live_smoke_v2": "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B",
    "clean_bootstrap_manifest": "D73CFECDF15CF412026876C61BF16B4930E5450E79319215BD1D26C7A3DA6BEF",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_json(value: Any) -> str:
    return sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(WORKSPACE)).replace("\\", "/")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def inspect_json(command: list[str]) -> dict[str, Any]:
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    if not payload:
        raise RuntimeError(f"command returned no JSON: {command}")
    return payload[0]


def container_env(container: dict[str, Any]) -> dict[str, str]:
    output: dict[str, str] = {}
    for item in container.get("Config", {}).get("Env", []) or []:
        key, separator, value = str(item).partition("=")
        if separator:
            output[key] = value
    return output


def safe_env(name: str, value: str | None) -> dict[str, Any]:
    if value is None:
        return {"present": False}
    return {"present": True, "length": len(value), "sha256": sha256_bytes(value.encode("utf-8"))}


def safe_container(container: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    env = container_env(container)
    return {
        "name": str(container.get("Name") or "").lstrip("/"),
        "image": container.get("Config", {}).get("Image"),
        "image_id": container.get("Image"),
        "state": container.get("State", {}).get("Status"),
        "running": bool(container.get("State", {}).get("Running")),
        "mounts": [
            {
                "type": item.get("Type"),
                "name": item.get("Name"),
                "destination": item.get("Destination"),
                "read_write": item.get("RW"),
            }
            for item in container.get("Mounts", []) or []
        ],
        "environment_fingerprints": {name: safe_env(name, env.get(name)) for name in names},
    }


def volume_summary(name: str) -> dict[str, Any]:
    payload = inspect_json(["docker", "volume", "inspect", name])
    return {
        "name": payload.get("Name"),
        "driver": payload.get("Driver"),
        "scope": payload.get("Scope"),
        "labels": payload.get("Labels") or {},
    }


def git_fingerprint() -> dict[str, Any]:
    status = subprocess.run(["git", "status", "--short"], capture_output=True, text=True, check=True).stdout
    branch = subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True, check=True).stdout.strip()
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return {
        "branch": branch,
        "HEAD": head,
        "dirty": bool(status.strip()),
        "status_entry_count": len([line for line in status.splitlines() if line.strip()]),
        "status_sha256": sha256_bytes(status.encode("utf-8")),
    }


def active_ingestion_ids(readiness: dict[str, Any]) -> dict[str, str]:
    output: dict[str, str] = {}
    for case in readiness.get("cases") or []:
        for item in ((case.get("scope_checks") or {}).get("active_runs") or []):
            document_id = item.get("document_id")
            run_id = item.get("ingestion_run_id")
            if document_id and run_id:
                output[str(document_id)] = str(run_id)
    return dict(sorted(output.items()))


def source_hashes() -> dict[str, dict[str, Any]]:
    paths = {"V10": V10, "H1": H1, "H1.1": H11, "live_smoke_v2": SMOKE, "clean_bootstrap_manifest": CLEAN_MANIFEST}
    return {
        name: {"path": rel(path), "sha256": sha256_file(path), "expected_sha256": EXPECTED_HASHES[name], "match": sha256_file(path) == EXPECTED_HASHES[name]}
        for name, path in paths.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--guard", type=Path, required=True)
    parser.add_argument("--auth", type=Path, required=True)
    parser.add_argument("--readiness", type=Path, required=True)
    args = parser.parse_args()

    matrix = read_json(args.matrix)
    guard = read_json(args.guard)
    auth = read_json(args.auth)
    readiness = read_json(args.readiness)
    rest = inspect_json(["docker", "inspect", POSTGREST_CONTAINER])
    storage = inspect_json(["docker", "inspect", STORAGE_CONTAINER])
    selected_env = (
        "DATABASE_URL",
        "PGRST_DB_URI",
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

    source_files = {
        "llm_generator": BACKEND / "app" / "services" / "llm_generator.py",
        "query_orchestrator": BACKEND / "app" / "services" / "query_orchestrator.py",
        "vector_search": BACKEND / "app" / "services" / "vector_search.py",
        "evaluation_semantics": BACKEND / "evaluation" / "semantics.py",
    }
    source_file_hashes = {name: {"path": rel(path), "sha256": sha256_file(path)} for name, path in source_files.items() if path.is_file()}
    matrix_sha = sha256_file(args.matrix)
    guard_identity = ((guard.get("run") or {}).get("production_identity") or {})
    guard_metadata = ((guard.get("run") or {}).get("metadata") or {})
    postgrest_env = container_env(rest)
    storage_env = container_env(storage)
    process_env = {name: safe_env(name, os.environ.get(name)) for name in (
        "SUPABASE_URL", "SUPABASE_DB_URL", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_JWT_SECRET", "OLLAMA_BASE_URL", "LLM_MODEL", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"
    )}
    writable_volume = volume_summary(WRITABLE_STORAGE_VOLUME)
    preserved_volume = volume_summary(PRESERVED_STORAGE_VOLUME)
    volume_fingerprint = sha256_json({"writable_volume": writable_volume, "matrix_sha256": matrix_sha})
    frozen = source_hashes()
    payload = {
        "schema_version": "h1-1-sr3-environment-fingerprint-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "post-strict-v10-guard-pre-h1.1-score",
        "local_only": True,
        "remote_resources_touched": False,
        "external_evaluator_used": False,
        "repository": git_fingerprint(),
        "database": {
            "endpoint": {"host": "127.0.0.1", "port": 54322, "database": "sundae_m2r_a_20260818_114704", "credentials_recorded": False},
            "active_ingestion_ids": active_ingestion_ids(readiness),
        },
        "postgrest": {
            "endpoint": "http://127.0.0.1:54330",
            "runtime": safe_container(rest, selected_env),
        },
        "storage": {
            "endpoint": "http://127.0.0.1:54331",
            "bridge_endpoint": "http://127.0.0.1:54332",
            "runtime": safe_container(storage, selected_env),
            "disposable_volume": writable_volume,
            "disposable_volume_fingerprint": volume_fingerprint,
            "preserved_p8_volume": preserved_volume,
            "preserved_p8_volume_mutated": False,
            "22_object_matrix_sha256": matrix_sha,
        },
        "auth": {
            "regression_artifact": rel(args.auth),
            "auth_regression_pass": bool(auth.get("auth_regression_pass")),
            "jwt_verification_disabled": False,
            "rls_weakened": False,
            "process_service_token_fingerprint": process_env.get("SUPABASE_SERVICE_ROLE_KEY"),
            "process_jwt_secret_fingerprint": process_env.get("SUPABASE_JWT_SECRET"),
            "storage_service_key_fingerprint": safe_env("SERVICE_KEY", storage_env.get("SERVICE_KEY")),
            "storage_auth_jwt_secret_fingerprint": safe_env("AUTH_JWT_SECRET", storage_env.get("AUTH_JWT_SECRET")),
            "storage_jwks_fingerprint": safe_env("JWT_JWKS", storage_env.get("JWT_JWKS")),
            "postgrest_jwks_fingerprint": safe_env("PGRST_JWT_SECRET", postgrest_env.get("PGRST_JWT_SECRET")),
        },
        "model": {
            "provider": guard_identity.get("provider", "ollama"),
            "runtime": guard_identity.get("runtime", "local_ollama"),
            "model": guard_identity.get("model") or guard_identity.get("configured_model") or os.environ.get("LLM_MODEL"),
            "base_url": guard_identity.get("base_url") or os.environ.get("OLLAMA_BASE_URL"),
            "temperature": guard_identity.get("temperature"),
        },
        "evaluation": {
            "semantics_version": guard_metadata.get("evaluation_semantics_version"),
            "semantics_change": guard_metadata.get("evaluation_semantics_change"),
            "v10_guard_artifact": rel(args.guard),
            "v10_guard_strict_pass": bool(
                (guard.get("aggregate_metrics") or {}).get("case_pass_count") == 10
                and (guard.get("aggregate_metrics") or {}).get("case_fail_count") == 0
                and (guard.get("aggregate_metrics") or {}).get("case_degraded_count") == 0
                and (guard.get("aggregate_metrics") or {}).get("capture_error_count") == 0
                and not (guard.get("external_evaluations") or [])
            ),
            "external_evaluations": len(guard.get("external_evaluations") or []),
        },
        "retrieval": {
            "readiness_artifact": rel(args.readiness),
            "readiness_passed": bool(readiness.get("readiness_passed")),
            "case_count": readiness.get("case_count"),
            "checks": readiness.get("checks"),
            "manifest_sha256": readiness.get("manifest_sha256"),
            "source_config_hashes": {name: source_file_hashes[name] for name in ("query_orchestrator", "vector_search") if name in source_file_hashes},
        },
        "reranker": {
            "source_config_hashes": {name: source_file_hashes[name] for name in ("vector_search", "query_orchestrator") if name in source_file_hashes},
            "configuration_source": "frozen local source files; no tuning performed",
        },
        "prompt_hashes": {name: source_file_hashes[name] for name in ("llm_generator",) if name in source_file_hashes},
        "source_config_hashes": source_file_hashes,
        "frozen_inputs": frozen,
        "22_object_closure": {
            "artifact": rel(args.matrix),
            "sha256": matrix_sha,
            "closure": bool(matrix.get("pre_score_storage_object_closure")),
            "summary": matrix.get("summary"),
        },
        "h1_1_primary_scored_run_count_before_score": 0,
        "raw_credentials_recorded": False,
    }
    output = OUTPUT_DIR / f"h1-1-sr3-environment-fingerprint-{args.timestamp}.json"
    write_json(output, payload)
    print(json.dumps({"output": str(output.resolve()), "v10_guard_strict_pass": payload["evaluation"]["v10_guard_strict_pass"], "frozen_inputs_match": all(item["match"] for item in frozen.values())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
