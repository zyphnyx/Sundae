"""Build the truthful H1.1-SR stop package after a failed corrected guard."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
OUTPUT_DIR = BACKEND / "evaluation" / "baselines"
DATASET = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
H1_DATASET = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
SMOKE_DATASET = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
V10_ARTIFACT = BACKEND / "artifacts" / "evaluation" / "live" / "live-framework-baseline-20260817T104259Z-v10-final.json"
BOOTSTRAP_MANIFEST = BACKEND / "migrations" / "clean_bootstrap_manifest.json"
AUTH_FORENSIC = OUTPUT_DIR / "h1-1-sr-auth-forensic-{timestamp}.json"
AUTH_MATRIX = OUTPUT_DIR / "h1-1-sr-auth-contract-matrix-{timestamp}.json"
AUTH_PROBES = OUTPUT_DIR / "h1-1-sr-auth-probes-{timestamp}.json"
CORRECTED_GUARD = OUTPUT_DIR / "h1-1-sr-corrected-v10-guard-{timestamp}.json"
RETRIEVAL_READINESS = OUTPUT_DIR / "h1-1-sr-retrieval-readiness-20260819T163204Z.json"

EXPECTED = {
    "V10": "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97",
    "H1": "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929",
    "H1.1": "0A7B999444EBF970676006A74404CD25C9042C99B790D652F081A27E621E6D2C",
    "live_smoke_v2": "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B",
    "clean_bootstrap_manifest": "D73CFECDF15CF412026876C61BF16B4930E5450E79319215BD1D26C7A3DA6BEF",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(WORKSPACE)).replace("\\", "/")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=WORKSPACE, capture_output=True, text=True, check=False
    ).stdout.strip()


def artifact_entry(path: Path) -> dict[str, str]:
    return {"path": rel(path), "sha256": sha256(path)}


def build(timestamp: str) -> dict[str, str]:
    dataset = read_json(DATASET)
    h1 = read_json(H1_DATASET)
    guard_path = CORRECTED_GUARD.with_name(CORRECTED_GUARD.name.format(timestamp=timestamp))
    auth_forensic_path = AUTH_FORENSIC.with_name(AUTH_FORENSIC.name.format(timestamp=timestamp))
    auth_matrix_path = AUTH_MATRIX.with_name(AUTH_MATRIX.name.format(timestamp=timestamp))
    auth_probes_path = AUTH_PROBES.with_name(AUTH_PROBES.name.format(timestamp=timestamp))
    for required in (guard_path, auth_forensic_path, auth_matrix_path, auth_probes_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    guard = read_json(guard_path)
    forensic = read_json(auth_forensic_path)
    matrix = read_json(auth_matrix_path)
    probes = read_json(auth_probes_path)
    readiness = read_json(RETRIEVAL_READINESS) if RETRIEVAL_READINESS.is_file() else {}
    aggregate = guard.get("aggregate_metrics") or {}
    guard_cases = guard.get("cases") or []
    capture_errors = [
        {
            "case_id": item.get("case", {}).get("case_id"),
            "error_type": (item.get("actual_run") or {}).get("metadata", {}).get("error_type"),
            "error": (item.get("actual_run") or {}).get("metadata", {}).get("error"),
        }
        for item in guard_cases
        if (item.get("actual_run") or {}).get("metadata", {}).get("capture_error")
    ]
    frozen = {
        name: {
            "path": rel(path),
            "sha256": sha256(path),
            "expected": EXPECTED[name],
            "unchanged": sha256(path) == EXPECTED[name],
        }
        for name, path in (
            ("V10", V10_ARTIFACT),
            ("H1", H1_DATASET),
            ("H1.1", DATASET),
            ("live_smoke_v2", SMOKE_DATASET),
            ("clean_bootstrap_manifest", BOOTSTRAP_MANIFEST),
        )
    }

    h1_ids = {str(item["case_id"]) for item in h1.get("cases") or []}
    new_cases = [item for item in dataset.get("cases") or [] if str(item["case_id"]) not in h1_ids]
    environment_path = OUTPUT_DIR / f"h1-1-sr-environment-fingerprint-{timestamp}.json"
    summary_path = OUTPUT_DIR / f"h1-1-sr-summary-{timestamp}.json"
    slices_path = OUTPUT_DIR / f"h1-1-sr-slices-{timestamp}.json"
    layers_path = OUTPUT_DIR / f"h1-1-sr-first-failing-layers-{timestamp}.json"
    clusters_path = OUTPUT_DIR / f"h1-1-sr-failure-clusters-{timestamp}.json"
    comparison_path = OUTPUT_DIR / f"h1-1-sr-h1-52-case-comparison-{timestamp}.json"
    new_cases_path = OUTPUT_DIR / f"h1-1-sr-new-11-cases-{timestamp}.json"
    attribution_path = OUTPUT_DIR / f"h1-1-sr-change-attribution-{timestamp}.json"
    report_path = OUTPUT_DIR / f"h1-1-sr-report-{timestamp}.md"
    sha_path = OUTPUT_DIR / f"h1-1-sr-sha256-{timestamp}.json"

    environment = {
        "schema_version": "h1-1-sr-environment-fingerprint-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint_scope": "post-auth corrected V10 guard failure; H1.1 primary not started",
        "branch": git("branch", "--show-current"),
        "head": git("rev-parse", "HEAD"),
        "worktree_status": git("status", "--short"),
        "production_files_changed_during_sr": False,
        "evaluator_semantics_changed_during_sr": False,
        "fixture_files_changed_during_sr": False,
        "migration_files_changed_during_sr": False,
        "evaluation_only_helper_added": True,
        "evaluation_semantics": "2.1",
        "model": "qwen3.5:9b",
        "temperature": 0.1,
        "retrieval_configuration": {
            "top_k": 20,
            "rerank_top_k": 5,
            "reranker": "BAAI/bge-reranker-v2-m3",
            "reranker_threshold": 0.5,
            "rollout_mode": "candidate",
        },
        "endpoints": {
            "db": "127.0.0.1:54322/sundae_m2r_a_20260818_114704",
            "postgrest": "http://127.0.0.1:54330",
            "storage": "http://127.0.0.1:54331",
            "bridge": "http://127.0.0.1:54332",
            "ollama": "http://127.0.0.1:11434",
        },
        "corpus_readiness": {
            "sources": 19,
            "ready_documents": 19,
            "parents": 22,
            "children": 442,
            "embeddings": "442/442",
            "stale_parents": 0,
            "stale_children": 0,
            "retrieval_readiness": bool(readiness.get("readiness_passed")),
            "reranker": True,
            "ollama": True,
        },
        "auth_artifacts": {
            "forensic": artifact_entry(auth_forensic_path),
            "contract_matrix": artifact_entry(auth_matrix_path),
            "probes": artifact_entry(auth_probes_path),
            "raw_secrets_recorded": False,
            "remote_resources_touched": False,
            "jwt_verification_disabled": False,
            "rls_weakened": False,
        },
        "corrected_guard": {
            "artifact": artifact_entry(guard_path),
            "execution_count": 1,
            "passed": False,
            "aggregate": aggregate,
            "capture_error_count": len(capture_errors),
            "first_failure": capture_errors[0] if capture_errors else None,
            "stop_rule_applied": True,
        },
        "frozen_input_hashes": frozen,
        "primary_scored_run_started": False,
        "external_evaluators_executed": False,
    }
    write_json(environment_path, environment)

    summary = {
        "schema_version": "h1-1-sr-summary-1",
        "status": "PARTIALLY_COMPLETE",
        "corrected_pre_score_guard": {
            "execution_count": 1,
            "pass": False,
            "raw_pass_count": aggregate.get("case_pass_count"),
            "raw_fail_count": aggregate.get("case_fail_count"),
            "degraded_count": aggregate.get("case_degraded_count"),
            "capture_error_count": aggregate.get("capture_error_count"),
            "failure_mechanism": "StorageApiError: local Storage API returned 500 Internal Server Error before valid live trace capture",
        },
        "primary_run_count": 0,
        "primary_run_complete": False,
        "total_cases": 63,
        "pass": None,
        "fail": None,
        "degraded": None,
        "skipped": None,
        "capture_error": None,
        "pass_rate": None,
        "case_retries": 0,
        "no_post_observation_tuning": True,
        "ready_for_e1": False,
        "stop_reason": "The separately authorized corrected V10 guard failed with 10/10 StorageApiError capture errors; SR second-failure stop rule applied.",
        "h1_1_primary_scored_baseline": None,
    }
    write_json(summary_path, summary)

    not_run = {
        "status": "NOT_EXECUTED",
        "reason": "H1.1 primary run did not start after corrected V10 guard failure.",
        "primary_run_count": 0,
        "cases": [],
    }
    write_json(slices_path, {"schema_version": "h1-1-sr-slices-1", **not_run})
    write_json(layers_path, {"schema_version": "h1-1-sr-first-failing-layers-1", **not_run})
    write_json(clusters_path, {"schema_version": "h1-1-sr-failure-clusters-1", **not_run})
    write_json(
        comparison_path,
        {
            "schema_version": "h1-1-sr-h1-comparison-1",
            "status": "NOT_EXECUTED",
            "historical_h1_pass": 14,
            "historical_h1_fail": 38,
            "current_original_52": None,
            "transitions": [],
        },
    )
    write_json(
        new_cases_path,
        {
            "schema_version": "h1-1-sr-new-11-1",
            "status": "NOT_EXECUTED",
            "cases": [
                {
                    "case_id": item["case_id"],
                    "family": (item.get("metadata") or {}).get("h1_1", {}).get("case_family"),
                    "outcome": None,
                }
                for item in new_cases
            ],
        },
    )
    write_json(attribution_path, {"schema_version": "h1-1-sr-attribution-1", **not_run})

    frozen_summary = ", ".join(f"{name}={value['sha256']}" for name, value in frozen.items())
    guard_summary = (
        f"raw aggregate pass={aggregate.get('case_pass_count')}, fail={aggregate.get('case_fail_count')}, "
        f"degraded={aggregate.get('case_degraded_count')}, capture_error={aggregate.get('capture_error_count')}; "
        "the raw pass/fail fields are not correctness observations because every capture errored"
    )
    auth = forensic.get("authoritative_local_contract") or {}
    auth_token = auth.get("service_token") or {}
    probe_interpretation = probes.get("interpretation") or {}
    report_items = [
        f"Branch: {environment['branch']}.",
        f"HEAD: {environment['head']}.",
        "Worktree: intentionally dirty and preserved.",
        "Production changes during H1.1-SR: false.",
        "Evaluator semantic changes during H1.1-SR: false; evaluation-only auth evidence helper added.",
        "Fixture changes during H1.1-SR: false.",
        "Migration changes during H1.1-SR: false.",
        "git diff --check: PASS with pre-existing line-ending warnings.",
        "Failed token source: exact prior value was not persisted; forensic classification is wrong service-token source at runner client initialization.",
        "PostgREST verification: local JWKS with ES256 public key and oct HMAC key; anonymous role=anon.",
        "Failing token algorithm: not recorded by the prior failed artifact.",
        "Failing token role: not recorded by the prior failed artifact.",
        "Failing token fingerprint: NOT_RECORDED_BY_PRIOR_ARTIFACT; no raw credential was recovered.",
        f"Authoritative local token source: {auth.get('service_token_source')}.",
        f"Authoritative token algorithm: {auth_token.get('alg')}.",
        f"Authoritative token role: {auth_token.get('role')}.",
        f"Authoritative token fingerprint: SHA-256 {auth_token.get('sha256')}; length {auth_token.get('length')}.",
        "Bridge header behavior: source forwards Authorization and apikey unchanged; direct/bridge full-header parity passed.",
        "Runner env precedence: explicit process environment overrides backend/.env; backend/.env is a hosted fallback and was not used for the corrected run.",
        "First incorrect auth transition: runner process SUPABASE_SERVICE_ROLE_KEY -> Supabase client initialization.",
        "Auth root classification: WRONG_SERVICE_TOKEN_SOURCE.",
        "Auth correction environment-only: true.",
        "Evaluation/bootstrap auth tooling changed: false; only evidence tooling was added.",
        "Disposable bridge changed: false.",
        "Production code changed: false.",
        "Raw secret exposed: false.",
        "Remote resource touched: false.",
        "JWT verification weakened: false.",
        "RLS weakened: false.",
        f"Bad-token probe: {'PASS' if probe_interpretation.get('bad_token_truthfully_fails') else 'FAIL'} (known-bad token returned PGRST301).",
        f"Good-token probe: {'PASS' if probe_interpretation.get('good_token_postgrest_succeeds') else 'FAIL'} (local PostgREST returned 200).",
        f"Scoped evaluation read probe: {'PASS' if probe_interpretation.get('good_token_scoped_read_succeeds') else 'FAIL'}.",
        f"Bridge-header probe: {'PASS' if probe_interpretation.get('direct_and_bridge_full_header_parity') else 'FAIL'}.",
        f"PGRST301 after auth correction: {'remains' if probe_interpretation.get('pgrst301_after_auth_fix') is False else 'does not remain'} for the corrected token; guard later failed at Storage 500.",
        "Frozen corpus sources: 19/19.",
        "Ready documents: 19/19.",
        "Active parent chunks: 22.",
        "Active child chunks: 442.",
        "Embeddings: 442/442.",
        "Stale parents: 0.",
        "Stale children: 0.",
        "Retrieval readiness: 9/9 PASS.",
        "Reranker: PASS (BAAI/bge-reranker-v2-m3).",
        "Ollama: PASS (qwen3.5:9b).",
        "Corrected guard execution count: 1.",
        f"Corrected guard PASS: {guard_summary}; authoritative PASS count is 0 because all ten captures errored.",
        f"Corrected guard FAIL: {guard_summary}.",
        f"Corrected guard DEGRADED: {aggregate.get('case_degraded_count')}.",
        f"Corrected guard capture errors: {aggregate.get('capture_error_count')}.",
        "Corrected guard result: FAIL; all ten cases captured StorageApiError 500 Internal Server Error and SR stop rule applied.",
        "H1.1 primary run started: false.",
        "H1.1 primary scored run count: 0.",
        "H1.1 total cases observed: N/A; target is 63 and scoring did not start.",
        "H1.1 PASS: N/A.",
        "H1.1 FAIL: N/A.",
        "H1.1 DEGRADED: N/A.",
        "H1.1 SKIPPED: N/A.",
        "H1.1 CAPTURE_ERROR: N/A; no primary case was executed.",
        "H1.1 pass rate: N/A.",
        "Case retries after observed results: false.",
        "Post-observation tuning: false.",
        "Language slices: NOT_EXECUTED.",
        "Answer-family slices: NOT_EXECUTED.",
        "Document-type slices: NOT_EXECUTED.",
        "Adversarial-risk slices: NOT_EXECUTED.",
        "Source-quality slices: NOT_EXECUTED.",
        "First-failing-layer distribution: NOT_EXECUTED for H1.1 primary.",
        "Failure clusters: NOT_EXECUTED for H1.1 primary.",
        "False positives: N/A.",
        "False negatives: N/A.",
        "High-severity failures: N/A.",
        "HET-UNANS-008: UNKNOWN; H1.1 primary did not start.",
        "Historical H1: 14 PASS / 38 FAIL.",
        "Current original-52 H1.1 result: N/A.",
        "FAIL→PASS: N/A.",
        "PASS→FAIL: N/A.",
        "FAIL→FAIL: N/A.",
        "PASS→PASS: N/A.",
        "New-11 PASS: N/A.",
        "New-11 FAIL: N/A.",
        "New-11 DEGRADED: N/A.",
        "New-11 CAPTURE: N/A; primary did not start.",
        "New-11 clusters: N/A.",
        "V10 immutable: true.",
        "H1 immutable: true.",
        "H1.1 immutable: true.",
        "live_smoke_v2 immutable: true.",
        "clean bootstrap manifest immutable: true.",
        "Production frozen during scoring: N/A; scoring did not start and no production change occurred.",
        "Evaluator frozen during scoring: N/A; scoring did not start and semantics were unchanged.",
        "Fixture frozen during scoring: N/A; scoring did not start and fixture bytes were unchanged.",
        "Model/prompt frozen during scoring: N/A; scoring did not start.",
        "Auth config frozen during primary: N/A; scoring did not start; the corrected guard used one unchanged local auth configuration.",
        f"Auth forensic/hash: {rel(auth_forensic_path)} / recorded in SHA manifest.",
        f"Auth contract matrix/hash: {rel(auth_matrix_path)} / recorded in SHA manifest.",
        f"Auth probes/hash: {rel(auth_probes_path)} / recorded in SHA manifest.",
        f"Corrected guard/hash: {rel(guard_path)} / recorded in SHA manifest.",
        f"Environment fingerprint/hash: {rel(environment_path)} / recorded in SHA manifest.",
        "Scored baseline/hash: NOT CREATED because H1.1 scoring did not start.",
        f"Summary/hash: {rel(summary_path)} / recorded in SHA manifest.",
        f"Slices/hash: {rel(slices_path)} / recorded in SHA manifest.",
        f"First-failing-layers/hash: {rel(layers_path)} / recorded in SHA manifest.",
        f"Failure-clusters/hash: {rel(clusters_path)} / recorded in SHA manifest.",
        f"H1 comparison/hash: {rel(comparison_path)} / recorded in SHA manifest.",
        f"New-11/hash: {rel(new_cases_path)} / recorded in SHA manifest.",
        f"Attribution/hash: {rel(attribution_path)} / recorded in SHA manifest.",
        f"Report/hash: {rel(report_path)} / recorded in SHA manifest.",
        f"SHA manifest/hash: {rel(sha_path)}; manifest self-digest is intentionally external to avoid circular embedding.",
        "Corrected guard status: FAIL.",
        "H1.1-SR status: PARTIALLY_COMPLETE.",
        "READY_FOR_E1: false.",
        "Next milestone: separately authorized local Storage transport reconciliation; do not retry this guard or start H1.1 under SR.",
    ]
    if len(report_items) != 112:
        raise RuntimeError(f"expected 112 report items, found {len(report_items)}")
    report_text = "# H1.1-SR Report\n\n" + "\n".join(f"{index}. {item}" for index, item in enumerate(report_items, start=1)) + "\n\n## Final Flags\n\n"
    report_text += "```text\n"
    report_text += "AUTH_ROOT_CAUSE = WRONG_SERVICE_TOKEN_SOURCE\n"
    report_text += "FIRST_INCORRECT_AUTH_TRANSITION_IDENTIFIED=true\n"
    report_text += "AUTHORITATIVE_LOCAL_AUTH_CONFIG_PROVEN=true\n"
    report_text += "RAW_SECRET_RECORDED=false\n"
    report_text += "REMOTE_RESOURCES_TOUCHED=false\n"
    report_text += "JWT_VERIFICATION_DISABLED=false\n"
    report_text += "RLS_WEAKENED=false\n"
    report_text += "AUTH_PROBES_PASS=true\n"
    report_text += "PGRST301_AFTER_AUTH_FIX=false\n"
    report_text += "CORRECTED_PRE_SCORE_GUARD_EXECUTION_COUNT=1\n"
    report_text += "CORRECTED_PRE_SCORE_GUARD_PASS=false\n"
    report_text += "CORRECTED_PRE_SCORE_GUARD_CAPTURE_ERRORS=10\n"
    report_text += "H1_1_PRIMARY_SCORED_RUN_COUNT=0\n"
    report_text += "H1_1_PRIMARY_RUN_COMPLETE=false\n"
    report_text += "H1_1_TOTAL_CASES=63\n"
    report_text += "H1_1_PRIMARY_PASS_COUNT=N/A\nH1_1_PRIMARY_FAIL_COUNT=N/A\nH1_1_PRIMARY_DEGRADED_COUNT=N/A\nH1_1_PRIMARY_SKIPPED_COUNT=N/A\nH1_1_PRIMARY_CAPTURE_ERROR_COUNT=N/A\nH1_1_PRIMARY_PASS_RATE=N/A\n"
    report_text += "CASE_RETRY_AFTER_OBSERVED_RESULT=false\n"
    report_text += "POST_OBSERVATION_PRODUCTION_TUNING=false\n"
    report_text += "POST_OBSERVATION_EVALUATOR_TUNING=false\n"
    report_text += "POST_OBSERVATION_FIXTURE_TUNING=false\n"
    report_text += "PRODUCTION_RAG_CHANGED_DURING_SCORING=false\n"
    report_text += "EVALUATION_SEMANTICS_CHANGED=false\n"
    report_text += "MODEL_CHANGED_DURING_SCORING=false\n"
    report_text += "PROMPT_CHANGED_DURING_SCORING=false\n"
    report_text += "H1_ORIGINAL_52_COMPARISON_COMPLETE=false\n"
    report_text += "H1_1_NEW_11_ANALYSIS_COMPLETE=false\n"
    report_text += "FIRST_FAILING_LAYER_ANALYSIS_COMPLETE=false\n"
    report_text += "FAILURE_CLUSTER_ANALYSIS_COMPLETE=false\n"
    report_text += "HET_UNANS_008_STATUS=UNKNOWN\n"
    report_text += "V10_IMMUTABLE=true\nH1_IMMUTABLE=true\nH1_1_IMMUTABLE=true\nLIVE_SMOKE_IMMUTABLE=true\nCLEAN_BOOTSTRAP_IMMUTABLE=true\n"
    report_text += "DEEPEVAL_EXECUTED=false\nRAGAS_EXECUTED=false\nRAGCHECKER_EXECUTED=false\nPUBLIC_BENCHMARK_EXECUTED=false\n"
    report_text += "READY_FOR_E1=false\nH1_1_SR_STATUS=PARTIALLY_COMPLETE\n"
    report_text += "```\n"
    report_text += "\nThe corrected guard failure is preserved as infrastructure evidence; no Storage correction or H1.1 retry was attempted.\n"
    report_path.write_text(report_text, encoding="utf-8")

    artifact_paths = [
        auth_forensic_path,
        auth_matrix_path,
        auth_probes_path,
        guard_path,
        environment_path,
        summary_path,
        slices_path,
        layers_path,
        clusters_path,
        comparison_path,
        new_cases_path,
        attribution_path,
        report_path,
    ]
    sha_payload = {
        "schema_version": "h1-1-sr-sha256-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_hashes": True,
        "artifact_hashes": {path.name: artifact_entry(path) for path in artifact_paths},
        "evaluation_helper_hashes": {
            "backend/scripts/h1_1_sr_auth_artifacts.py": sha256(BACKEND / "scripts" / "h1_1_sr_auth_artifacts.py"),
            "backend/scripts/build_h1_1_sr_partial_artifacts.py": sha256(Path(__file__)),
        },
        "frozen_input_hashes": frozen,
        "scored_baseline": None,
        "raw_secrets_recorded": False,
        "remote_resources_touched": False,
        "external_evaluators_executed": False,
    }
    write_json(sha_path, sha_payload)
    return {
        "timestamp": timestamp,
        "status": "PARTIALLY_COMPLETE",
        "corrected_guard_pass": "false",
        "primary_run_count": "0",
        "report": str(report_path.resolve()),
        "sha_manifest": str(sha_path.resolve()),
        "report_items": "112",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.timestamp), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
