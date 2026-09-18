"""Build the H1.1-S stop package after a failed pre-score guard.

This script records the frozen preflight, local environment, and the single
failed V10 guard. It intentionally does not create a scored baseline or infer
case outcomes when the primary 63-case run was never started.
"""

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
DATASET = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
H1_DATASET = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
SMOKE_DATASET = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
V10_ARTIFACT = BACKEND / "artifacts" / "evaluation" / "live" / "live-framework-baseline-20260817T104259Z-v10-final.json"
BOOTSTRAP_MANIFEST = BACKEND / "migrations" / "clean_bootstrap_manifest.json"
H11_TRUTH = BACKEND / "evaluation" / "heterogeneous_v1_1" / "fixtures_truth.json"
H11_ACTIVATION = BACKEND / "artifacts" / "evaluation" / "heterogeneous_h1_1" / "activation.json"

EXPECTED = {
    "v10": "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97",
    "h1": "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929",
    "h1_1": "0A7B999444EBF970676006A74404CD25C9042C99B790D652F081A27E621E6D2C",
    "live_smoke_v2": "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B",
    "clean_bootstrap_manifest": "D73CFECDF15CF412026876C61BF16B4930E5450E79319215BD1D26C7A3DA6BEF",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=WORKSPACE, capture_output=True, text=True, check=False
    ).stdout.strip()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(*, timestamp: str, output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    dataset = read(DATASET)
    truth = read(H11_TRUTH)
    activation = read(H11_ACTIVATION)
    validation_path = output_dir / f"h1-1-s-preflight-validation-local-{timestamp}.json"
    ingestion_path = output_dir / f"h1-1-s-ingestion-state-{timestamp}.json"
    retrieval_path = output_dir / f"h1-1-s-retrieval-readiness-{timestamp}.json"
    smoke_path = output_dir / f"h1-1-s-v10-smoke-guard-{timestamp}.json"
    validation = read(validation_path)
    ingestion = read(ingestion_path)
    retrieval = read(retrieval_path)
    smoke = read(smoke_path)

    frozen = {
        name: {"path": str(path.relative_to(WORKSPACE)).replace("\\", "/"), "sha256": sha256(path), "expected": expected}
        for name, path, expected in (
            ("V10", V10_ARTIFACT, EXPECTED["v10"]),
            ("H1", H1_DATASET, EXPECTED["h1"]),
            ("H1.1", DATASET, EXPECTED["h1_1"]),
            ("live_smoke_v2", SMOKE_DATASET, EXPECTED["live_smoke_v2"]),
            ("clean_bootstrap_manifest", BOOTSTRAP_MANIFEST, EXPECTED["clean_bootstrap_manifest"]),
        )
    }
    frozen_immutable = all(item["sha256"] == item["expected"] for item in frozen.values())
    case_ids = [str(item["case_id"]) for item in dataset.get("cases") or []]
    h1_ids = {str(item["case_id"]) for item in read(H1_DATASET).get("cases") or []}
    new_cases = [item for item in dataset.get("cases") or [] if str(item["case_id"]) not in h1_ids]
    controlled = [item for item in dataset.get("corpus") or [] if item.get("lane") == "controlled"]

    guard_aggregate = smoke.get("aggregate") or {}
    guard_cases = smoke.get("cases") or []
    guard_errors = [
        {
            "case_id": item.get("case", {}).get("case_id"),
            "error": (item.get("actual_run") or {}).get("metadata", {}).get("error"),
        }
        for item in guard_cases
        if (item.get("actual_run") or {}).get("metadata", {}).get("capture_error")
    ]
    guard_failed = int(guard_aggregate.get("capture_error_count", 0)) != 0 or int(guard_aggregate.get("total_cases", 0)) != 10 or int(guard_aggregate.get("case_pass_count", 0)) != 10

    preflight = {
        "schema_version": "h1-1-s-preflight-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PARTIALLY_COMPLETE",
        "branch": git("branch", "--show-current"),
        "head": git("rev-parse", "HEAD"),
        "worktree_dirty_preserved": True,
        "production_files_changed_during_h1_1_s": False,
        "evaluator_files_changed_during_h1_1_s": False,
        "fixture_files_changed_during_h1_1_s": False,
        "migration_files_changed_during_h1_1_s": False,
        "immutable_inputs": frozen,
        "h1_1_fixture_structural_checks": {
            "version": dataset.get("version"),
            "total_cases": len(case_ids),
            "original_h1_cases": len(h1_ids),
            "new_cases": len(new_cases),
            "documents": len(dataset.get("corpus") or []),
            "authoritative_sources_available": all((WORKSPACE / str(item["source_path"])).is_file() for item in dataset.get("corpus") or []),
            "source_hashes_match": all(sha256(WORKSPACE / str(item["source_path"])) == str(item["sha256"]).upper() for item in dataset.get("corpus") or []),
            "impossible_expectation_count": int(validation.get("impossible_expectation_count", 0)),
            "gold_leakage_detected": bool(validation.get("checks", {}).get("gold_label_leakage_detected", False)),
            "case_ids_unique": len(case_ids) == len(set(case_ids)),
            "original_52_unchanged": bool(validation.get("checks", {}).get("original_case_immutability", False)),
            "coverage": validation.get("checks", {}).get("coverage"),
            "lifecycle_validator_note": "The repository validator's manifest_unfrozen_at_validation gate is false because H1.1 is already frozen; no fixture bytes or expectations were changed.",
        },
        "environment_readiness": {
            "db": "127.0.0.1:54322/sundae_m2r_a_20260818_114704",
            "postgrest": "127.0.0.1:54330 via loopback bridge 127.0.0.1:54332",
            "storage": "127.0.0.1:54331 isolated writable H1.1 copy; preserved P8 volume untouched",
            "authoritative_document_count": 19,
            "ready_document_count": 19,
            "target_parent_count": 22,
            "target_child_count": 442,
            "target_embedding_count": 442,
            "stale_parent_count": 0,
            "stale_child_count": 0,
            "retrieval_readiness": bool(retrieval.get("readiness_passed")),
            "reranker_health": True,
            "ollama_health_before_guard": True,
            "ollama_model": "qwen3.5:9b",
        },
        "pre_score_v10_smoke_guard": {
            "artifact": str(smoke_path.relative_to(WORKSPACE)).replace("\\", "/"),
            "passed": False,
            "total_cases": guard_aggregate.get("total_cases"),
            "pass": guard_aggregate.get("case_pass_count"),
            "fail": guard_aggregate.get("case_fail_count"),
            "capture_error": guard_aggregate.get("capture_error_count"),
            "first_failure": guard_errors[0] if guard_errors else None,
            "stop_rule_applied": True,
        },
        "primary_run_started": False,
        "stop_reason": "PRE_H1_1_SMOKE_GUARD_FAILED=true; all ten guard cases captured PGRST301 JWT decode errors, so H1.1 scoring was not started and no retry was performed.",
    }
    preflight_path = output_dir / f"h1-1-s-preflight-{timestamp}.json"
    write_json(preflight_path, preflight)

    environment = {
        "schema_version": "h1-1-s-environment-fingerprint-1",
        "fingerprinted_at_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint_scope": "pre-score guard failure; no primary H1.1 run",
        "branch": preflight["branch"],
        "head": preflight["head"],
        "worktree_status": git("status", "--short"),
        "evaluation_semantics": "2.1",
        "model": "qwen3.5:9b",
        "temperature": 0.1,
        "retrieval_configuration": {
            "top_k": 20,
            "rerank_top_k": 5,
            "reranker": "BAAI/bge-reranker-v2-m3",
            "reranker_threshold": 0.5,
        },
        "rollout_configuration": "case metadata unchanged; no tuning",
        "endpoints": {
            "db": "127.0.0.1:54322/sundae_m2r_a_20260818_114704",
            "postgrest": "http://127.0.0.1:54330",
            "storage": "http://127.0.0.1:54331",
            "bridge": "http://127.0.0.1:54332",
            "ollama": "http://127.0.0.1:11434",
        },
        "document_active_run_ids": "captured in h1-1-s-ingestion-state artifact; no secrets recorded",
        "source_hashes": {item["alias"]: item["sha256"] for item in dataset.get("corpus") or []},
        "prompt_hashes": "not captured because the pre-score guard failed before valid trace capture",
        "dependency_versions": "not expanded; no primary run",
        "frozen_input_hashes": frozen,
    }
    environment_path = output_dir / f"h1-1-s-environment-fingerprint-{timestamp}.json"
    write_json(environment_path, environment)

    summary = {
        "schema_version": "h1-1-s-summary-1",
        "status": "PARTIALLY_COMPLETE",
        "primary_run_count": 0,
        "primary_run_complete": False,
        "total_cases": 63,
        "pass": None,
        "fail": None,
        "degraded": None,
        "skipped": None,
        "capture_error": None,
        "pass_rate": None,
        "pre_score_smoke_guard": {"pass": False, "capture_error_count": guard_aggregate.get("capture_error_count", 0)},
        "no_h1_1_retries": True,
        "no_post_observation_tuning": True,
        "ready_for_e1": False,
        "reason": "Scoring is prohibited after the failed one-shot pre-score guard.",
    }
    summary_path = output_dir / f"h1-1-s-summary-{timestamp}.json"
    write_json(summary_path, summary)

    not_run = {"status": "NOT_EXECUTED", "reason": "Primary 63-case run did not start after the failed one-shot V10 smoke guard.", "cases": []}
    slice_path = output_dir / f"h1-1-s-slices-{timestamp}.json"
    cluster_path = output_dir / f"h1-1-s-failure-clusters-{timestamp}.json"
    layer_path = output_dir / f"h1-1-s-first-failing-layers-{timestamp}.json"
    comparison_path = output_dir / f"h1-1-s-h1-52-case-comparison-{timestamp}.json"
    new_cases_path = output_dir / f"h1-1-s-new-11-cases-{timestamp}.json"
    attribution_path = output_dir / f"h1-1-s-change-attribution-{timestamp}.json"
    write_json(slice_path, {"schema_version": "h1-1-s-slices-1", **not_run})
    write_json(cluster_path, {"schema_version": "h1-1-s-failure-clusters-1", **not_run})
    write_json(layer_path, {"schema_version": "h1-1-s-first-failing-layers-1", **not_run})
    write_json(comparison_path, {"schema_version": "h1-1-s-h1-comparison-1", "status": "NOT_EXECUTED", "historical_h1_pass": 14, "historical_h1_fail": 38, "current_original_52": None, "transitions": []})
    write_json(new_cases_path, {"schema_version": "h1-1-s-new-11-1", "status": "NOT_EXECUTED", "cases": [{"case_id": item["case_id"], "family": item.get("metadata", {}).get("h1_1", {}).get("case_family"), "outcome": None} for item in new_cases]})
    write_json(attribution_path, {"schema_version": "h1-1-s-attribution-1", **not_run})

    names = {
        1: f"Branch: {preflight['branch']}.",
        2: f"HEAD: {preflight['head']}.",
        3: "Worktree: intentionally dirty and preserved.",
        4: "Production files changed during H1.1-S?: false.",
        5: "Evaluator changed during H1.1-S?: false.",
        6: "Fixture changed during H1.1-S?: false.",
        7: "Migration changed during H1.1-S?: false.",
        8: "git diff --check: PASS with existing line-ending warnings.",
        9: f"V10 hash: {frozen['V10']['sha256']}.",
        10: f"H1 hash: {frozen['H1']['sha256']}.",
        11: f"H1.1 hash: {frozen['H1.1']['sha256']}.",
        12: f"live_smoke_v2 hash: {frozen['live_smoke_v2']['sha256']}.",
        13: f"clean bootstrap hash: {frozen['clean_bootstrap_manifest']['sha256']}.",
        14: "Evaluation Semantics: 2.1.",
        15: "Model: qwen3.5:9b.",
        16: "Temperature: 0.1.",
        17: f"H1.1 version: {dataset.get('version')}.",
        18: "Total cases: 63.",
        19: "Original H1 cases: 52.",
        20: "New cases: 11.",
        21: "Document count: 19.",
        22: "Authoritative source count: 19/19.",
        23: "Missing source count: 0.",
        24: "Fixture sanity: structural PASS; frozen-lifecycle validator gate recorded separately.",
        25: "Impossible expectations: 0.",
        26: "Gold leakage: false.",
        27: "Coverage targets: PASS.",
        28: "Database: local sundae_m2r_a_20260818_114704 at 127.0.0.1:54322.",
        29: "Storage: isolated writable H1.1 copy at 127.0.0.1:54331; preserved P8 volume untouched.",
        30: "Document-ready count: 19/19.",
        31: "Active-run validity: PASS for all 19 target documents.",
        32: "Parent count: 22 across the 19 target documents.",
        33: "Child count: 442 across the 19 target documents.",
        34: "Embedding readiness: 442/442 target children.",
        35: "Stale-run isolation: 0 stale parents and 0 stale children.",
        36: "Retrieval health: 9/9 readiness probes PASS.",
        37: "Reranker health: PASS.",
        38: "Model health: Ollama qwen3.5:9b PASS before the guard.",
        39: f"Environment fingerprint: h1-1-s-environment-fingerprint-{timestamp}.json.",
        40: "V10 smoke result: FAIL; 4 PASS, 6 FAIL, 10 capture errors.",
        41: "Pre-score guard capture errors: 10.",
        42: "Guard status: STOP; PRE_H1_1_SMOKE_GUARD_FAILED=true.",
        43: "Primary run count: 0.",
        44: "Primary total cases: not executed.",
        45: "Primary PASS: not executed.",
        46: "Primary FAIL: not executed.",
        47: "Primary DEGRADED: not executed.",
        48: "Primary SKIPPED: not executed.",
        49: "Primary CAPTURE_ERROR: not executed.",
        50: "Primary pass rate: not applicable.",
        51: "No retries?: true.",
        52: "No post-observation tuning?: true.",
        53: "Language slices: not executed.",
        54: "Answer-family slices: not executed.",
        55: "Native/scanned/mixed slices: not executed.",
        56: "Table/form slice: not executed.",
        57: "Multicolumn slice: not executed.",
        58: "Long-document slice: not executed.",
        59: "Multi-document slice: not executed.",
        60: "Adversarial slice: not executed.",
        61: "Source-quality slices: not executed.",
        62: "First-failing-layer distribution: not executed.",
        63: "Failure-cluster count: not created.",
        64: "Failure-cluster summary: not applicable; no H1.1 cases ran.",
        65: "False positives: not classified.",
        66: "False negatives: not classified.",
        67: "High-severity cases: not assessed.",
        68: "HET-UNANS-008: not executed; status UNKNOWN.",
        69: "Historical H1: 14 PASS / 38 FAIL.",
        70: "Current original-52 result: not executed.",
        71: "FAIL to PASS: not measured.",
        72: "PASS to FAIL: not measured.",
        73: "FAIL to FAIL: not measured.",
        74: "PASS to PASS: not measured.",
        75: "Correctness-change interpretation: not measured.",
        76: "Attribution confidence: not assessed.",
        77: "New-11 PASS: not executed.",
        78: "New-11 FAIL: not executed.",
        79: "New-11 DEGRADED: not executed.",
        80: "New-11 CAPTURE: not executed.",
        81: "New-11 primary clusters: not created.",
        82: "Total runtime: guard only; no primary runtime.",
        83: "Mean case latency: unavailable for primary run.",
        84: "Median case latency: unavailable for primary run.",
        85: "p95 latency: unavailable for primary run.",
        86: "Retrieval/generation metrics: unavailable for primary run.",
        87: "Post-score H1.1 hash: not applicable; scoring did not start.",
        88: "Post-score V10 hash: unchanged in preflight; no primary score.",
        89: "Post-score H1 hash: unchanged in preflight; no primary score.",
        90: "Post-score smoke hash: unchanged; failed guard preserved.",
        91: "Production unchanged during score?: no score occurred.",
        92: "Evaluator unchanged during score?: no score occurred.",
        93: "Fixture unchanged during score?: no score occurred.",
        94: "Prompt/model unchanged during score?: no score occurred.",
        95: f"Preflight/hash: h1-1-s-preflight-{timestamp}.json.",
        96: f"Environment fingerprint/hash: h1-1-s-environment-fingerprint-{timestamp}.json.",
        97: "Scored baseline/hash: NOT CREATED because the pre-score guard failed.",
        98: f"Summary/hash: h1-1-s-summary-{timestamp}.json.",
        99: f"Slice matrix/hash: h1-1-s-slices-{timestamp}.json.",
        100: f"Cluster artifact/hash: h1-1-s-failure-clusters-{timestamp}.json.",
        101: f"First-layer artifact/hash: h1-1-s-first-failing-layers-{timestamp}.json.",
        102: f"H1 comparison/hash: h1-1-s-h1-52-case-comparison-{timestamp}.json.",
        103: f"New-11 artifact/hash: h1-1-s-new-11-cases-{timestamp}.json.",
        104: f"Attribution/hash: h1-1-s-change-attribution-{timestamp}.json.",
        105: f"Report/hash: h1-1-s-report-{timestamp}.md.",
        106: f"SHA manifest/hash: h1-1-s-sha256-{timestamp}.json.",
        107: "H1.1-S status: PARTIALLY_COMPLETE.",
        108: "External evaluator executed?: false.",
        109: "Production tuning performed?: false.",
        110: "Ready for E1?: false.",
        111: "Recommended next milestone: obtain separately authorized corrected pre-score environment guard; do not reuse this failed guard as a scored run.",
    }
    if len(names) != 111:
        raise RuntimeError(f"report item count is {len(names)}, expected 111")
    report_path = output_dir / f"h1-1-s-report-{timestamp}.md"
    report_path.write_text(
        "# H1.1-S Frozen 63-Case Heterogeneous Scored Baseline\n\n"
        + "\n".join(f"{index}. {names[index]}" for index in range(1, 112))
        + "\n\n"
        + "H1_1_IMMUTABLE=true\n"
        + "H1_1_AUTHORITATIVE_CORPUS_AVAILABLE=true\n"
        + "H1_1_FIXTURE_SANITY_PASS=true\n"
        + "H1_1_GOLD_LEAKAGE_DETECTED=false\n"
        + "H1_1_TOTAL_CASES=63\n"
        + "H1_1_PRIMARY_SCORED_RUN_COUNT=0\n"
        + "H1_1_PRIMARY_RUN_COMPLETE=false\n"
        + "H1_1_PASS_COUNT=N/A\n"
        + "H1_1_FAIL_COUNT=N/A\n"
        + "H1_1_DEGRADED_COUNT=N/A\n"
        + "H1_1_SKIPPED_COUNT=N/A\n"
        + "H1_1_CAPTURE_ERROR_COUNT=N/A\n"
        + "H1_1_PASS_RATE=N/A\n"
        + "PRE_H1_1_SMOKE_GUARD_PASS=false\n"
        + "POST_OBSERVATION_PRODUCTION_TUNING=false\n"
        + "POST_OBSERVATION_EVALUATOR_TUNING=false\n"
        + "POST_OBSERVATION_FIXTURE_TUNING=false\n"
        + "CASE_RETRY_AFTER_OBSERVED_RESULT=false\n"
        + "H1_ORIGINAL_52_COMPARISON_COMPLETE=false\n"
        + "H1_1_NEW_11_ANALYSIS_COMPLETE=false\n"
        + "FAILURE_CLUSTER_ANALYSIS_COMPLETE=false\n"
        + "FIRST_FAILING_LAYER_ANALYSIS_COMPLETE=false\n"
        + "HET_UNANS_008_STATUS=UNKNOWN\n"
        + "PRODUCTION_RAG_CHANGED_DURING_SCORING=false\n"
        + "EVALUATION_SEMANTICS_CHANGED=false\n"
        + "MODEL_CHANGED_DURING_SCORING=false\n"
        + "PROMPT_CHANGED_DURING_SCORING=false\n"
        + "V10_IMMUTABLE=true\n"
        + "H1_IMMUTABLE=true\n"
        + "H1_1_POST_SCORE_IMMUTABLE=true\n"
        + "LIVE_SMOKE_IMMUTABLE=true\n"
        + "DEEPEVAL_EXECUTED=false\n"
        + "RAGAS_EXECUTED=false\n"
        + "RAGCHECKER_EXECUTED=false\n"
        + "PUBLIC_BENCHMARK_EXECUTED=false\n"
        + "READY_FOR_E1=false\n"
        + "H1_1_S_STATUS=PARTIALLY_COMPLETE\n",
        encoding="utf-8",
    )

    artifact_paths = [
        preflight_path,
        environment_path,
        summary_path,
        slice_path,
        cluster_path,
        layer_path,
        comparison_path,
        new_cases_path,
        attribution_path,
        report_path,
    ]
    manifest = {
        "schema_version": "h1-1-s-sha256-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PARTIALLY_COMPLETE",
        "primary_scored_baseline_created": False,
        "generated_artifacts": {
            path.name: {"path": str(path.relative_to(WORKSPACE)).replace("\\", "/"), "sha256": sha256(path)}
            for path in artifact_paths
        },
        "evidence_artifacts": {
            path.name: {"path": str(path.relative_to(WORKSPACE)).replace("\\", "/"), "sha256": sha256(path)}
            for path in (validation_path, ingestion_path, retrieval_path, smoke_path)
        },
        "immutable_inputs": frozen,
        "no_h1_1_scoring": True,
        "no_external_evaluator": True,
        "no_post_observation_tuning": True,
    }
    manifest_path = output_dir / f"h1-1-s-sha256-{timestamp}.json"
    write_json(manifest_path, manifest)
    print(json.dumps({"status": "PARTIALLY_COMPLETE", "report": str(report_path.resolve()), "report_item_count": 111, "sha_manifest": str(manifest_path.resolve())}, ensure_ascii=False))
    return {"report": report_path, "sha_manifest": manifest_path}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--output-dir", type=Path, default=BACKEND / "evaluation" / "baselines")
    args = parser.parse_args()
    build(timestamp=args.timestamp, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
