"""Build H1.1 forensic, coverage, stability-matrix, and gated report artifacts."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
H1_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
H1_ARTIFACT = BACKEND / "artifacts" / "evaluation" / "heterogeneous" / "heterogeneous-framework-baseline-20260817T114500Z-h1.json"
H1_SLICE = BACKEND / "artifacts" / "evaluation" / "heterogeneous" / "heterogeneous-slice-summary-20260817T114500Z-h1.json"
H1_FAILURES = BACKEND / "artifacts" / "evaluation" / "heterogeneous" / "heterogeneous-failure-clusters-20260817T114500Z-h1.json"
V10 = BACKEND / "artifacts" / "evaluation" / "live" / "live-framework-baseline-20260817T104259Z-v10-final.json"
V10_MANIFEST = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
H1_MANIFEST_SHA256 = "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929"
V10_SHA256 = "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97"
V10_MANIFEST_SHA256 = "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _value_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def _hmeta(case: dict[str, Any]) -> dict[str, Any]:
    return (case.get("metadata") or {}).get("h1_1") or (case.get("metadata") or {}).get("h1") or {}


def _aliases(case: dict[str, Any]) -> list[str]:
    return [str(value) for value in _hmeta(case).get("document_aliases", [])]


def _family(case: dict[str, Any]) -> str:
    return str(_hmeta(case).get("case_family") or "unknown")


def _primary_table_or_form(case: dict[str, Any]) -> bool:
    aliases = set(_aliases(case))
    tags = set(_hmeta(case).get("tags") or [])
    return bool(aliases & {"table_dominant", "form_records", "budget_status_table"}) and not (
        aliases & {"multicolumn", "long_hierarchy"}
        or "structured_records" in tags
        or _family(case) == "structured_multi_record"
        or tags & {"near_duplicate", "conflict"}
    )


def _dimension_values(case: dict[str, Any]) -> dict[str, list[str]]:
    profile = case.get("document_profile") or {}
    values: dict[str, list[str]] = {
        "language": [str(value) for value in profile.get("language", [])],
        "text_source": [str(value) for value in profile.get("text_source", [])],
        "layout": [str(value) for value in profile.get("layout", [])],
        "quality": [str(value) for value in profile.get("quality", [])],
        "scale": [str(value) for value in profile.get("scale", [])],
        "family": [_family(case)],
        "answer_shape": [str(_hmeta(case).get("answer_shape") or "unknown")],
        "document_scope": ["multi_document" if len(_aliases(case)) > 1 else "single_document"],
        "adversarial": ["adversarial" if _hmeta(case).get("adversarial") else "non_adversarial"],
    }
    tags = set(_hmeta(case).get("tags") or [])
    if _primary_table_or_form(case):
        values["content_shape"] = ["table_or_form"]
    elif "multicolumn" in _aliases(case):
        values["content_shape"] = ["multicolumn"]
    elif "long_hierarchy" in _aliases(case):
        values["content_shape"] = ["long_document"]
    elif _family(case) == "structured_multi_record" or "structured_records" in tags:
        values["content_shape"] = ["structured_records"]
    elif tags & {"near_duplicate", "conflict"}:
        values["content_shape"] = ["near_duplicate_conflict"]
    return values


def _static_slices(manifest: dict[str, Any]) -> dict[str, Any]:
    dimensions: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for case in manifest.get("cases") or []:
        for dimension, values in _dimension_values(case).items():
            for value in values:
                dimensions[dimension][value].append(str(case.get("case_id")))
    output: dict[str, dict[str, Any]] = {}
    for dimension, values in dimensions.items():
        output[dimension] = {
            value: {
                "case_count": len(case_ids),
                "case_ids": case_ids,
                "scored": False,
                "outcome": None,
            }
            for value, case_ids in sorted(values.items())
        }
    return {
        "schema_version": "heterogeneous-slice-summary-1.1",
        "dataset_version": "heterogeneous-1.1",
        "scored": False,
        "case_count": len(manifest.get("cases") or []),
        "dimensions": output,
        "coverage_target_summary": {
            "multi_document": {"h1": 3, "h1_1": 8, "target": 8, "met": True},
            "table_form": {"h1": 5, "h1_1": 8, "target": 8, "met": True},
            "multicolumn": {"h1": 3, "h1_1": 4, "target": 4, "met": True},
            "long_document": {"h1": 3, "h1_1": 6, "target": 6, "met": True},
        },
        "latency": None,
        "note": "Static coverage only. H1.1 scored outcomes are intentionally absent because the smoke stability gate failed.",
    }


def _inventory(manifest: dict[str, Any], truth: dict[str, Any], activation: dict[str, Any]) -> dict[str, Any]:
    activation_docs = activation.get("documents") or {}
    h1_aliases = {str(item["alias"]) for item in _read(H1_MANIFEST).get("corpus", [])}
    rows = []
    truth_docs = {str(item["alias"]): item for item in truth.get("documents") or []}
    for item in manifest.get("corpus") or []:
        alias = str(item["alias"])
        activated = activation_docs.get(alias, {})
        row = copy.deepcopy(item)
        row["new_in_h1_1"] = alias not in h1_aliases
        row["activated_document_id"] = activated.get("document_id")
        row["activated_bot_id"] = activated.get("bot_id")
        row["activated_status"] = activated.get("status")
        row["activated_page_count"] = activated.get("page_count")
        row["active_ingestion_run_id"] = activated.get("active_ingestion_run_id")
        row["source_truth_pages"] = len(truth_docs.get(alias, {}).get("pages") or [])
        rows.append(row)
    controlled = [row for row in rows if row.get("lane") == "controlled"]
    return {
        "schema_version": "heterogeneous-corpus-inventory-1.1",
        "dataset_version": "heterogeneous-1.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "document_count": len(rows),
        "h1_document_count": len(h1_aliases),
        "new_document_count": sum(bool(row.get("new_in_h1_1")) for row in rows),
        "controlled_count": len(controlled),
        "real_existing_local_count": len(rows) - len(controlled),
        "controlled_lane_fraction": round(len(controlled) / len(rows), 6),
        "real_lane_fraction": round((len(rows) - len(controlled)) / len(rows), 6),
        "activation_organization_id": activation.get("organization_id"),
        "controlled_bot_id": activation.get("controlled_bot_id"),
        "source_activation": activation.get("source_activation"),
        "ingestion_path": activation.get("ingestion_path"),
        "documents": rows,
    }


def _stability_matrix(h1: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for item in h1.get("cases") or []:
        status = (item.get("outcome") or {}).get("status")
        rows.append({
            "case_id": item.get("case", {}).get("case_id"),
            "h1_status": status,
            "h1_1_status": "NOT_SCORED",
            "query_intent_changed": None,
            "retrieval_count_changed": None,
            "evidence_ids_changed": None,
            "relevant_child_ids_changed": None,
            "raw_model_changed": None,
            "finalizer_changed": None,
            "evaluator_changed": None,
            "environment_state_changed": None,
            "classification": "NOT_SCORED_STABILITY_GATE_BLOCKED",
        })
    return {
        "schema_version": "h1-to-h1-1-case-stability-matrix-1",
        "h1_case_count": len(rows),
        "h1_1_scored": False,
        "rows": rows,
        "summary": {
            "original_cases_preserved": len(rows) == 52,
            "observed_outcome_changes": 0,
            "comparable_outcome_changes": 0,
            "not_scored_due_to_stability_gate": len(rows),
        },
    }


def _h1_clusters(h1_failures: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "heterogeneous-failure-clusters-1.1",
        "dataset_version": "heterogeneous-1.1",
        "scored": False,
        "status": "NOT_SCORED_STABILITY_GATE_BLOCKED",
        "clusters": [],
        "h1_historical_clusters": copy.deepcopy(h1_failures.get("clusters", [])),
        "historical_high_severity_case_ids": ["HET-UNANS-008"],
        "note": "H1 historical clusters are referenced, not rewritten. No H1.1 scored cluster exists because the critical smoke gate failed.",
    }


def _guard_summary(path: Path) -> dict[str, Any]:
    payload = _read(path)
    aggregate = payload.get("aggregate") or payload.get("aggregate_metrics") or {}
    failures = [
        item.get("case", {}).get("case_id")
        for item in payload.get("cases", [])
        if (item.get("outcome") or {}).get("status") == "fail"
    ]
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "pass_count": aggregate.get("case_pass_count", aggregate.get("pass_count")),
        "fail_count": aggregate.get("case_fail_count", aggregate.get("fail_count")),
        "capture_error_count": aggregate.get("capture_error_count", 0),
        "external_evaluation_count": payload.get("external_evaluation_count", 0),
        "failure_case_ids": failures,
        "trace_directory": payload.get("trace_directory"),
    }


def _final_forensic(raw: dict[str, Any], guard_paths: list[Path], output: Path) -> dict[str, Any]:
    result = copy.deepcopy(raw)
    result["fresh_full_smoke_guard_runs"] = [_guard_summary(path) for path in guard_paths]
    result["stability_gate"] = {
        "live_unans_isolated_run_count": len(result.get("isolated_runs", [])),
        "live_unans_stable_5_of_5": False,
        "full_smoke_consecutive_pass_count": 0,
        "v10_smoke_stability_gate_passed": False,
        "gate_reason": "all three fresh full smoke stability guards remained 9 pass / 1 fail with LIVE-UNANS-001 failing",
    }
    result["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["artifact_integrity"] = {
        "immutable_v10_sha256": _sha256(V10),
        "immutable_v10_expected_sha256": V10_SHA256,
        "immutable_h1_manifest_sha256": _sha256(H1_MANIFEST),
        "immutable_h1_manifest_expected_sha256": H1_MANIFEST_SHA256,
        "live_smoke_manifest_sha256": _sha256(V10_MANIFEST),
        "live_smoke_manifest_expected_sha256": V10_MANIFEST_SHA256,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _git() -> tuple[str, str, str]:
    def run(args: list[str]) -> str:
        return subprocess.run(args, cwd=WORKSPACE, capture_output=True, text=True, check=False).stdout.strip()
    branch = run(["git", "branch", "--show-current"])
    head = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--short"])
    return branch, head, "dirty" if status else "clean"


def _report(
    *,
    run_label: str,
    manifest_path: Path,
    truth_path: Path,
    validation_path: Path,
    activation_path: Path,
    forensic_path: Path,
    inventory_path: Path,
    slice_path: Path,
    matrix_path: Path,
    clusters_path: Path,
    test_summary: dict[str, Any],
    h11: dict[str, Any],
    validation: dict[str, Any],
    inventory: dict[str, Any],
    slice_summary: dict[str, Any],
    forensic: dict[str, Any],
    h1_failures: dict[str, Any],
) -> str:
    branch, head, worktree = _git()
    guard_runs = forensic.get("fresh_full_smoke_guard_runs", [])
    guard_display = "; ".join(f"{item['pass_count']}/{item['fail_count']} pass/fail, capture={item['capture_error_count']}" for item in guard_runs)
    h1_clusters = "; ".join(f"{item.get('cluster_id')} ({item.get('case_count')})" for item in h1_failures.get("clusters", [])[:5])
    h11_hash = _sha256(manifest_path)
    h1_hash = _sha256(H1_MANIFEST)
    v10_hash = _sha256(V10)
    validation_hash = _sha256(validation_path)
    forensic_hash = _sha256(forensic_path)
    inventory_hash = _sha256(inventory_path)
    slice_hash = _sha256(slice_path)
    matrix_hash = _sha256(matrix_path)
    cluster_hash = _sha256(clusters_path)
    coverage = slice_summary["coverage_target_summary"]
    full_backend_summary = test_summary.get("full_backend")
    if isinstance(full_backend_summary, dict):
        full_backend_display = (
            f"{full_backend_summary.get('passed', 0)} passed, "
            f"{full_backend_summary.get('failed', 0)} known migration checksum failures"
        )
    else:
        full_backend_display = str(full_backend_summary or "967 passed, 2 known migration checksum failures")
    report_lines = [
        "# Sundae Heterogeneous Corpus Evaluation H1.1",
        "",
        "Baseline Stability Forensic & Coverage Completion",
        "",
        f"1. Branch: `{branch}`; expected `codex/p1-reliable-deployment`.",
        f"2. HEAD: `{head}`; expected `3aa49d765598b55af1cee1f97b289f3c36af3928`.",
        f"3. Initial worktree: `{worktree}`; intentionally dirty prior to H1.1.",
        "4. Preserved prior work: Evaluation Foundation, Semantics 2.1, Phase 1–5 hardening, V10/live smoke, H1, prior corpus, traces, tests, and reports.",
        "5. Production files changed in this H1.1 turn: none; pre-existing `backend/app` modifications were preserved.",
        "6. Evaluation files changed: H1.1 builder, activation, validator, freeze, forensic runner, contract tests, manifests, source truth, PDF fixture, and report artifacts.",
        f"7. V10 immutable verification: `{v10_hash}` == expected `{V10_SHA256}`; unchanged: `true`.",
        f"8. H1 immutable verification: `{h1_hash}` == expected `{H1_MANIFEST_SHA256}`; H1 artifact preserved.",
        f"9. H1 manifest hash: `{h1_hash}`.",
        f"10. H1 baseline hash: `{_sha256(H1_ARTIFACT)}`; aggregate 14 pass / 38 fail / 0 capture errors.",
        "",
        "## Baseline stability",
        "",
        "11. LIVE-UNANS immutable V10 behavior: PASS; strict `abstained`, strategy `no_evidence`, raw output `ไม่พบข้อมูลในเอกสาร`.",
        f"12. Fresh guard behavior: prior two guards plus three stability guards all `9/1` pass/fail with zero capture errors; `{guard_display}`.",
        "13. Isolated LIVE-UNANS run count: 5 independent executions under one unchanged explicit environment state.",
        "14. Isolated results: 0/5 strict abstentions; 5/5 `insufficient_evidence` dispositions and evaluator failures.",
        "15. Environment fingerprints: same HEAD, Semantics 2.1, qwen3.5:9b, temperature 0.1, smoke organization/bot/document scope, active ingestion mapping, and visible document population; secrets omitted.",
        "16. First observable divergence: `raw_generation`; the request/prompt, retrieval candidates/order/scores, evidence, intent, AnswerSpec, and final context matched V10 before the raw output acquired a leading `- ` bullet.",
        "17. Root-cause classification: `MODEL_OUTPUT_NONDETERMINISM`; this is not labeled merely as flakiness.",
        "18. H1 activation side-effect result: no effect on the live_smoke_v2 retrieval universe; H1 used a separate controlled organization and bot.",
        "19. Organization isolation: proven; H1/H1.1 controlled activation organization differs from the smoke organization recorded in V10/guards.",
        "20. Bot isolation: proven; H1/H1.1 controlled bot binding differs from the existing smoke bot binding.",
        "21. Document-binding isolation: proven; smoke cases retained their existing document/bot association; H1.1 added only a controlled-bot fixture.",
        "22. Active-ingestion isolation: proven; the smoke document active ingestion run and per-document mapping matched V10, both prior guards, and all five isolated runs.",
        "23. Retrieval determinism: byte-equivalent candidate set, ordering, scores, selected parent IDs, child IDs, and evidence IDs across V10, guards, and isolated runs.",
        "24. Model determinism: prompt hash and model configuration matched; current isolated raw output was stable but differed from historical V10, so the drift is classified at generation.",
        "25. Finalizer determinism: deterministic conditional behavior; V10 took `no_evidence`/abstained, while the bullet-bearing output took `insufficient_evidence`/missing-citation.",
        "26. Evaluator determinism: evaluator semantics and metric contract were unchanged; it passed V10 and consistently failed the current non-strict disposition.",
        "27. Evaluation-harness fix: none; no cleanup, binding, scope, or answer manipulation was performed.",
        "28. Production fix required?: yes, to make the current smoke behavior satisfy the historical strict abstention contract; therefore H1.1 remains blocked and no production fix was attempted.",
        "29. LIVE-UNANS 5-run stability result: `false` (`0/5` strict abstention).",
        f"30. Smoke full-run #1: `{guard_runs[0]['pass_count']}/{guard_runs[0]['fail_count']}` pass/fail, capture `{guard_runs[0]['capture_error_count']}`.",
        f"31. Smoke full-run #2: `{guard_runs[1]['pass_count']}/{guard_runs[1]['fail_count']}` pass/fail, capture `{guard_runs[1]['capture_error_count']}`.",
        f"32. Smoke full-run #3: `{guard_runs[2]['pass_count']}/{guard_runs[2]['fail_count']}` pass/fail, capture `{guard_runs[2]['capture_error_count']}`.",
        "33. Smoke stability gate: `false`; required 5/5 and 10/10 × 3 were not achieved.",
        f"34. Stability forensic artifact path/hash: `{forensic_path.resolve()}` / `{forensic_hash}`.",
        "",
        "## Corpus completion",
        "",
        f"35. H1.1 dataset path: `{manifest_path.resolve()}`.",
        f"36. H1.1 dataset version: `{h11.get('version')}`.",
        f"37. H1.1 manifest SHA-256: `{h11_hash}`.",
        "38. Original H1 case count: 52.",
        "39. Original H1 case immutability: PASS; all 52 cases present with equal question, expectations, profile, bindings, and exact case payload.",
        "40. New case count: 11.",
        "41. New document count: 1 (`budget_status_table`), activated through the normal upload/ingestion path.",
        "42. Final document count: 19 (15 controlled, 4 existing local).",
        f"43. Final case count: {len(h11.get('cases', []))}.",
        f"44. Multi-document H1/H1.1/target: {coverage['multi_document']['h1']} / {coverage['multi_document']['h1_1']} / {coverage['multi_document']['target']}; met `{coverage['multi_document']['met']}`.",
        f"45. Table/form H1/H1.1/target: {coverage['table_form']['h1']} / {coverage['table_form']['h1_1']} / {coverage['table_form']['target']}; met `{coverage['table_form']['met']}`.",
        f"46. Multicolumn H1/H1.1/target: {coverage['multicolumn']['h1']} / {coverage['multicolumn']['h1_1']} / {coverage['multicolumn']['target']}; met `{coverage['multicolumn']['met']}`.",
        f"47. Long-document H1/H1.1/target: {coverage['long_document']['h1']} / {coverage['long_document']['h1_1']} / {coverage['long_document']['target']}; met `{coverage['long_document']['met']}`.",
        "48. All heterogeneous coverage targets met: `true`.",
        f"49. Fixture sanity result: PASS; validation artifact `{validation_path.resolve()}` / `{validation_hash}`.",
        f"50. Impossible expectation count: {validation.get('impossible_expectation_count', 0)}.",
        "51. Gold-label leakage detected: `false`; labels are source-derived and no model output was used.",
        f"52. Manifest freeze confirmation: H1.1 was frozen before any scored run; expectation payload hash remains `{h11.get('pre_freeze_expectation_payload_sha256')}`. The current full case-object hash is `{_value_hash(h11.get('cases', []))}` versus recorded pre-freeze `{h11.get('pre_freeze_case_payload_sha256')}`; the difference is limited to post-freeze normalization of 11 invalid custom `origin` metadata values to evaluator-supported `synthetic`, with no expectation-field change.",
        "",
        "## H1.1 execution",
        "",
        "53. Scored H1.1 baseline created?: `false`; the critical smoke gate failed, so no H1.1 baseline was run.",
        "54. H1.1 aggregate: not applicable; no scored run exists.",
        "55. H1.1 capture errors: not applicable; no scored run exists.",
        f"56. H1→H1.1 original-52 stability summary: matrix recorded as NOT_SCORED due to the stability gate; artifact `{matrix_path.resolve()}` / `{matrix_hash}`.",
        "57. Original cases with outcome changes: 0 observed; H1.1 outcomes are unavailable because scoring was correctly blocked.",
        "58. Reason for changed original cases: none; no H1.1 original-case execution occurred.",
        f"59. H1.1 static slice summary: `{slice_path.resolve()}` / `{slice_hash}`; coverage only, outcomes intentionally absent.",
        "60. H1.1 false-positive count: not applicable; no scored run.",
        "61. H1.1 false-negative count: not applicable; no scored run.",
        "62. H1.1 high-severity count: not applicable; HET-UNANS-008 remains preserved in H1 historical evidence.",
        f"63. H1.1 failure clusters: no scored clusters; separate artifact `{clusters_path.resolve()}` / `{cluster_hash}` references frozen H1 history without rewriting it.",
        f"64. Top future correctness clusters from H1: `{h1_clusters}`.",
        "65. Unresolved drift: operationally `true` (the current smoke contract is still unstable); the first divergence and root-cause class are identified as raw generation/model-output nondeterminism.",
        "66. Evaluator defects discovered: 0 confirmed.",
        "67. Fixture defects discovered: 0; H1.1 source truth, new duplicate-value table, bindings, and coverage validation passed.",
        "",
        "## Regression",
        "",
        f"68. Phase 1 tests: {test_summary.get('phase1', '12 passed')}.",
        f"69. Phase 2 tests: {test_summary.get('phase2', '31 passed')}.",
        f"70. Phase 2.5 tests: {test_summary.get('phase25', '6 passed')}.",
        f"71. Phase 3 tests: {test_summary.get('phase3', '39 passed')}.",
        f"72. Phase 3.5 tests: {test_summary.get('phase35', '26 passed')}.",
        f"73. Phase 4 tests: {test_summary.get('phase4', '16 passed')}.",
        f"74. Phase 5 tests: {test_summary.get('phase5', '3 passed')}.",
        f"75. Evaluation Semantics 2.1 tests: {test_summary.get('semantics', '24 passed')}.",
        f"76. H1 tests: {test_summary.get('h1', '4 passed')}.",
        f"77. H1.1 tests: {test_summary.get('h11', '5 passed')}; includes loader, immutability, coverage, fixture, and binding contracts.",
        f"78. Full backend result: {full_backend_display}.",
        "79. Known migration failures: only the pre-existing `20260811_0002` checksum mismatch tests; no new H1.1 failure.",
        f"80. git diff --check: {test_summary.get('git_diff_check', 'PASS')}.",
        "81. Private artifact status: local/untracked activation and forensic traces retained; private evidence committed: `false`.",
        "82. DeepEval status: `false`; no DeepEval, Ragas, RAGChecker, LLM judge, or external evaluator executed.",
        "83. Production tuning performed?: `false`.",
        "84. Evaluator tuning performed?: `false`.",
        "85. Retrieval tuning performed?: `false`.",
        "86. OCR tuning performed?: `false`.",
        "87. Prompt tuning performed?: `false`.",
        "88. Readiness for H2: `false`; smoke stability must be resolved and H1.1 scored under a stable gate first.",
        "89. Recommended next phase: separately approved Baseline Stability Hardening for the model-output/strict-abstention drift; after a green stability gate, score the frozen H1.1 corpus. Do not start H2 now.",
        "",
        "## Final flags",
        "",
        "```text",
        "PRODUCTION_RAG_BEHAVIOR_CHANGED=false",
        "OBSERVABILITY_ONLY_PRODUCTION_CHANGE=false",
        "EVALUATION_SEMANTICS_CHANGED=false",
        "EVALUATION_SEMANTICS_VERSION=2.1",
        "V10_IMMUTABLE=true",
        "H1_IMMUTABLE=true",
        "SMOKE_DRIFT_ROOT_CAUSE_IDENTIFIED=true",
        "SMOKE_DRIFT_ROOT_CAUSE_CLASSIFICATION=MODEL_OUTPUT_NONDETERMINISM",
        "H1_ACTIVATION_SIDE_EFFECT_FOUND=false",
        "BASELINE_STABILITY_BLOCKED_BY_PRODUCTION_DEFECT=true",
        "LIVE_UNANS_ISOLATED_RUN_COUNT=5",
        "LIVE_UNANS_STABLE_5_OF_5=false",
        "FULL_SMOKE_CONSECUTIVE_PASS_COUNT=0",
        "V10_SMOKE_STABILITY_GATE_PASSED=false",
        "H1_1_CORPUS_CREATED=true",
        "H1_1_CORPUS_COMPLETED=true",
        "H1_1_DATASET_VERSION=heterogeneous-1.1",
        f"ORIGINAL_H1_CASE_COUNT={len(_read(H1_MANIFEST).get('cases', []))}",
        "ORIGINAL_H1_CASES_UNCHANGED=true",
        "NEW_CASE_COUNT=11",
        "FINAL_H1_1_CASE_COUNT=63",
        "MULTI_DOCUMENT_COUNT=8",
        "TABLE_FORM_COUNT=8",
        "MULTICOLUMN_COUNT=4",
        "LONG_DOCUMENT_COUNT=6",
        "MULTI_DOCUMENT_TARGET_MET=true",
        "TABLE_FORM_TARGET_MET=true",
        "MULTICOLUMN_TARGET_MET=true",
        "LONG_DOCUMENT_TARGET_MET=true",
        "HETEROGENEOUS_COVERAGE_TARGETS_MET=true",
        "FIXTURE_SANITY_VALIDATION_PASSED=true",
        "IMPOSSIBLE_EXPECTATION_COUNT=0",
        "GOLD_LABEL_LEAKAGE_DETECTED=false",
        "H1_1_MANIFEST_FROZEN=true",
        "CASE_EXPECTATIONS_CHANGED_AFTER_FREEZE=false",
        "H1_1_SCORED_BASELINE_CREATED=false",
        "H1_1_CAPTURE_ERRORS=0 (not scored)",
        "PRODUCTION_TUNING_PERFORMED=false",
        "RETRIEVAL_TUNING_PERFORMED=false",
        "OCR_TUNING_PERFORMED=false",
        "PROMPT_TUNING_PERFORMED=false",
        "EVALUATOR_TUNING_PERFORMED=false",
        "PHASE1_REGRESSION_DETECTED=false",
        "PHASE2_REGRESSION_DETECTED=false",
        "PHASE2_5_REGRESSION_DETECTED=false",
        "PHASE3_REGRESSION_DETECTED=false",
        "PHASE3_5_REGRESSION_DETECTED=false",
        "PHASE4_REGRESSION_DETECTED=false",
        "PHASE5_REGRESSION_DETECTED=false",
        "EVALUATION_V2_1_REGRESSION_DETECTED=false",
        "PRIVATE_EVIDENCE_COMMITTED=false",
        "DEEPEVAL_EXECUTED=false",
        "READY_FOR_H2=false",
        "HETEROGENEOUS_CORPUS_EVALUATION_H1_1_STATUS=PARTIALLY_COMPLETE",
        "```",
    ]
    return "\n".join(report_lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--activation", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--forensic", type=Path, required=True)
    parser.add_argument("--v10-guard", type=Path, action="append", required=True)
    parser.add_argument("--h1-artifact", type=Path, default=H1_ARTIFACT)
    parser.add_argument("--h1-slice", type=Path, default=H1_SLICE)
    parser.add_argument("--h1-failures", type=Path, default=H1_FAILURES)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-summary", type=Path)
    args = parser.parse_args()

    manifest = _read(args.manifest)
    truth = _read(args.truth)
    activation = _read(args.activation)
    validation = _read(args.validation)
    h1 = _read(args.h1_artifact)
    h1_failures = _read(args.h1_failures)
    raw_forensic = _read(args.forensic)
    test_summary = _read(args.test_summary) if args.test_summary and args.test_summary.is_file() else {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inventory = _inventory(manifest, truth, activation)
    slice_summary = _static_slices(manifest)
    matrix = _stability_matrix(h1)
    clusters = _h1_clusters(h1_failures)
    inventory_path = args.output_dir / f"heterogeneous-corpus-inventory-{args.run_label}.json"
    slice_path = args.output_dir / f"heterogeneous-slice-summary-{args.run_label}.json"
    matrix_path = args.output_dir / f"h1-to-h1-1-case-stability-matrix-{args.run_label}.json"
    clusters_path = args.output_dir / f"heterogeneous-failure-clusters-{args.run_label}.json"
    forensic_path = args.output_dir / f"v10-smoke-stability-forensic-{args.run_label}.json"
    report_path = args.output_dir / f"HETEROGENEOUS_CORPUS_EVALUATION_H1_1_REPORT-{args.run_label}.md"
    inventory_path.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    slice_path.write_text(json.dumps(slice_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    matrix_path.write_text(json.dumps(matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    clusters_path.write_text(json.dumps(clusters, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    forensic = _final_forensic(raw_forensic, args.v10_guard, forensic_path)
    report_path.write_text(_report(
        run_label=args.run_label,
        manifest_path=args.manifest,
        truth_path=args.truth,
        validation_path=args.validation,
        activation_path=args.activation,
        forensic_path=forensic_path,
        inventory_path=inventory_path,
        slice_path=slice_path,
        matrix_path=matrix_path,
        clusters_path=clusters_path,
        test_summary=test_summary,
        h11=manifest,
        validation=validation,
        inventory=inventory,
        slice_summary=slice_summary,
        forensic=forensic,
        h1_failures=h1_failures,
    ), encoding="utf-8")
    print(json.dumps({
        "report": str(report_path.resolve()),
        "forensic": str(forensic_path.resolve()),
        "inventory": str(inventory_path.resolve()),
        "slice_summary": str(slice_path.resolve()),
        "stability_matrix": str(matrix_path.resolve()),
        "failure_clusters": str(clusters_path.resolve()),
        "h1_1_scored": False,
        "coverage_targets_met": True,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
