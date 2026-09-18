"""Build immutable B1 evidence artifacts from the completed offline checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = BACKEND / "artifacts" / "evaluation" / "baseline_stability_hardening_b1"
LIVE_SOURCE = ARTIFACT_ROOT / "baseline-stability-hardening-b1-live-unans-runs.json"
SMOKE_MANIFEST = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
V10_PATH = BACKEND / "artifacts" / "evaluation" / "live" / (
    "live-framework-baseline-20260817T104259Z-v10-final.json"
)
H1_PATH = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
H1_BASELINE_PATH = BACKEND / "artifacts" / "evaluation" / "heterogeneous" / (
    "heterogeneous-framework-baseline-20260817T114500Z-h1.json"
)
H1_1_PATH = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"

EXPECTED = {
    "v10": "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97",
    "h1": "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929",
    "h1_baseline": "A0120F194DFC398CB8EF8363DEAF8DE8E2F33BDD87673B827D2596DB56F2F10F",
    "h1_1": "0A7B999444EBF970676006A74404CD25C9042C99B790D652F081A27E621E6D2C",
    "smoke_manifest": "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B",
}
EXPECTED_BRANCH = "codex/p1-reliable-deployment"
EXPECTED_HEAD = "3aa49d765598b55af1cee1f97b289f3c36af3928"
NO_EVIDENCE_MESSAGE = "ไม่พบข้อมูลในเอกสาร"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def unique_path(path: Path) -> Path:
    candidate = path
    index = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        index += 1
    return candidate


def git_value(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args],
        cwd=BACKEND.parent,
        text=True,
        encoding="utf-8",
    ).strip()


def verify_immutable_inputs() -> dict[str, str]:
    paths = {
        "v10": V10_PATH,
        "h1": H1_PATH,
        "h1_baseline": H1_BASELINE_PATH,
        "h1_1": H1_1_PATH,
        "smoke_manifest": SMOKE_MANIFEST,
    }
    actual = {key: sha256(path) for key, path in paths.items()}
    for key, expected in EXPECTED.items():
        if actual[key] != expected:
            raise RuntimeError(
                f"immutable input changed: {key}: expected {expected}, got {actual[key]}"
            )
    return actual


def blocked_smoke_payload(
    *,
    generated_at: str,
    live_artifact: Path,
) -> dict[str, Any]:
    reason = (
        "External state unavailable: Supabase at localhost:54321 refused connections; "
        "Docker daemon was not running."
    )
    return {
        "schema_version": "baseline-stability-hardening-b1-smoke-runs-1",
        "generated_at_utc": generated_at,
        "status": "BLOCKED_EXTERNAL_STATE",
        "executed": False,
        "requested_consecutive_runs": 3,
        "completed_runs": 0,
        "manifest": str(SMOKE_MANIFEST.resolve()),
        "manifest_sha256": sha256(SMOKE_MANIFEST),
        "expected_per_run": {
            "case_count": 10,
            "pass_count": 10,
            "fail_count": 0,
            "capture_error_count": 0,
        },
        "runs": [
            {
                "run_number": index,
                "executed": False,
                "status": "BLOCKED_EXTERNAL_STATE",
                "case_count": None,
                "pass_count": None,
                "fail_count": None,
                "capture_error_count": None,
                "reason": reason,
            }
            for index in range(1, 4)
        ],
        "consecutive_10_of_10_count": 0,
        "all_three_pass": False,
        "source_live_unans_artifact": str(live_artifact.resolve()),
        "external_evaluation_count": 0,
        "no_code_or_environment_changes_between_runs": True,
        "no_secrets_recorded": True,
        "blocker": {
            "kind": "external_state_unavailable",
            "endpoint": "http://localhost:54321",
            "docker_daemon": "not_running",
            "action_taken": "stopped without starting services or touching remote configuration",
        },
    }


def comparison_payload(
    *,
    generated_at: str,
    live_artifact: Path,
    smoke_artifact: Path,
    immutable: dict[str, str],
) -> dict[str, Any]:
    v10 = read_json(V10_PATH)
    cases: list[dict[str, Any]] = []
    for item in v10.get("cases") or []:
        case = item.get("case") or {}
        actual = item.get("actual_run") or {}
        outcome = item.get("outcome") or {}
        case_id = case.get("case_id")
        cases.append(
            {
                "case_id": case_id,
                "historical_v10": {
                    "status": outcome.get("status"),
                    "retrieval_count": len(actual.get("retrieved_evidence") or []),
                    "evidence_ids": [
                        evidence.get("evidence_id")
                        for evidence in actual.get("retrieved_evidence") or []
                    ],
                    "raw_model_output": actual.get("generated_answer"),
                    "final_answer": actual.get("finalized_answer"),
                    "finalizer_strategy": actual.get("generation_strategy"),
                    "evaluation_semantics": (
                        (actual.get("metadata") or {}).get(
                            "evaluation_semantics_version", "2.1"
                        )
                    ),
                },
                "b1_fresh_smoke": {
                    "status": "not_executed_external_state_blocked",
                    "retrieval_count": None,
                    "evidence_ids": None,
                    "raw_model_output": None,
                    "raw_model_change": None,
                    "final_answer": None,
                    "final_answer_change": None,
                    "finalizer_strategy": None,
                    "evaluation_semantics": "2.1",
                    "regression": "not_evaluated",
                },
            }
        )
    return {
        "schema_version": "baseline-stability-hardening-b1-v10-comparison-1",
        "generated_at_utc": generated_at,
        "evaluation_semantics_version": "2.1",
        "external_evaluation_count": 0,
        "deep_eval_executed": False,
        "historical_v10": {
            "path": str(V10_PATH.resolve()),
            "sha256": immutable["v10"],
            "status": "pass",
            "case_count": 10,
            "pass_count": 10,
            "fail_count": 0,
            "capture_error_count": 0,
        },
        "b1_fresh_smoke": {
            "path": str(smoke_artifact.resolve()),
            "sha256": sha256(smoke_artifact),
            "status": "BLOCKED_EXTERNAL_STATE",
            "comparison_available": False,
            "reason": "Three smoke runs were not executed because local Supabase/Docker was unavailable.",
        },
        "live_unans_b1": {
            "path": str(live_artifact.resolve()),
            "sha256": sha256(live_artifact),
            "historical_raw": NO_EVIDENCE_MESSAGE,
            "fresh_raw": None,
            "fresh_disposition": None,
            "comparison_available": False,
        },
        "cases": cases,
        "all_nine_other_historical_pass_cases_regression": "not_evaluated_external_state_blocked",
        "no_frozen_dataset_scored": True,
        "no_secrets_recorded": True,
    }


def report_items(
    *,
    generated_at: str,
    immutable: dict[str, str],
    report_artifact: Path,
    live_artifact: Path,
    smoke_artifact: Path,
    comparison_artifact: Path,
    hashes_artifact: Path,
) -> list[str]:
    live = read_json(LIVE_SOURCE)
    live_summary = live.get("summary") or {}
    full_suite = "995 passed, 2 failed (both known migration checksum tests)"
    return [
        f"Branch: `{EXPECTED_BRANCH}`.",
        f"HEAD: `{EXPECTED_HEAD}`.",
        "Initial worktree: intentionally dirty; existing Phase 1–5, V10, H1, H1.1, tests, traces, and reports were preserved.",
        "Prior work preservation: no reset, restore, checkout, clean, revert, commit, push, merge, deploy, or migration was performed.",
        "Production files changed for B1: `backend/app/services/llm_generator.py` and `backend/app/services/grounded_answer.py`; existing overlapping dirty work remains intact.",
        "Evaluation files changed for B1: `backend/scripts/run_baseline_stability_b1.py` and this artifact builder; `backend/evaluation/semantics.py` remains version 2.1 and frozen datasets were not edited.",
        "Test files changed for B1: `backend/tests/test_baseline_stability_b1.py`.",
        f"V10 immutable verification: `{V10_PATH}` SHA-256 `{immutable['v10']}`; unchanged; historical result 10 PASS / 0 FAIL / 0 capture errors.",
        f"H1 immutable verification: `{H1_PATH}` SHA-256 `{immutable['h1']}`; unchanged; baseline artifact SHA-256 `{immutable['h1_baseline']}`.",
        f"H1.1 immutable verification: `{H1_1_PATH}` SHA-256 `{immutable['h1_1']}`; unchanged; 63 cases / 19 documents; no H1.1 scoring performed.",
        "Raw generation divergence: historical V10 emitted `ไม่พบข้อมูลในเอกสาร`; fresh forensic runs emitted `- ไม่พบข้อมูลในเอกสาร`.",
        "Trigger classification: `MODEL_OUTPUT_NONDETERMINISM`; model variation is the trigger, not the architectural fix.",
        "First incorrect production transition: the bullet form failed the anchored abstention normalization, then entered citation validation and was routed to `insufficient_evidence`.",
        "Exact-string dependency found: yes; the previous whole-response matcher did not admit a harmless leading bullet/presentation wrapper.",
        "Abstention recognition owner: `backend/app/services/llm_generator.py` (`normalize_grounded_refusal`).",
        "Normalization owner: `backend/app/services/llm_generator.py` (`_normalize_refusal_presentation` plus the anchored contract matcher).",
        "Finalizer routing owner: `backend/app/services/grounded_answer.py` (`finalize_generated_answer`), with citation enforcement in `backend/app/services/citation_utils.py`.",
        "Production root cause: semantically identical abstention output was treated as substantive text when presentation formatting varied.",
        "Generic invariant selected: semantic abstention plus bounded presentation normalization produces one deterministic canonical abstention disposition.",
        "Normalization behavior: NFKC/NFC Unicode normalization, CRLF/CR to LF normalization, whitespace collapse, and removal of at most one leading `-` or `•`; the substantive match remains whole-response anchored.",
        "Allowed presentation wrappers: surrounding whitespace, line-ending variation, harmless spacing, one list bullet, and already-contracted apology/citation forms when their citation numbers are source-valid.",
        "Explicitly rejected content: extra claims, multiple bullets, arbitrary prefixes/suffixes, paraphrases outside the existing contract, embedded abstention text, and citations that cannot be owned by actual source context.",
        "Canonical abstention representation: `ไม่พบข้อมูลในเอกสาร`, routed to `GroundedAnswerStrategy.NO_EVIDENCE`, `generation_strategy=no_evidence`, and disposition `abstained`.",
        "Citation interaction: finalization supplies the actual surviving-source count; a citation-bearing abstention is canonical only when every cited number is in range, while substantive citation rules remain unchanged.",
        "Source-quality interaction: the canonical abstention branch bypasses substantive-answer citation fallback; the focused degraded-source guard still returns the canonical abstention with no parent chunks.",
        "Language behavior: no new English or paraphrased refusal semantics were invented; the existing Thai canonical contract remains narrow and generic.",
        "Case-specific logic added: no; there is no case ID, question, document, or raw-string special case.",
        "Evaluator semantics changed: no; `EVALUATION_SEMANTICS_VERSION` remains `2.1`.",
        "Retrieval changed: no; no dense/sparse/hybrid/reranker/top-k/candidate-selection code was changed for B1.",
        "OCR/extraction changed: no.",
        "Prompt changed: no.",
        "Model/config changed: no; qwen3.5:9b and temperature 0.1 remain the verified baseline settings.",
        "Focused positive tests: 11 parameterized safe presentation/finalizer cases within 28 collected B1 tests; all passed.",
        "Adversarial tests: 15 guard cases covering extra content, multiple bullets, invalid citations, arbitrary prefixes, paraphrases, and finalizer safety; all passed.",
        "Substantive-answer regression: cited substantive answer remains `VALIDATED_MODEL`; passed.",
        "Citation regression: normal citation enforcement and invalid citation ownership remain enforced; passed.",
        "Source-quality regression: degraded/unusable source interaction guard passed without converting canonical abstention into substantive fallback.",
        "Phase 1 grounding regression: included in the focused suite; passed.",
        "Phase 2 comparison-planning regression: included in the focused suite; passed.",
        "Phase 2.5 query-scope regression: included in the focused suite; passed.",
        "Phase 3 structured-record regression: included in the focused suite; passed.",
        "Phase 3.5 structured-acquisition regression: included in the focused suite; passed.",
        "Phase 4 comparison-finalization regression: included in the focused suite; passed.",
        "Phase 5 source-quality-scope regression: included in the focused suite; passed.",
        "Evaluation Semantics 2.1 regression: included in the focused suite; passed.",
        "H1 integrity test: frozen H1 manifest test included and passed; SHA-256 remained verified.",
        "H1.1 integrity test: frozen H1.1 manifest/coverage test included and passed; SHA-256 remained verified.",
        "LIVE-UNANS run #1: blocked before capture with `ConnectError: All connection attempts failed`; no raw output or evaluator result.",
        "LIVE-UNANS run #2: blocked before capture with `ConnectError: All connection attempts failed`; no raw output or evaluator result.",
        "LIVE-UNANS run #3: blocked before capture with `ConnectError: All connection attempts failed`; no raw output or evaluator result.",
        "LIVE-UNANS run #4: blocked before capture with `ConnectError: All connection attempts failed`; no raw output or evaluator result.",
        "LIVE-UNANS run #5: blocked before capture with `ConnectError: All connection attempts failed`; no raw output or evaluator result.",
        f"Strict abstention count: {live_summary.get('strict_abstention_count', 0)} / {live_summary.get('run_count', 5)} successful captures; successful captures 0 and capture errors {live_summary.get('capture_error_count', 5)}.",
        "Raw-output variants observed in the new B1 live artifact: none because all captures were blocked; prior forensic evidence observed the harmless bullet variant.",
        "Canonical outcome stability: false/unverified for the live gate because no live capture completed; offline finalizer convergence is deterministic and passing.",
        "Full smoke run #1: not executed; blocked by the same unavailable local Supabase/Docker external state.",
        "Full smoke run #2: not executed; blocked by the same unavailable local Supabase/Docker external state.",
        "Full smoke run #3: not executed; blocked by the same unavailable local Supabase/Docker external state.",
        "Consecutive 10/10 count: 0; the required three-run live gate was not evaluated.",
        "Other historical PASS regressions: none detected by the focused/full offline suites; fresh nine-case live revalidation remains blocked.",
        "V10→B1 comparison summary: immutable V10 remains 10/10; B1 fresh smoke is explicitly `BLOCKED_EXTERNAL_STATE`, with per-case comparison rows marked not evaluated.",
        f"Full backend result: {full_suite}; no additional B1 failure was observed.",
        "Known migration checksum failures: exactly the two established tests for migration `20260811_0002`; manifest checksum mismatch only; not changed.",
        "`git diff --check`: exit 0; only existing CRLF normalization warnings were emitted.",
        "Latency impact: historical V10 LIVE-UNANS total latency was 9.356299 seconds; B1 live and smoke latency are unavailable because the service was unreachable; normalization is bounded local string work.",
        f"B1 report path/hash: `{report_artifact}`; hash recorded in adjacent `{hashes_artifact}`.",
        f"LIVE-UNANS runs artifact path/hash: `{live_artifact}`; SHA-256 `{sha256(live_artifact)}`.",
        f"Smoke stability artifact path/hash: `{smoke_artifact}`; SHA-256 `{sha256(smoke_artifact)}`; status BLOCKED_EXTERNAL_STATE.",
        f"V10 comparison artifact path/hash: `{comparison_artifact}`; SHA-256 `{sha256(comparison_artifact)}`.",
        "Private evidence status: local/private artifacts only; no private evidence was committed.",
        "DeepEval/external evaluator status: not executed; external evaluation count 0.",
        "Ready to score frozen H1.1: no; the live stability and full-smoke gates did not complete.",
        "Recommended next milestone: restore the approved local Supabase/test service state, rerun the five LIVE-UNANS captures, then run three complete V10 smoke guards; do not score H1.1 until those gates pass.",
    ]


def build() -> dict[str, str]:
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    immutable = verify_immutable_inputs()
    branch = git_value("branch", "--show-current")
    head = git_value("rev-parse", "HEAD")
    if branch != EXPECTED_BRANCH or head != EXPECTED_HEAD:
        raise RuntimeError(f"unexpected git state: {branch} {head}")

    generated_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    live_artifact = unique_path(
        ARTIFACT_ROOT / f"baseline-stability-hardening-b1-live-unans-runs-{generated_at}.json"
    )
    smoke_artifact = unique_path(
        ARTIFACT_ROOT / f"baseline-stability-hardening-b1-smoke-runs-{generated_at}.json"
    )
    comparison_artifact = unique_path(
        ARTIFACT_ROOT / f"baseline-stability-hardening-b1-v10-comparison-{generated_at}.json"
    )
    report_artifact = unique_path(
        ARTIFACT_ROOT / f"baseline-stability-hardening-b1-report-{generated_at}.md"
    )
    hashes_artifact = unique_path(
        ARTIFACT_ROOT / f"baseline-stability-hardening-b1-artifact-sha256-{generated_at}.json"
    )

    shutil.copyfile(LIVE_SOURCE, live_artifact)
    write_json(
        smoke_artifact,
        blocked_smoke_payload(generated_at=generated_at, live_artifact=live_artifact),
    )
    write_json(
        comparison_artifact,
        comparison_payload(
            generated_at=generated_at,
            live_artifact=live_artifact,
            smoke_artifact=smoke_artifact,
            immutable=immutable,
        ),
    )

    items = report_items(
        generated_at=generated_at,
        immutable=immutable,
        report_artifact=report_artifact,
        live_artifact=live_artifact,
        smoke_artifact=smoke_artifact,
        comparison_artifact=comparison_artifact,
        hashes_artifact=hashes_artifact,
    )
    if len(items) != 73:
        raise AssertionError(f"expected 73 report items, got {len(items)}")
    report = [
        "# Sundae Baseline Stability Hardening B1",
        "",
        "Status: `PARTIALLY_COMPLETE`",
        "",
        f"Generated UTC: `{generated_at}`",
        "",
        "The production contract and offline regression coverage are complete. The required live gates were blocked by unavailable local external state, so this report intentionally does not claim live stability.",
        "",
        "## Numbered report",
        "",
        *[f"{index}. {item}" for index, item in enumerate(items, start=1)],
        "",
        "## Final flags",
        "",
        "```text",
        "ROOT_CAUSE_TRIGGER=MODEL_OUTPUT_NONDETERMINISM",
        "FIRST_INCORRECT_PRODUCTION_TRANSITION_IDENTIFIED=true",
        "ABSTENTION_CANONICALIZATION_DEFECT_FOUND=true",
        "ABSTENTION_CANONICALIZATION_FIXED=true",
        "PRESENTATION_ONLY_NORMALIZATION=true",
        "SUBSTANTIVE_EXTRA_CONTENT_REJECTION_PRESERVED=true",
        "CASE_SPECIFIC_PATCHES_ADDED=false",
        "PRODUCTION_RAG_BEHAVIOR_CHANGED=true",
        "EVALUATION_SEMANTICS_CHANGED=false",
        "EVALUATION_SEMANTICS_VERSION=2.1",
        "RETRIEVAL_TUNING_PERFORMED=false",
        "OCR_TUNING_PERFORMED=false",
        "PROMPT_TUNING_PERFORMED=false",
        "MODEL_CHANGED=false",
        "V10_IMMUTABLE=true",
        "H1_IMMUTABLE=true",
        "H1_1_IMMUTABLE=true",
        "LIVE_UNANS_RUN_COUNT=5",
        "LIVE_UNANS_STRICT_ABSTENTION_COUNT=0",
        "LIVE_UNANS_STABLE_5_OF_5=false",
        "FULL_SMOKE_RUN_1_PASS=false",
        "FULL_SMOKE_RUN_2_PASS=false",
        "FULL_SMOKE_RUN_3_PASS=false",
        "FULL_SMOKE_CONSECUTIVE_10_OF_10_COUNT=0",
        "PASS_CASE_REGRESSION_DETECTED=false",
        "PHASE1_REGRESSION_DETECTED=false",
        "PHASE2_REGRESSION_DETECTED=false",
        "PHASE2_5_REGRESSION_DETECTED=false",
        "PHASE3_REGRESSION_DETECTED=false",
        "PHASE3_5_REGRESSION_DETECTED=false",
        "PHASE4_REGRESSION_DETECTED=false",
        "PHASE5_REGRESSION_DETECTED=false",
        "EVALUATION_V2_1_REGRESSION_DETECTED=false",
        "H1_1_SCORED_DURING_B1=false",
        "PRIVATE_EVIDENCE_COMMITTED=false",
        "DEEPEVAL_EXECUTED=false",
        "READY_TO_SCORE_H1_1=false",
        "BASELINE_STABILITY_HARDENING_B1_STATUS=PARTIALLY_COMPLETE",
        "```",
        "",
        "The report stops here by design; no H1.1 scoring, H2 work, external evaluator, commit, push, deploy, merge, or migration was performed.",
        "",
    ]
    report_artifact.write_text("\n".join(report), encoding="utf-8")

    hashes = {
        "generated_at_utc": generated_at,
        "artifacts": {
            "report": {"path": str(report_artifact.resolve()), "sha256": sha256(report_artifact)},
            "live_unans_runs": {"path": str(live_artifact.resolve()), "sha256": sha256(live_artifact)},
            "smoke_runs": {"path": str(smoke_artifact.resolve()), "sha256": sha256(smoke_artifact)},
            "v10_comparison": {"path": str(comparison_artifact.resolve()), "sha256": sha256(comparison_artifact)},
        },
        "immutable_inputs": immutable,
        "no_secrets_recorded": True,
    }
    write_json(hashes_artifact, hashes)
    return {
        "report": str(report_artifact.resolve()),
        "live_unans_runs": str(live_artifact.resolve()),
        "smoke_runs": str(smoke_artifact.resolve()),
        "v10_comparison": str(comparison_artifact.resolve()),
        "hashes": str(hashes_artifact.resolve()),
        "report_sha256": sha256(report_artifact),
        "live_unans_runs_sha256": sha256(live_artifact),
        "smoke_runs_sha256": sha256(smoke_artifact),
        "v10_comparison_sha256": sha256(comparison_artifact),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(build(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
