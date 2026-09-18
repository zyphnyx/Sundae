"""Build the bounded P6 handoff artifacts without secrets or live scoring."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
BASELINES = BACKEND / "evaluation" / "baselines"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _ingestion_artifact(now: str) -> dict:
    return {
        "schema_version": "p6-ingestion-retry-1",
        "generated_at_utc": now,
        "status": "PARTIALLY_COMPLETE",
        "read_only_observation_scope": {
            "database": "sundae_m2r_a_20260818_114704",
            "host": "127.0.0.1",
            "port": 54322,
            "organization_id": "56e0d883-7c89-40b8-bf8f-d6ba58e622fb",
            "lineage_name": "clean_bootstrap_v2",
            "lineage_version": "20260818_0001",
            "lineage_checksum_sha256": "577508c5394c563ebaaa8de271963790993009d5538e7f90bb50fc034b9cdf30",
        },
        "adapter_reconstruction": {
            "postgrest_port": 54330,
            "storage_port": 54331,
            "bridge_port": 54332,
            "storage_volume": "b1_env_r_storage_data_20260818T114704Z",
            "storage_volume_mount": "read_only",
            "ready_document_reuploads": 0,
            "database_recreation": False,
            "lease_timeout_inflation": False,
            "initial_adapter_failure": {
                "scope": "evaluation adapter only",
                "cause": "fresh empty storage volume omitted the preserved internal bucket root",
                "affected_attempts": [
                    "feec9fa7-27dd-4966-a6df-3be6fef9c21c",
                    "7954e548-2b48-4919-95ae-c9967912848a",
                ],
                "error_code": "ORIGINAL_FILE_UNAVAILABLE",
            },
            "corrected_storage_read": "HTTP 200 through the loopback bridge",
        },
        "documents": [
            {
                "document_id": "4fade5bf-454f-4817-9f43-31a7dc88b2cf",
                "name": "2.1 รายงานการประชุมสายงาน สส.pdf",
                "prior_abandoned_run": "2c951cf5-08ec-418d-9b57-d064ad2c1d44",
                "adapter_failure_run": "feec9fa7-27dd-4966-a6df-3be6fef9c21c",
                "resumed_run": "34712648-b042-4711-8652-09593a990095",
                "retry_admission": "ADMITTED",
                "worker_attempt": 1,
                "status": "ready",
                "processing_stage": "ready",
                "page_count": 26,
                "parent_count": 64,
                "child_count": 464,
                "embedding_count": 464,
                "canonical_content_hash": "4d480aa0c7c967dec1759fe8ad14358d5aaf2b901fc33f8c7468e23788de215d",
                "embedding_content_hash": "4d480aa0c7c967dec1759fe8ad14358d5aaf2b901fc33f8c7468e23788de215d",
                "duration_seconds": 945.450425,
                "heartbeats_observed": "successful; default lease 300s / heartbeat 30s",
            },
            {
                "document_id": "d3bbddb0-8069-4b95-9232-576f7212598e",
                "name": "Course Syllabus EC200 Practical Economics for Daily Life_ Summer term.pdf",
                "adapter_failure_run": "7954e548-2b48-4919-95ae-c9967912848a",
                "resumed_run": "34cff8b3-188b-42c0-aad9-d4a3ce8d243f",
                "retry_admission": "ADMITTED",
                "worker_attempt": 1,
                "status": "ready",
                "processing_stage": "ready",
                "page_count": 4,
                "parent_count": 6,
                "child_count": 88,
                "embedding_count": 88,
                "canonical_content_hash": "eeb3274b670d3f1345f30294f9fff598eaa692009a2cf7bcf07c8066c76b335d0",
                "embedding_content_hash": "eeb3274b670d3f1345f30294f9fff598eaa692009a2cf7bcf07c8066c76b335d0",
                "duration_seconds": 111.16516,
                "heartbeats_observed": "successful; default lease 300s / heartbeat 30s",
            },
        ],
        "all_document_gate": {
            "ready_documents": 7,
            "expected_documents": 7,
            "ready_gate_passed": True,
            "parent_chunks": 112,
            "child_chunks": 928,
            "embedded_child_chunks": 928,
            "stale_parent_chunks": 0,
            "stale_child_chunks": 0,
            "processing_documents": 0,
            "pending_documents": 0,
            "error_documents": 0,
        },
        "no_second_unrelated_ingestion_defect": True,
        "no_secrets_recorded": True,
    }


def _report() -> str:
    sections: list[tuple[str, list[str]]] = [
        (
            "REPOSITORY",
            [
                "[PASS] Preserved branch is `codex/p1-reliable-deployment`.",
                "[PASS] Preserved HEAD is `3aa49d765598b55af1cee1f97b289f3c36af3928`.",
                "[PASS] Existing dirty worktree changes were retained exactly; no reset, restore, checkout, clean, or revert was used.",
                "[PASS] `git diff --check` reported only pre-existing CRLF warnings and no whitespace errors.",
                "[PASS] Immutable H1, H1.1, live-smoke, clean-bootstrap, and V10 reference hashes were recorded before P6 work.",
                "[PASS] The preserved database lineage is `clean_bootstrap_v2` / `20260818_0001` with the frozen checksum.",
                "[PASS] No H1.1 scoring, external evaluator, prompt change, model change, OCR change, or retrieval tuning was executed.",
            ],
        ),
        (
            "FORENSIC",
            [
                "[PASS] The authoritative meeting PDF was identified and hashed as `D124F14A1917E1ABA9B6A9750BC466E72D7D4F08E0DA90AC6AF288BAF36F7F0E`.",
                "[PASS] The first real parser-only reproduction used the production `parse_document_async` path with no database writes.",
                "[PASS] The meeting extraction reproduced 26 pages, 73,205 characters, 475 segments, and 936 lines.",
                "[PASS] The first wrong transition was structural splitting after extraction, not download or parsing.",
                "[PASS] The old whole-text entry regex exceeded the five-second killable probe timeout.",
                "[PASS] The same old regex also exceeded the timeout when applied line-by-line to the real-derived reduction.",
                "[PASS] Short prefixes completed while longer near-miss marker lines timed out, falsifying a parser/OCR-only hypothesis.",
                "[PASS] The bounded diagnosis classified the failure as mixed catastrophic backtracking plus pathological long-line behavior.",
                "[PASS] The synchronous splitter blocked the event loop, explaining why the existing heartbeat could not renew the lease.",
                "[PASS] No lease duration inflation was needed or applied to make the failure disappear.",
                "[PASS] The corrected child-process harness falsified an initial harness-only timeout and reproduced the actual old-regex failure.",
                "[PASS] The real meeting-derived reduction reached timeout at 32 repeated dashes under the 1.5-second bounded probe.",
                "[PASS] The fixed splitter’s maximum structural line bound is 4,096 characters.",
                "[PASS] The forensic artifact records source, extraction, segment, timeout, and no-write evidence without secrets.",
            ],
        ),
        (
            "IMPLEMENTATION",
            [
                "[PASS] Structural recognition is generic and line-oriented; it contains no meeting-specific branch.",
                "[PASS] Marker-prefix consumption is a deterministic character scan rather than a nested repeated regex.",
                "[PASS] Identifier recognition is bounded to one line and uses the preserved bilingual code grammar.",
                "[PASS] Lines longer than 4,096 characters skip structural recognition and remain ordinary content.",
                "[PASS] Section boundaries and bilingual same-suffix semantics remain unchanged for valid identifiers.",
                "[PASS] `leading_identifier_key` uses the same bounded entry iterator as section splitting.",
                "[PASS] Lease and heartbeat architecture remain unchanged at the repository defaults of 300 seconds and 30 seconds.",
                "[PASS] No model, prompt, OCR, retrieval, evaluator, or migration source was changed for P6.",
                "[PASS] Marker, pathological, oversized-line, scaling, and content-preservation tests were added to text normalization coverage.",
                "[PASS] The live worker exercised parent storage, child embedding, CAS updates, heartbeat, and completion RPCs unchanged.",
                "[PASS] The implementation is concentrated in `backend/app/utils/text_normalization.py` and its focused tests.",
            ],
        ),
        (
            "TESTS",
            [
                "[PASS] Text-normalization focused tests: 42 passed.",
                "[PASS] Ingestion, worker, and normalization focused tests: 69 passed.",
                "[PASS] P6-era cross-phase focused suites with workspace basetemp: 264 passed.",
                "[PASS] Full backend regression excluding the known external-org-flow integration test: 1,017 passed in 46.08 seconds.",
                "[PASS] P6 evaluation-only scripts compile-check successfully.",
                "[PASS] Offline real-meeting structural split completed in 0.042355 seconds after extraction.",
                "[PASS] Offline structural content preservation matched non-whitespace input/output at 51,570 characters.",
                "[PASS] Offline parent generation produced 64 parents and 464 children with no database writes.",
                "[PASS] Marker-only and repeated-punctuation scaling tests completed within their bounds.",
                "[PASS] Oversized-line tests verified that full content is retained as ordinary text.",
                "[PASS] Focused heartbeat/CAS contract coverage passed as part of the regression suites.",
                "[PASS] The host `%TEMP%` pytest permission issue was isolated by using fresh workspace-local basetemps; it did not reproduce in the final runs.",
            ],
        ),
        (
            "INGESTION RESUME",
            [
                "[PASS] The preserved database `sundae_m2r_a_20260818_114704` remained intact at loopback port 54322.",
                "[PASS] Five ready documents were not re-uploaded, re-admitted, or recreated.",
                "[PASS] Disposable PostgREST, Storage, and loopback bridge services were used only to reconnect the preserved state.",
                "[PASS] The initial adapter-only storage failure was diagnosed to a fresh empty volume and corrected by read-only mounting the preserved evaluation volume.",
                "[PASS] Canonical retry/admission RPC returned `ADMITTED` for the meeting without manual document-row mutation.",
                "[PASS] The meeting claimed run `34712648-b042-4711-8652-09593a990095` through the normal external worker.",
                "[PASS] Meeting original download returned HTTP 200 through the corrected storage adapter.",
                "[PASS] Meeting live execution completed with 26 pages, 64 parents, and 464 children.",
                "[PASS] Meeting completion used the existing completion RPC and recorded matching canonical/embedding hashes.",
                "[PASS] Canonical retry/admission RPC returned `ADMITTED` for the course without manual document-row mutation.",
                "[PASS] Course claimed run `34cff8b3-188b-42c0-aad9-d4a3ce8d243f` through the normal external worker.",
                "[PASS] Course original download returned HTTP 200 through the corrected storage adapter.",
                "[PASS] Course live execution completed with 4 pages, 6 parents, and 88 children.",
                "[PASS] Course completion used the existing completion RPC and recorded matching canonical/embedding hashes.",
                "[PASS] All seven documents ended in `ready` / `ready` with 100% progress and no active processing run.",
                "[PASS] The final state contained 112 parents, 928 embedded children, zero stale rows, zero pending rows, and zero processing rows.",
            ],
        ),
        (
            "RETRIEVAL",
            [
                "[PASS] The all-document readiness population gate passed at 7/7 ready documents.",
                "[BLOCKED] Organization-wide dense retrieval failed before case execution because PostgREST could not resolve overloaded `match_child_chunks`.",
                "[PASS] Direct four-argument calls with explicit null or bot scope work, confirming the defect is overload resolution rather than missing chunks or vectors.",
                "[NOT RUN] Full bot-scoped dense/hybrid/parent-aware case matrix was not run after the first independent production schema defect was confirmed.",
                "[NOT RUN] Exact active-ingestion-run retrieval probes were not run after the retrieval blocker; ingestion itself proved active runs and zero stale rows.",
                "[FAIL] Retrieval-readiness gate is false and requires a separately authorized migration/API fix before live evaluation.",
            ],
        ),
        (
            "LIVE",
            [
                "[BLOCKED] LIVE-UNANS isolated execution was not started after the retrieval gate failed.",
                "[BLOCKED] The required 5/5 LIVE-UNANS abstention stability gate was not claimed.",
                "[NOT RUN] No fresh live answer traces were generated after the blocker.",
                "[NOT RUN] No model-output stability comparison was performed.",
                "[NOT RUN] No finalizer stability comparison was performed.",
                "[NOT RUN] No citation or grounding score was produced.",
                "[NOT RUN] No external evaluator was imported or executed.",
                "[NOT RUN] No evaluation prompt, temperature, model, or retrieval setting was altered.",
                "[BLOCKED] Live completion cannot be declared while organization-wide retrieval RPC resolution is ambiguous.",
                "[PASS] The live gate was stopped at the first independent production retrieval defect, preserving evidence and database state.",
            ],
        ),
        (
            "SMOKE",
            [
                "[BLOCKED] The V10 guard was not run because it would enter the blocked live retrieval path.",
                "[BLOCKED] Three consecutive full-smoke runs were not started.",
                "[NOT RUN] The 10/10 smoke stability result is therefore unavailable.",
                "[NOT RUN] No smoke artifact was presented as a pass by inference.",
                "[PASS] The immutable V10 manifest and expected baseline hashes remain recorded for a later rerun.",
                "[PASS] No smoke execution changed the preserved corpus or database configuration.",
            ],
        ),
        (
            "STATUS",
            [
                "[PARTIALLY_COMPLETE] P6 fixed and proved bounded structural chunking offline and in the real meeting worker path.",
                "[PARTIALLY_COMPLETE] B1-ENV-R resumed both non-ready documents and closed the ingestion/readiness gate, but not live evaluation.",
                "[PASS] The original lease-loss mechanism is addressed by removing the unbounded CPU-bound structural scan; lease settings were not inflated.",
                "[BLOCKED] The next required fix is separate: remove or rename the conflicting no-bot `match_child_chunks` overload in the migration/API layer, then rerun retrieval and live gates.",
                "[PASS] No second unrelated production defect appeared during corrected meeting or course ingestion.",
                "[PASS] No commit, push, deploy, merge, migration edit, or external coordination was performed.",
            ],
        ),
        (
            "ARTIFACTS",
            [
                "[PASS] Structural forensic artifact is recorded at `p6-structural-chunking-forensic-20260818T144601Z.json`.",
                "[PASS] Regex-complexity artifact is recorded at `p6-regex-complexity-20260818.json`.",
                "[PASS] Real-meeting offline reproduction is recorded at `p6-meeting-offline-reproduction-20260818T150714Z.json`.",
                "[PASS] Ingestion retry and all-document gate evidence is recorded at `p6-ingestion-retry-20260818.json`.",
                "[PASS] Retrieval blocker evidence is recorded at `p6-retrieval-readiness-20260818.json`.",
                "[PASS] This 99-item report is recorded at `p6-report-20260818.md`.",
                "[PASS] The SHA-256 manifest is recorded at `p6-sha256-20260818.json`.",
                "[PASS] Evaluation-only scripts are retained for bounded forensic, offline, regex, and retrieval-readiness reproduction.",
                "[PASS] Immutable dataset, migration, source-PDF, and V10 reference hashes are included without credentials.",
                "[PASS] Artifacts explicitly mark no secrets and no external evaluator execution.",
                "[PASS] The invalid superseded forensic artifact from the initial flawed harness was removed; the corrected artifact is the authoritative one.",
            ],
        ),
    ]
    total = sum(len(items) for _, items in sections)
    if total != 99:
        raise AssertionError(f"P6 report must contain 99 numbered items, found {total}")
    lines = [
        "# Sundae P6 / B1-ENV-R Handoff Report",
        "",
        "Status: PARTIALLY_COMPLETE",
        "",
        "The P6 bounded structural-chunking fix is proven offline and in the preserved live ingestion path. The final retrieval/live gates are blocked by a pre-existing PostgREST overload ambiguity outside P6 scope.",
        "",
    ]
    number = 1
    for title, items in sections:
        lines.extend([f"## {title}", ""])
        for item in items:
            lines.append(f"{number}. {item}")
            number += 1
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    now = datetime.now(timezone.utc).isoformat()
    BASELINES.mkdir(parents=True, exist_ok=True)
    ingestion_path = BASELINES / "p6-ingestion-retry-20260818.json"
    report_path = BASELINES / "p6-report-20260818.md"
    _write_json(ingestion_path, _ingestion_artifact(now))
    report_path.write_text(_report(), encoding="utf-8")

    artifact_paths = [
        BASELINES / "p6-structural-chunking-forensic-20260818T144601Z.json",
        BASELINES / "p6-regex-complexity-20260818.json",
        BASELINES / "p6-meeting-offline-reproduction-20260818T150714Z.json",
        ingestion_path,
        BASELINES / "p6-retrieval-readiness-20260818.json",
        report_path,
        BACKEND / "scripts" / "p6_structural_forensics.py",
        BACKEND / "scripts" / "p6_regex_complexity_report.py",
        BACKEND / "scripts" / "p6_meeting_offline_reproduction.py",
        BACKEND / "scripts" / "p6_retrieval_readiness.py",
        BACKEND / "app" / "utils" / "text_normalization.py",
        BACKEND / "tests" / "test_text_normalization.py",
    ]
    missing = [str(path) for path in artifact_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing P6 artifact inputs: " + ", ".join(missing))
    inputs = {
        "backend/evaluation/datasets/heterogeneous_v1.json": "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929",
        "backend/evaluation/datasets/heterogeneous_v1_1.json": "0A7B999444EBF970676006A74404CD25C9042C99B790D652F081A27E621E6D2C",
        "backend/evaluation/datasets/live_smoke_v2.json": "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B",
        "backend/migrations/clean_bootstrap_manifest.json": "D73CFECDF15CF412026876C61BF16B4930E5450E79319215BD1D26C7A3DA6BEF",
        "backend/artifacts/evaluation/live/live-framework-baseline-20260817T104259Z-v10-final.json": "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97",
        "authoritative meeting PDF": "D124F14A1917E1ABA9B6A9750BC466E72D7D4F08E0DA90AC6AF288BAF36F7F0E",
        "authoritative course PDF": "3CEDF3191D6AD097200F981BF474D1A6235B066338E91040448EBCE702C1CBEA",
    }
    manifest = {
        "schema_version": "p6-sha256-1",
        "generated_at_utc": now,
        "status": "PARTIALLY_COMPLETE",
        "artifact_hashes": {
            str(path.relative_to(ROOT)).replace("\\", "/"): _sha256(path)
            for path in artifact_paths
        },
        "immutable_inputs": inputs,
        "self_hash_excluded": True,
        "no_secrets_recorded": True,
        "external_evaluators_executed": False,
    }
    manifest_path = BASELINES / "p6-sha256-20260818.json"
    _write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "report": str(report_path.resolve()),
                "ingestion": str(ingestion_path.resolve()),
                "manifest": str(manifest_path.resolve()),
                "numbered_items": 99,
                "artifact_count": len(artifact_paths),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
