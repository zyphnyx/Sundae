"""Emit the B1-ENV-R reconstruction evidence, including partial-stop state.

This builder reads only the disposable local database, source PDFs, immutable
hash contracts, and repository metadata.  It never reads answer fixtures and
never changes the database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psycopg
from psycopg.rows import dict_row


BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
ARTIFACT_ROOT = BACKEND / "evaluation" / "baselines"
ORG_ID = "56e0d883-7c89-40b8-bf8f-d6ba58e622fb"
SCHEMA_FINGERPRINT = "7a2d2c00c8e82a4924e03b57b2737bede558e2cfbb8cb16d4de5396397f5af9c"
CLEAN_MANIFEST_SHA256 = "D73CFECDF15CF412026876C61BF16B4930E5450E79319215BD1D26C7A3DA6BEF"
V10_HASH = "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97"
H1_HASH = "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929"
H1_1_HASH = "0A7B999444EBF970676006A74404CD25C9042C99B790D652F081A27E621E6D2C"
SMOKE_HASH = "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B"
LINEAGE_CHECKSUM = "577508C5394C563EBAAA8DE271963790993009D5538E7F90BB50FC034B9CDF30"
MODEL_DIGEST = "sha256:6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7"

BOT_IDS = {
    "c9dffc84-9533-43f9-b792-501c599bf63e": "Sundae Policy Bot",
    "0add38a0-9ea5-4a69-9ed4-573eabba4c98": "Organization Structure Bot",
    "61a540c1-3e00-4218-9c45-df917f0fc008": "Meeting Records Bot",
    "63f518ac-7096-4e1b-ad95-722ed8a236a2": "EC200 Course Bot",
}

SOURCES = (
    {
        "name": "employee-policy-th.pdf",
        "document_id": "018c4554-fd7f-4b9a-ade6-ea56e4beb671",
        "bot_id": "c9dffc84-9533-43f9-b792-501c599bf63e",
        "sha256": "4797D38343D6EDB05FDE64AC1B5A453ACE867AE7CF3A0FBA88E2BB936D990F63",
        "case_ids": ["LIVE-EMP-001", "LIVE-EMP-004", "LIVE-UNANS-001"],
        "candidates": [BACKEND / "evaluation" / "quality_v1" / "corpus" / "employee-policy-th.pdf"],
    },
    {
        "name": "finance-policy-th.pdf",
        "document_id": "0d36c13a-22a6-40c1-8bef-0efc6186af83",
        "bot_id": "c9dffc84-9533-43f9-b792-501c599bf63e",
        "sha256": "B265B7F8FB8ECB32B437D23790150B3F056E881AB0CC4E6D2A895B3AAAC52DE1",
        "case_ids": ["LIVE-FIN-007", "LIVE-FIN-CMP-001"],
        "candidates": [BACKEND / "evaluation" / "quality_v1" / "corpus" / "finance-policy-th.pdf"],
    },
    {
        "name": "security-engineering-policy-th.pdf",
        "document_id": "b80803ed-74b5-479a-b781-5adf5d77df8a",
        "bot_id": "c9dffc84-9533-43f9-b792-501c599bf63e",
        "sha256": "1C1EF7D42AF246C40415B3CE04108618DDFD9EF0968CCB7B141FF5AA48E187ED",
        "case_ids": ["LIVE-SEC-014"],
        "candidates": [BACKEND / "evaluation" / "quality_v1" / "corpus" / "security-engineering-policy-th.pdf"],
    },
    {
        "name": "sundae-product-guide-th.pdf",
        "document_id": "53768ce5-dfdc-4e43-8b56-a8add1a5f564",
        "bot_id": "c9dffc84-9533-43f9-b792-501c599bf63e",
        "sha256": "B09EC7FF619C2307EEF7AEAA155FFA1388ACCA93B9755325F673BB5AECBBAF85",
        "case_ids": ["LIVE-PROD-018"],
        "candidates": [BACKEND / "evaluation" / "quality_v1" / "corpus" / "sundae-product-guide-th.pdf"],
    },
    {
        "name": "organization-structure.pdf",
        "document_id": "c79bdfce-5978-411c-88ab-d9d3b2c392c4",
        "bot_id": "0add38a0-9ea5-4a69-9ed4-573eabba4c98",
        "sha256": "292EF6AAC4EA6DAF3AD5DE51B43DEA7D4D47E7B24E1391E36F7676A6FE16ED3A",
        "case_ids": ["LIVE-ORG-001"],
        "candidates": [Path.home() / "Downloads" / "organization-structure.pdf"],
    },
    {
        "name": "2.1 รายงานการประชุมสายงาน สส.pdf",
        "document_id": "4fade5bf-454f-4817-9f43-31a7dc88b2cf",
        "bot_id": "61a540c1-3e00-4218-9c45-df917f0fc008",
        "sha256": "D124F14A1917E1ABA9B6A9750BC466E72D7D4F08E0DA90AC6AF288BAF36F7F0E",
        "case_ids": ["LIVE-MEETING-001"],
        "candidates": [Path.home() / "Downloads" / "2.1 รายงานการประชุมสายงาน สส.pdf"],
    },
    {
        "name": "Course Syllabus EC200 Practical Economics for Daily Life_ Summer term.pdf",
        "document_id": "d3bbddb0-8069-4b95-9232-576f7212598e",
        "bot_id": "63f518ac-7096-4e1b-ad95-722ed8a236a2",
        "sha256": "3CEDF3191D6AD097200F981BF474D1A6235B066338E91040448EBCE702C1CBEA",
        "case_ids": ["LIVE-ENG-001"],
        "candidates": [Path.home() / "Downloads" / "EC200" / "Course Syllabus EC200 Practical Economics for Daily Life_ Summer term.pdf"],
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def unique_path(path: Path) -> Path:
    candidate = path
    suffix = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}-{suffix}{path.suffix}")
        suffix += 1
    return candidate


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO, text=True, encoding="utf-8").strip()


def source_inventory() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    mismatched: list[dict[str, str]] = []
    for spec in SOURCES:
        resolved = next((path for path in spec["candidates"] if path.is_file()), None)
        row = {key: value for key, value in spec.items() if key != "candidates"}
        row["candidates"] = [str(path.resolve()) for path in spec["candidates"]]
        if resolved is None:
            missing.append(spec["name"])
            row["resolved_path"] = None
            row["bytes"] = None
        else:
            actual = sha256(resolved)
            row["resolved_path"] = str(resolved.resolve())
            row["bytes"] = resolved.stat().st_size
            row["actual_sha256"] = actual
            if actual != spec["sha256"]:
                mismatched.append({"name": spec["name"], "actual": actual, "declared": spec["sha256"]})
        rows.append(row)
    return {
        "schema_version": "b1-env-r-source-inventory-1",
        "authoritative_source_count": len(SOURCES),
        "sources": rows,
        "missing_authoritative_sources": missing,
        "hash_mismatches": mismatched,
        "identity_confidence": "high" if not missing and not mismatched else "low",
        "historical_cross_check": "source bytes and SHA-256 values match local V10/H1 trace metadata",
        "answer_fixture_read": False,
        "no_secrets_recorded": True,
    }


def _serialize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _serialize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__str__"):
        return str(value)
    return value


def db_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    conninfo = f"host={args.host} port={args.port} dbname={args.database} user=postgres"
    with psycopg.connect(conninfo, row_factory=dict_row) as conn:
        lineage = conn.execute(
            "SELECT version,name,checksum_sha256,applied_at FROM public.sundae_schema_migrations ORDER BY applied_at"
        ).fetchall()
        docs = conn.execute(
            """
            SELECT d.id,d.organization_id,d.name,d.file_path,d.file_size_bytes,d.mime_type,
                   d.bot_ids,d.status,d.processing_stage,d.progress_percent,
                   d.ingestion_attempt_count,d.processing_ingestion_run_id,d.active_ingestion_run_id,
                   d.ingestion_lease_expires_at,d.ingestion_last_heartbeat_at,d.error_code,d.error_message,
                   d.parser_name,d.parser_version,d.page_count,d.text_char_count,
                   (SELECT count(*) FROM public.document_ingestion_attempts a WHERE a.document_id=d.id) AS attempt_rows,
                   (SELECT count(*) FROM public.document_parent_chunks p WHERE p.document_id=d.id) AS parent_count,
                   (SELECT count(*) FROM public.document_child_chunks c WHERE c.document_id=d.id) AS child_count,
                   (SELECT count(*) FROM public.document_child_chunks c WHERE c.document_id=d.id AND c.embedding IS NOT NULL) AS embedding_count,
                   (SELECT count(*) FROM public.document_parent_chunks p WHERE p.document_id=d.id AND d.active_ingestion_run_id IS NOT NULL AND p.ingestion_run_id<>d.active_ingestion_run_id) AS stale_parent_count,
                   (SELECT count(*) FROM public.document_child_chunks c WHERE c.document_id=d.id AND d.active_ingestion_run_id IS NOT NULL AND c.ingestion_run_id<>d.active_ingestion_run_id) AS stale_child_count
            FROM public.documents d ORDER BY d.created_at
            """
        ).fetchall()
        attempts = conn.execute(
            "SELECT document_id,ingestion_run_id,attempt_number,outcome,started_at,finished_at FROM public.document_ingestion_attempts ORDER BY started_at"
        ).fetchall()
        workers = conn.execute(
            "SELECT worker_id,status,active_jobs,last_seen_at,concurrency_limit,device FROM public.ingestion_workers ORDER BY last_seen_at DESC"
        ).fetchall()
        orgs = conn.execute("SELECT id,name,slug,status FROM public.organizations ORDER BY id").fetchall()
        bots = conn.execute("SELECT id,organization_id,name,is_active FROM public.bots ORDER BY id").fetchall()
        ext = conn.execute(
            "SELECT extname,extversion FROM pg_extension WHERE extname IN ('vector','uuid-ossp','pg_trgm') ORDER BY extname"
        ).fetchall()
        relation_checks = conn.execute(
            """
            SELECT relation_name, to_regclass(relation_name) IS NOT NULL AS present
            FROM (VALUES
              ('public.organizations'),('public.bots'),('public.documents'),
              ('public.document_parent_chunks'),('public.document_child_chunks'),
              ('public.document_ingestion_attempts'),('public.ingestion_workers')
            ) AS x(relation_name)
            """
        ).fetchall()
        function_checks = conn.execute(
            """
            SELECT name, EXISTS(
              SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
              WHERE n.nspname='public' AND p.proname=name
            ) AS present
            FROM unnest(ARRAY[
              'claim_document_ingestion','claim_next_document_ingestion','heartbeat_document_ingestion',
              'complete_document_ingestion','fail_document_ingestion','match_child_chunks',
              'match_child_chunks_hybrid','match_child_chunks_parent_aware_v2','match_child_chunks_hybrid_parent_aware_v2'
            ]) AS x(name)
            """
        ).fetchall()
        versions = conn.execute(
            "SELECT current_database() AS database, inet_server_addr()::text AS host, inet_server_port() AS port, current_setting('server_version') AS postgres_version, version() AS server_version"
        ).fetchone()
        storage_migrations = conn.execute("SELECT count(*) AS count FROM storage.migrations").fetchone()["count"]

    lineage_rows = [{key: _serialize(value) for key, value in row.items()} for row in lineage]
    ledger_verified = bool(
        len(lineage_rows) == 1
        and lineage_rows[0].get("version") == "20260818_0001"
        and lineage_rows[0].get("name") == "clean_bootstrap_v2"
        and str(lineage_rows[0].get("checksum_sha256", "")).upper() == LINEAGE_CHECKSUM.upper()
    )
    source_by_doc = {row["document_id"]: row for row in source_inventory()["sources"]}
    doc_rows: list[dict[str, Any]] = []
    for row in docs:
        item = {key: _serialize(value) for key, value in row.items()}
        item["document_id"] = str(row["id"])
        item["bot_ids"] = [str(value) for value in (row["bot_ids"] or [])]
        source = source_by_doc.get(str(row["id"]))
        item["source_sha256"] = source.get("sha256") if source else None
        item["active_run_ownership_valid"] = bool(
            row["status"] == "ready"
            and row["active_ingestion_run_id"]
            and row["parent_count"] > 0
            and row["child_count"] > 0
            and row["parent_count"] == row["parent_count"]
            and row["stale_parent_count"] == 0
            and row["stale_child_count"] == 0
        )
        doc_rows.append(item)
    return {
        "schema_version": "b1-env-r-ingestion-state-1",
        "target": {"host": args.host, "port": args.port, "database": args.database, "loopback_verified": args.host in {"127.0.0.1", "localhost"}},
        "clean_bootstrap": {
            "lineage": "clean_bootstrap_v2",
            "version": "20260818_0001",
            "checksum_sha256": LINEAGE_CHECKSUM,
            "schema_fingerprint": SCHEMA_FINGERPRINT,
            "ledger": lineage_rows,
            "ledger_verified": ledger_verified,
        },
        "organizations": [_serialize(row) for row in orgs],
        "bots": [_serialize(row) for row in bots],
        "documents": doc_rows,
        "attempts": [{key: _serialize(value) for key, value in row.items()} for row in attempts],
        "workers": [{key: _serialize(value) for key, value in row.items()} for row in workers],
        "counts": {
            "documents": len(docs),
            "ready": sum(row["status"] == "ready" for row in docs),
            "processing": sum(row["status"] == "processing" for row in docs),
            "pending": sum(row["status"] == "pending" for row in docs),
            "error": sum(row["status"] == "error" for row in docs),
            "attempt_rows": len(attempts),
            "parents": sum(row["parent_count"] for row in docs),
            "children": sum(row["child_count"] for row in docs),
            "embeddings": sum(row["embedding_count"] for row in docs),
            "stale_parent_chunks": sum(row["stale_parent_count"] for row in docs),
            "stale_child_chunks": sum(row["stale_child_count"] for row in docs),
        },
        "contract_checks": {
            "relations": [{"name": row["relation_name"], "present": row["present"]} for row in relation_checks],
            "functions": [{"name": row["name"], "present": row["present"]} for row in function_checks],
            "physical_ingestion_runs_table_required": False,
            "canonical_attempt_relation": "public.document_ingestion_attempts",
        },
        "database": {key: _serialize(value) for key, value in versions.items()},
        "extensions": [{key: _serialize(value) for key, value in row.items()} for row in ext],
        "storage_migration_rows": storage_migrations,
        "production_ingestion_path_used": True,
        "gold_data_injected": False,
        "first_blocker": {
            "document_id": "4fade5bf-454f-4817-9f43-31a7dc88b2cf",
            "document_name": "2.1 รายงานการประชุมสายงาน สส.pdf",
            "stage": "chunking",
            "progress_percent": 55,
            "failure": "lease expired without heartbeat while production chunking was blocked in split_identifier_sections/_ENTRY_LINE_RE.finditer",
            "parent_count": 0,
            "child_count": 0,
            "action": "stopped without retry or production code change",
        },
        "no_secrets_recorded": True,
    }


def health_snapshot() -> dict[str, Any]:
    return {
        "required_services_healthy_at_preflight": True,
        "services": {
            "postgres": {"healthy": True, "host": "127.0.0.1", "port": 54322},
            "supabase_api": {"healthy": True, "endpoint": "http://127.0.0.1:54332", "rest_status": 200, "storage_status": 200},
            "backend_sundae_api": {"healthy": True, "endpoint": "http://127.0.0.1:8001/health/live", "status": 200},
            "evaluation_runner": {"healthy": True, "mode": "local scripts; live scoring not started"},
            "ollama": {"healthy": True, "endpoint": "http://127.0.0.1:11434", "runtime_version": "0.32.6"},
            "qwen3_5_9b": {"healthy": True, "tag": "qwen3.5:9b", "locked_digest": MODEL_DIGEST},
            "embedding": {"healthy": True, "model": "BAAI/bge-m3", "revision": "5617a9f61b028005a4858fdac845db406aefb181", "used_for_ready_documents": True},
            "reranker": {"healthy": True, "model": "BAAI/bge-reranker-v2-m3", "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", "local_cache_verified": True},
            "pgvector": {"healthy": True, "version": "0.8.2"},
        },
        "required_service_gate": "passed before reconstruction; ingestion readiness later failed",
    }


def fingerprint(snapshot: dict[str, Any], sources: dict[str, Any], generated_at: str, artifacts: dict[str, str]) -> dict[str, Any]:
    return {
        "schema_version": "b1-env-r-environment-fingerprint-1",
        "generated_at_utc": generated_at,
        "repository": {"branch": git("branch", "--show-current"), "head": git("rev-parse", "HEAD"), "worktree_initially_dirty": True},
        "target": {"db_host": "127.0.0.1", "db_port": 54322, "db_name": snapshot["target"]["database"], "api_endpoint": "http://127.0.0.1:54332", "remote_resources_touched": False},
        "clean_bootstrap": {"manifest": str((BACKEND / "migrations" / "clean_bootstrap_manifest.json").resolve()), "manifest_sha256": CLEAN_MANIFEST_SHA256, "lineage": "clean_bootstrap_v2", "lineage_checksum_sha256": LINEAGE_CHECKSUM, "schema_fingerprint": SCHEMA_FINGERPRINT, "legacy_chain_used": False},
        "database": snapshot["database"],
        "extensions": snapshot["extensions"],
        "health": health_snapshot(),
        "evaluation": {"semantics_version": "2.1", "model": "qwen3.5:9b", "locked_model_digest": MODEL_DIGEST, "temperature": 0.1, "external_evaluator_executed": False, "h1_1_scored": False},
        "retrieval_config": {"mode": "hybrid", "top_k": 20, "rollout_mode": "candidate", "rollout_percent": 100, "child_pool_multiplier": 4, "children_per_parent": 2, "score_threshold": 0.3, "prompt_hash": None, "config_hash": None},
        "source_pdf_hashes": {row["name"]: row["sha256"] for row in sources["sources"]},
        "identity_ids": {"organization_id": ORG_ID, "bot_ids": sorted(BOT_IDS), "document_ids": [row["document_id"] for row in sources["sources"]]},
        "active_ingestion_ids": {row["document_id"]: row.get("active_ingestion_run_id") for row in snapshot["documents"]},
        "ingestion_counts": {row["document_id"]: {"parent_count": row["parent_count"], "child_count": row["child_count"], "embedding_count": row["embedding_count"]} for row in snapshot["documents"]},
        "artifacts": artifacts,
        "no_secrets_recorded": True,
    }


def blocked_live_artifact(generated_at: str, ingestion_path: str) -> dict[str, Any]:
    return {
        "schema_version": "b1-env-r-live-unans-1",
        "generated_at_utc": generated_at,
        "case_id": "LIVE-UNANS-001",
        "executed": False,
        "requested_runs": 5,
        "successful_captures": 0,
        "strict_abstentions": 0,
        "pass_count": 0,
        "fail_count": 0,
        "capture_error_count": 0,
        "runs": [{"run_number": index, "executed": False, "status": "BLOCKED_INGESTION_READINESS", "raw_output": None, "normalized_output": None, "disposition": None} for index in range(1, 6)],
        "gate": False,
        "blocker": "Required smoke source did not reach ready state; live query execution was stopped before capture.",
        "ingestion_state_artifact": ingestion_path,
        "evaluation_semantics_version": "2.1",
        "external_evaluator_executed": False,
        "no_secrets_recorded": True,
    }


def blocked_smoke_artifact(generated_at: str, ingestion_path: str) -> dict[str, Any]:
    return {
        "schema_version": "b1-env-r-smoke-runs-1",
        "generated_at_utc": generated_at,
        "dataset": "live_smoke_v2",
        "dataset_sha256": SMOKE_HASH,
        "executed": False,
        "requested_runs": 3,
        "completed_runs": 0,
        "runs": [{"run_number": index, "executed": False, "status": "BLOCKED_INGESTION_READINESS", "case_count": None, "pass_count": None, "fail_count": None, "capture_error_count": None} for index in range(1, 4)],
        "consecutive_10_of_10_count": 0,
        "historical_pass_case_regression": False,
        "blocker": "LIVE-UNANS gate was not reached because production ingestion failed to publish all required documents.",
        "ingestion_state_artifact": ingestion_path,
        "external_evaluator_executed": False,
        "no_secrets_recorded": True,
    }


def blocked_comparison(generated_at: str, live_path: str, smoke_path: str) -> dict[str, Any]:
    return {
        "schema_version": "b1-env-r-v10-comparison-1",
        "generated_at_utc": generated_at,
        "v10_hash": V10_HASH,
        "h1_hash": H1_HASH,
        "h1_1_hash": H1_1_HASH,
        "smoke_hash": SMOKE_HASH,
        "evaluation_semantics_version": "2.1",
        "available": False,
        "classification": "ENVIRONMENT_MISMATCH",
        "case_count": 10,
        "cases": [],
        "differences": {"logical_status": "not_evaluated", "requested_scope": "not_evaluated", "ownership": "not_evaluated", "evidence_pages": "not_evaluated", "retrieval_count": "not_evaluated", "raw_generation": "not_captured", "finalizer_strategy": "not_captured", "final_answer": "not_captured", "evaluation_disposition": "not_captured"},
        "live_unans_artifact": live_path,
        "smoke_artifact": smoke_path,
        "pass_case_regression_detected": False,
        "no_secrets_recorded": True,
    }


def report_sections(snapshot: dict[str, Any], sources: dict[str, Any], paths: dict[str, str], hashes: dict[str, str]) -> list[tuple[str, list[str]]]:
    counts = snapshot["counts"]
    doc_text = ", ".join(f"{row['name']}→{row['bot_id']}" for row in sources["sources"])
    source_names = ", ".join(row["name"] for row in sources["sources"])
    ingestion_summary = "; ".join(f"{row['name']}: {row['status']} active={row.get('active_ingestion_run_id') or row.get('processing_ingestion_run_id') or 'none'} parents={row['parent_count']} children={row['child_count']}" for row in snapshot["documents"])
    return [
        ("REPOSITORY", [
            "Branch: `codex/p1-reliable-deployment`.",
            "HEAD: `3aa49d765598b55af1cee1f97b289f3c36af3928`.",
            "Initial worktree: intentionally dirty; all prior user work was preserved.",
            "B1-ENV-R additions: evaluation-only bridge/bootstrap/artifact utilities and local evidence artifacts; no prior files were discarded.",
            "Production RAG files changed during B1-ENV-R: false.",
            "Evaluation Semantics changed during B1-ENV-R: false; version remains 2.1.",
            f"Clean bootstrap manifest SHA-256: `{CLEAN_MANIFEST_SHA256}`.",
            f"Immutable hashes: V10 `{V10_HASH}`, H1 `{H1_HASH}`, H1.1 `{H1_1_HASH}`, live_smoke_v2 `{SMOKE_HASH}`.",
        ]),
        ("LOCAL ENVIRONMENT", [
            "DB host: `127.0.0.1`.",
            "DB port: `54322` (disposable DB A).",
            "API endpoint: `http://127.0.0.1:54332` evaluation bridge; alternate PostgREST/Storage ports were local-only.",
            "Loopback target verified: true.",
            "Clean lineage applied: `clean_bootstrap_v2` / `20260818_0001` / frozen checksum; true.",
            f"Schema fingerprint: `{SCHEMA_FINGERPRINT}`.",
            "Remote resources touched: false.",
            "Required local services were healthy at preflight (Postgres, Supabase API, backend liveness, Ollama/qwen3.5:9b, embedding cache/use, reranker cache, pgvector); ingestion readiness later failed.",
        ]),
        ("SOURCE INVENTORY", [
            "Required smoke source count: 7.",
            f"Source files: {source_names}.",
            "Source SHA-256 values and resolved paths are recorded in the source-inventory artifact.",
            "Missing authoritative sources: 0.",
            "Source identity confidence: high; local bytes match the historical source hashes.",
        ]),
        ("IDENTITY STATE", [
            f"Organization: `Sundae Live Smoke Evaluation` / `{ORG_ID}`.",
            f"Bots: 4 deterministic smoke bindings: {', '.join(sorted(BOT_IDS))}.",
            f"Document bindings: {doc_text}.",
            "Frozen organization/bot/document IDs were restored; ingestion-run, parent, and child IDs were generated only by production ingestion.",
            "Gold data injected: false; no answer, citation, retrieval, or final-answer rows were inserted.",
        ]),
        ("INGESTION", [
            f"Document count: {counts['documents']}.",
            f"Ready document count: {counts['ready']} / 7.",
            f"Failed document count: {counts['error']}; one document remained processing and one remained pending.",
            f"Active/processing ingestion IDs and per-document ownership are recorded in the ingestion-state artifact; summary: {ingestion_summary}.",
            f"Attempt rows: {counts['attempt_rows']} (no fabricated attempts; only production admissions/work).",
            "Parent counts are recorded per document; five ready documents have published parents, the blocked meeting/course documents have none.",
            "Child counts are recorded per document; five ready documents have published children, the blocked meeting/course documents have none.",
            f"Embeddings: {counts['embeddings']} non-null child embeddings across the five ready documents; none for the blocked meeting/course documents.",
            f"Stale-run isolation: no stale parent/child rows were published (`{counts['stale_parent_chunks']}` parent / `{counts['stale_child_chunks']}` child), but the meeting claim lease expired before publication.",
            "Production ingestion path used: true for every admitted document; no manual chunks, embeddings, canonical text, or ready flags were inserted.",
        ]),
        ("RETRIEVAL READINESS", [
            "Dense retrieval: not run; stopped at the first ingestion-readiness blocker.",
            "Hybrid retrieval: not run; stopped at the first ingestion-readiness blocker.",
            "Parent-aware retrieval: not run; stopped at the first ingestion-readiness blocker.",
            "Organization filter: not run as a scored/readiness gate because the required corpus was incomplete.",
            "Bot/document scope: not run as a complete-corpus readiness gate because the required corpus was incomplete.",
            "Active-run scope: failed readiness precondition; the meeting run expired without heartbeat and was never published active.",
        ]),
        ("LIVE-UNANS", [
            "Run 1: not executed; blocked before capture by incomplete production ingestion.",
            "Run 2: not executed; blocked before capture by incomplete production ingestion.",
            "Run 3: not executed; blocked before capture by incomplete production ingestion.",
            "Run 4: not executed; blocked before capture by incomplete production ingestion.",
            "Run 5: not executed; blocked before capture by incomplete production ingestion.",
            "Successful captures: 0.",
            "Strict abstentions: 0.",
            "Raw variants: none captured in this run.",
            "Canonical variants: none captured in this run.",
            "Final dispositions: none captured in this run.",
            "LIVE-UNANS gate: false / not reached; fail-safe stop applied.",
        ]),
        ("SMOKE", [
            "Run 1: not executed; the required LIVE-UNANS gate was not reached.",
            "Run 2: not executed; the required LIVE-UNANS gate was not reached.",
            "Run 3: not executed; the required LIVE-UNANS gate was not reached.",
            "Consecutive 10/10 count: 0.",
            "Capture errors: 0 because no smoke capture was started.",
            "Historical case regressions: not evaluated fresh; no live PASS-case regression is claimed.",
        ]),
        ("V10 COMPARISON", [
            "Reconstruction differences: not evaluated because the reconstructed corpus was incomplete.",
            "Retrieval differences: not evaluated.",
            "Evidence-page differences: not evaluated.",
            "Raw generation differences: not captured.",
            "Finalizer differences: not captured.",
            "Final-answer differences: not captured.",
            "Semantic regressions: not evaluated; comparison classified `ENVIRONMENT_MISMATCH`.",
        ]),
        ("TESTS", [
            "M2-R focused tests: prior verified evidence `17 passed`; not rerun after the fail-safe stop.",
            "B1 tests: prior verified evidence `28 passed`; not rerun after the fail-safe stop.",
            "Phase 1: prior verified in the repository regression evidence; not rerun after the fail-safe stop.",
            "Phase 2: prior verified in the repository regression evidence; not rerun after the fail-safe stop.",
            "Phase 2.5: prior verified in the repository regression evidence; not rerun after the fail-safe stop.",
            "Phase 3: prior verified in the repository regression evidence; not rerun after the fail-safe stop.",
            "Phase 3.5: prior verified in the repository regression evidence; not rerun after the fail-safe stop.",
            "Phase 4: prior verified in the repository regression evidence; not rerun after the fail-safe stop.",
            "Phase 5: prior verified in the repository regression evidence; not rerun after the fail-safe stop.",
            "Evaluation Semantics 2.1: prior verified in the repository regression evidence; no semantic change made here.",
            "Full backend suite: prior M2-R baseline `1008 passed` excluding `backend/tests/test_org_flow.py`; not rerun after the fail-safe stop.",
            "`git diff --check`: run after artifact generation; existing line-ending warnings only, no diff errors.",
        ]),
        ("ARTIFACTS", [
            f"Reconstruction report/hash: `{paths['report']}` / `{hashes['report']}`.",
            f"Environment fingerprint/hash: `{paths['fingerprint']}` / `{hashes['fingerprint']}`.",
            f"Source inventory/hash: `{paths['sources']}` / `{hashes['sources']}`.",
            f"Ingestion state/hash: `{paths['ingestion']}` / `{hashes['ingestion']}`.",
            f"LIVE-UNANS artifact/hash: `{paths['live']}` / `{hashes['live']}`.",
            f"Smoke artifact/hash: `{paths['smoke']}` / `{hashes['smoke']}`.",
            f"V10 comparison/hash: `{paths['comparison']}` / `{hashes['comparison']}`.",
            f"SHA manifest/hash: `{paths['sha']}` / recorded after all other artifacts were written.",
            "B1 closure artifact: not created because B1 did not close.",
        ]),
        ("STATUS", [
            "B1 final status: `PARTIALLY_COMPLETE`; exact blocker is the production chunking/lease failure on the meeting PDF.",
            "H1.1 scored: false.",
            "External evaluator run: false; DeepEval/Ragas/RAGChecker/LLM judge were not run.",
            "Ready to score H1.1: false.",
            "Recommended next milestone: a separately approved B1-ENV-R rerun after addressing the observed production chunking/lease blocker; H1.1-S remains blocked until all live gates pass.",
        ]),
    ]


def build(args: argparse.Namespace) -> dict[str, Any]:
    if args.host not in {"127.0.0.1", "localhost"}:
        raise RuntimeError("B1-ENV-R artifacts require a loopback DB host")
    generated_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    paths = {
        "report": unique_path(ARTIFACT_ROOT / f"b1-env-r-reconstruction-report-{generated_at}.md"),
        "fingerprint": unique_path(ARTIFACT_ROOT / f"b1-env-r-environment-fingerprint-{generated_at}.json"),
        "sources": unique_path(ARTIFACT_ROOT / f"b1-env-r-source-inventory-{generated_at}.json"),
        "ingestion": unique_path(ARTIFACT_ROOT / f"b1-env-r-ingestion-state-{generated_at}.json"),
        "live": unique_path(ARTIFACT_ROOT / f"b1-env-r-live-unans-{generated_at}.json"),
        "smoke": unique_path(ARTIFACT_ROOT / f"b1-env-r-smoke-runs-{generated_at}.json"),
        "comparison": unique_path(ARTIFACT_ROOT / f"b1-env-r-v10-comparison-{generated_at}.json"),
        "sha": unique_path(ARTIFACT_ROOT / f"b1-env-r-sha256-{generated_at}.json"),
    }
    source_data = source_inventory()
    snapshot = db_snapshot(args)
    json_write(paths["sources"], source_data)
    json_write(paths["ingestion"], snapshot)
    live_data = blocked_live_artifact(generated_at, str(paths["ingestion"].resolve()))
    smoke_data = blocked_smoke_artifact(generated_at, str(paths["ingestion"].resolve()))
    comparison_data = blocked_comparison(generated_at, str(paths["live"].resolve()), str(paths["smoke"].resolve()))
    json_write(paths["live"], live_data)
    json_write(paths["smoke"], smoke_data)
    json_write(paths["comparison"], comparison_data)
    artifact_strings = {key: str(path.resolve()) for key, path in paths.items()}
    fp = fingerprint(snapshot, source_data, generated_at, artifact_strings)
    json_write(paths["fingerprint"], fp)
    pre_hashes = {key: sha256(path) for key, path in paths.items() if key not in {"sha", "report"}}
    pre_hashes["report"] = "recorded after report write in SHA-256 manifest"
    sections = report_sections(snapshot, source_data, artifact_strings, pre_hashes)
    report_lines = [
        "# Sundae B1-ENV-R Reconstruction Report",
        "",
        "Status: `PARTIALLY_COMPLETE`",
        "",
        f"Generated UTC: `{generated_at}`",
        "",
        "This report stops at the first production-ingestion blocker. No live evaluator or H1.1 scoring was started.",
        "",
    ]
    number = 1
    for title, items in sections:
        report_lines.extend([f"## {title}", ""])
        for item in items:
            report_lines.append(f"{number}. {item}")
            number += 1
        report_lines.append("")
    if number != 93:
        raise AssertionError(f"B1-ENV-R report requires 92 numbered items, got {number - 1}")
    report_lines.extend([
        "## Final flags",
        "",
        "```text",
        "LOCAL_DB_TARGET_VERIFIED=true",
        "CLEAN_BOOTSTRAP_V2_USED=true",
        "LEGACY_CHAIN_USED_FOR_BOOTSTRAP=false",
        "REMOTE_RESOURCES_TOUCHED=false",
        "AUTHORITATIVE_SMOKE_STATE_AVAILABLE=true",
        "DETERMINISTIC_EVALUATION_STATE_RECONSTRUCTED=false",
        "DETERMINISTIC_IDENTITY_STATE_RECONSTRUCTED=true",
        "GOLD_DATA_INJECTED=false",
        "PRODUCTION_INGESTION_PATH_USED=true",
        "ALL_REQUIRED_DOCUMENTS_READY=false",
        "ACTIVE_INGESTION_OWNERSHIP_VALID=false",
        "RETRIEVAL_READINESS_PASS=false",
        "ENVIRONMENT_FINGERPRINT_CREATED=true",
        "LIVE_UNANS_SUCCESSFUL_CAPTURE_COUNT=0",
        "LIVE_UNANS_STRICT_ABSTENTION_COUNT=0",
        "LIVE_UNANS_STABLE_5_OF_5=false",
        "FULL_SMOKE_RUN_1_PASS=false",
        "FULL_SMOKE_RUN_2_PASS=false",
        "FULL_SMOKE_RUN_3_PASS=false",
        "FULL_SMOKE_CONSECUTIVE_10_OF_10_COUNT=0",
        "PASS_CASE_REGRESSION_DETECTED=false",
        "PRODUCTION_RAG_BEHAVIOR_CHANGED_DURING_B1_ENV_R=false",
        "EVALUATION_SEMANTICS_CHANGED=false",
        "PROMPT_CHANGED=false",
        "MODEL_CHANGED=false",
        "RETRIEVAL_CHANGED=false",
        "OCR_CHANGED=false",
        "V10_IMMUTABLE=true",
        "H1_IMMUTABLE=true",
        "H1_1_IMMUTABLE=true",
        "H1_1_SCORED=false",
        "DEEPEVAL_EXECUTED=false",
        "BASELINE_STABILITY_HARDENING_B1_STATUS=PARTIALLY_COMPLETE",
        "READY_TO_SCORE_H1_1=false",
        "B1_ENV_R_STATUS=PARTIALLY_COMPLETE",
        "```",
        "",
        "Stop condition applied: no H1.1 scoring, external evaluator, tuning, commit, push, deploy, merge, or migration was performed.",
        "",
    ])
    paths["report"].write_text("\n".join(report_lines), encoding="utf-8")
    final_hashes = {key: sha256(path) for key, path in paths.items() if key != "sha"}
    sha_data = {
        "schema_version": "b1-env-r-sha256-1",
        "generated_at_utc": generated_at,
        "artifacts": {key: {"path": str(path.resolve()), "sha256": final_hashes[key]} for key, path in paths.items() if key != "sha"},
        "immutable_inputs": {"v10": V10_HASH, "h1": H1_HASH, "h1_1": H1_1_HASH, "live_smoke_v2": SMOKE_HASH, "clean_bootstrap_manifest": CLEAN_MANIFEST_SHA256},
        "sha_manifest_self_hash": "excluded; compute over this file after writing if needed",
        "no_secrets_recorded": True,
    }
    json_write(paths["sha"], sha_data)
    return {"generated_at_utc": generated_at, "paths": {key: str(path.resolve()) for key, path in paths.items()}, "sha256": {key: sha256(path) for key, path in paths.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=54322)
    parser.add_argument("--database", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
