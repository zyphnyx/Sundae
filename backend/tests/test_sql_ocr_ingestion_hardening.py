"""Contract checks for the OCR ingestion hardening migration.

These tests do not replace applying the migration to PostgreSQL. They keep the
worker/RPC boundary and the ready-only retrieval gate from drifting silently.
"""

from __future__ import annotations

import re
from pathlib import Path


SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
MIGRATION = SQL_DIR / "022_ocr_ingestion_hardening.sql"
NATIVE_EVIDENCE_MIGRATION = SQL_DIR / "023_native_evidence_quality.sql"


def _normalized_sql(path: Path) -> str:
    return re.sub(r"\s+", " ", path.read_text(encoding="utf-8")).casefold()


def test_022_is_a_unique_forward_migration_number():
    numbered_022 = sorted(path.name for path in SQL_DIR.glob("022_*.sql"))
    assert numbered_022 == [MIGRATION.name]


def test_023_persists_page_level_extraction_diagnostics():
    numbered_023 = sorted(path.name for path in SQL_DIR.glob("023_*.sql"))
    assert numbered_023 == [NATIVE_EVIDENCE_MIGRATION.name]

    sql = _normalized_sql(NATIVE_EVIDENCE_MIGRATION)
    assert "add column if not exists extraction_profile jsonb" in sql
    assert "jsonb_typeof(extraction_profile) = 'array'" in sql


def test_worker_rpc_parameter_contract_is_explicit():
    sql = _normalized_sql(MIGRATION)

    expected_signatures = (
        "claim_document_ingestion( p_document_id uuid, p_organization_id uuid, "
        "p_worker_id uuid, p_lease_seconds integer default 300 )",
        "heartbeat_document_ingestion( p_document_id uuid, "
        "p_organization_id uuid, p_ingestion_run_id uuid, p_worker_id uuid, "
        "p_processing_stage text default null, "
        "p_progress_percent integer default null, "
        "p_lease_seconds integer default 300 )",
        "complete_document_ingestion( p_document_id uuid, "
        "p_organization_id uuid, p_ingestion_run_id uuid, p_worker_id uuid, "
        "p_expected_parent_count integer, p_expected_child_count integer, "
        "p_parser_name text default null, p_parser_version text default null, "
        "p_page_count integer default null, p_failed_pages integer[] default '{}', "
        "p_text_char_count integer default null )",
        "fail_document_ingestion( p_document_id uuid, p_organization_id uuid, "
        "p_ingestion_run_id uuid, p_worker_id uuid, p_error_code text, "
        "p_error_message text, p_progress_percent integer default null, "
        "p_parser_name text default null, p_parser_version text default null, "
        "p_page_count integer default null, p_failed_pages integer[] default '{}', "
        "p_text_char_count integer default null )",
    )

    for signature in expected_signatures:
        assert signature in sql


def test_claim_and_terminal_transitions_are_compare_and_set():
    sql = _normalized_sql(MIGRATION)

    assert "for update" in sql
    assert "ingestion_lease_expires_at <= claim_time" in sql
    assert "d.processing_ingestion_run_id = p_ingestion_run_id" in sql
    assert "d.ingestion_claim_owner = p_worker_id" in sql
    assert "d.ingestion_lease_expires_at > heartbeat_time" in sql
    assert "claimed_document.ingestion_lease_expires_at <= clock_timestamp()" in sql
    assert "d.ingestion_lease_expires_at > clock_timestamp()" in sql
    assert "active_ingestion_run_id = p_ingestion_run_id" in sql
    assert "staged_parent_count <> p_expected_parent_count" in sql
    assert "staged_child_count <> p_expected_child_count" in sql
    assert "cannot publish an ingestion run with failed pages" in sql


def test_chunk_runs_have_retry_and_tenant_integrity_keys():
    sql = _normalized_sql(MIGRATION)

    assert (
        "uq_parent_chunks_document_run_index on document_parent_chunks "
        "(document_id, ingestion_run_id, chunk_index)"
    ) in sql
    assert (
        "uq_child_chunks_parent_run_index on document_child_chunks "
        "(parent_id, ingestion_run_id, chunk_index)"
    ) in sql
    assert "parent_chunks_document_organization_fk" in sql
    assert "child_chunks_parent_document_run_fk" in sql
    assert "enforce_parent_chunk_ingestion_run" in sql
    assert "enforce_child_chunk_ingestion_run" in sql
    assert "d.ingestion_lease_expires_at > clock_timestamp()" in sql


def test_dense_and_hybrid_retrieval_are_ready_and_active_run_only():
    migration_sql = _normalized_sql(MIGRATION)
    dense_sql = _normalized_sql(SQL_DIR / "019_documents_bot_ids_array.sql")
    hybrid_sql = _normalized_sql(SQL_DIR / "020_hybrid_retrieval.sql")

    # Existing migrations are safe immediately after their own application.
    assert "and d.status = 'ready'" in dense_sql
    assert "and d.status = 'ready'" in hybrid_sql

    # Migration 022 then tightens both RPCs to the atomically active chunk run.
    assert migration_sql.count("and d.status = 'ready'") >= 2
    assert migration_sql.count(
        "and d.active_ingestion_run_id = dcc.ingestion_run_id"
    ) >= 2

    # 022 must be independently deployable even if the older hybrid migration
    # was skipped on an existing installation.
    assert "create extension if not exists pg_trgm" in migration_sql
    assert "idx_child_chunks_text_fts" in migration_sql
    assert "idx_child_chunks_text_trgm" in migration_sql


def test_result_metadata_columns_match_api_contract():
    sql = _normalized_sql(MIGRATION)
    snapshot = _normalized_sql(SQL_DIR / "schema_snapshot_latest.sql")

    for definition in (
        "parser_name text",
        "parser_version text",
        "page_count integer",
        "failed_pages integer[] not null default '{}'",
        "text_char_count integer",
    ):
        assert definition in sql
        assert definition in snapshot
    assert "check (page_count is null or page_count > 0)" in sql
    assert "p_page_count <= 0" in sql
    assert "check (page_count is null or page_count > 0)" in snapshot
    assert "api exposes this as ingestion_attempt" in sql


def test_private_documents_bucket_is_provisioned_with_upload_limits():
    sql = _normalized_sql(MIGRATION)

    assert "insert into storage.buckets" in sql
    assert "'documents', 'documents', false, 52428800" in sql
    for mime_type in (
        "application/pdf",
        "image/png",
        "image/jpeg",
        "image/webp",
    ):
        assert f"'{mime_type}'" in sql
