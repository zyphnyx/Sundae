"""Static contracts for P3's additive external-worker migration.

These checks prevent queue, isolation, and publication invariants from drifting.
They complement (but do not replace) execution against a local PostgreSQL/Supabase
test database.
"""

from __future__ import annotations

import re
from pathlib import Path


SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
MIGRATION = SQL_DIR / "026_external_ingestion_workers.sql"


def _sql() -> str:
    return re.sub(r"\s+", " ", MIGRATION.read_text(encoding="utf-8")).casefold()


def test_026_is_a_unique_forward_migration_number():
    assert sorted(path.name for path in SQL_DIR.glob("026_*.sql")) == [
        MIGRATION.name
    ]


def test_documents_remain_the_fifo_queue_source_of_truth():
    sql = _sql()

    assert "add column if not exists queued_at timestamptz" in sql
    assert "add column if not exists ingestion_last_heartbeat_at timestamptz" in sql
    assert "alter column queued_at set default now()" in sql
    assert "alter column queued_at set not null" in sql
    assert "idx_documents_ingestion_claim_fifo" in sql
    assert "on documents (queued_at, created_at, id)" in sql
    assert "include (status, ingestion_lease_expires_at)" in sql
    assert "where status in ('pending', 'processing') and file_path is not null" in sql
    assert "create table" in sql
    assert "create table if not exists document_ingestion_queue" not in sql


def test_claim_next_is_fifo_atomic_and_skip_locked():
    sql = _sql()

    assert (
        "claim_next_document_ingestion( p_worker_id uuid, "
        "p_lease_seconds integer default 300, "
        "p_max_crash_attempts integer default 3 )"
    ) in sql
    assert "order by d.queued_at, d.created_at, d.id" in sql
    assert "for update skip locked limit 1" in sql
    assert "d.ingestion_lease_expires_at <= claim_time" in sql
    assert (
        "from claim_document_ingestion( candidate.id, "
        "candidate.organization_id, p_worker_id, p_lease_seconds )"
    ) in sql
    assert "grant execute on function claim_next_document_ingestion" in sql
    assert "to service_role" in sql


def test_crash_exhaustion_only_applies_to_expired_processing_jobs():
    sql = _sql()

    assert (
        "if candidate.status = 'processing' and "
        "candidate.ingestion_attempt_count >= p_max_crash_attempts"
    ) in sql
    assert "error_code = 'worker_crash_retry_exhausted'" in sql
    assert "processing_ingestion_run_id = null" in sql
    assert "stale_run_id is distinct from candidate.active_ingestion_run_id" in sql
    # Fresh pending rows remain claimable, including an explicit manual retry.
    assert "d.status = 'pending' or ( d.status = 'processing'" in sql


def test_existing_atomic_publication_contract_is_reused_not_replaced():
    sql = _sql()

    assert "create or replace function complete_document_ingestion" not in sql
    assert "set active_ingestion_run_id =" not in sql
    assert "from claim_document_ingestion" in sql
    assert "document_parent_chunks" in sql
    assert "stale_run_id is distinct from candidate.active_ingestion_run_id" in sql


def test_worker_registry_and_attempt_history_are_service_role_only():
    sql = _sql()

    assert "create table if not exists ingestion_workers" in sql
    assert "create table if not exists document_ingestion_attempts" in sql
    assert "alter table ingestion_workers enable row level security" in sql
    assert (
        "alter table document_ingestion_attempts enable row level security"
        in sql
    )
    assert "revoke all on table ingestion_workers from public, anon, authenticated" in sql
    assert (
        "revoke all on table document_ingestion_attempts from public, anon, authenticated"
        in sql
    )
    assert "grant select, insert, update, delete on table ingestion_workers to service_role" in sql
    assert (
        "grant select, insert, update on table document_ingestion_attempts to service_role"
        in sql
    )


def test_attempt_history_contains_only_operational_metadata():
    sql = _sql()
    table_sql = sql.split(
        "create table if not exists document_ingestion_attempts", maxsplit=1
    )[1].split(");", maxsplit=1)[0]

    for field in (
        "ingestion_run_id uuid primary key",
        "document_id uuid not null",
        "organization_id uuid not null",
        "worker_id uuid not null",
        "attempt_number integer not null",
        "queued_at timestamptz not null",
        "started_at timestamptz not null",
        "finished_at timestamptz",
        "outcome text not null",
        "error_code text",
        "device_profile text",
        "page_count integer",
        "chunk_count integer",
        "stage_durations jsonb",
    ):
        assert field in table_sql

    assert "extracted_text" not in table_sql
    assert "chunk_text" not in table_sql
    assert "content text" not in table_sql


def test_attempt_transitions_preserve_one_active_run_semantics():
    sql = _sql()

    assert "new.active_ingestion_run_id = old.processing_ingestion_run_id" in sql
    assert "then 'succeeded'" in sql
    assert "then 'abandoned'" in sql
    assert "on conflict (ingestion_run_id) do nothing" in sql
    assert "where dia.ingestion_run_id = old.processing_ingestion_run_id" in sql
    assert "and dia.outcome = 'running'" in sql


def test_heartbeat_records_actual_time_without_weakening_cas():
    sql = _sql()

    assert "ingestion_last_heartbeat_at = heartbeat_time" in sql
    assert "d.processing_ingestion_run_id = p_ingestion_run_id" in sql
    assert "d.ingestion_claim_owner = p_worker_id" in sql
    assert "d.ingestion_lease_expires_at > heartbeat_time" in sql
