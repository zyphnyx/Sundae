"""Static invariants for P3 Operations PR4 migration 027."""

from __future__ import annotations

import re
from pathlib import Path


SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
MIGRATION = SQL_DIR / "027_ingestion_backpressure.sql"


def _sql() -> str:
    return re.sub(r"\s+", " ", MIGRATION.read_text(encoding="utf-8")).casefold()


def test_027_is_a_unique_forward_migration_number():
    assert sorted(path.name for path in SQL_DIR.glob("027_*.sql")) == [
        MIGRATION.name
    ]


def test_one_shared_predicate_defines_capacity_states():
    sql = _sql()

    assert "function document_counts_toward_ingestion_capacity" in sql
    assert "p_status in ('pending', 'processing')" in sql
    assert "p_file_path is not null" in sql
    assert sql.count("document_counts_toward_ingestion_capacity(d.status, d.file_path)") == 2
    assert "status = 'error'" not in sql.split(
        "create or replace function evaluate_document_ingestion_admission",
        maxsplit=1,
    )[1].split("create or replace function admit_document_ingestion", maxsplit=1)[0]


def test_upload_admission_serializes_decision_and_insert_in_one_rpc():
    sql = _sql()
    evaluator = sql.split(
        "create or replace function evaluate_document_ingestion_admission",
        maxsplit=1,
    )[1].split("create or replace function admit_document_ingestion", maxsplit=1)[0]
    upload = sql.split(
        "create or replace function admit_document_ingestion",
        maxsplit=1,
    )[1].split(
        "create or replace function retry_document_ingestion_with_admission",
        maxsplit=1,
    )[0]

    assert "pg_advisory_xact_lock" in sql
    assert "perform acquire_document_ingestion_admission_lock()" in evaluator
    assert "from evaluate_document_ingestion_admission(" in upload
    assert "if v_decision.admitted then insert into documents" in upload
    assert upload.index("from evaluate_document_ingestion_admission(") < upload.index(
        "insert into documents"
    )


def test_hard_soft_and_tenant_fairness_decisions_are_distinct():
    sql = _sql()

    assert "v_global_queue_depth >= p_global_hard_limit" in sql
    assert "v_reason := 'ingestion_queue_full'" in sql
    assert "v_org_queue_depth >= p_org_hard_limit" in sql
    assert "v_reason := 'ingestion_org_queue_full'" in sql
    assert "v_admitted and v_global_queue_depth > p_global_soft_limit" in sql
    assert "d.organization_id = p_organization_id" in sql


def test_retry_locks_and_mutates_only_after_capacity_admission():
    sql = _sql()
    retry = sql.split(
        "create or replace function retry_document_ingestion_with_admission",
        maxsplit=1,
    )[1].split("revoke all on function", maxsplit=1)[0]

    assert "perform acquire_document_ingestion_admission_lock()" in retry
    assert "for update" in retry
    assert "v_document.status <> 'error'" in retry
    assert "from evaluate_document_ingestion_admission(" in retry
    assert "if v_decision.admitted then update documents" in retry
    assert "and d.status = 'error'" in retry
    assert retry.index("if v_decision.admitted then") < retry.index(
        "set status = 'pending'"
    )


def test_no_worker_health_uses_recent_running_registry_rows():
    sql = _sql()

    assert "from ingestion_workers as iw" in sql
    assert "iw.status = 'running'" in sql
    assert "iw.last_seen_at >= clock_timestamp()" in sql
    assert "make_interval(secs => p_no_worker_grace_seconds)" in sql
    assert "v_healthy_worker_count = 0" in sql


def test_capacity_index_and_rpc_permissions_are_scoped():
    sql = _sql()

    assert "idx_documents_ingestion_capacity_org" in sql
    assert "on documents (organization_id)" in sql
    assert "where document_counts_toward_ingestion_capacity(status, file_path)" in sql
    assert "grant execute on function admit_document_ingestion" in sql
    assert "grant execute on function retry_document_ingestion_with_admission" in sql
    assert sql.count("to service_role") >= 2
    assert "from public, anon, authenticated" in sql
    assert "create table" not in sql
