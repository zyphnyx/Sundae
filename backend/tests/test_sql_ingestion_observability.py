"""Static invariants for P3 Operations PR5 migration 028."""

from __future__ import annotations

import re
from pathlib import Path


SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
MIGRATION = SQL_DIR / "028_ingestion_observability.sql"


def _sql() -> str:
    return re.sub(r"\s+", " ", MIGRATION.read_text(encoding="utf-8")).casefold()


def test_028_is_a_unique_forward_migration_number():
    assert sorted(path.name for path in SQL_DIR.glob("028_*.sql")) == [
        MIGRATION.name
    ]


def test_eta_segments_history_by_document_kind_size_and_device():
    sql = _sql()

    assert "function document_ingestion_kind" in sql
    assert "then 'image'" in sql
    assert "then 'scanned'" in sql
    assert "then 'native'" in sql
    assert "function document_ingestion_size_bucket" in sql
    for bucket in ("under_1mb", "1_to_10mb", "10_to_50mb", "over_50mb"):
        assert bucket in sql
    assert "function document_ingestion_device_family" in sql
    assert "then 'cuda'" in sql
    assert "else 'cpu'" in sql


def test_eta_is_nullable_below_sample_or_worker_evidence_thresholds():
    sql = _sql()
    estimates = sql.split(
        "create or replace function get_document_ingestion_estimates",
        maxsplit=1,
    )[1].split(
        "create or replace function get_document_ingestion_overview",
        maxsplit=1,
    )[0]

    assert "coalesce(profile.sample_count, 0) >= p_min_samples" in estimates
    assert "then 'format_size_p75'" in estimates
    assert "then 'device_p75'" in estimates
    assert "else 'insufficient_history'" in estimates
    assert "when timing.total_capacity = 0 then 'no_healthy_worker'" in estimates
    assert "else null" in estimates


def test_queue_position_uses_global_claimable_fifo_and_processing_progress():
    sql = _sql()

    assert "(ahead.queued_at, ahead.created_at, ahead.id)" in sql
    assert "< (selected.queued_at, selected.created_at, selected.id)" in sql
    assert "ahead.status = 'pending'" in sql
    assert "ahead.ingestion_lease_expires_at <= estimate_time" in sql
    assert "1 - least( greatest(positioned.progress_percent, 0), 100" in sql
    assert "positioned.computed_queue_position - positioned.free_capacity" in sql


def test_admin_overview_is_tenant_scoped_and_content_free():
    sql = _sql()
    overview = sql.split(
        "create or replace function get_document_ingestion_overview",
        maxsplit=1,
    )[1].split("revoke all on function", maxsplit=1)[0]

    assert "where d.organization_id = p_organization_id" in overview
    assert "a.organization_id = p_organization_id" in overview
    assert "percentile_cont(0.50)" in overview
    assert "percentile_cont(0.95)" in overview
    assert "interval '1 hour'" in overview
    for content_field in ("extracted_text", "chunk_text", "document_parent_chunks"):
        assert content_field not in overview


def test_observability_rpcs_and_index_are_service_role_only():
    sql = _sql()

    assert "idx_document_ingestion_attempts_org_outcome_recent" in sql
    assert "security definer" in sql
    assert "from public, anon, authenticated" in sql
    assert "grant execute on function get_document_ingestion_estimates" in sql
    assert "grant execute on function get_document_ingestion_overview" in sql
    assert sql.count("to service_role") >= 2
