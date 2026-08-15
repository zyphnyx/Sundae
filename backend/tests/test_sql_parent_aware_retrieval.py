from __future__ import annotations

from pathlib import Path


MIGRATION = (
    Path(__file__).resolve().parents[1]
    / "migrations"
    / "20260811_0002_parent_aware_retrieval.sql"
)


def _sql() -> str:
    return " ".join(MIGRATION.read_text(encoding="utf-8").lower().split())


def test_parent_aware_retrieval_is_a_forward_migration() -> None:
    assert MIGRATION.is_file()


def test_v2_rpcs_apply_active_run_and_parent_level_limits() -> None:
    sql = _sql()

    assert "function match_child_chunks_parent_aware_v2" in sql
    assert "function match_child_chunks_hybrid_parent_aware_v2" in sql
    assert sql.count("d.active_ingestion_run_id = dcc.ingestion_run_id") >= 2
    assert sql.count("partition by") >= 2
    assert sql.count("parent_id") >= 10
    assert "least(" in sql
    assert "80" in sql
    assert "0.65 *" in sql
    assert "0.35 *" in sql
    assert "ingestion_run_id" in sql


def test_v2_rpcs_are_service_role_only() -> None:
    sql = _sql()

    assert sql.count("from public, anon, authenticated") >= 2
    assert sql.count("to service_role") >= 2
