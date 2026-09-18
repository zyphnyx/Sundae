"""M2-R forensic and clean-bootstrap contract tests.

These tests distinguish the ingestion domain concept from the repository's
physical relational model. They deliberately do not require or create a table
named ``ingestion_runs``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts import migrate


ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql"
MIGRATIONS = ROOT / "migrations"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8").casefold()


def _is_repository_owned_source(path: Path) -> bool:
    parts = {part.casefold() for part in path.relative_to(ROOT).parts}
    return not any(
        part == "venv"
        or part.startswith(".venv")
        or part in {"__pycache__", ".pytest_cache", "node_modules"}
        for part in parts
    )


def test_physical_ingestion_state_owner_is_attempt_history() -> None:
    sql = _text(SQL / "026_external_ingestion_workers.sql")

    assert "create table if not exists document_ingestion_attempts" in sql
    assert "ingestion_run_id uuid primary key" in sql
    assert "document_id uuid not null" in sql
    assert "organization_id uuid not null" in sql
    assert "attempt_number integer not null" in sql
    assert "foreign key (document_id, organization_id)" in sql
    assert "one row per claimed ingestion run" in sql
    assert not re.search(r"create\s+(?:table|view)\s+[^;]*\bingestion_runs\b", sql)


def test_run_id_is_execution_identity_and_attempt_number_is_retry_sequence() -> None:
    hardening = _text(SQL / "022_ocr_ingestion_hardening.sql")
    attempts = _text(SQL / "026_external_ingestion_workers.sql")

    assert "new_run_id uuid := gen_random_uuid()" in hardening
    assert "processing_ingestion_run_id = new_run_id" in hardening
    assert "ingestion_attempt_count = d.ingestion_attempt_count + 1" in hardening
    assert "ingestion_run_id uuid primary key" in attempts
    assert "attempt_number integer not null" in attempts
    assert "on conflict (ingestion_run_id) do nothing" in attempts


def test_active_run_and_chunk_ownership_contract_is_explicit() -> None:
    hardening = _text(SQL / "022_ocr_ingestion_hardening.sql")
    parent_aware = _text(MIGRATIONS / "20260811_0002_parent_aware_retrieval.sql")

    assert "active_ingestion_run_id = p_ingestion_run_id" in hardening
    assert "d.active_ingestion_run_id = dcc.ingestion_run_id" in hardening
    assert "parent_chunks_document_organization_fk" in hardening
    assert "child_chunks_parent_document_run_fk" in hardening
    assert "uq_parent_chunks_document_run_index" in hardening
    assert "uq_child_chunks_parent_run_index" in hardening
    assert "d.active_ingestion_run_id = dcc.ingestion_run_id" in parent_aware


def test_production_write_path_uses_rpc_owners_not_a_run_table() -> None:
    ingestion = _text(ROOT / "app" / "services" / "document_ingestion.py")
    worker = _text(ROOT / "app" / "services" / "database_ingestion_worker.py")
    router = _text(ROOT / "app" / "routers" / "document.py")
    backpressure = _text(SQL / "027_ingestion_backpressure.sql")

    assert "admit_document_ingestion" in router
    assert "claim_document_ingestion" in ingestion
    assert "claim_next_document_ingestion" in worker or "claim_next_document_ingestion" in ingestion
    assert "heartbeat_document_ingestion" in ingestion
    assert "complete_document_ingestion" in ingestion
    assert "fail_document_ingestion" in ingestion
    assert "insert into documents" in backpressure
    assert not re.search(r"(?:from|join)\s+(?:public\.)?ingestion_runs\b", ingestion + worker + router)


def test_evaluation_run_fields_are_uuid_provenance_not_table_access() -> None:
    models = _text(ROOT / "evaluation" / "core" / "models.py")
    metrics = _text(ROOT / "evaluation" / "metrics" / "deterministic.py")
    schema = _text(ROOT / "evaluation" / "core" / "schema" / "evaluation-artifact.schema.json")
    activation = _text(ROOT / "scripts" / "activate_heterogeneous_v1.py")

    assert "active_ingestion_run_id" in models
    assert "ingestion_run_id" in models
    assert "active_ingestion_run_isolation" in metrics
    assert '"active_ingestion_run_id"' in schema
    assert "active_ingestion_run_id" in activation
    assert not re.search(r"(?:from|join)\s+(?:public\.)?ingestion_runs\b", models + metrics + schema + activation)


def test_repository_wide_production_sources_have_no_physical_run_table_query() -> None:
    roots = [ROOT / "app", ROOT / "scripts", ROOT / "evaluation", ROOT / "tests", SQL, MIGRATIONS]
    text = "\n".join(
        path.read_text(encoding="utf-8")
        for root in roots
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".py", ".sql", ".json"}
        and _is_repository_owned_source(path)
    ).casefold()

    assert not re.search(r"(?:from|join)\s+(?:public\.)?ingestion_runs\b", text)
    assert not re.search(r"create\s+(?:table|view)\s+[^;]*\bingestion_runs\b", text)


def test_clean_manifest_contains_actual_ingestion_contract_only() -> None:
    manifest = json.loads(
        (MIGRATIONS / "clean_bootstrap_manifest.json").read_text(encoding="utf-8")
    )
    fingerprint = manifest["fingerprint"]

    assert manifest["lineage"] == "clean_bootstrap_v2"
    assert "public.document_ingestion_attempts" in fingerprint["relations"]
    assert "public.ingestion_runs" not in fingerprint["relations"]
    assert "active_ingestion_run_id" in fingerprint["columns"]["public.documents"]
    assert "ingestion_run_id" in fingerprint["columns"]["public.document_parent_chunks"]
    assert "ingestion_run_id" in fingerprint["columns"]["public.document_child_chunks"]


def test_clean_checksum_mutation_and_source_order_fail(tmp_path: Path) -> None:
    backend = tmp_path / "backend"
    migrations = backend / "migrations"
    sql = backend / "sql"
    migrations.mkdir(parents=True)
    sql.mkdir(parents=True)
    first = sql / "001.sql"
    second = sql / "002.sql"
    third = sql / "003.sql"
    first.write_text("CREATE TABLE one (id integer);\n", encoding="utf-8")
    second.write_text("CREATE TABLE two (id integer);\n", encoding="utf-8")
    third.write_text("CREATE TABLE three (id integer);\n", encoding="utf-8")
    migration = migrate.Migration(
        "20260818_0001",
        "clean_bootstrap_v2",
        "0" * 64,
        (first, second),
    )
    checksum = migrate.migration_checksum(migration, migrations)
    manifest_path = migrations / "manifest.json"

    def write_manifest(sources: list[str], checksum_value: str) -> None:
        manifest_path.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "lineage": "clean_bootstrap_v2",
                    "migrations": [
                        {
                            "version": "20260818_0001",
                            "name": "clean_bootstrap_v2",
                            "checksum_sha256": checksum_value,
                            "sources": sources,
                        }
                    ],
                    "fingerprint": {},
                }
            ),
            encoding="utf-8",
        )

    write_manifest(["../sql/001.sql", "../sql/002.sql"], checksum)
    migrate.load_manifest(manifest_path)

    first.write_text("CREATE TABLE one (id bigint);\n", encoding="utf-8")
    with pytest.raises(migrate.MigrationError, match="checksum mismatch"):
        migrate.load_manifest(manifest_path)

    first.write_text("CREATE TABLE one (id integer);\n", encoding="utf-8")
    write_manifest(["../sql/002.sql", "../sql/001.sql"], checksum)
    with pytest.raises(migrate.MigrationError, match="checksum mismatch"):
        migrate.load_manifest(manifest_path)

    write_manifest(["../sql/001.sql"], checksum)
    with pytest.raises(migrate.MigrationError, match="checksum mismatch"):
        migrate.load_manifest(manifest_path)

    write_manifest(["../sql/001.sql", "../sql/002.sql", "../sql/003.sql"], checksum)
    with pytest.raises(migrate.MigrationError, match="checksum mismatch"):
        migrate.load_manifest(manifest_path)

    write_manifest(["../sql/001.sql", "../sql/002.sql"], "f" * 64)
    with pytest.raises(migrate.MigrationError, match="checksum mismatch"):
        migrate.load_manifest(manifest_path)


def test_clean_bootstrap_rejects_remote_targets() -> None:
    with pytest.raises(migrate.MigrationError, match="targeting"):
        migrate._assert_loopback_database_url(
            "postgresql://user:password@db.example.com:5432/sundae"
        )
    migrate._assert_loopback_database_url(
        "postgresql://user:password@127.0.0.1:54322/sundae"
    )


class _ScalarResult:
    def __init__(self, value: bool):
        self.value = value

    def fetchone(self):
        return (self.value,)


class _FreshConnection:
    def execute(self, _query, _parameters):
        return _ScalarResult(False)


class _PopulatedConnection:
    def execute(self, _query, parameters):
        return _ScalarResult(parameters[0] == "public.organizations")


def test_clean_bootstrap_accepts_empty_and_rejects_populated_database() -> None:
    migrate._assert_fresh_database(_FreshConnection())
    with pytest.raises(migrate.MigrationError, match="existing Sundae relations"):
        migrate._assert_fresh_database(_PopulatedConnection())
