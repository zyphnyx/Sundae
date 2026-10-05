"""Static deployment contract for source-title identity migration 029."""

from pathlib import Path


SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
MIGRATION = SQL_DIR / "029_source_title_identity.sql"


def _sql() -> str:
    return " ".join(MIGRATION.read_text(encoding="utf-8").casefold().split())


def test_029_is_one_forward_migration():
    assert sorted(path.name for path in SQL_DIR.glob("029_*.sql")) == [MIGRATION.name]


def test_forward_manifest_checksum_uses_migration_runner_payload():
    import json
    from scripts.migrate import Migration, migration_checksum

    for name in ("manifest.json", "clean_bootstrap_manifest.json"):
        manifest_path = SQL_DIR.parent / "migrations" / name
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for version in ("20261005_0003", "20261005_0004"):
            entry = next(item for item in data["migrations"] if item["version"] == version)
            sources = tuple((manifest_path.parent / value).resolve() for value in entry["sources"])
            migration = Migration(entry["version"], entry["name"], entry["checksum_sha256"], sources)
            assert migration_checksum(migration, manifest_path.parent) == entry["checksum_sha256"]


def test_title_identity_is_run_scoped_and_service_only():
    sql = _sql()

    assert "primary key (document_id, ingestion_run_id, candidate_order)" in sql
    assert "foreign key (document_id, organization_id)" in sql
    assert "alter table document_title_identities enable row level security" in sql
    assert "revoke all on table document_title_identities from public, anon, authenticated" in sql
    assert "grant select on table document_title_identities to service_role" in sql
    assert "grant insert" not in sql
    assert "grant delete" not in sql


def test_completion_publishes_titles_only_after_claim_and_chunk_validation():
    sql = _sql()
    claim_check = sql.index("claimed_document.processing_ingestion_run_id")
    count_check = sql.index("staged_parent_count <> p_expected_parent_count")
    identity_insert = sql.index("insert into document_title_identities")
    active_publish = sql.index("active_ingestion_run_id = p_ingestion_run_id")

    assert claim_check < count_check < identity_insert < active_publish
    assert "claimed_document.ingestion_lease_expires_at <= clock_timestamp()" in sql
    assert "cannot publish an ingestion run with failed pages" in sql
    assert "identity.ingestion_run_id <> p_ingestion_run_id" in sql


def test_completion_rpc_and_title_payload_are_not_publicly_callable():
    sql = _sql()

    assert "p_title_identities jsonb default '[]'::jsonb" in sql
    assert "jsonb_array_length(coalesce(p_title_identities, '[]'::jsonb)) > 12" in sql
    assert (
        "revoke all on function complete_document_ingestion( uuid, uuid, uuid, uuid, "
        "integer, integer, text, text, integer, integer[], integer, jsonb ) "
        "from public, anon, authenticated"
    ) in sql
    assert (
        "grant execute on function complete_document_ingestion( uuid, uuid, uuid, uuid, "
        "integer, integer, text, text, integer, integer[], integer, jsonb ) to service_role"
    ) in sql
