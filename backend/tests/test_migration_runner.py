from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import migrate


def test_legacy_manifest_audit_preserves_checksum_anomaly() -> None:
    manifest = migrate.audit_legacy_manifest()

    assert [item.version for item in manifest.migrations] == [
        "20260810_0001",
        "20260811_0002",
        "20261005_0003",
        "20261005_0004",
        "20261006_0005",
        "20261106_0006",
        "20261209_0007",
    ]
    assert manifest.migrations[0].name == "p3_baseline"
    assert manifest.migrations[0].integrity_status == "VERIFIED"
    assert manifest.migrations[1].integrity_status == "HISTORICAL_INTEGRITY_UNRESOLVED"
    assert manifest.migrations[1].checksum_sha256 == (
        "b0e04111b3ab3c90dda917a4c39220c74485dc875a2af8c4bf947c57955dd6e6"
    )
    assert manifest.migrations[1].actual_checksum_sha256 == (
        "7abd9ce888e6001287754589f7d778028694de54877d3246814cbadd45fbccb2"
    )
    assert manifest.integrity_status == "HISTORICAL_INTEGRITY_UNRESOLVED"
    assert manifest.migrations[-1].integrity_status == "VERIFIED"
    assert manifest.migrations[-1].sources == (
        migrate.DEFAULT_MANIFEST.parent / "20261209_0007_thai_aware_hybrid_lexical_scoring.sql",
    )
    assert manifest.fingerprint["storage_buckets"] == {
        "documents": False,
        "org_logos": True,
    }


def test_baseline_excludes_instance_seeds_and_unsafe_legacy_bridges() -> None:
    migration = migrate.audit_legacy_manifest().migrations[0]
    names = {source.name for source in migration.sources}

    assert "003_user_profiles_rls.sql" not in names
    assert "005_create_support_account.sql" not in names
    assert "seed_accounts.sql" not in names
    assert "011_org_members_migration.sql" not in names
    assert "011_multi_tenant_migration.sql" not in names
    assert "20260810_0001_p3_baseline.sql" in names


def test_clean_bootstrap_manifest_verifies_as_a_separate_lineage() -> None:
    manifest = migrate.load_manifest(migrate.DEFAULT_CLEAN_MANIFEST)

    assert manifest.lineage == migrate.CLEAN_BOOTSTRAP_LINEAGE
    assert manifest.integrity_status == "VERIFIED"
    assert [item.version for item in manifest.migrations] == [
        "20260818_0001",
        "20261005_0003",
        "20261005_0004",
        "20261006_0005",
        "20261106_0006",
        "20261209_0007",
    ]
    assert manifest.migrations[0].name == "clean_bootstrap_v2"
    assert manifest.migrations[0].actual_checksum_sha256 == (
        "577508c5394c563ebaaa8de271963790993009d5538e7f90bb50fc034b9cdf30"
    )
    assert "public.document_ingestion_attempts" in manifest.fingerprint["relations"]
    assert "public.ingestion_runs" not in manifest.fingerprint["relations"]


@pytest.mark.parametrize("manifest_path", [migrate.DEFAULT_MANIFEST, migrate.DEFAULT_CLEAN_MANIFEST])
def test_title_migration_is_registered_with_verified_forward_checksum(manifest_path: Path) -> None:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    title = next(item for item in raw["migrations"] if item["version"] == "20261005_0003")
    sources = tuple((manifest_path.parent / source).resolve() for source in title["sources"])
    migration = migrate.Migration(title["version"], title["name"], title["checksum_sha256"], sources)
    assert migrate.migration_checksum(migration, manifest_path.parent) == title["checksum_sha256"]
    assert sources == ((manifest_path.parent / "../sql/029_source_title_identity.sql").resolve(),)


def test_manifest_detects_source_tampering(tmp_path: Path) -> None:
    backend = tmp_path / "backend"
    migrations = backend / "migrations"
    sql = backend / "sql"
    migrations.mkdir(parents=True)
    sql.mkdir()
    source = sql / "001.sql"
    source.write_text("SELECT 1;\n", encoding="utf-8")
    item = migrate.Migration(
        version="20260810_0001",
        name="test",
        checksum_sha256="0" * 64,
        sources=(source,),
    )
    checksum = migrate.migration_checksum(item, migrations)
    manifest_path = migrations / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "migrations": [
                    {
                        "version": item.version,
                        "name": item.name,
                        "checksum_sha256": checksum,
                        "sources": ["../sql/001.sql"],
                    }
                ],
                "fingerprint": {},
            }
        ),
        encoding="utf-8",
    )

    migrate.load_manifest(manifest_path)
    source.write_text("SELECT 2;\n", encoding="utf-8")

    with pytest.raises(migrate.MigrationError, match="checksum mismatch"):
        migrate.load_manifest(manifest_path)


def test_render_sql_removes_only_top_level_transaction_wrappers(tmp_path: Path) -> None:
    backend = tmp_path / "backend"
    migrations = backend / "migrations"
    migrations.mkdir(parents=True)
    source = migrations / "migration.sql"
    source.write_text(
        "BEGIN;\nDO $$\nBEGIN\n  PERFORM 1;\nEND;\n$$;\nCOMMIT;\n",
        encoding="utf-8",
    )
    migration = migrate.Migration(
        version="20260810_0001",
        name="test",
        checksum_sha256="0" * 64,
        sources=(source,),
    )

    rendered = migrate.render_sql(migration, migrations)

    assert "\nBEGIN;\n" not in rendered
    assert "\nCOMMIT;\n" not in rendered
    assert "DO $$\nBEGIN\n" in rendered
    assert "END;\n$$;" in rendered


def test_source_path_cannot_escape_backend(tmp_path: Path) -> None:
    backend = tmp_path / "backend"
    migrations = backend / "migrations"
    migrations.mkdir(parents=True)
    outside = tmp_path / "outside.sql"
    outside.write_text("SELECT 1;\n", encoding="utf-8")
    manifest_path = migrations / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "migrations": [
                    {
                        "version": "20260810_0001",
                        "name": "escape",
                        "checksum_sha256": "0" * 64,
                        "sources": ["../../outside.sql"],
                    }
                ],
                "fingerprint": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(migrate.MigrationError, match="escapes backend"):
        migrate.load_manifest(manifest_path)


def test_fingerprint_reports_missing_or_misconfigured_storage_buckets() -> None:
    class Result:
        def __init__(self, row):
            self.row = row

        def fetchone(self):
            return self.row

    class Connection:
        def execute(self, _query, parameters):
            rows = {"documents": (True,), "org_logos": None}
            return Result(rows[parameters[0]])

    failures = migrate._fingerprint_failures(
        Connection(),
        {"storage_buckets": {"documents": False, "org_logos": True}},
    )

    assert failures == [
        "storage bucket documents public=True, expected False",
        "missing storage bucket org_logos",
    ]
