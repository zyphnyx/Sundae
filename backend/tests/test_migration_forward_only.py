from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import migrate


DOMAINS = ("harbor", "orchard")


def _verified_migration(
    *,
    migrations_dir: Path,
    version: str,
    name: str,
    source_name: str,
    sql: str,
) -> migrate.Migration:
    source = migrations_dir / source_name
    source.write_text(sql, encoding="utf-8")
    probe = migrate.Migration(
        version=version,
        name=name,
        checksum_sha256="0" * 64,
        sources=(source,),
    )
    return migrate.Migration(
        version=version,
        name=name,
        checksum_sha256=migrate.migration_checksum(probe, migrations_dir),
        sources=(source,),
    )


def _clean_manifest(tmp_path: Path, domain: str) -> tuple[migrate.Manifest, migrate.Migration, migrate.Migration]:
    migrations_dir = tmp_path / domain / "backend" / "migrations"
    migrations_dir.mkdir(parents=True)
    baseline = _verified_migration(
        migrations_dir=migrations_dir,
        version="20260818_0001",
        name=f"{domain}_clean_baseline",
        source_name=f"{domain}_baseline.sql",
        sql=f"-- {domain}-baseline-marker\nSELECT 1;\n",
    )
    forward = _verified_migration(
        migrations_dir=migrations_dir,
        version="20261006_0005",
        name=f"{domain}_forward_scoring",
        source_name=f"{domain}_forward.sql",
        sql=f"-- {domain}-forward-marker\nSELECT 2;\n",
    )
    manifest = migrate.Manifest(
        path=migrations_dir / "manifest.json",
        migrations=(baseline, forward),
        fingerprint={},
        lineage=migrate.CLEAN_BOOTSTRAP_LINEAGE,
        integrity_status="VERIFIED",
    )
    return manifest, baseline, forward


def _applied_record(migration: migrate.Migration) -> dict[str, object]:
    return {
        "version": migration.version,
        "name": migration.name,
        "checksum_sha256": migration.checksum_sha256,
        "applied_at": "2026-10-06T00:00:00+00:00",
        "execution_ms": 1,
        "runner_version": migrate.RUNNER_VERSION,
        "adopted": False,
    }


class _RecordingConnection:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...] | None]] = []

    def execute(self, sql: str, parameters: tuple[object, ...] | None = None) -> object:
        self.calls.append((sql, parameters))
        return object()

    def transaction(self):
        return nullcontext()


@pytest.mark.parametrize("domain", DOMAINS)
def test_applied_clean_baseline_checksum_is_immutable(tmp_path: Path, domain: str) -> None:
    manifest, baseline, _forward = _clean_manifest(tmp_path, domain)
    applied = {baseline.version: _applied_record(baseline)}

    migrate._assert_database_consistent(manifest, applied)

    tampered = deepcopy(applied)
    tampered[baseline.version]["checksum_sha256"] = "f" * 64
    with pytest.raises(
        migrate.MigrationError,
        match=rf"applied checksum mismatch for {baseline.version}",
    ):
        migrate._assert_database_consistent(manifest, tampered)

    assert applied[baseline.version]["checksum_sha256"] == baseline.checksum_sha256


@pytest.mark.parametrize("domain", DOMAINS)
def test_applied_baseline_causes_only_forward_migration_to_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    domain: str,
) -> None:
    manifest, baseline, forward = _clean_manifest(tmp_path, domain)
    applied = {baseline.version: _applied_record(baseline)}
    original_applied = deepcopy(applied)
    connection = _RecordingConnection()
    monkeypatch.setattr(migrate, "_applied", lambda _connection: applied)

    applied_now = migrate.apply_migrations(manifest, connection, fresh_only=True)

    assert applied_now == [forward.version]
    rendered = "\n".join(sql for sql, _parameters in connection.calls)
    assert f"{domain}-baseline-marker" not in rendered
    assert rendered.count(f"{domain}-forward-marker") == 1
    ledger_inserts = [
        parameters
        for sql, parameters in connection.calls
        if "INSERT INTO public.sundae_schema_migrations" in sql
    ]
    assert len(ledger_inserts) == 1
    assert ledger_inserts[0] is not None
    assert ledger_inserts[0][:3] == (
        forward.version,
        forward.name,
        forward.checksum_sha256,
    )
    assert applied == original_applied
