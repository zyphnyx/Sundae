"""Checksum-enforced Sundae database migration runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


RUNNER_VERSION = "1"
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "migrations" / "manifest.json"
VERSION_RE = re.compile(r"^[0-9]{8}_[0-9]{4}$")
TOP_LEVEL_TX_RE = re.compile(r"^\s*(?:BEGIN|COMMIT)\s*;\s*(?:--.*)?$", re.IGNORECASE)
LOCK_KEY = "sundae-schema-migrations-v1"


class MigrationError(RuntimeError):
    """Raised when a migration contract or database state is unsafe."""


@dataclass(frozen=True)
class Migration:
    version: str
    name: str
    checksum_sha256: str
    sources: tuple[Path, ...]


@dataclass(frozen=True)
class Manifest:
    path: Path
    migrations: tuple[Migration, ...]
    fingerprint: dict[str, Any]


def _canonical_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n"


def migration_payload(migration: Migration, manifest_dir: Path) -> bytes:
    parts: list[str] = []
    for source in migration.sources:
        relative = source.relative_to(manifest_dir.parent).as_posix()
        parts.append(f"-- sundae-source:{relative}\n")
        parts.append(_canonical_text(source))
    return "".join(parts).encode("utf-8")


def migration_checksum(migration: Migration, manifest_dir: Path) -> str:
    return hashlib.sha256(migration_payload(migration, manifest_dir)).hexdigest()


def _resolve_source(manifest_path: Path, value: str) -> Path:
    if "\\" in value or Path(value).is_absolute():
        raise MigrationError(f"migration source must be a relative POSIX path: {value!r}")
    source = (manifest_path.parent / value).resolve()
    allowed_root = manifest_path.parent.parent.resolve()
    if source != allowed_root and allowed_root not in source.parents:
        raise MigrationError(f"migration source escapes backend/: {value!r}")
    if not source.is_file():
        raise MigrationError(f"migration source does not exist: {value!r}")
    return source


def load_manifest(path: Path = DEFAULT_MANIFEST) -> Manifest:
    path = path.resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("format_version") != 1:
        raise MigrationError("manifest format_version must be 1")

    migrations: list[Migration] = []
    seen: set[str] = set()
    for item in raw.get("migrations", []):
        version = str(item.get("version", ""))
        name = str(item.get("name", ""))
        checksum = str(item.get("checksum_sha256", "")).lower()
        if not VERSION_RE.fullmatch(version):
            raise MigrationError(f"invalid migration version: {version!r}")
        if version in seen:
            raise MigrationError(f"duplicate migration version: {version}")
        if not name or not re.fullmatch(r"[a-z0-9_]+", name):
            raise MigrationError(f"invalid migration name for {version}: {name!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise MigrationError(f"invalid checksum for {version}")
        source_values = item.get("sources")
        if not isinstance(source_values, list) or not source_values:
            raise MigrationError(f"migration {version} has no sources")
        sources = tuple(_resolve_source(path, str(value)) for value in source_values)
        migration = Migration(version, name, checksum, sources)
        actual = migration_checksum(migration, path.parent)
        if actual != checksum:
            raise MigrationError(
                f"checksum mismatch for {version}: manifest={checksum} actual={actual}"
            )
        seen.add(version)
        migrations.append(migration)

    versions = [migration.version for migration in migrations]
    if versions != sorted(versions):
        raise MigrationError("manifest migrations must be sorted by version")
    if not migrations:
        raise MigrationError("manifest contains no migrations")
    fingerprint = raw.get("fingerprint")
    if not isinstance(fingerprint, dict):
        raise MigrationError("manifest fingerprint must be an object")
    return Manifest(path, tuple(migrations), fingerprint)


def render_sql(migration: Migration, manifest_dir: Path) -> str:
    """Render SQL while removing only outer transaction wrappers.

    A few historical files contain top-level BEGIN/COMMIT. The runner owns the
    transaction, so those exact wrapper lines are omitted. PL/pgSQL BEGIN/END
    blocks remain untouched.
    """

    rendered: list[str] = []
    for source in migration.sources:
        relative = source.relative_to(manifest_dir.parent).as_posix()
        rendered.append(f"-- sundae-source:{relative}\n")
        for line in _canonical_text(source).splitlines(keepends=True):
            if TOP_LEVEL_TX_RE.fullmatch(line.rstrip("\n")):
                continue
            rendered.append(line)
    return "".join(rendered)


def _connect(database_url: str):
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover - exercised by deployment
        raise MigrationError("psycopg is required for database commands") from exc
    return psycopg.connect(database_url, autocommit=True)


def _ledger_exists(connection: Any) -> bool:
    row = connection.execute(
        "SELECT to_regclass('public.sundae_schema_migrations') IS NOT NULL"
    ).fetchone()
    return bool(row and row[0])


def _create_ledger(connection: Any) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS public.sundae_schema_migrations (
            version TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            checksum_sha256 CHAR(64) NOT NULL,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            execution_ms BIGINT NOT NULL,
            runner_version TEXT NOT NULL,
            adopted BOOLEAN NOT NULL DEFAULT false
        )
        """
    )


def _applied(connection: Any) -> dict[str, dict[str, Any]]:
    if not _ledger_exists(connection):
        return {}
    rows = connection.execute(
        """
        SELECT version, name, checksum_sha256, applied_at, execution_ms,
               runner_version, adopted
        FROM public.sundae_schema_migrations
        ORDER BY version
        """
    ).fetchall()
    return {
        row[0]: {
            "version": row[0],
            "name": row[1],
            "checksum_sha256": row[2].strip(),
            "applied_at": row[3].isoformat(),
            "execution_ms": row[4],
            "runner_version": row[5],
            "adopted": row[6],
        }
        for row in rows
    }


def _assert_database_consistent(manifest: Manifest, applied: dict[str, dict[str, Any]]) -> None:
    expected = {migration.version: migration for migration in manifest.migrations}
    unknown = sorted(set(applied) - set(expected))
    if unknown:
        raise MigrationError(f"database contains unknown migration versions: {unknown}")
    for version, record in applied.items():
        migration = expected[version]
        if record["checksum_sha256"] != migration.checksum_sha256:
            raise MigrationError(
                f"applied checksum mismatch for {version}: "
                f"database={record['checksum_sha256']} manifest={migration.checksum_sha256}"
            )


def migration_status(manifest: Manifest, connection: Any) -> list[dict[str, Any]]:
    applied = _applied(connection)
    _assert_database_consistent(manifest, applied)
    return [
        {
            "version": migration.version,
            "name": migration.name,
            "checksum_sha256": migration.checksum_sha256,
            "state": "applied" if migration.version in applied else "pending",
            "record": applied.get(migration.version),
        }
        for migration in manifest.migrations
    ]


def apply_migrations(manifest: Manifest, connection: Any) -> list[str]:
    connection.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (LOCK_KEY,))
    applied_now: list[str] = []
    try:
        _create_ledger(connection)
        applied = _applied(connection)
        _assert_database_consistent(manifest, applied)
        for migration in manifest.migrations:
            if migration.version in applied:
                continue
            started = time.perf_counter()
            with connection.transaction():
                connection.execute(render_sql(migration, manifest.path.parent))
                elapsed_ms = round((time.perf_counter() - started) * 1000)
                connection.execute(
                    """
                    INSERT INTO public.sundae_schema_migrations
                        (version, name, checksum_sha256, execution_ms, runner_version)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        migration.version,
                        migration.name,
                        migration.checksum_sha256,
                        elapsed_ms,
                        RUNNER_VERSION,
                    ),
                )
            applied_now.append(migration.version)
    finally:
        connection.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (LOCK_KEY,))
    return applied_now


def _fingerprint_failures(connection: Any, fingerprint: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    for relation in fingerprint.get("relations", []):
        exists = connection.execute("SELECT to_regclass(%s) IS NOT NULL", (relation,)).fetchone()[0]
        if not exists:
            failures.append(f"missing relation {relation}")
    for table, columns in fingerprint.get("columns", {}).items():
        for column in columns:
            exists = connection.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = %s AND column_name = %s
                )
                """,
                (table, column),
            ).fetchone()[0]
            if not exists:
                failures.append(f"missing column public.{table}.{column}")
    for function in fingerprint.get("functions", []):
        exists = connection.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM pg_proc p
                JOIN pg_namespace n ON n.oid = p.pronamespace
                WHERE n.nspname = 'public' AND p.proname = %s
            )
            """,
            (function,),
        ).fetchone()[0]
        if not exists:
            failures.append(f"missing function public.{function}")
    for bucket_id, expected_public in fingerprint.get("storage_buckets", {}).items():
        row = connection.execute(
            "SELECT public FROM storage.buckets WHERE id = %s",
            (bucket_id,),
        ).fetchone()
        if row is None:
            failures.append(f"missing storage bucket {bucket_id}")
        elif bool(row[0]) is not bool(expected_public):
            failures.append(
                f"storage bucket {bucket_id} public={bool(row[0])}, "
                f"expected {bool(expected_public)}"
            )
    return failures


def adopt_existing(manifest: Manifest, connection: Any) -> list[str]:
    connection.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (LOCK_KEY,))
    try:
        if _ledger_exists(connection) and _applied(connection):
            raise MigrationError("cannot adopt: migration ledger is not empty")
        failures = _fingerprint_failures(connection, manifest.fingerprint)
        if failures:
            raise MigrationError("schema fingerprint mismatch: " + "; ".join(failures))
        _create_ledger(connection)
        with connection.transaction():
            for migration in manifest.migrations:
                connection.execute(
                    """
                    INSERT INTO public.sundae_schema_migrations
                        (version, name, checksum_sha256, execution_ms, runner_version, adopted)
                    VALUES (%s, %s, %s, 0, %s, true)
                    """,
                    (
                        migration.version,
                        migration.name,
                        migration.checksum_sha256,
                        RUNNER_VERSION,
                    ),
                )
        return [migration.version for migration in manifest.migrations]
    finally:
        connection.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (LOCK_KEY,))


def _database_url(cli_value: str | None) -> str:
    value = cli_value or os.getenv("SUPABASE_DB_URL")
    if not value:
        raise MigrationError("SUPABASE_DB_URL or --database-url is required")
    return value


def _print(rows: Iterable[Any], as_json: bool) -> None:
    values = list(rows)
    if as_json:
        print(json.dumps(values, indent=2, sort_keys=True, default=str))
        return
    for value in values:
        if isinstance(value, dict):
            print(f"{value['version']} {value['state']:<7} {value['name']}")
        else:
            print(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "plan", "status", "apply", "adopt-existing"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--database-url")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        if args.command == "verify":
            _print(
                ({"version": item.version, "name": item.name, "state": "verified"} for item in manifest.migrations),
                args.json,
            )
            return 0
        with _connect(_database_url(args.database_url)) as connection:
            if args.command in {"plan", "status"}:
                _print(migration_status(manifest, connection), args.json)
            elif args.command == "apply":
                applied = apply_migrations(manifest, connection)
                _print(applied or ["no-op"], args.json)
            else:
                _print(adopt_existing(manifest, connection), args.json)
        return 0
    except (MigrationError, OSError, ValueError) as exc:
        print(f"migration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
