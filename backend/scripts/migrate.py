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
from urllib.parse import urlparse


RUNNER_VERSION = "1"
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "migrations" / "manifest.json"
DEFAULT_CLEAN_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "migrations"
    / "clean_bootstrap_manifest.json"
)
VERSION_RE = re.compile(r"^[0-9]{8}_[0-9]{4}$")
TOP_LEVEL_TX_RE = re.compile(r"^\s*(?:BEGIN|COMMIT)\s*;\s*(?:--.*)?$", re.IGNORECASE)
LOCK_KEY = "sundae-schema-migrations-v1"
LEGACY_LINEAGE = "legacy_audit"
CLEAN_BOOTSTRAP_LINEAGE = "clean_bootstrap_v2"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
APPLICATION_RELATIONS = (
    "organizations",
    "users",
    "user_profiles",
    "org_members",
    "org_invitations",
    "bots",
    "documents",
    "document_parent_chunks",
    "document_child_chunks",
    "chat_sessions",
    "chat_messages",
    "org_access_groups",
    "org_access_group_members",
    "bot_access_groups",
    "ingestion_workers",
    "document_ingestion_attempts",
    "document_title_identities",
    "sundae_schema_migrations",
)


class MigrationError(RuntimeError):
    """Raised when a migration contract or database state is unsafe."""


@dataclass(frozen=True)
class Migration:
    version: str
    name: str
    checksum_sha256: str
    sources: tuple[Path, ...]
    actual_checksum_sha256: str | None = None
    integrity_status: str = "VERIFIED"


@dataclass(frozen=True)
class Manifest:
    path: Path
    migrations: tuple[Migration, ...]
    fingerprint: dict[str, Any]
    lineage: str = LEGACY_LINEAGE
    integrity_status: str = "VERIFIED"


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


def load_manifest(
    path: Path = DEFAULT_MANIFEST,
    *,
    allow_checksum_mismatch: bool = False,
) -> Manifest:
    path = path.resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("format_version") != 1:
        raise MigrationError("manifest format_version must be 1")
    lineage = str(raw.get("lineage", LEGACY_LINEAGE))
    if lineage not in {LEGACY_LINEAGE, CLEAN_BOOTSTRAP_LINEAGE}:
        raise MigrationError(f"unsupported migration lineage: {lineage!r}")
    if allow_checksum_mismatch and lineage != LEGACY_LINEAGE:
        raise MigrationError("checksum mismatches may only be audited on the legacy lineage")

    migrations: list[Migration] = []
    seen: set[str] = set()
    manifest_integrity_status = "VERIFIED"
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
        migration_probe = Migration(version, name, checksum, sources)
        actual = migration_checksum(migration_probe, path.parent)
        if actual != checksum:
            if not allow_checksum_mismatch:
                raise MigrationError(
                    f"checksum mismatch for {version}: manifest={checksum} actual={actual}"
                )
            migration_integrity_status = "HISTORICAL_INTEGRITY_UNRESOLVED"
            manifest_integrity_status = "HISTORICAL_INTEGRITY_UNRESOLVED"
        else:
            migration_integrity_status = "VERIFIED"
        migration = Migration(
            version,
            name,
            checksum,
            sources,
            actual_checksum_sha256=actual,
            integrity_status=migration_integrity_status,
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
    return Manifest(
        path,
        tuple(migrations),
        fingerprint,
        lineage=lineage,
        integrity_status=manifest_integrity_status,
    )


def audit_legacy_manifest(path: Path = DEFAULT_MANIFEST) -> Manifest:
    """Load legacy history while preserving, rather than hiding, anomalies."""

    manifest = load_manifest(path, allow_checksum_mismatch=True)
    if manifest.lineage != LEGACY_LINEAGE:
        raise MigrationError("legacy audit requires the legacy_audit lineage")
    return manifest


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


def apply_migrations(
    manifest: Manifest,
    connection: Any,
    *,
    fresh_only: bool = False,
) -> list[str]:
    if manifest.integrity_status != "VERIFIED":
        raise MigrationError(
            f"cannot execute manifest with integrity status {manifest.integrity_status}"
        )
    if manifest.lineage == CLEAN_BOOTSTRAP_LINEAGE and not fresh_only:
        raise MigrationError(
            "clean bootstrap requires the explicit bootstrap-fresh command"
        )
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
    for extension in fingerprint.get("extensions", []):
        exists = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = %s)",
            (extension,),
        ).fetchone()[0]
        if not exists:
            failures.append(f"missing extension {extension}")
    for relation in fingerprint.get("relations", []):
        exists = connection.execute("SELECT to_regclass(%s) IS NOT NULL", (relation,)).fetchone()[0]
        if not exists:
            failures.append(f"missing relation {relation}")
    for table, columns in fingerprint.get("columns", {}).items():
        if "." in table:
            table_schema, table_name = table.split(".", 1)
        else:
            table_schema, table_name = "public", table
        for column in columns:
            exists = connection.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = %s AND table_name = %s AND column_name = %s
                )
                """,
                (table_schema, table_name, column),
            ).fetchone()[0]
            if not exists:
                failures.append(f"missing column {table_schema}.{table_name}.{column}")
    for function in fingerprint.get("functions", []):
        if "." in function:
            function_schema, function_name = function.split(".", 1)
        else:
            function_schema, function_name = "public", function
        exists = connection.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM pg_proc p
                JOIN pg_namespace n ON n.oid = p.pronamespace
                WHERE n.nspname = %s AND p.proname = %s
            )
            """,
            (function_schema, function_name),
        ).fetchone()[0]
        if not exists:
            failures.append(f"missing function {function_schema}.{function_name}")
    for index in fingerprint.get("indexes", []):
        if "." in index:
            index_schema, index_name = index.split(".", 1)
        else:
            index_schema, index_name = "public", index
        exists = connection.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s AND c.relname = %s
            )
            """,
            (index_schema, index_name),
        ).fetchone()[0]
        if not exists:
            failures.append(f"missing index {index_schema}.{index_name}")
    for constraint in fingerprint.get("constraints", []):
        table = str(constraint.get("table", "public"))
        if "." in table:
            table_schema, table_name = table.split(".", 1)
        else:
            table_schema, table_name = "public", table
        name = str(constraint.get("name", ""))
        exists = connection.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM pg_constraint con
                JOIN pg_class rel ON rel.oid = con.conrelid
                JOIN pg_namespace n ON n.oid = rel.relnamespace
                WHERE n.nspname = %s AND rel.relname = %s AND con.conname = %s
            )
            """,
            (table_schema, table_name, name),
        ).fetchone()[0]
        if not exists:
            failures.append(f"missing constraint {table_schema}.{table_name}.{name}")
    for policy in fingerprint.get("policies", []):
        table = str(policy.get("table", "public"))
        if "." in table:
            table_schema, table_name = table.split(".", 1)
        else:
            table_schema, table_name = "public", table
        policy_name = str(policy.get("name", ""))
        exists = connection.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM pg_policies
                WHERE schemaname = %s AND tablename = %s AND policyname = %s
            )
            """,
            (table_schema, table_name, policy_name),
        ).fetchone()[0]
        if not exists:
            failures.append(f"missing policy {table_schema}.{table_name}.{policy_name}")
    for grant in fingerprint.get("grants", []):
        table = str(grant.get("table", "public"))
        if "." in table:
            table_schema, table_name = table.split(".", 1)
        else:
            table_schema, table_name = "public", table
        grantee = str(grant.get("grantee", ""))
        for privilege in grant.get("privileges", []):
            exists = connection.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.role_table_grants
                    WHERE table_schema = %s
                      AND table_name = %s
                      AND grantee = %s
                      AND privilege_type = %s
                )
                """,
                (table_schema, table_name, grantee, privilege),
            ).fetchone()[0]
            if not exists:
                failures.append(
                    f"missing grant {grantee} {privilege} on {table_schema}.{table_name}"
                )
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


def _query_records(connection: Any, query: str, parameters: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    cursor = connection.execute(query, parameters) if parameters else connection.execute(query)
    columns = [getattr(item, "name", item[0]) for item in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def schema_fingerprint(connection: Any) -> dict[str, Any]:
    """Return a deterministic semantic fingerprint for the public schema."""

    components = {
        "extensions": _query_records(
            connection,
            """
            SELECT extname AS name, extversion AS version
            FROM pg_extension
            ORDER BY extname
            """,
        ),
        "relations": _query_records(
            connection,
            """
            SELECT n.nspname AS schema,
                   c.relname AS name,
                   c.relkind AS kind
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public'
              AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
            ORDER BY n.nspname, c.relname
            """,
        ),
        "columns": _query_records(
            connection,
            """
            SELECT table_schema AS schema,
                   table_name AS table,
                   column_name AS name,
                   data_type,
                   udt_schema,
                   udt_name,
                   is_nullable,
                   column_default,
                   character_maximum_length,
                   numeric_precision,
                   numeric_scale
            FROM information_schema.columns
            WHERE table_schema = 'public'
            ORDER BY table_schema, table_name, column_name
            """,
        ),
        "functions": _query_records(
            connection,
            """
            SELECT n.nspname AS schema,
                   p.proname AS name,
                   pg_get_function_identity_arguments(p.oid) AS arguments,
                   pg_get_function_result(p.oid) AS result,
                   p.prokind AS kind
            FROM pg_proc p
            JOIN pg_namespace n ON n.oid = p.pronamespace
            WHERE n.nspname = 'public'
              AND p.prokind IN ('f', 'p')
            ORDER BY n.nspname, p.proname,
                     pg_get_function_identity_arguments(p.oid)
            """,
        ),
        "indexes": _query_records(
            connection,
            """
            SELECT schemaname AS schema,
                   tablename AS table,
                   indexname AS name,
                   indexdef
            FROM pg_indexes
            WHERE schemaname = 'public'
            ORDER BY schemaname, tablename, indexname
            """,
        ),
        "constraints": _query_records(
            connection,
            """
            SELECT n.nspname AS schema,
                   rel.relname AS table,
                   con.conname AS name,
                   con.contype AS type,
                   pg_get_constraintdef(con.oid, true) AS definition
            FROM pg_constraint con
            JOIN pg_class rel ON rel.oid = con.conrelid
            JOIN pg_namespace n ON n.oid = rel.relnamespace
            WHERE n.nspname = 'public'
            ORDER BY n.nspname, rel.relname, con.conname
            """,
        ),
        "grants": _query_records(
            connection,
            """
            SELECT table_schema AS schema,
                   table_name AS table,
                   grantee,
                   privilege_type
            FROM information_schema.role_table_grants
            WHERE table_schema = 'public'
            ORDER BY table_schema, table_name, grantee, privilege_type
            """,
        ),
        "policies": _query_records(
            connection,
            """
            SELECT schemaname AS schema,
                   tablename AS table,
                   policyname AS name,
                   permissive,
                   roles,
                   cmd,
                   qual,
                   with_check
            FROM pg_policies
            WHERE schemaname = 'public'
            ORDER BY schemaname, tablename, policyname
            """,
        ),
    }
    canonical = json.dumps(
        components,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return {
        "algorithm": "sha256",
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "components": components,
        "volatile_metadata_ignored": [
            "oid",
            "creation_timestamps",
            "non_semantic_physical_order",
        ],
    }


def _assert_loopback_database_url(database_url: str) -> None:
    parsed = urlparse(database_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"postgres", "postgresql"} or host not in LOOPBACK_HOSTS:
        raise MigrationError(
            "clean bootstrap requires a PostgreSQL URL targeting 127.0.0.1, localhost, or ::1"
        )


def _assert_fresh_database(connection: Any) -> None:
    existing: list[str] = []
    for relation in APPLICATION_RELATIONS:
        row = connection.execute(
            "SELECT to_regclass(%s) IS NOT NULL",
            (f"public.{relation}",),
        ).fetchone()
        if row and row[0]:
            existing.append(relation)
    if existing:
        raise MigrationError(
            "clean bootstrap requires an empty/disposable database; existing Sundae relations: "
            + ", ".join(existing)
        )


def bootstrap_fresh(manifest: Manifest, connection: Any, database_url: str) -> dict[str, Any]:
    if manifest.lineage != CLEAN_BOOTSTRAP_LINEAGE:
        raise MigrationError("bootstrap-fresh requires the clean_bootstrap_v2 lineage")
    _assert_loopback_database_url(database_url)
    _assert_fresh_database(connection)
    applied = apply_migrations(manifest, connection, fresh_only=True)
    failures = _fingerprint_failures(connection, manifest.fingerprint)
    if failures:
        raise MigrationError("post-bootstrap schema fingerprint mismatch: " + "; ".join(failures))
    return {
        "lineage": manifest.lineage,
        "manifest": str(manifest.path),
        "applied": applied,
        "schema_contract": "verified",
        "schema_fingerprint": schema_fingerprint(connection),
        "fixture_rows_injected": False,
    }


def adopt_existing(manifest: Manifest, connection: Any) -> list[str]:
    if manifest.lineage != LEGACY_LINEAGE:
        raise MigrationError("adopt-existing is restricted to the legacy audit lineage")
    if manifest.integrity_status != "VERIFIED":
        raise MigrationError("cannot adopt a manifest with unresolved checksum integrity")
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
            if {"version", "state", "name"}.issubset(value):
                print(f"{value['version']} {value['state']:<7} {value['name']}")
            else:
                print(json.dumps(value, indent=2, sort_keys=True, default=str))
        else:
            print(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "verify",
            "audit-legacy",
            "verify-clean",
            "plan",
            "status",
            "apply",
            "bootstrap-fresh",
            "fingerprint",
            "adopt-existing",
        ),
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--database-url")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        manifest_path = args.manifest
        if args.command in {"verify-clean", "bootstrap-fresh"} and manifest_path == DEFAULT_MANIFEST:
            manifest_path = DEFAULT_CLEAN_MANIFEST

        if args.command == "audit-legacy":
            manifest = audit_legacy_manifest(manifest_path)
            _print(
                (
                    {
                        "version": item.version,
                        "name": item.name,
                        "state": item.integrity_status.lower(),
                        "declared_checksum_sha256": item.checksum_sha256,
                        "actual_checksum_sha256": item.actual_checksum_sha256,
                        "lineage": manifest.lineage,
                    }
                    for item in manifest.migrations
                ),
                args.json,
            )
            return 0

        manifest = load_manifest(manifest_path)
        if args.command == "verify":
            _print(
                ({"version": item.version, "name": item.name, "state": "verified"} for item in manifest.migrations),
                args.json,
            )
            return 0
        if args.command == "verify-clean":
            if manifest.lineage != CLEAN_BOOTSTRAP_LINEAGE:
                raise MigrationError("verify-clean requires the clean_bootstrap_v2 lineage")
            _print(
                (
                    {
                        "version": item.version,
                        "name": item.name,
                        "state": "verified",
                        "lineage": manifest.lineage,
                    }
                    for item in manifest.migrations
                ),
                args.json,
            )
            return 0
        with _connect(_database_url(args.database_url)) as connection:
            if args.command in {"plan", "status"}:
                _print(migration_status(manifest, connection), args.json)
            elif args.command == "apply":
                applied = apply_migrations(manifest, connection)
                _print(applied or ["no-op"], args.json)
            elif args.command == "bootstrap-fresh":
                result = bootstrap_fresh(
                    manifest,
                    connection,
                    _database_url(args.database_url),
                )
                _print([result], args.json)
            elif args.command == "fingerprint":
                _print([schema_fingerprint(connection)], args.json)
            else:
                _print(adopt_existing(manifest, connection), args.json)
        return 0
    except (MigrationError, OSError, ValueError) as exc:
        print(f"migration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
