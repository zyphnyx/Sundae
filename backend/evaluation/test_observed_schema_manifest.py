"""Read-only admin catalog custody; declared migrations cannot replace it."""
from datetime import datetime, timedelta, timezone
import hashlib
import json

import pytest

from evaluation.capture_runtime_manifest import validate_observed_schema_manifest


NOW = datetime(2026, 10, 5, 12, 0, tzinfo=timezone.utc)
PROJECT = "syntheticdevelopment"


def manifest(domain):
    components = {"relations": [{"name": domain + "_records", "rls": True}],
                  "functions": [], "policies": [], "columns": [], "constraints": [],
                  "indexes": [], "triggers": [], "extensions": []}
    canonical = json.dumps(components, ensure_ascii=False)
    return {"format_version": 1, "artifact_type": "observed_deployed_schema",
            "provider": "supabase_admin_sql", "project_id": PROJECT,
            "captured_at": (NOW - timedelta(seconds=30)).isoformat(),
            "algorithm": "PostgreSQL17_jsonb_sha256_v1", "components": components,
            "canonical_catalog_utf8": canonical,
            "deployed_schema_fingerprint": hashlib.sha256(canonical.encode()).hexdigest()}


def write(tmp_path, value):
    path = tmp_path / "observed-catalog.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


@pytest.mark.parametrize("domain", ["harbor", "greenhouse"])
def test_recent_observed_catalog_is_bound_to_exact_project_and_server_bytes(tmp_path, domain):
    value = manifest(domain)
    result = validate_observed_schema_manifest(write(tmp_path, value),
        supabase_url=f"https://{PROJECT}.supabase.co", now=NOW)
    assert result["deployed_schema_fingerprint"] == value["deployed_schema_fingerprint"]
    assert result["schema_provenance_kind"] == "observed_admin_catalog_manifest"
    assert "components" not in result and "canonical_catalog_utf8" not in result


@pytest.mark.parametrize("change", [
    {"project_id": "anotherdevelopment"},
    {"captured_at": (NOW - timedelta(minutes=6)).isoformat()},
    {"captured_at": (NOW + timedelta(minutes=2)).isoformat()},
    {"captured_at": "2026-10-05T12:00:00"},
    {"deployed_schema_fingerprint": "a" * 64},
    {"canonical_catalog_utf8": "{}"},
    {"components": {}},
    {"algorithm": "declared_migrations"},
    {"artifact_type": "declared_migration_manifest"},
    {"provider": "self_declared"},
])
def test_stale_wrong_project_or_tampered_catalog_fails_closed(tmp_path, change):
    with pytest.raises(ValueError):
        validate_observed_schema_manifest(write(tmp_path, {**manifest("harbor"), **change}),
            supabase_url=f"https://{PROJECT}.supabase.co", now=NOW)


def test_declared_migrations_are_not_observed_schema(tmp_path):
    with pytest.raises(ValueError):
        validate_observed_schema_manifest(write(tmp_path, {"format_version": 1, "migrations": []}),
            supabase_url=f"https://{PROJECT}.supabase.co", now=NOW)
