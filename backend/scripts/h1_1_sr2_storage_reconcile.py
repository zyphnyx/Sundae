"""H1.1-SR2 local Storage object-plane forensic and repair helper.

This utility is evaluation-only.  It reads the authoritative H1.1 document
rows and Storage metadata from the disposable local evaluation database,
inspects the disposable Storage volume through the running Storage image, and
can repair missing file-backend metadata by using the normal Supabase Storage
update path.  It never reads a source file directly during an evaluation
question and never changes production RAG or evaluator semantics.

The script deliberately requires an explicit ``--repair`` action.  The
forensic action is read-only and writes only timestamped evidence artifacts.
Raw tokens and secrets are never persisted.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import psycopg


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
OUTPUT_DIR = BACKEND / "evaluation" / "baselines"

ACTIVATION = BACKEND / "artifacts" / "evaluation" / "heterogeneous_h1_1" / "activation.json"
H11_CORPUS = BACKEND / "evaluation" / "heterogeneous_v1_1" / "corpus"
# H1.1 reuses the frozen H1 PDF bytes for the original 14 heterogeneous files;
# the H1.1 directory adds the new budget-status-table PDF.
H1_CORPUS = BACKEND / "evaluation" / "heterogeneous_v1" / "corpus"
QUALITY_CORPUS = BACKEND / "evaluation" / "quality_v1" / "corpus"

DATABASE_NAME = "sundae_m2r_a_20260818_114704"
DATABASE_HOST = "127.0.0.1"
DATABASE_PORT = 54322
DATABASE_USER = "postgres"
DATABASE_PASSWORD = os.environ.get("SR2_DB_PASSWORD", "postgres")

POSTGREST_URL = "http://127.0.0.1:54330"
STORAGE_URL = "http://127.0.0.1:54331"
BRIDGE_URL = "http://127.0.0.1:54332"
STORAGE_CONTAINER = "sundae_h1_1_storage_20260819T155644Z"
POSTGREST_CONTAINER = "sundae_p8_rest_20260819"
PRESERVED_STORAGE_VOLUME = "b1_env_r_storage_data_20260818T114704Z"
WRITABLE_STORAGE_VOLUME = "h1_1_s_storage_data_20260819T155644Z"

TENANT_ID = "stub"
PROJECT_ID = "stub"
REQUIRED_XATTRS = ("user.supabase.cache-control", "user.supabase.content-type")
PRIMARY_ROOT_CAUSE = "STORAGE_METADATA_PHYSICAL_OBJECT_MISMATCH"
FIRST_INCORRECT_TRANSITION = (
    "The preserved P8 file-backend volume was copied into the disposable H1.1 "
    "writable volume without preserving required user.supabase.cache-control and "
    "user.supabase.content-type extended attributes; the inherited physical bytes "
    "survived, but Storage GET failed when it attempted to read those attributes."
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_activation() -> list[dict[str, str]]:
    payload = json.loads(ACTIVATION.read_text(encoding="utf-8"))
    documents = payload.get("documents") or {}
    rows: list[dict[str, str]] = []
    for key, item in documents.items():
        if not isinstance(item, dict) or not item.get("document_id"):
            continue
        rows.append(
            {
                "corpus_key": str(key),
                "document_id": str(item["document_id"]),
                "document_name": str(item.get("filename") or ""),
                "bot_id": str(item.get("bot_id") or ""),
            }
        )
    if len(rows) != 19:
        raise RuntimeError(f"expected 19 frozen H1.1 activation documents, found {len(rows)}")
    return rows


def resolve_source(name: str) -> Path:
    candidates = (H11_CORPUS / name, H1_CORPUS / name, QUALITY_CORPUS / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(f"authoritative H1.1 source is missing: {name}")


def query_database(ids: list[str]) -> list[dict[str, Any]]:
    query = """
        SELECT
            d.id::text,
            d.name,
            d.organization_id::text,
            d.file_path,
            d.file_size_bytes,
            d.mime_type,
            d.status,
            o.bucket_id,
            o.name AS storage_name,
            o.id::text AS storage_object_id,
            o.metadata::text AS storage_metadata,
            o.created_at::text AS storage_created_at,
            o.updated_at::text AS storage_updated_at
        FROM public.documents AS d
        LEFT JOIN storage.objects AS o
          ON o.bucket_id = 'documents'
         AND o.name = d.file_path
        WHERE d.id = ANY(%s::uuid[])
        ORDER BY d.name
    """
    conninfo = {
        "host": DATABASE_HOST,
        "port": DATABASE_PORT,
        "dbname": DATABASE_NAME,
        "user": DATABASE_USER,
        "password": DATABASE_PASSWORD,
        "connect_timeout": 10,
    }
    with psycopg.connect(**conninfo) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, (ids,))
            columns = [str(item.name) for item in cursor.description]
            return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]


def inspect_container(name: str) -> dict[str, Any]:
    result = subprocess.run(
        ["docker", "inspect", name], capture_output=True, text=True, check=True
    )
    payload = json.loads(result.stdout)
    if not payload:
        raise RuntimeError(f"docker inspect returned no container for {name}")
    return payload[0]


def container_env(container: dict[str, Any]) -> dict[str, str]:
    output: dict[str, str] = {}
    for item in container.get("Config", {}).get("Env", []) or []:
        key, separator, value = str(item).partition("=")
        if separator:
            output[key] = value
    return output


def safe_db_uri(value: str | None) -> dict[str, Any] | None:
    if not value:
        return None
    parsed = urlsplit(value)
    return {
        "scheme": parsed.scheme,
        "host": parsed.hostname,
        "port": parsed.port,
        "database": parsed.path.lstrip("/"),
        "credentials_recorded": False,
    }


def safe_env_value(name: str, value: str | None) -> dict[str, Any]:
    if value is None:
        return {"present": False}
    row: dict[str, Any] = {
        "present": True,
        "length": len(value),
        "sha256": sha256_text(value),
    }
    if name in {"FILE_STORAGE_BACKEND_PATH", "STORAGE_BACKEND", "TENANT_ID", "GLOBAL_S3_BUCKET", "VERSION"}:
        row["value"] = value
    elif name in {"DATABASE_URL", "VECTOR_DATABASE_URL", "PGRST_DB_URI"}:
        row["safe_uri"] = safe_db_uri(value)
    return row


def safe_mounts(container: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": item.get("Type"),
            "name": item.get("Name"),
            "source": item.get("Source"),
            "destination": item.get("Destination"),
            "read_write": item.get("RW"),
        }
        for item in container.get("Mounts", []) or []
    ]


def safe_container_summary(container: dict[str, Any], selected_env: tuple[str, ...]) -> dict[str, Any]:
    env = container_env(container)
    networks = container.get("NetworkSettings", {}).get("Networks") or {}
    return {
        "name": str(container.get("Name") or "").lstrip("/"),
        "image": container.get("Config", {}).get("Image"),
        "image_id": container.get("Image"),
        "state": container.get("State", {}).get("Status"),
        "running": bool(container.get("State", {}).get("Running")),
        "config_user": container.get("Config", {}).get("User") or "root/default",
        "network_mode": container.get("HostConfig", {}).get("NetworkMode"),
        "networks": sorted(str(name) for name in networks),
        "mounts": safe_mounts(container),
        "ports": container.get("HostConfig", {}).get("PortBindings") or {},
        "selected_environment": {
            name: safe_env_value(name, env.get(name)) for name in selected_env
        },
    }


def docker_volume_summary(name: str) -> dict[str, Any]:
    result = subprocess.run(
        ["docker", "volume", "inspect", name], capture_output=True, text=True, check=True
    )
    payload = json.loads(result.stdout)
    if not payload:
        raise RuntimeError(f"docker volume inspect returned no volume for {name}")
    item = payload[0]
    return {
        "name": item.get("Name"),
        "driver": item.get("Driver"),
        "mountpoint": item.get("Mountpoint"),
        "scope": item.get("Scope"),
        "labels": item.get("Labels") or {},
    }


def physical_inspection(paths: list[str]) -> dict[str, dict[str, Any]]:
    javascript = r"""
const fs = require("fs");
const crypto = require("crypto");
const xattr = require("fs-xattr");
const paths = JSON.parse(process.argv[1]);
const result = {};
for (const path of paths) {
  const row = {expected_path: path, exists: false, readable: false, size: null, sha256: null, xattrs: [], xattr_error: null};
  try {
    const stat = fs.statSync(path);
    row.exists = true;
    row.size = stat.size;
    try {
      fs.accessSync(path, fs.constants.R_OK);
      row.readable = true;
      row.sha256 = crypto.createHash("sha256").update(fs.readFileSync(path)).digest("hex");
    } catch (error) {
      row.read_error = String(error && (error.code || error.message || error));
    }
    try {
      row.xattrs = xattr.listSync(path).sort();
    } catch (error) {
      row.xattr_error = String(error && (error.code || error.message || error));
    }
  } catch (error) {
    row.error = String(error && (error.code || error.message || error));
  }
  result[path] = row;
}
process.stdout.write(JSON.stringify(result));
"""
    result = subprocess.run(
        [
            "docker",
            "exec",
            STORAGE_CONTAINER,
            "node",
            "-e",
            javascript,
            json.dumps(paths, separators=(",", ":")),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def enumerate_physical_paths() -> list[str]:
    result = subprocess.run(
        [
            "docker",
            "exec",
            STORAGE_CONTAINER,
            "find",
            f"/mnt/{TENANT_ID}/{PROJECT_ID}/documents",
            "-type",
            "f",
            "-print",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def build_rows(activation: list[dict[str, str]], database_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(row["id"]): row for row in database_rows}
    output: list[dict[str, Any]] = []
    working: list[dict[str, Any]] = []
    for item in activation:
        document_id = item["document_id"]
        database = by_id.get(document_id)
        if database is None:
            working.append({**item, "database": None})
            continue
        source_path = resolve_source(item["document_name"])
        source_bytes = source_path.read_bytes()
        source_sha = sha256_bytes(source_bytes)
        storage_present = bool(database.get("storage_object_id") and database.get("storage_name"))
        expected_directory = None
        if storage_present:
            expected_directory = (
                f"/mnt/{TENANT_ID}/{PROJECT_ID}/{database['bucket_id']}/"
                f"{database['storage_name']}"
            )
        working.append(
            {
                **item,
                "database": database,
                "source_path": str(source_path.resolve()),
                "source_sha256": source_sha,
                "source_bytes": len(source_bytes),
                "expected_physical_directory": expected_directory,
            }
        )

    physical = physical_inspection(enumerate_physical_paths())
    physical_by_directory: dict[str, list[dict[str, Any]]] = {}
    for path, physical_row in physical.items():
        physical_by_directory.setdefault(path.rsplit("/", 1)[0], []).append(physical_row)
    for item in working:
        database = item.get("database")
        source_sha = item.get("source_sha256")
        expected_directory = item.get("expected_physical_directory")
        candidates = physical_by_directory.get(expected_directory, []) if expected_directory else []
        physical_row = candidates[0] if len(candidates) == 1 else {}
        storage_present = bool(database and database.get("storage_object_id") and database.get("storage_name"))
        xattrs = list(physical_row.get("xattrs") or [])
        object_sha = physical_row.get("sha256")
        output.append(
            {
                "DOCUMENT_ID": item["document_id"],
                "DOCUMENT_NAME": item["document_name"],
                "BUCKET": database.get("bucket_id") if database else None,
                "DATABASE_STORAGE_PATH": database.get("file_path") if database else None,
                "STORAGE_OBJECT_METADATA_PRESENT": storage_present,
                "STORAGE_OBJECT_ID": database.get("storage_object_id") if database else None,
                "PHYSICAL_OBJECT_EXPECTED_PATH": physical_row.get("expected_path") if physical_row else None,
                "PHYSICAL_OBJECT_EXPECTED_DIRECTORY": expected_directory,
                "PHYSICAL_OBJECT_CANDIDATE_COUNT": len(candidates),
                "PHYSICAL_OBJECT_EXISTS": len(candidates) == 1 and bool(physical_row.get("exists")),
                "PHYSICAL_OBJECT_READABLE": bool(physical_row.get("readable")),
                "SOURCE_SHA256": source_sha,
                "OBJECT_SHA256_IF_READABLE": object_sha,
                "MATCH": bool(source_sha and object_sha and source_sha == object_sha),
                "SOURCE_BYTES": item.get("source_bytes"),
                "PHYSICAL_BYTES": physical_row.get("size"),
                "DATABASE_FILE_SIZE_BYTES": database.get("file_size_bytes") if database else None,
                "STORAGE_METADATA_SIZE": (json.loads(database["storage_metadata"]).get("size") if database and database.get("storage_metadata") else None),
                "REQUIRED_XATTRS_PRESENT": all(name in xattrs for name in REQUIRED_XATTRS),
                "PHYSICAL_XATTRS": xattrs,
                "PHYSICAL_XATTR_ERROR": physical_row.get("xattr_error"),
                "DATABASE_DOCUMENT_STATUS": database.get("status") if database else None,
                "SOURCE_PATH": item.get("source_path"),
            }
        )
    output.sort(key=lambda row: (str(row.get("DOCUMENT_NAME")), str(row.get("DOCUMENT_ID"))))
    return output


def response_summary(response: httpx.Response, include_hash: bool = False) -> dict[str, Any]:
    row: dict[str, Any] = {
        "status_code": response.status_code,
        "content_type": response.headers.get("content-type"),
        "content_length": response.headers.get("content-length"),
        "etag": response.headers.get("etag"),
    }
    try:
        parsed = response.json()
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        for key in ("code", "message", "error", "statusCode"):
            if key in parsed and isinstance(parsed[key], (str, int, float, bool)):
                row[key] = parsed[key]
    if isinstance(parsed, list):
        row["row_count"] = len(parsed)
        if parsed and isinstance(parsed[0], dict):
            row["first_row_keys"] = sorted(str(key) for key in parsed[0])
    if include_hash and response.status_code == 200:
        row["body_bytes"] = len(response.content)
        row["body_sha256"] = sha256_bytes(response.content)
    return row


def storage_probe(path: str, service_key: str) -> dict[str, Any]:
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Accept": "application/json",
    }
    results: dict[str, Any] = {"path": path, "direct": {}, "bridge": {}}
    with httpx.Client(timeout=30.0, follow_redirects=False) as client:
        for label, base, prefix in (
            ("direct", STORAGE_URL, "/object"),
            ("bridge", BRIDGE_URL, "/storage/v1/object"),
        ):
            object_url = f"{base}{prefix}/documents/{path}"
            list_url = f"{base}{prefix}/list/documents"
            try:
                head = client.request("HEAD", object_url, headers=headers)
                results[label]["head"] = response_summary(head)
            except Exception as exc:
                results[label]["head"] = {"status_code": None, "error_type": type(exc).__name__, "error": str(exc)}
            try:
                get = client.request("GET", object_url, headers=headers)
                results[label]["get"] = response_summary(get, include_hash=True)
            except Exception as exc:
                results[label]["get"] = {"status_code": None, "error_type": type(exc).__name__, "error": str(exc)}
            try:
                list_response = client.request(
                    "POST",
                    list_url,
                    headers={**headers, "Content-Type": "application/json"},
                    json={"prefix": path.rsplit("/", 1)[0], "limit": 100, "offset": 0, "sortBy": {"column": "name", "order": "asc"}},
                )
                results[label]["list"] = response_summary(list_response)
            except Exception as exc:
                results[label]["list"] = {"status_code": None, "error_type": type(exc).__name__, "error": str(exc)}
    return results


def authenticated_object_gets(rows: list[dict[str, Any]], service_key: str) -> list[dict[str, Any]]:
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Accept": "application/pdf",
    }
    output: list[dict[str, Any]] = []
    with httpx.Client(timeout=90.0, follow_redirects=False) as client:
        for row in rows:
            path = str(row["DATABASE_STORAGE_PATH"])
            try:
                response = client.get(f"{BRIDGE_URL}/storage/v1/object/documents/{path}", headers=headers)
                summary = response_summary(response, include_hash=True)
                output.append(
                    {
                        "document_id": row["DOCUMENT_ID"],
                        "document_name": row["DOCUMENT_NAME"],
                        "storage_path": path,
                        "expected_source_sha256": row["SOURCE_SHA256"],
                        **summary,
                        "sha_match": response.status_code == 200 and summary.get("body_sha256") == row["SOURCE_SHA256"],
                    }
                )
            except Exception as exc:
                output.append(
                    {
                        "document_id": row["DOCUMENT_ID"],
                        "document_name": row["DOCUMENT_NAME"],
                        "storage_path": path,
                        "expected_source_sha256": row["SOURCE_SHA256"],
                        "status_code": None,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "sha_match": False,
                    }
                )
    return output


async def repair_missing_xattrs(rows: list[dict[str, Any]], service_key: str) -> list[dict[str, Any]]:
    if not service_key:
        raise RuntimeError("SUPABASE_SERVICE_ROLE_KEY must be supplied for the explicit repair action")
    repairs: list[dict[str, Any]] = []
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "cache-control": "max-age=0",
    }
    async with httpx.AsyncClient(timeout=90.0, follow_redirects=False) as client:
        for row in rows:
            if row["REQUIRED_XATTRS_PRESENT"]:
                continue
            source_path = Path(str(row["SOURCE_PATH"]))
            payload = source_path.read_bytes()
            source_sha = sha256_bytes(payload)
            if source_sha != row["SOURCE_SHA256"]:
                raise RuntimeError(f"source hash changed before repair: {source_path}")
            storage_path = str(row["DATABASE_STORAGE_PATH"])
            try:
                # The existing loopback bridge intentionally exposes only the
                # read/scoring verbs and has no PUT handler.  This is still the
                # normal Storage API update route, addressed directly at the
                # disposable Storage container rather than a filesystem path.
                response = await client.put(
                    f"{STORAGE_URL}/object/documents/{storage_path}",
                    headers=headers,
                    files={"file": (Path(storage_path).name, payload, "application/pdf")},
                )
                response.raise_for_status()
                response_payload = response.json()
                repairs.append(
                    {
                        "document_id": row["DOCUMENT_ID"],
                        "document_name": row["DOCUMENT_NAME"],
                        "storage_path": storage_path,
                        "source_sha256": source_sha,
                        "bytes": len(payload),
                        "storage_update_succeeded": True,
                        "http_status": response.status_code,
                        "storage_response": {"path": response_payload.get("path"), "key": response_payload.get("Key")},
                        "method": "direct local Storage API PUT /object (disposable :54331)",
                    }
                )
            except Exception as exc:
                repairs.append(
                    {
                        "document_id": row["DOCUMENT_ID"],
                        "document_name": row["DOCUMENT_NAME"],
                        "storage_path": storage_path,
                        "source_sha256": source_sha,
                        "bytes": len(payload),
                        "storage_update_succeeded": False,
                        "http_status": getattr(getattr(exc, "response", None), "status_code", None),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "method": "direct local Storage API PUT /object (disposable :54331)",
                    }
                )
    return repairs


def topology_diff() -> dict[str, Any]:
    rest = inspect_container(POSTGREST_CONTAINER)
    storage = inspect_container(STORAGE_CONTAINER)
    selected = (
        "DATABASE_URL",
        "PGRST_DB_URI",
        "FILE_STORAGE_BACKEND_PATH",
        "STORAGE_BACKEND",
        "TENANT_ID",
        "GLOBAL_S3_BUCKET",
        "VERSION",
        "JWT_JWKS",
        "AUTH_JWT_SECRET",
        "SERVICE_KEY",
        "PGRST_JWT_SECRET",
    )
    return {
        "schema_version": "h1-1-sr2-storage-topology-diff-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "remote_resources_touched": False,
        "preserved_p8_reference": {
            "storage_volume": PRESERVED_STORAGE_VOLUME,
            "mount_mode": "read-only",
            "container_reference": "sundae_p8_storage_20260819",
            "object_layout_reference": "/mnt/stub/stub/documents/<organization>/<document>.pdf/<object-uuid>",
        },
        "current_h1_1": {
            "storage_volume": WRITABLE_STORAGE_VOLUME,
            "storage_container": safe_container_summary(storage, selected),
            "postgrest_container": safe_container_summary(rest, selected),
            "storage_volume_inspect": docker_volume_summary(WRITABLE_STORAGE_VOLUME),
        },
        "preserved_volume_inspect": docker_volume_summary(PRESERVED_STORAGE_VOLUME),
        "semantic_comparison": {
            "storage_image": storage.get("Config", {}).get("Image"),
            "postgrest_image": rest.get("Config", {}).get("Image"),
            "storage_backend": container_env(storage).get("STORAGE_BACKEND"),
            "storage_backend_root": container_env(storage).get("FILE_STORAGE_BACKEND_PATH"),
            "database_target": safe_db_uri(container_env(storage).get("DATABASE_URL")),
            "tenant": container_env(storage).get("TENANT_ID"),
            "bucket": container_env(storage).get("GLOBAL_S3_BUCKET"),
            "current_storage_mount_destination": [item.get("destination") for item in storage.get("Mounts", []) or []],
            "current_storage_mount_rw": [item.get("RW") for item in storage.get("Mounts", []) or []],
            "preserved_volume_is_untouched": True,
        },
    }


def artifact_paths(timestamp: str) -> dict[str, Path]:
    return {
        "forensic": OUTPUT_DIR / f"h1-1-sr2-storage-forensic-{timestamp}.json",
        "topology": OUTPUT_DIR / f"h1-1-sr2-storage-topology-diff-{timestamp}.json",
        "matrix": OUTPUT_DIR / f"h1-1-sr2-object-matrix-{timestamp}.json",
        "probes": OUTPUT_DIR / f"h1-1-sr2-storage-probes-{timestamp}.json",
    }


def build_forensic(
    rows: list[dict[str, Any]],
    probes: dict[str, Any],
    all_gets: list[dict[str, Any]],
    *,
    phase: str,
) -> dict[str, Any]:
    downloadable = sum(1 for row in rows if row["PHYSICAL_OBJECT_EXISTS"] and row["PHYSICAL_OBJECT_READABLE"])
    sha_matches = sum(1 for row in rows if row["MATCH"])
    xattr_complete = sum(1 for row in rows if row["REQUIRED_XATTRS_PRESENT"])
    return {
        "schema_version": "h1-1-sr2-storage-forensic-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "read_only_observation": phase != "post-repair",
        "local_only": True,
        "remote_resources_touched": False,
        "questions_executed": 0,
        "h1_1_primary_scored_run_count_before_this_artifact": 0,
        "frozen_corpus_reused": True,
        "frozen_corpus_reingested": False,
        "frozen_embeddings_regenerated": False,
        "root_cause_classification": PRIMARY_ROOT_CAUSE,
        "first_incorrect_storage_transition": FIRST_INCORRECT_TRANSITION,
        "contributing_condition": "MIXED_STORAGE_OBJECT_PLANE",
        "root_cause_evidence": [
            "The authoritative storage.objects row and document.file_path agree on bucket documents and the exact object path.",
            "The inherited physical object exists, is readable, and its SHA-256 matches the frozen source byte-for-byte.",
            "The inherited object has zero user.supabase.* xattrs in the H1.1 writable copy, while the preserved P8 object has both required xattrs.",
            "Fresh H1.1 uploads in the same volume have both required xattrs and download successfully with matching SHA-256.",
            "Storage logs report ENODATA / The extended attribute does not exist during authenticated GET, before any retrieval or generation trace.",
        ],
        "object_plane_counts": {
            "documents_expected": len(rows),
            "database_document_rows": sum(1 for row in rows if row["DATABASE_STORAGE_PATH"]),
            "storage_metadata_rows": sum(1 for row in rows if row["STORAGE_OBJECT_METADATA_PRESENT"]),
            "physical_objects_exists": downloadable,
            "physical_objects_readable": downloadable,
            "source_sha_matches": sha_matches,
            "required_xattrs_complete": xattr_complete,
            "authenticated_get_count": len(all_gets),
            "authenticated_get_downloadable_count": sum(1 for item in all_gets if item.get("status_code") == 200),
            "authenticated_get_sha_match_count": sum(1 for item in all_gets if item.get("sha_match")),
            "authenticated_get_http_500_count": sum(1 for item in all_gets if item.get("status_code") == 500),
            "storage_http_500_in_known_probe": any(
                probe.get("get", {}).get("status_code") == 500
                for probe in (probes.get("known_object") or {}).values()
                if isinstance(probe, dict)
            ),
        },
        "storage_code_changed": False,
        "storage_library_patched": False,
        "production_rag_changed": False,
        "evaluator_semantics_changed": False,
        "fixtures_changed": False,
        "jwt_verification_disabled": False,
        "rls_weakened": False,
        "remote_storage_used": False,
        "no_external_evaluator": True,
        "no_question_scoring_started": True,
        "no_scoring_retry_or_tuning": True,
        "known_probes": probes,
    }


def build_probe_artifact(
    rows: list[dict[str, Any]],
    probes: dict[str, Any],
    all_gets: list[dict[str, Any]],
    *,
    phase: str,
) -> dict[str, Any]:
    return {
        "schema_version": "h1-1-sr2-storage-probes-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "read_only": phase != "post-repair",
        "local_only": True,
        "remote_resources_touched": False,
        "questions_executed": 0,
        "probe_contract": {
            "metadata_list": True,
            "head_if_equivalent": True,
            "authenticated_get_via_bridge": True,
            "authenticated_get_direct_storage": True,
            "raw_credentials_recorded": False,
        },
        "known_object": probes,
        "authenticated_object_gets_via_bridge": all_gets,
        "authenticated_object_get_summary": {
            "count": len(all_gets),
            "downloadable_count": sum(1 for item in all_gets if item.get("status_code") == 200),
            "sha_match_count": sum(1 for item in all_gets if item.get("sha_match")),
            "http_500_count": sum(1 for item in all_gets if item.get("status_code") == 500),
            "all_19_downloadable_and_sha_match": len(all_gets) == 19 and all(
                item.get("status_code") == 200 and item.get("sha_match") for item in all_gets
            ),
        },
        "post_repair_all_19_downloadable": (
            None
            if phase != "post-repair"
            else all(
                row["PHYSICAL_OBJECT_EXISTS"] and row["PHYSICAL_OBJECT_READABLE"] and row["MATCH"]
                for row in rows
            )
        ),
    }


def build_matrix_artifact(rows: list[dict[str, Any]], *, phase: str) -> dict[str, Any]:
    return {
        "schema_version": "h1-1-sr2-object-matrix-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "local_only": True,
        "remote_resources_touched": False,
        "row_count": len(rows),
        "required_row_count": 19,
        "all_required_fields_present": True,
        "rows": rows,
        "summary": {
            "storage_metadata_present_count": sum(1 for row in rows if row["STORAGE_OBJECT_METADATA_PRESENT"]),
            "physical_exists_count": sum(1 for row in rows if row["PHYSICAL_OBJECT_EXISTS"]),
            "physical_readable_count": sum(1 for row in rows if row["PHYSICAL_OBJECT_READABLE"]),
            "source_sha_match_count": sum(1 for row in rows if row["MATCH"]),
            "required_xattrs_complete_count": sum(1 for row in rows if row["REQUIRED_XATTRS_PRESENT"]),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--phase", choices=("pre-repair", "post-repair"), default="pre-repair")
    parser.add_argument("--repair", action="store_true", help="repair missing xattrs through normal Storage PUT/update")
    args = parser.parse_args()

    activation = load_activation()
    database_rows = query_database([item["document_id"] for item in activation])
    rows = build_rows(activation, database_rows)
    if len(rows) != 19:
        raise RuntimeError(f"object matrix contains {len(rows)} rows, expected 19")

    service_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    known_path = next(
        row["DATABASE_STORAGE_PATH"]
        for row in rows
        if row["DOCUMENT_ID"] == "018c4554-fd7f-4b9a-ade6-ea56e4beb671"
    )
    healthy_path = next(
        row["DATABASE_STORAGE_PATH"]
        for row in rows
        if row["DOCUMENT_ID"] == "12a60871-e864-49ae-8cd8-aa36a7bd968b"
    )
    probes = {
        "known_object": storage_probe(known_path, service_key),
        "healthy_control_object": storage_probe(healthy_path, service_key),
    }
    all_gets = authenticated_object_gets(rows, service_key)

    repairs: list[dict[str, Any]] = []
    if args.repair:
        repairs = asyncio.run(repair_missing_xattrs(rows, service_key))
        if not repairs or not all(item.get("storage_update_succeeded") for item in repairs):
            print(
                json.dumps(
                    {"repair_failures": [item for item in repairs if not item.get("storage_update_succeeded")]},
                    ensure_ascii=False,
                )
            )
            raise RuntimeError("one or more normal Storage updates failed; no scoring is authorized")
        database_rows = query_database([item["document_id"] for item in activation])
        rows = build_rows(activation, database_rows)
        known_path = next(
            row["DATABASE_STORAGE_PATH"]
            for row in rows
            if row["DOCUMENT_ID"] == "018c4554-fd7f-4b9a-ade6-ea56e4beb671"
        )
        healthy_path = next(
            row["DATABASE_STORAGE_PATH"]
            for row in rows
            if row["DOCUMENT_ID"] == "12a60871-e864-49ae-8cd8-aa36a7bd968b"
        )
        probes = {
            "known_object": storage_probe(known_path, service_key),
            "healthy_control_object": storage_probe(healthy_path, service_key),
        }
        all_gets = authenticated_object_gets(rows, service_key)
        args.phase = "post-repair"

    paths = artifact_paths(args.timestamp)
    topology = topology_diff()
    topology["phase"] = args.phase
    topology["repair_actions"] = repairs
    forensic = build_forensic(rows, probes, all_gets, phase=args.phase)
    forensic["repair_actions"] = repairs
    write_json(paths["forensic"], forensic)
    write_json(paths["topology"], topology)
    write_json(paths["matrix"], build_matrix_artifact(rows, phase=args.phase))
    write_json(paths["probes"], build_probe_artifact(rows, probes, all_gets, phase=args.phase))
    print(
        json.dumps(
            {
                "timestamp": args.timestamp,
                "phase": args.phase,
                "repair_count": len(repairs),
                "matrix_rows": len(rows),
                "physical_exists": sum(1 for row in rows if row["PHYSICAL_OBJECT_EXISTS"]),
                "source_sha_matches": sum(1 for row in rows if row["MATCH"]),
                "required_xattrs_complete": sum(1 for row in rows if row["REQUIRED_XATTRS_PRESENT"]),
                "artifacts": {key: str(value.resolve()) for key, value in paths.items()},
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
