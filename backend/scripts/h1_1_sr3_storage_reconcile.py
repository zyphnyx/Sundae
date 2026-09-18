"""H1.1-SR3 generic pre-score Storage object closure reconciler.

This utility is evaluation-only.  It builds the union of the frozen H1.1
activation objects and the frozen V10 guard objects, resolves every row from
the authoritative local database, verifies the disposable file-backend copy,
and probes authenticated Storage GETs.  The explicit repair action restores
only missing or mismatched file-backend xattrs in the disposable Storage
volume.  It never writes the preserved P8 volume, database rows, bytes,
ingestion state, chunks, embeddings, production code, or evaluator behavior.

The repair path is intentionally generic: it operates on every row in the
pre-score required set whose xattrs do not match the values derived from that
row's Storage metadata.  It refuses to touch a healthy H1.1 row and verifies
the byte SHA-256 before and after each xattr update.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psycopg


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
OUTPUT_DIR = BACKEND / "evaluation" / "baselines"

H11_ACTIVATION = BACKEND / "artifacts" / "evaluation" / "heterogeneous_h1_1" / "activation.json"
V10_DATASET = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
SOURCE_INVENTORY = OUTPUT_DIR / "b1-env-r-source-inventory-20260818T135057Z.json"
H11_CORPUS = BACKEND / "evaluation" / "heterogeneous_v1_1" / "corpus"
H1_CORPUS = BACKEND / "evaluation" / "heterogeneous_v1" / "corpus"
QUALITY_CORPUS = BACKEND / "evaluation" / "quality_v1" / "corpus"

DATABASE_NAME = "sundae_m2r_a_20260818_114704"
DATABASE_HOST = "127.0.0.1"
DATABASE_PORT = 54322
DATABASE_USER = "postgres"
DATABASE_PASSWORD = os.environ.get("SR3_DB_PASSWORD", "postgres")

POSTGREST_URL = "http://127.0.0.1:54330"
STORAGE_URL = "http://127.0.0.1:54331"
BRIDGE_URL = "http://127.0.0.1:54332"
STORAGE_CONTAINER = "sundae_h1_1_storage_20260819T155644Z"
POSTGREST_CONTAINER = "sundae_p8_rest_20260819"
PRESERVED_STORAGE_VOLUME = "b1_env_r_storage_data_20260818T114704Z"
WRITABLE_STORAGE_VOLUME = "h1_1_s_storage_data_20260819T155644Z"
STORAGE_IMAGE = "public.ecr.aws/supabase/storage-api:v1.62.5"

TENANT_ID = "stub"
PROJECT_ID = "stub"
REQUIRED_XATTRS = ("user.supabase.cache-control", "user.supabase.content-type")
PRIMARY_ROOT_CAUSE = "STORAGE_METADATA_PHYSICAL_OBJECT_MISMATCH"
CONTRIBUTING_CONDITION = "MIXED_STORAGE_OBJECT_PLANE"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_h11_requirements() -> dict[str, dict[str, Any]]:
    payload = json.loads(H11_ACTIVATION.read_text(encoding="utf-8"))
    documents = payload.get("documents") or {}
    output: dict[str, dict[str, Any]] = {}
    for corpus_key, item in documents.items():
        if not isinstance(item, dict) or not item.get("document_id"):
            continue
        document_id = str(item["document_id"])
        output[document_id] = {
            "document_id": document_id,
            "document_name": str(item.get("filename") or ""),
            "corpus_key": str(corpus_key),
            "required_by_h1_1": True,
            "h11_bot_id": str(item.get("bot_id") or ""),
        }
    if len(output) != 19:
        raise RuntimeError(f"expected 19 frozen H1.1 activation documents, found {len(output)}")
    return output


def load_v10_requirements() -> dict[str, dict[str, Any]]:
    payload = json.loads(V10_DATASET.read_text(encoding="utf-8"))
    output: dict[str, dict[str, Any]] = {}
    for entry in payload.get("cases") or []:
        case = entry.get("case") if isinstance(entry, dict) else None
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("case_id") or "")
        document_ids = [str(value) for value in case.get("document_ids") or [] if value]
        live = ((case.get("metadata") or {}).get("live") or {})
        live_document_id = live.get("document_id")
        if live_document_id and str(live_document_id) not in document_ids:
            document_ids.append(str(live_document_id))
        for document_id in document_ids:
            row = output.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "required_by_v10_guard": True,
                    "v10_guard_case_ids": [],
                },
            )
            if case_id and case_id not in row["v10_guard_case_ids"]:
                row["v10_guard_case_ids"].append(case_id)
    if not output:
        raise RuntimeError("frozen V10 guard dataset contains no document requirements")
    return output


def load_source_inventory() -> dict[str, dict[str, Any]]:
    payload = json.loads(SOURCE_INVENTORY.read_text(encoding="utf-8"))
    return {
        str(item["document_id"]): dict(item)
        for item in payload.get("sources") or []
        if isinstance(item, dict) and item.get("document_id")
    }


def build_required_set() -> list[dict[str, Any]]:
    h11 = load_h11_requirements()
    v10 = load_v10_requirements()
    source_inventory = load_source_inventory()
    union: dict[str, dict[str, Any]] = {}
    for document_id, item in h11.items():
        union[document_id] = dict(item)
    for document_id, item in v10.items():
        current = union.setdefault(document_id, {"document_id": document_id})
        current["required_by_v10_guard"] = True
        current.setdefault("v10_guard_case_ids", [])
        for case_id in item.get("v10_guard_case_ids") or []:
            if case_id not in current["v10_guard_case_ids"]:
                current["v10_guard_case_ids"].append(case_id)
    for document_id, item in union.items():
        item.setdefault("required_by_h1_1", False)
        item.setdefault("required_by_v10_guard", False)
        item.setdefault("v10_guard_case_ids", [])
        item["document_name"] = str(item.get("document_name") or source_inventory.get(document_id, {}).get("name") or "")
        if not item["document_name"]:
            # The DB remains authoritative for the name; this placeholder is
            # replaced after the DB query and is never used for repair.
            item["document_name"] = None
    if len(union) != 22:
        raise RuntimeError(f"pre-score required object union contains {len(union)} rows, expected 22")
    return sorted(union.values(), key=lambda item: (str(item.get("document_name") or ""), item["document_id"]))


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
            o.version,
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


def parse_storage_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    return {}


def metadata_value(metadata: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = metadata.get(key)
        if value is not None and str(value) != "":
            return str(value)
    return None


def authoritative_xattrs(database: dict[str, Any]) -> dict[str, Any]:
    metadata = parse_storage_metadata(database.get("storage_metadata"))
    cache_control = metadata_value(metadata, ("cacheControl", "cache-control", "cache_control"))
    content_type = metadata_value(metadata, ("mimetype", "contentType", "content-type", "content_type"))
    if cache_control is None or content_type is None:
        raise RuntimeError(
            "Storage metadata does not provide both cacheControl and mimetype "
            f"for {database.get('id')}: keys={sorted(metadata)}"
        )
    return {
        "user.supabase.cache-control": cache_control,
        "user.supabase.content-type": content_type,
        "metadata_keys": sorted(str(key) for key in metadata),
    }


def resolve_source(document_id: str, document_name: str, inventory: dict[str, dict[str, Any]]) -> dict[str, Any]:
    candidates = (H11_CORPUS / document_name, H1_CORPUS / document_name, QUALITY_CORPUS / document_name)
    for candidate in candidates:
        if candidate.is_file():
            payload = candidate.read_bytes()
            return {
                "source_path": str(candidate.resolve()),
                "source_sha256": sha256_bytes(payload),
                "source_bytes": len(payload),
                "source_authority": "local frozen H1.1/H1/quality corpus bytes",
            }
    historical = inventory.get(document_id)
    if historical and historical.get("sha256"):
        return {
            "source_path": historical.get("resolved_path") or historical.get("candidates"),
            "source_sha256": str(historical["sha256"]).lower(),
            "source_bytes": historical.get("bytes"),
            "source_authority": str(SOURCE_INVENTORY.resolve()),
            "source_path_exists_in_workspace": False,
        }
    raise RuntimeError(f"no authoritative source SHA available for {document_id} ({document_name})")


def inspect_container(name: str) -> dict[str, Any]:
    result = subprocess.run(["docker", "inspect", name], capture_output=True, text=True, check=True)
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


def safe_env_value(name: str, value: str | None) -> dict[str, Any]:
    if value is None:
        return {"present": False}
    result: dict[str, Any] = {"present": True, "length": len(value), "sha256": sha256_text(value)}
    if name in {"FILE_STORAGE_BACKEND_PATH", "STORAGE_BACKEND", "TENANT_ID", "GLOBAL_S3_BUCKET", "VERSION"}:
        result["value"] = value
    return result


def safe_container_summary(container: dict[str, Any], selected_env: tuple[str, ...]) -> dict[str, Any]:
    env = container_env(container)
    return {
        "name": str(container.get("Name") or "").lstrip("/"),
        "image": container.get("Config", {}).get("Image"),
        "image_id": container.get("Image"),
        "state": container.get("State", {}).get("Status"),
        "running": bool(container.get("State", {}).get("Running")),
        "mounts": [
            {
                "type": item.get("Type"),
                "name": item.get("Name"),
                "destination": item.get("Destination"),
                "read_write": item.get("RW"),
            }
            for item in container.get("Mounts", []) or []
        ],
        "selected_environment": {
            name: safe_env_value(name, env.get(name)) for name in selected_env
        },
    }


def volume_summary(name: str) -> dict[str, Any]:
    result = subprocess.run(["docker", "volume", "inspect", name], capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    if not payload:
        raise RuntimeError(f"docker volume inspect returned no volume for {name}")
    item = payload[0]
    return {
        "name": item.get("Name"),
        "driver": item.get("Driver"),
        "scope": item.get("Scope"),
        "labels": item.get("Labels") or {},
    }


def topology_artifact(phase: str) -> dict[str, Any]:
    storage = inspect_container(STORAGE_CONTAINER)
    rest = inspect_container(POSTGREST_CONTAINER)
    selected = (
        "DATABASE_URL",
        "PGRST_DB_URI",
        "FILE_STORAGE_BACKEND_PATH",
        "STORAGE_BACKEND",
        "TENANT_ID",
        "GLOBAL_S3_BUCKET",
        "VERSION",
        "AUTH_JWT_SECRET",
        "SERVICE_KEY",
    )
    return {
        "phase": phase,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_only": True,
        "remote_resources_touched": False,
        "preserved_p8_volume": {
            "name": PRESERVED_STORAGE_VOLUME,
            "mount_mode_for_forensics": "read-only",
            "mutated": False,
            "summary": volume_summary(PRESERVED_STORAGE_VOLUME),
        },
        "writable_h1_1_volume": volume_summary(WRITABLE_STORAGE_VOLUME),
        "storage": safe_container_summary(storage, selected),
        "postgrest": safe_container_summary(rest, selected),
    }


def physical_inspection(paths: list[str]) -> dict[str, dict[str, Any]]:
    javascript = r'''
const fs = require("fs");
const crypto = require("crypto");
const xattr = require("fs-xattr");
const paths = JSON.parse(process.argv[1]);
const keys = ["user.supabase.cache-control", "user.supabase.content-type"];
const result = {};
for (const path of paths) {
  const row = {expected_path: path, exists: false, readable: false, size: null, sha256: null, xattrs: [], xattr_values: {}, xattr_errors: {}};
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
      for (const key of keys) {
        try {
          const value = xattr.getSync(path, key);
          row.xattr_values[key] = Buffer.isBuffer(value) ? value.toString("utf8") : value;
        }
        catch (error) { row.xattr_errors[key] = String(error && (error.code || error.message || error)); }
      }
    } catch (error) {
      row.xattr_error = String(error && (error.code || error.message || error));
    }
  } catch (error) {
    row.error = String(error && (error.code || error.message || error));
  }
  result[path] = row;
}
process.stdout.write(JSON.stringify(result));
'''
    if not paths:
        return {}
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


def enumerate_writable_paths() -> list[str]:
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


def preserved_reference_inspection(directories: list[str]) -> dict[str, Any]:
    javascript = r'''
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const xattr = require("fs-xattr");
const directories = JSON.parse(process.argv[1]);
const keys = ["user.supabase.cache-control", "user.supabase.content-type"];
function filesUnder(dir) {
  if (!fs.existsSync(dir)) return [];
  const output = [];
  for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
    const current = path.join(dir, entry.name);
    if (entry.isDirectory()) output.push(...filesUnder(current));
    else if (entry.isFile()) output.push(current);
  }
  return output;
}
function inspect(file) {
  const row = {path: file, exists: true, readable: false, size: null, sha256: null, xattrs: [], xattr_values: {}, xattr_errors: {}};
  const stat = fs.statSync(file); row.size = stat.size;
  try { fs.accessSync(file, fs.constants.R_OK); row.readable = true; row.sha256 = crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex"); } catch (error) { row.read_error = String(error); }
  try {
    row.xattrs = xattr.listSync(file).sort();
      for (const key of keys) {
        try {
          const value = xattr.getSync(file, key);
          row.xattr_values[key] = Buffer.isBuffer(value) ? value.toString("utf8") : value;
        } catch (error) { row.xattr_errors[key] = String(error && (error.code || error.message || error)); }
      }
  } catch (error) { row.xattr_error = String(error && (error.code || error.message || error)); }
  return row;
}
const output = {};
for (const directory of directories) output[directory] = filesUnder(directory).map(inspect);
process.stdout.write(JSON.stringify(output));
'''
    if not directories:
        return {}
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--mount",
            f"type=volume,source={PRESERVED_STORAGE_VOLUME},target=/mnt,readonly",
            STORAGE_IMAGE,
            "node",
            "-e",
            javascript,
            json.dumps(directories, separators=(",", ":")),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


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
    if include_hash and response.status_code == 200:
        row["body_bytes"] = len(response.content)
        row["body_sha256"] = sha256_bytes(response.content)
    return row


def authenticated_gets(paths: list[dict[str, Any]], service_key: str, base_url: str, prefix: str) -> list[dict[str, Any]]:
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Accept": "application/pdf",
    }
    output: list[dict[str, Any]] = []
    with httpx.Client(timeout=90.0, follow_redirects=False) as client:
        for row in paths:
            storage_path = str(row["DATABASE_STORAGE_PATH"])
            result: dict[str, Any] = {
                "document_id": row["DOCUMENT_ID"],
                "document_name": row["DOCUMENT_NAME"],
                "storage_path": storage_path,
                "expected_source_sha256": row["SOURCE_SHA256"],
                "endpoint": base_url,
            }
            try:
                response = client.get(f"{base_url}{prefix}/documents/{storage_path}", headers=headers)
                result.update(response_summary(response, include_hash=True))
                result["sha_match"] = response.status_code == 200 and result.get("body_sha256") == row["SOURCE_SHA256"]
            except Exception as exc:
                result.update({"status_code": None, "error_type": type(exc).__name__, "error": str(exc), "sha_match": False})
            output.append(result)
    return output


def build_rows(
    requirements: list[dict[str, Any]],
    database_rows: list[dict[str, Any]],
    physical: dict[str, dict[str, Any]],
    preserved: dict[str, Any],
    bridge_gets: list[dict[str, Any]],
    source_inventory: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {str(row["id"]): row for row in database_rows}
    physical_by_directory: dict[str, list[dict[str, Any]]] = {}
    for path, item in physical.items():
        physical_by_directory.setdefault(path.rsplit("/", 1)[0], []).append(item)
    bridge_by_id = {str(item["document_id"]): item for item in bridge_gets}
    output: list[dict[str, Any]] = []
    for requirement in requirements:
        document_id = str(requirement["document_id"])
        database = by_id.get(document_id)
        if database is None:
            raise RuntimeError(f"authoritative database row missing for {document_id}")
        document_name = str(database["name"])
        source = resolve_source(document_id, document_name, source_inventory)
        storage_metadata = parse_storage_metadata(database.get("storage_metadata"))
        xattr_authority = authoritative_xattrs(database)
        storage_present = bool(database.get("storage_object_id") and database.get("storage_name"))
        expected_directory = None
        if storage_present:
            expected_directory = f"/mnt/{TENANT_ID}/{PROJECT_ID}/{database['bucket_id']}/{database['storage_name']}"
        candidates = physical_by_directory.get(expected_directory or "", [])
        physical_row = candidates[0] if len(candidates) == 1 else {}
        xattrs = list(physical_row.get("xattrs") or [])
        xattr_values = dict(physical_row.get("xattr_values") or {})
        cache_value = xattr_values.get("user.supabase.cache-control")
        content_value = xattr_values.get("user.supabase.content-type")
        cache_present = "user.supabase.cache-control" in xattrs
        content_present = "user.supabase.content-type" in xattrs
        values_match = (
            cache_present
            and content_present
            and cache_value == xattr_authority["user.supabase.cache-control"]
            and content_value == xattr_authority["user.supabase.content-type"]
        )
        bridge = bridge_by_id.get(document_id) or {}
        output.append(
            {
                "DOCUMENT_ID": document_id,
                "DOCUMENT_NAME": document_name,
                "REQUIRED_BY_H1_1": bool(requirement.get("required_by_h1_1")),
                "REQUIRED_BY_V10_GUARD": bool(requirement.get("required_by_v10_guard")),
                "V10_GUARD_CASE_IDS": list(requirement.get("v10_guard_case_ids") or []),
                "BUCKET": database.get("bucket_id"),
                "DATABASE_STORAGE_PATH": database.get("file_path"),
                "STORAGE_OBJECT_METADATA_PRESENT": storage_present,
                "STORAGE_OBJECT_ID": database.get("storage_object_id"),
                "STORAGE_OBJECT_VERSION": database.get("version"),
                "STORAGE_METADATA_SIZE": storage_metadata.get("size"),
                "STORAGE_METADATA_CONTENT_TYPE": xattr_authority["user.supabase.content-type"],
                "STORAGE_METADATA_CACHE_CONTROL": xattr_authority["user.supabase.cache-control"],
                "DOCUMENT_FILE_SIZE_BYTES": database.get("file_size_bytes"),
                "DOCUMENT_MIME_TYPE": database.get("mime_type"),
                "DOCUMENT_STATUS": database.get("status"),
                "PHYSICAL_OBJECT_PATH": physical_row.get("expected_path") if physical_row else None,
                "PHYSICAL_OBJECT_CANDIDATE_COUNT": len(candidates),
                "PHYSICAL_OBJECT_EXISTS": len(candidates) == 1 and bool(physical_row.get("exists")),
                "PHYSICAL_OBJECT_READABLE": bool(physical_row.get("readable")),
                "SOURCE_PATH": source.get("source_path"),
                "SOURCE_SHA256": source["source_sha256"],
                "SOURCE_BYTES": source.get("source_bytes"),
                "SOURCE_AUTHORITY": source["source_authority"],
                "OBJECT_SHA256": physical_row.get("sha256"),
                "OBJECT_BYTES": physical_row.get("size"),
                "SHA_MATCH": bool(source.get("source_sha256") and physical_row.get("sha256") == source["source_sha256"]),
                "CACHE_CONTROL_XATTR_PRESENT": cache_present,
                "CONTENT_TYPE_XATTR_PRESENT": content_present,
                "CACHE_CONTROL_XATTR_VALUE": cache_value,
                "CONTENT_TYPE_XATTR_VALUE": content_value,
                "REQUIRED_CACHE_CONTROL_XATTR_VALUE": xattr_authority["user.supabase.cache-control"],
                "REQUIRED_CONTENT_TYPE_XATTR_VALUE": xattr_authority["user.supabase.content-type"],
                "XATTR_VALUES_MATCH_AUTHORITY": values_match,
                "PHYSICAL_XATTRS": xattrs,
                "PHYSICAL_XATTR_ERRORS": physical_row.get("xattr_errors") or {},
                "PRESERVED_P8_REFERENCE": preserved.get(expected_directory or "", []),
                "AUTHENTICATED_GET_STATUS": bridge.get("status_code"),
                "AUTHENTICATED_GET_SHA": bridge.get("body_sha256"),
                "GET_SHA_MATCH": bool(bridge.get("sha_match")),
                "AUTHENTICATED_GET_ERROR": bridge.get("error"),
            }
        )
    return sorted(output, key=lambda row: (str(row.get("DOCUMENT_NAME")), row["DOCUMENT_ID"]))


def closure_summary(rows: list[dict[str, Any]], direct_gets: list[dict[str, Any]], bridge_gets: list[dict[str, Any]]) -> dict[str, Any]:
    status_codes = [item.get("status_code") for item in bridge_gets]
    return {
        "required_object_count": len(rows),
        "required_object_count_expected": 22,
        "storage_metadata_present_count": sum(1 for row in rows if row["STORAGE_OBJECT_METADATA_PRESENT"]),
        "physical_object_count": sum(1 for row in rows if row["PHYSICAL_OBJECT_EXISTS"]),
        "physical_readable_count": sum(1 for row in rows if row["PHYSICAL_OBJECT_READABLE"]),
        "source_sha_match_count": sum(1 for row in rows if row["SHA_MATCH"]),
        "required_xattr_count": sum(1 for row in rows if row["XATTR_VALUES_MATCH_AUTHORITY"]),
        "authenticated_get_count": sum(1 for item in bridge_gets if item.get("status_code") == 200),
        "downloaded_sha_match_count": sum(1 for item in bridge_gets if item.get("sha_match")),
        "storage_http_500_count": sum(1 for code in status_codes if code == 500),
        "storage_http_502_count": sum(1 for code in status_codes if code == 502),
        "direct_get_count": sum(1 for item in direct_gets if item.get("status_code") == 200),
        "remote_request_count": 0,
        "pre_score_storage_object_closure": (
            len(rows) == 22
            and all(row["STORAGE_OBJECT_METADATA_PRESENT"] for row in rows)
            and all(row["PHYSICAL_OBJECT_EXISTS"] and row["PHYSICAL_OBJECT_READABLE"] for row in rows)
            and all(row["SHA_MATCH"] for row in rows)
            and all(row["XATTR_VALUES_MATCH_AUTHORITY"] for row in rows)
            and all(item.get("status_code") == 200 and item.get("sha_match") for item in bridge_gets)
            and not any(code in {500, 502} for code in status_codes)
        ),
    }


def repair_xattrs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    targets = [row for row in rows if not row["XATTR_VALUES_MATCH_AUTHORITY"]]
    if any(row["REQUIRED_BY_H1_1"] for row in targets):
        raise RuntimeError("a repaired H1.1 object is not xattr-complete; refusing to rewrite the 19-object state")
    for row in targets:
        if not row["PHYSICAL_OBJECT_EXISTS"] or not row["PHYSICAL_OBJECT_READABLE"] or not row["SHA_MATCH"]:
            raise RuntimeError(f"legacy repair target is not byte-safe: {row['DOCUMENT_ID']}")
        if not row["PHYSICAL_OBJECT_PATH"]:
            raise RuntimeError(f"legacy repair target has no physical path: {row['DOCUMENT_ID']}")
    if not targets:
        return []
    javascript = r'''
const fs = require("fs");
const crypto = require("crypto");
const xattr = require("fs-xattr");
const items = JSON.parse(process.argv[1]);
function digest(file) { return crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex"); }
const output = [];
for (const item of items) {
  const before = digest(item.path);
  const beforeSize = fs.statSync(item.path).size;
  xattr.setSync(item.path, "user.supabase.cache-control", item.cache_control);
  xattr.setSync(item.path, "user.supabase.content-type", item.content_type);
  const after = digest(item.path);
  const afterSize = fs.statSync(item.path).size;
  if (before !== after || beforeSize !== afterSize) throw new Error(`byte mutation detected for ${item.path}`);
  output.push({path: item.path, before_sha256: before, after_sha256: after, before_bytes: beforeSize, after_bytes: afterSize, bytes_unchanged: true});
}
process.stdout.write(JSON.stringify(output));
'''
    items = [
        {
            "document_id": row["DOCUMENT_ID"],
            "document_name": row["DOCUMENT_NAME"],
            "path": row["PHYSICAL_OBJECT_PATH"],
            "cache_control": row["REQUIRED_CACHE_CONTROL_XATTR_VALUE"],
            "content_type": row["REQUIRED_CONTENT_TYPE_XATTR_VALUE"],
        }
        for row in targets
    ]
    result = subprocess.run(
        ["docker", "exec", STORAGE_CONTAINER, "node", "-e", javascript, json.dumps(items, ensure_ascii=False)],
        capture_output=True,
        text=True,
        check=True,
    )
    actions = json.loads(result.stdout)
    for action, row in zip(actions, targets, strict=True):
        action.update(
            {
                "document_id": row["DOCUMENT_ID"],
                "document_name": row["DOCUMENT_NAME"],
                "storage_path": row["DATABASE_STORAGE_PATH"],
                "xattr_authority": {
                    "user.supabase.cache-control": row["REQUIRED_CACHE_CONTROL_XATTR_VALUE"],
                    "user.supabase.content-type": row["REQUIRED_CONTENT_TYPE_XATTR_VALUE"],
                },
                "method": "fs-xattr on disposable H1.1 Storage volume only",
                "preserved_p8_volume_mutated": False,
            }
        )
    return actions


def artifact_paths(timestamp: str) -> dict[str, Path]:
    return {
        "legacy_forensic": OUTPUT_DIR / f"h1-1-sr3-v10-legacy-object-forensic-{timestamp}.json",
        "matrix": OUTPUT_DIR / f"h1-1-sr3-22-object-matrix-{timestamp}.json",
        "probes": OUTPUT_DIR / f"h1-1-sr3-storage-probes-{timestamp}.json",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--repair", action="store_true", help="restore only generic missing xattrs in the disposable volume")
    args = parser.parse_args()
    phase = "post-repair" if args.repair else "pre-repair"

    requirements = build_required_set()
    ids = [str(item["document_id"]) for item in requirements]
    database_rows = query_database(ids)
    if len(database_rows) != 22:
        raise RuntimeError(f"authoritative database returned {len(database_rows)} rows for 22 required objects")
    source_inventory = load_source_inventory()

    writable_paths = enumerate_writable_paths()
    physical_before = physical_inspection(writable_paths)
    directories = [
        f"/mnt/{TENANT_ID}/{PROJECT_ID}/{row['bucket_id']}/{row['storage_name']}"
        for row in database_rows
        if row.get("bucket_id") and row.get("storage_name")
    ]
    preserved = preserved_reference_inspection(directories)

    provisional_rows: list[dict[str, Any]] = []
    for requirement in requirements:
        database = next(row for row in database_rows if str(row["id"]) == str(requirement["document_id"]))
        provisional_rows.append(
            {
                "DOCUMENT_ID": str(database["id"]),
                "DOCUMENT_NAME": str(database["name"]),
                "DATABASE_STORAGE_PATH": database.get("file_path"),
            }
        )
    service_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    # Build enough identity for the authenticated probes before the full row
    # build; source/xattr authority is still resolved by build_rows below.
    probe_identity = [
        {
            "DOCUMENT_ID": str(row["id"]),
            "DOCUMENT_NAME": str(row["name"]),
            "DATABASE_STORAGE_PATH": row.get("file_path"),
            "SOURCE_SHA256": resolve_source(str(row["id"]), str(row["name"]), source_inventory)["source_sha256"],
        }
        for row in database_rows
    ]
    direct_before = authenticated_gets(probe_identity, service_key, STORAGE_URL, "/object")
    bridge_before = authenticated_gets(probe_identity, service_key, BRIDGE_URL, "/storage/v1/object")
    rows_before = build_rows(requirements, database_rows, physical_before, preserved, bridge_before, source_inventory)
    repairs: list[dict[str, Any]] = []
    if args.repair:
        repairs = repair_xattrs(rows_before)
        writable_paths_after = enumerate_writable_paths()
        physical_after = physical_inspection(writable_paths_after)
        direct_after = authenticated_gets(probe_identity, service_key, STORAGE_URL, "/object")
        bridge_after = authenticated_gets(probe_identity, service_key, BRIDGE_URL, "/storage/v1/object")
        rows = build_rows(requirements, database_rows, physical_after, preserved, bridge_after, source_inventory)
        direct_gets = direct_after
        bridge_gets = bridge_after
    else:
        rows = rows_before
        direct_gets = direct_before
        bridge_gets = bridge_before

    summary = closure_summary(rows, direct_gets, bridge_gets)
    paths = artifact_paths(args.timestamp)
    topology = topology_artifact(phase)
    forensic = {
        "schema_version": "h1-1-sr3-v10-legacy-object-forensic-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "local_only": True,
        "remote_resources_touched": False,
        "h1_1_primary_started": False,
        "h1_1_primary_scored_run_count": 0,
        "required_object_set": {
            "h1_1_count": sum(1 for row in rows if row["REQUIRED_BY_H1_1"]),
            "v10_guard_union_count": sum(1 for row in rows if row["REQUIRED_BY_V10_GUARD"]),
            "unique_count": len(rows),
            "construction": "union(frozen H1.1 activation document IDs, frozen live_smoke_v2 V10 guard document IDs)",
        },
        "root_cause_classification": PRIMARY_ROOT_CAUSE,
        "contributing_condition": CONTRIBUTING_CONDITION,
        "preserved_p8_volume_mutated": False,
        "repair_actions": repairs,
        "pre_repair_rows": rows_before,
        "final_rows": rows,
        "closure_summary": summary,
        "topology": topology,
    }
    matrix = {
        "schema_version": "h1-1-sr3-22-object-matrix-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "local_only": True,
        "remote_resources_touched": False,
        "row_count": len(rows),
        "required_row_count": 22,
        "rows": rows,
        "summary": summary,
        "pre_score_storage_object_closure": bool(summary["pre_score_storage_object_closure"]),
    }
    probes = {
        "schema_version": "h1-1-sr3-storage-probes-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "local_only": True,
        "remote_resources_touched": False,
        "raw_credentials_recorded": False,
        "bridge_gets": bridge_gets,
        "direct_storage_gets": direct_gets,
        "summary": summary,
    }
    write_json(paths["legacy_forensic"], forensic)
    write_json(paths["matrix"], matrix)
    write_json(paths["probes"], probes)
    print(
        json.dumps(
            {
                "timestamp": args.timestamp,
                "phase": phase,
                "repair_count": len(repairs),
                "required_objects": len(rows),
                "h11_objects": sum(1 for row in rows if row["REQUIRED_BY_H1_1"]),
                "v10_guard_objects": sum(1 for row in rows if row["REQUIRED_BY_V10_GUARD"]),
                "metadata": summary["storage_metadata_present_count"],
                "physical": summary["physical_object_count"],
                "readable": summary["physical_readable_count"],
                "sha_match": summary["source_sha_match_count"],
                "xattrs": summary["required_xattr_count"],
                "authenticated_get": summary["authenticated_get_count"],
                "downloaded_sha_match": summary["downloaded_sha_match_count"],
                "http_500": summary["storage_http_500_count"],
                "http_502": summary["storage_http_502_count"],
                "pre_score_storage_object_closure": summary["pre_score_storage_object_closure"],
                "artifacts": {key: str(value.resolve()) for key, value in paths.items()},
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
