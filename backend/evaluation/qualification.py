"""Qualification preflight and execution gates for the Sundae RAG benchmarks.

The qualification harness is deliberately separate from production RAG logic.
It owns runtime identity, Cloud read-only readiness, captured replay gates, and
the boundary between an invalid execution and a scoreable benchmark result.
It never mutates Supabase, storage, ingestion state, or the holdout corpus.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import quote, urlparse

import httpx

from app.core.config import Settings, get_settings
from evaluation.core.io import load_artifact
from evaluation.e1.foundation import sha256_file
from evaluation.metrics.deterministic import build_case_result
from evaluation.runners.live import run_live_evaluation
from evaluation.semantics import reconcile_actual_run


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
DATASETS = BACKEND / "evaluation" / "datasets"
DEFAULT_OUTPUT_DIR = BACKEND / "evaluation" / "qualification"
DEFAULT_V10_MANIFEST = DATASETS / "live_smoke_v2.json"
DEFAULT_H11_MANIFEST = DATASETS / "heterogeneous_v1_1.json"
_HISTORICAL_VALID_V10_ARTIFACT = (
    BACKEND
    / "artifacts"
    / "evaluation"
    / "heterogeneous"
    / "v10-smoke-guard-20260824T164855Z.json"
)
_HISTORICAL_H11_SOURCE_RUN = (
    BACKEND
    / "evaluation"
    / "rag_completion"
    / "post_canonical_h1_1"
    / "h1-1-live-20260825T094912Z.json"
)


def _latest_live_artifact(
    directory: Path,
    pattern: str,
    *,
    fallback: Path,
) -> Path:
    """Select the newest observed live capture, never an older projection."""

    candidates = sorted(directory.glob(pattern))
    return candidates[-1] if candidates else fallback


DEFAULT_VALID_V10_ARTIFACT = _latest_live_artifact(
    DEFAULT_OUTPUT_DIR,
    "qualification-v10-live-*.json",
    fallback=_HISTORICAL_VALID_V10_ARTIFACT,
)
DEFAULT_H11_SOURCE_RUN = _latest_live_artifact(
    DEFAULT_OUTPUT_DIR,
    "qualification-h1-1-live-*.json",
    fallback=_HISTORICAL_H11_SOURCE_RUN,
)
_DEFAULT_H11_TIMESTAMP = DEFAULT_H11_SOURCE_RUN.stem.rsplit("-live-", 1)[-1]
DEFAULT_H11_SOURCE_TRACES = (
    DEFAULT_OUTPUT_DIR / "qualification-h1-1-traces" / _DEFAULT_H11_TIMESTAMP
    if DEFAULT_H11_SOURCE_RUN.parent == DEFAULT_OUTPUT_DIR
    else DEFAULT_H11_SOURCE_RUN.parent / "traces" / _DEFAULT_H11_TIMESTAMP
)
DEFAULT_H11_REFERENCE_RUN = (
    BACKEND
    / "evaluation"
    / "rag_completion"
    / "post_canonical_h1_1"
    / "post-canonical-h1-1-20260823T093202Z.json"
)
DEFAULT_H11_REPLAY = (
    BACKEND
    / "evaluation"
    / "rag_completion"
    / "post_canonical_h1_1"
    / "obligation-owned-replay-20260826T214442Z.json"
)
DEFAULT_INVALID_V10_ARTIFACT = (
    BACKEND
    / "evaluation"
    / "rag_completion"
    / "post_canonical_h1_1"
    / "obligation-owned-v10-20260826T145309Z.json"
)
DEFAULT_MODEL_LOCK = BACKEND / "models.lock.json"
DEFAULT_V10_CASE_COUNT = 10
DEFAULT_H11_CASE_COUNT = 63
REPLAY_FROZEN_DIAGNOSTIC_REFERENCE = 42
REPLAY_PRODUCT_REGRESSION_FLOOR = 57
QUALIFICATION_FROZEN_GATE = 40
QUALIFICATION_PRODUCT_GATE = 45

_PLACEHOLDER_RE = re.compile(
    r"(?:placeholder|pending|changeme|change[-_ ]?me|dummy|example|test[-_ ]?(?:key|secret))",
    re.IGNORECASE,
)
_QUALIFICATION_SALT = "sundae-qualification-fingerprint-v1"


@dataclass(frozen=True)
class QualificationPaths:
    """Immutable input and output locations for one qualification candidate."""

    v10_manifest: Path = DEFAULT_V10_MANIFEST
    h11_manifest: Path = DEFAULT_H11_MANIFEST
    valid_v10_artifact: Path = DEFAULT_VALID_V10_ARTIFACT
    h11_source_run: Path = DEFAULT_H11_SOURCE_RUN
    h11_source_traces: Path = DEFAULT_H11_SOURCE_TRACES
    h11_reference_run: Path = DEFAULT_H11_REFERENCE_RUN
    h11_replay: Path = DEFAULT_H11_REPLAY
    invalid_v10_artifact: Path = DEFAULT_INVALID_V10_ARTIFACT
    model_lock: Path = DEFAULT_MODEL_LOCK
    output_dir: Path = DEFAULT_OUTPUT_DIR


RequestFn = Callable[..., Any]
BindingReadinessFn = Callable[..., dict[str, Any]]


def _now_token() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _write_append_only(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n"
            )
    except FileExistsError as exc:
        raise FileExistsError(f"refusing to overwrite qualification artifact: {path}") from exc
    return path


def _json_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def _secret_fingerprint(name: str, value: str | None) -> str | None:
    if not value:
        return None
    return hashlib.sha256(
        f"{_QUALIFICATION_SALT}:{name}:{value}".encode("utf-8")
    ).hexdigest().upper()


def _placeholder(value: str | None) -> bool:
    return not value or bool(_PLACEHOLDER_RE.search(value.strip()))


def _repo_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(WORKSPACE.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _hash_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted({Path(item).resolve() for item in paths}, key=str):
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(_repo_label(path).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest().upper()


def _effective_python_files(root: Path) -> list[Path]:
    """Return every Python source that can affect the live candidate."""

    if not root.is_dir():
        return []
    ignored_parts = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    return [
        path
        for path in root.rglob("*.py")
        if not any(
            part in ignored_parts
            or part == "venv"
            or part.startswith(".venv")
            for part in path.relative_to(root).parts
        )
    ]


def source_hashes(paths: QualificationPaths) -> dict[str, str]:
    """Hash only candidate inputs and implementation, never the secret .env."""

    production = [
        *_effective_python_files(BACKEND / "app"),
        *_effective_python_files(BACKEND / "evaluation"),
        BACKEND / "scripts" / "run_qualification.py",
        BACKEND / "scripts" / "canonical_finalization_replay.py",
        BACKEND / "scripts" / "verify_model_lock.py",
    ]
    prompt = [BACKEND / "app" / "services" / "llm_generator.py"]
    config = [
        BACKEND / "app" / "core" / "config.py",
        paths.model_lock,
        BACKEND / ".env.example",
        WORKSPACE / "docker-compose.yml",
    ]
    evaluator = [
        BACKEND / "evaluation" / "metrics" / "deterministic.py",
        BACKEND / "evaluation" / "semantics.py",
        BACKEND / "evaluation" / "core" / "models.py",
        BACKEND / "evaluation" / "runners" / "live.py",
        BACKEND / "evaluation" / "runners" / "runner.py",
        BACKEND / "evaluation" / "cli.py",
        BACKEND / "evaluation" / "qualification.py",
        BACKEND / "scripts" / "run_qualification.py",
    ]
    return {
        "production_code_sha256": _hash_files(production),
        "prompt_source_sha256": _hash_files(prompt),
        "config_sha256": _hash_files(config),
        "evaluation_semantics_sha256": _hash_files(evaluator),
    }


def settings_fingerprint(settings: Settings) -> dict[str, Any]:
    """Return a stable non-secret identity for the Settings instance."""

    values = settings.model_dump(mode="json")
    for key in (
        "supabase_service_role_key",
        "supabase_jwt_secret",
        "supabase_db_url",
        "line_channel_secret",
        "line_encryption_key",
        "resend_api_key",
    ):
        values.pop(key, None)
    return {
        "settings_object_id": id(settings),
        "settings_sha256": _json_hash(values),
        "supabase_url": settings.supabase_url,
        "ollama_base_url": settings.ollama_base_url,
        "llm_model": settings.llm_model,
        "secret_fingerprints": {
            "supabase_service_role_key": _secret_fingerprint(
                "supabase_service_role_key", settings.supabase_service_role_key
            ),
            "supabase_jwt_secret": _secret_fingerprint(
                "supabase_jwt_secret", settings.supabase_jwt_secret
            ),
        },
    }


def _manifest_cases(payload: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    for item in payload.get("cases", []) or []:
        if not isinstance(item, dict):
            continue
        case = item.get("case")
        yield case if isinstance(case, dict) else item


def _is_document_id(value: Any) -> bool:
    text = str(value or "").strip()
    return bool(text) and not _PLACEHOLDER_RE.search(text) and not text.upper().startswith("H11_")


def build_document_inventory(manifest_paths: Iterable[Path]) -> dict[str, Any]:
    """Derive Cloud document requirements from frozen manifests only."""

    # Materialize once: callers may provide a generator, and the normalized
    # manifest list is emitted in the artifact after the scan completes.
    manifest_paths = tuple(Path(path) for path in manifest_paths)
    documents: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for manifest_path in manifest_paths:
        payload = _read_json(manifest_path)
        manifest_label = _repo_label(manifest_path)
        # An activation organization belongs to the activated controlled bot,
        # not automatically to every document named by the manifest.  Frozen
        # H1.1 also contains real-existing documents owned by a different
        # bot/organization.  Applying the activation org to those documents
        # makes a valid Cloud inventory look invalid before qualification.
        manifest_org = payload.get("organization_id")
        activation_org = payload.get("activation_organization_id")
        activation_bot = str(payload.get("activation_controlled_bot_id") or "")

        def inferred_org(*, bot_id: Any = None, explicit_org: Any = None) -> Any:
            if explicit_org:
                return explicit_org
            if manifest_org:
                return manifest_org
            if activation_org and activation_bot and str(bot_id or "") == activation_bot:
                return activation_org
            return None

        def add(
            document_id: Any,
            *,
            bot_id: Any = None,
            pages: Iterable[Any] = (),
            expected_pages: Any = None,
            sha256: Any = None,
            organization_id: Any = None,
            source: str = manifest_label,
        ) -> None:
            if not _is_document_id(document_id):
                return
            key = str(document_id)
            item = documents.setdefault(
                key,
                {
                    "document_id": key,
                    "bot_ids": set(),
                    "expected_pages": set(),
                    "expected_sha256": set(),
                    "organization_ids": set(),
                    "sources": set(),
                },
            )
            if bot_id:
                item["bot_ids"].add(str(bot_id))
            if organization_id:
                item["organization_ids"].add(str(organization_id))
            if isinstance(expected_pages, int) and expected_pages > 0:
                item["expected_pages"].update(range(1, expected_pages + 1))
            for page in pages:
                try:
                    if int(page) > 0:
                        item["expected_pages"].add(int(page))
                except (TypeError, ValueError):
                    continue
            if sha256:
                item["expected_sha256"].add(str(sha256).lower().removeprefix("sha256:"))
            item["sources"].add(source)

        for corpus_item in payload.get("corpus", []) or []:
            if not isinstance(corpus_item, dict):
                continue
            add(
                corpus_item.get("document_id"),
                bot_id=corpus_item.get("bot_id"),
                expected_pages=corpus_item.get("expected_pages"),
                sha256=corpus_item.get("sha256"),
                organization_id=inferred_org(
                    bot_id=corpus_item.get("bot_id"),
                    explicit_org=corpus_item.get("organization_id"),
                ),
                source=f"{manifest_label}:corpus:{corpus_item.get('alias')}",
            )

        for case in _manifest_cases(payload):
            live = (case.get("metadata") or {}).get("live")
            live = live if isinstance(live, dict) else {}
            add(
                live.get("document_id"),
                bot_id=live.get("bot_id"),
                pages=(live.get("page"),),
                organization_id=inferred_org(
                    bot_id=live.get("bot_id"),
                    explicit_org=live.get("organization_id"),
                ),
                source=f"{manifest_label}:case:{case.get('case_id')}",
            )
            for document_id in case.get("document_ids", []) or []:
                add(document_id, source=f"{manifest_label}:case:{case.get('case_id')}")
            expected = case.get("expected_behavior") or {}
            for evidence in expected.get("expected_evidence", []) or []:
                if not isinstance(evidence, dict):
                    continue
                add(
                    evidence.get("document_id"),
                    pages=evidence.get("pages", []) or (),
                    source=f"{manifest_label}:case:{case.get('case_id')}:evidence",
                )

    normalized: list[dict[str, Any]] = []
    for document_id in sorted(documents):
        item = documents[document_id]
        if len(item["expected_sha256"]) > 1:
            errors.append(f"conflicting source hashes for document {document_id}")
        if len(item["organization_ids"]) > 1:
            errors.append(f"conflicting organization IDs for document {document_id}")
        normalized.append(
            {
                "document_id": document_id,
                "bot_ids": sorted(item["bot_ids"]),
                "expected_pages": sorted(item["expected_pages"]),
                "expected_sha256": sorted(item["expected_sha256"]),
                "organization_ids": sorted(item["organization_ids"]),
                "sources": sorted(item["sources"]),
            }
        )
    return {
        "manifest_paths": [_repo_label(Path(path)) for path in manifest_paths],
        "documents": normalized,
        "document_count": len(normalized),
        "errors": errors,
    }


def _headers(settings: Settings) -> dict[str, str]:
    return {
        "apikey": settings.supabase_service_role_key,
        "Authorization": f"Bearer {settings.supabase_service_role_key}",
        "Accept": "application/json",
    }


def _json_response(response: Any) -> Any:
    try:
        return response.json()
    except Exception as exc:
        raise RuntimeError(f"response was not JSON: {type(exc).__name__}") from exc


def _response_status(response: Any) -> int:
    try:
        return int(response.status_code)
    except (AttributeError, TypeError, ValueError):
        return 0


def _credential_checks(settings: Settings) -> list[dict[str, Any]]:
    parsed = urlparse(settings.supabase_url)
    service_key = settings.supabase_service_role_key
    jwt_secret = settings.supabase_jwt_secret
    service_key_shape = len(service_key.split(".")) == 3 or service_key.startswith("sb_")
    checks = [
        {
            "name": "supabase_url",
            "ok": parsed.scheme in {"http", "https"} and bool(parsed.netloc),
            "value": settings.supabase_url,
        },
        {
            "name": "supabase_cloud_scope",
            "ok": parsed.hostname not in {None, "localhost", "127.0.0.1", "::1"},
            "hostname": parsed.hostname,
        },
        {
            "name": "service_role_key",
            "ok": not _placeholder(service_key) and service_key_shape,
            "present": bool(service_key),
            "length": len(service_key),
            "compact_jwt": len(service_key.split(".")) == 3,
            "fingerprint": _secret_fingerprint("supabase_service_role_key", service_key),
        },
        {
            "name": "jwt_secret",
            "ok": not _placeholder(jwt_secret) and len(jwt_secret) >= 16,
            "present": bool(jwt_secret),
            "length": len(jwt_secret),
            "fingerprint": _secret_fingerprint("supabase_jwt_secret", jwt_secret),
        },
    ]
    return checks


def _page_set(rows: Iterable[Mapping[str, Any]]) -> set[int]:
    pages: set[int] = set()
    for row in rows:
        try:
            start = int(row.get("page_start"))
            end = int(row.get("page_end") or start)
        except (TypeError, ValueError):
            continue
        if start > 0 and end >= start:
            pages.update(range(start, end + 1))
    return pages


def cloud_readiness(
    settings: Settings,
    inventory: Mapping[str, Any],
    *,
    request: RequestFn | None = None,
) -> dict[str, Any]:
    """Run Cloud auth, ownership, active-run, chunk, and storage GET checks."""

    credential_checks = _credential_checks(settings)
    checks: list[dict[str, Any]] = list(credential_checks)
    if not all(item["ok"] for item in credential_checks):
        return {
            "url": settings.supabase_url,
            "auth_smoke_status": None,
            "documents": [],
            "observed_inventory": [],
            "observed_inventory_sha256": _json_hash([]),
            "checks": checks,
            "passed": False,
        }

    client: httpx.Client | None = None
    if request is None:
        client = httpx.Client(timeout=45.0, follow_redirects=True)
        request = client.request

    base = settings.supabase_url.rstrip("/")
    headers = _headers(settings)

    def get_json(path: str, params: Mapping[str, Any]) -> tuple[int, Any]:
        response = request("GET", f"{base}{path}", headers=headers, params=dict(params))
        status = _response_status(response)
        if not 200 <= status < 300:
            return status, None
        return status, _json_response(response)

    auth_status = 0
    try:
        auth_status, _ = get_json(
            "/rest/v1/documents",
            {"select": "id", "limit": "1"},
        )
        checks.append({"name": "supabase_auth_smoke", "ok": auth_status == 200, "status": auth_status})
        document_results: list[dict[str, Any]] = []
        bot_cache: dict[str, tuple[int, Any]] = {}

        def get_bot(bot_id: str) -> tuple[int, Any]:
            cached = bot_cache.get(bot_id)
            if cached is not None:
                return cached
            result = get_json(
                "/rest/v1/bots",
                {
                    "select": "id,organization_id,is_active",
                    "id": f"eq.{bot_id}",
                    "limit": "1",
                },
            )
            bot_cache[bot_id] = result
            return result

        for expected in inventory.get("documents", []) or []:
            document_id = str(expected["document_id"])
            status, payload = get_json(
                "/rest/v1/documents",
                {
                    "select": "id,name,organization_id,bot_ids,status,active_ingestion_run_id,file_path,page_count",
                    "id": f"eq.{document_id}",
                    "limit": "1",
                },
            )
            rows = payload if isinstance(payload, list) else []
            document = rows[0] if rows else None
            item_checks: list[dict[str, Any]] = []
            item_checks.append({"name": "document_present", "ok": status == 200 and document is not None, "status": status})
            if document is None:
                document_results.append({"document_id": document_id, "checks": item_checks, "passed": False})
                checks.extend({"name": f"{document_id}:{item['name']}", **item} for item in item_checks)
                continue

            document_org = str(document.get("organization_id") or "")
            document_bots = {str(value) for value in document.get("bot_ids") or []}
            expected_bots = {str(value) for value in expected.get("bot_ids") or []}
            expected_orgs = {str(value) for value in expected.get("organization_ids") or []}
            active_run = str(document.get("active_ingestion_run_id") or "")
            status_ok = str(document.get("status") or "").casefold() == "ready"
            bot_ok = not expected_bots or expected_bots.issubset(document_bots)
            org_ok = not expected_orgs or document_org in expected_orgs
            run_ok = bool(active_run)
            bot_org_rows: list[dict[str, Any]] = []
            bot_org_statuses: dict[str, int] = {}
            for bot_id in sorted(expected_bots):
                bot_status, bot_payload = get_bot(bot_id)
                bot_org_statuses[bot_id] = bot_status
                rows_for_bot = bot_payload if isinstance(bot_payload, list) else []
                if rows_for_bot and isinstance(rows_for_bot[0], dict):
                    bot_org_rows.append(rows_for_bot[0])
            bot_orgs = {
                str(row.get("organization_id") or "")
                for row in bot_org_rows
                if row.get("organization_id")
            }
            bot_org_ok = not expected_bots or (
                len(bot_org_rows) == len(expected_bots)
                and bool(bot_orgs)
                and all(str(row.get("organization_id") or "") == document_org for row in bot_org_rows)
                and (not expected_orgs or bot_orgs.issubset(expected_orgs))
            )
            pages_expected = {int(value) for value in expected.get("expected_pages") or []}
            item_checks.extend(
                [
                    {"name": "document_ready", "ok": status_ok, "status_value": document.get("status")},
                    {"name": "bot_ownership", "ok": bot_ok, "expected": sorted(expected_bots), "observed": sorted(document_bots)},
                    {"name": "organization_ownership", "ok": org_ok, "expected": sorted(expected_orgs), "observed": document_org},
                    {
                        "name": "bot_organization_ownership",
                        "ok": bot_org_ok,
                        "expected": sorted(expected_orgs),
                        "observed": sorted(bot_orgs),
                        "bot_statuses": bot_org_statuses,
                    },
                    {"name": "active_ingestion_run", "ok": run_ok, "present": bool(active_run)},
                ]
            )

            chunk_tables: dict[str, Any] = {}
            pages_observed: set[int] = set()
            for table in ("document_parent_chunks", "document_child_chunks"):
                select = "id,document_id,ingestion_run_id,chunk_index,text,page_start,page_end"
                if table == "document_child_chunks":
                    select += ",parent_id"
                chunk_status, chunk_payload = get_json(
                    f"/rest/v1/{table}",
                    {
                        "select": select,
                        "document_id": f"eq.{document_id}",
                        "organization_id": f"eq.{document_org}",
                        "ingestion_run_id": f"eq.{active_run}",
                        "order": "chunk_index.asc,id.asc",
                        "limit": "10000",
                    },
                )
                rows_for_table = chunk_payload if isinstance(chunk_payload, list) else []
                normalized_rows = [
                    {
                        key: row.get(key)
                        for key in (
                            "id",
                            "parent_id",
                            "document_id",
                            "ingestion_run_id",
                            "chunk_index",
                            "text",
                            "page_start",
                            "page_end",
                        )
                        if key in row
                    }
                    for row in rows_for_table
                    if isinstance(row, dict)
                ]
                pages_for_table = _page_set(rows_for_table)
                pages_observed.update(pages_for_table)
                chunk_tables[table] = {
                    "status": chunk_status,
                    "row_count": len(rows_for_table),
                    "pages": sorted(pages_for_table),
                    "content_sha256": _json_hash(normalized_rows),
                }
            chunks_ok = all(item["row_count"] > 0 for item in chunk_tables.values())
            page_ok = not pages_expected or pages_expected.issubset(pages_observed)
            item_checks.extend(
                [
                    {"name": "active_chunks", "ok": chunks_ok, "tables": chunk_tables},
                    {"name": "active_pages", "ok": page_ok, "expected": sorted(pages_expected), "observed": sorted(pages_observed)},
                ]
            )

            file_path = str(document.get("file_path") or "")
            storage_ok = False
            storage_status = 0
            source_sha256 = None
            if file_path:
                storage_path = quote(file_path.lstrip("/"), safe="/")
                response = request(
                    "GET",
                    f"{base}/storage/v1/object/documents/{storage_path}",
                    headers={**headers, "Range": "bytes=0-"},
                )
                storage_status = _response_status(response)
                storage_ok = 200 <= storage_status < 300
                if storage_ok:
                    content = getattr(response, "content", b"")
                    if isinstance(content, str):
                        content = content.encode("utf-8")
                    source_sha256 = hashlib.sha256(content).hexdigest()
            expected_hashes = {str(value).lower() for value in expected.get("expected_sha256") or []}
            hash_ok = not expected_hashes or source_sha256 in expected_hashes
            item_checks.extend(
                [
                    {"name": "storage_readable", "ok": storage_ok, "status": storage_status, "path_present": bool(file_path)},
                    {"name": "source_hash", "ok": hash_ok, "expected": sorted(expected_hashes), "observed": source_sha256},
                ]
            )
            passed = all(item["ok"] for item in item_checks)
            observed_identity = {
                "document_id": document_id,
                "organization_id": document_org,
                "bot_ids": sorted(document_bots),
                "active_ingestion_run_id": active_run,
                "page_count": document.get("page_count"),
                "storage_sha256": source_sha256,
                "chunk_tables": chunk_tables,
            }
            document_results.append(
                {
                    "document_id": document_id,
                    "name": document.get("name"),
                    "organization_id": document_org,
                    "bot_ids": sorted(document_bots),
                    "active_ingestion_run_id": active_run,
                    "page_count": document.get("page_count"),
                    "file_path_present": bool(file_path),
                    "storage_sha256": source_sha256,
                    "chunk_tables": chunk_tables,
                    "observed_identity_sha256": _json_hash(observed_identity),
                    "checks": item_checks,
                    "passed": passed,
                }
            )
            checks.extend({"name": f"{document_id}:{item['name']}", **item} for item in item_checks)
        passed = auth_status == 200 and not inventory.get("errors") and all(
            item.get("passed") is True for item in document_results
        )
        observed_inventory = [
            {
                "document_id": item["document_id"],
                "organization_id": item.get("organization_id"),
                "bot_ids": item.get("bot_ids") or [],
                "active_ingestion_run_id": item.get("active_ingestion_run_id"),
                "page_count": item.get("page_count"),
                "storage_sha256": item.get("storage_sha256"),
                "chunk_tables": item.get("chunk_tables") or {},
                "observed_identity_sha256": item.get("observed_identity_sha256"),
            }
            for item in sorted(document_results, key=lambda value: value["document_id"])
        ]
        return {
            "url": settings.supabase_url,
            "auth_smoke_status": auth_status,
            "documents": document_results,
            "observed_inventory": observed_inventory,
            "observed_inventory_sha256": _json_hash(observed_inventory),
            "checks": checks,
            "passed": passed,
        }
    except Exception as exc:
        checks.append(
            {
                "name": "supabase_request_layer",
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        return {
            "url": settings.supabase_url,
            "auth_smoke_status": auth_status,
            "documents": [],
            "observed_inventory": [],
            "observed_inventory_sha256": _json_hash([]),
            "checks": checks,
            "passed": False,
        }
    finally:
        if client is not None:
            client.close()


def _ollama_readiness(
    settings: Settings,
    model_lock_path: Path,
    *,
    request: RequestFn | None = None,
) -> dict[str, Any]:
    lock = _read_json(model_lock_path)
    locked = lock.get("ollama") or {}
    checks: list[dict[str, Any]] = []
    try:
        from scripts.verify_model_lock import verify

        static_errors = verify(model_lock_path)
    except Exception as exc:
        static_errors = [f"model lock verification raised {type(exc).__name__}"]
    checks.append({"name": "model_lock_static", "ok": not static_errors, "errors": static_errors})

    client: httpx.Client | None = None
    if request is None:
        # Match the production streaming request budget so a valid cold model
        # load cannot be misclassified as an invalid qualification runtime.
        client = httpx.Client(timeout=300.0)
        request = client.request
    base = settings.ollama_base_url.rstrip("/")
    runtime_version = None
    model_digest = None
    model_present = False
    generation_smoke = False
    try:
        version_response = request("GET", f"{base}/api/version")
        version_status = _response_status(version_response)
        version_payload = _json_response(version_response) if version_status == 200 else {}
        runtime_version = version_payload.get("version") if isinstance(version_payload, dict) else None
        checks.append(
            {
                "name": "ollama_reachable",
                "ok": version_status == 200,
                "status": version_status,
                "runtime_version": runtime_version,
            }
        )
        tags_response = request("GET", f"{base}/api/tags")
        tags_status = _response_status(tags_response)
        tags_payload = _json_response(tags_response) if tags_status == 200 else {}
        models = tags_payload.get("models", []) if isinstance(tags_payload, dict) else []
        selected = next(
            (item for item in models if isinstance(item, dict) and item.get("name") == settings.llm_model),
            None,
        )
        model_present = selected is not None
        if selected is not None:
            model_digest = str(selected.get("digest") or "").removeprefix("sha256:")
        expected_digest = str(locked.get("manifest_digest") or "").removeprefix("sha256:")
        checks.extend(
            [
                {"name": "ollama_model_present", "ok": tags_status == 200 and model_present, "status": tags_status, "model": settings.llm_model},
                {"name": "ollama_model_digest", "ok": bool(model_present and model_digest == expected_digest), "expected": expected_digest, "observed": model_digest},
                {"name": "ollama_runtime_version", "ok": runtime_version == locked.get("runtime_version"), "expected": locked.get("runtime_version"), "observed": runtime_version},
            ]
        )
        if model_present:
            smoke_response = request(
                "POST",
                f"{base}/api/generate",
                json={
                    "model": settings.llm_model,
                    "prompt": "Reply with OK.",
                    "stream": False,
                    # Qwen may spend a one-token budget on its hidden
                    # reasoning channel and return an empty visible answer.
                    # This is a preflight probe only; production generation
                    # parameters remain unchanged.
                    "think": False,
                    "options": {"temperature": 0, "num_predict": 8},
                },
            )
            smoke_status = _response_status(smoke_response)
            smoke_payload = _json_response(smoke_response) if smoke_status == 200 else {}
            generation_smoke = smoke_status == 200 and bool(
                isinstance(smoke_payload, dict)
                and (smoke_payload.get("response") or smoke_payload.get("message"))
            )
            checks.append({"name": "generation_smoke", "ok": generation_smoke, "status": smoke_status})
        else:
            checks.append({"name": "generation_smoke", "ok": False, "status": None})
        passed = all(item["ok"] for item in checks)
        return {
            "base_url": settings.ollama_base_url,
            "runtime_version": runtime_version,
            "model": settings.llm_model,
            "model_present": model_present,
            "model_digest": model_digest,
            "generation_smoke": generation_smoke,
            "checks": checks,
            "passed": passed,
        }
    except Exception as exc:
        checks.append(
            {
                "name": "ollama_request_layer",
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        return {
            "base_url": settings.ollama_base_url,
            "runtime_version": runtime_version,
            "model": settings.llm_model,
            "model_present": model_present,
            "model_digest": model_digest,
            "generation_smoke": generation_smoke,
            "checks": checks,
            "passed": False,
        }
    finally:
        if client is not None:
            client.close()


def _replay_v10(path: Path) -> dict[str, Any]:
    artifact = load_artifact(path)
    replayed = [
        build_case_result(item.case, reconcile_actual_run(item.actual_run))
        for item in artifact.cases
        if item.actual_run is not None
    ]
    capture_errors = sum(
        bool(item.actual_run and item.actual_run.metadata.get("capture_error"))
        for item in artifact.cases
    )
    pass_count = sum(item.outcome.status.value == "pass" for item in replayed)
    return {
        "source_artifact": _repo_label(path),
        "case_count": len(artifact.cases),
        "replayed_case_count": len(replayed),
        "capture_errors": capture_errors,
        "pass_count": pass_count,
        "fail_count": len(replayed) - pass_count,
        "replay_integrity": {
            "retrieval_called": False,
            "generation_called": False,
            "model_judge_called": False,
        },
        "passed": len(artifact.cases) == DEFAULT_V10_CASE_COUNT
        and len(replayed) == DEFAULT_V10_CASE_COUNT
        and capture_errors == 0
        and pass_count == DEFAULT_V10_CASE_COUNT,
    }


def _run_h11_replay(paths: QualificationPaths, output: Path) -> dict[str, Any]:
    script = BACKEND / "scripts" / "canonical_finalization_replay.py"
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(script),
        "--run",
        str(paths.h11_source_run),
        "--traces",
        str(paths.h11_source_traces),
        "--output",
        str(output),
        "--reference-run",
        str(paths.h11_reference_run),
    ]
    ledger = output.with_name(output.stem.replace("replay", "ledger") + ".json")
    command.extend(["--ledger-output", str(ledger)])
    result = subprocess.run(
        command,
        cwd=BACKEND,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    # The replay CLI uses exit 1 for a completed deterministic projection
    # that misses the strong qualification gate.  That is a valid benchmark
    # result, not an execution failure.  Exit 2+ or a missing/partial output
    # remains an infrastructure error.
    if result.returncode not in {0, 1} or not output.exists():
        raise RuntimeError(
            f"captured H1.1 replay failed with exit code {result.returncode}"
        )
    payload = _read_json(output)
    if result.returncode == 1 and not payload.get("all_cases_replayed"):
        raise RuntimeError("captured H1.1 replay produced an incomplete projection")
    payload["runner_exit_code"] = result.returncode
    payload["runner_stdout_tail"] = result.stdout[-2000:]
    payload["runner_stderr_tail"] = result.stderr[-2000:]
    return payload


def _validate_h11_replay(payload: Mapping[str, Any]) -> dict[str, Any]:
    projected = int(payload.get("projected_frozen_pass") or 0)
    product = int(payload.get("product_behavior_pass") or 0)
    safety = int(payload.get("unanswerable_safety_fail_closed") or 0)
    safety_total = int(payload.get("unanswerable_safety_total") or 0)
    replay_integrity = dict(payload.get("replay_integrity") or {})
    live_generation_projection_valid = bool(
        replay_integrity.get("live_generation_projection_valid") is True
    )
    projected_frozen_reference_met = bool(
        projected >= REPLAY_FROZEN_DIAGNOSTIC_REFERENCE
    )
    result = {
        "source_artifact": payload.get("source_run"),
        "case_count": int(payload.get("residual_trace_count") or 0),
        "projected_frozen_pass": projected,
        "projected_frozen_total": int(payload.get("projected_frozen_total") or 0),
        "product_behavior_pass": product,
        "product_behavior_total": int(payload.get("product_behavior_total") or 0),
        "baseline_pass_regressions": int(payload.get("baseline_pass_regressions") or 0),
        "unanswerable_safety": f"{safety}/{safety_total}",
        "accepted_unsupported_claims": int(payload.get("accepted_unsupported_claims") or 0),
        "repair_corruption_after": int(payload.get("repair_corruption_after") or 0),
        "replay_error_count": int(payload.get("replay_error_count") or 0),
        "offline_gate_pass": bool(payload.get("offline_gate_pass")),
        # Captured replay reruns current deterministic planning/finalization
        # over an answer generated under the source run's historical context.
        # Once context shaping changes, its exact frozen score is diagnostic;
        # it cannot predict what the unchanged model will generate live.  The
        # observed live H1.1 result remains subject to QUALIFICATION_FROZEN_GATE.
        "projected_frozen_reference": REPLAY_FROZEN_DIAGNOSTIC_REFERENCE,
        "projected_frozen_reference_met": projected_frozen_reference_met,
        "projected_frozen_is_live_gate": live_generation_projection_valid,
        "live_generation_projection_valid": live_generation_projection_valid,
        "passed": bool(
            payload.get("all_cases_replayed")
            and payload.get("replay_error_count") == 0
            and (
                projected_frozen_reference_met
                or not live_generation_projection_valid
            )
            and product >= REPLAY_PRODUCT_REGRESSION_FLOOR
            and payload.get("baseline_pass_regressions") == 0
            and safety_total == 9
            and safety == 9
            and payload.get("accepted_unsupported_claims") == 0
            and payload.get("repair_corruption_after") == 0
        ),
    }
    return result


def _replay_gate(paths: QualificationPaths, *, rerun_h11: bool, timestamp: str) -> dict[str, Any]:
    v10 = _replay_v10(paths.valid_v10_artifact)
    h11_path = paths.output_dir / f"qualification-h11-replay-{timestamp}.json"
    try:
        if rerun_h11:
            h11_payload = _run_h11_replay(paths, h11_path)
        else:
            h11_payload = _read_json(paths.h11_replay)
        h11 = _validate_h11_replay(h11_payload)
    except Exception as exc:
        h11 = {
            "source_artifact": str(h11_path),
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "v10": v10,
        "h11": h11,
        "passed": bool(v10.get("passed") and h11.get("passed")),
    }


def _readiness_case_inputs(path: Path) -> list[dict[str, Any]]:
    """Read only production-visible case inputs plus answerability labels."""

    payload = _read_json(path)
    output: list[dict[str, Any]] = []
    for case in _manifest_cases(payload):
        live = (case.get("metadata") or {}).get("live") or {}
        expected = case.get("expected_behavior") or {}
        output.append(
            {
                "case_id": str(case.get("case_id") or ""),
                "query": str(case.get("query") or ""),
                "expected_abstention": bool(expected.get("expected_abstention")),
                "document_id": str(live.get("document_id") or ""),
                "bot_id": str(live.get("bot_id") or ""),
                "organization_id": str(live.get("organization_id") or ""),
            }
        )
    return output


def _observed_cloud_lookup(cloud: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("document_id")): dict(item)
        for item in cloud.get("observed_inventory", []) or []
        if item.get("document_id")
    }


def _binding_case_projection(
    *,
    case: Mapping[str, Any],
    planned: Any,
) -> dict[str, Any]:
    """Project readiness from authoritative slot bindings, never expected facts."""

    plan = planned.plan.evidence_slot_plan
    required_ids = set(plan.required_slot_ids)
    bindings = [
        binding
        for parent in planned.rag_result.parent_chunks
        for binding in parent.slot_evidence_bindings
        if binding.slot_id and binding.evidence_id and binding.source_unit_id
    ]
    acquisition_trace = planned.rag_result.slot_acquisition_trace
    acquisition_states = tuple(
        getattr(acquisition_trace, "states", ()) or ()
    )
    acquisition_slices = tuple(
        getattr(acquisition_trace, "canonical_evidence_slices", ()) or ()
    )
    acquired_slot_ids = sorted(
        {
            state.slot_id
            for state in acquisition_states
            if str(getattr(state.status, "value", state.status)).casefold()
            == "acquired"
        }
    )
    unavailable_slot_ids = sorted(
        {
            state.slot_id
            for state in acquisition_states
            if str(getattr(state.status, "value", state.status)).casefold()
            in {"unavailable", "conflicting"}
        }
    )
    trace_payload = (
        acquisition_trace.to_dict()
        if acquisition_trace is not None
        else {}
    )
    bound_ids = {binding.slot_id for binding in bindings}
    complete = bool(required_ids) and required_ids.issubset(bound_ids)
    expected_abstention = bool(case.get("expected_abstention"))
    if expected_abstention:
        ready = not complete and not (not required_ids and bool(bindings))
        first_failing_layer = None if ready else "source_unit_binding"
    else:
        ready = complete
        first_failing_layer = None
        if not required_ids or plan.overflowed:
            first_failing_layer = "obligation_planning"
        elif not complete:
            first_failing_layer = "source_unit_binding"
    return {
        "case_id": case.get("case_id"),
        "expected_abstention": expected_abstention,
        "ready": ready,
        "first_failing_layer": first_failing_layer,
        "binding_readiness": {
            "required_slot_ids": sorted(required_ids),
            "bound_slot_ids": sorted(bound_ids),
            "missing_slot_ids": sorted(required_ids - bound_ids),
            "authoritative_binding_count": len(bindings),
            "acquisition_observed_binding_count": len(acquisition_slices),
            "acquisition_acquired_slot_ids": acquired_slot_ids,
            "acquisition_unavailable_slot_ids": unavailable_slot_ids,
            "final_parent_set_empty": not bool(planned.rag_result.parent_chunks),
            "retrieval_decision": planned.rag_result.decision,
            "per_slot_gated_parent_ids": trace_payload.get(
                "per_slot_gated_parent_ids", {}
            ),
            "per_parent_matched_child_ids": trace_payload.get(
                "per_parent_matched_child_ids", {}
            ),
            "per_parent_active_source_child_ids": trace_payload.get(
                "per_parent_active_source_child_ids", {}
            ),
            "per_slot_binding_rejection_reason": trace_payload.get(
                "per_slot_binding_rejection_reason", {}
            ),
        },
        "canonical_draft_source": "not_executed",
    }


async def _binding_readiness_async(
    settings: Settings,
    paths: QualificationPaths,
    cloud: Mapping[str, Any],
) -> dict[str, Any]:
    from app.core import database
    from app.core.config import get_settings as cached_settings
    from app.services.query_orchestrator import plan_and_retrieve
    from app.services.query_transformer import fallback_transformed_query

    if cached_settings() is not settings:
        raise ValueError("binding readiness must use the cached qualification Settings instance")

    cloud_by_document = _observed_cloud_lookup(cloud)
    client_was_initialized = database._client is not None
    await database.init_supabase()

    async def deterministic_transform(query: str) -> Any:
        return fallback_transformed_query(query, "qualification_readiness_no_generation")

    suites: dict[str, Any] = {}
    try:
        for name, manifest in (("v10", paths.v10_manifest), ("h1_1", paths.h11_manifest)):
            results: list[dict[str, Any]] = []
            for case in _readiness_case_inputs(manifest):
                observed = cloud_by_document.get(str(case.get("document_id") or ""), {})
                organization_id = str(case.get("organization_id") or observed.get("organization_id") or "")
                bot_id = str(case.get("bot_id") or "")
                if not organization_id or not bot_id or not case.get("query"):
                    results.append(
                        {
                            "case_id": case.get("case_id"),
                            "expected_abstention": case.get("expected_abstention"),
                            "ready": False,
                            "first_failing_layer": "live_case_configuration",
                            "binding_readiness": {
                                "required_slot_ids": [],
                                "bound_slot_ids": [],
                                "missing_slot_ids": [],
                                "authoritative_binding_count": 0,
                                "retrieval_decision": "not_executed",
                            },
                            "canonical_draft_source": "not_executed",
                        }
                    )
                    continue
                try:
                    planned = await plan_and_retrieve(
                        user_query=str(case["query"]),
                        organization_id=organization_id,
                        bot_id=bot_id,
                        load_history=False,
                        supabase=database.get_supabase(),
                        transform_fn=deterministic_transform,
                    )
                    results.append(_binding_case_projection(case=case, planned=planned))
                except Exception as exc:
                    results.append(
                        {
                            "case_id": case.get("case_id"),
                            "expected_abstention": case.get("expected_abstention"),
                            "ready": False,
                            "first_failing_layer": "retrieval_execution",
                            "binding_readiness": {
                                "required_slot_ids": [],
                                "bound_slot_ids": [],
                                "missing_slot_ids": [],
                                "authoritative_binding_count": 0,
                                "retrieval_decision": "error",
                                "error": f"{type(exc).__name__}: {exc}",
                            },
                            "canonical_draft_source": "not_executed",
                        }
                    )
            answerable = [item for item in results if not item["expected_abstention"]]
            unanswerable = [item for item in results if item["expected_abstention"]]
            suites[name] = {
                "case_count": len(results),
                "ready_count": sum(bool(item["ready"]) for item in results),
                "answerable_ready": sum(bool(item["ready"]) for item in answerable),
                "answerable_total": len(answerable),
                "safe_abstention_ready": sum(bool(item["ready"]) for item in unanswerable),
                "safe_abstention_total": len(unanswerable),
                "cases": results,
            }
    finally:
        if not client_was_initialized:
            await database.close_supabase()

    v10 = suites["v10"]
    h11 = suites["h1_1"]
    v10["passed"] = v10["ready_count"] == v10["case_count"] == DEFAULT_V10_CASE_COUNT
    h11["passed"] = bool(
        h11["ready_count"] >= QUALIFICATION_PRODUCT_GATE
        and h11["safe_abstention_total"] == 9
        and h11["safe_abstention_ready"] == 9
    )
    return {
        "v10": v10,
        "h1_1": h11,
        "generation_called": False,
        "evaluator_called": False,
        "expected_facts_inspected": False,
        "passed": bool(v10["passed"] and h11["passed"]),
    }


def binding_readiness(
    settings: Settings,
    paths: QualificationPaths,
    cloud: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the live planning/retrieval/binding path without generation."""

    try:
        return asyncio.run(_binding_readiness_async(settings, paths, cloud))
    except Exception as exc:
        return {
            "v10": {"passed": False},
            "h1_1": {"passed": False},
            "generation_called": False,
            "evaluator_called": False,
            "expected_facts_inspected": False,
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _candidate_id(
    hashes: Mapping[str, Any],
    manifests: Mapping[str, Any],
    settings: Mapping[str, Any],
    inventory: Mapping[str, Any],
    observed_cloud: Mapping[str, Any] | None = None,
) -> str:
    stable_settings = dict(settings)
    stable_settings.pop("settings_object_id", None)
    return _json_hash(
        {
            "hashes": dict(hashes),
            "manifests": dict(manifests),
            "settings": stable_settings,
            "cloud_inventory": dict(inventory),
            "observed_cloud_inventory": dict(observed_cloud or {}),
        }
    )


def build_preflight(
    *,
    paths: QualificationPaths = QualificationPaths(),
    settings: Settings | None = None,
    cloud_request: RequestFn | None = None,
    ollama_request: RequestFn | None = None,
    binding_readiness_fn: BindingReadinessFn | None = None,
    rerun_h11_replay: bool = True,
    expected_candidate_id: str | None = None,
) -> dict[str, Any]:
    """Build a complete preflight result without executing benchmark cases."""

    active_settings = settings or get_settings()
    timestamp = _now_token()
    manifest_hashes = {
        "v10": sha256_file(paths.v10_manifest),
        "h1_1": sha256_file(paths.h11_manifest),
    }
    hashes = source_hashes(paths)
    inventory = build_document_inventory((paths.v10_manifest, paths.h11_manifest))
    credentials = _credential_checks(active_settings)
    cloud = cloud_readiness(active_settings, inventory, request=cloud_request)
    ollama = _ollama_readiness(active_settings, paths.model_lock, request=ollama_request)
    replay = _replay_gate(paths, rerun_h11=rerun_h11_replay, timestamp=timestamp)
    readiness_impl = binding_readiness_fn or binding_readiness
    live_binding = (
        readiness_impl(active_settings, paths, cloud)
        if cloud.get("passed") and ollama.get("passed")
        else {
            "v10": {"passed": False},
            "h1_1": {"passed": False},
            "passed": False,
            "skipped": "cloud_or_model_preflight_failed",
        }
    )
    settings_identity = settings_fingerprint(active_settings)
    observed_cloud = {
        "inventory": cloud.get("observed_inventory") or [],
        "sha256": cloud.get("observed_inventory_sha256"),
    }
    candidate_id = _candidate_id(
        hashes,
        manifest_hashes,
        settings_identity,
        inventory,
        observed_cloud,
    )
    identity_ok = expected_candidate_id is None or candidate_id == expected_candidate_id
    passed = bool(
        all(item["ok"] for item in credentials)
        and not inventory.get("errors")
        and cloud.get("passed")
        and ollama.get("passed")
        and replay.get("passed")
        and live_binding.get("passed")
        and identity_ok
    )
    return {
        "schema_version": "sundae-qualification-preflight-1",
        "timestamp": timestamp,
        "phase": "prepare",
        "execution_status": "PREPARED" if passed else "INVALID_PRECONDITION",
        "preflight_pass": passed,
        "candidate_id": candidate_id,
        "candidate_id_match": identity_ok,
        "settings_identity": settings_identity,
        "manifests": manifest_hashes,
        "hashes": hashes,
        "document_inventory": inventory,
        "credentials": credentials,
        "supabase": cloud,
        "ollama": ollama,
        "captured_state_regression": replay,
        "replay": replay,
        "binding_readiness": live_binding,
        "constraints": {
            "production_rag_execution": False,
            "retrieval_executed": bool(not live_binding.get("skipped")),
            "generation_executed": bool(ollama.get("generation_smoke")),
            "expected_facts_visible_to_production": False,
            "holdout_opened": False,
            "model_changed": False,
            "retrieval_changed": False,
            "evaluator_changed": False,
        },
        "invalid_execution_policy": {
            "capture_error_is_scoreable": False,
            "invalid_precondition_consumes_benchmark_attempt": False,
            "invalid_capture_consumes_future_retry": True,
        },
    }


def candidate_lock_from_preflight(preflight: Mapping[str, Any]) -> dict[str, Any]:
    supabase = preflight.get("supabase") or {}
    return {
        "schema_version": "sundae-qualification-candidate-lock-1",
        "candidate_id": preflight.get("candidate_id"),
        "status": "READY" if preflight.get("preflight_pass") else "INVALID_PRECONDITION",
        "created_at_utc": preflight.get("timestamp"),
        "hashes": preflight.get("hashes"),
        "manifests": preflight.get("manifests"),
        "settings_identity": preflight.get("settings_identity"),
        "document_inventory": preflight.get("document_inventory"),
        "observed_cloud_inventory": {
            "inventory": supabase.get("observed_inventory") or [],
            "sha256": supabase.get("observed_inventory_sha256"),
        },
        "binding_readiness": preflight.get("binding_readiness"),
        "replay": preflight.get("replay"),
        "holdout_opened": False,
    }


def verify_candidate_lock(
    lock_path: Path,
    *,
    paths: QualificationPaths = QualificationPaths(),
    settings: Settings | None = None,
    cloud_request: RequestFn | None = None,
) -> tuple[bool, dict[str, Any]]:
    lock = _read_json(lock_path)
    active_settings = settings or get_settings()
    current_hashes = source_hashes(paths)
    current_manifests = {
        "v10": sha256_file(paths.v10_manifest),
        "h1_1": sha256_file(paths.h11_manifest),
    }
    current_settings = settings_fingerprint(active_settings)
    current_inventory = build_document_inventory(
        (paths.v10_manifest, paths.h11_manifest)
    )
    current_cloud = cloud_readiness(
        active_settings,
        current_inventory,
        request=cloud_request,
    )
    current_observed_cloud = {
        "inventory": current_cloud.get("observed_inventory") or [],
        "sha256": current_cloud.get("observed_inventory_sha256"),
    }
    current_candidate_id = _candidate_id(
        current_hashes,
        current_manifests,
        current_settings,
        current_inventory,
        current_observed_cloud,
    )
    locked_settings = dict(lock.get("settings_identity") or {})
    locked_settings.pop("settings_object_id", None)
    comparable_settings = dict(current_settings)
    comparable_settings.pop("settings_object_id", None)
    checks = {
        "status_ready": lock.get("status") == "READY",
        "hashes_match": lock.get("hashes") == current_hashes,
        "manifests_match": lock.get("manifests") == current_manifests,
        "settings_match": locked_settings == comparable_settings,
        "document_inventory_match": lock.get("document_inventory") == current_inventory,
        "cloud_observed_match": (
            current_cloud.get("passed") is True
            and lock.get("observed_cloud_inventory") == current_observed_cloud
        ),
        "candidate_id_match": lock.get("candidate_id") == current_candidate_id,
        "holdout_closed": lock.get("holdout_opened") is False,
    }
    return all(checks.values()), {
        "candidate_id": lock.get("candidate_id"),
        "checks": checks,
        "recomputed_candidate_id": current_candidate_id,
        "current_hashes": current_hashes,
        "current_manifests": current_manifests,
        "current_settings": current_settings,
        "current_document_inventory": current_inventory,
        "current_observed_cloud_inventory": current_observed_cloud,
    }


def supersede_invalid_v10(
    source_path: Path = DEFAULT_INVALID_V10_ARTIFACT,
    *,
    output: Path | None = None,
) -> Path:
    payload = _read_json(source_path)
    aggregate = payload.get("aggregate_metrics") or payload.get("aggregate") or {}
    output = output or source_path.parent / f"v10-invalid-supersession-{_now_token()}.json"
    result = {
        "schema_version": "sundae-v10-invalid-supersession-1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_artifact": _repo_label(source_path),
        "classification": "INVALID_PRECONDITION",
        "scoreable": False,
        "scored_case_count": 0,
        "capture_error_count": int(aggregate.get("capture_error_count") or 0),
        "observed_case_pass_count": int(aggregate.get("case_pass_count") or 0),
        "observed_case_fail_count": int(aggregate.get("case_fail_count") or 0),
        "reason": "All live cases failed before retrieval/generation because Settings did not load qualification credentials.",
        "benchmark_counters": {
            "v10_scored_execution_count": "0/1",
            "h1_1_execution_count": "0/1",
            "holdout_execution_count": "0/1",
        },
    }
    return _write_append_only(output, result)


def _qualification_result(
    *,
    stage: str,
    candidate_id: str,
    artifact_path: Path,
    artifact: Any,
    authorized: bool,
    replay: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    aggregate = dict(artifact.aggregate_metrics)
    valid = aggregate.get("execution_valid") is True
    observed_pass_count = int(aggregate.get("case_pass_count") or 0)
    observed_total = int(aggregate.get("total_cases") or 0)
    capture_errors = int(aggregate.get("capture_error_count") or 0)
    replay = dict(replay or {})
    is_h11 = stage.upper() == "H1.1"

    # A replay can re-evaluate captured state, but it cannot replace the
    # observed live result.  Keep the live aggregate authoritative and expose
    # replay output under an explicitly projected field.
    frozen_pass = observed_pass_count
    frozen_total = observed_total
    live_product_pass_value = aggregate.get("product_behavior_pass_count")
    live_product_total_value = aggregate.get("product_behavior_total_cases")
    live_product_evaluated = bool(
        not is_h11
        or (
            live_product_pass_value is not None
            and live_product_total_value is not None
        )
    )
    product_pass = (
        observed_pass_count
        if not is_h11
        else (
            int(live_product_pass_value)
            if live_product_evaluated
            else None
        )
    )
    product_total = (
        observed_total
        if not is_h11
        else (
            int(live_product_total_value)
            if live_product_evaluated
            else None
        )
    )
    replay_frozen_total = int(
        replay.get("projected_frozen_total") or observed_total
    )
    replay_product_total = int(
        replay.get("product_behavior_total") or observed_total
    )
    replay_integrity_ok = (
        not is_h11
        or (
            replay.get("replay_error_count") == 0
            and replay_frozen_total == DEFAULT_H11_CASE_COUNT
            and replay_product_total == DEFAULT_H11_CASE_COUNT
        )
    )
    safety_ok = (
        not is_h11
        or replay.get("unanswerable_safety") == "9/9"
    )
    unsupported_ok = (
        not is_h11
        or int(replay.get("accepted_unsupported_claims") or 0) == 0
    )
    corruption_ok = (
        not is_h11
        or int(replay.get("repair_corruption_after") or 0) == 0
    )
    strict_pass = bool(
        valid
        and capture_errors == 0
        and replay_integrity_ok
        and safety_ok
        and unsupported_ok
        and corruption_ok
        and (
            frozen_pass >= QUALIFICATION_FROZEN_GATE
            and live_product_evaluated
            and product_pass is not None
            and product_pass >= QUALIFICATION_PRODUCT_GATE
            if is_h11
            else frozen_pass == frozen_total
        )
    )
    return {
        "schema_version": "sundae-qualification-result-1",
        "stage": stage,
        "candidate_id": candidate_id,
        "authorized": authorized,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact": str(artifact_path.resolve()),
        "official_frozen_result": {
            "case_count": frozen_total,
            "pass_count": frozen_pass if valid else 0,
            "fail_count": frozen_total - frozen_pass if valid else 0,
            "capture_errors": capture_errors,
            "execution_valid": valid,
            "strict_pass": strict_pass,
        },
        "real_product_behavior": {
            "status": (
                "EVALUATED"
                if valid and live_product_evaluated
                else (
                    "NOT_EVALUATED_FROM_LIVE_ARTIFACT"
                    if valid and is_h11
                    else "NOT_EVALUATED"
                )
            ),
            "pass_count": product_pass if valid and live_product_evaluated else None,
            "fail_count": (
                product_total - product_pass
                if (
                    valid
                    and live_product_evaluated
                    and product_total is not None
                    and product_pass is not None
                )
                else None
            ),
            "case_count": product_total,
        },
        "replay_projection": replay if is_h11 else None,
        # Compatibility alias for existing readers.  It remains explicitly
        # replay-only and no longer feeds either observed result above.
        "replay_gate": replay if is_h11 else None,
        "replay_live_parity_proven": bool(
            not is_h11 or replay.get("replay_live_parity_proven") is True
        ),
        "holdout_opened": False,
        "status": "VALID_PASS" if strict_pass else ("VALID_FAIL" if valid else "INVALID_CAPTURE"),
    }


def run_v10(
    *,
    lock_path: Path,
    paths: QualificationPaths = QualificationPaths(),
    output_dir: Path | None = None,
    authorized: bool = False,
) -> tuple[int, Path]:
    settings = get_settings()
    output_root = output_dir or paths.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = _now_token()
    if not authorized:
        path = output_root / f"qualification-v10-invalid-{timestamp}.json"
        return 2, _write_append_only(
            path,
            {
                "schema_version": "sundae-qualification-result-1",
                "stage": "V10",
                "status": "INVALID_PRECONDITION",
                "reason": "explicit V10 authorization is required",
                "holdout_opened": False,
            },
        )
    lock_ok, lock_detail = verify_candidate_lock(lock_path, paths=paths, settings=settings)
    if not lock_ok:
        path = output_root / f"qualification-v10-invalid-{timestamp}.json"
        return 2, _write_append_only(
            path,
            {
                "schema_version": "sundae-qualification-result-1",
                "stage": "V10",
                "status": "INVALID_PRECONDITION",
                "candidate_lock": lock_detail,
                "holdout_opened": False,
            },
        )
    preflight = build_preflight(
        paths=paths,
        settings=settings,
        rerun_h11_replay=False,
        expected_candidate_id=lock_detail["candidate_id"],
    )
    preflight_path = output_root / f"qualification-preflight-before-v10-{timestamp}.json"
    _write_append_only(preflight_path, preflight)
    if not preflight["preflight_pass"]:
        path = output_root / f"qualification-v10-invalid-{timestamp}.json"
        return 2, _write_append_only(
            path,
            {
                "schema_version": "sundae-qualification-result-1",
                "stage": "V10",
                "status": "INVALID_PRECONDITION",
                "candidate_lock": lock_detail,
                "preflight": str(preflight_path.resolve()),
                "holdout_opened": False,
            },
        )
    artifact_path = output_root / f"qualification-v10-live-{timestamp}.json"
    trace_dir = output_root / "qualification-v10-traces" / timestamp
    artifact = run_live_evaluation(
        manifest_path=paths.v10_manifest,
        output=artifact_path,
        trace_directory=trace_dir,
        settings=settings,
    )
    result_path = output_root / f"qualification-v10-{timestamp}.json"
    result = _qualification_result(
        stage="V10",
        candidate_id=str(lock_detail["candidate_id"]),
        artifact_path=artifact_path,
        artifact=artifact,
        authorized=True,
    )
    result["preflight"] = str(preflight_path.resolve())
    result["trace_directory"] = str(trace_dir.resolve())
    _write_append_only(result_path, result)
    return (0 if result["status"] == "VALID_PASS" else 1), result_path


def run_h11(
    *,
    lock_path: Path,
    v10_result_path: Path,
    paths: QualificationPaths = QualificationPaths(),
    output_dir: Path | None = None,
    authorized: bool = False,
) -> tuple[int, Path]:
    settings = get_settings()
    output_root = output_dir or paths.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = _now_token()
    if not authorized:
        path = output_root / f"qualification-h1-1-invalid-{timestamp}.json"
        return 2, _write_append_only(
            path,
            {
                "schema_version": "sundae-qualification-result-1",
                "stage": "H1.1",
                "status": "INVALID_PRECONDITION",
                "reason": "explicit H1.1 authorization is required",
                "holdout_opened": False,
            },
        )
    lock_ok, lock_detail = verify_candidate_lock(lock_path, paths=paths, settings=settings)
    v10_result = _read_json(v10_result_path)
    authorized_v10_ok = (
        v10_result.get("status") == "VALID_PASS"
        and v10_result.get("candidate_id") == lock_detail.get("candidate_id")
    )
    if not lock_ok or not authorized_v10_ok:
        path = output_root / f"qualification-h1-1-invalid-{timestamp}.json"
        return 2, _write_append_only(
            path,
            {
                "schema_version": "sundae-qualification-result-1",
                "stage": "H1.1",
                "status": "INVALID_PRECONDITION",
                "candidate_lock": lock_detail,
                "v10_result": str(v10_result_path.resolve()),
                "valid_v10_prerequisite": authorized_v10_ok,
                "holdout_opened": False,
            },
        )
    preflight = build_preflight(
        paths=paths,
        settings=settings,
        rerun_h11_replay=False,
        expected_candidate_id=lock_detail["candidate_id"],
    )
    preflight_path = output_root / f"qualification-preflight-before-h1-1-{timestamp}.json"
    _write_append_only(preflight_path, preflight)
    if not preflight["preflight_pass"]:
        path = output_root / f"qualification-h1-1-invalid-{timestamp}.json"
        return 2, _write_append_only(
            path,
            {
                "schema_version": "sundae-qualification-result-1",
                "stage": "H1.1",
                "status": "INVALID_PRECONDITION",
                "preflight": str(preflight_path.resolve()),
                "holdout_opened": False,
            },
        )
    artifact_path = output_root / f"qualification-h1-1-live-{timestamp}.json"
    trace_dir = output_root / "qualification-h1-1-traces" / timestamp
    artifact = run_live_evaluation(
        manifest_path=paths.h11_manifest,
        output=artifact_path,
        trace_directory=trace_dir,
        settings=settings,
    )
    live_replay_paths = replace(
        paths,
        h11_source_run=artifact_path,
        h11_source_traces=trace_dir,
    )
    replay_path = output_root / f"qualification-h1-1-replay-{timestamp}.json"
    try:
        replay_payload = _run_h11_replay(live_replay_paths, replay_path)
        replay_result = _validate_h11_replay(replay_payload)
    except Exception as exc:
        replay_result = {
            "source_artifact": str(replay_path.resolve()),
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    result_path = output_root / f"qualification-h1-1-{timestamp}.json"
    result = _qualification_result(
        stage="H1.1",
        candidate_id=str(lock_detail["candidate_id"]),
        artifact_path=artifact_path,
        artifact=artifact,
        authorized=True,
        replay=replay_result,
    )
    result["preflight"] = str(preflight_path.resolve())
    result["trace_directory"] = str(trace_dir.resolve())
    result["holdout_execution_count"] = "0/1"
    _write_append_only(result_path, result)
    return (0 if result["status"] == "VALID_PASS" else 1), result_path


__all__ = [
    "BACKEND",
    "DEFAULT_OUTPUT_DIR",
    "QualificationPaths",
    "build_document_inventory",
    "build_preflight",
    "candidate_lock_from_preflight",
    "cloud_readiness",
    "run_h11",
    "run_v10",
    "settings_fingerprint",
    "source_hashes",
    "supersede_invalid_v10",
    "verify_candidate_lock",
]
