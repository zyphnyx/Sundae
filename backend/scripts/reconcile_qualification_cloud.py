"""Reconcile the frozen controlled corpus in the qualification Cloud project.

This is an explicit maintenance command.  It replaces only the original
storage object for an existing controlled document and then runs the existing
document reprocessing path.  It never creates/deletes document rows, changes a
manifest, changes bot/organization ownership, or touches evaluation cases.

The command is read-only unless ``--apply`` is supplied.  A before-mutation
artifact is written before the first storage update, and the result is written
as a separate append-only artifact after processing.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
H11_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
OUTPUT_DIR = BACKEND / "evaluation" / "qualification"
STORAGE_BUCKET = "documents"
STORAGE_VERIFY_TIMEOUT_SECONDS = 60
STORAGE_VERIFY_INTERVAL_SECONDS = 2

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.core.config import get_settings  # noqa: E402
from app.core.database import close_supabase, get_supabase, init_supabase  # noqa: E402
from app.services.document_ingestion import (  # noqa: E402
    DocumentIngestionJob,
    _claim_document_job,
    _run_claimed_job_with_heartbeat,
)
from storage3._async.file_api import relative_path_to_parts  # noqa: E402


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_append_only(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return value


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(WORKSPACE.resolve()))
    except ValueError:
        return str(path.resolve())


def _preflight_observed_hash(preflight: dict[str, Any], document_id: str) -> str | None:
    for document in preflight.get("supabase", {}).get("documents", []) or []:
        if str(document.get("document_id")) != document_id:
            continue
        for check in document.get("checks", []) or []:
            if check.get("name") == "source_hash":
                observed = check.get("observed")
                return str(observed).lower() if observed else None
    return None


async def _download_uncached(client: Any, file_path: str) -> bytes:
    """Read an object with cache revalidation for post-update verification."""

    bucket = client.storage.from_(STORAGE_BUCKET)
    response = await bucket._request(  # noqa: SLF001 - maintenance verification
        "GET",
        ["object", bucket.id, *relative_path_to_parts(file_path)],
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
    )
    return response.content


async def _wait_for_expected_hash(
    client: Any,
    file_path: str,
    expected_hash: str,
    *,
    timeout_seconds: int = STORAGE_VERIFY_TIMEOUT_SECONDS,
) -> tuple[bytes, int]:
    """Wait for Storage read-after-write propagation before reprocessing.

    The deployed Storage service can acknowledge an overwrite while a
    subsequent GET still serves the previous object briefly.  A single
    immediate read is therefore not a safe mutation failure signal.  Keep
    polling bounded and verify the content hash before touching ingestion.
    """

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    attempts = 0
    last_hash: str | None = None
    while True:
        attempts += 1
        data = await _download_uncached(client, file_path)
        last_hash = _sha256(data)
        if last_hash == expected_hash:
            return data, attempts
        if loop.time() >= deadline:
            raise RuntimeError(
                "Storage verification timeout: "
                f"expected={expected_hash}, last={last_hash}, attempts={attempts}"
            )
        await asyncio.sleep(STORAGE_VERIFY_INTERVAL_SECONDS)


async def _single_row(client: Any, table: str, document_id: str, select: str) -> dict[str, Any]:
    response = await (
        client.table(table)
        .select(select)
        .eq("id", document_id)
        .limit(2)
        .execute()
    )
    rows = list(response.data or [])
    if len(rows) != 1:
        raise RuntimeError(f"Expected one {table} row for {document_id}, got {len(rows)}")
    return dict(rows[0])


async def _inspect_targets(
    client: Any,
    manifest: dict[str, Any],
    preflight: dict[str, Any],
    resume_document_ids: set[str],
) -> list[dict[str, Any]]:
    activation_org = str(manifest.get("activation_organization_id") or "")
    activation_bot = str(manifest.get("activation_controlled_bot_id") or "")
    if not activation_org or not activation_bot:
        raise RuntimeError("H1.1 manifest lacks controlled organization or bot")

    bot = await _single_row(client, "bots", activation_bot, "id,organization_id,is_active")
    if str(bot.get("organization_id") or "") != activation_org or bot.get("is_active") is not True:
        raise RuntimeError(f"Controlled bot ownership is not valid: {bot}")

    targets: list[dict[str, Any]] = []
    for corpus in manifest.get("corpus", []) or []:
        if not isinstance(corpus, dict) or corpus.get("lane") != "controlled":
            continue
        document_id = str(corpus.get("document_id") or "")
        corpus_bot = str(corpus.get("bot_id") or "")
        source_path = WORKSPACE / str(corpus.get("source_path") or "")
        expected_hash = str(corpus.get("sha256") or "").lower().removeprefix("sha256:")
        if not document_id or corpus_bot != activation_bot or not expected_hash:
            raise RuntimeError(f"Invalid controlled corpus binding: {corpus}")
        if not source_path.is_file():
            raise RuntimeError(f"Frozen source file is missing: {source_path}")

        local_bytes = source_path.read_bytes()
        local_hash = _sha256(local_bytes)
        if local_hash != expected_hash:
            raise RuntimeError(f"Frozen local hash mismatch for {document_id}: {local_hash}")

        document = await _single_row(
            client,
            "documents",
            document_id,
            "id,name,organization_id,bot_ids,status,file_path,file_size_bytes,active_ingestion_run_id,processing_ingestion_run_id",
        )
        document_org = str(document.get("organization_id") or "")
        document_bots = {str(value) for value in document.get("bot_ids") or []}
        if document_org != activation_org:
            raise RuntimeError(f"Document organization mismatch for {document_id}: {document_org}")
        if activation_bot not in document_bots:
            raise RuntimeError(f"Controlled bot is not linked to {document_id}")
        if str(document.get("status") or "").casefold() != "ready":
            raise RuntimeError(f"Document is not ready for controlled reingestion: {document_id}")
        file_path = str(document.get("file_path") or "")
        if not file_path:
            raise RuntimeError(f"Document has no original storage path: {document_id}")

        cloud_bytes = await _download_uncached(client, file_path)
        cloud_hash = _sha256(cloud_bytes)
        recorded_hash = _preflight_observed_hash(preflight, document_id)
        already_reconciled = document_id in resume_document_ids and cloud_hash == expected_hash
        if recorded_hash != cloud_hash and cloud_hash != expected_hash and not already_reconciled:
            raise RuntimeError(
                f"Cloud changed after preflight for {document_id}: "
                f"recorded={recorded_hash}, current={cloud_hash}"
            )
        if cloud_hash == expected_hash and not already_reconciled:
            # The preflight was stale for this document; never rewrite a
            # document that no longer needs reconciliation.
            continue
        targets.append(
            {
                "alias": corpus.get("alias"),
                "document_id": document_id,
                "name": document.get("name"),
                "organization_id": document_org,
                "bot_id": activation_bot,
                "file_path": file_path,
                "status_before": document.get("status"),
                "active_ingestion_run_id_before": document.get("active_ingestion_run_id"),
                "processing_ingestion_run_id_before": document.get("processing_ingestion_run_id"),
                "local_path": _relative(source_path),
                "local_size": len(local_bytes),
                "cloud_size_before": len(cloud_bytes),
                "expected_sha256": expected_hash,
                "local_sha256": local_hash,
                "cloud_sha256_before": cloud_hash,
                "preflight_observed_sha256": recorded_hash,
                "storage_already_reconciled": already_reconciled,
                "local_bytes": local_bytes,
            }
        )
    return targets


def _public_target(target: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in target.items() if key != "local_bytes"}


def _resume_document_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    payload = _load_json(path)
    ids: set[str] = set()
    for operation in payload.get("operations", []) or []:
        if operation.get("storage_update") == "UPDATED" and operation.get("reingestion") != "READY":
            document_id = str(operation.get("document_id") or "")
            if document_id:
                ids.add(document_id)
    return ids


async def _reprocess_one(client: Any, target: dict[str, Any], settings: Any) -> dict[str, Any]:
    document_id = target["document_id"]
    organization_id = target["organization_id"]
    row = await _single_row(
        client,
        "documents",
        document_id,
        "id,status,organization_id,file_path,active_ingestion_run_id",
    )
    original_status = str(row.get("status") or "")
    if original_status != "ready" or str(row.get("organization_id") or "") != organization_id:
        raise RuntimeError(f"Document changed before queueing: {document_id}")

    queued = await (
        client.table("documents")
        .update(
            {
                "status": "pending",
                "processing_stage": "queued",
                "progress_percent": 0,
                "processing_detail": {},
                "error_code": None,
                "error_message": None,
                "processing_started_at": None,
                "processing_finished_at": None,
                "processing_ingestion_run_id": None,
                "ingestion_claim_owner": None,
                "ingestion_lease_expires_at": None,
            }
        )
        .eq("id", document_id)
        .eq("organization_id", organization_id)
        .eq("status", original_status)
    ).execute()
    if not queued.data:
        raise RuntimeError(f"Document state changed before queueing: {document_id}")

    worker_id = str(uuid.uuid4())
    claimed = await _claim_document_job(
        client,
        DocumentIngestionJob(document_id, organization_id),
        worker_id=worker_id,
        lease_seconds=settings.document_ingestion_lease_seconds,
    )
    if claimed is None:
        raise RuntimeError(f"Another worker claimed {document_id}")
    await _run_claimed_job_with_heartbeat(
        client,
        claimed,
        settings=settings,
        is_cancelled=lambda: False,
    )
    final = await _single_row(
        client,
        "documents",
        document_id,
        "id,name,status,processing_stage,progress_percent,error_code,error_message,active_ingestion_run_id,processing_ingestion_run_id,page_count,text_char_count",
    )
    if str(final.get("status") or "") != "ready":
        raise RuntimeError(f"Reingestion did not finish ready for {document_id}: {final}")
    return final


async def _run(args: argparse.Namespace) -> int:
    timestamp = _timestamp()
    preflight_path = Path(args.preflight).resolve()
    manifest = _load_json(H11_MANIFEST)
    preflight = _load_json(preflight_path)
    resume_ids = _resume_document_ids(Path(args.resume_result).resolve()) if args.resume_result else set()
    settings = get_settings()
    await init_supabase()
    try:
        client = get_supabase()
        targets = await _inspect_targets(client, manifest, preflight, resume_ids)
        before = {
            "schema_version": "sundae-qualification-cloud-reconciliation-2",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "apply" if args.apply else "dry_run",
            "source_preflight": _relative(preflight_path),
            "source_manifest": _relative(H11_MANIFEST),
            "target_scope": "controlled corpus entries whose current Cloud source hash differs from the frozen local hash",
            "target_count": len(targets),
            "targets": [_public_target(target) for target in targets],
            "mutation_started": False,
            "holdout_accessed": False,
            "benchmark_executed": False,
            "manifest_changed": False,
            "document_rows_created": 0,
            "document_rows_deleted": 0,
        }
        before_path = OUTPUT_DIR / f"qualification-cloud-reconciliation-before-{timestamp}.json"
        _write_append_only(before_path, before)

        if not args.apply:
            print(json.dumps({"mode": "dry_run", "before": str(before_path.resolve()), "target_count": len(targets)}, ensure_ascii=False))
            return 0

        operations: list[dict[str, Any]] = []
        overall_ok = True
        for index, target in enumerate(targets, start=1):
            document_id = target["document_id"]
            operation: dict[str, Any] = {
                "ordinal": index,
                "document_id": document_id,
                "alias": target["alias"],
                "name": target["name"],
                "storage_update": "NOT_STARTED",
                "storage_sha256_after": None,
                "storage_size_after": None,
                "storage_verification_attempts": 0,
                "reingestion": "NOT_STARTED",
                "final": None,
                "error": None,
            }
            print(f"[{index}/{len(targets)}] reconciling {target['name']} ({document_id})", flush=True)
            try:
                if target.get("storage_already_reconciled"):
                    operation["storage_update"] = "ALREADY_RECONCILED"
                    updated_bytes, attempts = await _wait_for_expected_hash(
                        client,
                        target["file_path"],
                        target["expected_sha256"],
                    )
                else:
                    # Supabase Storage's POST+x-upsert path is the portable
                    # overwrite operation across deployed Storage versions.
                    await client.storage.from_(STORAGE_BUCKET).upload(
                        target["file_path"],
                        target["local_bytes"],
                        {"content-type": "application/pdf", "upsert": "true"},
                    )
                    operation["storage_update"] = "UPDATED"
                    updated_bytes, attempts = await _wait_for_expected_hash(
                        client,
                        target["file_path"],
                        target["expected_sha256"],
                    )
                operation["storage_verification_attempts"] = attempts
                operation["storage_sha256_after"] = _sha256(updated_bytes)
                operation["storage_size_after"] = len(updated_bytes)
                operation["reingestion"] = "RUNNING"
                final = await _reprocess_one(client, target, settings)
                operation["reingestion"] = "READY"
                operation["final"] = final
            except Exception as exc:
                overall_ok = False
                operation["reingestion"] = "FAILED" if operation["reingestion"] != "NOT_STARTED" else "NOT_STARTED"
                operation["error"] = f"{type(exc).__name__}: {exc}"
                operations.append(operation)
                print(f"STOPPED on {document_id}: {operation['error']}", flush=True)
                break
            operations.append(operation)

        result = {
            **before,
            "schema_version": "sundae-qualification-cloud-reconciliation-2",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "mutation_started": True,
            "status": "COMPLETE" if overall_ok and len(operations) == len(targets) else "FAILED",
            "processed_count": len(operations),
            "operations": operations,
            "remaining_target_count": max(0, len(targets) - len(operations)),
        }
        result_path = OUTPUT_DIR / f"qualification-cloud-reconciliation-result-{timestamp}.json"
        _write_append_only(result_path, result)
        print(
            json.dumps(
                {
                    "mode": "apply",
                    "before": str(before_path.resolve()),
                    "result": str(result_path.resolve()),
                    "status": result["status"],
                    "processed_count": len(operations),
                    "target_count": len(targets),
                },
                ensure_ascii=False,
            )
        )
        return 0 if result["status"] == "COMPLETE" else 1
    finally:
        await close_supabase()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", required=True, help="Read-only preflight artifact used as the mutation baseline")
    parser.add_argument("--resume-result", default="", help="Prior result artifact whose storage update succeeded before reingestion stopped")
    parser.add_argument("--apply", action="store_true", help="Perform storage replacement and existing-document reingestion")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
