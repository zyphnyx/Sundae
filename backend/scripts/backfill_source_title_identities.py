"""Controlled source-title backfill for a pinned document corpus.

The manifest must pin the organization, document IDs, and currently active
ingestion run IDs.  Dry-run is the default.  ``--apply`` reprocesses only rows
whose active run still matches the manifest; the prior run remains active
until the replacement is atomically published.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.database import close_supabase, get_supabase, init_supabase
from app.services.document_ingestion import (
    DocumentIngestionJob,
    _run_claimed_job_with_heartbeat,
)
from app.services.title_identity import TITLE_IDENTITY_VERSION


def _load_manifest(path: Path) -> tuple[str, tuple[dict[str, str], ...]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("title_identity_version") != TITLE_IDENTITY_VERSION:
        raise SystemExit("Manifest title_identity_version does not match this worker.")
    organization_id = str(payload.get("organization_id") or "").strip()
    rows = payload.get("documents")
    if not organization_id or not isinstance(rows, list) or not rows:
        raise SystemExit("Manifest must pin organization_id and a non-empty documents list.")
    documents: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            raise SystemExit("Every manifest document must be an object.")
        document_id = str(item.get("id") or "").strip()
        run_id = str(item.get("active_ingestion_run_id") or "").strip()
        source_sha256 = str(item.get("source_sha256") or "").strip().casefold()
        if (
            not document_id
            or not run_id
            or not re.fullmatch(r"[0-9a-f]{64}", source_sha256)
            or document_id in seen
        ):
            raise SystemExit(
                "Every document needs one unique id, active_ingestion_run_id, "
                "and lowercase/uppercase SHA-256 source hash."
            )
        seen.add(document_id)
        documents.append({
            "id": document_id,
            "active_ingestion_run_id": run_id,
            "source_sha256": source_sha256,
        })
    return organization_id, tuple(documents)


async def _run(args: argparse.Namespace) -> int:
    organization_id, pinned = _load_manifest(args.manifest.resolve())
    await init_supabase()
    try:
        client = get_supabase()
        pinned_by_id = {item["id"]: item for item in pinned}
        response = await (
            client.table("documents")
            .select("id,name,status,file_path,active_ingestion_run_id")
            .eq("organization_id", organization_id)
            .in_("id", sorted(pinned_by_id))
        ).execute()
        rows = list(response.data or [])
        rows_by_id = {str(row.get("id") or ""): row for row in rows}
        errors: list[str] = []
        for document_id, pinned_item in pinned_by_id.items():
            row = rows_by_id.get(document_id)
            if row is None:
                errors.append(f"{document_id}: not found in pinned organization")
            elif row.get("status") != "ready" or not row.get("file_path"):
                errors.append(f"{document_id}: document is not ready with a stored original")
            elif (
                str(row.get("active_ingestion_run_id") or "")
                != pinned_item["active_ingestion_run_id"]
            ):
                errors.append(f"{document_id}: active ingestion run changed")
            else:
                payload = await client.storage.from_("documents").download(
                    str(row["file_path"])
                )
                actual_sha256 = hashlib.sha256(bytes(payload)).hexdigest()
                if actual_sha256 != pinned_item["source_sha256"]:
                    errors.append(f"{document_id}: stored source SHA-256 changed")
        if errors:
            raise SystemExit("Backfill preflight failed:\n" + "\n".join(errors))

        print(json.dumps({
            "mode": "apply" if args.apply else "dry_run",
            "organization_id": organization_id,
            "title_identity_version": TITLE_IDENTITY_VERSION,
            "documents": [
                {
                    "id": row["id"],
                    "name": row["name"],
                    "pinned_active_ingestion_run_id": pinned_by_id[row["id"]]["active_ingestion_run_id"],
                    "source_sha256": pinned_by_id[row["id"]]["source_sha256"],
                }
                for row in rows
            ],
        }, ensure_ascii=False, indent=2))
        if not args.apply:
            return 0

        settings = get_settings()
        for row in rows:
            document_id = str(row["id"])
            worker_id = str(uuid.uuid4())
            response = await client.rpc("claim_title_identity_backfill", {
                "p_document_id": document_id, "p_organization_id": organization_id,
                "p_expected_active_run_id": pinned_by_id[document_id]["active_ingestion_run_id"],
                "p_source_sha256": pinned_by_id[document_id]["source_sha256"],
                "p_worker_id": worker_id, "p_lease_seconds": settings.document_ingestion_lease_seconds,
            }).execute()
            if not response.data:
                raise SystemExit(f"{document_id}: state changed after preflight")
            claim = response.data[0]
            claimed = DocumentIngestionJob(document_id, organization_id, worker_id,
                str(claim["ingestion_run_id"]), int(claim["attempt_count"]),
                pinned_by_id[document_id]["source_sha256"])
            await _run_claimed_job_with_heartbeat(
                client,
                claimed,
                settings=settings,
                is_cancelled=lambda: False,
            )
            final = await (
                client.table("documents")
                .select("status,active_ingestion_run_id")
                .eq("id", document_id)
                .eq("organization_id", organization_id)
                .single()
            ).execute()
            if (
                not final.data
                or final.data.get("status") != "ready"
                or str(final.data.get("active_ingestion_run_id") or "")
                == pinned_by_id[document_id]["active_ingestion_run_id"]
            ):
                raise SystemExit(f"{document_id}: replacement run did not publish")
        return 0
    finally:
        await close_supabase()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Reprocess the pinned corpus. Omit for a read-only preflight.",
    )
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
