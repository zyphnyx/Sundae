"""Re-run one stored document through the current ingestion pipeline.

This is an explicit maintenance command, not an application startup hook. It
keeps the currently active ingestion run available until the new staged run is
atomically published by migration 022.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from typing import Any

from app.core.config import get_settings
from app.core.database import close_supabase, get_supabase, init_supabase
from app.services.document_ingestion import (
    DocumentIngestionJob,
    _claim_document_job,
    _run_claimed_job_with_heartbeat,
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


async def _find_document(document_id: str, document_name: str) -> dict[str, Any]:
    query = get_supabase().table("documents").select(
        "id,name,organization_id,status,file_path,active_ingestion_run_id,"
        "processing_ingestion_run_id,ingestion_lease_expires_at"
    )
    if document_id:
        query = query.eq("id", document_id)
    else:
        query = query.ilike("name", f"%{document_name}%").order(
            "created_at",
            desc=True,
        )
    response = await query.limit(2).execute()
    rows = list(response.data or [])
    if not rows:
        raise SystemExit("No document matched the supplied selector.")
    if len(rows) > 1 and not document_id:
        raise SystemExit("Document name matched more than one row; use --document-id.")
    return rows[0]


async def _run(args: argparse.Namespace) -> int:
    await init_supabase()
    try:
        client = get_supabase()
        row = await _find_document(args.document_id, args.document_name)
        if not row.get("file_path"):
            raise SystemExit("The document has no stored original file.")
        if row.get("status") == "processing":
            raise SystemExit("The document is already processing; no state was changed.")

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
            .eq("id", row["id"])
            .eq("organization_id", row["organization_id"])
            .eq("status", row["status"])
        ).execute()
        if not queued.data:
            raise SystemExit("Document state changed before it could be queued.")

        settings = get_settings()
        worker_id = str(uuid.uuid4())
        claimed = await _claim_document_job(
            client,
            DocumentIngestionJob(row["id"], row["organization_id"]),
            worker_id=worker_id,
            lease_seconds=settings.document_ingestion_lease_seconds,
        )
        if claimed is None:
            raise SystemExit("Another worker claimed the queued document.")
        await _run_claimed_job_with_heartbeat(
            client,
            claimed,
            settings=settings,
            is_cancelled=lambda: False,
        )
        final = await (
            client.table("documents")
            .select(
                "id,name,status,processing_stage,progress_percent,error_code,"
                "error_message,active_ingestion_run_id,page_count,text_char_count"
            )
            .eq("id", row["id"])
            .eq("organization_id", row["organization_id"])
            .single()
        ).execute()
        print(_json(final.data))
        return 0 if final.data.get("status") == "ready" else 1
    finally:
        await close_supabase()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--document-id", default="")
    selector.add_argument("--document-name", default="")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
