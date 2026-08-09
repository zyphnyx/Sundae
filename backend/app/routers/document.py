"""Tenant-scoped document upload and processing-status API.

HTTP requests validate and persist the original PDF/image and create a durable
``pending`` row. A database-polling worker performs Docling OCR, chunking,
embedding, and atomic publication outside the request lifecycle.
"""

from __future__ import annotations

import logging
import re as _re
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app.core.auth import (
    CurrentUser,
    require_approved,
    require_org_admin,
    verify_org_admin,
    verify_organization,
)
from app.core.config import get_settings
from app.core.database import get_supabase
from app.core.telemetry import log_event
from app.services.ingestion_admission import (
    DOCUMENT_NOT_FOUND,
    DOCUMENT_NOT_RETRYABLE,
    INGESTION_ORG_QUEUE_FULL,
    INGESTION_QUEUE_FULL,
    ORIGINAL_FILE_UNAVAILABLE,
    IngestionAdmissionDecision,
    admit_document_ingestion,
    retry_document_ingestion_with_admission,
)
from app.services.ingestion_observability import (
    DocumentIngestionEstimate,
    get_document_ingestion_estimates,
    get_ingestion_overview,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


# ── Response Models ──────────────────────────────────────────────


class UploadResponse(BaseModel):
    """Response schema for a successful document upload."""

    document_id: str
    filename: str
    total_parent_chunks: int = 0
    total_child_chunks: int = 0
    status: str
    processing_stage: Optional[str] = None
    progress_percent: int = 0


class DocumentResponse(BaseModel):
    """Response schema for a single document."""

    id: str
    organization_id: str
    bot_ids: list[str] = []
    name: str
    file_path: Optional[str] = None
    file_size_bytes: Optional[int] = None
    storage_bytes: Optional[int] = None
    mime_type: Optional[str] = None
    status: str
    processing_stage: Optional[str] = None
    progress_percent: int = 0
    processing_detail: dict[str, Any] = {}
    processing_updated_at: Optional[str] = None
    last_heartbeat_at: Optional[str] = None
    is_stalled: bool = False
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    processing_started_at: Optional[str] = None
    processing_finished_at: Optional[str] = None
    parser_name: Optional[str] = None
    parser_version: Optional[str] = None
    page_count: Optional[int] = None
    failed_pages: list[int] = []
    text_char_count: Optional[int] = None
    extraction_profile: list[dict[str, Any]] = []
    ingestion_attempt: int = 0
    queue_position: Optional[int] = None
    estimated_start_at: Optional[str] = None
    estimated_finish_at: Optional[str] = None
    eta_seconds: Optional[int] = None
    healthy_worker_count: Optional[int] = None
    available_capacity: Optional[int] = None
    retryable: bool = False
    eta_sample_count: int = 0
    eta_basis: Optional[str] = None
    tags: list[str] = []
    uploaded_by: Optional[str] = None
    uploader_name: Optional[str] = None
    created_at: str


class DeleteResponse(BaseModel):
    """Response schema for document deletion."""

    message: str
    document_id: str


class RetryResponse(BaseModel):
    """Response returned after an errored document is queued again."""

    document_id: str
    status: str
    processing_stage: str
    progress_percent: int


class DocumentStatusResponse(BaseModel):
    """Lightweight processing state used by the Knowledge Base poller."""

    id: str
    status: str
    processing_stage: Optional[str] = None
    progress_percent: int = 0
    processing_detail: dict[str, Any] = {}
    processing_updated_at: Optional[str] = None
    last_heartbeat_at: Optional[str] = None
    is_stalled: bool = False
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    processing_started_at: Optional[str] = None
    processing_finished_at: Optional[str] = None
    parser_name: Optional[str] = None
    parser_version: Optional[str] = None
    page_count: Optional[int] = None
    failed_pages: list[int] = []
    text_char_count: Optional[int] = None
    extraction_profile: list[dict[str, Any]] = []
    ingestion_attempt: int = 0
    queue_position: Optional[int] = None
    estimated_start_at: Optional[str] = None
    estimated_finish_at: Optional[str] = None
    eta_seconds: Optional[int] = None
    healthy_worker_count: Optional[int] = None
    available_capacity: Optional[int] = None
    retryable: bool = False
    eta_sample_count: int = 0
    eta_basis: Optional[str] = None


class IngestionOverviewResponse(BaseModel):
    """Content-free operational summary for an organization administrator."""

    queued_count: int
    active_count: int
    error_count: int
    retryable_error_count: int
    stalled_count: int
    oldest_queued_age_seconds: Optional[int] = None
    global_queue_depth: int
    organization_queue_depth: int
    healthy_worker_count: int
    stale_worker_count: int
    total_concurrency: int
    active_jobs: int
    available_capacity: int
    successful_sample_count: int
    p50_processing_seconds: Optional[int] = None
    p95_processing_seconds: Optional[int] = None
    throughput_last_hour: int
    no_healthy_worker: bool
    global_soft_limit: int
    global_hard_limit: int
    organization_hard_limit: int
    soft_limit_exceeded: bool


_STATUS_SELECT = (
    "id,status,processing_stage,progress_percent,processing_detail,"
    "processing_updated_at,error_code,error_message,processing_started_at,"
    "processing_finished_at,parser_name,parser_version,page_count,failed_pages,"
    "text_char_count,extraction_profile,ingestion_lease_expires_at,"
    "ingestion_last_heartbeat_at,file_path,"
    "ingestion_attempt:ingestion_attempt_count"
)


def _with_processing_observability(
    row: dict[str, Any],
    estimate: DocumentIngestionEstimate | None = None,
) -> dict[str, Any]:
    """Add derived heartbeat/stall fields without exposing the lease token."""
    output = dict(row)
    expires_at = row.get("ingestion_lease_expires_at")
    parsed_expiry: datetime | None = None
    if expires_at:
        try:
            parsed_expiry = datetime.fromisoformat(
                str(expires_at).replace("Z", "+00:00")
            )
        except ValueError:
            parsed_expiry = None
    output["last_heartbeat_at"] = row.get("ingestion_last_heartbeat_at")
    output["is_stalled"] = bool(
        row.get("status") == "processing"
        and (
            parsed_expiry is None
            or parsed_expiry <= datetime.now(timezone.utc)
        )
    )
    output.pop("ingestion_lease_expires_at", None)
    output.pop("ingestion_last_heartbeat_at", None)
    output.update(
        estimate.response_fields()
        if estimate is not None
        else {
            "queue_position": None,
            "estimated_start_at": None,
            "estimated_finish_at": None,
            "eta_seconds": None,
            "healthy_worker_count": None,
            "available_capacity": None,
            "retryable": bool(
                row.get("status") == "error" and row.get("file_path")
            ),
            "eta_sample_count": 0,
            "eta_basis": None,
        }
    )
    return output


async def _estimate_rows(
    supabase: Any,
    organization_id: str,
    rows: list[dict[str, Any]],
) -> dict[str, DocumentIngestionEstimate]:
    """Fetch estimates in bounded batches; callers choose graceful fallback."""
    ids = [
        str(row["id"])
        for row in rows
        if row.get("id")
        and row.get("status") in {"pending", "processing", "error"}
    ]
    estimates: dict[str, DocumentIngestionEstimate] = {}
    settings = get_settings()
    for offset in range(0, len(ids), 100):
        estimates.update(
            await get_document_ingestion_estimates(
                supabase,
                organization_id=organization_id,
                document_ids=ids[offset : offset + 100],
                settings=settings,
            )
        )
    return estimates


async def _validate_bot_ids_for_organization(
    supabase,
    bot_ids: list[str],
    organization_id: str,
) -> list[str]:
    """Return deduplicated bot IDs after enforcing tenant ownership."""
    unique_bot_ids = list(dict.fromkeys(bot_id for bot_id in bot_ids if bot_id))
    if not unique_bot_ids:
        return []

    try:
        result = await (
            supabase.table("bots")
            .select("id")
            .in_("id", unique_bot_ids)
            .eq("organization_id", organization_id)
        ).execute()
    except Exception as exc:
        logger.error("Failed to validate document bot links: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Could not validate the selected bots. Please try again.",
        ) from exc

    found_ids = {row["id"] for row in (result.data or [])}
    if any(bot_id not in found_ids for bot_id in unique_bot_ids):
        raise HTTPException(
            status_code=404,
            detail="One or more selected bots were not found in this organization.",
        )
    return unique_bot_ids


# ── List / Get / Delete Endpoints ────────────────────────────────


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    organization_id: str,
    user: CurrentUser = Depends(require_approved),
) -> list[DocumentResponse]:
    """List all documents belonging to an organization.

    Args:
        organization_id: UUID of the tenant organization.

    Returns:
        List of documents ordered by creation date (newest first).
    """
    await verify_organization(user, organization_id)
    supabase = get_supabase()
    try:
        result = await (
            supabase.table("documents")
            .select("*")
            .eq("organization_id", organization_id)
            .order("created_at", desc=True)
        ).execute()
        document_rows = list(result.data or [])

        # Fetch actual DB storage sizes per document
        storage_map: dict[str, int] = {}
        try:
            sizes = await supabase.rpc(
                "get_doc_storage_sizes",
                {"p_org_id": organization_id},
            ).execute()
            for row in sizes.data or []:
                storage_map[row["document_id"]] = row["storage_bytes"]
        except Exception as size_exc:
            logger.warning("Failed to fetch storage sizes: %s", size_exc)

        # Fetch uploader names
        uploader_ids = list({doc["uploaded_by"] for doc in document_rows if doc.get("uploaded_by")})
        uploader_map: dict[str, str] = {}
        if uploader_ids:
            try:
                profiles = await (
                    supabase.table("user_profiles")
                    .select("id, email, first_name, last_name")
                    .in_("id", uploader_ids)
                ).execute()
                for p in profiles.data or []:
                    name = " ".join(filter(None, [p.get("first_name"), p.get("last_name")])) or p.get("email", "")
                    uploader_map[p["id"]] = name
            except Exception as up_exc:
                logger.warning("Failed to fetch uploader names: %s", up_exc)

        estimates: dict[str, DocumentIngestionEstimate] = {}
        try:
            estimates = await _estimate_rows(
                supabase,
                organization_id,
                document_rows,
            )
        except Exception as estimate_exc:
            logger.warning(
                "Failed to fetch ingestion estimates for org=%s: %s",
                organization_id,
                estimate_exc,
            )

        return [
            DocumentResponse(**{
                **_with_processing_observability(
                    doc,
                    estimates.get(str(doc["id"])),
                ),
                "ingestion_attempt": doc.get("ingestion_attempt_count", 0),
                "storage_bytes": storage_map.get(doc["id"]),
                "uploader_name": uploader_map.get(doc.get("uploaded_by", "")) if doc.get("uploaded_by") else None,
            })
            for doc in document_rows
        ]

    except Exception as exc:
        logger.error("Failed to list documents (org=%s): %s", organization_id, exc)
        raise HTTPException(status_code=500, detail="Failed to list documents.")


@router.get("/ingestion/overview", response_model=IngestionOverviewResponse)
async def get_ingestion_overview_for_organization(
    organization_id: str,
    user: CurrentUser = Depends(require_org_admin),
) -> IngestionOverviewResponse:
    """Return aggregate queue and worker health to an organization admin."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()
    try:
        overview = await get_ingestion_overview(
            supabase,
            organization_id=organization_id,
            settings=get_settings(),
        )
    except Exception as exc:
        logger.warning(
            "Failed to fetch ingestion overview for org=%s: %s",
            organization_id,
            exc,
        )
        raise HTTPException(
            status_code=503,
            detail="Document ingestion overview is temporarily unavailable.",
        ) from exc
    return IngestionOverviewResponse(**asdict(overview))


@router.get("/status/batch", response_model=list[DocumentStatusResponse])
async def get_document_statuses(
    organization_id: str,
    document_ids: list[str] = Query(...),
    user: CurrentUser = Depends(require_approved),
) -> list[DocumentStatusResponse]:
    """Return live state for up to 100 documents in one tenant-scoped query."""
    await verify_organization(user, organization_id)
    unique_ids = list(dict.fromkeys(document_ids))
    if not unique_ids or len(unique_ids) > 100:
        raise HTTPException(
            status_code=400,
            detail="document_ids must contain between 1 and 100 IDs.",
        )
    supabase = get_supabase()
    try:
        result = await (
            supabase.table("documents")
            .select(_STATUS_SELECT)
            .in_("id", unique_ids)
            .eq("organization_id", organization_id)
        ).execute()
    except Exception as exc:
        logger.warning("Failed to batch document statuses: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Document statuses are temporarily unavailable.",
        ) from exc
    rows = list(result.data or [])
    estimates: dict[str, DocumentIngestionEstimate] = {}
    try:
        estimates = await _estimate_rows(supabase, organization_id, rows)
    except Exception as estimate_exc:
        logger.warning(
            "Failed to fetch batch ingestion estimates for org=%s: %s",
            organization_id,
            estimate_exc,
        )
    return [
        DocumentStatusResponse(
            **_with_processing_observability(
                row,
                estimates.get(str(row["id"])),
            )
        )
        for row in rows
    ]


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    document_id: str,
    organization_id: str,
    user: CurrentUser = Depends(require_approved),
) -> DocumentStatusResponse:
    """Return only fields that can change while OCR is running."""
    await verify_organization(user, organization_id)
    supabase = get_supabase()
    try:
        result = await (
            supabase.table("documents")
            .select(_STATUS_SELECT)
            .eq("id", document_id)
            .eq("organization_id", organization_id)
            .single()
        ).execute()
    except Exception as exc:
        logger.warning("Failed to get document status %s: %s", document_id, exc)
        raise HTTPException(status_code=404, detail="Document not found.") from exc

    if not result.data:
        raise HTTPException(status_code=404, detail="Document not found.")
    estimates: dict[str, DocumentIngestionEstimate] = {}
    try:
        estimates = await _estimate_rows(
            supabase,
            organization_id,
            [result.data],
        )
    except Exception as estimate_exc:
        logger.warning(
            "Failed to fetch ingestion estimate for document %s: %s",
            document_id,
            estimate_exc,
        )
    return DocumentStatusResponse(
        **_with_processing_observability(
            result.data,
            estimates.get(str(result.data["id"])),
        )
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    organization_id: str,
    user: CurrentUser = Depends(require_approved),
) -> DocumentResponse:
    """Get a single document by ID.

    Args:
        document_id:      UUID of the document.
        organization_id:  UUID of the tenant organization.

    Returns:
        Document details.

    Raises:
        HTTPException 404: Document not found.
    """
    await verify_organization(user, organization_id)
    supabase = get_supabase()
    try:
        result = await (
            supabase.table("documents")
            .select("*")
            .eq("id", document_id)
            .eq("organization_id", organization_id)
            .single()
        ).execute()

        if not result.data:
            raise HTTPException(status_code=404, detail="Document not found.")

        estimates: dict[str, DocumentIngestionEstimate] = {}
        try:
            estimates = await _estimate_rows(
                supabase,
                organization_id,
                [result.data],
            )
        except Exception as estimate_exc:
            logger.warning(
                "Failed to fetch ingestion estimate for document %s: %s",
                document_id,
                estimate_exc,
            )

        return DocumentResponse(
            **{
                **_with_processing_observability(
                    result.data,
                    estimates.get(str(result.data["id"])),
                ),
                "ingestion_attempt": result.data.get(
                    "ingestion_attempt_count", 0
                ),
            }
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to get document %s: %s", document_id, exc)
        raise HTTPException(status_code=404, detail="Document not found.")


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(
    document_id: str,
    organization_id: str,
    user: CurrentUser = Depends(require_org_admin),
) -> DeleteResponse:
    """Delete a document and all associated chunks.

    Chunks are automatically deleted via ON DELETE CASCADE in the database.

    Args:
        document_id:      UUID of the document to delete.
        organization_id:  UUID of the tenant organization.

    Returns:
        Confirmation message with the deleted document ID.

    Raises:
        HTTPException 404: Document not found.
        HTTPException 500: Deletion failure.
    """
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()

    # Verify document exists and belongs to the organization
    try:
        check = await (
            supabase.table("documents")
            .select("id, file_path")
            .eq("id", document_id)
            .eq("organization_id", organization_id)
            .single()
        ).execute()

        if not check.data:
            raise HTTPException(status_code=404, detail="Document not found.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Delete — cascading removes parent_chunks and child_chunks
    try:
        await (
            supabase.table("documents")
            .delete()
            .eq("id", document_id)
            .eq("organization_id", organization_id)
        ).execute()

        storage_path = check.data.get("file_path")
        if storage_path:
            try:
                await supabase.storage.from_(STORAGE_BUCKET).remove([storage_path])
            except Exception as storage_exc:
                # The database record is already gone; leave user deletion
                # successful and make the orphan cleanup visible in logs.
                logger.warning(
                    "Failed to remove original file %s: %s",
                    storage_path,
                    storage_exc,
                )

        logger.info("Document deleted: %s (org=%s)", document_id, organization_id)

        return DeleteResponse(
            message="Document deleted successfully.",
            document_id=document_id,
        )

    except Exception as exc:
        logger.error("Failed to delete document %s: %s", document_id, exc)
        raise HTTPException(status_code=500, detail="Failed to delete document.")


class LinkBotsRequest(BaseModel):
    """Replace the full list of bot_ids linked to a document."""
    bot_ids: list[str] = []


@router.patch("/{document_id}/link-bots")
async def link_document_to_bots(
    document_id: str,
    organization_id: str,
    body: LinkBotsRequest,
    user: CurrentUser = Depends(require_org_admin),
):
    """Replace the full list of bots linked to a document.

    Pass `bot_ids: []` to unlink from all bots.
    Pass `bot_ids: [uuid1, uuid2, ...]` to set the complete link list.
    """
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()

    try:
        bot_ids = await _validate_bot_ids_for_organization(
            supabase,
            body.bot_ids,
            organization_id,
        )

        result = await (
            supabase.table("documents")
            .update({"bot_ids": bot_ids})
            .eq("id", document_id)
            .eq("organization_id", organization_id)
        ).execute()

        if not result.data:
            raise HTTPException(status_code=404, detail="Document not found.")

        logger.info(
            "Document %s linked to bots %s (org=%s)",
            document_id, bot_ids, organization_id,
        )
        return {"message": "ok", "document_id": document_id, "bot_ids": bot_ids}

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to link document %s to bot: %s", document_id, exc)
        raise HTTPException(status_code=500, detail="Failed to link document.")


# ── Tags Endpoints ──────────────────────────────────────────────


class UpdateTagsRequest(BaseModel):
    tags: list[str] = []


@router.patch("/{document_id}/tags")
async def update_document_tags(
    document_id: str,
    organization_id: str,
    body: UpdateTagsRequest,
    user: CurrentUser = Depends(require_org_admin),
):
    """Update tags for a document."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()

    try:
        cleaned_tags = list({t.strip() for t in body.tags if t.strip()})

        result = await (
            supabase.table("documents")
            .update({"tags": cleaned_tags})
            .eq("id", document_id)
            .eq("organization_id", organization_id)
        ).execute()

        if not result.data:
            raise HTTPException(status_code=404, detail="Document not found.")

        return {"message": "ok", "document_id": document_id, "tags": cleaned_tags}

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to update tags for document %s: %s", document_id, exc)
        raise HTTPException(status_code=500, detail="Failed to update tags.")


class RenameTagRequest(BaseModel):
    old_name: str
    new_name: str


@router.patch("/tags/rename")
async def rename_tag(
    organization_id: str,
    body: RenameTagRequest,
    user: CurrentUser = Depends(require_org_admin),
):
    """Rename a tag across all documents in an organization."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)

    old_name = body.old_name.strip()
    new_name = body.new_name.strip()
    if not old_name or not new_name:
        raise HTTPException(status_code=400, detail="Tag names cannot be empty.")
    if old_name == new_name:
        raise HTTPException(status_code=400, detail="New name must be different.")

    supabase = get_supabase()

    try:
        result = await (
            supabase.table("documents")
            .select("id, tags")
            .eq("organization_id", organization_id)
            .contains("tags", [old_name])
        ).execute()

        docs = result.data or []
        if not docs:
            raise HTTPException(status_code=404, detail=f"No documents found with tag '{old_name}'.")

        updated = 0
        for doc in docs:
            tags = doc.get("tags") or []
            new_tags = [new_name if t == old_name else t for t in tags]
            # Deduplicate in case new_name already exists
            new_tags = list(dict.fromkeys(new_tags))
            await (
                supabase.table("documents")
                .update({"tags": new_tags})
                .eq("id", doc["id"])
                .eq("organization_id", organization_id)
            ).execute()
            updated += 1

        logger.info("Tag renamed '%s' → '%s' in %d docs (org=%s)", old_name, new_name, updated, organization_id)
        return {"message": "ok", "old_name": old_name, "new_name": new_name, "documents_updated": updated}

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to rename tag (org=%s): %s", organization_id, exc)
        raise HTTPException(status_code=500, detail="Failed to rename tag.")


@router.get("/tags/all")
async def list_all_tags(
    organization_id: str,
    user: CurrentUser = Depends(require_approved),
):
    """Get all unique tags used across documents in an organization."""
    await verify_organization(user, organization_id)
    supabase = get_supabase()

    try:
        result = await (
            supabase.table("documents")
            .select("tags")
            .eq("organization_id", organization_id)
        ).execute()

        all_tags: set[str] = set()
        for doc in result.data or []:
            for tag in doc.get("tags") or []:
                if tag.strip():
                    all_tags.add(tag.strip())

        return {"tags": sorted(all_tags)}

    except Exception as exc:
        logger.error("Failed to list tags (org=%s): %s", organization_id, exc)
        raise HTTPException(status_code=500, detail="Failed to list tags.")


# ── Helper Functions ─────────────────────────────────────────────


# Storage bucket name for original PDF files
STORAGE_BUCKET = "documents"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000

_UPLOAD_TYPES: dict[str, tuple[str, str]] = {
    "pdf": ("application/pdf", ".pdf"),
    "png": ("image/png", ".png"),
    "jpeg": ("image/jpeg", ".jpg"),
    "webp": ("image/webp", ".webp"),
}


def _detect_upload_type(file_bytes: bytes) -> str:
    """Identify supported files from magic bytes instead of client MIME data."""
    if file_bytes.startswith(b"%PDF-"):
        return "pdf"
    if file_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if file_bytes.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if (
        len(file_bytes) >= 12
        and file_bytes[:4] == b"RIFF"
        and file_bytes[8:12] == b"WEBP"
    ):
        return "webp"
    raise HTTPException(
        status_code=400,
        detail="Invalid file type. Supported formats are PDF, PNG, JPEG, and WEBP.",
    )


def _validate_image_bytes(file_bytes: bytes) -> None:
    """Reject corrupt and excessively large decoded image payloads."""
    try:
        with Image.open(BytesIO(file_bytes)) as image:
            image.verify()
        with Image.open(BytesIO(file_bytes)) as image:
            width, height = image.size
    except (
        Image.DecompressionBombError,
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupt image file.",
        ) from exc

    if width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=400,
            detail="Image dimensions are too large to process safely.",
        )


def _normalized_filename(file_name: str | None, extension: str) -> str:
    raw_name = file_name or f"untitled{extension}"
    sanitized = _re.sub(r"[^a-zA-Z0-9._\-\u0E00-\u0E7F ]", "_", raw_name)
    stem = Path(sanitized).stem.strip() or "untitled"
    return f"{stem}{extension}"


def _log_admission_conditions(
    decision: IngestionAdmissionDecision,
    *,
    document_id: str,
    organization_id: str,
    operation: str,
) -> None:
    """Emit content-free PR4 operational signals without changing responses."""
    settings = get_settings()
    common = {
        "document_id": document_id,
        "organization_id": organization_id,
        "operation": operation,
        "global_queue_depth": decision.global_queue_depth,
        "organization_queue_depth": decision.organization_queue_depth,
    }
    if decision.soft_limit_exceeded:
        log_event(
            logger,
            "ingestion_queue_soft_limit_exceeded",
            level=logging.WARNING,
            soft_limit=settings.ingestion_global_queue_soft_limit,
            **common,
        )
    if (
        decision.no_healthy_worker
        and settings.document_ingestion_runtime == "external"
    ):
        log_event(
            logger,
            "no_healthy_ingestion_worker",
            level=logging.WARNING,
            grace_seconds=settings.ingestion_no_worker_grace_seconds,
            **common,
        )
    if not decision.admitted:
        log_event(
            logger,
            "ingestion_admission_rejected",
            level=logging.WARNING,
            reason=decision.reason,
            **common,
        )


def _queue_capacity_exception(
    decision: IngestionAdmissionDecision,
) -> HTTPException:
    settings = get_settings()
    if decision.reason == INGESTION_ORG_QUEUE_FULL:
        message = (
            "This organization has reached its document ingestion queue capacity. "
            "Please retry later."
        )
    else:
        message = "The document ingestion queue is at capacity. Please retry later."
    return HTTPException(
        status_code=429,
        detail={"code": decision.reason, "message": message},
        headers={"Retry-After": str(settings.ingestion_retry_after_seconds)},
    )


async def _remove_rejected_upload(
    bucket: Any,
    storage_path: str,
    *,
    document_id: str,
    organization_id: str,
    admission_reason: str,
) -> bool:
    """Best-effort removal that never replaces the original admission result."""
    try:
        await bucket.remove([storage_path])
    except Exception as cleanup_exc:
        log_event(
            logger,
            "ingestion_rejected_storage_cleanup_failed",
            level=logging.ERROR,
            document_id=document_id,
            organization_id=organization_id,
            admission_reason=admission_reason,
            error_type=type(cleanup_exc).__name__,
        )
        return False
    return True


# ── Endpoint ─────────────────────────────────────────────────────


@router.post("/upload", response_model=UploadResponse, status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    organization_id: str = Form(...),
    bot_ids: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
    user: CurrentUser = Depends(require_org_admin),
) -> UploadResponse:
    """Persist an upload and queue its expensive processing outside HTTP."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)

    parsed_bot_ids = [value.strip() for value in (bot_ids or "").split(",") if value.strip()]
    parsed_tags = [value.strip() for value in (tags or "").split(",") if value.strip()]

    document_id = str(uuid.uuid4())
    supabase = get_supabase()
    parsed_bot_ids = await _validate_bot_ids_for_organization(
        supabase,
        parsed_bot_ids,
        organization_id,
    )
    # Bound application memory even when a client streams a much larger body.
    document_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(document_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"File too large ({len(document_bytes) / 1024 / 1024:.1f} MB). "
                "Maximum is 50 MB."
            ),
        )

    upload_type = _detect_upload_type(document_bytes)
    mime_type, extension = _UPLOAD_TYPES[upload_type]
    sanitized_name = _normalized_filename(file.filename, extension)
    if upload_type != "pdf":
        _validate_image_bytes(document_bytes)

    settings = get_settings()
    parser_mode = settings.document_parser_mode.strip().lower()
    if parser_mode != "docling":
        logger.error("Unsupported DOCUMENT_PARSER_MODE=%r", parser_mode)
        raise HTTPException(
            status_code=500,
            detail="Document ingestion requires DOCUMENT_PARSER_MODE=docling.",
        )

    # Startup recovery requires a durable original, so storage failure is fatal.
    storage_path = f"{organization_id}/{document_id}{extension}"
    bucket = supabase.storage.from_(STORAGE_BUCKET)
    try:
        await bucket.upload(
            path=storage_path,
            file=document_bytes,
            file_options={"content-type": mime_type},
        )
    except Exception as exc:
        logger.error("Failed to store original upload %s: %s", storage_path, exc)
        raise HTTPException(
            status_code=503,
            detail="Could not store the original file. Please try again.",
        ) from exc

    queued_at = datetime.now(timezone.utc).isoformat()
    document_row = {
        "id": document_id,
        "organization_id": organization_id,
        "bot_ids": parsed_bot_ids,
        "name": sanitized_name,
        "file_path": storage_path,
        "file_size_bytes": len(document_bytes),
        "mime_type": mime_type,
        "status": "pending",
        "processing_stage": "queued",
        "progress_percent": 0,
        "processing_detail": {},
        "processing_updated_at": queued_at,
        "queued_at": queued_at,
        "error_code": None,
        "error_message": None,
        "processing_started_at": None,
        "processing_finished_at": None,
        "parser_name": None,
        "parser_version": None,
        "page_count": None,
        "failed_pages": [],
        "text_char_count": None,
        "extraction_profile": [],
        "uploaded_by": user.id,
        "tags": parsed_tags,
    }
    decision: IngestionAdmissionDecision | None = None
    try:
        decision = await admit_document_ingestion(
            supabase,
            document_row,
            settings,
        )
    except Exception as exc:
        logger.error(
            "Document admission returned an error for %s; reconciling: %s",
            document_id,
            exc,
        )
        # The insert may have committed even if the response was lost. Confirm
        # state before removing the durable original or reporting a hard error.
        try:
            reconcile = await (
                supabase.table("documents")
                .select("id, status, file_path")
                .eq("id", document_id)
                .eq("organization_id", organization_id)
                .maybe_single()
            ).execute()
            reconciled_row = reconcile.data if reconcile is not None else None
        except Exception as reconcile_exc:
            logger.error(
                "Could not reconcile document insert %s; preserving %s: %s",
                document_id,
                storage_path,
                reconcile_exc,
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    "Could not confirm whether the document was queued. "
                    "The original was preserved for recovery."
                ),
            ) from exc

        if reconciled_row:
            logger.warning(
                "Document insert %s committed despite a lost/error response; "
                "continuing with the durable row.",
                document_id,
            )
        else:
            await _remove_rejected_upload(
                bucket,
                storage_path,
                document_id=document_id,
                organization_id=organization_id,
                admission_reason="ADMISSION_RPC_ERROR",
            )
            raise HTTPException(
                status_code=500,
                detail="Could not create the document processing job.",
            ) from exc

    if decision is not None:
        _log_admission_conditions(
            decision,
            document_id=document_id,
            organization_id=organization_id,
            operation="upload",
        )
        if not decision.admitted:
            await _remove_rejected_upload(
                bucket,
                storage_path,
                document_id=document_id,
                organization_id=organization_id,
                admission_reason=decision.reason,
            )
            if decision.reason in {
                INGESTION_QUEUE_FULL,
                INGESTION_ORG_QUEUE_FULL,
            }:
                raise _queue_capacity_exception(decision)
            raise HTTPException(
                status_code=503,
                detail="Could not admit the document processing job.",
            )

    logger.info(
        "Document queued: %s (org=%s, bytes=%d)",
        document_id,
        organization_id,
        len(document_bytes),
    )
    return UploadResponse(
        document_id=document_id,
        filename=sanitized_name,
        status="pending",
        processing_stage="queued",
        progress_percent=0,
    )


@router.post("/{document_id}/retry", response_model=RetryResponse, status_code=202)
async def retry_document_processing(
    document_id: str,
    organization_id: str,
    user: CurrentUser = Depends(require_org_admin),
) -> RetryResponse:
    """Queue an errored document again using its persisted original file."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()

    queued_at = datetime.now(timezone.utc).isoformat()
    settings = get_settings()
    try:
        decision = await retry_document_ingestion_with_admission(
            supabase,
            document_id=document_id,
            organization_id=organization_id,
            queued_at=queued_at,
            settings=settings,
        )
    except Exception as exc:
        logger.error("Document retry admission failed for %s: %s", document_id, exc)
        raise HTTPException(
            status_code=503,
            detail="Could not evaluate document retry capacity.",
        ) from exc

    if decision.reason == DOCUMENT_NOT_FOUND:
        raise HTTPException(status_code=404, detail="Document not found.")
    if decision.reason == DOCUMENT_NOT_RETRYABLE:
        raise HTTPException(
            status_code=409,
            detail="Only documents in error status can be retried.",
        )
    if decision.reason == ORIGINAL_FILE_UNAVAILABLE:
        raise HTTPException(
            status_code=400,
            detail="The original file is unavailable and cannot be retried.",
        )
    _log_admission_conditions(
        decision,
        document_id=document_id,
        organization_id=organization_id,
        operation="retry",
    )
    if decision.reason in {INGESTION_QUEUE_FULL, INGESTION_ORG_QUEUE_FULL}:
        raise _queue_capacity_exception(decision)
    if not decision.admitted:
        raise HTTPException(
            status_code=503,
            detail="Could not queue the document retry.",
        )

    return RetryResponse(
        document_id=document_id,
        status="pending",
        processing_stage="queued",
        progress_percent=0,
    )


@router.get("/{document_id}/preview")
async def get_document_preview_url(
    document_id: str,
    organization_id: str,
    download: bool = Query(False, description="If true, generate download URL (Org Admin only)"),
    user: CurrentUser = Depends(require_approved),
):
    """Generate a signed URL for previewing or downloading the original file.

    - **Preview mode** (default): Any approved user in the org can access.
    - **Download mode** (download=true): Only Org Admin can download.

    The signed URL expires after 1 hour.

    Args:
        document_id:      UUID of the document.
        organization_id:  UUID of the tenant organization.
        download:         If true, returns a download-oriented signed URL.

    Returns:
        JSON with ``url`` (signed URL), ``filename``, and ``mime_type``.

    Raises:
        HTTPException 403: Download requested by non-admin.
        HTTPException 404: Document not found or no file stored.
    """
    await verify_organization(user, organization_id)
    supabase = get_supabase()

    # If download is requested, check Org Admin role
    if download:
        try:
            membership = await (
                supabase.table("org_members")
                .select("org_role")
                .eq("user_id", user.id)
                .eq("organization_id", organization_id)
                .single()
            ).execute()
            member_role = membership.data.get("org_role") if membership.data else None
            logger.info("Download check: user=%s org=%s org_role=%s", user.id, organization_id, member_role)
            if member_role not in ("admin", "owner"):
                raise HTTPException(status_code=403, detail="Only Org Admin can download documents.")
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Cannot verify admin role for download: %s", exc)
            raise HTTPException(status_code=403, detail="Cannot verify admin role.")

    # Fetch document record
    try:
        result = await (
            supabase.table("documents")
            .select("id, name, file_path, mime_type")
            .eq("id", document_id)
            .eq("organization_id", organization_id)
            .single()
        ).execute()

        if not result.data:
            raise HTTPException(status_code=404, detail="Document not found.")

        doc = result.data
        file_path = doc.get("file_path")

        if not file_path:
            raise HTTPException(
                status_code=404,
                detail="Original file not available for preview (uploaded before storage was enabled).",
            )

        # Generate signed URL (valid for 1 hour = 3600 seconds)
        signed = await supabase.storage.from_(STORAGE_BUCKET).create_signed_url(
            path=file_path,
            expires_in=3600,
        )

        # Handle varying response formats across supabase-py versions
        # Signed URLs are bearer credentials. Never write their value to logs.
        logger.info("Signed URL response received (type=%s)", type(signed).__name__)
        signed_url = None

        def _extract_url(obj):
            """Try to extract signed URL from various response shapes."""
            if isinstance(obj, str):
                return obj
            if isinstance(obj, dict):
                return obj.get("signedURL") or obj.get("signed_url") or obj.get("signedUrl")
            if hasattr(obj, "signed_url") and obj.signed_url:
                return obj.signed_url
            if hasattr(obj, "signedURL") and obj.signedURL:
                return obj.signedURL
            return None

        # Case 1: response is a list (some versions return [{ signedURL: ... }])
        if isinstance(signed, list) and len(signed) > 0:
            signed_url = _extract_url(signed[0])
        # Case 2: response has .data (v2+ response object)
        elif hasattr(signed, "data") and signed.data:
            data = signed.data
            if isinstance(data, list) and len(data) > 0:
                signed_url = _extract_url(data[0])
            else:
                signed_url = _extract_url(data)
        # Case 3: response is a dict or has .signed_url directly
        if not signed_url:
            signed_url = _extract_url(signed)

        if not signed_url:
            logger.error(
                "Could not extract signed URL from response (type=%s)",
                type(signed).__name__,
            )
            raise HTTPException(status_code=500, detail="Failed to generate preview URL.")

        return {
            "url": signed_url,
            "filename": doc.get("name", "document.pdf"),
            "mime_type": doc.get("mime_type", "application/pdf"),
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to generate preview URL for doc %s: %s", document_id, exc)
        raise HTTPException(status_code=500, detail="Failed to generate preview URL.")
