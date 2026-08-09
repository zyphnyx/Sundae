"""Thin client for PostgreSQL-backed document-ingestion admission control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from app.core.config import Settings


ADMITTED = "ADMITTED"
INGESTION_QUEUE_FULL = "INGESTION_QUEUE_FULL"
INGESTION_ORG_QUEUE_FULL = "INGESTION_ORG_QUEUE_FULL"
DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"
DOCUMENT_NOT_RETRYABLE = "DOCUMENT_NOT_RETRYABLE"
ORIGINAL_FILE_UNAVAILABLE = "ORIGINAL_FILE_UNAVAILABLE"


class IngestionAdmissionProtocolError(RuntimeError):
    """Raised when an admission RPC returns no usable decision row."""


@dataclass(frozen=True, slots=True)
class IngestionAdmissionDecision:
    admitted: bool
    reason: str
    global_queue_depth: int
    organization_queue_depth: int
    soft_limit_exceeded: bool
    healthy_worker_count: int
    no_healthy_worker: bool


def _capacity_params(settings: Settings) -> dict[str, int]:
    return {
        "p_global_soft_limit": settings.ingestion_global_queue_soft_limit,
        "p_global_hard_limit": settings.ingestion_global_queue_hard_limit,
        "p_org_hard_limit": settings.ingestion_org_queue_hard_limit,
        "p_no_worker_grace_seconds": settings.ingestion_no_worker_grace_seconds,
    }


def _decision_from_response(response: Any) -> IngestionAdmissionDecision:
    data = getattr(response, "data", None)
    if isinstance(data, list):
        row = data[0] if data else None
    elif isinstance(data, dict):
        row = data
    else:
        row = None

    required = {
        "admitted",
        "reason",
        "global_queue_depth",
        "organization_queue_depth",
        "soft_limit_exceeded",
        "healthy_worker_count",
        "no_healthy_worker",
    }
    if not isinstance(row, dict) or not required.issubset(row):
        raise IngestionAdmissionProtocolError(
            "Document-ingestion admission RPC returned an invalid decision."
        )
    if not isinstance(row["admitted"], bool):
        raise IngestionAdmissionProtocolError(
            "Document-ingestion admission RPC returned a non-boolean decision."
        )

    return IngestionAdmissionDecision(
        admitted=row["admitted"],
        reason=str(row["reason"]),
        global_queue_depth=int(row["global_queue_depth"]),
        organization_queue_depth=int(row["organization_queue_depth"]),
        soft_limit_exceeded=bool(row["soft_limit_exceeded"]),
        healthy_worker_count=int(row["healthy_worker_count"]),
        no_healthy_worker=bool(row["no_healthy_worker"]),
    )


async def admit_document_ingestion(
    client: Any,
    document_row: Mapping[str, Any],
    settings: Settings,
) -> IngestionAdmissionDecision:
    """Atomically admit and insert one new durable document job."""
    params: dict[str, Any] = {
        "p_document_id": document_row["id"],
        "p_organization_id": document_row["organization_id"],
        "p_bot_ids": document_row.get("bot_ids", []),
        "p_name": document_row["name"],
        "p_file_path": document_row["file_path"],
        "p_file_size_bytes": document_row.get("file_size_bytes"),
        "p_mime_type": document_row.get("mime_type"),
        "p_uploaded_by": document_row.get("uploaded_by"),
        "p_tags": document_row.get("tags", []),
        "p_queued_at": document_row["queued_at"],
        **_capacity_params(settings),
    }
    response = await client.rpc("admit_document_ingestion", params).execute()
    return _decision_from_response(response)


async def retry_document_ingestion_with_admission(
    client: Any,
    *,
    document_id: str,
    organization_id: str,
    queued_at: str,
    settings: Settings,
) -> IngestionAdmissionDecision:
    """Atomically capacity-control one manual error-to-pending retry."""
    params: dict[str, Any] = {
        "p_document_id": document_id,
        "p_organization_id": organization_id,
        "p_queued_at": queued_at,
        **_capacity_params(settings),
    }
    response = await client.rpc(
        "retry_document_ingestion_with_admission",
        params,
    ).execute()
    return _decision_from_response(response)
