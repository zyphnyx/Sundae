"""Typed access to P3 ingestion ETA and aggregate operational RPCs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

from app.core.config import Settings


class IngestionObservabilityProtocolError(RuntimeError):
    """Raised when an observability RPC returns a malformed payload."""


@dataclass(frozen=True, slots=True)
class DocumentIngestionEstimate:
    document_id: str
    queue_position: int | None
    estimated_start_at: str | None
    estimated_finish_at: str | None
    eta_seconds: int | None
    healthy_worker_count: int
    available_capacity: int
    retryable: bool
    eta_sample_count: int
    eta_basis: str | None

    def response_fields(self) -> dict[str, Any]:
        fields = asdict(self)
        fields.pop("document_id")
        return fields


@dataclass(frozen=True, slots=True)
class IngestionOverview:
    queued_count: int
    active_count: int
    error_count: int
    retryable_error_count: int
    stalled_count: int
    oldest_queued_age_seconds: int | None
    global_queue_depth: int
    organization_queue_depth: int
    healthy_worker_count: int
    stale_worker_count: int
    total_concurrency: int
    active_jobs: int
    available_capacity: int
    successful_sample_count: int
    p50_processing_seconds: int | None
    p95_processing_seconds: int | None
    throughput_last_hour: int
    no_healthy_worker: bool
    global_soft_limit: int
    global_hard_limit: int
    organization_hard_limit: int
    soft_limit_exceeded: bool


def _response_rows(response: Any, *, rpc_name: str) -> list[dict[str, Any]]:
    data = getattr(response, "data", None)
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list) and all(isinstance(row, dict) for row in data):
        return data
    raise IngestionObservabilityProtocolError(
        f"{rpc_name} returned an invalid response payload."
    )


async def get_document_ingestion_estimates(
    client: Any,
    *,
    organization_id: str,
    document_ids: Iterable[str],
    settings: Settings,
) -> dict[str, DocumentIngestionEstimate]:
    """Return tenant-scoped queue/ETA estimates keyed by document ID."""
    unique_ids = list(dict.fromkeys(str(value) for value in document_ids if value))
    if not unique_ids:
        return {}
    if len(unique_ids) > 100:
        raise ValueError("At most 100 document estimates may be requested at once.")

    response = await client.rpc(
        "get_document_ingestion_estimates",
        {
            "p_organization_id": organization_id,
            "p_document_ids": unique_ids,
            "p_worker_grace_seconds": settings.ingestion_no_worker_grace_seconds,
            "p_min_samples": settings.ingestion_eta_min_samples,
            "p_history_limit": settings.ingestion_eta_history_limit,
        },
    ).execute()
    rows = _response_rows(
        response,
        rpc_name="get_document_ingestion_estimates",
    )

    estimates: dict[str, DocumentIngestionEstimate] = {}
    for row in rows:
        try:
            document_id = str(row["document_id"])
            healthy_worker_count = int(row["healthy_worker_count"])
            eta_basis = row.get("eta_basis")
            if settings.document_ingestion_runtime == "embedded":
                # The compatibility consumer lives inside FastAPI and does not
                # publish an ``ingestion_workers`` registry row.  Treat the
                # running embedded runtime as effective capacity so the API
                # does not contradict a fresh per-document lease heartbeat.
                healthy_worker_count = max(healthy_worker_count, 1)
                if eta_basis == "no_healthy_worker":
                    eta_basis = "embedded_runtime"
            estimates[document_id] = DocumentIngestionEstimate(
                document_id=document_id,
                queue_position=(
                    int(row["queue_position"])
                    if row.get("queue_position") is not None
                    else None
                ),
                estimated_start_at=row.get("estimated_start_at"),
                estimated_finish_at=row.get("estimated_finish_at"),
                eta_seconds=(
                    int(row["eta_seconds"])
                    if row.get("eta_seconds") is not None
                    else None
                ),
                healthy_worker_count=healthy_worker_count,
                available_capacity=int(row["available_capacity"]),
                retryable=bool(row["retryable"]),
                eta_sample_count=int(row["eta_sample_count"]),
                eta_basis=eta_basis,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise IngestionObservabilityProtocolError(
                "get_document_ingestion_estimates returned an invalid row."
            ) from exc
    return estimates


async def get_ingestion_overview(
    client: Any,
    *,
    organization_id: str,
    settings: Settings,
) -> IngestionOverview:
    """Return one content-free operational overview for an organization."""
    response = await client.rpc(
        "get_document_ingestion_overview",
        {
            "p_organization_id": organization_id,
            "p_worker_grace_seconds": settings.ingestion_no_worker_grace_seconds,
            "p_history_limit": settings.ingestion_eta_history_limit,
        },
    ).execute()
    rows = _response_rows(response, rpc_name="get_document_ingestion_overview")
    if len(rows) != 1:
        raise IngestionObservabilityProtocolError(
            "get_document_ingestion_overview did not return exactly one row."
        )
    row = rows[0]
    try:
        global_depth = int(row["global_queue_depth"])
        active_count = int(row["active_count"])
        healthy_worker_count = int(row["healthy_worker_count"])
        total_concurrency = int(row["total_concurrency"])
        active_jobs = int(row["active_jobs"])
        available_capacity = int(row["available_capacity"])
        no_healthy_worker = bool(row["no_healthy_worker"])
        if settings.document_ingestion_runtime == "embedded":
            healthy_worker_count = max(healthy_worker_count, 1)
            total_concurrency = max(total_concurrency, 1)
            active_jobs = max(active_jobs, 1 if active_count > 0 else 0)
            available_capacity = max(total_concurrency - active_jobs, 0)
            no_healthy_worker = False
        return IngestionOverview(
            queued_count=int(row["queued_count"]),
            active_count=active_count,
            error_count=int(row["error_count"]),
            retryable_error_count=int(row["retryable_error_count"]),
            stalled_count=int(row["stalled_count"]),
            oldest_queued_age_seconds=(
                int(row["oldest_queued_age_seconds"])
                if row.get("oldest_queued_age_seconds") is not None
                else None
            ),
            global_queue_depth=global_depth,
            organization_queue_depth=int(row["organization_queue_depth"]),
            healthy_worker_count=healthy_worker_count,
            stale_worker_count=int(row["stale_worker_count"]),
            total_concurrency=total_concurrency,
            active_jobs=active_jobs,
            available_capacity=available_capacity,
            successful_sample_count=int(row["successful_sample_count"]),
            p50_processing_seconds=(
                int(row["p50_processing_seconds"])
                if row.get("p50_processing_seconds") is not None
                else None
            ),
            p95_processing_seconds=(
                int(row["p95_processing_seconds"])
                if row.get("p95_processing_seconds") is not None
                else None
            ),
            throughput_last_hour=int(row["throughput_last_hour"]),
            no_healthy_worker=no_healthy_worker,
            global_soft_limit=settings.ingestion_global_queue_soft_limit,
            global_hard_limit=settings.ingestion_global_queue_hard_limit,
            organization_hard_limit=settings.ingestion_org_queue_hard_limit,
            soft_limit_exceeded=(
                global_depth > settings.ingestion_global_queue_soft_limit
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise IngestionObservabilityProtocolError(
            "get_document_ingestion_overview returned an invalid row."
        ) from exc
