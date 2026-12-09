"""Durable, leased document-ingestion worker.

The database row and the original object in Supabase Storage are the durable
job record.  The in-memory queue is only a wake-up mechanism: unfinished jobs
are recovered from ``documents`` whenever the application starts.

Each FastAPI process may run one local consumer, while database claim leases
ensure that only one process can publish a given document run. Chunk rows are
staged under an ingestion-run ID and become visible only through an atomic
completion RPC.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Callable, Iterable, Iterator, TypeVar

from app.core.config import Settings, get_settings
from app.core.database import get_supabase
from app.core.telemetry import log_event
from app.services.ai_models import get_embedding_service
from app.services.chunking import (
    create_parent_child_chunks_from_segments,
)
from app.services.chunk_quality import (
    assert_embedding_content_integrity,
    content_sequence_hash,
)
from app.services.docling_parser import (
    DOCLING_FAILURE_EXTRACTED_TEXT_TOO_LARGE,
    DOCLING_FAILURE_MISSING_CANONICAL_PAGE,
    DOCLING_FAILURE_NO_INDEXABLE_TEXT,
    DOCLING_FAILURE_TIMEOUT,
    DoclingParseError,
    parse_document_async,
)
from app.services.vector_search import store_child_chunks, store_parent_chunks

logger = logging.getLogger(__name__)

STORAGE_BUCKET = "documents"
RECOVERY_SCAN_SECONDS = 30.0
HEARTBEAT_CONSECUTIVE_FAILURE_LIMIT = 3
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class DocumentIngestionJob:
    """Tenant-scoped identity for one durable ingestion job."""

    document_id: str
    organization_id: str
    claim_owner: str | None = None
    ingestion_run_id: str | None = None
    ingestion_attempt: int = 0
    expected_source_sha256: str | None = None


class DocumentIngestionFailure(RuntimeError):
    """An ingestion failure safe to persist and show to an administrator."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message[:1000]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_is_claimable(row: dict[str, Any]) -> bool:
    if row.get("status") != "processing":
        return True
    expires_at = row.get("ingestion_lease_expires_at")
    if not expires_at:
        return True
    try:
        parsed = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
    except ValueError:
        return True
    return parsed <= datetime.now(timezone.utc)


async def _update_document(
    client: Any,
    job: DocumentIngestionJob,
    values: dict[str, Any],
) -> None:
    """Update a document without crossing its tenant or active claim."""
    if job.expected_source_sha256 is not None and "processing_detail" in values:
        values = {**values, "processing_detail": {**values["processing_detail"],
            "pinned_source_sha256": job.expected_source_sha256}}
    if not job.claim_owner or not job.ingestion_run_id:
        raise ValueError("Document updates require an active ingestion claim.")
    update_values = dict(values)
    update_values.setdefault("processing_updated_at", _utc_now())
    await (
        client.table("documents")
        .update(update_values)
        .eq("id", job.document_id)
        .eq("organization_id", job.organization_id)
        .eq("ingestion_claim_owner", job.claim_owner)
        .eq("processing_ingestion_run_id", job.ingestion_run_id)
    ).execute()


async def _cleanup_partial_chunks(client: Any, job: DocumentIngestionJob) -> None:
    """Remove only this run's staged chunks; never delete another worker's run."""
    if not job.ingestion_run_id:
        raise ValueError("Chunk cleanup requires a run-scoped ingestion claim.")
    for table_name in ("document_child_chunks", "document_parent_chunks"):
        await (
            client.table(table_name)
            .delete()
            .eq("document_id", job.document_id)
            .eq("organization_id", job.organization_id)
            .eq("ingestion_run_id", job.ingestion_run_id)
        ).execute()


def _batched(items: Iterable[_T], size: int) -> Iterator[list[_T]]:
    """Yield bounded lists without materializing the whole input again."""
    batch: list[_T] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _rpc_row(payload: Any) -> dict[str, Any] | None:
    """Normalize scalar/table Supabase RPC responses."""
    data = getattr(payload, "data", None)
    if isinstance(data, list):
        return data[0] if data and isinstance(data[0], dict) else None
    return data if isinstance(data, dict) else None


def _download_bytes(payload: Any) -> bytes:
    if isinstance(payload, bytes):
        return payload
    if isinstance(payload, bytearray):
        return bytes(payload)
    content = getattr(payload, "content", None)
    if isinstance(content, bytes):
        return content
    raise DocumentIngestionFailure(
        "ORIGINAL_FILE_UNAVAILABLE",
        "The stored original file could not be downloaded for processing.",
    )


def _parse_failure(exc: Exception) -> DocumentIngestionFailure:
    failure_kind = (
        exc.failure_kind if isinstance(exc, DoclingParseError) else None
    )
    if failure_kind == DOCLING_FAILURE_TIMEOUT or isinstance(
        exc,
        (asyncio.TimeoutError, TimeoutError),
    ):
        return DocumentIngestionFailure(
            "OCR_TIMEOUT",
            "Document OCR exceeded the processing time limit. Retry the job or use a smaller document.",
        )
    if failure_kind == DOCLING_FAILURE_NO_INDEXABLE_TEXT:
        return DocumentIngestionFailure(
            "NO_INDEXABLE_TEXT",
            "No indexable text could be extracted from this document.",
        )
    if failure_kind == DOCLING_FAILURE_EXTRACTED_TEXT_TOO_LARGE:
        return DocumentIngestionFailure(
            "EXTRACTED_TEXT_TOO_LARGE",
            "Extracted document text exceeds the configured safety limit.",
        )
    if failure_kind == DOCLING_FAILURE_MISSING_CANONICAL_PAGE:
        return DocumentIngestionFailure(
            "MISSING_CANONICAL_PAGE",
            "Extracted page content is missing from the canonical document. Retry the document.",
        )
    return DocumentIngestionFailure(
        "DOCUMENT_PARSE_FAILED",
        "The document parser could not produce a complete result.",
    )


async def _claim_document_job(
    client: Any,
    job: DocumentIngestionJob,
    *,
    worker_id: str,
    lease_seconds: int,
) -> DocumentIngestionJob | None:
    result = await client.rpc(
        "claim_document_ingestion",
        {
            "p_document_id": job.document_id,
            "p_organization_id": job.organization_id,
            "p_worker_id": worker_id,
            "p_lease_seconds": lease_seconds,
        },
    ).execute()
    row = _rpc_row(result)
    if not row:
        return None
    return DocumentIngestionJob(
        document_id=str(row["document_id"]),
        organization_id=str(row["organization_id"]),
        claim_owner=worker_id,
        ingestion_run_id=str(row["ingestion_run_id"]),
        ingestion_attempt=int(row.get("attempt_count") or 0),
    )


async def claim_next_document_job(
    client: Any,
    *,
    worker_id: str,
    lease_seconds: int,
    max_crash_attempts: int,
) -> DocumentIngestionJob | None:
    """Atomically claim the next durable FIFO job for an external worker."""
    result = await client.rpc(
        "claim_next_document_ingestion",
        {
            "p_worker_id": worker_id,
            "p_lease_seconds": lease_seconds,
            "p_max_crash_attempts": max_crash_attempts,
        },
    ).execute()
    row = _rpc_row(result)
    if not row:
        return None
    return DocumentIngestionJob(
        document_id=str(row["document_id"]),
        organization_id=str(row["organization_id"]),
        claim_owner=worker_id,
        ingestion_run_id=str(row["ingestion_run_id"]),
        ingestion_attempt=int(row.get("attempt_count") or 0),
    )


async def _heartbeat_document_job(
    client: Any,
    job: DocumentIngestionJob,
    *,
    lease_seconds: int,
) -> bool:
    if not job.claim_owner or not job.ingestion_run_id:
        return True
    result = await client.rpc(
        "heartbeat_document_ingestion",
        {
            "p_document_id": job.document_id,
            "p_organization_id": job.organization_id,
            "p_ingestion_run_id": job.ingestion_run_id,
            "p_worker_id": job.claim_owner,
            "p_processing_stage": None,
            "p_progress_percent": None,
            "p_lease_seconds": lease_seconds,
        },
    ).execute()
    return _rpc_row(result) is not None


async def _heartbeat_loop(
    client: Any,
    job: DocumentIngestionJob,
    *,
    lease_seconds: int,
    interval_seconds: int,
) -> None:
    consecutive_failures = 0
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            renewed = await _heartbeat_document_job(
                client,
                job,
                lease_seconds=lease_seconds,
            )
        except Exception as exc:
            consecutive_failures += 1
            logger.warning(
                "Document ingestion heartbeat failed (%d/%d): %s run=%s: %s",
                consecutive_failures,
                HEARTBEAT_CONSECUTIVE_FAILURE_LIMIT,
                job.document_id,
                job.ingestion_run_id,
                exc,
            )
            if consecutive_failures >= HEARTBEAT_CONSECUTIVE_FAILURE_LIMIT:
                return
            continue
        consecutive_failures = 0
        if not renewed:
            logger.warning(
                "Document ingestion lease was lost: %s run=%s",
                job.document_id,
                job.ingestion_run_id,
            )
            return


async def _run_claimed_job_with_heartbeat(
    client: Any,
    job: DocumentIngestionJob,
    *,
    settings: Settings,
    is_cancelled: Callable[[], bool],
) -> None:
    """Stop OCR promptly if this worker can no longer renew its DB lease."""
    if not job.claim_owner or not job.ingestion_run_id:
        raise ValueError("Heartbeat supervision requires an active ingestion claim.")
    heartbeat_task = asyncio.create_task(
        _heartbeat_loop(
            client,
            job,
            lease_seconds=settings.document_ingestion_lease_seconds,
            interval_seconds=settings.document_ingestion_heartbeat_seconds,
        ),
        name=f"document-ingestion-heartbeat-{job.document_id}",
    )
    processing_task = asyncio.create_task(
        process_document_job(
            job,
            supabase=client,
            settings=settings,
            is_cancelled=is_cancelled,
        ),
        name=f"document-ingestion-process-{job.document_id}",
    )
    try:
        done, _ = await asyncio.wait(
            {heartbeat_task, processing_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if heartbeat_task in done and not processing_task.done():
            logger.warning(
                "Stopping document OCR after heartbeat ended: %s run=%s",
                job.document_id,
                job.ingestion_run_id,
            )
            processing_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await processing_task
            return
        await processing_task
    finally:
        for task in (heartbeat_task, processing_task):
            if not task.done():
                task.cancel()
        for task in (heartbeat_task, processing_task):
            with contextlib.suppress(asyncio.CancelledError):
                await task


class DocumentJobRunner:
    """Supervise one already-claimed job using the existing job heartbeat."""

    def __init__(self, client: Any, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    async def run(self, job: DocumentIngestionJob) -> None:
        await _run_claimed_job_with_heartbeat(
            self._client,
            job,
            settings=self._settings,
            is_cancelled=lambda: False,
        )


async def _complete_document_job(
    client: Any,
    job: DocumentIngestionJob,
    *,
    parent_count: int,
    child_count: int,
    metadata: dict[str, Any],
) -> bool:
    if not job.claim_owner or not job.ingestion_run_id:
        return False
    params = {
        "p_document_id": job.document_id,
        "p_organization_id": job.organization_id,
        "p_ingestion_run_id": job.ingestion_run_id,
        "p_worker_id": job.claim_owner,
        "p_expected_parent_count": parent_count,
        "p_expected_child_count": child_count,
        "p_parser_name": metadata.get("parser_name"),
        "p_parser_version": metadata.get("parser_version"),
        "p_page_count": metadata.get("page_count"),
        "p_failed_pages": metadata.get("failed_pages") or [],
        "p_text_char_count": metadata.get("text_char_count"),
        "p_title_identities": metadata.get("title_identities") or [],
    }
    try:
        result = await client.rpc(
            "complete_document_ingestion", params
        ).execute()
    except Exception as exc:
        if str(getattr(exc, "code", "")) != "PGRST202":
            raise
        # Safe rolling-deploy compatibility: the previous RPC has the same
        # publication checks but no optional title payload. Once migration 029
        # is present, the first call succeeds and title metadata is atomic.
        legacy_params = dict(params)
        legacy_params.pop("p_title_identities")
        result = await client.rpc(
            "complete_document_ingestion", legacy_params
        ).execute()
    return _rpc_row(result) is not None


async def _fail_document_job(
    client: Any,
    job: DocumentIngestionJob,
    failure: DocumentIngestionFailure,
    *,
    progress_percent: int,
    metadata: dict[str, Any],
) -> bool:
    if not job.claim_owner or not job.ingestion_run_id:
        return False
    result = await client.rpc(
        "fail_document_ingestion",
        {
            "p_document_id": job.document_id,
            "p_organization_id": job.organization_id,
            "p_ingestion_run_id": job.ingestion_run_id,
            "p_worker_id": job.claim_owner,
            "p_error_code": failure.code,
            "p_error_message": failure.message,
            "p_progress_percent": progress_percent,
            "p_parser_name": metadata.get("parser_name"),
            "p_parser_version": metadata.get("parser_version"),
            "p_page_count": metadata.get("page_count"),
            "p_failed_pages": metadata.get("failed_pages") or [],
            "p_text_char_count": metadata.get("text_char_count"),
        },
    ).execute()
    data = getattr(result, "data", False)
    if isinstance(data, list):
        return bool(data and data[0] is True)
    return data is True


async def process_document_job(
    job: DocumentIngestionJob,
    *,
    supabase: Any | None = None,
    settings: Settings | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> None:
    """Process one persisted document and finish in either ready or error."""
    if not job.claim_owner or not job.ingestion_run_id:
        raise ValueError(
            "Document processing requires a database claim and ingestion run ID."
        )
    client = supabase or get_supabase()
    active_settings = settings or get_settings()
    ingestion_run_id = job.ingestion_run_id
    ingestion_started_at = perf_counter()
    current_progress = 0
    parse_metadata: dict[str, Any] = {
        "parser_name": None,
        "parser_version": None,
        "page_count": None,
        "failed_pages": [],
        "text_char_count": None,
        "extraction_profile": [],
        "title_identities": [],
    }

    try:
        log_event(
            logger,
            "document_ingestion_started",
            document_id=job.document_id,
            organization_id=job.organization_id,
            ingestion_run_id=ingestion_run_id,
            attempt=job.ingestion_attempt,
        )
        if is_cancelled and is_cancelled():
            return
        result = await (
            client.table("documents")
            .select("id, organization_id, name, file_path, mime_type, status, processing_detail")
            .eq("id", job.document_id)
            .eq("organization_id", job.organization_id)
            .maybe_single()
        ).execute()
        # PostgREST maybe_single() returns None (not a response with data=None)
        # when the document was deleted before this queued job started.
        row = result.data if result is not None else None
        if not row:
            logger.info("Skipping deleted ingestion job %s", job.document_id)
            return
        persisted_pin = (row.get("processing_detail") or {}).get("pinned_source_sha256")
        if persisted_pin is not None:
            if not isinstance(persisted_pin, str) or len(persisted_pin) != 64 or any(char not in "0123456789abcdef" for char in persisted_pin):
                raise DocumentIngestionFailure("INVALID_SOURCE_PIN", "The persisted backfill source fingerprint is invalid.")
            if job.expected_source_sha256 is not None and job.expected_source_sha256 != persisted_pin:
                raise DocumentIngestionFailure("PINNED_SOURCE_CHANGED", "The backfill source fingerprint changed after the claim.")
            job = replace(job, expected_source_sha256=persisted_pin)
        if row.get("status") not in {"pending", "processing"}:
            logger.info(
                "Skipping ingestion job %s with status=%s",
                job.document_id,
                row.get("status"),
            )
            return
        storage_path = row.get("file_path")
        if not storage_path:
            raise DocumentIngestionFailure(
                "ORIGINAL_FILE_UNAVAILABLE",
                "The original file is missing from storage; processing cannot resume.",
            )

        await _cleanup_partial_chunks(client, job)
        current_progress = 5
        await _update_document(
            client,
            job,
            {
                "status": "processing",
                "processing_stage": "downloading",
                "progress_percent": current_progress,
                "error_code": None,
                "error_message": None,
                "processing_started_at": _utc_now(),
                "processing_finished_at": None,
                "processing_detail": {},
            },
        )

        try:
            downloaded = await client.storage.from_(STORAGE_BUCKET).download(storage_path)
            document_bytes = _download_bytes(downloaded)
        except DocumentIngestionFailure:
            raise
        except Exception as exc:
            logger.exception(
                "Could not download stored original for document %s",
                job.document_id,
            )
            raise DocumentIngestionFailure(
                "ORIGINAL_FILE_UNAVAILABLE",
                "The stored original file could not be downloaded for processing.",
            ) from exc

        if job.expected_source_sha256 is not None and hashlib.sha256(document_bytes).hexdigest() != job.expected_source_sha256:
            raise DocumentIngestionFailure(
                "PINNED_SOURCE_CHANGED",
                "The stored original changed after backfill preflight; publication was stopped.",
            )

        parser_mode = active_settings.document_parser_mode.strip().lower()
        if parser_mode != "docling":
            raise DocumentIngestionFailure(
                "PARSER_CONFIGURATION_ERROR",
                "Document ingestion requires the Docling parser.",
            )

        current_progress = 15
        await _update_document(
            client,
            job,
            {
                "processing_stage": "analyzing",
                "progress_percent": current_progress,
                "processing_detail": {"pages_completed": 0},
            },
        )

        async def report_parse_progress(payload: dict[str, Any]) -> None:
            nonlocal current_progress
            allowed_stages = {
                "analyzing",
                "extracting_native",
                "ocr",
                "finalizing_extraction",
            }
            stage = str(payload.get("stage") or "analyzing")
            if stage not in allowed_stages:
                stage = "analyzing"
            pages_total = max(0, int(payload.get("pages_total") or 0))
            pages_completed = max(0, int(payload.get("pages_completed") or 0))
            if pages_total:
                pages_completed = min(pages_completed, pages_total)
                current_progress = max(
                    current_progress,
                    min(55, 15 + int(40 * pages_completed / pages_total)),
                )
            detail = {
                key: int(value)
                for key, value in payload.items()
                if key
                in {
                    "pages_completed",
                    "pages_total",
                    "native_pages",
                    "ocr_pages",
                    "batch_number",
                    "batches_total",
                    "current_page_start",
                    "current_page_end",
                }
                and isinstance(value, int)
                and not isinstance(value, bool)
                and value >= 0
            }
            await _update_document(
                client,
                job,
                {
                    "processing_stage": stage,
                    "progress_percent": current_progress,
                    "processing_detail": detail,
                },
            )

        try:
            parsed_document = await parse_document_async(
                document_bytes,
                row["name"],
                settings=active_settings,
                progress_callback=report_parse_progress,
            )
            extracted_char_count = parsed_document.text_char_count
            failed_pages = list(getattr(parsed_document, "failed_pages", []) or [])
            derived_page_count = max(
                (segment.page_end or 0 for segment in parsed_document.segments),
                default=0,
            )
            page_count = int(
                getattr(parsed_document, "page_count", 0) or derived_page_count
            )
            parser_name = str(
                getattr(parsed_document, "parser_name", "docling") or "docling"
            )
            parser_version = getattr(parsed_document, "parser_version", None)
            parse_metadata = {
                "parser_name": parser_name,
                "parser_version": parser_version,
                "page_count": page_count if page_count > 0 else None,
                "failed_pages": failed_pages,
                "text_char_count": extracted_char_count,
                "extraction_profile": [
                    {
                        "page_number": profile.page_number,
                        "method": profile.method,
                        "quality_score": profile.quality_score,
                        "extraction_status": profile.extraction_status,
                        "primary_extractor": profile.primary_extractor,
                        "fallback_extractor": profile.fallback_extractor,
                        "extractors_used": list(profile.extractors_used),
                        "fallback_reasons": list(profile.fallback_reasons),
                        "quality_signals": list(profile.quality_signals),
                        "quality_metrics": profile.quality_metrics,
                    }
                    for profile in parsed_document.extraction_profile
                ],
                "title_identities": [
                    identity.to_storage_dict()
                    for identity in parsed_document.title_identities
                ],
            }
            if extracted_char_count > active_settings.document_max_extracted_chars:
                raise DocumentIngestionFailure(
                    "EXTRACTED_TEXT_TOO_LARGE",
                    "Extracted document text exceeds the configured safety limit.",
                )
            invalid_segments = [
                segment
                for segment in parsed_document.segments
                if segment.page_start is None
                or segment.page_end is None
                or segment.page_start < 1
                or segment.page_end < segment.page_start
            ]
            if page_count < 1:
                raise DocumentIngestionFailure(
                    "OCR_PROVENANCE_INCOMPLETE",
                    "OCR output did not identify any source pages.",
                )
            if failed_pages:
                raise DocumentIngestionFailure(
                    "OCR_INCOMPLETE",
                    "OCR did not complete every source page. Retry the document.",
                )
            if invalid_segments:
                raise DocumentIngestionFailure(
                    "OCR_PROVENANCE_INCOMPLETE",
                    "OCR output is missing valid source-page provenance.",
                )
            current_progress = max(current_progress, 55)
            await _update_document(
                client,
                job,
                {
                    "processing_stage": "chunking",
                    "progress_percent": current_progress,
                    "processing_detail": {
                        "pages_completed": page_count,
                        "pages_total": page_count,
                    },
                },
            )
            parent_chunks = create_parent_child_chunks_from_segments(
                parsed_document.segments,
                job.document_id,
                parent_chunk_size=active_settings.parent_chunk_size,
            )
        except DocumentIngestionFailure:
            raise
        except (DoclingParseError, ValueError, asyncio.TimeoutError, TimeoutError) as exc:
            if isinstance(exc, DoclingParseError):
                parse_metadata = {
                    "parser_name": exc.parser_name,
                    "parser_version": exc.parser_version,
                    "page_count": exc.page_count or None,
                    "failed_pages": list(exc.failed_pages),
                    "text_char_count": exc.text_char_count,
                    "extraction_profile": [],
                    "title_identities": [],
                }
            logger.warning(
                "Document parser rejected %s: %s", job.document_id, exc
            )
            raise _parse_failure(exc) from exc

        if is_cancelled and is_cancelled():
            logger.info("Document ingestion cancelled after parsing: %s", job.document_id)
            return

        if not parent_chunks:
            raise DocumentIngestionFailure(
                "NO_INDEXABLE_TEXT",
                "No indexable text could be extracted from this document.",
            )
        total_child_chunks = sum(len(parent.children) for parent in parent_chunks)
        if total_child_chunks > active_settings.document_max_child_chunks:
            raise DocumentIngestionFailure(
                "TOO_MANY_CHUNKS",
                "Document produced too many retrieval chunks. Split it into smaller files.",
            )
        if total_child_chunks < 1:
            raise DocumentIngestionFailure(
                "NO_INDEXABLE_TEXT",
                "No indexable text could be extracted from this document.",
            )
        canonical_embedding_texts = tuple(
            child.text
            for parent in parent_chunks
            for child in parent.children
        )
        canonical_content_hash = content_sequence_hash(canonical_embedding_texts)

        current_progress = 60
        await _update_document(
            client,
            job,
            {
                "processing_stage": "embedding",
                "progress_percent": current_progress,
                "processing_detail": {
                    "chunks_completed": 0,
                    "chunks_total": total_child_chunks,
                },
                # Run-scoped title candidates publish only through the completion
                # RPC; they are not columns on the document progress row.
                **{
                    field: parse_metadata[field]
                    for field in (
                        "parser_name", "parser_version", "page_count",
                        "failed_pages", "text_char_count", "extraction_profile",
                    )
                },
            },
        )
        parent_rows = [
            {
                "id": parent.id,
                "document_id": parent.document_id,
                "chunk_index": parent.chunk_index,
                "text": parent.text,
                "page_start": parent.page_start,
                "page_end": parent.page_end,
            }
            for parent in parent_chunks
        ]
        try:
            await store_parent_chunks(
                parent_rows,
                job.organization_id,
                ingestion_run_id,
                supabase=client,
            )
        except Exception as exc:
            logger.exception("Parent chunk storage failed for %s", job.document_id)
            raise DocumentIngestionFailure(
                "CHUNK_STORAGE_FAILED",
                "The processed document could not be saved to the knowledge base.",
            ) from exc

        embedder = get_embedding_service()
        child_items = (
            child
            for parent in parent_chunks
            for child in parent.children
        )
        stored_child_count = 0
        embedding_input_texts: list[str] = []
        for child_batch in _batched(
            child_items,
            active_settings.document_embedding_batch_size,
        ):
            if is_cancelled and is_cancelled():
                logger.info(
                    "Document ingestion cancelled during embedding: %s",
                    job.document_id,
                )
                return
            child_texts = [child.text for child in child_batch]
            embedding_input_texts.extend(child_texts)
            try:
                embeddings = await embedder.embed_texts(child_texts)
            except Exception as exc:
                logger.exception("Embedding failed for document %s", job.document_id)
                raise DocumentIngestionFailure(
                    "EMBEDDING_FAILED",
                    "The document text could not be converted into search vectors.",
                ) from exc
            if len(embeddings) != len(child_batch):
                raise DocumentIngestionFailure(
                    "EMBEDDING_FAILED",
                    "Embedding service returned an unexpected number of vectors.",
                )

            child_rows = [
                {
                    "id": child.id,
                    "parent_id": child.parent_id,
                    "document_id": job.document_id,
                    "chunk_index": child.chunk_index,
                    "text": child.text,
                    "page_start": child.page_start,
                    "page_end": child.page_end,
                    "embedding": embedding,
                }
                for child, embedding in zip(child_batch, embeddings, strict=True)
            ]
            try:
                await store_child_chunks(
                    child_rows,
                    job.organization_id,
                    ingestion_run_id,
                    supabase=client,
                )
            except Exception as exc:
                logger.exception("Child chunk storage failed for %s", job.document_id)
                raise DocumentIngestionFailure(
                    "CHUNK_STORAGE_FAILED",
                    "The processed document could not be saved to the knowledge base.",
                ) from exc

            stored_child_count += len(child_rows)
            current_progress = min(
                89,
                60 + int(29 * stored_child_count / total_child_chunks),
            )
            await _update_document(
                client,
                job,
                {
                    "processing_stage": "embedding",
                    "progress_percent": current_progress,
                    "processing_detail": {
                        "chunks_completed": stored_child_count,
                        "chunks_total": total_child_chunks,
                    },
                },
            )

        embedding_content_hash = content_sequence_hash(embedding_input_texts)
        try:
            assert_embedding_content_integrity(
                canonical_content_hash,
                embedding_content_hash,
            )
        except ValueError as exc:
            logger.error(
                "Embedding content integrity failed for %s run=%s",
                job.document_id,
                ingestion_run_id,
            )
            raise DocumentIngestionFailure(
                "EMBEDDING_CONTENT_MISMATCH",
                "Embedding inputs changed after canonical chunk creation; publication was blocked.",
            ) from exc

        current_progress = 95
        await _update_document(
            client,
            job,
            {
                "processing_stage": "publishing",
                "progress_percent": current_progress,
                "processing_detail": {
                    "chunks_completed": stored_child_count,
                    "chunks_total": total_child_chunks,
                    "canonical_content_hash": canonical_content_hash,
                    "embedding_content_hash": embedding_content_hash,
                },
            },
        )
        parse_metadata["canonical_content_hash"] = canonical_content_hash
        parse_metadata["embedding_content_hash"] = embedding_content_hash
        completed = await _complete_document_job(
            client,
            job,
            parent_count=len(parent_rows),
            child_count=stored_child_count,
            metadata=parse_metadata,
        )
        if not completed:
            raise DocumentIngestionFailure(
                "INGESTION_CLAIM_LOST",
                "Document processing lease expired before publication.",
            )
        logger.info(
            "Document processing complete: %s (org=%s, parents=%d, children=%d)",
            job.document_id,
            job.organization_id,
            len(parent_rows),
            stored_child_count,
        )
        log_event(
            logger,
            "document_ingestion_complete",
            document_id=job.document_id,
            organization_id=job.organization_id,
            ingestion_run_id=ingestion_run_id,
            page_count=parse_metadata.get("page_count"),
            parent_count=len(parent_rows),
            child_count=stored_child_count,
            canonical_content_hash=canonical_content_hash,
            embedding_content_hash=embedding_content_hash,
            duration_seconds=round(perf_counter() - ingestion_started_at, 6),
        )
    except asyncio.CancelledError:
        # Keep status=processing so startup recovery can safely retry it.
        raise
    except Exception as exc:
        if is_cancelled and is_cancelled():
            logger.info("Ignoring failure from cancelled ingestion: %s", job.document_id)
            return
        failure = (
            exc
            if isinstance(exc, DocumentIngestionFailure)
            else DocumentIngestionFailure(
                "DOCUMENT_PROCESSING_FAILED",
                "Document processing failed unexpectedly. Please retry the job.",
            )
        )
        logger.exception(
            "Document processing failed (doc=%s, org=%s, code=%s)",
            job.document_id,
            job.organization_id,
            failure.code,
        )
        log_event(
            logger,
            "document_ingestion_failed",
            level=logging.ERROR,
            document_id=job.document_id,
            organization_id=job.organization_id,
            ingestion_run_id=ingestion_run_id,
            progress_percent=current_progress,
            error_code=failure.code,
            duration_seconds=round(perf_counter() - ingestion_started_at, 6),
        )
        try:
            persisted = await _fail_document_job(
                client,
                job,
                failure,
                progress_percent=current_progress,
                metadata=parse_metadata,
            )
            if not persisted:
                logger.warning(
                    "Could not mark failed run after claim loss: %s run=%s",
                    job.document_id,
                    job.ingestion_run_id,
                )
        except Exception as update_exc:
            logger.error(
                "Could not persist ingestion error for %s: %s",
                job.document_id,
                update_exc,
            )


class DocumentIngestionService:
    """Single local consumer coordinated across processes by database leases."""

    def __init__(self, *, worker_id: str | None = None) -> None:
        self._worker_id = worker_id or str(uuid.uuid4())
        self._queue: asyncio.Queue[DocumentIngestionJob] = asyncio.Queue()
        self._queued: set[tuple[str, str]] = set()
        self._rerun: set[tuple[str, str]] = set()
        self._cancelled: set[tuple[str, str]] = set()
        self._worker_task: asyncio.Task[None] | None = None

    @property
    def is_running(self) -> bool:
        return self._worker_task is not None and not self._worker_task.done()

    async def start(self) -> None:
        if self.is_running:
            return
        await self.recover_unfinished_jobs()
        self._worker_task = asyncio.create_task(
            self._worker_loop(), name="document-ingestion-worker"
        )
        logger.info(
            "Document ingestion worker started (worker=%s, serial CPU mode).",
            self._worker_id,
        )

    async def stop(self) -> None:
        task = self._worker_task
        self._worker_task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        logger.info("Document ingestion worker stopped.")

    async def enqueue(
        self,
        document_id: str,
        organization_id: str,
        *,
        rerun_if_active: bool = False,
    ) -> bool:
        key = (document_id, organization_id)
        if key in self._queued:
            if rerun_if_active and key not in self._cancelled:
                self._rerun.add(key)
            return False
        self._cancelled.discard(key)
        self._queued.add(key)
        await self._queue.put(DocumentIngestionJob(document_id, organization_id))
        return True

    def cancel(self, document_id: str, organization_id: str) -> None:
        """Prevent queued/running work from persisting data after deletion."""
        key = (document_id, organization_id)
        if key not in self._queued:
            return
        self._cancelled.add(key)
        self._rerun.discard(key)

    async def recover_unfinished_jobs(self, *, supabase: Any | None = None) -> int:
        client = supabase or get_supabase()
        try:
            result = await (
                client.table("documents")
                .select(
                    "id, organization_id, file_path, status, "
                    "ingestion_lease_expires_at"
                )
                .in_("status", ["pending", "processing"])
                .not_.is_("file_path", "null")
            ).execute()
        except Exception as exc:
            logger.error("Could not recover unfinished document jobs: %s", exc)
            return 0

        recovered = 0
        for row in result.data or []:
            if not row.get("file_path") or not _row_is_claimable(row):
                continue
            if await self.enqueue(row["id"], row["organization_id"]):
                recovered += 1
        if recovered:
            logger.warning("Recovered %d unfinished document job(s).", recovered)
        return recovered

    async def wait_until_idle(self) -> None:
        """Testing/dev helper that waits until all currently queued jobs finish."""
        await self._queue.join()

    async def _worker_loop(self) -> None:
        while True:
            try:
                job = await asyncio.wait_for(
                    self._queue.get(), timeout=RECOVERY_SCAN_SECONDS
                )
            except asyncio.TimeoutError:
                # Recovery is periodic as well as startup-based, so a temporary
                # database outage cannot strand pending jobs until restart.
                await self.recover_unfinished_jobs()
                continue
            key = (job.document_id, job.organization_id)
            try:
                if key in self._cancelled:
                    continue
                client = get_supabase()
                settings = get_settings()
                try:
                    claimed_job = await _claim_document_job(
                        client,
                        job,
                        worker_id=self._worker_id,
                        lease_seconds=settings.document_ingestion_lease_seconds,
                    )
                except Exception as exc:
                    logger.error(
                        "Could not claim document job %s; apply migration 022: %s",
                        job.document_id,
                        exc,
                    )
                    continue
                if claimed_job is None:
                    logger.debug(
                        "Document job is already claimed or no longer pending: %s",
                        job.document_id,
                    )
                    continue

                await _run_claimed_job_with_heartbeat(
                    client,
                    claimed_job,
                    settings=settings,
                    is_cancelled=lambda: key in self._cancelled,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                # process_document_job is defensive; this protects the worker
                # itself if a future regression lets an exception escape.
                logger.exception("Unhandled document worker exception: %s", job)
            finally:
                if key in self._cancelled:
                    self._cancelled.discard(key)
                    self._rerun.discard(key)
                    self._queued.discard(key)
                elif key in self._rerun:
                    self._rerun.discard(key)
                    await self._queue.put(job)
                else:
                    self._queued.discard(key)
                self._queue.task_done()


_service = DocumentIngestionService()


def get_document_ingestion_service() -> DocumentIngestionService:
    return _service


async def rollback_document_revision(
    client: Any,
    *,
    document_id: str,
    organization_id: str,
    target_run_id: str,
    expected_active_run_id: str,
) -> dict[str, Any]:
    """Atomically switch document active revision to target_run_id if ready."""
    params = {
        "p_document_id": document_id,
        "p_organization_id": organization_id,
        "p_target_run_id": target_run_id,
        "p_expected_active_run_id": expected_active_run_id,
    }
    try:
        response = await client.rpc(
            "rollback_document_ingestion_revision",
            params,
        ).execute()
        rows = response.data or []
        if not rows:
            raise RuntimeError(f"Rollback RPC returned no rows for document {document_id}")
        return rows[0]
    except Exception as exc:
        if "function rollback_document_ingestion_revision" in str(exc) or str(getattr(exc, "code", "")) == "PGRST202":
            doc_res = await client.table("documents").select("*").eq("id", document_id).eq("organization_id", organization_id).execute()
            docs = doc_res.data or []
            if not docs:
                raise RuntimeError(f"Document {document_id} not found")
            doc = docs[0]
            if doc.get("active_ingestion_run_id") != expected_active_run_id:
                raise RuntimeError(f"Active run mismatch: expected {expected_active_run_id}, found {doc.get('active_ingestion_run_id')}")
            if doc.get("status") == "processing":
                raise RuntimeError("Cannot rollback while processing")
            p_res = await client.table("document_parent_chunks").select("id", count="exact").eq("document_id", document_id).eq("ingestion_run_id", target_run_id).execute()
            c_res = await client.table("document_child_chunks").select("id", count="exact").eq("document_id", document_id).eq("ingestion_run_id", target_run_id).execute()
            p_count = p_res.count or 0
            c_count = c_res.count or 0
            if p_count <= 0 or c_count <= 0:
                raise RuntimeError(f"Target revision {target_run_id} is not ready or has been purged (parent_count={p_count}, child_count={c_count})")
            await client.table("documents").update({"active_ingestion_run_id": target_run_id, "status": "ready"}).eq("id", document_id).eq("organization_id", organization_id).execute()
            return {"document_id": document_id, "active_ingestion_run_id": target_run_id, "parent_count": p_count, "child_count": c_count}
        raise

