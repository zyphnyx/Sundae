"""Focused tests for durable local document ingestion."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.config import Settings
from app.services.chunking import StructuredTextSegment
from app.services.chunk_quality import content_sequence_hash
from app.services.docling_parser import (
    DOCLING_FAILURE_TIMEOUT,
    DoclingParseError,
    PageExtractionMetadata,
    ParsedDocument,
)
from app.services.document_ingestion import (
    DocumentIngestionJob,
    DocumentIngestionService,
    _claim_document_job,
    _complete_document_job,
    _heartbeat_loop,
    _parse_failure,
    _run_claimed_job_with_heartbeat,
    process_document_job,
)


ORG_ID = "org-001"
DOCUMENT_ID = "doc-001"
WORKER_ID = "00000000-0000-0000-0000-000000000010"
RUN_ID = "00000000-0000-0000-0000-000000000020"


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "supabase_url": "http://localhost:54321",
        "supabase_service_role_key": "test-service-role-key",
        "supabase_jwt_secret": "test-jwt-secret",
        "document_parser_mode": "docling",
    }
    values.update(overrides)
    return Settings(
        **values,
    )


@pytest.mark.parametrize(
    ("failure_kind", "expected_code"),
    [
        ("timeout", "OCR_TIMEOUT"),
        ("no_indexable_text", "NO_INDEXABLE_TEXT"),
        ("extracted_text_too_large", "EXTRACTED_TEXT_TOO_LARGE"),
        ("missing_canonical_page", "MISSING_CANONICAL_PAGE"),
        ("parse_failed", "DOCUMENT_PARSE_FAILED"),
    ],
)
def test_parse_failure_uses_safe_failure_kind(
    failure_kind: str,
    expected_code: str,
) -> None:
    failure = _parse_failure(
        DoclingParseError(
            "generic sanitized failure (timeout text is not classification)",
            failure_kind=failure_kind,
        )
    )

    assert failure.code == expected_code


class FakeQuery:
    def __init__(self, client: "FakeSupabase", table_name: str) -> None:
        self.client = client
        self.table_name = table_name
        self.operation = ""
        self.payload = None
        self.filters: list[tuple[str, object]] = []
        self.not_ = self

    def select(self, _columns: str) -> "FakeQuery":
        self.operation = "select"
        return self

    def update(self, values: dict) -> "FakeQuery":
        self.operation = "update"
        self.payload = values
        return self

    def delete(self) -> "FakeQuery":
        self.operation = "delete"
        return self

    def insert(self, rows) -> "FakeQuery":
        self.operation = "insert"
        self.payload = rows
        return self

    def eq(self, column: str, value: object) -> "FakeQuery":
        self.filters.append((column, value))
        return self

    def in_(self, column: str, values: list[object]) -> "FakeQuery":
        self.filters.append((column, values))
        return self

    def is_(self, column: str, value: object) -> "FakeQuery":
        self.filters.append((column, value))
        return self

    def single(self) -> "FakeQuery":
        return self

    def maybe_single(self) -> "FakeQuery":
        return self

    async def execute(self):
        entry = {
            "table": self.table_name,
            "operation": self.operation,
            "payload": self.payload,
            "filters": list(self.filters),
        }
        self.client.operations.append(entry)
        if self.table_name == "documents" and self.operation == "select":
            if any(column == "status" for column, _ in self.filters):
                return SimpleNamespace(data=self.client.recovery_rows)
            if self.client.document_row is None:
                return None
            return SimpleNamespace(data=self.client.document_row)
        return SimpleNamespace(data=[])


class FakeBucket:
    def __init__(self, content: bytes) -> None:
        self.download = AsyncMock(return_value=content)


class FakeStorage:
    def __init__(self, content: bytes) -> None:
        self.bucket = FakeBucket(content)

    def from_(self, _bucket_name: str) -> FakeBucket:
        return self.bucket


class FakeSupabase:
    def __init__(
        self,
        *,
        document_row: dict | None = None,
        recovery_rows: list[dict] | None = None,
        rpc_results: dict[str, object] | None = None,
    ) -> None:
        self.document_row = document_row
        self.recovery_rows = recovery_rows or []
        self.operations: list[dict] = []
        self.rpc_results = {
            "complete_document_ingestion": [
                {
                    "active_ingestion_run_id": RUN_ID,
                    "parent_count": 1,
                    "child_count": 1,
                }
            ],
            "fail_document_ingestion": True,
            **(rpc_results or {}),
        }
        self.storage = FakeStorage(b"%PDF-test")

    def table(self, table_name: str) -> FakeQuery:
        return FakeQuery(self, table_name)

    def rpc(self, name: str, params: dict):
        client = self

        class FakeRpcQuery:
            async def execute(self):
                client.operations.append(
                    {"operation": "rpc", "name": name, "params": params}
                )
                value = client.rpc_results.get(name)
                if isinstance(value, BaseException):
                    raise value
                return SimpleNamespace(data=value)

        return FakeRpcQuery()


def _document_row(status: str = "pending") -> dict:
    return {
        "id": DOCUMENT_ID,
        "organization_id": ORG_ID,
        "name": "mixed.pdf",
        "file_path": f"{ORG_ID}/{DOCUMENT_ID}.pdf",
        "mime_type": "application/pdf",
        "status": status,
    }


def _claimed_job() -> DocumentIngestionJob:
    return DocumentIngestionJob(
        DOCUMENT_ID,
        ORG_ID,
        claim_owner=WORKER_ID,
        ingestion_run_id=RUN_ID,
    )


def _document_updates(client: FakeSupabase) -> list[dict]:
    return [
        operation
        for operation in client.operations
        if operation.get("table") == "documents"
        and operation["operation"] == "update"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [b"Synthetic harbor source changed", b"Synthetic laboratory source changed"])
async def test_backfill_recovered_worker_checks_persisted_source_pin_before_parsing(stored):
    row = _document_row("processing")
    pinned = hashlib.sha256(b"Frozen synthetic source").hexdigest()
    row["processing_detail"] = {"pinned_source_sha256": pinned}
    client = FakeSupabase(document_row=row)
    client.storage = FakeStorage(stored)
    with patch("app.services.document_ingestion.parse_document_async", new_callable=AsyncMock) as parser:
        await process_document_job(_claimed_job(), supabase=client, settings=_settings())
    parser.assert_not_awaited()
    assert not any(operation.get("name") == "complete_document_ingestion" for operation in client.operations)
    failure = next(operation for operation in client.operations if operation.get("name") == "fail_document_ingestion")
    assert failure["params"]["p_error_code"] == "PINNED_SOURCE_CHANGED"
    downloading = next(update for update in _document_updates(client) if update["payload"].get("processing_stage") == "downloading")
    assert downloading["payload"]["processing_detail"]["pinned_source_sha256"] == pinned


@pytest.mark.asyncio
async def test_completion_falls_back_only_for_legacy_rpc_signature():
    calls = []

    class MissingSignatureError(RuntimeError):
        code = "PGRST202"

    class Client:
        def rpc(self, name, params):
            async def execute():
                calls.append(dict(params))
                if "p_title_identities" in params:
                    raise MissingSignatureError("new optional argument is unavailable")
                return SimpleNamespace(data=[{"active_ingestion_run_id": RUN_ID}])

            return SimpleNamespace(execute=execute)

    completed = await _complete_document_job(
        Client(),
        _claimed_job(),
        parent_count=1,
        child_count=1,
        metadata={"title_identities": [{"title": "Synthetic Source"}]},
    )

    assert completed
    assert len(calls) == 2
    assert "p_title_identities" in calls[0]
    assert "p_title_identities" not in calls[1]


@pytest.mark.asyncio
async def test_completion_does_not_retry_other_rpc_failures():
    calls = 0

    class Client:
        def rpc(self, _name, _params):
            async def execute():
                nonlocal calls
                calls += 1
                raise RuntimeError("database unavailable")

            return SimpleNamespace(execute=execute)

    with pytest.raises(RuntimeError, match="database unavailable"):
        await _complete_document_job(
            Client(),
            _claimed_job(),
            parent_count=1,
            child_count=1,
            metadata={"title_identities": []},
        )

    assert calls == 1


@pytest.mark.asyncio
async def test_claimed_ready_path_cleans_only_its_run_and_tracks_stages():
    client = FakeSupabase(document_row=_document_row("processing"))
    parsed = ParsedDocument(
        segments=[
            StructuredTextSegment(
                text="Organization structure and responsibilities",
                page_start=1,
                page_end=1,
            )
        ],
        text_char_count=43,
        extraction_profile=(
            PageExtractionMetadata(
                page_number=1,
                method="pdfplumber_native_rescue",
                quality_score=0.42,
                extraction_status="native_rescued",
                fallback_extractor="pdfplumber",
                extractors_used=("pymupdf", "pypdf", "pdfplumber"),
                fallback_reasons=("native_extractor_disagreement",),
                quality_signals=("native_extractor_disagreement",),
                quality_metrics={"source_block_ids": ["pdfplumber:p1:l0:r0"]},
            ),
        ),
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(return_value=[[0.1] * 1024])

    with (
        patch(
            "app.services.document_ingestion.parse_document_async",
            new_callable=AsyncMock,
            return_value=parsed,
        ),
        patch(
            "app.services.document_ingestion.get_embedding_service",
            return_value=embedder,
        ),
    ):
        await process_document_job(
            _claimed_job(),
            supabase=client,
            settings=_settings(),
        )

    deletes = [
        operation
        for operation in client.operations
        if operation["operation"] == "delete"
    ]
    assert [operation["table"] for operation in deletes] == [
        "document_child_chunks",
        "document_parent_chunks",
    ]
    for operation in deletes:
        assert ("document_id", DOCUMENT_ID) in operation["filters"]
        assert ("organization_id", ORG_ID) in operation["filters"]
        assert ("ingestion_run_id", RUN_ID) in operation["filters"]

    updates = _document_updates(client)
    stages = [update["payload"]["processing_stage"] for update in updates]
    assert stages[:4] == ["downloading", "analyzing", "chunking", "embedding"]
    assert stages[-1] == "publishing"
    embedding_update = next(
        update
        for update in updates
        if update["payload"]["processing_stage"] == "embedding"
        and "extraction_profile" in update["payload"]
    )
    persisted_profile = embedding_update["payload"]["extraction_profile"][0]
    assert persisted_profile["extraction_status"] == "native_rescued"
    assert persisted_profile["fallback_extractor"] == "pdfplumber"
    assert persisted_profile["quality_metrics"]["source_block_ids"] == [
        "pdfplumber:p1:l0:r0"
    ]
    for update in updates:
        assert "processing_updated_at" in update["payload"]
        assert ("organization_id", ORG_ID) in update["filters"]
        assert ("ingestion_claim_owner", WORKER_ID) in update["filters"]
        assert ("processing_ingestion_run_id", RUN_ID) in update["filters"]
    assert any(
        operation["operation"] == "rpc"
        and operation["name"] == "complete_document_ingestion"
        for operation in client.operations
    )


@pytest.mark.asyncio
async def test_timeout_persists_safe_error_and_cleans_partial_chunks():
    client = FakeSupabase(document_row=_document_row("processing"))
    secret_error = DoclingParseError(
        "conversion timeout at C:\\private\\models\\easyocr.bin",
        page_count=4,
        failed_pages=(3, 4),
        parser_name="docling",
        parser_version="2.99-test",
        failure_kind=DOCLING_FAILURE_TIMEOUT,
    )

    with patch(
        "app.services.document_ingestion.parse_document_async",
        new_callable=AsyncMock,
        side_effect=secret_error,
    ):
        await process_document_job(
            _claimed_job(),
            supabase=client,
            settings=_settings(),
        )

    failure = next(
        operation
        for operation in client.operations
        if operation["operation"] == "rpc"
        and operation["name"] == "fail_document_ingestion"
    )["params"]
    assert failure["p_error_code"] == "OCR_TIMEOUT"
    assert "private" not in failure["p_error_message"]
    assert "easyocr.bin" not in failure["p_error_message"]
    assert failure["p_page_count"] == 4
    assert failure["p_failed_pages"] == [3, 4]
    assert failure["p_parser_name"] == "docling"
    assert failure["p_parser_version"] == "2.99-test"
    deletes = [op for op in client.operations if op["operation"] == "delete"]
    # Only the initial run-scoped cleanup is local; the failure RPC owns the
    # terminal transition and staged-row cleanup atomically.
    assert len(deletes) == 2
    assert all(("ingestion_run_id", RUN_ID) in op["filters"] for op in deletes)


@pytest.mark.asyncio
async def test_recovery_enqueues_unfinished_jobs_once_and_requires_file_path():
    client = FakeSupabase(
        recovery_rows=[
            {
                "id": "pending-doc",
                "organization_id": ORG_ID,
                "file_path": f"{ORG_ID}/pending.pdf",
            },
            {
                "id": "processing-doc",
                "organization_id": ORG_ID,
                "file_path": f"{ORG_ID}/processing.pdf",
            },
            {
                "id": "missing-original",
                "organization_id": ORG_ID,
                "file_path": None,
            },
            {
                "id": "pending-doc",
                "organization_id": ORG_ID,
                "file_path": f"{ORG_ID}/pending.pdf",
            },
        ]
    )
    service = DocumentIngestionService()

    assert await service.recover_unfinished_jobs(supabase=client) == 2
    assert await service.recover_unfinished_jobs(supabase=client) == 0
    assert service._queue.qsize() == 2

    select = client.operations[0]
    assert ("status", ["pending", "processing"]) in select["filters"]
    assert ("file_path", "null") in select["filters"]


@pytest.mark.asyncio
async def test_deleted_document_is_skipped_without_writes():
    client = FakeSupabase(document_row=None)
    await process_document_job(
        _claimed_job(),
        supabase=client,
        settings=_settings(),
    )

    assert len(client.operations) == 1
    assert client.operations[0]["operation"] == "select"
    assert ("organization_id", ORG_ID) in client.operations[0]["filters"]


@pytest.mark.asyncio
async def test_unclaimed_document_job_is_rejected_before_database_access():
    client = FakeSupabase(document_row=_document_row())

    with pytest.raises(ValueError, match="requires a database claim"):
        await process_document_job(
            DocumentIngestionJob(DOCUMENT_ID, ORG_ID),
            supabase=client,
            settings=_settings(),
        )

    assert client.operations == []


def test_cancelling_nonqueued_document_does_not_leak_marker():
    service = DocumentIngestionService()
    service.cancel(DOCUMENT_ID, ORG_ID)

    assert (DOCUMENT_ID, ORG_ID) not in service._cancelled


@pytest.mark.asyncio
async def test_claim_rpc_returns_run_scoped_job():
    worker_id = "00000000-0000-0000-0000-000000000010"
    run_id = "00000000-0000-0000-0000-000000000020"
    client = FakeSupabase(
        rpc_results={
            "claim_document_ingestion": [
                {
                    "document_id": DOCUMENT_ID,
                    "organization_id": ORG_ID,
                    "ingestion_run_id": run_id,
                    "attempt_count": 3,
                }
            ]
        }
    )

    claimed = await _claim_document_job(
        client,
        DocumentIngestionJob(DOCUMENT_ID, ORG_ID),
        worker_id=worker_id,
        lease_seconds=300,
    )

    assert claimed == DocumentIngestionJob(
        DOCUMENT_ID,
        ORG_ID,
        claim_owner=worker_id,
        ingestion_run_id=run_id,
        ingestion_attempt=3,
    )
    rpc = client.operations[-1]
    assert rpc["name"] == "claim_document_ingestion"
    assert rpc["params"]["p_worker_id"] == worker_id


@pytest.mark.asyncio
async def test_claimed_job_batches_embeddings_and_atomically_completes():
    worker_id = "00000000-0000-0000-0000-000000000010"
    run_id = "00000000-0000-0000-0000-000000000020"
    client = FakeSupabase(
        document_row=_document_row("processing"),
        rpc_results={
            "complete_document_ingestion": [
                {
                    "active_ingestion_run_id": run_id,
                    "parent_count": 1,
                    "child_count": 3,
                }
            ]
        },
    )
    segments = [
        StructuredTextSegment("First segment", page_start=1, page_end=1, source_block_ids=("page-1-block-1",)),
        StructuredTextSegment("Second segment", page_start=2, page_end=2),
        StructuredTextSegment("Third segment", page_start=3, page_end=3),
    ]
    parsed = ParsedDocument(
        segments=segments,
        text_char_count=sum(len(segment.text) for segment in segments),
        page_count=3,
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(
        side_effect=[
            [[0.1] * 1024, [0.2] * 1024],
            [[0.3] * 1024],
        ]
    )

    with (
        patch(
            "app.services.document_ingestion.parse_document_async",
            new_callable=AsyncMock,
            return_value=parsed,
        ),
        patch(
            "app.services.document_ingestion.get_embedding_service",
            return_value=embedder,
        ),
    ):
        await process_document_job(
            DocumentIngestionJob(
                DOCUMENT_ID,
                ORG_ID,
                claim_owner=worker_id,
                ingestion_run_id=run_id,
            ),
            supabase=client,
            settings=_settings(document_embedding_batch_size=2),
        )

    assert [
        len(call.args[0]) for call in embedder.embed_texts.await_args_list
    ] == [2, 1]
    chunk_inserts = [
        operation
        for operation in client.operations
        if operation["operation"] == "insert"
        and operation["table"] in {
            "document_parent_chunks",
            "document_child_chunks",
        }
    ]
    assert chunk_inserts
    assert all(
        row["ingestion_run_id"] == run_id
        for operation in chunk_inserts
        for row in operation["payload"]
    )
    completion = next(
        operation
        for operation in client.operations
        if operation["operation"] == "rpc"
        and operation["name"] == "complete_document_ingestion"
    )
    assert completion["params"]["p_expected_parent_count"] == 1
    assert completion["params"]["p_expected_child_count"] == 3
    assert completion["params"]["p_title_identities"][0]["title"] == "First segment"
    assert completion["params"]["p_title_identities"][0]["page_number"] == 1
    assert completion["params"]["p_title_identities"][0]["extractor_version"] == "source-title-v2"
    publishing_update = next(
        update
        for update in _document_updates(client)
        if update["payload"]["processing_stage"] == "publishing"
    )
    integrity = publishing_update["payload"]["processing_detail"]
    assert integrity["canonical_content_hash"] == integrity["embedding_content_hash"]
    assert len(integrity["canonical_content_hash"]) == 64
    assert not any(
        update["payload"].get("status") == "ready"
        for update in _document_updates(client)
    )


@pytest.mark.asyncio
async def test_external_execution_preserves_quality_v1_golden_content_hashes():
    ground_truth_dir = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "quality_v1"
        / "ground_truth"
    )
    golden_texts = [
        path.read_text(encoding="utf-8")
        for path in sorted(ground_truth_dir.glob("*.txt"))
    ]
    assert golden_texts
    parsed = ParsedDocument(
        segments=[
            StructuredTextSegment(text, page_start=index, page_end=index)
            for index, text in enumerate(golden_texts, start=1)
        ],
        text_char_count=sum(len(text) for text in golden_texts),
        page_count=len(golden_texts),
    )

    async def run_once(run_id: str) -> dict[str, object]:
        client = FakeSupabase(
            document_row=_document_row("processing"),
            rpc_results={
                "complete_document_ingestion": [
                    {
                        "active_ingestion_run_id": run_id,
                        "parent_count": 1,
                        "child_count": 1,
                    }
                ]
            },
        )
        embedding_inputs: list[str] = []
        embedder = MagicMock()

        async def embed(texts: list[str]) -> list[list[float]]:
            embedding_inputs.extend(texts)
            return [[0.125] * 1024 for _ in texts]

        embedder.embed_texts = AsyncMock(side_effect=embed)
        with (
            patch(
                "app.services.document_ingestion.parse_document_async",
                new_callable=AsyncMock,
                return_value=parsed,
            ),
            patch(
                "app.services.document_ingestion.get_embedding_service",
                return_value=embedder,
            ),
        ):
            await process_document_job(
                DocumentIngestionJob(
                    DOCUMENT_ID,
                    ORG_ID,
                    claim_owner=WORKER_ID,
                    ingestion_run_id=run_id,
                ),
                supabase=client,
                settings=_settings(document_embedding_batch_size=2),
            )

        def semantic_rows(table_name: str) -> list[tuple]:
            return [
                (
                    row["chunk_index"],
                    row["text"],
                    row["page_start"],
                    row["page_end"],
                )
                for operation in client.operations
                if operation.get("operation") == "insert"
                and operation.get("table") == table_name
                for row in operation["payload"]
            ]

        publishing = next(
            update["payload"]["processing_detail"]
            for update in _document_updates(client)
            if update["payload"].get("processing_stage") == "publishing"
        )
        completion = next(
            operation["params"]
            for operation in client.operations
            if operation.get("operation") == "rpc"
            and operation.get("name") == "complete_document_ingestion"
        )
        parents = semantic_rows("document_parent_chunks")
        children = semantic_rows("document_child_chunks")
        return {
            "canonical_content_hash": publishing["canonical_content_hash"],
            "embedding_content_hash": publishing["embedding_content_hash"],
            "parent_content_hash": content_sequence_hash(
                row[1] for row in parents
            ),
            "child_content_hash": content_sequence_hash(
                row[1] for row in children
            ),
            "embedding_input_hash": content_sequence_hash(embedding_inputs),
            "parents": parents,
            "children": children,
            "expected_parent_count": completion["p_expected_parent_count"],
            "expected_child_count": completion["p_expected_child_count"],
        }

    embedded_baseline = await run_once(
        "00000000-0000-0000-0000-000000000021"
    )
    external_worker = await run_once(
        "00000000-0000-0000-0000-000000000022"
    )

    assert external_worker == embedded_baseline
    assert embedded_baseline["canonical_content_hash"] == embedded_baseline[
        "embedding_content_hash"
    ]
    assert embedded_baseline["canonical_content_hash"] == embedded_baseline[
        "child_content_hash"
    ]
    assert embedded_baseline["canonical_content_hash"] == embedded_baseline[
        "embedding_input_hash"
    ]


@pytest.mark.asyncio
async def test_embedding_input_mutation_blocks_ingestion_publication():
    client = FakeSupabase(document_row=_document_row("processing"))
    parsed = ParsedDocument(
        segments=[
            StructuredTextSegment(
                "Canonical source content",
                page_start=1,
                page_end=1,
            )
        ],
        text_char_count=len("Canonical source content"),
        page_count=1,
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(return_value=[[0.1] * 1024])

    def mutate_batches(items, _batch_size):
        batch = list(items)
        batch[0].text = "Mutated embedding content"
        yield batch

    with (
        patch(
            "app.services.document_ingestion.parse_document_async",
            new_callable=AsyncMock,
            return_value=parsed,
        ),
        patch(
            "app.services.document_ingestion.get_embedding_service",
            return_value=embedder,
        ),
        patch(
            "app.services.document_ingestion._batched",
            side_effect=mutate_batches,
        ),
    ):
        await process_document_job(
            _claimed_job(),
            supabase=client,
            settings=_settings(),
        )

    failure = next(
        operation
        for operation in client.operations
        if operation.get("name") == "fail_document_ingestion"
    )
    assert failure["params"]["p_error_code"] == "EMBEDDING_CONTENT_MISMATCH"
    assert not any(
        operation.get("name") == "complete_document_ingestion"
        for operation in client.operations
    )


@pytest.mark.asyncio
async def test_ambiguous_completion_never_raw_deletes_claimed_run():
    worker_id = "00000000-0000-0000-0000-000000000010"
    run_id = "00000000-0000-0000-0000-000000000020"
    client = FakeSupabase(
        document_row=_document_row("processing"),
        rpc_results={
            "complete_document_ingestion": RuntimeError(
                "response lost after commit"
            ),
            "fail_document_ingestion": False,
        },
    )
    parsed = ParsedDocument(
        segments=[StructuredTextSegment("Text", page_start=1, page_end=1)],
        text_char_count=4,
        page_count=1,
    )
    embedder = MagicMock()
    embedder.embed_texts = AsyncMock(return_value=[[0.1] * 1024])

    with (
        patch(
            "app.services.document_ingestion.parse_document_async",
            new_callable=AsyncMock,
            return_value=parsed,
        ),
        patch(
            "app.services.document_ingestion.get_embedding_service",
            return_value=embedder,
        ),
    ):
        await process_document_job(
            DocumentIngestionJob(
                DOCUMENT_ID,
                ORG_ID,
                claim_owner=worker_id,
                ingestion_run_id=run_id,
            ),
            supabase=client,
            settings=_settings(),
        )

    deletes = [
        operation
        for operation in client.operations
        if operation["operation"] == "delete"
    ]
    # Only the pre-run idempotency cleanup is allowed. The fail RPC owns all
    # terminal cleanup because completion may already have committed.
    assert [operation["table"] for operation in deletes] == [
        "document_child_chunks",
        "document_parent_chunks",
    ]
    assert any(
        operation["operation"] == "rpc"
        and operation["name"] == "fail_document_ingestion"
        for operation in client.operations
    )


@pytest.mark.asyncio
async def test_incomplete_ocr_metadata_reaches_failure_rpc():
    worker_id = "00000000-0000-0000-0000-000000000010"
    run_id = "00000000-0000-0000-0000-000000000020"
    client = FakeSupabase(
        document_row=_document_row("processing"),
        rpc_results={"fail_document_ingestion": True},
    )
    parsed = ParsedDocument(
        segments=[StructuredTextSegment("Page one", page_start=1, page_end=1)],
        text_char_count=8,
        page_count=2,
        failed_pages=(2,),
    )

    with patch(
        "app.services.document_ingestion.parse_document_async",
        new_callable=AsyncMock,
        return_value=parsed,
    ):
        await process_document_job(
            DocumentIngestionJob(
                DOCUMENT_ID,
                ORG_ID,
                claim_owner=worker_id,
                ingestion_run_id=run_id,
            ),
            supabase=client,
            settings=_settings(),
        )

    failure = next(
        operation
        for operation in client.operations
        if operation["operation"] == "rpc"
        and operation["name"] == "fail_document_ingestion"
    )
    assert failure["params"]["p_error_code"] == "OCR_INCOMPLETE"
    assert failure["params"]["p_page_count"] == 2
    assert failure["params"]["p_failed_pages"] == [2]
    assert failure["params"]["p_parser_name"] == "docling"


@pytest.mark.asyncio
async def test_extracted_text_limit_is_checked_before_chunk_expansion():
    client = FakeSupabase(document_row=_document_row("processing"))
    parsed = ParsedDocument(
        segments=[StructuredTextSegment("oversized text", page_start=1, page_end=1)],
        text_char_count=len("oversized text"),
        page_count=1,
    )

    with (
        patch(
            "app.services.document_ingestion.parse_document_async",
            new_callable=AsyncMock,
            return_value=parsed,
        ),
        patch(
            "app.services.document_ingestion.create_parent_child_chunks_from_segments"
        ) as chunker,
    ):
        await process_document_job(
            _claimed_job(),
            supabase=client,
            settings=_settings(document_max_extracted_chars=5),
        )

    chunker.assert_not_called()
    failure = next(
        operation
        for operation in client.operations
        if operation["operation"] == "rpc"
        and operation["name"] == "fail_document_ingestion"
    )["params"]
    assert failure["p_error_code"] == "EXTRACTED_TEXT_TOO_LARGE"
    assert failure["p_page_count"] == 1
    assert failure["p_text_char_count"] == len("oversized text")


@pytest.mark.asyncio
async def test_heartbeat_loss_cancels_active_document_processing():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocking_process(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def lost_heartbeat(*args, **kwargs):
        await started.wait()

    with (
        patch(
            "app.services.document_ingestion.process_document_job",
            side_effect=blocking_process,
        ),
        patch(
            "app.services.document_ingestion._heartbeat_loop",
            side_effect=lost_heartbeat,
        ),
    ):
        await _run_claimed_job_with_heartbeat(
            MagicMock(),
            DocumentIngestionJob(
                DOCUMENT_ID,
                ORG_ID,
                claim_owner="00000000-0000-0000-0000-000000000010",
                ingestion_run_id="00000000-0000-0000-0000-000000000020",
            ),
            settings=_settings(),
            is_cancelled=lambda: False,
        )

    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_heartbeat_retries_transient_rpc_errors_before_stopping():
    with (
        patch(
            "app.services.document_ingestion._heartbeat_document_job",
            new_callable=AsyncMock,
            side_effect=[
                RuntimeError("temporary outage 1"),
                RuntimeError("temporary outage 2"),
                RuntimeError("temporary outage 3"),
            ],
        ) as heartbeat,
        patch(
            "app.services.document_ingestion.asyncio.sleep",
            new_callable=AsyncMock,
        ),
    ):
        await _heartbeat_loop(
            MagicMock(),
            DocumentIngestionJob(
                DOCUMENT_ID,
                ORG_ID,
                claim_owner="00000000-0000-0000-0000-000000000010",
                ingestion_run_id="00000000-0000-0000-0000-000000000020",
            ),
            lease_seconds=300,
            interval_seconds=30,
        )

    assert heartbeat.await_count == 3
