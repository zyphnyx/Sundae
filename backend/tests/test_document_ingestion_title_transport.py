"""PostgREST-boundary coverage for ingestion title metadata transport."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from postgrest import AsyncPostgrestClient
import pytest

from app.core.config import Settings
from app.services.chunking import StructuredTextSegment
from app.services.docling_parser import ParsedDocument
from app.services.document_ingestion import DocumentIngestionJob, process_document_job
from app.services.title_identity import SourceTitleIdentity


ORGANIZATION_ID = "10000000-0000-0000-0000-000000000001"
DOCUMENT_ID = "20000000-0000-0000-0000-000000000002"
WORKER_ID = "30000000-0000-0000-0000-000000000003"
RUN_ID = "40000000-0000-0000-0000-000000000004"

DOCUMENT_TABLE_FIELDS = {
    "error_code",
    "error_message",
    "extraction_profile",
    "failed_pages",
    "page_count",
    "parser_name",
    "parser_version",
    "processing_detail",
    "processing_finished_at",
    "processing_stage",
    "processing_started_at",
    "processing_updated_at",
    "progress_percent",
    "status",
    "text_char_count",
}


class _Storage:
    def from_(self, _bucket: str) -> SimpleNamespace:
        return SimpleNamespace(download=AsyncMock(return_value=b"%PDF-synthetic"))


class _SupabaseBoundary:
    """Use the real PostgREST query builders and a local storage stub."""

    def __init__(self, postgrest: AsyncPostgrestClient) -> None:
        self._postgrest = postgrest
        self.storage = _Storage()

    def table(self, name: str):
        return self._postgrest.table(name)

    def rpc(self, name: str, params: dict):
        return self._postgrest.rpc(name, params)


def _settings() -> Settings:
    return Settings(
        supabase_url="http://localhost:54321",
        supabase_service_role_key="test-service-role-key",
        supabase_jwt_secret="test-jwt-secret",
        document_parser_mode="docling",
        document_embedding_batch_size=2,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("has_observed_title", [True, False])
@pytest.mark.parametrize(
    ("source_title", "source_block_id", "expected_identity"),
    [
        (
            "Harbor Crane Inspection Protocol",
            "marine:p1:heading-1",
            {
                "title": "Harbor Crane Inspection Protocol",
                "normalized_title": "harbor crane inspection protocol",
                "identity_kind": "first_page_heading",
                "page_number": 1,
                "source_block_ids": ["marine:p1:heading-1"],
                "candidate_order": 0,
                "extractor_version": "source-title-v2",
            },
        ),
        (
            "Greenhouse Irrigation Calibration Record",
            "agronomy:p1:heading-1",
            {
                "title": "Greenhouse Irrigation Calibration Record",
                "normalized_title": "greenhouse irrigation calibration record",
                "identity_kind": "first_page_heading",
                "page_number": 1,
                "source_block_ids": ["agronomy:p1:heading-1"],
                "candidate_order": 0,
                "extractor_version": "source-title-v2",
            },
        ),
    ],
)
async def test_process_job_keeps_title_identities_off_document_patch_and_sends_them_to_completion_rpc(
    source_title: str,
    source_block_id: str,
    expected_identity: dict[str, object],
    has_observed_title: bool,
) -> None:
    """Title candidates cross the RPC boundary without becoming table columns."""

    document_patches: list[dict[str, object]] = []
    rpc_payloads: dict[str, list[dict[str, object]]] = {}

    def transport(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        payload = json.loads(request.content) if request.content else None

        if request.method == "GET" and path.endswith("/documents"):
            return httpx.Response(
                200,
                json={
                    "id": DOCUMENT_ID,
                    "organization_id": ORGANIZATION_ID,
                    "name": f"{source_title}.pdf",
                    "file_path": f"{ORGANIZATION_ID}/{DOCUMENT_ID}.pdf",
                    "mime_type": "application/pdf",
                    "status": "processing",
                    "processing_detail": {},
                },
            )

        if request.method == "PATCH" and path.endswith("/documents"):
            assert isinstance(payload, dict)
            assert request.url.params["id"] == f"eq.{DOCUMENT_ID}"
            assert request.url.params["organization_id"] == f"eq.{ORGANIZATION_ID}"
            assert request.url.params["ingestion_claim_owner"] == f"eq.{WORKER_ID}"
            assert request.url.params["processing_ingestion_run_id"] == f"eq.{RUN_ID}"
            document_patches.append(payload)
            if "title_identities" in payload:
                return httpx.Response(
                    400,
                    json={
                        "code": "PGRST204",
                        "details": None,
                        "hint": None,
                        "message": (
                            "Could not find the 'title_identities' column of "
                            "'documents' in the schema cache"
                        ),
                    },
                )
            return httpx.Response(200, json=[])

        if request.method == "DELETE" and path.endswith(
            ("/document_child_chunks", "/document_parent_chunks")
        ):
            return httpx.Response(200, json=[])

        if request.method == "POST" and path.endswith(
            ("/document_child_chunks", "/document_parent_chunks")
        ):
            return httpx.Response(201, json=[])

        if request.method == "POST" and "/rpc/" in path:
            rpc_name = path.rsplit("/", 1)[-1]
            assert isinstance(payload, dict)
            rpc_payloads.setdefault(rpc_name, []).append(payload)
            if rpc_name == "complete_document_ingestion":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "active_ingestion_run_id": RUN_ID,
                            "parent_count": 1,
                            "child_count": 1,
                        }
                    ],
                )
            if rpc_name == "fail_document_ingestion":
                return httpx.Response(200, json=True)

        raise AssertionError(f"Unexpected PostgREST request: {request.method} {path}")

    segment = StructuredTextSegment(
        (f"# {source_title}\nCalibration and inspection steps are recorded here."
         if has_observed_title else f"{source_title} records calibration and inspection steps."),
        page_start=1,
        page_end=1,
        source_block_ids=(source_block_id,),
    )
    parsed = ParsedDocument(
        segments=[segment],
        text_char_count=len(segment.text),
        page_count=1,
        parser_name="docling",
        parser_version="synthetic-transport-v1",
        title_identities=(
            SourceTitleIdentity(
                title=source_title,
                identity_kind="first_page_heading",
                page_number=1,
                source_block_ids=(source_block_id,),
                candidate_order=0,
            ),
        ) if has_observed_title else (),
    )
    embedder = SimpleNamespace(
        embed_texts=AsyncMock(side_effect=lambda texts: [[0.125] * 1024 for _ in texts])
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(transport),
        base_url="https://synthetic.invalid/rest/v1",
    ) as http:
        postgrest = AsyncPostgrestClient(
            "https://synthetic.invalid/rest/v1",
            http_client=http,
        )
        client = _SupabaseBoundary(postgrest)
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
                    document_id=DOCUMENT_ID,
                    organization_id=ORGANIZATION_ID,
                    claim_owner=WORKER_ID,
                    ingestion_run_id=RUN_ID,
                ),
                supabase=client,
                settings=_settings(),
            )

    assert document_patches
    assert all(set(payload) <= DOCUMENT_TABLE_FIELDS for payload in document_patches)
    assert all("title_identities" not in payload for payload in document_patches)
    assert "fail_document_ingestion" not in rpc_payloads
    assert rpc_payloads["complete_document_ingestion"] == [
        {
            "p_document_id": DOCUMENT_ID,
            "p_organization_id": ORGANIZATION_ID,
            "p_ingestion_run_id": RUN_ID,
            "p_worker_id": WORKER_ID,
            "p_expected_parent_count": 1,
            "p_expected_child_count": 1,
            "p_parser_name": "docling",
            "p_parser_version": "synthetic-transport-v1",
            "p_page_count": 1,
            "p_failed_pages": [],
            "p_text_char_count": len(segment.text),
            "p_title_identities": [expected_identity] if has_observed_title else [],
        }
    ]
