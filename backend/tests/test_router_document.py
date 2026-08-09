"""
Unit tests for the Document Upload Router (Task 6.6.1).

Uses mocked Supabase + AI services to test the upload pipeline
without requiring a live database or GPU.
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.core.auth import require_approved, require_org_admin, CurrentUser
from app.core.config import Settings
from app.services.chunking import StructuredTextSegment
from app.services.docling_parser import ParsedDocument


# ── Helpers ──────────────────────────────────────────────────────

FAKE_ORG_ID = "org-001-test"
FAKE_BOT_ID = "bot-001-test"

fake_user = CurrentUser(
    id="user-001",
    email="test@sundae.com",
    role="user",
    is_approved=True,
    organization_id=FAKE_ORG_ID,
    first_name="Test",
    last_name="User",
    active_org_id=FAKE_ORG_ID,
)

async def override_require_approved():
    return fake_user


def _test_settings(parser_mode: str = "docling") -> Settings:
    return Settings(
        supabase_url="http://localhost:54321",
        supabase_service_role_key="test-service-role-key",
        supabase_jwt_secret="test-jwt-secret",
        document_parser_mode=parser_mode,
    )

@pytest.fixture(autouse=True)
def setup_dependency_overrides():
    old_approved = app.dependency_overrides.get(require_approved)
    old_org_admin = app.dependency_overrides.get(require_org_admin)

    app.dependency_overrides[require_approved] = override_require_approved
    app.dependency_overrides[require_org_admin] = override_require_approved

    yield

    if old_approved is None:
        if require_approved in app.dependency_overrides:
            del app.dependency_overrides[require_approved]
    else:
        app.dependency_overrides[require_approved] = old_approved

    if old_org_admin is None:
        if require_org_admin in app.dependency_overrides:
            del app.dependency_overrides[require_org_admin]
    else:
        app.dependency_overrides[require_org_admin] = old_org_admin

@pytest.fixture(autouse=True)
def mock_auth_verification():
    with (
        patch(
            "app.routers.document.verify_organization",
            new_callable=AsyncMock,
        ) as mock_membership,
        patch(
            "app.routers.document.verify_org_admin",
            new_callable=AsyncMock,
        ) as mock_admin,
    ):
        yield mock_membership, mock_admin


@pytest.fixture(autouse=True)
def mock_document_settings():
    with patch(
        "app.routers.document.get_settings",
        return_value=_test_settings(),
    ) as mock_settings:
        yield mock_settings





def _make_fake_pdf() -> bytes:
    """Create a minimal valid PDF with extractable text using PyMuPDF."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "สวัสดีครับ นี่คือเนื้อหาทดสอบสำหรับ SUNDAE Platform")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_empty_pdf() -> bytes:
    """Create a valid PDF with no text content."""
    import fitz

    doc = fitz.open()
    doc.new_page()  # blank page
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_png() -> bytes:
    """Create a small valid PNG for image-upload tests."""
    image = Image.new("RGB", (8, 8), color="white")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _mock_supabase_insert() -> MagicMock:
    """Create a mock Supabase client for document route operations."""
    mock_client = MagicMock()

    # Mock response for all operations
    mock_response = MagicMock()
    mock_response.data = [{"id": "test"}]

    # insert chain: client.table("x").insert(row).execute()
    mock_execute = AsyncMock(return_value=mock_response)
    mock_insert = MagicMock()
    mock_insert.execute = mock_execute

    # update chain: client.table("x").update(row).eq("id", x).eq("org", y).execute()
    mock_update = MagicMock()
    mock_update.eq.return_value = mock_update
    mock_update.execute = AsyncMock(return_value=mock_response)

    mock_table = MagicMock()
    mock_table.insert.return_value = mock_insert
    mock_table.update.return_value = mock_update

    bot_response = MagicMock()
    bot_response.data = [{"id": FAKE_BOT_ID}]
    bot_query = MagicMock()
    bot_query.in_.return_value.eq.return_value.execute = AsyncMock(
        return_value=bot_response
    )
    mock_table.select.return_value = bot_query

    mock_client.table.return_value = mock_table

    admission_response = MagicMock()
    admission_response.data = [
        {
            "admitted": True,
            "reason": "ADMITTED",
            "global_queue_depth": 1,
            "organization_queue_depth": 1,
            "soft_limit_exceeded": False,
            "healthy_worker_count": 1,
            "no_healthy_worker": False,
        }
    ]
    rpc_query = MagicMock()
    rpc_query.execute = AsyncMock(return_value=admission_response)
    mock_client.rpc.return_value = rpc_query

    # Supabase Storage methods are async in the production client.
    mock_bucket = MagicMock()
    mock_bucket.upload = AsyncMock(return_value={})
    mock_bucket.remove = AsyncMock(return_value={})
    mock_bucket.download = AsyncMock(return_value=b"")
    mock_client.storage.from_.return_value = mock_bucket

    return mock_client


# ── Test Class ───────────────────────────────────────────────────

client = TestClient(app, raise_server_exceptions=False)


class TestDocumentUpload:
    """Tests for POST /api/documents/upload."""

    @patch("app.routers.document.get_supabase")
    def test_upload_persists_durable_job_without_parsing(
        self, mock_get_sb, mock_auth_verification
    ):
        """A valid upload returns 202 before any CPU-heavy parsing starts."""
        mock_supabase = _mock_supabase_insert()
        mock_get_sb.return_value = mock_supabase

        with patch(
            "app.services.document_ingestion.parse_document_async",
            new_callable=AsyncMock,
        ) as parse_mock:
            response = client.post(
                "/api/documents/upload",
                files={
                    "file": (
                        "test.pdf",
                        io.BytesIO(_make_fake_pdf()),
                        "application/pdf",
                    )
                },
                data={"organization_id": FAKE_ORG_ID, "bot_ids": FAKE_BOT_ID},
            )

        assert response.status_code == 202
        assert response.json() == {
            "document_id": response.json()["document_id"],
            "filename": "test.pdf",
            "total_parent_chunks": 0,
            "total_child_chunks": 0,
            "status": "pending",
            "processing_stage": "queued",
            "progress_percent": 0,
        }
        parse_mock.assert_not_awaited()
        bucket = mock_supabase.storage.from_.return_value
        bucket.upload.assert_awaited_once()
        rpc_name, admission_params = mock_supabase.rpc.call_args.args
        assert rpc_name == "admit_document_ingestion"
        assert admission_params["p_organization_id"] == FAKE_ORG_ID
        assert admission_params["p_file_path"].startswith(f"{FAKE_ORG_ID}/")
        assert admission_params["p_queued_at"]
        mock_auth_verification[1].assert_awaited_once_with(
            fake_user,
            FAKE_ORG_ID,
        )

    @patch("app.routers.document.get_supabase")
    def test_upload_non_pdf_returns_400(self, mock_get_sb):
        mock_get_sb.return_value = _mock_supabase_insert()
        response = client.post(
            "/api/documents/upload",
            files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
            data={"organization_id": FAKE_ORG_ID},
        )
        assert response.status_code == 400
        assert "Invalid file type" in response.json()["detail"]

    @patch("app.routers.document.get_supabase")
    def test_upload_rejects_bot_from_another_organization(self, mock_get_sb):
        mock_supabase = _mock_supabase_insert()
        bot_response = MagicMock(data=[])
        mock_supabase.table.return_value.select.return_value.in_.return_value.eq.return_value.execute = AsyncMock(
            return_value=bot_response
        )
        mock_get_sb.return_value = mock_supabase

        response = client.post(
            "/api/documents/upload",
            files={
                "file": (
                    "test.pdf",
                    io.BytesIO(_make_fake_pdf()),
                    "application/pdf",
                )
            },
            data={"organization_id": FAKE_ORG_ID, "bot_ids": "other-org-bot"},
        )

        assert response.status_code == 404
        mock_supabase.storage.from_.return_value.upload.assert_not_awaited()
        mock_supabase.rpc.assert_not_called()

    @patch("app.routers.document.get_supabase")
    def test_empty_pdf_is_accepted_for_background_validation(self, mock_get_sb):
        """Content-level rejection now belongs to the recoverable worker."""
        mock_get_sb.return_value = _mock_supabase_insert()
        response = client.post(
            "/api/documents/upload",
            files={
                "file": (
                    "empty.pdf",
                    io.BytesIO(_make_empty_pdf()),
                    "application/pdf",
                )
            },
            data={"organization_id": FAKE_ORG_ID},
        )
        assert response.status_code == 202
        assert response.json()["status"] == "pending"

    def test_upload_png_keeps_image_metadata(self, mock_document_settings):
        mock_document_settings.return_value = _test_settings("docling")
        mock_supabase = _mock_supabase_insert()

        with patch("app.routers.document.get_supabase", return_value=mock_supabase):
            response = client.post(
                "/api/documents/upload",
                files={
                    "file": (
                        "receipt.png",
                        io.BytesIO(_make_png()),
                        "application/octet-stream",
                    )
                },
                data={"organization_id": FAKE_ORG_ID},
            )

        assert response.status_code == 202
        admission_params = mock_supabase.rpc.call_args.args[1]
        assert admission_params["p_mime_type"] == "image/png"
        assert admission_params["p_name"] == "receipt.png"

    def test_upload_image_requires_docling(self, mock_document_settings):
        mock_document_settings.return_value = SimpleNamespace(
            document_parser_mode="unsupported"
        )
        mock_supabase = _mock_supabase_insert()
        with patch("app.routers.document.get_supabase", return_value=mock_supabase):
            response = client.post(
                "/api/documents/upload",
                files={
                    "file": (
                        "receipt.png",
                        io.BytesIO(_make_png()),
                        "image/png",
                    )
                },
                data={"organization_id": FAKE_ORG_ID},
            )
        assert response.status_code == 500
        assert "requires DOCUMENT_PARSER_MODE=docling" in response.json()["detail"]
        mock_supabase.storage.from_.return_value.upload.assert_not_awaited()

    @patch("app.routers.document.get_supabase")
    def test_storage_failure_is_fatal_and_creates_no_job(self, mock_get_sb):
        mock_supabase = _mock_supabase_insert()
        mock_supabase.storage.from_.return_value.upload.side_effect = RuntimeError(
            "storage offline"
        )
        mock_get_sb.return_value = mock_supabase

        response = client.post(
            "/api/documents/upload",
            files={
                "file": (
                    "test.pdf",
                    io.BytesIO(_make_fake_pdf()),
                    "application/pdf",
                )
            },
            data={"organization_id": FAKE_ORG_ID},
        )

        assert response.status_code == 503
        mock_supabase.rpc.assert_not_called()

    @patch("app.routers.document.get_supabase")
    def test_db_failure_removes_stored_original(self, mock_get_sb):
        mock_supabase = _mock_supabase_insert()
        mock_supabase.rpc.return_value.execute.side_effect = RuntimeError(
            "database offline"
        )
        reconcile = MagicMock()
        reconcile.eq.return_value = reconcile
        reconcile.maybe_single.return_value = reconcile
        reconcile.execute = AsyncMock(return_value=MagicMock(data=None))
        mock_supabase.table.return_value.select.return_value = reconcile
        mock_get_sb.return_value = mock_supabase

        response = client.post(
            "/api/documents/upload",
            files={
                "file": (
                    "test.pdf",
                    io.BytesIO(_make_fake_pdf()),
                    "application/pdf",
                )
            },
            data={"organization_id": FAKE_ORG_ID},
        )

        assert response.status_code == 500
        bucket = mock_supabase.storage.from_.return_value
        bucket.remove.assert_awaited_once()
        removed_path = bucket.remove.call_args.args[0][0]
        assert removed_path.startswith(f"{FAKE_ORG_ID}/")

    @patch("app.routers.document.get_supabase")
    def test_lost_insert_response_preserves_committed_job(
        self,
        mock_get_sb,
    ):
        mock_supabase = _mock_supabase_insert()
        mock_supabase.rpc.return_value.execute.side_effect = RuntimeError(
            "response lost after commit"
        )
        reconcile = MagicMock()
        reconcile.eq.return_value = reconcile
        reconcile.maybe_single.return_value = reconcile
        reconcile.execute = AsyncMock(
            return_value=MagicMock(
                data={
                    "id": "committed",
                    "status": "pending",
                    "file_path": "durable.pdf",
                }
            )
        )
        mock_supabase.table.return_value.select.return_value = reconcile
        mock_get_sb.return_value = mock_supabase

        response = client.post(
            "/api/documents/upload",
            files={
                "file": (
                    "test.pdf",
                    io.BytesIO(_make_fake_pdf()),
                    "application/pdf",
                )
            },
            data={"organization_id": FAKE_ORG_ID},
        )

        assert response.status_code == 202
        mock_supabase.storage.from_.return_value.remove.assert_not_awaited()


class TestDocumentRetry:
    @patch("app.routers.document.get_supabase")
    def test_retry_resets_error_as_durable_compare_and_set(self, mock_get_sb):
        mock_supabase = _mock_supabase_insert()
        mock_get_sb.return_value = mock_supabase

        result = client.post(
            "/api/documents/doc-001/retry",
            params={"organization_id": FAKE_ORG_ID},
        )

        assert result.status_code == 202
        assert result.json() == {
            "document_id": "doc-001",
            "status": "pending",
            "processing_stage": "queued",
            "progress_percent": 0,
        }
        rpc_name, retry_params = mock_supabase.rpc.call_args.args
        assert rpc_name == "retry_document_ingestion_with_admission"
        assert retry_params["p_document_id"] == "doc-001"
        assert retry_params["p_organization_id"] == FAKE_ORG_ID
        assert retry_params["p_queued_at"]
        mock_supabase.table.return_value.update.assert_not_called()

    @patch("app.routers.document.get_supabase")
    def test_retry_rejects_non_error_document(self, mock_get_sb):
        mock_supabase = _mock_supabase_insert()
        response = MagicMock()
        response.data = [
            {
                "admitted": False,
                "reason": "DOCUMENT_NOT_RETRYABLE",
                "global_queue_depth": 0,
                "organization_queue_depth": 0,
                "soft_limit_exceeded": False,
                "healthy_worker_count": 0,
                "no_healthy_worker": True,
            }
        ]
        mock_supabase.rpc.return_value.execute.return_value = response
        mock_get_sb.return_value = mock_supabase

        result = client.post(
            "/api/documents/doc-001/retry",
            params={"organization_id": FAKE_ORG_ID},
        )
        assert result.status_code == 409


class TestDocumentStatus:
    @patch("app.routers.document.get_supabase")
    def test_status_endpoint_returns_only_processing_snapshot(self, mock_get_sb):
        mock_supabase = MagicMock()
        response = MagicMock()
        response.data = {
            "id": "doc-001",
            "status": "processing",
            "processing_stage": "parsing",
            "progress_percent": 35,
            "processing_detail": {"pages_completed": 2, "pages_total": 4},
            "processing_updated_at": "2026-07-29T00:00:10+00:00",
            "ingestion_lease_expires_at": "2099-07-29T00:01:00+00:00",
            "ingestion_last_heartbeat_at": "2026-07-29T00:00:30+00:00",
            "error_code": None,
            "error_message": None,
            "processing_started_at": "2026-07-29T00:00:00+00:00",
            "processing_finished_at": None,
            "parser_name": "docling",
            "parser_version": "2.112.0",
            "page_count": 4,
            "failed_pages": [],
            "text_char_count": 1200,
            "ingestion_attempt": 2,
        }
        query = mock_supabase.table.return_value.select.return_value
        query.eq.return_value = query
        query.single.return_value = query
        query.execute = AsyncMock(return_value=response)
        mock_get_sb.return_value = mock_supabase

        result = client.get(
            "/api/documents/doc-001/status",
            params={"organization_id": FAKE_ORG_ID},
        )

        assert result.status_code == 200
        assert result.json()["processing_stage"] == "parsing"
        assert result.json()["ingestion_attempt"] == 2
        assert result.json()["processing_detail"]["pages_completed"] == 2
        assert result.json()["is_stalled"] is False
        assert result.json()["last_heartbeat_at"] == "2026-07-29T00:00:30+00:00"
        selected_columns = mock_supabase.table.return_value.select.call_args.args[0]
        assert selected_columns != "*"
        assert "ingestion_attempt:ingestion_attempt_count" in selected_columns

    @patch("app.routers.document.get_supabase")
    def test_batch_status_endpoint_uses_one_tenant_scoped_query(self, mock_get_sb):
        mock_supabase = MagicMock()
        response = MagicMock()
        response.data = [
            {
                "id": "doc-001",
                "status": "processing",
                "processing_stage": "ocr",
                "progress_percent": 30,
                "processing_detail": {"pages_completed": 3, "pages_total": 10},
                "processing_updated_at": "2026-07-29T00:00:10+00:00",
                "ingestion_lease_expires_at": "2099-07-29T00:01:00+00:00",
                "ingestion_last_heartbeat_at": "2026-07-29T00:00:30+00:00",
                "ingestion_attempt": 1,
            }
        ]
        query = mock_supabase.table.return_value.select.return_value
        query.in_.return_value = query
        query.eq.return_value = query
        query.execute = AsyncMock(return_value=response)
        mock_get_sb.return_value = mock_supabase

        result = client.get(
            "/api/documents/status/batch",
            params=[
                ("organization_id", FAKE_ORG_ID),
                ("document_ids", "doc-001"),
                ("document_ids", "doc-002"),
            ],
        )

        assert result.status_code == 200
        assert result.json()[0]["processing_stage"] == "ocr"
        query.in_.assert_called_once_with("id", ["doc-001", "doc-002"])
        query.eq.assert_called_once_with("organization_id", FAKE_ORG_ID)


class TestDocumentDelete:
    def test_delete_removes_durable_job_and_original(self):
        mock_supabase = MagicMock()
        table = MagicMock()
        mock_supabase.table.return_value = table

        check_response = MagicMock()
        check_response.data = {
            "id": "doc-001",
            "file_path": f"{FAKE_ORG_ID}/doc-001.pdf",
        }
        table.select.return_value.eq.return_value.eq.return_value.single.return_value.execute = AsyncMock(
            return_value=check_response
        )

        delete_query = MagicMock()
        delete_query.eq.return_value = delete_query
        delete_query.execute = AsyncMock(return_value=MagicMock(data=[]))
        table.delete.return_value = delete_query

        bucket = MagicMock()
        bucket.remove = AsyncMock(return_value={})
        mock_supabase.storage.from_.return_value = bucket

        with patch("app.routers.document.get_supabase", return_value=mock_supabase):
            response = client.delete(
                "/api/documents/doc-001",
                params={"organization_id": FAKE_ORG_ID},
            )

        assert response.status_code == 200
        assert ("id", "doc-001") in [
            call.args for call in delete_query.eq.call_args_list
        ]
        assert ("organization_id", FAKE_ORG_ID) in [
            call.args for call in delete_query.eq.call_args_list
        ]
        bucket.remove.assert_awaited_once_with(
            [f"{FAKE_ORG_ID}/doc-001.pdf"]
        )


class TestDocumentPreview:
    def test_preview_response_includes_mime_type(self):
        mock_supabase = MagicMock()
        select_result = MagicMock()
        select_result.data = {
            "id": "doc-001",
            "name": "receipt.png",
            "file_path": "org-001/doc-001.png",
            "mime_type": "image/png",
        }
        mock_supabase.table.return_value.select.return_value.eq.return_value.eq.return_value.single.return_value.execute = AsyncMock(
            return_value=select_result
        )
        mock_supabase.storage.from_.return_value.create_signed_url = AsyncMock(
            return_value={"signedURL": "https://storage.example/receipt.png"}
        )

        with patch("app.routers.document.get_supabase", return_value=mock_supabase):
            response = client.get(
                "/api/documents/doc-001/preview",
                params={"organization_id": FAKE_ORG_ID},
            )

        assert response.status_code == 200
        assert response.json() == {
            "url": "https://storage.example/receipt.png",
            "filename": "receipt.png",
            "mime_type": "image/png",
        }
