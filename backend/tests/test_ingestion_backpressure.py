"""PR4 API/config contracts for PostgreSQL-backed ingestion backpressure."""

from __future__ import annotations

import io
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.auth import CurrentUser, require_org_admin
from app.core.config import Settings
from app.main import app


ORG_A = "org-a"
ORG_B = "org-b"
USER = CurrentUser(
    id="user-001",
    email="admin@example.test",
    role="user",
    is_approved=True,
    organization_id=ORG_A,
    first_name="Queue",
    last_name="Admin",
    active_org_id=ORG_A,
)


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "supabase_url": "http://localhost:54321",
        "supabase_service_role_key": "test-service-role-key",
        "supabase_jwt_secret": "test-jwt-secret",
        "document_parser_mode": "docling",
        "document_ingestion_runtime": "external",
    }
    values.update(overrides)
    return Settings(**values)


def _decision(
    *,
    admitted: bool = True,
    reason: str = "ADMITTED",
    global_depth: int = 1,
    org_depth: int = 1,
    soft: bool = False,
    healthy_workers: int = 1,
) -> dict[str, object]:
    return {
        "admitted": admitted,
        "reason": reason,
        "global_queue_depth": global_depth,
        "organization_queue_depth": org_depth,
        "soft_limit_exceeded": soft,
        "healthy_worker_count": healthy_workers,
        "no_healthy_worker": healthy_workers == 0,
    }


def _supabase(*decisions: dict[str, object]) -> MagicMock:
    client = MagicMock()
    responses = [SimpleNamespace(data=[row]) for row in decisions]
    query = MagicMock()
    query.execute = AsyncMock(side_effect=responses)
    client.rpc.return_value = query

    bucket = MagicMock()
    bucket.upload = AsyncMock(return_value={})
    bucket.remove = AsyncMock(return_value={})
    client.storage.from_.return_value = bucket
    return client


async def _override_admin() -> CurrentUser:
    return USER


@pytest.fixture(autouse=True)
def _route_dependencies():
    previous = app.dependency_overrides.get(require_org_admin)
    app.dependency_overrides[require_org_admin] = _override_admin
    with (
        patch("app.routers.document.verify_organization", new_callable=AsyncMock),
        patch("app.routers.document.verify_org_admin", new_callable=AsyncMock),
    ):
        yield
    if previous is None:
        app.dependency_overrides.pop(require_org_admin, None)
    else:
        app.dependency_overrides[require_org_admin] = previous


client = TestClient(app, raise_server_exceptions=False)


def _upload(organization_id: str = ORG_A):
    return client.post(
        "/api/documents/upload",
        files={"file": ("queue.pdf", io.BytesIO(b"%PDF-1.4\n%%EOF"), "application/pdf")},
        data={"organization_id": organization_id},
    )


def test_backpressure_config_defaults_and_retry_policy_are_explicit():
    settings = _settings()

    assert settings.ingestion_global_queue_soft_limit == 50
    assert settings.ingestion_global_queue_hard_limit == 100
    assert settings.ingestion_org_queue_hard_limit == 20
    assert settings.ingestion_no_worker_grace_seconds == 120
    assert settings.ingestion_retry_after_seconds == 30


@pytest.mark.parametrize(
    "overrides, message",
    [
        (
            {
                "ingestion_global_queue_soft_limit": 101,
                "ingestion_global_queue_hard_limit": 100,
            },
            "SOFT_LIMIT",
        ),
        (
            {
                "ingestion_org_queue_hard_limit": 101,
                "ingestion_global_queue_hard_limit": 100,
            },
            "ORG_QUEUE_HARD_LIMIT",
        ),
        ({"ingestion_no_worker_grace_seconds": 0}, "greater than or equal to 1"),
    ],
)
def test_backpressure_config_rejects_invalid_values(overrides, message):
    with pytest.raises(ValidationError, match=message):
        _settings(**overrides)


def test_below_soft_limit_upload_is_accepted_with_unchanged_response():
    supabase = _supabase(_decision(global_depth=49, org_depth=4))
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch("app.routers.document.get_settings", return_value=_settings()),
    ):
        response = _upload()

    assert response.status_code == 202
    assert response.json() == {
        "document_id": response.json()["document_id"],
        "filename": "queue.pdf",
        "total_parent_chunks": 0,
        "total_child_chunks": 0,
        "status": "pending",
        "processing_stage": "queued",
        "progress_percent": 0,
    }
    supabase.storage.from_.return_value.remove.assert_not_awaited()


def test_above_soft_limit_upload_is_accepted_and_warned(caplog):
    supabase = _supabase(
        _decision(global_depth=51, org_depth=4, soft=True),
    )
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch("app.routers.document.get_settings", return_value=_settings()),
        caplog.at_level(logging.WARNING, logger="app.routers.document"),
    ):
        response = _upload()

    assert response.status_code == 202
    assert "ingestion_queue_soft_limit_exceeded" in caplog.text
    supabase.storage.from_.return_value.remove.assert_not_awaited()


@pytest.mark.parametrize(
    "reason, expected_message",
    [
        ("INGESTION_QUEUE_FULL", "document ingestion queue is at capacity"),
        ("INGESTION_ORG_QUEUE_FULL", "organization has reached"),
    ],
)
def test_hard_limit_rejection_is_structured_429_and_removes_upload(
    reason,
    expected_message,
):
    supabase = _supabase(
        _decision(
            admitted=False,
            reason=reason,
            global_depth=100,
            org_depth=20,
        )
    )
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch("app.routers.document.get_settings", return_value=_settings()),
    ):
        response = _upload()

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "30"
    assert response.json()["detail"]["code"] == reason
    assert expected_message in response.json()["detail"]["message"].lower()
    supabase.storage.from_.return_value.remove.assert_awaited_once()
    supabase.table.assert_not_called()


def test_per_org_rejection_does_not_block_another_org():
    supabase = _supabase(
        _decision(
            admitted=False,
            reason="INGESTION_ORG_QUEUE_FULL",
            global_depth=20,
            org_depth=20,
        ),
        _decision(global_depth=21, org_depth=1),
    )
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch("app.routers.document.get_settings", return_value=_settings()),
    ):
        org_a_response = _upload(ORG_A)
        org_b_response = _upload(ORG_B)

    assert org_a_response.status_code == 429
    assert org_a_response.json()["detail"]["code"] == "INGESTION_ORG_QUEUE_FULL"
    assert org_b_response.status_code == 202


def test_storage_cleanup_failure_preserves_original_429(caplog):
    supabase = _supabase(
        _decision(
            admitted=False,
            reason="INGESTION_QUEUE_FULL",
            global_depth=100,
            org_depth=10,
        )
    )
    supabase.storage.from_.return_value.remove.side_effect = RuntimeError(
        "storage cleanup unavailable"
    )
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch("app.routers.document.get_settings", return_value=_settings()),
        caplog.at_level(logging.ERROR, logger="app.routers.document"),
    ):
        response = _upload()

    assert response.status_code == 429
    assert response.json()["detail"]["code"] == "INGESTION_QUEUE_FULL"
    assert "ingestion_rejected_storage_cleanup_failed" in caplog.text
    supabase.table.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    ["INGESTION_QUEUE_FULL", "INGESTION_ORG_QUEUE_FULL"],
)
def test_retry_respects_capacity_and_performs_no_python_side_update(reason):
    supabase = _supabase(
        _decision(
            admitted=False,
            reason=reason,
            global_depth=100,
            org_depth=20,
        )
    )
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch("app.routers.document.get_settings", return_value=_settings()),
    ):
        response = client.post(
            "/api/documents/doc-error/retry",
            params={"organization_id": ORG_A},
        )

    assert response.status_code == 429
    assert response.json()["detail"]["code"] == reason
    assert response.headers["Retry-After"] == "30"
    supabase.table.assert_not_called()
    rpc_name = supabase.rpc.call_args.args[0]
    assert rpc_name == "retry_document_ingestion_with_admission"


def test_no_healthy_worker_is_logged_but_does_not_reject(caplog):
    supabase = _supabase(_decision(healthy_workers=0))
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch("app.routers.document.get_settings", return_value=_settings()),
        caplog.at_level(logging.WARNING, logger="app.routers.document"),
    ):
        response = _upload()

    assert response.status_code == 202
    assert "no_healthy_ingestion_worker" in caplog.text


def test_embedded_rollback_mode_does_not_emit_false_no_worker_warning(caplog):
    supabase = _supabase(_decision(healthy_workers=0))
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch(
            "app.routers.document.get_settings",
            return_value=_settings(document_ingestion_runtime="embedded"),
        ),
        caplog.at_level(logging.WARNING, logger="app.routers.document"),
    ):
        response = _upload()

    assert response.status_code == 202
    assert "no_healthy_ingestion_worker" not in caplog.text
