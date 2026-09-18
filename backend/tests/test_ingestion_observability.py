"""PR5 service and API contracts for ingestion queue visibility and ETA."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.auth import CurrentUser, require_org_admin
from app.core.config import Settings
from app.main import app
from app.routers.document import _with_processing_observability
from app.services.ingestion_observability import (
    DocumentIngestionEstimate,
    IngestionObservabilityProtocolError,
    get_document_ingestion_estimates,
    get_ingestion_overview,
)


ORG_ID = "org-observability"
USER = CurrentUser(
    id="user-observability",
    email="admin@example.test",
    role="user",
    is_approved=True,
    organization_id=ORG_ID,
    first_name="Queue",
    last_name="Admin",
    active_org_id=ORG_ID,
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


def _rpc_client(data: object) -> MagicMock:
    client = MagicMock()
    query = MagicMock()
    query.execute = AsyncMock(return_value=SimpleNamespace(data=data))
    client.rpc.return_value = query
    return client


def _overview_row() -> dict[str, object]:
    return {
        "queued_count": 3,
        "active_count": 2,
        "error_count": 1,
        "retryable_error_count": 1,
        "stalled_count": 1,
        "oldest_queued_age_seconds": 45,
        "global_queue_depth": 8,
        "organization_queue_depth": 5,
        "healthy_worker_count": 2,
        "stale_worker_count": 1,
        "total_concurrency": 4,
        "active_jobs": 2,
        "available_capacity": 2,
        "successful_sample_count": 20,
        "p50_processing_seconds": 60,
        "p95_processing_seconds": 180,
        "throughput_last_hour": 12,
        "no_healthy_worker": False,
    }


def test_eta_config_defaults_and_history_guard_are_explicit():
    settings = _settings()

    assert settings.ingestion_eta_min_samples == 5
    assert settings.ingestion_eta_history_limit == 200
    with pytest.raises(ValidationError, match="INGESTION_ETA_MIN_SAMPLES"):
        _settings(
            ingestion_eta_min_samples=20,
            ingestion_eta_history_limit=10,
        )


@pytest.mark.asyncio
async def test_estimate_service_is_tenant_scoped_bounded_and_typed():
    client = _rpc_client(
        [
            {
                "document_id": "doc-1",
                "queue_position": 2,
                "estimated_start_at": "2026-08-10T00:01:00+00:00",
                "estimated_finish_at": "2026-08-10T00:03:00+00:00",
                "eta_seconds": 180,
                "healthy_worker_count": 2,
                "available_capacity": 1,
                "retryable": False,
                "eta_sample_count": 15,
                "eta_basis": "profile_p75",
            },
            {
                "document_id": "doc-2",
                "queue_position": None,
                "estimated_start_at": None,
                "estimated_finish_at": None,
                "eta_seconds": None,
                "healthy_worker_count": 2,
                "available_capacity": 1,
                "retryable": True,
                "eta_sample_count": 0,
                "eta_basis": None,
            },
        ]
    )
    settings = _settings(
        ingestion_no_worker_grace_seconds=90,
        ingestion_eta_min_samples=7,
        ingestion_eta_history_limit=300,
    )

    result = await get_document_ingestion_estimates(
        client,
        organization_id=ORG_ID,
        document_ids=["doc-1", "doc-1", "doc-2"],
        settings=settings,
    )

    assert result["doc-1"].eta_seconds == 180
    assert result["doc-2"].retryable is True
    assert result["doc-2"].eta_seconds is None
    client.rpc.assert_called_once_with(
        "get_document_ingestion_estimates",
        {
            "p_organization_id": ORG_ID,
            "p_document_ids": ["doc-1", "doc-2"],
            "p_worker_grace_seconds": 90,
            "p_min_samples": 7,
            "p_history_limit": 300,
        },
    )

    with pytest.raises(ValueError, match="At most 100"):
        await get_document_ingestion_estimates(
            client,
            organization_id=ORG_ID,
            document_ids=[f"doc-{index}" for index in range(101)],
            settings=settings,
        )


@pytest.mark.asyncio
async def test_estimate_service_rejects_malformed_rpc_rows():
    client = _rpc_client([{"document_id": "doc-1"}])

    with pytest.raises(IngestionObservabilityProtocolError, match="invalid row"):
        await get_document_ingestion_estimates(
            client,
            organization_id=ORG_ID,
            document_ids=["doc-1"],
            settings=_settings(),
        )


@pytest.mark.asyncio
async def test_embedded_estimate_does_not_report_missing_external_worker():
    client = _rpc_client(
        [
            {
                "document_id": "doc-embedded",
                "queue_position": 1,
                "estimated_start_at": None,
                "estimated_finish_at": None,
                "eta_seconds": None,
                "healthy_worker_count": 0,
                "available_capacity": 0,
                "retryable": False,
                "eta_sample_count": 0,
                "eta_basis": "no_healthy_worker",
            }
        ]
    )

    result = await get_document_ingestion_estimates(
        client,
        organization_id=ORG_ID,
        document_ids=["doc-embedded"],
        settings=_settings(document_ingestion_runtime="embedded"),
    )

    assert result["doc-embedded"].healthy_worker_count == 1
    assert result["doc-embedded"].eta_basis == "embedded_runtime"


@pytest.mark.asyncio
async def test_overview_service_merges_operational_limits_without_content():
    client = _rpc_client([_overview_row()])
    settings = _settings(
        ingestion_global_queue_soft_limit=7,
        ingestion_global_queue_hard_limit=100,
        ingestion_org_queue_hard_limit=20,
    )

    overview = await get_ingestion_overview(
        client,
        organization_id=ORG_ID,
        settings=settings,
    )

    assert overview.queued_count == 3
    assert overview.available_capacity == 2
    assert overview.p95_processing_seconds == 180
    assert overview.global_soft_limit == 7
    assert overview.soft_limit_exceeded is True
    client.rpc.assert_called_once_with(
        "get_document_ingestion_overview",
        {
            "p_organization_id": ORG_ID,
            "p_worker_grace_seconds": 120,
            "p_history_limit": 200,
        },
    )


@pytest.mark.asyncio
async def test_embedded_overview_reports_effective_runtime_capacity():
    row = _overview_row()
    row.update(
        {
            "queued_count": 0,
            "active_count": 1,
            "healthy_worker_count": 0,
            "total_concurrency": 0,
            "active_jobs": 0,
            "available_capacity": 0,
            "no_healthy_worker": True,
        }
    )

    overview = await get_ingestion_overview(
        _rpc_client([row]),
        organization_id=ORG_ID,
        settings=_settings(document_ingestion_runtime="embedded"),
    )

    assert overview.healthy_worker_count == 1
    assert overview.total_concurrency == 1
    assert overview.active_jobs == 1
    assert overview.available_capacity == 0
    assert overview.no_healthy_worker is False


def test_processing_response_merges_estimate_and_keeps_fallback_nullable():
    future = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    row = {
        "id": "doc-1",
        "status": "pending",
        "file_path": f"{ORG_ID}/doc-1.pdf",
        "ingestion_lease_expires_at": future,
        "ingestion_last_heartbeat_at": None,
    }
    estimate = DocumentIngestionEstimate(
        document_id="doc-1",
        queue_position=4,
        estimated_start_at="2026-08-10T00:01:00+00:00",
        estimated_finish_at="2026-08-10T00:03:00+00:00",
        eta_seconds=180,
        healthy_worker_count=2,
        available_capacity=1,
        retryable=False,
        eta_sample_count=12,
        eta_basis="format_size_p75",
    )

    enriched = _with_processing_observability(row, estimate)
    fallback = _with_processing_observability(
        {"id": "doc-2", "status": "error", "file_path": "original.pdf"}
    )

    assert enriched["queue_position"] == 4
    assert enriched["eta_seconds"] == 180
    assert enriched["eta_basis"] == "format_size_p75"
    assert "ingestion_lease_expires_at" not in enriched
    assert fallback["eta_seconds"] is None
    assert fallback["retryable"] is True


def test_ingestion_overview_route_declares_org_admin_dependency():
    route = next(
        route
        for route in app.routes
        if isinstance(route, APIRoute)
        and route.path == "/api/documents/ingestion/overview"
    )

    assert any(
        dependency.call is require_org_admin
        for dependency in route.dependant.dependencies
    )


async def _override_admin() -> CurrentUser:
    return USER


@pytest.fixture
def overview_client():
    previous = app.dependency_overrides.get(require_org_admin)
    app.dependency_overrides[require_org_admin] = _override_admin
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        if previous is None:
            app.dependency_overrides.pop(require_org_admin, None)
        else:
            app.dependency_overrides[require_org_admin] = previous


def test_ingestion_overview_endpoint_is_tenant_scoped(
    overview_client: TestClient,
):
    supabase = _rpc_client([_overview_row()])
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch("app.routers.document.get_settings", return_value=_settings()),
        patch(
            "app.routers.document.verify_organization",
            new_callable=AsyncMock,
        ) as verify_org,
        patch(
            "app.routers.document.verify_org_admin",
            new_callable=AsyncMock,
        ) as verify_admin,
    ):
        response = overview_client.get(
            "/api/documents/ingestion/overview",
            params={"organization_id": ORG_ID},
        )

    assert response.status_code == 200
    assert response.json()["organization_queue_depth"] == 5
    assert "document_id" not in response.json()
    verify_org.assert_awaited_once_with(USER, ORG_ID)
    verify_admin.assert_awaited_once_with(USER, ORG_ID)
    assert supabase.rpc.call_args.args[1]["p_organization_id"] == ORG_ID


def test_ingestion_overview_endpoint_returns_503_for_rpc_failure(
    overview_client: TestClient,
):
    supabase = MagicMock()
    query = MagicMock()
    query.execute = AsyncMock(side_effect=RuntimeError("database unavailable"))
    supabase.rpc.return_value = query
    with (
        patch("app.routers.document.get_supabase", return_value=supabase),
        patch("app.routers.document.get_settings", return_value=_settings()),
        patch(
            "app.routers.document.verify_organization",
            new_callable=AsyncMock,
        ),
        patch(
            "app.routers.document.verify_org_admin",
            new_callable=AsyncMock,
        ),
    ):
        response = overview_client.get(
            "/api/documents/ingestion/overview",
            params={"organization_id": ORG_ID},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Document ingestion overview is temporarily unavailable."
    )
