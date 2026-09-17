"""P3 API/worker process-boundary and rollback-mode contracts."""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from app import main as main_module
from app.core.config import Settings
from app.routers import document as document_router
from app.services.document_ingestion import (
    DocumentIngestionJob,
    _complete_document_job,
    _run_claimed_job_with_heartbeat,
)


ROOT = Path(__file__).resolve().parents[2]


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "supabase_url": "http://localhost:54321",
        "supabase_service_role_key": "test-service-role-key",
        "supabase_jwt_secret": "test-jwt-secret",
    }
    values.update(overrides)
    return Settings(**values)


@pytest.mark.asyncio
async def test_external_api_lifespan_owns_no_ingestion_consumer_or_parser():
    service = MagicMock()
    service.start = AsyncMock()
    service.stop = AsyncMock()

    with (
        patch.object(
            main_module,
            "get_settings",
            return_value=SimpleNamespace(document_ingestion_runtime="external"),
        ),
        patch.object(
            main_module,
            "_validate_startup_config",
            new_callable=AsyncMock,
        ),
        patch.object(main_module, "init_supabase", new_callable=AsyncMock),
        patch.object(main_module, "close_supabase", new_callable=AsyncMock),
        patch.object(
            main_module,
            "_warmup_ollama",
            new_callable=AsyncMock,
        ) as planner_warmup,
        patch.object(main_module, "_warmup_models", new_callable=AsyncMock),
        patch(
            "app.services.document_ingestion.get_document_ingestion_service",
            return_value=service,
        ) as service_getter,
        patch(
            "app.services.docling_parser._build_document_converter"
        ) as parser_builder,
    ):
        async with main_module.lifespan(main_module.app):
            pass

    service_getter.assert_not_called()
    service.start.assert_not_awaited()
    service.stop.assert_not_awaited()
    parser_builder.assert_not_called()
    planner_warmup.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_embedded_runtime_remains_an_explicit_rollback_path():
    service = MagicMock()
    service.start = AsyncMock()
    service.stop = AsyncMock()

    with (
        patch.object(
            main_module,
            "get_settings",
            return_value=SimpleNamespace(document_ingestion_runtime="embedded"),
        ),
        patch.object(
            main_module,
            "_validate_startup_config",
            new_callable=AsyncMock,
        ),
        patch.object(main_module, "init_supabase", new_callable=AsyncMock),
        patch.object(main_module, "close_supabase", new_callable=AsyncMock),
        patch.object(
            main_module,
            "_warmup_ollama",
            new_callable=AsyncMock,
        ) as planner_warmup,
        patch.object(main_module, "_warmup_models", new_callable=AsyncMock),
        patch(
            "app.services.document_ingestion.get_document_ingestion_service",
            return_value=service,
        ) as service_getter,
    ):
        async with main_module.lifespan(main_module.app):
            pass

    service_getter.assert_called_once_with()
    service.start.assert_awaited_once_with()
    service.stop.assert_awaited_once_with()
    planner_warmup.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_planner_warmup_uses_planner_model_and_cold_start_budget():
    response = MagicMock()
    response.raise_for_status = MagicMock()
    client = AsyncMock()
    client.post.return_value = response
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    settings = SimpleNamespace(
        query_transform_model="planner-model",
        llm_model="answer-model",
        query_transform_timeout_seconds=12.0,
        ollama_base_url="http://ollama",
    )

    with (
        patch.object(main_module, "get_settings", return_value=settings),
        patch.object(main_module.httpx, "AsyncClient", return_value=client) as factory,
    ):
        ready = await main_module._warmup_ollama()

    assert ready is True
    factory.assert_called_once_with(timeout=30.0)
    payload = client.post.await_args.kwargs["json"]
    assert client.post.await_args.args == ("http://ollama/api/chat",)
    assert payload["model"] == "planner-model"
    assert payload["think"] is False
    assert payload["keep_alive"] == "4h"
    response.raise_for_status.assert_called_once_with()


def test_worker_poll_configuration_rejects_an_inverted_range():
    with pytest.raises(ValidationError, match="POLL_MIN_SECONDS"):
        _settings(
            document_worker_poll_min_seconds=5,
            document_worker_poll_max_seconds=1,
        )


def test_upload_retry_and_delete_have_no_process_local_queue_calls():
    route_sources = "\n".join(
        inspect.getsource(route)
        for route in (
            document_router.upload_document,
            document_router.retry_document_processing,
            document_router.delete_document,
        )
    )

    assert "get_document_ingestion_service" not in route_sources
    assert ".enqueue(" not in route_sources
    assert ".cancel(" not in route_sources
    assert '"queued_at"' in inspect.getsource(document_router.upload_document)
    retry_source = inspect.getsource(document_router.retry_document_processing)
    assert "retry_document_ingestion_with_admission" in retry_source
    assert "queued_at=queued_at" in retry_source


def test_compose_runs_api_and_worker_as_separate_commands():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert "ingestion-worker:" in compose
    assert 'command: ["python", "-m", "app.ingestion_worker"]' in compose
    assert "DOCUMENT_INGESTION_RUNTIME=${DOCUMENT_INGESTION_RUNTIME:-external}" in compose
    assert "DOCUMENT_INGESTION_RUNTIME=external" in compose
    assert "healthcheck:\n      disable: true" in compose


@pytest.mark.asyncio
async def test_standalone_entrypoint_rejects_accidental_embedded_mode():
    from app import ingestion_worker

    with (
        patch.object(
            ingestion_worker,
            "get_settings",
            return_value=SimpleNamespace(document_ingestion_runtime="embedded"),
        ),
        patch.object(
            ingestion_worker,
            "init_supabase",
            new_callable=AsyncMock,
        ) as initialize,
    ):
        with pytest.raises(RuntimeError, match="requires.*external"):
            await ingestion_worker._run()

    initialize.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_during_processing_blocks_publication_and_stops_heavy_work():
    class SharedDatabase:
        def __init__(self) -> None:
            self.document_exists = True
            self.active_run: str | None = "previous-active-run"
            self.staged_runs = {"replacement-run"}
            self.storage = SimpleNamespace(
                from_=lambda _bucket: SimpleNamespace(
                    remove=AsyncMock(return_value={})
                )
            )

        def table(self, _table_name: str):
            database = self

            class Query:
                operation = ""

                def select(self, _columns: str):
                    self.operation = "select"
                    return self

                def delete(self):
                    self.operation = "delete"
                    return self

                def eq(self, _column: str, _value: object):
                    return self

                def single(self):
                    return self

                async def execute(self):
                    if self.operation == "select":
                        return SimpleNamespace(
                            data=(
                                {
                                    "id": "document-1",
                                    "file_path": "organization-1/document-1.pdf",
                                }
                                if database.document_exists
                                else None
                            )
                        )
                    database.document_exists = False
                    database.active_run = None
                    database.staged_runs.clear()
                    return SimpleNamespace(data=[])

            return Query()

        def rpc(self, name: str, _params: dict):
            database = self

            class Rpc:
                async def execute(self):
                    if name == "heartbeat_document_ingestion":
                        data = (
                            [{"lease_expires_at": "2099-01-01T00:00:00Z"}]
                            if database.document_exists
                            else []
                        )
                        return SimpleNamespace(data=data)
                    if name == "complete_document_ingestion":
                        return SimpleNamespace(
                            data=(
                                [{"active_ingestion_run_id": "replacement-run"}]
                                if database.document_exists
                                else []
                            )
                        )
                    raise AssertionError(f"Unexpected RPC: {name}")

            return Rpc()

    database = SharedDatabase()
    processing_started = asyncio.Event()
    processing_cancelled = asyncio.Event()

    async def slow_heavy_processing(*_args, **_kwargs) -> None:
        processing_started.set()
        try:
            await asyncio.Future()
        finally:
            processing_cancelled.set()

    claimed_job = DocumentIngestionJob(
        "document-1",
        "organization-1",
        claim_owner="00000000-0000-0000-0000-000000000001",
        ingestion_run_id="replacement-run",
    )
    worker_settings = SimpleNamespace(
        document_ingestion_lease_seconds=60,
        document_ingestion_heartbeat_seconds=0.01,
    )

    with (
        patch(
            "app.services.document_ingestion.process_document_job",
            side_effect=slow_heavy_processing,
        ),
        patch.object(document_router, "get_supabase", return_value=database),
        patch.object(
            document_router,
            "verify_organization",
            new_callable=AsyncMock,
        ),
        patch.object(
            document_router,
            "verify_org_admin",
            new_callable=AsyncMock,
        ),
    ):
        worker_task = asyncio.create_task(
            _run_claimed_job_with_heartbeat(
                database,
                claimed_job,
                settings=worker_settings,  # type: ignore[arg-type]
                is_cancelled=lambda: False,
            )
        )
        await asyncio.wait_for(processing_started.wait(), timeout=1)
        deletion_started = perf_counter()
        await document_router.delete_document(
            "document-1",
            "organization-1",
            SimpleNamespace(id="user-1"),  # type: ignore[arg-type]
        )
        await asyncio.wait_for(processing_cancelled.wait(), timeout=0.2)
        await asyncio.wait_for(worker_task, timeout=0.2)
        cancellation_latency = perf_counter() - deletion_started

    stale_completion = await _complete_document_job(
        database,
        claimed_job,
        parent_count=1,
        child_count=1,
        metadata={},
    )

    assert cancellation_latency < 0.2
    assert stale_completion is False
    assert database.document_exists is False
    assert database.active_run is None
    assert database.staged_runs == set()
