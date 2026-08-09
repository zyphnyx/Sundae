"""Lifecycle and bounded-concurrency tests for the standalone worker."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Callable

import pytest

from app.core.config import Settings
from app.services.database_ingestion_worker import (
    DatabaseIngestionWorker,
    resolve_document_worker_concurrency,
)
from app.services.document_ingestion import DocumentIngestionJob
from app.services.document_ingestion import claim_next_document_job


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "supabase_url": "http://localhost:54321",
        "supabase_service_role_key": "test-service-role-key",
        "supabase_jwt_secret": "test-jwt-secret",
        "document_ingestion_runtime": "external",
        "document_ingestion_lease_seconds": 60,
        "document_ingestion_heartbeat_seconds": 5,
        "document_worker_poll_min_seconds": 0.01,
        "document_worker_poll_max_seconds": 0.04,
        "document_worker_heartbeat_seconds": 0.01,
        "document_worker_shutdown_grace_seconds": 0.05,
    }
    values.update(overrides)
    return Settings(**values)


class FakeRegistryQuery:
    def __init__(self, client: "FakeRegistryClient", table_name: str) -> None:
        self.client = client
        self.table_name = table_name
        self.payload: dict | None = None
        self.conflict: str | None = None

    def upsert(
        self,
        payload: dict,
        *,
        on_conflict: str | None = None,
    ) -> "FakeRegistryQuery":
        self.payload = dict(payload)
        self.conflict = on_conflict
        return self

    async def execute(self) -> SimpleNamespace:
        self.client.registry_writes.append(
            {
                "table": self.table_name,
                "payload": self.payload,
                "on_conflict": self.conflict,
            }
        )
        return SimpleNamespace(data=[self.payload])


class FakeRegistryClient:
    def __init__(self) -> None:
        self.registry_writes: list[dict] = []

    def table(self, table_name: str) -> FakeRegistryQuery:
        assert table_name == "ingestion_workers"
        return FakeRegistryQuery(self, table_name)


async def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 1.0,
) -> None:
    async def spin() -> None:
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(spin(), timeout=timeout)


def _claimed_job(number: int, worker_id: str) -> DocumentIngestionJob:
    return DocumentIngestionJob(
        document_id=f"document-{number}",
        organization_id="organization-1",
        claim_owner=worker_id,
        ingestion_run_id=f"00000000-0000-0000-0000-{number:012d}",
        ingestion_attempt=1,
    )


def test_default_concurrency_is_explicit_and_resource_aware():
    assert resolve_document_worker_concurrency(
        _settings(docling_device="cuda", docling_num_threads=8),
        cpu_count=64,
    ) == 1
    assert resolve_document_worker_concurrency(
        _settings(docling_device="cpu", docling_num_threads=4),
        cpu_count=8,
    ) == 2
    assert resolve_document_worker_concurrency(
        _settings(docling_device="cpu", docling_num_threads=4),
        cpu_count=64,
    ) == 4
    assert resolve_document_worker_concurrency(
        _settings(document_worker_concurrency=3),
        cpu_count=1,
    ) == 3


@pytest.mark.asyncio
async def test_claim_next_wrapper_preserves_worker_and_run_scope():
    calls: list[tuple[str, dict]] = []

    class RpcClient:
        def rpc(self, name: str, params: dict):
            calls.append((name, params))

            class Query:
                async def execute(self):
                    return SimpleNamespace(
                        data=[
                            {
                                "document_id": "document-1",
                                "organization_id": "organization-1",
                                "ingestion_run_id": (
                                    "00000000-0000-0000-0000-000000000099"
                                ),
                                "attempt_count": 2,
                            }
                        ]
                    )

            return Query()

    job = await claim_next_document_job(
        RpcClient(),
        worker_id="00000000-0000-0000-0000-000000000001",
        lease_seconds=60,
        max_crash_attempts=3,
    )

    assert job is not None
    assert job.document_id == "document-1"
    assert job.organization_id == "organization-1"
    assert job.claim_owner == "00000000-0000-0000-0000-000000000001"
    assert job.ingestion_attempt == 2
    assert calls == [
        (
            "claim_next_document_ingestion",
            {
                "p_worker_id": "00000000-0000-0000-0000-000000000001",
                "p_lease_seconds": 60,
                "p_max_crash_attempts": 3,
            },
        )
    ]


@pytest.mark.asyncio
async def test_worker_never_claims_past_whole_job_concurrency():
    client = FakeRegistryClient()
    release = asyncio.Event()
    all_finished = asyncio.Event()
    claim_calls = 0
    next_job = 0
    active = 0
    max_active = 0
    finished = 0

    async def claim_next(_client, *, worker_id: str, **_kwargs):
        nonlocal claim_calls, next_job
        claim_calls += 1
        if next_job >= 3:
            return None
        next_job += 1
        return _claimed_job(next_job, worker_id)

    class BlockingRunner:
        async def run(self, _job: DocumentIngestionJob) -> None:
            nonlocal active, max_active, finished
            active += 1
            max_active = max(max_active, active)
            try:
                await release.wait()
            finally:
                active -= 1
                finished += 1
                if finished == 3:
                    all_finished.set()

    worker = DatabaseIngestionWorker(
        client,
        _settings(document_worker_concurrency=2),
        worker_id="00000000-0000-0000-0000-000000000001",
        job_runner=BlockingRunner(),  # type: ignore[arg-type]
        claim_next=claim_next,
        jitter=lambda: 0.0,
    )
    await worker.start()
    await _wait_until(lambda: active == 2)
    await asyncio.sleep(0.03)

    assert claim_calls == 2
    assert max_active == 2

    release.set()
    await asyncio.wait_for(all_finished.wait(), timeout=1)
    worker.request_stop()
    await worker.stop()

    assert max_active == 2
    assert finished == 3


@pytest.mark.asyncio
async def test_two_workers_obey_one_atomic_claim_result():
    claimed = False
    claim_lock = asyncio.Lock()
    started: list[str] = []
    release = asyncio.Event()

    async def atomic_claim(_client, *, worker_id: str, **_kwargs):
        nonlocal claimed
        async with claim_lock:
            if claimed:
                return None
            claimed = True
            return _claimed_job(1, worker_id)

    class RecordingRunner:
        async def run(self, job: DocumentIngestionJob) -> None:
            started.append(job.claim_owner or "")
            await release.wait()

    settings = _settings(document_worker_concurrency=1)
    workers = [
        DatabaseIngestionWorker(
            FakeRegistryClient(),
            settings,
            worker_id=f"00000000-0000-0000-0000-00000000000{number}",
            job_runner=RecordingRunner(),  # type: ignore[arg-type]
            claim_next=atomic_claim,
            jitter=lambda: 0.0,
        )
        for number in (1, 2)
    ]
    await asyncio.gather(*(worker.start() for worker in workers))
    await _wait_until(lambda: len(started) == 1)

    assert len(started) == 1

    release.set()
    for worker in workers:
        worker.request_stop()
    await asyncio.gather(*(worker.stop() for worker in workers))


@pytest.mark.asyncio
async def test_graceful_shutdown_stops_claims_and_cancels_after_grace():
    client = FakeRegistryClient()
    started = asyncio.Event()
    cancelled = asyncio.Event()
    claim_calls = 0

    async def claim_next(_client, *, worker_id: str, **_kwargs):
        nonlocal claim_calls
        claim_calls += 1
        if claim_calls == 1:
            return _claimed_job(1, worker_id)
        return None

    class SlowRunner:
        async def run(self, _job: DocumentIngestionJob) -> None:
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    worker = DatabaseIngestionWorker(
        client,
        _settings(
            document_worker_concurrency=1,
            document_worker_shutdown_grace_seconds=0.01,
        ),
        worker_id="00000000-0000-0000-0000-000000000001",
        job_runner=SlowRunner(),  # type: ignore[arg-type]
        claim_next=claim_next,
        jitter=lambda: 0.0,
    )
    await worker.start()
    await asyncio.wait_for(started.wait(), timeout=1)
    await worker.stop()

    assert claim_calls == 1
    assert cancelled.is_set()
    assert client.registry_writes[-1]["payload"]["status"] == "stopped"
    assert client.registry_writes[-1]["payload"]["active_jobs"] == 0


@pytest.mark.asyncio
async def test_shutdown_cancels_a_stuck_claim_after_bounded_wait():
    client = FakeRegistryClient()
    claim_started = asyncio.Event()
    claim_cancelled = asyncio.Event()

    async def stuck_claim(_client, **_kwargs):
        claim_started.set()
        try:
            await asyncio.Future()
        finally:
            claim_cancelled.set()

    worker = DatabaseIngestionWorker(
        client,
        _settings(
            document_worker_poll_min_seconds=0.01,
            document_worker_poll_max_seconds=0.01,
        ),
        worker_id="00000000-0000-0000-0000-000000000001",
        claim_next=stuck_claim,
    )
    await worker.start()
    await asyncio.wait_for(claim_started.wait(), timeout=1)
    await asyncio.wait_for(worker.stop(), timeout=0.3)

    assert claim_cancelled.is_set()
    assert client.registry_writes[-1]["payload"]["status"] == "stopped"


@pytest.mark.asyncio
async def test_empty_queue_uses_bounded_backoff_instead_of_busy_looping():
    client = FakeRegistryClient()
    claim_calls = 0

    async def no_job(_client, **_kwargs):
        nonlocal claim_calls
        claim_calls += 1
        return None

    worker = DatabaseIngestionWorker(
        client,
        _settings(
            document_worker_concurrency=1,
            document_worker_poll_min_seconds=0.02,
            document_worker_poll_max_seconds=0.04,
        ),
        worker_id="00000000-0000-0000-0000-000000000001",
        claim_next=no_job,
        jitter=lambda: 0.0,
    )
    await worker.start()
    await asyncio.sleep(0.075)
    await worker.stop()

    assert 2 <= claim_calls <= 4


@pytest.mark.asyncio
async def test_registry_heartbeat_stops_with_process_lifecycle():
    client = FakeRegistryClient()

    async def no_job(_client, **_kwargs):
        return None

    worker = DatabaseIngestionWorker(
        client,
        _settings(document_worker_heartbeat_seconds=0.01),
        worker_id="00000000-0000-0000-0000-000000000001",
        claim_next=no_job,
        jitter=lambda: 0.0,
    )
    await worker.start()
    await _wait_until(lambda: len(client.registry_writes) >= 2)
    await worker.stop()
    writes_after_stop = len(client.registry_writes)
    await asyncio.sleep(0.03)

    assert len(client.registry_writes) == writes_after_stop
    assert client.registry_writes[0]["on_conflict"] == "worker_id"
    assert client.registry_writes[-1]["payload"]["status"] == "stopped"
