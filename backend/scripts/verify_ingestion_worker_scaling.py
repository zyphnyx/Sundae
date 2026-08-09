"""Deterministic local PR6 scaling check for the production worker scheduler.

This harness uses the real ``DatabaseIngestionWorker`` polling/concurrency code
with an in-memory atomic claim stub and synthetic jobs. It performs no network
or database access and does not exercise parser, OCR, or retrieval behavior.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any

from app.core.config import Settings
from app.services.database_ingestion_worker import DatabaseIngestionWorker
from app.services.document_ingestion import DocumentIngestionJob


@dataclass(frozen=True, slots=True)
class ScalingResult:
    workers: int
    jobs: int
    elapsed_seconds: float
    max_global_active: int
    max_per_worker_active: int
    duplicate_starts: int
    duplicate_completions: int


class _RegistryQuery:
    def __init__(self, client: "_RegistryClient") -> None:
        self._client = client
        self._payload: dict[str, Any] = {}

    def upsert(
        self,
        payload: dict[str, Any],
        *,
        on_conflict: str | None = None,
    ) -> "_RegistryQuery":
        assert on_conflict == "worker_id"
        self._payload = dict(payload)
        return self

    async def execute(self) -> SimpleNamespace:
        self._client.writes.append(self._payload)
        return SimpleNamespace(data=[self._payload])


class _RegistryClient:
    def __init__(self) -> None:
        self.writes: list[dict[str, Any]] = []

    def table(self, table_name: str) -> _RegistryQuery:
        assert table_name == "ingestion_workers"
        return _RegistryQuery(self)


def _settings() -> Settings:
    return Settings(
        supabase_url="http://localhost:54321",
        supabase_service_role_key="local-scaling-harness",
        supabase_jwt_secret="local-scaling-harness",
        document_ingestion_runtime="external",
        document_worker_concurrency=1,
        document_ingestion_lease_seconds=60,
        document_ingestion_heartbeat_seconds=5,
        document_worker_poll_min_seconds=0.001,
        document_worker_poll_max_seconds=0.005,
        document_worker_heartbeat_seconds=0.01,
        document_worker_shutdown_grace_seconds=1.0,
    )


def _job(number: int, worker_id: str) -> DocumentIngestionJob:
    return DocumentIngestionJob(
        document_id=f"synthetic-document-{number:03d}",
        organization_id="synthetic-organization",
        claim_owner=worker_id,
        ingestion_run_id=f"60000000-0000-0000-0000-{number:012d}",
        ingestion_attempt=1,
    )


async def run_scenario(
    worker_count: int,
    *,
    job_count: int = 12,
    job_seconds: float = 0.05,
) -> ScalingResult:
    if worker_count < 1 or job_count < 1 or job_seconds <= 0:
        raise ValueError("worker_count, job_count, and job_seconds must be positive")

    pending = deque(range(1, job_count + 1))
    claim_lock = asyncio.Lock()
    completed_event = asyncio.Event()
    starts: Counter[str] = Counter()
    completions: Counter[str] = Counter()
    active_by_worker: Counter[str] = Counter()
    global_active = 0
    max_global_active = 0
    max_per_worker_active = 0

    async def claim_next(
        _client: Any,
        *,
        worker_id: str,
        **_kwargs: Any,
    ) -> DocumentIngestionJob | None:
        async with claim_lock:
            if not pending:
                return None
            return _job(pending.popleft(), worker_id)

    class SyntheticRunner:
        async def run(self, job: DocumentIngestionJob) -> None:
            nonlocal global_active, max_global_active, max_per_worker_active
            document_id = job.document_id
            worker_id = job.claim_owner or "missing-worker"
            starts[document_id] += 1
            global_active += 1
            active_by_worker[worker_id] += 1
            max_global_active = max(max_global_active, global_active)
            max_per_worker_active = max(
                max_per_worker_active,
                active_by_worker[worker_id],
            )
            try:
                await asyncio.sleep(job_seconds)
                completions[document_id] += 1
                if sum(completions.values()) == job_count:
                    completed_event.set()
            finally:
                active_by_worker[worker_id] -= 1
                global_active -= 1

    workers = [
        DatabaseIngestionWorker(
            _RegistryClient(),
            _settings(),
            worker_id=f"70000000-0000-0000-0000-{index:012d}",
            instance_name=f"scaling-worker-{index}",
            job_runner=SyntheticRunner(),  # type: ignore[arg-type]
            claim_next=claim_next,
            jitter=lambda: 0.0,
        )
        for index in range(1, worker_count + 1)
    ]

    started_at = time.perf_counter()
    await asyncio.gather(*(worker.start() for worker in workers))
    try:
        await asyncio.wait_for(
            completed_event.wait(),
            timeout=max(5.0, job_count * job_seconds * 3),
        )
    finally:
        for worker in workers:
            worker.request_stop()
        await asyncio.gather(*(worker.stop() for worker in workers))
    elapsed = time.perf_counter() - started_at

    expected_ids = {f"synthetic-document-{index:03d}" for index in range(1, job_count + 1)}
    assert set(starts) == expected_ids
    assert set(completions) == expected_ids
    assert all(count == 1 for count in starts.values())
    assert all(count == 1 for count in completions.values())
    assert max_per_worker_active <= 1
    assert max_global_active <= worker_count

    return ScalingResult(
        workers=worker_count,
        jobs=job_count,
        elapsed_seconds=round(elapsed, 4),
        max_global_active=max_global_active,
        max_per_worker_active=max_per_worker_active,
        duplicate_starts=sum(count - 1 for count in starts.values()),
        duplicate_completions=sum(count - 1 for count in completions.values()),
    )


async def _main() -> int:
    one_worker = await run_scenario(1)
    two_workers = await run_scenario(2)
    speedup = one_worker.elapsed_seconds / two_workers.elapsed_seconds

    assert two_workers.elapsed_seconds < one_worker.elapsed_seconds * 0.75
    assert speedup >= 1.5
    print(
        json.dumps(
            {
                "one_worker": asdict(one_worker),
                "two_workers": asdict(two_workers),
                "speedup": round(speedup, 3),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
