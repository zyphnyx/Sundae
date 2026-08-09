"""Standalone database-polling runtime for durable document ingestion jobs."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import random
import socket
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from app.core.config import Settings
from app.services.document_ingestion import (
    DocumentIngestionJob,
    DocumentJobRunner,
    claim_next_document_job,
)

logger = logging.getLogger(__name__)

ClaimNext = Callable[..., Awaitable[DocumentIngestionJob | None]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_document_worker_concurrency(
    settings: Settings,
    *,
    cpu_count: int | None = None,
) -> int:
    """Resolve conservative whole-job concurrency for this worker process."""
    if settings.document_worker_concurrency is not None:
        return settings.document_worker_concurrency
    if settings.docling_device.strip().casefold().startswith("cuda"):
        return 1

    available_cpus = cpu_count
    if available_cpus is None:
        process_cpu_count = getattr(os, "process_cpu_count", None)
        if callable(process_cpu_count):
            available_cpus = process_cpu_count()
    if available_cpus is None:
        available_cpus = os.cpu_count()
    available_cpus = max(1, available_cpus or 1)

    # OCR and embedding are both memory-intensive. Four concurrent whole jobs is
    # the conservative automatic ceiling; operators can override after profiling.
    thread_budget = max(1, settings.docling_num_threads)
    return max(1, min(4, available_cpus // thread_budget))


class DatabaseIngestionWorker:
    """Claim durable jobs only when capacity exists and supervise their leases."""

    def __init__(
        self,
        client: Any,
        settings: Settings,
        *,
        worker_id: str | None = None,
        instance_name: str | None = None,
        concurrency: int | None = None,
        job_runner: DocumentJobRunner | None = None,
        claim_next: ClaimNext = claim_next_document_job,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._client = client
        self._settings = settings
        self._worker_id = worker_id or str(uuid.uuid4())
        self._instance_name = instance_name or (
            f"{socket.gethostname()}:{os.getpid()}"
        )
        self._concurrency = (
            concurrency
            if concurrency is not None
            else resolve_document_worker_concurrency(settings)
        )
        if self._concurrency < 1:
            raise ValueError("Document worker concurrency must be positive.")

        self._job_runner = job_runner or DocumentJobRunner(client, settings)
        self._claim_next = claim_next
        self._jitter = jitter
        self._active_tasks: set[asyncio.Task[None]] = set()
        self._stop_requested = asyncio.Event()
        self._capacity_available = asyncio.Event()
        self._capacity_available.set()
        self._poll_task: asyncio.Task[None] | None = None
        self._registry_task: asyncio.Task[None] | None = None
        self._started_at = _utc_now()

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def concurrency(self) -> int:
        return self._concurrency

    @property
    def active_jobs(self) -> int:
        return len(self._active_tasks)

    @property
    def is_running(self) -> bool:
        return self._poll_task is not None and not self._poll_task.done()

    async def _write_registry(self, status: str, *, required: bool = False) -> None:
        payload = {
            "worker_id": self._worker_id,
            "instance_name": self._instance_name,
            "started_at": self._started_at,
            "last_seen_at": _utc_now(),
            "status": status,
            "concurrency_limit": self._concurrency,
            "active_jobs": self.active_jobs,
            "device": self._settings.docling_device,
            "version": self._settings.document_worker_version,
            "build_sha": self._settings.document_worker_build_sha,
        }
        try:
            await (
                self._client.table("ingestion_workers")
                .upsert(payload, on_conflict="worker_id")
            ).execute()
        except Exception:
            if required:
                raise
            logger.exception(
                "Could not update ingestion worker registry (worker=%s, status=%s).",
                self._worker_id,
                status,
            )

    async def start(self) -> None:
        if self.is_running:
            return
        if self._active_tasks:
            raise RuntimeError("Cannot restart a worker while jobs are active.")

        self._stop_requested.clear()
        self._capacity_available.set()
        self._started_at = _utc_now()
        await self._write_registry("running", required=True)
        self._poll_task = asyncio.create_task(
            self._poll_loop(),
            name=f"document-ingestion-poller-{self._worker_id}",
        )
        self._registry_task = asyncio.create_task(
            self._registry_heartbeat_loop(),
            name=f"document-ingestion-registry-{self._worker_id}",
        )
        logger.info(
            "Standalone document ingestion worker started "
            "(worker=%s, concurrency=%d, device=%s).",
            self._worker_id,
            self._concurrency,
            self._settings.docling_device,
        )

    def request_stop(self) -> None:
        """Stop new claims; active jobs are handled by ``stop``."""
        self._stop_requested.set()
        self._capacity_available.set()

    async def run_forever(self) -> None:
        await self.start()
        poll_task = self._poll_task
        if poll_task is None:
            raise RuntimeError("Document ingestion poller did not start.")
        stop_wait = asyncio.create_task(self._stop_requested.wait())
        done, pending = await asyncio.wait(
            {poll_task, stop_wait},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            if task is stop_wait:
                task.cancel()
        await asyncio.gather(
            *(task for task in pending if task is stop_wait),
            return_exceptions=True,
        )
        if poll_task in done:
            self.request_stop()
            await poll_task

    async def stop(self) -> None:
        poll_task = self._poll_task
        registry_task = self._registry_task
        if poll_task is None and registry_task is None:
            return

        self.request_stop()
        await self._write_registry("stopping")

        # A claim already in flight is allowed to resolve; if it acquired a job,
        # the poll loop creates its supervised task before exiting. A bounded
        # wait prevents a broken HTTP connection from hanging process shutdown.
        if poll_task is not None:
            claim_shutdown_timeout = min(
                5.0,
                max(0.1, self._settings.document_worker_poll_max_seconds * 2),
            )
            try:
                await asyncio.wait_for(
                    asyncio.shield(poll_task),
                    timeout=claim_shutdown_timeout,
                )
            except asyncio.TimeoutError:
                poll_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await poll_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Standalone ingestion poller stopped unexpectedly.")

        active = set(self._active_tasks)
        if active:
            _, pending = await asyncio.wait(
                active,
                timeout=self._settings.document_worker_shutdown_grace_seconds,
            )
            if pending:
                logger.warning(
                    "Shutdown grace expired; cancelling %d active ingestion job(s).",
                    len(pending),
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

        if registry_task is not None and not registry_task.done():
            registry_task.cancel()
        if registry_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await registry_task

        self._poll_task = None
        self._registry_task = None
        await self._write_registry("stopped")
        logger.info(
            "Standalone document ingestion worker stopped (worker=%s).",
            self._worker_id,
        )

    async def _registry_heartbeat_loop(self) -> None:
        while not self._stop_requested.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_requested.wait(),
                    timeout=self._settings.document_worker_heartbeat_seconds,
                )
            except asyncio.TimeoutError:
                await self._write_registry("running")

    async def _wait_for_capacity(self) -> None:
        while (
            not self._stop_requested.is_set()
            and self.active_jobs >= self._concurrency
        ):
            self._capacity_available.clear()
            if self.active_jobs < self._concurrency:
                self._capacity_available.set()
                return
            capacity_wait = asyncio.create_task(self._capacity_available.wait())
            stop_wait = asyncio.create_task(self._stop_requested.wait())
            done, pending = await asyncio.wait(
                {capacity_wait, stop_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*done, *pending, return_exceptions=True)

    async def _poll_delay(self, base_delay: float) -> None:
        jittered = min(
            self._settings.document_worker_poll_max_seconds,
            base_delay * (1.0 + max(0.0, min(1.0, self._jitter())) * 0.2),
        )
        try:
            await asyncio.wait_for(
                self._stop_requested.wait(),
                timeout=jittered,
            )
        except asyncio.TimeoutError:
            pass

    def _job_finished(self, task: asyncio.Task[None]) -> None:
        self._active_tasks.discard(task)
        self._capacity_available.set()
        try:
            task.result()
        except asyncio.CancelledError:
            logger.info("Ingestion job task cancelled during worker shutdown.")
        except Exception:
            logger.exception("Unhandled standalone ingestion job failure.")

    async def _poll_loop(self) -> None:
        minimum = self._settings.document_worker_poll_min_seconds
        maximum = self._settings.document_worker_poll_max_seconds
        delay = minimum

        while not self._stop_requested.is_set():
            await self._wait_for_capacity()
            if self._stop_requested.is_set():
                break

            try:
                job = await self._claim_next(
                    self._client,
                    worker_id=self._worker_id,
                    lease_seconds=self._settings.document_ingestion_lease_seconds,
                    max_crash_attempts=(
                        self._settings.document_ingestion_max_crash_attempts
                    ),
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Could not claim the next document ingestion job (worker=%s).",
                    self._worker_id,
                )
                await self._poll_delay(delay)
                delay = min(maximum, delay * 2)
                continue

            if job is None:
                await self._poll_delay(delay)
                delay = min(maximum, delay * 2)
                continue

            delay = minimum
            task = asyncio.create_task(
                self._job_runner.run(job),
                name=f"document-ingestion-{job.document_id}-{job.ingestion_run_id}",
            )
            self._active_tasks.add(task)
            task.add_done_callback(self._job_finished)
            if self.active_jobs >= self._concurrency:
                self._capacity_available.clear()
