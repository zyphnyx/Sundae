"""Standalone document-ingestion process.

Run from the backend directory with::

    python -m app.ingestion_worker
"""

from __future__ import annotations

import asyncio
import logging
import signal

from app.core.config import get_settings
from app.core.database import close_supabase, init_supabase
from app.services.database_ingestion_worker import DatabaseIngestionWorker

logger = logging.getLogger(__name__)


async def _run() -> None:
    settings = get_settings()
    if settings.document_ingestion_runtime != "external":
        raise RuntimeError(
            "The standalone ingestion worker requires "
            "DOCUMENT_INGESTION_RUNTIME=external."
        )

    client = await init_supabase()
    worker = DatabaseIngestionWorker(client, settings)
    loop = asyncio.get_running_loop()

    for shutdown_signal in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(shutdown_signal, worker.request_stop)
        except (NotImplementedError, RuntimeError):
            # Windows' Proactor loop does not implement add_signal_handler;
            # asyncio.run still converts Ctrl+C into cancellation below.
            pass

    try:
        await worker.run_forever()
    finally:
        await worker.stop()
        await close_supabase()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        logger.info("Standalone ingestion worker interrupted.")


if __name__ == "__main__":
    main()
