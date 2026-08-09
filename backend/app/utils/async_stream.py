"""Async-stream helpers used by server-sent event transports."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import AsyncIterator, TypeVar


T = TypeVar("T")


async def iter_with_heartbeat(
    source: AsyncIterator[T],
    *,
    interval_seconds: float = 15.0,
) -> AsyncIterator[T | None]:
    """Yield ``None`` while waiting without cancelling the source iterator.

    ``asyncio.wait_for(anext(source), timeout=...)`` cancels the in-flight
    ``anext`` call on every timeout, which can close an HTTP response stream.
    Keeping one task alive lets SSE routers emit transport heartbeats safely.
    """

    iterator = source.__aiter__()
    next_item = asyncio.create_task(anext(iterator))
    try:
        while True:
            done, _ = await asyncio.wait(
                {next_item},
                timeout=interval_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                yield None
                continue

            try:
                item = next_item.result()
            except StopAsyncIteration:
                break

            yield item
            next_item = asyncio.create_task(anext(iterator))
    finally:
        if not next_item.done():
            next_item.cancel()
            with suppress(asyncio.CancelledError):
                await next_item
        close = getattr(iterator, "aclose", None)
        if callable(close):
            with suppress(Exception):
                await close()
