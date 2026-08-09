import asyncio

import pytest

from app.utils.async_stream import iter_with_heartbeat


@pytest.mark.asyncio
async def test_iter_with_heartbeat_does_not_cancel_slow_source():
    async def source():
        await asyncio.sleep(0.03)
        yield "answer"

    events = [
        event
        async for event in iter_with_heartbeat(
            source(),
            interval_seconds=0.005,
        )
    ]

    assert events.count(None) >= 1
    assert events[-1] == "answer"
