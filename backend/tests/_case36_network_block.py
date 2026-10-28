"""Process-wide network block for the Case 36 diagnostic harness tests.

Used in-process by an autouse pytest fixture and inside fresh subprocesses
(loaded by file path) so that no test can reach Ollama or any other host.
Only the loopback self-pipe created by ``socket.socketpair`` (needed by the
asyncio event loop) is permitted.
"""

from __future__ import annotations

import asyncio
import asyncio.base_events
import asyncio.selector_events
import socket
import threading
from typing import Any, Callable, List, Tuple

_MISSING = object()
_local = threading.local()


class NetworkBlockedError(ConnectionError):
    """Raised whenever a test attempts a network connection."""


def install() -> Callable[[], None]:
    import httpx

    saved: List[Tuple[Any, str, Any]] = []

    def patch(owner: Any, name: str, value: Any) -> None:
        saved.append((owner, name, vars(owner).get(name, _MISSING)))
        setattr(owner, name, value)

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_socketpair = socket.socketpair

    def guarded_connect(self, address):  # type: ignore[no-untyped-def]
        if getattr(_local, "allow", False):
            return orig_connect(self, address)
        raise NetworkBlockedError(f"blocked socket connect to {address!r}")

    def guarded_connect_ex(self, address):  # type: ignore[no-untyped-def]
        if getattr(_local, "allow", False):
            return orig_connect_ex(self, address)
        raise NetworkBlockedError(f"blocked socket connect_ex to {address!r}")

    def guarded_socketpair(*args, **kwargs):  # type: ignore[no-untyped-def]
        _local.allow = True
        try:
            return orig_socketpair(*args, **kwargs)
        finally:
            _local.allow = False

    def blocked_sync(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise NetworkBlockedError("blocked synchronous network connection")

    async def blocked_async(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise NetworkBlockedError("blocked asyncio network connection")

    def blocked_httpx_sync(self, request):  # type: ignore[no-untyped-def]
        raise NetworkBlockedError(f"blocked httpx request to {request.url}")

    async def blocked_httpx_async(self, request):  # type: ignore[no-untyped-def]
        raise NetworkBlockedError(f"blocked httpx request to {request.url}")

    patch(socket.socket, "connect", guarded_connect)
    patch(socket.socket, "connect_ex", guarded_connect_ex)
    patch(socket, "socketpair", guarded_socketpair)
    patch(socket, "create_connection", blocked_sync)
    patch(asyncio.base_events.BaseEventLoop, "create_connection", blocked_async)
    patch(asyncio.base_events.BaseEventLoop, "sock_connect", blocked_async)
    patch(asyncio.selector_events.BaseSelectorEventLoop, "sock_connect", blocked_async)
    try:
        import asyncio.proactor_events as proactor_events

        patch(proactor_events.BaseProactorEventLoop, "sock_connect", blocked_async)
    except ImportError:  # pragma: no cover - platform dependent
        pass
    patch(httpx.HTTPTransport, "handle_request", blocked_httpx_sync)
    patch(httpx.AsyncHTTPTransport, "handle_async_request", blocked_httpx_async)

    def uninstall() -> None:
        for owner, name, value in reversed(saved):
            if value is _MISSING:
                try:
                    delattr(owner, name)
                except AttributeError:
                    pass
            else:
                setattr(owner, name, value)
        saved.clear()

    return uninstall
