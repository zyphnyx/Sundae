"""Fail real socket connections promptly; in-process/mocked transports still work."""
import socket
import sys
import httpx


def pytest_sessionstart(session):
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    def deny_connection(sock, address):
        # Windows asyncio builds its internal self-pipe using a loopback socketpair.
        if sys._getframe(1).f_code.co_name == "_fallback_socketpair":
            return original_connect(sock, address)
        raise OSError("Phase 3 offline regression: real socket connections disabled")
    def deny_connect_ex(sock, address):
        if sys._getframe(1).f_code.co_name == "_fallback_socketpair":
            return original_connect_ex(sock, address)
        raise OSError("Phase 3 offline regression: real socket connections disabled")
    socket.socket.connect = deny_connection
    socket.socket.connect_ex = deny_connect_ex
    # Windows Proactor uses native ConnectEx and bypasses Python socket.connect.
    # Block real HTTP transports directly; ASGI and MockTransport remain intact.
    async def deny_async_http(self, request):
        raise httpx.ConnectError("Offline regression: real HTTP disabled", request=request)
    def deny_http(self, request):
        raise httpx.ConnectError("Offline regression: real HTTP disabled", request=request)
    httpx.AsyncHTTPTransport.handle_async_request = deny_async_http
    httpx.HTTPTransport.handle_request = deny_http
