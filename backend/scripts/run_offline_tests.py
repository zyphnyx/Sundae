"""Run pytest without real HTTP; mocked and ASGI transports stay available."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import httpx
import pytest
import requests


class OfflineHTTP:
    def __init__(self, report: Path | None = None):
        self.report = report
        self.blocked = {"httpx_async": 0, "httpx_sync": 0, "requests": 0}

    async def no_async_http(self, transport, request):
        self.blocked["httpx_async"] += 1
        raise httpx.ConnectError("Real HTTP disabled for deterministic tests", request=request)

    def no_sync_http(self, transport, request):
        self.blocked["httpx_sync"] += 1
        raise httpx.ConnectError("Real HTTP disabled for deterministic tests", request=request)

    def no_requests_http(self, adapter, request, **kwargs):
        self.blocked["requests"] += 1
        raise requests.exceptions.ConnectionError("Real HTTP disabled for deterministic tests")

    def pytest_configure(self, config):
        self.patch = pytest.MonkeyPatch()
        # Plain wrappers preserve the transport method's descriptor binding.
        async def async_http(transport, request):
            return await self.no_async_http(transport, request)

        def sync_http(transport, request):
            return self.no_sync_http(transport, request)

        def requests_http(adapter, request, **kwargs):
            return self.no_requests_http(adapter, request, **kwargs)

        self.patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", async_http)
        self.patch.setattr(httpx.HTTPTransport, "handle_request", sync_http)
        self.patch.setattr(requests.adapters.HTTPAdapter, "send", requests_http)

    def pytest_unconfigure(self, config):
        self.patch.undo()
        result = {"real_http_requests_sent": 0, "blocked_attempts": self.blocked}
        if self.report:
            self.report.parent.mkdir(parents=True, exist_ok=True)
            self.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print("Offline HTTP isolation: " + json.dumps(result))


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--offline-http-report", type=Path)
    options, pytest_args = parser.parse_known_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    return pytest.main(pytest_args, plugins=[OfflineHTTP(options.offline_http_report)])


if __name__ == "__main__":
    raise SystemExit(main())
