"""Loopback-only API bridge for the disposable B1-ENV-R evaluation state.

The repository's Supabase client expects one project URL, while the disposable
evaluation database is deliberately served by separate alternate-port
PostgREST and Storage API containers.  This evaluation-only bridge combines
those two local services without changing the application or the source
Supabase stack.

It intentionally exposes only ``/rest/`` and ``/storage/`` and refuses to
listen on a non-loopback address.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
FORWARDED_REQUEST_HEADERS = {
    "accept",
    "accept-encoding",
    "accept-language",
    "apikey",
    "authorization",
    "cache-control",
    "content-profile",
    "content-range",
    "content-type",
    "if-match",
    "if-none-match",
    "prefer",
    "range",
    "x-client-info",
    "x-upsert",
    "upload-length",
    "upload-metadata",
    "upload-offset",
}
HOP_BY_HOP_RESPONSE_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


class _BridgeHandler(BaseHTTPRequestHandler):
    server: "_BridgeServer"

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        # Do not log query strings or credentials carried in headers.
        print(f"{self.command} {urlsplit(self.path).path} {fmt % args}", file=sys.stderr)

    def _read_body(self) -> bytes:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0 or length > self.server.max_body_bytes:
            raise ValueError("request body exceeds bridge limit")
        return self.rfile.read(length) if length else b""

    def _target(self) -> tuple[str, int] | None:
        path = urlsplit(self.path).path
        if path.startswith("/rest/"):
            return self.server.rest_host, self.server.rest_port
        if path.startswith("/storage/"):
            return self.server.storage_host, self.server.storage_port
        return None

    def _send_json(self, status: int, payload: dict[str, str]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, method: str) -> None:
        target = self._target()
        if target is None:
            self._send_json(404, {"error": "bridge route is not enabled"})
            return

        try:
            body = self._read_body()
            target_host, target_port = target
            parsed = urlsplit(self.path)
            if parsed.path.startswith("/rest/v1/"):
                target_path = parsed.path[len("/rest/v1") :]
            elif parsed.path.startswith("/storage/v1/"):
                target_path = parsed.path[len("/storage/v1") :]
            else:
                target_path = parsed.path
            if not target_path:
                target_path = "/"
            if parsed.query:
                target_path = f"{target_path}?{parsed.query}"
            connection = http.client.HTTPConnection(
                target_host,
                target_port,
                timeout=self.server.upstream_timeout_seconds,
            )
            headers: dict[str, str] = {}
            for name, value in self.headers.items():
                if name.lower() in FORWARDED_REQUEST_HEADERS:
                    headers[name] = value
            if body:
                headers["Content-Length"] = str(len(body))
            connection.request(method, target_path, body=body or None, headers=headers)
            response = connection.getresponse()
            response_body = response.read()
            response_headers = list(response.getheaders())
            connection.close()
        except (OSError, ValueError) as exc:
            self._send_json(502, {"error": "local upstream unavailable", "detail": str(exc)})
            return

        self.send_response(response.status, response.reason)
        for name, value in response_headers:
            if name.lower() in HOP_BY_HOP_RESPONSE_HEADERS or name.lower() == "content-length":
                continue
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(response_body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if method != "HEAD" and response_body:
            self.wfile.write(response_body)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._forward("GET")

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._forward("HEAD")

    def do_OPTIONS(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,PATCH,DELETE,OPTIONS,HEAD")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._forward("POST")

    def do_PATCH(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._forward("PATCH")

    def do_DELETE(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._forward("DELETE")


class _BridgeServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        listen_address: tuple[str, int],
        *,
        rest_host: str,
        rest_port: int,
        storage_host: str,
        storage_port: int,
        upstream_timeout_seconds: float,
        max_body_bytes: int,
    ) -> None:
        super().__init__(listen_address, _BridgeHandler)
        self.rest_host = rest_host
        self.rest_port = rest_port
        self.storage_host = storage_host
        self.storage_port = storage_port
        self.upstream_timeout_seconds = upstream_timeout_seconds
        self.max_body_bytes = max_body_bytes


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=54332)
    parser.add_argument("--rest-host", default="127.0.0.1")
    parser.add_argument("--rest-port", type=int, default=54330)
    parser.add_argument("--storage-host", default="127.0.0.1")
    parser.add_argument("--storage-port", type=int, default=54331)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--max-body-mb", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.listen_host not in ALLOWED_HOSTS:
        raise SystemExit("B1-ENV-R bridge must listen on loopback")
    server = _BridgeServer(
        (args.listen_host, args.listen_port),
        rest_host=args.rest_host,
        rest_port=args.rest_port,
        storage_host=args.storage_host,
        storage_port=args.storage_port,
        upstream_timeout_seconds=args.timeout_seconds,
        max_body_bytes=args.max_body_mb * 1024 * 1024,
    )
    print(
        f"B1-ENV-R local API bridge listening on {args.listen_host}:{args.listen_port}",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
