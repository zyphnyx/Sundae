"""Production proxy and host-publication boundary contracts."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware


ROOT = Path(__file__).resolve().parents[2]


def test_production_override_keeps_public_ingress_at_caddy_boundary():
    compose = (ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")

    assert 'ports: !override\n      - "127.0.0.1:8001:8000"' in compose
    assert 'ports: !override\n      - "127.0.0.1:5173:80"' in compose
    assert "127.0.0.1,${CADDY_IPV4_ADDRESS:-172.30.42.2}" in compose
    assert "subnet: ${SUNDAE_NETWORK_SUBNET:-172.30.42.0/24}" in compose
    assert '"--forwarded-allow-ips", "127.0.0.1"' in dockerfile


@pytest.mark.asyncio
@pytest.mark.parametrize("peer,trusted", [("172.30.42.2", True), ("172.30.42.9", False), ("203.0.113.8", False)])
async def test_only_the_fixed_proxy_can_supply_client_and_protocol_headers(peer, trusted):
    async def app(scope, receive, send):
        body = f"{scope['scheme']}:{scope['client'][0]}".encode()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": body})

    proxy = ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1,172.30.42.2")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy, client=(peer, 1234)),
                                 base_url="http://backend") as client:
        response = await client.get("/", headers={"x-forwarded-for": "198.51.100.4", "x-forwarded-proto": "https"})
    assert response.text == ("https:198.51.100.4" if trusted else f"http:{peer}")
