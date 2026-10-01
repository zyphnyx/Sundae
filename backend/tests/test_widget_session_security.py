"""Widget signing migration and production transport contracts."""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from fastapi import HTTPException

from app.core.config import Settings
from app.routers import widget


ROOT = Path(__file__).resolve().parents[2]
SESSION_ID = "0a0e771d-2bcc-46d6-ac34-719720aa3d63"


def _signature(secret: str) -> str:
    return hmac.new(secret.encode(), SESSION_ID.encode(), hashlib.sha256).hexdigest()


def _settings(
    *,
    current: str = "",
    previous: str = "",
    previous_expires_at: datetime | None = None,
    legacy: str = "legacy-jwt-secret",
) -> SimpleNamespace:
    return SimpleNamespace(
        widget_session_hmac_secret=current,
        widget_session_hmac_previous_secret=previous,
        widget_session_hmac_previous_secret_expires_at=previous_expires_at,
        supabase_jwt_secret=legacy,
    )


def _application_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "supabase_url": "http://localhost:54321",
        "supabase_service_role_key": "test-service-role-key",
        "supabase_jwt_secret": "test-jwt-secret",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_unconfigured_dedicated_key_cannot_implicitly_use_the_jwt_secret(monkeypatch):
    monkeypatch.setattr(widget, "get_settings", lambda: _settings())

    with pytest.raises(HTTPException) as failure:
        widget._sign_session(SESSION_ID)
    assert failure.value.status_code == 503
    assert not widget._verify_session_token(SESSION_ID, _signature("legacy-jwt-secret"))


@pytest.mark.parametrize("expired", [False, True])
def test_legacy_jwt_signatures_require_an_explicit_bounded_migration(monkeypatch, expired):
    monkeypatch.setattr(widget, "get_settings", lambda: _settings(
        current="current-widget-secret", previous="legacy-jwt-secret",
        previous_expires_at=datetime.now(timezone.utc) + timedelta(hours=-1 if expired else 1)))
    assert widget._verify_session_token(SESSION_ID, _signature("legacy-jwt-secret")) is not expired
    assert widget._sign_session(SESSION_ID) == _signature("current-widget-secret")


def test_configured_key_signs_current_and_accepts_explicit_unexpired_previous(monkeypatch):
    settings = _settings(
        current="current-widget-secret",
        previous="previous-widget-secret",
        previous_expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    monkeypatch.setattr(widget, "get_settings", lambda: settings)

    assert widget._sign_session(SESSION_ID) == _signature("current-widget-secret")
    assert widget._verify_session_token(SESSION_ID, _signature("current-widget-secret"))
    assert widget._verify_session_token(SESSION_ID, _signature("previous-widget-secret"))
    assert not widget._verify_session_token(SESSION_ID, _signature("legacy-jwt-secret"))


def test_expired_previous_key_is_rejected(monkeypatch):
    settings = _settings(
        current="current-widget-secret",
        previous="previous-widget-secret",
        previous_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
    )
    monkeypatch.setattr(widget, "get_settings", lambda: settings)

    assert not widget._verify_session_token(SESSION_ID, _signature("previous-widget-secret"))


def test_all_eligible_rotation_keys_use_constant_time_comparison(monkeypatch):
    settings = _settings(
        current="current-widget-secret",
        previous="previous-widget-secret",
        previous_expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    monkeypatch.setattr(widget, "get_settings", lambda: settings)
    comparisons: list[tuple[str, str]] = []
    original_compare_digest = widget.hmac_lib.compare_digest

    def record_compare_digest(expected: str, supplied: str) -> bool:
        comparisons.append((expected, supplied))
        return original_compare_digest(expected, supplied)

    monkeypatch.setattr(widget.hmac_lib, "compare_digest", record_compare_digest)

    assert widget._verify_session_token(SESSION_ID, _signature("current-widget-secret"))
    assert [expected for expected, _ in comparisons] == [
        _signature("current-widget-secret"),
        _signature("previous-widget-secret"),
    ]


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "widget_session_hmac_previous_secret": "previous-widget-secret",
            "widget_session_hmac_previous_secret_expires_at": "2026-10-01T00:00:00Z",
        },
        {
            "widget_session_hmac_secret": "current-widget-secret",
            "widget_session_hmac_previous_secret": "previous-widget-secret",
        },
        {
            "widget_session_hmac_secret": "current-widget-secret",
            "widget_session_hmac_previous_secret_expires_at": "2026-10-01T00:00:00Z",
        },
    ],
)
def test_rotation_configuration_rejects_incomplete_key_sets(
    overrides: dict[str, str],
) -> None:
    with pytest.raises(ValidationError):
        _application_settings(**overrides)


def test_rotation_configuration_rejects_naive_expiry():
    with pytest.raises(ValidationError):
        _application_settings(
            widget_session_hmac_secret="current-widget-secret",
            widget_session_hmac_previous_secret="previous-widget-secret",
            widget_session_hmac_previous_secret_expires_at="2026-10-01T00:00:00",
        )


def test_production_services_use_container_ollama():
    compose = (ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8")

    assert compose.count("OLLAMA_BASE_URL: http://ollama:11434") == 2


def test_alternate_nginx_widget_route_disables_sse_buffering():
    nginx = (ROOT / "nginx" / "production.conf").read_text(encoding="utf-8")
    widget_location = nginx.split("location /api/widget/", maxsplit=1)[1].split(
        "location /api/", maxsplit=1
    )[0]

    assert "proxy_buffering     off;" in widget_location
    assert "proxy_read_timeout  300s;" in widget_location
    assert "production Docker Compose topology uses Caddy" in nginx
