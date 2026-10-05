from types import SimpleNamespace

import pytest

from app.routers import health


class _Query:
    def __init__(self, data):
        self.data = data

    def select(self, _columns):
        return self

    def eq(self, _column, _value):
        return self

    def limit(self, _count):
        return self

    async def execute(self):
        return SimpleNamespace(data=self.data)


class _Supabase:
    def __init__(self, migration_row):
        self.migration_row = migration_row

    def table(self, name):
        if name == "organizations":
            return _Query([])
        return _Query([self.migration_row] if self.migration_row else [])


class _OllamaResponse:
    status_code = 200

    def __init__(self, model, digest):
        self.model = model
        # Ollama returns bare hexadecimal; the lockfile stores sha256:<hex>.
        self.digest = digest.removeprefix("sha256:")

    def json(self):
        return {"models": [{"name": self.model, "digest": self.digest}]}


class _AsyncClient:
    def __init__(self, response, runtime_version, **_kwargs):
        self.response = response
        self.runtime_version = runtime_version

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def get(self, url):
        if url.endswith("/api/version"):
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"version": self.runtime_version},
            )
        return self.response


@pytest.mark.asyncio
async def test_readiness_requires_locked_schema_and_model(monkeypatch):
    runtime, model, digest, migration = health._release_requirements()
    version, checksum = migration.split(":", 1)
    monkeypatch.setattr(
        health,
        "get_settings",
        lambda: SimpleNamespace(ollama_base_url="http://localhost", llm_model=model),
    )
    monkeypatch.setattr(
        health,
        "get_supabase",
        lambda: _Supabase({"version": version, "checksum_sha256": checksum}),
    )
    monkeypatch.setattr(
        health.httpx,
        "AsyncClient",
        lambda **kwargs: _AsyncClient(
            _OllamaResponse(model, digest), runtime, **kwargs
        ),
    )

    assert all((await health._readiness_checks()).values())


@pytest.mark.asyncio
async def test_readiness_detects_model_digest_and_schema_drift(monkeypatch):
    runtime, model, _digest, _migration = health._release_requirements()
    monkeypatch.setattr(
        health,
        "get_settings",
        lambda: SimpleNamespace(ollama_base_url="http://localhost", llm_model=model),
    )
    monkeypatch.setattr(health, "get_supabase", lambda: _Supabase(None))
    monkeypatch.setattr(
        health.httpx,
        "AsyncClient",
        lambda **kwargs: _AsyncClient(
            _OllamaResponse(model, "sha256:wrong"), runtime, **kwargs
        ),
    )

    checks = await health._readiness_checks()

    assert checks["ollama"] is True
    assert checks["ollama_model"] is False
    assert checks["schema"] is False
