"""Capture must freeze every authorized row with deterministic pagination."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from supabase import AsyncClientOptions, acreate_client

from evaluation import capture_runtime_manifest as capture_module


async def capture_fixture(monkeypatch, tmp_path, domain, *, processing_document=False):
    document_id = f"{domain}-document"
    documents = [{"id": document_id, "name": f"{domain}.pdf", "file_path": "source.pdf",
        "status": "ready", "active_ingestion_run_id": "published-run"}]
    if processing_document:
        documents.append({"id": "other-authorized-document", "name": "other.pdf", "file_path": "other.pdf",
            "status": "processing", "active_ingestion_run_id": "old-run"})
    parents = [{"id": f"parent-{i:04d}", "text": f"{domain} source unit {i}", "chunk_index": i}
        for i in range(501)]
    children = [{"id": f"child-{i:04d}", "parent_id": parents[i]["id"], "chunk_index": 0,
        "text": f"{domain} source unit {i}", "embedding": [0.1, 0.2]} for i in range(501)]
    calls = []

    def handle(request):
        path, params = request.url.path, request.url.params
        calls.append((path, dict(params)))
        if path == "/api/version":
            return httpx.Response(200, json={"version": "synthetic"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "synthetic-model", "digest": "a" * 64}]})
        if path == "/rest/v1/documents":
            rows = documents if params.get("status") != "eq.ready" else [r for r in documents if r["status"] == "ready"]
            return httpx.Response(200, json=rows)
        if path in {"/rest/v1/document_parent_chunks", "/rest/v1/document_child_chunks"}:
            assert params["organization_id"] == "eq.synthetic-org"
            assert params["document_id"] == f"eq.{document_id}"
            assert params["ingestion_run_id"] == "eq.published-run"
            values = parents if path.endswith("parent_chunks") else children
            offset, limit = int(params.get("offset", 0)), int(params.get("limit", 500))
            # Each database statement may choose another order among tied
            # child indexes. A PK tie-breaker makes every page unambiguous.
            if path.endswith("child_chunks") and offset and "id.asc" not in params.get("order", ""):
                values = list(reversed(values))
            return httpx.Response(200, json=values[offset:offset + limit])
        if path == "/rest/v1/document_title_identities":
            return httpx.Response(200, json=[])
        if path.startswith("/storage/v1/object/"):
            return httpx.Response(200, content=b"synthetic source bytes")
        raise AssertionError(f"Unexpected mocked transport route: {path}")

    original_http_client = httpx.AsyncClient
    transport = httpx.MockTransport(handle)
    database_http = original_http_client(transport=transport)
    client = await acreate_client("http://localhost:54321", "synthetic-key",
        options=AsyncClientOptions(httpx_client=database_http))
    monkeypatch.setattr(capture_module, "init_supabase", AsyncMock(return_value=client))
    monkeypatch.setattr(capture_module, "close_supabase", AsyncMock())
    monkeypatch.setattr(capture_module.httpx, "AsyncClient", lambda **kwargs:
        original_http_client(transport=transport, **kwargs))
    monkeypatch.setattr(capture_module, "get_settings", lambda: SimpleNamespace(
        ollama_base_url="http://localhost:11434", llm_model="synthetic-model", ollama_num_ctx=8192,
        embedding_model="synthetic-embedding", embedding_model_revision="pinned",
        reranker_model="synthetic-reranker", reranker_model_revision="pinned",
        supabase_url="http://localhost:54321"))
    monkeypatch.setattr(capture_module, "validate_observed_schema_manifest", lambda *args, **kwargs:
        {"deployed_schema_fingerprint": "b" * 64})
    args = SimpleNamespace(schema_manifest=None, deployed_schema_manifest=tmp_path / "observed.json",
        org_id="synthetic-org", bot_id="synthetic-bot", corpus=tmp_path, full_authorized_corpus=True)
    return args, database_http, calls, children


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["harbor", "laboratory"])
async def test_full_authorized_capture_rejects_an_authorized_processing_document(monkeypatch, tmp_path, domain):
    args, transport, calls, _ = await capture_fixture(monkeypatch, tmp_path, domain, processing_document=True)
    try:
        with pytest.raises(ValueError, match="authorized.*ready"):
            await capture_module.capture(args)
        assert not any(path.startswith("/storage/") for path, _ in calls)
    finally:
        await transport.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["harbor", "laboratory"])
async def test_repeated_child_indexes_cannot_skip_or_duplicate_paginated_rows(monkeypatch, tmp_path, domain):
    args, transport, calls, children = await capture_fixture(monkeypatch, tmp_path, domain)
    try:
        result = await capture_module.capture(args)
        frozen = [item for item in result["corpus_manifest"][0]["chunks"] if item["table"] == "document_child_chunks"]
        assert {item["id"] for item in frozen} == {item["id"] for item in children}
        assert len(frozen) == len({item["id"] for item in frozen}) == 501
        queries = [params for path, params in calls if path.endswith("_chunks")]
        assert all("id.asc" in params.get("order", "") for params in queries)
        assert result["capture_failures"] == []
    finally:
        await transport.aclose()
