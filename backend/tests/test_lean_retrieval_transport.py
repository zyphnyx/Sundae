"""Real retrieval→overview helper boundary with PostgREST HTTP mocked."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from postgrest import AsyncPostgrestClient
import pytest

from app.services.answer_spec import AnswerSpecification, AnswerShape
from app.services.evidence_slots import EvidenceSlotPlan
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.rag_pipeline import retrieve_and_rerank
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["Harbor Safety Manual", "Laboratory Access Guide"])
async def test_real_overview_helper_enforces_selected_document_active_run_and_tenant(monkeypatch, domain):
    calls = []
    def transport(request):
        calls.append(request)
        assert request.url.params["organization_id"] == "eq.approved-org"
        if request.url.path.endswith("/documents"):
            assert request.url.params["id"] == "in.(approved-doc)"
            assert request.url.params["bot_ids"] == "cs.{approved-bot}"
            assert request.url.params["status"] == "eq.ready"
            return httpx.Response(200, json=[{"id": "approved-doc", "name": domain + ".pdf", "active_ingestion_run_id": "active-run"}])
        assert request.url.path.endswith("/document_parent_chunks")
        assert request.url.params["document_id"] == "eq.approved-doc"
        assert request.url.params["ingestion_run_id"] == "eq.active-run"
        return httpx.Response(200, json=[{"id": "parent", "document_id": "approved-doc", "ingestion_run_id": "active-run", "chunk_index": 0,
            "text": "# Safety\nPermit access is controlled.\n# Inspection\nEquipment is inspected.", "page_start": 1, "page_end": 2}])
    seed = RetrievedParentChunk("seed", "approved-doc", domain + ".pdf",
        text="Permit access is controlled.", ingestion_run_id="active-run")
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", AsyncMock(return_value=[seed]))
    monkeypatch.setattr("app.services.lean_retrieval.get_reranker_service", lambda: SimpleNamespace(rerank=AsyncMock(return_value=[])))
    query = "Summarize " + domain
    base = build_query_plan(query)
    plan = replace(base, effective_classification=replace(base.effective_classification, intent=QueryIntent.DOCUMENT_SUMMARY),
        answer_spec=AnswerSpecification(AnswerShape.SUMMARY, operation="summarize", scope={"document": domain}),
        evidence_slot_plan=EvidenceSlotPlan(), resolved_documents=(AuthorizedDocument("approved-doc", domain + ".pdf", "ready", "active-run"),))
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), base_url="https://synthetic.invalid/rest/v1") as http:
        client = AsyncPostgrestClient("https://synthetic.invalid/rest/v1", http_client=http)
        result = await plan_and_retrieve(user_query=query, query_plan=plan, organization_id="approved-org", bot_id="approved-bot",
            answer_path="lean", supabase=client, embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])), retrieve_fn=retrieve_and_rerank)
    assert calls and {parent.document_id for parent in result.rag_result.parent_chunks} == {"approved-doc"}
