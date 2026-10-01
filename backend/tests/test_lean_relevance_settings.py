"""Synthetic relevance gates must not hide missing or invalid model scores."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_retrieval as lean
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent


async def retrieve(monkeypatch, *, rankings=None, floor=0.4, top_k=5, error=False, overview=False):
    query = "Summarize this document." if overview else "What is the pump capacity?"
    plan = build_query_plan(query)
    if overview:
        assert plan.effective_intent is QueryIntent.DOCUMENT_SUMMARY
    parents = [RetrievedParentChunk(id=f"p{i}", document_id="d", text=f"Pump capacity is {i + 2} litres.")
               for i in range(3)]
    rerank = AsyncMock(side_effect=RuntimeError("unavailable") if error else None,
                       return_value=rankings if rankings is not None else [])
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(rag_lean_top_k=top_k, rag_lean_min_rerank_score=floor), raising=False)
    monkeypatch.setattr(lean, "get_reranker_service", lambda: SimpleNamespace(rerank=rerank))
    monkeypatch.setattr(lean, "search_parent_chunks_hybrid", AsyncMock(return_value=parents))
    monkeypatch.setattr(lean, "fetch_document_overview_chunks", AsyncMock(return_value=[]))
    result = await plan_and_retrieve(user_query=query, query_plan=plan, organization_id="org", bot_id="bot",
        answer_path="lean", embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])))
    return result.rag_result, rerank


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [None, float("nan"), float("inf"), -0.1, 1.1, "0.9", True])
async def test_enabled_floor_rejects_missing_or_invalid_scores(monkeypatch, score):
    rag, _ = await retrieve(monkeypatch, rankings=[SimpleNamespace(original_index=0, score=score)])
    assert not rag.parent_chunks
    assert rag.decision == "lean_relevance_score_invalid"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [False, True])
async def test_enabled_floor_rejects_fallback_without_scores(monkeypatch, error):
    rag, _ = await retrieve(monkeypatch, error=error)
    assert not rag.parent_chunks and rag.decision == "lean_relevance_score_missing"


@pytest.mark.asyncio
@pytest.mark.parametrize("score,accepted", [(0.39, False), (0.4, True), (0.9, True)])
async def test_floor_uses_the_best_valid_relevance_score(monkeypatch, score, accepted):
    rag, _ = await retrieve(monkeypatch, rankings=[SimpleNamespace(original_index=0, score=score)])
    assert bool(rag.parent_chunks) is accepted


@pytest.mark.asyncio
async def test_zero_floor_keeps_unscored_fallback_as_uncalibrated_default(monkeypatch):
    rag, _ = await retrieve(monkeypatch, floor=0)
    assert len(rag.parent_chunks) == 3


@pytest.mark.asyncio
async def test_configured_top_k_controls_lean_ranking_and_whole_source_fallback(monkeypatch):
    rag, rerank = await retrieve(monkeypatch, floor=0, top_k=2)
    assert rerank.await_args.kwargs["top_k"] == 2
    assert len(rag.parent_chunks) == 2


@pytest.mark.asyncio
async def test_document_overview_keeps_coverage_without_scalar_score_gate(monkeypatch):
    rag, _ = await retrieve(monkeypatch, overview=True, error=True)
    assert rag.parent_chunks and rag.coverage_mode == "bounded_summary"
