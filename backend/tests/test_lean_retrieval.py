from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.rag_pipeline import RerankedResult, retrieve_and_rerank
from app.services.vector_search import RetrievedParentChunk


@pytest.mark.asyncio
async def test_lean_retrieval_keeps_authorized_candidates_without_slot_bindings(monkeypatch):
    parent = RetrievedParentChunk(id="p", document_id="allowed", text="Pump capacity is 7 litres.")
    search = AsyncMock(return_value=[parent])
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    monkeypatch.setattr("app.services.lean_retrieval.get_reranker_service", lambda: SimpleNamespace(rerank=AsyncMock(return_value=[])))
    embedding = SimpleNamespace(embed_query=AsyncMock(return_value=[0.1]))
    query = "What is the pump capacity?"
    plan = build_query_plan(query)
    result = await plan_and_retrieve(user_query=query, query_plan=plan, organization_id="org", bot_id="bot",
                                     answer_path="lean", embedding_service_factory=lambda: embedding,
                                     retrieve_fn=retrieve_and_rerank)
    assert result.answer_path == "lean"
    assert result.rag_result.parent_chunks == [parent]
    assert not parent.slot_evidence_bindings
    assert search.await_args.kwargs["organization_id"] == "org"
    assert search.await_args.kwargs["bot_id"] == "bot"


@pytest.mark.asyncio
async def test_named_document_scope_survives_lean_ranking(monkeypatch):
    parents = [RetrievedParentChunk(id="p", document_id="allowed", text="Capacity 7 litres."),
               RetrievedParentChunk(id="q", document_id="other", text="Capacity 70 litres.")]
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", AsyncMock(return_value=parents))
    monkeypatch.setattr("app.services.lean_retrieval.get_reranker_service", lambda: SimpleNamespace(rerank=AsyncMock(return_value=[])))
    query = "What is the pump capacity?"
    plan = replace(build_query_plan(query), resolved_documents=(SimpleNamespace(id="allowed"),))
    result = await plan_and_retrieve(user_query=query, query_plan=plan, organization_id="org", bot_id="bot",
                                     answer_path="lean", embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])))
    assert [parent.document_id for parent in result.rag_result.parent_chunks] == ["allowed"]


@pytest.mark.asyncio
async def test_unresolved_explicit_document_never_uses_other_documents(monkeypatch):
    search = AsyncMock(side_effect=AssertionError("must not search outside unresolved document scope"))
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    query = "What is the pump capacity?"
    plan = replace(build_query_plan(query), answer_spec=AnswerSpecification(AnswerShape.SCALAR, scope={"document": "Unlinked manual"}))
    result = await plan_and_retrieve(user_query=query, query_plan=plan, organization_id="org", bot_id="bot", answer_path="lean")
    assert result.rag_result.decision == "lean_document_scope_unresolved"
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_lean_hybrid_failure_uses_authorized_dense_fallback(monkeypatch):
    parent = RetrievedParentChunk(id="p", document_id="d", text="Capacity 7 litres.")
    dense = AsyncMock(return_value=[parent])
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", AsyncMock(side_effect=RuntimeError("offline")))
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks", dense)
    monkeypatch.setattr("app.services.lean_retrieval.get_reranker_service", lambda: SimpleNamespace(rerank=AsyncMock(return_value=[])))
    query = "What is the pump capacity?"
    result = await plan_and_retrieve(user_query=query, query_plan=build_query_plan(query), organization_id="org", bot_id="bot",
                                     answer_path="lean", embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])))
    assert result.rag_result.parent_chunks == [parent]
    assert dense.await_args.kwargs["organization_id"] == "org"
    assert dense.await_args.kwargs["bot_id"] == "bot"


@pytest.mark.asyncio
@pytest.mark.parametrize("matching", ["unique", "ambiguous", "stale_run"])
async def test_ambiguous_locator_uses_hybrid_but_requires_one_active_boundary(monkeypatch, matching):
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
    from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor

    query = "Explain section 5 of the pump manual."
    plan = build_query_plan(query)
    mention = plan.locator_plan.mentions[0]
    anchors = tuple(StructuralAnchor(document_id=f"d{i}", ingestion_run_id="active",
        parent_id=f"p{i}", chunk_index=0, raw_heading="Section 5", kind="section",
        ordinal="5", anchor_id=f"a{i}") for i in range(2))
    locator = plan.locator_plan.with_resolutions((LocatorResolution(
        mention, LocatorResolutionStatus.AMBIGUOUS, candidates=anchors),))
    parents = [RetrievedParentChunk(id="p0", document_id="d0", text="Section 5: valve maintenance.",
                                   ingestion_run_id="old" if matching == "stale_run" else "active")]
    if matching == "ambiguous":
        parents.append(RetrievedParentChunk(id="p1", document_id="d1", text="Section 5: pump maintenance.", ingestion_run_id="active"))
    search = AsyncMock(return_value=parents)
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    navigation = AsyncMock(side_effect=[
        StructuralNavigationResult(StructuralNavigationStatus.AMBIGUOUS),
        StructuralNavigationResult(StructuralNavigationStatus.SUFFICIENT, parent_chunks=(parents[0],)),
    ])
    result = await plan_and_retrieve(user_query=query, query_plan=plan, organization_id="org", bot_id="bot",
        answer_path="lean", locator_resolver_fn=AsyncMock(return_value=locator), locator_navigation_fn=navigation,
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])))
    search.assert_awaited_once()
    if matching == "unique":
        assert result.rag_result.decision == "lean_hybrid_locator_recovery"
        assert result.rag_result.parent_chunks == parents
        assert navigation.await_args.args[0].resolutions[0].selected == (anchors[0],)
    else:
        assert result.rag_result.parent_chunks == []
        assert result.rag_result.decision == "lean_locator_ambiguous_after_hybrid"
        assert navigation.await_count == 1
