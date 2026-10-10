"""Synthetic relevance gates must not hide missing or invalid model scores."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_retrieval as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.evidence_slots import EvidenceSlotPlan
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent


async def retrieve(
    monkeypatch,
    *,
    rankings=None,
    floor=0.4,
    top_k=5,
    error=False,
    overview=False,
    clear_slots=False,
):
    query = "Summarize the Pump Operations Guide." if overview else "What is the pump capacity?"
    plan = build_query_plan(query)
    if overview:
        plan = replace(
            plan,
            effective_classification=replace(
                plan.effective_classification,
                intent=QueryIntent.DOCUMENT_SUMMARY,
            ),
            answer_spec=AnswerSpecification(
                AnswerShape.SUMMARY,
                operation="summarize",
                scope={"document": "Pump Operations Guide"},
            ),
            resolved_documents=(AuthorizedDocument(
                id="d",
                name="Pump Operations Guide.pdf",
                status="ready",
                active_ingestion_run_id="active",
            ),),
        )
    elif clear_slots:
        plan = replace(plan, evidence_slot_plan=EvidenceSlotPlan())
    parents = [RetrievedParentChunk(id=f"p{i}", document_id="d", document_name="Pump Operations Guide.pdf",
                                    text=f"Pump capacity is {i + 2} litres.")
               for i in range(3)]
    rerank = AsyncMock(side_effect=RuntimeError("unavailable") if error else None,
                       return_value=rankings if rankings is not None else [])
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(vector_search_top_k=20, rag_lean_top_k=top_k, rag_lean_min_rerank_score=floor), raising=False)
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
    rag, rerank = await retrieve(monkeypatch, floor=0, top_k=2, clear_slots=True)
    assert rerank.await_args.kwargs["top_k"] == 2
    assert len(rag.parent_chunks) == 2


@pytest.mark.asyncio
async def test_document_overview_rejects_missing_scores_when_floor_is_enabled(monkeypatch):
    rag, _ = await retrieve(monkeypatch, overview=True, error=True)
    assert not rag.parent_chunks
    assert rag.decision == "lean_relevance_score_missing"
    assert rag.coverage_mode == "bounded_summary"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("document_id", "document_name"),
    [
        ("aviary", "Aviary Care Manual.pdf"),
        ("foundry", "Foundry Safety Manual.pdf"),
    ],
)
@pytest.mark.parametrize(
    ("rankings", "expected_decision"),
    [
        ([], "lean_relevance_score_missing"),
        ([SimpleNamespace(original_index=0, score=float("nan"))], "lean_relevance_score_invalid"),
        (
            [SimpleNamespace(original_index=index, score=0.39) for index in range(3)],
            "lean_relevance_floor",
        ),
    ],
    ids=["missing", "invalid", "below-floor"],
)
async def test_overview_coverage_obeys_enabled_relevance_floor(
    monkeypatch,
    document_id,
    document_name,
    rankings,
    expected_decision,
):
    query = f"Summarize the {document_name.removesuffix('.pdf')}."
    plan = build_query_plan(query)
    plan = replace(
        plan,
        effective_classification=replace(
            plan.effective_classification,
            intent=QueryIntent.DOCUMENT_SUMMARY,
        ),
        answer_spec=AnswerSpecification(
            AnswerShape.SUMMARY,
            operation="summarize",
            scope={"document": document_name.removesuffix(".pdf")},
        ),
        resolved_documents=(AuthorizedDocument(
            id=document_id,
            name=document_name,
            status="ready",
            active_ingestion_run_id="active",
        ),),
    )
    parents = [
        RetrievedParentChunk(
            id=f"{document_id}-{index}",
            document_id=document_id,
            document_name=document_name,
            ingestion_run_id="active",
            chunk_index=index,
            page_start=index,
            text=f"# Section {index}\nMaterial for section {index}.",
        )
        for index in range(1, 4)
    ]
    rerank = AsyncMock(return_value=rankings)
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(
        vector_search_top_k=20,
        rag_lean_top_k=5,
        rag_lean_min_rerank_score=0.4,
    ))
    monkeypatch.setattr(lean, "get_reranker_service", lambda: SimpleNamespace(rerank=rerank))
    monkeypatch.setattr(lean, "search_parent_chunks_hybrid", AsyncMock(return_value=parents))
    monkeypatch.setattr(lean, "fetch_document_overview_chunks", AsyncMock(return_value=[]))
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=lambda: SimpleNamespace(
            embed_query=AsyncMock(return_value=[0.1]),
        ),
    )
    assert result.rag_result.parent_chunks == []
    assert result.rag_result.decision == expected_decision
    assert rerank.await_args.kwargs["top_k"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(("subject", "text"), [
    ("warehouse handling", "Receiving checks cover seals, labels, and pallet counts."),
    ("laboratory operations", "Sample retention and calibration checks are reviewed weekly."),
])
async def test_descriptive_overview_without_document_identity_keeps_ranked_context(
    monkeypatch,
    subject,
    text,
):
    query = f"Summarize the {subject} guidance."
    plan = build_query_plan(query)
    plan = replace(
        plan,
        effective_classification=replace(
            plan.effective_classification,
            intent=QueryIntent.DOCUMENT_SUMMARY,
        ),
        answer_spec=AnswerSpecification(
            AnswerShape.SUMMARY,
            operation="summarize",
            scope={"subject": subject},
        ),
    )
    parents = [RetrievedParentChunk(id="p", document_id="d", text=text)]
    fetch = AsyncMock(return_value=[])
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(
        vector_search_top_k=20,
        rag_lean_top_k=5,
        rag_lean_min_rerank_score=0,
    ))
    monkeypatch.setattr(
        lean,
        "get_reranker_service",
        lambda: SimpleNamespace(rerank=AsyncMock(return_value=[])),
    )
    monkeypatch.setattr(lean, "search_parent_chunks_hybrid", AsyncMock(return_value=parents))
    monkeypatch.setattr(lean, "fetch_document_overview_chunks", fetch)
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=lambda: SimpleNamespace(
            embed_query=AsyncMock(return_value=[0.1]),
        ),
    )
    assert result.rag_result.decision == "lean_ranked_candidates"
    assert result.rag_result.parent_chunks == parents
    assert result.rag_result.coverage_mode == "bounded_summary"
    assert result.rag_result.retrieval_trace["overview_coverage_fallback"] == "authorized_ranked_context"
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_full_overview_without_document_identity_still_refuses_coverage(monkeypatch):
    query = "Summarize the entire document in full."
    plan = build_query_plan(query)
    parents = [RetrievedParentChunk(id="p", document_id="d", text="One isolated excerpt.")]
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(
        vector_search_top_k=20,
        rag_lean_top_k=5,
        rag_lean_min_rerank_score=0,
    ))
    monkeypatch.setattr(lean, "search_parent_chunks_hybrid", AsyncMock(return_value=parents))
    monkeypatch.setattr(lean, "fetch_document_overview_chunks", AsyncMock(return_value=[]))
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=lambda: SimpleNamespace(
            embed_query=AsyncMock(return_value=[0.1]),
        ),
    )
    assert result.rag_result.decision == "lean_document_ownership_unproven"
    assert result.rag_result.parent_chunks == []
