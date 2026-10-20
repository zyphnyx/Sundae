"""VERIFIED_DOCUMENT_EMPTY_GLOBAL_POOL: bounded scoped slot recovery."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services import lean_retrieval as retrieval
from app.services.query_orchestrator import (
    build_query_plan,
    build_semantic_query_plan,
    plan_and_retrieve,
    query_plan_from_metadata,
)
from app.services.query_transformer import TransformedQuery
from app.services.semantic_query_planner import (
    AuthorizedDocument,
    PlannedField,
    SemanticDecision,
)
from app.services.vector_search import RetrievedParentChunk


def _embedding():
    return SimpleNamespace(embed_query=AsyncMock(return_value=[0.1]))


def _transform(query: str):
    return TransformedQuery(
        original_query=query, canonical_query=query, lexical_query=query,
        keywords=[], used_llm=False, transform_reason="synthetic_verified_document_recovery",
    )


def _plan(document_id: str, document_name: str, query: str, property_name: str):
    slot = EvidenceSlot(
        slot_id=f"slot-{property_name}", subject=document_name.removesuffix(".pdf"),
        property=property_name, request_text=property_name,
        retrieval_query=f"{document_name} {property_name}",
        requirement=SlotRequirement.REQUIRED, ordinal=0,
    )
    return replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(
            AnswerShape.RECORD, operation="extract", cardinality="one",
            requested_fields=(RequestedField(property_name, property_name, required=True),),
            scope={"subject": document_name.removesuffix(".pdf")},
        ),
        evidence_slot_plan=EvidenceSlotPlan(slots=(slot,)),
        resolved_documents=(AuthorizedDocument(
            id=document_id, name=document_name, status="ready",
            active_ingestion_run_id="active",
        ),),
        verified_document_ids=(document_id,),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("document_id", "document_name", "query", "property_name", "fact"), [
    ("nursery", "Nursery Irrigation Register.pdf",
     "According to Nursery Irrigation Register, when is inspection due?",
     "inspection_due", "Inspection is due on Thursday."),
    ("depot", "Depot Ventilation Handbook.pdf",
     "In Depot Ventilation Handbook, what is the filter interval?",
     "filter_interval", "The filter interval is fourteen days."),
])
async def test_verified_document_recovers_required_slot_when_global_pool_has_only_other_documents(
    monkeypatch, document_id, document_name, query, property_name, fact,
):
    plan = _plan(document_id, document_name, query, property_name)
    outside = RetrievedParentChunk(
        id="outside", document_id="other", document_name="Other Notes.pdf",
        ingestion_run_id="active", text="Unrelated global result.",
    )
    target = RetrievedParentChunk(
        id="target", document_id=document_id, document_name=document_name,
        ingestion_run_id="active", text=fact,
    )
    search = AsyncMock(return_value=[outside])
    fetch = AsyncMock(return_value=[target, outside])

    async def rank(*, passages, top_k, **_kwargs):
        return [SimpleNamespace(original_index=index, score=0.95 - index * 0.01)
                for index in range(min(len(passages), top_k))]

    rerank = AsyncMock(side_effect=rank)
    monkeypatch.setattr(retrieval, "search_parent_chunks_hybrid", search)
    monkeypatch.setattr(retrieval, "fetch_document_overview_chunks", fetch)
    monkeypatch.setattr(retrieval, "get_reranker_service", lambda: SimpleNamespace(rerank=rerank))
    monkeypatch.setattr(retrieval, "get_settings", lambda: SimpleNamespace(
        vector_search_top_k=20, rag_lean_top_k=5, rag_lean_min_rerank_score=0.0,
    ))

    result = await plan_and_retrieve(
        user_query=query, query_plan=plan, organization_id="org", bot_id="bot",
        answer_path="lean", embedding_service_factory=_embedding, transform_fn=_transform,
    )

    assert [parent.id for parent in result.rag_result.parent_chunks] == ["target"]
    assert fetch.await_args.kwargs["document_ids"] == [document_id]
    trace = result.rag_result.retrieval_trace
    assert trace["owned_document_ids"] == [document_id]
    assert trace["empty_global_pool_recovery"] == "required_slot_acquisition"
    assert trace["missing_required_slot_ids"] == []
    assert trace["ownership_proofs_by_parent_id"]["target"]["document_owned"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("proof", [(), ("nursery", "other")])
async def test_empty_global_pool_never_recovers_without_one_request_verified_document(monkeypatch, proof):
    query = "What is the inspection interval?"
    plan = replace(
        _plan("nursery", "Nursery Irrigation Register.pdf", query, "inspection_interval"),
        verified_document_ids=proof,
    )
    outside = RetrievedParentChunk(id="outside", document_id="other", text="Unrelated result.")
    fetch = AsyncMock()
    monkeypatch.setattr(retrieval, "search_parent_chunks_hybrid", AsyncMock(return_value=[outside]))
    monkeypatch.setattr(retrieval, "fetch_document_overview_chunks", fetch)
    monkeypatch.setattr(retrieval, "get_settings", lambda: SimpleNamespace(
        vector_search_top_k=20, rag_lean_top_k=5, rag_lean_min_rerank_score=0.0,
    ))

    result = await plan_and_retrieve(
        user_query=query, query_plan=plan, organization_id="org", bot_id="bot",
        answer_path="lean", embedding_service_factory=_embedding, transform_fn=_transform,
    )

    assert result.rag_result.parent_chunks == []
    assert result.rag_result.decision == "lean_no_scoped_candidates"
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_semantic_plan_persists_only_request_matched_document_identity():
    document = AuthorizedDocument(
        id="aviary", name="Aviary Temperature Register.pdf", status="ready",
        active_ingestion_run_id="active",
    )
    query = "According to Aviary Temperature Register, what is the target range?"

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="fact_qa", operation="extract", answer_shape="scalar",
            cardinality="one", evidence_domains=("document_content",),
            retrieval_query=query, standalone_query=query, subject="aviary",
            requested_fields=(PlannedField("target_range", "target range", True),),
            document_ids=(document.id,), confidence=0.99,
            document_reference_kind="named",
            document_reference_text="Aviary Temperature Register",
        )

    plan = await build_semantic_query_plan(
        query, organization_id="org", bot_id="bot",
        authorized_documents=(document,), semantic_plan_fn=planner,
    )

    assert plan.verified_document_ids == (document.id,)
    restored = query_plan_from_metadata(
        original_query=query, metadata=plan.user_message_metadata,
    )
    assert restored.verified_document_ids == (document.id,)


@pytest.mark.asyncio
async def test_model_selected_inventory_document_is_not_request_identity_proof():
    document = AuthorizedDocument(
        id="boathouse", name="Boathouse Maintenance Log.pdf", status="ready",
        active_ingestion_run_id="active",
    )
    query = "When is the next equipment inspection?"

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="fact_qa", operation="extract", answer_shape="scalar",
            cardinality="one", evidence_domains=("document_content",),
            retrieval_query=query, standalone_query=query, subject="equipment",
            requested_fields=(PlannedField("inspection", "inspection date", True),),
            document_ids=(document.id,), confidence=0.99,
            document_reference_kind="none",
        )

    plan = await build_semantic_query_plan(
        query, organization_id="org", bot_id="bot",
        authorized_documents=(document,), semantic_plan_fn=planner,
    )

    assert plan.resolved_documents == (document,)
    assert plan.verified_document_ids == ()
