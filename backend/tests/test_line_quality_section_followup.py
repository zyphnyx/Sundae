"""Synthetic follow-up through real planning/navigation; no cloud or model calls."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.grounded_answer import finalize_generated_answer
from app.services.locator_navigation import navigate_locator_plan
from app.services.locator_resolver import resolve_locator_plan_with_kind_relaxation_against_parents
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
from app.services.vector_search import ActiveParentPage, RetrievedParentChunk


@pytest.mark.asyncio
async def test_explicit_section_followup_uses_current_section_with_real_navigation():
    query = "What does Section 3 say?"
    parent = RetrievedParentChunk(
        id="returns", document_id="handbook", document_name="Synthetic handbook",
        ingestion_run_id="active-run", chunk_index=0,
        text="3. Returns\nReturns require the original receipt.",
    )

    async def resolve(plan, **kwargs):
        return resolve_locator_plan_with_kind_relaxation_against_parents(plan, [parent])

    async def fetch_page(**kwargs):
        assert kwargs["anchor"].ingestion_run_id == "active-run"
        return ActiveParentPage(
            parents=(parent,) if kwargs["start_chunk_index"] == 0 else (),
            reached_document_end=True,
        )

    async def navigate(plan, **kwargs):
        return await navigate_locator_plan(plan, fetch_page_fn=fetch_page, **kwargs)

    planned = await plan_and_retrieve(
        user_query=query, previous_query="Quote Section 1 in full.",
        organization_id="synthetic-org", bot_id="synthetic-bot",
        transform_fn=AsyncMock(return_value=fallback_transformed_query(query, "offline")),
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        retrieve_fn=AsyncMock(return_value=RerankedResult(parent_chunks=[], surviving_texts=[])),
        locator_resolver_fn=resolve, locator_navigation_fn=navigate,
        context_budget_chars=10000,
    )
    final = finalize_generated_answer("Returns require the original receipt. [1]", planned)
    assert planned.plan.history_used is False
    assert planned.plan.standalone_query == query
    assert planned.rag_result.parent_chunks[0].structural_slice_id
    assert planned.rag_result.parent_chunks[0].source_start_offset == 0
    assert planned.rag_result.parent_chunks[0].source_end_offset == len(parent.text)
    assert final.parent_chunks, (
        planned.plan.effective_intent, planned.rag_result.decision,
        final.rejection_reason, final.acceptance,
    )
    assert "original receipt" in final.answer
    assert "[1]" in final.answer
    assert all(p.document_id == "handbook" for p in final.parent_chunks)


def test_canonical_navigation_identity_cannot_bind_an_unrelated_ordinal():
    source = "4. Shipping\nShipping is free."
    parent = RetrievedParentChunk(
        id="shipping", document_id="handbook", document_name="Synthetic handbook",
        ingestion_run_id="active-run", chunk_index=1, text=source,
        evidence_provenance=("structural_anchor", "locator_kind_relaxed"),
        structurally_required=True,
        structural_group_ids=("locator:0:handbook:active-run:shipping",),
        structural_scope_id="scope:shipping", structural_slice_id="slice:shipping",
        source_start_offset=0, source_end_offset=len(source),
    )

    result = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[parent], surviving_texts=[source]),
        build_query_plan("What does Section 3 say?").evidence_slot_plan,
    )

    assert result.decision == "required_slot_unavailable"
    assert not result.parent_chunks


def test_kind_relaxed_section_cannot_bind_same_numbered_chapter():
    source = "Chapter 3 Shipping\nShipping is free."
    parent = RetrievedParentChunk(
        id="chapter", document_id="handbook", document_name="Synthetic handbook",
        ingestion_run_id="active-run", chunk_index=1, text=source,
        evidence_provenance=("structural_anchor", "locator_kind_relaxed"),
        structurally_required=True,
        structural_group_ids=("locator:0:handbook:active-run:chapter",),
        structural_scope_id="scope:chapter", structural_slice_id="slice:chapter",
        source_start_offset=0, source_end_offset=len(source),
    )

    result = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[parent], surviving_texts=[source]),
        build_query_plan("What does Section 3 say?").evidence_slot_plan,
    )

    assert result.decision == "required_slot_unavailable"
    assert not result.parent_chunks


def test_kind_relaxed_section_preserves_requested_title():
    source = "3. Shipping\nShipping is free."
    parent = RetrievedParentChunk(
        id="shipping", document_id="handbook", document_name="Synthetic handbook",
        ingestion_run_id="active-run", chunk_index=1, text=source,
        evidence_provenance=("structural_anchor", "locator_kind_relaxed"),
        structurally_required=True,
        structural_group_ids=("locator:0:handbook:active-run:shipping",),
        structural_scope_id="scope:shipping", structural_slice_id="slice:shipping",
        source_start_offset=0, source_end_offset=len(source),
    )
    plan = build_query_plan("What does Section 3 say?").evidence_slot_plan
    slot = plan.required_slots[0]
    named_plan = replace(
        plan,
        slots=(replace(
            slot,
            locator_constraints=(replace(
                slot.locator_constraints[0],
                name="Returns",
            ),),
        ),),
    )

    result = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[parent], surviving_texts=[source]),
        named_plan,
    )

    assert result.decision == "required_slot_unavailable"
    assert not result.parent_chunks
