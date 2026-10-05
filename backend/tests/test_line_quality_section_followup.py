"""Synthetic follow-up through real planning/navigation and mocked generation."""
import re
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.evidence_slots import SlotEvidenceBinding
from app.services.grounded_answer import (
    finalize_response_for_path,
    planned_generation_kwargs,
)
from app.services.llm_generator import generate_response
from app.services.locator_navigation import navigate_locator_plan
from app.services.locator_resolver import resolve_locator_plan_with_kind_relaxation_against_parents
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
from app.services.vector_search import ActiveParentPage, RetrievedParentChunk


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "query", "previous_query", "heading", "fact", "document_id",
        "expected_operation",
    ),
    [
        (
            "What does Section 3 say?",
            "Quote Section 1 in full.",
            "3. Returns",
            "Returns require the original receipt.",
            "handbook",
            "explain",
        ),
        (
            "Summarize what Section 3 says.",
            "Quote Section 1 in full.",
            "3. Returns",
            "Returns require the original receipt.",
            "handbook",
            "summarize",
        ),
        (
            "What does Section 7 say?",
            "Quote Section 2 in full.",
            "7. Calibration",
            "Calibration requires a certified reference weight.",
            "laboratory-guide",
            "explain",
        ),
        (
            "Summarize what Section 7 says.",
            "Quote Section 2 in full.",
            "7. Calibration",
            "Calibration requires a certified reference weight.",
            "laboratory-guide",
            "summarize",
        ),
    ],
)
async def test_explicit_section_followup_uses_current_section_with_real_navigation(
    query, previous_query, heading, fact, document_id, expected_operation,
):
    source = f"{heading}\n{fact}"
    slot_id = build_query_plan(query).evidence_slot_plan.required_slot_ids[0]
    bindings = tuple(
        SlotEvidenceBinding(
            slot_id=slot_id,
            evidence_id=f"{document_id}-section",
            source_unit_id=f"{document_id}-section:{start}:{start + len(surface)}",
            parent_id=f"{document_id}-section",
            raw_surface=surface,
            normalized_surface=surface,
            display_surface=surface,
            document_id=document_id,
            start_offset=start,
            end_offset=start + len(surface),
            binding_kind="validated_parent_span",
        )
        for surface, start in ((heading, 0), (fact, len(heading) + 1))
    )
    parent = RetrievedParentChunk(
        id=f"{document_id}-section", document_id=document_id,
        document_name=f"Synthetic {document_id}",
        ingestion_run_id="active-run", chunk_index=0,
        text=source,
        evidence_slot_ids=(slot_id,),
        slot_evidence_bindings=bindings,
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
        user_query=query, previous_query=previous_query,
        organization_id="synthetic-org", bot_id="synthetic-bot",
        transform_fn=AsyncMock(return_value=fallback_transformed_query(query, "offline")),
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        retrieve_fn=AsyncMock(return_value=RerankedResult(parent_chunks=[], surviving_texts=[])),
        locator_resolver_fn=resolve, locator_navigation_fn=navigate,
        context_budget_chars=10000,
    )
    async def select_supported_fact(*_args, **kwargs):
        prompt = kwargs["json"]["messages"][1]["content"]
        evidence = re.search(
            rf"\b(S\d+U\d+)\b[^\n]*{re.escape(fact.rstrip('.'))}",
            prompt,
        )
        assert evidence, prompt
        response = MagicMock()
        response.raise_for_status.return_value = None
        if expected_operation == "summarize":
            content = (
                '{"items":[{"text":"'
                + fact.rstrip(".")
                + '","evidence_ids":["'
                + evidence.group(1)
                + '"]}]}'
            )
        else:
            content = f'{{"selected":["{evidence.group(1)}"]}}'
        response.json.return_value = {
            "message": {"content": content}
        }
        return response

    client = MagicMock()
    client.post = AsyncMock(side_effect=select_supported_fact)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    settings = MagicMock(
        llm_model="synthetic-model",
        ollama_base_url="http://synthetic.invalid",
    )
    generation_trace = {}
    with patch(
        "app.services.llm_generator.get_settings", return_value=settings,
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient", return_value=client,
    ):
        raw_answer = await generate_response(
            **planned_generation_kwargs(
                planned,
                system_prompt=None,
                generation_trace=generation_trace,
            )
        )
    final = await finalize_response_for_path(
        raw_answer,
        planned,
        generation_trace=generation_trace,
    )
    assert planned.plan.history_used is False
    assert planned.plan.standalone_query == query
    assert planned.rag_result.parent_chunks[0].structural_slice_id
    assert planned.rag_result.parent_chunks[0].source_start_offset == 0
    assert planned.rag_result.parent_chunks[0].source_end_offset == len(source)
    assert planned.plan.answer_spec.operation == expected_operation
    client.post.assert_awaited_once()
    payload = client.post.await_args.kwargs["json"]
    if expected_operation == "summarize":
        assert isinstance(payload["format"], dict)
        assert generation_trace["canonical_answer_draft"]
        assert generation_trace["canonical_proof_attempt"]["status"] == "supported"
    else:
        assert payload["format"] == "json"
        assert "canonical_proof_attempt" not in generation_trace
    assert final.parent_chunks, (
        planned.plan.effective_intent, planned.rag_result.decision,
        final.rejection_reason, final.acceptance,
    )
    assert fact.rstrip(".") in final.answer
    assert "[1]" in final.answer
    assert final.acceptance is not None
    assert final.acceptance.status.value == "pass"
    assert all(p.document_id == document_id for p in final.parent_chunks)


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
