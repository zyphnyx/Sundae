"""Source-complete collection proofs, including reconstructed binding bypasses."""
from dataclasses import replace
import pytest

from scripts.evaluate_fresh_answer_boundaries import evaluate
from app.services.query_orchestrator import build_query_plan, PlannedRetrieval
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import annotate_result_with_slot_plan, RerankedResult
from app.services.vector_search import RetrievedParentChunk
from app.services.grounded_answer import finalize_generated_answer

QUERY = "List all required inspection items."
GOOD = "Required inspection items:\n- camera\n- tripod\n- torch\nOptional: ruler"


@pytest.mark.parametrize("source", [
    "Required inspection items:\n- camera\nNote: clean items before use\n- tripod\n- torch",
    "Required inspection items:\n- camera\n- tripod",
    "Required inspection items:\n- camera\n- tripod unless restricted\nOptional: torch",
    "Required inspection items:\n- camera\n2. tripod\nOptional: torch",
    "Required inspection items: camera; tripod",
    "Required inspection items: camera; tripod.\n- torch",
    "Required inspection items: camera; tripod.\nNote: torch is also required.",
])
def test_unproven_collection_never_returns_partial_answer(source):
    row = evaluate(dict(id="complete", family="collection", query=QUERY,
        sources=[source], candidate="camera [1]", expected={"mode": "abstain"}))
    assert row["passed"], row["final"]["answer"]


@pytest.mark.parametrize("source", [
    GOOD, "Required inspection items: camera; tripod; torch.",
    "Required inspection items:\n  -   camera\n\n* tripod\n• torch\nOptional items: ruler",
])
def test_proven_collection_preserves_every_member_and_exact_offsets(source):
    plan = build_query_plan(QUERY)
    parent = RetrievedParentChunk(id="p", document_id="d", text=source)
    bound = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[parent], surviving_texts=[source]), plan.evidence_slot_plan)
    assert bound.parent_chunks
    bindings = bound.parent_chunks[0].slot_evidence_bindings
    assert {b.raw_surface for b in bindings} == {"camera", "tripod", "torch"}
    for b in bindings:
        assert source[b.start_offset:b.end_offset] == b.raw_surface
    planned = PlannedRetrieval(plan=plan, query_embedding=[], rag_result=bound,
        transformed_query=fallback_transformed_query(QUERY, "offline"))
    final = finalize_generated_answer("camera [1]", planned)
    assert final.parent_chunks
    assert all(word in final.answer for word in ("camera", "tripod", "torch"))
    assert "ruler" not in final.answer


@pytest.mark.parametrize("poison", ["source_interrupted", "binding_subset", "partial_draft"])
def test_reconstructed_collection_cannot_bypass_completeness(poison):
    plan = build_query_plan(QUERY)
    parent = RetrievedParentChunk(id="p", document_id="d", text=GOOD)
    bound = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[parent], surviving_texts=[GOOD]), plan.evidence_slot_plan)
    assert bound.parent_chunks
    parent = bound.parent_chunks[0]
    if poison == "source_interrupted":
        parent = replace(parent, text=GOOD.replace("- tripod", "Note: clean items\n- tripod"))
    elif poison == "binding_subset":
        parent = replace(parent, slot_evidence_bindings=parent.slot_evidence_bindings[:1])
    planned = PlannedRetrieval(plan=plan, query_embedding=[],
        rag_result=RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text]),
        transformed_query=fallback_transformed_query(QUERY, "offline"))
    draft = None
    if poison == "partial_draft":
        from app.services.evidence_slots import CanonicalAnswerDraft, CanonicalClaimDraft, edge_from_slot_binding
        binding = parent.slot_evidence_bindings[0]
        draft = CanonicalAnswerDraft(
            claims=(CanonicalClaimDraft(text="camera", slot_ids=(binding.slot_id,),
                evidence_edges=(edge_from_slot_binding(binding, source_index=1),), source_surface_values=("camera",)),),
            required_slot_ids=plan.evidence_slot_plan.required_slot_ids,
            rendered_answer="camera [1]", operation="extract", completeness_policy="all_required",
        ).to_dict()
    final = finalize_generated_answer("camera [1]", planned, canonical_draft=draft)
    if poison == "partial_draft":
        assert final.parent_chunks
        assert all(word in final.answer for word in ("camera", "tripod", "torch"))
    else:
        assert not final.parent_chunks
