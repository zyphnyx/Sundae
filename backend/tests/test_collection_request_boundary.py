"""Whole-request ownership for the bounded collection shortcut."""
from dataclasses import replace

import pytest

from scripts.evaluate_fresh_answer_boundaries import evaluate
from app.services.query_orchestrator import build_query_plan
from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
from app.services.vector_search import RetrievedParentChunk
from app.services.citation_utils import _binding_satisfies_slot_invariants
from app.services.grounded_answer import finalize_generated_answer
from app.services.query_orchestrator import PlannedRetrieval
from app.services.query_transformer import fallback_transformed_query
from app.services.evidence_slots import collection_request_supported
from scripts.probe_concise_canonical import hydrate


SOURCE = "Required inspection items: camera; tripod; torch."


@pytest.mark.parametrize("query", [
    "List all required inspection items except camera.",
    "Except camera, list all required inspection items.",
    "List all three required inspection items except camera.",
    "List all required inspection items from the other manual.",
    "List all required inspection items and explain their cost.",
    "If I am a visitor, list all required inspection items.",
    "List all required inspection items only for visitors.",
])
def test_unsupported_collection_scope_abstains_without_generic_fallback(query):
    row = evaluate(dict(id="scope", family="collection", query=query,
        sources=[SOURCE], candidate="tripod, torch [1]", expected={"mode": "abstain"}))
    assert row["passed"], row["final"]["answer"]
    assert any(c.kind == "scope.collection"
               for s in build_query_plan(query).evidence_slot_plan.required_slots
               for c in s.source_constraints)


@pytest.mark.parametrize("query", [
    "List all required inspection items.",
    "Please list all required inspection items.",
    "Could you please list all three required inspection items?",
    "List all required inspection items, please.",
])
def test_supported_collection_request_still_answers(query):
    row = evaluate(dict(id="scope", family="collection", query=query,
        sources=[SOURCE], candidate="camera, tripod, torch [1]",
        expected={"mode": "answer", "contains": ["camera", "tripod", "torch"]}))
    assert row["passed"], row["errors"]


def test_canonical_guard_rejects_binding_borrowed_from_unfiltered_request():
    source = RetrievedParentChunk(id="p", document_id="d", text=SOURCE)
    good = build_query_plan("List all required inspection items.").evidence_slot_plan
    bound = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[source], surviving_texts=[SOURCE]), good)
    bad = build_query_plan("List all required inspection items except camera.").evidence_slot_plan
    slot = bad.required_slots[0]
    assert bound.parent_chunks
    for binding in bound.parent_chunks[0].slot_evidence_bindings:
        assert not _binding_satisfies_slot_invariants(
            slot, replace(binding, slot_id=slot.slot_id), source_context_text=SOURCE)

    query = "List all required inspection items except camera."
    bad_plan = build_query_plan(query)
    poisoned_parent = replace(bound.parent_chunks[0], slot_evidence_bindings=tuple(
        replace(b, slot_id=slot.slot_id) for b in bound.parent_chunks[0].slot_evidence_bindings))
    planned = PlannedRetrieval(plan=bad_plan,
        transformed_query=fallback_transformed_query(query, "offline"), query_embedding=[],
        rag_result=RerankedResult(parent_chunks=[poisoned_parent], surviving_texts=[SOURCE]))
    final = finalize_generated_answer("camera, tripod, torch [1]", planned)
    assert not final.parent_chunks


@pytest.mark.parametrize("query,expected", [
    ("List all required inspection items.", True),
    ("List all required inspection items except camera.", False),
])
def test_collection_query_guard_survives_serialization(query, expected):
    slot = build_query_plan(query).evidence_slot_plan.required_slots[0]
    reconstructed = hydrate(type(slot), slot.to_dict())
    assert collection_request_supported(reconstructed) is expected
    # Historical bindings without the original query cannot prove eligibility.
    assert not collection_request_supported(replace(reconstructed, source_constraints=tuple(
        c for c in reconstructed.source_constraints if c.kind != "collection.request")))
