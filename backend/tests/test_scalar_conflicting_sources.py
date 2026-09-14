"""Conflicting source-owned scalar values must not be resolved by rank."""
import pytest
from scripts.evaluate_fresh_answer_boundaries import evaluate


@pytest.mark.parametrize("sources", [
    ["Shipping fee: 40 credits.", "Shipping fee: 70 credits."],
    ["Operating pressure: 12 bar.", "Operating pressure: 18 bar."],
])
def test_conflicting_scalar_sources_abstain(sources):
    query = "What is the shipping fee?" if "Shipping" in sources[0] else "What is the operating pressure?"
    row = evaluate(dict(id="conflict-development",family="relevance",query=query,
        sources=sources,candidate=sources[0]+" [1]",expected={"mode":"abstain"}))
    assert row["passed"], row["errors"]


def test_repeated_identical_scalar_source_remains_answerable():
    source="Shipping fee: 40 credits."
    row=evaluate(dict(id="duplicate-development",family="relevance",query="What is the shipping fee?",
        sources=[source,source],candidate=source+" [1]",expected={"mode":"answer","contains":["40"]}))
    assert row["passed"], row["errors"]


@pytest.mark.parametrize("serialized", [False, True])
def test_reconstructed_bindings_cannot_choose_one_conflicting_value(serialized):
    from dataclasses import replace
    from app.services.query_orchestrator import build_query_plan, PlannedRetrieval
    from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
    from app.services.vector_search import RetrievedParentChunk
    from app.services.query_transformer import fallback_transformed_query
    from app.services.grounded_answer import finalize_generated_answer
    from app.services.citation_utils import build_slot_owned_canonical_draft
    query = "What is the shipping fee?"
    sources = ["Shipping fee: 40 credits.", "Shipping fee: 70 credits."]
    plan = build_query_plan(query)
    parents = []
    for index, source in enumerate(sources):
        parent = RetrievedParentChunk(id=f"p{index}", document_id=f"d{index}", text=source)
        bound = annotate_result_with_slot_plan(RerankedResult(parent_chunks=[parent],
            surviving_texts=[source]), plan.evidence_slot_plan)
        assert bound.parent_chunks
        parents.extend(replace(p, slot_evidence_bindings=tuple(
            replace(b, source_index=index+1) for b in p.slot_evidence_bindings
        )) for p in bound.parent_chunks)
    draft = build_slot_owned_canonical_draft(query_text=query, source_texts=sources[:1],
        slot_plan=plan.evidence_slot_plan, source_metadata=parents[:1], answer_spec=plan.answer_spec)
    assert draft is not None
    planned = PlannedRetrieval(plan=plan, query_embedding=[],
        transformed_query=fallback_transformed_query(query, "offline"),
        rag_result=RerankedResult(parent_chunks=parents, surviving_texts=sources))
    final = finalize_generated_answer(sources[0]+" [1]", planned,
        canonical_draft=draft.to_dict() if serialized else draft)
    assert not final.parent_chunks
    assert final.rejection_reason == "conflicting_scalar_values"


def test_different_conditions_do_not_prove_a_numerical_contradiction():
    from app.services.evidence_slots import scalar_bindings_have_conflicting_numbers, SlotEvidenceBinding
    from app.services.query_orchestrator import build_query_plan
    slot = build_query_plan("What is the shipping fee?").evidence_slot_plan.required_slots[0]
    bindings = [SlotEvidenceBinding(slot_id=slot.slot_id, evidence_id=str(index),
        source_unit_id=str(index), parent_id=str(index), source_index=index+1,
        raw_surface=source, normalized_surface=source)
        for index,source in enumerate(["Shipping fee: 40 credits for local delivery.",
                                       "Shipping fee: 70 credits for international delivery."])]
    assert not scalar_bindings_have_conflicting_numbers(slot, bindings)
