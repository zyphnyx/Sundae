"""Real source binding/finalization with synthetic evidence; no model or I/O."""
import pytest

from scripts.evaluate_fresh_answer_boundaries import evaluate


@pytest.mark.parametrize("source", [
    "Harbor pressure: 12 bar. This limit applies only with the valve open.",
    "Laboratory exposure: 4 minutes. This limit applies only with ventilation active.",
])
def test_surface_oracle_ignores_citations_but_rejects_omitted_qualification(source):
    from scripts.evaluate_fresh_answer_boundaries import check_expected
    first, second = source.split(". ", 1)
    expected = {"mode": "answer", "contains": [source]}
    parents = [type("Source", (), {"text": source})()]
    assert not check_expected(expected, f"- {first}. [1]\n- {second} [1]", parents, "validated_model")
    assert any(error.startswith("missing:") for error in check_expected(expected, first + ". [1]", parents, "validated_model"))


def test_matched_child_and_parent_fallback_converge_on_one_exact_span():
    from app.services.query_orchestrator import build_query_plan
    from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
    from app.services.vector_search import MatchedChildChunk, RetrievedParentChunk

    wanted = "Operating pressure: 12 bar."
    source = wanted + " The parking capacity is 40 vehicles."
    child = MatchedChildChunk(id="c", parent_id="p", document_id="d", text=source)
    parent = RetrievedParentChunk(id="p", document_id="d", text=source, matched_children=[child])
    plan = build_query_plan("What is the operating pressure?")
    result = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[parent], surviving_texts=[source]), plan.evidence_slot_plan,
    )
    assert len(result.parent_chunks) == 1
    bindings = result.parent_chunks[0].slot_evidence_bindings
    assert len(bindings) == 1
    assert bindings[0].raw_surface == wanted
    assert source[bindings[0].start_offset:bindings[0].end_offset] == wanted


@pytest.mark.parametrize("query,wanted,extra", [
    ("What is the operating pressure?", "Operating pressure: 12 bar.", "The parking capacity is 40 vehicles."),
    ("What is the sensor resolution?", "Sensor resolution: 0.25 millimeters.", "The warehouse capacity is 90 crates."),
])
@pytest.mark.parametrize("extra_first", [False, True])
def test_scalar_binding_excludes_independent_neighbor(query, wanted, extra, extra_first):
    source = f"{extra} {wanted}" if extra_first else f"{wanted} {extra}"
    row = evaluate({"id": "synthetic", "family": "scalar", "query": query,
        "sources": [source], "candidate": source + " [1]",
        "expected": {"mode": "answer", "contains": [wanted], "forbidden": [extra]}})
    assert row["passed"], row["errors"]
    bindings = row["binding"]["parent_chunks"][0]["slot_evidence_bindings"]
    assert bindings
    for binding in bindings:
        assert binding["raw_surface"] == wanted
        assert source[binding["start_offset"]:binding["end_offset"]] == wanted


@pytest.mark.parametrize("source", [
    "Operating pressure: 12 bar only when the safety valve is open. The parking capacity is 40 vehicles.",
    "Operating pressure: 12 bar. This limit applies only when the safety valve is open.",
    "Operating pressure: 12 bar. However, the pressure must not exceed 8 bar during cleaning.",
    "Operating pressure: 12 bar. The valve must remain open during operation.",
])
def test_scalar_narrowing_preserves_qualifications(source):
    required = source.split(" The parking capacity")[0]
    row = evaluate({"id": "synthetic", "family": "scalar", "query": "What is the operating pressure?",
        "sources": [source], "candidate": source + " [1]",
        "expected": {"mode": "answer_or_abstain", "contains": [required]}})
    assert row["passed"], row["errors"]
    # Even if finalization abstains, narrowing must not have removed a condition.
    for parent in row["binding"]["parent_chunks"]:
        assert all(required in b["raw_surface"] for b in parent["slot_evidence_bindings"])
