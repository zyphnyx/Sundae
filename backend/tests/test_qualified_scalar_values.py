"""Offline regressions for qualified temporal and boolean scalar values."""

import pytest

from scripts.evaluate_fresh_answer_boundaries import evaluate


def test_relative_when_window_preserves_its_source_condition() -> None:
    result = evaluate(
        {
            "id": "relative-replacement-window",
            "family": "relevance",
            "query": "When is express replacement available?",
            "sources": [
                "Express replacement is available within 9 days only if the tag remains attached."
            ],
            "candidate": "Express replacement is available within 9 days. [1]",
            "expected": {
                "mode": "answer",
                "contains": ["9", "only if the tag remains attached"],
                "citation_source_contains": "only if",
            },
        }
    )

    assert result["passed"], result
    assert result["binding"]["slot_acquisition_trace"]["states"][0]["status"] == "acquired"


@pytest.mark.parametrize(
    ("query", "source", "candidate", "expected_phrase"),
    (
        (
            "Is calibration optional?",
            "Calibration is not optional.",
            "Calibration is optional. [1]",
            "not optional",
        ),
        (
            "Is protective eyewear required?",
            "Protective eyewear is required.",
            "Protective eyewear is required. [1]",
            "is required",
        ),
        (
            "Is supervisor approval mandatory?",
            "Supervisor approval is mandatory.",
            "Supervisor approval is mandatory. [1]",
            "is mandatory",
        ),
    ),
)
def test_boolean_scalar_vocabulary_is_source_owned(
    query: str,
    source: str,
    candidate: str,
    expected_phrase: str,
) -> None:
    result = evaluate(
        {
            "id": "qualified-boolean-scalar",
            "family": "relevance",
            "query": query,
            "sources": [source],
            "candidate": candidate,
            "expected": {"mode": "answer", "contains": [expected_phrase]},
        }
    )

    assert result["passed"], result


def test_boolean_word_on_neighbor_line_cannot_supply_the_requested_value() -> None:
    result = evaluate(
        {
            "id": "neighbor-boolean-negative",
            "family": "relevance",
            "query": "Is calibration optional?",
            "sources": [
                "Calibration schedule: monthly.\nPackaging review is mandatory."
            ],
            "candidate": "Calibration is optional. [1]",
            "expected": {"mode": "abstain"},
        }
    )

    assert result["passed"], result


def test_scalar_method_uses_body_under_its_active_heading() -> None:
    result = evaluate(
        {
            "id": "headed-scalar-body",
            "family": "coverage",
            "query": "What is the polishing method?",
            "sources": [
                "# Storage\nKeep shields dry.\n# Polishing\nUse a microfiber pad only."
            ],
            "candidate": "Use a microfiber pad only. [1]",
            "expected": {
                "mode": "answer",
                "contains": ["microfiber pad", "only"],
            },
        }
    )

    assert result["passed"], result
    binding = result["binding"]["parent_chunks"][0]["slot_evidence_bindings"][0]
    assert binding["raw_surface"] == "Use a microfiber pad only."
    assert result["injected_sources"][0]["text"][
        binding["start_offset"] : binding["end_offset"]
    ] == binding["raw_surface"]


@pytest.mark.parametrize(
    "source",
    (
        "# Polishing",
        "# Polishing\nPage 2\n# Storage\nUse a microfiber pad only.",
        "# Storage\nUse a microfiber pad only.\n# Polishing",
    ),
)
def test_heading_or_neighboring_section_cannot_become_scalar_method(
    source: str,
) -> None:
    result = evaluate(
        {
            "id": "headed-scalar-negative",
            "family": "coverage",
            "query": "What is the polishing method?",
            "sources": [source],
            "candidate": "Use a microfiber pad only. [1]",
            "expected": {"mode": "abstain"},
        }
    )

    assert result["passed"], result


@pytest.mark.parametrize("serialized", (False, True))
def test_supplied_heading_only_binding_cannot_bypass_scalar_boundary(
    serialized: bool,
) -> None:
    from app.services.evidence_slots import (
        CanonicalAnswerDraft,
        CanonicalClaimDraft,
        SlotEvidenceBinding,
        edge_from_slot_binding,
    )
    from app.services.grounded_answer import finalize_generated_answer
    from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
    from app.services.query_transformer import fallback_transformed_query
    from app.services.rag_pipeline import RerankedResult
    from app.services.vector_search import RetrievedParentChunk

    query = "What is the polishing method?"
    source = "# Polishing\nUse a microfiber pad only."
    plan = build_query_plan(query)
    slot_id = plan.evidence_slot_plan.required_slot_ids[0]
    binding = SlotEvidenceBinding(
        slot_id=slot_id,
        evidence_id="parent-polishing",
        source_unit_id="parent-polishing:span:0:11",
        parent_id="parent-polishing",
        source_index=1,
        raw_surface="# Polishing",
        document_id="doc-polishing",
        start_offset=0,
        end_offset=11,
        binding_kind="validated_parent_span",
        structural_scope_surface=source,
    )
    parent = RetrievedParentChunk(
        id="parent-polishing",
        document_id="doc-polishing",
        text=source,
        slot_evidence_bindings=(binding,),
    )
    draft = CanonicalAnswerDraft(
        claims=(
            CanonicalClaimDraft(
                text="# Polishing",
                slot_ids=(slot_id,),
                evidence_edges=(edge_from_slot_binding(binding, source_index=1),),
                source_surface_values=("# Polishing",),
            ),
        ),
        required_slot_ids=(slot_id,),
        rendered_answer="- # Polishing [1]",
        operation="extract",
        completeness_policy="all_required",
    )
    planned = PlannedRetrieval(
        plan=plan,
        transformed_query=fallback_transformed_query(query, "offline"),
        query_embedding=[],
        rag_result=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[source],
        ),
    )

    final = finalize_generated_answer(
        "Polishing [1]",
        planned,
        canonical_draft=draft.to_dict() if serialized else draft,
    )

    assert not final.parent_chunks
    assert "[1]" not in final.answer
