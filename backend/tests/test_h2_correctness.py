"""Deterministic H2 correctness regressions across shared production seams."""

from __future__ import annotations

import json

from app.services.answer_spec import (
    AnswerShape,
    AnswerSpecification,
    RequestedField,
    build_answer_spec,
    parse_and_validate_records,
    render_structured_records,
)
from app.services.answer_acceptance import (
    AnswerAcceptanceStatus,
    assess_answer_acceptance,
    direct_answer_relevance_score,
    extract_query_focus_phrases,
)
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    build_extractive_fallback_answer,
    finalize_grounded_answer_detailed,
    validate_extractively_grounded_claims,
)
from app.services.grounded_answer import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    finalize_generated_answer,
)
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk
from app.services.query_transformer import TransformedQuery
from app.services.locator_resolver import resolve_locator_plan_against_parents
from app.utils.document_structure import (
    build_document_structure_indexes,
    build_locator_plan,
)
from app.utils.query_intent import QueryIntent, classify_query
from app.utils.text_normalization import (
    extract_normalized_identifiers,
    normalize_known_ocr_artifacts,
)
from scripts.trace_question import _capture_generation_strategy


def _parent(parent_id: str, chunk_index: int, text: str) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        document_id="doc-h2",
        document_name="h2-fixture.pdf",
        chunk_index=chunk_index,
        text=text,
        page_start=chunk_index + 1,
        page_end=chunk_index + 1,
        ingestion_run_id="run-h2",
    )


def test_soft_hyphen_is_removed_before_identifier_matching():
    assert normalize_known_ocr_artifacts("CI\u00ad102") == "CI102"
    assert extract_normalized_identifiers("CI\u00ad102") == {"CI102"}


def test_numbered_heading_with_visible_section_identity_resolves_bounded_kind():
    parents = (
        _parent("p1", 0, "1. Governance section 1\nControl 01: retain for 7 months."),
        _parent("p2", 1, "2. Governance section 2\nControl 02: retain for 8 months."),
    )
    index = build_document_structure_indexes(parents)[0]

    assert [(anchor.kind, anchor.ordinal) for anchor in index.anchors[:2]] == [
        ("ordinal", "1"),
        ("ordinal", "2"),
    ]
    plan = build_locator_plan("section 1")
    resolved = resolve_locator_plan_against_parents(plan, parents)
    assert resolved.status.value == "resolved"
    assert resolved.resolutions[0].selected[0].kind == "ordinal"
    assert resolved.resolutions[0].reason == "section_ordinal_visible_kind_relaxed"


def test_bare_numbered_heading_without_section_identity_stays_not_found():
    parents = (
        _parent("p1", 0, "1. Governance\nControl 01: retain for 7 months."),
        _parent("p2", 1, "2. Operations\nControl 02: retain for 8 months."),
    )
    plan = build_locator_plan("section 1")
    resolved = resolve_locator_plan_against_parents(plan, parents)

    assert resolved.status.value == "not_found"
    assert resolved.resolutions[0].selected == ()


def test_comparison_plan_preserves_three_operands_and_rejects_four():
    three = classify_query("Compare CI-101, CI-102 and CI-103 by status")
    assert three.intent is QueryIntent.COMPARISON
    assert three.comparison_terms == ("CI-101", "CI-102", "CI-103")
    assert three.comparison_plan is not None and three.comparison_plan.is_valid

    four = classify_query("Compare CI-101, CI-102, CI-103 and CI-104 by status")
    assert four.intent is QueryIntent.COMPARISON
    assert four.comparison_terms is None
    assert four.comparison_plan is not None
    assert four.comparison_plan.status.value == "unsupported_operand_count"


def test_structural_scope_query_uses_bounded_route_without_record_shape():
    query = "Which column contains the South escalation channel?"
    classification = classify_query(query)
    spec = build_answer_spec(query, classification)

    assert classification.intent is QueryIntent.SECTION_LOOKUP
    assert not spec.is_records


def test_unique_record_candidate_repairs_id_and_missing_evidence():
    query = "Which record is Pending, and what is its effective date?"
    spec = build_answer_spec(query, classify_query(query))
    source = (
        "Case Intake Records\n"
        "Record ID: CI\u00ad101\nCustomer: Siam North\nStatus: Approved\n"
        "Effective date: 2026\u00ad07\u00ad01\n\n"
        "Record ID: CI\u00ad102\nCustomer: Blue Harbor\nStatus: Pending\n"
        "Effective date: 2026\u00ad08\u00ad15\n\n"
        "Record ID: CI\u00ad103\nCustomer: Green Valley\nStatus: Rejected\n"
        "Effective date: 2026\u00ad06\u00ad20"
    )
    payload = {
        "records": [
            {"fields": {"name": "Blue Harbor", "date": "2026-08-15"}},
            {"fields": {"name": "Beacon", "date": "N/A"}},
        ]
    }

    result = parse_and_validate_records(json.dumps(payload), spec, [source])
    rendered = render_structured_records(result, spec)

    assert result.records
    assert result.records[0].fields["item"] == "CI102"
    assert result.records[0].evidence["item"] is not None
    assert rendered is not None
    assert "CI102" in rendered and "2026-08-15" in rendered
    assert "Beacon" not in rendered


def test_ambiguous_record_candidate_does_not_fill_an_identifier():
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="extract",
        cardinality="many",
        requested_fields=(
            RequestedField("item", "source item", required=True),
            RequestedField("value", "value", required=True),
        ),
        allow_partial=True,
    )
    source = "Record ID: A\nValue: X\nRecord ID: B\nValue: X"
    payload = {"records": [{"fields": {"value": "X"}}]}

    result = parse_and_validate_records(json.dumps(payload), spec, [source])

    assert not result.records
    assert result.status == "invalid"
    assert "ambiguous_candidate" in str(result.diagnostics)


def test_vertical_table_row_is_bounded_by_requested_columns_and_scope():
    query = "Which queue and target belong to the Central region in the regional service table?"
    spec = build_answer_spec(query, classify_query(query))
    source = (
        "Service Limit Matrix\nPage 2\nRegion\nQueue\nTarget\n"
        "North\nAtlas\n2 hours\nCentral\nBeacon\n4 hours\n"
        "South\nCedar\n6 hours\nREGIONAL SERVICE TABLE\n"
        "Service Limit Matrix\nPage 3\nControl\nFrequency\nEvidence"
    )
    field_keys = {field.key for field in spec.requested_fields}
    assert field_keys == {"queue", "target"}
    payload = {
        "records": [
            {
                "fields": {
                    "queue": "Beacon",
                    "target": "4 hours",
                }
            }
        ]
    }

    result = parse_and_validate_records(json.dumps(payload), spec, [source])
    rendered = render_structured_records(result, spec)

    assert {field.key for field in spec.requested_fields} == {"queue", "target"}
    assert result.status == "complete"
    assert rendered is not None
    assert "Beacon" in rendered and "4 hours" in rendered
    assert "Atlas" not in rendered and "Cedar" not in rendered


def test_semantic_fact_recovery_returns_source_owned_answer():
    query = "What is the maximum lift weight on card WH-204?"
    source = "Warehouse Safety Card Card ID: WH-204 The maximum lift weight is 25 kilograms."
    assert extract_query_focus_phrases(query) == (
        "maximum lift weight",
        "WH204",
    )
    assert direct_answer_relevance_score(query, source) >= 0.60
    classification = classify_query(query)
    spec = build_answer_spec(query, classification)
    assert not spec.is_records, repr(spec)
    assert classification.answer_contract.value == "DIRECT", repr(classification)
    fallback = build_extractive_fallback_answer(query, [source])
    assert fallback is not None, repr(fallback)
    assert fallback == f"- {source} [1]"
    assert validate_extractively_grounded_claims(fallback, [source])
    fallback_acceptance = assess_answer_acceptance(
        query_text=query,
        answer=fallback,
        source_texts=[source],
        grounded=True,
        citation_valid=True,
        scope_covered=True,
        intent=QueryIntent.FACT_QA,
        answer_spec=spec,
    )
    assert fallback_acceptance.status is AnswerAcceptanceStatus.PASS, repr(
        fallback_acceptance
    )
    result = finalize_grounded_answer_detailed(
        "- The card allows a maximum lift of 25 kilograms. [1]",
        [source],
        query_text=query,
        query_intent=QueryIntent.FACT_QA,
    )

    assert result.answer is not None
    assert "25 kilograms" in result.answer
    assert result.acceptance is not None and result.acceptance.passed


def test_empty_generation_fails_closed_without_bounded_answer_replacement():
    query = "What is the delivery window?"
    source = "The target delivery window is 14 calendar days."
    plan = build_query_plan(query)
    parent = _parent("p1", 0, source)
    planned = PlannedRetrieval(
        plan=plan,
        transformed_query=TransformedQuery(
            original_query=query,
            canonical_query=query,
            lexical_query=query,
            keywords=[],
            used_llm=False,
            transform_reason="h2-test",
        ),
        query_embedding=[],
        rag_result=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[source],
            decision="reranked",
            retrieval_count=1,
            evidence_count=1,
        ),
    )

    result = finalize_generated_answer("", planned)

    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
    assert result.has_evidence is False
    assert result.repair_trace.attempted is False


def test_capture_wrapper_does_not_promote_empty_structured_disposition():
    assert _capture_generation_strategy(
        "no_evidence",
        finalization_answer=None,
        record_mode=True,
    ) == "no_evidence"
    assert _capture_generation_strategy(
        "validated_model",
        finalization_answer="- CI102 [1]",
        record_mode=True,
    ) == "structured_record_validation"
