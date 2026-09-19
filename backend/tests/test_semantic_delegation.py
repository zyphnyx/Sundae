from __future__ import annotations

from dataclasses import replace

import pytest

import app.services.citation_utils as citation_utils
from app.services.answer_spec import build_answer_spec
from app.services.citation_utils import (
    build_server_validated_canonical_draft,
    finalize_grounded_answer_detailed,
    validate_comparison_grounded_claims,
    validate_structural_summary_grounded_claims,
)
from app.services.query_orchestrator import build_query_plan
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent, classify_query


COMPARISON_QUERY = "How do Policy Alpha and Policy Beta differ?"
OPERANDS = ("Policy Alpha", "Policy Beta")
COMPARISON_SOURCES = (
    "Policy Alpha requires records to be retained for 18 months after closure.",
    "Policy Beta: when the audit is complete records may be deleted after 6 months.",
)
COMPARISON_ANSWER = (
    "- Policy Alpha: After closure, records must be kept for 18 months. [1]\n"
    "- Policy Beta: When the audit is complete, records may be deleted after 6 months. [2]"
)


def _parent(index: int, text: str) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=f"parent-{index}",
        document_id=f"doc-{index}",
        document_name=f"doc-{index}.pdf",
        text=text,
        best_child_similarity=0.9,
        best_vector_similarity=0.9,
        best_hybrid_score=0.9,
    )


def _comparison_trace() -> dict[str, object]:
    return {
        "resolution_status": "comparison_coverage_complete",
        "relation": "difference",
        "operands": list(OPERANDS),
        "operand_evidence_ids": [["parent-1"], ["parent-2"]],
        "operand_coverage": [True, True],
        "all_required_operands_covered": True,
    }


def _comparison_validation(
    answer: str,
    sources: tuple[str, str] = COMPARISON_SOURCES,
) -> dict[str, object]:
    return validate_comparison_grounded_claims(
        answer,
        sources,
        comparison_trace=_comparison_trace(),
        source_metadata=[
            _parent(index, source)
            for index, source in enumerate(sources, start=1)
        ],
    )


def test_comparison_paraphrase_and_word_order_use_canonical_support() -> None:
    validation = _comparison_validation(COMPARISON_ANSWER)

    assert validation["accepted"] is True
    assert validation["operand_coverage"] == [True, True]


def test_comparison_finalization_proves_each_operand_claim_once(monkeypatch) -> None:
    original = citation_utils._canonical_supporting_spans
    calls: list[str] = []

    def counted(claim_text, *args, **kwargs):
        calls.append(claim_text)
        return original(claim_text, *args, **kwargs)

    monkeypatch.setattr(citation_utils, "_canonical_supporting_spans", counted)
    spec = build_answer_spec(
        COMPARISON_QUERY,
        classify_query(COMPARISON_QUERY),
    )
    finalized = finalize_grounded_answer_detailed(
        COMPARISON_ANSWER,
        list(COMPARISON_SOURCES),
        source_metadata=[
            _parent(index, source)
            for index, source in enumerate(COMPARISON_SOURCES, start=1)
        ],
        query_text=COMPARISON_QUERY,
        query_intent=QueryIntent.COMPARISON,
        answer_spec=spec,
        comparison_trace=_comparison_trace(),
    )

    assert finalized.answer == COMPARISON_ANSWER
    assert calls == [
        "after closure, records must be kept for 18 months.",
        "when the audit is complete, records may be deleted after 6 months.",
    ]


@pytest.mark.parametrize(
    ("sources", "answer"),
    [
        (
            (
                "Policy Alpha requires archive identifier CFG-101.",
                COMPARISON_SOURCES[1],
            ),
            "- Policy Alpha: Archive identifier CFG-999 is required. [1]\n"
            "- Policy Beta: When the audit is complete, records may be deleted after 6 months. [2]",
        ),
        (
            (
                "Policy Alpha may retain records for 18 months.",
                COMPARISON_SOURCES[1],
            ),
            "- Policy Alpha: Records must be retained for 18 months. [1]\n"
            "- Policy Beta: When the audit is complete, records may be deleted after 6 months. [2]",
        ),
    ],
)
def test_comparison_identifier_and_modality_mutations_fail(
    sources: tuple[str, str],
    answer: str,
) -> None:
    assert _comparison_validation(answer, sources)["accepted"] is False


STRUCTURAL_QUERY = "Summarize section 2"
STRUCTURAL_SOURCE = (
    "Section 2 Retention\n"
    "Policy SEC-101 requires incident records to be retained for 18 months."
)
STRUCTURAL_ANSWER = (
    "Key points:\n"
    "- Section 2 says incident records must be kept for 18 months "
    "(archival policy SEC-101). [1]"
)


def test_structural_english_terminology_is_not_an_independent_veto() -> None:
    assert validate_structural_summary_grounded_claims(
        STRUCTURAL_ANSWER,
        [STRUCTURAL_SOURCE],
        query_text=STRUCTURAL_QUERY,
    )


@pytest.mark.parametrize(
    "answer",
    [
        STRUCTURAL_ANSWER.replace("[1]", "[2]"),
        STRUCTURAL_ANSWER.replace("18 months", "19 months"),
        STRUCTURAL_ANSWER.replace("SEC-101", "SEC-999"),
        STRUCTURAL_ANSWER.replace("must be kept", "must not be kept"),
    ],
)
def test_structural_source_and_factual_mutations_fail(answer: str) -> None:
    assert not validate_structural_summary_grounded_claims(
        answer,
        [STRUCTURAL_SOURCE, "Section 9 Cafeteria\nBreakfast is served daily."],
        query_text=STRUCTURAL_QUERY,
    )


def test_structural_draft_round_trip_reuses_semantic_proof(monkeypatch) -> None:
    plan = build_query_plan(STRUCTURAL_QUERY)
    original = citation_utils._canonical_supporting_spans
    calls: list[str] = []

    def counted(claim_text, *args, **kwargs):
        calls.append(claim_text)
        return original(claim_text, *args, **kwargs)

    monkeypatch.setattr(citation_utils, "_canonical_supporting_spans", counted)
    draft = build_server_validated_canonical_draft(
        STRUCTURAL_ANSWER,
        [STRUCTURAL_SOURCE],
        query_text=STRUCTURAL_QUERY,
        slot_plan=plan.evidence_slot_plan,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        provenance_mode="server_validated_structural_synthesis",
        allow_source_owned_fallback=False,
    )
    assert draft is not None

    finalized = finalize_grounded_answer_detailed(
        STRUCTURAL_ANSWER,
        [STRUCTURAL_SOURCE],
        query_text=STRUCTURAL_QUERY,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
        canonical_draft=draft,
    )

    assert finalized.answer == STRUCTURAL_ANSWER
    assert calls == [
        "Section 2 says incident records must be kept for 18 months "
        "(archival policy SEC-101)."
    ]


def test_structural_draft_with_wrong_source_ownership_is_rejected() -> None:
    plan = build_query_plan(STRUCTURAL_QUERY)
    sources = [
        STRUCTURAL_SOURCE,
        "Section 9 Cafeteria\nBreakfast is served daily.",
    ]
    draft = build_server_validated_canonical_draft(
        STRUCTURAL_ANSWER,
        sources,
        query_text=STRUCTURAL_QUERY,
        slot_plan=plan.evidence_slot_plan,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        provenance_mode="server_validated_structural_synthesis",
        allow_source_owned_fallback=False,
    )
    assert draft is not None
    wrong_edge = replace(draft.claims[0].evidence_edges[0], source_index=2)
    wrong_claim = replace(draft.claims[0], evidence_edges=(wrong_edge,))
    corrupted = replace(draft, claims=(wrong_claim,))

    finalized = finalize_grounded_answer_detailed(
        STRUCTURAL_ANSWER,
        sources,
        query_text=STRUCTURAL_QUERY,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
        canonical_draft=corrupted,
    )

    assert finalized.answer is None
