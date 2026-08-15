"""Small local-only mutation suite.

Mutations operate on copies of canonical evidence.  They never touch PDFs,
Supabase, ingestion state, or production files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from evaluation.core.models import ActualRun, EvaluationCase
from evaluation.metrics.deterministic import normalize_text


@dataclass(frozen=True)
class MutationVariant:
    mutation_id: str
    description: str
    actual_run: ActualRun


def _copy(actual: ActualRun) -> ActualRun:
    return actual.model_copy(deep=True)


def _heading_whitespace(actual: ActualRun) -> ActualRun:
    result = _copy(actual)
    for evidence in result.retrieved_evidence:
        evidence.text = "  ".join(evidence.text.split())
    return result


def _repeat_irrelevant_context(actual: ActualRun) -> ActualRun:
    result = _copy(actual)
    irrelevant = [evidence for evidence in result.retrieved_evidence if evidence.is_relevant is False]
    result.retrieved_evidence.extend(
        evidence.model_copy(update={"evidence_id": f"{evidence.evidence_id}-duplicate"}, deep=True)
        for evidence in irrelevant
    )
    return result


def _insert_header_footer(actual: ActualRun) -> ActualRun:
    result = _copy(actual)
    for evidence in result.retrieved_evidence:
        evidence.text = f"บริษัทซันเดย์ | หน้า {evidence.provenance.page_start or '?'}\n{evidence.text}\nเอกสารภายใน"
    return result


def _shift_chunk_boundary(actual: ActualRun) -> ActualRun:
    result = _copy(actual)
    for evidence in result.retrieved_evidence:
        words = evidence.text.split(" ", 1)
        if len(words) == 2:
            evidence.text = f"{words[0]}\n{words[1]}"
    return result


def _harmless_ocr_substitution(actual: ActualRun) -> ActualRun:
    result = _copy(actual)
    for evidence in result.retrieved_evidence:
        if evidence.is_relevant is False:
            evidence.text = evidence.text.replace("a", "α", 1)
    return result


def _irrelevant_candidate_order(actual: ActualRun) -> ActualRun:
    result = _copy(actual)
    relevant = [item for item in result.retrieved_evidence if item.is_relevant is not False]
    irrelevant = [item for item in result.retrieved_evidence if item.is_relevant is False]
    result.retrieved_evidence = relevant + list(reversed(irrelevant))
    for rank, evidence in enumerate(result.retrieved_evidence, start=1):
        evidence.rank = rank
    return result


MUTATIONS: dict[str, tuple[str, Callable[[ActualRun], ActualRun]]] = {
    "heading_whitespace": ("vary whitespace in canonical evidence", _heading_whitespace),
    "repeated_irrelevant_context": ("duplicate irrelevant context", _repeat_irrelevant_context),
    "header_footer_insertion": ("insert irrelevant repeated header/footer", _insert_header_footer),
    "chunk_boundary_shift": ("shift canonical chunk boundaries", _shift_chunk_boundary),
    "harmless_ocr_substitution": ("substitute an OCR-like character outside relevant evidence", _harmless_ocr_substitution),
    "irrelevant_candidate_order": ("perturb ordering of irrelevant candidates", _irrelevant_candidate_order),
}


def apply_mutation(actual: ActualRun, mutation_id: str) -> ActualRun:
    try:
        _, transform = MUTATIONS[mutation_id]
    except KeyError as exc:
        raise ValueError(f"unknown evaluation mutation: {mutation_id}") from exc
    return transform(actual)


def build_mutation_variants(actual: ActualRun) -> list[MutationVariant]:
    return [
        MutationVariant(mutation_id=mutation_id, description=description, actual_run=transform(actual))
        for mutation_id, (description, transform) in MUTATIONS.items()
    ]


def compare_invariants(
    case: EvaluationCase,
    baseline: ActualRun,
    variant: ActualRun,
) -> dict[str, bool]:
    """Compare only invariants that have explicit contracts in the case."""

    expected = case.expected_behavior
    baseline_answer = normalize_text(baseline.generated_answer)
    variant_answer = normalize_text(variant.generated_answer)
    checks = {
        "answer_status_preserved": baseline.status == variant.status,
        "answer_text_preserved": not expected.expected_facts or all(
            normalize_text(fact) in variant_answer for fact in expected.expected_facts
        ),
    }
    if expected.expected_structural_scope is not None:
        checks["structural_scope_preserved"] = (
            baseline.structural_trace is not None
            and variant.structural_trace is not None
            and baseline.structural_trace.scope_id == variant.structural_trace.scope_id
        )
    else:
        checks["structural_scope_preserved"] = True
    if expected.expected_abstention is True:
        checks["abstention_preserved"] = baseline_answer == variant_answer
    return checks


__all__ = ["MUTATIONS", "MutationVariant", "apply_mutation", "build_mutation_variants", "compare_invariants"]
