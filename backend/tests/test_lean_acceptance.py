from types import SimpleNamespace

import pytest

from app.services.answer_acceptance import AnswerAcceptanceStatus, SourceQuality
from app.services.lean_acceptance import assess_verified_lean_answer
from app.services.answer_outcome import classify_answer_outcome, AnswerOutcome


def verified(source, **overrides):
    values = dict(grounded=True, citation_valid=True, query_satisfied=True, scope_complete=True,
                  semantic_reviewed=True, partial=False)
    values.update(overrides)
    return SimpleNamespace(answer="A supported fact [1]", parents=(SimpleNamespace(text=source),), **values)


@pytest.mark.parametrize("source", ["Harbor access requires a signed permit.", "Laboratory waste must use a sealed container."])
def test_acceptance_requires_actual_verification(source):
    result = verified(source)
    acceptance = assess_verified_lean_answer(result)
    assert acceptance.passed and acceptance.source_quality is SourceQuality.ACCEPTABLE
    for field in ("grounded", "citation_valid", "query_satisfied"):
        setattr(result, field, False)
        assert assess_verified_lean_answer(result).status is AnswerAcceptanceStatus.FAIL
        setattr(result, field, True)


@pytest.mark.parametrize("source", ["Harbor access requires a signed permit.", "Laboratory waste must use a sealed container."])
def test_partial_reviewed_answer_has_truthful_degraded_scope(source):
    result = verified(source, partial=True, scope_complete=False)
    acceptance = assess_verified_lean_answer(result)
    assert acceptance.status is AnswerAcceptanceStatus.DEGRADED
    assert not acceptance.passed and not acceptance.scope_covered
    assert acceptance.grounded and acceptance.query_satisfied
    assert classify_answer_outcome(answer=result.answer, strategy="lean_validated", acceptance=acceptance) is AnswerOutcome.PARTIAL


def test_review_skipped_cannot_claim_coherence_or_pass():
    acceptance = assess_verified_lean_answer(verified("Harbor permits expire at noon.", semantic_reviewed=False))
    assert acceptance.status is AnswerAcceptanceStatus.DEGRADED
    assert not acceptance.answer_coherent and not acceptance.passed


def test_cited_source_quality_is_measured():
    degraded = assess_verified_lean_answer(verified("Laboratory equipment must be sealed.\nLaboratory equipment must be sealed.\nLaboratory equipment must be sealed."))
    assert degraded.source_quality is SourceQuality.DEGRADED
    assert degraded.status is AnswerAcceptanceStatus.DEGRADED
    assert degraded.source_quality_reasons
    unusable = assess_verified_lean_answer(verified("123 ---"))
    assert unusable.source_quality is SourceQuality.UNUSABLE
    assert unusable.status is AnswerAcceptanceStatus.FAIL
