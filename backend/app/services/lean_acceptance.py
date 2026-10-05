"""Acceptance derived from surviving claim verification and cited source quality."""
from typing import Any

from app.services.answer_acceptance import (
    AnswerAcceptance, AnswerAcceptanceStatus, SourceQuality, assess_source_quality,
)


def assess_verified_lean_answer(result: Any) -> AnswerAcceptance:
    quality = assess_source_quality(tuple(parent.text for parent in result.parents))
    grounded = bool(result.grounded and result.parents and result.answer)
    citations = bool(result.citation_valid and result.parents)
    reviewed = bool(result.semantic_reviewed)
    query_satisfied = bool(result.query_satisfied)
    scope = bool(result.scope_complete and not result.partial)
    coherent = bool(reviewed and grounded and query_satisfied)
    reason = None
    if not grounded or not citations:
        status, reason = AnswerAcceptanceStatus.FAIL, "lean_verification_missing"
    elif quality.quality is SourceQuality.UNUSABLE:
        status, reason = AnswerAcceptanceStatus.FAIL, "source_quality_unusable"
    elif reviewed and not query_satisfied:
        status, reason = AnswerAcceptanceStatus.FAIL, "lean_query_unsatisfied"
    elif not reviewed:
        status, reason = AnswerAcceptanceStatus.DEGRADED, "lean_semantic_review_skipped"
    elif not scope:
        status, reason = AnswerAcceptanceStatus.DEGRADED, "lean_scope_incomplete"
    elif quality.quality is SourceQuality.DEGRADED:
        status, reason = AnswerAcceptanceStatus.DEGRADED, "source_quality_degraded"
    else:
        status = AnswerAcceptanceStatus.PASS
    return AnswerAcceptance(
        grounded=grounded, citation_valid=citations, query_satisfied=query_satisfied,
        scope_covered=scope, answer_coherent=coherent, source_quality=quality.quality,
        status=status, failure_reason=reason, source_quality_score=quality.score,
        source_quality_reasons=quality.reasons,
    )
