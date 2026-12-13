"""Canonical grounded-answer execution shared by production and evaluation.

Routers own authentication, persistence, and channel-specific formatting.  This
module owns the quality-sensitive path from query planning through final
grounding so offline evaluators cannot silently drift away from production.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Mapping

from app.core.config import get_settings
from app.services.answer_acceptance import (
    AnswerAcceptance,
    AnswerAcceptanceStatus,
    failed_answer_acceptance,
    SourceQuality,
)
from app.services.answer_rollout import choose_answer_path
from app.services.answer_outcome import AnswerOutcome, classify_answer_outcome, planner_retry_metadata, retry_metadata
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    build_extractive_fallback_answer,
    build_structured_table_projection,
    canonical_candidate_fingerprint,
    finalize_grounded_answer_detailed,
)
from app.services.evidence_slots import (
    CanonicalAnswerDraft,
    ClaimEvidenceAnswer,
    RepairTrace,
)
from app.services.llm_generator import (
    FALLBACK_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    build_clarification_response,
    generate_response,
    normalize_grounded_refusal,
)
from app.services.refusal_utils import is_pure_refusal, strip_refusal_citations
from app.services.query_orchestrator import (
    PlannedRetrieval,
    QueryPlan,
    plan_and_retrieve,
)
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import StructuralReasonCode
from app.utils.query_intent import AnswerContract


from app.services.answer_presentation import (
    STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE, STRUCTURAL_GENERATION_FAILED_MESSAGE,
    LEAN_ANSWER_TOO_LONG_MESSAGE, INSUFFICIENT_EVIDENCE_MESSAGE,
    SOURCE_QUALITY_DEGRADED_MESSAGE, PRESENTATION_REPAIR_REQUIRED_MESSAGE,
    SOURCE_QUALITY_WARNING, _TABLE_PROJECTION_FAILURE_MESSAGES,
    _format_missing_boundary_note, _is_meaningful_slot_label,
    answer_message, lean_error_message,
)

from app.services.system_notices import SystemNotice

PlanAndRetrieveFn = Callable[..., Awaitable[PlannedRetrieval]]
GenerateResponseFn = Callable[..., Awaitable[str]]


@dataclass(frozen=True)
class GroundedAnswerTimings:
    """Wall-clock timings captured at the canonical quality seams."""

    planning_seconds: float
    generation_seconds: float
    finalization_seconds: float
    total_seconds: float


@dataclass(frozen=True)
class FinalizedGeneratedAnswer:
    """A raw model response after Sundae's fail-closed grounding policy."""

    answer: str
    parent_chunks: tuple[RetrievedParentChunk, ...]
    strategy: GroundedAnswerStrategy
    rejection_reason: str | None = None
    acceptance: AnswerAcceptance | None = None
    claim_answer: ClaimEvidenceAnswer | None = None
    repair_trace: RepairTrace = RepairTrace()
    canonical_draft: CanonicalAnswerDraft | None = None
    outcome: AnswerOutcome | None = None
    system_notices: tuple[SystemNotice, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcome", classify_answer_outcome(
            answer=self.answer, strategy=self.strategy,
            rejection_reason=self.rejection_reason, acceptance=self.acceptance,
            outcome=self.outcome,
        ))

    @property
    def has_evidence(self) -> bool:
        return bool(self.parent_chunks)


@dataclass(frozen=True)
class GroundedTurnResult:
    """Complete, inspectable result of one canonical Sundae answer turn."""

    answer: str
    planned: PlannedRetrieval
    parent_chunks: tuple[RetrievedParentChunk, ...]
    answer_strategy: GroundedAnswerStrategy
    answer_rejection_reason: str | None
    timings: GroundedAnswerTimings
    answer_acceptance: AnswerAcceptance | None = None
    claim_answer: ClaimEvidenceAnswer | None = None
    repair_trace: RepairTrace = RepairTrace()
    canonical_draft: CanonicalAnswerDraft | None = None
    raw_answer: str | None = None
    generation_trace: dict[str, Any] = field(default_factory=dict)
    outcome: AnswerOutcome | None = None
    system_notices: tuple[SystemNotice, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcome", classify_answer_outcome(
            answer=self.answer, strategy=self.answer_strategy,
            rejection_reason=self.answer_rejection_reason,
            acceptance=self.answer_acceptance, outcome=self.outcome,
        ))

    @property
    def surviving_texts(self) -> list[str]:
        return self.planned.rag_result.surviving_texts

    @property
    def has_evidence(self) -> bool:
        return bool(self.parent_chunks)


def private_grounded_trace_metadata(
    planned: PlannedRetrieval,
    *,
    claim_answer: ClaimEvidenceAnswer | None,
    repair_trace: RepairTrace,
    canonical_draft: CanonicalAnswerDraft | None = None,
    generation_trace: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Private reconstruction details; never persist through public channels."""

    rag_result = planned.rag_result
    slot_trace = getattr(rag_result, "slot_acquisition_trace", None)
    comparison_trace = getattr(rag_result, "comparison_trace", None)
    return {
        "answer_path": getattr(planned, "answer_path", "legacy"),
        "answer_path_requested": (generation_trace or {}).get(
            "answer_path_requested", getattr(planned, "answer_path", "legacy")
        ),
        "lean_support": (generation_trace or {}).get("lean_support"),
        "lean_partial": (generation_trace or {}).get("lean_partial"),
        "lean_ollama": (generation_trace or {}).get("lean_ollama"),
        "lean_budget": (generation_trace or {}).get("lean_budget"),
        "lean_retry": retry_metadata(generation_trace or {}),
        "lean_stage_seconds": (generation_trace or {}).get("lean_stage_seconds"),
        "lean_stage_timings_ms": (generation_trace or {}).get("lean_stage_timings_ms"),
        "lean_final_error": (generation_trace or {}).get("lean_final_error"),
        "lean_context_budget_status": rag_result.context_budget_status,
        "lean_context_selected_count": len(rag_result.parent_chunks),
        "lean_context_chars_used": rag_result.context_chars_used,
        "lean_dropped_reasons": [reason for _, reason in (generation_trace or {}).get("lean_dropped_claims", ())],
        "lean_context_omitted_count": len(rag_result.context_omitted_parent_ids),
        "evidence_slot_plan": planned.plan.evidence_slot_plan.to_dict(),
        "slot_acquisition": (
            slot_trace.to_dict() if slot_trace is not None else None
        ),
        "claim_evidence": (
            claim_answer.to_dict() if claim_answer is not None else None
        ),
        "repair": repair_trace.to_dict(),
        "canonical_answer_draft": (
            canonical_draft.to_dict() if canonical_draft is not None else None
        ),
        "comparison_evidence": (
            comparison_trace.to_dict()
            if comparison_trace is not None
            else None
        ),
        "structural_navigation": {
            "status": getattr(rag_result, "structural_navigation_status", None),
            "reason_code": getattr(rag_result, "structural_reason_code", None),
        },
        "structural_recovery": {
            "status": rag_result.structural_recovery_status,
            "reason": rag_result.structural_recovery_reason,
        },
    }


def grounded_trace_metadata(
    planned: PlannedRetrieval, *, claim_answer: ClaimEvidenceAnswer | None,
    repair_trace: RepairTrace, canonical_draft: CanonicalAnswerDraft | None = None,
    generation_trace: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Public operational counters and codes, without claims or source spans."""
    trace = generation_trace or {}
    rag = planned.rag_result
    slot_trace = getattr(rag, "slot_acquisition_trace", None)
    spec = planned.plan.evidence_slot_plan
    def selected(items, keys):
        return [{key: item[key] for key in keys if key in item} for item in items or () if isinstance(item, Mapping)]
    support = trace.get("lean_support")
    if isinstance(support, Mapping):
        support = {key: support[key] for key in ("supported", "scope_complete", "query_satisfied") if key in support}
    return {
        "answer_path": getattr(planned, "answer_path", "legacy"),
        "answer_path_requested": trace.get("answer_path_requested", getattr(planned, "answer_path", "legacy")),
        "lean_support": support, "lean_partial": trace.get("lean_partial"),
        "lean_ollama": selected(trace.get("lean_ollama"), ("stage", "model", "num_ctx", "estimated_prompt_tokens", "requested_output_tokens", "available_output_tokens", "budget_limited", "output_token_budget", "prompt_eval_count", "eval_count", "finish_reason", "estimated_output_tokens")),
        "lean_budget": selected(trace.get("lean_budget"), ("stage", "estimated_prompt_tokens", "requested_output_tokens", "available_output_tokens", "status")),
        "lean_retry": retry_metadata(trace),
        "lean_stage_seconds": trace.get("lean_stage_seconds"),
        "lean_stage_timings_ms": trace.get("lean_stage_timings_ms"),
        "lean_final_error": {key: (trace.get("lean_final_error") or {}).get(key) for key in ("stage", "category", "code")} if trace.get("lean_final_error") else None,
        "lean_context_budget_status": rag.context_budget_status,
        "lean_context_selected_count": len(rag.parent_chunks),
        "lean_context_chars_used": rag.context_chars_used,
        "lean_context_omitted_count": len(rag.context_omitted_parent_ids),
        "lean_dropped_reasons": [reason for _, reason in trace.get("lean_dropped_claims", ())],
        "evidence_slot_plan": {"operation": spec.operation, "required_count": len(spec.required_slots), "completeness_policy": spec.completeness_policy},
        "slot_acquisition": {"all_required_acquired": slot_trace.all_required_acquired, "unavailable_count": len(slot_trace.unavailable_slot_ids)} if slot_trace is not None else None,
        "claim_evidence": {"claim_count": len(claim_answer.claims), "completeness": claim_answer.completeness} if claim_answer is not None else None,
        "canonical_answer_draft": {"claim_count": len(canonical_draft.claims), "disposition": canonical_draft.disposition} if canonical_draft is not None else None,
        "repair": repair_trace.to_dict(),
        "structural_navigation": {"status": getattr(rag, "structural_navigation_status", None), "reason_code": getattr(rag, "structural_reason_code", None)},
        "structural_recovery": {"status": rag.structural_recovery_status, "reason": rag.structural_recovery_reason},
    }


def _proven_structure_failure(
    planned: PlannedRetrieval,
    *, require_document_identity: bool = False,
) -> tuple[str, str] | None:
    """Map proven structure failures without claiming the content is absent."""

    navigation = getattr(planned, "structural_navigation", None)
    if navigation is None:
        return None
    if require_document_identity:
        parents = planned.rag_result.parent_chunks
        proofs = (planned.rag_result.retrieval_trace or {}).get('ownership_proofs_by_parent_id', {})
        documents = {document.id: document for document in planned.plan.resolved_documents}
        if not parents or not all(
            (proof := (
                proofs.get(getattr(parent, "structural_slice_id", None) or "")
                or proofs.get(parent.id, {})
            )).get('accepted') is True
            and proof.get('document_owned') is True
            and proof.get('parent_id') == parent.id
            and proof.get('document_id') == parent.document_id
            and proof.get('ingestion_run_id') == parent.ingestion_run_id
            and proof.get('scope') == dict(planned.plan.answer_spec.scope if planned.plan.answer_spec else {})
            and bool(parent.ingestion_run_id)
            and (not documents or (parent.document_id in documents
                 and documents[parent.document_id].active_ingestion_run_id == parent.ingestion_run_id))
            for parent in parents
        ):
            return None
    reason_code = navigation.reason_code
    if reason_code is StructuralReasonCode.STRUCTURE_BOUNDARY_INCOMPLETE:
        return STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE, reason_code.value
    if reason_code in {
        StructuralReasonCode.STRUCTURE_FOUND,
        StructuralReasonCode.STRUCTURE_TOO_LARGE_FOR_SINGLE_PASS,
    } or any(group.parent_chunks for group in navigation.groups):
        return (
            STRUCTURAL_GENERATION_FAILED_MESSAGE,
            StructuralReasonCode.GENERATION_VALIDATION_FAILED.value,
        )
    return None


def finalize_generated_answer(
    raw_answer: str,
    planned: PlannedRetrieval,
    *,
    canonical_draft: CanonicalAnswerDraft | dict[str, Any] | None = None,
    canonical_proof_attempt: Mapping[str, Any] | None = None,
) -> FinalizedGeneratedAnswer:
    """Apply the one production grounding policy to generated text.

    Source metadata is cleared whenever the response is a refusal, a transport
    fallback, or rejected by the finalizer.  This keeps delivery channels and
    quality reports from presenting unused evidence as an answer citation.
    """

    direct_answer = getattr(planned.plan, "direct_answer", None)
    if direct_answer:
        return FinalizedGeneratedAnswer(
            answer=direct_answer,
            parent_chunks=(),
            strategy=(
                GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION
                if planned.plan.answer_contract is AnswerContract.CLARIFY
                else GroundedAnswerStrategy.SYSTEM_METADATA
            ),
        )

    if planned.plan.answer_contract is AnswerContract.CLARIFY:
        return FinalizedGeneratedAnswer(
            answer=build_clarification_response(
                planned.plan.standalone_query,
                locator_plan=planned.locator_plan,
            ),
            parent_chunks=(),
            strategy=GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION,
            canonical_draft=(
                canonical_draft
                if isinstance(canonical_draft, CanonicalAnswerDraft)
                else None
            ),
        )

    raw_candidate = raw_answer.strip() or FALLBACK_MESSAGE
    prior_semantic_proof = None
    if canonical_proof_attempt is not None:
        proof_fingerprint = str(
            canonical_proof_attempt.get("candidate_fingerprint") or ""
        )
        proof_status = str(canonical_proof_attempt.get("status") or "")
        if (
            proof_fingerprint == canonical_candidate_fingerprint(raw_candidate)
            and proof_status in {"supported", "rejected"}
        ):
            prior_semantic_proof = proof_status

    answer = normalize_grounded_refusal(
        raw_candidate,
        citation_count=len(planned.rag_result.surviving_texts),
        query_text=planned.plan.standalone_query,
    )
    finalization_source_texts = list(planned.rag_result.surviving_texts)
    finalization_parent_chunks = tuple(planned.rag_result.parent_chunks)

    # Exact row-key projection outranks fuzzy retrieval order and model prose.
    # Rebuild against the single matched parent so the user-visible citation
    # is [1] and the UI exposes only the source that actually proved the row.
    table_projection = build_structured_table_projection(
        query_text=planned.plan.standalone_query,
        source_texts=finalization_source_texts,
        slot_plan=getattr(planned.plan, "evidence_slot_plan", None),
        source_metadata=finalization_parent_chunks,
    )
    if table_projection is not None and table_projection.failure_reason:
        ambiguous = table_projection.failure_reason == "table_row_ambiguous"
        return FinalizedGeneratedAnswer(
            answer=_TABLE_PROJECTION_FAILURE_MESSAGES.get(
                table_projection.failure_reason, INSUFFICIENT_EVIDENCE_MESSAGE
            ),
            parent_chunks=(),
            strategy=(
                GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION
                if ambiguous else GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
            ),
            rejection_reason=table_projection.failure_reason,
            acceptance=failed_answer_acceptance(table_projection.failure_reason),
        )
    if table_projection is not None:
        selected_index = table_projection.source_index - 1
        if (
            0 <= selected_index < len(finalization_source_texts)
            and selected_index < len(finalization_parent_chunks)
        ):
            selected_text = finalization_source_texts[selected_index]
            selected_parent = finalization_parent_chunks[selected_index]
            scoped_projection = build_structured_table_projection(
                query_text=planned.plan.standalone_query,
                source_texts=[selected_text],
                slot_plan=getattr(planned.plan, "evidence_slot_plan", None),
                source_metadata=(selected_parent,),
            )
            if scoped_projection is not None and scoped_projection.draft is not None:
                finalization_source_texts = [selected_text]
                finalization_parent_chunks = (selected_parent,)
                canonical_draft = scoped_projection.draft
                answer = scoped_projection.draft.rendered_answer

    is_refusal = (
        answer in {NO_EVIDENCE_MESSAGE, FALLBACK_MESSAGE}
        or is_pure_refusal(
            answer,
            citation_count=len(planned.rag_result.surviving_texts),
            query_text=planned.plan.standalone_query,
        )
    )
    evidence_slot_plan = getattr(planned.plan, "evidence_slot_plan", None)
    if is_refusal:
        structural_failure = _proven_structure_failure(planned)
        if structural_failure is not None:
            message, reason = structural_failure
            return FinalizedGeneratedAnswer(
                answer=message,
                parent_chunks=(),
                strategy=GroundedAnswerStrategy.STRUCTURE_STATUS,
                rejection_reason=reason,
                acceptance=failed_answer_acceptance(reason),
                canonical_draft=(
                    canonical_draft
                    if isinstance(canonical_draft, CanonicalAnswerDraft)
                    else None
                ),
            )

    finalization = finalize_grounded_answer_detailed(
        answer,
        finalization_source_texts,
        source_metadata=finalization_parent_chunks,
        query_text=planned.plan.standalone_query,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=getattr(planned.plan, "answer_spec", None),
        evidence_slot_plan=getattr(
            planned.plan,
            "evidence_slot_plan",
            None,
        ),
        comparison_trace=getattr(planned.rag_result, "comparison_trace", None),
        canonical_draft=canonical_draft,
        prior_semantic_proof=prior_semantic_proof,
    )
    if finalization.strategy is GroundedAnswerStrategy.VALID_REFUSAL:
        return FinalizedGeneratedAnswer(
            answer=finalization.answer,
            parent_chunks=(),
            strategy=GroundedAnswerStrategy.VALID_REFUSAL,
            rejection_reason=None,
            acceptance=finalization.acceptance,
            claim_answer=None,
            repair_trace=RepairTrace(),
            canonical_draft=None,
        )

    used_extractive_fallback = False
    proof_recovery_reasons = {
        "canonical_semantic_proof_rejected",
        "canonical_support_state_unavailable",
        "claim_not_exactly_grounded",
        "invalid_canonical_draft",
        "missing_canonical_proof",
        "missing_or_invalid_citation",
    }
    if (
        finalization is not None
        and finalization.answer is None
        and finalization.rejection_reason in proof_recovery_reasons
    ):
        # The generated candidate remains rejected. Recovery selects a new,
        # bounded source-owned candidate and materializes its literal proof
        # exactly once; it never retries the rejected semantics under another
        # support policy.
        fallback_answer = build_extractive_fallback_answer(
            planned.plan.standalone_query,
            finalization_source_texts,
            answer_spec=getattr(planned.plan, "answer_spec", None),
            evidence_slot_plan=getattr(
                planned.plan,
                "evidence_slot_plan",
                None,
            ),
            source_metadata=finalization_parent_chunks,
        )
        if fallback_answer is not None:
            fallback_finalization = finalize_grounded_answer_detailed(
                fallback_answer,
                finalization_source_texts,
                source_metadata=finalization_parent_chunks,
                query_text=planned.plan.standalone_query,
                query_intent=planned.plan.effective_intent,
                answer_contract=planned.plan.answer_contract,
                answer_spec=getattr(planned.plan, "answer_spec", None),
                evidence_slot_plan=getattr(
                    planned.plan,
                    "evidence_slot_plan",
                    None,
                ),
                comparison_trace=getattr(
                    planned.rag_result,
                    "comparison_trace",
                    None,
                ),
                canonical_draft=None,
                literal_fallback=True,
            )
            if fallback_finalization.answer is not None:
                finalization = fallback_finalization
                used_extractive_fallback = not is_refusal

    coverage_mode = (
        getattr(evidence_slot_plan, "coverage_mode", None)
        or getattr(planned.rag_result, "coverage_mode", None)
    )
    if is_refusal and not (
        finalization is not None
        and finalization.answer is not None
        and finalization.canonical_draft is not None
        and finalization.claim_answer is not None
        and finalization.claim_answer.accepted
    ):
        if coverage_mode in {"bounded_summary", "full_summary"}:
            return FinalizedGeneratedAnswer(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                parent_chunks=(),
                strategy=GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
                rejection_reason="query_not_satisfied",
                acceptance=failed_answer_acceptance("incomplete_unsafe"),
                canonical_draft=(
                    canonical_draft
                    if isinstance(canonical_draft, CanonicalAnswerDraft)
                    else None
                ),
            )
        no_content_answer = getattr(planned.plan, "no_content_answer", None)
        return FinalizedGeneratedAnswer(
            answer=(
                no_content_answer or NO_EVIDENCE_MESSAGE
                if answer == NO_EVIDENCE_MESSAGE
                else INSUFFICIENT_EVIDENCE_MESSAGE
            ),
            parent_chunks=(),
            strategy=(
                GroundedAnswerStrategy.SYSTEM_METADATA
                if no_content_answer and answer == NO_EVIDENCE_MESSAGE
                else GroundedAnswerStrategy.NO_EVIDENCE
                if answer == NO_EVIDENCE_MESSAGE
                else GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
            ),
            acceptance=failed_answer_acceptance("no_generated_answer"),
            canonical_draft=(
                canonical_draft
                if isinstance(canonical_draft, CanonicalAnswerDraft)
                else None
            ),
        )

    # Ordinary answers are always checked; refusals reach here only after
    # passing their stronger recovery contract above.
    assert finalization is not None
    if finalization.answer is None:
        strategy = finalization.strategy
        reason = finalization.rejection_reason
        acceptance = finalization.acceptance
        if strategy is GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED:
            rejection_message = SOURCE_QUALITY_DEGRADED_MESSAGE
        elif strategy is GroundedAnswerStrategy.PRESENTATION_REPAIR_REQUIRED:
            rejection_message = PRESENTATION_REPAIR_REQUIRED_MESSAGE
        elif strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE:
            rejection_message = INSUFFICIENT_EVIDENCE_MESSAGE
        else:
            structural_failure = _proven_structure_failure(planned)
            if structural_failure is not None:
                rejection_message, reason = structural_failure
                strategy = GroundedAnswerStrategy.STRUCTURE_STATUS
                acceptance = acceptance or failed_answer_acceptance(reason)
            elif finalization_source_texts:
                rejection_message = INSUFFICIENT_EVIDENCE_MESSAGE
                strategy = GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
            else:
                rejection_message = (
                    getattr(planned.plan, "no_content_answer", None)
                    or NO_EVIDENCE_MESSAGE
                )
        if coverage_mode == "full_summary":
            rejection_message = INSUFFICIENT_EVIDENCE_MESSAGE
            strategy = GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
            reason = "query_not_satisfied"
            acceptance = failed_answer_acceptance("incomplete_unsafe")
        return FinalizedGeneratedAnswer(
            answer=rejection_message,
            parent_chunks=(),
            strategy=strategy,
            rejection_reason=reason,
            acceptance=acceptance,
            claim_answer=finalization.claim_answer,
            repair_trace=finalization.repair_trace,
            canonical_draft=finalization.canonical_draft,
        )

    coverage_mode = (
        getattr(evidence_slot_plan, "coverage_mode", None)
        or getattr(planned.rag_result, "coverage_mode", None)
    )
    omitted_topics = (
        getattr(evidence_slot_plan, "omitted_topic_ids", ())
        or getattr(planned.rag_result, "omitted_topic_ids", ())
    )
    if (
        coverage_mode == "full_summary"
        and (
            planned.rag_result.decision == "document_coverage_salient_subset"
            or bool(omitted_topics)
        )
    ):
        return FinalizedGeneratedAnswer(
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            parent_chunks=(),
            strategy=GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
            rejection_reason="query_not_satisfied",
            acceptance=failed_answer_acceptance("incomplete_unsafe"),
            claim_answer=finalization.claim_answer,
            repair_trace=finalization.repair_trace,
            canonical_draft=finalization.canonical_draft,
        )

    delivered_answer = finalization.answer
    if (
        finalization.acceptance is not None
        and finalization.acceptance.status is AnswerAcceptanceStatus.DEGRADED
    ):
        delivered_answer = f"{SOURCE_QUALITY_WARNING}\n{delivered_answer}"
    claim_answer = finalization.claim_answer
    if (
        claim_answer is not None
        and claim_answer.partial_delivery_allowed
        and claim_answer.missing_slot_ids
    ):
        boundary_note = _format_missing_boundary_note(
            claim_answer.missing_slot_ids,
            evidence_slot_plan,
        )
        if boundary_note and "ข้อจำกัดของข้อมูล" not in delivered_answer:
            delivered_answer = f"{delivered_answer.rstrip()}{boundary_note}"
    omitted_topics = (
        getattr(evidence_slot_plan, "omitted_topic_ids", ())
        or getattr(planned.rag_result, "omitted_topic_ids", ())
    )
    if coverage_mode == "bounded_summary" and omitted_topics:
        boundary_note = _format_missing_boundary_note(
            omitted_topics,
            evidence_slot_plan,
        )
        if boundary_note and "ข้อจำกัดของข้อมูล" not in delivered_answer:
            delivered_answer = f"{delivered_answer.rstrip()}{boundary_note}"
    return FinalizedGeneratedAnswer(
        answer=delivered_answer,
        parent_chunks=(
            ()
            if finalization.strategy is GroundedAnswerStrategy.VALID_REFUSAL
            else finalization_parent_chunks
        ),
        strategy=(
            finalization.strategy
            if finalization.strategy is GroundedAnswerStrategy.VALID_REFUSAL
            else GroundedAnswerStrategy.EXTRACTIVE_FALLBACK
            if used_extractive_fallback
            else finalization.strategy
        ),
        rejection_reason=finalization.rejection_reason,
        acceptance=finalization.acceptance,
        claim_answer=finalization.claim_answer,
        repair_trace=finalization.repair_trace,
        canonical_draft=finalization.canonical_draft,
    )


def planned_generation_kwargs(
    planned: PlannedRetrieval,
    *,
    system_prompt: str | None,
    generation_trace: dict[str, Any],
) -> dict[str, Any]:
    """Project an existing plan into generation without reinterpreting it.

    Used by Web streaming and the shared Web/LINE executor. Preserve source
    objects and trace identity so generation diagnostics reach finalization.
    """
    _record_planner_retry(planned, generation_trace)
    kwargs: dict[str, Any] = {
        "user_query": planned.plan.standalone_query,
        "retrieved_contexts": planned.rag_result.surviving_texts,
        "retrieved_sources": planned.rag_result.parent_chunks,
        "system_prompt": system_prompt,
        "query_intent": planned.plan.effective_intent,
        "answer_contract": planned.plan.answer_contract,
        "structured_acquisition_trace": generation_trace,
    }
    context_budget = getattr(planned.rag_result, "context_budget_chars", 0)
    if context_budget:
        kwargs["context_max_chars"] = context_budget
    answer_spec = getattr(planned.plan, "answer_spec", None)
    if answer_spec is not None:
        kwargs["answer_spec"] = answer_spec
    evidence_slot_plan = getattr(planned.plan, "evidence_slot_plan", None)
    if evidence_slot_plan is not None:
        kwargs["evidence_slot_plan"] = evidence_slot_plan
    return kwargs


def _record_planner_retry(planned: PlannedRetrieval, trace: dict[str, Any]) -> None:
    retry = planner_retry_metadata(getattr(planned.plan, "planner_retry", None))
    if retry is not None:
        trace["planner_retry"] = retry


async def execute_grounded_turn(
    *,
    user_query: str,
    organization_id: str,
    bot_id: str,
    session_id: str | None = None,
    platform_user_id: str | None = None,
    previous_query: str | None = None,
    query_plan: QueryPlan | None = None,
    load_history: bool = True,
    supabase: Any | None = None,
    system_prompt: str | None = None,
    retrieval_top_k: int = 10,
    rerank_top_k: int = 5,
    transform_fn: Callable[..., Any] | None = None,
    embedding_service_factory: Callable[[], Any] | None = None,
    retrieve_fn: Callable[..., Any] | None = None,
    plan_and_retrieve_fn: PlanAndRetrieveFn | None = None,
    generate_response_fn: GenerateResponseFn | None = None,
    answer_path: str | None = None,
) -> GroundedTurnResult:
    """Plan, retrieve, generate, and finalize through the canonical path."""

    planner = plan_and_retrieve_fn or plan_and_retrieve
    generator = generate_response_fn or generate_response
    started_at = time.perf_counter()
    generation_trace: dict[str, Any] = {}
    selected_path = choose_answer_path(organization_id, bot_id, override=answer_path)
    generation_trace["answer_path_requested"] = selected_path

    planned = await planner(
        user_query=user_query,
        organization_id=organization_id,
        bot_id=bot_id,
        session_id=session_id,
        platform_user_id=platform_user_id,
        previous_query=previous_query,
        query_plan=query_plan,
        load_history=load_history,
        supabase=supabase,
        retrieval_top_k=retrieval_top_k,
        rerank_top_k=rerank_top_k,
        transform_fn=transform_fn,
        embedding_service_factory=embedding_service_factory,
        retrieve_fn=retrieve_fn,
        **({"answer_path": selected_path} if selected_path == "lean" else {}),
    )
    planned = prepare_answer_context(planned, system_prompt=system_prompt)
    generation_trace["answer_path"] = getattr(planned, "answer_path", "legacy")
    planned_at = time.perf_counter()

    generator_kwargs = planned_generation_kwargs(
        planned, system_prompt=system_prompt, generation_trace=generation_trace,
    )
    # Preserve the existing nonstreaming empty-plan omission. Streaming
    # explicitly supplies empty plans; changing that distinction needs its
    # own generation-policy contract, not a transport refactor.
    if not getattr(generator_kwargs.get("evidence_slot_plan"), "slots", ()):
        generator_kwargs.pop("evidence_slot_plan", None)
    if getattr(planned.plan, "direct_answer", None):
        raw_answer = planned.plan.direct_answer
    elif planned.plan.answer_contract is AnswerContract.CLARIFY:
        raw_answer = build_clarification_response(
            planned.plan.standalone_query,
            locator_plan=planned.locator_plan,
        )
    elif getattr(planned, "answer_path", "legacy") == "lean":
        from app.services.lean_answer import generate_lean_response
        raw_answer = await generate_lean_response(planned, system_prompt=system_prompt, trace=generation_trace)
    else:
        raw_answer = await generator(**generator_kwargs)
    generated_at = time.perf_counter()

    finalized = await finalize_response_for_path(
        raw_answer,
        planned,
        generation_trace=generation_trace,
    )
    finished_at = time.perf_counter()

    return GroundedTurnResult(
        answer=finalized.answer,
        planned=planned,
        parent_chunks=finalized.parent_chunks,
        answer_strategy=finalized.strategy,
        answer_rejection_reason=finalized.rejection_reason,
        timings=GroundedAnswerTimings(
            planning_seconds=planned_at - started_at,
            generation_seconds=generated_at - planned_at,
            finalization_seconds=finished_at - generated_at,
            total_seconds=finished_at - started_at,
        ),
        answer_acceptance=finalized.acceptance,
        claim_answer=finalized.claim_answer,
        repair_trace=finalized.repair_trace,
        canonical_draft=finalized.canonical_draft,
        raw_answer=raw_answer,
        generation_trace=generation_trace,
        outcome=finalized.outcome,
        system_notices=finalized.system_notices,
    )


def prepare_answer_context(planned: PlannedRetrieval, *, system_prompt: str | None = None) -> PlannedRetrieval:
    if getattr(planned, "answer_path", "legacy") != "lean":
        return planned
    from app.services.lean_answer import prepare_lean_context
    return prepare_lean_context(planned, system_prompt)


async def generate_response_stream_for_path(
    planned: PlannedRetrieval,
    *,
    generation_trace: dict[str, Any],
    legacy_stream_fn: Any,
    system_prompt: str | None = None,
):
    """Buffer one shared answer implementation behind channel heartbeats."""
    actual_path = getattr(planned, "answer_path", "legacy")
    generation_trace["answer_path"] = actual_path
    generation_trace.setdefault("answer_path_requested", actual_path)
    _record_planner_retry(planned, generation_trace)
    if actual_path == "lean":
        from app.services.lean_answer import generate_lean_response
        yield await generate_lean_response(planned, system_prompt=system_prompt, trace=generation_trace)
    else:
        async for token in legacy_stream_fn(**planned_generation_kwargs(
            planned, system_prompt=system_prompt, generation_trace=generation_trace,
        )):
            yield token


async def finalize_response_for_path(
    raw_answer: str,
    planned: PlannedRetrieval,
    *,
    generation_trace: dict[str, Any],
) -> FinalizedGeneratedAnswer:
    actual_path = getattr(planned, "answer_path", "legacy")
    generation_trace["answer_path"] = actual_path
    _record_planner_retry(planned, generation_trace)
    if actual_path != "lean":
        finalized = finalize_generated_answer(
            raw_answer, planned,
            canonical_draft=generation_trace.get("canonical_answer_draft"),
            canonical_proof_attempt=generation_trace.get("canonical_proof_attempt"),
        )
        if raw_answer.strip() == FALLBACK_MESSAGE and not finalized.outcome.answered:
            return replace(finalized, outcome=AnswerOutcome.SYSTEM_ERROR)
        return finalized
    from app.services.lean_answer import finalize_lean_response
    from app.services.lean_acceptance import assess_verified_lean_answer
    if getattr(planned.plan, "direct_answer", None) or planned.plan.answer_contract is AnswerContract.CLARIFY:
        return finalize_generated_answer(raw_answer, planned)
    projection = build_structured_table_projection(
        query_text=planned.plan.standalone_query,
        source_texts=planned.rag_result.surviving_texts,
        slot_plan=getattr(planned.plan, "evidence_slot_plan", None),
        source_metadata=planned.rag_result.parent_chunks,
    )
    if projection is not None and projection.failure_reason == "table_row_ambiguous":
        return FinalizedGeneratedAnswer(
            answer=answer_message("ambiguous_table", planned.plan.standalone_query),
            parent_chunks=(), strategy=GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION,
            rejection_reason="table_row_ambiguous",
        )
    result = await finalize_lean_response(raw_answer, planned, trace=generation_trace)
    if result.answer is not None:
        acceptance = assess_verified_lean_answer(result)
        if acceptance.status is AnswerAcceptanceStatus.FAIL:
            return FinalizedGeneratedAnswer(
                answer=answer_message("unusable" if acceptance.source_quality is SourceQuality.UNUSABLE else "insufficient", planned.plan.standalone_query),
                parent_chunks=(), strategy=GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED if acceptance.source_quality is SourceQuality.UNUSABLE else GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
                acceptance=acceptance, rejection_reason=acceptance.failure_reason,
            )
        delivered = result.substantive_answer if result.substantive_answer is not None else result.answer
        if get_settings().rag_lean_prose_synthesis and delivered:
            from app.services.verified_prose_renderer import render_verified_prose

            spec = getattr(planned.plan, "answer_spec", None)
            target_lang = getattr(spec, "response_language", None)
            distinct_doc_ids = {
                parent.document_id
                for parent in result.parents
                if getattr(parent, "document_id", None)
            }
            is_multi_doc_comp = bool(
                spec
                and (spec.answer_shape.value == "comparison" or str(spec.operation or "").casefold() == "compare")
                and len(distinct_doc_ids) >= 2
            )
            source_doc_labels = (
                tuple(
                    f"[{idx}] {parent.document_name}"
                    for idx, parent in enumerate(result.parents, 1)
                    if parent.document_name
                )
                if is_multi_doc_comp and len({parent.document_name for parent in result.parents if parent.document_name}) >= 2
                else None
            )
            delivered = await render_verified_prose(
                planned.plan.standalone_query,
                delivered,
                response_language=target_lang,
                partial_limitation=(result.limitation_notice if is_multi_doc_comp else None),
                source_documents=(source_doc_labels if is_multi_doc_comp else None),
                field_groups=(result.field_groups if is_multi_doc_comp else None),
                trace=generation_trace,
            )
        notices: list[SystemNotice] = []
        if result.limitation_notice:
            notices.append(SystemNotice("partial_answer_limitation", result.limitation_notice))
        if acceptance.source_quality is SourceQuality.DEGRADED:
            notices.append(SystemNotice("source_quality_degraded", answer_message("degraded", planned.plan.standalone_query)))
        return FinalizedGeneratedAnswer(
            answer=delivered, parent_chunks=result.parents, system_notices=tuple(notices),
            strategy=GroundedAnswerStrategy.LEAN_VALIDATED,
            acceptance=acceptance,
        )
    error_code = generation_trace.get("lean_error_code")
    if (result.rejection_reason == 'lean_evidence_limit' or error_code == 'lean_evidence_limit'):
        # Capacity is a bounded request constraint, not evidence of factual
        # absence. Keep rejection explicit and ask for a narrower request.
        return FinalizedGeneratedAnswer(
            answer=lean_error_message('lean_evidence_limit', planned.plan.standalone_query),
            parent_chunks=(), strategy=GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION,
            rejection_reason='lean_evidence_limit', outcome=AnswerOutcome.CLARIFICATION,
        )
    outcome = classify_answer_outcome(
        answer="Final status", strategy=GroundedAnswerStrategy.VALID_REFUSAL if result.refused else GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
        rejection_reason=error_code or result.rejection_reason,
        operational_error=bool(generation_trace.get("lean_error")),
    )
    message = (lean_error_message(error_code or (result.rejection_reason if not generation_trace.get("lean_error") else None), planned.plan.standalone_query)
               if outcome is AnswerOutcome.SYSTEM_ERROR else
               answer_message("refused" if result.refused else "insufficient", planned.plan.standalone_query))
    if not generation_trace.get("lean_error"):
        structural_failure = (
            _proven_structure_failure(planned, require_document_identity=True)
            if not result.refused and result.rejection_reason != "lean_unsupported_negative_assertion"
            else None
        )
        if structural_failure is not None:
            message, reason = structural_failure
            generation_trace["lean_underlying_rejection_reason"] = result.rejection_reason
            message = answer_message("structure_incomplete" if reason == StructuralReasonCode.STRUCTURE_BOUNDARY_INCOMPLETE.value else "structure_generation", planned.plan.standalone_query)
            return FinalizedGeneratedAnswer(answer=message, parent_chunks=(),
                strategy=GroundedAnswerStrategy.STRUCTURE_STATUS, rejection_reason=reason)
        if result.refused:
            message = getattr(planned.plan, "no_content_answer", None) or message
    return FinalizedGeneratedAnswer(
        answer=message,
        parent_chunks=(),
        strategy=GroundedAnswerStrategy.VALID_REFUSAL if result.refused else GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
        rejection_reason=result.rejection_reason,
        outcome=outcome,
    )


async def finalize_response_stream_for_path(
    raw_answer: str,
    planned: PlannedRetrieval,
    *,
    generation_trace: dict[str, Any],
):
    """Allow SSE heartbeats while the batched support review is pending."""
    yield await finalize_response_for_path(raw_answer, planned, generation_trace=generation_trace)
