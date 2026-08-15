"""Canonical grounded-answer execution shared by production and evaluation.

Routers own authentication, persistence, and channel-specific formatting.  This
module owns the quality-sensitive path from query planning through final
grounding so offline evaluators cannot silently drift away from production.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from app.services.answer_acceptance import (
    AnswerAcceptance,
    AnswerAcceptanceStatus,
    failed_answer_acceptance,
)
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    finalize_grounded_answer_detailed,
)
from app.services.llm_generator import (
    FALLBACK_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    build_clarification_response,
    generate_response,
    normalize_grounded_refusal,
)
from app.services.query_orchestrator import (
    PlannedRetrieval,
    QueryPlan,
    plan_and_retrieve,
)
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import StructuralReasonCode
from app.utils.query_intent import AnswerContract


STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE = (
    "พบหัวข้อที่ระบุในเอกสาร แต่ยังยืนยันขอบเขตเนื้อหาได้ไม่ครบ "
    "จึงยังไม่สามารถตอบอย่างน่าเชื่อถือได้"
)
STRUCTURAL_GENERATION_FAILED_MESSAGE = (
    "พบเนื้อหาในขอบเขตที่ระบุแล้ว "
    "แต่ระบบยังสังเคราะห์คำตอบที่ผ่านการตรวจสอบไม่ได้ กรุณาลองอีกครั้ง"
)
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "พบข้อมูลที่เกี่ยวข้องในเอกสาร แต่หลักฐานที่มีไม่เพียงพอ"
    "สำหรับตอบคำถามนี้อย่างน่าเชื่อถือ"
)
SOURCE_QUALITY_DEGRADED_MESSAGE = (
    "พบขอบเขตข้อมูลในเอกสารแล้ว แต่คุณภาพข้อความต้นฉบับเสื่อมสภาพ"
    "จนไม่สามารถสรุปคำตอบที่น่าเชื่อถือได้"
)
SOURCE_QUALITY_WARNING = (
    "สถานะ: ข้อความต้นฉบับมีความคลาดเคลื่อนจากการสกัด/OCR "
    "จึงแสดงตามหลักฐานโดยไม่รับรองความสมบูรณ์ของถ้อยคำ"
)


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

    @property
    def surviving_texts(self) -> list[str]:
        return self.planned.rag_result.surviving_texts

    @property
    def has_evidence(self) -> bool:
        return bool(self.parent_chunks)


def _proven_structure_failure(
    planned: PlannedRetrieval,
) -> tuple[str, str] | None:
    """Map proven structure failures without claiming the content is absent."""

    navigation = getattr(planned, "structural_navigation", None)
    if navigation is None:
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
) -> FinalizedGeneratedAnswer:
    """Apply the one production grounding policy to generated text.

    Source metadata is cleared whenever the response is a refusal, a transport
    fallback, or rejected by the finalizer.  This keeps delivery channels and
    quality reports from presenting unused evidence as an answer citation.
    """

    if planned.plan.answer_contract is AnswerContract.CLARIFY:
        return FinalizedGeneratedAnswer(
            answer=build_clarification_response(
                planned.plan.standalone_query,
                locator_plan=planned.locator_plan,
            ),
            parent_chunks=(),
            strategy=GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION,
        )

    answer = normalize_grounded_refusal(raw_answer.strip() or FALLBACK_MESSAGE)
    if answer in {NO_EVIDENCE_MESSAGE, FALLBACK_MESSAGE}:
        structural_failure = _proven_structure_failure(planned)
        if structural_failure is not None:
            message, reason = structural_failure
            return FinalizedGeneratedAnswer(
                answer=message,
                parent_chunks=(),
                strategy=GroundedAnswerStrategy.STRUCTURE_STATUS,
                rejection_reason=reason,
                acceptance=failed_answer_acceptance(reason),
            )
        return FinalizedGeneratedAnswer(
            answer=answer,
            parent_chunks=(),
            strategy=GroundedAnswerStrategy.NO_EVIDENCE,
            acceptance=failed_answer_acceptance("no_generated_answer"),
        )

    finalization = finalize_grounded_answer_detailed(
        answer,
        planned.rag_result.surviving_texts,
        source_metadata=planned.rag_result.parent_chunks,
        query_text=planned.plan.standalone_query,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=getattr(planned.plan, "answer_spec", None),
    )
    if finalization.answer is None:
        if finalization.strategy is GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED:
            return FinalizedGeneratedAnswer(
                answer=SOURCE_QUALITY_DEGRADED_MESSAGE,
                parent_chunks=(),
                strategy=finalization.strategy,
                rejection_reason=finalization.rejection_reason,
                acceptance=finalization.acceptance,
            )
        if finalization.strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE:
            return FinalizedGeneratedAnswer(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                parent_chunks=(),
                strategy=finalization.strategy,
                rejection_reason=finalization.rejection_reason,
                acceptance=finalization.acceptance,
            )
        structural_failure = _proven_structure_failure(planned)
        if structural_failure is not None:
            message, reason = structural_failure
            return FinalizedGeneratedAnswer(
                answer=message,
                parent_chunks=(),
                strategy=GroundedAnswerStrategy.STRUCTURE_STATUS,
                rejection_reason=reason,
                acceptance=finalization.acceptance or failed_answer_acceptance(reason),
            )
        return FinalizedGeneratedAnswer(
            answer=NO_EVIDENCE_MESSAGE,
            parent_chunks=(),
            strategy=finalization.strategy,
            rejection_reason=finalization.rejection_reason,
            acceptance=finalization.acceptance,
        )

    delivered_answer = finalization.answer
    if (
        finalization.acceptance is not None
        and finalization.acceptance.status is AnswerAcceptanceStatus.DEGRADED
    ):
        delivered_answer = f"{SOURCE_QUALITY_WARNING}\n{delivered_answer}"
    return FinalizedGeneratedAnswer(
        answer=delivered_answer,
        parent_chunks=tuple(planned.rag_result.parent_chunks),
        strategy=finalization.strategy,
        rejection_reason=finalization.rejection_reason,
        acceptance=finalization.acceptance,
    )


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
) -> GroundedTurnResult:
    """Plan, retrieve, generate, and finalize through the canonical path."""

    planner = plan_and_retrieve_fn or plan_and_retrieve
    generator = generate_response_fn or generate_response
    started_at = time.perf_counter()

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
    )
    planned_at = time.perf_counter()

    generator_kwargs: dict[str, Any] = {
        "user_query": planned.plan.standalone_query,
        "retrieved_contexts": planned.rag_result.surviving_texts,
        "retrieved_sources": planned.rag_result.parent_chunks,
        "system_prompt": system_prompt,
        "query_intent": planned.plan.effective_intent,
        "answer_contract": planned.plan.answer_contract,
    }
    context_budget = getattr(planned.rag_result, "context_budget_chars", 0)
    if context_budget:
        generator_kwargs["context_max_chars"] = context_budget
    answer_spec = getattr(planned.plan, "answer_spec", None)
    if answer_spec is not None:
        generator_kwargs["answer_spec"] = answer_spec
    if planned.plan.answer_contract is AnswerContract.CLARIFY:
        raw_answer = build_clarification_response(
            planned.plan.standalone_query,
            locator_plan=planned.locator_plan,
        )
    else:
        raw_answer = await generator(**generator_kwargs)
    generated_at = time.perf_counter()

    finalized = finalize_generated_answer(raw_answer, planned)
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
    )
