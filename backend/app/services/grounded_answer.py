"""Canonical grounded-answer execution shared by production and evaluation.

Routers own authentication, persistence, and channel-specific formatting.  This
module owns the quality-sensitive path from query planning through final
grounding so offline evaluators cannot silently drift away from production.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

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
from app.utils.query_intent import AnswerContract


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

    @property
    def surviving_texts(self) -> list[str]:
        return self.planned.rag_result.surviving_texts

    @property
    def has_evidence(self) -> bool:
        return bool(self.parent_chunks)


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
            answer=build_clarification_response(planned.plan.standalone_query),
            parent_chunks=(),
            strategy=GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION,
        )

    answer = normalize_grounded_refusal(raw_answer.strip() or FALLBACK_MESSAGE)
    if answer in {NO_EVIDENCE_MESSAGE, FALLBACK_MESSAGE}:
        return FinalizedGeneratedAnswer(
            answer=answer,
            parent_chunks=(),
            strategy=GroundedAnswerStrategy.NO_EVIDENCE,
        )

    finalization = finalize_grounded_answer_detailed(
        answer,
        planned.rag_result.surviving_texts,
        query_text=planned.plan.standalone_query,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=getattr(planned.plan, "answer_spec", None),
    )
    if finalization.answer is None:
        return FinalizedGeneratedAnswer(
            answer=NO_EVIDENCE_MESSAGE,
            parent_chunks=(),
            strategy=finalization.strategy,
            rejection_reason=finalization.rejection_reason,
        )

    return FinalizedGeneratedAnswer(
        answer=finalization.answer,
        parent_chunks=tuple(planned.rag_result.parent_chunks),
        strategy=finalization.strategy,
        rejection_reason=finalization.rejection_reason,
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
        "system_prompt": system_prompt,
        "query_intent": planned.plan.effective_intent,
        "answer_contract": planned.plan.answer_contract,
    }
    answer_spec = getattr(planned.plan, "answer_spec", None)
    if answer_spec is not None and answer_spec.is_records:
        generator_kwargs["answer_spec"] = answer_spec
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
    )
