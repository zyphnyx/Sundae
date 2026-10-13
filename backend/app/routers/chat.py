"""
SUNDAE Backend — RAG Chat Router (Omnichannel)

The main endpoint that triggers the full RAG pipeline:
  1. Validate Bot (ownership + platform enablement)
  2. Encode user query → embedding
  3. Vector search → Top-K child chunks → parent mapping
  4. Rerank parent chunks
  5. Generate grounded response via LLM
  6. Log conversation to chat_sessions / chat_messages

SECURITY:
    organization_id is passed to EVERY service call.
    The backend uses Service Role Key (bypasses RLS), so explicit
    org filtering is the primary multi-tenant isolation mechanism.

OMNICHANNEL:
    Supports LINE, Web, and other platforms via platform_source.
    Web chat requires is_web_enabled=True on the Bot record.
"""

from __future__ import annotations

import json
import logging
import asyncio
import time
import uuid
from datetime import datetime, timezone
from time import perf_counter
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.auth import CurrentUser, require_approved, verify_organization, verify_session_access
from app.core.database import get_supabase
from app.core.telemetry import get_request_id, log_event, new_trace_id
from app.core.utils import sanitize_user_input
from app.services.ai_models import get_embedding_service
from app.services.bot_access import can_user_access_bot
from app.services.system_notices import public_notices, inline_notices
from app.services.answer_outcome import delivery_outcome_metadata, planner_retry_metadata
from app.services.grounded_answer import (
    execute_grounded_turn,
    finalize_generated_answer,
    grounded_trace_metadata,
    planned_generation_kwargs,
    prepare_answer_context,
    generate_response_stream_for_path,
    finalize_response_stream_for_path,
)
from app.services.answer_rollout import answer_path_kwargs
from app.services.llm_generator import (
    FALLBACK_MESSAGE,
    generate_response,
    generate_response_stream,
)
from app.services.query_transformer import transform_query
from app.services.query_orchestrator import (
    build_semantic_query_plan,
    load_previous_user_query,
    plan_and_retrieve,
)
from app.services.semantic_query_planner import SemanticPlannerError
from app.services.rag_pipeline import retrieve_and_rerank
from app.utils.async_stream import iter_with_heartbeat

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["Chat"])


async def _build_live_query_plan(**kwargs):
    try:
        return await build_semantic_query_plan(**kwargs)
    except SemanticPlannerError as exc:
        retry = planner_retry_metadata(getattr(exc, "planner_retry", None))
        logger.warning("Semantic query planning failed: %s; retry=%s", str(exc), retry,
            extra={"planner_retry": retry})
        raise HTTPException(
            status_code=503,
            detail="Question planning is temporarily unavailable. Please try again.",
        ) from exc


# ── Request / Response Models ────────────────────────────────────


class ChatRequest(BaseModel):
    """Request schema for the omnichannel RAG chat endpoint."""

    supports_notices: bool = False
    user_query: str = Field(..., min_length=1, max_length=5000, description="The user's question")
    organization_id: str = Field(..., description="UUID of the tenant organization")
    bot_id: str = Field(..., description="UUID of the bot handling this chat")
    platform_user_id: str = Field(
        ..., description="User ID from the originating platform (LINE UID, web session, etc.)"
    )
    platform_source: Literal["line", "web", "other"] = Field(
        default="web", description="Which platform this message comes from"
    )
    session_id: Optional[str] = Field(
        None, description="Optional chat session ID for conversation continuity"
    )


class SourceChunk(BaseModel):
    """A source chunk used to generate the answer."""

    document_id: str
    document_name: Optional[str] = None
    chunk_id: str
    chunk_index: int
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    score: float


class ChatResponse(BaseModel):
    """Response schema for the RAG chat endpoint."""

    answer: str
    session_id: Optional[str] = None
    sources: list[SourceChunk] = []
    answer_outcome: Optional[str] = None
    notices: list[dict[str, str]] = Field(default_factory=list)


# ── Bot Validation ───────────────────────────────────────────────


async def _validate_bot(
    bot_id: str, organization_id: str, platform_source: str,
    user_id: str | None = None,
) -> dict:
    """Validate bot ownership, platform enablement, and visibility.

    Returns:
        The bot record dict (includes system_prompt, etc.).

    Raises:
        HTTPException 404: Bot not found or doesn't belong to the org.
        HTTPException 403: Web chat disabled, or user lacks visibility.
    """
    supabase = get_supabase()
    query = (
        supabase.table("bots")
        .select("id, organization_id, is_web_enabled, is_active, system_prompt, visibility, visible_to")
        .eq("id", bot_id)
        .eq("organization_id", organization_id)
        .limit(1)
    )
    result = await query.execute()

    if not result.data:
        raise HTTPException(
            status_code=404,
            detail=f"Bot '{bot_id}' not found in organization '{organization_id}'.",
        )

    bot = result.data[0]

    if not bot.get("is_active", True):
        raise HTTPException(
            status_code=403,
            detail="This bot is currently disabled.",
        )

    if platform_source == "web" and not bot.get("is_web_enabled", False):
        raise HTTPException(
            status_code=403,
            detail="Web chat is disabled for this bot.",
        )

    # Visibility check for authenticated platform users. Group membership is
    # resolved at request time so central changes take effect immediately.
    if user_id and bot.get("visibility") == "restricted":
        try:
            mem = await (
                supabase.table("org_members")
                .select("org_role")
                .eq("user_id", user_id)
                .eq("organization_id", organization_id)
                .single()
                .execute()
            )
            is_admin = bool(mem.data and mem.data.get("org_role") == "admin")
        except Exception:
            is_admin = False

        if not await can_user_access_bot(
            supabase,
            bot=bot,
            organization_id=organization_id,
            user_id=user_id,
            is_org_admin=is_admin,
        ):
            raise HTTPException(status_code=403, detail="You don't have access to this bot.")

    return bot


# ── Endpoint ─────────────────────────────────────────────────────


@router.post("/ask", response_model=ChatResponse)
async def ask_question(
    request: ChatRequest,
    user: CurrentUser = Depends(require_approved),
) -> ChatResponse:
    """Process a user question through the full RAG pipeline.

    Steps:
      0. Validate the bot (ownership + platform check)
      1. Encode the query into a 1024-dim embedding
      2. Vector search for the Top-20 child chunks → map to parents
      3. Rerank parent chunks (threshold = 0.3)
      4. Generate a grounded Thai response via Qwen LLM
      5. Optionally log the conversation to chat_sessions/chat_messages

    Args:
        request: ChatRequest with user_query, organization_id, bot_id,
                 platform_user_id, platform_source, session_id.

    Returns:
        ChatResponse with the AI answer, session_id, and source references.

    Raises:
        HTTPException 400: Empty or invalid query.
        HTTPException 403: Web chat disabled / bot inactive.
        HTTPException 404: Bot not found.
        HTTPException 500: Pipeline processing failure.
    """
    user_query = sanitize_user_input(request.user_query)
    organization_id = request.organization_id
    bot_id = request.bot_id
    platform_user_id = request.platform_user_id
    platform_source = request.platform_source
    session_id = request.session_id

    # ── Security: verify user belongs to this org ────────────
    await verify_organization(user, organization_id)

    # ── Security: prevent user impersonation on web platform ──
    if platform_source == "web":
        platform_user_id = user.id

    if not user_query:
        raise HTTPException(status_code=400, detail="user_query must not be empty.")

    # ── Step 0: Validate Bot ────────────────────────────────────
    bot = await _validate_bot(bot_id, organization_id, platform_source, user_id=user.id)
    bot_system_prompt = bot.get("system_prompt") or None

    previous_query = await load_previous_user_query(
        session_id=session_id,
        organization_id=organization_id,
        bot_id=bot_id,
        platform_user_id=platform_user_id,
        supabase=get_supabase() if session_id else None,
    )
    query_plan = await _build_live_query_plan(
        user_query=user_query,
        organization_id=organization_id,
        bot_id=bot_id,
        previous_query=previous_query,
    )

    try:
        # ── Steps 1-3: Shared query policy + retrieval ──────────
        turn = await execute_grounded_turn(
            user_query=user_query,
            organization_id=organization_id,
            bot_id=bot_id,
            session_id=session_id,
            platform_user_id=platform_user_id,
            query_plan=query_plan,
            load_history=False,
            supabase=get_supabase() if session_id else None,
            retrieval_top_k=10,
            rerank_top_k=5,
            transform_fn=transform_query,
            embedding_service_factory=get_embedding_service,
            retrieve_fn=retrieve_and_rerank,
            system_prompt=bot_system_prompt,
            plan_and_retrieve_fn=plan_and_retrieve,
            generate_response_fn=generate_response,
        )

        logger.info(
            "Step 1-3 Plan+Retrieve: %.1fs (org=%s, query_len=%d)",
            turn.timings.planning_seconds,
            organization_id,
            len(user_query),
        )

        planned = turn.planned
        parent_results = turn.parent_chunks

        logger.info(
            "Step 2+3 selected %d grounded parent chunks (org=%s)",
            len(parent_results),
            organization_id,
        )

        logger.info("RAG decision: chunks=%d", len(parent_results))
        for i, p in enumerate(parent_results[:5]):
            logger.info("  chunk[%d] sim=%.4f", i, p.best_child_similarity)

        sources = [
                SourceChunk(
                    document_id=p.document_id,
                    document_name=p.document_name,
                    chunk_id=p.id,
                    chunk_index=p.chunk_index,
                    page_start=p.page_start,
                    page_end=p.page_end,
                    score=round(p.best_child_similarity, 4),
                )
                for p in parent_results
        ]

        # ── Step 4: Generate response or use a deterministic fast path ──
        answer = turn.answer
        answer_strategy = turn.answer_strategy
        answer_rejection_reason = turn.answer_rejection_reason

        logger.info(
            "Step 4 LLM: %.1fs (org=%s, answer_len=%d, strategy=%s)",
            turn.timings.generation_seconds + turn.timings.finalization_seconds,
            organization_id,
            len(answer),
            answer_strategy.value,
        )
        logger.info("Total RAG pipeline: %.1fs", turn.timings.total_seconds)

        # ── Step 5: Log conversation ────────────────────────────
        if session_id:
            try:
                supabase = get_supabase()

                # Upsert chat session — try insert first, fall back to update
                # This avoids TOCTOU race condition with check-then-insert
                now_iso = datetime.now(timezone.utc).isoformat()
                session_row = {
                    "id": session_id,
                    "organization_id": organization_id,
                    "bot_id": bot_id,
                    "platform_user_id": platform_user_id,
                    "platform_source": platform_source,
                    "started_at": now_iso,
                    "last_message_at": now_iso,
                }
                try:
                    await (
                        supabase.table("chat_sessions")
                        .insert(session_row)
                    ).execute()
                except Exception:
                    # Session already exists (concurrent insert or repeat message)
                    # — just update last_message_at without overwriting started_at
                    await (
                        supabase.table("chat_sessions")
                        .update({"last_message_at": now_iso})
                        .eq("id", session_id)
                        .eq("organization_id", organization_id)
                    ).execute()

                # Insert user message
                user_msg = {
                    "id": str(uuid.uuid4()),
                    "session_id": session_id,
                    "organization_id": organization_id,
                    "role": "user",
                    "content": user_query,
                    "metadata": planned.plan.user_message_metadata,
                }
                await (supabase.table("chat_messages").insert(user_msg)).execute()

                # Insert assistant message with source metadata
                assistant_msg = {
                    "id": str(uuid.uuid4()),
                    "session_id": session_id,
                    "organization_id": organization_id,
                    "role": "assistant",
                    "content": answer,
                    "metadata": {
                        "sources": [s.model_dump() for s in sources],
                        "reranked_count": len(sources),
                        "query_intent": planned.plan.intent.value,
                        "effective_query_intent": planned.plan.effective_intent.value,
                        "answer_contract": planned.plan.answer_contract.value,
                        "notices": public_notices(turn),
                        "answer_strategy": answer_strategy.value, **delivery_outcome_metadata(turn),
                        "answer_rejection_reason": answer_rejection_reason,
                        "answer_acceptance": (
                            turn.answer_acceptance.to_dict()
                            if turn.answer_acceptance is not None
                            else None
                        ),
                        **grounded_trace_metadata(
                            planned,
                            claim_answer=turn.claim_answer,
                            repair_trace=turn.repair_trace,
                            canonical_draft=turn.canonical_draft,
                            generation_trace=turn.generation_trace,
                        ),
                    },
                }
                await (supabase.table("chat_messages").insert(assistant_msg)).execute()

                logger.info("Chat logged to session %s (org=%s)", session_id, organization_id)

            except Exception as log_exc:
                # Chat logging failure should NOT block the response
                logger.warning(
                    "Failed to log chat (session=%s): %s", session_id, log_exc
                )

        return ChatResponse(
            answer=answer if request.supports_notices else inline_notices(answer, public_notices(turn)),
            notices=public_notices(turn) if request.supports_notices else [],
            session_id=session_id,
            sources=sources,
            **delivery_outcome_metadata(turn),
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.error("RAG pipeline failed (org=%s): %s", organization_id, exc)
        raise HTTPException(
            status_code=500,
            detail="RAG pipeline processing failed. Please try again.",
        )


# ── Streaming Endpoint ──────────────────────────────────────────


async def _ask_question_stream_legacy(
    request: ChatRequest,
    user: CurrentUser = Depends(require_approved),
) -> StreamingResponse:
    """SSE streaming version of the RAG chat endpoint.

    Steps 0-3 run normally, then Step 4 streams tokens via SSE.
    The frontend receives tokens in real-time (like ChatGPT).

    SSE format:
      data: {"type":"token","content":"..."}
      data: {"type":"sources","sources":[...]}
      data: {"type":"done"}
    """
    user_query = sanitize_user_input(request.user_query)
    organization_id = request.organization_id
    bot_id = request.bot_id
    platform_user_id = request.platform_user_id
    platform_source = request.platform_source
    session_id = request.session_id

    # ── Security: verify user belongs to this org ────────────
    await verify_organization(user, organization_id)

    # ── Security: prevent user impersonation on web platform ──
    if platform_source == "web":
        platform_user_id = user.id

    if not user_query:
        raise HTTPException(status_code=400, detail="user_query must not be empty.")

    bot = await _validate_bot(bot_id, organization_id, platform_source, user_id=user.id)
    bot_system_prompt = bot.get("system_prompt") or None

    previous_query = await load_previous_user_query(
        session_id=session_id,
        organization_id=organization_id,
        bot_id=bot_id,
        platform_user_id=platform_user_id,
        supabase=get_supabase() if session_id else None,
    )
    query_plan = await _build_live_query_plan(
        user_query=user_query,
        organization_id=organization_id,
        bot_id=bot_id,
        previous_query=previous_query,
    )

    # Steps 1-3 run before streaming starts
    t0 = time.time()

    try:
        planned = await plan_and_retrieve(
            user_query=user_query,
            query_plan=query_plan,
            load_history=False,
            organization_id=organization_id,
            bot_id=bot_id,
            session_id=session_id,
            platform_user_id=platform_user_id,
            supabase=get_supabase() if session_id else None,
            retrieval_top_k=10,
            rerank_top_k=5,
            transform_fn=transform_query,
            embedding_service_factory=get_embedding_service,
            retrieve_fn=retrieve_and_rerank,
            **answer_path_kwargs(organization_id, bot_id),
        )
        planned = prepare_answer_context(planned, system_prompt=bot_system_prompt)
        rag_result = planned.rag_result
        parent_results = rag_result.parent_chunks

        logger.debug(
            "RAG selection complete (org=%s, chunks=%d, top_scores=%s)",
            organization_id,
            len(parent_results),
            [round(parent.best_child_similarity, 4) for parent in parent_results[:5]],
        )

        surviving_texts = rag_result.surviving_texts
    except Exception as exc:
        logger.error("Stream pre-processing failed (org=%s): %s", organization_id, exc)
        raise HTTPException(status_code=500, detail="RAG pre-processing failed. Please try again.")

    t_pre = time.time()
    logger.info("Stream pre-processing: %.1fs (org=%s)", t_pre - t0, organization_id)

    # Upsert session BEFORE streaming starts so that:
    # 1) The session row exists when user clicks "Request Human"
    # 2) If the frontend closes SSE early, the session is still persisted
    if session_id:
        try:
            supabase_pre = get_supabase()
            now_iso = datetime.now(timezone.utc).isoformat()

            # Try insert first, fall back to update (avoids TOCTOU race)
            session_row = {
                "id": session_id,
                "organization_id": organization_id,
                "bot_id": bot_id,
                "platform_user_id": platform_user_id,
                "platform_source": platform_source,
                "started_at": now_iso,
                "last_message_at": now_iso,
            }
            try:
                await (
                    supabase_pre.table("chat_sessions")
                    .insert(session_row)
                ).execute()
            except Exception:
                # Session already exists — update last_message_at only
                await (
                    supabase_pre.table("chat_sessions")
                    .update({"last_message_at": now_iso})
                    .eq("id", session_id)
                    .eq("organization_id", organization_id)
                ).execute()
        except Exception as pre_exc:
            logger.warning("Pre-stream session upsert failed (session=%s): %s", session_id, pre_exc)

    # Save user message BEFORE streaming so it persists even if client disconnects
    if session_id:
        try:
            supabase_msg = get_supabase()
            user_msg = {
                "id": str(uuid.uuid4()),
                "session_id": session_id,
                "organization_id": organization_id,
                "role": "user",
                "content": user_query,
                "metadata": planned.plan.user_message_metadata,
            }
            await (supabase_msg.table("chat_messages").insert(user_msg)).execute()
        except Exception as msg_exc:
            logger.warning("Failed to save user message (session=%s): %s", session_id, msg_exc)

    generation_trace: dict = {"answer_path_requested": answer_path_kwargs(organization_id, bot_id).get("answer_path", "legacy")}

    async def event_stream():
        # Buffer generation until grounding validation completes. Emitting
        # unvalidated tokens and correcting them later is unsafe for SSE
        # consumers that do not implement replacement events.
        full_answer = []
        try:
            if planned.plan.direct_answer is not None:
                full_answer = [planned.plan.direct_answer]
            else:
                try:
                    async for token in iter_with_heartbeat(
                        generate_response_stream_for_path(
                            planned,
                            system_prompt=bot_system_prompt,
                            generation_trace=generation_trace,
                            legacy_stream_fn=generate_response_stream,
                        )
                    ):
                        if token is not None:
                            full_answer.append(token)
                        # Timer-driven heartbeats also cover model load and reasoning
                        # periods where Ollama has not emitted visible content yet.
                        yield ": keepalive\n\n"
                except Exception as stream_exc:
                    logger.error("LLM streaming failed: %s", stream_exc)
                    full_answer = [FALLBACK_MESSAGE]
        finally:
            # Persist only the finalized answer; no raw streamed token is emitted.
            async for result in iter_with_heartbeat(finalize_response_stream_for_path(
                "".join(full_answer).strip() or FALLBACK_MESSAGE, planned,
                generation_trace=generation_trace,
            )):
                if result is None:
                    yield ": keepalive\n\n"
                else:
                    finalized = result
            answer_text = finalized.answer
            answer_strategy = finalized.strategy
            answer_rejection_reason = finalized.rejection_reason
            final_sources = [
                SourceChunk(
                    document_id=p.document_id,
                    document_name=p.document_name,
                    chunk_id=p.id,
                    chunk_index=p.chunk_index,
                    page_start=p.page_start,
                    page_end=p.page_end,
                    score=round(p.best_child_similarity, 4),
                )
                for p in finalized.parent_chunks
            ]

            # Persist the finalized answer before exposing terminal SSE frames.
            # A client is allowed to close as soon as it receives `done`.
            if session_id and answer_text:
                try:
                    supabase = get_supabase()
                    await (
                        supabase.table("chat_sessions")
                        .update({"last_message_at": datetime.now(timezone.utc).isoformat()})
                        .eq("id", session_id)
                        .eq("organization_id", organization_id)
                    ).execute()

                    assistant_msg = {
                        "id": str(uuid.uuid4()),
                        "session_id": session_id,
                        "organization_id": organization_id,
                        "role": "assistant",
                        "content": answer_text,
                        "metadata": {
                            "sources": [s.model_dump() for s in final_sources],
                            "reranked_count": len(final_sources),
                            "query_intent": planned.plan.intent.value,
                            "effective_query_intent": planned.plan.effective_intent.value,
                            "answer_contract": planned.plan.answer_contract.value,
                            "notices": public_notices(finalized),
                            "answer_strategy": answer_strategy.value, **delivery_outcome_metadata(finalized),
                            "answer_rejection_reason": answer_rejection_reason,
                            "answer_acceptance": (
                                finalized.acceptance.to_dict()
                                if finalized.acceptance is not None
                                else None
                            ),
                            **grounded_trace_metadata(
                                planned,
                                claim_answer=finalized.claim_answer,
                                repair_trace=finalized.repair_trace,
                                canonical_draft=finalized.canonical_draft,
                                generation_trace=generation_trace,
                            ),
                        },
                    }
                    await (supabase.table("chat_messages").insert(assistant_msg)).execute()
                except Exception as log_exc:
                    logger.warning("Failed to log assistant message (session=%s): %s", session_id, log_exc)

            sources_data = json.dumps(
                {
                    "type": "sources",
                    "sources": [source.model_dump() for source in final_sources],
                },
                ensure_ascii=False,
            )
            yield f"data: {sources_data}\n\n"
            yield _sse_frame({"type": "metadata", "notices": public_notices(finalized) if request.supports_notices else []})
            if not request.supports_notices:
                answer_text = inline_notices(answer_text, public_notices(finalized))
            if answer_text:
                token_data = json.dumps(
                    {"type": "token", "content": answer_text},
                    ensure_ascii=False,
                )
                yield f"data: {token_data}\n\n"

            logger.info(
                "Stream complete: %.1fs total (org=%s, strategy=%s)",
                time.time() - t0,
                organization_id,
                answer_strategy.value,
            )

        # ALWAYS send done signal — even if streaming errored
        yield f"data: {json.dumps({'type': 'done', **delivery_outcome_metadata(finalized)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _sse_frame(payload: dict) -> str:
    return (
        "data: "
        + json.dumps(payload, ensure_ascii=False, default=str)
        + "\n\n"
    )


@router.post("/ask/stream")
async def ask_question_stream(
    request: ChatRequest,
    user: CurrentUser = Depends(require_approved),
) -> StreamingResponse:
    """Stream truthful RAG stages, then the validated answer and sources."""
    user_query = sanitize_user_input(request.user_query)
    organization_id = request.organization_id
    bot_id = request.bot_id
    platform_user_id = request.platform_user_id
    platform_source = request.platform_source
    session_id = request.session_id

    await verify_organization(user, organization_id)
    if platform_source == "web":
        platform_user_id = user.id
    if not user_query:
        raise HTTPException(status_code=400, detail="user_query must not be empty.")

    bot = await _validate_bot(
        bot_id,
        organization_id,
        platform_source,
        user_id=user.id,
    )
    bot_system_prompt = bot.get("system_prompt") or None
    trace_id = new_trace_id()
    request_id = get_request_id()
    pipeline_started_at = perf_counter()
    user_message_id = str(uuid.uuid4())

    # Resolve the preceding turn before inserting this question. Freeze the
    # plan even when history is absent so the planner cannot reload this turn.
    previous_query = await load_previous_user_query(
        session_id=session_id,
        organization_id=organization_id,
        bot_id=bot_id,
        platform_user_id=platform_user_id,
        supabase=get_supabase() if session_id else None,
    )
    query_plan = await _build_live_query_plan(
        user_query=user_query,
        organization_id=organization_id,
        bot_id=bot_id,
        previous_query=previous_query,
    )

    if session_id:
        try:
            supabase_pre = get_supabase()
            now_iso = datetime.now(timezone.utc).isoformat()
            session_row = {
                "id": session_id,
                "organization_id": organization_id,
                "bot_id": bot_id,
                "platform_user_id": platform_user_id,
                "platform_source": platform_source,
                "started_at": now_iso,
                "last_message_at": now_iso,
            }
            try:
                await supabase_pre.table("chat_sessions").insert(
                    session_row
                ).execute()
            except Exception:
                await (
                    supabase_pre.table("chat_sessions")
                    .update({"last_message_at": now_iso})
                    .eq("id", session_id)
                    .eq("organization_id", organization_id)
                ).execute()

            await supabase_pre.table("chat_messages").insert(
                {
                    "id": user_message_id,
                    "session_id": session_id,
                    "organization_id": organization_id,
                    "role": "user",
                    "content": user_query,
                    "metadata": {
                        "trace_id": trace_id,
                        "request_id": request_id,
                    },
                }
            ).execute()
        except Exception as exc:
            logger.warning(
                "Pre-stream persistence failed (session=%s): %s",
                session_id,
                exc,
            )

    generation_trace: dict = {"answer_path_requested": answer_path_kwargs(organization_id, bot_id).get("answer_path", "legacy")}

    async def event_stream():
        status_queue: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()

        async def report_status(stage: str, details: dict) -> None:
            await status_queue.put((stage, details))

        planning_task = asyncio.create_task(
            plan_and_retrieve(
                user_query=user_query,
                query_plan=query_plan,
                load_history=False,
                organization_id=organization_id,
                bot_id=bot_id,
                session_id=session_id,
                platform_user_id=platform_user_id,
                supabase=get_supabase() if session_id else None,
                retrieval_top_k=10,
                rerank_top_k=5,
                transform_fn=transform_query,
                embedding_service_factory=get_embedding_service,
                retrieve_fn=retrieve_and_rerank,
                status_callback=report_status,
                **answer_path_kwargs(organization_id, bot_id),
            ),
            name=f"rag-plan-{trace_id}",
        )

        try:
            while not planning_task.done():
                try:
                    stage, details = await asyncio.wait_for(
                        status_queue.get(), timeout=15.0
                    )
                    yield _sse_frame(
                        {
                            "type": "status",
                            "stage": stage,
                            "trace_id": trace_id,
                            "elapsed_ms": int(
                                (perf_counter() - pipeline_started_at) * 1000
                            ),
                            **details,
                        }
                    )
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
            while not status_queue.empty():
                stage, details = status_queue.get_nowait()
                yield _sse_frame(
                    {
                        "type": "status",
                        "stage": stage,
                        "trace_id": trace_id,
                        "elapsed_ms": int(
                            (perf_counter() - pipeline_started_at) * 1000
                        ),
                        **details,
                    }
                )
            planned = await planning_task
            planned = prepare_answer_context(planned, system_prompt=bot_system_prompt)
        except asyncio.CancelledError:
            planning_task.cancel()
            raise
        except Exception as exc:
            log_event(
                logger,
                "rag_failed",
                level=logging.ERROR,
                trace_id=trace_id,
                organization_id=organization_id,
                bot_id=bot_id,
                phase="planning",
                error_type=type(exc).__name__,
            )
            yield _sse_frame(
                {
                    "type": "error",
                    "message": "RAG pre-processing failed. Please try again.",
                    "trace_id": trace_id,
                }
            )
            yield _sse_frame({"type": "done"})
            return

        rag_result = planned.rag_result
        planning_timings = (
            planned.timings.as_dict()
            if hasattr(getattr(planned, "timings", None), "as_dict")
            else {}
        )
        plan_metadata = getattr(planned.plan, "user_message_metadata", {})
        if not isinstance(plan_metadata, dict):
            plan_metadata = {}
        if session_id:
            try:
                await (
                    get_supabase()
                    .table("chat_messages")
                    .update(
                        {
                            "metadata": {
                                **plan_metadata,
                                "trace_id": trace_id,
                                "request_id": request_id,
                                "timings": planning_timings,
                            }
                        }
                    )
                    .eq("id", user_message_id)
                    .eq("organization_id", organization_id)
                ).execute()
            except Exception as exc:
                logger.warning(
                    "Failed to enrich user message metadata (session=%s): %s",
                    session_id,
                    exc,
                )

        log_event(
            logger,
            "rag_retrieval_complete",
            trace_id=trace_id,
            organization_id=organization_id,
            bot_id=bot_id,
            intent=planned.plan.effective_intent.value,
            decision=rag_result.decision,
            retrieval_count=rag_result.retrieval_count,
            evidence_count=rag_result.evidence_count,
            timings=planning_timings,
        )
        yield _sse_frame(
            {
                "type": "status",
                "stage": "generating",
                "trace_id": trace_id,
                "elapsed_ms": int((perf_counter() - pipeline_started_at) * 1000),
            }
        )

        full_answer: list[str] = []
        generation_started_at = perf_counter()
        if planned.plan.direct_answer is not None:
            full_answer = [planned.plan.direct_answer]
        else:
            try:
                async for token in iter_with_heartbeat(
                    generate_response_stream_for_path(
                        planned,
                        system_prompt=bot_system_prompt,
                        generation_trace=generation_trace,
                        legacy_stream_fn=generate_response_stream,
                    )
                ):
                    if token is not None:
                        full_answer.append(token)
                    yield ": keepalive\n\n"
            except Exception as exc:
                logger.error("LLM streaming failed: %s", exc)
                full_answer = [FALLBACK_MESSAGE]
        generation_seconds = perf_counter() - generation_started_at

        yield _sse_frame(
            {
                "type": "status",
                "stage": "finalizing",
                "trace_id": trace_id,
                "elapsed_ms": int((perf_counter() - pipeline_started_at) * 1000),
            }
        )
        finalization_started_at = perf_counter()
        async for result in iter_with_heartbeat(finalize_response_stream_for_path(
            "".join(full_answer).strip() or FALLBACK_MESSAGE, planned,
            generation_trace=generation_trace,
        )):
            if result is None:
                yield ": keepalive\n\n"
            else:
                finalized = result
        finalization_seconds = perf_counter() - finalization_started_at
        answer_text = finalized.answer
        final_sources = [
            SourceChunk(
                document_id=parent.document_id,
                document_name=parent.document_name,
                chunk_id=parent.id,
                chunk_index=parent.chunk_index,
                page_start=parent.page_start,
                page_end=parent.page_end,
                score=round(parent.best_child_similarity, 4),
            )
            for parent in finalized.parent_chunks
        ]

        persistence_seconds = 0.0
        if session_id and answer_text:
            yield _sse_frame(
                {
                    "type": "status",
                    "stage": "persisting",
                    "trace_id": trace_id,
                    "elapsed_ms": int(
                        (perf_counter() - pipeline_started_at) * 1000
                    ),
                }
            )
            persistence_started_at = perf_counter()
            try:
                supabase = get_supabase()
                await (
                    supabase.table("chat_sessions")
                    .update({"last_message_at": datetime.now(timezone.utc).isoformat()})
                    .eq("id", session_id)
                    .eq("organization_id", organization_id)
                ).execute()
                transformed = getattr(planned, "transformed_query", None)
                await supabase.table("chat_messages").insert(
                    {
                        "id": str(uuid.uuid4()),
                        "session_id": session_id,
                        "organization_id": organization_id,
                        "role": "assistant",
                        "content": answer_text,
                        "metadata": {
                            "trace_id": trace_id,
                            "request_id": request_id,
                            "sources": [source.model_dump() for source in final_sources],
                            "reranked_count": len(final_sources),
                            "query_intent": planned.plan.intent.value,
                            "effective_query_intent": planned.plan.effective_intent.value,
                            "answer_contract": planned.plan.answer_contract.value,
                            "notices": public_notices(finalized),
                            "answer_strategy": finalized.strategy.value, **delivery_outcome_metadata(finalized),
                            "answer_rejection_reason": finalized.rejection_reason,
                            "answer_acceptance": (
                                finalized.acceptance.to_dict()
                                if finalized.acceptance is not None
                                else None
                            ),
                            **grounded_trace_metadata(
                                planned,
                                claim_answer=finalized.claim_answer,
                                repair_trace=finalized.repair_trace,
                                canonical_draft=finalized.canonical_draft,
                                generation_trace=generation_trace,
                            ),
                            "query_transform": {
                                "used_llm": getattr(transformed, "used_llm", False),
                                "reason": getattr(
                                    transformed, "transform_reason", None
                                ),
                            },
                            "retrieval": {
                                "decision": rag_result.decision,
                                "retrieval_count": rag_result.retrieval_count,
                                "evidence_count": rag_result.evidence_count,
                            },
                            "timings": {
                                **planning_timings,
                                "generation_seconds": round(
                                    generation_seconds, 6
                                ),
                                "finalization_seconds": round(
                                    finalization_seconds, 6
                                ),
                            },
                        },
                    }
                ).execute()
            except Exception as exc:
                logger.warning(
                    "Failed to log assistant message (session=%s): %s",
                    session_id,
                    exc,
                )
            persistence_seconds = perf_counter() - persistence_started_at

        total_seconds = perf_counter() - pipeline_started_at
        yield _sse_frame(
            {
                "type": "sources",
                "sources": [source.model_dump() for source in final_sources],
            }
        )
        yield _sse_frame({"type": "metadata", "notices": public_notices(finalized) if request.supports_notices else []})
        if not request.supports_notices:
            answer_text = inline_notices(answer_text, public_notices(finalized))
        if answer_text:
            yield _sse_frame({"type": "token", "content": answer_text})
        yield _sse_frame(
            {
                "type": "status",
                "stage": "complete",
                "trace_id": trace_id,
                "elapsed_ms": int(total_seconds * 1000),
            }
        )
        log_event(
            logger,
            "rag_complete",
            trace_id=trace_id,
            organization_id=organization_id,
            bot_id=bot_id,
            strategy=finalized.strategy.value,
            source_count=len(final_sources),
            timings={
                **planning_timings,
                "generation_seconds": round(generation_seconds, 6),
                "finalization_seconds": round(finalization_seconds, 6),
                "persistence_seconds": round(persistence_seconds, 6),
                "total_seconds": round(total_seconds, 6),
            },
        )
        yield _sse_frame({"type": "done", **delivery_outcome_metadata(finalized)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Trace-ID": trace_id,
        },
    )


# ── Human Handoff ─────────────────────────────────────────────


class HandoffRequest(BaseModel):
    """Request body for user requesting human agent."""

    session_id: str
    organization_id: str
    bot_id: str


class HandoffResponse(BaseModel):
    """Response confirming handoff request."""

    message: str
    session_id: str
    new_status: str


@router.post("/request-human", response_model=HandoffResponse)
async def request_human(
    body: HandoffRequest,
    user: CurrentUser = Depends(require_approved),
) -> HandoffResponse:
    """User requests a human agent to take over the chat session.

    Sets session status to 'human_takeover' and inserts a system message
    so the admin sees the escalation in the Inbox.
    """
    await verify_organization(user, body.organization_id)
    await verify_session_access(user, body.session_id, body.organization_id)
    supabase = get_supabase()

    try:
        # Verify session exists
        session_result = await (
            supabase.table("chat_sessions")
            .select("id, status")
            .eq("id", body.session_id)
            .eq("organization_id", body.organization_id)
            .limit(1)
        ).execute()

        if not session_result.data:
            raise HTTPException(status_code=404, detail="Session not found.")

        # Update status to human_takeover
        await (
            supabase.table("chat_sessions")
            .update({"status": "human_takeover", "last_message_at": datetime.now(timezone.utc).isoformat()})
            .eq("id", body.session_id)
            .eq("organization_id", body.organization_id)
        ).execute()

        # Insert system message for visibility in Inbox
        system_msg = {
            "id": str(uuid.uuid4()),
            "session_id": body.session_id,
            "organization_id": body.organization_id,
            "role": "system",
            "content": "ผู้ใช้ขอพูดคุยกับเจ้าหน้าที่",
            "metadata": {"handoff_requested_by": user.id},
        }
        await (supabase.table("chat_messages").insert(system_msg)).execute()

        logger.info(
            "Human handoff requested: session=%s, user=%s",
            body.session_id,
            user.id,
        )

        return HandoffResponse(
            message="Handoff requested successfully.",
            session_id=body.session_id,
            new_status="human_takeover",
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Handoff request failed (session=%s): %s", body.session_id, exc)
        raise HTTPException(status_code=500, detail="Handoff request failed. Please try again.")


class CancelHandoffRequest(BaseModel):
    """Request body for cancelling a human handoff."""

    session_id: str
    organization_id: str


@router.post("/cancel-human", response_model=HandoffResponse)
async def cancel_human(
    body: CancelHandoffRequest,
    user: CurrentUser = Depends(require_approved),
) -> HandoffResponse:
    """User cancels a pending human handoff request.

    Reverts session status back to 'active' so the bot resumes answering.
    Only allowed when current status is 'human_takeover'.
    """
    await verify_organization(user, body.organization_id)
    await verify_session_access(user, body.session_id, body.organization_id)
    supabase = get_supabase()

    try:
        session_result = await (
            supabase.table("chat_sessions")
            .select("id, status")
            .eq("id", body.session_id)
            .eq("organization_id", body.organization_id)
            .limit(1)
        ).execute()

        if not session_result.data:
            raise HTTPException(status_code=404, detail="Session not found.")

        if session_result.data[0]["status"] != "human_takeover":
            raise HTTPException(status_code=400, detail="Session is not in human_takeover status.")

        await (
            supabase.table("chat_sessions")
            .update({"status": "active", "last_message_at": datetime.now(timezone.utc).isoformat()})
            .eq("id", body.session_id)
            .eq("organization_id", body.organization_id)
        ).execute()

        system_msg = {
            "id": str(uuid.uuid4()),
            "session_id": body.session_id,
            "organization_id": body.organization_id,
            "role": "system",
            "content": "ผู้ใช้ยกเลิกการเรียกเจ้าหน้าที่",
            "metadata": {"handoff_cancelled_by": user.id},
        }
        await (supabase.table("chat_messages").insert(system_msg)).execute()

        logger.info(
            "Human handoff cancelled: session=%s, user=%s",
            body.session_id,
            user.id,
        )

        return HandoffResponse(
            message="Handoff cancelled successfully.",
            session_id=body.session_id,
            new_status="active",
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Cancel handoff failed (session=%s): %s", body.session_id, exc)
        raise HTTPException(status_code=500, detail="Cancel handoff failed. Please try again.")


# ── Send Plain Message (during handoff) ──────────────────────


class SendMessageRequest(BaseModel):
    """Request body for sending a plain user message (no RAG)."""

    session_id: str
    organization_id: str
    content: str


class SendMessageResponse(BaseModel):
    """Response after inserting a plain message."""

    id: str
    content: str
    role: str


@router.post("/send-message", response_model=SendMessageResponse)
async def send_user_message(
    body: SendMessageRequest,
    user: CurrentUser = Depends(require_approved),
) -> SendMessageResponse:
    """Send a plain user message into an existing session (no RAG pipeline).

    Used when the session is in human_takeover mode — the user can keep
    sending messages that the admin will see in the Inbox.
    """
    await verify_organization(user, body.organization_id)
    await verify_session_access(user, body.session_id, body.organization_id)
    content = body.content.strip()
    if not content:
        raise HTTPException(status_code=400, detail="Message content must not be empty.")

    supabase = get_supabase()

    # Verify session exists
    session_result = await (
        supabase.table("chat_sessions")
        .select("id, status")
        .eq("id", body.session_id)
        .eq("organization_id", body.organization_id)
        .limit(1)
    ).execute()

    if not session_result.data:
        raise HTTPException(status_code=404, detail="Session not found.")

    # Insert user message
    msg_id = str(uuid.uuid4())
    msg_row = {
        "id": msg_id,
        "session_id": body.session_id,
        "organization_id": body.organization_id,
        "role": "user",
        "content": content,
    }
    await (supabase.table("chat_messages").insert(msg_row)).execute()

    # Update last_message_at
    await (
        supabase.table("chat_sessions")
        .update({"last_message_at": datetime.now(timezone.utc).isoformat()})
        .eq("id", body.session_id)
        .eq("organization_id", body.organization_id)
    ).execute()

    logger.info("Plain message sent: session=%s, user=%s", body.session_id, user.id)

    return SendMessageResponse(id=msg_id, content=content, role="user")
