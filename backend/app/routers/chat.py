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
import time
import uuid
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.auth import CurrentUser, require_approved, verify_organization, verify_session_access
from app.core.database import get_supabase
from app.core.utils import sanitize_user_input
from app.services.ai_models import get_embedding_service
from app.services.citation_utils import clean_invalid_citations, inject_fallback_citations
from app.services.llm_generator import generate_response, generate_response_stream, _build_topics_response
from app.services.rag_pipeline import retrieve_and_rerank

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["Chat"])


# ── Request / Response Models ────────────────────────────────────


class ChatRequest(BaseModel):
    """Request schema for the omnichannel RAG chat endpoint."""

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

    # Visibility check for web users
    if user_id and bot.get("visibility") == "restricted":
        visible_to = bot.get("visible_to") or []
        if user_id not in visible_to:
            # Check if user is Org Admin (they can always access)
            try:
                mem = await (
                    supabase.table("org_members")
                    .select("org_role")
                    .eq("user_id", user_id)
                    .eq("organization_id", organization_id)
                    .single()
                ).execute()
                if not mem.data or mem.data.get("org_role") != "admin":
                    raise HTTPException(status_code=403, detail="You don't have access to this bot.")
            except HTTPException:
                raise
            except Exception:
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

    try:
        t0 = time.time()

        # ── Step 1: Encode query ────────────────────────────────
        embedder = get_embedding_service()
        query_embedding = await embedder.embed_query(user_query)

        t1 = time.time()
        logger.info("Step 1 Embed: %.1fs (org=%s, query_len=%d)", t1 - t0, organization_id, len(user_query))

        # ── Step 2+3: Retrieve + Rerank (shared pipeline) ──────
        rag_result = await retrieve_and_rerank(
            query_text=user_query,
            query_embedding=query_embedding,
            organization_id=organization_id,
            bot_id=bot_id,
            retrieval_top_k=10,
            rerank_top_k=5,
        )
        parent_results = rag_result.parent_chunks

        t2 = time.time()
        logger.info("Step 2+3 Search+Rerank: %.1fs — %d parent chunks (org=%s)", t2 - t1, len(parent_results), organization_id)

        # ── Filter low-quality chunks & decide topic list vs LLM ──
        # High similarity (>= 0.25) = specific question → LLM answers
        # Low similarity + multiple chunks = broad/vague → topic list
        SPECIFIC_THRESHOLD = 0.25
        MIN_SIMILARITY = 0.3
        if parent_results:
            best_sim = parent_results[0].best_child_similarity
            cutoff = max(MIN_SIMILARITY, best_sim * 0.6)
            parent_results = [p for p in parent_results if p.best_child_similarity >= cutoff]

        best_score = parent_results[0].best_child_similarity if parent_results else 0
        _is_broad = len(parent_results) >= 2 and best_score < SPECIFIC_THRESHOLD

        logger.info(
            "RAG decision: chunks=%d, best_score=%.4f, threshold=%.2f, is_broad=%s",
            len(parent_results), best_score, SPECIFIC_THRESHOLD, _is_broad,
        )
        for i, p in enumerate(parent_results[:5]):
            logger.info("  chunk[%d] sim=%.4f", i, p.best_child_similarity)

        if parent_results:
            surviving_texts = [p.text for p in parent_results]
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
        else:
            surviving_texts = []
            sources = []

        if _is_broad:
            answer = _build_topics_response(surviving_texts)
            t3 = t4 = time.time()
            logger.info("Topic bypass: %d chunks → topic listing (org=%s)", len(parent_results), organization_id)
        else:
            t3 = time.time()
            # ── Step 4: Generate response via LLM ───────────────────
            answer = await generate_response(
                user_query=user_query,
                retrieved_contexts=surviving_texts,
                system_prompt=bot_system_prompt,
            )
            # Citation post-processing: clean invalid refs, inject fallback if LLM forgot
            answer = clean_invalid_citations(answer, len(surviving_texts))
            answer = inject_fallback_citations(answer, len(surviving_texts))

        t4 = time.time()
        logger.info("Step 4 LLM: %.1fs (org=%s, answer_len=%d)", t4 - t3, organization_id, len(answer))
        logger.info("Total RAG pipeline: %.1fs", t4 - t0)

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
            answer=answer,
            session_id=session_id,
            sources=sources,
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


@router.post("/ask/stream")
async def ask_question_stream(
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

    # Steps 1-3 run before streaming starts
    t0 = time.time()

    try:
        embedder = get_embedding_service()
        query_embedding = await embedder.embed_query(user_query)

        rag_result = await retrieve_and_rerank(
            query_text=user_query,
            query_embedding=query_embedding,
            organization_id=organization_id,
            bot_id=bot_id,
            retrieval_top_k=10,
            rerank_top_k=5,
        )
        parent_results = rag_result.parent_chunks

        # ── Filter low-quality chunks & decide topic list vs LLM ──
        # High similarity (>= 0.25) = specific question → LLM answers
        # Low similarity + multiple chunks = broad/vague → topic list
        SPECIFIC_THRESHOLD = 0.25
        MIN_SIMILARITY = 0.3
        if parent_results:
            best_sim = parent_results[0].best_child_similarity
            cutoff = max(MIN_SIMILARITY, best_sim * 0.6)
            parent_results = [p for p in parent_results if p.best_child_similarity >= cutoff]

        best_score = parent_results[0].best_child_similarity if parent_results else 0
        _is_broad = len(parent_results) >= 2 and best_score < SPECIFIC_THRESHOLD

        print(f"\n{'='*60}")
        print(f"[RAG] chunks={len(parent_results)}, best_score={best_score:.4f}, threshold={SPECIFIC_THRESHOLD}, is_broad={_is_broad}")
        for i, p in enumerate(parent_results[:5]):
            print(f"[RAG]   chunk[{i}] sim={p.best_child_similarity:.4f} | {p.text[:50].replace(chr(10),' ')}")
        print(f"{'='*60}\n")

        if parent_results:
            surviving_texts = [p.text for p in parent_results]
            sources: list[SourceChunk] = [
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
        else:
            surviving_texts = []
            sources = []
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
            }
            await (supabase_msg.table("chat_messages").insert(user_msg)).execute()
        except Exception as msg_exc:
            logger.warning("Failed to save user message (session=%s): %s", session_id, msg_exc)

    async def event_stream():
        # Send sources first so frontend can display them
        sources_data = json.dumps(
            {"type": "sources", "sources": [s.model_dump() for s in sources]},
            ensure_ascii=False,
        )
        yield f"data: {sources_data}\n\n"

        # Stream LLM tokens (or bypass with topic list)
        full_answer = []
        try:
            if _is_broad:
                topics_text = _build_topics_response(surviving_texts)
                full_answer.append(topics_text)
                token_data = json.dumps(
                    {"type": "token", "content": topics_text},
                    ensure_ascii=False,
                )
                yield f"data: {token_data}\n\n"
            else:
                async for token in generate_response_stream(
                    user_query=user_query,
                    retrieved_contexts=surviving_texts,
                    system_prompt=bot_system_prompt,
                ):
                    full_answer.append(token)
                    token_data = json.dumps(
                        {"type": "token", "content": token},
                        ensure_ascii=False,
                    )
                    yield f"data: {token_data}\n\n"
        except Exception as stream_exc:
            logger.error("LLM streaming failed: %s", stream_exc)
            error_data = json.dumps(
                {"type": "token", "content": "\n\n(ขออภัย เกิดข้อผิดพลาดขณะประมวลผล)"},
                ensure_ascii=False,
            )
            yield f"data: {error_data}\n\n"
        finally:
            # Save assistant message in finally — runs even if client disconnects
            answer_text = "".join(full_answer)

            # Citation post-processing: clean invalid refs, inject fallback if LLM forgot
            if answer_text and not _is_broad and sources:
                cleaned = clean_invalid_citations(answer_text, len(sources))
                corrected = inject_fallback_citations(cleaned, len(sources))
                if corrected != answer_text:
                    yield f"data: {json.dumps({'type': 'replace', 'content': corrected}, ensure_ascii=False)}\n\n"
                    answer_text = corrected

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
                            "sources": [s.model_dump() for s in sources],
                            "reranked_count": len(sources),
                        },
                    }
                    await (supabase.table("chat_messages").insert(assistant_msg)).execute()
                except Exception as log_exc:
                    logger.warning("Failed to log assistant message (session=%s): %s", session_id, log_exc)

            logger.info("Stream complete: %.1fs total (org=%s)", time.time() - t0, organization_id)

        # ALWAYS send done signal — even if streaming errored
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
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
