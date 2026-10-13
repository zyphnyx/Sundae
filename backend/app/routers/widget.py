"""
SUNDAE Backend — Web Widget Router

Public-facing API for the embeddable chat widget. No JWT auth required —
only the bot_id is needed, and the bot must have is_web_enabled=True.

Anonymous visitors get a session ID stored in their browser's localStorage.

Endpoints:
    POST /api/widget/chat/{bot_id}        → Send message + get AI response (SSE stream)
    GET  /api/widget/history/{session_id}  → Get chat history for a session
    POST /api/widget/session/{bot_id}      → Create a new anonymous session

SECURITY:
    - No JWT auth — this is intentionally public.
    - Bot must have is_web_enabled=True.
    - Rate limiting should be added at the reverse proxy layer (nginx/cloudflare).
    - CORS is handled by the main FastAPI middleware.
"""

from __future__ import annotations

import hashlib
import hmac as hmac_lib
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.database import get_supabase
from app.core.limiter import limiter
from app.core.utils import sanitize_user_input
from app.services.ai_models import get_embedding_service
from app.services.system_notices import public_notices, inline_notices
from app.services.answer_outcome import delivery_outcome_metadata, planner_retry_metadata
from app.services.grounded_answer import (
    finalize_generated_answer,
    grounded_trace_metadata,
    prepare_answer_context,
    generate_response_stream_for_path,
    finalize_response_stream_for_path,
)
from app.services.answer_rollout import answer_path_kwargs
from app.services.llm_generator import (
    FALLBACK_MESSAGE,
    generate_response_stream,
)
from app.services.query_orchestrator import (
    build_semantic_query_plan,
    load_previous_user_query,
    plan_and_retrieve,
)
from app.services.query_transformer import transform_query
from app.services.semantic_query_planner import SemanticPlannerError
from app.services.rag_pipeline import retrieve_and_rerank
from app.utils.async_stream import iter_with_heartbeat

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/widget", tags=["Web Widget"])


# ── Session HMAC Helpers ─────────────────────────────────────────


def _session_signature(session_id: str, secret: str) -> str:
    return hmac_lib.new(secret.encode(), session_id.encode(), hashlib.sha256).hexdigest()


def _sign_session(session_id: str) -> str:
    settings = get_settings()
    secret = settings.widget_session_hmac_secret
    if not secret:
        raise HTTPException(status_code=503, detail="Widget session signing key is not configured.")
    return _session_signature(session_id, secret)


def _verify_session_token(session_id: str, token: str) -> bool:
    settings = get_settings()
    current_secret = settings.widget_session_hmac_secret

    # No implicit JWT fallback. Legacy verification requires the explicit
    # previous-key slot and its bounded expiry below.
    if not current_secret:
        return False

    matches = hmac_lib.compare_digest(
        _session_signature(session_id, current_secret),
        token,
    )

    previous_secret = settings.widget_session_hmac_previous_secret
    previous_expires_at = settings.widget_session_hmac_previous_secret_expires_at
    if (
        previous_secret
        and previous_expires_at is not None
        and datetime.now(timezone.utc) < previous_expires_at
    ):
        # Do not short-circuit after a current-key match. Every eligible key is
        # checked with compare_digest so key rotation does not add a timing leak.
        matches |= hmac_lib.compare_digest(
            _session_signature(session_id, previous_secret),
            token,
        )

    return matches


# ── Models ───────────────────────────────────────────────────────


class WidgetChatRequest(BaseModel):
    """Request for sending a chat message from the widget."""

    supports_notices: bool = False
    message: str = Field(..., min_length=1, max_length=5000, description="The visitor's question")
    session_id: Optional[str] = Field(
        None, description="Existing session ID (from localStorage)"
    )
    session_token: Optional[str] = Field(
        None, description="HMAC token for session ownership verification"
    )


class WidgetSessionResponse(BaseModel):
    """Response when creating a new widget session."""

    session_id: str
    session_token: str
    bot_name: str


class WidgetMessageResponse(BaseModel):
    """A single chat message."""

    id: str
    role: str
    content: str
    created_at: str
    notices: list[dict[str, str]] = Field(default_factory=list)


class SourceChunk(BaseModel):
    """Source reference for the widget."""

    document_id: str
    document_name: Optional[str] = None
    chunk_id: str
    chunk_index: int
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    score: float


# ── Helper: Validate bot for widget ─────────────────────────────


async def _get_widget_bot(bot_id: str) -> dict:
    """Validate that the bot exists and has web chat enabled."""
    supabase = get_supabase()

    try:
        result = await (
            supabase.table("bots")
            .select("id, organization_id, name, system_prompt, is_web_enabled, is_active, visibility")
            .eq("id", bot_id)
            .limit(1)
        ).execute()
    except Exception as exc:
        logger.error("Failed to look up bot %s: %s", bot_id, exc)
        raise HTTPException(status_code=500, detail="Failed to look up bot.")

    if not result.data:
        raise HTTPException(status_code=404, detail="Bot not found.")

    bot = result.data[0]

    if not bot.get("is_active", True):
        raise HTTPException(status_code=403, detail="This bot is currently disabled.")

    if not bot.get("is_web_enabled", False):
        raise HTTPException(
            status_code=403,
            detail="Web chat is not enabled for this bot.",
        )

    if bot.get("visibility", "all") != "all":
        raise HTTPException(
            status_code=403,
            detail="This bot is not available for public access.",
        )

    return bot


# ── Create Session ───────────────────────────────────────────────


@router.post("/session/{bot_id}", response_model=WidgetSessionResponse)
@limiter.limit("20/minute")
async def create_widget_session(request: Request, bot_id: str) -> WidgetSessionResponse:
    """Create a new anonymous chat session for the widget.

    The frontend stores the returned session_id in localStorage
    and sends it with each subsequent message.
    """
    bot = await _get_widget_bot(bot_id)

    session_id = str(uuid.uuid4())
    visitor_id = f"widget_{uuid.uuid4().hex[:12]}"

    supabase = get_supabase()
    try:
        await (
            supabase.table("chat_sessions")
            .insert({
                "id": session_id,
                "organization_id": bot["organization_id"],
                "bot_id": bot_id,
                "channel": "web",
                "platform_source": "web",
                "platform_user_id": visitor_id,
                "external_user_id": visitor_id,
                "status": "active",
                "last_message_at": "now()",
            })
        ).execute()
    except Exception as exc:
        logger.error("Failed to create widget session: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to create chat session.")

    logger.info("[Widget] Session created: %s for bot %s", session_id, bot_id)

    return WidgetSessionResponse(
        session_id=session_id,
        session_token=_sign_session(session_id),
        bot_name=bot.get("name", "SUNDAE Bot"),
    )


# ── Chat (SSE Streaming) ────────────────────────────────────────


@router.post("/chat/{bot_id}")
@limiter.limit("30/minute")
async def widget_chat(
    request: Request,
    bot_id: str,
    body: WidgetChatRequest,
) -> StreamingResponse:
    """Process a widget visitor's message through the RAG pipeline (SSE stream).

    The response is streamed as Server-Sent Events:
        data: {"type":"token","content":"..."}
        data: {"type":"sources","sources":[...]}
        data: {"type":"done","session_id":"..."}
    """
    bot = await _get_widget_bot(bot_id)
    organization_id = bot["organization_id"]
    user_text = sanitize_user_input(body.message)

    if not user_text:
        raise HTTPException(status_code=400, detail="Message must not be empty.")

    supabase = get_supabase()

    # ── Resolve or create session ────────────────────────────────
    session_id = body.session_id

    if session_id:
        # Verify HMAC token ownership before trusting session_id
        if not body.session_token or not _verify_session_token(session_id, body.session_token):
            session_id = None

    if session_id:
        # Verify session exists and belongs to this bot
        try:
            sess_result = await (
                supabase.table("chat_sessions")
                .select("id, status")
                .eq("id", session_id)
                .eq("bot_id", bot_id)
                .limit(1)
            ).execute()

            if not sess_result.data:
                # Session not found — create new
                session_id = None
            else:
                session_status = sess_result.data[0].get("status", "active")
                if session_status == "human_takeover":
                    # Save message but don't run AI — admin is handling
                    msg_id = str(uuid.uuid4())
                    await (
                        supabase.table("chat_messages")
                        .insert({
                            "id": msg_id,
                            "session_id": session_id,
                            "organization_id": organization_id,
                            "role": "user",
                            "content": user_text,
                        })
                    ).execute()
                    await (
                        supabase.table("chat_sessions")
                        .update({"last_message_at": "now()"})
                        .eq("id", session_id)
                        .eq("organization_id", organization_id)
                    ).execute()

                    # Return a non-streaming response indicating handoff
                    async def handoff_stream():
                        data = json.dumps(
                            {"type": "token", "content": "กำลังเชื่อมต่อ Admin กรุณารอสักครู่..."},
                        )
                        yield f"data: {data}\n\n"
                        yield f"data: {json.dumps({'type': 'done', 'session_id': session_id, 'session_token': _sign_session(session_id), 'session_status': 'human_takeover'})}\n\n"

                    return StreamingResponse(
                        handoff_stream(),
                        media_type="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                    )
        except Exception as exc:
            logger.warning("Failed to verify widget session: %s", exc)
            session_id = None

    if not session_id:
        # Create session inline
        session_id = str(uuid.uuid4())
        visitor_id = f"widget_{uuid.uuid4().hex[:12]}"
        try:
            await (
                supabase.table("chat_sessions")
                .insert({
                    "id": session_id,
                    "organization_id": organization_id,
                    "bot_id": bot_id,
                    "channel": "web",
                    "platform_source": "web",
                    "platform_user_id": visitor_id,
                    "external_user_id": visitor_id,
                    "status": "active",
                    "last_message_at": "now()",
                })
            ).execute()
        except Exception as exc:
            logger.warning("Failed to create widget session inline: %s", exc)

    # Resolve conversation context before persisting the current turn so a
    # FOLLOW_UP can only see the preceding user message.
    previous_query = await load_previous_user_query(
        session_id=session_id,
        organization_id=organization_id,
        bot_id=bot_id,
        supabase=supabase,
    )
    try:
        query_plan = await build_semantic_query_plan(
            user_text,
            organization_id=organization_id,
            bot_id=bot_id,
            previous_query=previous_query,
            supabase=supabase,
        )
    except SemanticPlannerError as exc:
        retry = planner_retry_metadata(getattr(exc, "planner_retry", None))
        logger.warning("[Widget] Semantic query planning failed: %s; retry=%s", str(exc), retry,
            extra={"planner_retry": retry})
        raise HTTPException(
            status_code=503,
            detail="Question planning is temporarily unavailable. Please try again.",
        ) from exc

    # ── Save user message ────────────────────────────────────────
    try:
        await (
            supabase.table("chat_messages")
            .insert({
                "id": str(uuid.uuid4()),
                "session_id": session_id,
                "organization_id": organization_id,
                "role": "user",
                "content": user_text,
                "metadata": query_plan.user_message_metadata,
            })
        ).execute()
    except Exception as exc:
        logger.warning("Failed to save widget user message: %s", exc)

    # ── RAG Pipeline (pre-streaming) ─────────────────────────────
    t0 = time.time()

    try:
        planned = await plan_and_retrieve(
            user_query=user_text,
            organization_id=organization_id,
            bot_id=bot_id,
            session_id=session_id,
            query_plan=query_plan,
            load_history=False,
            supabase=supabase,
            retrieval_top_k=10,
            rerank_top_k=5,
            transform_fn=transform_query,
            embedding_service_factory=get_embedding_service,
            retrieve_fn=retrieve_and_rerank,
            **answer_path_kwargs(organization_id, bot_id),
        )
        planned = prepare_answer_context(planned)
        rag_result = planned.rag_result
        surviving_texts = rag_result.surviving_texts

    except Exception as exc:
        logger.error("[Widget] RAG pre-processing failed: %s", exc)
        raise HTTPException(status_code=500, detail="Processing failed. Please try again.")

    t_pre = time.time()
    logger.info("[Widget] Pre-processing: %.1fs (bot=%s)", t_pre - t0, bot_id)

    # ── Stream LLM response ──────────────────────────────────────

    generation_trace: dict = {"answer_path_requested": answer_path_kwargs(organization_id, bot_id).get("answer_path", "legacy")}

    async def event_stream():
        # Buffer tokens until grounding validation completes. This prevents
        # clients without replacement-event support from displaying rejected
        # model output.
        full_answer = []
        if planned.plan.direct_answer is not None:
            full_answer = [planned.plan.direct_answer]
        else:
            try:
                async for token in iter_with_heartbeat(
                    generate_response_stream_for_path(
                        planned,
                        generation_trace=generation_trace,
                        legacy_stream_fn=generate_response_stream,
                    )
                ):
                    if token is not None:
                        full_answer.append(token)
                    yield ": keepalive\n\n"
            except Exception as stream_exc:
                logger.error("[Widget] LLM streaming failed: %s", stream_exc)
                full_answer = [FALLBACK_MESSAGE]

        # Save assistant message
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

        logger.info(
            "[Widget] Finalized answer (bot=%s, strategy=%s)",
            bot_id,
            answer_strategy.value,
        )

        # Persist before exposing terminal SSE frames. Clients may close the
        # connection immediately after the `done` event.
        try:
            sb = get_supabase()
            await (
                sb.table("chat_messages")
                .insert({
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
                })
            ).execute()
            await (
                sb.table("chat_sessions")
                .update({"last_message_at": "now()"})
                .eq("id", session_id)
                .eq("organization_id", organization_id)
            ).execute()
        except Exception as log_exc:
            logger.warning("[Widget] Failed to save assistant message: %s", log_exc)

        sources_data = json.dumps(
            {
                "type": "sources",
                "sources": [source.model_dump() for source in final_sources],
            },
            ensure_ascii=False,
        )
        yield f"data: {sources_data}\n\n"
        yield f"data: {json.dumps({'type': 'metadata', 'notices': public_notices(finalized) if body.supports_notices else []})}\n\n"
        if not body.supports_notices:
            answer_text = inline_notices(answer_text, public_notices(finalized))
        if answer_text:
            token_data = json.dumps(
                {"type": "token", "content": answer_text},
                ensure_ascii=False,
            )
            yield f"data: {token_data}\n\n"

        logger.info("[Widget] Stream complete: %.1fs total (bot=%s)", time.time() - t0, bot_id)

        # The protocol-completion event must be the final SSE frame.
        yield f"data: {json.dumps({'type': 'done', 'session_id': session_id, 'session_token': _sign_session(session_id), 'session_status': 'active', **delivery_outcome_metadata(finalized)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _widget_message(record, supports_notices):
    notices = (record.get("metadata") or {}).get("notices") or []
    return WidgetMessageResponse(
        id=record["id"], role=record["role"], created_at=record["created_at"],
        content=record["content"] if supports_notices else inline_notices(record["content"], notices),
        notices=notices if supports_notices else [],
    )


# ── Chat History ─────────────────────────────────────────────────


@router.get("/history/{session_id}", response_model=list[WidgetMessageResponse])
@limiter.limit("30/minute")
async def get_widget_history(
    request: Request,
    session_id: str,
    session_token: str = Query(..., description="HMAC token for session ownership verification"),
    supports_notices: bool = False,
) -> list[WidgetMessageResponse]:
    """Get chat history for a widget session.

    Used when the visitor refreshes the page — the widget reloads
    messages from localStorage session_id.
    Requires session_token (HMAC) to prevent session enumeration.
    """
    if not _verify_session_token(session_id, session_token):
        raise HTTPException(status_code=403, detail="Invalid session token.")

    supabase = get_supabase()

    try:
        result = await (
            supabase.table("chat_messages")
            .select("id, role, content, created_at, metadata")
            .eq("session_id", session_id)
            .order("created_at", desc=False)
        ).execute()

        return [_widget_message(m, supports_notices) for m in (result.data or [])]

    except Exception as exc:
        logger.error("[Widget] Failed to get history for session %s: %s", session_id, exc)
        raise HTTPException(status_code=500, detail="Failed to load chat history.")


# ── List bots in same org ────────────────────────────────────────


@router.get("/bots")
@limiter.limit("30/minute")
async def list_widget_bots(
    request: Request,
    org_id: str = Query(None, description="Organization ID"),
    bot_id: str = Query(None, description="Any web-enabled bot (legacy, resolves to org)"),
) -> list[dict]:
    """Return all web-enabled bots for an org.

    Accepts either org_id directly OR bot_id to resolve the org.
    Used by the widget to build the bot selection screen.
    """
    if not org_id and not bot_id:
        raise HTTPException(status_code=400, detail="Provide org_id or bot_id.")

    if not org_id:
        bot = await _get_widget_bot(bot_id)
        org_id = bot["organization_id"]

    supabase = get_supabase()
    try:
        result = await (
            supabase.table("bots")
            .select("id, name")
            .eq("organization_id", org_id)
            .eq("is_web_enabled", True)
            .eq("is_active", True)
            .eq("visibility", "all")
            .order("name")
        ).execute()
        all_bots = result.data or []

        # Exclude bots that have no documents linked
        docs_result = await (
            supabase.table("documents")
            .select("bot_ids")
            .eq("organization_id", org_id)
        ).execute()
        bots_with_docs: set[str] = set()
        for doc in (docs_result.data or []):
            for bid in (doc.get("bot_ids") or []):
                bots_with_docs.add(bid)

        return [b for b in all_bots if b["id"] in bots_with_docs]
    except Exception as exc:
        logger.error("[Widget] Failed to list bots for org %s: %s", org_id, exc)
        raise HTTPException(status_code=500, detail="Failed to list bots.")


# ── Poll for admin replies ───────────────────────────────────────


class WidgetPollResponse(BaseModel):
    """Response for widget polling — new messages and session status."""

    messages: list[WidgetMessageResponse] = []
    session_status: str = "active"


@router.get("/poll/{session_id}", response_model=WidgetPollResponse)
@limiter.limit("60/minute")
async def poll_widget_session(
    request: Request,
    session_id: str,
    after: str = Query(..., description="ISO timestamp — return messages created after this"),
    token: str = Query(..., description="HMAC session token for ownership verification"),
    supports_notices: bool = False,
) -> WidgetPollResponse:
    """Poll for new messages in a widget session (admin replies).

    Called by the widget every 3–10 seconds when the session is in
    human_takeover status.  Returns:
      - messages: admin replies received since 'after'
      - session_status: current status of the session
    """
    if not _verify_session_token(session_id, token):
        raise HTTPException(status_code=403, detail="Invalid session token.")

    supabase = get_supabase()
    try:
        sess = await (
            supabase.table("chat_sessions")
            .select("status")
            .eq("id", session_id)
            .limit(1)
        ).execute()
        if not sess.data:
            raise HTTPException(status_code=404, detail="Session not found.")

        session_status = sess.data[0].get("status", "active")

        msgs = await (
            supabase.table("chat_messages")
            .select("id, role, content, created_at, metadata")
            .eq("session_id", session_id)
            .gt("created_at", after)
            .order("created_at", desc=False)
        ).execute()

        return WidgetPollResponse(
            messages=[_widget_message(m, supports_notices) for m in (msgs.data or [])],
            session_status=session_status,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[Widget] Poll failed for session %s: %s", session_id, exc)
        raise HTTPException(status_code=500, detail="Poll failed.")


# ── Request Human Handoff ─────────────────────────────────────


class WidgetHandoffRequest(BaseModel):
    session_id: str
    session_token: str


class WidgetHandoffResponse(BaseModel):
    message: str
    new_status: str


@router.post("/request-human", response_model=WidgetHandoffResponse)
@limiter.limit("10/minute")
async def widget_request_human(
    request: Request,
    body: WidgetHandoffRequest,
) -> WidgetHandoffResponse:
    """Anonymous user requests a human agent via the widget."""
    if not _verify_session_token(body.session_id, body.session_token):
        raise HTTPException(status_code=403, detail="Invalid session token.")

    supabase = get_supabase()
    try:
        sess = await (
            supabase.table("chat_sessions")
            .select("id, status, organization_id")
            .eq("id", body.session_id)
            .limit(1)
        ).execute()
        if not sess.data:
            raise HTTPException(status_code=404, detail="Session not found.")

        session = sess.data[0]
        if session["status"] == "human_takeover":
            return WidgetHandoffResponse(message="Already waiting for agent.", new_status="human_takeover")

        now_iso = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()

        await (
            supabase.table("chat_sessions")
            .update({"status": "human_takeover", "last_message_at": now_iso})
            .eq("id", body.session_id)
        ).execute()

        system_msg = {
            "id": str(uuid.uuid4()),
            "session_id": body.session_id,
            "organization_id": session["organization_id"],
            "role": "system",
            "content": "ผู้ใช้ขอพูดคุยกับเจ้าหน้าที่ (ผ่าน Widget)",
        }
        await (supabase.table("chat_messages").insert(system_msg)).execute()

        logger.info("[Widget] Human handoff requested: session=%s", body.session_id)
        return WidgetHandoffResponse(message="Handoff requested.", new_status="human_takeover")

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[Widget] Handoff failed for session %s: %s", body.session_id, exc)
        raise HTTPException(status_code=500, detail="Handoff request failed.")
