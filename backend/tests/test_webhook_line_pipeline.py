"""Offline contracts for LINE's shared grounded-answer handoff."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.citation_utils import GroundedAnswerStrategy
from app.services.grounded_answer import GroundedTurnResult, GroundedAnswerTimings
from app.services.rag_pipeline import RerankedResult
from app.services.query_orchestrator import build_query_plan


@pytest.mark.asyncio
async def test_line_history_is_resolved_before_persistence_and_shared_execution(
    monkeypatch,
) -> None:
    """LINE must preserve a prior literal request just like the Web planner."""

    from app.routers import webhook_line

    previous = "คัดข้อความหัวข้อ 1 จากคู่มือความปลอดภัย"
    resolved = build_query_plan(
        "แล้วหัวข้อถัดไปล่ะ ขอข้อความครบเหมือนเดิม",
        previous_query=previous,
    )
    planned = SimpleNamespace(plan=resolved, rag_result=RerankedResult([], []))
    load_history = AsyncMock(return_value=previous)
    save_message = AsyncMock()
    reply = AsyncMock()
    supabase = object()
    execute = AsyncMock(
        return_value=GroundedTurnResult(
            planned=planned,
            answer="คัดข้อความหัวข้อ 2 จากคู่มือความปลอดภัย [1]",
            answer_strategy=GroundedAnswerStrategy.VALIDATED_MODEL,
            answer_rejection_reason=None,
            answer_acceptance=None,
            parent_chunks=(),
            timings=GroundedAnswerTimings(0, 0, 0, 0),
            generation_trace={"_lean_private_generation": "Private source reconstruction"},
        )
    )
    semantic_builder = AsyncMock(return_value=resolved)
    monkeypatch.setattr(webhook_line, "load_previous_user_query", load_history)
    monkeypatch.setattr(webhook_line, "build_semantic_query_plan", semantic_builder)
    monkeypatch.setattr(webhook_line, "get_supabase", lambda: supabase)
    monkeypatch.setattr(webhook_line, "_save_message", save_message)
    monkeypatch.setattr(webhook_line, "_deliver_line_answer", reply)
    monkeypatch.setattr(webhook_line, "execute_grounded_turn", execute)

    await webhook_line._process_line_message(
        "แล้วหัวข้อถัดไปล่ะ ขอข้อความครบเหมือนเดิม",
        "reply-token",
        "line-user",
        {
            "id": "session-1",
            "organization_id": "org-1",
            "bot_id": "bot-1",
            "status": "active",
        },
        "access-token",
    )

    load_history.assert_awaited_once_with(
        session_id="session-1",
        organization_id="org-1",
        bot_id="bot-1",
        platform_user_id="line-user",
        supabase=supabase,
    )
    assert semantic_builder.await_args.kwargs["previous_query"] == previous
    assert save_message.await_args_list[0].args[3] == (
        "แล้วหัวข้อถัดไปล่ะ ขอข้อความครบเหมือนเดิม"
    )
    assert save_message.await_args_list[0].args[4]["standalone_query"] == (
        "คัดข้อความหัวข้อ 2 จากคู่มือความปลอดภัย"
    )
    execution = execute.await_args.kwargs
    assert execution["query_plan"].standalone_query == resolved.standalone_query
    assert execution["query_plan"].history_used is True
    assert execution["load_history"] is False
    assert execution["organization_id"] == "org-1"
    assert execution["bot_id"] == "bot-1"
    public = save_message.await_args_list[-1].args[4]
    assert public["answer_outcome"] == "ANSWERED"
    assert "Private source reconstruction" not in str(public)
    reply.assert_awaited_once_with(
        "reply-token",
        "line-user",
        "คัดข้อความหัวข้อ 2 จากคู่มือความปลอดภัย [1]",
        "access-token",
    )


@pytest.mark.asyncio
async def test_line_planner_error_uses_safe_delivery_fallback(monkeypatch) -> None:
    from app.routers import webhook_line
    from app.services.semantic_query_planner import SemanticPlannerError

    save_message = AsyncMock()
    deliver = AsyncMock()
    monkeypatch.setattr(webhook_line, "load_previous_user_query", AsyncMock(return_value=None))
    monkeypatch.setattr(
        webhook_line,
        "build_semantic_query_plan",
        AsyncMock(side_effect=SemanticPlannerError("planner_unavailable")),
    )
    monkeypatch.setattr(webhook_line, "get_supabase", lambda: object())
    monkeypatch.setattr(webhook_line, "_save_message", save_message)
    monkeypatch.setattr(webhook_line, "_deliver_line_answer", deliver)

    await webhook_line._process_line_message(
        "What is the synthetic maintenance window?",
        "reply-token",
        "line-user",
        {
            "id": "session-1",
            "organization_id": "org-1",
            "bot_id": "bot-1",
            "status": "active",
        },
        "access-token",
    )

    retry_answer = save_message.await_args_list[-1].args[3]
    assert save_message.await_args_list[-1].args[4]["answer_outcome"] == "SYSTEM_ERROR"
    deliver.assert_awaited_once_with(
        "reply-token",
        "line-user",
        retry_answer,
        "access-token",
    )


@pytest.mark.asyncio
async def test_line_human_takeover_persists_without_semantic_planning(
    monkeypatch,
) -> None:
    from app.routers import webhook_line

    save_message = AsyncMock()
    planner = AsyncMock(side_effect=AssertionError("planner must not run"))
    reply = AsyncMock(side_effect=AssertionError("AI must not reply"))
    monkeypatch.setattr(webhook_line, "_save_message", save_message)
    monkeypatch.setattr(webhook_line, "build_semantic_query_plan", planner)
    monkeypatch.setattr(webhook_line, "reply_message", reply)

    await webhook_line._process_line_message(
        "ขอส่งข้อมูลเพิ่มให้เจ้าหน้าที่",
        "reply-token",
        "line-user",
        {
            "id": "session-1",
            "organization_id": "org-1",
            "bot_id": "bot-1",
            "status": "human_takeover",
        },
        "access-token",
    )

    save_message.assert_awaited_once_with(
        "session-1",
        "org-1",
        "user",
        "ขอส่งข้อมูลเพิ่มให้เจ้าหน้าที่",
        {"routing": "human_takeover"},
    )
    planner.assert_not_awaited()
    reply.assert_not_awaited()
