"""Offline contracts for LINE's shared grounded-answer handoff."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.citation_utils import GroundedAnswerStrategy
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
    planned = SimpleNamespace(plan=resolved)
    load_history = AsyncMock(return_value=previous)
    save_message = AsyncMock()
    reply = AsyncMock()
    supabase = object()
    execute = AsyncMock(
        return_value=SimpleNamespace(
            planned=planned,
            answer="คัดข้อความหัวข้อ 2 จากคู่มือความปลอดภัย [1]",
            answer_strategy=GroundedAnswerStrategy.VALIDATED_MODEL,
            answer_rejection_reason=None,
            answer_acceptance=None,
            parent_chunks=(),
        )
    )
    monkeypatch.setattr(webhook_line, "load_previous_user_query", load_history)
    monkeypatch.setattr(webhook_line, "get_supabase", lambda: supabase)
    monkeypatch.setattr(webhook_line, "_save_message", save_message)
    monkeypatch.setattr(webhook_line, "reply_message", reply)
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
    reply.assert_awaited_once_with(
        "reply-token",
        "คัดข้อความหัวข้อ 2 จากคู่มือความปลอดภัย [1]",
        "access-token",
    )
