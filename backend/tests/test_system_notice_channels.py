"""Exercise real channel handlers with lean I/O ports mocked."""

import asyncio
import json
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.requests import Request

from app.services.lean_answer import SupportReview
from tests.test_lean_answer import draft, planned


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["web", "stream", "legacy_stream", "widget", "line"])
@pytest.mark.parametrize("supports_notices", [True, False])
@pytest.mark.parametrize("source", ["Printer setup: hold the power button for two seconds.", "Invoice total cannot be confirmed because the final digit is unreadable."])
async def test_notice_delivery_preserves_synthetic_answer(monkeypatch, channel, supports_notices, source):
    from app.routers import chat, widget, webhook_line
    supported = True
    from app.services.answer_acceptance import SourceQuality, SourceQualityAssessment
    monkeypatch.setattr("app.services.lean_acceptance.assess_source_quality", lambda _: SourceQualityAssessment(SourceQuality.DEGRADED, 0.5))
    p = planned(source)
    monkeypatch.setattr("app.services.answer_rollout.get_settings", lambda: SimpleNamespace(rag_answer_path="lean", rag_answer_lean_percent=100))
    monkeypatch.setattr("app.services.lean_answer.generate_lean_response", AsyncMock(return_value=draft(source, source)))
    review_state = {"started": False, "done": False}

    async def delayed_review(*_args, **_kwargs):
        review_state["started"] = True
        await asyncio.sleep(0.02)
        review_state["done"] = True
        return SupportReview(supported=[supported], query_satisfied=True, scope_complete=True)

    monkeypatch.setattr("app.services.lean_answer.review_lean_claims", delayed_review)
    db = MagicMock()
    for method in ("table", "insert", "update", "eq", "select", "limit"):
        getattr(db, method).return_value = db
    db.execute = AsyncMock(return_value=SimpleNamespace(data=[]))
    module = widget if channel == "widget" else webhook_line if channel == "line" else chat
    if channel in {"stream", "legacy_stream", "widget"}:
        from app.utils.async_stream import iter_with_heartbeat
        monkeypatch.setattr(module, "iter_with_heartbeat", partial(iter_with_heartbeat, interval_seconds=0.001))
    monkeypatch.setattr(module, "get_supabase", lambda: db)
    monkeypatch.setattr(module, "load_previous_user_query", AsyncMock(return_value=None))
    planner = AsyncMock(return_value=p)
    monkeypatch.setattr(module, "plan_and_retrieve", planner)
    preplan = AsyncMock(return_value=p.plan)
    monkeypatch.setattr(chat, "_build_live_query_plan", preplan)
    monkeypatch.setattr(widget, "build_semantic_query_plan", preplan)
    monkeypatch.setattr(webhook_line, "build_semantic_query_plan", preplan)
    if channel == "line":
        monkeypatch.setattr(module, "_save_message", AsyncMock())
        reply = AsyncMock()
        monkeypatch.setattr(module, "_deliver_line_answer", reply)
        await module._process_line_message(p.plan.original_query, "token", "user",
            {"id": "session", "organization_id": "org", "bot_id": "bot", "status": "active"}, "access")
        answer = reply.await_args.args[2]
    elif channel == "widget":
        monkeypatch.setattr(module, "_get_widget_bot", AsyncMock(return_value={"organization_id": "org"}))
        monkeypatch.setattr(module, "_sign_session", lambda _: "signed")
        response = await module.widget_chat.__wrapped__(
            Request({"type": "http", "method": "POST", "path": "/", "headers": []}),
            "bot", module.WidgetChatRequest(message=p.plan.original_query, supports_notices=supports_notices))
    else:
        monkeypatch.setattr(chat, "verify_organization", AsyncMock())
        monkeypatch.setattr(chat, "_validate_bot", AsyncMock(return_value={"system_prompt": None}))
        body = chat.ChatRequest(supports_notices=supports_notices, user_query=p.plan.original_query, organization_id="org", bot_id="bot",
                                platform_user_id="user", session_id="session")
        route = chat.ask_question if channel == "web" else chat.ask_question_stream if channel == "stream" else chat._ask_question_stream_legacy
        response = await route(body, SimpleNamespace(id="user"))
        if channel == "web":
            answer = response.answer
            assert bool(response.sources) is supported
    if channel in {"stream", "legacy_stream", "widget"}:
        chunks = []
        review_heartbeats = 0
        async for chunk in response.body_iterator:
            frame = chunk.decode() if isinstance(chunk, bytes) else chunk
            if review_state["started"] and not review_state["done"]:
                assert frame == ": keepalive\n\n"
                review_heartbeats += 1
            chunks.append(frame)
        frames = "".join(chunks)
        assert review_heartbeats > 0
        assert '"evidence"' not in frames and '"claims"' not in frames
        events = [json.loads(line[6:]) for line in frames.splitlines() if line.startswith("data: ")]
        answer = "".join(event.get("content", "") for event in events if event.get("type") == "token")
        source_events = [event for event in events if event.get("type") == "sources"]
        assert source_events and bool(source_events[0].get("sources")) is supported
    assert planner.await_args.kwargs["answer_path"] == "lean"
    assert source in answer
    if channel == "line":
        stored = module._save_message.await_args_list[-1].args
        assert stored[4]["notices"][0]["code"] == "source_quality_degraded"
        assert stored[4]["notices"][0]["message"] not in stored[3]
        assert answer.count(stored[4]["notices"][0]["message"]) == 1
    else:
        rows = [call.args[0] for call in db.insert.call_args_list if isinstance(call.args[0], dict) and call.args[0].get("role") == "assistant"]
        assert rows and rows[-1]["metadata"]["notices"]
        notice = rows[-1]["metadata"]["notices"][0]
        assert notice["message"] not in rows[-1]["content"]
        if channel == "web":
            delivered_notices = response.notices
        else:
            metadata = [e for e in events if e["type"] == "metadata"]
            assert len(metadata) == 1
            assert events.index(metadata[0]) < next(i for i,e in enumerate(events) if e["type"] == "token")
            assert events[-1]["type"] == "done"
            delivered_notices = metadata[0]["notices"]
        assert delivered_notices == ([notice] if supports_notices else [])
        assert (notice["message"] in answer) is (not supports_notices)
    assert '"status"' not in answer
