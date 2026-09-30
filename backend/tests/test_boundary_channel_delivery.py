"""Real channel delivery never exposes rejected boundary answers; external I/O is mocked."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import pytest
from starlette.requests import Request

from app.services.query_orchestrator import (
    PlannedRetrieval,
    _materialize_application_collection_ownership,
    build_query_plan,
)
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
from app.services.vector_search import RetrievedParentChunk
from app.services.grounded_answer import finalize_generated_answer


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["web", "stream", "legacy", "widget", "line"])
@pytest.mark.parametrize("case", ["query_scope", "collection", "quotation", "unrelated_topic"])
async def test_channels_withhold_rejected_boundary_answer(monkeypatch, channel, case):
    from app.routers import chat, widget, webhook_line
    source = "Required inspection items:\n- camera\nNote: clean items\n- tripod"
    query = "List all required inspection items."
    if case == "query_scope":
        query = "List all required inspection items except camera."
        source = "Required inspection items: camera; tripod; torch."
    if case == "unrelated_topic":
        query = "สำนักงานเปิดกี่โมง"
        source = "เวลาฝึกอบรม: 09:00 น. อุปกรณ์การฝึก: camera"
    plan = build_query_plan(query)
    nav = None
    parents = [RetrievedParentChunk(id="p", document_id="d", text=source)]
    if case == "quotation":
        from app.services.locator_resolver import resolve_locator_plan_with_kind_relaxation_against_parents
        from app.services.locator_navigation import navigate_locator_plan, StructuralNavigationStatus
        from app.services.vector_search import ActiveParentPage
        query = "Quote Section 5 in full"
        plan = build_query_plan(query)
        anchor = RetrievedParentChunk(id="p", document_id="d", ingestion_run_id="run", chunk_index=30,
            text="5. Refund Policy")
        continuation = RetrievedParentChunk(id="q", document_id="d", ingestion_run_id="run", chunk_index=31,
            text="Refunds take 14 days.\n6. Termination")
        locators = resolve_locator_plan_with_kind_relaxation_against_parents(plan.locator_plan, [anchor])
        async def page(*, start_chunk_index, **kwargs):
            return ActiveParentPage(parents=(anchor if start_chunk_index == 30 else continuation,),
                                    reached_document_end=start_chunk_index != 30)
        nav = await navigate_locator_plan(locators, organization_id="org", bot_id="bot",
            context_budget_chars=10000, fetch_page_fn=page)
        assert nav.status is StructuralNavigationStatus.BOUNDARY_NOT_FOUND
        parents = list(nav.parent_chunks)
    planned = PlannedRetrieval(plan=plan, query_embedding=[], structural_navigation=nav,
        rag_result=RerankedResult(parent_chunks=parents, surviving_texts=[p.text for p in parents]),
        transformed_query=fallback_transformed_query(query, "offline"))
    raw = "camera [1]"
    expected = finalize_generated_answer(raw, planned)
    assert not expected.parent_chunks
    assert "camera" not in expected.answer
    async def stream(**kwargs):
        yield raw
    db = MagicMock()
    for method in ("table", "insert", "update", "eq", "select", "limit"):
        getattr(db, method).return_value = db
    db.execute = AsyncMock(return_value=SimpleNamespace(data=[]))
    def assert_persisted_rejection():
        messages = [call.args[0] for call in db.insert.call_args_list
                    if call.args and call.args[0].get("role") == "assistant"]
        assert len(messages) == 1
        assert messages[0]["content"] == expected.answer
        assert not messages[0]["metadata"].get("sources")

    module = widget if channel == "widget" else webhook_line if channel == "line" else chat
    async def preplan(*_args, **_kwargs):
        return plan
    monkeypatch.setattr(chat, "_build_live_query_plan", preplan)
    monkeypatch.setattr(widget, "build_semantic_query_plan", preplan)
    monkeypatch.setattr(webhook_line, "build_semantic_query_plan", preplan)
    monkeypatch.setattr(module, "get_supabase", lambda: db)
    monkeypatch.setattr(module, "load_previous_user_query", AsyncMock(return_value=None))
    monkeypatch.setattr(module, "plan_and_retrieve", AsyncMock(return_value=planned))
    if channel == "line":
        monkeypatch.setattr(module, "generate_response", AsyncMock(return_value=raw))
        monkeypatch.setattr(module, "_save_message", AsyncMock())
        reply = AsyncMock()
        monkeypatch.setattr(module, "_deliver_line_answer", reply)
        await module._process_line_message(query, "token", "user",
            {"id": "session", "organization_id": "org", "bot_id": "bot", "status": "active"}, "access")
        assert reply.await_args.args[2] == expected.answer
        saved = [call for call in module._save_message.await_args_list
                 if call.args[2] == "assistant"]
        assert len(saved) == 1
        assert saved[0].args[3] == reply.await_args.args[2]
        return
    if channel == "widget":
        monkeypatch.setattr(module, "_get_widget_bot", AsyncMock(return_value={"organization_id": "org"}))
        monkeypatch.setattr(module, "_sign_session", lambda _: "signed")
        monkeypatch.setattr(module, "generate_response_stream", stream)
        response = await module.widget_chat.__wrapped__(
            Request({"type": "http", "method": "POST", "path": "/", "headers": []}),
            "bot", module.WidgetChatRequest(message=query))
    else:
        monkeypatch.setattr(chat, "verify_organization", AsyncMock())
        monkeypatch.setattr(chat, "_validate_bot", AsyncMock(return_value={"system_prompt": None}))
        body = chat.ChatRequest(user_query=query, organization_id="org", bot_id="bot",
                                platform_user_id="user", session_id="session")
        if channel == "web":
            monkeypatch.setattr(chat, "generate_response", AsyncMock(return_value=raw))
            response = await chat.ask_question(body, SimpleNamespace(id="user"))
            assert response.answer == expected.answer
            assert not response.sources
            assert_persisted_rejection()
            return
        monkeypatch.setattr(chat, "generate_response_stream", stream)
        route = chat.ask_question_stream if channel == "stream" else chat._ask_question_stream_legacy
        response = await route(body, SimpleNamespace(id="user"))
    frames = "".join([frame.decode() if isinstance(frame, bytes) else frame
                      async for frame in response.body_iterator])
    events = [json.loads(line[6:]) for line in frames.splitlines() if line.startswith("data: ")]
    assert all("camera" not in e.get("content", "") for e in events)
    assert any(e.get("type") == "token" and e.get("content") == expected.answer for e in events)
    assert all(not e.get("sources") for e in events)
    assert_persisted_rejection()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["web", "stream", "legacy", "widget", "line"])
@pytest.mark.parametrize("case", ["application_clarification", "application_list"])
async def test_application_policy_is_identical_across_delivery_channels(
    monkeypatch, channel, case
):
    from app.routers import chat, widget, webhook_line

    if case == "application_clarification":
        query = "ถ้าต้องการสมัครต้องมีอะไรบ้าง"
        plan = build_query_plan(query)
        result = RerankedResult(parent_chunks=[], surviving_texts=[])
        raw = "ข้อความที่ไม่ควรถูกส่ง"
    else:
        query = "What qualifications are required to apply?"
        source = (
            "2. Applicant qualifications\n"
            "2.1 Must be at least 18 years old\n"
            "2.2 Must not be suspended\n"
            "3. Application period"
        )
        parent = RetrievedParentChunk(
            id="application-parent",
            document_id="application-document",
            ingestion_run_id="application-run",
            chunk_index=2,
            text=source,
        )
        plan = build_query_plan(query)
        plan, result, failure = _materialize_application_collection_ownership(
            plan,
            RerankedResult(
                parent_chunks=[parent],
                surviving_texts=[source],
                retrieval_count=1,
                evidence_count=1,
            ),
        )
        assert failure is None
        result = annotate_result_with_slot_plan(result, plan.evidence_slot_plan)
        raw = "Must be at least 18 years old [1]"

    planned = PlannedRetrieval(
        plan=plan,
        query_embedding=[],
        rag_result=result,
        transformed_query=fallback_transformed_query(query, "offline"),
    )
    expected = finalize_generated_answer(raw, planned)
    assert "ข้อความที่ไม่ควรถูกส่ง" not in expected.answer

    async def stream(**kwargs):
        yield raw

    db = MagicMock()
    for method in ("table", "insert", "update", "eq", "select", "limit"):
        getattr(db, method).return_value = db
    db.execute = AsyncMock(return_value=SimpleNamespace(data=[]))
    module = widget if channel == "widget" else webhook_line if channel == "line" else chat
    async def preplan(*_args, **_kwargs):
        return plan
    monkeypatch.setattr(chat, "_build_live_query_plan", preplan)
    monkeypatch.setattr(widget, "build_semantic_query_plan", preplan)
    monkeypatch.setattr(webhook_line, "build_semantic_query_plan", preplan)
    monkeypatch.setattr(module, "get_supabase", lambda: db)
    monkeypatch.setattr(module, "load_previous_user_query", AsyncMock(return_value=None))
    monkeypatch.setattr(module, "plan_and_retrieve", AsyncMock(return_value=planned))

    if channel == "line":
        monkeypatch.setattr(module, "generate_response", AsyncMock(return_value=raw))
        monkeypatch.setattr(module, "_save_message", AsyncMock())
        reply = AsyncMock()
        monkeypatch.setattr(module, "_deliver_line_answer", reply)
        await module._process_line_message(
            query,
            "token",
            "user",
            {
                "id": "session",
                "organization_id": "org",
                "bot_id": "bot",
                "status": "active",
            },
            "access",
        )
        delivered = reply.await_args.args[2]
        if expected.parent_chunks:
            assert delivered.startswith(expected.answer)
            assert "[1]" in delivered
        else:
            assert delivered == expected.answer
        saved = [
            call
            for call in module._save_message.await_args_list
            if call.args[2] == "assistant"
        ]
        assert len(saved) == 1
        assert saved[0].args[3] == delivered
        return

    if channel == "widget":
        monkeypatch.setattr(
            module,
            "_get_widget_bot",
            AsyncMock(return_value={"organization_id": "org"}),
        )
        monkeypatch.setattr(module, "_sign_session", lambda _: "signed")
        monkeypatch.setattr(module, "generate_response_stream", stream)
        response = await module.widget_chat.__wrapped__(
            Request({"type": "http", "method": "POST", "path": "/", "headers": []}),
            "bot",
            module.WidgetChatRequest(message=query),
        )
    else:
        monkeypatch.setattr(chat, "verify_organization", AsyncMock())
        monkeypatch.setattr(
            chat, "_validate_bot", AsyncMock(return_value={"system_prompt": None})
        )
        body = chat.ChatRequest(
            user_query=query,
            organization_id="org",
            bot_id="bot",
            platform_user_id="user",
            session_id="session",
        )
        if channel == "web":
            monkeypatch.setattr(chat, "generate_response", AsyncMock(return_value=raw))
            response = await chat.ask_question(body, SimpleNamespace(id="user"))
            assert response.answer == expected.answer
            assert bool(response.sources) == bool(expected.parent_chunks)
            return
        monkeypatch.setattr(chat, "generate_response_stream", stream)
        route = chat.ask_question_stream if channel == "stream" else chat._ask_question_stream_legacy
        response = await route(body, SimpleNamespace(id="user"))

    frames = "".join(
        [
            frame.decode() if isinstance(frame, bytes) else frame
            async for frame in response.body_iterator
        ]
    )
    events = [
        json.loads(line[6:])
        for line in frames.splitlines()
        if line.startswith("data: ")
    ]
    visible_tokens = [event.get("content") for event in events if event.get("type") == "token"]
    assert visible_tokens == [expected.answer]
