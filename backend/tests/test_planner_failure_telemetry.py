"""Live failed repairs and contradictory stored recovery remain observable."""
from dataclasses import replace
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import pytest
from fastapi import HTTPException
from starlette.requests import Request
from app.services.semantic_query_planner import SemanticPlannerError, SEMANTIC_PLAN_VERSION
from app.services.query_orchestrator import query_plan_from_metadata
from tests.test_grounded_answer import _planned

DOMAINS = ["private harbor source", "private orchard source"]

@pytest.mark.parametrize("domain", DOMAINS)
def test_persisted_final_error_cannot_claim_recovered_retry(domain):
    plan = replace(_planned().plan, plan_version=SEMANTIC_PLAN_VERSION)
    metadata = plan.user_message_metadata
    metadata["planner_retry"] = {"attempts": 1, "recovered": True,
        "recovered_attempts": 1, "final_error_code": "semantic_planner_timeout", "raw": domain}
    restored = query_plan_from_metadata(original_query=plan.original_query, metadata=metadata)
    assert restored.planner_retry["recovered"] is False
    assert restored.planner_retry["recovered_attempts"] == 0
    assert restored.planner_retry["final_error_code"] == "semantic_planner_timeout"
    assert domain not in str(restored.planner_retry)

@pytest.mark.asyncio
@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("channel", ["web", "widget", "line"])
async def test_real_live_error_boundary_records_sanitized_failed_planner_retry(monkeypatch, caplog, domain, channel):
    from app.routers import chat, widget, webhook_line
    module = {"web": chat, "widget": widget, "line": webhook_line}[channel]
    error = SemanticPlannerError("planner_unavailable", planner_retry={"attempts": 1,
        "recovered": False, "final_error_code": "semantic_planner_timeout", "raw": domain})
    monkeypatch.setattr(module, "build_semantic_query_plan", AsyncMock(side_effect=error))
    caplog.set_level(logging.WARNING, logger=module.logger.name)
    if channel == "web":
        with pytest.raises(HTTPException) as caught:
            await chat._build_live_query_plan(user_query="Synthetic operating request")
        assert caught.value.status_code == 503
    else:
        db = MagicMock()
        for method in ("table", "insert", "update", "eq", "select", "limit"):
            getattr(db, method).return_value = db
        db.execute = AsyncMock(return_value=SimpleNamespace(data=[]))
        monkeypatch.setattr(module, "get_supabase", lambda: db)
        monkeypatch.setattr(module, "load_previous_user_query", AsyncMock(return_value=None))
        if channel == "widget":
            monkeypatch.setattr(module, "_get_widget_bot", AsyncMock(return_value={"organization_id": "org"}))
            monkeypatch.setattr(module, "_sign_session", lambda _: "signed")
            with pytest.raises(HTTPException) as caught:
                await widget.widget_chat.__wrapped__(Request({"type": "http", "method": "POST", "path": "/", "headers": []}),
                    "bot", widget.WidgetChatRequest(message="Synthetic operating request"))
            assert caught.value.status_code == 503
        else:
            save = AsyncMock()
            monkeypatch.setattr(module, "_save_message", save)
            monkeypatch.setattr(module, "_deliver_line_answer", AsyncMock())
            await webhook_line._process_line_message("Synthetic operating request", "token", "user",
                {"id": "session", "organization_id": "org", "bot_id": "bot", "status": "active"}, "access")
            metadata = save.await_args_list[-1].args[-1]
            assert metadata["answer_outcome"] == "SYSTEM_ERROR"
            assert metadata["planner_retry"]["attempts"] == 1
            assert metadata["planner_retry"]["recovered"] is False
            assert domain not in str(metadata)
    records = [record for record in caplog.records if record.name == module.logger.name]
    assert records and getattr(records[-1], "planner_retry", None)
    assert not any(isinstance(arg, SemanticPlannerError) for arg in records[-1].args)
    retry = records[-1].planner_retry
    assert retry["attempts"] == 1 and retry["recovered_attempts"] == 0
    assert retry["final_error_code"] == "semantic_planner_timeout"
    assert domain not in records[-1].getMessage() and domain not in str(retry)
