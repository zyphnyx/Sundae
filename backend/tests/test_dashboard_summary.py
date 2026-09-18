from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from app.routers import inbox


def message(role, minute, metadata=None, session="s"):
    return {"id": str(minute), "session_id": session, "role": role,
            "created_at": f"2026-09-07T00:{minute:02d}:00+00:00", "metadata": metadata}


def test_wait_starts_at_handoff_not_old_bot_conversation():
    rows = [message("user", 0), message("assistant", 1),
            message("system", 10, {"handoff_requested_by": "line"}),
            message("assistant", 11), message("user", 12),
            message("system", 13, {"handoff_requested_by": "line"})]
    assert inbox._waiting_summary(rows) == {"s": rows[2]["created_at"]}


def test_reply_clears_wait_and_new_customer_message_starts_new_wait():
    rows = [message("system", 1, {"handoff_requested_by": "u"}), message("admin", 2)]
    assert inbox._waiting_summary(rows) == {}
    rows += [message("user", 3), message("user", 4)]
    assert inbox._waiting_summary(rows) == {"s": rows[2]["created_at"]}


def test_cancelled_handoff_does_not_inflate_new_wait():
    rows = [message("system", 1, {"handoff_requested_by": "u"}),
            message("system", 2, {"handoff_cancelled_by": "u"}),
            message("system", 10, {"handoff_requested_by": "u"})]
    assert inbox._waiting_summary(rows) == {"s": rows[-1]["created_at"]}


@pytest.mark.asyncio
async def test_pagination_exceeds_default_database_cap():
    query = MagicMock()
    query.range.return_value = query
    query.execute = AsyncMock(side_effect=[SimpleNamespace(data=[{}] * 500), SimpleNamespace(data=[{}] * 2)])
    assert len(await inbox._dashboard_rows(lambda: query)) == 502
    assert query.range.call_args_list[1].args == (500, 999)


@pytest.mark.asyncio
@pytest.mark.parametrize("membership", [[], [{"org_role": "member"}]])
async def test_dashboard_denies_non_admin_before_reading_chats(monkeypatch, membership):
    query = MagicMock()
    for method in ["select", "eq", "limit"]:
        getattr(query, method).return_value = query
    query.execute = AsyncMock(return_value=SimpleNamespace(data=membership))
    db = MagicMock()
    db.table.return_value = query
    monkeypatch.setattr(inbox, "get_supabase", lambda: db)
    with pytest.raises(HTTPException) as exc:
        await inbox.dashboard_summary("other-org", SimpleNamespace(id="u"))
    assert exc.value.status_code == 403
    assert [call.args[0] for call in db.table.call_args_list] == ["org_members"]


@pytest.mark.asyncio
async def test_summary_zero_fills_days_uses_bangkok_and_scopes_queries(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 9, 7, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(inbox, "datetime", Clock)
    monkeypatch.setattr(inbox, "_require_inbox_manager", AsyncMock())
    query = MagicMock()
    for method in ["select", "eq", "gte", "lte", "order", "range", "in_"]:
        getattr(query, method).return_value = query
    query.execute = AsyncMock(side_effect=[
        SimpleNamespace(data=[{"id": "a", "started_at": "2026-09-06T18:00:00Z"}]),
        SimpleNamespace(data=[{"id": "s"}, {"id": "legacy"}]),
        SimpleNamespace(data=[message("system", 0, {"handoff_requested_by": "line"})]),
    ])
    db = MagicMock()
    db.table.return_value = query
    monkeypatch.setattr(inbox, "get_supabase", lambda: db)
    result = await inbox.dashboard_summary("org-a", SimpleNamespace(id="u"))
    assert len(result["days"]) == 30
    assert result["days"][-1] == {"date": "2026-09-07", "count": 1}
    assert result["today_count"] == 1
    assert sum(day["count"] for day in result["days"]) == 1
    assert result["waiting_count"] == 2
    assert result["unknown_wait_count"] == 1
    assert sum(call.args == ("organization_id", "org-a") for call in query.eq.call_args_list) == 3
