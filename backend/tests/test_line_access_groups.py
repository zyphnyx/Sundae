from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.routers import webhook_line


class FakeQuery:
    def __init__(self, rows: list[dict]):
        self.rows = [dict(row) for row in rows]

    def select(self, _columns: str):
        return self

    def eq(self, column: str, value):
        self.rows = [row for row in self.rows if row.get(column) == value]
        return self

    def order(self, _column: str, desc: bool = False):
        return self

    async def execute(self):
        return SimpleNamespace(data=self.rows)


class FakeSupabase:
    def __init__(self):
        self.tables = {
            "bots": [
                {"id": "public", "name": "Public", "organization_id": "org-a", "is_active": True, "visibility": "all", "visible_to": []},
                {"id": "direct", "name": "Direct", "organization_id": "org-a", "is_active": True, "visibility": "restricted", "visible_to": ["user-1"]},
                {"id": "group", "name": "Group", "organization_id": "org-a", "is_active": True, "visibility": "restricted", "visible_to": []},
                {"id": "hidden", "name": "Hidden", "organization_id": "org-a", "is_active": True, "visibility": "restricted", "visible_to": []},
            ],
            "documents": [
                {"organization_id": "org-a", "bot_ids": ["public", "direct", "group", "hidden"]},
            ],
        }

    def table(self, name: str):
        return FakeQuery(self.tables.get(name, []))


@pytest.mark.asyncio
async def test_line_bot_picker_unions_public_direct_and_group_access(monkeypatch):
    client = FakeSupabase()

    async def member_lookup(_organization_id: str, _line_user_id: str):
        return {"user_id": "user-1", "org_role": "member"}

    async def group_bots(_client, *, organization_id: str, user_id: str):
        assert organization_id == "org-a"
        assert user_id == "user-1"
        return {"group"}

    monkeypatch.setattr(webhook_line, "get_supabase", lambda: client)
    monkeypatch.setattr(webhook_line, "_lookup_member_by_line", member_lookup)
    monkeypatch.setattr(webhook_line, "get_group_accessible_bot_ids", group_bots)

    bots = await webhook_line._get_visible_bots("org-a", "line-user")

    assert [bot["id"] for bot in bots] == ["public", "direct", "group"]
