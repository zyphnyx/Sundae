from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.routers.access_group import _clean_description, _clean_name, _validate_org_members
from app.services.bot_access import (
    can_user_access_bot,
    get_bot_access_group_map,
    get_group_accessible_bot_ids,
)


class FakeQuery:
    def __init__(self, rows: list[dict]):
        self.rows = [dict(row) for row in rows]

    def select(self, _columns: str):
        return self

    def eq(self, column: str, value):
        self.rows = [row for row in self.rows if row.get(column) == value]
        return self

    def in_(self, column: str, values: list[str]):
        accepted = set(values)
        self.rows = [row for row in self.rows if row.get(column) in accepted]
        return self

    async def execute(self):
        return SimpleNamespace(data=self.rows)


class FakeSupabase:
    def __init__(self, tables: dict[str, list[dict]]):
        self.tables = tables

    def table(self, name: str):
        return FakeQuery(self.tables.get(name, []))


class FailingSupabase:
    def table(self, _name: str):
        raise RuntimeError("access-group tables are unavailable")


@pytest.mark.asyncio
async def test_group_membership_grants_all_linked_bots_in_same_org():
    client = FakeSupabase({
        "org_access_group_members": [
            {"organization_id": "org-a", "group_id": "hr", "user_id": "user-1"},
            {"organization_id": "org-b", "group_id": "other", "user_id": "user-1"},
        ],
        "bot_access_groups": [
            {"organization_id": "org-a", "group_id": "hr", "bot_id": "bot-hr"},
            {"organization_id": "org-a", "group_id": "hr", "bot_id": "bot-policy"},
            {"organization_id": "org-b", "group_id": "other", "bot_id": "bot-other-org"},
        ],
    })

    bot_ids = await get_group_accessible_bot_ids(
        client,
        organization_id="org-a",
        user_id="user-1",
    )

    assert bot_ids == {"bot-hr", "bot-policy"}


@pytest.mark.asyncio
async def test_effective_access_is_union_of_all_direct_group_and_admin():
    client = FakeSupabase({
        "org_access_group_members": [
            {"organization_id": "org-a", "group_id": "it", "user_id": "user-group"},
        ],
        "bot_access_groups": [
            {"organization_id": "org-a", "group_id": "it", "bot_id": "restricted-bot"},
        ],
    })
    restricted = {
        "id": "restricted-bot",
        "visibility": "restricted",
        "visible_to": ["user-direct"],
    }

    assert await can_user_access_bot(
        client,
        bot={"id": "public", "visibility": "all", "visible_to": []},
        organization_id="org-a",
        user_id="anyone",
    )
    assert await can_user_access_bot(
        client,
        bot=restricted,
        organization_id="org-a",
        user_id="user-direct",
    )
    assert await can_user_access_bot(
        client,
        bot=restricted,
        organization_id="org-a",
        user_id="user-group",
    )
    assert await can_user_access_bot(
        client,
        bot=restricted,
        organization_id="org-a",
        user_id="org-admin",
        is_org_admin=True,
    )
    assert not await can_user_access_bot(
        client,
        bot=restricted,
        organization_id="org-a",
        user_id="unassigned",
    )


@pytest.mark.asyncio
async def test_bot_group_map_is_scoped_and_deduplicated():
    client = FakeSupabase({
        "bot_access_groups": [
            {"organization_id": "org-a", "bot_id": "bot-1", "group_id": "hr"},
            {"organization_id": "org-a", "bot_id": "bot-1", "group_id": "hr"},
            {"organization_id": "org-a", "bot_id": "bot-1", "group_id": "it"},
            {"organization_id": "org-b", "bot_id": "bot-1", "group_id": "other"},
        ],
    })

    group_map = await get_bot_access_group_map(
        client,
        organization_id="org-a",
        bot_ids=["bot-1"],
    )

    assert group_map == {"bot-1": ["hr", "it"]}


@pytest.mark.asyncio
async def test_group_access_fails_closed_if_migration_is_not_available():
    client = FailingSupabase()

    assert await get_bot_access_group_map(
        client,
        organization_id="org-a",
        bot_ids=["restricted-bot"],
    ) == {}
    assert await get_group_accessible_bot_ids(
        client,
        organization_id="org-a",
        user_id="user-1",
    ) == set()


@pytest.mark.asyncio
async def test_access_group_members_must_belong_to_same_org():
    client = FakeSupabase({
        "org_members": [
            {"organization_id": "org-a", "user_id": "user-1"},
            {"organization_id": "org-b", "user_id": "user-2"},
        ],
    })

    with pytest.raises(HTTPException) as exc_info:
        await _validate_org_members(client, "org-a", ["user-1", "user-2"])

    assert exc_info.value.status_code == 400


def test_access_group_copy_is_trimmed_and_bounded():
    assert _clean_name("  Human Resources  ") == "Human Resources"
    assert _clean_description("  Employee policies  ") == "Employee policies"
    assert _clean_description("   ") is None

    with pytest.raises(HTTPException) as exc_info:
        _clean_name("   ")
    assert exc_info.value.status_code == 400
