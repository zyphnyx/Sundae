"""Contract checks for migration 024's tenant and replacement guarantees."""

from __future__ import annotations

import re
from pathlib import Path


SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
MIGRATION = SQL_DIR / "024_org_access_groups.sql"


def _sql() -> str:
    return re.sub(r"\s+", " ", MIGRATION.read_text(encoding="utf-8")).casefold()


def test_024_is_a_unique_forward_migration_number():
    assert sorted(path.name for path in SQL_DIR.glob("024_*.sql")) == [MIGRATION.name]


def test_access_group_links_are_tenant_scoped_and_cascade():
    sql = _sql()

    assert "references org_access_groups(id, organization_id) on delete cascade" in sql
    assert "references org_members(user_id, organization_id) on delete cascade" in sql
    assert "references bots(id, organization_id) on delete cascade" in sql
    assert "primary key (group_id, user_id)" in sql
    assert "primary key (bot_id, group_id)" in sql


def test_replacement_rpcs_validate_before_deleting():
    sql = _sql()

    member_guard = sql.index("one or more users are not members of this organization")
    member_delete = sql.index("delete from org_access_group_members")
    group_guard = sql.index("one or more access groups do not belong to this organization")
    group_delete = sql.index("delete from bot_access_groups")

    assert member_guard < member_delete
    assert group_guard < group_delete
    assert "revoke all on function replace_access_group_members" in sql
    assert "revoke all on function replace_bot_access_groups" in sql
    assert sql.count("to service_role") == 2


def test_legacy_direct_user_permissions_are_not_rewritten():
    sql = _sql()

    assert "alter table bots" in sql
    assert "add constraint bots_id_organization_key unique (id, organization_id)" in sql
    assert "update bots" not in sql
    assert "visible_to" not in sql.replace(
        "-- additive migration: existing bots.visible_to permissions remain valid.",
        "",
    ).replace(
        "-- permissions in bots.visible_to are intentionally untouched.",
        "",
    )
