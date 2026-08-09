"""Shared bot-visibility helpers.

Access is the union of three sources:
1. organization-wide bots (visibility="all"),
2. legacy/direct user grants in bots.visible_to,
3. reusable organization access groups.

Org Admin access is handled explicitly by callers and always wins.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger(__name__)


def _unique_ids(values: Iterable[str] | None) -> list[str]:
    return list(dict.fromkeys(value for value in (values or []) if value))


async def get_bot_access_group_map(
    supabase: Any,
    *,
    organization_id: str,
    bot_ids: Iterable[str],
) -> dict[str, list[str]]:
    """Return ``bot_id -> group_ids`` for organization-scoped bots.

    A lookup failure returns an empty map. Restricted bots therefore fail
    closed for group access while deployments are waiting for migration 024.
    """
    scoped_bot_ids = _unique_ids(bot_ids)
    if not scoped_bot_ids:
        return {}

    try:
        result = await (
            supabase.table("bot_access_groups")
            .select("bot_id, group_id")
            .eq("organization_id", organization_id)
            .in_("bot_id", scoped_bot_ids)
            .execute()
        )
    except Exception as exc:
        logger.warning(
            "[BotAccess] Could not load bot-group assignments (org=%s): %s",
            organization_id,
            exc,
        )
        return {}

    group_map: dict[str, list[str]] = {}
    for row in result.data or []:
        bot_id = row.get("bot_id")
        group_id = row.get("group_id")
        if bot_id and group_id:
            group_map.setdefault(bot_id, []).append(group_id)
    return {bot_id: _unique_ids(group_ids) for bot_id, group_ids in group_map.items()}


async def get_group_accessible_bot_ids(
    supabase: Any,
    *,
    organization_id: str,
    user_id: str,
) -> set[str]:
    """Return bots granted through any group the user belongs to."""
    try:
        memberships = await (
            supabase.table("org_access_group_members")
            .select("group_id")
            .eq("organization_id", organization_id)
            .eq("user_id", user_id)
            .execute()
        )
        group_ids = _unique_ids(row.get("group_id") for row in (memberships.data or []))
        if not group_ids:
            return set()

        assignments = await (
            supabase.table("bot_access_groups")
            .select("bot_id")
            .eq("organization_id", organization_id)
            .in_("group_id", group_ids)
            .execute()
        )
        return {
            row["bot_id"]
            for row in (assignments.data or [])
            if row.get("bot_id")
        }
    except Exception as exc:
        logger.warning(
            "[BotAccess] Could not resolve group access (org=%s, user=%s): %s",
            organization_id,
            user_id,
            exc,
        )
        return set()


async def can_user_access_bot(
    supabase: Any,
    *,
    bot: dict[str, Any],
    organization_id: str,
    user_id: str,
    is_org_admin: bool = False,
) -> bool:
    """Evaluate effective access for one bot."""
    if is_org_admin or bot.get("visibility", "all") == "all":
        return True
    if user_id in (bot.get("visible_to") or []):
        return True
    group_bot_ids = await get_group_accessible_bot_ids(
        supabase,
        organization_id=organization_id,
        user_id=user_id,
    )
    return bool(bot.get("id") in group_bot_ids)


async def replace_bot_access_groups(
    supabase: Any,
    *,
    bot_id: str,
    organization_id: str,
    group_ids: Iterable[str] | None,
) -> list[str]:
    """Atomically replace a bot's group grants via migration 024's RPC."""
    normalized = _unique_ids(group_ids)
    await supabase.rpc(
        "replace_bot_access_groups",
        {
            "p_bot_id": bot_id,
            "p_organization_id": organization_id,
            "p_group_ids": normalized,
        },
    ).execute()
    return normalized
