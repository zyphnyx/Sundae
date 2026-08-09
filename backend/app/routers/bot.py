"""
SUNDAE Backend — Bot Management Router

Full CRUD for chatbot configurations.
Each bot defines a persona (system_prompt), knowledge links, and channel settings.

Endpoints:
    POST   /api/bots                    → Create a new bot
    GET    /api/bots?organization_id    → List bots by org
    GET    /api/bots/{bot_id}           → Get single bot
    PUT    /api/bots/{bot_id}           → Update bot fields
    DELETE /api/bots/{bot_id}           → Delete bot

SECURITY:
    Every query MUST include organization_id filtering.
    Backend uses Service Role Key (bypasses RLS).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.core.auth import CurrentUser, require_approved, verify_org_admin, verify_organization
from app.core.database import get_supabase
from app.services.bot_access import (
    can_user_access_bot,
    get_bot_access_group_map,
    get_group_accessible_bot_ids,
    replace_bot_access_groups,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/bots", tags=["Bots"])

# ── Default System Prompt ────────────────────────────────────────

DEFAULT_SYSTEM_PROMPT = (
    "คุณคือผู้ช่วย AI ขององค์กร ตอบเป็นภาษาไทยเท่านั้น "
    "และอ้างอิงข้อมูลจากเอกสารนี้เท่านั้นโดยไม่หาจากแหล่งอื่น "
    "หากไม่มีข้อมูลเพียงพอให้ตอบว่า 'ไม่พบข้อมูลที่เกี่ยวข้องในเอกสาร'"
)

# ── Request / Response Models ────────────────────────────────────


class BotCreateRequest(BaseModel):
    """Schema for creating a new bot."""

    name: str
    organization_id: str
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    is_web_enabled: bool = True
    visibility: str = "all"
    visible_to: list[str] = Field(default_factory=list)
    visibility_label: Optional[str] = None
    access_group_ids: list[str] = Field(default_factory=list)


class BotUpdateRequest(BaseModel):
    """Schema for updating a bot (all fields optional)."""

    name: Optional[str] = None
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    is_active: Optional[bool] = None
    is_web_enabled: Optional[bool] = None
    visibility: Optional[str] = None
    visible_to: Optional[list[str]] = None
    visibility_label: Optional[str] = None
    access_group_ids: Optional[list[str]] = None


class BotResponse(BaseModel):
    """Response schema for a single bot."""

    id: str
    organization_id: str
    name: str
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    is_active: bool = True
    is_web_enabled: bool = True
    visibility: str = "all"
    visible_to: list[str] = Field(default_factory=list)
    visibility_label: Optional[str] = None
    access_group_ids: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str


class BotDeleteResponse(BaseModel):
    """Response schema for bot deletion."""

    message: str
    bot_id: str


def _unique_ids(values: list[str] | None) -> list[str]:
    return list(dict.fromkeys(value for value in (values or []) if value))


async def _is_org_admin(supabase, organization_id: str, user_id: str) -> bool:
    try:
        membership = await (
            supabase.table("org_members")
            .select("org_role")
            .eq("user_id", user_id)
            .eq("organization_id", organization_id)
            .single()
            .execute()
        )
        return bool(membership.data and membership.data.get("org_role") == "admin")
    except Exception:
        return False


def _response_with_groups(bot: dict, group_map: dict[str, list[str]]) -> BotResponse:
    return BotResponse(
        **bot,
        access_group_ids=group_map.get(bot["id"], []),
    )


# ── Endpoints ────────────────────────────────────────────────────


@router.post("", response_model=BotResponse, status_code=201)
async def create_bot(
    body: BotCreateRequest,
    user: CurrentUser = Depends(require_approved),
) -> BotResponse:
    """Create a new bot for an organization.

    If no system_prompt is provided, a sensible Thai-language default is used.
    """
    await verify_organization(user, body.organization_id)
    await verify_org_admin(user, body.organization_id)

    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Bot name cannot be empty.")
    if len(name) > 100:
        raise HTTPException(status_code=400, detail="Bot name too long (max 100 characters).")
    if body.system_prompt is not None and len(body.system_prompt) > 10_000:
        raise HTTPException(status_code=400, detail="System prompt too long (max 10000 characters).")

    supabase = get_supabase()

    if body.visibility not in ("all", "restricted"):
        raise HTTPException(status_code=400, detail="visibility must be 'all' or 'restricted'.")

    direct_user_ids = _unique_ids(body.visible_to) if body.visibility == "restricted" else []
    access_group_ids = _unique_ids(body.access_group_ids) if body.visibility == "restricted" else []

    # Check duplicate name within org
    try:
        dup_check = await (
            supabase.table("bots")
            .select("id")
            .eq("organization_id", body.organization_id)
            .ilike("name", name)
            .eq("is_active", True)
            .execute()
        )
        if dup_check.data:
            raise HTTPException(status_code=409, detail="Bot name already exists in this organization.")
    except HTTPException:
        raise
    except Exception:
        pass

    row = {
        "organization_id": body.organization_id,
        "name": name,
        "description": body.description or "",
        "system_prompt": body.system_prompt or DEFAULT_SYSTEM_PROMPT,
        "is_active": True,
        "is_web_enabled": body.is_web_enabled,
        "visibility": body.visibility,
        "visible_to": direct_user_ids,
        "visibility_label": body.visibility_label if body.visibility == "restricted" else None,
    }

    try:
        result = await (
            supabase.table("bots").insert(row).execute()
        )

        if not result.data:
            raise HTTPException(status_code=500, detail="Failed to create bot.")

        bot = result.data[0]
        try:
            access_group_ids = await replace_bot_access_groups(
                supabase,
                bot_id=bot["id"],
                organization_id=body.organization_id,
                group_ids=access_group_ids,
            )
        except Exception:
            # Creation spans the bots table and an RPC. Compensate so callers
            # never receive a bot whose requested group permissions were lost.
            await (
                supabase.table("bots")
                .delete()
                .eq("id", bot["id"])
                .eq("organization_id", body.organization_id)
                .execute()
            )
            raise
        logger.info("Bot created: %s (org=%s)", bot["id"], body.organization_id)

        return BotResponse(**bot, access_group_ids=access_group_ids)

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to create bot: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to create bot.")


@router.get("", response_model=list[BotResponse])
async def list_bots(
    organization_id: str,
    user: CurrentUser = Depends(require_approved),
) -> list[BotResponse]:
    """List bots for an organization.

    Org Admin sees all. Members see organization-wide bots plus restricted
    bots granted directly or through any reusable access group.
    """
    await verify_organization(user, organization_id)
    supabase = get_supabase()

    try:
        result = await (
            supabase.table("bots")
            .select("*")
            .eq("organization_id", organization_id)
            .eq("is_active", True)
            .order("created_at", desc=True)
        ).execute()

        all_bots = result.data or []
        group_map = await get_bot_access_group_map(
            supabase,
            organization_id=organization_id,
            bot_ids=[bot["id"] for bot in all_bots],
        )

        is_admin = await _is_org_admin(supabase, organization_id, user.id)

        if is_admin:
            return [_response_with_groups(bot, group_map) for bot in all_bots]

        group_bot_ids = await get_group_accessible_bot_ids(
            supabase,
            organization_id=organization_id,
            user_id=user.id,
        )

        # Member: filter by visibility
        visible_bots = [
            bot for bot in all_bots
            if bot.get("visibility", "all") == "all"
            or user.id in (bot.get("visible_to") or [])
            or bot.get("id") in group_bot_ids
        ]
        return [_response_with_groups(bot, group_map) for bot in visible_bots]

    except Exception as exc:
        logger.error("Failed to list bots (org=%s): %s", organization_id, exc)
        raise HTTPException(status_code=500, detail="Failed to list bots.")


@router.get("/{bot_id}", response_model=BotResponse)
async def get_bot(
    bot_id: str,
    organization_id: str,
    user: CurrentUser = Depends(require_approved),
) -> BotResponse:
    """Get a single bot by ID (with org isolation)."""
    await verify_organization(user, organization_id)
    supabase = get_supabase()

    try:
        result = await (
            supabase.table("bots")
            .select("*")
            .eq("id", bot_id)
            .eq("organization_id", organization_id)
            .single()
        ).execute()

        if not result.data:
            raise HTTPException(status_code=404, detail="Bot not found.")

        bot = result.data
        is_admin = await _is_org_admin(supabase, organization_id, user.id)
        if not await can_user_access_bot(
            supabase,
            bot=bot,
            organization_id=organization_id,
            user_id=user.id,
            is_org_admin=is_admin,
        ):
            raise HTTPException(status_code=403, detail="You don't have access to this bot.")

        group_map = await get_bot_access_group_map(
            supabase,
            organization_id=organization_id,
            bot_ids=[bot_id],
        )
        return _response_with_groups(bot, group_map)

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to get bot %s: %s", bot_id, exc)
        raise HTTPException(status_code=404, detail="Bot not found.")


@router.put("/{bot_id}", response_model=BotResponse)
async def update_bot(
    bot_id: str,
    body: BotUpdateRequest,
    organization_id: str,
    user: CurrentUser = Depends(require_approved),
) -> BotResponse:
    """Update bot fields. Only explicitly provided fields are applied."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()

    # Build update payload (only provided fields)
    updates: dict = {}
    if body.name is not None:
        updates["name"] = body.name
    if body.description is not None:
        updates["description"] = body.description
    if body.system_prompt is not None:
        updates["system_prompt"] = body.system_prompt
    if body.is_active is not None:
        updates["is_active"] = body.is_active
    if body.is_web_enabled is not None:
        updates["is_web_enabled"] = body.is_web_enabled
    if body.visibility is not None:
        if body.visibility not in ("all", "restricted"):
            raise HTTPException(status_code=400, detail="visibility must be 'all' or 'restricted'.")
        updates["visibility"] = body.visibility
    if body.visible_to is not None:
        updates["visible_to"] = _unique_ids(body.visible_to)
    # Unlike most optional fields, an explicit null clears a stale access label
    # when the audience changes from selected members to everyone/admins only.
    if "visibility_label" in body.model_fields_set:
        updates["visibility_label"] = body.visibility_label

    requested_group_ids = (
        _unique_ids(body.access_group_ids)
        if body.access_group_ids is not None
        else None
    )
    if body.visibility == "all":
        updates["visible_to"] = []
        updates["visibility_label"] = None
        requested_group_ids = []

    # Validate fields if present
    if "name" in updates:
        updates["name"] = updates["name"].strip()
        if not updates["name"]:
            raise HTTPException(status_code=400, detail="Bot name cannot be empty.")
        if len(updates["name"]) > 100:
            raise HTTPException(status_code=400, detail="Bot name too long (max 100 characters).")
        # Check duplicate name within org (exclude self)
        try:
            dup_check = await (
                supabase.table("bots")
                .select("id")
                .eq("organization_id", organization_id)
                .ilike("name", updates["name"])
                .eq("is_active", True)
                .neq("id", bot_id)
                .execute()
            )
            if dup_check.data:
                raise HTTPException(status_code=409, detail="Bot name already exists in this organization.")
        except HTTPException:
            raise
        except Exception:
            pass
    if "system_prompt" in updates and updates["system_prompt"] is not None:
        if len(updates["system_prompt"]) > 10_000:
            raise HTTPException(status_code=400, detail="System prompt too long (max 10000 characters).")

    if not updates and requested_group_ids is None:
        raise HTTPException(status_code=400, detail="No fields to update.")

    updates["updated_at"] = datetime.now(timezone.utc).isoformat()

    try:
        result = await (
            supabase.table("bots")
            .update(updates)
            .eq("id", bot_id)
            .eq("organization_id", organization_id)
            .execute()
        )

        if not result.data:
            raise HTTPException(status_code=404, detail="Bot not found.")

        if requested_group_ids is not None:
            requested_group_ids = await replace_bot_access_groups(
                supabase,
                bot_id=bot_id,
                organization_id=organization_id,
                group_ids=requested_group_ids,
            )

        group_map = await get_bot_access_group_map(
            supabase,
            organization_id=organization_id,
            bot_ids=[bot_id],
        )

        logger.info("Bot updated: %s", bot_id)
        return _response_with_groups(result.data[0], group_map)

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to update bot %s: %s", bot_id, exc)
        raise HTTPException(status_code=500, detail="Failed to update bot.")


class RenameVisibilityLabelRequest(BaseModel):
    old_name: str
    new_name: str


@router.patch("/visibility-label/rename")
async def rename_visibility_label(
    organization_id: str,
    body: RenameVisibilityLabelRequest,
    user: CurrentUser = Depends(require_approved),
):
    """Rename a visibility label across all bots in an organization."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)

    old_name = body.old_name.strip()
    new_name = body.new_name.strip()
    if not old_name or not new_name:
        raise HTTPException(status_code=400, detail="Label names cannot be empty.")
    if old_name == new_name:
        raise HTTPException(status_code=400, detail="New name must be different.")

    supabase = get_supabase()

    try:
        result = await (
            supabase.table("bots")
            .select("id")
            .eq("organization_id", organization_id)
            .eq("visibility_label", old_name)
            .eq("is_active", True)
        ).execute()

        bots_to_update = result.data or []
        if not bots_to_update:
            raise HTTPException(status_code=404, detail=f"No bots found with label '{old_name}'.")

        bot_ids = [b["id"] for b in bots_to_update]
        await (
            supabase.table("bots")
            .update({"visibility_label": new_name})
            .eq("organization_id", organization_id)
            .eq("visibility_label", old_name)
            .eq("is_active", True)
        ).execute()

        logger.info("Visibility label renamed '%s' → '%s' for %d bots (org=%s)", old_name, new_name, len(bot_ids), organization_id)
        return {"message": "ok", "old_name": old_name, "new_name": new_name, "bots_updated": len(bot_ids)}

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to rename visibility label (org=%s): %s", organization_id, exc)
        raise HTTPException(status_code=500, detail="Failed to rename visibility label.")


@router.delete("/{bot_id}", response_model=BotDeleteResponse)
async def delete_bot(
    bot_id: str,
    organization_id: str,
    user: CurrentUser = Depends(require_approved),
) -> BotDeleteResponse:
    """Delete a bot.

    Documents linked to the bot will have bot_id set to NULL
    (ON DELETE SET NULL).
    """
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()

    # Verify existence
    try:
        check = await (
            supabase.table("bots")
            .select("id")
            .eq("id", bot_id)
            .eq("organization_id", organization_id)
            .single()
        ).execute()

        if not check.data:
            raise HTTPException(status_code=404, detail="Bot not found.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=404, detail="Bot not found.")

    # Delete
    try:
        await (
            supabase.table("bots")
            .delete()
            .eq("id", bot_id)
            .eq("organization_id", organization_id)
        ).execute()

        logger.info("Bot deleted: %s (org=%s)", bot_id, organization_id)

        return BotDeleteResponse(
            message="Bot deleted successfully.",
            bot_id=bot_id,
        )

    except Exception as exc:
        logger.error("Failed to delete bot %s: %s", bot_id, exc)
        raise HTTPException(status_code=500, detail="Failed to delete bot.")
