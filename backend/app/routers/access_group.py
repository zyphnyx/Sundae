"""Organization-wide access-group management.

Groups are reusable visibility principals. Adding or removing a member changes
access to every linked bot immediately; no bot record needs to be rewritten.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.core.auth import CurrentUser, require_approved, verify_org_admin, verify_organization
from app.core.database import get_supabase

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/orgs/{organization_id}/access-groups",
    tags=["Access Groups"],
)


class AccessGroupCreateRequest(BaseModel):
    name: str
    description: Optional[str] = None
    member_ids: list[str] = Field(default_factory=list)


class AccessGroupUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    member_ids: Optional[list[str]] = None


class AccessGroupResponse(BaseModel):
    id: str
    organization_id: str
    name: str
    description: Optional[str] = None
    member_ids: list[str] = Field(default_factory=list)
    member_count: int = 0
    bot_count: int = 0
    created_at: str
    updated_at: str


class AccessGroupDeleteResponse(BaseModel):
    message: str
    group_id: str
    bots_unlinked: int


def _clean_name(value: str) -> str:
    name = value.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Access group name cannot be empty.")
    if len(name) > 80:
        raise HTTPException(status_code=400, detail="Access group name is limited to 80 characters.")
    return name


def _clean_description(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    description = value.strip()
    if len(description) > 240:
        raise HTTPException(status_code=400, detail="Access group description is limited to 240 characters.")
    return description or None


def _unique_ids(values: list[str] | None) -> list[str]:
    return list(dict.fromkeys(value for value in (values or []) if value))


async def _validate_org_members(supabase, organization_id: str, member_ids: list[str]) -> list[str]:
    normalized = _unique_ids(member_ids)
    if not normalized:
        return []
    result = await (
        supabase.table("org_members")
        .select("user_id")
        .eq("organization_id", organization_id)
        .in_("user_id", normalized)
        .execute()
    )
    found = {row.get("user_id") for row in (result.data or [])}
    if any(member_id not in found for member_id in normalized):
        raise HTTPException(
            status_code=400,
            detail="Every access-group member must belong to this organization.",
        )
    return normalized


async def _replace_members(supabase, organization_id: str, group_id: str, member_ids: list[str]) -> None:
    await supabase.rpc(
        "replace_access_group_members",
        {
            "p_group_id": group_id,
            "p_organization_id": organization_id,
            "p_member_ids": member_ids,
        },
    ).execute()


async def _load_groups(supabase, organization_id: str) -> list[AccessGroupResponse]:
    groups_result = await (
        supabase.table("org_access_groups")
        .select("id, organization_id, name, description, created_at, updated_at")
        .eq("organization_id", organization_id)
        .order("name")
        .execute()
    )
    groups = groups_result.data or []
    if not groups:
        return []

    group_ids = [group["id"] for group in groups]
    members_result = await (
        supabase.table("org_access_group_members")
        .select("group_id, user_id")
        .eq("organization_id", organization_id)
        .in_("group_id", group_ids)
        .execute()
    )
    bots_result = await (
        supabase.table("bot_access_groups")
        .select("group_id, bot_id")
        .eq("organization_id", organization_id)
        .in_("group_id", group_ids)
        .execute()
    )

    member_map: dict[str, list[str]] = {}
    for row in members_result.data or []:
        member_map.setdefault(row["group_id"], []).append(row["user_id"])

    bot_map: dict[str, set[str]] = {}
    for row in bots_result.data or []:
        bot_map.setdefault(row["group_id"], set()).add(row["bot_id"])

    return [
        AccessGroupResponse(
            **group,
            member_ids=member_map.get(group["id"], []),
            member_count=len(member_map.get(group["id"], [])),
            bot_count=len(bot_map.get(group["id"], set())),
        )
        for group in groups
    ]


async def _ensure_group_exists(supabase, organization_id: str, group_id: str) -> dict:
    try:
        result = await (
            supabase.table("org_access_groups")
            .select("id, organization_id, name, description, created_at, updated_at")
            .eq("id", group_id)
            .eq("organization_id", organization_id)
            .single()
            .execute()
        )
    except Exception:
        raise HTTPException(status_code=404, detail="Access group not found.")
    if not result.data:
        raise HTTPException(status_code=404, detail="Access group not found.")
    return result.data


@router.get("", response_model=list[AccessGroupResponse])
async def list_access_groups(
    organization_id: str,
    user: CurrentUser = Depends(require_approved),
) -> list[AccessGroupResponse]:
    """List reusable groups for members of the organization."""
    await verify_organization(user, organization_id)
    try:
        return await _load_groups(get_supabase(), organization_id)
    except Exception as exc:
        logger.error("[AccessGroups] List failed (org=%s): %s", organization_id, exc)
        raise HTTPException(status_code=500, detail="Failed to load access groups.")


@router.post("", response_model=AccessGroupResponse, status_code=201)
async def create_access_group(
    organization_id: str,
    body: AccessGroupCreateRequest,
    user: CurrentUser = Depends(require_approved),
) -> AccessGroupResponse:
    """Create a group and its initial membership. Org Admin only."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()
    name = _clean_name(body.name)
    description = _clean_description(body.description)
    member_ids = await _validate_org_members(supabase, organization_id, body.member_ids)

    try:
        result = await (
            supabase.table("org_access_groups")
            .insert({
                "organization_id": organization_id,
                "name": name,
                "description": description,
                "created_by": user.id,
            })
            .execute()
        )
        if not result.data:
            raise HTTPException(status_code=500, detail="Failed to create access group.")
        group_id = result.data[0]["id"]
        try:
            await _replace_members(supabase, organization_id, group_id, member_ids)
        except Exception:
            await supabase.table("org_access_groups").delete().eq("id", group_id).eq(
                "organization_id", organization_id
            ).execute()
            raise

        groups = await _load_groups(supabase, organization_id)
        return next(group for group in groups if group.id == group_id)
    except HTTPException:
        raise
    except Exception as exc:
        error_text = str(exc).lower()
        if "duplicate" in error_text or "unique" in error_text or "23505" in error_text:
            raise HTTPException(status_code=409, detail="An access group with this name already exists.")
        logger.error("[AccessGroups] Create failed (org=%s): %s", organization_id, exc)
        raise HTTPException(status_code=500, detail="Failed to create access group.")


@router.put("/{group_id}", response_model=AccessGroupResponse)
async def update_access_group(
    organization_id: str,
    group_id: str,
    body: AccessGroupUpdateRequest,
    user: CurrentUser = Depends(require_approved),
) -> AccessGroupResponse:
    """Update group metadata and/or replace membership. Org Admin only."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()
    await _ensure_group_exists(supabase, organization_id, group_id)

    updates: dict = {}
    if body.name is not None:
        updates["name"] = _clean_name(body.name)
    if "description" in body.model_fields_set:
        updates["description"] = _clean_description(body.description)
    member_ids = None
    if body.member_ids is not None:
        member_ids = await _validate_org_members(supabase, organization_id, body.member_ids)

    if not updates and member_ids is None:
        raise HTTPException(status_code=400, detail="No access-group fields to update.")

    try:
        if updates:
            updates["updated_at"] = datetime.now(timezone.utc).isoformat()
            await (
                supabase.table("org_access_groups")
                .update(updates)
                .eq("id", group_id)
                .eq("organization_id", organization_id)
                .execute()
            )
        if member_ids is not None:
            await _replace_members(supabase, organization_id, group_id, member_ids)
            if not updates:
                await (
                    supabase.table("org_access_groups")
                    .update({"updated_at": datetime.now(timezone.utc).isoformat()})
                    .eq("id", group_id)
                    .eq("organization_id", organization_id)
                    .execute()
                )

        groups = await _load_groups(supabase, organization_id)
        return next(group for group in groups if group.id == group_id)
    except HTTPException:
        raise
    except Exception as exc:
        error_text = str(exc).lower()
        if "duplicate" in error_text or "unique" in error_text or "23505" in error_text:
            raise HTTPException(status_code=409, detail="An access group with this name already exists.")
        logger.error("[AccessGroups] Update failed (group=%s): %s", group_id, exc)
        raise HTTPException(status_code=500, detail="Failed to update access group.")


@router.delete("/{group_id}", response_model=AccessGroupDeleteResponse)
async def delete_access_group(
    organization_id: str,
    group_id: str,
    user: CurrentUser = Depends(require_approved),
) -> AccessGroupDeleteResponse:
    """Delete a group and revoke its bot assignments. Org Admin only."""
    await verify_organization(user, organization_id)
    await verify_org_admin(user, organization_id)
    supabase = get_supabase()
    await _ensure_group_exists(supabase, organization_id, group_id)

    try:
        links = await (
            supabase.table("bot_access_groups")
            .select("bot_id")
            .eq("organization_id", organization_id)
            .eq("group_id", group_id)
            .execute()
        )
        bot_count = len({row.get("bot_id") for row in (links.data or []) if row.get("bot_id")})
        await (
            supabase.table("org_access_groups")
            .delete()
            .eq("id", group_id)
            .eq("organization_id", organization_id)
            .execute()
        )
        return AccessGroupDeleteResponse(
            message="Access group deleted.",
            group_id=group_id,
            bots_unlinked=bot_count,
        )
    except Exception as exc:
        logger.error("[AccessGroups] Delete failed (group=%s): %s", group_id, exc)
        raise HTTPException(status_code=500, detail="Failed to delete access group.")
