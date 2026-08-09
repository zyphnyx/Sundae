-- Migration 024: organization-wide access groups for bot visibility
-- Additive migration: existing bots.visible_to permissions remain valid.

BEGIN;

-- A named, reusable group belongs to exactly one organization.
CREATE TABLE IF NOT EXISTS org_access_groups (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    name            TEXT NOT NULL,
    description     TEXT,
    created_by      UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT org_access_groups_name_check
        CHECK (char_length(btrim(name)) BETWEEN 1 AND 80),
    CONSTRAINT org_access_groups_description_check
        CHECK (description IS NULL OR char_length(description) <= 240),
    CONSTRAINT org_access_groups_id_org_key UNIQUE (id, organization_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_org_access_groups_unique_name
    ON org_access_groups (organization_id, lower(btrim(name)));
CREATE INDEX IF NOT EXISTS idx_org_access_groups_org
    ON org_access_groups (organization_id, created_at);

-- The organization_id columns make cross-organization assignments impossible
-- at the database layer, even though the backend uses a service-role client.
CREATE TABLE IF NOT EXISTS org_access_group_members (
    group_id        UUID NOT NULL,
    organization_id UUID NOT NULL,
    user_id         UUID NOT NULL,
    added_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (group_id, user_id),
    CONSTRAINT org_access_group_members_group_fk
        FOREIGN KEY (group_id, organization_id)
        REFERENCES org_access_groups(id, organization_id) ON DELETE CASCADE,
    CONSTRAINT org_access_group_members_org_member_fk
        FOREIGN KEY (user_id, organization_id)
        REFERENCES org_members(user_id, organization_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_org_access_group_members_user
    ON org_access_group_members (organization_id, user_id, group_id);

-- Composite bot key is required so the join table can enforce org isolation.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'bots_id_organization_key'
    ) THEN
        ALTER TABLE bots
            ADD CONSTRAINT bots_id_organization_key UNIQUE (id, organization_id);
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS bot_access_groups (
    bot_id          UUID NOT NULL,
    group_id        UUID NOT NULL,
    organization_id UUID NOT NULL,
    assigned_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (bot_id, group_id),
    CONSTRAINT bot_access_groups_bot_fk
        FOREIGN KEY (bot_id, organization_id)
        REFERENCES bots(id, organization_id) ON DELETE CASCADE,
    CONSTRAINT bot_access_groups_group_fk
        FOREIGN KEY (group_id, organization_id)
        REFERENCES org_access_groups(id, organization_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_bot_access_groups_group
    ON bot_access_groups (organization_id, group_id, bot_id);

ALTER TABLE org_access_groups ENABLE ROW LEVEL SECURITY;
ALTER TABLE org_access_group_members ENABLE ROW LEVEL SECURITY;
ALTER TABLE bot_access_groups ENABLE ROW LEVEL SECURITY;

-- Replace a group's complete membership atomically. The function validates
-- every user against org_members before changing any row.
CREATE OR REPLACE FUNCTION replace_access_group_members(
    p_group_id UUID,
    p_organization_id UUID,
    p_member_ids UUID[] DEFAULT ARRAY[]::UUID[]
)
RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    invalid_member_count INTEGER;
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM org_access_groups
        WHERE id = p_group_id AND organization_id = p_organization_id
    ) THEN
        RAISE EXCEPTION 'Access group does not belong to this organization';
    END IF;

    SELECT count(*)
    INTO invalid_member_count
    FROM (
        SELECT DISTINCT requested.user_id
        FROM unnest(COALESCE(p_member_ids, ARRAY[]::UUID[])) AS requested(user_id)
    ) requested
    LEFT JOIN org_members member
        ON member.user_id = requested.user_id
       AND member.organization_id = p_organization_id
    WHERE member.user_id IS NULL;

    IF invalid_member_count > 0 THEN
        RAISE EXCEPTION 'One or more users are not members of this organization';
    END IF;

    DELETE FROM org_access_group_members
    WHERE group_id = p_group_id AND organization_id = p_organization_id;

    INSERT INTO org_access_group_members (group_id, organization_id, user_id)
    SELECT p_group_id, p_organization_id, requested.user_id
    FROM (
        SELECT DISTINCT user_id
        FROM unnest(COALESCE(p_member_ids, ARRAY[]::UUID[])) AS members(user_id)
    ) requested;
END;
$$;

-- Replace all groups assigned to a bot atomically. Existing direct-user
-- permissions in bots.visible_to are intentionally untouched.
CREATE OR REPLACE FUNCTION replace_bot_access_groups(
    p_bot_id UUID,
    p_organization_id UUID,
    p_group_ids UUID[] DEFAULT ARRAY[]::UUID[]
)
RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    invalid_group_count INTEGER;
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM bots
        WHERE id = p_bot_id AND organization_id = p_organization_id
    ) THEN
        RAISE EXCEPTION 'Bot does not belong to this organization';
    END IF;

    SELECT count(*)
    INTO invalid_group_count
    FROM (
        SELECT DISTINCT requested.group_id
        FROM unnest(COALESCE(p_group_ids, ARRAY[]::UUID[])) AS requested(group_id)
    ) requested
    LEFT JOIN org_access_groups access_group
        ON access_group.id = requested.group_id
       AND access_group.organization_id = p_organization_id
    WHERE access_group.id IS NULL;

    IF invalid_group_count > 0 THEN
        RAISE EXCEPTION 'One or more access groups do not belong to this organization';
    END IF;

    DELETE FROM bot_access_groups
    WHERE bot_id = p_bot_id AND organization_id = p_organization_id;

    INSERT INTO bot_access_groups (bot_id, group_id, organization_id)
    SELECT p_bot_id, requested.group_id, p_organization_id
    FROM (
        SELECT DISTINCT group_id
        FROM unnest(COALESCE(p_group_ids, ARRAY[]::UUID[])) AS groups(group_id)
    ) requested;
END;
$$;

REVOKE ALL ON FUNCTION replace_access_group_members(UUID, UUID, UUID[]) FROM PUBLIC;
REVOKE ALL ON FUNCTION replace_bot_access_groups(UUID, UUID, UUID[]) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION replace_access_group_members(UUID, UUID, UUID[]) TO service_role;
GRANT EXECUTE ON FUNCTION replace_bot_access_groups(UUID, UUID, UUID[]) TO service_role;

COMMIT;
