-- Canonical fresh-install bridge for the P3 schema.
--
-- Historical SQL 003 contains an instance-specific admin seed, while the two
-- 011 files depend on tables that were once created manually. This file
-- supplies only the reusable schema from those migrations. The manifest
-- executes it between 002 and 004, then continues through the allowlisted
-- historical migrations in a single logical baseline transaction.

CREATE TABLE IF NOT EXISTS user_profiles (
    id              UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    organization_id UUID REFERENCES organizations(id) ON DELETE SET NULL,
    email           TEXT NOT NULL,
    full_name       TEXT,
    role            TEXT NOT NULL DEFAULT 'user'
                    CHECK (role IN ('user', 'support', 'admin')),
    is_approved     BOOLEAN NOT NULL DEFAULT false,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_user_profiles_org_id
    ON user_profiles (organization_id);

CREATE OR REPLACE FUNCTION get_my_role()
RETURNS TEXT
LANGUAGE sql
SECURITY DEFINER
SET search_path = public
AS $$
    SELECT role FROM user_profiles WHERE id = auth.uid();
$$;

ALTER TABLE user_profiles ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Users can read own profile, support/admin read all"
ON user_profiles FOR SELECT
USING (id = auth.uid() OR get_my_role() IN ('support', 'admin'));

CREATE POLICY "Only support/admin can update profiles"
ON user_profiles FOR UPDATE
USING (get_my_role() IN ('support', 'admin'));

CREATE POLICY "Users can insert own profile on signup"
ON user_profiles FOR INSERT
WITH CHECK (id = auth.uid());

ALTER TABLE organizations
    ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'pending_deletion')),
    ADD COLUMN IF NOT EXISTS deletion_requested_by UUID REFERENCES auth.users(id);

CREATE TABLE IF NOT EXISTS org_members (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    org_role        TEXT NOT NULL DEFAULT 'member'
                    CHECK (org_role IN ('owner', 'member')),
    joined_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, organization_id)
);

CREATE INDEX IF NOT EXISTS idx_org_members_user_id ON org_members(user_id);
CREATE INDEX IF NOT EXISTS idx_org_members_org_id ON org_members(organization_id);
ALTER TABLE org_members ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Users read own memberships" ON org_members
    FOR SELECT USING (user_id = auth.uid());

CREATE TABLE IF NOT EXISTS org_invitations (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    invited_email   TEXT NOT NULL,
    invited_by      UUID NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'accepted', 'revoked')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (organization_id, invited_email)
);

CREATE INDEX IF NOT EXISTS idx_invitations_email ON org_invitations(invited_email);
CREATE INDEX IF NOT EXISTS idx_invitations_org ON org_invitations(organization_id);
ALTER TABLE org_invitations ENABLE ROW LEVEL SECURITY;

CREATE POLICY "service_role_invitations" ON org_invitations
    FOR ALL USING (auth.role() = 'service_role');

-- Storage is part of a clean install, not an out-of-band dashboard step.
-- Application uploads use the service role; the document bucket remains
-- private while organization logos are intentionally public.
INSERT INTO storage.buckets (
    id, name, public, file_size_limit, allowed_mime_types
)
VALUES
    (
        'documents',
        'documents',
        false,
        52428800,
        ARRAY['application/pdf', 'image/png', 'image/jpeg']
    ),
    (
        'org_logos',
        'org_logos',
        true,
        5242880,
        ARRAY['image/png', 'image/jpeg', 'image/webp']
    )
ON CONFLICT (id) DO UPDATE
SET
    name = EXCLUDED.name,
    public = EXCLUDED.public,
    file_size_limit = EXCLUDED.file_size_limit,
    allowed_mime_types = EXCLUDED.allowed_mime_types;
