-- ============================================================================
-- SUNDAE — Core Database Schema Snapshot
--
-- IMPORTANT: This is a convenient core-schema reference, not a substitute for
-- applying every numbered migration. Specialized RPCs such as hybrid retrieval
-- and the OCR claim/heartbeat/activation lifecycle remain authoritative in
-- their migration files. Existing databases must apply migrations in order
-- instead of running this snapshot wholesale.
-- ============================================================================

-- ── Extensions ──────────────────────────────────────────────────────────────
CREATE EXTENSION IF NOT EXISTS vector;       -- pgvector for embedding storage
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";  -- uuid_generate_v4()


-- ============================================================================
-- IDENTITY ZONE & MULTI-TENANT ORGANIZATIONS
-- ============================================================================

CREATE TABLE IF NOT EXISTS organizations (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name        TEXT NOT NULL,
    slug        TEXT UNIQUE NOT NULL,
    status      TEXT NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'pending_deletion', 'deleted')),
    deletion_requested_by UUID,
    deletion_requested_at TIMESTAMPTZ,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS user_profiles (
    id              UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    organization_id UUID REFERENCES organizations(id) ON DELETE SET NULL, -- Legacy column (used for older migrations)
    email           TEXT NOT NULL,
    first_name      TEXT,
    last_name       TEXT,
    role            TEXT NOT NULL DEFAULT 'user'
                    CHECK (role IN ('user', 'support', 'admin')),
    is_approved     BOOLEAN NOT NULL DEFAULT false,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_user_profiles_org_id ON user_profiles (organization_id);

-- ── The new organization membership (many-to-many) ──────────────────────────
CREATE TABLE IF NOT EXISTS org_members (
    user_id         UUID REFERENCES auth.users(id) ON DELETE CASCADE,
    organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE,
    org_role        TEXT NOT NULL DEFAULT 'member'
                    CHECK (org_role IN ('owner', 'member')),
    joined_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, organization_id)
);

CREATE INDEX IF NOT EXISTS idx_org_members_user ON org_members(user_id);
CREATE INDEX IF NOT EXISTS idx_org_members_org ON org_members(organization_id);

CREATE TABLE IF NOT EXISTS org_invitations (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    invited_email   TEXT NOT NULL,
    invited_by      UUID NOT NULL REFERENCES auth.users(id),
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'accepted', 'revoked')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_invitations_email ON org_invitations(invited_email);
CREATE INDEX IF NOT EXISTS idx_invitations_org ON org_invitations(organization_id);


-- ============================================================================
-- BOT MANAGEMENT ZONE
-- ============================================================================

CREATE TABLE IF NOT EXISTS bots (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    name            TEXT NOT NULL,
    description     TEXT,
    system_prompt   TEXT,
    line_access_token TEXT,
    is_web_enabled  BOOLEAN NOT NULL DEFAULT true,
    is_active       BOOLEAN NOT NULL DEFAULT true,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_bots_org_id ON bots (organization_id);


-- ============================================================================
-- KNOWLEDGE BASE ZONE
-- ============================================================================

CREATE TABLE IF NOT EXISTS documents (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    bot_ids         UUID[] NOT NULL DEFAULT '{}',
    name            TEXT NOT NULL,
    file_path       TEXT,                       -- path in Supabase Storage
    file_size_bytes BIGINT,
    mime_type       TEXT,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'processing', 'ready', 'error')),
    processing_stage TEXT NOT NULL DEFAULT 'queued',
    progress_percent INTEGER NOT NULL DEFAULT 0
                     CHECK (progress_percent BETWEEN 0 AND 100),
    processing_detail JSONB NOT NULL DEFAULT '{}'::jsonb
                      CHECK (jsonb_typeof(processing_detail) = 'object'),
    processing_updated_at TIMESTAMPTZ,
    error_code       TEXT,
    error_message    TEXT,
    processing_started_at  TIMESTAMPTZ,
    processing_finished_at TIMESTAMPTZ,
    ingestion_claim_owner UUID,
    ingestion_lease_expires_at TIMESTAMPTZ,
    ingestion_last_heartbeat_at TIMESTAMPTZ,
    ingestion_attempt_count INTEGER NOT NULL DEFAULT 0
                            CHECK (ingestion_attempt_count >= 0),
    processing_ingestion_run_id UUID,
    active_ingestion_run_id UUID,
    parser_name      TEXT,
    parser_version   TEXT,
    page_count       INTEGER CHECK (page_count IS NULL OR page_count > 0),
    failed_pages     INTEGER[] NOT NULL DEFAULT '{}',
    text_char_count  INTEGER
                     CHECK (text_char_count IS NULL OR text_char_count >= 0),
    extraction_profile JSONB NOT NULL DEFAULT '[]'::jsonb
                     CHECK (jsonb_typeof(extraction_profile) = 'array'),
    uploaded_by     UUID REFERENCES user_profiles(id),
    tags            TEXT[] NOT NULL DEFAULT '{}',
    queued_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_org_id ON documents (organization_id);
CREATE INDEX IF NOT EXISTS idx_documents_bot_ids ON documents USING GIN(bot_ids);
CREATE INDEX IF NOT EXISTS idx_documents_uploaded_by ON documents(uploaded_by)
    WHERE uploaded_by IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_documents_tags ON documents USING GIN(tags);
CREATE INDEX IF NOT EXISTS idx_documents_unfinished_ingestion
    ON documents (status, ingestion_lease_expires_at, created_at)
    WHERE status IN ('pending', 'processing') AND file_path IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_documents_ingestion_claim_fifo
    ON documents (queued_at, created_at, id)
    INCLUDE (status, ingestion_lease_expires_at)
    WHERE status IN ('pending', 'processing') AND file_path IS NOT NULL;
CREATE OR REPLACE FUNCTION document_counts_toward_ingestion_capacity(
    p_status TEXT,
    p_file_path TEXT
)
RETURNS BOOLEAN
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT p_status IN ('pending', 'processing')
       AND p_file_path IS NOT NULL;
$$;
CREATE INDEX IF NOT EXISTS idx_documents_ingestion_capacity_org
    ON documents (organization_id)
    WHERE document_counts_toward_ingestion_capacity(status, file_path);
CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_id_organization
    ON documents (id, organization_id);

COMMENT ON COLUMN documents.ingestion_attempt_count IS
    'Durable database counter; the document status API exposes this as ingestion_attempt.';

CREATE TABLE IF NOT EXISTS ingestion_workers (
    worker_id UUID PRIMARY KEY,
    instance_name TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    status TEXT NOT NULL DEFAULT 'starting'
           CHECK (status IN ('starting', 'running', 'stopping', 'stopped')),
    concurrency_limit INTEGER NOT NULL CHECK (concurrency_limit > 0),
    active_jobs INTEGER NOT NULL DEFAULT 0 CHECK (active_jobs >= 0),
    device TEXT NOT NULL,
    version TEXT,
    build_sha TEXT
);

CREATE INDEX IF NOT EXISTS idx_ingestion_workers_last_seen
    ON ingestion_workers (last_seen_at DESC);

CREATE TABLE IF NOT EXISTS document_ingestion_attempts (
    ingestion_run_id UUID PRIMARY KEY,
    document_id UUID NOT NULL,
    organization_id UUID NOT NULL,
    worker_id UUID NOT NULL,
    attempt_number INTEGER NOT NULL CHECK (attempt_number > 0),
    queued_at TIMESTAMPTZ NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    outcome TEXT NOT NULL DEFAULT 'running'
            CHECK (outcome IN ('running', 'succeeded', 'failed', 'abandoned')),
    error_code TEXT,
    device_profile TEXT,
    page_count INTEGER CHECK (page_count IS NULL OR page_count > 0),
    chunk_count INTEGER CHECK (chunk_count IS NULL OR chunk_count >= 0),
    parent_chunk_count INTEGER
                       CHECK (parent_chunk_count IS NULL OR parent_chunk_count >= 0),
    child_chunk_count INTEGER
                      CHECK (child_chunk_count IS NULL OR child_chunk_count >= 0),
    stage_durations JSONB NOT NULL DEFAULT '{}'::jsonb
                    CHECK (jsonb_typeof(stage_durations) = 'object'),
    CONSTRAINT fk_document_ingestion_attempt_document
        FOREIGN KEY (document_id, organization_id)
        REFERENCES documents (id, organization_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_document_ingestion_attempts_document
    ON document_ingestion_attempts (document_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_document_ingestion_attempts_recent_outcome
    ON document_ingestion_attempts (outcome, finished_at DESC)
    WHERE finished_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_document_ingestion_attempts_org_outcome_recent
    ON document_ingestion_attempts (organization_id, outcome, finished_at DESC)
    WHERE finished_at IS NOT NULL;

CREATE OR REPLACE FUNCTION document_ingestion_kind(
    p_mime_type TEXT,
    p_extraction_profile JSONB
)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN coalesce(p_mime_type, '') LIKE 'image/%' THEN 'image'
        WHEN coalesce(p_mime_type, '') = 'application/pdf'
             AND coalesce(p_extraction_profile, '[]'::JSONB) <> '[]'::JSONB
             AND p_extraction_profile::TEXT ~* '(ocr|scanned)'
            THEN 'scanned'
        WHEN coalesce(p_mime_type, '') = 'application/pdf'
             AND coalesce(p_extraction_profile, '[]'::JSONB) <> '[]'::JSONB
            THEN 'native'
        ELSE 'pdf_unknown'
    END;
$$;

CREATE OR REPLACE FUNCTION document_ingestion_size_bucket(
    p_file_size_bytes BIGINT
)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN coalesce(p_file_size_bytes, 0) < 1024 * 1024 THEN 'under_1mb'
        WHEN p_file_size_bytes < 10 * 1024 * 1024 THEN '1_to_10mb'
        WHEN p_file_size_bytes < 50 * 1024 * 1024 THEN '10_to_50mb'
        ELSE 'over_50mb'
    END;
$$;

CREATE OR REPLACE FUNCTION document_ingestion_device_family(
    p_device_profile TEXT
)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN lower(coalesce(p_device_profile, '')) ~ '(cuda|gpu)' THEN 'cuda'
        ELSE 'cpu'
    END;
$$;

-- Service-role operational RPC bodies remain authoritative in forward
-- migrations 026-028 because this snapshot is not an executable migration.

-- ── Parent Chunks (large context for LLM) ──────────────────────────────────
CREATE TABLE IF NOT EXISTS document_parent_chunks (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id     UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    text            TEXT NOT NULL,
    char_count      INTEGER GENERATED ALWAYS AS (char_length(text)) STORED,
    page_start      INTEGER,
    page_end        INTEGER,
    ingestion_run_id UUID NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_parent_chunks_org_id ON document_parent_chunks (organization_id);
CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc_id ON document_parent_chunks (document_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_parent_chunks_document_run_index
    ON document_parent_chunks (document_id, ingestion_run_id, chunk_index);
CREATE UNIQUE INDEX IF NOT EXISTS uq_parent_chunks_identity_run
    ON document_parent_chunks (
        id,
        document_id,
        organization_id,
        ingestion_run_id
    );
CREATE INDEX IF NOT EXISTS idx_parent_chunks_document_active_run
    ON document_parent_chunks (document_id, ingestion_run_id);

ALTER TABLE document_parent_chunks
    ADD CONSTRAINT parent_chunks_document_organization_fk
    FOREIGN KEY (document_id, organization_id)
    REFERENCES documents (id, organization_id)
    ON DELETE CASCADE;

-- ── Child Chunks (small vectors for similarity search) ─────────────────────
CREATE TABLE IF NOT EXISTS document_child_chunks (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    parent_id       UUID NOT NULL REFERENCES document_parent_chunks(id) ON DELETE CASCADE,
    document_id     UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    text            TEXT NOT NULL,
    embedding       VECTOR(1024),               -- BAAI/bge-m3 output dimension
    page_start      INTEGER,
    page_end        INTEGER,
    ingestion_run_id UUID NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_child_chunks_org_id ON document_child_chunks (organization_id);
CREATE INDEX IF NOT EXISTS idx_child_chunks_parent_id ON document_child_chunks (parent_id);
CREATE INDEX IF NOT EXISTS idx_child_chunks_doc_id ON document_child_chunks (document_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_child_chunks_parent_run_index
    ON document_child_chunks (parent_id, ingestion_run_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_child_chunks_document_active_run
    ON document_child_chunks (document_id, ingestion_run_id);

ALTER TABLE document_child_chunks
    ADD CONSTRAINT child_chunks_parent_document_run_fk
    FOREIGN KEY (
        parent_id,
        document_id,
        organization_id,
        ingestion_run_id
    )
    REFERENCES document_parent_chunks (
        id,
        document_id,
        organization_id,
        ingestion_run_id
    )
    ON DELETE CASCADE;

CREATE OR REPLACE FUNCTION enforce_current_document_ingestion_run()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM documents AS d
        WHERE d.id = NEW.document_id
          AND d.organization_id = NEW.organization_id
          AND d.status = 'processing'
          AND d.processing_ingestion_run_id = NEW.ingestion_run_id
          AND d.ingestion_lease_expires_at > clock_timestamp()
    ) THEN
        RAISE EXCEPTION
            'chunk write rejected for inactive or expired ingestion run %',
            NEW.ingestion_run_id
            USING ERRCODE = '55000';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER enforce_parent_chunk_ingestion_run
BEFORE INSERT OR UPDATE OF document_id, organization_id, ingestion_run_id
ON document_parent_chunks
FOR EACH ROW
EXECUTE FUNCTION enforce_current_document_ingestion_run();

CREATE TRIGGER enforce_child_chunk_ingestion_run
BEFORE INSERT OR UPDATE OF document_id, organization_id, ingestion_run_id
ON document_child_chunks
FOR EACH ROW
EXECUTE FUNCTION enforce_current_document_ingestion_run();

-- HNSW index for fast approximate cosine similarity search
CREATE INDEX IF NOT EXISTS idx_child_chunks_embedding
    ON document_child_chunks
    USING hnsw (embedding vector_cosine_ops);


-- ============================================================================
-- UNIFIED INBOX ZONE
-- ============================================================================

CREATE TABLE IF NOT EXISTS chat_sessions (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    bot_id          UUID REFERENCES bots(id) ON DELETE SET NULL,
    channel         TEXT NOT NULL DEFAULT 'web'
                    CHECK (channel IN ('web', 'line', 'api')),
    external_user_id  TEXT,                     -- e.g. LINE User ID
    platform_source   TEXT DEFAULT 'web',
    platform_user_id  TEXT,
    status          TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'human_takeover', 'helped', 'resolved')),
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_message_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_org_id ON chat_sessions (organization_id);

CREATE TABLE IF NOT EXISTS chat_messages (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id      UUID NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'admin')),
    content         TEXT NOT NULL,
    metadata        JSONB DEFAULT '{}',         -- sources, confidence, etc.
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id ON chat_messages (session_id);
CREATE INDEX IF NOT EXISTS idx_chat_messages_org_id ON chat_messages (organization_id);


-- ============================================================================
-- RPC FUNCTION: Vector Similarity Search (with Bot Filter)
-- ============================================================================

CREATE OR REPLACE FUNCTION match_child_chunks(
    query_embedding     VECTOR(1024),
    target_org_id       UUID,
    match_count         INTEGER DEFAULT 20,
    target_bot_id       UUID DEFAULT NULL
)
RETURNS TABLE (
    id              UUID,
    parent_id       UUID,
    document_id     UUID,
    document_name   TEXT,
    chunk_index     INTEGER,
    text            TEXT,
    page_start      INTEGER,
    page_end        INTEGER,
    similarity      FLOAT
)
LANGUAGE plpgsql
STABLE
AS $$
BEGIN
    RETURN QUERY
    SELECT
        dcc.id,
        dcc.parent_id,
        dcc.document_id,
        d.name AS document_name,
        dcc.chunk_index,
        dcc.text,
        dcc.page_start,
        dcc.page_end,
        1 - (dcc.embedding <=> query_embedding) AS similarity
    FROM document_child_chunks dcc
    JOIN documents d
        ON d.id = dcc.document_id
        AND d.organization_id = target_org_id
        AND d.status = 'ready'
        AND d.active_ingestion_run_id = dcc.ingestion_run_id
    WHERE dcc.organization_id = target_org_id
      AND dcc.embedding IS NOT NULL
      AND (
          target_bot_id IS NULL
          OR target_bot_id = ANY(d.bot_ids)
      )
    ORDER BY dcc.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;


-- ============================================================================
-- HELPER FUNCTIONS & ROW LEVEL SECURITY (RLS)
-- ============================================================================

-- get_my_role() bypasses RLS to prevent infinite recursion
CREATE OR REPLACE FUNCTION get_my_role()
RETURNS TEXT
LANGUAGE sql
SECURITY DEFINER
AS $$
    SELECT role FROM user_profiles WHERE id = auth.uid();
$$;

ALTER TABLE organizations          ENABLE ROW LEVEL SECURITY;
ALTER TABLE user_profiles          ENABLE ROW LEVEL SECURITY;
ALTER TABLE org_members            ENABLE ROW LEVEL SECURITY;
ALTER TABLE org_invitations        ENABLE ROW LEVEL SECURITY;
ALTER TABLE bots                   ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents              ENABLE ROW LEVEL SECURITY;
ALTER TABLE ingestion_workers      ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_ingestion_attempts ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_parent_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_child_chunks  ENABLE ROW LEVEL SECURITY;
ALTER TABLE chat_sessions          ENABLE ROW LEVEL SECURITY;
ALTER TABLE chat_messages          ENABLE ROW LEVEL SECURITY;

-- Organizations
CREATE POLICY "org_read_own" ON organizations
    FOR SELECT USING (id IN (SELECT organization_id FROM org_members WHERE user_id = auth.uid()));
CREATE POLICY "org_service_role" ON organizations
    FOR ALL USING (auth.role() = 'service_role');

-- User Profiles
CREATE POLICY "Users can read own profile, support/admin read all"
ON user_profiles FOR SELECT
USING (id = auth.uid() OR get_my_role() IN ('support', 'admin'));

CREATE POLICY "Only support/admin can update profiles"
ON user_profiles FOR UPDATE
USING (get_my_role() IN ('support', 'admin'))
WITH CHECK (get_my_role() IN ('support', 'admin'));

CREATE POLICY "Users can insert own profile on signup"
ON user_profiles FOR INSERT
WITH CHECK (id = auth.uid());

-- Org Members
CREATE POLICY "users_see_own_memberships" ON org_members
    FOR SELECT USING (user_id = auth.uid());
CREATE POLICY "members_see_org_peers" ON org_members
    FOR SELECT USING (organization_id IN (SELECT organization_id FROM org_members WHERE user_id = auth.uid()));
CREATE POLICY "service_role_full_access" ON org_members
    FOR ALL USING (auth.role() = 'service_role');

-- Org Invitations
CREATE POLICY "service_role_invitations" ON org_invitations
    FOR ALL USING (auth.role() = 'service_role');

-- Trigger to safely create a profile when a new user signs up in auth.users
CREATE OR REPLACE FUNCTION public.handle_new_user() 
RETURNS trigger AS $$
BEGIN
  INSERT INTO public.user_profiles (id, email, first_name, last_name, role, is_approved)
  VALUES (new.id, new.email, NULL, NULL, 'user', false);
  RETURN new;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- Check if trigger exists before creating it (Postgres doesn't have CREATE TRIGGER IF NOT EXISTS)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = 'on_auth_user_created') THEN
        CREATE TRIGGER on_auth_user_created
        AFTER INSERT ON auth.users
        FOR EACH ROW EXECUTE PROCEDURE public.handle_new_user();
    END IF;
END
$$;
