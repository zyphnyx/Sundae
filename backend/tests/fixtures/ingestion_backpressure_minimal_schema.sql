-- Minimal PostgreSQL fixture for executing migration 027 in isolation.
-- It mirrors only the migration-026 document and worker columns PR4 touches.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

DO $$
BEGIN
    CREATE ROLE anon NOLOGIN;
EXCEPTION WHEN duplicate_object THEN NULL;
END;
$$;
DO $$
BEGIN
    CREATE ROLE authenticated NOLOGIN;
EXCEPTION WHEN duplicate_object THEN NULL;
END;
$$;
DO $$
BEGIN
    CREATE ROLE service_role NOLOGIN;
EXCEPTION WHEN duplicate_object THEN NULL;
END;
$$;

CREATE TABLE documents (
    id UUID PRIMARY KEY,
    organization_id UUID NOT NULL,
    bot_ids UUID[] NOT NULL DEFAULT '{}',
    name TEXT NOT NULL,
    file_path TEXT,
    file_size_bytes BIGINT,
    mime_type TEXT,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'ready', 'error')),
    processing_stage TEXT NOT NULL DEFAULT 'queued',
    progress_percent INTEGER NOT NULL DEFAULT 0,
    processing_detail JSONB NOT NULL DEFAULT '{}'::JSONB,
    processing_updated_at TIMESTAMPTZ,
    queued_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    error_code TEXT,
    error_message TEXT,
    processing_started_at TIMESTAMPTZ,
    processing_finished_at TIMESTAMPTZ,
    parser_name TEXT,
    parser_version TEXT,
    page_count INTEGER,
    failed_pages INTEGER[] NOT NULL DEFAULT '{}',
    text_char_count INTEGER,
    extraction_profile JSONB NOT NULL DEFAULT '[]'::JSONB,
    uploaded_by UUID,
    tags TEXT[] NOT NULL DEFAULT '{}',
    ingestion_claim_owner UUID,
    ingestion_lease_expires_at TIMESTAMPTZ,
    ingestion_last_heartbeat_at TIMESTAMPTZ,
    processing_ingestion_run_id UUID,
    ingestion_attempt_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (id, organization_id)
);

CREATE INDEX idx_documents_ingestion_claim_fifo
    ON documents (queued_at, created_at, id)
    INCLUDE (status, ingestion_lease_expires_at)
    WHERE status IN ('pending', 'processing')
      AND file_path IS NOT NULL;

CREATE TABLE ingestion_workers (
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

CREATE INDEX idx_ingestion_workers_last_seen
    ON ingestion_workers (last_seen_at DESC);

CREATE TABLE document_ingestion_attempts (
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
    page_count INTEGER,
    chunk_count INTEGER,
    parent_chunk_count INTEGER,
    child_chunk_count INTEGER,
    stage_durations JSONB NOT NULL DEFAULT '{}'::JSONB,
    FOREIGN KEY (document_id, organization_id)
        REFERENCES documents (id, organization_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_document_ingestion_attempts_recent_outcome
    ON document_ingestion_attempts (outcome, finished_at DESC)
    WHERE finished_at IS NOT NULL;
