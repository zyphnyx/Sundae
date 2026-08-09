-- ============================================================================
-- 022: OCR ingestion leases, staged chunk runs, and atomic activation
-- ============================================================================
--
-- Contract:
--   1. A worker must claim a document and keep the returned ingestion_run_id.
--   2. Every parent/child row written by that worker carries ingestion_run_id.
--   3. Progress/lease updates, completion, and failure are compare-and-set RPCs
--      scoped by document, organization, worker, and ingestion run.
--   4. Retrieval sees only rows from documents.active_ingestion_run_id after
--      complete_document_ingestion atomically publishes the staged run.

-- Fresh Supabase installs need the private original-document bucket before an
-- upload can create its durable job row. Plain PostgreSQL validation databases
-- do not have the storage extension, so guard the idempotent provisioning.
DO $$
BEGIN
    IF to_regclass('storage.buckets') IS NOT NULL THEN
        INSERT INTO storage.buckets (
            id,
            name,
            public,
            file_size_limit,
            allowed_mime_types
        )
        VALUES (
            'documents',
            'documents',
            FALSE,
            52428800,
            ARRAY[
                'application/pdf',
                'image/png',
                'image/jpeg',
                'image/webp'
            ]::TEXT[]
        )
        ON CONFLICT (id) DO UPDATE
        SET public = EXCLUDED.public,
            file_size_limit = EXCLUDED.file_size_limit,
            allowed_mime_types = EXCLUDED.allowed_mime_types;
    END IF;
END;
$$;

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS ingestion_claim_owner UUID,
    ADD COLUMN IF NOT EXISTS ingestion_lease_expires_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS ingestion_attempt_count INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS processing_ingestion_run_id UUID,
    ADD COLUMN IF NOT EXISTS active_ingestion_run_id UUID,
    ADD COLUMN IF NOT EXISTS parser_name TEXT,
    ADD COLUMN IF NOT EXISTS parser_version TEXT,
    ADD COLUMN IF NOT EXISTS page_count INTEGER,
    ADD COLUMN IF NOT EXISTS failed_pages INTEGER[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS text_char_count INTEGER;

ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS documents_ingestion_attempt_count_check;
ALTER TABLE documents
    ADD CONSTRAINT documents_ingestion_attempt_count_check
    CHECK (ingestion_attempt_count >= 0);

ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS documents_page_count_check;
ALTER TABLE documents
    ADD CONSTRAINT documents_page_count_check
    CHECK (page_count IS NULL OR page_count > 0);

ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS documents_text_char_count_check;
ALTER TABLE documents
    ADD CONSTRAINT documents_text_char_count_check
    CHECK (text_char_count IS NULL OR text_char_count >= 0);

COMMENT ON COLUMN documents.ingestion_attempt_count IS
    'Durable database counter; the document status API exposes this as ingestion_attempt.';

ALTER TABLE document_parent_chunks
    ADD COLUMN IF NOT EXISTS ingestion_run_id UUID;
ALTER TABLE document_child_chunks
    ADD COLUMN IF NOT EXISTS ingestion_run_id UUID;

-- Give each legacy document with chunks one active run, then attach all of its
-- existing chunks to that run. Ready-only retrieval below preserves the old
-- behaviour while introducing an explicit publication pointer.
UPDATE documents AS d
SET active_ingestion_run_id = gen_random_uuid()
WHERE d.active_ingestion_run_id IS NULL
  AND (
      EXISTS (
          SELECT 1
          FROM document_parent_chunks AS dpc
          WHERE dpc.document_id = d.id
      )
      OR EXISTS (
          SELECT 1
          FROM document_child_chunks AS dcc
          WHERE dcc.document_id = d.id
      )
  );

UPDATE document_parent_chunks AS dpc
SET ingestion_run_id = d.active_ingestion_run_id
FROM documents AS d
WHERE d.id = dpc.document_id
  AND dpc.ingestion_run_id IS NULL;

UPDATE document_child_chunks AS dcc
SET ingestion_run_id = d.active_ingestion_run_id
FROM documents AS d
WHERE d.id = dcc.document_id
  AND dcc.ingestion_run_id IS NULL;

ALTER TABLE document_parent_chunks
    ALTER COLUMN ingestion_run_id SET NOT NULL;
ALTER TABLE document_child_chunks
    ALTER COLUMN ingestion_run_id SET NOT NULL;

-- Refuse to hide pre-existing corruption. Duplicate logical chunk positions
-- must be resolved deliberately before this migration can establish the
-- idempotency keys used by batched upserts.
DO $$
DECLARE
    duplicate_document_id UUID;
    duplicate_run_id UUID;
    duplicate_chunk_index INTEGER;
BEGIN
    SELECT dpc.document_id, dpc.ingestion_run_id, dpc.chunk_index
    INTO duplicate_document_id, duplicate_run_id, duplicate_chunk_index
    FROM document_parent_chunks AS dpc
    GROUP BY dpc.document_id, dpc.ingestion_run_id, dpc.chunk_index
    HAVING count(*) > 1
    LIMIT 1;

    IF FOUND THEN
        RAISE EXCEPTION
            'duplicate parent chunk position for document %, run %, index %',
            duplicate_document_id,
            duplicate_run_id,
            duplicate_chunk_index
            USING HINT = 'Resolve duplicate legacy chunks before applying migration 022.';
    END IF;
END;
$$;

DO $$
DECLARE
    duplicate_parent_id UUID;
    duplicate_run_id UUID;
    duplicate_chunk_index INTEGER;
BEGIN
    SELECT dcc.parent_id, dcc.ingestion_run_id, dcc.chunk_index
    INTO duplicate_parent_id, duplicate_run_id, duplicate_chunk_index
    FROM document_child_chunks AS dcc
    GROUP BY dcc.parent_id, dcc.ingestion_run_id, dcc.chunk_index
    HAVING count(*) > 1
    LIMIT 1;

    IF FOUND THEN
        RAISE EXCEPTION
            'duplicate child chunk position for parent %, run %, index %',
            duplicate_parent_id,
            duplicate_run_id,
            duplicate_chunk_index
            USING HINT = 'Resolve duplicate legacy chunks before applying migration 022.';
    END IF;
END;
$$;

CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_id_organization
    ON documents (id, organization_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_parent_chunks_document_run_index
    ON document_parent_chunks (document_id, ingestion_run_id, chunk_index);
CREATE UNIQUE INDEX IF NOT EXISTS uq_parent_chunks_identity_run
    ON document_parent_chunks (
        id,
        document_id,
        organization_id,
        ingestion_run_id
    );
CREATE UNIQUE INDEX IF NOT EXISTS uq_child_chunks_parent_run_index
    ON document_child_chunks (parent_id, ingestion_run_id, chunk_index);

-- These composite keys prevent service-role writes from mixing tenants,
-- documents, parents, or ingestion runs even though service_role bypasses RLS.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'parent_chunks_document_organization_fk'
          AND conrelid = 'document_parent_chunks'::regclass
    ) THEN
        ALTER TABLE document_parent_chunks
            ADD CONSTRAINT parent_chunks_document_organization_fk
            FOREIGN KEY (document_id, organization_id)
            REFERENCES documents (id, organization_id)
            ON DELETE CASCADE
            NOT VALID;
    END IF;
END;
$$;

ALTER TABLE document_parent_chunks
    VALIDATE CONSTRAINT parent_chunks_document_organization_fk;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'child_chunks_parent_document_run_fk'
          AND conrelid = 'document_child_chunks'::regclass
    ) THEN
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
            ON DELETE CASCADE
            NOT VALID;
    END IF;
END;
$$;

ALTER TABLE document_child_chunks
    VALIDATE CONSTRAINT child_chunks_parent_document_run_fk;

DROP INDEX IF EXISTS idx_documents_unfinished_ingestion;
CREATE INDEX idx_documents_unfinished_ingestion
    ON documents (status, ingestion_lease_expires_at, created_at)
    WHERE status IN ('pending', 'processing') AND file_path IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_parent_chunks_document_active_run
    ON document_parent_chunks (document_id, ingestion_run_id);
CREATE INDEX IF NOT EXISTS idx_child_chunks_document_active_run
    ON document_child_chunks (document_id, ingestion_run_id);

-- Keep this migration deployable even when an older installation missed the
-- separately-numbered hybrid-retrieval migration. The function recreated
-- below calls word_similarity(), which is provided by pg_trgm.
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE INDEX IF NOT EXISTS idx_child_chunks_text_fts
    ON document_child_chunks
    USING gin (to_tsvector('simple', coalesce(text, '')));

CREATE INDEX IF NOT EXISTS idx_child_chunks_text_trgm
    ON document_child_chunks
    USING gin (text gin_trgm_ops);

-- Service-role access bypasses RLS, so enforce the staging lease at the table
-- boundary as well as in application code. This prevents a timed-out worker
-- from recreating its stale run after a replacement claim cleaned it up.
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

DROP TRIGGER IF EXISTS enforce_parent_chunk_ingestion_run
    ON document_parent_chunks;
CREATE TRIGGER enforce_parent_chunk_ingestion_run
BEFORE INSERT OR UPDATE OF document_id, organization_id, ingestion_run_id
ON document_parent_chunks
FOR EACH ROW
EXECUTE FUNCTION enforce_current_document_ingestion_run();

DROP TRIGGER IF EXISTS enforce_child_chunk_ingestion_run
    ON document_child_chunks;
CREATE TRIGGER enforce_child_chunk_ingestion_run
BEFORE INSERT OR UPDATE OF document_id, organization_id, ingestion_run_id
ON document_child_chunks
FOR EACH ROW
EXECUTE FUNCTION enforce_current_document_ingestion_run();

-- Atomically claim one known durable job. An empty result means the document is
-- absent, has no stored original, is not claimable, or has a live lease.
CREATE OR REPLACE FUNCTION claim_document_ingestion(
    p_document_id UUID,
    p_organization_id UUID,
    p_worker_id UUID,
    p_lease_seconds INTEGER DEFAULT 300
)
RETURNS TABLE (
    document_id UUID,
    organization_id UUID,
    document_name TEXT,
    file_path TEXT,
    mime_type TEXT,
    ingestion_run_id UUID,
    attempt_count INTEGER,
    lease_expires_at TIMESTAMPTZ
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    claimed_document documents%ROWTYPE;
    claim_time TIMESTAMPTZ := clock_timestamp();
    new_run_id UUID := gen_random_uuid();
    stale_run_id UUID;
BEGIN
    IF p_lease_seconds < 30 OR p_lease_seconds > 3600 THEN
        RAISE EXCEPTION 'lease duration must be between 30 and 3600 seconds';
    END IF;

    SELECT d.*
    INTO claimed_document
    FROM documents AS d
    WHERE d.id = p_document_id
      AND d.organization_id = p_organization_id
    FOR UPDATE;

    IF NOT FOUND
       OR claimed_document.file_path IS NULL
       OR NOT (
           claimed_document.status = 'pending'
           OR (
               claimed_document.status = 'processing'
               AND (
                   claimed_document.ingestion_lease_expires_at IS NULL
                   OR claimed_document.ingestion_lease_expires_at <= claim_time
               )
           )
       ) THEN
        RETURN;
    END IF;

    stale_run_id := claimed_document.processing_ingestion_run_id;

    UPDATE documents AS d
    SET status = 'processing',
        processing_stage = 'claimed',
        progress_percent = 0,
        error_code = NULL,
        error_message = NULL,
        processing_started_at = claim_time,
        processing_finished_at = NULL,
        ingestion_claim_owner = p_worker_id,
        ingestion_lease_expires_at =
            claim_time + make_interval(secs => p_lease_seconds),
        ingestion_attempt_count = d.ingestion_attempt_count + 1,
        processing_ingestion_run_id = new_run_id
    WHERE d.id = p_document_id
      AND d.organization_id = p_organization_id;

    -- A crashed worker's unpublished rows are never active and can be removed
    -- safely when its expired lease is replaced.
    IF stale_run_id IS NOT NULL
       AND stale_run_id IS DISTINCT FROM claimed_document.active_ingestion_run_id THEN
        DELETE FROM document_parent_chunks AS dpc
        WHERE dpc.document_id = p_document_id
          AND dpc.organization_id = p_organization_id
          AND dpc.ingestion_run_id = stale_run_id;
    END IF;

    RETURN QUERY
    SELECT
        d.id,
        d.organization_id,
        d.name,
        d.file_path,
        d.mime_type,
        d.processing_ingestion_run_id,
        d.ingestion_attempt_count,
        d.ingestion_lease_expires_at
    FROM documents AS d
    WHERE d.id = p_document_id
      AND d.organization_id = p_organization_id;
END;
$$;

-- Renew the lease and optionally publish an intermediate stage/progress value.
-- An empty result means this worker/run no longer owns the job.
CREATE OR REPLACE FUNCTION heartbeat_document_ingestion(
    p_document_id UUID,
    p_organization_id UUID,
    p_ingestion_run_id UUID,
    p_worker_id UUID,
    p_processing_stage TEXT DEFAULT NULL,
    p_progress_percent INTEGER DEFAULT NULL,
    p_lease_seconds INTEGER DEFAULT 300
)
RETURNS TABLE (
    lease_expires_at TIMESTAMPTZ,
    processing_stage TEXT,
    progress_percent INTEGER
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    heartbeat_time TIMESTAMPTZ := clock_timestamp();
BEGIN
    IF p_lease_seconds < 30 OR p_lease_seconds > 3600 THEN
        RAISE EXCEPTION 'lease duration must be between 30 and 3600 seconds';
    END IF;
    IF p_progress_percent IS NOT NULL
       AND (p_progress_percent < 0 OR p_progress_percent > 99) THEN
        RAISE EXCEPTION 'in-progress percentage must be between 0 and 99';
    END IF;
    IF p_processing_stage IS NOT NULL
       AND length(trim(p_processing_stage)) = 0 THEN
        RAISE EXCEPTION 'processing stage cannot be blank';
    END IF;

    RETURN QUERY
    UPDATE documents AS d
    SET ingestion_lease_expires_at =
            heartbeat_time + make_interval(secs => p_lease_seconds),
        processing_stage = coalesce(p_processing_stage, d.processing_stage),
        progress_percent = coalesce(p_progress_percent, d.progress_percent)
    WHERE d.id = p_document_id
      AND d.organization_id = p_organization_id
      AND d.status = 'processing'
      AND d.processing_ingestion_run_id = p_ingestion_run_id
      AND d.ingestion_claim_owner = p_worker_id
      AND d.ingestion_lease_expires_at > heartbeat_time
    RETURNING
        d.ingestion_lease_expires_at,
        d.processing_stage,
        d.progress_percent;
END;
$$;

-- Verify the staged row counts, publish the run, and remove every older run in
-- one transaction. An empty result means ownership was lost before completion.
CREATE OR REPLACE FUNCTION complete_document_ingestion(
    p_document_id UUID,
    p_organization_id UUID,
    p_ingestion_run_id UUID,
    p_worker_id UUID,
    p_expected_parent_count INTEGER,
    p_expected_child_count INTEGER,
    p_parser_name TEXT DEFAULT NULL,
    p_parser_version TEXT DEFAULT NULL,
    p_page_count INTEGER DEFAULT NULL,
    p_failed_pages INTEGER[] DEFAULT '{}',
    p_text_char_count INTEGER DEFAULT NULL
)
RETURNS TABLE (
    active_ingestion_run_id UUID,
    parent_count INTEGER,
    child_count INTEGER
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    claimed_document documents%ROWTYPE;
    staged_parent_count INTEGER;
    staged_child_count INTEGER;
    normalized_failed_pages INTEGER[];
BEGIN
    IF p_expected_parent_count <= 0 OR p_expected_child_count <= 0 THEN
        RAISE EXCEPTION 'completed ingestion must contain parent and child chunks';
    END IF;
    IF p_page_count IS NOT NULL AND p_page_count <= 0 THEN
        RAISE EXCEPTION 'page count must be positive';
    END IF;
    IF p_text_char_count IS NOT NULL AND p_text_char_count < 0 THEN
        RAISE EXCEPTION 'text character count cannot be negative';
    END IF;

    SELECT coalesce(array_agg(page_number ORDER BY page_number), '{}')
    INTO normalized_failed_pages
    FROM (
        SELECT DISTINCT unnest(coalesce(p_failed_pages, '{}')) AS page_number
    ) AS failed;

    IF EXISTS (
        SELECT 1
        FROM unnest(normalized_failed_pages) AS failed_page
        WHERE failed_page < 1
           OR (p_page_count IS NOT NULL AND failed_page > p_page_count)
    ) THEN
        RAISE EXCEPTION 'failed page numbers must be within the document page range';
    END IF;
    IF cardinality(normalized_failed_pages) > 0 THEN
        RAISE EXCEPTION 'cannot publish an ingestion run with failed pages';
    END IF;

    SELECT d.*
    INTO claimed_document
    FROM documents AS d
    WHERE d.id = p_document_id
      AND d.organization_id = p_organization_id
    FOR UPDATE;

    IF NOT FOUND
       OR claimed_document.status <> 'processing'
       OR claimed_document.processing_ingestion_run_id IS DISTINCT FROM p_ingestion_run_id
       OR claimed_document.ingestion_claim_owner IS DISTINCT FROM p_worker_id
       OR claimed_document.ingestion_lease_expires_at IS NULL
       OR claimed_document.ingestion_lease_expires_at <= clock_timestamp() THEN
        RETURN;
    END IF;

    SELECT count(*)::INTEGER
    INTO staged_parent_count
    FROM document_parent_chunks AS dpc
    WHERE dpc.document_id = p_document_id
      AND dpc.organization_id = p_organization_id
      AND dpc.ingestion_run_id = p_ingestion_run_id;

    SELECT count(*)::INTEGER
    INTO staged_child_count
    FROM document_child_chunks AS dcc
    WHERE dcc.document_id = p_document_id
      AND dcc.organization_id = p_organization_id
      AND dcc.ingestion_run_id = p_ingestion_run_id;

    IF staged_parent_count <> p_expected_parent_count
       OR staged_child_count <> p_expected_child_count THEN
        RAISE EXCEPTION
            'staged chunk count mismatch (parents %/%, children %/%)',
            staged_parent_count,
            p_expected_parent_count,
            staged_child_count,
            p_expected_child_count;
    END IF;

    UPDATE documents AS d
    SET status = 'ready',
        processing_stage = 'ready',
        progress_percent = 100,
        error_code = NULL,
        error_message = NULL,
        processing_finished_at = clock_timestamp(),
        ingestion_claim_owner = NULL,
        ingestion_lease_expires_at = NULL,
        processing_ingestion_run_id = NULL,
        active_ingestion_run_id = p_ingestion_run_id,
        parser_name = nullif(trim(p_parser_name), ''),
        parser_version = nullif(trim(p_parser_version), ''),
        page_count = p_page_count,
        failed_pages = normalized_failed_pages,
        text_char_count = p_text_char_count
    WHERE d.id = p_document_id
      AND d.organization_id = p_organization_id;

    -- Parent deletion cascades to children through both the legacy parent_id FK
    -- and the composite parent/document/run FK above.
    DELETE FROM document_parent_chunks AS dpc
    WHERE dpc.document_id = p_document_id
      AND dpc.organization_id = p_organization_id
      AND dpc.ingestion_run_id <> p_ingestion_run_id;

    RETURN QUERY
    SELECT p_ingestion_run_id, staged_parent_count, staged_child_count;
END;
$$;

-- Persist a safe application-level failure only while the caller still owns
-- the run, then remove that run's unpublished chunks. False means ownership was
-- already lost and the caller must not overwrite the newer worker's state.
CREATE OR REPLACE FUNCTION fail_document_ingestion(
    p_document_id UUID,
    p_organization_id UUID,
    p_ingestion_run_id UUID,
    p_worker_id UUID,
    p_error_code TEXT,
    p_error_message TEXT,
    p_progress_percent INTEGER DEFAULT NULL,
    p_parser_name TEXT DEFAULT NULL,
    p_parser_version TEXT DEFAULT NULL,
    p_page_count INTEGER DEFAULT NULL,
    p_failed_pages INTEGER[] DEFAULT '{}',
    p_text_char_count INTEGER DEFAULT NULL
)
RETURNS BOOLEAN
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    failed_document_id UUID;
    normalized_failed_pages INTEGER[];
BEGIN
    IF p_error_code IS NULL OR length(trim(p_error_code)) = 0 THEN
        RAISE EXCEPTION 'error code cannot be blank';
    END IF;
    IF p_error_message IS NULL OR length(trim(p_error_message)) = 0 THEN
        RAISE EXCEPTION 'error message cannot be blank';
    END IF;
    IF p_progress_percent IS NOT NULL
       AND (p_progress_percent < 0 OR p_progress_percent > 99) THEN
        RAISE EXCEPTION 'failed ingestion percentage must be between 0 and 99';
    END IF;
    IF p_page_count IS NOT NULL AND p_page_count <= 0 THEN
        RAISE EXCEPTION 'page count must be positive';
    END IF;
    IF p_text_char_count IS NOT NULL AND p_text_char_count < 0 THEN
        RAISE EXCEPTION 'text character count cannot be negative';
    END IF;

    SELECT coalesce(array_agg(page_number ORDER BY page_number), '{}')
    INTO normalized_failed_pages
    FROM (
        SELECT DISTINCT unnest(coalesce(p_failed_pages, '{}')) AS page_number
    ) AS failed;

    IF EXISTS (
        SELECT 1
        FROM unnest(normalized_failed_pages) AS failed_page
        WHERE failed_page < 1
           OR (p_page_count IS NOT NULL AND failed_page > p_page_count)
    ) THEN
        RAISE EXCEPTION 'failed page numbers must be within the document page range';
    END IF;

    UPDATE documents AS d
    SET status = 'error',
        processing_stage = 'error',
        progress_percent = coalesce(p_progress_percent, d.progress_percent),
        error_code = trim(p_error_code),
        error_message = trim(p_error_message),
        processing_finished_at = clock_timestamp(),
        ingestion_claim_owner = NULL,
        ingestion_lease_expires_at = NULL,
        processing_ingestion_run_id = NULL,
        parser_name = coalesce(nullif(trim(p_parser_name), ''), d.parser_name),
        parser_version = coalesce(nullif(trim(p_parser_version), ''), d.parser_version),
        page_count = coalesce(p_page_count, d.page_count),
        failed_pages = normalized_failed_pages,
        text_char_count = coalesce(p_text_char_count, d.text_char_count)
    WHERE d.id = p_document_id
      AND d.organization_id = p_organization_id
      AND d.status = 'processing'
      AND d.processing_ingestion_run_id = p_ingestion_run_id
      AND d.ingestion_claim_owner = p_worker_id
      AND d.ingestion_lease_expires_at > clock_timestamp()
    RETURNING d.id INTO failed_document_id;

    IF failed_document_id IS NULL THEN
        RETURN FALSE;
    END IF;

    DELETE FROM document_parent_chunks AS dpc
    WHERE dpc.document_id = p_document_id
      AND dpc.organization_id = p_organization_id
      AND dpc.ingestion_run_id = p_ingestion_run_id
      AND p_ingestion_run_id IS DISTINCT FROM (
          SELECT d.active_ingestion_run_id
          FROM documents AS d
          WHERE d.id = p_document_id
            AND d.organization_id = p_organization_id
      );

    RETURN TRUE;
END;
$$;

-- Dense retrieval: only the currently published run of ready documents.
CREATE OR REPLACE FUNCTION match_child_chunks(
    query_embedding VECTOR(1024),
    target_org_id UUID,
    match_count INTEGER DEFAULT 20,
    target_bot_id UUID DEFAULT NULL
)
RETURNS TABLE (
    id UUID,
    parent_id UUID,
    document_id UUID,
    document_name TEXT,
    chunk_index INTEGER,
    text TEXT,
    page_start INTEGER,
    page_end INTEGER,
    similarity FLOAT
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
    FROM document_child_chunks AS dcc
    JOIN documents AS d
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
    LIMIT greatest(match_count, 0);
END;
$$;

-- Hybrid retrieval has the same publication gate as dense retrieval.
CREATE OR REPLACE FUNCTION match_child_chunks_hybrid(
    query_embedding VECTOR(1024),
    query_text TEXT,
    target_org_id UUID,
    match_count INTEGER DEFAULT 20,
    target_bot_id UUID DEFAULT NULL
)
RETURNS TABLE (
    id UUID,
    parent_id UUID,
    document_id UUID,
    document_name TEXT,
    chunk_index INTEGER,
    text TEXT,
    page_start INTEGER,
    page_end INTEGER,
    similarity FLOAT,
    vector_similarity FLOAT,
    lexical_score FLOAT,
    hybrid_score FLOAT,
    retrieval_source TEXT
)
LANGUAGE plpgsql
STABLE
AS $$
DECLARE
    ts_query TSQUERY;
BEGIN
    ts_query := websearch_to_tsquery('simple', coalesce(query_text, ''));

    RETURN QUERY
    WITH base AS (
        SELECT
            dcc.id,
            dcc.parent_id,
            dcc.document_id,
            d.name AS document_name,
            dcc.chunk_index,
            dcc.text,
            dcc.page_start,
            dcc.page_end,
            dcc.embedding,
            to_tsvector('simple', coalesce(dcc.text, '')) AS text_vector
        FROM document_child_chunks AS dcc
        JOIN documents AS d
          ON d.id = dcc.document_id
         AND d.organization_id = target_org_id
         AND d.status = 'ready'
         AND d.active_ingestion_run_id = dcc.ingestion_run_id
        WHERE dcc.organization_id = target_org_id
          AND (
              target_bot_id IS NULL
              OR target_bot_id = ANY(d.bot_ids)
          )
    ),
    dense AS (
        SELECT
            b.id,
            1 - (b.embedding <=> query_embedding) AS vector_similarity
        FROM base AS b
        WHERE b.embedding IS NOT NULL
        ORDER BY b.embedding <=> query_embedding
        LIMIT greatest(match_count, 0)
    ),
    lexical AS (
        SELECT
            b.id,
            greatest(
                least(ts_rank_cd(b.text_vector, ts_query, 32) * 4.0, 1.0),
                word_similarity(query_text, b.text)
            ) AS lexical_score
        FROM base AS b
        WHERE query_text IS NOT NULL
          AND length(trim(query_text)) > 0
          AND (
              b.text_vector @@ ts_query
              OR word_similarity(query_text, b.text) > 0.25
          )
        ORDER BY lexical_score DESC
        LIMIT greatest(match_count, 0)
    ),
    merged AS (
        SELECT
            b.id,
            b.parent_id,
            b.document_id,
            b.document_name,
            b.chunk_index,
            b.text,
            b.page_start,
            b.page_end,
            coalesce(dense.vector_similarity, 0.0)::FLOAT AS vector_similarity,
            coalesce(lexical.lexical_score, 0.0)::FLOAT AS lexical_score
        FROM base AS b
        LEFT JOIN dense ON dense.id = b.id
        LEFT JOIN lexical ON lexical.id = b.id
        WHERE dense.id IS NOT NULL OR lexical.id IS NOT NULL
    ),
    scored AS (
        SELECT
            merged.*,
            (
                0.65 * merged.vector_similarity
                + 0.35 * merged.lexical_score
            )::FLOAT AS hybrid_score,
            CASE
                WHEN merged.vector_similarity > 0
                     AND merged.lexical_score > 0 THEN 'hybrid'
                WHEN merged.lexical_score > 0 THEN 'lexical'
                ELSE 'dense'
            END AS retrieval_source
        FROM merged
    )
    SELECT
        scored.id,
        scored.parent_id,
        scored.document_id,
        scored.document_name,
        scored.chunk_index,
        scored.text,
        scored.page_start,
        scored.page_end,
        scored.hybrid_score AS similarity,
        scored.vector_similarity,
        scored.lexical_score,
        scored.hybrid_score,
        scored.retrieval_source
    FROM scored
    ORDER BY scored.hybrid_score DESC
    LIMIT greatest(match_count, 0);
END;
$$;

REVOKE ALL ON FUNCTION claim_document_ingestion(UUID, UUID, UUID, INTEGER)
    FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION enforce_current_document_ingestion_run()
    FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION heartbeat_document_ingestion(
    UUID, UUID, UUID, UUID, TEXT, INTEGER, INTEGER
) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION complete_document_ingestion(
    UUID, UUID, UUID, UUID, INTEGER, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER
) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION fail_document_ingestion(
    UUID, UUID, UUID, UUID, TEXT, TEXT, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER
) FROM PUBLIC, anon, authenticated;

GRANT EXECUTE ON FUNCTION claim_document_ingestion(UUID, UUID, UUID, INTEGER)
    TO service_role;
GRANT EXECUTE ON FUNCTION heartbeat_document_ingestion(
    UUID, UUID, UUID, UUID, TEXT, INTEGER, INTEGER
) TO service_role;
GRANT EXECUTE ON FUNCTION complete_document_ingestion(
    UUID, UUID, UUID, UUID, INTEGER, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER
) TO service_role;
GRANT EXECUTE ON FUNCTION fail_document_ingestion(
    UUID, UUID, UUID, UUID, TEXT, TEXT, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER
) TO service_role;

COMMENT ON FUNCTION claim_document_ingestion(UUID, UUID, UUID, INTEGER) IS
    'CAS claim for one pending or lease-expired OCR ingestion job; returns the staging run id.';
COMMENT ON FUNCTION heartbeat_document_ingestion(
    UUID, UUID, UUID, UUID, TEXT, INTEGER, INTEGER
) IS
    'CAS lease renewal and optional progress update for the current OCR ingestion owner.';
COMMENT ON FUNCTION complete_document_ingestion(
    UUID, UUID, UUID, UUID, INTEGER, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER
) IS
    'Atomically validates and activates a staged OCR chunk run.';
COMMENT ON FUNCTION fail_document_ingestion(
    UUID, UUID, UUID, UUID, TEXT, TEXT, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER
) IS
    'CAS failure transition that removes only the caller run staging rows.';
