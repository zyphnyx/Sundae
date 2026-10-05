-- PLAN5 Phase 2B: active-run source-observed document title identity.
-- Run after 028_ingestion_observability.sql.

CREATE TABLE IF NOT EXISTS document_title_identities (
    document_id UUID NOT NULL,
    organization_id UUID NOT NULL,
    ingestion_run_id UUID NOT NULL,
    candidate_order INTEGER NOT NULL CHECK (candidate_order >= 0),
    title TEXT NOT NULL CHECK (length(trim(title)) BETWEEN 3 AND 180),
    normalized_title TEXT NOT NULL CHECK (length(trim(normalized_title)) >= 3),
    identity_kind TEXT NOT NULL CHECK (
        identity_kind IN ('source_title', 'first_page_heading')
    ),
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    source_block_ids TEXT[] NOT NULL DEFAULT '{}',
    extractor_version TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (document_id, ingestion_run_id, candidate_order),
    CONSTRAINT document_title_identities_document_org_fk
        FOREIGN KEY (document_id, organization_id)
        REFERENCES documents (id, organization_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_document_title_identities_active_lookup
    ON document_title_identities (
        organization_id, document_id, ingestion_run_id, candidate_order
    );

ALTER TABLE document_title_identities ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE document_title_identities FROM PUBLIC, anon, authenticated;
GRANT SELECT ON TABLE document_title_identities TO service_role;

-- Queue and claim under one row lock, with a durable source pin for crash recovery.
CREATE OR REPLACE FUNCTION claim_title_identity_backfill(
    p_document_id UUID, p_organization_id UUID, p_expected_active_run_id UUID,
    p_source_sha256 TEXT, p_worker_id UUID, p_lease_seconds INTEGER DEFAULT 300
)
RETURNS TABLE (ingestion_run_id UUID, attempt_count INTEGER)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
BEGIN
    IF p_source_sha256 IS NULL OR p_source_sha256 !~ '^[0-9a-f]{64}$' THEN
        RAISE EXCEPTION 'invalid pinned source hash';
    END IF;
    UPDATE documents AS d SET status = 'pending', processing_stage = 'queued',
        progress_percent = 0, processing_detail = jsonb_build_object('pinned_source_sha256', p_source_sha256)
    WHERE d.id = p_document_id AND d.organization_id = p_organization_id
      AND d.status = 'ready' AND d.active_ingestion_run_id = p_expected_active_run_id;
    IF NOT FOUND THEN RETURN; END IF;
    RETURN QUERY SELECT claimed.ingestion_run_id, claimed.attempt_count
    FROM claim_document_ingestion(p_document_id, p_organization_id, p_worker_id, p_lease_seconds) AS claimed;
    IF NOT FOUND THEN RAISE EXCEPTION 'backfill could not acquire ingestion lease'; END IF;
END;
$$;
REVOKE ALL ON FUNCTION claim_title_identity_backfill(UUID, UUID, UUID, TEXT, UUID, INTEGER)
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION claim_title_identity_backfill(UUID, UUID, UUID, TEXT, UUID, INTEGER) TO service_role;

DROP FUNCTION IF EXISTS complete_document_ingestion(
    UUID, UUID, UUID, UUID, INTEGER, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER
);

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
    p_text_char_count INTEGER DEFAULT NULL,
    p_title_identities JSONB DEFAULT '[]'::JSONB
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
    IF jsonb_typeof(coalesce(p_title_identities, '[]'::JSONB)) <> 'array'
       OR jsonb_array_length(coalesce(p_title_identities, '[]'::JSONB)) > 12 THEN
        RAISE EXCEPTION 'invalid source title identity payload';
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

    IF EXISTS (
        SELECT 1
        FROM jsonb_to_recordset(coalesce(p_title_identities, '[]'::JSONB)) AS item(
            title TEXT,
            normalized_title TEXT,
            identity_kind TEXT,
            page_number INTEGER,
            source_block_ids TEXT[],
            candidate_order INTEGER,
            extractor_version TEXT
        )
        WHERE length(trim(coalesce(item.title, ''))) NOT BETWEEN 3 AND 180
           OR length(trim(coalesce(item.normalized_title, ''))) < 3
           OR item.identity_kind NOT IN ('source_title', 'first_page_heading')
           OR item.page_number IS NULL
           OR item.page_number < 1
           OR (p_page_count IS NOT NULL AND item.page_number > p_page_count)
           OR cardinality(coalesce(item.source_block_ids, '{}')) = 0
           OR item.candidate_order IS NULL
           OR item.candidate_order < 0
           OR length(trim(coalesce(item.extractor_version, ''))) = 0
    ) THEN
        RAISE EXCEPTION 'invalid source title identity item';
    END IF;

    DELETE FROM document_title_identities AS identity
    WHERE identity.document_id = p_document_id
      AND identity.organization_id = p_organization_id
      AND identity.ingestion_run_id = p_ingestion_run_id;

    INSERT INTO document_title_identities (
        document_id,
        organization_id,
        ingestion_run_id,
        candidate_order,
        title,
        normalized_title,
        identity_kind,
        page_number,
        source_block_ids,
        extractor_version
    )
    SELECT
        p_document_id,
        p_organization_id,
        p_ingestion_run_id,
        item.candidate_order,
        trim(item.title),
        trim(item.normalized_title),
        item.identity_kind,
        item.page_number,
        coalesce(item.source_block_ids, '{}'),
        trim(item.extractor_version)
    FROM jsonb_to_recordset(coalesce(p_title_identities, '[]'::JSONB)) AS item(
        title TEXT,
        normalized_title TEXT,
        identity_kind TEXT,
        page_number INTEGER,
        source_block_ids TEXT[],
        candidate_order INTEGER,
        extractor_version TEXT
    );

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

    DELETE FROM document_parent_chunks AS dpc
    WHERE dpc.document_id = p_document_id
      AND dpc.organization_id = p_organization_id
      AND dpc.ingestion_run_id <> p_ingestion_run_id;
    DELETE FROM document_title_identities AS identity
    WHERE identity.document_id = p_document_id
      AND identity.organization_id = p_organization_id
      AND identity.ingestion_run_id <> p_ingestion_run_id;

    RETURN QUERY
    SELECT p_ingestion_run_id, staged_parent_count, staged_child_count;
END;
$$;

REVOKE ALL ON FUNCTION complete_document_ingestion(
    UUID, UUID, UUID, UUID, INTEGER, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER, JSONB
) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION complete_document_ingestion(
    UUID, UUID, UUID, UUID, INTEGER, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER, JSONB
) TO service_role;

COMMENT ON TABLE document_title_identities IS
    'Source-observed title candidates scoped to one document ingestion run; callers expose only the active run.';
COMMENT ON FUNCTION complete_document_ingestion(
    UUID, UUID, UUID, UUID, INTEGER, INTEGER,
    TEXT, TEXT, INTEGER, INTEGER[], INTEGER, JSONB
) IS
    'Atomically validates chunks and title identities, then activates one ingestion run.';
