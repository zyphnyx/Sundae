-- P3 Operations PR4: atomic document-ingestion admission and backpressure.
-- Run after 026_external_ingestion_workers.sql.

-- This immutable predicate is the single definition of queue capacity. Ready
-- and error rows do not consume capacity; only durable pending/processing jobs
-- with an original file do.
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

-- All admission paths share one short transaction-level lock. The numeric key
-- is a stable application namespace, not a policy value. The lock is released
-- automatically at transaction end, including on errors.
CREATE OR REPLACE FUNCTION acquire_document_ingestion_admission_lock()
RETURNS VOID
LANGUAGE sql
VOLATILE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
    SELECT pg_advisory_xact_lock(8642110270000004);
$$;

-- Evaluate one prospective queue admission while holding the shared lock.
-- Returned depths are post-admission when admitted and current depths when
-- rejected. Healthy workers are registry rows that have reported running
-- within the configured grace window.
CREATE OR REPLACE FUNCTION evaluate_document_ingestion_admission(
    p_organization_id UUID,
    p_global_soft_limit INTEGER,
    p_global_hard_limit INTEGER,
    p_org_hard_limit INTEGER,
    p_no_worker_grace_seconds INTEGER
)
RETURNS TABLE (
    admitted BOOLEAN,
    reason TEXT,
    global_queue_depth INTEGER,
    organization_queue_depth INTEGER,
    soft_limit_exceeded BOOLEAN,
    healthy_worker_count INTEGER,
    no_healthy_worker BOOLEAN
)
LANGUAGE plpgsql
VOLATILE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    v_global_queue_depth INTEGER;
    v_org_queue_depth INTEGER;
    v_healthy_worker_count INTEGER;
    v_admitted BOOLEAN;
    v_reason TEXT;
BEGIN
    IF p_organization_id IS NULL
       OR p_global_soft_limit < 0
       OR p_global_hard_limit < 1
       OR p_org_hard_limit < 1
       OR p_no_worker_grace_seconds < 1
       OR p_global_soft_limit > p_global_hard_limit THEN
        RAISE EXCEPTION 'invalid document-ingestion admission configuration'
            USING ERRCODE = '22023';
    END IF;

    PERFORM acquire_document_ingestion_admission_lock();

    SELECT count(*)::INTEGER
    INTO v_global_queue_depth
    FROM documents AS d
    WHERE document_counts_toward_ingestion_capacity(d.status, d.file_path);

    SELECT count(*)::INTEGER
    INTO v_org_queue_depth
    FROM documents AS d
    WHERE d.organization_id = p_organization_id
      AND document_counts_toward_ingestion_capacity(d.status, d.file_path);

    SELECT count(*)::INTEGER
    INTO v_healthy_worker_count
    FROM ingestion_workers AS iw
    WHERE iw.status = 'running'
      AND iw.last_seen_at >= clock_timestamp()
          - make_interval(secs => p_no_worker_grace_seconds);

    IF v_global_queue_depth >= p_global_hard_limit THEN
        v_admitted := FALSE;
        v_reason := 'INGESTION_QUEUE_FULL';
    ELSIF v_org_queue_depth >= p_org_hard_limit THEN
        v_admitted := FALSE;
        v_reason := 'INGESTION_ORG_QUEUE_FULL';
    ELSE
        v_admitted := TRUE;
        v_reason := 'ADMITTED';
        v_global_queue_depth := v_global_queue_depth + 1;
        v_org_queue_depth := v_org_queue_depth + 1;
    END IF;

    RETURN QUERY SELECT
        v_admitted,
        v_reason,
        v_global_queue_depth,
        v_org_queue_depth,
        v_admitted AND v_global_queue_depth > p_global_soft_limit,
        v_healthy_worker_count,
        v_healthy_worker_count = 0;
END;
$$;

-- Final upload admission. Capacity decision and durable pending-row insert are
-- one transaction, so concurrent requests cannot consume the same last slot.
CREATE OR REPLACE FUNCTION admit_document_ingestion(
    p_document_id UUID,
    p_organization_id UUID,
    p_bot_ids UUID[],
    p_name TEXT,
    p_file_path TEXT,
    p_file_size_bytes BIGINT,
    p_mime_type TEXT,
    p_uploaded_by UUID,
    p_tags TEXT[],
    p_queued_at TIMESTAMPTZ,
    p_global_soft_limit INTEGER,
    p_global_hard_limit INTEGER,
    p_org_hard_limit INTEGER,
    p_no_worker_grace_seconds INTEGER
)
RETURNS TABLE (
    admitted BOOLEAN,
    reason TEXT,
    global_queue_depth INTEGER,
    organization_queue_depth INTEGER,
    soft_limit_exceeded BOOLEAN,
    healthy_worker_count INTEGER,
    no_healthy_worker BOOLEAN
)
LANGUAGE plpgsql
VOLATILE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    v_decision RECORD;
BEGIN
    SELECT *
    INTO v_decision
    FROM evaluate_document_ingestion_admission(
        p_organization_id,
        p_global_soft_limit,
        p_global_hard_limit,
        p_org_hard_limit,
        p_no_worker_grace_seconds
    );

    IF v_decision.admitted THEN
        INSERT INTO documents (
            id,
            organization_id,
            bot_ids,
            name,
            file_path,
            file_size_bytes,
            mime_type,
            status,
            processing_stage,
            progress_percent,
            processing_detail,
            processing_updated_at,
            queued_at,
            error_code,
            error_message,
            processing_started_at,
            processing_finished_at,
            parser_name,
            parser_version,
            page_count,
            failed_pages,
            text_char_count,
            extraction_profile,
            uploaded_by,
            tags
        ) VALUES (
            p_document_id,
            p_organization_id,
            coalesce(p_bot_ids, '{}'::UUID[]),
            p_name,
            p_file_path,
            p_file_size_bytes,
            p_mime_type,
            'pending',
            'queued',
            0,
            '{}'::JSONB,
            p_queued_at,
            p_queued_at,
            NULL,
            NULL,
            NULL,
            NULL,
            NULL,
            NULL,
            NULL,
            '{}'::INTEGER[],
            NULL,
            '[]'::JSONB,
            p_uploaded_by,
            coalesce(p_tags, '{}'::TEXT[])
        );
    END IF;

    RETURN QUERY SELECT
        v_decision.admitted,
        v_decision.reason,
        v_decision.global_queue_depth,
        v_decision.organization_queue_depth,
        v_decision.soft_limit_exceeded,
        v_decision.healthy_worker_count,
        v_decision.no_healthy_worker;
END;
$$;

-- Manual retry uses the same serialized decision. The document row is locked
-- before inspection and is updated only after admission succeeds, so rejected
-- or concurrent retries leave the original error state intact.
CREATE OR REPLACE FUNCTION retry_document_ingestion_with_admission(
    p_document_id UUID,
    p_organization_id UUID,
    p_queued_at TIMESTAMPTZ,
    p_global_soft_limit INTEGER,
    p_global_hard_limit INTEGER,
    p_org_hard_limit INTEGER,
    p_no_worker_grace_seconds INTEGER
)
RETURNS TABLE (
    admitted BOOLEAN,
    reason TEXT,
    global_queue_depth INTEGER,
    organization_queue_depth INTEGER,
    soft_limit_exceeded BOOLEAN,
    healthy_worker_count INTEGER,
    no_healthy_worker BOOLEAN
)
LANGUAGE plpgsql
VOLATILE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    v_document documents%ROWTYPE;
    v_decision RECORD;
BEGIN
    PERFORM acquire_document_ingestion_admission_lock();

    SELECT d.*
    INTO v_document
    FROM documents AS d
    WHERE d.id = p_document_id
      AND d.organization_id = p_organization_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RETURN QUERY SELECT
            FALSE, 'DOCUMENT_NOT_FOUND'::TEXT, 0, 0, FALSE, 0, TRUE;
        RETURN;
    END IF;

    IF v_document.status <> 'error' THEN
        RETURN QUERY SELECT
            FALSE, 'DOCUMENT_NOT_RETRYABLE'::TEXT, 0, 0, FALSE, 0, TRUE;
        RETURN;
    END IF;

    IF v_document.file_path IS NULL THEN
        RETURN QUERY SELECT
            FALSE, 'ORIGINAL_FILE_UNAVAILABLE'::TEXT, 0, 0, FALSE, 0, TRUE;
        RETURN;
    END IF;

    SELECT *
    INTO v_decision
    FROM evaluate_document_ingestion_admission(
        p_organization_id,
        p_global_soft_limit,
        p_global_hard_limit,
        p_org_hard_limit,
        p_no_worker_grace_seconds
    );

    IF v_decision.admitted THEN
        UPDATE documents AS d
        SET status = 'pending',
            processing_stage = 'queued',
            progress_percent = 0,
            processing_detail = '{}'::JSONB,
            processing_updated_at = p_queued_at,
            queued_at = p_queued_at,
            error_code = NULL,
            error_message = NULL,
            processing_started_at = NULL,
            processing_finished_at = NULL,
            parser_name = NULL,
            parser_version = NULL,
            page_count = NULL,
            failed_pages = '{}'::INTEGER[],
            text_char_count = NULL,
            extraction_profile = '[]'::JSONB,
            ingestion_claim_owner = NULL,
            ingestion_lease_expires_at = NULL,
            ingestion_last_heartbeat_at = NULL,
            processing_ingestion_run_id = NULL,
            ingestion_attempt_count = 0
        WHERE d.id = p_document_id
          AND d.organization_id = p_organization_id
          AND d.status = 'error';
    END IF;

    RETURN QUERY SELECT
        v_decision.admitted,
        v_decision.reason,
        v_decision.global_queue_depth,
        v_decision.organization_queue_depth,
        v_decision.soft_limit_exceeded,
        v_decision.healthy_worker_count,
        v_decision.no_healthy_worker;
END;
$$;

REVOKE ALL ON FUNCTION acquire_document_ingestion_admission_lock()
    FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION evaluate_document_ingestion_admission(
    UUID, INTEGER, INTEGER, INTEGER, INTEGER
) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION admit_document_ingestion(
    UUID, UUID, UUID[], TEXT, TEXT, BIGINT, TEXT, UUID, TEXT[], TIMESTAMPTZ,
    INTEGER, INTEGER, INTEGER, INTEGER
) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION retry_document_ingestion_with_admission(
    UUID, UUID, TIMESTAMPTZ, INTEGER, INTEGER, INTEGER, INTEGER
) FROM PUBLIC, anon, authenticated;

GRANT EXECUTE ON FUNCTION admit_document_ingestion(
    UUID, UUID, UUID[], TEXT, TEXT, BIGINT, TEXT, UUID, TEXT[], TIMESTAMPTZ,
    INTEGER, INTEGER, INTEGER, INTEGER
) TO service_role;
GRANT EXECUTE ON FUNCTION retry_document_ingestion_with_admission(
    UUID, UUID, TIMESTAMPTZ, INTEGER, INTEGER, INTEGER, INTEGER
) TO service_role;

COMMENT ON FUNCTION document_counts_toward_ingestion_capacity(TEXT, TEXT) IS
    'Canonical PR4 capacity predicate: durable pending and processing documents only.';
COMMENT ON FUNCTION admit_document_ingestion(
    UUID, UUID, UUID[], TEXT, TEXT, BIGINT, TEXT, UUID, TEXT[], TIMESTAMPTZ,
    INTEGER, INTEGER, INTEGER, INTEGER
) IS
    'Atomically enforces global/per-org queue capacity and inserts one pending document.';
COMMENT ON FUNCTION retry_document_ingestion_with_admission(
    UUID, UUID, TIMESTAMPTZ, INTEGER, INTEGER, INTEGER, INTEGER
) IS
    'Atomically capacity-controls one error-to-pending manual retry.';
