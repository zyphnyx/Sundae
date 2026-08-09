-- P3 Core: durable FIFO claims and operational worker metadata.
-- Run after 025_processing_observability.sql.

-- Keep documents as the single durable queue. queued_at is reset by upload and
-- manual retry; ingestion_last_heartbeat_at records the actual renewal time.
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS queued_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS ingestion_last_heartbeat_at TIMESTAMPTZ;

UPDATE documents
SET queued_at = COALESCE(processing_started_at, created_at, now())
WHERE queued_at IS NULL;

UPDATE documents
SET ingestion_last_heartbeat_at = COALESCE(
    processing_updated_at,
    processing_started_at
)
WHERE status = 'processing'
  AND ingestion_last_heartbeat_at IS NULL;

ALTER TABLE documents
    ALTER COLUMN queued_at SET DEFAULT now(),
    ALTER COLUMN queued_at SET NOT NULL;

CREATE INDEX IF NOT EXISTS idx_documents_ingestion_claim_fifo
    ON documents (queued_at, created_at, id)
    INCLUDE (status, ingestion_lease_expires_at)
    WHERE status IN ('pending', 'processing')
      AND file_path IS NOT NULL;

COMMENT ON COLUMN documents.queued_at IS
    'Durable FIFO timestamp set on upload and reset on each manual retry.';
COMMENT ON COLUMN documents.ingestion_last_heartbeat_at IS
    'Actual timestamp of the latest successful ingestion lease heartbeat.';

-- Registry rows are operational service data. RLS is deliberately enabled
-- without end-user policies; only the service role receives table privileges.
CREATE TABLE IF NOT EXISTS ingestion_workers (
    worker_id UUID PRIMARY KEY,
    instance_name TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    status TEXT NOT NULL DEFAULT 'starting'
           CHECK (status IN ('starting', 'running', 'stopping', 'stopped')),
    concurrency_limit INTEGER NOT NULL
                      CHECK (concurrency_limit > 0),
    active_jobs INTEGER NOT NULL DEFAULT 0
                CHECK (active_jobs >= 0),
    device TEXT NOT NULL,
    version TEXT,
    build_sha TEXT
);

CREATE INDEX IF NOT EXISTS idx_ingestion_workers_last_seen
    ON ingestion_workers (last_seen_at DESC);

ALTER TABLE ingestion_workers ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE ingestion_workers FROM PUBLIC, anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE ingestion_workers TO service_role;

-- One row represents one claimed run. Rows are finalized in place so the table
-- remains a compact attempt history; no document text or chunk text is stored.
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

ALTER TABLE document_ingestion_attempts ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE document_ingestion_attempts
    FROM PUBLIC, anon, authenticated;
GRANT SELECT, INSERT, UPDATE ON TABLE document_ingestion_attempts TO service_role;

-- Record attempts for both the compatibility exact-claim RPC and claim-next.
-- Completion/failure counts are captured before migration 022 removes staging.
CREATE OR REPLACE FUNCTION record_document_ingestion_attempt_transition()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    parent_total INTEGER;
    child_total INTEGER;
    terminal_outcome TEXT;
BEGIN
    IF OLD.processing_ingestion_run_id IS NOT NULL
       AND (
           NEW.processing_ingestion_run_id IS DISTINCT FROM
               OLD.processing_ingestion_run_id
           OR NEW.status <> 'processing'
       ) THEN
        SELECT count(*)::INTEGER
        INTO parent_total
        FROM document_parent_chunks AS dpc
        WHERE dpc.document_id = OLD.id
          AND dpc.organization_id = OLD.organization_id
          AND dpc.ingestion_run_id = OLD.processing_ingestion_run_id;

        SELECT count(*)::INTEGER
        INTO child_total
        FROM document_child_chunks AS dcc
        WHERE dcc.document_id = OLD.id
          AND dcc.organization_id = OLD.organization_id
          AND dcc.ingestion_run_id = OLD.processing_ingestion_run_id;

        terminal_outcome := CASE
            WHEN NEW.status = 'ready'
             AND NEW.active_ingestion_run_id = OLD.processing_ingestion_run_id
                THEN 'succeeded'
            WHEN NEW.error_code = 'WORKER_CRASH_RETRY_EXHAUSTED'
                THEN 'abandoned'
            WHEN NEW.status = 'error'
                THEN 'failed'
            ELSE 'abandoned'
        END;

        UPDATE document_ingestion_attempts AS dia
        SET finished_at = COALESCE(NEW.processing_finished_at, clock_timestamp()),
            outcome = terminal_outcome,
            error_code = NEW.error_code,
            page_count = NEW.page_count,
            parent_chunk_count = parent_total,
            child_chunk_count = child_total,
            chunk_count = child_total,
            stage_durations = jsonb_build_object(
                'total_seconds',
                greatest(
                    0,
                    extract(epoch FROM (
                        COALESCE(NEW.processing_finished_at, clock_timestamp())
                        - dia.started_at
                    ))
                )
            )
        WHERE dia.ingestion_run_id = OLD.processing_ingestion_run_id
          AND dia.outcome = 'running';
    END IF;

    IF NEW.status = 'processing'
       AND NEW.processing_ingestion_run_id IS NOT NULL
       AND NEW.processing_ingestion_run_id IS DISTINCT FROM
           OLD.processing_ingestion_run_id THEN
        NEW.ingestion_last_heartbeat_at := COALESCE(
            NEW.processing_started_at,
            clock_timestamp()
        );

        INSERT INTO document_ingestion_attempts (
            ingestion_run_id,
            document_id,
            organization_id,
            worker_id,
            attempt_number,
            queued_at,
            started_at,
            device_profile
        )
        VALUES (
            NEW.processing_ingestion_run_id,
            NEW.id,
            NEW.organization_id,
            NEW.ingestion_claim_owner,
            NEW.ingestion_attempt_count,
            NEW.queued_at,
            COALESCE(NEW.processing_started_at, clock_timestamp()),
            (
                SELECT iw.device
                FROM ingestion_workers AS iw
                WHERE iw.worker_id = NEW.ingestion_claim_owner
            )
        )
        ON CONFLICT (ingestion_run_id) DO NOTHING;
    END IF;

    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS record_document_ingestion_attempt
    ON documents;
CREATE TRIGGER record_document_ingestion_attempt
BEFORE UPDATE OF
    status,
    processing_ingestion_run_id,
    active_ingestion_run_id,
    error_code
ON documents
FOR EACH ROW
EXECUTE FUNCTION record_document_ingestion_attempt_transition();

-- Record heartbeat time directly while preserving migration 022's lease/run/
-- worker compare-and-set contract.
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
        ingestion_last_heartbeat_at = heartbeat_time,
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

-- Claim only one FIFO job. Locked rows are skipped so concurrent workers never
-- wait on or receive the same document. The exact-claim RPC remains available
-- for embedded rollback mode and existing callers.
CREATE OR REPLACE FUNCTION claim_next_document_ingestion(
    p_worker_id UUID,
    p_lease_seconds INTEGER DEFAULT 300,
    p_max_crash_attempts INTEGER DEFAULT 3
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
    candidate documents%ROWTYPE;
    claim_time TIMESTAMPTZ;
    stale_run_id UUID;
BEGIN
    IF p_lease_seconds < 30 OR p_lease_seconds > 3600 THEN
        RAISE EXCEPTION 'lease duration must be between 30 and 3600 seconds';
    END IF;
    IF p_max_crash_attempts < 1 OR p_max_crash_attempts > 100 THEN
        RAISE EXCEPTION 'max crash attempts must be between 1 and 100';
    END IF;

    LOOP
        claim_time := clock_timestamp();

        SELECT d.*
        INTO candidate
        FROM documents AS d
        WHERE d.file_path IS NOT NULL
          AND (
              d.status = 'pending'
              OR (
                  d.status = 'processing'
                  AND (
                      d.ingestion_lease_expires_at IS NULL
                      OR d.ingestion_lease_expires_at <= claim_time
                  )
              )
          )
        ORDER BY d.queued_at, d.created_at, d.id
        FOR UPDATE SKIP LOCKED
        LIMIT 1;

        IF NOT FOUND THEN
            RETURN;
        END IF;

        -- A pending row represents a fresh upload/manual retry. Only expired
        -- processing leases consume the crash budget.
        IF candidate.status = 'processing'
           AND candidate.ingestion_attempt_count >= p_max_crash_attempts THEN
            stale_run_id := candidate.processing_ingestion_run_id;

            UPDATE documents AS d
            SET status = 'error',
                processing_stage = 'error',
                error_code = 'WORKER_CRASH_RETRY_EXHAUSTED',
                error_message =
                    'Document ingestion worker exited repeatedly before completing the job.',
                processing_finished_at = claim_time,
                processing_updated_at = claim_time,
                ingestion_claim_owner = NULL,
                ingestion_lease_expires_at = NULL,
                processing_ingestion_run_id = NULL
            WHERE d.id = candidate.id
              AND d.organization_id = candidate.organization_id
              AND d.status = 'processing'
              AND d.processing_ingestion_run_id IS NOT DISTINCT FROM stale_run_id;

            IF stale_run_id IS NOT NULL
               AND stale_run_id IS DISTINCT FROM candidate.active_ingestion_run_id THEN
                DELETE FROM document_parent_chunks AS dpc
                WHERE dpc.document_id = candidate.id
                  AND dpc.organization_id = candidate.organization_id
                  AND dpc.ingestion_run_id = stale_run_id;
            END IF;

            CONTINUE;
        END IF;

        RETURN QUERY
        SELECT claimed.*
        FROM claim_document_ingestion(
            candidate.id,
            candidate.organization_id,
            p_worker_id,
            p_lease_seconds
        ) AS claimed;
        RETURN;
    END LOOP;
END;
$$;

REVOKE ALL ON FUNCTION record_document_ingestion_attempt_transition()
    FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION claim_next_document_ingestion(UUID, INTEGER, INTEGER)
    FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION heartbeat_document_ingestion(
    UUID, UUID, UUID, UUID, TEXT, INTEGER, INTEGER
) FROM PUBLIC, anon, authenticated;

GRANT EXECUTE ON FUNCTION claim_next_document_ingestion(UUID, INTEGER, INTEGER)
    TO service_role;
GRANT EXECUTE ON FUNCTION heartbeat_document_ingestion(
    UUID, UUID, UUID, UUID, TEXT, INTEGER, INTEGER
) TO service_role;

COMMENT ON TABLE ingestion_workers IS
    'Service-role-only registry of standalone document ingestion worker processes.';
COMMENT ON TABLE document_ingestion_attempts IS
    'Content-free operational history with one row per claimed ingestion run.';
COMMENT ON FUNCTION claim_next_document_ingestion(UUID, INTEGER, INTEGER) IS
    'Atomically claims the oldest pending or expired document via SKIP LOCKED and bounds crash recovery.';
