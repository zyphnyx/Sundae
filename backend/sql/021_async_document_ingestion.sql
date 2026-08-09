-- ============================================================================
-- 021: Durable progress and recovery metadata for local async ingestion
-- ============================================================================

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS processing_stage TEXT,
    ADD COLUMN IF NOT EXISTS progress_percent INTEGER,
    ADD COLUMN IF NOT EXISTS error_code TEXT,
    ADD COLUMN IF NOT EXISTS error_message TEXT,
    ADD COLUMN IF NOT EXISTS processing_started_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS processing_finished_at TIMESTAMPTZ;

-- Backfill existing rows before making the two state fields non-null.
UPDATE documents
SET processing_stage = CASE status
        WHEN 'ready' THEN 'ready'
        WHEN 'error' THEN 'error'
        WHEN 'processing' THEN 'processing'
        ELSE 'queued'
    END
WHERE processing_stage IS NULL;

UPDATE documents
SET progress_percent = CASE WHEN status = 'ready' THEN 100 ELSE 0 END
WHERE progress_percent IS NULL;

ALTER TABLE documents
    ALTER COLUMN processing_stage SET DEFAULT 'queued',
    ALTER COLUMN processing_stage SET NOT NULL,
    ALTER COLUMN progress_percent SET DEFAULT 0,
    ALTER COLUMN progress_percent SET NOT NULL;

ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS documents_progress_percent_check;
ALTER TABLE documents
    ADD CONSTRAINT documents_progress_percent_check
    CHECK (progress_percent BETWEEN 0 AND 100);

-- Startup recovery only scans unfinished rows that have a durable original.
CREATE INDEX IF NOT EXISTS idx_documents_unfinished_ingestion
    ON documents (status, created_at)
    WHERE status IN ('pending', 'processing') AND file_path IS NOT NULL;
