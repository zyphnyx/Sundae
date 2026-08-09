-- P2: content-free live ingestion progress for the Knowledge Base UI.
-- Run after 024_org_access_groups.sql.

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS processing_detail JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS processing_updated_at TIMESTAMPTZ;

UPDATE documents
SET processing_updated_at = COALESCE(
    processing_finished_at,
    processing_started_at,
    created_at,
    now()
)
WHERE processing_updated_at IS NULL;

ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS documents_processing_detail_object;

ALTER TABLE documents
    ADD CONSTRAINT documents_processing_detail_object
    CHECK (jsonb_typeof(processing_detail) = 'object');

COMMENT ON COLUMN documents.processing_detail IS
    'Content-free parser/embed progress counters safe to expose to tenant users.';
COMMENT ON COLUMN documents.processing_updated_at IS
    'Time of the latest user-visible ingestion progress transition.';
