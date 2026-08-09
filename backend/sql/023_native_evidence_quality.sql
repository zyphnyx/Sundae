-- Persist the page-level extraction decision used to build searchable evidence.
-- Apply after 022_ocr_ingestion_hardening.sql.

BEGIN;

ALTER TABLE public.documents
    ADD COLUMN IF NOT EXISTS extraction_profile JSONB NOT NULL DEFAULT '[]'::jsonb;

ALTER TABLE public.documents
    DROP CONSTRAINT IF EXISTS documents_extraction_profile_array_check;

ALTER TABLE public.documents
    ADD CONSTRAINT documents_extraction_profile_array_check
    CHECK (jsonb_typeof(extraction_profile) = 'array');

COMMENT ON COLUMN public.documents.extraction_profile IS
    'Per-page canonical evidence source and bounded quality score selected during ingestion.';

COMMIT;
