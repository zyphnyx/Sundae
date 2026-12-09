-- 20261106_0006_revision_retention_and_rollback.sql
-- Revision retention, atomic rollback pointer switch, and candidate scope restriction.

-- 1. Redefine complete_document_ingestion without destructive deletion of prior revisions.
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

    -- Non-destructive revision retention: Prior revision chunks and title identities
    -- are retained so rollback to a previously completed revision remains possible.
    -- (Destructive DELETE statements removed).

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


-- 2. Atomic Rollback RPC with readiness verification and concurrency guards.
CREATE OR REPLACE FUNCTION rollback_document_ingestion_revision(
    p_document_id UUID,
    p_organization_id UUID,
    p_target_run_id UUID,
    p_expected_active_run_id UUID
)
RETURNS TABLE (
    document_id UUID,
    active_ingestion_run_id UUID,
    parent_count INTEGER,
    child_count INTEGER
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    doc documents%ROWTYPE;
    target_parent_count INTEGER;
    target_child_count INTEGER;
BEGIN
    SELECT * INTO doc
    FROM documents
    WHERE id = p_document_id AND organization_id = p_organization_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'document not found';
    END IF;

    IF doc.active_ingestion_run_id IS DISTINCT FROM p_expected_active_run_id THEN
        RAISE EXCEPTION 'active ingestion run mismatch: expected %, found %',
            p_expected_active_run_id, doc.active_ingestion_run_id;
    END IF;

    IF doc.status = 'processing' THEN
        RAISE EXCEPTION 'cannot rollback document while ingestion is processing';
    END IF;

    -- Verify readiness of target revision: chunks must exist
    SELECT count(*)::INTEGER INTO target_parent_count
    FROM document_parent_chunks
    WHERE document_id = p_document_id
      AND organization_id = p_organization_id
      AND ingestion_run_id = p_target_run_id;

    SELECT count(*)::INTEGER INTO target_child_count
    FROM document_child_chunks
    WHERE document_id = p_document_id
      AND organization_id = p_organization_id
      AND ingestion_run_id = p_target_run_id;

    IF target_parent_count <= 0 OR target_child_count <= 0 THEN
        RAISE EXCEPTION 'target revision % is not ready or has been purged (parent_count=%, child_count=%)',
            p_target_run_id, target_parent_count, target_child_count;
    END IF;

    -- Atomically switch active pointer to target run
    UPDATE documents
    SET active_ingestion_run_id = p_target_run_id,
        status = 'ready',
        processing_stage = 'ready',
        error_code = NULL,
        error_message = NULL
    WHERE id = p_document_id AND organization_id = p_organization_id;

    RETURN QUERY SELECT p_document_id, p_target_run_id, target_parent_count, target_child_count;
END;
$$;

REVOKE ALL ON FUNCTION rollback_document_ingestion_revision(UUID, UUID, UUID, UUID)
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION rollback_document_ingestion_revision(UUID, UUID, UUID, UUID)
    TO service_role;


-- 3. Update candidate search RPCs to accept target_document_ids and target_document_runs before Top-K ranking
CREATE OR REPLACE FUNCTION match_child_chunks_hybrid_parent_aware_v2(
    query_embedding VECTOR(1024),
    query_text TEXT,
    target_org_id UUID,
    parent_match_count INTEGER DEFAULT 20,
    child_pool_multiplier INTEGER DEFAULT 4,
    per_parent_child_limit INTEGER DEFAULT 2,
    target_bot_id UUID DEFAULT NULL,
    target_document_ids UUID[] DEFAULT NULL,
    target_document_runs JSONB DEFAULT NULL
)
RETURNS TABLE (
    id UUID,
    parent_id UUID,
    document_id UUID,
    ingestion_run_id UUID,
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
BEGIN
    IF target_document_runs IS NOT NULL THEN
        IF jsonb_typeof(target_document_runs) <> 'array'
           OR jsonb_array_length(target_document_runs) = 0 THEN
            RAISE EXCEPTION 'retrieval_scope_filter_invalid: target_document_runs must be a non-empty array';
        END IF;
        IF EXISTS (
            SELECT 1
            FROM jsonb_to_recordset(target_document_runs) AS tr(
                document_id UUID,
                ingestion_run_id UUID
            )
            JOIN documents AS d
              ON d.id = tr.document_id
             AND d.organization_id = target_org_id
            WHERE d.active_ingestion_run_id IS DISTINCT FROM tr.ingestion_run_id
               OR d.status <> 'ready'
        ) THEN
            RAISE EXCEPTION 'retrieval_revision_drift_detected: active_ingestion_run_id changed for target document';
        END IF;
    END IF;

    RETURN QUERY
    WITH limits AS (
        SELECT
            greatest(parent_match_count, 0) AS parent_limit,
            least(
                greatest(parent_match_count, 0)
                    * least(greatest(child_pool_multiplier, 1), 8),
                80
            ) AS child_pool_limit,
            least(greatest(per_parent_child_limit, 1), 4) AS representative_limit
    ),
    query_terms AS (
        SELECT websearch_to_tsquery('simple', coalesce(query_text, '')) AS ts_query
    ),
    requested_runs AS (
        SELECT
            tr.document_id,
            tr.ingestion_run_id
        FROM jsonb_to_recordset(
            CASE
                WHEN target_document_runs IS NOT NULL AND jsonb_typeof(target_document_runs) = 'array'
                THEN target_document_runs
                ELSE '[]'::JSONB
            END
        ) AS tr(document_id UUID, ingestion_run_id UUID)
        WHERE tr.document_id IS NOT NULL
          AND tr.ingestion_run_id IS NOT NULL
    ),
    base AS (
        SELECT
            dcc.id,
            dcc.parent_id,
            dcc.document_id,
            dcc.ingestion_run_id,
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
          AND (
              target_document_ids IS NULL
              OR d.id = ANY(target_document_ids)
          )
          AND (
              target_document_runs IS NULL
              OR EXISTS (
                  SELECT 1
                  FROM requested_runs AS rr
                  WHERE rr.document_id = dcc.document_id
                    AND rr.ingestion_run_id = dcc.ingestion_run_id
                    AND d.active_ingestion_run_id = rr.ingestion_run_id
              )
          )
    ),
    dense AS (
        SELECT
            base.id,
            (1 - (base.embedding <=> query_embedding))::FLOAT AS vector_similarity
        FROM base
        WHERE base.embedding IS NOT NULL
        ORDER BY base.embedding <=> query_embedding, base.id
        LIMIT (SELECT child_pool_limit FROM limits)
    ),
    lexical AS (
        SELECT
            base.id,
            greatest(
                least(
                    ts_rank_cd(base.text_vector, query_terms.ts_query, 32) * 4.0,
                    1.0
                ),
                word_similarity(query_text, base.text)
            )::FLOAT AS lexical_score
        FROM base
        CROSS JOIN query_terms
        WHERE (
            query_terms.ts_query != ''::tsquery
            AND base.text_vector @@ query_terms.ts_query
        ) OR word_similarity(query_text, base.text) >= 0.3
        ORDER BY lexical_score DESC, base.id
        LIMIT (SELECT child_pool_limit FROM limits)
    ),
    channel_counts AS (
        SELECT
            (SELECT count(*) FROM dense) AS dense_count,
            (SELECT count(*) FROM lexical) AS lexical_count
    ),
    scored AS (
        SELECT
            coalesce(dense.id, lexical.id) AS id,
            dense.vector_similarity,
            lexical.lexical_score,
            CASE
                WHEN channel_counts.dense_count > 0 AND channel_counts.lexical_count > 0 THEN
                    (coalesce(dense.vector_similarity, 0.0) * 0.7)
                    + (coalesce(lexical.lexical_score, 0.0) * 0.3)
                WHEN channel_counts.dense_count > 0 THEN
                    coalesce(dense.vector_similarity, 0.0)
                ELSE
                    coalesce(lexical.lexical_score, 0.0)
            END AS hybrid_score,
            CASE
                WHEN dense.id IS NOT NULL AND lexical.id IS NOT NULL THEN 'hybrid'
                WHEN dense.id IS NOT NULL THEN 'dense'
                ELSE 'lexical'
            END AS retrieval_source
        FROM dense
        FULL OUTER JOIN lexical ON dense.id = lexical.id
        CROSS JOIN channel_counts
    ),
    parent_ranked AS (
        SELECT
            base.parent_id,
            max(scored.hybrid_score) AS best_parent_score
        FROM scored
        JOIN base ON base.id = scored.id
        GROUP BY base.parent_id
        ORDER BY best_parent_score DESC, base.parent_id
        LIMIT (SELECT parent_limit FROM limits)
    ),
    ranked_children AS (
        SELECT
            base.id,
            base.parent_id,
            base.document_id,
            base.ingestion_run_id,
            base.document_name,
            base.chunk_index,
            base.text,
            base.page_start,
            base.page_end,
            scored.hybrid_score AS similarity,
            scored.vector_similarity,
            scored.lexical_score,
            scored.hybrid_score,
            scored.retrieval_source,
            row_number() OVER (
                PARTITION BY base.parent_id
                ORDER BY scored.hybrid_score DESC, base.id
            ) AS child_rank_in_parent,
            parent_ranked.best_parent_score
        FROM parent_ranked
        JOIN base ON base.parent_id = parent_ranked.parent_id
        JOIN scored ON scored.id = base.id
    )
    SELECT
        ranked_children.id,
        ranked_children.parent_id,
        ranked_children.document_id,
        ranked_children.ingestion_run_id,
        ranked_children.document_name,
        ranked_children.chunk_index,
        ranked_children.text,
        ranked_children.page_start,
        ranked_children.page_end,
        ranked_children.similarity,
        ranked_children.vector_similarity,
        ranked_children.lexical_score,
        ranked_children.hybrid_score,
        ranked_children.retrieval_source
    FROM ranked_children
    WHERE ranked_children.child_rank_in_parent <= (
        SELECT representative_limit FROM limits
    )
    ORDER BY
        ranked_children.best_parent_score DESC,
        ranked_children.parent_id,
        ranked_children.similarity DESC,
        ranked_children.id;
END;
$$;

REVOKE ALL ON FUNCTION match_child_chunks_hybrid_parent_aware_v2(
    VECTOR(1024), TEXT, UUID, INTEGER, INTEGER, INTEGER, UUID, UUID[], JSONB
) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION match_child_chunks_hybrid_parent_aware_v2(
    VECTOR(1024), TEXT, UUID, INTEGER, INTEGER, INTEGER, UUID, UUID[], JSONB
) TO service_role;


-- 4. Update dense candidate search RPC to accept target_document_ids and target_document_runs before Top-K ranking
CREATE OR REPLACE FUNCTION match_child_chunks_parent_aware_v2(
    query_embedding VECTOR(1024),
    target_org_id UUID,
    parent_match_count INTEGER DEFAULT 20,
    child_pool_multiplier INTEGER DEFAULT 4,
    per_parent_child_limit INTEGER DEFAULT 2,
    target_bot_id UUID DEFAULT NULL,
    target_document_ids UUID[] DEFAULT NULL,
    target_document_runs JSONB DEFAULT NULL
)
RETURNS TABLE (
    id UUID,
    parent_id UUID,
    document_id UUID,
    ingestion_run_id UUID,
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
    IF target_document_runs IS NOT NULL THEN
        IF jsonb_typeof(target_document_runs) <> 'array'
           OR jsonb_array_length(target_document_runs) = 0 THEN
            RAISE EXCEPTION 'retrieval_scope_filter_invalid: target_document_runs must be a non-empty array';
        END IF;
        IF EXISTS (
            SELECT 1
            FROM jsonb_to_recordset(target_document_runs) AS tr(
                document_id UUID,
                ingestion_run_id UUID
            )
            JOIN documents AS d
              ON d.id = tr.document_id
             AND d.organization_id = target_org_id
            WHERE d.active_ingestion_run_id IS DISTINCT FROM tr.ingestion_run_id
               OR d.status <> 'ready'
        ) THEN
            RAISE EXCEPTION 'retrieval_revision_drift_detected: active_ingestion_run_id changed for target document';
        END IF;
    END IF;

    RETURN QUERY
    WITH limits AS (
        SELECT
            greatest(parent_match_count, 0) AS parent_limit,
            least(
                greatest(parent_match_count, 0)
                    * least(greatest(child_pool_multiplier, 1), 8),
                80
            ) AS child_pool_limit,
            least(greatest(per_parent_child_limit, 1), 4) AS representative_limit
    ),
    requested_runs AS (
        SELECT
            tr.document_id,
            tr.ingestion_run_id
        FROM jsonb_to_recordset(
            CASE
                WHEN target_document_runs IS NOT NULL AND jsonb_typeof(target_document_runs) = 'array'
                THEN target_document_runs
                ELSE '[]'::JSONB
            END
        ) AS tr(document_id UUID, ingestion_run_id UUID)
        WHERE tr.document_id IS NOT NULL
          AND tr.ingestion_run_id IS NOT NULL
    ),
    child_pool AS (
        SELECT
            dcc.id,
            dcc.parent_id,
            dcc.document_id,
            dcc.ingestion_run_id,
            d.name AS document_name,
            dcc.chunk_index,
            dcc.text,
            dcc.page_start,
            dcc.page_end,
            (1 - (dcc.embedding <=> query_embedding))::FLOAT AS similarity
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
          AND (
              target_document_ids IS NULL
              OR d.id = ANY(target_document_ids)
          )
          AND (
              target_document_runs IS NULL
              OR EXISTS (
                  SELECT 1
                  FROM requested_runs AS rr
                  WHERE rr.document_id = dcc.document_id
                    AND rr.ingestion_run_id = dcc.ingestion_run_id
                    AND d.active_ingestion_run_id = rr.ingestion_run_id
              )
          )
        ORDER BY dcc.embedding <=> query_embedding, dcc.id
        LIMIT (SELECT child_pool_limit FROM limits)
    ),
    ranked_children AS (
        SELECT
            child_pool.*,
            row_number() OVER (
                PARTITION BY child_pool.parent_id
                ORDER BY child_pool.similarity DESC, child_pool.id
            ) AS child_rank
        FROM child_pool
    ),
    parent_scores AS (
        SELECT
            ranked_children.parent_id,
            max(ranked_children.similarity) AS parent_score
        FROM ranked_children
        GROUP BY ranked_children.parent_id
        ORDER BY parent_score DESC, ranked_children.parent_id
        LIMIT (SELECT parent_limit FROM limits)
    )
    SELECT
        rc.id,
        rc.parent_id,
        rc.document_id,
        rc.ingestion_run_id,
        rc.document_name,
        rc.chunk_index,
        rc.text,
        rc.page_start,
        rc.page_end,
        rc.similarity
    FROM ranked_children AS rc
    JOIN parent_scores AS ps
      ON ps.parent_id = rc.parent_id
    WHERE rc.child_rank <= (
        SELECT representative_limit FROM limits
    )
    ORDER BY
        ps.parent_score DESC,
        rc.parent_id,
        rc.similarity DESC,
        rc.id;
END;
$$;

REVOKE ALL ON FUNCTION match_child_chunks_parent_aware_v2(
    VECTOR(1024), UUID, INTEGER, INTEGER, INTEGER, UUID, UUID[], JSONB
) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION match_child_chunks_parent_aware_v2(
    VECTOR(1024), UUID, INTEGER, INTEGER, INTEGER, UUID, UUID[], JSONB
) TO service_role;

