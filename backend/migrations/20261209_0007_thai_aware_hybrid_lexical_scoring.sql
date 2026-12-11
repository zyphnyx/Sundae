-- Forward migration: Thai-aware hybrid lexical scoring on match_child_chunks_hybrid_parent_aware_v2
-- Preserves exact 9-arg RPC signature, tenant/document/revision scoping,
-- and 0.7 dense / 0.3 lexical blend while adding Thai token coverage scoring
-- for unspaced Thai chunks where PostgreSQL 'simple' tsvector treats whole
-- clauses as single tokens.

-- Remove legacy 7-arg overload from 20261006_0005 if present so PostgREST
-- never encounters PGRST203 overload ambiguity when calling with 7 params.
DROP FUNCTION IF EXISTS public.match_child_chunks_hybrid_parent_aware_v2(
    VECTOR(1024), TEXT, UUID, INTEGER, INTEGER, INTEGER, UUID
);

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
    split_tokens AS (
        SELECT DISTINCT
            btrim(raw_tok, '.,!?:;"''()[]{}') AS tok,
            char_length(btrim(raw_tok, '.,!?:;"''()[]{}')) AS tok_len,
            (btrim(raw_tok, '.,!?:;"''()[]{}') ~ '[ก-๛]') AS is_thai
        FROM regexp_split_to_table(
            lower(trim(coalesce(query_text, ''))),
            E'\\s+'
        ) AS raw_tok
        WHERE btrim(raw_tok, '.,!?:;"''()[]{}') <> ''
          AND (
              btrim(raw_tok, '.,!?:;"''()[]{}') !~ '[ก-๛]'
              OR char_length(btrim(raw_tok, '.,!?:;"''()[]{}')) >= 2
          )
    ),
    token_totals AS (
        SELECT
            count(*) FILTER (WHERE is_thai) AS total_thai_tokens,
            count(*) FILTER (WHERE NOT is_thai) AS total_non_thai_tokens,
            coalesce(sum(tok_len) FILTER (WHERE is_thai), 0) AS total_thai_chars,
            coalesce(sum(tok_len), 0) AS total_all_chars
        FROM split_tokens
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
    thai_cov AS (
        SELECT
            base.id,
            CASE
                WHEN (
                    token_totals.total_thai_tokens >= 2
                    AND count(*) FILTER (WHERE split_tokens.is_thai) >= 2
                    AND (
                        coalesce(sum(split_tokens.tok_len) FILTER (WHERE split_tokens.is_thai), 0)::FLOAT
                        / greatest(token_totals.total_thai_chars, 1)::FLOAT
                    ) >= 0.35
                ) OR (
                    token_totals.total_thai_tokens = 1
                    AND token_totals.total_non_thai_tokens = 0
                    AND count(*) FILTER (WHERE split_tokens.is_thai) = 1
                    AND coalesce(sum(split_tokens.tok_len) FILTER (WHERE split_tokens.is_thai), 0) >= 3
                )
                THEN least(
                    sum(split_tokens.tok_len)::FLOAT / greatest(token_totals.total_all_chars, 1)::FLOAT,
                    1.0
                )::FLOAT
                ELSE 0.0::FLOAT
            END AS thai_token_score
        FROM base
        CROSS JOIN token_totals
        JOIN split_tokens
          ON token_totals.total_thai_tokens > 0
         AND strpos(lower(coalesce(base.text, '')), split_tokens.tok) > 0
        GROUP BY
            base.id,
            token_totals.total_thai_tokens,
            token_totals.total_non_thai_tokens,
            token_totals.total_thai_chars,
            token_totals.total_all_chars
    ),
    lexical AS (
        SELECT
            base.id,
            greatest(
                least(
                    ts_rank_cd(base.text_vector, query_terms.ts_query, 32) * 4.0,
                    1.0
                ),
                word_similarity(query_text, base.text),
                coalesce(thai_cov.thai_token_score, 0.0)
            )::FLOAT AS lexical_score
        FROM base
        CROSS JOIN query_terms
        LEFT JOIN thai_cov ON thai_cov.id = base.id
        WHERE (
            query_terms.ts_query != ''::tsquery
            AND base.text_vector @@ query_terms.ts_query
        ) OR word_similarity(query_text, base.text) >= 0.3
          OR coalesce(thai_cov.thai_token_score, 0.0) > 0.0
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
