-- Parent-aware retrieval v2.
--
-- ``parent_match_count`` is a unique-parent budget.  Dense and lexical child
-- pools remain bounded, fusion weights remain unchanged, and only a small
-- representative child set is returned for each selected parent.

CREATE OR REPLACE FUNCTION match_child_chunks_parent_aware_v2(
    query_embedding VECTOR(1024),
    target_org_id UUID,
    parent_match_count INTEGER DEFAULT 20,
    child_pool_multiplier INTEGER DEFAULT 4,
    per_parent_child_limit INTEGER DEFAULT 2,
    target_bot_id UUID DEFAULT NULL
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
LANGUAGE sql
STABLE
AS $$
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
        CROSS JOIN limits
        WHERE ranked_children.child_rank <= limits.representative_limit
        GROUP BY ranked_children.parent_id
    ),
    top_parents AS (
        SELECT
            parent_scores.parent_id,
            parent_scores.parent_score,
            row_number() OVER (
                ORDER BY parent_scores.parent_score DESC, parent_scores.parent_id
            ) AS parent_rank
        FROM parent_scores
        ORDER BY parent_scores.parent_score DESC, parent_scores.parent_id
        LIMIT (SELECT parent_limit FROM limits)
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
        ranked_children.similarity
    FROM ranked_children
    JOIN top_parents
      ON top_parents.parent_id = ranked_children.parent_id
    CROSS JOIN limits
    WHERE ranked_children.child_rank <= limits.representative_limit
    ORDER BY top_parents.parent_rank, ranked_children.child_rank;
$$;

CREATE OR REPLACE FUNCTION match_child_chunks_hybrid_parent_aware_v2(
    query_embedding VECTOR(1024),
    query_text TEXT,
    target_org_id UUID,
    parent_match_count INTEGER DEFAULT 20,
    child_pool_multiplier INTEGER DEFAULT 4,
    per_parent_child_limit INTEGER DEFAULT 2,
    target_bot_id UUID DEFAULT NULL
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
LANGUAGE sql
STABLE
AS $$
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
        WHERE query_text IS NOT NULL
          AND length(trim(query_text)) > 0
          AND (
              base.text_vector @@ query_terms.ts_query
              OR word_similarity(query_text, base.text) > 0.25
          )
        ORDER BY lexical_score DESC, base.id
        LIMIT (SELECT child_pool_limit FROM limits)
    ),
    merged AS (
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
            coalesce(dense.vector_similarity, 0.0)::FLOAT AS vector_similarity,
            coalesce(lexical.lexical_score, 0.0)::FLOAT AS lexical_score
        FROM base
        LEFT JOIN dense ON dense.id = base.id
        LEFT JOIN lexical ON lexical.id = base.id
        WHERE dense.id IS NOT NULL OR lexical.id IS NOT NULL
    ),
    scored AS (
        SELECT
            merged.*,
            (
                CASE
                    WHEN merged.vector_similarity > 0 AND merged.lexical_score > 0
                        THEN (0.65 * merged.vector_similarity + 0.35 * merged.lexical_score)
                    WHEN merged.vector_similarity > 0
                        THEN merged.vector_similarity
                    ELSE merged.lexical_score
                END
            )::FLOAT AS hybrid_score,
            CASE
                WHEN merged.vector_similarity > 0
                     AND merged.lexical_score > 0 THEN 'hybrid'
                WHEN merged.lexical_score > 0 THEN 'lexical'
                ELSE 'dense'
            END AS retrieval_source
        FROM merged
    ),
    ranked_children AS (
        SELECT
            scored.*,
            row_number() OVER (
                PARTITION BY scored.parent_id
                ORDER BY scored.hybrid_score DESC, scored.id
            ) AS child_rank
        FROM scored
    ),
    parent_scores AS (
        SELECT
            ranked_children.parent_id,
            max(ranked_children.hybrid_score) AS parent_score
        FROM ranked_children
        CROSS JOIN limits
        WHERE ranked_children.child_rank <= limits.representative_limit
        GROUP BY ranked_children.parent_id
    ),
    top_parents AS (
        SELECT
            parent_scores.parent_id,
            parent_scores.parent_score,
            row_number() OVER (
                ORDER BY parent_scores.parent_score DESC, parent_scores.parent_id
            ) AS parent_rank
        FROM parent_scores
        ORDER BY parent_scores.parent_score DESC, parent_scores.parent_id
        LIMIT (SELECT parent_limit FROM limits)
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
        ranked_children.hybrid_score AS similarity,
        ranked_children.vector_similarity,
        ranked_children.lexical_score,
        ranked_children.hybrid_score,
        ranked_children.retrieval_source
    FROM ranked_children
    JOIN top_parents
      ON top_parents.parent_id = ranked_children.parent_id
    CROSS JOIN limits
    WHERE ranked_children.child_rank <= limits.representative_limit
    ORDER BY top_parents.parent_rank, ranked_children.child_rank;
$$;

REVOKE ALL ON FUNCTION match_child_chunks_parent_aware_v2(
    VECTOR, UUID, INTEGER, INTEGER, INTEGER, UUID
) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION match_child_chunks_parent_aware_v2(
    VECTOR, UUID, INTEGER, INTEGER, INTEGER, UUID
) TO service_role;
REVOKE ALL ON FUNCTION match_child_chunks_hybrid_parent_aware_v2(
    VECTOR, TEXT, UUID, INTEGER, INTEGER, INTEGER, UUID
) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION match_child_chunks_hybrid_parent_aware_v2(
    VECTOR, TEXT, UUID, INTEGER, INTEGER, INTEGER, UUID
) TO service_role;
