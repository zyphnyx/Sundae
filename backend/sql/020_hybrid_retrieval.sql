-- 020: Hybrid Retrieval (dense vector + lexical FTS/trigram)
--
-- Adds a new RPC instead of replacing match_child_chunks so dense retrieval
-- remains available for rollback.

CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE INDEX IF NOT EXISTS idx_child_chunks_text_fts
    ON document_child_chunks
    USING gin (to_tsvector('simple', coalesce(text, '')));

CREATE INDEX IF NOT EXISTS idx_child_chunks_text_trgm
    ON document_child_chunks
    USING gin (text gin_trgm_ops);

CREATE OR REPLACE FUNCTION match_child_chunks_hybrid(
    query_embedding     VECTOR(1024),
    query_text          TEXT,
    target_org_id       UUID,
    match_count         INTEGER DEFAULT 20,
    target_bot_id       UUID DEFAULT NULL
)
RETURNS TABLE (
    id                  UUID,
    parent_id           UUID,
    document_id         UUID,
    document_name       TEXT,
    chunk_index         INTEGER,
    text                TEXT,
    page_start          INTEGER,
    page_end            INTEGER,
    similarity          FLOAT,
    vector_similarity   FLOAT,
    lexical_score       FLOAT,
    hybrid_score        FLOAT,
    retrieval_source    TEXT
)
LANGUAGE plpgsql
STABLE
AS $$
DECLARE
    ts_query tsquery;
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
        FROM document_child_chunks dcc
        JOIN documents d
            ON d.id = dcc.document_id
            AND d.organization_id = target_org_id
            AND d.status = 'ready'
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
        FROM base b
        WHERE b.embedding IS NOT NULL
        ORDER BY b.embedding <=> query_embedding
        LIMIT match_count
    ),
    lexical AS (
        SELECT
            b.id,
            greatest(
                least(ts_rank_cd(b.text_vector, ts_query, 32) * 4.0, 1.0),
                word_similarity(query_text, b.text)
            ) AS lexical_score
        FROM base b
        WHERE
            query_text IS NOT NULL
            AND length(trim(query_text)) > 0
            AND (
                b.text_vector @@ ts_query
                OR word_similarity(query_text, b.text) > 0.25
            )
        ORDER BY lexical_score DESC
        LIMIT match_count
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
            coalesce(d.vector_similarity, 0.0)::float AS vector_similarity,
            coalesce(l.lexical_score, 0.0)::float AS lexical_score
        FROM base b
        LEFT JOIN dense d ON d.id = b.id
        LEFT JOIN lexical l ON l.id = b.id
        WHERE d.id IS NOT NULL OR l.id IS NOT NULL
    ),
    scored AS (
        SELECT
            m.*,
            (
                0.65 * m.vector_similarity
                + 0.35 * m.lexical_score
            )::float AS hybrid_score,
            CASE
                WHEN m.vector_similarity > 0 AND m.lexical_score > 0 THEN 'hybrid'
                WHEN m.lexical_score > 0 THEN 'lexical'
                ELSE 'dense'
            END AS retrieval_source
        FROM merged m
    )
    SELECT
        s.id,
        s.parent_id,
        s.document_id,
        s.document_name,
        s.chunk_index,
        s.text,
        s.page_start,
        s.page_end,
        s.hybrid_score AS similarity,
        s.vector_similarity,
        s.lexical_score,
        s.hybrid_score,
        s.retrieval_source
    FROM scored s
    ORDER BY s.hybrid_score DESC
    LIMIT match_count;
END;
$$;
