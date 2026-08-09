-- P3 Operations PR5: queue ETA and aggregate ingestion visibility.
-- Run after 027_ingestion_backpressure.sql.

-- Keep recent organization metrics cheap without indexing document content.
CREATE INDEX IF NOT EXISTS idx_document_ingestion_attempts_org_outcome_recent
    ON document_ingestion_attempts (organization_id, outcome, finished_at DESC)
    WHERE finished_at IS NOT NULL;

CREATE OR REPLACE FUNCTION document_ingestion_kind(
    p_mime_type TEXT,
    p_extraction_profile JSONB
)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN coalesce(p_mime_type, '') LIKE 'image/%' THEN 'image'
        WHEN coalesce(p_mime_type, '') = 'application/pdf'
             AND coalesce(p_extraction_profile, '[]'::JSONB) <> '[]'::JSONB
             AND p_extraction_profile::TEXT ~* '(ocr|scanned)'
            THEN 'scanned'
        WHEN coalesce(p_mime_type, '') = 'application/pdf'
             AND coalesce(p_extraction_profile, '[]'::JSONB) <> '[]'::JSONB
            THEN 'native'
        ELSE 'pdf_unknown'
    END;
$$;

CREATE OR REPLACE FUNCTION document_ingestion_size_bucket(
    p_file_size_bytes BIGINT
)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN coalesce(p_file_size_bytes, 0) < 1024 * 1024 THEN 'under_1mb'
        WHEN p_file_size_bytes < 10 * 1024 * 1024 THEN '1_to_10mb'
        WHEN p_file_size_bytes < 50 * 1024 * 1024 THEN '10_to_50mb'
        ELSE 'over_50mb'
    END;
$$;

CREATE OR REPLACE FUNCTION document_ingestion_device_family(
    p_device_profile TEXT
)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN lower(coalesce(p_device_profile, '')) ~ '(cuda|gpu)' THEN 'cuda'
        ELSE 'cpu'
    END;
$$;

-- Estimates are deliberately nullable. A job receives an ETA only when enough
-- successful history exists and at least one healthy worker has capacity.
CREATE OR REPLACE FUNCTION get_document_ingestion_estimates(
    p_organization_id UUID,
    p_document_ids UUID[],
    p_worker_grace_seconds INTEGER DEFAULT 120,
    p_min_samples INTEGER DEFAULT 5,
    p_history_limit INTEGER DEFAULT 200
)
RETURNS TABLE (
    document_id UUID,
    queue_position INTEGER,
    estimated_start_at TIMESTAMPTZ,
    estimated_finish_at TIMESTAMPTZ,
    eta_seconds INTEGER,
    healthy_worker_count INTEGER,
    available_capacity INTEGER,
    retryable BOOLEAN,
    eta_sample_count INTEGER,
    eta_basis TEXT
)
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    estimate_time TIMESTAMPTZ := statement_timestamp();
BEGIN
    IF p_organization_id IS NULL
       OR p_document_ids IS NULL
       OR cardinality(p_document_ids) < 1
       OR cardinality(p_document_ids) > 100
       OR p_worker_grace_seconds < 1
       OR p_min_samples < 1
       OR p_history_limit < p_min_samples
       OR p_history_limit > 5000 THEN
        RAISE EXCEPTION 'invalid document-ingestion estimate parameters'
            USING ERRCODE = '22023';
    END IF;

    RETURN QUERY
    WITH healthy_workers AS (
        SELECT
            iw.concurrency_limit,
            least(iw.active_jobs, iw.concurrency_limit) AS active_jobs,
            document_ingestion_device_family(iw.device) AS device_family
        FROM ingestion_workers AS iw
        WHERE iw.status = 'running'
          AND iw.last_seen_at >= estimate_time
              - make_interval(secs => p_worker_grace_seconds)
    ),
    worker_stats AS (
        SELECT
            count(*)::INTEGER AS worker_count,
            coalesce(sum(hw.concurrency_limit), 0)::INTEGER AS total_capacity,
            coalesce(sum(hw.active_jobs), 0)::INTEGER AS active_jobs
        FROM healthy_workers AS hw
    ),
    preferred_device AS (
        SELECT hw.device_family
        FROM healthy_workers AS hw
        GROUP BY hw.device_family
        ORDER BY sum(hw.concurrency_limit) DESC, hw.device_family
        LIMIT 1
    ),
    targets AS (
        SELECT
            d.id,
            d.status,
            d.file_path,
            d.queued_at,
            d.created_at,
            d.processing_started_at,
            d.progress_percent,
            d.ingestion_lease_expires_at,
            document_ingestion_kind(
                d.mime_type,
                d.extraction_profile
            ) AS ingestion_kind,
            document_ingestion_size_bucket(
                d.file_size_bytes
            ) AS size_bucket,
            coalesce(
                CASE
                    WHEN current_attempt.device_profile IS NOT NULL THEN
                        document_ingestion_device_family(
                            current_attempt.device_profile
                        )
                    ELSE NULL
                END,
                preferred_device.device_family,
                'cpu'
            ) AS device_family,
            worker_stats.worker_count,
            worker_stats.total_capacity,
            greatest(
                worker_stats.total_capacity - worker_stats.active_jobs,
                0
            )::INTEGER AS free_capacity
        FROM documents AS d
        CROSS JOIN worker_stats
        LEFT JOIN preferred_device ON TRUE
        LEFT JOIN document_ingestion_attempts AS current_attempt
          ON current_attempt.ingestion_run_id = d.processing_ingestion_run_id
        WHERE d.organization_id = p_organization_id
          AND d.id = ANY(p_document_ids)
    ),
    history_rows AS MATERIALIZED (
        SELECT
            extract(epoch FROM (a.finished_at - a.started_at))::DOUBLE PRECISION
                AS duration_seconds,
            document_ingestion_kind(
                historical_document.mime_type,
                historical_document.extraction_profile
            ) AS ingestion_kind,
            document_ingestion_size_bucket(
                historical_document.file_size_bytes
            ) AS size_bucket,
            document_ingestion_device_family(a.device_profile) AS device_family
        FROM document_ingestion_attempts AS a
        JOIN documents AS historical_document
          ON historical_document.id = a.document_id
         AND historical_document.organization_id = a.organization_id
        WHERE a.outcome = 'succeeded'
          AND a.finished_at IS NOT NULL
          AND a.started_at IS NOT NULL
          AND a.finished_at >= a.started_at
        ORDER BY a.finished_at DESC
        LIMIT p_history_limit
    ),
    profile_metrics AS (
        SELECT
            h.ingestion_kind,
            h.size_bucket,
            h.device_family,
            count(*)::INTEGER AS sample_count,
            percentile_cont(0.75) WITHIN GROUP (
                ORDER BY h.duration_seconds
            ) AS p75_seconds
        FROM history_rows AS h
        GROUP BY h.ingestion_kind, h.size_bucket, h.device_family
    ),
    format_metrics AS (
        SELECT
            CASE WHEN h.ingestion_kind = 'image' THEN 'image' ELSE 'pdf' END
                AS format_family,
            h.size_bucket,
            h.device_family,
            count(*)::INTEGER AS sample_count,
            percentile_cont(0.75) WITHIN GROUP (
                ORDER BY h.duration_seconds
            ) AS p75_seconds
        FROM history_rows AS h
        GROUP BY
            CASE WHEN h.ingestion_kind = 'image' THEN 'image' ELSE 'pdf' END,
            h.size_bucket,
            h.device_family
    ),
    device_metrics AS (
        SELECT
            h.device_family,
            count(*)::INTEGER AS sample_count,
            percentile_cont(0.75) WITHIN GROUP (
                ORDER BY h.duration_seconds
            ) AS p75_seconds
        FROM history_rows AS h
        GROUP BY h.device_family
    ),
    selected_history AS (
        SELECT
            target.*,
            CASE
                WHEN coalesce(profile.sample_count, 0) >= p_min_samples
                    THEN profile.sample_count
                WHEN coalesce(format.sample_count, 0) >= p_min_samples
                    THEN format.sample_count
                WHEN coalesce(device.sample_count, 0) >= p_min_samples
                    THEN device.sample_count
                ELSE 0
            END::INTEGER AS sample_count,
            CASE
                WHEN coalesce(profile.sample_count, 0) >= p_min_samples
                    THEN profile.p75_seconds
                WHEN coalesce(format.sample_count, 0) >= p_min_samples
                    THEN format.p75_seconds
                WHEN coalesce(device.sample_count, 0) >= p_min_samples
                    THEN device.p75_seconds
                ELSE NULL
            END::DOUBLE PRECISION AS historical_p75_seconds,
            CASE
                WHEN coalesce(profile.sample_count, 0) >= p_min_samples
                    THEN 'profile_p75'
                WHEN coalesce(format.sample_count, 0) >= p_min_samples
                    THEN 'format_size_p75'
                WHEN coalesce(device.sample_count, 0) >= p_min_samples
                    THEN 'device_p75'
                ELSE 'insufficient_history'
            END AS selected_basis
        FROM targets AS target
        LEFT JOIN profile_metrics AS profile
          ON profile.ingestion_kind = target.ingestion_kind
         AND profile.size_bucket = target.size_bucket
         AND profile.device_family = target.device_family
        LEFT JOIN format_metrics AS format
          ON format.format_family = CASE
                WHEN target.ingestion_kind = 'image' THEN 'image'
                ELSE 'pdf'
             END
         AND format.size_bucket = target.size_bucket
         AND format.device_family = target.device_family
        LEFT JOIN device_metrics AS device
          ON device.device_family = target.device_family
    ),
    positioned AS (
        SELECT
            selected.*,
            CASE
                WHEN selected.status = 'pending' THEN (
                    SELECT (count(*) + 1)::INTEGER
                    FROM documents AS ahead
                    WHERE ahead.file_path IS NOT NULL
                      AND (
                          ahead.status = 'pending'
                          OR (
                              ahead.status = 'processing'
                              AND (
                                  ahead.ingestion_lease_expires_at IS NULL
                                  OR ahead.ingestion_lease_expires_at <= estimate_time
                              )
                          )
                      )
                      AND (ahead.queued_at, ahead.created_at, ahead.id)
                          < (selected.queued_at, selected.created_at, selected.id)
                )
                ELSE NULL
            END AS computed_queue_position
        FROM selected_history AS selected
    ),
    timing AS (
        SELECT
            positioned.*,
            CASE
                WHEN positioned.status = 'pending'
                     AND positioned.historical_p75_seconds IS NOT NULL
                     AND positioned.total_capacity > 0 THEN
                    ceil(
                        greatest(
                            positioned.computed_queue_position
                                - positioned.free_capacity,
                            0
                        )::NUMERIC / positioned.total_capacity
                    )::DOUBLE PRECISION
                        * positioned.historical_p75_seconds
                ELSE NULL
            END AS start_delay_seconds,
            CASE
                WHEN positioned.status = 'processing'
                     AND positioned.historical_p75_seconds IS NOT NULL THEN
                    positioned.historical_p75_seconds
                        * greatest(
                            0::DOUBLE PRECISION,
                            1 - least(
                                greatest(positioned.progress_percent, 0),
                                100
                            )::DOUBLE PRECISION / 100
                        )
                WHEN positioned.status = 'pending'
                    THEN positioned.historical_p75_seconds
                ELSE NULL
            END AS remaining_or_duration_seconds
        FROM positioned
    )
    SELECT
        timing.id,
        timing.computed_queue_position,
        CASE
            WHEN timing.status = 'processing' THEN timing.processing_started_at
            WHEN timing.status = 'pending'
                 AND timing.start_delay_seconds IS NOT NULL THEN
                estimate_time
                    + make_interval(secs => timing.start_delay_seconds)
            ELSE NULL
        END,
        CASE
            WHEN timing.status = 'processing'
                 AND timing.remaining_or_duration_seconds IS NOT NULL
                 AND timing.total_capacity > 0 THEN
                estimate_time
                    + make_interval(secs => timing.remaining_or_duration_seconds)
            WHEN timing.status = 'pending'
                 AND timing.start_delay_seconds IS NOT NULL
                 AND timing.remaining_or_duration_seconds IS NOT NULL THEN
                estimate_time
                    + make_interval(
                        secs => timing.start_delay_seconds
                              + timing.remaining_or_duration_seconds
                    )
            ELSE NULL
        END,
        CASE
            WHEN timing.status = 'processing'
                 AND timing.remaining_or_duration_seconds IS NOT NULL
                 AND timing.total_capacity > 0 THEN
                ceil(timing.remaining_or_duration_seconds)::INTEGER
            WHEN timing.status = 'pending'
                 AND timing.start_delay_seconds IS NOT NULL
                 AND timing.remaining_or_duration_seconds IS NOT NULL THEN
                ceil(
                    timing.start_delay_seconds
                    + timing.remaining_or_duration_seconds
                )::INTEGER
            ELSE NULL
        END,
        timing.worker_count,
        timing.free_capacity,
        timing.status = 'error' AND timing.file_path IS NOT NULL,
        timing.sample_count,
        CASE
            WHEN timing.status NOT IN ('pending', 'processing') THEN NULL
            WHEN timing.total_capacity = 0 THEN 'no_healthy_worker'
            ELSE timing.selected_basis
        END
    FROM timing
    ORDER BY array_position(p_document_ids, timing.id);
END;
$$;

-- Organization admins receive aggregate operational data only. Worker IDs,
-- instance names, filenames, extracted text, and chunk content are excluded.
CREATE OR REPLACE FUNCTION get_document_ingestion_overview(
    p_organization_id UUID,
    p_worker_grace_seconds INTEGER DEFAULT 120,
    p_history_limit INTEGER DEFAULT 200
)
RETURNS TABLE (
    queued_count INTEGER,
    active_count INTEGER,
    error_count INTEGER,
    retryable_error_count INTEGER,
    stalled_count INTEGER,
    oldest_queued_age_seconds INTEGER,
    global_queue_depth INTEGER,
    organization_queue_depth INTEGER,
    healthy_worker_count INTEGER,
    stale_worker_count INTEGER,
    total_concurrency INTEGER,
    active_jobs INTEGER,
    available_capacity INTEGER,
    successful_sample_count INTEGER,
    p50_processing_seconds INTEGER,
    p95_processing_seconds INTEGER,
    throughput_last_hour INTEGER,
    no_healthy_worker BOOLEAN
)
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    overview_time TIMESTAMPTZ := statement_timestamp();
BEGIN
    IF p_organization_id IS NULL
       OR p_worker_grace_seconds < 1
       OR p_history_limit < 1
       OR p_history_limit > 5000 THEN
        RAISE EXCEPTION 'invalid document-ingestion overview parameters'
            USING ERRCODE = '22023';
    END IF;

    RETURN QUERY
    WITH document_stats AS (
        SELECT
            count(*) FILTER (
                WHERE d.status = 'pending' AND d.file_path IS NOT NULL
            )::INTEGER AS queued,
            count(*) FILTER (
                WHERE d.status = 'processing' AND d.file_path IS NOT NULL
            )::INTEGER AS active,
            count(*) FILTER (WHERE d.status = 'error')::INTEGER AS errors,
            count(*) FILTER (
                WHERE d.status = 'error' AND d.file_path IS NOT NULL
            )::INTEGER AS retryable_errors,
            count(*) FILTER (
                WHERE d.status = 'processing'
                  AND (
                      d.ingestion_lease_expires_at IS NULL
                      OR d.ingestion_lease_expires_at <= overview_time
                  )
            )::INTEGER AS stalled,
            extract(epoch FROM (
                overview_time - min(d.queued_at) FILTER (
                    WHERE d.status = 'pending' AND d.file_path IS NOT NULL
                )
            ))::INTEGER AS oldest_age
        FROM documents AS d
        WHERE d.organization_id = p_organization_id
    ),
    queue_stats AS (
        SELECT
            count(*) FILTER (
                WHERE document_counts_toward_ingestion_capacity(
                    d.status,
                    d.file_path
                )
            )::INTEGER AS global_depth,
            count(*) FILTER (
                WHERE d.organization_id = p_organization_id
                  AND document_counts_toward_ingestion_capacity(
                      d.status,
                      d.file_path
                  )
            )::INTEGER AS org_depth
        FROM documents AS d
    ),
    worker_stats AS (
        SELECT
            count(*) FILTER (
                WHERE iw.status = 'running'
                  AND iw.last_seen_at >= overview_time
                      - make_interval(secs => p_worker_grace_seconds)
            )::INTEGER AS healthy,
            count(*) FILTER (
                WHERE iw.status IN ('starting', 'running', 'stopping')
                  AND iw.last_seen_at < overview_time
                      - make_interval(secs => p_worker_grace_seconds)
            )::INTEGER AS stale,
            coalesce(sum(iw.concurrency_limit) FILTER (
                WHERE iw.status = 'running'
                  AND iw.last_seen_at >= overview_time
                      - make_interval(secs => p_worker_grace_seconds)
            ), 0)::INTEGER AS concurrency,
            coalesce(sum(least(iw.active_jobs, iw.concurrency_limit)) FILTER (
                WHERE iw.status = 'running'
                  AND iw.last_seen_at >= overview_time
                      - make_interval(secs => p_worker_grace_seconds)
            ), 0)::INTEGER AS busy
        FROM ingestion_workers AS iw
    ),
    recent_success AS MATERIALIZED (
        SELECT
            extract(epoch FROM (a.finished_at - a.started_at))::DOUBLE PRECISION
                AS duration_seconds
        FROM document_ingestion_attempts AS a
        WHERE a.organization_id = p_organization_id
          AND a.outcome = 'succeeded'
          AND a.finished_at IS NOT NULL
          AND a.started_at IS NOT NULL
          AND a.finished_at >= a.started_at
        ORDER BY a.finished_at DESC
        LIMIT p_history_limit
    ),
    duration_stats AS (
        SELECT
            count(*)::INTEGER AS samples,
            ceil(percentile_cont(0.50) WITHIN GROUP (
                ORDER BY rs.duration_seconds
            ))::INTEGER AS p50,
            ceil(percentile_cont(0.95) WITHIN GROUP (
                ORDER BY rs.duration_seconds
            ))::INTEGER AS p95
        FROM recent_success AS rs
    ),
    throughput AS (
        SELECT count(*)::INTEGER AS completed
        FROM document_ingestion_attempts AS a
        WHERE a.organization_id = p_organization_id
          AND a.outcome = 'succeeded'
          AND a.finished_at >= overview_time - interval '1 hour'
    )
    SELECT
        documents.queued,
        documents.active,
        documents.errors,
        documents.retryable_errors,
        documents.stalled,
        documents.oldest_age,
        queue.global_depth,
        queue.org_depth,
        workers.healthy,
        workers.stale,
        workers.concurrency,
        workers.busy,
        greatest(workers.concurrency - workers.busy, 0)::INTEGER,
        durations.samples,
        durations.p50,
        durations.p95,
        throughput.completed,
        workers.healthy = 0
    FROM document_stats AS documents
    CROSS JOIN queue_stats AS queue
    CROSS JOIN worker_stats AS workers
    CROSS JOIN duration_stats AS durations
    CROSS JOIN throughput;
END;
$$;

REVOKE ALL ON FUNCTION get_document_ingestion_estimates(
    UUID, UUID[], INTEGER, INTEGER, INTEGER
) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION get_document_ingestion_overview(
    UUID, INTEGER, INTEGER
) FROM PUBLIC, anon, authenticated;

GRANT EXECUTE ON FUNCTION get_document_ingestion_estimates(
    UUID, UUID[], INTEGER, INTEGER, INTEGER
) TO service_role;
GRANT EXECUTE ON FUNCTION get_document_ingestion_overview(
    UUID, INTEGER, INTEGER
) TO service_role;

COMMENT ON FUNCTION get_document_ingestion_estimates(
    UUID, UUID[], INTEGER, INTEGER, INTEGER
) IS
    'Returns queue position and nullable history-based ETA for tenant-scoped documents.';
COMMENT ON FUNCTION get_document_ingestion_overview(
    UUID, INTEGER, INTEGER
) IS
    'Returns content-free queue, worker, duration, and throughput aggregates for one organization.';
