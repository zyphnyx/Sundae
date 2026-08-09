"""Execute PR5 ETA/overview behavior against an isolated local PostgreSQL.

The target is destructive fixture state. The script truncates the three P3
fixture tables and therefore refuses every non-loopback host.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
ORG_A = "00000000-0000-0000-0000-0000000000a1"
ORG_B = "00000000-0000-0000-0000-0000000000b1"
PENDING_1 = "10000000-0000-0000-0000-000000000001"
PENDING_2 = "10000000-0000-0000-0000-000000000002"
PROCESSING = "10000000-0000-0000-0000-000000000003"
ERROR = "10000000-0000-0000-0000-000000000004"


def _command(args: argparse.Namespace, statement: str) -> list[str]:
    return [
        str(args.psql),
        "-X",
        "-A",
        "-t",
        "-q",
        "-v",
        "ON_ERROR_STOP=1",
        "-h",
        args.host,
        "-p",
        str(args.port),
        "-U",
        args.user,
        "-d",
        args.database,
        "-c",
        statement,
    ]


def _run(args: argparse.Namespace, statement: str) -> str:
    try:
        result = subprocess.run(
            _command(args, statement),
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.strip() or str(exc)) from exc
    return result.stdout.strip()


def _json(args: argparse.Namespace, statement: str) -> object:
    return json.loads(_run(args, statement))


def _history_values() -> str:
    durations = (40, 60, 80, 100, 120)
    rows: list[str] = []
    for index, duration in enumerate(durations, start=1):
        document_id = f"20000000-0000-0000-0000-{index:012d}"
        run_id = f"30000000-0000-0000-0000-{index:012d}"
        rows.append(
            "("
            f"'{run_id}'::UUID, '{document_id}'::UUID, {duration}"
            ")"
        )
    return ",\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--psql", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--user", default="postgres")
    parser.add_argument("--database", default="postgres")
    args = parser.parse_args()
    if args.host not in LOCAL_HOSTS:
        parser.error("refusing to mutate a non-loopback PostgreSQL host")
    if not args.psql.is_file():
        parser.error(f"psql not found: {args.psql}")

    _run(
        args,
        "TRUNCATE document_ingestion_attempts, documents, ingestion_workers;",
    )
    helper_kinds = _run(
        args,
        """
        SELECT concat_ws('|',
            document_ingestion_kind('image/png', '[]'::JSONB),
            document_ingestion_kind(
                'application/pdf', '[{"mode":"ocr"}]'::JSONB
            ),
            document_ingestion_kind(
                'application/pdf', '[{"mode":"native"}]'::JSONB
            ),
            document_ingestion_size_bucket(2097152),
            document_ingestion_device_family('cuda:0'),
            document_ingestion_device_family('cpu')
        );
        """,
    )
    assert helper_kinds == "image|scanned|native|1_to_10mb|cuda|cpu"

    history_rows = _history_values()
    _run(
        args,
        f"""
        INSERT INTO ingestion_workers (
            worker_id, instance_name, last_seen_at, status,
            concurrency_limit, active_jobs, device
        ) VALUES
            ('40000000-0000-0000-0000-000000000001', 'healthy-cpu',
             clock_timestamp(), 'running', 2, 1, 'cpu'),
            ('40000000-0000-0000-0000-000000000002', 'stale-cpu',
             clock_timestamp() - interval '5 minutes', 'running', 4, 0, 'cpu');

        WITH history(ingestion_run_id, document_id, duration_seconds) AS (
            VALUES {history_rows}
        )
        INSERT INTO documents (
            id, organization_id, name, file_path, file_size_bytes, mime_type,
            status, extraction_profile, queued_at, created_at
        )
        SELECT
            history.document_id, '{ORG_A}', 'history-' || history.duration_seconds,
            '{ORG_A}/history-' || history.duration_seconds || '.pdf',
            2097152, 'application/pdf', 'ready',
            '[{{"mode":"native"}}]'::JSONB,
            clock_timestamp() - interval '10 minutes',
            clock_timestamp() - interval '10 minutes'
        FROM history;

        WITH history(ingestion_run_id, document_id, duration_seconds) AS (
            VALUES {history_rows}
        )
        INSERT INTO document_ingestion_attempts (
            ingestion_run_id, document_id, organization_id, worker_id,
            attempt_number, queued_at, started_at, finished_at, outcome,
            device_profile
        )
        SELECT
            history.ingestion_run_id, history.document_id, '{ORG_A}',
            '40000000-0000-0000-0000-000000000001', 1,
            clock_timestamp() - interval '11 minutes',
            clock_timestamp() - make_interval(secs => history.duration_seconds),
            clock_timestamp(), 'succeeded', 'cpu'
        FROM history;

        INSERT INTO documents (
            id, organization_id, name, file_path, file_size_bytes, mime_type,
            status, extraction_profile, queued_at, created_at,
            processing_started_at, progress_percent,
            ingestion_lease_expires_at, processing_ingestion_run_id
        ) VALUES
            ('{PENDING_1}', '{ORG_A}', 'pending-1', '{ORG_A}/pending-1.pdf',
             2097152, 'application/pdf', 'pending',
             '[{{"mode":"native"}}]'::JSONB,
             clock_timestamp() - interval '20 seconds',
             clock_timestamp() - interval '20 seconds', NULL, 0, NULL, NULL),
            ('{PENDING_2}', '{ORG_A}', 'pending-2', '{ORG_A}/pending-2.pdf',
             2097152, 'application/pdf', 'pending',
             '[{{"mode":"native"}}]'::JSONB,
             clock_timestamp() - interval '10 seconds',
             clock_timestamp() - interval '10 seconds', NULL, 0, NULL, NULL),
            ('{PROCESSING}', '{ORG_A}', 'processing',
             '{ORG_A}/processing.pdf', 2097152, 'application/pdf', 'processing',
             '[{{"mode":"native"}}]'::JSONB,
             clock_timestamp() - interval '30 seconds',
             clock_timestamp() - interval '30 seconds',
             clock_timestamp() - interval '30 seconds', 50,
             clock_timestamp() + interval '5 minutes',
             '50000000-0000-0000-0000-000000000001'),
            ('{ERROR}', '{ORG_A}', 'error', '{ORG_A}/error.pdf',
             2097152, 'application/pdf', 'error',
             '[{{"mode":"native"}}]'::JSONB,
             clock_timestamp(), clock_timestamp(), NULL, 0, NULL, NULL);

        INSERT INTO document_ingestion_attempts (
            ingestion_run_id, document_id, organization_id, worker_id,
            attempt_number, queued_at, started_at, outcome, device_profile
        ) VALUES (
            '50000000-0000-0000-0000-000000000001', '{PROCESSING}', '{ORG_A}',
            '40000000-0000-0000-0000-000000000001', 1,
            clock_timestamp() - interval '30 seconds',
            clock_timestamp() - interval '30 seconds', 'running', 'cpu'
        );
        """,
    )

    ids = f"ARRAY['{PENDING_1}'::UUID,'{PENDING_2}'::UUID,'{PROCESSING}'::UUID,'{ERROR}'::UUID]"
    estimates = _json(
        args,
        f"""
        SELECT json_agg(row_to_json(result) ORDER BY result.document_id)::TEXT
        FROM get_document_ingestion_estimates(
            '{ORG_A}', {ids}, 120, 5, 200
        ) AS result;
        """,
    )
    by_id = {str(row["document_id"]): row for row in estimates}
    assert by_id[PENDING_1]["queue_position"] == 1
    assert by_id[PENDING_1]["eta_seconds"] == 100
    assert by_id[PENDING_2]["queue_position"] == 2
    assert by_id[PENDING_2]["eta_seconds"] == 200
    assert by_id[PROCESSING]["eta_seconds"] == 50
    assert by_id[ERROR]["retryable"] is True
    assert by_id[PENDING_1]["eta_sample_count"] == 5
    assert by_id[PENDING_1]["eta_basis"] == "profile_p75"
    assert by_id[PENDING_1]["healthy_worker_count"] == 1
    assert by_id[PENDING_1]["available_capacity"] == 1

    insufficient = _json(
        args,
        f"""
        SELECT row_to_json(result)::TEXT
        FROM get_document_ingestion_estimates(
            '{ORG_A}', ARRAY['{PENDING_1}'::UUID], 120, 6, 200
        ) AS result;
        """,
    )
    assert insufficient["eta_seconds"] is None
    assert insufficient["eta_basis"] == "insufficient_history"

    tenant_leak = _run(
        args,
        f"""
        SELECT count(*) FROM get_document_ingestion_estimates(
            '{ORG_B}', ARRAY['{PENDING_1}'::UUID], 120, 5, 200
        );
        """,
    )
    assert tenant_leak == "0"

    _run(
        args,
        f"""
        UPDATE documents
        SET ingestion_lease_expires_at = clock_timestamp() - interval '1 second'
        WHERE id = '{PROCESSING}';
        """,
    )
    overview = _json(
        args,
        f"""
        SELECT row_to_json(result)::TEXT
        FROM get_document_ingestion_overview('{ORG_A}', 120, 200) AS result;
        """,
    )
    assert overview["queued_count"] == 2
    assert overview["active_count"] == 1
    assert overview["error_count"] == 1
    assert overview["retryable_error_count"] == 1
    assert overview["stalled_count"] == 1
    assert overview["global_queue_depth"] == 3
    assert overview["organization_queue_depth"] == 3
    assert overview["healthy_worker_count"] == 1
    assert overview["stale_worker_count"] == 1
    assert overview["total_concurrency"] == 2
    assert overview["active_jobs"] == 1
    assert overview["available_capacity"] == 1
    assert overview["successful_sample_count"] == 5
    assert overview["p50_processing_seconds"] == 80
    assert overview["p95_processing_seconds"] == 116
    assert overview["throughput_last_hour"] == 5
    assert overview["oldest_queued_age_seconds"] >= 20

    _run(args, "TRUNCATE ingestion_workers;")
    no_worker = _json(
        args,
        f"""
        SELECT row_to_json(result)::TEXT
        FROM get_document_ingestion_estimates(
            '{ORG_A}', ARRAY['{PENDING_1}'::UUID], 120, 5, 200
        ) AS result;
        """,
    )
    assert no_worker["healthy_worker_count"] == 0
    assert no_worker["available_capacity"] == 0
    assert no_worker["eta_seconds"] is None
    assert no_worker["eta_basis"] == "no_healthy_worker"

    print(
        json.dumps(
            {
                "helpers": helper_kinds,
                "pending_eta_seconds": [
                    by_id[PENDING_1]["eta_seconds"],
                    by_id[PENDING_2]["eta_seconds"],
                ],
                "processing_eta_seconds": by_id[PROCESSING]["eta_seconds"],
                "overview": overview,
                "no_worker_eta": no_worker["eta_seconds"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
