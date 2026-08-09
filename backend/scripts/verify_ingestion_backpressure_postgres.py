"""Run PR4 admission races against an explicitly local PostgreSQL database.

The target database is destructive test state: this script truncates the
``documents`` and ``ingestion_workers`` fixture tables. It refuses non-loopback
hosts and is intended only for a fresh isolated cluster.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
ORG_A = "00000000-0000-0000-0000-0000000000a1"
ORG_B = "00000000-0000-0000-0000-0000000000b1"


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


def _admission_sql(
    organization_id: str,
    *,
    global_hard: int,
    org_hard: int,
) -> str:
    document_id = str(uuid.uuid4())
    return f"""
        SELECT row_to_json(result)::TEXT
        FROM admit_document_ingestion(
            '{document_id}'::UUID,
            '{organization_id}'::UUID,
            '{{}}'::UUID[],
            'race.pdf',
            '{organization_id}/{document_id}.pdf',
            100,
            'application/pdf',
            NULL,
            '{{}}'::TEXT[],
            clock_timestamp(),
            0,
            {global_hard},
            {org_hard},
            120
        ) AS result;
    """


def _parallel(
    args: argparse.Namespace,
    statements: list[str],
) -> list[dict[str, object]]:
    processes = [
        subprocess.Popen(
            _command(args, statement),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for statement in statements
    ]
    rows: list[dict[str, object]] = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=30)
        if process.returncode != 0:
            raise RuntimeError(stderr.strip() or f"psql exited {process.returncode}")
        rows.append(json.loads(stdout.strip()))
    return rows


def _reason_counts(rows: list[dict[str, object]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row["reason"]) for row in rows).items()))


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
        """
        TRUNCATE documents, ingestion_workers;
        CREATE OR REPLACE FUNCTION pr4_test_slow_admission()
        RETURNS TRIGGER LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'INSERT'
               OR (OLD.status = 'error' AND NEW.status = 'pending') THEN
                PERFORM pg_sleep(0.15);
            END IF;
            RETURN NEW;
        END;
        $$;
        DROP TRIGGER IF EXISTS pr4_test_slow_admission ON documents;
        CREATE TRIGGER pr4_test_slow_admission
        BEFORE INSERT OR UPDATE OF status ON documents
        FOR EACH ROW EXECUTE FUNCTION pr4_test_slow_admission();
        """,
    )

    global_rows = _parallel(
        args,
        [
            _admission_sql(
                ORG_A if index % 2 == 0 else ORG_B,
                global_hard=1,
                org_hard=1,
            )
            for index in range(8)
        ],
    )
    global_depth = int(_run(args, "SELECT count(*) FROM documents;"))
    assert sum(bool(row["admitted"]) for row in global_rows) == 1
    assert global_depth == 1

    _run(args, "TRUNCATE documents;")
    org_rows = _parallel(
        args,
        [_admission_sql(ORG_A, global_hard=10, org_hard=1) for _ in range(8)],
    )
    org_b = json.loads(
        _run(args, _admission_sql(ORG_B, global_hard=10, org_hard=1))
    )
    assert sum(bool(row["admitted"]) for row in org_rows) == 1
    assert org_b["admitted"] is True
    assert int(_run(args, "SELECT count(*) FROM documents;")) == 2

    _run(
        args,
        f"""
        TRUNCATE documents;
        INSERT INTO documents (
            id, organization_id, name, file_path, status,
            processing_stage, error_code, error_message
        ) VALUES (
            '00000000-0000-0000-0000-0000000000e1',
            '{ORG_A}', 'retry.pdf', '{ORG_A}/retry.pdf', 'error',
            'error', 'ORIGINAL_ERROR', 'preserve me'
        );
        INSERT INTO documents (
            id, organization_id, name, file_path, status
        ) VALUES (
            '00000000-0000-0000-0000-0000000000f1',
            '{ORG_B}', 'full.pdf', '{ORG_B}/full.pdf', 'pending'
        );
        """,
    )
    rejected_retry = json.loads(
        _run(
            args,
            f"""
            SELECT row_to_json(result)::TEXT
            FROM retry_document_ingestion_with_admission(
                '00000000-0000-0000-0000-0000000000e1', '{ORG_A}',
                clock_timestamp(), 0, 1, 1, 120
            ) AS result;
            """,
        )
    )
    preserved = _run(
        args,
        """
        SELECT status || '|' || error_code || '|' || error_message
        FROM documents
        WHERE id = '00000000-0000-0000-0000-0000000000e1';
        """,
    )
    assert rejected_retry["reason"] == "INGESTION_QUEUE_FULL"
    assert preserved == "error|ORIGINAL_ERROR|preserve me"

    _run(
        args,
        "DELETE FROM documents WHERE id = '00000000-0000-0000-0000-0000000000f1';",
    )
    retry_sql = f"""
        SELECT row_to_json(result)::TEXT
        FROM retry_document_ingestion_with_admission(
            '00000000-0000-0000-0000-0000000000e1', '{ORG_A}',
            clock_timestamp(), 0, 10, 10, 120
        ) AS result;
    """
    retry_rows = _parallel(args, [retry_sql, retry_sql])
    assert _reason_counts(retry_rows) == {
        "ADMITTED": 1,
        "DOCUMENT_NOT_RETRYABLE": 1,
    }
    assert _run(
        args,
        "SELECT status FROM documents WHERE id = '00000000-0000-0000-0000-0000000000e1';",
    ) == "pending"

    _run(
        args,
        f"""
        DROP TRIGGER pr4_test_slow_admission ON documents;
        DROP FUNCTION pr4_test_slow_admission();
        TRUNCATE documents, ingestion_workers;
        INSERT INTO documents (id, organization_id, name, file_path, status)
        SELECT gen_random_uuid(), '{ORG_A}', 'ready-' || value,
               '{ORG_A}/ready-' || value || '.pdf', 'ready'
        FROM generate_series(1, 5000) AS value;
        INSERT INTO documents (id, organization_id, name, file_path, status)
        SELECT gen_random_uuid(), '{ORG_A}', 'pending-' || value,
               '{ORG_A}/pending-' || value || '.pdf', 'pending'
        FROM generate_series(1, 6) AS value;
        INSERT INTO documents (id, organization_id, name, file_path, status)
        SELECT gen_random_uuid(), '{ORG_A}', 'processing-' || value,
               '{ORG_A}/processing-' || value || '.pdf', 'processing'
        FROM generate_series(1, 4) AS value;
        INSERT INTO documents (id, organization_id, name, file_path, status)
        SELECT gen_random_uuid(), '{ORG_A}', 'error-' || value,
               '{ORG_A}/error-' || value || '.pdf', 'error'
        FROM generate_series(1, 5) AS value;
        """,
    )
    _run(args, "VACUUM ANALYZE documents;")
    queue_counts = _run(
        args,
        f"""
        SELECT
            count(*) FILTER (
                WHERE document_counts_toward_ingestion_capacity(status, file_path)
            ) || '|' ||
            count(*) FILTER (WHERE status IN ('ready', 'error'))
        FROM documents;
        """,
    )
    assert queue_counts == "10|5005"
    global_plan = _run(
        args,
        """
        EXPLAIN (COSTS OFF)
        SELECT count(*) FROM documents
        WHERE document_counts_toward_ingestion_capacity(status, file_path);
        """,
    )
    org_plan = _run(
        args,
        f"""
        EXPLAIN (COSTS OFF)
        SELECT count(*) FROM documents
        WHERE organization_id = '{ORG_A}'
          AND document_counts_toward_ingestion_capacity(status, file_path);
        """,
    )
    assert "idx_documents_ingestion" in global_plan
    assert "idx_documents_ingestion_capacity_org" in org_plan

    no_worker = json.loads(
        _run(
            args,
            f"""
            SELECT row_to_json(result)::TEXT
            FROM evaluate_document_ingestion_admission(
                '{ORG_B}', 50, 100, 20, 120
            ) AS result;
            """,
        )
    )
    assert no_worker["no_healthy_worker"] is True
    assert no_worker["healthy_worker_count"] == 0
    _run(
        args,
        """
        INSERT INTO ingestion_workers (
            worker_id, instance_name, last_seen_at, status,
            concurrency_limit, active_jobs, device
        ) VALUES (
            '00000000-0000-0000-0000-0000000000c1', 'stale-worker',
            clock_timestamp() - interval '121 seconds', 'running', 1, 0, 'cpu'
        );
        """,
    )
    stale_worker = json.loads(
        _run(
            args,
            f"""
            SELECT row_to_json(result)::TEXT
            FROM evaluate_document_ingestion_admission(
                '{ORG_B}', 50, 100, 20, 120
            ) AS result;
            """,
        )
    )
    assert stale_worker["no_healthy_worker"] is True
    _run(
        args,
        """
        INSERT INTO ingestion_workers (
            worker_id, instance_name, last_seen_at, status,
            concurrency_limit, active_jobs, device
        ) VALUES (
            '00000000-0000-0000-0000-0000000000c2', 'healthy-worker',
            clock_timestamp(), 'running', 1, 0, 'cpu'
        );
        """,
    )
    healthy_worker = json.loads(
        _run(
            args,
            f"""
            SELECT row_to_json(result)::TEXT
            FROM evaluate_document_ingestion_admission(
                '{ORG_B}', 50, 100, 20, 120
            ) AS result;
            """,
        )
    )
    assert healthy_worker["no_healthy_worker"] is False
    assert healthy_worker["healthy_worker_count"] == 1

    report = {
        "global_race": {
            "clients": len(global_rows),
            "final_depth": global_depth,
            "reasons": _reason_counts(global_rows),
        },
        "per_org_race": {
            "clients": len(org_rows),
            "org_a_reasons": _reason_counts(org_rows),
            "org_b_admitted": org_b["admitted"],
        },
        "retry_at_capacity": {
            "reason": rejected_retry["reason"],
            "preserved_state": preserved,
        },
        "concurrent_retry": _reason_counts(retry_rows),
        "capacity_predicate": queue_counts,
        "worker_health": {
            "none": no_worker["no_healthy_worker"],
            "stale": stale_worker["no_healthy_worker"],
            "fresh": not healthy_worker["no_healthy_worker"],
        },
        "global_count_plan": global_plan.splitlines(),
        "org_count_plan": org_plan.splitlines(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"PR4 PostgreSQL verification failed: {exc}", file=sys.stderr)
        raise
