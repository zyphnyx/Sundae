# P3 Operations PR4: Ingestion Backpressure

PR4 keeps PostgreSQL `documents` as the only queue and adds admission control;
it does not change worker claims, leases, parsing, OCR, chunking, embeddings, or
retrieval.

## Capacity contract

The canonical SQL predicate is:

```sql
status IN ('pending', 'processing') AND file_path IS NOT NULL
```

`ready` and `error` documents do not consume queue capacity. Upload and manual
retry both call service-role-only RPCs from migration
`027_ingestion_backpressure.sql`. A single transaction-level advisory lock
serializes each short capacity decision plus its insert/update, preventing
global and per-organization oversubscription.

The per-organization partial index supports tenant counts. The existing FIFO
partial index and the new index both cover only unfinished durable jobs, so the
global count scans the small active queue rather than historical documents.

## HTTP behavior

- Below or above the soft threshold, accepted uploads retain the existing
  `202 Accepted` response body.
- A global hard-limit rejection returns `429`, error code
  `INGESTION_QUEUE_FULL`, and `Retry-After`.
- A per-organization hard-limit rejection returns `429`, error code
  `INGESTION_ORG_QUEUE_FULL`, and `Retry-After`.
- `Retry-After` is a deterministic retry policy, not an ETA.
- When a final post-upload admission is rejected, the just-uploaded object is
  removed. Cleanup failure is logged without replacing the original `429` or
  creating a document row.
- Rejected retries leave the existing error document unchanged. Concurrent
  retries can transition it only once.

## Worker-health signal

In external-worker mode, an accepted/rejected admission emits a structured
`no_healthy_ingestion_worker` warning when no `running` registry row has a
heartbeat inside the configured grace window. This condition does not itself
reject work; the hard limits remain the safety boundary. Embedded rollback mode
does not emit this registry-based warning.

## Configuration

```text
INGESTION_GLOBAL_QUEUE_SOFT_LIMIT=50
INGESTION_GLOBAL_QUEUE_HARD_LIMIT=100
INGESTION_ORG_QUEUE_HARD_LIMIT=20
INGESTION_NO_WORKER_GRACE_SECONDS=120
INGESTION_RETRY_AFTER_SECONDS=30
```

Apply migration 027 through the normal controlled release process before
deploying the matching API. Do not invoke the new API code against a database
that lacks its RPCs.

Queue position, ETA, and the admin overview/UI are implemented by migration 028
and documented in `docs/p3-pr5-ingestion-observability.md`. Production rollout,
scaling verification, alerts, and rollback are in
`docs/p3-production-runbook.md`.
