# P3 Operations PR5: Queue Visibility and ETA

PR5 adds operational visibility without changing document parsing, OCR,
normalization, chunking, embeddings, publication, or retrieval output.

## Database contract

Apply `backend/sql/028_ingestion_observability.sql` after migrations 026 and
027. It adds one attempt-history index, immutable classification helpers, and
two service-role-only RPCs:

- `get_document_ingestion_estimates` returns tenant-scoped per-document queue
  position, nullable start/finish estimates, worker capacity, and retryability.
- `get_document_ingestion_overview` returns content-free organization and
  global queue aggregates, worker health, recent duration percentiles, and
  one-hour throughput.

The RPCs do not expose filenames, worker identities, extracted text, chunks, or
embeddings. The API verifies organization membership and requires an
organization administrator for the overview endpoint.

## ETA semantics

ETA is a conservative estimate, not a deadline or SLA. Successful attempts are
grouped by document kind (`native`, `scanned`, `image`), size bucket, and worker
device (`cpu`, `cuda`). The calculator uses p75 and falls back in this order:

1. exact kind + size + device;
2. PDF/image family + size + device;
3. device family.

The result stays null and the UI shows “estimating” until the configured minimum
sample count exists. It also stays null when no healthy worker is registered.
For pending work, FIFO jobs ahead and currently available concurrency determine
the start wave. For processing work, reported progress scales the historical
remaining duration.

Configuration:

```text
INGESTION_ETA_MIN_SAMPLES=5
INGESTION_ETA_HISTORY_LIMIT=200
INGESTION_NO_WORKER_GRACE_SECONDS=120
```

## API and UI

Existing document list/status responses now include:

```text
queue_position
estimated_start_at
estimated_finish_at
eta_seconds
healthy_worker_count
available_capacity
retryable
eta_sample_count
eta_basis
```

Estimate lookup is best-effort: if the observability RPC is unavailable,
document reads still succeed with nullable ETA fields. The admin overview uses
`GET /api/documents/ingestion/overview?organization_id=...` and returns `503`
when its operational RPC is unavailable rather than inventing health data.

The Knowledge Base keeps the existing document workflow and adds queue/ETA text
to active jobs plus a compact admin-only operations panel. Retry remains limited
to organization admins and is hidden when the original file is unavailable.
