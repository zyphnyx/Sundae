# P3 Core Document Ingestion Runtime

P3 Core changes the execution boundary only. `documents` remains the durable
queue, and `process_document_job()` remains the canonical transformation and
publication path.

## Target runtime

1. Apply `backend/sql/026_external_ingestion_workers.sql` through the normal
   controlled database release process.
2. Set `DOCUMENT_INGESTION_RUNTIME=external` for the API and worker image.
3. Run the API with its existing command.
4. Run one or more workers with `python -m app.ingestion_worker`.

The worker claims only when a whole-job concurrency slot is free. An explicit
`DOCUMENT_WORKER_CONCURRENCY` overrides the default. Without an override, CUDA
uses one job and CPU uses `available CPUs / DOCLING_NUM_THREADS`, capped at four
jobs per process to limit OCR/embedding memory pressure.

Do not scale multiple processes on one GPU until per-process OCR and embedding
model memory has been measured.

## Rollback

1. Stop standalone workers so they stop claiming new jobs.
2. Set the API to `DOCUMENT_INGESTION_RUNTIME=embedded` and restart it.
3. Allow leases owned by stopped workers to expire. The compatibility consumer
   recovers pending and expired jobs through the existing exact-claim RPC.

No schema rollback or queue migration is required. Active published chunk runs
remain visible while replacement attempts are pending or abandoned.

Embedded mode is a temporary rollout path. Remove it after the external worker
has completed the production-hardening/load phase and rollback has been proven
in the target environment; that removal is intentionally deferred beyond P3
Core.

## Cancellation bound

Deleting a document removes its database row and staged chunks immediately from
the publication perspective. A running worker sees the missing row at its next
job heartbeat and cancels the isolated parser task. With the default settings,
the normal detection bound is one 30-second job-heartbeat interval (excluding a
database/network outage).

## Operations extensions

- PR4 queue admission and `429` backpressure are documented in
  `docs/p3-pr4-backpressure.md`.
- PR5 queue position, conservative ETA, aggregate admin visibility, and UI are
  documented in `docs/p3-pr5-ingestion-observability.md`.
- PR6 load/scaling checks, alert thresholds, rollout, incident handling, and
  rollback drill are documented in `docs/p3-production-runbook.md`.

Embedded mode remains the explicit rollback path. Removing that compatibility
mode is a later cleanup decision after the target environment has accumulated
enough external-worker operating history; it is not required to complete P3.
