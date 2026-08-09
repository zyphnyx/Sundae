# P3 Document Ingestion Production Runbook

This runbook operates the separated API and ingestion-worker architecture. It
does not authorize database migrations or deployment by itself; use the normal
change-control process for the target environment.

## Release prerequisites

- Record the current API/worker image tag and configuration.
- Confirm the golden ingestion/retrieval regression passes locally.
- Confirm a recent database backup and storage retention policy.
- Apply additive migrations in order: 026, 027, then 028.
- Confirm the API and worker use the same image/build SHA and compatible lease
  settings.
- Start with CPU concurrency 1, or CUDA concurrency 1 per explicitly assigned
  GPU, until memory and duration telemetry justify a higher value.

Required configuration:

```text
DOCUMENT_INGESTION_RUNTIME=external
DOCUMENT_WORKER_CONCURRENCY=1
DOCUMENT_WORKER_POLL_MIN_SECONDS=0.5
DOCUMENT_WORKER_POLL_MAX_SECONDS=5
DOCUMENT_WORKER_HEARTBEAT_SECONDS=10
DOCUMENT_INGESTION_MAX_CRASH_ATTEMPTS=3
INGESTION_GLOBAL_QUEUE_SOFT_LIMIT=50
INGESTION_GLOBAL_QUEUE_HARD_LIMIT=100
INGESTION_ORG_QUEUE_HARD_LIMIT=20
INGESTION_NO_WORKER_GRACE_SECONDS=120
INGESTION_RETRY_AFTER_SECONDS=30
INGESTION_ETA_MIN_SAMPLES=5
INGESTION_ETA_HISTORY_LIMIT=200
```

## Controlled rollout

1. Deploy the additive migrations before API code that calls their RPCs.
2. Deploy one standalone worker while the API is still in `embedded` rollback
   mode. Database leases prevent duplicate ownership during this canary window.
3. Upload one native PDF and one representative OCR document. Verify they reach
   `ready`, attempt history is finalized, and active chunk-run identity changes
   exactly once.
4. Switch the API to `DOCUMENT_INGESTION_RUNTIME=external` and restart it.
5. During a canary ingestion, restart only the API. The worker-owned job must
   continue and finish without a new ingestion attempt.
6. Observe at least one lease/heartbeat interval, then add replicas only if CPU,
   RAM/VRAM, queue age, and error rate are healthy.
7. Enable normal traffic and keep the previous image/config available through
   the rollback window.

The Compose worker intentionally has no `container_name`, so CPU replicas can be
added with:

```powershell
docker compose up -d --scale ingestion-worker=2 ingestion-worker
```

Do not scale multiple CUDA workers onto one GPU unless each process has an
explicit device assignment and measured peak VRAM headroom. Every process loads
OCR and embedding models independently.

## Health and alert policy

Use the organization-admin overview API for UI visibility and platform metrics
from worker/admission structured logs for centralized alerts.

| Signal | Warning | Critical / action |
|---|---:|---:|
| Healthy workers | — | 0 for longer than grace period: restore or roll back worker runtime |
| Global queue depth | above soft limit for 5 min | 80% of hard limit: scale or reduce admission pressure |
| Oldest queued age | greater than 2 × recent p95 | greater than 15 min with capacity: investigate stuck claims/resources |
| Stalled jobs | any for 2 checks | increasing count: inspect worker crashes and lease renewal |
| Error ratio | over 10% for 15 min | parser/indexing error spike: stop rollout and compare build/config |
| Throughput | 0 for 5 min while queue > 0 | verify registry, claims, database/storage/model dependencies |

ETA is deliberately null below the minimum history threshold or without a
healthy worker. Do not alert on a null ETA alone.

## Incident triage

1. Check healthy/stale worker count and available capacity.
2. Distinguish a full queue (`429`) from no healthy worker and from an expired
   processing lease.
3. Check structured events for admission rejection, claim failure, heartbeat
   failure, crash-attempt exhaustion, and publication failure.
4. Confirm API and worker build SHA/config match.
5. For one errored document, preserve its error code and attempt history before
   using the admin retry action. Retry is a compare-and-set transition and only
   works when the original file still exists and capacity admits it.
6. Never repair a stuck job by editing chunks or active run IDs manually.

## Rollback drill

1. Stop standalone workers gracefully so no new claims are taken.
2. Set the API to `DOCUMENT_INGESTION_RUNTIME=embedded` and restart it.
3. Wait at least the configured ingestion lease duration for any interrupted
   standalone claim to expire.
4. Verify the embedded compatibility consumer reclaims unfinished work and no
   document has two active publications.
5. Upload a canary document, verify it reaches `ready`, then record the drill
   time, image/config, attempt IDs, and outcome.

The schema is additive and should not be rolled back during an operational
incident. Once stable, either remain in embedded mode while investigating or
redeploy the previous external-worker image.

## Local release evidence

Run from the repository root with local-only credentials:

```powershell
backend\venv\Scripts\python.exe -m pytest --basetemp=.pytest-tmp-p3
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
docker compose config
```

Run the scheduler scaling harness from `backend/` so the application package is
on the module path:

```powershell
venv\Scripts\python.exe -m scripts.verify_ingestion_worker_scaling
```

Execute `verify_ingestion_observability_postgres.py` only against an isolated
loopback PostgreSQL fixture. The script rejects non-loopback hosts. Production
CPU/GPU smoke tests and the rollback drill must be recorded in the target
environment because local synthetic timing cannot validate production model
memory, storage latency, or orchestration behavior.
