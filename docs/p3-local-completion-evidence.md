# P3 Local Completion Evidence

Date: 2026-08-10 (Asia/Bangkok)

Scope: local implementation and validation only. No Supabase Cloud write,
document re-ingestion, production migration, deployment, or remote mutation was
performed.

## Automated validation

| Check | Result |
|---|---|
| PR5 observability + document-route focused pytest | 29 passed in 1.86s |
| Complete P3 contract pytest set | 93 passed in 2.27s |
| Complete backend suite | 698 passed, 0 failed, 0 errors, 0 skipped in 49.71s; exit 0 |
| P3 frontend file-scoped ESLint | exit 0 |
| Frontend production build | exit 0 |
| Docker Compose config parse | exit 0 |
| Scoped Git whitespace check | exit 0 |

The complete frontend lint command still reports 17 errors and 4 warnings in
pre-existing, non-P3 files (`DashboardPage.tsx`, `OrganizationPage.tsx`,
`WebChatPage.tsx`, `DangerZonePage.tsx`, `ProfilePage.tsx`, and
`ResetPasswordPage.tsx`). P3 files are clean and no unrelated page was modified
to hide that debt.

## Executed PostgreSQL behavior

Migration 028 was applied after 027 to a fresh PostgreSQL 17 cluster bound only
to `127.0.0.1`. The executable harness confirmed:

- classification: image, scanned, native, 1–10 MB, CUDA, and CPU;
- tenant-scoped FIFO queue positions 1 and 2;
- pending ETAs of 100 and 200 seconds with one free slot across concurrency 2;
- processing ETA of 50 seconds at 50% progress;
- null ETA and `no_healthy_worker` when registry capacity disappears;
- null ETA below the minimum history sample count;
- overview counts for queued, active, error, retryable, and stalled jobs;
- p50/p95 durations of 80/116 seconds and one-hour throughput of 5;
- no rows when an organization requests another tenant's document ID.

The isolated cluster was stopped and deleted after the run.

## Scheduler scaling behavior

The deterministic harness used the production `DatabaseIngestionWorker`
scheduler with an atomic in-memory claim source and 12 synthetic jobs:

| Workers | Elapsed | Max active | Duplicate starts/completions |
|---:|---:|---:|---:|
| 1 | 0.7370s | 1 | 0 / 0 |
| 2 | 0.3694s | 2 | 0 / 0 |

Observed speedup: 1.995×. Per-worker whole-job concurrency remained 1.

## Remaining target-environment gate

The production canary, CPU/GPU memory smoke test, alert wiring, and rollback
drill require deployment authority and real infrastructure. Their exact steps
and evidence checklist are in `docs/p3-production-runbook.md`; they were not
simulated as remote success during this local-only implementation.
