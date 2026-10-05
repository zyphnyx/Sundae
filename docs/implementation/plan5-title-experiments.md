# PLAN5 Phase 2B — source title identity evidence

Status: implemented and verified offline. Live database migration, corpus
backfill, and qualification remain pending.

## Failure classes and synthetic evidence

| Failure class | Synthetic examples | Expected behavior |
|---|---|---|
| Upload filename differs from the title printed in the source | `upload-7f31.pdf` → “Aurora Transit Resilience Plan”; `archive-002.pdf` → “คู่มือ ระบบ คลังสินค้า” | Exact presentation-normalized source title selects one authorized document. |
| One printed title belongs to more than one authorized document | Two uploads titled “Northwind Safety Manual”; two uploads titled “คู่มือศูนย์ปฏิบัติการ” | Clarify and show only the matched authorized choices. |
| User explicitly names a document that is absent | “Silver Orchard Procedures”; “คู่มือศูนย์กระจายสินค้าตะวันตก” | Clarify instead of guessing a filename or retrieving an unrelated document. |
| User asks for a topic rather than a document identity | “warehouse continuity practices”; “แนวทางความปลอดภัยโดยรวม” | Search remains bounded to the authorized ready inventory without treating the topic as a title. |
| Identity comes from a stale or unauthorized run | old `doc-a/run-old`; unauthorized `doc-x/run-x` | Inventory exposes only exact `(document_id, active_ingestion_run_id)` pairs already filtered by tenant and bot. |
| Parser/worker boundary loses title provenance | English first-page title with `pymupdf:p1:b0:l0`; Thai spaced first-page title with the same source-block form | Parent reconstructs the same source-observed title and block provenance from the validated worker transport. |

## Storage and publication contract

Migration `029_source_title_identity.sql` adds a run-scoped table with RLS
enabled and direct access revoked from `PUBLIC`, `anon`, and `authenticated`.
Only `service_role` can read it directly and publish through the RPC. The completion RPC validates and
inserts title candidates after claim and staged-chunk checks, then activates
the run in the same transaction. Failed and stale workers cannot publish title
metadata. Old-run identities are deleted only after the replacement run is
active.

## Controlled backfill

`backfill_source_title_identities.py` requires a manifest that pins
`title_identity_version`, one `organization_id`, and each document's current
`active_ingestion_run_id` plus the stored original's SHA-256. Dry-run downloads
and verifies every source hash. It is read-only by default. `--apply` uses
an atomic tenant/run-qualified claim RPC against every pinned run and reprocesses stored
originals sequentially; the old run remains active until the replacement
completion transaction succeeds.

No live backfill or database benchmark was run during implementation.
# Backfill source custody

- Failure class: source replacement between preflight and ingestion, or a competing worker claiming an unpinned queued job.
- Synthetic reproductions: frozen harbor and laboratory sources replaced before the worker download. Neither may parse or publish.
- Fix: atomically queue and claim the backfill in one tenant/run-qualified RPC; preserve its source hash in durable processing metadata across stage updates and crash recovery. Recheck downloaded bytes before parsing.
- The previous active run pointer remains until atomic publication. Ready-only retrieval can temporarily exclude a document while its replacement is processing; schedule the backfill as controlled maintenance before evaluation.

