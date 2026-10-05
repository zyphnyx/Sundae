# PLAN5 Phase 2B — source title identity evidence

Status: implemented and verified offline; migration 029 and its forward ACL
correction are deployed to the explicitly approved shared maintenance project.
The pinned nine-document corpus backfill stopped before its first publication.
The old published run was verified and restored; the worker boundary repair is
verified offline and ready for a separately recorded resumption. Qualification
remains pending.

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

The source-pinned Phase 1 diagnostic pair finished before maintenance. Its
original runtime and corpus captures remain unchanged.
# Backfill source custody

- Failure class: source replacement between preflight and ingestion, or a competing worker claiming an unpinned queued job.
- Synthetic reproductions: frozen harbor and laboratory sources replaced before the worker download. Neither may parse or publish.
- Fix: atomically queue and claim the backfill in one tenant/run-qualified RPC; preserve its source hash in durable processing metadata across stage updates and crash recovery. Recheck downloaded bytes before parsing.
- The previous active run pointer remains until atomic publication. Ready-only retrieval can temporarily exclude a document while its replacement is processing; schedule the backfill as controlled maintenance before evaluation.

## Deployed privilege correction

- Live verification after migration 029 found that Supabase default privileges
  grant direct table writes to `service_role`. `GRANT SELECT` alone does not
  remove those inherited default grants. The disposable minimal schema did not
  reproduce this project configuration.
- Preserve applied migration 029 and its checksum. A CLI-generated forward
  migration, registered as `20261005_0004`, explicitly revokes every direct
  `service_role` privilege before restoring SELECT. Guarded SECURITY DEFINER
  RPCs retain execution and owner privileges for atomic publication.
- Actual service-role insertion attempts in synthetic harbor/laboratory domains
  fail with insufficient privilege and roll back. Live checks confirm SELECT
  and RPC execution remain enabled; INSERT/UPDATE/DELETE/TRUNCATE are denied.
  Anonymous/authenticated reads and RPC execution remain denied, with RLS on.
- Both forward checksums pass. Focused migration checks: 12 passed, two unchanged
  historical checksum failures, zero real HTTP. No historical checksums were
  rewritten. The nine approved originals and full old chunk/vector metadata
  are preserved privately before backfill.
- Security advisor's RLS-without-policy informational notice is intentional:
  client roles have no grants and this metadata is backend-only. See the
  [Supabase advisor explanation](https://supabase.com/docs/guides/database/database-linter?lint=0008_rls_enabled_no_policy).

## Worker table/RPC boundary repair

- Failure class: RPC-only title metadata was spread into the document progress
  PATCH. PostgREST correctly rejected the nonexistent `documents.title_identities`
  column (`PGRST204`) after successful parsing, before embedding or publication.
  Changing the schema cache or adding a document column would conceal the wrong
  ownership boundary.
- Reproduction: harbor inspection and greenhouse calibration sources both fail
  through the real asynchronous PostgREST builders and mocked HTTP transport.
  The mock enforces the deployed document column contract rather than accepting
  arbitrary caller dictionaries. Both reproduce the observed error in 1.12 s.
- Repair: project only the six document parser fields into the progress row.
  Preserve the complete title candidates for `p_title_identities` on the guarded
  completion RPC, including source block/page and extractor provenance. Verify
  document/tenant/worker/run filters on every progress update. Empty-title
  variants in both synthetic domains also complete without inventing candidates.
- Validation: 105 focused ingestion, parser and title tests pass; zero real HTTP,
  zero blocked HTTP attempts. Evaluation leakage scan passes unchanged.
- Maintenance recovery: the first failed replacement never activated. Its old
  parent/child row hashes, vectors and metadata exactly match the private backup.
  Restore readiness only with the original tenant and active run still matching,
  with no active claim. All nine authorized development documents are ready.
  Preserve the failed attempt's logs and manifest; record resumption separately.

