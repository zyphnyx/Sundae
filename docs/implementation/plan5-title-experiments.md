# PLAN5 Phase 2B — source title identity evidence

Status: implemented and verified offline; migration 029 and its forward ACL
correction are deployed to the explicitly approved shared maintenance project.
The resumed nine-document backfill published all nine replacement runs with
matching source hashes, chunk hashes and 1024-dimensional vectors. Subsequent
identity inspection found generated layout markers among the candidates. All
37 candidate rows were preserved privately and quarantined; all nine documents
remain ready. The versioned extractor repair passes offline checks; corrected
publication remains pending. Qualification remains pending.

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

## Generated layout markers misclassified as printed titles

- Failure class: the v1 extractor treated `structural_owner` as proof of a
  heading, although the canonical parser uses it for table and column ownership.
  Its lowercase-only marker filter missed `[Table ...]`, and examining the first
  three lines promoted ordinary body text. Live inspection found 15 generated
  table markers among 37 candidates. This is an identity defect, independently
  of the successful source/vector publication; no benchmark improvement is
  inferred.
- Two synthetic domains, harbor inspection and orchard irrigation, each put a
  table before a printed title, body text in a later column, and an explicit
  heading. Two column-wrapper cases and one rejected opening-prose case complete
  the reproduction. All five tests failed before the repair.
- `source-title-v2` skips table units case-insensitively, removes generated
  column wrappers, and takes only the first printed opening line or explicit
  Markdown headings. Layout ownership alone supplies no heading evidence.
  Source blocks, pages, order and candidate budgets remain unchanged. No
  document-specific aliases or evaluation literals are introduced.
- Intentional contract change: worker provenance fixtures expect v2, current
  manifest validation fixtures use the current extractor version, and a separate
  test rejects v1 manifests. Applied SQL, historical manifests and checksums are
  preserved.
- Validation: 111 focused ingestion, parser and title tests pass, with zero real
  or blocked HTTP requests.
- Authorized corrected maintenance completed at 2026-10-05T12:40:41+00:00,
  pinned to `ea29126d1b413c71830d9fd2dcf47fdd324b04c6`. Read-only verification
  confirms all nine authorized documents ready on replacement active runs,
  unchanged original PDF hashes, consistent canonical/embedding hashes,
  parent/child integrity and 1,024-dimensional vectors. Three source-observed
  candidates in three documents have active-run, page-one and block provenance;
  no generated table/row/column markers or stale title rows remain.
- Preserve each attempt, the quarantined v1 snapshot and both rollback backups
  privately. Missing title candidates remain missing; successful publication
  does not establish document-selection accuracy or justify fabricated aliases.
- A new full authorized-corpus format-2 freeze contains nine documents, actual
  observed schema/RLS/ACL evidence and served model/runtime/hardware hashes,
  with no capture failures. It does not retroactively qualify Phase 1.

## Printed identity must preserve the overview request

- Failure class: overview normalization recognized only upload filenames and
  ran before the server corrected a model's document guess. A printed-title-only
  planner draft could replace the summary request and turn the title into a
  content subject required in every paragraph.
- Harbor inspection and orchard calibration each reproduce this with both a
  correct and incorrect model document ID. All four assertions fail before
  correction. Two actual-content-subject controls must remain unchanged.
- After authoritative identity selection, normalize active-run printed titles
  and filename/stem surfaces together. Restore the original overview request
  when the draft contains identity alone; remove only an identity-only subject.
  Preserve real content topics and explicit document scope.
- Validation: 70 focused title/semantic-planner checks pass, zero real or
  blocked HTTP. The already running paired diagnostic stays pinned to its
  earlier isolated candidate and does not measure this subsequent change.

## Page furniture is not document identity

- Failure class: a page counter at the start of page one could be treated as
  its title and consume the opening position, hiding the real printed title.
- Harbor annual-review and Thai orchard-guide sources exercise a leading
  English page counter and a decorated trailing Thai page counter. Both
  preserve the actual title and its source block.
- Reuse the existing overview document-artifact rule with a page-counter cue;
  filter furniture before deciding which printed opening line is eligible.
  Keep ordinary printed titles and layout-marker handling intact. This is a
  generic rejection, not an alias or document-specific repair.
- Validation: 49 focused title, parser-transport and layout checks pass with
  zero real/blocked HTTP. Existing publication remains pinned to its actual
  ingestion source; new extraction behavior is not retroactively attributed to
  that run or the active diagnostic pair.

## Inventory retains title extractor custody

- Failure class: inventory loading omitted `extractor_version`, and identity
  serialization replaced observed provenance with the current version constant.
  Known-bad, missing or unknown metadata could appear to be current identity.
- Six real PostgREST-transport reproductions in harbor/orchard domains expose
  v1, missing and unknown-future candidates before the fix. Two current-version
  controls still match; two actual persisted-plan round trips preserve version
  and reject subsequently stale metadata.
- Select and preserve the actual extractor version. Expose only supported
  current identities from exact active runs, including inventory prompt,
  matching, overview normalization and stored-plan reconstruction. Unverified
  additive metadata remains excluded while authorized filename inventory works.
- Validation: 98 title, planner, persistence, real retrieval/helper and ownership
  checks pass, zero real/blocked HTTP. The existing active-run transport fixture
  now explicitly supplies current extractor provenance; its authorization,
  stale-run and cross-pair expectations are unchanged.

## Thai title boundaries are identity evidence

- Failure class: Thai title matching had no word-boundary checks and joined
  every Thai query word. A shorter printed identity could be a prefix or suffix
  of another requested name and still grant document ownership.
- Harbor-company and orchard-center synthetic names each reproduce both
  collisions; all four selection assertions fail before correction. Exact
  delimited names with inter-character presentation spacing still select and
  prove ownership in both domains.
- Preserve query separators and require Thai/Latin/digit boundaries around the
  full identity. Allow presentation whitespace within the Thai title itself;
  use the same rule for query-based document ownership. No fuzzy segmentation,
  name aliases or score margins are added.
- Intentional safety change: an unsegmented Thai query alone no longer proves
  where a document name starts or ends. Its original scenario is retained as a
  rejection regression; the printed-title positive fixture uses a separator.
  Unproven references require clarification rather than substring selection.
- Validation: 98 focused identity, provenance, planner, real retrieval/helper
  and finalizer ownership checks pass, zero real/blocked HTTP. New development
  evidence must assess the answerability effect; no quality gain is claimed.

## Named references cannot become topical summaries

- Failure class: when the planner omitted `scope.document`, an unmatched
  document-specific overview discarded the guessed document ID and broadened
  retrieval to the authorized inventory. No evidence proved the requested
  identity. Incidental titles elsewhere in the question could also replace it.
- Harbor emergency and orchard nutrient reproductions each expose the missing
  scope with a declared named reference and with no reference declaration.
  Two literal-span reproductions fail separately before validation. Genuine
  topical controls keep their original bounded-retrieval expectations.
- The semantic contract now declares named/deictic/topical/none reference kind.
  Named text must be a complete literal user-query span; exact normalized
  filename/title equality and bounded occurrence prove selection. Preserve that
  named scope for ownership. An incidental title cannot override the requested
  name. Missing proof clarifies; genuine topical summaries remain bounded.
- Live model responses require the reference object. Missing/malformed output
  fails the planner contract without increasing its retry count or deadline.
  Older in-memory decisions retain compatibility but an unspecified overview
  cannot authorize broad retrieval. Existing topical and single-document
  deictic fixtures explicitly declare their meanings; output expectations stay
  unchanged. Clarification offers Thai/English document or topic choices.
- Validation: 125 reference, title/provenance, planner, ownership and real
  retrieval/helper checks pass with zero real/blocked HTTP. Named exact-title,
  incidental-title, current-scope and one-attempt failure controls are retained.
  Served planner behavior and development answerability remain unmeasured for
  this subsequent source; the active pair stays on its earlier frozen candidate.

## Served planner contract characterization

- One fresh eight-case local qwen3.5:9b probe on `6439c61` exercises known
  and unknown printed titles, topical summaries and single-document deictic
  references in two synthetic domains. Only three cases complete as intended.
  Four fail at confidence parsing (`high` or null); one fails literal reference
  validation because the model invents an inventory title for a topical query.
- The returned reference objects are present in all eight cases. Title guards
  reject the invented reference; no authorization or confidence parser is
  relaxed. The first divergence is model-contract compliance, before retrieval.
- Clarify the existing numeric confidence and array requirements in the prompt,
  and explicitly keep topical requests free of invented document names. No
  aliases, extra retries, new deadline or evaluated-document strings are added.
  Preserve the original served probe; a subsequent characterization measures
  this changed instruction rather than replacing its failed observations.

## Topical scope follows user identity proof

- The revised typed prompt produces seven intended results in eight fresh
  served synthetic cases. Confidence violations are gone. The remaining
  orchard topical request declares `topical` correctly but proposes an unwritten
  inventory title in `scope.document`; the server treats that guess as an
  explicit document request and incorrectly clarifies before retrieval.
- Harbor and orchard reproductions each fail through the real planner-to-plan
  boundary. Named-title controls retain their scope. For declared topical
  requests with no proven identity, discard proposed document scopes absent
  from the user query; preserve a written unknown name so it still clarifies.
  Existing overview normalization removes a guessed title-only subject, while
  the content question and bounded authorized retrieval stay intact.
- This removes an unsupported scope proposal, without weakening exact name,
  source ownership or independent semantic review. No alias, name exception or
  retry is added. Validation: 121 focused checks pass with zero real/blocked
  HTTP, including unknown-written-name controls. A fresh served characterization
  of the two changed topical cases produces both intended bounded plans.
  Earlier named/deictic observations remain unchanged; this does not establish
  development accuracy.

## Served quote fragment path

- Eight non-evaluation harbor/orchard drafts pass through the real resolver,
  claim guards and local semantic reviewer: all eight intended decisions match.
  Ordered exact fragments support the full qualified claim; an unresolved
  nonessential fragment can be dropped after review of surviving evidence and
  surrounding context. Missing a required condition is rejected; reversed
  fragments are rejected before semantic review.
- This measures finalization of injected drafts, not generation, retrieval or
  development accuracy. The original failed probes and diagnostic outputs stay
  immutable; production evidence boundaries and semantic review remain enabled.

## Persisted page counters cannot identify documents

- Failure class: ingestion excluded page counters, but persisted current-version
  identities could still reach inventory prompts, restored plans and direct
  identity matching. Loading metadata must enforce the same generic rule.
- English harbor and Thai orchard synthetic cases exercise both counter
  rejection and valid printed-title controls through real PostgREST transport,
  persisted-plan restoration and direct matching. Reuse the existing document
  artifact predicate; retain active-run, extractor-version and authorization
  requirements. No identity version, alias or corpus content is changed.
- Validation: 78 focused title, planner, reference, real retrieval/helper and
  ownership checks pass, with zero real or blocked HTTP requests. The published
  corpus already excludes counters; this closes a generic persisted-input path.

