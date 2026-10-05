# PLAN5 implementation experiments

## Integration baseline — 2026-10-04

- Source: `445b7eb` plus six files preserved privately before edits; four task commits followed by merge `6b3a1cf` of `200f312`.
- Merge is source-equivalent to the preserved working tree. The evaluator conflicts retain source provenance, cached-judge validation, and holdout disclosure restrictions.
- Full offline baseline: 2,453 passed, eight failed; zero real HTTP requests. Private XML and transport logs: `scratch/plan5-implementation-20261004/`.
- Existing failures: readiness locked runtime, LINE section followup, two migration lineage assertions, production-route fixture, and three scalar qualification-boundary tests.
- These failures remain correctness risks, especially scalar qualification preservation; they are not quality qualification evidence.

## Outcome reporting

- Failure class: final operational failure misclassified as factual refusal; delivered partial/degraded facts excluded from answered-negative accounting.
- Reproduction: the harness infers refusal from strategy/messages and requires acceptance `pass` for answered; lean finalization maps generation/review failures to insufficient evidence.
- Disproof: a successful automatic retry must retain ANSWERED/REFUSED; a degraded factual answer must still count as answered.
- Experiment: synthetic harbor and laboratory responses, final protocol errors, recovered attempts, partial scope, and all contract outcomes. Test the shared classifier through finalization and benchmark scoring.
- Expected effect: corrected accounting, no claim of model accuracy improvement.

## Qualification preparation

- Failure class: absent provenance/adjudication or repeated holdout use can authorize a release without independent evidence.
- Experiment: aggregate-only synthetic paired runs with missing, mismatched, failed, and complete evidence. Never read private holdout case text.
- Missing external prerequisites leave qualification pending; deterministic tests cannot qualify lean.

## Review and presentation integrity

- Failure classes: expanded ellipsis evidence exceeds the existing evidence cap; incomplete fragments bypass semantic review; reviewer cardinality or source quality is reported as successful acceptance.
- Synthetic reproductions: harbor and laboratory quotes with omitted qualifiers, ambiguous roles, too many fragments, malformed review arrays, and skipped review. Expanded evidence retains separate spans and original source context; incomplete omission recovery requires semantic review.
- Rendering wording intentionally follows Thai/English request language. Generation capacity, review capacity, malformed response, timeout, transport, and generic system failure have distinct operational messages. SSE completion adds the shared outcome field.
- Full comparison on the first candidate: 2,548 passed, 12 failed, zero real HTTP. Three new assertions retain the superseded wording/SSE contract; E1's historical manifest needs separate custody after additive migrations.

## Characterization oracle correction

- Hypothesis: the three scalar boundary failures omit safety qualifications.
- Falsification: real source binding retains the entire paragraph; the final answer retains both sentences with citations and bullet formatting between them. The raw substring oracle wrongly reports missing content.
- Change: normalize citation placement, list markers, and whitespace for lexical assertions, preserving words and order. Two new harbor/laboratory examples also reject actual qualifier omission. No expected factual values or production gates change.
- Existing readiness fixture passes a lockfile-prefixed digest where Ollama's API supplies bare hexadecimal; fix the fake transport representation. The production-route fixture must supply the semantic plan at the added planner boundary instead of accidentally attempting real HTTP.
- Preserve E1's original manifest bytes and expected hash unchanged in a frozen fixture; forward migration registration can then evolve independently.

## Source-free delivery telemetry

- Failure class: the channel metadata helper labels reconstruction details as operational telemetry but serializes claim/source spans and canonical drafts.
- Synthetic reproductions: private harbor permit and laboratory release evidence with raw model data inserted into token/budget records.
- Public projection retains codes, verdict flags, counts, and timings. Private reconstruction has a separate explicit helper; Web/SSE/widget/LINE persist the public projection. Private evaluation traces remain detailed.

## Database validation and declared schema provenance

- Disposable PostgreSQL 17.5 validation applied migration 029 unchanged against minimal synthetic tables and the exact SQL022 claim function. Service-only privileges, actual RLS hiding, tenant/run rejection, failed-page rollback, atomic claim rollback, durable source pin, active publication, and superseded-row cleanup passed. Private synthetic SQL/logs are under the implementation scratch folder.
- This test does not replay the full historical migration lineage. Existing historical checksum anomalies remain unresolved and must not be rewritten.
- The user supplied `backend/migrations/manifest.json` as schema provenance and approved diagnostic measurement. Record its declared fingerprint separately; a repository manifest is not an observation of deployed DDL/RLS. Formal qualification remains pending.

## Phase 0 private tracing

- Immutable historical raw/report artifacts remain unchanged. All 33 cases have private stage records; all 13 answerable quote refusals are traced separately. Parent membership diagnostics are observations, not proof of source-unit or semantic support.
- Retry/protocol failures, unsupported numbers, empty context, and answered negatives remain separate. Human adjudication is pending; no historical replay is promoted to a live score.

## Measurement and artifact custody

- The first source-pinned Phase 1 legacy process stopped after 28/33 generations. Its raw checkpoint is preserved without reclassification as a complete run. Missing process identity and a stale console timestamp establish interruption; no score is claimed from it.
- Failure classes: successful judge failover loses retry counters; legacy batch retries are omitted; source hashes use incompatible path roots or omit SQL; unknown preliminary outcomes become permanent qualification vetoes.
- Synthetic checks exercise harbor/laboratory key failover, mixed recovered legacy retries, immutable artifact tampering and strict source-free projections. Generation latency excludes independent judge calls but includes all serving retries. Candidate source hashes use repository-relative names and normalized line endings, retaining raw hashes separately.
- Qualification requires original-judgment and human-attestation bindings. Preliminary assessment is advisory; independent relative improvement is enforced on final holdout. Neither source hashes nor synthetic passing bundles constitute human approval.
- Forward migration checksum uses the runner's source-path-prefixed canonical payload, separately from the raw SQL byte hash used during disposable PostgreSQL testing. Historical checksums remain unchanged.
- Full integration comparison: 2,587 passed, three failed, zero real HTTP. Remaining original failures are LINE explicit-section grounding and two historical migration-lineage checks. New artifact CLI checks are verified separately after this comparison.
- Actual collector/Git-tree comparison found `models/` excluded two existing application schema files. Restore only `backend/app/models/*.py` to version control, preserving their bytes and keeping model weights ignored. Do not hide uncaptured executable source by weakening the manifest predicate.

## Corpus fingerprint completeness

- Failure class: a corpus pin covering original PDFs and chunk text can miss changed embeddings, layout/role metadata or active title identities while retrieval and grounding behavior changes.
- Falsification: identical harbor/laboratory source text with exchanged vector components or reviewer/approver metadata must have different corpus fingerprints. JSON key order alone must not change them.
- Capture version 2 hashes full indexed parent/child rows, source document identity and active-run title rows while retaining source-free public projections. Missing title storage is an explicit capture failure. This new format requires a new controlled corpus freeze; it is not retrospectively substituted into the existing Phase 1 diagnostic capture.
- Validation: 62 capture/measurement tests pass with zero real HTTP. No additional live capture or model generation is triggered by this change.

## M1 retry contract parity

- Failure class: the private M1 utility counts a boolean for an obsolete lean-only trace key, hiding current lean retries and legacy batch retries.
- Reproduction: synthetic harbor two-attempt lean recovery and laboratory three-attempt legacy batch recovery both report zero attempts. A no-retry observatory case checks that no recovery rate is invented.
- Source trace: outcome classification already uses the shared final contract; the independent retry expression bypasses its counters. Reuse the shared retry projection and report recovered attempts, reasons and rate without changing outcomes or original artifacts.
- Validation: the three synthetic tests fail before correction; 83 focused diagnostics and shared outcome/benchmark tests pass after correction with zero real HTTP. Live Phase 1 generation remains pinned to its original source.

## Forward migration characterization

- The full comparison's three failing test node IDs also failed in the original baseline. However, the legacy-lineage test first failed on a newly stale version inventory after the intentional additive `20261005_0003` registration, before reaching its inherited checksum assertion.
- Update both lineage inventories to include that intended forward migration. Keep every historical checksum and its expected test value unchanged. Independently verify the new migration's registered source and canonical checksum in both manifests.
- Focused migration results: seven passed, two failed, zero real HTTP. Both remaining failures now reproduce the original legacy `7abd…` versus `21a5…` and clean-bootstrap `5775…` versus `c222…` checksum discrepancies. Historical migration lineage remains unresolved.

## Diagnostic serving completion and schema custody

- Observed Phase 1 lean output has all 33 completed judgments but two unrecovered serving errors. Its incomplete-report warning incorrectly blames missing judgments. Print serving completion, final errors and judge completion separately; preserve the original report unchanged.
- Synthetic harbor/laboratory runs exercise the real measurement CLI with all judgments complete and a final serving failure. The gate-compatible aggregate still rejects reliability; the warning identifies the actual missing serving result. Focused reporting/diagnostic checks: 62 passed, zero real HTTP.
- The schema capture imports `backend/scripts/migrate.py`; include that actual fingerprint implementation in the shared collector/Git-source predicate instead of leaving an executable provenance dependency unpinned.
- Actual Git/collector comparison then detected that the source enumerator still omitted this script despite the updated predicate. Add it to enumeration and test actual raw/canonical file hashes through the real collector; a predicate-only assertion cannot establish capture coverage.
- The connected Supabase project matches the approved runtime URL. A read-only repeatable-read catalog capture observed deployed relations, columns, function definitions/ACLs, RLS flags/policies, indexes, constraints and triggers after Phase 1. Retain complete evidence privately. This later observation cannot retroactively qualify earlier captures. Source-title storage is absent; no deployed DDL or corpus backfill was performed.

## LINE generation handoff characterization

- The inherited section-followup fixture passed bare model prose directly to finalization and omitted the real generator contract. It did not prove a production grounding defect.
- Preserve its original explain/selection scenario and add an explicit summary/synthesis scenario in two unrelated returns/laboratory domains. Both exercise real planning, navigation, generation handoff and finalization with only model transport mocked.
- Exact source-span bindings seed synthetic retrieval. Selection uses server-rendered source units; synthesis requires the actual producer's canonical draft and supported proof. No proof objects or production exceptions are fabricated.
- All source boundaries, unrelated-history isolation, facts, citations and document identity assertions remain. Seven focused tests pass with zero real HTTP. The remaining two migration checksum discrepancies are unchanged.

## API-only deployed schema custody

- Failure class: the approved environment exposes Supabase APIs but has no
  usable direct PostgreSQL connection. A declared repository migration manifest
  cannot establish the actual deployed definitions, ACLs or RLS.
- Accept a separately supplied, recent authorized-admin catalog observation,
  bound to the exact Supabase project. Validate PostgreSQL's canonical catalog
  bytes, their SHA-256 and the parsed components; reject stale/future timestamps,
  wrong projects, missing catalog sections, tampering and declared migrations.
  Preserve the original trusted tool response privately. Integrity checks alone
  do not authenticate the admin, appoint a curator or grant release approval.
- Two synthetic harbor/greenhouse catalogs exercise accepted observation
  custody. Ten invalid variants and declared-only input fail closed. Existing
  source-free and declared-schema capture contracts remain intact.
- Validation: 32 focused capture/input tests pass, zero real HTTP and zero
  blocked attempts. No ingestion worker module changes during the active
  source-pinned maintenance execution. New catalog evidence never retroactively
  qualifies the completed Phase 1 diagnostic pair.


## Reference repair decoder bounds

- Observed failure class: the two final Phase 1 protocol failures repeat the
  original draft after the one permitted repair. A source number was used as a
  quote-array index beyond the actual evidence count. Original artifacts and
  scores remain unchanged; the private diagnosis binds their raw SHA-256.
- Two non-evaluation harbor/orchard reproductions expose the real retry HTTP
  schema accepting source numbers 8 and 11 as quote indexes in two-quote drafts.
  Initial generation cannot know its eventual evidence count; the repair can.
- Bound only the repair schema to the frozen evidence and claim array counts,
  and bound integer claim references to that evidence count. Explain the two
  address types in the compact repair prompt. Do not map or guess links locally.
  Keep the existing fact-invariance comparison, exact server quote resolution,
  semantic review, shared one-retry limit and 120-second deadline.
- A claim with no evidence has no possible address-only repair. Fail closed
  before sending an unsatisfiable decoder schema; never fabricate a quote.
  A server response ignoring the schema still fails reference validation. A
  valid but wrongly linked repair still fails number support before review.
- Validation: 52 focused generation/retry/context/grounding tests pass with
  explicit dummy settings, zero real HTTP and zero blocked attempts. The new
  two-domain schema reproductions fail before correction. Existing fact-change,
  truncation and shared-deadline assertions remain unchanged.
- [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
  accept a JSON schema. The [upstream grammar guide](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)
  documents integer bounds and bounded arrays, but unsupported constraints can
  be skipped. Server validation remains authoritative. A single actual local
  served probe in each synthetic domain produced valid bounded references and
  unchanged facts, but only one of two selected the correct quote. The other
  selected an in-range unrelated quote and is rejected by the existing numeric
  support guard before semantic review. Protocol validity is not factual
  recovery; no recovery-rate or quality gain is claimed. Fresh development
  measurements remain separate evidence.

## Release approval chronology

- Failure class: an exact-candidate approval could authorize rollout before
  final generation completed or before human factual/variability adjudication.
  Candidate binding and valid timestamp syntax did not prove that approval
  followed the completed qualification evidence.
- Harbor and laboratory synthetic bundles each reproduce both premature
  approvals. All four previously returned `release_ready=true`. Two controls
  approve after the evidence is complete and must still release.
- Compare the approval timestamp against all dev/final generation completion,
  after-capture and human adjudication times, including variability resolution.
  Advisory evidence may concern an older candidate and does not authorize the
  final release. Report an invalid chronology separately from qualification;
  no deployment or cohort mutation is performed.
- Validation: 51 chronology and qualification checks pass, zero real HTTP and
  zero blocked HTTP attempts. The four red reproductions and positive controls
  retain their intended expectations; no historical artifact is changed.

## Complete, deterministic corpus capture

- Failure classes: a ready-only inventory could silently omit an authorized
  document in maintenance, and pagination ordered only by child chunk index
  could duplicate or omit rows because those indexes restart within parents.
- Two synthetic harbor/laboratory transports each reproduce both defects.
  The real Supabase/PostgREST builders omit a processing document, or lose the
  501st child when separate statements choose different tie orders. All four
  integrity assertions fail before the repair; no real HTTP is sent.
- Inspect every authorized document and require readiness before reading
  originals. Recheck membership, active runs and status after capture. Add the
  immutable row ID as the pagination tie-breaker, preserving all indexed-vector
  and evidence metadata fingerprints. The original Phase 1 captures remain
  unchanged; these reproductions do not assert historical row loss.
- Validation: all 153 evaluation-integrity, observed-schema, corpus-capture,
  variability, qualification and release tests pass, with zero real or blocked
  HTTP. The previously completed backend comparison passed 2,504 tests with
  only the two unchanged historical migration checksum failures.

## Every requested field declared missing

- Failure class: a draft could declare every requested field missing while an
  inconsistent reviewer returned `query_satisfied=true`. Finalization then
  delivered an unrelated supported claim as a factual partial answer.
- Harbor speed and orchard acidity reproductions exercise the real path
  finalizer, acceptance and outcome contract with both answered and partial
  drafts. All four fail before the guard. Two controls retain a supported
  requested field while a second field is missing and must remain partial.
- Reject this explicit coverage contradiction before quote resolution and
  review with `lean_query_unsatisfied`. Require all requested keys to be
  missing; do not reject ordinary partial coverage, guess absence from wording,
  or infer entity/property support from numeric membership.
- Validation: 71 focused finalization, verification, acceptance, retry and
  outcome tests pass; zero real or blocked HTTP. The unchanged leakage scan
  passes with 100 banned phrases, nine denylist and 24 explained allowlist
  entries. Served semantic characterization and quality measurement remain
  separate evidence.

## Served semantic scope characterization

- One local qwen3.5:9b finalization/reviewer execution per synthetic case,
  context 8,192 with semantic review enabled. Harbor/orchard missing-property,
  explicit-negative, wrong-entity and supported-value pairs match all eight
  intended delivery decisions. Preserve full private traces and latency.
- Inferred absence and wrong entity/value claims are rejected; documented
  negative assertions and supported values survive. No prompt change is
  justified by this characterization. It injects completed drafts and does not
  prove the generator chooses the correct status, full retrieval behavior,
  development accuracy, judge stability or independent qualification.
# Planner repair attempts are observable serving work

- Failure class: one automatic semantic constraint repair consumed real serving
  latency but disappeared when the decision became a query plan. Existing retry
  totals covered generation only; historical missing attempts cannot be inferred.
- Six failing synthetic harbor/orchard checks reproduce recovered planning,
  final failed planning, and combined planning/generation count loss. Preserve
  those reproductions separately from benchmark outputs.
- Carry a sanitized counter on the decision, persisted plan, generation trace
  and planner exception. Both streaming paths use it; benchmark planning errors
  retain it before generation begins. Report individual reason counts when
  planning and generation both retry. Raw model attempts stay private.
- Preserve one existing planner repair under its original deadline and one
  existing lean generation retry. Qualification checks each stage's bound;
  counting both stages does not extend either stage's permitted attempts.
- Source-free projection rejects injected raw fields and unrecognized error
  values. Timeout and final constraint-repair failure remain operational errors;
  successful planner recovery leaves the final answer/refusal outcome intact.
- Validation: 216 focused planner, delivery-outcome, benchmark and independent
  qualification checks pass with zero real or blocked HTTP. Channel/grounded
  compatibility checks also pass; a subsequent full offline milestone remains
  required before fresh candidate measurement.

## Failed planner repairs retain live telemetry

- Independent review found failed repairs were retained in the benchmark but
  dropped at the live Web/widget HTTP-503 boundaries and LINE error delivery.
  A persisted `recovered=true` value could also hide a non-null final error.
- Eight red reproductions in two synthetic domains exercise the real channel
  failure handlers and persisted-plan reconstruction. Final errors now prevent
  recovery attribution; each live handler logs the sanitized counter, and LINE
  stores it with the final SYSTEM_ERROR record. HTTP status and user wording
  remain unchanged. Raw source/model fields never enter these operational logs.
- Validation: 89 failure/recovery, outcome and real channel checks pass with
  zero real or blocked HTTP. No new retry or timing allowance is introduced.
- Transport privacy: six additional real-handler assertions exposed that the
  log record retained the exception object even though rendered messages were
  sanitized. Pass only its error string and sanitized counter; the operational
  log no longer retains private exception attributes or chained request data.
- The privacy-focused invocation passed **49** tests, zero real/blocked HTTP.
  Commit `9f18258` mistakenly says 52; the immutable test log and this record
  preserve the actual count without changing the commit history.

