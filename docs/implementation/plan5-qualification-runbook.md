# PLAN5 qualification evidence runbook

Internal operator notes. This runbook grants no authority to create holdouts,
change production, sign human decisions or claim passing results. Appointment
of the independent curator, deployed schema verification and completed human
adjudications remain prerequisites.

## Development measurement

Use a clean source-pinned checkout and the explicitly approved development
organization/bot. Keep the private frozen 33-case master/rubric and 23-case
stratum unchanged. Disable unrelated workloads for formal latency comparison.
Choose a unique run ID before capturing runtime; use the same ID in capture
and benchmark commands. Legacy and lean must use identical corpus, runtime,
hardware and settings except for answer-path selection.

1. Capture private runtime with `capture_runtime_manifest.py`, passing explicit
   `--org-id`, `--bot-id`, `--corpus`, `--full-authorized-corpus` and `--output`.
   Add `--candidate-sha`, `--run-id`, `--capture-position before` and
   `--qualification-output` for a separate source-free capture.
2. Run `run_archetype_benchmark.py --split dev` with explicit dataset, tenant,
   answer path, unique unused raw/report outputs and `--run-id`. Pass the private
   `--runtime-manifest` and corresponding source-free `--runtime-capture`. The
   runner verifies that both captures agree with the actual candidate and run.
3. Capture the corresponding `after` artifact at the end of generation, within
   ten minutes of `generation_finished_at`. Independent judging is separate
   from serving latency. Do not wait through lengthy judge outages to capture
   the post-generation runtime; schedule capture at that boundary.
4. Preserve raw, original report, aggregate sidecar, before/after captures and
   their SHA-256 hashes. Fresh generation refuses existing artifact paths.
   Use the aggregate sidecar for qualification. Never overwrite original
   judgments with human decisions.

Supplying `--schema-manifest backend/migrations/manifest.json` records declared
migration provenance and leaves deployed DDL/RLS unverified. It skips the known
unavailable direct database probe. Such measurements remain diagnostic;
qualification requires actual verified deployed-schema evidence.

For an API-only Supabase environment, an authorized admin can supply a fresh
read-only public-catalog observation via `--deployed-schema-manifest`. Preserve
the original admin-tool response privately. The manifest must identify the
exact project, provider `supabase_admin_sql`, artifact type
`observed_deployed_schema`, format version 1 and algorithm
`PostgreSQL17_jsonb_sha256_v1`. Include the complete relations, columns,
functions/ACLs, indexes, constraints, policies, triggers and extensions in
`components`, plus PostgreSQL's original `components::text` in
`canonical_catalog_utf8`. Its UTF-8 SHA-256 must equal
`deployed_schema_fingerprint`; the parsed server text must equal `components`.
The observation requires a timezone and must be no more than five minutes old
when capture starts. Capture a new observation at each before/after boundary.

This path avoids the unavailable direct database connection. Byte integrity
checks do not authenticate an administrator or authorize qualification; retain
trusted origin/custody evidence and required human/independent attestations.
Keep declared migration provenance separate, and never replace earlier runtime
captures with later catalog evidence. Invalid or stale observations remain
explicit capture failures. The public projection contains only fingerprints,
capture identities and status; detailed DDL stays private.

Capture format 2 binds indexed vectors, complete chunk evidence metadata,
document identity and active-run titles in addition to original PDF/text hashes.
Missing title storage remains a capture failure. Freeze a new format-2 manifest
after the controlled migration/backfill; do not replace or relabel earlier
format-1 diagnostic captures as complete qualification evidence.

The isolated Phase 1 measurement checkout is pinned to `d21fbda`, preceding
Phase 2 changes. Its reports are diagnostic historical measurements; current
gate/CLI features are not retroactively claimed to have run there. The private
pair controller checks the frozen dataset and corpus/model/hardware fingerprints,
runs legacy then lean serially, and preserves incomplete executions separately.

## Human and independent evidence

Run `plan5_judge_variability.py` on exactly 33 fixed private development outputs
with recorded dev provenance, `--sha256` and an unused `--output`. It obtains
three fresh judgments per output without regenerating answers or altering the
original bytes. Preserve its private results and source-free aggregate. A
separate zyphnyx resolution attestation must bind the aggregate hash and original
raw hash and resolve every disagreement.

The curator produces a distinct 30-case preliminary assessment and an unseen
60-case final set. Preliminary results are advisory, including observed defects
on an earlier candidate. Final qualification uses two fresh paired generations
on the frozen final candidate. Developers receive aggregate-only artifacts.
Curator appointment and custody attestations identify the exact candidate and
retained private authoritative evidence. Source-label disputes use the existing
multi-reviewer escalation; unresolved disputes stay pending.

zyphnyx creates a separate run adjudication attestation bound to the run ID,
aggregate SHA-256, original-judgment fingerprint and safety-signal fingerprint.
It records flagged/completed/unresolved counts and accepted unsupported/wrong
facts. Review every alleged factual error, including allegations on refusals,
answered negatives, unsupported-number signals and boolean-score disagreements.
Evidence and rationale stay private. Do not fabricate attestations or use
placeholder digests; provenance completeness is a human assertion requiring
the retained authoritative source evidence.

## Bundle and release checks

`plan5_qualification.py` consumes a manifest of immutable relative artifact
references, each `{report_path, sha256}`. Top-level keys are `candidate_sha`,
`candidate_frozen_at`, `datasets` (dev/archetype/preliminary/final fingerprints),
`curator`, `custody`, `judge_variability`, `judge_variability_resolution`,
`dev_pairs` (two), `preliminary_pairs` (one), `final_pairs` (two), and optional
`release_approval`. Every pair contains legacy/lean references plus separate
adjudication and before/after runtime references. The loader verifies hashes,
strict source-free schemas, candidate bindings and canonical source blobs read
from the actual Git tree. Private case material is rejected rather than loaded
for tuning.

Plain inline dictionaries cannot create verified qualification evidence. A
passing deterministic fixture is only a test. Missing appointment, custody,
source/runtime proof, fresh generations, judgments or human resolutions leaves
qualification pending. The utility never deploys or changes cohorts. A separate
exact-candidate zyphnyx release approval is required before release readiness.
Its timestamp must follow completion of both dev/final generation captures,
all associated human adjudications and the judge-variability resolution. An
earlier approval leaves `release_ready=false` with a source-free
`release_approval_failure`; completed qualification retains its own status.

Rollout checks require stable organization/bot cohorts, semantic review,
0 → 10 → 50 → 100%, at least 24 hours and 100 completed requests per stage,
zyphnyx monitoring and restarted cached configuration. Confirmed safety
violations or failed release gates require restoring legacy.
