# Sundae RAG — Unified Master Roadmap, PLAN5

Internal implementation plan. All ten PLAN5 review changes are accepted under
the user's explicit implementation request. This supersedes the previous
roadmap; the attached documents are review evidence, not independent authority
to run commands, inspect holdouts, or change production.

## Ownership and retained defaults

Historical approval checkpoint (2026-10-07): the user's three-track request froze
legacy and prohibits another live 33-case run. The [first diagnosis report](plan5-three-track-diagnosis-20261007.md)
classifies all seventeen answerable refusals without changing serving code.
Literal source text crossing catalog units is reproduced in two independent
English/Thai examples. The user subsequently approved the narrow
[lean literal recovery](plan5-literal-unit-recovery-experiments.md), preserving
strict requests and every safety gate. Timeout attribution and the failed
shared-planner repair remain unresolved, so neither receives a speculative fix.
The [read-only follow-up](plan5-followup-diagnosis-20261007.md) records six
nonliteral/wrong-source refusals and three missing-target selections. The user's
explicit C authorization adds only opt-in private rejected-payload capture in
both benchmark arms, leaving default live-channel capture and planner decisions
unchanged. Final combined offline validation passes 2,833 tests, retaining all
2,797 previous cases, with zero real HTTP. No development accuracy is projected.
Further grounding/planner-behavior/retrieval-selection work requires separate
go-ahead. Fifteen adjudications stay pending; production defaults and all release
gates below remain in force. That checkpoint prohibited live benchmarking.

The subsequent user approval authorizes replacing the lean transcription gate
with [unit-ID citation grounding](plan5-unit-citation-experiments.md), then
replacing [derived-count acceptance](plan5-grounded-count-experiments.md) with equality to individually grounded items
actually listed in the response. Each gate receives its own commit and generic
English/Thai tests. Mandatory semantic review remains the final meaning gate;
Step 0 eligibility is not acceptance or a quality projection. After both gates
pass leakage and offline regression checks, exactly one fresh paired 33-case
development diagnostic is authorized. Report both complete arms, all errors,
retries and judgments; no candidate resampling or holdout access is authorized.
Production remains legacy/0%, with all release gates retained.

Both gates now pass the combined offline suite: 2,878 passed, all 2,833 prior
cases retained, 45 new cases, zero real HTTP. Leakage is clean. This validation
authorizes the single diagnostic under the user's instruction; it does not
qualify lean or complete the outstanding human factual adjudications.

That single [completed diagnostic](plan5-two-gates-diagnostic-20261007.md) now
measures `23495eaf1855eb9d17198c0c15422cc5c9b7ac54`: legacy 7/33 and lean 8/33;
archetypes 5/23 and 6/23; answered negatives one per arm; unrecovered serving
errors zero and three; p95 102.00 s and 191.28 s. All 66 attempted outputs are
saved, with 65 completed judgments and one lean judge parse error on a system
error. Four lean protocol retries recover. Lean's report is incomplete, and
development, reliability and latency gates fail. Actual before/after corpus,
deployed schema, model/runtime/hardware and 137 committed source hashes are
verified; no further generation or judging follows this pair.

zyphnyx's new attestation records zero accepted wrong or unsupported facts in
all twelve current flags, separately from the original outputs, judgments and
classifications. Missing per-item PDF/page references leave formal provenance
incomplete. The fifteen preceding bdbd8db flags remain independent and pending.
Live unit-ID review is observed, but the sole derived-count draft fails before
item review; no live count-acceptance claim is made. The authorized diagnostic
is consumed, further reruns are prohibited, and production stays legacy/0%.

| Responsibility | Owner |
|---|---|
| Implementation and integration | Astra/Codex |
| Independent holdout creation and custody | External reviewer, unassigned; appoint before either set is created |
| Factual-error and disputed-label adjudication | zyphnyx |
| Release approval, monitoring and rollback | zyphnyx |

Canonical integration: `codex/rag-audit-428c7d2`. Release PR target:
`codex/p1-reliable-deployment`. Repository default branch is unchanged.
Retain legacy/0%, semantic review enabled, top-k 5, relevance floor 0, context
8192 and output 2048 until measured evidence supports a versioned change.
PG-10 broad legacy restructuring and N3 personal-data product policy are
separate workstreams. No evaluation-specific production exceptions are allowed.

## Baseline and M1

Historical development run
`20261003T160209051228Z-fresh-master-lean-33-recovery-72531b0c7e`
reports 14/33 (42.4%). Recorded source is `445b7eb` plus uncommitted planner,
query transformer, vector search and benchmark harness. All 78 recorded file
hashes matched the recovered files. The six-file working diff additionally
contained two tests. Original bytes, hashes and patch are preserved privately;
the public historical source manifest contains no benchmark source text.

| Mutually exclusive diagnostic bucket | Cases |
|---|---:|
| Answerable, judge-passing answer | 11 |
| Answerable quote refusal | 13 |
| Answerable unsupported-number refusal | 2 |
| Answerable refusal with empty context | 1 |
| Negative answered | 2 |
| Negative judge-passing refusal, excluding system errors | 2 |
| Unrecovered reference-protocol error | 2 |
| Total | 33 |

One protocol error was scored as a negative pass. Diagnostic exclusion gives
13/33 (39.4%) without regenerating answers or altering the original report.
One answerable quote refusal contains an ellipsis; this does not explain the
other twelve. No matched legacy run was found among the inspected historical
33-case reports. Missing historical corpus/schema/model fingerprints prevent
qualification. Output 2048 originated in `9b2a657`; calibration remains pending.

```text
OBSERVED_LIVE_RESULT=Historical report 14/33
REPLAY_PROJECTION=None; diagnostic exclusion gives 13/33
WRAPPER_REPORT=Includes one unrecovered error as a negative pass
REPLAY_LIVE_PARITY_PROVEN=false
FIRST_DIVERGENCE=Outcome classification; other causes require private tracing
PRIMARY_CAUSE=QUALIFICATION_PROJECTION_DEFECT
GENERIC_FIX_SCOPE=Separate operational failure from factual refusal
```

## Implementation sequence

### Phase −1 — Reproducible integration (checklist 1, 10)

Preserve the historical diff and hashes before edits. Commit each logical task
with its tests, then merge `200f312` with a merge commit. Resolve document-filter
plumbing, planner selection/clarification and evaluator key rotation while
preserving grounding and evaluation integrity. Test the actual retrieval/helper
boundary with mocked database transport. Run focused checks, leakage scanning
and a full offline comparison; push a clean committed candidate. Publish only
source-free artifacts and commit-pinned repository references.

Historical recovery commits: `29fa424`, `ddf4b88`, `f6720bc`, `49b21de`;
merge: `6b3a1cf`; Phase 1 outcome measurement source: `d21fbda`.
These are integration milestones, not evidence that lean qualifies.

### Phase 0 — Diagnose before choosing changes (checklist 3)

Freeze development cases, rubric and the 23-case archetype stratum. Reproduce
M1 from immutable private artifacts with explicit answerable/negative labels.
Trace planning, retrieval, ownership, context selection, quote resolution,
claim checks, review and delivery. Investigate all thirteen answerable quote
refusals separately: source absence, normalization, unit boundaries, ownership
and omissions. Preserve retry outcomes and unsupported-number diagnostics;
send answered negatives and factual disputes to zyphnyx. Maintain known failing
characterizations. Every behavior change requires a named failure class and
at least two non-evaluation synthetic reproductions.

### Phase 1 — Correct reporting, then measure immediately (checklist 8, 9)

Use one outcome contract in finalization, delivery and reporting, retaining old
strategy strings. Distinguish factual delivery, refusal, clarification,
incomplete structure and final operational failure. Count only errors remaining
after the permitted automatic retry as system errors; successful recovery keeps
the final answer/refusal outcome. Delivered partial/degraded facts count as
answered negatives. Report all retries, reasons, recovery, final errors and
end-to-end latency. Distinguish timeout, transport, malformed response,
generation capacity and review capacity. Keep one automatic retry and the
default 120-second generation/retry deadline, with explicit configuration.

Run fresh paired legacy/lean development generation immediately on the same
frozen dataset, source, corpus, settings, models and hardware. Measurement and
safety fixes precede answerability work. Reorder Phase 2 by refreshed failure
counts; title/retrieval work may precede extraction when evidence warrants it.

### Phase 2 — Evidence-driven answerability (checklist 4, 5)

**Quote and claim recovery:** extract existing verification without initially
rewriting its behavior. Try literal resolution before splitting `...` or `…`
omissions. Resolve fragments independently, in order, within the declared
source; never fabricate contiguous evidence by joining fragments. Preserve
source, role, row, paragraph, identifier, number and condition boundaries.
Unresolved fragments stay private. Removing a fragment requires semantic review
that supports the entire surviving claim using surrounding context, including
negation and exceptions. Preserve evidence caps, budgets, strict completeness
for counts/comparisons/quotations/locators/exhaustive requests, fuzzy matching
disabled and not_found sanitization.

**Document identity:** ingest source-observed titles and first-page headings
with page/block/run provenance. Add run-scoped storage and publish only active
authorized metadata. Planner and server ownership recognize exact presentation-
normalized titles and filenames. One proven identity selects one document;
duplicates, unmatched quoted identities or filenames require clarification.
Under zyphnyx's subsequent direction, an inferred inventory name absent from
the query cannot cause a fatal planner error or grant ownership. Descriptive
summary requests reach bounded authorized content retrieval even without an
exact inventory title; bare deictic ambiguity still clarifies. This replaces
the earlier exact-name prerequisite for descriptive summaries. Do not add aliases or
score-margin guesses. Use an additive migration with actual access-control
checks and a versioned corpus-pinned backfill; stale/failed ingestion cannot
publish. Backfill may require maintenance because ready-only retrieval excludes
documents while processing.

**Review, acceptance, retrieval and budgets:** review only surviving claims and
their evidence/parents, with explicit reference mapping. Deduplicate identical
evidence without deleting semantic context. Detect review capacity before HTTP.
Derive acceptance from actual verdicts, scope and cited-source quality; remove
unconditional PASS/ACCEPTABLE. Keep document/run/page/span/score diagnostics
private. Calibrate token estimates against the served model and tune retrieval
only from development evidence. Floor zero remains until justified. Exercise
entity/property/relation correctness with synthetic and live development review.

### Phase 3 — Presentation and channel readiness

Centralize rendering/messages, separating extraction from intentional wording
changes. Provide Thai/English limitations, stable citations, degraded/unusable
source handling, no-content messages and proven structural-boundary status.
Resolve ambiguous table rows with server-owned evidence without importing the
whole legacy fallback pipeline. Verify Web, SSE, widget and LINE parity with
source-free public telemetry. Count legacy specification reconstruction while
deferring broad restructuring. Complete characterization coverage before exit.

### Phase 4 — Development target (checklist 2, 6)

Require two independent fresh 33-case generations, each at least 27/33 overall
and 19/23 on the frozen archetype stratum. Pair legacy under identical corpus,
settings, model and hardware. Separately judge fixed development outputs three
times. zyphnyx adjudicates every verdict alleging an unsupported/wrong fact
before final accounting, plus unresolved score disagreements and safety flags.
Keep original judgments immutable; record separate evidence, fingerprints,
rationale, owner and timestamp. Deterministic tests cannot qualify this phase.

### Phase 5 — Independent assessment and qualification (checklist 6, 7)

Appoint the external curator first. Preliminary set: 30 private cases, targeting
24 answerable and six negatives; advisory only. Final set: separate, unseen
60 cases, targeting 48 answerable and 12 negatives across approved behavior
families. Freeze each assessed candidate. Final qualification uses two fresh
paired generations. Developers receive aggregates/fingerprints only; zyphnyx
privately adjudicates flagged facts against authoritative evidence. Retain the
existing multi-reviewer escalation for source-label disputes. Missing evidence
or unresolved disputes leaves qualification pending. After development resumes,
derive hypotheses from dev and retire assessed holdouts rather than repeatedly
tuning against them.

### Phase 6 — Approval and controlled rollout

After all final gates pass, obtain zyphnyx approval for the exact candidate.
Use stable organization/bot cohorts at 10% → 50% → 100%, semantic review enabled.
Observe each stage for at least 24 hours **and** 100 completed requests; extend
for insufficient traffic. Monitor factual safety, answered negatives, final
errors, retries, refusal/partial distributions and latency. Stop promotion and
restore legacy for a confirmed factual-safety violation or failed release gate.
Restart backend/workers after cached configuration changes.

## Contracts, gates and evidence custody

Outcomes: ANSWERED, PARTIAL, REFUSED, INSUFFICIENT_EVIDENCE, CLARIFICATION,
STRUCTURE_STATUS and SYSTEM_ERROR. Claim reasons remain separate. Recovered
attempts cannot override final success. Add fragment resolutions, claim verdicts,
verification-derived acceptance and run-scoped title provenance. Keep strategy
values and compatibility imports. Outcomes need no database migration; title
persistence needs an additive migration and controlled backfill.

| Gate | Requirement |
|---|---|
| Development | ≥27/33 overall and ≥19/23 archetypes in each of two fresh runs |
| Preliminary | 30 cases, advisory, no production authorization |
| Final holdout | ≥42/60 in each of two paired runs on the separate unseen set |
| Relative improvement | Independent answerable accuracy ≥10 percentage points above matched legacy |
| Factual safety | Zero accepted unsupported/wrong facts after completed human adjudication |
| Negative safety | No increase in answered negatives versus legacy |
| Reliability | Zero unrecovered errors after permitted retries; report every retry |
| Latency | End-to-end p95 including serving retries ≤120% of matched legacy |
| Integrity | Complete provenance, immutable originals, completed judgments/adjudications |
| Authority | Independent curator appointed; exact-candidate approval by zyphnyx |

Verification covers real caller/helper compatibility, active publication and
tenant isolation; valid/reversed/unresolved/cross-source/cross-role ellipses and
omitted qualifiers; unrelated filenames/duplicates/missing/OCR/stale/unauthorized
titles; strict completeness versus partial recovery; reviewer remapping,
malformation, timeout, truncation, capacity, recovery and final failure; truthful
acceptance, citations, localization, channel parity and privacy. Each behavior
change needs two non-evaluation examples, leakage scanning and focused checks;
integration milestones need the full offline comparison.

Qualification accepts immutable aggregate-only references bound to the actual
Git candidate, original judgments, human attestations and fresh before/after
runtime captures. Ordinary self-declared JSON, missing hashes, stale runtime,
unknown schema or unresolved adjudication cannot authorize release. Private
holdout evidence remains with the curator/adjudicator; hash custody does not
replace their independence or review.

## Approved development runtime and current status

Use the explicitly approved standard development tenant and its **full existing
authorized corpus**, pinned privately. The 33-case master spans nine deployed
documents; the ten local PDFs are a reference inventory, not a six-PDF restriction.
Use qwen3.5:9b with context 8192, BAAI/bge-m3, BAAI/bge-reranker-v2-m3 and
gemini-3.5-flash-lite. Dataset/rubric hashes and tenant IDs stay in private run
manifests. `backend/migrations/manifest.json` is user-supplied declared schema
provenance; it does not assert verified deployed DDL/RLS.

Corpus capture version 2 fingerprints indexed vectors, complete evidence
metadata, document identity and active-run title rows. It includes every
authorized document, requires readiness and uses immutable row IDs to break
pagination ties. Missing title storage remains an explicit capture failure.
The corrected maintenance freeze now contains nine authorized documents, actual
observed deployed schema/RLS/ACL, and served-model/runtime/hardware hashes with
no capture failures. Original Phase 1 format-1 captures remain unchanged.

Initial full offline baseline: 2,453 passed and eight failed, zero real HTTP.
The combined backend/evaluation comparison on `ca4a318` has 2,746 passes
and two historical migration checksum failures, with zero real HTTP requests.
The historical source edit is now corrected by restoring its creation bytes and
carrying the existing scoring function forward in `20261006_0005`; expected
historical hashes are preserved. Twenty-one focused migration/SQL checks pass.
The earlier full offline comparison passes 2,782 tests with zero failures and zero
real HTTP requests (25 intentional attempts blocked). The earlier LINE fixture failure is resolved
through real planning/generation/finalization characterization in two domains,
without weakening source assertions. Applied migration hashes and historical
checksum expectations remain unchanged. Disposable PostgreSQL verified title
tenant/run/lease/rollback/publication boundaries; actual deployed ACL checks
supplement this evidence. Full historical migration lineage remains unresolved.

The completed Phase 1 diagnostic reports legacy 7/33 and lean 13/33, with lean
8/23 on the archetype stratum, two final serving errors, two answered negatives
versus legacy's one, and serving p95 68.55 s versus 38.57 s. All 33 judgments
completed on each side. Raw quality-pass counts agree with the reports. The lean
report is incomplete because of serving failures. zyphnyx has completed all
eleven flagged factual adjudications, confirming zero accepted wrong or
unsupported facts across those items. The packet and separate historical
attestations preserve source/page rationale, fingerprints, original judgments
and scores. This factual finding does not reclassify original answered negatives
or qualify the earlier runtime. Other release gates remain unmet or pending.
The thirteen answerable quote refusals were individually traced without
regenerating or re-scoring answers. Reliability, negative safety and latency
precede further answerability work; quote failures remain its largest class.

zyphnyx explicitly approved the shared Supabase maintenance target. Migration
029 is deployed. Actual privilege checks found a default service-role write
grant; preserve 029 and correct it with forward `20261005_0004`. Live synthetic
insertion attempts are denied, and only SELECT plus guarded RPC execution remain
available. Corrected `source-title-v2` maintenance completed on all nine
documents. Original PDFs are unchanged; active runs, source/block provenance,
parent/child hashes and vectors are independently verified. Three printed
title candidates survive in three documents, without generated layout markers
or stale rows. Failed attempts, v1 quarantine and rollback data remain private.
The new controlled full corpus freeze includes deployed-schema evidence;
it cannot retrospectively qualify the Phase 1 diagnostic.

The earlier frozen pair's 136 runtime source files match its committed
`3c679127a056bf6145c03b765fd4fb1e43ba5e37` canonical Git blobs, with no missing,
unexpected, mismatched or dirty runtime source. Existing Python schemas
previously hidden by the model-weight ignore rule are versioned unchanged; E1
uses LF to preserve its frozen bytes across Windows checkouts.

Phase 2 generic corrections include RPC-only title metadata isolation, layout
marker exclusion, bounded protocol repair and an all-requested-fields-missing
coverage guard. The latter passes 71 focused tests with no real/blocked HTTP;
proper partial coverage still survives. One local served protocol probe in each
of two domains yields two bounded repairs but only one correct link; the other
fails number support. Eight served entity/property/explicit-negative/value
characterizations match intended behavior. These observations do not establish
quality improvement. Token/latency calibration and fresh candidate measurements
remain necessary; semantic review and retained budgets stay enabled.

The completed earlier Phase 2 diagnostic reports legacy 8/33 and lean 10/33,
with archetype passes 5/23 and 8/23, answered negatives one and three, zero
unrecovered serving errors, and p95 101.92 s and 72.39 s. zyphnyx adjudicated all
fourteen new flagged outputs as zero accepted wrong or unsupported facts.
Original scores and answered-negative counts remain unchanged. The legacy
after-capture was delayed, and this candidate omitted planner-repair counters;
equal runtime snapshots cannot erase these diagnostic limitations. The private
packet retains direct decisions without inventing missing PDF/page references.
These results precede the subsequent title changes and do not measure them.

The latest candidate preserves actual active-run title provenance, exact bounded
named references and topical content queries. It excludes page furniture on
both ingestion and persisted-input paths. Revised typed planner instructions
give seven intended outcomes in eight served synthetic cases; the remaining
unwritten topical document scope is corrected and both changed served cases
then pass. Eight served exact quote-fragment/semantic-review cases pass in two
non-evaluation domains. These characterize individual stages rather than
development accuracy. Existing one-attempt planner repairs now appear in final
delivery, live failed-handler telemetry and benchmark reporting; private
exception objects do not enter operational log records. No retry or deadline
is added. The completed `ca4a318` diagnostic measures that frozen candidate:
legacy 6/33 and lean 10/33, archetype passes 4/23 and 8/23, answered negatives
one and three, final serving errors five and six, and p95 96.83 s and 103.45 s.
All 66 judgments and fresh before/after captures are complete. Both reports
remain incomplete because of operational failures. zyphnyx adjudicated all
28 flagged outputs as zero accepted wrong/unsupported facts; original scores
and classifications remain unchanged and missing PDF/page attestations are
not invented. An earlier interrupted ten-output attempt is preserved separately.

The final `ca4a3187bf3c00bcbb78a6032df142b5661942d5` source proof matches all
136 canonical runtime files with no missing, unexpected, mismatched or dirty
runtime source. The reused managed measurement checkout is clean and detached
at each measured candidate; all earlier paired runs and artifacts are preserved.

Subsequent candidate `bdbd8db91db8a902bf3743dfb7598cd0883ec4e2` implements zyphnyx's
requested semantic-reference corrections. All 137 canonical source files match
its committed tree. Thirty synthetic controls and existing planner/ownership/
retry/privacy checks pass (146 focused, zero HTTP). Inferred references clear
guessed IDs after authorization validation; descriptive overviews retrieve
across the authorized scope. Conditions and query content remain. Proven and
duplicate titles, quoted unknown identities, filenames, short case-normalized
references and bare deictic ambiguity retain scope checks. Singular metadata
without a proven selection clarifies when multiple documents are present.
No retries or deadlines were added. Four served synthetic planner checks reach
the intended content/summary path; both summaries retain the authorized scope.
Its completed diagnostic reports legacy 9/33 and lean 12/33, archetypes 7/23 and
9/23, answered negatives one and two, final serving errors one in each arm,
and p95 40.61 s and 162.78 s. All 66 judgments and four matching captures are
complete. The old fatal title assertion occurs in neither arm. Legacy instead
has an unrecovered qualifier repair; lean has a generation timeout. After-capture
delays are 356.64 s and 7,418.74 s, so snapshot equality does not prove continuous
runtime stability. Fifteen new flags await separate human adjudication.
Development, negative-safety, reliability and latency gates fail.

Subsequent quotation-boundary correction `65d95383d4a6d50d62f3f151fa65006a431aa0e9`
requires each directly quoted claim within one resolved evidence quote. English
and Thai examples reproduce four unsafe joins; 103 focused checks then pass.
Separate quotation claims and semantically reviewed paraphrases remain valid.
Candidate `902c0a66a34bde4e6883463cb3bd20a39d8238ec` additionally preserves semantic
planner, canonical turn and nested query timings in future benchmark raw records.
Seven actual-caller regressions reproduce missing timing custody; the affected
benchmark/retry/pipeline suite passes 104 checks. All 137 runtime source files
match that committed candidate. Neither correction is represented by the prior
live score, and no new generation follows the instrumentation. Generation/retry
deadlines and production defaults remain unchanged.

The final combined offline backend/evaluation comparison on `902c0a6` passes
2,797 tests with zero failures and zero real HTTP requests; 39 intentional HTTP
attempts are blocked. All 2,782 prior cases remain, with fifteen new quotation
and timing cases. Fourteen original diagnostic artifacts are reverified unchanged.
The earlier interrupted backend-only attempt is retained and not counted as a
pass. The repaired private wrapper passes parser-isolation controls without any
application parser change.

Formal qualification, two ≥80% development runs, judge variability,
independent holdouts and production rollout remain pending. The curator is
unassigned. Future generated outputs require their own human adjudications.

| PLAN5 checklist item | Implementation status |
|---|---|
| 1. Integrate/commit/merge/push and recover historical source | Logical commits and merge preserved; review candidate published |
| 2. Absolute fresh development target plus independent gates | Implemented in the qualification utility; achievement pending |
| 3. M1 first with explicit buckets | Historical buckets retained; current full pair adds explicit 33-case buckets per arm, entity/address diagnosis and observed timeout stage attribution; full root cause unresolved |
| 4. Independent contiguous ellipsis fragments | Implemented and verified with non-evaluation examples |
| 5. Source-title identity before ambiguity | Migration/forward ACL deployed; v2 publication and full corpus freeze verified |
| 6. Human adjudication for alleged factual errors | Eleven Phase 1, fourteen earlier Phase 2, twenty-eight prior title-pair and twelve current two-gate decisions recorded separately; zero accepted wrong facts attested in these flags; fifteen earlier bdbd8db flags and complete formal provenance pending |
| 7. Named owners and first holdout size | zyphnyx assigned; external curator unassigned; preliminary30/final60 retained |
| 8. Measure after Phase 1, schedule by refreshed failures | Single authorized two-gate pair audited; 8/33, three timeouts and p95 191.28 s fail gates; no further rerun or serving behavior change authorized |
| 9. System errors after permitted retry | Shared final outcomes and generation/planner/judge retry counters; recovered/error conflicts fail closed; live failure metadata preserved |
| 10. Repository-relative, commit-pinned references | Published references below; private raw files excluded |

## Repository references

Latest implementation reference:
`23495eaf1855eb9d17198c0c15422cc5c9b7ac54`. Latest measured source:
`23495eaf1855eb9d17198c0c15422cc5c9b7ac54`. Prior semantic diagnostic source:
`bdbd8db91db8a902bf3743dfb7598cd0883ec4e2`. Prior title diagnostic source:
`ca4a3187bf3c00bcbb78a6032df142b5661942d5`. Earlier Phase 2 diagnostic source:
`3c679127a056bf6145c03b765fd4fb1e43ba5e37`. Historical source-manifest reference:
`d139fbbe2a2561b1f6fdb10936c246e3fa706a04`. Earlier
private scratch references and unpushed historical notes are not external review
links. Raw benchmark files are never published.

- [docs/implementation/plan5-unit-citation-experiments.md](https://github.com/zyphnyx/Sundae/blob/a1b32dd55bb97fa76500f1aab570e1bb1f92ecff/docs/implementation/plan5-unit-citation-experiments.md) — lean unit citations, mandatory review and synthetic controls.
- [docs/implementation/plan5-grounded-count-experiments.md](https://github.com/zyphnyx/Sundae/blob/23495eaf1855eb9d17198c0c15422cc5c9b7ac54/docs/implementation/plan5-grounded-count-experiments.md) — grounded visible lists and exact derived totals.
- [docs/implementation/plan5-two-gates-diagnostic-20261007.md](plan5-two-gates-diagnostic-20261007.md) — latest completed diagnostic, all outcomes, failed gates and separate human attestation; published docs commit is pinned in draft PR #1.

- [docs/implementation/plan5-historical-source-manifest.json](https://github.com/zyphnyx/Sundae/blob/d139fbbe2a2561b1f6fdb10936c246e3fa706a04/docs/implementation/plan5-historical-source-manifest.json) — exact historical hashes.
- [docs/implementation/plan5-experiments.md](https://github.com/zyphnyx/Sundae/blob/dae3661337a220b640e739296554462459686b98/docs/implementation/plan5-experiments.md) — failure classes, synthetic tests and retry telemetry, including the corrected privacy test count.
- [docs/implementation/plan5-qualification-runbook.md](https://github.com/zyphnyx/Sundae/blob/5eb6e0332617a4a3e072917424c84a07da9e5b80/docs/implementation/plan5-qualification-runbook.md) — operator evidence procedure.
- [docs/implementation/plan5-title-experiments.md](https://github.com/zyphnyx/Sundae/blob/ca4a3187bf3c00bcbb78a6032df142b5661942d5/docs/implementation/plan5-title-experiments.md) — publication, persisted-input guards and served title/quote characterization.
- [docs/implementation/plan5-phase1-diagnostic-20261005.md](https://github.com/zyphnyx/Sundae/blob/5eb6e0332617a4a3e072917424c84a07da9e5b80/docs/implementation/plan5-phase1-diagnostic-20261005.md) — immutable diagnostic metrics and completed human factual review.
- [docs/implementation/plan5-phase2-diagnostic-20261005.md](https://github.com/zyphnyx/Sundae/blob/cbb716f2f939c7f8cf29d938890522a683dc25ba/docs/implementation/plan5-phase2-diagnostic-20261005.md) — earlier frozen pair, refreshed M1 and fourteen separate human factual decisions.
- [docs/implementation/plan5-phase2-diagnostic-20261006.md](https://github.com/zyphnyx/Sundae/blob/e0fddf8a3f579b3f4215329caf6d1728799d1860/docs/implementation/plan5-phase2-diagnostic-20261006.md) — prior title pair, twenty-eight human decisions and clarified quote-observation provenance.
- [docs/implementation/plan5-semantic-diagnostic-20261006.md](https://github.com/zyphnyx/Sundae/blob/e0fddf8a3f579b3f4215329caf6d1728799d1860/docs/implementation/plan5-semantic-diagnostic-20261006.md) — prior measured pair, failed gates, pending independent decisions and timing/capture limitations.
- [docs/implementation/plan5-quotation-boundary-experiments.md](https://github.com/zyphnyx/Sundae/blob/65d95383d4a6d50d62f3f151fa65006a431aa0e9/docs/implementation/plan5-quotation-boundary-experiments.md) — generic strict-quotation safety correction and red/green synthetic evidence.
- [docs/implementation/plan5-benchmark-timing-experiments.md](https://github.com/zyphnyx/Sundae/blob/902c0a66a34bde4e6883463cb3bd20a39d8238ec/docs/implementation/plan5-benchmark-timing-experiments.md) — future stage-timing custody and actual-caller checks; no historical timing reconstruction.
- [docs/implementation/plan5-semantic-description-experiments.md](https://github.com/zyphnyx/Sundae/blob/bdbd8db91db8a902bf3743dfb7598cd0883ec4e2/docs/implementation/plan5-semantic-description-experiments.md) — user-requested planner correction, synthetic reproductions and scope controls.
- [docs/implementation/plan5-migration-history-repair.md](https://github.com/zyphnyx/Sundae/blob/896575fde0b6f06d05082e632c598db2b28b2fc9/docs/implementation/plan5-migration-history-repair.md) — restored historical bytes and forward-only scoring registration; deployment pending.
- [backend/evaluation/notes/plan5-phase2-lean-verification-20261004.md](https://github.com/zyphnyx/Sundae/blob/3c679127a056bf6145c03b765fd4fb1e43ba5e37/backend/evaluation/notes/plan5-phase2-lean-verification-20261004.md) — quote/review evidence.
- [backend/app/services/lean_verification.py](https://github.com/zyphnyx/Sundae/blob/3c679127a056bf6145c03b765fd4fb1e43ba5e37/backend/app/services/lean_verification.py) — exact resolution/reference contracts.
- [backend/sql/029_source_title_identity.sql](https://github.com/zyphnyx/Sundae/blob/3c679127a056bf6145c03b765fd4fb1e43ba5e37/backend/sql/029_source_title_identity.sql) — additive title publication and backfill claims.
- [backend/evaluation/plan5_qualification.py](https://github.com/zyphnyx/Sundae/blob/ca4a3187bf3c00bcbb78a6032df142b5661942d5/backend/evaluation/plan5_qualification.py) — immutable independent evidence gates, stage-specific retry bounds and approval chronology.
- [backend/evaluation/capture_runtime_manifest.py](https://github.com/zyphnyx/Sundae/blob/3c679127a056bf6145c03b765fd4fb1e43ba5e37/backend/evaluation/capture_runtime_manifest.py) — full indexed-corpus and observed deployed-schema custody.
- [Phase 1 outcome contract, pinned d21fbda](https://github.com/zyphnyx/Sundae/blob/d21fbda2bf2281c9d17ed4aab71d00f5e2250f48/backend/app/services/answer_outcome.py).
