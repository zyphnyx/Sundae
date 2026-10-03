# Internal implementation record: development failure remediation

Qualification remains pending. Production stays on legacy with lean rollout 0%.
No live evaluation, holdout inspection, deployment, migration or re-ingestion is
part of this repair round. Original private reports and datasets are preserved.

## Frozen local baseline

The dirty candidate was preserved before edits in
`scratch/rag-audit/master33-pre-fix/` (patch, copies and SHA-256 manifest).
The offline `tests/` baseline completed with 2,261 passed and eight failures in
414.94 seconds. XML/log: `scratch/rag-audit/master33-baseline.{xml,log}`.
The failures match the previously documented readiness, follow-up, migration,
production-planning and scalar-qualification failures. Evaluation-harness tests
are run separately and included in final validation.

## P1: unsafe evidence repairs

Failure class: fabricated numeric support and removed semantic boundaries.
Before the fix, six deterministic synthetic probes accepted unrelated line counts,
another entity's unlinked number, or quotes omitting role labels/negation. Two
explicit distinct-member count controls already passed. These are guard results,
not new observed live answers or a projected benchmark score.

Removed automatic source-ID reinterpretation, attachment of unlinked quotes and
implicit count derivation from prose/quote lines. Quotes must be contiguous after
conservative presentation normalization and stay inside a single table row or
prose region. Explicit counts still require distinct source-backed members,
count language and independent completeness review. A list length cannot prove
a measurement. Server citation compaction remains unchanged.

Intentional behavior changes: uncommitted tests that blessed skipped source lines,
source/quote-index confusion, implicit counts or automatic quote attachments were
replaced with synthetic invariants. Invalid drafts now require bounded protocol
repair or refusal, rather than silent evidence expansion. Dedicated behavior from
the removed legacy byline path is not restored.

Validation: initial focused run 107 passed, including lean finalization, budgets,
claim auditing and leakage checks. Further adversarial checks and final suite
results are recorded below as implementation completes.

## P2/P4: bounded generation and source references

Failure classes: source/quote-reference confusion, invented quote spans and
uncaptured output truncation. Generation now uses separate bounded source
numbers, server-owned span IDs and positive quote-array indexes. The finalizer
checks exact declared-span containment and explicit document/subject/role scope;
legacy-shaped drafts remain supported only through exact server-resolved spans.
Generation and review receive document/run/page/ownership metadata. Source
blocks expose offsets rather than duplicate their text.

There is at most one shared retry within a 120-second generation deadline.
Reference repair freezes claim text, quote text, derivations, status and missing
fields; only addresses may change. A truncated response can instead receive one
concise regeneration from the original request. Both attempts keep the observed
2,048-token budget; no third call is possible. Review and strict completeness
still apply afterward. Prompt-budget, truncation and deadline failures remain
distinct from schema or engine failures.

Full AnswerSpec, selection/omission identities, ownership decisions, finish
reasons and truncated content are retained in private diagnostics. Public trace
projection excludes source-bearing private keys. Per-stage token estimates and
runtime counts remain provisional until measured against the served model.

Validation: 133 focused tests passed after integration, including warehouse and
laboratory retries, unchanged facts, shared retry exhaustion/deadline, role notes,
span addresses, source identity, conservative OCR, citation compaction and leakage.
The source-boundary foundation separately passed 27 tests. Layout coordinates
are never reconstructed from flattened text; unclear role ownership fails closed.

## P1 review: identity and role boundaries

Failure class: prefix identities and earlier table notes inherited a later role.
Four new red synthetic cases reproduced the bug across hospital/company names
and purchasing/laboratory forms. Thai OCR joining now retains the original outer
identity boundaries; continuous prose without visible separation remains unproven.
An atomic table row receives a role only when its first content line declares it
and no competing role exists. Mixed rows remain unowned rather than guessing.
Validation: 45 focused ownership, finalizer, rollout and leakage tests passed.

## Reviewer-off experiment boundary

Failure class: automatic lean selection could disable the only property/relation
review while lexical ownership explicitly reports that it has not assessed them.
Two organization/bot regressions failed before the fix. Automatic rollout now
requires semantic review; an explicit internal lean override retains the requested
reviewer-off evaluation experiment. Direct experimental finalization is therefore
not a property-safety or qualification proof. Production remains legacy at 0%.
Validation: the same 45-test focused run covers review-off fallback, explicit
override and review-enabled rollout. No public schema exposes the override.

## P3: bounded owned-document coverage

Failure classes: unrelated documents sharing locator ordinals, missing requested
footer/condition evidence, and one-excerpt summaries. Retrieval now resolves full
document/subject ownership, reserves ranked candidates for requested slots, and
selects representative heading/page units from the proven overview document.
Slot searches use an authorized, active-run document pool capped at 48 parents;
at most eight slot queries each select three candidates. Overview pools are also
capped at 48. Pool bounds are candidate coverage, never completeness proof;
later pages can remain missing and strict requests still require independent review.
No aliases, document-specific binders or replacement byline parser were added.

Enabled relevance floors validate scores on every selected unit, including
reserved slot candidates and overview coverage. The old overview bypass test
was intentionally corrected: missing/invalid scores now refuse. Default floor
zero keeps source coverage selection available for calibration.
Validation: 175 integrated offline tests passed, including two-domain late-slot,
six-section overview, competing-document, locator and relevance-floor regressions.

## P4 review: retry envelope

Failure class: context admitted for the first generation had no room for its draft
to be echoed into protocol repair. Preparation now reserves the larger review or
full repair envelope: two output budgets, estimated repair instruction and framing.
Two near-limit synthetic documents demonstrate complete-unit omission where the
old reserve admitted an impossible retry. Normal Thai-context retention tests pass.
Validation: included in the 175-test run. Token estimates remain provisional;
actual served-model token counts must calibrate them before qualification.

## P0: evaluator interpretation and provenance

Failure classes: coerced judge booleans/scores, missing run identity and assumed
replay parity. Fresh and cached judgments now require JSON booleans and finite
scores in [0,1]. Invalid cached contracts retain their original private values,
become parse errors, and contribute no quality verdict. Valid disagreements
between boolean and rubric scores are flagged without flipping the judgment.
Negative-case rubrics do not receive an invented positive-score threshold.
Dirty source and captured-source mismatch are distinct from missing fingerprints;
provenance completeness alone never proves replay parity. Holdout diagnostics
expose counts/status only. Full AnswerSpec is captured privately.

Three source-label disputes have a versioned adjudication procedure at
`backend/evaluation/notes/source-label-adjudication-v1.md`. No labels or original
reports were changed: matching corpus/page fingerprints are still absent.
Validation: 81 offline evaluation/input-integrity/pipeline tests passed; the
earlier 63-test evaluator-only run also passed. Existing API-key rotation edits
were excluded from the evaluation commit and preserved in the working tree.

## P5: final deterministic validation and evaluation handoff

Final code candidate: `3fe4bfe`. Python 3.13.3, existing `venv-lock`, both lockfile
hashes, installed versions, source hashes, settings and the remaining dirty patch
are recorded privately in `scratch/rag-audit/master33-candidate-provenance.json`.
The five unrelated dirty source/test files match their frozen pre-fix hashes.
The benchmark runner retains its earlier API-key rotation changes; its committed
version was independently loaded and passed all 81 evaluator/pipeline checks.

Full command from `backend/`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:QUERY_TRANSFORM_MODE='rules'
.\venv-lock\Scripts\python.exe -m pytest tests evaluation/test_benchmark_reliability.py evaluation/test_benchmark_input_integrity.py -q -p no:cacheprovider --basetemp=C:\Users\zypny\Desktop\Sundae\scratch\rag-audit\master33-final-temp-20261003-01 --junitxml=C:\Users\zypny\Desktop\Sundae\scratch\rag-audit\master33-final.xml
```

Use a fresh absolute basetemp on every rerun. The rules-only transformer prevents
unmocked transformation calls; the original baseline did not explicitly set that
environment override. Test runtimes are not a model latency comparison.

Result: **2,389 passed, eight failed, 294.49 seconds**. All eight failure IDs are
identical to the local baseline; there are no new failures. Existing failures are:

- readiness model/schema lock check;
- explicit LINE section follow-up navigation;
- two migration manifest lineage/checksum checks;
- production chat planned-record specification;
- three scalar source qualification-preservation cases.

The XML comparison contains 2,269 baseline cases and 2,397 final cases: 143
added cases (including evaluator tests absent from the original `tests/` run),
and 15 removed/renamed IDs. Seven unsafe lean fixture behaviors were replaced:
implicit companion/prose counts, source-ID remapping, unlinked numeric/phrase
attachment, skipped table cells and broad decorative-symbol stripping. They now
have rejection or conservative normalization regressions. Eight retrieval IDs
were renamed/replaced: authorization, three locator fallback variants, broad
title matching, unspaced Thai matching, wrong-document handling and overview
score bypass. General authorization, OCR and locator assertions remain covered;
ownership requires full identity proof and enabled floors require valid scores.
The exact ID accounting is in `scratch/rag-audit/master33-validation-comparison.json`.

The standalone leakage scanner is clean (9 denylist, 24 explained allowlist,
100 factual anchors). The property-alias map is unchanged from `428c7d2` and
removed byline helpers have no callers. Five delivery channels passed their
mocked validation/privacy checks. Production settings remain legacy, rollout
0%, top-k 5, relevance floor 0, semantic review true and output budget 2,048.

The reproducible paired legacy/dev/independent holdout procedure is in
`backend/evaluation/README.md`. No live runs, model/corpus verification, label
changes, holdout inspection, deployment, migration or ingestion occurred.
The observed development outcome stays 19/33 with 14 failures; there is no
projected repaired score. Runtime/corpus/schema fingerprints, source-label
adjudication, actual token calibration and independent qualification are pending.
