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
