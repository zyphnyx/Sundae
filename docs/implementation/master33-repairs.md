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
