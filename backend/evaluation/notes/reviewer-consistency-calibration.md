# Reviewer consistency calibration

Failure classes: `REVIEWER_VERDICT_INCONSISTENCY` and
`UNGROUNDED_NEGATIVE_ASSERTION`.

## Mechanism and implementation

Finalization previously treated the aggregate query-satisfaction flag as an
unconditional veto even after field references proved that surviving verified
claims supplied every required field. It now reconciles that flag only when
required fields exist, explicit field references are present, and every field
has a surviving claim that passed the existing support/entity/item checks.
The original verdict stays in the private review trace; a separate private
reconciliation entry records the effective decision. No required field support
means rejection even when the aggregate flag is true. Existing not-found,
scope-completeness, partial/exhaustive, count and missing-field gates remain.
Reconciliation does not independently prove that an LLM's field references
are semantically correct.

Bare denials omit the proposition being negated and cannot establish its
subject or condition. They now fail deterministic verification before review.
Generation asks for self-contained negative propositions instead. Explicit
verbatim quotation requests can still extract a printed denial as source
content; that is not an inferred yes/no answer.

For full negative propositions, linked evidence must contain explicit polarity.
Unlinked text and the user's premise cannot supply that polarity. A marker is
a necessary condition, never sufficient evidence of the subject/condition:
the independent semantic reviewer must still establish that relationship.
An unrelated prohibition does not authorize a bare denial, and a negative
subject verdict cannot be overridden by field reconciliation.

The polarity check distinguishes claims about missing evidence from negative
facts. Bounded document/information absence clauses remain under the existing
refusal/disposition review. This distinction is needed because a report of
retrieval absence is not a denial about the underlying world. Removing an
absence prefix does not remove a subsequent negative factual clause; that
clause must still meet the evidence check. Literal supported notices remain
extractable as content. No factual or entity gate was allowlisted.

## Independent development evidence

Two synthetic service-chamber/storage-cabinet records name different assigned
people and inspection days. Both exercise complete-field reconciliation and
fail-closed checks for missing fields, rejected claims, incomplete scope,
invalid claim references and not-found disposition. Separate English/Thai
prohibition examples exercise explicit supported negatives and omission-only
sources. Tests also cover unrelated prohibitions, unlinked negative units,
negative subject rejection and rejected auxiliary claims.

These tests use mocked reviewers/model transports. They demonstrate server
contract behavior, not actual reviewer accuracy or benchmark improvement.

## Validation

- New `test_reviewer_consistency.py`: 26 synthetic tests.
- Requested Lean/direct-citation suite plus scoped/refusal regressions:
  **711 passed in 46.26 seconds**.
- Final focused tests after prompt wording update:
  **66 passed in 3.25 seconds**.
- Final AST leakage scanner: **CLEAN**.
- `git diff --check`: passed.
- Existing expected answer and rejection values were unchanged.
- First focused run exposed five regressions from applying factual polarity
  checks to absence commentary. Clause-level separation fixed these without
  changing existing assertions; focused and full regressions then passed.
- Tests used explicit asyncio/anyio plugins and the offline transport plugin
  to prevent live network requests.

No external judge, fresh generation benchmark, or holdout evaluation was run.
Quality qualification remains pending. Existing reports and scores are unchanged.
