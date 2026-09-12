# Three bounded answer corrections

Baseline: `3195824`. Offline-only implementation; no public schema changes, live calls, or deployment. Unrelated local work is excluded from these commits.

## 1. Quotation boundary

Navigation now requires a different structural heading on the first nonblank line of the next contiguous parent, or explicitly confirmed document end. Repeated ordinals/titles, continuation text, ambiguous headings, and unconfirmed empty pages fail closed. Existing structural anchor parsing supplies title/ordinal identity; no new recovery loop.

Verification: four new failures reproduced before correction (20 controls passed). An initial implementation failed the bare-ordinal positive control because locator mentions carry the whole line; reusing the anchor parser corrected that mismatch. Final related suite: 113 passed. XML reports: `tmp/three-boundary-fixes/navigation-{before,after,final}.xml`. These are offline regression results, not live quality evidence.

Rollback: revert the quotation correction commit only, after checking subsequent edits. Preserve the merged baseline and unrelated working-tree changes.

## 2. Collection query eligibility

Collection detection retains unsupported clauses rather than falling through to generic extraction. A shared full-request guard accepts bounded commands/politeness and the supported document-introduction form. Original query text travels in an existing `SourceConstraint` (`collection.request`); it is never interpreted as source evidence. Binding, canonical binding checks, and terminal finalization reject unsupported or missing query ownership. Legacy collection states without that constraint abstain rather than guessing their original filters. No public schema changed.

Before: 9 failed, 3 passed, including exclusions before/after commands and canonical borrowed-binding acceptance. Initial planning checks passed 110 tests, but a full-finalizer poisoned-binding test exposed an ordinary-prose fallback bypass. Added the terminal guard; final canonical/source-ownership suite passed 170 tests, including serialization and full finalization. Reports: `tmp/three-boundary-fixes/request-*.xml`. Commit rollback is separate from quotation navigation.
