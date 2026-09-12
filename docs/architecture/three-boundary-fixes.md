# Three bounded answer corrections

Baseline: `3195824`. Offline-only implementation; no public schema changes, live calls, or deployment. Unrelated local work is excluded from these commits.

## 1. Quotation boundary

Navigation now requires a different structural heading on the first nonblank line of the next contiguous parent, or explicitly confirmed document end. Repeated ordinals/titles, continuation text, ambiguous headings, and unconfirmed empty pages fail closed. Existing structural anchor parsing supplies title/ordinal identity; no new recovery loop.

Verification: four new failures reproduced before correction (20 controls passed). An initial implementation failed the bare-ordinal positive control because locator mentions carry the whole line; reusing the anchor parser corrected that mismatch. Final related suite: 113 passed. XML reports: `tmp/three-boundary-fixes/navigation-{before,after,final}.xml`. These are offline regression results, not live quality evidence.

Rollback: revert the quotation correction commit only, after checking subsequent edits. Preserve the merged baseline and unrelated working-tree changes.
