# Three bounded answer corrections

Baseline: `3195824`. Offline-only implementation; no public schema changes, live calls, or deployment. Unrelated local work is excluded from these commits.

## 1. Quotation boundary

Navigation now requires a different structural heading on the first nonblank line of the next contiguous parent, or explicitly confirmed document end. Repeated ordinals/titles, continuation text, ambiguous headings, and unconfirmed empty pages fail closed. Existing structural anchor parsing supplies title/ordinal identity; no new recovery loop.

Verification: four new failures reproduced before correction (20 controls passed). An initial implementation failed the bare-ordinal positive control because locator mentions carry the whole line; reusing the anchor parser corrected that mismatch. Final related suite: 113 passed. XML reports: `tmp/three-boundary-fixes/navigation-{before,after,final}.xml`. These are offline regression results, not live quality evidence.

Rollback: revert the quotation correction commit only, after checking subsequent edits. Preserve the merged baseline and unrelated working-tree changes.

## 2. Collection query eligibility

Collection detection retains unsupported clauses rather than falling through to generic extraction. A shared full-request guard accepts bounded commands/politeness and the supported document-introduction form. Original query text travels in an existing `SourceConstraint` (`collection.request`); it is never interpreted as source evidence. Binding, canonical binding checks, and terminal finalization reject unsupported or missing query ownership. Legacy collection states without that constraint abstain rather than guessing their original filters. No public schema changed.

Before: 9 failed, 3 passed, including exclusions before/after commands and canonical borrowed-binding acceptance. Initial planning checks passed 110 tests, but a full-finalizer poisoned-binding test exposed an ordinary-prose fallback bypass. Added the terminal guard; final canonical/source-ownership suite passed 170 tests, including serialization and full finalization. Reports: `tmp/three-boundary-fixes/request-*.xml`. Commit rollback is separate from quotation navigation.

## 3. Source-complete collections

The existing collection parser now lives in `collection_source_spans` in the evidence module, shared by acquisition and acceptance rather than duplicated. Uncounted inline lists need a complete labeled sentence with no visible continuation. Uncounted bullets require an explicit separately labeled optional collection to close the list in the available parent. Notes, malformed bullets, qualifiers, ambiguous endings, and parent end do not prove completeness. No multi-parent recovery or guessed counts were added. Counted lists retain exact-count and uniqueness checks.

Canonical acceptance rechecks the actual source text, original offsets, and the entire binding set. A claimed scope string, subset of bindings, or partial serialized draft cannot stand in for the complete source. The bounded literal collection contract uses the existing source-owned canonical renderer to retain every proven item; partial model wording cannot omit members. This is an intentional behavior correction, not output-equivalent cleanup.

Before: all 12 new scenarios failed, including positive complete sources paired with partial model wording. After correction: 59 focused collection/planning tests passed. A later serialized partial-draft control brought the completeness file to 13 passing tests. Its first run had a test-construction error (missing `source_index`); corrected the test setup without changing production code.

## Final verification and delivery — 2026-09-13

- Combined relevant suite: **459 passed in 130.34 seconds**, `tmp/three-boundary-fixes/final-tests.xml`. Includes actual Web nonstreaming, active/legacy streaming, widget, and LINE delivery with external I/O mocked; rejected text/citations are withheld. The first channel test attempt was blocked by automatic approval review because usage was exhausted. The authorized retry ran after the user resumed; an async-iterator collection error in the new test harness was then corrected. No bypass of the approval rejection occurred.
- Supplemental serialized-draft/completeness file: **13 passed**, `completeness-final-02.xml`. Counts overlap the combined suite and must not be added.
- Committed 20260912 diagnostic sets remain **8/8, 6/6, 5/5**. Original 20260909 set remains **13/14**: F06 still omits navigation in its raw-parent harness. No historical expectations or results were edited. Real recovery-navigation negative controls now reject the reproduced continuation cases.
- Frozen finalizer replay: **36 captures, 35 replayed, zero differences**; CONCISE33 remains unreplayable. This supplements finalization checks, not proof of navigation or live parity.
- Outputs live in `tmp/three-boundary-fixes/`; no model, database, actual LINE delivery, ingestion, benchmark, push, or deployment occurred. Whitespace validation passed for the changes.
- Local commits: quotation `49cc78c`, request eligibility `3b15428`, then the source-completeness commit containing this final record. Revert the third before the second if undoing both, because its shared source parser depends on original-query constraints introduced by the second. Quotation navigation is independent. Check later edits before any revert.

This closes the three reproduced defects within the selected conservative scope. Unsupported filters deliberately abstain rather than implement exclusion filtering. Lists spanning chunks or lacking a provable closing boundary may abstain even when a human could recover them. OCR, tenant isolation, full retrieval quality, and live readiness were not newly established.

Next: capture exact question/history/source/trace state for the friend's reported LINE failures; reproduce the irrelevant office-hours answer first, then broad summary and explicit-topic follow-up failures. Define fresh independent acceptance expectations before observing new outcomes. Do not start an unplanned refactor or live benchmark based on these regression pass counts.
