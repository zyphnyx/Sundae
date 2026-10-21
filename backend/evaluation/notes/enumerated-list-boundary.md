# Enumerated list boundary acquisition

Failure class: ENUMERATED_LIST_CHUNK_BOUNDARY_TRUNCATION.

A retrieval-only helper inspects a bounded trailing window for an explicit
plural count and introduction followed by consecutive ordinals starting at one.
If the list has not reached its announced count, retrieval inspects one physical
next parent using existing document/run ownership, budget and extra-chunk limits.
No source text is stitched or rewritten. Numeric and word counts and Thai
numerals are supported. Completed, gapped and restarted sequences do not trigger.

This signal is deliberately separate from incomplete_fragment_reason: an
individual claim is not rejected just because its source collection continues.
Broad prepositional suffix detection is omitted because complete Thai statements
can have those endings. Explicit count/sequence evidence is the acquisition cue.

Cross-parent citation acquisition additionally requires an unpunctuated final
unit, a plain continuation unit, physical adjacency in one active document/run,
and a literal claim crossing the exact boundary with at least twelve normalized
characters on each side. Role/list boundaries cannot lend unrelated support.
Entity, numeric and semantic review checks remain active.

Synthetic nursery controls and laboratory vendor criteria demonstrate both
truncation shapes. Thai count forms, complete lists, missing/restarted ordinals,
stale runs, other documents, gaps, budgets and altered continuations are covered.
No existing test expectations were changed. All 230 requested/focused offline
tests pass; AST leakage scanner CLEAN and git diff --check clean. No live
generation or judge call was made; live quality qualification remains pending.
