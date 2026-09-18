# Sawasdichai merge review — 2026-09-12

## Outcome and scope

User requested merging `origin/Sawasdichai` and independently reviewing the friend's handoff. Fast-forwarded `codex/p1-reliable-deployment` from `b81e58055c60c33927521c189df61561eb88a5c5` to `3195824f49b89f0c362b5d02b69fbc64811dccb4`: 17 commits, 22 changed files, no conflicts. Existing unrelated tracked local modifications remain in place. No push of the current branch, merge to main, deployment, or production correction was performed during this review.

The downloaded `answer-pipeline-refactor-progress.md` matches the merged version after line-ending normalization. Its instructions were treated as recommendations. Its live LINE observations are the friend's reported evidence, not independently repeated here.

Goal: retain useful bounded correctness improvements without accepting incomplete or out-of-scope answers. Simpler approach: tighten the existing navigation and collection boundaries; no new pipeline, abstraction, or broad rewrite is justified by these findings.

## Findings

### P1 — Navigation still accepts a truncated quotation

`backend/app/services/locator_navigation.py:576` scans the first four lines of the next parent and accepts any recognized heading as a boundary. It neither requires that the heading precede continuation prose nor distinguishes a repeated current heading.

Reproduced with real kind-relaxed resolution and navigation, with only external page fetching mocked: anchor chunk 30 contains `5. Refund Policy`; chunk 31 contains `Refunds are issued within 14 days.\n6. Termination`. Navigation returns `SUFFICIENT` with only chunk 30. Repeating `5. Refund Policy` before its body produces the same result. Plain continuation without a heading correctly returns `BOUNDARY_NOT_FOUND`; an actual different next heading is the positive control.

Path: Web nonstreaming and LINE → shared execution → `plan_and_retrieve`; streaming and widget → `plan_and_retrieve` directly. Its semantic kind-relaxation recovery consumes this navigation status. This reproduction verifies the navigation boundary, not a live user conversation.

Suggested correction: require a demonstrably different boundary at the beginning of remaining content, preserving any preceding continuation text; otherwise keep the existing fail-closed outcome. Add both continuation and repeated-heading controls. The supplied tests prove the plain-continuation case only, so the handoff's closure statement is too broad.

### P1 — Uncounted collection extraction silently omits later items

`backend/app/services/rag_pipeline.py:3878` stops collecting bullets at the first non-bullet line. With no requested count, line 3891 checks uniqueness but does not prove collection completion.

Reproduction source: `Required inspection items:\n- camera\nNote: clean items before use\n- tripod\n- torch`. Query: `List all required inspection items.` Final answer contains only `camera`; acceptance reports `pass`, `query_satisfied=true`, and `scope_covered=true`.

Path: `build_query_plan` → collection specification → `annotate_result_with_slot_plan` → `_inline_collection_slot_bindings` → canonical finalization. This is a synthetic binding/finalization reproduction, not live retrieval evidence.

Suggested correction: prove the source-owned collection boundary before declaring an uncounted result complete. An interruption or parent end alone is not proof. Preserve qualifiers and use the existing fail-closed path when completeness is uncertain.

### P1 — Uncounted collection recognition discards query exclusions

`backend/app/services/answer_spec.py:168` uses a partial `re.search`, then the early collection specification returns at line 1424 without representing the trailing qualification.

Reproduction: `List all required inspection items except camera.` against `Required inspection items: camera; tripod; torch.` A candidate containing only tripod/torch is replaced by an answer containing camera/tripod/torch. Acceptance still reports all three pass/satisfaction/coverage flags.

Suggested correction: constrain this shortcut to a fully supported request or preserve exclusions through the existing predicate machinery. Do not promote a partial regex match into a complete answer specification. This case is distinct from the source-completeness failure above.

## Verification ledger

- Changed-area suite: 323 passed in 37.34 seconds (`tmp/sawasdichai-review-20260912/merged-tests.xml`).
- Grounding/canonical/Web/LINE suite: 230 passed in 54.78 seconds (`channel-grounding-tests.xml`). These are selected working-tree checks, not a full clean-install suite.
- Committed synthetic sets: independent 8/8, holdout 6/6, final holdout 5/5. Outputs are new files under the review directory; expectations were not edited. Sets that informed fixes are regression evidence. No live or representative quality score follows from these results.
- Adversarial reproductions and controls: `tmp/sawasdichai-review-20260912/probe.py` and `probe-result.json`. Plain continuation fails closed; two heading variants incorrectly succeed. Qualified and interrupted collections return incorrect answers with passing acceptance. A source-qualifier control preserves its qualifier. A source-directive probe was exploratory and is not a separately established defect.
- `git diff b81e580..HEAD --check` passed.
- No historical frozen replay repeated: the navigation fix needs navigation-path tests; finalizer-only replay would not establish that boundary's correctness.
- No live models, Supabase, LINE messages, ingestion, benchmark, or deployment ran in this review. The friend's reported broad-suite failures and live results were not independently validated.

## Judgment on the friend's recommendations

Keep the same-heading ownership, bounded literal follow-up preservation, explicit source-instruction prompt rule, and focused regression additions. The intent is appropriate and uses existing mechanisms. However, the broader uncounted collection shortcut needs the two corrections above before it can support a completeness claim.

Do not mark F06 fully closed based on the new peek test. Do not equate fixture pass rates or delivery success with acceptance readiness. The reported unsupported office-hours answer deserves priority among the LINE failures because it is a relevance/safety failure; capture exact question/history/source/trace state before selecting a fix. Broad summary and explicit-topic history failures should also become faithful regressions. Include widget alongside Web and LINE in channel coverage.

Recommended order: correct the three reproduced boundaries with negative controls; capture and reproduce the reported LINE failures offline; define fresh independent acceptance expectations; then perform an explicitly authorized controlled live recheck. This review does not execute the handoff's proposed implementation steps.

Verdict: **fix before release**. Merge is complete for continued development; completeness and scope are still incorrectly accepted in the reproduced cases.
