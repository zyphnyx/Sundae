# Answer pipeline refactor: implementation handoff

Internal Codex record, 2026-09-09. Planning ownership and the outer canonical finalizer cleanup are complete. Deeper canonical representation review and channel consolidation remain pending.

## Preserved baseline and rollback

- Branch: `codex/p1-reliable-deployment`; HEAD: `445d0b01549270c9fdb7e2c2fd8aff8fd01f56d2`.
- Before editing, preserved the existing dirty tree (55 tracked modifications, 358 untracked paths) in `tmp/answer-refactor-20260909-162108/baseline.json` and `originals/`, including SHA256 fingerprints for 405 inspected files.
- `slice.patch` compares this slice to those originals, not HEAD. Six production files changed: `answer_spec.py`, `evidence_slots.py`, `query_orchestrator.py`, `rag_pipeline.py`, `routers/chat.py`, and `utils/document_structure.py` under `backend/app`.
- Added `backend/tests/test_answer_planning_boundaries.py` and `backend/scripts/audit_answer_refactor.py`.
- Rollback unit: reverse only the baseline-relative slice after checking for subsequent edits, and remove only this slice's new files if still unchanged. Do not reset the working tree to HEAD: that would discard earlier work. The preserved originals are the source of truth.

## Changes and behavioral contracts

These are intentional behavior corrections, not a claim of output-equivalent cleanup.

1. The existing answer specification owns summary facet surfaces in `requested_fields`. Slot compilation consumes these fields rather than independently discovering facets. Removed `_explicit_summary_facets` and `_summary_facet_parts`; source-container range recognition is shared. A supplied specification wins over query reparsing. Nested source titles and relationship operands have negative controls. Overflow remains visible and fail-closed.
2. Named quotations retain a literal bounded heading instead of interpreting its words as requested policy fields. The special route requires one named locator and no explicit count; additional explicit field commands keep the ordinary compiler. Existing ordinal locators retain precedence. This does not establish that a source contains that heading.
3. Active Web streaming resolves the previous query before persisting the current user message and passes a frozen plan with history reload disabled. Tests exercise this ordering using a stateful fake persistence layer and the real history/planning functions. Retrieval and generation are mocked. Planning now precedes the SSE status queue; status timing is not covered by these tests.
4. Internal message metadata serializes answer specifications for all shapes so summary facets survive replay reconstruction. Public chat schemas are unchanged.
5. Summary layout bindings preserve the exact source substring at their provenance offsets instead of substituting a colon for a newline. Missing peer evidence still rejects the entire required summary.

No OCR, tenant filtering, unsupported-claim acceptance, or fail-closed guard was removed. No new engine, detail-level field, database schema, or public API was introduced.

## Verification and experiment ledger

- Initial boundary reproduction: 11 failed, 16 passed (`before.xml`).
- Planning correction regression: 167 passed (`after-planning.xml`).
- Expanded checks exposed one binding integration failure: 357 passed, 1 failed (`boundaries.xml`). The source-span correction followed an isolated reproduction of the newline/colon offset mismatch.
- Broad offline suite: 457 passed in 54.82 seconds (`final-tests.xml`), including orchestration, Web routes, LINE service, canonical finalization/replay, vector search, grounded answers, and Thai locators.
- Final quotation count guard and affected regressions: 137 passed in 37.94 seconds (`final-guard-tests.xml`). These overlap the broad suite; do not add the counts.
- `audit_answer_refactor.py` keeps frozen-state finalization separate from replanning projections. Final artifact: `replay-02.json`, with capture and implementation hashes. All 35 replayable captures retained identical answers, strategies, rejection reasons, and source ID lists. CONCISE-33 is explicitly skipped because it exits before generation. No missing parents are reconstructed.
- `git diff --check` passed. No live model calls, Supabase queries, ingestion, benchmark, or deployment was run.

## Qualification limits and next slice

Observed live behavior remains historical. Frozen replay is regression evidence, not proof of current live quality. Replanning projections do not perform retrieval, rebinding, or generation. Existing 36 cases informed implementation and cannot serve as independent acceptance evidence.

- CONCISE-15: projected facet boundaries corrected; new offline binding test proves separate source units and missing-peer rejection for its synthetic fixture, not live success.
- CONCISE-17: interrogative facets remain opaque labels; semantic binding remains unresolved.
- CONCISE-21: named quotation planning corrected; exact source availability remains unproven.
- CONCISE-22/23: completeness/binding failures remain unresolved.
- A separate synthetic probe showed ordinary factual predicates such as “Employees receive paid leave” can miss existing summary predicate recognition. The passing integration fixture uses explicit normative predicates (`may`/`must`) to isolate provenance and ownership. No lexical whitelist was broadened; this limitation must remain visible.
- Shadowed helper definitions, competing canonical answer surfaces, and live/stream/replay representation differences remain for subsequent review.

Next: trace canonical draft → claim evidence → acceptance → visible wording; consolidate only responsibilities proven redundant. Preserve independent scope, completeness, negation/conditions, citation ownership, and unsupported-claim checks. Define fresh held-out acceptance cases for factual answers, quotations, summaries, clarification, refusal, and Web/LINE parity before claiming quality improvement. Keep each consolidation independently reversible using identical-input replay contracts; label intentional answer changes separately. Do not start another live benchmark to compensate for missing forensic evidence.

## Second slice: outer canonical finalizer consolidation

Behavior-preserving cleanup in `grounded_answer.finalize_generated_answer`:

- Ordinary answers and eligible refusals share one detailed-finalizer call. Successful refusal recovery and ordinary success share delivery formatting, warning insertion, and diagnostic propagation.
- Rejected finalizations share one result constructor. Quality/insufficient-evidence precedence, structural-status overrides, source clearing, and acceptance fallback remain unchanged.
- Refusal eligibility, full canonical-draft acceptance, and missing-slot checks remain separate safety requirements. Extractive candidates still require their own finalizer call with no inherited draft.
- Production file shrank from 603 to 550 lines. No new abstraction or public/state schema was added.

Verified call paths: Web nonstreaming and LINE call `execute_grounded_turn`; active and legacy Web streaming call `finalize_generated_answer`. They converge at the edited boundary. The deeper `citation_utils.finalize_grounded_answer_detailed` retains source authority, draft precedence, claim construction, and acceptance checks; these were not deleted merely because they appear repetitive.

Baseline and rollback: `tmp/answer-finalization-slice-20260909/` contains originals of the edited production file, its tests, and this note; SHA256 manifests; and a baseline-relative `slice.patch`. Reverse only this slice after checking for later edits. Previous planning changes remain intact.

Validation:

- 108 existing canonical finalization tests passed before new contract tests.
- Four new refusal tests remove draft authority, claim evidence, citation acceptance, or full completeness at the detailed-finalizer seam. Their initial fixture errors used a nonexistent acceptance field and tried to override derived dataclass properties; corrected fixtures use the real computed acceptance contract. The partial-completeness fixture is deliberately accepted under explicit partial policy, proving the outer refusal gate still requires full completeness.
- Final suite: 130 offline tests passed, covering finalization, canonical draft/replay, Web routes, and LINE service. See `tests-final.xml`.
- Full frozen-state differential comparison against the preserved pre-slice module: all 35 replayable captures equal, including answer, complete parents, acceptance, claims, repair trace, and draft (`full-result-parity.json`). One early-exit capture lacks generator output and is skipped explicitly. This is stronger regression comparison, not live quality qualification.
- Changed-file whitespace check passed. No live services, generation, database query, deployment, or benchmark was run.

Remaining: inner draft/claim representation consolidation, channel orchestration consolidation, fresh independent quality acceptance, and previously recorded semantic/completeness failures. This slice intentionally changes no visible answer policy and does not establish that those failures are fixed.

## Third slice: inner draft-to-claim boundary

Behavior-preserving cleanup in `citation_utils.finalize_grounded_answer_detailed`:

- Decode a supplied serialized draft once and retain its typed representation through projection constraints, claim reconstruction, rendering, and diagnostics. Removed the separate materialized-projection and materialized-draft aliases.
- Run the preliminary authority reconstruction only when supplied wording differs from the visible answer and model precedence is actually under consideration. Matching wording goes directly to the full claim reconstruction with response-bound and query-coverage validators. No acceptance result is cached or trusted across calls.
- Preserve whether input was supplied separately from successful coercion, so an uncoercible supplied object does not silently enter the absent-draft generation branch.
- Keep draft and claim objects: the draft transports proposed wording and evidence edges; claim reconstruction revalidates source authority, polarity/conditions, citation ownership, required slots, and completeness. Their distinct responsibilities do not justify deleting either representation. Differing-wording precedence still requires its authority check.

Validation and rollback:

- Baseline originals, SHA256 manifests, baseline-relative patch, and full parity output are under `tmp/answer-inner-draft-slice-20260909/`. Only `citation_utils.py` and its canonical-finalization tests changed in production/test code. Preserve all earlier dirty work when rolling back.
- Initial canonical regression suite: 113 passed. Matching typed and serialized drafts prove exactly one claim reconstruction with both final validators present; serialized input is decoded once.
- Strengthened invalid-edge tests supply matching required-slot identities so rejection reaches source/ownership checks instead of an earlier slot-set mismatch. Both typed and serialized variants cover wrong quote, document, and record identity.
- Final suite: 234 offline tests passed, including canonical finalization, evidence ownership, Web routes, and LINE service (`tests-final.xml`).
- All 35 frozen full results match the preserved pre-slice implementation, including claims, acceptance, drafts, repair traces, and parents. One capture without generator output is explicitly skipped. This is offline regression parity, not live quality evidence.
- Changed-file whitespace check passed. No live model, database, retrieval, ingestion, benchmark, or deployment was run.

Next boundary: channel orchestration. Keep the remaining deeper representation changes conditional on evidence; do not remove independent support checks to achieve an arbitrary code-size target. Fresh independent acceptance evaluation is still required before claiming better answer quality or a higher overall rating.

## Fourth slice: shared channel-to-generation handoff

`grounded_answer.planned_generation_kwargs` replaces three separately maintained projections of the same planned retrieval: the Web/LINE executor and both active/legacy Web streaming routes. It forwards the standalone question, intent, answer specification, source objects, slot plan, context budget, system prompt, and mutable generation trace without reclassifying or copying evidence. This is one helper replacing duplicated argument assembly, not a new state model or execution engine.

Preserved contracts:

- Web nonstreaming and LINE already use `execute_grounded_turn`. Authentication, org/bot checks, session persistence, SSE buffering/heartbeats, and LINE reply delivery remain channel-owned.
- Streaming still explicitly passes an empty evidence-slot plan. The nonstreaming executor retains its existing empty-plan omission. This difference is explicit and tested; its generation-policy implications remain unresolved.
- Absent optional spec/context values may now be omitted by streaming rather than passed as `None`; inspected generator signatures default both to `None`. No timeout or token-delivery policy changed.
- `generate_response` and `generate_response_stream` still have distinct internal branches, including differing structural-selection conditions. Shared handoff does not prove complete generation parity. Do not claim channel orchestration is entirely unified.

Verification:

- New parameterized integration tests invoke the shared executor and both real streaming route functions with external planning/model calls mocked. They compare generation arguments for bounded and empty slot plans, default/explicit context budgets, source-object identity, and trace mutation. Existing tests cover withholding invalid streamed tokens, terminal SSE events, access groups, and LINE service behavior.
- Final result: 76 offline tests passed in 51.29 seconds (`tests.xml`).
- Baseline originals, SHA256 manifests, and baseline-relative patch: `tmp/answer-channel-slice-20260909/`. Roll back only this slice after checking subsequent edits; preserve prior dirty changes.
- Changed-file whitespace check passed. No live model, database, benchmark, ingestion, or deployment was run. A frozen finalizer replay was not repeated because finalization did not change; these tests exercise the changed channel boundary.

Next: define fresh acceptance fixtures and expected outcomes before additional fixes. Cover concise definitions, summary facets, named quotations, exhaustive completeness, negation/conditions, unsupported claims, clarification/refusal, and streaming/nonstreaming parity. Treat the existing 36 captures as regression evidence only. Use fresh results to select any remaining behavioral corrections instead of continuing cosmetic cleanup.

## Fifth stage: fresh offline acceptance baseline

Added `backend/evaluation/answer_acceptance/20260909/fresh_cases.json` with 14 synthetic cases and expectations authored before running them. `backend/scripts/evaluate_fresh_answer_boundaries.py` injects sources and candidate answers into real `build_query_plan` → `annotate_result_with_slot_plan` → `finalize_generated_answer`. It does not fabricate bindings or restore missing parents. Production code was not changed.

The result is `offline-result-01.json`: 8/14 surface contracts pass. This is NOT a live score, a blind holdout, or a representative statistical estimate. Utility cases pass 3/8 (one failed quotation case lacks structural navigation and remains unresolved); safety cases pass 5/5; the single clarification case fails. These small counts cannot establish general safety. Surface assertions are incomplete semantic checks. Cases become regression/diagnosis evidence once used to inform fixes.

Observed findings and priority:

1. F14, irrelevant extra fact: binding assigns the complete 74-character, two-sentence source span to one scalar slot. Finalization renders that span as one supported claim, retaining an unrelated visitor-capacity fact. The earliest visible overbroad unit is at binding; the exact narrowing boundary still needs diagnosis. Prioritize because it directly relates to the original long-answer complaint. Keep conditions and negation attached when narrowing; do not simply truncate text.
2. F08, conditional question: `evidence_slots.py` date-request inference includes any `when`, and the plan requires a date for “When may guests enter ...?” although the source supplies an access condition. Binding then rejects the source. The conditional phrase is also represented as a literal constraint. Diagnose both before changing generic date guards.
3. F02, Thai definition: plan selects ENTITY_OVERVIEW with entity/record-type constraints; binding rejects the exact supporting sentence. The compatibility route is observed, but its specific rejection predicate remains unresolved.
4. F12, contextless follow-up: classification returns DIRECT for “แล้วหัวข้อถัดไปล่ะ”; delivery abstains instead of clarifying. The mismatch is visible in planning before finalization, despite the script's coarse automatic label.
5. F07, exhaustive list: plan chooses record/name fields and does not retain the explicit three-item count. Binding rejects the inline list. Planning and source-unit ownership both need inspection.
6. F06, named quotation: binding rejects injected raw parents. Structural navigation is deliberately absent from this harness, so this result does not establish a production locator defect. Add a faithful navigation fixture before proposing a fix.

Evaluator validation: four independent tests pass, covering required-answer refusal, forbidden facts, source ownership/index validity, and a positive control. Initial script syntax error was corrected before execution. The evaluation completed and saved its UTF-8 artifact, then console output failed under Windows cp1252; only console serialization was changed to ASCII escapes. The saved result was inspected directly, not rerun to improve its score. Expectations were not edited after execution.

Qualification handoff:

- OBSERVED_LIVE_RESULT: none this stage.
- REPLAY_PROJECTION: none; these are fresh synthetic boundary observations.
- WRAPPER_REPORT: 8/14 offline surface contracts, with full traces and fixture/production SHA256 fingerprints.
- REPLAY_LIVE_PARITY_PROVEN: false.
- FIRST_DIVERGENCE: case-specific findings above; no single live boundary established.
- PRIMARY_CAUSE: UNRESOLVED for live behavior. Local planning/binding/finalization mismatches are observed as specified above.
- GENERIC_FIX_SCOPE: diagnose scalar source-unit narrowing first, preserving provenance and attached conditions/negation; no production correction yet.
- BENCHMARK_RERUN_ALLOWED: false under the current offline-only phase. No live model, retrieval, OCR, tenant query, ingestion, transport, or deployment was exercised.

Next implementation should follow the F14 source-unit trace and create generic positive/negative controls before modifying production. Keep this baseline immutable; any corrected projection gets a new artifact and must not replace these observations.

## Sixth stage: bounded scalar source-unit correction

Completed 2026-09-10. Intentional behavior correction in `rag_pipeline.py`: `_narrow_scalar_binding` refines already validated scalar candidates before deduplication. It selects one exactly requested label/value sentence only when neighboring sentences are independently stated numeric facts. The selected source span must pass the existing binding proof again. Source text is not rewritten; offsets and source-unit identity refer to the exact original substring.

Conservative scope: one-result scalar bindings only; no locator, structural slice, record/row, or specialized layout bindings. Current recognition handles explicit English labels and numeric neighboring statements. Related anchors, pronouns, conditions, negation, modality, safety/limit language, and ambiguous sentence shapes retain the whole unit. This does not solve general semantic relevance, Thai sentence segmentation, or all long answers. Matched-child and parent-line candidates converge on one narrowed span; preexisting authoritative bindings are not retroactively rewritten.

Diagnostic ledger:

- Initial reproduction: four independent-neighbor tests failed; four qualification-preservation controls passed (`before.xml`). Both leading/trailing irrelevant facts and decimal values were exercised.
- Hypotheses: excess generated prose; whole-line source binding; citation remapping; slot decomposition. The one-slot plan and same citation source narrowed the trace to binding/materialization.
- Disproof probe supplied an already concise candidate. With two source sentences on one line, finalization reintroduced the neighbor; replacing their separating space with a newline kept the answer concise (`probe-before.json`). Thus fixing the prompt or removing only model prose would not address this path. Static source tracing identified `_parent_line_units` → `_slot_binding_for_parent` → full-span source-owned canonical claim as the mechanism.
- Bounded correction: 131 initial binding/vector regressions passed. Added exclusions for structural/specialized binding types and a matched-child convergence control.
- Final broader suite: 264 passed (`final-tests.xml`). Final targeted suite: 9 passed (`child-tests.xml`); counts overlap.
- `offline-result-02.json` records the first correction projection; `offline-result-03.json` records the final guarded implementation. Final outcome is 9/14 against unchanged fixture expectations. Comparing full final results with `offline-result-01.json` shows only F14 changed. This is an informed regression projection, not fresh independent acceptance or live quality proof.
- Changed-file whitespace check passed. No model, Supabase, ingestion, live retrieval, benchmark, or deployment ran.

Rollback: `tmp/scalar-source-boundary-20260909/` contains original production source, baseline/after hashes, baseline-relative patch, tests, and differential probe. Remove only this correction and its new test file after checking for subsequent edits. Preserve previous uncommitted work.

Remaining failures are unchanged: Thai definition, named quotation (navigation fidelity unresolved), exhaustive list, conditional question, and contextless clarification. Next diagnosis should address conditional-question planning: distinguish calendar-time requests from access conditions without relaxing actual date/value grounding. Do not broaden this source-narrowing heuristic merely to improve unrelated scores.

## Seventh stage: bounded answer-correctness batch

Completed offline implementation and verification on 2026-09-10; production readiness remains unproven. These are intentional behavior corrections, except consolidation of heading validation into the shared document-structure utility. That consolidation retains independent checks at binding and finalization; it does not remove a safety boundary.

- Conditional questions: distinguish permission questions such as “When may ...?” from calendar requests, and stop treating interrogative inversion as a literal source condition. Explicit date requirements remain enforced.
- Contextless relative follow-ups: ask for clarification; retain the missing-history diagnostic and ordinal advancement when history exists.
- Thai definitions: remove the literal `entity` record-type requirement from the ENTITY_OVERVIEW compatibility specification. Requested entity identity remains a scope constraint; wrong-subject evidence still fails.
- Explicit counted collections: retain the requested count and collection label in existing specification/slot objects. Bind each simple inline member to its own exact source offsets. Require the exact number of unique members, reject qualifiers and malformed lists, and reject conflicting complete source lists. Canonical cardinality now recognizes these collection obligations without imposing their count on shared summary facets. Recognition is deliberately limited to English requests of the form “List all N <label> items” and simple labeled noun lists; general exhaustive extraction is not solved.
- Named headings: validate the full title and ordinal against the same heading line. Binding and finalization share this rule; a different heading cannot donate its title. Four offline tests exercise actual resolution, navigation, binding, and finalization across single/multiple parents, including numeric conditions. External page fetching is mocked with org/bot/document/active-run assertions; this is not a database tenant-isolation test.

Diagnosis and verification ledger:

- Initial batch reproduction: 7 failures, 4 passes. A differential probe isolated the Thai definition failure to the literal record-type constraint. Removing only the serialized date requirement did not fix conditional questions because value-type inference and literal condition filtering independently rejected evidence.
- Intermediate tests exposed a changed missing-history diagnostic, dropped collection scope, merging multiple list members into one canonical claim, overgeneralized summary counts, and arbitrary selection between conflicting lists. Each was corrected before the final verification.
- Broad offline suite: 503 passed (`batch-tests.xml`), including planning, binding, canonical/replay, navigation, Web router, and LINE service tests. After the final shared heading change and malformed-list control, 233 affected tests passed (`shared-heading-tests.xml`). Counts overlap; they must not be added together.
- Final frozen replay: 36 captures, 35 replayable, zero differences (`frozen-replay-final.json`); CONCISE33 remains unreplayable. This does not establish live/replay parity.
- Unchanged diagnostic expectations: `offline-result-04.json` and final `offline-result-05.json` both report 13/14, up from 9/14 before this batch. These fixtures informed fixes and are regression evidence, not independent acceptance. No expectation was changed to improve the score.
- Remaining F06: raw-parent harness omits structural navigation. Its binding selects only `Section 1 Cold storage`; finalization accepts that heading as complete and omits the requested body. The earliest visible undercoverage is the heading-only binding. Real-navigation controls pass, but reachability and behavior of a production fallback with absent structural coverage remain unresolved. Do not weaken completeness checks or report this case as fixed.
- Whitespace check passed. An initial final-check attempt was blocked by automatic approval review due to account usage limits; the later normal authorized retry passed. No live models, Supabase, retrieval, OCR, ingestion, benchmarks, or deployment ran.

Rollback: `tmp/answer-correctness-batch-20260910/` holds baseline originals, source hashes, test XML, diagnostic probes, final replay, and a baseline-relative patch. Reverse only this batch after checking later changes; never reset the preexisting dirty working tree. The new regression test is `backend/tests/test_answer_correctness_batch.py`. Public chat APIs and database schemas were not changed.

Next gate: trace whether production can reach heading-only quotation acceptance without sufficient navigation, then lock fresh independent acceptance expectations covering navigation failure, scope/completeness, conditions/negation, unsupported claims, citations, clarification/refusal, and Web/LINE paths. Do not repeat a live benchmark until this evidence gap and the acceptance protocol are resolved. Stage 2 is bounded implementation verified offline, with that explicit quotation coverage gap; Stage 3 independent acceptance has not passed.

## GitHub publication checkpoint

The answer-pipeline publication contains production changes, regression tests, synthetic fixtures, the offline evaluator/frozen-state audit utilities, and this handoff. Raw captures, generated result files, temporary environments, older standalone replay/evaluation tooling, and unrelated dashboard/ingestion edits remain local. References to those artifacts above describe local evidence; they are not all distributed with this commit.

Verified the exact staged repository snapshot exported to an isolated directory: 305 selected offline tests passed in 84.72 seconds, covering correctness, planning, canonical finalization, source ownership, shared execution, Web/LINE, scalar narrowing, and evaluator controls. This check prevents uncommitted dependencies from masking failures in these paths. Staged whitespace and credential-pattern checks passed. This publication does not close the F06 fallback gap or establish deployment readiness.
