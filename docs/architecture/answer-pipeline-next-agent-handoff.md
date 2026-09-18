# SUNDAE continuation handoff — 2026-09-11

> Superseded checkpoint (2026-09-12): the friend's branch was fast-forward merged to `3195824`. Read `docs/architecture/sawasdichai-merge-review-20260912.md` before acting on the older next steps below. Review reproduced three unresolved navigation/collection boundary defects; no corrective production edits were made during that merge review.

## Start here

Continue “Concise answers without weaker grounding.” The latest bounded implementation is committed and pushed. The next concrete task is to establish whether production can accept a heading-only answer to a request for a section quotation when structural navigation is unavailable or insufficient. Resolve that evidence gap before independent acceptance evaluation or further pipeline restructuring.

Read `AGENTS.md`, this handoff, and `docs/architecture/answer-pipeline-refactor-progress.md`. The progress note is chronological: its later stages supersede earlier “next” instructions. Recheck current code and working-tree state; do not treat this handoff as proof of future state.

## Repository and published baseline

- Workspace: `C:\Users\zypny\Desktop\Sundae`; PowerShell; backend Python virtual environment at `backend/venv`.
- Branch: `codex/p1-reliable-deployment`.
- HEAD verified locally when writing this handoff: `b81e58055c60c33927521c189df61561eb88a5c5`.
- Commit: `fix(rag): consolidate grounded answers and correct bounded answer planning`.
- GitHub: https://github.com/zyphnyx/Sundae/commit/b81e58055c60c33927521c189df61561eb88a5c5
- Push succeeded and remote SHA matched during the preceding publication task. No merge or deployment was performed.
- Commit contains 40 files: answer-pipeline source, regression tests, synthetic fixtures, selected diagnosis utilities, and the implementation progress note. This new continuation handoff is local until separately committed.

The workspace remains dirty. Older inbox/LINE/dashboard/frontend, ingestion, evaluation infrastructure, generated reports, raw captures, and local environments were intentionally excluded. Do not `git add .`, reset, clean, or discard them. A clean GitHub checkout does not contain every local artifact referenced below. Preserve these differences and explicitly identify missing evidence instead of recreating it as though captured live.

## What was implemented

- Consolidated outer finalization and generation argument handoffs; reduced duplicate canonical draft handling. Channels retain transport, authentication, persistence, and delivery responsibilities. Full streaming/nonstreaming generation parity is not proven.
- Planning owns requested summary facets; specification metadata survives relevant reconstruction paths. Streaming loads the preceding query before persisting the new user question.
- Narrowed a supported scalar source span when independently stated neighboring numeric facts are irrelevant. Exact source offsets and proof are retained. Conditions, negation, ambiguous references, structural units, and specialized bindings remain protected. This is bounded English/numeric recognition, not general relevance filtering.
- Distinguished permission questions such as “When may ...?” from calendar requests and literal source predicates.
- Contextless relative follow-ups clarify; history-based ordinal advancement remains supported.
- Thai entity definitions no longer require the literal internal type `entity` in source text. Requested subject identity is still enforced.
- Explicit English counted collections preserve label/count and bind each item to an exact source span. Missing, extra, duplicate, qualified, malformed, and conflicting lists fail closed. General exhaustive extraction remains outside this bounded correction.
- Binding and finalization share same-line full-heading title/ordinal validation while independently enforcing their safety checks.

Relevant code: `answer_spec.py`, `evidence_slots.py`, `query_orchestrator.py`, `rag_pipeline.py`, `citation_utils.py`, `grounded_answer.py`, `llm_generator.py`, `section_answer.py` under `backend/app/services`; `query_intent.py` and `document_structure.py` under `backend/app/utils`; Web streaming in `backend/app/routers/chat.py`.

## Evidence and limits

| Evidence | Result | What it establishes |
| --- | --- | --- |
| Broad working-tree offline suite | 503 passed | Regression coverage before final shared heading change |
| Final affected suite | 233 passed | Coverage after that change; overlaps the 503 |
| Isolated staged snapshot | 305 passed, 84.72 seconds | Selected paths work without excluded local edits |
| Frozen captured-state replay | 35 replayed, zero differences | Stability on available frozen states; 36 captures total, CONCISE33 unreplayable |
| Synthetic diagnostic fixtures | 13/14, previously 9/14 | Informed regression results; not independent acceptance or live quality |

Do not add overlapping test counts. No live models, Supabase, retrieval, OCR, ingestion, benchmarks, or deployment ran in the recent offline batches. Mocked org/bot/document assertions do not prove database tenant isolation.

Committed fixtures: `backend/evaluation/answer_acceptance/20260909/fresh_cases.json`. Runner: `backend/scripts/evaluate_fresh_answer_boundaries.py`. It injects raw parents and candidate wording through planning, binding, and finalization; it omits retrieval and structural navigation. Expectations were not changed after observing results. These fixtures informed fixes and are no longer a holdout.

Local evidence:

- `backend/evaluation/answer_acceptance/20260909/offline-result-01.json` through `offline-result-05.json`; keep immutable.
- `tmp/answer-correctness-batch-20260910/`: baseline originals/hashes, probes, test XML, `frozen-replay-final.json`, `slice.patch`, and `after-sha256.json`.
- `tmp/scalar-source-boundary-20260909/`: preceding scalar correction evidence and rollback material.
- `tmp/github-publish-tests.xml`: isolated snapshot test report.
- `backend/evaluation/concise_answers/20260908/`: historical captures; check fingerprints before interpreting them as current.

## First unresolved issue: F06 quotation coverage

In final diagnostic result 05, source text contains:

```text
Section 1 Cold storage
Samples must remain below 7 degrees Celsius.
Section 2 Transport
Use insulated containers.
```

The bound source unit contains only `Section 1 Cold storage`. Finalization returns that heading with a citation and marks the answer complete, omitting the requested section body. The earliest observed undercoverage is binding; this is an offline raw-parent observation, not a proven live production failure.

Four tests in `backend/tests/test_answer_correctness_batch.py` run real locator resolution → navigation → binding → finalization with mocked page fetching. Both single/multiple-parent layouts and numeric/non-numeric bodies pass. This proves the tested navigation route, not every fallback.

Next work, in order:

1. Read the relevant debugging/qualification skills. Trace actual Web nonstreaming, Web streaming, and LINE calls through `plan_and_retrieve`, locator resolution/navigation, binding, and finalization.
2. Determine what happens when navigation is absent, incomplete, fails, or cannot prove the requested boundary. Find whether semantic parents can reach the same heading-only acceptance. Record callers, guards, actual data, and verified line references.
3. Write a faithful offline reproduction at the earliest reachable boundary, with positive complete-quotation and negative missing/truncated/wrong-section controls. Do not invent missing source parents or bypass navigation status to claim live parity.
4. If reachable, implement the smallest correction that requires the requested body/coverage or returns the existing clarification/abstention behavior. Preserve exact quotation wording, attached conditions, citations, and fail-closed grounding. If unreachable, document the guards and the harness limitation; do not change production merely to obtain 14/14.
5. Verify affected tests and frozen replay only where relevant. Preserve old artifacts; label reconstructed projections separately. Finish diagnosis, implementation if justified, verification, and notes as one meaningful batch.

## Acceptance and roadmap

After the F06 reachability question is resolved, define fresh cases and expected outcomes before observing outputs. Cover scope, exhaustive completeness, conditions/negation, citation ownership, unsupported claims, clarification/refusals, navigation failure, and Web/LINE behavior. Evaluate usefulness/conciseness independently from the pipeline's own acceptance flags. Passing regression tests alone is insufficient.

Roadmap: bounded cleanup completed → answer correctness implemented offline with the explicit quotation gap → independent acceptance pending → full Web/LINE experience → tenant/dashboard release verification → operations/deployment/rollback → controlled pilot. The progress note's numbered implementation stages are not these roadmap stage numbers.

Preserve OCR, retrieval, provenance, tenant isolation, and fail-closed grounding. Freeze new abstractions unless they replace an identified responsibility and have a concrete failure-based justification. No public chat API or database schema change is needed for the present task. Do not start another live benchmark under the offline-only phase.

User prefers concise English, understandable status/next-step explanations, and complete work batches rather than repeated small “continue” turns. Do not spawn agents without a current instruction authorizing delegation. This handoff request itself authorizes documentation, not a new refactor or deployment.
