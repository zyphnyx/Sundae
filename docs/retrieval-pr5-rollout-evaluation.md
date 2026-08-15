# Retrieval PR5 — Controlled rollout and evaluation

PR5 makes the PR1–PR4 retrieval change measurable and reversible. It does not
change ingestion, OCR, answer prompts, SQL, or database state.

## Rollout modes

`RAG_RETRIEVAL_ROLLOUT_MODE` accepts:

- `candidate`: use the current parent-aware and locator-guided path;
- `legacy`: use semantic retrieval with the PR3 parent-aware result shaping,
  without locator navigation;
- `shadow`: evaluate candidate locator resolution/navigation but return the
  legacy evidence to the answer path.

`RAG_RETRIEVAL_ROLLOUT_PERCENT` assigns a stable percentage by hashing
`organization_id:bot_id`. The query, document text, answer, and locator value
are never used for assignment. This prevents a question-template rollout from
becoming hidden special-case routing.

The default is `candidate` at 100%, which preserves the PR4 behavior already
validated locally. Rollback is a configuration-only change to `legacy`; no
migration or re-ingestion is required.

## Shadow evidence

`plan_and_retrieve` exposes a non-persistent `rollout_trace` containing:

- assigned mode, percentage, and stable bucket;
- candidate structural status and decision;
- candidate and legacy parent IDs;
- parent-set overlap;
- the path actually returned to the answer model.

The trace is available in `scripts.diagnose_rag_retrieval` and
`scripts.trace_question`. It is not written to chat messages or Supabase.

## Evaluation

`scripts.evaluate_retrieval` runs the shared production planner in read-only
mode against an isolated evaluation organization/bot. A manifest supplies
evidence expectations; production code never reads those expectations.

The report measures:

- relevant child/parent recall;
- candidate-vs-returned parent recall during shadow mode;
- unique-parent slot diversity;
- locator resolution accuracy;
- structural and final evidence coverage;
- retrieval candidate count;
- p50/p95 latency;
- legacy/candidate overlap in shadow mode.

The manifest supports structural, ordinary semantic, OCR/noise, and negative
cases through generic expected pages, text fragments, locators, and explicit
empty-evidence expectations. It does not generate an expected answer and does
not encode a document-specific retrieval recipe.

## Promotion gates

Run the suite in `shadow` mode first. Promote a candidate only when:

1. all critical structural cases resolve to the intended active-run anchor;
2. final evidence coverage is complete for every required evidence target;
3. negative/ambiguous cases remain fail-closed;
4. non-structural cases do not regress;
5. p95 latency and candidate count remain within the agreed local baseline;
6. no active-run mismatch or cross-tenant evidence appears.

If a gate fails, set the rollout mode to `legacy`, retain the report, and
investigate the trace before changing retrieval parameters.
