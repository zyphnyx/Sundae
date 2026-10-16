# Real40 evaluation/web entrypoint parity plan

Status: architecture audited; implementation and live verification pending. Planning baseline: commit `9138307` (16 October 2026). This task adds only this document. No production changes, generation, retrieval, database calls, or judge calls are authorized by this plan itself.

Failure class: `EVALUATION_WEB_ENTRYPOINT_MISMATCH`, with secondary risks `PLANNER_ERROR_MISCLASSIFICATION`, `CACHE_PROVENANCE_MISMATCH`, and `ANSWER_PATH_OVERRIDE_MISMATCH`.

## 1. Decision and parity boundary

Make the Real40 generator explicitly build the canonical semantic plan and pass that exact object to the canonical grounded-turn service. Reuse existing production services; do not copy planner prompts, add a new planner, import private router helpers, or modify `backend/app/`.

The smaller alternative—setting a planner-related configuration flag—is insufficient: `plan_and_retrieve` chooses semantic planning only when supplied a plan or a `semantic_plan_fn`; `execute_grounded_turn` does not expose the latter argument. Supplying a prebuilt plan matches the web entrypoint and is the smallest supported change.

This establishes **single-turn semantic-planner/core-service parity**, subject to matching configuration, tenant/bot inventory, input preprocessing, and bot prompt. It does not establish authentication, conversation history, persistence, SSE rendering, or full web behavior parity. Real40 remains development evidence, not independent holdout qualification.

## 2. Audited call paths and findings

| Boundary | Web behavior and source | Current Real40 behavior and consequence |
|---|---|---|
| Input and bot | `routers/chat.py:235`, `:252`; sanitizes input, validates bot/tenant/platform/access, reads bot system prompt | `generate_answers_real40.py:109`; raw dataset question, fixed internal tenant/bot IDs, no bot prompt passed |
| History | `chat.py:257`; loads preceding query before building a plan | `load_history=False`, no session or preceding query; appropriate for independent single-turn cases |
| Semantic plan | `chat.py:75`, `:264`; `_build_live_query_plan` calls `build_semantic_query_plan` | No plan construction; `query_plan` defaults to `None` |
| Grounded service | `chat.py:273`; supplies `query_plan`, service dependencies, bot prompt | `generate_answers_real40.py:109`; supplies question, tenant, bot, no-history, forced Lean |
| Fallback | `query_orchestrator.py:2216–2244`; supplied plan is reused after an exact original-query check; otherwise semantic only if `semantic_plan_fn` exists, else legacy rules | No plan and no semantic callback means `build_query_plan`, observed as `legacy-rules-v1` |
| Answer path | `grounded_answer.py:707`, `answer_rollout.py:10`; web uses configured tenant/bot rollout | Evaluation forces `answer_path="lean"`, bypassing rollout selection and its semantic-review eligibility check |
| Planner failure | `chat.py:78`; `SemanticPlannerError` becomes HTTP 503 before retrieval/generation, with sanitized retry metadata | Broad exception handler records `SYSTEM_ERROR`; needs a specific planner stage and retained planning telemetry |
| Current frontend | `frontend/src/pages/WebChatPage.tsx:647`, `frontend/src/api/endpoints.ts:239`; calls `/api/chat/ask/stream` | Generator uses nonstreaming `execute_grounded_turn` |

Streaming also prebuilds the semantic plan (`chat.py:760–772`) and calls `plan_and_retrieve` with it (`:831`). It then uses `prepare_answer_context`, `generate_response_stream_for_path`, and `finalize_response_stream_for_path` (`:881`, `:968`, `:992`). Thus planner parity is shared across both routes, but a successful nonstreaming smoke cannot certify streaming delivery. `grounded_answer.py:736–739` explicitly preserves a nonstreaming empty-evidence-slot omission that differs from streaming; do not silently change this contract.

Existing `evaluation/run_archetype_benchmark.py:321–351` already demonstrates prebuilding a semantic plan, passing it to the grounded service, and timing it separately. Reuse that service-call pattern, not the whole benchmark runner or its scoring/fixture logic.

### Dependencies and exact arguments

| Item | Required implementation decision |
|---|---|
| `build_semantic_query_plan` | Import from `app.services.query_orchestrator`, inside the existing non-dry-run import boundary. Signature: `user_query`, keyword-only `organization_id`, `bot_id`, optional `previous_query`, `supabase`, `semantic_plan_fn`, `authorized_documents` (`query_orchestrator.py:1587`). |
| Tenant/bot | Use the same `ORGANIZATION_ID` and `BOT_ID` for planning and execution. Record both in provenance; neither dataset document names nor reference answers may become retrieval filters. |
| Database lifecycle | Preserve `init_supabase`/`close_supabase` and `finally` cleanup. Obtain `get_supabase()` after initialization and pass the same client to both service calls. No session/chat writes. |
| Authorized inventory | Leave `authorized_documents=None` and let `load_authorized_documents` load tenant- and bot-linked documents. It reads `documents` and active-run `document_title_identities` (`:1226`). Do not substitute a dataset target or an unvalidated hand-picked inventory. Synthetic tests may inject a fake inventory. |
| Inventory error handling | Existing service permits filename-only inventory for an explicitly absent additive title table (`42P01`/`PGRST205`), but fails closed on other inventory errors (`:1309`). Preserve that behavior; add no evaluation-only fallback. |
| Planner implementation | Leave `semantic_plan_fn=None` for the standard path; production chooses `plan_semantic_query`. Do not pass `semantic_plan_fn` to `execute_grounded_turn`, whose signature has no such parameter. |
| Planner model/settings | `semantic_query_planner.py:620–638`: actual model is `query_transform_model or llm_model`, temperature 0, 768 predicted tokens, `ollama_num_ctx` (fallback 8192), and `query_transform_timeout_seconds`. These are runtime dependencies even though named “query transform.” Calling the semantic builder is not gated by `query_transform_mode`. |
| History/session | Pass `previous_query=None`, `session_id=None`, `platform_user_id=None`, `load_history=False`. This matches a first web turn; do not chain Real40 cases or load production conversation history. |
| Preprocessing | Reuse `sanitize_user_input` from `app.core.utils` (`utils.py:148`) and validate the web request's length/nonempty constraints. Preserve raw `record.query=case["question"]` for `real40_integrity.validate_pair`; capture `effective_user_query` separately. Planner and executor must receive the same effective string. Do not silently score a materially altered question without recording the change. |
| Bot prompt | In evaluation-only preflight, read the selected bot with an explicit organization filter; require an active web-enabled bot and obtain `system_prompt or None`. Pass it as `system_prompt`. Record a content hash, not secrets. This reproduces prompt context, not user-specific access/visibility checks; those stay outside the service benchmark. Do not call private `_validate_bot` with a fabricated user. |
| Answer rollout | Keep the study's Lean override explicit, but preflight `choose_answer_path(organization_id, bot_id)` without override and require it to be Lean, including semantic-review eligibility. If web would choose legacy, stop with a configuration mismatch; do not change settings or call the run “web parity.” Record requested, configured, and actual paths. |
| Retrieval arguments | Pass `retrieval_top_k=10`, `rerank_top_k=5`, `transform_fn=transform_query`, `embedding_service_factory=get_embedding_service`, `retrieve_fn=retrieve_and_rerank`, `plan_and_retrieve_fn=plan_and_retrieve`, matching `chat.py:282–288`. Defaults currently resolve to these same services; explicit arguments make the contract testable. |
| Transformation nuance | Use the actual imported `transform_query` function, not a wrapper: `query_orchestrator.py:2359` recognizes function identity and passes `None` to Lean retrieval for semantic plans, avoiding a second language-model transform. `lean_retrieval.py:811–819` then uses the semantic retrieval query. Do not invoke transform/retrieve separately before the grounded call. |
| Generation | `generate_response_fn=generate_response` matches the nonstreaming router. Lean uses its own canonical generator; do not replace it to force deterministic answers. Leave normal verifier/reviewer gates intact. |
| Errors | Import `SemanticPlannerError` and `SEMANTIC_PLAN_VERSION` from `app.services.semantic_query_planner`; import `planner_retry_metadata` from `app.services.answer_outcome` for safe retry projection. Do not import FastAPI/router code just to reproduce HTTP exceptions. |

The inventory, model, embedding/reranker services, and source database must already be available to the configured runtime. This audit verifies their wiring, not their current availability or database contents.

## 3. Planned evaluation-script changes

Modify `backend/evaluation/generate_answers_real40.py` only for runtime wiring, and add focused evaluation tests. No production refactor is necessary.

1. Preserve `--dry-run` as a zero-network, zero-model, zero-output-write branch before live imports/database initialization. It may describe the **requested** semantic version, but must report that planning was not executed.
2. For a real run, perform the bot/prompt and rollout preflight above within database cleanup scope. Compute the expanded immutable provenance and validate resume before any planner/model call. Retain existing frozen-output protections and refusal to overwrite an existing run.
3. Before each turn, sanitize/validate the question, initialize planning/turn timing and error-stage fields, and build exactly one canonical plan. The planner may perform its own existing bounded constraint repair; do not add runner retries.
4. Require the returned `query_plan.plan_version == SEMANTIC_PLAN_VERSION` (currently `semantic-v1`) and `query_plan.original_query == effective_user_query`. Serialize the plan into the record **before** executing the grounded turn, so later failures do not erase successful planning evidence.
5. Pass the plan object and dependencies below, then use the existing `telemetry(res)` and outcome capture. Check actual `res.planned.plan.plan_version` against the expected version and actual answer path against Lean. Treat mismatch as an entrypoint-contract error and stop the run; do not relabel a legacy plan as semantic.

Proposed call contract (illustrative code in this document only):

```python
query_plan = await build_semantic_query_plan(
    user_query=effective_user_query,
    organization_id=ORGANIZATION_ID,
    bot_id=BOT_ID,
    previous_query=None,
    supabase=client,
)
res = await execute_grounded_turn(
    user_query=effective_user_query,
    organization_id=ORGANIZATION_ID,
    bot_id=BOT_ID,
    session_id=None,
    platform_user_id=None,
    previous_query=None,
    query_plan=query_plan,
    load_history=False,
    supabase=client,
    system_prompt=bot_system_prompt,
    retrieval_top_k=10,
    rerank_top_k=5,
    transform_fn=transform_query,
    embedding_service_factory=get_embedding_service,
    retrieve_fn=retrieve_and_rerank,
    plan_and_retrieve_fn=plan_and_retrieve,
    generate_response_fn=generate_response,
    answer_path="lean",
)
```

Capture `semantic_planning_seconds` in `finally` so failed planning has a duration too. Keep existing grounded/retrieval timings unchanged: those begin after the external semantic call. `latency_sec` must include planning plus execution and case overhead; do not add nested timing totals twice. Record unavailable downstream timings as null.

### Planner errors: fail closed, never count as safe abstention

Handle `SemanticPlannerError` before the general per-case exception handler:

- Do **not** retry using `build_query_plan`, call the executor with `query_plan=None`, or invent a refusal answer. Web planning fails with HTTP 503 rather than silently answering through legacy.
- Store `outcome="SYSTEM_ERROR"`, `completed=False`, `error_stage="semantic_planning"`, a source-free error code, `web_equivalent_status=503`, and `planner_retry_metadata(exc.planner_retry)`. Empty answer, null raw answer, and empty contexts are truthful because retrieval never ran.
- Record `requested_plan_version=SEMANTIC_PLAN_VERSION`; actual `plan_version` is null if no plan was returned. Do not fabricate a serialized successful plan. Mark downstream traces unavailable; preserve sanitized planner failure metadata as such.
- Keep the record in its original answerable/negative denominator. Existing measurement-v2 must never count `SYSTEM_ERROR` as a negative pass or collapse it into a metric score of zero. Resume may retry these failed records only when the new fingerprint matches.
- A **valid semantic plan requesting clarification** is different from an exception: execute it through the canonical service and preserve its actual outcome, including `CLARIFICATION` or document-status responses. Do not force `REFUSED`.
- Inventory/preflight/input failures and downstream execution failures retain their own stage. A downstream failure preserves the already-built plan/version; never call it a planner failure merely because no answer was returned.

## 4. Provenance, output isolation, and resume

The current `source_versions()` (`real40_integrity.py:43`) already hashes all production Python plus the generator/helper and records the Git commit. Changing the generator therefore invalidates old generation fingerprints. Keep this protection and add explicit semantic-entrypoint provenance rather than relying only on implicit source differences.

Extend `generation_provenance` with:

- A new generation-contract identifier, e.g. `real40-semantic-entrypoint-v1`, and `planner_version_requested=SEMANTIC_PLAN_VERSION`.
- `organization_id`, `bot_id`, `history_mode="single_turn_no_history"`, preprocessing version/source identity, bot prompt hash, and bot-context fingerprint.
- Explicit planner configuration: `query_transform_model`, resolved model (`query_transform_model or llm_model`), `query_transform_timeout_seconds`, `query_transform_mode`, `ollama_num_ctx`, and source fingerprint for fixed request settings/prompt. The current safe-prefix filter omits `query_transform_*` and `ollama_num_ctx`; extend it with an explicit safe field list. Do not hash/log credentials or connection URLs.
- Model digest/version when available; a mutable model tag alone does not establish identical model weights. Missing digest stays unknown, not an invented revision.
- Requested/rollout-selected answer path, existing Lean/retrieval settings, bot prompt hash, dependency identity through the source fingerprint, and corpus/active-ingestion snapshot identity. Keep unknown corpus identity explicit. A free-form `--corpus-version` value must refer to a verified unchanged snapshot, not a made-up bypass token.

Keep the existing construction `run_fp = fingerprint(full_dataset, provenance)` and `case_fp = fingerprint(case, run_fp)`; do not replace it with a hash of only case ID, question, or plan-version label. Preserve the current strict Git-commit identity rule rather than weakening resume just because a later commit appears harmless.

Before accepting resume: require all provenance keys and exact fingerprints, enforce the requested semantic contract, and require completed cached cases to have an actual semantic plan/version. Reject old legacy, missing-provenance, mixed-contract, changed tenant/bot/prompt/model/settings/corpus/dataset caches before model work. A failed planner record may have null actual version and must be retried rather than reused as complete. Preserve the existing guard against discarding cached IDs through a smaller `--limit` selection.

Use a new default output namespace when implementing, e.g. `scratch/ragas-real-40-semantic-v1/raw-real-40-semantic.json`; pass fresh paths explicitly for smoke/full runs. Never overwrite or relabel the frozen baseline, prior diagnostic raw, continuation manifest, or evaluated reports. Newly scored reports must use the new raw hash/dataset/config fingerprint; no reuse of legacy judge results. Generation-contract revision does **not** change Ragas thresholds or the measurement-v2 scoring protocol.

## 5. Offline verification before any live smoke

Add `backend/tests/test_real40_entrypoint_parity.py` with independent synthetic data and blocked real network/model/database access. No Real40 question text, document aliases, or expected answers belong in production or test helper logic.

Required examples:

1. **Harbor dispatch handbook:** question asks for a particular numbered section in a named synthetic handbook. Exercise the real `build_semantic_query_plan` server compilation with a fake semantic decision and fake authorized inventory. Verify a semantic plan, preserved section/document scope, and exactly one prebuild; pass the identical plan to the executor and prove the legacy builder is not invoked.
2. **Orchard maintenance handbook:** an independent property question with two synthetic document candidates. Verify authorized document scope survives planning/retrieval and is not replaced by dataset labels. A valid ambiguous/deictic decision follows canonical clarification rather than falling back to legacy.

Additional contract checks:

- Production dependency forwarding matches the nonstreaming router, including exact `transform_query` identity. For a semantic Lean plan, use the real orchestration branch with mocked leaf services and assert no second query-transform model call. Metadata/direct-answer plans may legitimately skip retrieval/generation.
- Invalid/timeout/transport `SemanticPlannerError`: no executor invocation, source-free retry metadata, accurate planning duration, null actual version, and `SYSTEM_ERROR`; test both answerable and negative cases against `evaluate_case` to show neither passes.
- A successful plan followed by executor failure retains the actual plan/version and the downstream error stage. A returned legacy version fails the entrypoint contract rather than being relabeled.
- First-turn inputs have no history/session loading; original query remains evaluable while effective-query preprocessing matches web. Bot prompt is forwarded; a rollout disagreement stops preflight.
- Resume rejects legacy/missing/mixed fingerprints and changes to tenant, bot prompt, resolved planner model, timeout/context settings, corpus, and dataset. Same-provenance completed semantic records reuse successfully; failed planning records retry.
- `--dry-run --limit 1` initializes no database/Ollama/embedding/judge services, creates no raw artifact, and does not claim an observed semantic version.
- Planner/core parity must have dedicated tests. `test_router_chat.py:62–71` deliberately replaces `_build_live_query_plan` with a legacy fixture for delivery isolation; that suite being green alone does not prove this change.
- Add a synthetic in-process `/api/chat/ask/stream` contract check with fake authentication/inventory and mocked model/DB leaves. Compare prebuilt plan/version, retrieval arguments, accepted outcome, and notice/source handling with the nonstreaming contract. Do not compare arbitrary token segmentation or call this live UI qualification.

Proposed implementation validation commands (new test file must exist first; not executed in this planning step):

```powershell
$env:PYTHONPATH='backend'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
backend/venv/Scripts/python.exe -B -m pytest -p pytest_asyncio.plugin -p anyio.pytest_plugin backend/tests/test_real40_entrypoint_parity.py backend/tests/test_real40_integrity.py backend/tests/test_real40_lifecycle_analysis.py -q
backend/venv/Scripts/python.exe -B -m pytest -p pytest_asyncio.plugin -p anyio.pytest_plugin backend/tests/test_semantic_query_planner.py backend/tests/test_semantic_planner_timeout.py backend/tests/test_planner_failure_telemetry.py backend/tests/test_planner_retry_telemetry.py backend/tests/test_query_orchestrator.py backend/tests/test_grounded_answer.py backend/tests/test_router_chat.py -q
backend/venv/Scripts/python.exe -B backend/scripts/check_eval_leakage.py
git diff --check
git diff --name-only -- backend/app/
```

Run through an offline network guard; Windows asyncio needs its internal local socket pair, but real HTTP/model/database connections must remain blocked. Record all failures as failures; do not change expected answers, rejection outcomes, or scores to make the wiring pass.

## 6. Bounded smoke protocol and acceptance

No live smoke or full evaluation is performed now. After implementation and offline checks, run the following as a separate execution step with its output isolated.

**Configuration-only dry run:**

```powershell
backend/venv/Scripts/python.exe -B backend/evaluation/generate_answers_real40.py --dry-run --limit 1 --output scratch/ragas-real-40-semantic-smoke/raw-smoke.json
```

Expected: one selected case, zero network calls, no raw output. This proves argument selection and the dry-run boundary only. A printed requested `semantic-v1` is not evidence of executing that path.

**One live development case, after separate authorization:**

```powershell
backend/venv/Scripts/python.exe -u -B backend/evaluation/generate_answers_real40.py --limit 1 --output scratch/ragas-real-40-semantic-smoke/raw-smoke.json
```

Use a fresh nonexistent path (choose a new path if occupied), no resume, no evaluator, and no second attempt merely to improve an outcome. The selected case is a development case, not holdout inspection. This performs real inventory/database/model work; do not execute it under the current planning-only instruction.

Inspect the raw record for:

- Exactly one case and its new generation fingerprint/provenance; tenant/bot/config agree with the intended web context.
- `plan_version` and `plan.plan_version` both equal the imported `SEMANTIC_PLAN_VERSION`, from the actual returned plan. Captured original/effective queries match the actual inputs; no `legacy-rules-v1` fallback.
- Canonical classification, `resolved_documents`, document IDs, retrieval query, answer specification, and locator scope present where applicable. Empty resolved documents may be legitimate; do not require a document match for every intent.
- Captured requested/selected/actual answer path and bot prompt hash; no fabricated metadata. Actual Lean path matches the preflight web selection.
- Nonnegative semantic-planning duration, grounded duration if execution occurred, total wall duration including planning, and explicit error/outcome semantics.
- On planner failure, truthful `SYSTEM_ERROR`/503-equivalent metadata and no grounded turn, rather than a false success. Record failure and stop to diagnose; it does not prove runtime semantic-plan capture.

One successful smoke proves wiring for that execution, not correctness for all question types or a quality gain. Synthetic tests cover branches the selected case may not reach. Streaming/frontend and multi-turn runtime parity remain separately pending.

Only after these gates should a separately requested Real40 semantic run be considered. Keep generation settings, corpus, and judge protocol controlled and label the new path distinctly; do not infer planner-only causal gains if model/inventory/config also changed. Independent holdout aggregate evidence is required before any general quality claim.

## 7. Completion gates and present audit validation

Implementation completion requires: focused synthetic tests and relevant existing regressions green; scanner exactly CLEAN; no production diff; frozen artifacts unchanged; semantic resume isolation proven; bounded live capture correctly labeled; and documented limits on SSE/history parity. No acceptance criterion depends on increasing Real40's score.

Present planning task: source call paths and existing test seams audited; no runtime parity change or live smoke executed. Leakage scanner returned **CLEAN! No benchmark leakage detected in production code.** Working-tree/staged whitespace checks passed; staged-file scope is this document only, with no production diff. Runtime tests are specified above for implementation and were not rerun for a documentation-only change. Commit only this file as `docs(eval): plan evaluation and web entrypoint parity`.

Verdict: implement the evaluation-only prebuild and provenance changes after this plan; full web parity and quality qualification remain pending the distinct checks above.
