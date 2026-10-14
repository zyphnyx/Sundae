# Reviewer contract refactor, Step 1

Failure classes: `REVIEWER_SELF_CONTRADICTION` and
`REDUNDANT_VERDICT_MISALIGNMENT`.

## Model-facing contract and status authority

The live reviewer schema/prompt requests claim support, required-field mappings,
entity coverage for unit citations, and per-item support for counts. It no longer
requests aggregate satisfaction, completeness or disposition. Obsolete aggregate
keys in a historical wire response are discarded after strict typed parsing.
They cannot force a live refusal or authorize a live answer.

Python computes coverage from the exact required-field keys intersected with
surviving review indices. Missing mappings never establish coverage. Entity and
item failures remove claims before aggregation; references to pruned claims do
not survive. Complete required coverage establishes satisfaction; strict scope
rejects incomplete coverage. Without required fields a surviving substantive
claim suffices. Count derivation, item, numeric, entity, polarity, context-boundary,
missing-field and partial-policy checks remain active. Semantic support for a
count explicitly requires proof of its exhaustive boundary in the prompt.

The private trace records the original semantic review separately from derived
aggregate results. This is a new contract, not an OR override of contradictory
aggregate decisions. Field mappings remain model judgments: lexical occurrence
is not proof of role or condition. A wrong semantic review can still yield wrong
coverage; this refactor eliminates redundant disagreement, not semantic error.

## Compatibility and configuration

SupportReview accepts optional historical aggregate values for explicitly injected
in-process reviewer callbacks. Their conservative legacy veto/status behavior
is retained to preserve existing caller contracts and boundary regression tests.
The live model path clears those values and always uses derived aggregation.
The two existing model-schema tests now assert the intended semantic-only wire
contract using supported source content. Their obsolete not-found schema
expectation was removed; other existing expected outcomes were preserved.

`reviewer_model` defaults to None. Only stage `review` selects that model when
configured; generation retains `llm_model`. Trace provenance records the model
actually selected. No environment setting was changed or service restarted.

## Independent synthetic evidence

Two chamber/cabinet records verify complete owner/date coverage without model
aggregate booleans. Additional tests cover missing/all-empty/absent mappings,
strict versus partial policy, entity rejection, mappings to pruned claims,
role swaps and unsupported negative assertions, obsolete wire flags, schema and
prompt exclusion, plus independent reviewer model selection and default fallback.
All model transports are mocked; external connections are blocked in tests.

## Validation ledger

- Initial broad regression: 735 passed, two obsolete model-disposition schema
  tests failed. They were updated for the explicitly requested wire contract.
- First new focused run: 28 passed, three assertions incorrectly assumed the
  synthetic record request allowed partial scope. The cases now exercise both
  policy settings and assert their respective rejection contracts.
- Requested reviewer/Lean/direct-citation suite plus scoped/refusal regressions:
  **752 passed in 45.58 seconds**, including 15 new synthetic cases.
- After final trace cleanup: **35 focused tests passed in 1.25 seconds**.
- Final AST leakage scanner: **CLEAN**; `git diff --check`: passed.

Tests ran with `PYTHONPATH=backend;scratch`, plugin autoload disabled, and
explicit `pytest_asyncio.plugin`, `anyio.pytest_plugin`, and
`phase3_offline_plugin` plugins. Windows test paths were expanded with
`Get-ChildItem` for all Lean/scoped/refusal files. No real HTTP requests were
allowed by the offline transport plugin.

No benchmark generation, external judge, or holdout evaluation was run. No
evaluation-specific production terms or branches were added. Quality and
independent holdout qualification remain pending.
