# Target subject reviewer enforcement

Failure class: `CROSS_ENTITY_OVER_ANSWERING`.

## Change and enforcement behavior

When an answer specification carries a target subject in `scope` (`subject`, `organization`,
or `entity`), that scope is now explicitly bound into the semantic reviewer's prompt.

Claims and supporting evidence must specifically pertain to and prove facts about the target
subject. If the evidence describes an unrelated organization, institution, or entity,
or if the source does not establish that the facts apply to the target subject:
1. The claim is rejected (`supported = false`).
2. Required fields are not supplied (mapped to `[]`).

Python's deterministic verdict derivation (`derive_lean_review_verdict`) derives
`query_satisfied = False`, `scope_complete = False`, and `status = 'insufficient'`.
The answer pipeline cleanly abstains with `INSUFFICIENT_EVIDENCE` or `REFUSED`,
preventing cross-document entity leakage and false positives on negative guardrail cases.

## Independent synthetic evidence

Added `test_target_subject_included_in_review_prompt` in `test_reviewer_contract_refactor.py`
verifying that target subject constraints are injected into the review messages.
Existing contract tests for field mapping, auxiliary pruning, and derived verdicts pass.

## Validation ledger

- Focused reviewer contract tests: **16 passed in 0.91 seconds**.
- Consistency & retained scope tests: **62 passed in 4.05 seconds**.
- Pruning tests: **9 passed in 0.91 seconds**.
- AST leakage scanner: **CLEAN**.
