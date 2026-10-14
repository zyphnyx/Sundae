# Auxiliary claim pruning

Failure classes: `AUXILIARY_CLAIM_CONTAMINATION` and
`ONE_TO_ONE_FIELD_MAPPING_BIAS`.

## Mechanism

After numeric, entity, polarity, item and semantic checks, complete required-field
coverage permits pruning verified claims that supply no required field. Verified
count derivations remain even when unmapped. Selection uses the review's original
one-based indices before claim/evidence compaction; mapped facts therefore retain
their ownership after preceding unsupported claims are removed. Only selected
evidence sources reach rendered citations and parent metadata.

Pruning requires actual field mappings and complete coverage. It does not change
acceptance gates or infer coverage from text. No-required-field requests retain
all verified claims. Summary shape is explicitly excluded, including summaries
whose planner supplied required-field keys, because this task targets record
answers and must not truncate substantive summaries through incidental mappings.

Auxiliary removals appear in `lean_pruned_auxiliary_claims`, with original review
index, text and reason. They are not unsupported claims and do not populate
`dropped` or manufacture a partial-answer warning. Unsupported claims retain the
existing failure/partial rules. The auxiliary trace is not projected into public
answer metadata by the existing metadata allowlist.

## Prompt changes

Generation excludes unrequested disclaimers, metadata, copyright notices,
sample-data labels and testing boilerplate through generic instructions. Locator
generation inherits and repeats this relevance rule. Reviewer guidance explicitly
permits one claim to supply multiple fields and forbids mappings that lack the
requested fact. No field-to-claim one-to-one assignment is implied.

Explicit requests to quote/explain a notice still require supported notice text.
This is a request-scope distinction rather than an entity or phrase allowlist;
otherwise legitimate notice-extraction requests would regress. No disclaimer
substring filter, evaluation-specific wording or document-specific branch was
added. A disclaimer incorrectly mapped to a field can still survive: prompt
guidance reduces the risk but cannot independently prove semantic mapping quality.

## Independent synthetic evidence and validation

English chamber ownership/day and Thai equipment-room ownership/day records
each demonstrate one claim supplying two fields, with an unmapped physical
description removed. Controls cover summaries/open questions, unmapped verified
counts, original indices after semantic pruning, incomplete-field rejection and
explicit literal-notice requests.

- Before implementation: three failures and four passes reproduced auxiliary
  contamination, with summary and count controls passing.
- Requested Lean/reviewer/direct-citation suites plus scoped/refusal regressions:
  **759 passed in 45.79 seconds**.
- Final auxiliary suite after adding incomplete-coverage and literal-notice
  controls: **9 passed in 0.96 seconds**.
- AST leakage scanner: **CLEAN**. `git diff --check`: passed.
- Existing expected test values were unchanged.

Validation used `PYTHONPATH=backend;scratch`, plugin autoload disabled and explicit
`pytest_asyncio.plugin`, `anyio.pytest_plugin`, `phase3_offline_plugin` plugins.
Windows test paths were expanded with `Get-ChildItem` for Lean/scoped/refusal
files. The offline transport plugin prevented external calls.

All reviewer transports are mocked and tests block external connections. No
benchmark generation, external judge or holdout evaluation was run. Independent
live/holdout quality qualification remains pending.
