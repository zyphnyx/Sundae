# Evidence capacity expansion

Failure class: `EVIDENCE_BUDGET_CAPACITY`.

## Change and overflow behavior

A shared capacity of 64 now bounds draft evidence, per-claim integer indices and
reference counts, direct span schemas, normalization, expanded quote resolution,
review compaction and locator-heading links. The unrelated claim-count and
derivation-item limits were not changed.

Repeated direct references deduplicate before capacity checks. Oversized legacy
tables deduplicate identical quotes only with an explicit old-to-new index remap;
dangling original references remain invalid. Quote expansion exceeding capacity
tries existing referenced-evidence compaction before rejecting. Resolution and
private reference maps use compact indices after deduplication.

Unique evidence beyond 64 is rejected with `lean_evidence_limit`. The delivery
boundary returns CLARIFICATION with a capacity/narrowing message and no citations.
It is neither a successful answer nor a safe evidence-absence refusal. Other
operational error codes retain their classification. This avoids turning a
controlled capacity limit into SYSTEM_ERROR, which previously happened even when
the underlying ValueError was caught or when empty generation drafts were returned.

Deliberate safety interpretation: do not silently truncate a claim's citations to
64. That can remove the evidence proving a condition, name or count operand.
Safe deduplication is attempted; genuinely oversized requests are bounded through
explicit clarification. No evidence, facts or source membership are fabricated.

## Independent synthetic evidence

Generated inventories with 30, 40 and 48 unique source units normalize, resolve,
compact and validate. A 40-span draft reaches semantic review. Additional tests
cover repeated direct references, legacy duplicate index remapping, direct and
legacy unique overflow, quote-expansion overflow, and wire-schema capacity.

Three existing capacity-boundary tests intentionally changed from 24/25 to
48/49 (including the decoder's maximum index assertion). Their expected rejection and reference-reuse behavior is unchanged; the
capacity boundary is the requested behavior change. No other expected regression
values were changed.

## Validation ledger

- Initial focused run: 26 passed, two failed. Those failures reproduced the
  delivery taxonomy classifying caught capacity overflow as SYSTEM_ERROR.
- First broad run: 791 passed; one decoder-schema assertion still expected 24.
  It was updated to the explicitly requested maximum of 48.
- Final broad Lean/reviewer/direct-citation/scoped/refusal/outcome regression:
  **795 passed in 47.99 seconds**.
- Capacity expanded to 64: **70 capacity-related tests passed in 4.01 seconds**,
  including 13 independent synthetic capacity cases with live error code routing.
- AST leakage scanner: **CLEAN**. `git diff --check`: passed.

Validation used `PYTHONPATH=backend;scratch`, disabled plugin autoload and explicit
`pytest_asyncio.plugin`, `anyio.pytest_plugin`, `phase3_offline_plugin` plugins.
Windows test files were expanded with `Get-ChildItem`; the offline plugin blocked
real HTTP/socket connections while preserving local asyncio initialization.

Tests mock semantic reviewers and disable external connections. No benchmark
generation, external judge or holdout evaluation was run. No evaluation-specific
production wording or branches were added. Live quality qualification remains
pending; larger evidence sets still consume the unchanged model context budget.
