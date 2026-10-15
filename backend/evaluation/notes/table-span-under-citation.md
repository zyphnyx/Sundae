# Column-table prompt activation and citation guidance

Failure classes: `TABLE_SPAN_UNDER_CITATION` and
`TABLE_COLUMN_PROMPT_SELECTION`.

## Change

Table prompt selection now recognizes row markers, column markers (both numbered
and structured IDs), and the requested compact Markdown separator marker. Existing
summary precedence and scoped-lookup heading guidance are preserved.

The table prompt requests self-contained facts with entity, property, period,
value and unit supported by the evidence. All units proving the entity label,
column header/cell value and separate measurement unit/scaling factor must be
cited together. It prohibits entity-only/value-only under-citation and invented
units. Existing entity-inventory wording is retained.

No verifier gates were relaxed and no source-repair or automatic citation
expansion was added. Prompt guidance is not a deterministic guarantee that a
model will select the correct cell or cross-column relationship; semantic review
continues to verify ownership, qualifiers and relations.

## Independent evidence and validation

Synthetic Nursery/Freight column tables separate entity, seasonal value and unit
across three spans. Complete citations pass the existing deterministic claim
checker; entity-only citations fail with `unsupported_number`, despite the value
appearing elsewhere in the same parent. Prompt-selection controls cover both
column marker formats and a Depot Markdown table.

- Before implementation: 35 table tests passed; three new selection cases failed.
- Final offline regression: **780 passed in 47.69 seconds**, including all
  **38 table tests** and Lean/scoped/reviewer/capacity/refusal regressions.
- Final AST leakage scanner: **CLEAN**. `git diff --check`: passed.
- Existing expected test values were unchanged.

The table file pattern is `test_lean_table*.py`; it was expanded with PowerShell
`Get-ChildItem` because pytest does not expand Windows wildcard arguments. Tests
used `PYTHONPATH=backend;scratch`, disabled plugin autoload and explicit asyncio,
anyio and `phase3_offline_plugin` plugins to block external connections.

Tests mock all model transports; external connections are blocked. No evaluation
case text or expected answers were used for the fixtures or production prompts.
No live generation, external judge or independent holdout was run. Quality
qualification remains pending.
