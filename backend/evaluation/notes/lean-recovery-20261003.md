# Lean answerability recovery — implementation record

User-authorized generic corrections following the score-regression diagnosis.
This record contains synthetic validation and aggregate findings only. Private
case traces and failed drafts remain outside committed reports.

## Ownership and inherited scope

Failure class: retrieval relevance was incorrectly treated as literal document
identity, and verified heading ownership was lost during leaf finalization.

- Descriptive `subject` is a retrieval hint. Explicit document, entity and
  organization constraints and authorization still apply.
- Thai phrases no longer require surrounding whitespace. This is candidate
  relevance, not proof that a delivered claim refers to the correct entity;
  semantic review still checks identity and contradictions.
- Server ownership decisions follow selected leaves under the same structural
  scope/document/ingestion run, including exact selected locator continuation
  boundaries. Finalization consumes that decision instead of repeating a leaf
  name check. It cannot use a stale run or a changed requested scope.
- Ordinary summaries without filename proof retain ranked authorized excerpts
  with `bounded_summary` coverage. Explicit document failures, ambiguous
  locators, outlines and exhaustive requests retain their coverage requirements.

Synthetic evidence: warehouse throughput and laboratory retention lack literal
topic labels; both remain usable. Warehouse/laboratory headings own continuation
facts while unrelated boundaries and stale ingestion runs remain excluded.

Intentional fixture changes: old wrong-`subject` controls now use explicit
`entity`; Thai whitespace/prefix controls assert retrieval tolerance; a deictic
summary refusal is replaced by bounded summary and exhaustive controls. No
document-specific aliases or binders were added.

Validation: 63 ownership/retrieval/relevance tests passed; 32 retrieval tests
passed after locator proof preservation; 18 supplemental input-integrity and
end-to-end locator tests passed. Evaluation leakage scanner: clean.

Qualification remains pending. Production defaults remain `legacy`, lean 0%,
semantic review enabled, top-k 5, relevance floor 0, context 8192/output 2048.
No live model, database, benchmark, holdout, deployment or migration was executed.
