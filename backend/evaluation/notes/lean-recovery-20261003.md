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

## Context capacity

Failure class: duplicated catalog/provenance and a hypothetical full repair
envelope excluded complete useful chunks before generation.

- Model payloads contain numbered document text, without server-only offsets,
  ownership decisions and duplicated span catalogs. Server catalogs remain
  available for resolution and private capture.
- Selection reserves generation output plus a small framing margin. Each actual
  generation/review/repair request sizes output against the available window.
- One bounded address repair receives the draft and possible source addresses;
  it does not echo the full source envelope. Review receives used sources only.
- Per-candidate budget omissions are distinct from absent retrieval. Public
  metadata includes source-free selection/omission counts and runtime budgets.
  A zero-context budget failure receives a capacity message.

Synthetic evidence: whole 9000-character warehouse and laboratory chunks fit
context 8192/output 2048. An oversized appendix remains explicitly omitted;
both requests in a near-limit repair stay within their window. Actual token
calibration remains provisional until measured against the configured model.

Intentional fixture change: replace the old exact oversized retry-reserve/drop
expectation with useful context retention and both-call capacity assertions.
Validation: 41 initial focused tests passed; budget and draft compatibility run
passed 86 tests after intended fixture updates; leakage scan clean.

## Quote/reference recovery and private diagnostics

Failure class: source membership failures were escalated into whole-draft
protocol errors, while ordinary failed drafts were discarded and surfaced as
connection failures.

- Quotes resolve server-side within their declared source and source unit.
  Presentation punctuation and line wrapping are tolerated. Repeated wording
  with a single role resolves canonically; conflicting roles stay unresolved.
- Unresolved quotes reach claim-level checks. Drop only dependent claims and
  compact surviving evidence/citations when the specification permits partial
  answers. Counts, comparisons, quotations, locators and exhaustive scope stay
  strict. Review checks claims against their surviving usable references;
  unsupported factual additions are rejected, while extraneous unresolved
  references alone do not invalidate an otherwise grounded claim.
- Normal and truncated raw drafts, exact quote/candidate mismatches and schema/
  address error locations are captured in private trace keys, excluded from
  public metadata. Validation and capacity errors use distinct visible messages.
- Numeric/sign/decimal/exponent/identifier fragments and joined Latin words are
  not accepted as standalone quotations. This preserves factual boundaries.

Synthetic evidence: warehouse/laboratory multi-claim partial recovery, reviewed
multi-evidence claim dropping, same-role repetition, cross-role ambiguity,
changed quantities and row/paragraph boundaries. A read-only review exposed
numeric-fragment and repeated-role inconsistencies, and a multi-evidence review
case. Regression coverage verifies all three without adding a gate that refuses
a supported claim because it carried an extraneous unresolved reference.

Intentional fixture changes: same-role repetitions are usable; unresolved quotes
do not trigger address repair, but remain rejected as delivered facts. Cross-
source, invented-number and row-joining assertions remain. Private truncation
capture now includes the raw output as well as the compatibility partial field.
Validation: 114 combined ownership/draft/span/budget tests passed; leakage scan
clean. These are offline usability checks, not evidence of a higher live score.
The complete run exposed the pre-existing mixed-reference recovery contract;
101 claim/span/retry tests passed after preserving that behavior. Semantic review
remains enabled in production; reviewer-off is an unqualified evaluation mode.

## Refusal normalization

Failure class: a model-emitted `not_found` draft contains dangling arrays, so a
truthful refusal fails schema validation before downstream cleanup.

Normalize only `not_found` evidence, claims and missing fields to empty arrays
before schema validation, both in generation protocol and direct finalization.
Privately retain discarded content. Refusals do not invoke support review or
expose discarded facts.

Synthetic evidence: warehouse/laboratory refusals carry invalid zero addresses;
both clean successfully before validation and stay factual refusals. Remove one
obsolete parameter asserting `lean_refusal_contains_claims`, replaced by the
two-domain protocol/direct-finalization recovery tests. General unsupported
fact, wrong-entity, count and completeness tests remain.

Validation: refusal tests are included in the 86- and 114-test focused runs.
Leakage scanner is clean. No live score improvement is claimed.
