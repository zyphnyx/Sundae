# Gate 1: UNIT_ID_CITATION

## Summary and root cause

The lean generator previously had to reproduce contiguous source quotes before
server span resolution. This made transcription quality a prerequisite for
grounding even when a claim could be supported by independently cited units.
The user explicitly authorized replacing this gate after the private Step 0
report. Step 0 establishes deterministic eligibility only; missing semantic
decisions prevent acceptance or accuracy conclusions.

## Fix

Generation receives server-issued unit IDs and exact unit text, without
duplicating full parents or publishing private provenance. Its decoder selects
source and span_id, not quote text. The server resolves the ID exclusively in
the declared selected parent and materializes the untouched unit. Separate
units retain row, role and paragraph boundaries. No fuzzy matching is enabled.
Historical quote drafts and compatibility imports remain readable.

Unit claims cannot borrow numbers or identifiers from uncited parent text or
the question. Every supplied entity mention must occur literally in the claim
and in an individually cited unit. This is a deterministic surface check, not
a general entity recognizer: semantic review must separately confirm that the
entity inventory includes every named entity in each claim. Missing coverage
arrays, disabled review, or failed review cannot accept a unit claim. Full
meaning review still checks ownership, relation, negation, conditions,
exceptions and requested scope. Entity presence alone proves none of these.

Direct quotation still requires verbatim claim output within one unit.
Strict requests retain complete-or-refuse behavior; not_found sanitization is
unchanged. Evidence/claim/quote size limits, actual prompt capacity checks,
review output budget, one permitted retry and its 120-second shared generation
deadline remain. Protocol repairs can change addresses, never claim text or
entity inventories. No legacy, planner validation or citation_utils change.

## Reproduction and validation

Two non-evaluation domains: English workshop visitor permissions and Thai herb
nursery visitor permissions, both with an exception and a named supervisor.
Meaningful pre-fix tests: 11 failed / 9 passed; the initial fixture-schema
failure was corrected before recording the meaningful red result. Both primary
unit-ID cases fail before the fix and pass afterward. The final new suite has
22 cases, including same-script one-character name changes, numbers,
identifiers, uncited question-number borrowing, wrong parent, unknown unit,
role mismatch, missing entity inventory, disabled/malformed review, negation,
dropped exception, strict scope, direct quotations and refusal sanitization.

The focused lean suite exercised 340 cases: 337 passed and three old decoder
assertions required the intended wire-protocol update. The changed assertions
now test unit-ID generation and bounded repair, preserving address/count and
oversized historical-quote protections. All 62 tests in the affected final
subset pass. HTTP transports are blocked throughout; no real HTTP is sent.
Integration-wide comparison after Gate 2: 2,878 passed, retaining all 2,833
prior cases and adding 45 unit/count cases, zero real HTTP. Leakage is clean:
100 banned anchors, nine denylist entries and 24 unchanged allowlist entries.

## Limits and follow-up

These are deterministic mechanism and mocked-review tests. They do not establish
served model entity-inventory completeness, semantic reviewer accuracy, saved
case recovery, latency or qualification. The original human adjudication queue
is unchanged. Production remains legacy/0%; release and holdout gates remain.
