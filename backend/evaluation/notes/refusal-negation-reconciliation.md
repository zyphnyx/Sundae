# Refusal and reviewer contradiction correction

Failure classes: `CONTRADICTORY_REVIEW_OVERRIDE` and
`REFUSAL_NEGATION_CONFUSION`.

## Intended behavior change

An unsatisfied reviewer verdict now stays unsatisfied even when the same
reviewer supplies complete field references. Those references are not an
independent grounding authority. The OR override and its private reconciliation
trace writer were removed. Original reviewer verdicts remain recorded. Existing
strict-scope, support, entity, item and completeness checks remain in force.

Pure refusals require information/document absence or an explicit absence verb.
Query similarity alone cannot convert `ไม่มี <subject>` into document absence.
Bare boolean denials, including `field: false`, are no longer pure refusals.
The three existing boolean-classification expectations were intentionally changed
because such answers assert polarity without establishing evidence absence.
The two complete-field contradiction expectations now assert rejection, as
requested. The auxiliary-claim test now supplies a satisfied reviewer so it
still exercises removal of unsupported auxiliary content rather than override.
Two negative-state fixtures were clarified without changing expected outcomes:
the noncanonical English absence case still exercises model disposition review,
while the post-pruning refusal case now uses an actual evidence-absence notice
instead of a boolean denial. A separate test verifies that recognized English
document absence takes the deterministic refusal path without a model call.

Bounded English document-subject absence statements are recognized as metadata;
their tails retain the factual-clause check. This is a generic grammatical
pattern, not a document-specific exception or factual allowlist.
English absence-prefix stripping also stops at adversative/conjunction boundaries
so a later factual negative cannot disappear before polarity verification. A
negative in the English refusal tail prevents pure-refusal classification.

`check_claim` already verifies factual negation against linked explicit polarity
or a direct quotation. Correcting its shared refusal classifier removes the
bypass without changing that evidence gate. Explicit polarity is necessary,
not sufficient: semantic review must still verify the subject and condition.

## Independent synthetic evidence

- Two query-matching Thai negative assertions with affirmative cabinet/chamber
  evidence are rejected before semantic review.
- Two service-chamber/storage-cabinet ownership/day records with full field
  references and a false aggregate verdict are rejected as query unsatisfied.
- Thai/English directly quoted prohibitions remain answerable.
- A negative maintenance claim plus an unrelated cabinet fact cannot bypass a
  contradictory reviewer using populated field references.
- Pure document absence remains recognized; factual clauses appended to absence
  statements do not become pure refusals.

No benchmark-specific production terms, aliases or branches were added. No
holdout contents were inspected or used for this implementation.

## Validation ledger

- Before production edits: 13 failing, 31 passing focused tests reproduced the
  classifier and override failures; supported negative controls passed.
- After edits: 63 passing, three failing focused/refusal tests. The failures were
  the obsolete `field: boolean` classification expectations described above.
- First broad run: 728 passed, three failed. Recognized English absence now
  correctly bypassed model review; two tests required noncanonical wording to
  continue exercising their model-review contract. A third fixture called a
  factual boolean a pure refusal; it was replaced by genuine document absence.
- After fixture clarification: 732 passed in 46.34 seconds. Final review then
  added English mixed-clause controls and tightened absence-prefix boundaries.
- Final requested Lean/direct-citation suite plus scoped/refusal regressions:
  **737 passed in 46.19 seconds**, including 26 new synthetic cases.
- Final AST leakage scanner: **CLEAN**. `git diff --check`: passed.

Reproduction command (PowerShell): set `PYTHONPATH=backend;scratch` and
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, then run `backend/venv/Scripts/python.exe -B
-m pytest -p pytest_asyncio.plugin -p anyio.pytest_plugin -p phase3_offline_plugin`
with the new negative-separation, reviewer-consistency and direct-span files and
all `test_lean*.py`, `test_scoped*.py`, `test_refusal*.py` files. Files are expanded
with `Get-ChildItem` because pytest does not expand Windows wildcards itself.

Tests use mocked model transports and the existing offline transport plugin.
No live generation or external judge calls are part of this task. Live quality
and independent holdout qualification remain pending. Fail-closed contradiction
handling may increase abstention until reviewer accuracy is improved separately.

This correction supersedes the OR reconciliation behavior documented in
`reviewer-consistency-calibration.md`; that earlier note is a historical record.
