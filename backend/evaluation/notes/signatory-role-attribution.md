# Signatory role and workflow attribution

Failure classes: `SIGNATORY_ROLE_CONFUSION` and `WORKFLOW_ROLE_ATTRIBUTION`.

## Change and authority

Shared generation guidance distinguishes proposers, examiners/reviewers,
endorsers and final approvers. Approval answers must identify only people with
explicitly established approval authority, never merge preliminary roles into
joint approval, and cite the units establishing the relationship. In sequential
or parallel blocks, each person's title, role, date and remark/condition retain
their own ownership; proximity alone does not establish correspondence.

All generation modes inherit this guidance, including table and locator modes.
Semantic review independently checks exact authority for each individual and
rejects role merges, swapped titles/dates and borrowed signatory remarks. An
ambiguous relationship is unsupported and cannot supply required fields.

The implementation adds no name, date, document-specific binder, phrase repair
or alias. Existing ownership, evidence, entity, polarity, count and field-coverage
gates remain unchanged. No layout coordinates are inferred from flattened text.

## Independent synthetic evidence

Depot and Greenhouse workflows each contain two parallel column blocks with a
reviewer and final approver, separate names, titles, days and remarks. Tests run
the real generation and semantic-review request/finalization path with mocked
HTTP transports. Cases cover:

- The approver and their condition alone survive complete required-field review.
- Combining the reviewer into the approval claim fails semantic support.
- Borrowing the reviewer's note, title or date fails semantic support.
- Both roles and contextual evidence reach review, and role guidance reaches
  every generation mode.

These tests establish transport, prompt-delivery, reference and acceptance
contracts using explicit fixture verdicts. They do not prove that a live model
will judge these relationships correctly. Independent live/holdout qualification
remains pending; no external judge or model calls were made.

## Validation

- Focused synthetic suite: **12 passed in 1.19 seconds**.
- AST scanner: **CLEAN! No benchmark leakage detected in production code.**
- Full requested `-k lean backend/tests` selection with fresh workspace temp:
  **727 passed, 2533 deselected in 57.07 seconds**.
- `git diff --check`: passed. Existing expected test values were unchanged.
- First full selection: 723 passed, 2533 deselected, four fixture setup errors
  from denied access to the shared Windows pytest temp directory. No test
  assertions failed. Retried with a new workspace-owned `--basetemp` directory.

Tests use `PYTHONPATH=backend;scratch`, disabled plugin autoload and explicit
`pytest_asyncio.plugin`, `anyio.pytest_plugin`, `phase3_offline_plugin` plugins.
The offline plugin blocks real network/model transports.
