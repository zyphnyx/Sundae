# Table row ownership correction — 2026-09-16

## Result

SUNDAE now preserves native PDF table records as source-owned rows from parsing through application-collection acceptance. The target scholarship PDF produces eight document rows; multiline descriptions, row conditions, file types, and quantities remain inside their original row. Section 5 is outside the table.

## Corrections

- `3b0a8f0` normalizes detector envelope rows, stops at the first non-relational trailing band, gives page/table/row markers stable identities, preserves non-table spans, and keeps serialized rows atomic during chunking.
- `55e96bd` exposes the existing record-block reader to application evidence, validates sequential rows inside one table scope, retains exact offsets and conditions, and prevents malformed rows from falling back to injected columns.
- No public API, database schema, model, or grounding threshold changed. Ambiguous geometry and incomplete collections continue to fail closed.

## Verification

- A deterministic regression first reproduced the envelope-row and trailing-prose failure.
- A sparse parallel-list control remains column-owned; dense source rows remain row-owned and reject cross-row pairing.
- A clean worktree at `55e96bd` passed 81 focused parser/binding tests and parsed the local original into one header plus eight rows with a maximum table bottom of `733.23`, before section 5.
- The consolidated parser, planning, binding, replay, chat, and mocked-channel selection passed: `191 passed`.
- The final frozen table-specific acceptance set contains 12 cases across scholarship, vendor onboarding, and license renewal. Result: 12/12 dispositions and source contracts passed (`13 passed`, including manifest-integrity verification). Cases changed after an earlier run received replacement IDs before the final result was counted.

## Target-document ingestion

- Document: `a2259116-d4c1-4f17-bc92-29e5da3cd6ac`
- Organization: `56e0d883-7c89-40b8-bf8f-d6ba58e622fb`
- Bot link retained: `8a067df8-907e-4c29-a333-903280d54b22`
- Stored and local original SHA-256: `bb8bf462b044c40983a465a7efed8dd4868d6cd0e7387c4101dd732d57ebf0e5`
- Previous run: `cde1d555-3a41-4be6-a795-2ba6ebbaefc6` (7 parents, 82 children)
- Published run: `5e4a93fc-b0cd-4ff4-8f3d-d3c270317455` (8 parents, 125 embedded children)
- Post-publication proof: row IDs `p2.t2.r2` through `p2.t2.r9`, eight bindings, no section-5 text inside a row, ready status, and no processing run.
- A deterministic finalization replay from the published chunks retained the otherwise unbound section-heading parent and produced eight visible bullets with eight citations. Both conditional clauses remained visible and section 5 did not leak into the answer.
- Private pre/post snapshots remain under `tmp/ingestion-snapshots/` and are not committed.

## Completion state and rollback

- **Offline verified:** complete.
- **Target-document ingestion verified:** complete.
- **Controlled end-to-end verified:** pending a separately approved Web/LINE live gate; mocked channel delivery is covered by the regression run.

Publication removed the previous chunks, so changing the active-run pointer is not a rollback. To roll back, revert `55e96bd` and `3b0a8f0` in that order, then reprocess the same stored original through the reverted parser as a new run. Confirm the document is ready, the bot link is unchanged, and the new run's content and embedding hashes agree before treating rollback as complete.
