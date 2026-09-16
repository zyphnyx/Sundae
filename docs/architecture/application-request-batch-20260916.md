# Application request correctness batch — 2026-09-16

Status: **offline verified**. Controlled end-to-end verification and pilot readiness are not claimed.

## Result

Natural-language application requests now have one planning owner:

- Broad requests such as `ถ้าต้องการสมัครต้องมีอะไรบ้าง` use the existing `CLARIFY` contract and ask the user to choose qualifications, documents, or application steps.
- Explicit category requests compile to one `RECORDS` specification with `scope.application_category`; binding and canonical acceptance consume that scope instead of reclassifying the query.
- A bounded reply such as `เอกสารครับ` inherits an authorized preceding ambiguous application request. Unrelated history, organization, bot, session, or user context is not borrowed.
- Count questions remain scalar. Query transformation remains retrieval-only.
- Exclusions, conditions, additional operations, and unhandled source restrictions fail closed rather than returning an unrestricted list.

## Evidence and changes

The read-only production capture for document `a2259116-d4c1-4f17-bc92-29e5da3cd6ac` showed that retrieval found the application sections, while the old scalar `answer` slot rejected them before generation. Query transformation was deterministic and unchanged. The raw conversation and document text remain under ignored local `tmp/line-quality/` files.

Implementation commits:

1. `bb9db38` — centralized application intent, clarification, category follow-up, and answer specification.
2. `d0d4d81` — complete category proof across exact parent offsets, document/run/contiguity checks, canonical reconstruction, and forged/subset binding rejection.
3. Verification commit — frozen acceptance data, cross-channel delivery checks, the generalized English requirement regression, and this report.

The proof supports numbered sections, bounded bullet collections, aligned split-column tables, and numbered items that continue across adjacent parents. It preserves qualifiers inside each item and never joins file type or quantity columns to descriptions unless row alignment is explicit.

## Verification

- Initial planning reproduction before the correction: 14 failed, 3 passed.
- Planning-focused verification after the first correction: 42 passed; existing answer-spec/query/generation regressions: 240 passed.
- Binding and canonical acceptance matrix: 340 passed.
- Frozen independent manifest v1: 11/12. The failed supplier wording exposed a pronoun-specific English pattern; that case was promoted to regression evidence and removed from independent acceptance.
- Replacement frozen manifest v2: 12/12 across community scholarship, vendor onboarding, and laboratory access. SHA256: `e51169c56f958a2b2585b6f528b64cd815f285d8f416da80de6c45e66fe58f6f`.
- Mocked application delivery: 10/10 across Web nonstreaming, active streaming, legacy streaming, widget, and LINE. Only the finalized answer is emitted; LINE retains its existing citation footer and persists exactly what it sends.
- Full affected regression matrix: 515 passed in 113.12 seconds. This includes quotation boundaries, collection completeness, concise fallback behavior, history isolation, canonical replay, RAG P0, router, widget, and LINE tests.

## Actual capture versus offline proof

- Actual captured parents, replayed locally: the seven eligibility items are proven and render as seven cited bullets.
- Actual captured parents, replayed locally: the two application-step items are proven across adjacent parents and render as two cited bullets.
- Actual captured document table: remains an insufficient-evidence result for a document-list question. Both parent and all 82 active-run child chunks contain the same column-flattened representation. The parser lost row boundaries and also split the next heading across two columns (`5. ผู้สมัครไม่ต้อ` / `องเสียค่าธรรมเนียมการสมัครสอบ`). Returning eight reconstructed rows would require guessing boundaries, so this batch abstains.
- No live model request, customer LINE message, write query, deployment, re-ingestion, or benchmark was run.

## Remaining limitation and next gate

The remaining document-list failure is now isolated to ingestion/layout fidelity rather than query planning or transformation. The next bounded change should preserve table row ownership during ingestion, then reprocess the approved test document and rerun the same frozen and channel checks. It should replace the column-flattening loss; it should not add another answer-pipeline classifier or a document-specific row regex.

After that correction, use the existing controlled gate with the exact test organization, bot, document version, runtime, accounts, and LINE recipient confirmed before execution.

## Rollback

Rollback in reverse dependency order:

1. Revert the verification commit to remove only acceptance fixtures, channel checks, and this report.
2. Revert `d0d4d81` to remove application collection proof and canonical enforcement.
3. Revert `bb9db38` to restore the prior scalar planning behavior.

Unrelated working-tree edits were not staged or modified by these commits.
