# Structural locator subdivision ordinal verification

- Failure class: `SUB_LOCATOR_ORDINAL_UNIT_VERIFICATION_MISMATCH`
- In unit citation mode (`unit_citation = True`), arbitrary question numbers are strictly blocked from `allowed_numbers` to prevent hallucinated amounts, counts, or values from borrowing co-occurring numbers across parent blocks.
- However, statutory, legal, and regulatory questions frequently specify qualified locator subdivisions (such as `Article 83(5)`, `Section 42(3)`, `ข้อ 18(2)`, `มาตรา 15 วรรค 2`).
- When an accurate response echoes the qualified locator from the user query, deterministic claim checking previously rejected the subdivision ordinal as `unsupported_number` because only the top-level section/article heading anchor (e.g. `Article 83`) was linked into unit quotes.
- `lean_verification.py:check_claim` now recognizes requested structural subdivisions (`_QUESTION_LOCATOR_SUBDIVISION`) in the query and echoes in the claim, admitting the subdivision ordinal only when the parent locator ordinal is already admitted in evidence and the subdivision ordinal is verified in the cited parent context.
- Preserves strict rejection for unverified parent sections, subdivisions absent from the cited context, mismatched claim ordinals, and non-locator amounts or counts.
- Synthetic validation covers English sections with parenthesized subdivisions, Thai regulatory articles and statutory paragraphs, unverified subdivision rejection, parent ordinal mismatch rejection, and arbitrary amount protection (`test_locator_subdivision_verification.py`, 7 passed, leakage clean).
