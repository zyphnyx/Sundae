# Shared unit review budget de-duplication

- Failure class: `SHARED_UNIT_REVIEW_BUDGET_EXCEEDED`
- In multi-claim extractions where multiple claims cite shared unit citations (such as 12 claims citing 5 units across 20 citations), the review payload previously duplicated the exact quote strings inside both `draft_view['evidence']` and every bound item in `claim_evidence`.
- Under standard context limits (`ollama_num_ctx = 12288`), this duplicate quote envelope inflated estimated review prompt size by over 2,000 tokens, causing multi-claim extractions (such as REAL-21 with 12 accurate facts) to fail review with `lean_review_budget_exceeded` by only 131 tokens despite having over 700 tokens of available space.
- When `not _prompt_fits` triggers and unit citations are shared across multiple claims (`sum(len(c.evidence) for c in draft.claims) > len(draft.evidence)`), the review fitting logic now prunes redundant quote and OCR normalized readings from `draft_view['evidence']` while preserving complete authoritative quotes inside `claim_evidence` for every claim.
- Preserves single-claim and unique-citation reviews, legacy non-unit quote reviews, and strict review bounds when total unique evidence genuinely exceeds the context window.
- Synthetic validation covers shared unit citation review budget recovery, authoritative claim quote retention, verbose entity bounding, and offline regression verification (110 passed, 0 failures, leakage clean).
