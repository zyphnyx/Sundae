# Cross-Boundary Enumeration Pairing and Document Calendar Year Qualification

## Failure Class
`CROSS_BOUNDARY_ENUMERATION_CALENDAR_YEAR_QUALIFIER`

## Root Cause
Two distinct gate issues affected multi-item list questions across chunk boundaries:
1. In `_pair_boundary_spans`, adjacent source units across list breaks required verbatim repetition of the boundary join in the generated claim, failing when the LLM phrased list items naturally rather than echoing full joining sentences.
2. In `check_claim`, calendar years in claims (`claim_years`) were rejected as `unsupported_number` when the specific retrieved chunk snippet omitted repeating the year, even when the document name (`document_name`) or sibling chunks in the same document clearly established the document's calendar year (e.g. `2567` in `รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf` for `REAL-14`). Furthermore, year checks were restricted to BE years (2400-2600), excluding CE calendar years.

## Fix
1. In `backend/app/services/lean_verification.py::_pair_boundary_spans`, check boundary-crossing windows (`margin = min(12, boundary, len(combined) - boundary)`) to recognize claims spanning contiguous source units without requiring full-sentence verbatim prefixes.
2. In `backend/app/services/lean_verification.py::check_claim`, populate `cited_doc_years` from `document_name` and sibling chunks of the same document in the context, and extend `_QUESTION_YEAR` range to both BE (2400-2600) and CE (1900-2100). When a query requests a specific year qualifier that matches the document's established year, the year token is permitted in the claim without allowing arbitrary number fabrication.

## Verification
- Synthetic unit tests in `backend/tests/test_lean_calendar_document_year.py` verifying document-level year matches, sibling chunk year matches, CE calendar years, and rejection of mismatched years.
- Live verification on `REAL-14`: all 3 policy recommendations answered with `outcome: ANSWERED`, `strategy: lean_validated`, `collection_complete: true`, and 0 drops.
