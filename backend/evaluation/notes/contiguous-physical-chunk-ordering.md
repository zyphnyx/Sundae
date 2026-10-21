# Contiguous Physical Chunk Ordering in Lean Context

## Failure Class
`PHYSICAL_CONTIGUOUS_CHUNK_SCATTER`

## Root Cause
When multiple chunks from the same document and ingestion run are retrieved (e.g. chunk 6 and chunk 7 in `1706.03762v7.pdf`), vector similarity ranking can place them out of order (e.g. ranked as Source 2 and Source 5, separated by other chunks). For structural sections containing parallel or complementary information (e.g. encoder stack vs decoder stack specifications in Transformer architecture), this ordering scatter prevents the generation and verification stages from reading the text continuously, leading to misattribution of properties across sibling boundaries.

## Fix
In `backend/app/services/lean_answer.py::prepare_lean_context`, automatically bind adjacent physical chunks (`sibling.chunk_index == anchor.chunk_index + 1` from the same `document_id` and `ingestion_run_id`) within the selected order. Adjacent physical siblings are budgeted alongside their anchors before secondary fill, preserving contiguous reading order without granting additional context window capacity.

## Verification
- Synthetic tests in `backend/tests/test_lean_context_recovery.py`.
- Live validation on `REAL-05`: chunks reordered from scattered `[18, 6, 24, 10, 7]` to contiguous `[18, 6, 7, 24, 10]`, resolving both $d_{\text{model}} = 512$ and encoder $N = 6$ with 0 dropped claims (`lean_validated`).
