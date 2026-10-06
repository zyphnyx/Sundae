# PLAN5 quotation boundary correction

Failure class: `ARTIFICIAL_QUOTATION_ADJACENCY`. Deterministic quotation checking
previously normalized the joined linked-evidence strings. A claim could therefore
look contiguous at a synthetic join even when the source paragraphs or documents
were separate. A permissive semantic reviewer could not restore this missing
structural guarantee.

Independent English harbor and Thai orchard examples reproduce four unsafe
acceptances: two languages, each with separated paragraphs and separate sources.
Four controls already pass: independently cited quotations and paraphrases that
still require semantic support. The red result is four failures and four passes.

A quoted claim must now occur within one individually resolved evidence quote.
The existing normalization, source resolution, role/row/condition checks and
semantic review remain. Multiple evidence items may still support paraphrases;
they cannot manufacture one contiguous quotation. Separately cited quoted claims
remain valid. No aliases, retries, budgets or production defaults change.

The focused grounding, ownership, span, retry and quotation comparison passes
103 tests with zero real or blocked HTTP requests. The leakage scanner passes
with 100 banned phrases, nine explicit denylist and 24 existing allowlist entries.
This correction follows the measured `bdbd8db` candidate and is not represented
by its live outputs. No fresh accuracy or independent qualification claim is made.

Final integration comparison on `902c0a6`: 2,797 backend/evaluation tests pass,
zero failures, zero real HTTP requests, and all prior cases retained. Original
live diagnostic artifacts remain unchanged. This verifies integration, not
production answer quality.
