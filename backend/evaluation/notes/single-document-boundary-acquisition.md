# Single-document missing-slot and boundary acquisition

Failure class: `SINGLE_DOCUMENT_MISSING_SLOT_AND_BOUNDARY_CONTINUATION`.

Missing-property acquisition can use the unique document shared by all current scoped candidates when title ownership IDs are absent. This bounds acquisition only: document authorization, scope proofs and the tenant/bot fetch remain required. Ambiguous, unauthorized or unknown document IDs do not qualify. Bounded topical overviews retain their existing ranked-context-only contract; they do not acquire full unidentified-document coverage.

Boundary acquisition allows one extra sibling beyond the selected count within the character budget; no required-slot carrier is evicted. Existing selected siblings are reordered without consuming the extra allowance. Final prompt selection retains both sources when they fit.

Synthetic evidence: independent Orchard/Workshop missing second properties; ambiguous and unauthorized candidates do not fetch; Thai nursery/factory mid-word/clause cover boundaries survive full top-k through final prompt; two incomplete anchors cannot add two extra chunks.

Validation: initial regression exposed two topical-overview contract violations; fixed the acquisition scope rather than changing expectations. Final 1,433 relevant offline tests and 39 separate web-parity tests passed; AST leakage CLEAN and diff check clean. Real network transports blocked. Live quality qualification pending.
