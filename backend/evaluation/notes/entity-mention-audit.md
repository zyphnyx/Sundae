# ENTITY_CATALOG_VERDICT_CONFLATION

The model-facing unit review contract enumerates entity_mentions per claim
instead of producing an opaque entities_complete verdict. The server checks
each reported mention against claim text and cited evidence/parent context,
alongside the unchanged deterministic checks on generator-declared entities.
An unsupported/altered name or a fabricated audit mention fails closed. The
semantic supported verdict still verifies relationships, conditions and scope.
Dates, durations and property labels do not require invented named entities.

Fresh model reviews require entity_mentions and reject boolean-only responses.
Historical injected/in-process SupportReview objects retain their conservative
boolean adapter for compatibility; an explicit audit takes precedence over the
obsolete boolean. Old false flags are not silently treated as a positive audit.

Independent synthetic evidence: depot inspection durations/dates and orchard
ownership, plus changed organizations, products, places and technical names.
Twelve focused tests verify concrete audits, generator omissions, altered names,
fabricated audit entries, unchanged early entity rejection and the wire schema.
Existing wire fixtures/schema assertions migrate to the new protocol without
changing expected answers, grounding outcomes or scores.

Validation: 763 offline Lean/reviewer/negative/auxiliary tests passed with real
network transports blocked. AST leakage CLEAN; git diff --check passed.

Frozen replay-entity-audit.json uses only old reviewer decisions: REAL-15 still
fails through the historical boolean adapter because its capture contains no
concrete audit. A new review is required to establish its actual new-contract
outcome. Synthetic date-only reviews pass, but this is not a live recovery claim.
Negative guardrail projections from the previous commit remain rejections.
No production case-specific rules, live calls, scoring or qualification.
