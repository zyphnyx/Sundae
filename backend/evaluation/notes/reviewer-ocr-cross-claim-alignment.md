# Reviewer acronym readings and cross-claim entity alignment

Failure class: `REVIEWER_OCR_ACRONYM_AND_CROSS_CLAIM_ENTITY_ALIGNMENT`.

The existing token-bounded mixed-script acronym equivalence now has a model-visible canonical reading sidecar beside unchanged raw source units and reviewer quotes. Unit IDs, offsets, numeric/identifier boundaries and stored source text remain raw. Guidance appears in the generation prompt only when a sidecar exists, preserving ordinary context capacity. Literal quote protocol still requests raw quotations; direct span binding materializes the raw unit, so no permissive quote matcher is needed.

An entity absent from the current claim but present in another retained draft claim is audited as a cross_claim_mention. Other contextual echoes use the existing canonical/classifier evidence helper across retrieved/request context. Actual asserted names still require their own cited support; no other claim's citation can supply it. Unanchored audit mentions reject, and supported=false always vetoes delivery. Existing exact parent-name compatibility is retained; new canonical assertion support remains quote-local.

Synthetic evidence: two independent device pairs with draft-wide reviewer unions; two independent acronym source/reviewer wire views retain raw quotes and expose canonical readings; normal Thai/Latin and identifier boundaries stay unchanged. Negative tests cover cross-claim citation borrowing and semantic vetoes.

Validation: 1,452 relevant offline tests and 39 separate web-parity tests pass. Full backend offline run: 3,659 pass / 10 fail; all 10 failures reproduce using the original pre-change service modules (39c8334), with identical failing test IDs. They concern older chat/grounded mocks, the obsolete evidence-cap expectation, and judge-retry counting; no expected values were changed. Initial added static guidance caused two context-capacity regressions, resolved with conditional guidance. Evidence: scratch/round3-offline-validation.json and XML logs. AST leakage CLEAN, diff check clean, all 55 existing parity files hash-identical. Live qualification pending.
