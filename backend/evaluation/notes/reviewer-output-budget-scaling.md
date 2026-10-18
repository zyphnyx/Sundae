# Reviewer output budget scaling

Failure class: `REVIEWER_OUTPUT_BUDGET_UNDERALLOCATION`.

The reviewer output reservation previously included a fixed base plus field/item references but no allowance for each claim's verdict, repeated entity arrays or excluded-claim indices. A structured response can therefore hit its output-token limit while the context window still has unused capacity.

The reservation now includes a unit-citation base, per-claim allowance, estimated known entity-array text, and excluded-claim indices; literal legacy reviews receive a smaller per-claim allowance. Existing required-field, collection and derived-item estimates are added unchanged. The context-fit gate and transport-level context cap remain intact; there is no truncation suppression, semantic verdict change, retry expansion or context-limit increase.

Synthetic evidence: independent nursery/freight reviews with four/seven claims and three named entities per claim. A token-limited mock returns a truncated response when the allocated budget cannot contain the complete audit JSON. Legacy three/eight-claim reviews and two independent excluded-claim fixtures verify scaling and auxiliary-index reservation. Initial six cases failed under the old budget; the focused context/budget/verifier suite passes 107 tests. Full offline validation and the separately authorized live attempt are recorded in scratch artifacts.

Validation: 1,619 relevant offline regression tests plus 39 separate web-parity/selection tests pass; real transports blocked, AST leakage CLEAN, diff check clean. Qualification remains pending. More output capacity does not establish factual support, safe abstention, or general quality; semantic and deterministic gates stay authoritative. All 86 pre-existing capture artifacts are preserved by a byte-size/SHA-256 manifest.
