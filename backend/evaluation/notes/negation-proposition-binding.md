# NEGATION_WITHOUT_PROPOSITION_PROOF

Negative claims previously borrowed polarity from any cited negative clause.
The deterministic gate now requires the claim's negative proposition fragment
to match a negative proposition in a cited sentence/cell. Shared normalization
permits existing presentation variants; no document aliases or facts are added.
The semantic reviewer still verifies subject, role, scope and exceptions.
Literal negative extraction and quotation handling remain supported.

Independent synthetic evidence: freight crate-opening rules and nursery tool
removal rules. Seven focused tests include valid prohibitions, unrelated
negative clauses, multiple propositions and verbatim quotation.

Validation: 751 Lean/reviewer/negative/auxiliary tests passed offline with real
socket/HTTP transports blocked. AST leakage scan CLEAN; git diff --check passed.
One old rejection reason intentionally changes from reviewer claim_unsupported
to deterministic unsupported_negative_assertion. Another mock now describes
only the auxiliary claim that reaches review; its rejection outcome is unchanged.

Frozen projection: replay-negation-proposition.json in the parity scratch folder
projects both negative guardrail answers to insufficient evidence. This reuses
only captured reviewer decisions on identical claims and is not live recovery,
new judging or qualification. Source artifacts are unchanged. REAL-15 remains
rejected pending the separate entity-review change.
