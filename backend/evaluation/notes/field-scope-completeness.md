# FIELD_PRESENCE_AS_COMPLETENESS

Required-field presence and exhaustive scope are distinct observations.
Finalization no longer clears explicit partial status, missing fields, bounded
coverage or substantive losses merely because each field has a surviving claim.
Unknown collection coverage remains incomplete. A verified count derivation
uses the existing distinct-item and semantic item checks; historical reviewers
can still separately attest scope, subject to all other completeness vetoes.
Exact cardinalities also enforce a distinct-item/claim lower bound.

This deliberately conservative contract may abstain on strict collection
requests whose captures contain only field-presence references. It does not
invent a new exhaustive-coverage observation. Partial-enabled requests retain
their verified content with partial=True; strict incomplete requests reject.
Fully evidenced scalar records remain complete, including when verified
unmapped auxiliary claims are pruned.

The reviewer can identify auxiliary_claims and auxiliary_drops by bounded
indices. These findings only distinguish wholly unrequested topics for scope
accounting. They cannot restore rejected facts or overlap a field-mapped claim.
Excluded deterministic claims are explicitly untrusted data, not evidence.
Absent findings leave drops substantive/unknown. Existing auxiliary tests now
supply that explicit classification rather than assuming unmapped means
irrelevant. Two intended outcomes change: a rejected requested inspection day
cannot pass a strict record; a rejected measurement unit leaves a partial value.

Ten independent focused tests cover depot/nursery three-item collections,
substantive drops, explicit partial status, complete scalar records with
auxiliary pruning, strict rejection, exact counts, malformed auxiliary findings
and an explicitly audited unrequested deterministic drop.

Validation: 773 Lean/reviewer/negative/auxiliary offline regression tests and
31 Real40 web-parity tests passed, with network transports blocked. AST leakage
CLEAN and git diff --check clean. No live generation, database, embedding or
judge calls. Existing source artifacts remain frozen.

Frozen projection: replay-field-scope-completeness.json in the parity scratch
folder. Negative guardrail projections remain insufficient evidence. The six
former-partial cases currently labelled ANSWERED in parity no longer qualify as
complete from their frozen field-only review and/or unclassified drops; strict
contracts reject. The other two former-partial cases remain rejected. REAL-15
still lacks the new entity audit. These are conservative replay projections,
not regenerated product results, new scores or quality qualification.
