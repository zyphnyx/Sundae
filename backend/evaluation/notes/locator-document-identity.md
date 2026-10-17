# LOCATOR_DOCUMENT_OWNERSHIP_DESYNC

Six independent manual regressions reproduced lost edition identity, acceptance
of a sole wrong-document article and an unverified STRUCTURE_STATUS response.
Server title/edition resolution now supplies request-bound identity IDs to
anchor/boundary ownership. This evidence differs from authorized inventory
membership: the candidate must satisfy both, its active run must match, and
subject/entity checks remain independent. Explicit source context requires
identity even when only one corpus document has the locator number. Existing
bounded first-page/boundary recovery stays tenant/bot/run scoped.

Lean finalization emits structural-found status after rejection only when
selected parents carry accepted document-identity proofs matching their IDs,
runs and current scope. A wrong or unverified structure abstains. Valid identity
retains the existing structural-status behavior; legacy finalization is unchanged.
Two additional controls prove identity cannot override authorization or entity
constraints. No aliases or document-specific repairs were introduced.

Validation: 110 locator/ownership/Lean finalizer tests and 31 separate web-parity
tests pass offline; leakage CLEAN and diff check clean. No live fetches, model
calls, new evaluator scores or qualification. Frozen locator traces do not
contain enough navigation state for new live recovery to be claimed by replay.
