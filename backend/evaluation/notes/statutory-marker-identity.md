# Explicit statutory marker identity

Failure class: STATUTORY_MARKER_IDENTITY_CONFLATION.

Explicit Thai statutory section/rule mentions retain their surface marker when
resolving anchors. Canonical article depth remains shared for navigation and
peer boundaries; matching an ordinal alone no longer substitutes another
marker for an explicit statutory request. The constraint applies before exact,
named and relaxed resolution, so kind relaxation cannot bypass it. Duplicate
same-marker ordinals across documents remain ambiguous. Existing document/run
authorization and scope boundary checks remain in force.

Synthetic orchard/depot/harbor/warehouse examples cover Arabic and Thai digits,
optional particles, conflicting statutory and nonstatutory markers, absent
matching markers, duplicate documents, inline references, and relaxed matching.
No existing expected test values were changed.

The offline REAL-10 projection supplies all three competing anchors/scopes from
the latest live capture, without preselecting a target document. The production
resolver selects one statutory candidate; navigation retains canonical chunks
1 and 2 including the governing clause and section boundary. Replaying the
earlier frozen generation with exact quoted-unit remapping admits all 12 claims
into review with zero deterministic drops. This does not create factual
reviewer verdicts or establish live generation/review success.

Eight core cases preserve their captured dispositions under offline replay of
the frozen reviewer verdicts. Live and independent holdout qualification remain
pending. Artifacts are in scratch/statutory-marker-offline/; original captures
are preserved. No live model, embedding, database or judge calls were made.

Validation: 1,284 relevant offline regression tests passed, including locator,
structural navigation, Lean, reviewer, semantic planning and web parity suites.
The AST leakage scanner is CLEAN; git diff --check is clean. The eight core
captured plans have no statutory-marker mentions (one English article locator
remains on its existing path).
