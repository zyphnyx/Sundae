# PLAN5 Phase 2 lean verification ledger

Recorded before implementation. This work does not inspect or tune against
holdout case text, and it does not claim a live quality improvement.

## Failure classes

- Exact quote resolution rejects model quotes that mark a real omission with an
  ellipsis even when each retained fragment is a literal, ordered span in the
  declared source.
- Review input can repeat identical evidence and does not carry an explicit
  evidence-to-source mapping, wasting context and making audit reconstruction
  harder.
- Review prompt capacity is discovered inside the shared chat helper and is
  reported as a generic support-review failure instead of a distinct preflight
  capacity outcome.
- Lean finalization does not expose the verification facts needed to derive
  acceptance without unconditional path-level assumptions.

## Synthetic reproductions

- Warehouse maintenance: an omitted middle qualification, reversed fragments,
  and a fragment declared against the wrong source.
- Laboratory release: reviewer/approver role separation and an omitted
  exception that must remain visible in surrounding review context.
- Existing count, comparison, quotation, ownership, identifier, number, and
  not_found regressions remain the safety characterization suite.

## Intended evidence

Focused offline tests must demonstrate literal-first ellipsis behavior, ordered
independent fragments, unresolved-fragment review, role/source isolation,
qualifier-preserving review context, evidence deduplication with stable
references, review-budget preflight, and truthful result flags. Qualification
and live evaluation remain pending.
