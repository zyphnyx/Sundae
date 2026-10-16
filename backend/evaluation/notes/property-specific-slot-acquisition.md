# MULTI_PROPERTY_SLOT_STARVATION

Reproduction: independent orchard/workshop requests had two required properties
but reused one broad retrieval query. The long first-property section ranked
first for both. Global parent ranking and final sequential prompt budgeting
could then starve the second property even when its candidate was available.

When distinct planned properties share a broad query, focus acquisition on each
slot's request/field description plus the existing request-owned scope. Preserve
already distinct subqueries. Legacy candidate hints do not suppress that focused
acquisition; authoritative source bindings still avoid redundant retrieval.
No planner interpretation, document alias, property binder or expected value
is added. Existing owned-document, candidate-pool and subquery limits remain.

Reserve candidates using per-property rank preference before global detail.
A bounded search retains at most 64 alternatives across at most eight slots,
with three ranked candidates and a cheapest available alternative per slot.
This allows shorter combinations to cover more properties under parent-count
and character limits. Missing candidates remain missing; an impossible budget
does not silently restore the globally top-ranked oversized chunk. Candidate
coverage is not factual support; existing verification and review still decide
the answer, and property_relation_assessed remains false during acquisition.

The final prompt-token budget in lean_answer.py reuses that pure selector with
the existing exact prompt-fit callback. Otherwise this later selection stage
could undo a balanced retrieval result. Sources remain whole and unchanged;
catalog IDs are rebuilt for the actual generation context. Structural locator
selection retains its existing boundary authority.

Seven independent synthetic checks cover two property-specific retrievals and
two final prompt-budget reproductions, missing candidates, impossible budgets,
joint-source deduplication and preservation of distinct queries. Validation:
848 full relevant offline regressions and 31 web-parity tests pass, with network
guards. AST leakage CLEAN; git diff --check clean. No live calls or new scores.

Frozen replay cannot exercise a new retrieval, reranker or generation path.
The captured REAL-01 plan contains only one required field and one slot; it
does not represent a second distinct property to reserve. Its adjacent chunk
after the incomplete item is also absent from the five full selected sources
in the capture. Do not invent that chunk, split the plan using expected facts,
or reuse old span IDs against reordered new context. Captured-finalizer
projections remain separate from unproven acquisition and fresh review.
Independent development/holdout qualification stays pending.
