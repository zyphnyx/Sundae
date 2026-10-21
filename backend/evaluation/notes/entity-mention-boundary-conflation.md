# Entity mention boundary contract

Failure class: `ENTITY_MENTION_BOUNDARY_CONFLATION`.

The reviewer and its existing single extraction repair now share guidance that
distinguishes document descriptions, draft/final qualifiers and role prose from
adjacent proper names or acronyms. Official multiword names must remain whole,
including descriptive-looking words that belong to the name. The semantic
support verdict still covers issuer, authority and draft/final assertions.
No matching predicates, name repairs, citation links or retry limits changed.

Independent synthetic evidence in `test_entity_mention_boundaries.py` covers
harbor-board draft handbooks and nursery-council final procedures through both
review paths. Misspelled acronyms and unsupported extended official names fail;
a complete official name containing "Draft" passes. Unsupported approval roles
and conflated mentions still fail closed. Model replies are mocked, so these
tests establish verification contracts rather than model extraction quality.

Validation: 376 relevant offline tests passed, including ten new boundary tests,
reviewer budgets, citation/count/finalization regressions and Real40 web parity.
The AST leakage scanner is CLEAN and `git diff --check` passes. Existing test
expectations were preserved.

`scratch/entity-mention-boundary-20261021/replay-result-final.json` reproduces the
captured rejection using the captured audit inventory. Replacing only the
extraction inventory with analyst-supplied atomic names projects ANSWERED with
two claims and zero drops. Both runs use identical finalized review drafts,
including the automatically linked issuer unit, captured verdicts and mappings.
The replay disables network access. This projection does not demonstrate that
the revised prompts produce the right boundaries in a live model response.

No live model, database, embedding or judge calls were made. Live recovery and
independent holdout qualification remain pending.
