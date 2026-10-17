# INTENT_SCOPED_DEICTIC_DOCUMENT_LEAK

One common policy now reconciles document selection for parser and orchestrator
callers. Content intents no longer retain model-selected inventory restrictions
or unwritten document scope merely because they are not fact_qa. Validate IDs
before clearing guesses, so discarding an inferred selection cannot conceal an
unauthorized proposal.

An optional server selected_document_ids context is validated before planning
and used for actual deictic requests across intents. A sole inventory document
can supply an otherwise deictic target; multiple/absent targets clarify. A model
guess is not selected context. Named references retain the independent exact
title/period resolver. Metadata inventory-list requests are not mistaken for a
single deictic target. Older orchestration heuristics cannot demote a resolved
deictic clarification or erase a selected summary scope.

Twenty-two independent orchard/workshop tests cover three intents, two selected
contexts, unanchored section/summary requests, ambiguity, foreign selection and
end-to-end summary context forwarding. Validation: 129 planner/title/reference
tests and 31 separate web-parity tests pass offline; leakage CLEAN; diff check
clean. The optional context must come from trusted callers; no UI state or
history selection is fabricated. No live calls, new scores or qualification.

Broader regression exposed older tests that treated a model-proposed ID as
selected context despite multiple available documents. Their expected behavior
is intentionally changed: actual deictic wording without trusted selection
clarifies; a selected summary fixture now passes explicit selected context.
This prevents arbitrary cross-intent lock-in. Existing sole-document selection
remains compatible because no other authorized candidate can be excluded.
Trusted selection also anchors ordinary non-deictic content questions. The
128-test focused cross-intent/parser/handle regression passes after correction;
the initial broader run (1300 pass, 23 fail) is retained in the scratch ledger.
