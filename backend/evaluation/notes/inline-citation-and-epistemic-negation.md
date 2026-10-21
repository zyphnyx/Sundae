# Structural inline citation filtering and epistemic interrogative negation

- Failure class: `INLINE_CITATION_HEADING_FALSE_POSITIVE` and `EPISTEMIC_INTERROGATIVE_NEGATION_FALSE_DROP`
- Running text citations followed immediately by subsection qualifiers (e.g. `(1)`, `(a)`) or commas, as well as lines ending with commas, semicolons, or dangling conjunctions, are rejected from structural anchor indexing in both query parsing and document structure indexing.
- Epistemic inquiry clauses matching `whether ... or not` in English represent conditional/disjunctive queries rather than assertive negative propositions ($\neg P$); filtering them out from negative proposition detection prevents false-positive claim rejections on grounded entitlement statements.
- Reviewer guidance clarifies that when evaluating an enumerated list, if all listed markers are supported, `collection_complete=True` holds even with surrounding introductory or auxiliary context.
- Synthetic validation covers inline subsection citations, wrapped line anchors, and epistemic "whether or not" clauses without leaking benchmark data.
