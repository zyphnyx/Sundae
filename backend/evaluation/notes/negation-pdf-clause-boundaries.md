# NEGATION_PDF_CLAUSE_BOUNDARY

The proposition gate treated PDF line wraps as sentences and consumed the
entire Thai paragraph after a negative marker. Normalize whitespace and bound
Thai predicates at tokenized grammatical clause introducers. The generic
connectors describe grammar; none exempts a fact from grounding. No allowlist
or document aliases are introduced.

Some extractors also insert blank lines inside sentences, creating separate
catalog units. A negative predicate may use a verbatim continuation in the
same cited parent only when the entire remaining claim tail starts at the
cited quote and matches contiguously after presentation normalization. This
corrects the overly narrow polarity gate; arbitrary parent negations remain
insufficient. Numeric, identifier, entity and semantic relation gates remain
unchanged. This check never rewrites claims or their citation links.

Twelve independent nursery/workshop regressions cover relative clauses,
context lead-ins, single/double line wraps, bounded predicates and unrelated
negative controls. Together with the prior seven proposition tests: 19 pass.
Relevant full offline regression: 785 passed; sockets/HTTP blocked. Leakage
scanner CLEAN; git diff --check clean.

Offline deterministic audit of the frozen development capture now accepts
all twelve REAL-01 claims, including the three requested relative clauses.
The ungrounded negative propositions in REAL-04 and REAL-12 remain rejected.
Two newly admitted REAL-01 claims have no captured reviewer verdict; their
end-to-end outcome requires review and cannot be invented by replay. Source
boundary truncation remains a separate unresolved failure class. No live
generation, database, embeddings or judge calls; no new quality qualification.
