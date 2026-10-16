# OPEN_COLLECTION_COVERAGE_POLICY

Collection coverage was incorrectly conditional on the obsolete aggregate
query verdict being present. A semantic field-only review therefore could
never complete an ordinary plural request. Coverage attestations now apply
independently of that legacy flag. Required fields and claim/entity/item
verdicts remain authoritative for their own checks.

Fresh non-count collection reviews supply collection_complete. The prompt
requires comparing the supported inventory with the requested source scope,
including explicit totals and missing boundary text. This is an orthogonal
coverage observation, not another query verdict; it cannot override rejected
facts, missing fields, explicit partial status, substantive losses or exact
cardinality checks. Missing fresh wire findings fail closed. Historical
scope_complete attestations remain compatible; field-only captures retain
unknown coverage, never an invented positive verdict.

Open-ended many requests with verified requested fields can deliver surviving
facts as PARTIAL with the existing limitation text, including when allow_partial
is false. This intentionally distinguishes a non-exhaustive plural request
from all/exact:N/count/compare/calculate, quotations and structural lookups,
which remain strict. Missing requested fields and query_satisfied=false still
reject. Strict scalar records are unchanged.

Twenty-three independent depot/nursery tests cover intact collections,
independent legacy/modern attestations, unknown/negative coverage, substantive
loss, five of six survivors, stated enumeration totals, strict closed requests,
missing fields, false query verdicts and the model-facing coverage contract.
The prior strict-collection fixture now explicitly requests all; its rejection
assertions are unchanged. Three mocked wire responses supply the new coverage
field; timing, answer and support expectations are unchanged.

The offline projector now records per-claim deterministic findings. Newly
admitted claims without a historical reviewer decision produce review_required
with no projected outcome, rather than a misleading malformed-review result.
Two independent synthetic projection tests verify this and prevent promotion
of field-only historical captures to full coverage.

Validation: 810 relevant Lean/reviewer/negative/auxiliary/replay tests and 31
web-parity tests passed offline with network guards. AST leakage CLEAN;
git diff --check clean. No live calls or changed frozen captures/reports.

Frozen development projection: REAL-03/09/13/19 retain verified facts as PARTIAL;
their captures never assessed independent collection coverage. REAL-04/12/14/36
remain rejected. REAL-01 deterministic verification now accepts its restored
clauses, but claims 2 and 11 have no captured review, so final projection stays
unknown. REAL-15 still lacks a fresh entity audit. REAL-33 is cardinality=one,
not many: its numeric drop triggers the unchanged strict record policy. It
remains rejected for that distinct reason. Boundary truncation and new live
coverage judgments remain unqualified; replay supplies no new benchmark score
or holdout evidence.
