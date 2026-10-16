# SUPPLEMENTARY_CLAIM_DROP_ON_SATISFIED_SINGLE_RECORD

Reproduction: both independent depot/nursery records lost delivery when an
additional unsupported numeric statement was dropped, even though every
required field retained verified support. The final strict-scope delivery
gate, not grounding or field mapping, caused the rejection.

Extend limited delivery to non-collection single records with explicit
required fields, semantic acceptance and surviving field support. Dropped
statements remain excluded, scope remains incomplete and the answer is PARTIAL
with its existing limitation note. Missing draft fields and explicitly partial
drafts do not qualify for this supplementary-loss exception. All/exact requests,
strict operations, comparisons, quotations, count questions and locators retain
their strict policy. The count-question check also applies to open lists.

Nine independent synthetic tests cover two numeric-drop recoveries and seven
strict/missing-field controls. One existing auxiliary-pruning expectation
intentionally changes: an alternative rejected inspection date no longer
suppresses the verified complete record, but must keep it PARTIAL. Its facts,
support verdicts, pruning indices and rejection evidence are unchanged. This is
the requested delivery-policy change, not a relaxed verification verdict.

Validation: 819 relevant offline regression tests and 31 web-parity tests pass,
with network guards. Leakage scanner CLEAN; git diff --check clean. Frozen
projection replay-single-record-retained-scope.json delivers REAL-33 as PARTIAL;
the four negative/unsupported controls stay rejected. REAL-01 still requires
uncaptured reviewer decisions. No live calls, new judge scores or qualification.
