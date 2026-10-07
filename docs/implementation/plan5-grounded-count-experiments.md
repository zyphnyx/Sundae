# Gate 2: DERIVED_COUNT

## Failure class and mechanism

An arithmetic count could borrow a matching number from source text without
proving that the answer listed that many individually supported items. Hidden
derivation metadata also did not make those items visible to the recipient.
The approved change replaces that gate for lean arithmetic-derived counts.
Already source-stated totals and physical measurements retain their existing
evidence and completeness checks; this is not permission for general arithmetic.

## Fix and safety boundaries

A derivation must contain distinct, non-overlapping literal item labels, each
present in an individual cited unit of its declared source. After removing
listed labels (which may contain numeric identifiers), the count claim must
contain exactly the number of listed items. A coincidental source number cannot
override a mismatched count. Invalid item grounding or count emits
unsupported_number; malformed/duplicate derivations still refuse.

Semantic review is mandatory, including for compatible historical quote
drafts. It returns one boolean for every listed item, confirming its eligibility,
entity, row, role, polarity and conditions. Each item, the full claim, entity
inventory where applicable, and the requested counting boundary must all pass.
Missing verdicts, false verdicts, disabled review or incomplete scope refuse.
The original presence of a derived count keeps strict scope even if that count
is dropped during deterministic checks; it cannot disappear into a partial
factual answer. The server renders an explicit cited response list.

No legacy, planner, retrieval, citation_utils, fuzzy matching, source boundaries,
retry count, deadline or token-budget change. Larger review matrices can exhaust
the retained review capacity and refuse rather than bypass review.

## Reproduction and validation

Non-evaluation domains: English workshop stations and Thai herb beds. Meaningful
pre-fix red: 16 failed / 2 passed. After implementation: 18 passed. An initial
numeric-label failure exposed misuse of regular-expression match objects;
removal now uses their exact spans. Five additional controls bring the new
suite to 23 cases. Controls cover a wrong count already appearing elsewhere in
source, missing/false item verdicts, other-source items, incomplete scope,
numeric item labels, disabled review, dropped conditions, one-character item
changes, duplicates, full-meaning rejection despite positive item verdicts,
and a dropped invalid count alongside a valid factual claim.

Focused lean suite: 358 passed with real HTTP transports blocked. Historical
count reviewer mocks now explicitly supply individual item verdicts; expected
answers remain, and disabled count review intentionally expects the new
lean_count_review_required refusal. Integration-wide offline comparison:
2,878 passed in 414.28 seconds, retaining all 2,833 prior cases and adding
45 unit/count cases. No failures or skips. Real HTTP sent: zero; 25 async and
14 sync attempts were blocked. Leakage scanner: clean, 100 banned anchors,
nine denylist entries and 24 unchanged allowlist entries. Diff check: clean.

## Limits

These tests establish deterministic behavior with mocked semantic decisions.
They prove no saved-case recovery, accuracy gain, live reviewer reliability or
qualification. The user authorizes one complete paired 33-case development
diagnostic only after both gates pass offline validation. Production remains
legacy/0%; human adjudication and independent holdout requirements remain.
