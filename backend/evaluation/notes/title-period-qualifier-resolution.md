# TITLE_PERIOD_QUALIFIER_CONFLATION

An exact full reference also proves the boundary when a typed Thai period is
joined directly to the distinctive base title. Two independent unsegmented
Thai tests reproduce this boundary and protect against arbitrary compound-word
matches; the general title boundary matcher remains strict.

Separate contiguous quarter/year/edition/issue/volume suffixes from the lexical
base title. Require exact base identity and matching typed period values in
the authorized filename or active-run source-title metadata. Conflicting
observations, absent period support and duplicate editions remain unresolved;
no similarity scoring, document aliases, calendar-era guesses or arbitrary
overview body dates establish identity. Thai digits and grammatical quarter
syntax are presentation normalization. A period immediately after a written
base title is supported without relying on a model-proposed name.

The semantic plan retains the written edition reference but uses the verified
base document title for downstream lexical ownership. This avoids resolving an
edition and then rejecting its body because every chunk lacks the full edition
suffix. Content questions and their qualifiers remain unchanged.

Nine independent edition tests cover orchard/workshop unique matches, duplicate
metadata, missing/conflicting periods, stale observations and Thai quarter
syntax. Validation: 123 title/planner tests and 31 separate web-parity tests
pass offline; leakage CLEAN; diff check clean. No live inventory/overview reads,
backfill, model calls, new scores or qualification.
