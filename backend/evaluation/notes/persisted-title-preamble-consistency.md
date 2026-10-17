# PERSISTED_PREAMBLE_TITLE_LEAK

Persisted preamble identities were filtered during exact matching but still
exposed through active_title_identities. A date-only identity prevented the
locator's empty-title branch from inspecting the opening page. Page-one title
recovery independently selected the first line, so a cover date could shadow
the actual title a second time.

Export is_title_preamble and use it for active identities, exact matching and
one shared source_title_lines filter. Source extraction and locator recovery
now skip the same dates, legal/header metadata, page counters and layout
markers. Whole table-row units remain ineligible. Ordinary body prose does not
promote a later unmarked line. Page-one/chunk-zero, current-run, authorization,
document identity and subject ownership checks remain intact. No stored rows
are changed and no document aliases or fixture text are introduced.

Six independent harbor/nursery checks reproduced all failures before the fix
and pass afterward: persisted date/copyright filtering, actual opening-page
fetch and recovery, and body/table/page/run boundaries. Validation: 1,344
offline regressions plus 31 separate web-parity tests pass; leakage CLEAN;
git diff --check clean. The authorized eight-case live capture is separate
observational evidence, not a new judge score or quality qualification.
