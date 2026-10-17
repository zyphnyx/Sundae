# SOURCE_TITLE_PREAMBLE_SHADOWING

Twelve synthetic date/copyright/header covers reproduce the bug: metadata
consumed the only unmarked opening-title position, within one block or across
blocks. Skip only whole date lines and explicitly labelled metadata/legal
notice prefixes. Ordinary prose still consumes the opening position; later
unmarked body lines are not promoted. Actual title block/page provenance and
active-run/version filtering remain unchanged. Calendar names and metadata
labels describe generic syntax, never document aliases.

Validation: 88 title/extraction/storage tests and 31 separately isolated
web-parity tests pass offline; leakage CLEAN and diff check clean. An initial
combined invocation exposed conflicting offline socket guards, not a product
failure; parity passed separately with its own guard. No live calls or stored
identity rewrites. Existing ingested metadata requires a separately authorized
backfill to benefit from extraction changes; qualification remains pending.
Dotted day-first and year-first whole dates use the same generic cover rule.
