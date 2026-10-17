# PLANNER_IDENTIFIER_PROTOCOL_FRAGILITY

The model-facing planner contract now uses server-issued document_handles.
Each bounded address combines an ordinal with a digest of the exact authorized
inventory, statuses and active ingestion runs. Prompt inventory and selected
context expose these handles instead of raw document IDs. Structured decoding
limits selections to the issued enum; deterministic parsing is authoritative.
An empty inventory permits only an empty selection.

Resolution maps an exact issued handle to its authorized ID. Unknown, stale,
cross-inventory, malformed or mixed-format addresses fail closed before semantic
cleanup or constraint repair. No fuzzy ID repair or access expansion occurs.
Internal decisions and provenance retain real IDs. Direct parser callers still
accept exact authorized legacy document_ids; model responses require handles.
Handles are addresses, not authorization credentials.

Nineteen synthetic harbor/orchard tests cover exact mapping, independent IDs,
inventory/run/order changes, bad handles, legacy compatibility, schema validity,
selected context forwarding and rejection without retry. Existing mocked model
responses were explicitly migrated to the new wire format; expected answers,
rejections, retry counts, timeouts and private-payload custody remain unchanged.
Direct legacy parser fixtures retain their old format. This is an intentional
wire contract change, not an adjustment of expected evaluation outcomes.

Validation: 125 offline planner/contract tests and 31 separate web-parity tests
pass; leakage scanner CLEAN; git diff --check clean. No live calls, benchmark
rescoring or quality qualification. Captured raw-ID outputs cannot demonstrate
that a future model will choose correct handles; live qualification is pending.

Final batch regression (including title extraction, edition resolution, locator
identity and cross-intent reference policy): 1,338 tests pass, plus 31 separate
web-parity tests. All 73 new synthetic checks pass. Initial broader failures
and their corrections are preserved in the scratch validation ledger. Frozen
raw files, original judge report and provenance artifacts remain unchanged.
