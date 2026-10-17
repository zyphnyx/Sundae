# Targeted capture selection

Failure class: EVALUATION_CASE_SELECTION_SCOPE. Optional --ids selects exactly
the requested dataset members in canonical order before live imports/preflight.
Unknown, duplicate, empty or malformed IDs fail closed; --limit and --ids are
mutually exclusive. Full-dataset provenance hashing and resume validation are
unchanged. Dry-run lists selected IDs and creates no output or service calls.

Eight new synthetic selection checks plus all 31 existing web-parity checks
pass offline. The real dataset dry-run selects exactly the eight requested
development IDs. Leakage CLEAN; diff check clean. A sandboxed CLI dry-run
stalled creating Windows asyncio's local socketpair; an escalated zero-network
dry-run succeeded, and the stalled processes were terminated. No product or
evaluation outcomes were changed to address that environment issue.
