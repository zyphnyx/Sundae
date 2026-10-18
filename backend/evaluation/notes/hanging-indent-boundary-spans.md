# Hanging-indent blocks and adjacent boundary span pairing

Failure class: `HANGING_INDENT_ENUMERATED_BLOCK_SPLIT_AND_CHUNK_BOUNDARY_SPAN_PAIRING`.

Plain source units preserve hanging enumerated lines and syntactically unfinished clauses across internal blank lines. Offsets still slice exact raw parent text, including the original blank lines. Explicit new list items, bullets, role/section/table headings and complete numbered sentences stop merging. Roles never inherit across blank lines.

At finalization, direct unit citations may acquire the missing half of a physically adjacent same-document/active-run clause when the terminal unit is incomplete, the following initial unit has no new structure/role, and the claim overlaps distinct content on both sides. Pairing adds separate raw quotes in order, within the evidence cap. It does not stitch raw sources or bypass number/entity/reviewer/quotation gates. Legacy literal quotes are not automatically expanded. Diagnostic pairs are private telemetry.

Synthetic evidence: English nursery and Thai workshop four-item hanging lists; both directions of single-half citation; role/table/new-item, stale-run, different-document, nonadjacent and non-overlap counterexamples; reviewer veto remains authoritative. Reproduction before implementation: 6 failures / 14 passes. One existing adjacency fixture now uses explicit numbered boundaries to retain three independent units under the intended merge behavior; expected answers and rejection reasons are unchanged.

Validation: 1,484 relevant offline tests (including test_eval_leakage.py) and 39 separate web-parity tests pass. AST leakage CLEAN; diff check clean. Real network transports blocked. Existing source IDs can change because catalog grouping changes; frozen claims with old IDs are not treated as valid replays under a new catalog. Fresh live qualification remains pending.
