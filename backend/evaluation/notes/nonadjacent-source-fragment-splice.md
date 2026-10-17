# Nonadjacent source fragment splice

Failure class: `NONADJACENT_SOURCE_FRAGMENT_SPLICE`.

Unchanged adjacent active-run sources are inserted immediately after their anchors, including already-selected siblings. Generator/reviewer sources include chunk_index. The shared fragment detector recognizes generic Thai relatives/conjunctions and terminal dependent vowel marks. Cited dangling units require the next physical block, or the terminal block followed by block 1 of the next same-document/run chunk. Unknown legacy span addresses cannot establish adjacency. Raw text is never joined or rewritten.

Synthetic evidence: workshop chunks 5 -> 6 pass; chunks 20 -> 6 and stale runs reject before review. Nursery continuation insertion precedes unrelated chunk 20. Same-source block skips reject; complete Thai words and literal quoted conjunctions remain accepted.

Validation: 1,426 relevant offline regressions passed, 39 separate web-parity tests passed, AST leakage CLEAN, git diff --check clean. Network transports blocked in regression tests. Live qualification pending; these tests prove invariants, not benchmark improvement.
