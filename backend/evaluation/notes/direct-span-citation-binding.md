# Direct span citation binding

Failure class: `CITATION_INDIRECTION_MISALIGNMENT`.

## Change and mechanism

Generation now decodes `claims[].spans` from server catalog IDs. All four
generation prompts instruct direct references and verbatim names, titles,
degree names and technical terms. The top-level evidence list is optional.
The generation boundary and direct finalization both normalize this format
before strict internal draft validation. Internal claims, semantic review,
count recovery, final verification and rendered citations retain their
integer evidence references.

Normalization uses exact catalog membership and catalog source ownership,
deduplicates shared references, and never changes factual text or adds support
that the claim did not cite. Unknown IDs, conflicting dual claim reference
formats and evidence overflow fail closed. Appending direct evidence cannot
rescue an originally invalid historical index. Legacy integer claim references
and quote/unit drafts remain accepted; their bounded protocol repair decoder
retains the historical format. String IDs in claim evidence are also accepted
at the input boundary. The internal LeanClaim model stays strict; direct spans
are sanitized before model validation rather than carried into downstream code.

This removes an address translation burden; it does not correct generated
spelling automatically or prove that the model chooses the right evidence.
Number, entity, ownership, scope and semantic gates still apply.

## Independent synthetic evidence

Two unrelated synthetic workshop/laboratory sources describe different leads,
visitor limits and exceptions. Both pass direct and historical generation plus
finalization through a mocked model transport and reviewer. Tests assert exact
answer rendering and reviewer-visible resolved source text. Additional tests
exercise multiple units, a different parent, deduplication across claims,
invalid IDs, evidence limits, and number/name mutations rejected before review.
These are deterministic development checks, not live model qualification.

## Validation

- Final requested suite: **663 passed in 46.24 seconds**. This includes 20 new
  direct-span tests and all selected `test_lean*.py` / `test_scoped*.py` tests.
- Final AST leakage scanner: **CLEAN**.
- `git diff --check`: passed.
- Initial regression run: 653 passed, 7 failed. Five failures asserted retired
  indexed-reference prompt wording; two asserted the old initial generation
  decoder contract. Following user authorization, only these prompt/decoder
  contract assertions were migrated. Existing expected answers, rejection
  reasons, repair results, scores and verification outcomes were preserved.
- Tests ran with explicit asyncio/anyio plugins and the offline transport
  plugin, which blocks live network requests.

No benchmark or external judge was run. Independent holdout qualification and
observed live generation improvements remain pending. Existing score reports
are unchanged.
