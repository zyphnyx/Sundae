# PLAN5 lean literal-unit recovery

## Summary and scope

Failure class: `LITERAL_MULTI_UNIT_QUOTE`. A literal quote spanning catalog
paragraphs could lose all evidence even when its entire text was contiguous in
one parent. The approved correction materializes independent server-owned
fragments for eligible factual/paraphrase requests. Legacy, citation utilities,
planner decisions/validation, retrieval selection, deadlines and retry counts
are unchanged. This is one implementation task in draft PR #1.

## Root cause and fix

`quote_span_resolution` requires each evidence quote inside one catalog unit.
`resolve_evidence_spans` previously recovered omitted fragments only when an
ellipsis was supplied. Literal multi-paragraph input without an ellipsis had
neither a unit match nor a supported representation. Finalization consequently
dropped the claim before semantic review. Missing model span IDs are not the
cause: the generation schema deliberately assigns span ownership to the server.

Finalization now opts into literal fragmentation only when existing partial
eligibility permits it, no count derivation is present and semantic review is
enabled. Direct quotation, count, locator, comparison and exhaustive requests
retain existing strict behavior. Generation/protocol resolution and other
resolver callers keep the new option disabled by default.

The recovery is deliberately narrower than normalized matching: it requires one
unique character-exact occurrence inside the declared parent. Each intersecting
catalog fragment must resolve uniquely to that unit. Fragments retain source
order and a common role; missing non-whitespace content, ambiguous locations,
wrong sources, mixed roles and nonliteral text prevent recovery. Only catalog
trimming whitespace may lie between fragments. The server retains every
fragment, independently cited evidence and explicit claim-reference mappings.
It never manufactures a concatenated evidence quote.

Numeric and identifier support, ownership/row checks, the 24-evidence cap,
review token budgeting, strict completeness and not-found sanitization remain.
Review receives the surviving claims, all their referenced fragments and full
referenced parents, including surrounding negation/conditions/exceptions.
A failing or unavailable reviewer cannot authorize recovered claims.

## Reproduction and validation

The existing non-evaluation English workshop-safety and Thai herb-garden
examples retain their exceptions. Both fail before the correction and pass
afterward, with separate evidence and unchanged claim meaning. The initial
23-case regression suite records 12 failures and 11 passes: the two primary
reproductions and ten downstream recovery-path expectations fail before the
change. Five subsequent budget, negative, repeated-location and row controls
increase the new suite to 28 cases. No existing assertion is changed.

The focused combined grounding/ownership/acceptance/row/quotation/channel suite
passes 149 tests, zero real or blocked HTTP. Controls retain rejection for wrong
numbers/identifiers, nonliteral/wrong-source/cross-source/cross-role evidence,
unsupported additions, negation changes and omitted exceptions. Strict scope
misses refuse; eligible incomplete reviews stay partial. Token and evidence
limits fail before HTTP. Negative-subject verdicts and `not_found` still refuse.
Semantic controls use prescribed reviewer verdicts and inspect actual review
payloads; they verify the contract, not served model accuracy.

The first restricted-shell test attempt stalled and was stopped; it is not a
result. Its private artifacts remain. The completed red run and focused green
run use the approved execution environment, fresh workspace-owned temporary
directories and blocked real HTTP transports. Leakage scanning is clean:
100 banned phrases, nine explicit denylist and 24 existing allowlist entries.
The final combined backend/evaluation comparison, including the separately
requested private-capture work, passes 2,833 tests in 451.59 seconds. All 2,797
previous cases are retained; 28 literal-recovery and eight private-capture tests
are added. Zero real HTTP is sent; 25 async and 14 sync attempts are blocked.
All fourteen original diagnostic artifact hashes and the fifteen-item pending
human-review queue are unchanged. Private evidence records the tested source
hashes and comparison; no raw benchmark artifacts are committed.

## Coverage gap and limits

The older tests cover contiguous single units and explicit ellipsis fragments,
but did not cover a literal multi-unit quote on an eligible paraphrase path.
The model prompt asks for concise atomic evidence; that instruction cannot
guarantee its representation. The correction handles only the proven literal
case while retaining rejection for other emitted quote failures.

No saved evaluation answer is regenerated, rescored or projected through the
new behavior. There is no claim that either observed case recovers, no accuracy
gain and no independent qualification. Fifteen human adjudications remain
pending. Production remains legacy/0%; benchmark reruns remain prohibited.
