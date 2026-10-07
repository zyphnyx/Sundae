# PLAN5 three-track diagnosis — approval checkpoint

Scope: read-only diagnosis of the immutable `bdbd8db` development pair against
candidate `902c0a6`. All fourteen original artifact hashes match. The first
classification was reported before serving-code edits. No new generation,
holdout inspection, human decision, deadline change or retry was performed.
Production remains legacy/0%; all fifteen new adjudications remain pending.

## Track 1: seventeen answerable refusals

These are mutually exclusive terminal classes, not seventeen independently
proven product defects. Clarification and the timeout are separate outcomes.

| Terminal failure class | Count | Proven stage |
|---|---:|---|
| `lean_quote_not_in_source` | 8 | No linked evidence survives declared-source/unit resolution |
| `lean_unsupported_number` | 3 | Deterministic claim-number support after invalid quotes are removed |
| `lean_claim_unsupported` | 2 | Semantic review rejects all remaining claims |
| `MODEL_NOT_FOUND_REASON_OMITTED` | 2 | Model `not_found`; finalizer returns refusal without a reason |
| `EMPTY_SELECTED_CONTEXT` | 1 | Locator/ownership selection excludes candidates; generator returns `not_found` without HTTP |
| `lean_required_scope_incomplete` | 1 | Requested date claim loses its quote; strict completeness rejects the surviving claim |
| **Total** | **17** | |

The two model refusals receive nonempty contexts but no matching target document
among selected sources. Their generation JSON records `not_found`; refusal
sanitization clears nonempty missing-field arrays. Finalization intentionally
returns `LeanAnswerResult(None, refused=True)` without `rejection_reason` at
[`backend/app/services/lean_answer.py:878`](https://github.com/zyphnyx/Sundae/blob/902c0a66a34bde4e6883463cb3bd20a39d8238ec/backend/app/services/lean_answer.py#L878).
The third reasonless refusal belongs to the separate empty-context class.
Its private selection trace records `active_boundary_not_retrieved` and
`explicit_scope_unproven`; ten candidates become zero selected parents.

In the referenced organization-summary refusal, all four claims are lost:
two fail numeric support, two lack resolved linked quotes. Neither relevant
retrieved context nor the judge's relevance observation establishes a valid
claim-to-evidence mapping. The first dropped claim determines the recorded
aggregate reason; the private ledger retains every claim's separate rejection.

Among the eight quote-refusal cases, two contain only normalized literal text
present in their declared parents, spanning multiple catalog units. Six have
nonliteral or wrong-source evidence, including one mixture of literal and
nonliteral evidence. In one of those six, two quotes occur in other selected
parents rather than their declared source. No ellipsis occurs in these eight
drafts, so extending ellipsis handling alone would not address their failures.
The catalog-boundary mechanism also removes evidence in other terminal classes;
those collateral observations are not added to the eight-case count.

Existing code already keeps deterministically valid claims, reviews only their
referenced evidence/parents, drops unsupported claims and allows eligible
partial delivery. Strict count, quotation, locator and exhaustive requirements
remain complete-or-refuse. The incomplete-scope case has one passing reviewer
verdict but another requested claim was dropped before review: accepting the
first alone would omit a requested field.

Two independent non-evaluation examples reproduce `LITERAL_MULTI_UNIT_QUOTE`:
English workshop safety and Thai herb-garden irrigation, each retaining an
exception. A single literal two-paragraph quote resolves zero evidence units;
the same text represented as two independent quotes resolves both and passes
deterministic claim checks. These are offline representation characterizations,
not a patch, semantic acceptance test, red/green implementation result or quality
projection. No real HTTP occurs.

Proposed lean-only fix, pending explicit grounding approval: for eligible
factual/paraphrase requests, recover only a proven contiguous literal match
within the declared parent as independent catalog-unit fragments. Preserve
ordering, source/role/row boundaries, every condition and fragment, existing
evidence and token limits, numeric/identifier checks and full-meaning semantic
review. Keep direct-quotation completeness rules and nonliteral/wrong-source
rejections. Never concatenate fragments into quoted evidence or silently remove
a necessary fragment. The implementation must first demonstrate two red
synthetic cases and pass wrong-number, unsupported-fact, role/source mixing,
negation, exception, strict-scope and negative controls. This proposal does not
authorize implementation or claim recovery of either observed case.

## Track 2: timeout attribution remains incomplete

| Captured quantity | Observation |
|---|---:|
| End-to-end latency | 162.78 s, rounded |
| Generation duration | 120.008972 s |
| Review | Not entered |
| Retry | Zero |
| Unattributed remainder | Approximately 42.771 s |
| Selected context | Five parents, 6,453 characters |
| Estimated prompt/reserve | 4,658 / 2,304 tokens in an 8,192-token window |
| Requested output cap | 2,048 tokens |

Planner, retrieval and deterministic finalization cannot be separated from
the historical remainder. The `902c0a6` timing fields are implemented for future
captures and cannot be backfilled into this run. The timeout returns no Ollama
response, so served prompt/output token counts and server processing durations
are absent. The recorded estimate does not demonstrate an oversized prompt,
an unbounded output, redundant calls or a model loop.

The timeout is record seventeen, completed at 13:43:43 UTC. The last recorded
monitoring progress before the account-usage interruption was thirteen saved
outputs with record fourteen running. The detached run continued to completion.
There is no timestamped usage-interruption event or server/GPU trace sufficient
to establish overlap or causation. The after-capture delay of 7,418.74 seconds
and matching endpoint snapshots do not prove continuous runtime stability.
**Neither a runtime artifact nor a code-level timeout cause is proven. Stop;
no timeout fix or served probe is justified by these artifacts.**

## Track 3: qualifier repair is shared; actual payload missing

[`backend/evaluation/run_archetype_benchmark.py:322`](https://github.com/zyphnyx/Sundae/blob/902c0a66a34bde4e6883463cb3bd20a39d8238ec/backend/evaluation/run_archetype_benchmark.py#L322)
builds the semantic plan before calling the grounded turn with `answer_path`.
[`backend/app/services/query_orchestrator.py:1613`](https://github.com/zyphnyx/Sundae/blob/902c0a66a34bde4e6883463cb3bd20a39d8238ec/backend/app/services/query_orchestrator.py#L1613)
selects `plan_semantic_query`; there is no legacy-only planner branch.
[`backend/app/services/semantic_query_planner.py:470`](https://github.com/zyphnyx/Sundae/blob/902c0a66a34bde4e6883463cb3bd20a39d8238ec/backend/app/services/semantic_query_planner.py#L470)
raises `incomplete_qualifiers_constraint` for partially populated constraints.

The single repair retains the original system/query/inventory messages and
original assistant JSON. Its instruction explicitly preserves conditions,
exclusions, zero values and authorized document IDs. Preservation validation
at `:289` runs before repaired parsing at `:641`. The captured error and retry
metadata therefore locate the final failure in repaired constraint parsing;
they do not reveal the missing field or why the model left it incomplete.
Neither original nor repaired planner JSON is in the captured error artifact.
**No proven query-loss or repair-instruction defect: stop without a planner
patch.** Any future shared-planner change also affects legacy planning and needs
explicit scope agreement under the current legacy freeze. Validation stays.

## Evidence and remaining gates

Private per-case diagnosis records all seventeen refusals, source-unit offsets,
quote matches, claim drops and captured reviews. Frozen pure functions reproduce
the diagnostic checks; this is not full live/replay parity or a regenerated score.
Private source text and artifacts remain outside the committed documentation.
The existing `902c0a6` full offline result remains 2,797 passing tests with zero
real HTTP. It predates this read-only diagnosis; no fresh full comparison or
accuracy claim is made. After an approved behavior change, require focused
red/green tests, leakage scanning and a complete offline comparison.
The current production leakage scan is clean: 100 banned phrases, nine explicit
denylist entries and 24 existing allowlist entries. Git comparison confirms no
application, evaluator or test edits in this checkpoint.

```text
OBSERVED_LIVE_RESULT=bdbd8db legacy 9/33; lean 12/33
REPLAY_PROJECTION=None; deterministic trace diagnosis only
WRAPPER_REPORT=Original scores and final errors unchanged; 15 adjudications pending
REPLAY_LIVE_PARITY_PROVEN=false
FIRST_DIVERGENCE=No new live/replay divergence established; literal multi-unit quote rejection reproduced offline
PRIMARY_CAUSE=UNRESOLVED
GENERIC_FIX_SCOPE=Proposed lean literal-unit fragmentation pending grounding approval; timeout/planner causes unknown
BENCHMARK_RERUN_ALLOWED=false
REASON=User forbids fresh benchmarking and requires go-ahead for grounding or planner validation
```
