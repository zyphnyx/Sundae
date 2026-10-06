# PLAN5 semantic-description diagnostic — 2026-10-06

Frozen implementation: `bdbd8db91db8a902bf3743dfb7598cd0883ec4e2`.
This is one fresh diagnostic pair on the frozen 33-case development set and
full authorized corpus. It does not qualify production or measure the later
quotation-boundary correction.

| Original metric | Legacy | Lean |
|---|---:|---:|
| Quality passes / 33 | 9 (27.3%) | 12 (36.4%) |
| Archetype passes / 23 | 7 | 9 |
| Answerable passes / 28 | 5 | 9 |
| Answered negatives / 5 | 1 | 2 |
| Unrecovered serving errors | 1 | 1 |
| Completed judgments | 33 | 33 |
| Recorded serving retries / recovered | 1 / 0 | 2 / 2 |
| End-to-end p95, including retries | 40.61 s | 162.78 s |
| Unsupported-number membership signals / answered | 3 / 6 | 1 / 11 |

Raw quality-pass counts agree with both reports. All cases remain in the
denominator; both reports are incomplete because serving failed. All 66 original
judgments are complete. Fifteen new safety/factual flags await zyphnyx's separate
human decisions. The earlier eleven, fourteen and twenty-eight decisions do not
cover these outputs. Number membership signals do not establish numeric relation
correctness or a human factual error.

Lean p95 is 400.84% of matched legacy. Development overall/archetype accuracy,
negative safety, reliability and latency gates fail. Independent holdout
improvement, fixed-output judge variability and current factual adjudication
remain pending. Changes between stochastic development pairs alone are not
proof of a causal or qualified accuracy improvement.

## Refreshed lean M1

| Mutually exclusive bucket | Cases |
|---|---:|
| Answerable judge-passing answer | 9 |
| Answerable quote refusal | 8 |
| Answerable unsupported-number refusal | 3 |
| Answerable unsupported-claim refusal | 2 |
| Answerable refusal without recorded reason | 2 |
| Answerable refusal with empty context | 1 |
| Answerable incomplete-scope refusal | 1 |
| Answerable clarification | 1 |
| Answered negative | 2 |
| Negative judge-passing refusal | 3 |
| Unrecovered operational error | 1 |
| Total | 33 |

The old `document_reference_not_in_query` assertion appears in neither arm.
Legacy's final error is an incomplete qualifier after its one permitted planner
repair, before retrieval. Lean's final error is a generation timeout after
retrieval, with no retry and no semantic review. This is distinct from the prior
eleven arm-level title-reference errors. Requested qualifiers must not be dropped
to make their validation pass.

Twenty-four unique unresolved quote entries appear in saved private traces.
The model-facing contract does not expose span IDs: absence of an ID on unresolved
evidence is an expected consequence of quote matching, not proof of an omitted
model-selected address. A proposed server-address selection protocol remains a
hypothesis requiring synthetic, budget, boundary, retry and semantic controls.
No fuzzy matching, implicit stitching or quality replay is performed.

## Latency attribution and next work

The p95 record includes 120.009 seconds of generation before timeout, no review
and no recorded retry. Its remaining 42.771 seconds cannot be assigned reliably
to planning, retrieval, context or finalization. The slowest record has 214.10
seconds total, 47.175 seconds generation and 5.562 seconds review: most of its
time is likewise unattributed. None of the five slowest records retried.

The benchmark previously discarded existing canonical turn timings and did not
time the separate semantic-planner call. Preserve those measurements before
choosing a performance change. Keep nested timings distinct from additive
end-to-end stages and retain the original 120-second generation/retry deadline.

Quotation checking independently reproduced a safety defect on English harbor
and Thai orchard examples: the join of two linked quotes could look contiguous
without source adjacency. A subsequent generic correction requires each quoted
claim within one resolved quote. It has focused offline evidence, not a new live
score. Remaining answerability work follows captured generation/evidence failures;
this diagnostic will not be repeatedly regenerated for a better result.

## Custody and limitations

All 137 canonical source files match the committed measured tree. Four read-only
before/after observations match for corpus, deployed schema/RLS/ACL, served
models, settings and hardware. After-captures occurred 356.64 seconds and 7,418.74
seconds after generation. The lean delay includes the account usage interruption;
equal snapshots cannot prove uninterrupted runtime stability. This limitation
remains explicit and cannot be removed by audit.

All seven immutable original artifacts per arm pass their recorded hash checks.
Private raw outputs, PDFs, traces and packets remain excluded from the repository.

| Original artifact | SHA-256 |
|---|---|
| Legacy raw | `f76b94d628644a39b44a90ee4e83399431887fa5d958fd62c3224eb54bd5016b` |
| Legacy report | `20ea78f57d58333aecbaeb96403659d16f45e4a185d19f82b528bdabd5b63bbf` |
| Lean raw | `5e4da04bf56a96baed3c9f01368be66a05ee14b29ebbb0e755632b2a3c76abc9` |
| Lean report | `2eb7d661c0f3712551bb75edb9a291bd312f1732578982d97569bf98e8617bf5` |

```text
OBSERVED_LIVE_RESULT=Frozen bdbd8db pair: legacy 9/33, lean 12/33
REPLAY_PROJECTION=None; metadata diagnosis does not project quality
WRAPPER_REPORT=Agrees with immutable raw passes; final errors prevent completion
REPLAY_LIVE_PARITY_PROVEN=false
FIRST_DIVERGENCE=Remaining generation/quote failures; title assertion absent
PRIMARY_CAUSE=UNRESOLVED
GENERIC_FIX_SCOPE=Preserve stage timings; characterize exact generation evidence
BENCHMARK_RERUN_ALLOWED=false
REASON=No luck resampling; prove and verify a generic correction before measurement
```
