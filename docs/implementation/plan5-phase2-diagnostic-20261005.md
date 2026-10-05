# PLAN5 Phase 2 development diagnostic — 2026-10-05

Internal implementation evidence. One fresh pair measures the frozen candidate
`3c679127a056bf6145c03b765fd4fb1e43ba5e37` on the corrected authorized corpus.
It precedes the subsequent title normalization, provenance, boundary and
reference-contract changes. These results do not measure the newer candidate.

| Metric | Legacy | Lean |
|---|---:|---:|
| Original quality passes / 33 | 8 (24.2%) | 10 (30.3%) |
| Frozen archetype quality passes / 23 | 5 | 8 |
| Answerable quality passes / 28 | 4 | 8 |
| Answered negatives / 5 | 1 | 3 |
| Unrecovered serving errors | 0 | 0 |
| Completed judgments | 33 | 33 |
| Recorded generation retries / recovered | 1 / 0 | 4 / 4 |
| Serving p95, including retries | 101.92 s | 72.39 s |
| Unsupported-number membership signals / answered | 3 / 6 | 0 / 12 |

Lean p95 is 71.0% of matched legacy. The development overall/archetype targets
and answered-negative gate fail; diagnostic reliability and latency pass.
Independent relative improvement remains unmeasured. The historical candidate
did not record planner constraint repairs, so its retry totals are incomplete.
The later telemetry correction cannot retroactively reconstruct those attempts.

zyphnyx adjudicated all fourteen flagged run/case outputs: zero accepted wrong
or unsupported facts and zero unresolved factual verdicts. Record these direct
human decisions separately; preserve original scores, judgments, outcomes and
answered-negative counts. Only two factual summaries received explicit PDF/page
citations in the human message. Missing page evidence is not invented, and this
diagnostic adjudication does not establish formal qualification provenance.

## Refreshed lean M1

| Mutually exclusive diagnostic bucket | Cases |
|---|---:|
| Answerable judge-passing answer | 8 |
| Answerable judge-failing or pending answer | 1 |
| Answerable quote refusal | 9 |
| Answerable required-scope refusal | 4 |
| Answerable unsupported-number refusal | 2 |
| Answerable empty-context refusal | 2 |
| Answerable claim-unsupported refusal | 1 |
| Answerable unsupported-identifier refusal | 1 |
| Answered negative | 3 |
| Negative judge-passing refusal | 2 |
| Unrecovered operational error | 0 |
| Total | 33 |

All nine quote refusals were traced privately from captured evidence. Their
unresolved evidence contains fourteen absent-text observations, ten source-unit
or role-boundary observations and four wrong-declared-source observations.
These are overlapping evidence counts within nine cases, not case buckets.
No ellipsis failure was observed in this bucket. Pure resolver projections do
not establish semantic support or live quality; no answers were regenerated or
rescored during diagnosis. Existing source/row/role boundaries remain enforced.

## Custody and limits

Both report counts agree with immutable raw quality-pass counts and all 66
judgments are complete. Runtime source manifests match all committed canonical
files. Four read-only before/after observations agree on corpus, actual deployed
catalog/RLS/ACL, model, runtime and hardware fingerprints. The legacy after
capture was delayed; equal snapshots do not prove uninterrupted runtime
stability. This pair is diagnostic and cannot qualify production.

| Original artifact | SHA-256 |
|---|---|
| Legacy raw | `541d4887a464bf00fb7a71c4451c15efc15bc4436be19d30a9aecd41fd4a5761` |
| Legacy report | `5146064848e60454705771a93e7bf0591b0393cebd7d1d417f636b893e6c3dca` |
| Lean raw | `8ccfdf5173aefbba51c412d8a273fb995e32ec45e0cb65cdd0ff85f42cc35b1b` |
| Lean report | `94da828a6d178a86ca80dad3d8178f11e5a1734c4960244f4ed3b72622f8dc4f` |

Raw records, source PDFs, detailed traces and the adjudication packet remain
private. The source-free audit was frozen before human review and retains its
original pending-review status; separate attestations record the completed
human review without rewriting that audit.

```text
OBSERVED_LIVE_RESULT=Frozen 3c67912 pair: legacy 8/33, lean 10/33
REPLAY_PROJECTION=None; resolver diagnosis does not project quality
WRAPPER_REPORT=Agrees with raw passes; planner retry telemetry incomplete
REPLAY_LIVE_PARITY_PROVEN=false
FIRST_DIVERGENCE=Generation/evidence resolution in captured quote refusals
PRIMARY_CAUSE=Multiple diagnosed classes; no single cause established
GENERIC_FIX_SCOPE=Typed planner contract and observable retries; preserve evidence boundaries
BENCHMARK_RERUN_ALLOWED=false
REASON=Validate subsequent candidate and served contracts before fresh measurement
```
