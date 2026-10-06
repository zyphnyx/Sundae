# PLAN5 Phase 2 development diagnostic — 2026-10-06

Internal implementation evidence for frozen candidate
`ca4a3187bf3c00bcbb78a6032df142b5661942d5`. This completed pair measures the
title identity and quote-fragment implementation on the frozen 33-case set and
the full authorized development corpus. It does not qualify production.

| Metric | Legacy | Lean |
|---|---:|---:|
| Original quality passes / 33 | 6 (18.2%) | 10 (30.3%) |
| Frozen archetype quality passes / 23 | 4 | 8 |
| Answerable quality passes / 28 | 2 | 8 |
| Answered negatives / 5 | 1 | 3 |
| Unrecovered serving errors | 5 | 6 |
| Completed judgments | 33 | 33 |
| Recorded serving retries / recovered | 2 / 0 | 3 / 3 |
| Serving p95, including retries | 96.83 s | 103.45 s |
| Unsupported-number membership signals / answered | 1 / 4 | 1 / 12 |

Lean p95 is 106.84% of matched legacy. Development overall/archetype accuracy,
answered-negative safety and reliability fail. Latency passes this diagnostic
comparison. Independent relative improvement and judge
variability remain pending. The number signals check source-text membership,
not numeric relation correctness or a completed human factual verdict.

All 66 original judgments are complete. Both reports are marked incomplete
because serving failed; all 33 cases remain in the denominator. Neither errors
nor partial/degraded labels evade safety accounting. A private 28-item packet
contains the new factual allegations and safety flags for zyphnyx. The earlier
11 and 14 human decisions concern different outputs and cannot cover this pair.
zyphnyx subsequently adjudicated all 28 new items: zero accepted wrong or
unsupported facts, with factual/negative passes, refusals, a faithful incomplete
answer, clarifications and operational failures distinguished in the private
packet. These decisions are separate attestations and do not change the scores,
answered-negative counts or system errors. No explicit PDF/page citations were
supplied in this attestation; formal source-evidence provenance remains pending.

## Refreshed lean M1

| Mutually exclusive diagnostic bucket | Cases |
|---|---:|
| Answerable judge-passing answer | 8 |
| Answerable judge-failing or pending answer | 1 |
| Answerable quote refusal | 6 |
| Answerable unsupported-number refusal | 3 |
| Answerable clarification | 4 |
| Answered negative | 3 |
| Negative judge-passing refusal | 2 |
| Unrecovered operational error | 6 |
| Total | 33 |

All eleven arm-level operational failures stop at semantic planning with
`document_reference_not_in_query`, before retrieval or generation. These errors
received zero planner repair attempts. Rejected planner JSON was not retained
in the benchmark traces; the production failure mechanism cannot yet be split
between invented references and presentation drift from these records alone.
The parser's literal query-span boundary remains enforced.

All six quote refusals were traced from captured private evidence. Twenty stage
observations describe ten unique unresolved evidence entries, each observed at
generation and finalization. Nine whole quote strings are not present verbatim
in a retrieved source; one crosses adjacent source units. Individual constituent
material is present in the declared parents: eight quotes compose/reformat it,
one corrects or paraphrases OCR, and one is an exact parent passage crossing units.
These are evidence counts within six cases, not retrieval-absence proof or
separate case buckets. No ellipsis recovery was observed. Model evidence has no
span-ID field by contract; successful IDs are assigned by the server, so missing
IDs do not prove a model address-selection failure. Pure resolver diagnosis does
not regenerate an answer or project quality. Source/role/row/condition boundaries
remain enforced.

## Custody and limits

Raw and report quality-pass counts agree. All 136 canonical runtime files match
the committed candidate. Four read-only before/after observations agree on the
authorized corpus, actual deployed schema/RLS/ACL, models, runtime and hardware.
After-captures occurred 193.96 seconds and 408.12 seconds after generation,
following judging. Equal snapshots do not prove continuous runtime stability.

An earlier attempt stopped after ten outputs and zero judgments, without an
after-capture or completed report. Its immutable artifacts are retained as an
invalid incomplete attempt; its outputs were not mixed into this replacement.
The replacement used new output directories and detached controllers. No
completed scored candidate was repeatedly sampled to obtain a better result.

| Original artifact | SHA-256 |
|---|---|
| Legacy raw | `5fee87a8d78581597b53ef7dbb79dc44a85feddeaa573f061bc61a774fdda29f` |
| Legacy report | `b017b03adeebdf5676dab7130f1cd7fe857167234ebe8f31b79d5d57d0e0dc24` |
| Lean raw | `74bb70fd2460174cc5e32e61bbc5877662434ca618e68c73e72d3bc79781577d` |
| Lean report | `fbb1ef962b5fbfca7e97ab1698402ef2ea54d29de8169bd584790e880982383d` |

Raw outputs, source PDFs, detailed traces and the human review packet remain
private. Reports, judgments and captures are unchanged by audit or diagnosis.
The original pre-adjudication packet is retained; separate immutable human and
per-run records bind the decisions to original artifact fingerprints. The
source-free audit retains its original pending-review state.

```text
OBSERVED_LIVE_RESULT=Frozen ca4a318 pair: legacy 6/33, lean 10/33
REPLAY_PROJECTION=None; captured resolver diagnosis does not project quality
WRAPPER_REPORT=Agrees with immutable raw passes; errors prevent completion
REPLAY_LIVE_PARITY_PROVEN=false
FIRST_DIVERGENCE=Semantic planner reference validation in eleven failures
PRIMARY_CAUSE=UNRESOLVED
GENERIC_FIX_SCOPE=Trace rejected reference output using non-evaluation controls
BENCHMARK_RERUN_ALLOWED=false
REASON=Prove and verify a generic correction before another measurement
```
