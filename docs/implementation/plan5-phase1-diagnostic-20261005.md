# PLAN5 Phase 1 development diagnostic — 2026-10-05

Internal implementation evidence. One fresh paired development diagnostic,
source-pinned to `d21fbda2bf2281c9d17ed4aab71d00f5e2250f48`, precedes subsequent
Phase 2 implementation. This does not measure or qualify the current candidate.

## Observed results

| Metric | Legacy | Lean |
|---|---:|---:|
| Quality passes / 33 | 7 (21.2%) | 13 (39.4%) |
| Frozen archetype quality passes / 23 | 5 | 8 |
| Answerable quality passes / 28 | 3 | 11 |
| Answered negatives / 5 | 1 | 2 |
| Unrecovered serving errors | 0 | 2 |
| Completed judgments | 33 | 33 |
| Recorded serving retries / recovered | 0 / 0 | 2 / 0 |
| Serving p95, including retries | 38.57 s | 68.55 s |
| Unsupported-number membership signals / answered | 3 / 6 | 1 / 13 |

Lean serving p95 is 177.7% of legacy. The original lean report is marked
incomplete because two serving outcomes are operational failures; every case
received a completed judgment. Its console incorrectly blamed missing judgments.
The current harness separates serving completion, errors and judge completion;
the original artifacts remain unchanged.

Development overall/archetype targets, negative safety, reliability and latency
all fail on this diagnostic source. zyphnyx completed all eleven flagged
run/case factual adjudications, confirming zero accepted wrong or unsupported
facts. This finding does not change original quality scores, final outcomes,
or answered-negative counts;
numeric membership is not proof of numeric relation correctness. Independent
relative improvement awaits the unseen holdout and cannot be claimed from dev.

## Refreshed lean M1

| Mutually exclusive diagnostic bucket | Cases |
|---|---:|
| Answerable judge-passing answer | 11 |
| Answerable quote refusal | 13 |
| Answerable unsupported-number refusal | 2 |
| Answerable refusal with empty context | 1 |
| Answered negative | 2 |
| Negative judge-passing refusal | 2 |
| Unrecovered operational error | 2 |
| Total | 33 |

Raw quality-pass counts agree with both reports. Current diagnostic outcome
classification changes no observed outcome or score. Each of the thirteen
answerable quote refusals has a private captured-state evidence diagnosis.
Unresolved evidence includes absent quoted text, wrong declared source, source
unit/role boundaries, explicit row boundaries and ellipsis omissions. These
categories can overlap within a case; resolver projections do not prove claim
support or successful live recovery.

Next priorities: trace the two final protocol failures and answered negatives;
reduce demonstrated serving latency without removing semantic review; then
address the largest answerability class using source-boundary-preserving quote
work and controlled title publication. No benchmark is rerun merely to obtain
a different score. Changes require generic synthetic evidence and focused checks.

## Custody and limitations

The controller verified the frozen dataset and the same corpus/model/runtime/
hardware tuple before and after both sides. Complete original bytes and hashes
remain private. The interrupted earlier 28-case checkpoint stays separate.

| Original artifact | SHA-256 |
|---|---|
| Legacy raw | `eba02cbfabe91af6d8d3ddb914fc6d9e92c757169fb8fdc078b338677e3f5576` |
| Legacy report | `5fe20d1bfb7ce05f69c89c17b69b460f2e7548ac24b0903421e872e5cef9e06e` |
| Lean raw | `e6bc32e861eea76abd7415a6f38374ea6714b81249def4ab67594cbf87f59936` |
| Lean report | `3530ba00e568ebd62d4d81ec2b56d494b30b2b3b4462687a79a4d81b700b23c6` |

The run's schema capture was declared migration provenance only. A later
read-only Supabase catalog snapshot includes actual DDL, function ACLs and RLS;
it cannot retrospectively qualify earlier captures. New full corpus capture
format 2 requires a controlled freeze after title migration/backfill.

A private queue contains eleven run/case safety-review entries (seven legacy,
four lean), including every factual allegation, answered negative, numeric
membership signal and judge disagreement. It binds original raw/judgment
fingerprints and source locations. The private packet now records all eleven
formal decisions, their source/page rationale and the direct human attestation
received at 2026-10-05T12:33:42+00:00. Exact pre-adjudication packet copies and
original judge/raw/report/runtime hashes are preserved. Separate historical
factual attestations bind seven legacy and four lean decisions; they are not
release qualification artifacts. Incomplete answers and answerable refusals
remain incomplete or refused despite having no false factual claim.

Curator appointment, two qualifying fresh dev pairs, independent holdout,
future-run factual adjudication and exact-candidate release approval remain
pending. Current source changes require their own measurements and decisions.

```text
OBSERVED_LIVE_RESULT=Legacy7/33; lean13/33; all33 judgments; lean2 final errors
REPLAY_PROJECTION=Evidence-resolution diagnosis only; no answer or score change
WRAPPER_REPORT=Raw quality-pass counts agree; lean original status incomplete
REPLAY_LIVE_PARITY_PROVEN=false
FIRST_DIVERGENCE=Quote resolution and final protocol validation; private tracing retained
PRIMARY_CAUSE=LIVE_PRODUCT_PATH_DEFECT
GENERIC_FIX_SCOPE=Protocol reliability, negative query scope, exact evidence and serving latency
BENCHMARK_RERUN_ALLOWED=false
REASON=Diagnose measured failures and verify generic changes before another generation
```
