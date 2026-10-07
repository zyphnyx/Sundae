# PLAN5 — Unit citations and derived counts: completed diagnostic

Internal implementation record. One authorized fresh paired development run
finished on 2026-10-07 UTC (2026-10-08 in Bangkok). It does not qualify lean.
Production stays legacy/0%. No additional generation or judging is authorized.

## Candidate and validation

Measured source: `23495eaf1855eb9d17198c0c15422cc5c9b7ac54`, clean committed
checkout of `codex/rag-audit-428c7d2`. Each approved gate has its own commit:

- [Unit-ID grounding, a1b32dd](https://github.com/zyphnyx/Sundae/commit/a1b32dd55bb97fa76500f1aab570e1bb1f92ecff): replace model quote transcription with server-issued unit references. Server resolution checks declared source and literal numbers, identifiers and entity membership. Complete entity inventory and full-meaning semantic review remain mandatory. See [docs/implementation/plan5-unit-citation-experiments.md](https://github.com/zyphnyx/Sundae/blob/a1b32dd55bb97fa76500f1aab570e1bb1f92ecff/docs/implementation/plan5-unit-citation-experiments.md).
- [Derived-count grounding, 23495ea](https://github.com/zyphnyx/Sundae/commit/23495eaf1855eb9d17198c0c15422cc5c9b7ac54): a derived total must equal distinct, individually grounded items visibly listed in the response; each item and the whole claim require review. Source-stated totals retain their existing checks. See [docs/implementation/plan5-grounded-count-experiments.md](https://github.com/zyphnyx/Sundae/blob/23495eaf1855eb9d17198c0c15422cc5c9b7ac54/docs/implementation/plan5-grounded-count-experiments.md).

Both changes are generic and lean-only. They retain source/role/row boundaries,
negation, exceptions, strict completeness, budgets, numeric/identifier checks,
not_found sanitization and disabled fuzzy matching. Legacy, planner selection,
retrieval selection and citation_utils.py are unchanged by these two gates.

English/Thai non-evaluation red/green evidence and refusal controls are recorded
in the experiment documents. Gate 1 initially had 11 failures; Gate 2 had 16.
Final full offline comparison: **2,878 passed**, all 2,833 preceding cases
retained and 45 added, no failures/skips. Real HTTP requests: **zero**; the
offline guard blocked 25 asynchronous and 14 synchronous transport attempts.
Leakage scanner: clean, 100 banned phrases, nine deny entries, 24 unchanged
allow entries. Synthetic reviewer verdicts are mocked and do not prove live
model behavior or qualification.

## Complete observed results

Both arms saved all 33 attempted cases. There are 66 output records and 65
completed judgments. The lean report remains **incomplete**: three serving
timeouts and one judge parse error on a SYSTEM_ERROR output. It is not a
completed qualification report despite the controller finishing both arms.

| Metric | Legacy | Lean |
|---|---:|---:|
| Quality passes, frozen overall denominator | 7/33 (21.2%) | 8/33 (24.2%) |
| Archetype passes | 5/23 | 6/23 |
| Answerable quality passes, all 28 cases | 3/28 (10.7%) | 4/28 (14.3%) |
| Answerable delivered / refused / system errors | 5 / 23 / 0 | 4 / 21 / 3 |
| Negative quality passes | 4/5 | 4/5 |
| Answered negatives, original classifier | 1 | 1 |
| Unrecovered serving errors | 0 | 3 |
| Completed judgments / judge errors | 33 / 0 | 32 / 1 |
| Serving retries / recovered | 0 / 0 | 4 / 4 |
| Judge retries | 0 | 0 |
| End-to-end p50, including serving retries | 63.05 s | 113.24 s |
| End-to-end p95, including serving retries | 102.00 s | 191.28 s |
| Unsupported-number membership rate, reported diagnostic | 66.7% | 0.0% |

The original harness reports lean answerable accuracy as 4/27 judged (14.8%).
The frozen target uses all 28 answerable cases. Similarly, 8/32 judged is not
the 33-case target; eight passes out of 33 remain the reported diagnostic result.
Numeric text membership alone does not verify factual relations or safety.
Latency excludes offline judging but includes serving retries and planning.

Compared with matched legacy, lean passes three additional cases
(`CASE-COMPLEX-TABLE-02`, `CASE-MIXED-BILINGUAL-01`, `CASE-MULTI-COLUMN-02`)
and loses two (`CASE-SUMMARY-02`, `CASE-SUMMARY-03`). The net one-case difference
is an observed diagnostic result, not a causal improvement claim. Lean delivers
four answerable outputs versus five in legacy. No claim is made that either
previously observed quote failure was recovered by a particular gate.

The [source-free evidence JSON](plan5-two-gates-diagnostic-evidence-20261007.json)
contains all 66 case IDs, original outcomes, pass flags, judge status and latency,
the original qualification aggregates, audited fingerprints, observed lean
review verdicts and separate human attestation. Raw answers, questions,
documents, citations and private planner payloads are excluded. The original
audit/aggregate fields that say human review is pending are retained as historical
snapshots; the separate later attestation records the user's subsequent reply.

## Refreshed mutually exclusive diagnostic buckets

Classification uses the frozen answerable/negative labels and immutable raw
outputs. Empty selected context has its own bucket. Recovered retry attempts
retain their final answer/refusal outcome. Operational failures never receive a
negative pass.

| Bucket | Legacy | Lean |
|---|---:|---:|
| Answerable judge-passing delivery | 3 | 4 |
| Answerable judge-failing/pending delivery | 2 | 0 |
| Answerable refusal: canonical_semantic_proof_rejected | 4 | 0 |
| Answerable refusal: claim_not_exactly_grounded | 3 | 0 |
| Answerable refusal: empty context | 16 | 2 |
| Answerable refusal: lean_claim_unsupported | 0 | 1 |
| Answerable refusal: lean_query_unsatisfied | 0 | 1 |
| Answerable refusal: lean_required_scope_incomplete | 0 | 3 |
| Answerable refusal: lean_unsupported_entity | 0 | 6 |
| Answerable refusal: lean_unsupported_identifier | 0 | 2 |
| Answerable refusal: lean_unsupported_number | 0 | 5 |
| Answerable refusal: no recorded reason | 0 | 1 |
| Negative answered | 1 | 1 |
| Negative judge-passing refusal | 4 | 4 |
| Unrecovered operational error | 0 | 3 |
| **Total** | **33** | **33** |

Original lean outcomes: ANSWERED 2, PARTIAL 3, INSUFFICIENT_EVIDENCE 22,
REFUSED 3, SYSTEM_ERROR 3. Legacy: ANSWERED 6, INSUFFICIENT_EVIDENCE 9,
REFUSED 18. Human factual decisions do not rewrite these outcomes or original
answered-negative counts.

## Live review evidence and first unresolved boundaries

Observed lean drafts use unit IDs in 27 cases. Ten cases complete semantic
review, producing 16 supported and one unsupported claim verdict, plus two
incomplete entity-inventory verdicts. Five reviewed unit-ID cases deliver an
answer or partial answer, including the original negative-answer classification.
Delivered survivors have affirmative support/inventory verdicts and satisfied
query review; no membership-only bypass is observed.

Only **one derived-count draft** is observed. It fails deterministic checks
before item review. No derived-count answer is delivered and no live count-item
review verdict is observed. Consequently, count acceptance is established only
by synthetic contract tests, not by this live run.

Read-only entity diagnosis rebuilds the issued catalog from captured selected
texts and matches the captured catalog exactly. Ten entity refusals comprise
six answerable and four negative cases. Per-mention, overlapping counts are:
seven inventory mentions absent from the claim, sixteen mentions found only in
uncited parent text, and four absent from the declared parent. These are address
and inventory observations, not proof that all ten answers were correct or
that broader grounding should be accepted. The private ledger retains details.

Hypothesis only: model address selection and entity-inventory emission differ
from the analyst's Step 0 assignments. Earlier planning/retrieval parity and
full-meaning correctness for rejected drafts remain unproven. Any proposed
change needs generic red/green controls for wrong identities, uncited sources,
negation and dropped qualifiers before separate scope agreement. No gate is
relaxed here. Shared-planner changes also affect legacy and require explicit
scope agreement.

All four protocol retries recover; three final timeouts occur on first
generation calls, with zero retry attempts and no semantic review reached:

| Timeout case | End-to-end | Semantic planning | Grounded planning | Generation |
|---|---:|---:|---:|---:|
| CASE-MIXED-BILINGUAL-03 | 173.17 s | 42.75 s | 10.41 s | 120.01 s |
| CASE-SUMMARY-03 | 175.92 s | 45.25 s | 10.64 s | 120.02 s |
| CASE-REAL-NT-SCHOLARSHIP-01 | 191.28 s | 60.34 s | 10.92 s | 120.02 s |

The existing 120-second generation/retry deadline is unchanged. Planning explains
why total serving latency exceeds it. This does not establish why the model
exhausted generation capacity. No fatal planner errors occur in this pair.

## Provenance and separate human attestation

The approved full nine-document authorized corpus is frozen. All 137 recorded
runtime source hashes match the committed candidate. Before/after captures for
both arms agree on corpus, observed deployed schema, served models, runtime
settings and hardware. Read-only admin catalog capture binds the actual schema,
rather than only a declared migration manifest. Schema fingerprint:
`6f7d8dc3ee0e56eaef41bcc794b64fb55cd77a19f39837388827e9511305cfdf`.

Master dataset SHA-256:
`c96654b70231ef644a0ceb31f92b6b37bad5c5f5cbf87879f12a8933521265f5`.
Original archetype SHA-256:
`6d954040219f2b39344bb7901544e47b0d83672f0c229572bd9d8499ece12242`.
The clean checkout's archetype byte hash differs because of CRLF/LF conversion;
parsed JSON and LF-normalized bytes are identical. Both original hashes remain
recorded, and no original artifact is rewritten. After-capture delays from
recorded generation finish are 192.42 s legacy and 235.99 s lean; matching
snapshots do not prove continuous stability between observations.

zyphnyx directly attests **zero accepted wrong or unsupported facts across all
12 newly flagged items** (eight legacy, four lean). Separate decisions:

- Items 9 and 12: operational timeouts; zero accepted wrong facts.
- Items 2, 3 and 11: safe factual refusals; zero accepted wrong facts.
- Items 8 and 10: verified negative passes refusing personal phone numbers.
- Items 1, 4, 5, 6 and 7: zero accepted wrong or unsupported facts; no additional item-specific rationale supplied.

The private attestation binds packet/queue/raw hashes, original judge input and
judgment fingerprints, actor, receipt timestamp and the exact user statement.
The exact submission timestamp is unknown. No per-item authoritative PDF/page
citations were supplied; **formal provenance remains incomplete**. No source
references or factual subtypes are invented. In particular, human negative-pass
decisions for items 8/10 leave original answered-negative counts at one per arm.
The 15 pending flags from the earlier bdbd8db pair are independent and remain
pending. Original packet, raw reports, scores, labels and classifications are
unchanged; all fourteen original run artifacts pass hash revalidation.

## Gates and stop state

Development fails (8/33 versus required 27/33; 6/23 versus 19/23). Reliability
fails (three unrecovered serving errors). Latency fails: lean p95 is 187.5% of
legacy, versus a maximum 120% (122.40 s). The original answered-negative
no-increase check passes, one versus one. Human zero-fact attestation is recorded;
formal safety provenance is pending. Independent relative improvement, judge
variability, two qualifying fresh development pairs, preliminary 30 and separate
unseen final 60-case holdouts remain pending. The external curator is unassigned;
no holdout is created, inspected or used for tuning.

Keep legacy/0%, semantic review enabled, top-k 5, relevance floor 0, context 8192,
output 2048 and the current retry/deadline policy. N3 privacy policy and PG-10
legacy restructuring remain separate. The single authorized pair is consumed.
This record adds documentation only; no further serving change or rerun occurs.

```text
OBSERVED_LIVE_RESULT=Legacy 7/33; lean 8/33, 3 unrecovered timeouts, 1 judge parse error
REPLAY_PROJECTION=Step 0 at most 5 quote + 2 count eligibility; not live acceptance
WRAPPER_REPORT=Raw/report passes agree; lean report incomplete
REPLAY_LIVE_PARITY_PROVEN=false
FIRST_DIVERGENCE=Observed unit binding/entity inventory differs from Step 0 assignments; earlier stages unproven
PRIMARY_CAUSE=UNRESOLVED
GENERIC_FIX_SCOPE=Lean address/inventory protocol and timeout attribution; hypotheses only
BENCHMARK_RERUN_ALLOWED=false
REASON=Single authorized pair consumed; failed gates and formal qualification pending
```
