# PLAN5 read-only follow-up and private capture

The first A/B report preceded further instrumentation. Findings come from the
immutable `bdbd8db` development traces; the approved literal recovery is not
applied to those outputs. Private forensic artifacts retain raw comparisons;
this note publishes only failure classes and aggregate evidence.
The approved literal recovery is committed separately as `a613035`:
[`backend/app/services/lean_verification.py:302`](https://github.com/zyphnyx/Sundae/blob/a6130356c2713578b0290218b2eae8c00891ac42/backend/app/services/lean_verification.py#L302).

## A: six nonliteral/wrong-source quote refusals

| Mutually exclusive primary emitted-quote defect | Cases |
|---|---:|
| Intervening source text omitted, creating a noncontiguous quote | 3 |
| Source lines reordered | 1 |
| OCR/technical tokens rewritten inside the quote field | 1 |
| Wrong-parent references mixed with a presentation mismatch | 1 |
| **Total** | **6** |

The three omission cases remove interior text rather than merely shortening a
contiguous prefix/suffix. In the reordered case, the individual emitted lines
occur in the declared parent but in a different order. The rewrite case changes
source tokens and inserts a word. The wrong-parent case has two literal quotes
in other selected parents; its remaining quote differs in internal spacing.
The categories describe observable strings, not adjudicated factual safety.
All six generation attempts finish with `stop`; there is no truncation signal
or ellipsis in these drafts. Fuzzy matching remains disabled and is not proposed.

A server-address protocol is a **hypothesis only**: model-selected catalog
addresses might reduce rewriting and source-number mistakes if the server
materializes immutable text. It could still select irrelevant or wrong rows,
roles, entities and conditions; an address is not evidence of claim support.
Before any implementation, require independent English/Thai reproductions and
controls for unknown/stale addresses, unauthorized parents, wrong rows/roles,
reordered/omitted conditions, incorrect numbers, strict scope, reference-remap
integrity, prompt/output/review budgets and bounded retry identity. No protocol
change, evaluation-specific binder or accuracy claim is made.

## B: three selected contexts without the target document

| First observed exclusion boundary | Cases |
|---|---:|
| Document selection excludes retrieved target candidates | 2 |
| Locator ownership rejects boundary/scope proof | 1 |
| Target document absent from initial retrieval | 0 |
| **Total** | **3** |

All three initial pools contain the target document: respectively three, nine
and one target parents. Selected contexts contain zero target parents.
In the two nonempty-context cases, inventory traces expose a different resolved
document and subsequent candidate proofs concern only that document. The filter
at `backend/app/services/lean_retrieval.py:856` runs before those proofs. This
locates the loss at document selection rather than proving a retrieval miss or
budget drop. It does not establish why that document was resolved: the saved
plan omits the full original decision/reference and resolved-document metadata.

The empty-context case records `active_boundary_not_retrieved` for one locator
candidate and `explicit_scope_unproven` for another, followed by
`lean_locator_ownership_unproven`. That is one ownership/exclusion class, not two
additional cases. Presence of the document does not establish presence or
ownership of the required boundary. These observations do not authorize a
selection or ownership change; no gate is removed or weakened.

## C: explicitly authorized private capture only

Failure class: `REJECTED_PLANNER_PAYLOAD_NOT_CAPTURED`. The prior final planner
error lacks original/repaired JSON, leaving the missing qualifier unknown.
The user explicitly authorized capture only; this is not scope agreement for
a shared planner behavior change. The shared-planner finding remains in force.

`plan_semantic_query` now accepts an optional private sink. The benchmark opts
in for both legacy and lean using its existing planner injection seam. Rejected
original and repair response JSON is kept under a private trace key with stage
and stable error code; a successful repair retains only the rejected original.
Malformed response bodies are retained privately too. No raw payload is added
to exception attributes, public metadata, operational logs or this document.
Ordinary live channels do not opt in. Benchmark success merges this private
trace with the existing grounded-turn trace rather than discarding it.

No planner prompt, validation, query/qualifier retention, model, timeout or retry
is changed. Existing stage timings remain and cannot be retroactively populated
in old artifacts. This capture is implemented for the next separately authorized
measurement; it does not establish a timeout or failed-repair cause now.

Five new regressions initially fail, with the existing default-path control
passing. The initial focused private-capture/planner/timing suite passes 89
tests. Two additional malformed-body controls are included in the final full
comparison. Fixtures cover English/Thai failures, successful recovery, both
benchmark arms, stage-timing custody, one-repair preservation, disabled default
capture, source-free exceptions/logs and public telemetry exclusion. All model
responses are mocked, with real HTTP blocked. No adjudication or benchmark run.

The final combined offline comparison passes 2,833 tests in 451.59 seconds,
retaining all 2,797 prior tests and adding 28 literal-recovery and eight capture
cases. Zero real HTTP; 25 async and 14 sync attempts blocked. The fourteen
original artifact hashes and fifteen-item pending adjudication queue still match.

Further grounding, planner-behavior or retrieval-selection changes require
the user's go-ahead after a concrete diagnosis. All fifteen adjudications remain
pending, and production stays legacy/0%.
