# Internal implementation record: server-resolved lean spans

Failure class: a model span address was treated as mandatory evidence authority.
This repair is generic; it adds no evaluation strings, aliases or document rules.

## Reproduction and mechanism

Two synthetic warehouse/laboratory documents contain a heading followed by a
unique factual paragraph. Ten tests failed before the repair: missing, incorrect,
nonexistent and foreign-source span hints rejected valid quotes during generation
or direct finalization. The Python debugger stopped at the declared-span check:
the quote existed in block two, but the supplied block-one offset selected the
heading. The correct-ID control passed; an invented-number control still failed.
Private breadcrumbs: `scratch/rag-audit/span-resolution-{red,probe}.log`.

The generation grammar required a model-selected ID from an offset-only catalog.
`_check_generation_protocol` rejected a missing/mismatched ID and spent the one
model repair on it. Finalization tolerated missing IDs but rejected wrong IDs.
Prior regressions explicitly expected that wrong-ID rejection, so the suite
verified the gate instead of testing server-resolved valid-quote recovery.

## Correction and behavior boundary

Generation now requests source numbers and exact quotes. Span IDs are excluded
from decoding. Older drafts may still supply an optional ID; it is an untrusted
hint. `_resolve_quote_span` searches only that quote's declared source and returns
an ID only for one normalized contiguous occurrence within one server-cataloged
block. Duplicate occurrences inside one block or across blocks remain unresolved.
Empty normalized quotes and paragraph/table-boundary joins are rejected.

Generation and finalization share `_resolve_evidence_spans`. The generated JSON
and the reviewer receive canonical IDs. Only addresses change: quotes, claims,
source numbers, evidence links, derivations, status and missing fields are intact.
Private resolution diagnostics are excluded from public trace projection.
Document, role, numeric/identifier, semantic-review and completeness checks remain.

The server resolver never searches another source or changes a source number.
The previously authorized single model reference repair remains a separate path
for source/evidence-index protocol errors; it freezes semantic content and reruns
all validation. Retry/deadline/output budgets are unchanged.

Intentional fixture correction: the two wrong-declared-span examples now assert
server recovery and retain an invented-quote rejection control. The schema test
asserts server ownership of span IDs rather than requiring model-selected IDs.

## Validation and scope

Focused suite: 157 passed; the subsequent span/retry run including two added
retry regressions passed 27 tests. An independent read-only review found no
material issues and passed 79 focused tests. The leakage scanner is clean.
Full offline suite: **2,411 passed, eight failed, 296.08 seconds**. All eight
failure IDs exactly match the preceding full-suite baseline; there are no new
failures. There are 22 new cases and two renamed wrong-ID fixtures. The property
alias map remains identical to `428c7d2`. Production stays legacy with rollout
0%, review enabled and output budget 2,048. Both actual `.lock` file hashes and
the exact ID comparison are in `scratch/rag-audit/span-resolution-validation.json`;
XML/log are `scratch/rag-audit/span-resolution-full.{xml,log}`. The offline
provenance helper's incorrect `.lock.txt` filenames were corrected to `.lock`.

No live benchmark, database query, deployment or holdout inspection is part of
this fix. The pasted report's claim that one fix recovers every refusal is
unverified. Its abbreviated JSON also omits the required `missing_fields` key;
that is a separate schema error if present in actual raw output. Do not infer
that span addressing was the only failure or that a valid quote proves a claim.

## Qualification ledger

OBSERVED_LIVE_RESULT=The supplied report claims 28 answerable refusals; aggregate raw evidence was not supplied or independently verified in this repair.
REPLAY_PROJECTION=Ten synthetic address-recovery failures reproduced; deterministic corrections are not live quality results.
WRAPPER_REPORT=The reported all-case cause and guaranteed recovery remain unproven.
REPLAY_LIVE_PARITY_PROVEN=false
FIRST_DIVERGENCE=Model span address versus the server's exact quote location.
PRIMARY_CAUSE=LIVE_PRODUCT_PATH_DEFECT
GENERIC_FIX_SCOPE=Server resolution of unique exact quotes within the declared source; shared generation/finalization authority.
BENCHMARK_RERUN_ALLOWED=false
REASON=The user authorized a code repair; the existing scope excludes live qualification runs.
