# Phase 3: stated totals versus item cardinality

Failure class: contradictory generation instructions require count metadata even
when the requested quantity is explicitly stated. This confuses item cardinality
with quantities contained in those items. The contradiction is confirmed in the
baseline prompt; its causal contribution to incorrect generation is a hypothesis.

Production change: align the base prompt and its table, locator and summary
derivatives. Applicable stated totals (digits or number words) require the same
subject, property, unit, period and scope and are ordinary claims without count
metadata. Unstated counts require distinct eligible items, never summation.
Verification gates, count recovery, entity rules and expected existing test
values are unchanged. No evaluation-specific text was added to production.

Deterministic evidence: 58 count tests pass, including seven new calibration
cases. Synthetic domains are vocational courses and committee members. Coverage
includes digit/Thai/English stated totals, recovery leaving quantity totals
unchanged, enumerated counts, sum misuse and missing citation binding. The scope
mismatch test checks propagation of a mocked negative semantic verdict; it does
not prove that a real reviewer detects the mismatch. These are finalization
contracts, not live end-to-end quality evidence.

Live experiment: `backend/evaluation/compare_count_prompts.py` runs three fixed
rounds, two prompt variants, three contexts, with alternating variant order.
Each generated output enters the production finalizer with the real semantic
reviewer. Model digests are checked before each trial and at completion. The
cache is read-only and checked at completion. Prompt and context hashes, generation
settings, raw outputs, finalization outcomes and private traces are saved in
`scratch/phase3-count-comparison.json`. Temperature is zero; repeated trials are
not statistically independent samples.

This is a controlled comparison on cached context, not historical replay parity.
The original cache has `replay_parity_proven=false`; current request construction
uses its selected source text, query and answer specification. Original runtime
model digest and full request provenance are unavailable. Both compared variants
use identical current context construction and reviewer instructions. The
baseline source snapshot is `scratch/phase3-baseline-lean-answer.py`, captured
before this change; it can be reconstructed from the parent commit's
`backend/app/services/lean_answer.py`.

Execution:

```powershell
$env:PYTHONPATH='backend;backend\venv\Lib\site-packages'
python backend/evaluation/compare_count_prompts.py --baseline-source scratch/phase3-baseline-lean-answer.py --cached-raw scratch/master-33-final/raw.json --output scratch/phase3-count-comparison.json
```

Initial observed result: the cached development case was refused by both
variants in round one. The candidate omitted derivation but still generated an
incorrect quantity. This falsifies the claim that merely removing unnecessary
derivation reliably fixes the cached case. No further prompt tuning is performed
within this experiment.

The comparison completed all 18 trials. Results (accepted final answers):

| Development context | Baseline | Candidate |
| --- | --- | --- |
| Cached scholarship context | 0/3 | 0/3 |
| Synthetic stated quantity | 3/3 | 3/3 |
| Synthetic enumerated members | 2/3 | 3/3 |

The cached candidate still produced an incorrect quantity in all three rounds.
It omitted count derivation in rounds one and three, and still emitted a broken
derivation in round two. Numeric and entity gates rejected the output.
Baseline enumerated round two failed required scope completeness. These tiny,
temperature-zero observations support contract compatibility but do not establish
a quality gain. The remaining cached-case failure requires a separate diagnosis;
the prompt is not further tuned to that inspected case.

Full regression: 3024 selected tests passed across the full run and targeted
retry (95 live/DeepEval tests deselected). The full offline run passed 2983;
40 setup errors were caused by inaccessible default pytest temp storage and
one subprocess import failed because PYTHONPATH used relative paths. Retrying
those 41 tests with an absolute dependency path and writable workspace
`--basetemp` passed. Logs: `scratch/phase3-offline-verified.txt` and
`scratch/phase3-offline-retry.txt`. No expected test values were changed.
The initial name-filtered suite was
interrupted because tests without a `live` name still invoked real query
transformation. Its async fixture setup also lacked the AnyIO plugin. The second
run explicitly loads that plugin and a scratch socket-denial plugin to fail real
connections promptly while preserving mocked and in-process transports. This
run exercises offline fallbacks, not service availability.
Windows Proactor also bypasses Python socket.connect for native async calls;
that attempt was interrupted. The final runner blocks real HTTPX transports
directly, while allowing ASGI/MockTransport and the Windows internal socketpair.
The reusable opt-in pytest plugin is `backend/evaluation/offline_test_transport.py`.
The final log is `scratch/phase3-offline-verified.txt`.

```powershell
$env:PYTHONPATH='C:\Users\zypny\Desktop\Sundae\backend;C:\Users\zypny\Desktop\Sundae\backend\venv\Lib\site-packages'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest backend/tests/ -k 'not live and not deepeval_rag' --basetemp scratch/phase3-fresh-pytest-temp -p pytest_asyncio.plugin -p anyio.pytest_plugin -p evaluation.offline_test_transport -q --tb=short
```
The first socket-denial harness also blocked Windows asyncio's internal
socketpair and invalidated that run (1101 setup errors). It was corrected to
allow only the socketpair construction call; those harness failures are not
production regression evidence. Logs are kept separately from the final run.
AST leakage scanner: CLEAN. Diff whitespace check: clean.

These runs provide development evidence only. Overall quality qualification
remains pending until independent holdout aggregate results are available; do
not inspect holdout text for tuning. No Ragas or DeepEval score improvement is
claimed by this change.
