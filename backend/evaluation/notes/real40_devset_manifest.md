# Real40 development set and measurement integrity

Registered: 2026-10-16 (Asia/Bangkok).

`backend/evaluation/benchmarks/real_world_golden_qa_40.json` is an open
**Development Benchmark Set**: 40 cases, 30 answerable and 10 negative.
It has been inspected for error analysis and must not qualify final quality.
Future qualification requires document-level unseen holdouts, independent
human-verified reference answers, and a frozen rubric. A new question on an
already inspected document does not create an independent holdout.

Dataset SHA-256: `e5623bd06d4360244d45b8b7ed577958627a543cda5da3b6ebded664f4d36e13`.

## Frozen baseline

Copies are in `scratch/ragas-real-40-baseline/`, with `manifest.json` containing
SHA-256 hashes and byte counts. Originals were retained. Never write new runs
into either the frozen directory or the three original paths. Both upgraded
entry points reject these destinations after resolving paths. Copies are
hash-verifiable local artifacts, not an operating-system WORM/ACL guarantee.
The artifacts/dataset remain local; this commit records their identity without
adding document contents or answers to Git.

- `raw-real-40.json`: `b2d8e2e4f5e91e00be8e03eb109120fd2207bbc879390cbff46320531a6a8372` (740379 bytes)
- `report-ragas-real-40.json`: `42a436728e86389284d29b84343e21a19130f296217f22a0cca1a14d15accd7d` (77234 bytes)
- `sundae_ragas_real40_report.md`: `af9752cf4386ae5cd91345a7d65a008ee9f67f70bb678c0ff71b8a810b3a4085` (38413 bytes)

Baseline observed result: 15/40 under the original F+context-recall criterion.
The previous runner masked evaluator errors and inserted missing-context text;
this result is historical, not a newly qualified system result.

## Failure classes and behavior

`EVALUATION_MEASUREMENT_INTEGRITY`, `TRACE_CAPTURE_LOSS`, `STALE_RESUME`.
No production code under `backend/app/` was modified.

- Empty contexts remain empty; context-dependent metrics are not evaluable.
- Judge exceptions and invalid/nonfinite scores are null with `eval_error` and
  an error message. Genuine zero scores remain zero. Averages use completed
  scores; counts/error rates expose omissions. Overall pass denominator retains
  every completed case, including evaluator errors. Report planned/completed
  counts identify partial checkpoints.
- Answerable passing still requires F >= .7 and context recall >= .7, plus an
  ANSWERED/PARTIAL outcome. Relevancy/precision remain diagnostic. This explicit
  behavior change prevents high-scoring refusals from passing answerable cases.
- Guardrails use the shared domain classifier; nonempty refusal and no delivered
  structured claims are required. SYSTEM_ERROR never passes. Clarification and
  structure statuses remain distinct. REFUSED_POLICY is absent from the current
  domain enum, so it fails validation; no evaluation-only alias was introduced.
- The collector serializes canonical plan, selected/delivered chunks, existing
  retrieval trace (including candidates/scores where available), raw generation,
  reviewer and verifier trace, claim object, notices, acceptance and timings.
  Absent telemetry stays null/unavailable. It does not invent scores or execute
  additional retrieval. Prompt/source content hash and model settings accompany
  the Git commit. No new production logging was introduced.
- Generator output defaults to `scratch/ragas-real-40-diagnostic/`.
  Existing output requires explicit resume. Resume checks case/dataset, safe
  settings, code/prompt content and Git revision. A caller-supplied
  `--corpus-version` identifying the unchanged ingestion snapshot is required
  for generation resume; it is an assertion by the operator, not an independent
  database snapshot verification. Resolved document ingestion IDs are captured
  from the result. Failed generation cases are retried, not accepted as complete.
- Evaluator fingerprints bind the complete raw/dataset bytes, individual records,
  evaluator config, embedding revision, Ragas version and runner/contracts code.
  Legacy/mismatching entries are recomputed; judge-error entries are retried.
- Historical raw has no deep trace. New diagnostic traces describe new executions
  and must never be backfilled into historical results as observed evidence.

## Offline validation

Independent archive/depot examples cover empty contexts, valid zeros, failed and
invalid judges, all domain outcomes, refusal structure, raw/dataset/config/version
invalidation, error retry, protected baseline paths and canonical runtime trace
JSON round-trip. Existing test expected values were unchanged.

75 tests passed (new Real40 tests plus `test_deepeval_runner_integrity.py`).
External HTTP/socket connections were blocked by `phase3_offline_plugin`.
Windows asyncio requires a local socketpair; tests/dry-runs ran with that enabled.

Commands:

```powershell
$env:PYTHONPATH='backend;scratch'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
backend/venv/Scripts/python.exe -B -m pytest -p pytest_asyncio.plugin -p anyio.pytest_plugin -p phase3_offline_plugin backend/tests/test_real40_integrity.py backend/tests/test_deepeval_runner_integrity.py --basetemp scratch/pytest-real40-integrity-20261016-b81e -q
backend/venv/Scripts/python.exe -B backend/evaluation/generate_answers_real40.py --dry-run --limit 1
backend/venv/Scripts/python.exe -B backend/evaluation/run_ragas_real40.py --raw scratch/ragas-real-40-baseline/raw-real-40.json --dry-run --limit 1 --output scratch/ragas-real-40-diagnostic/smoke-dry-run.json
backend/venv/Scripts/python.exe -B backend/scripts/check_eval_leakage.py
git diff --check
```

Both one-case dry-runs passed. Evaluator smoke metrics were explicitly
not_evaluable/dry_run, not measured zeroes. Synthetic tests exercise metric
success/failure handling. Leakage scanner: CLEAN. Baseline hashes rechecked.
No live generation, database query, embedding inference or paid judge call was
performed. Live library integration and model quality remain unqualified.
