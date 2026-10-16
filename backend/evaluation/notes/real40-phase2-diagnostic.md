# Real40 Phase 2 diagnostic execution record

Scope: live development-set generation, configured Ragas scoring, and source-anchored lifecycle analysis. No `backend/app/` changes, dataset corrections, production repairs, or independent holdout inspection.

## Observed execution

- Source commit: `f7bafd228989dd2a7800bb7161571617d6db86da`.
- Captured/current production-and-generation source fingerprint: `b000ab2ebf3c631b559d7b6b777344194137118697722f0e9e19997f11d29a47`.
- The first generation process stopped after 33 completed cases when the ongoing turn was interrupted. Only the remaining seven cases were generated in a separate continuation. No completed case was regenerated.
- The merged artifact has 40 unique cases in original dataset order. Questions, answerability, and source/config provenance agree across segments. Original per-record fingerprints are preserved, including the continuation's subset dataset identity.
- `scratch/ragas-real-40-diagnostic/generation-segments.json` identifies both segment hashes and IDs. No ingestion/corpus snapshot identity was available; corpus immutability across segments is unproven.
- The user explicitly authorized transferring questions, delivered answers, source excerpts, and references to Gemini for paid scoring after automatic approval review initially blocked that transfer.
- Scoring completed with `gemini-3.5-flash-lite`, Ragas `0.4.3`, in the existing `backend/evaluation/.venv-e1` environment. `backend/venv` does not contain Ragas.
- Result: **15/40 (37.5%)**, answerable **9/30**, negative guardrails **6/10**, **0 SYSTEM_ERROR outcomes**.
- REAL-01 faithfulness has an `IncompleteOutputException`; its metric remains null/error, not zero. No extra judge retry was performed.
- Relative to the frozen baseline: **40/40 identical outcomes, answers, and selected context lists**. Baseline lacks deep trace, so internal execution parity cannot be reconstructed. Baseline/scored protocols also differ; identical aggregate scores establish no causal quality delta.

Local raw captures, segment files, and judge JSON remain under `scratch/`. Their exact SHA-256 identities are embedded in the committed lifecycle report. No live execution is performed by the analysis tool.

## Failure classes and handoff

- Evaluation/web entrypoint mismatch: legacy planning with Lean generation in all 40 captured cases, versus a prebuilt semantic plan in web chat. Establish intended path parity before attributing benchmark results to semantic planning.
- Malformed ownership scopes and cross-document structural ambiguity account for the historical five zero-context cases. Actual GDPR candidates are present; missing ingestion/title extraction is not established by those failures.
- Generation/citation defects include value-role confusion, incomplete multi-span support, entity-catalog contamination, and exceeding the current 64-reference contract.
- Distinguish correct deterministic enforcement from reviewer rejection of supported facts and finalizer field/coverage failures. Source-anchored findings and conservative unknown classifications are preserved per case.
- REAL-18 has a proven frozen-reference/captured-source conflict: source says effective the day after publication; reference says the publication date. The visible answer follows the source. Preserve the score and propose a separately versioned reference audit; do not teach production the conflicting assertion.
- REAL-33's isolated entity-predicate probe identifies the generic noun in the entity catalog, rather than percentage formatting, as the observed rejection. This is an offline predicate counterfactual, not a recovered answer or score projection.

## Validation

- Analysis generated from the completed evaluator artifact; exact raw/dataset/config fingerprint, case IDs, delivered answers, and annotation source anchors validated.
- Offline tests: **90 passed**, including 15 synthetic lifecycle-analysis tests plus existing Real40/DeepEval measurement-integrity tests.
- AST scanner: **CLEAN! No benchmark leakage detected in production code.**
- `git diff --check` and staged diff whitespace check passed.
- `backend/app/` diff empty; captured/current source fingerprint matches.

Commands used for final offline validation:

```powershell
$env:PYTHONPATH='backend;scratch'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
backend/venv/Scripts/python.exe -B -m pytest -p pytest_asyncio.plugin -p anyio.pytest_plugin -p phase3_offline_plugin backend/tests/test_real40_lifecycle_analysis.py backend/tests/test_real40_integrity.py backend/tests/test_deepeval_runner_integrity.py --basetemp scratch/pytest-real40-phase2-final-20261016-e284 -q
backend/venv/Scripts/python.exe -B backend/scripts/check_eval_leakage.py
git diff --check
git diff --cached --check
```

The existing scratch offline test plugin blocks external connections while allowing Windows asyncio's local socket pair. No further live generation/scoring is warranted by these deterministic checks. Product qualification remains pending independent holdout evidence.
