# Sundae evaluation foundation baseline

Baseline date: 2026-08-15<br>
Runner profile: `baseline`<br>
Artifact: `backend/evaluation/baselines/baseline-20260815.json`

## Scope

This is a read-only import of existing local evaluation artifacts into the
versioned canonical evaluation schema. It records the current state; it does
not fix failed cases, rerun production retrieval, call Supabase, re-ingest
PDFs, alter OCR/parser behavior, or change acceptance thresholds.

## Source inventory and classification

| Existing source | Foundation treatment | Baseline role |
| --- | --- | --- |
| `backend/artifacts/quality-v1-smoke.json` | WRAP / legacy import | Frozen Thai answer-quality reference |
| `backend/artifacts/cloud-rag-release-validation-20260814T101749Z.json` | WRAP / legacy import | Structural, leaf, comparison, dynamic-fact, regression, and semantic reference |
| `backend/evaluation/quality_v1/` | KEEP / regression corpus | Historical corpus and manifest remain authoritative for their existing runner |
| `backend/evaluation/quality_holdout/` | KEEP / holdout | Separate holdout workflow; not mixed into this smoke baseline |
| `backend/evaluation/retrieval_v1/` | KEEP / retrieval regression | Existing retrieval and rollout coverage remains separate |
| `backend/scripts/evaluate_accuracy.py` | LEGACY + REPLACE + REMOVE-LATER | Retired direct-judge path; not invoked by the foundation |

The full inventory and ownership map are in
`docs/EVALUATION_ARCHITECTURE.md`.

## Existing results preserved

| Source | Cases | Pass | Degraded | Fail | Source summary |
| --- | ---: | ---: | ---: | ---: | --- |
| quality-v1 smoke | 20 | 12 | 0 | 8 | overall pass rate `0.600000`; critical pass rate `0.636364`; intent `0.928571`; page recall@5 `0.941176`; answer accuracy `0.785714`; refusal accuracy `0.333333`; citation validity `0.928571`; exact identifier `1.000000`; forbidden violations `0` |
| cloud release validation | 42 | 24 | 8 | 10 | `release_ready=false` |
| **combined canonical artifact** | **62** | **36** | **8** | **18** | aggregate outcome `fail` because existing failures are retained |

Cloud validator breakdown:

| Operation group | Cases | Pass | Degraded | Fail |
| --- | ---: | ---: | ---: | ---: |
| container matrix | 8 | 4 | 4 | 0 |
| leaf sweep | 22 | 14 | 3 | 5 |
| comparison sweep | 4 | 4 | 0 | 0 |
| dynamic fact sweep | 3 | 0 | 0 | 3 |
| regression controls | 3 | 1 | 1 | 1 |
| semantic controls | 2 | 1 | 0 | 1 |

The importer handles both legacy shapes: structural groups keep their
`status`, answer, latency, and evidence fields inside a nested `operation`
object, while regression and semantic controls keep them at the top level.
Nested page spans are retained as provenance ranges.

## Optional evaluator status

The baseline artifact records all four adapters without executing an external
judge:

| Adapter | Requested role | Installed in backend environment | Baseline status |
| --- | --- | --- | --- |
| DeepEval 4.1.3 | primary standard RAG metrics | no | unavailable |
| RAGChecker 0.1.9 | optional deep diagnostic | no | unavailable |
| Ragas 0.4.3 | complementary second opinion | no | unavailable |
| docling-eval 1.4.2 | optional parsing benchmark bridge | no | unavailable |

The adapters and conversion paths are covered by local tests using the
three-case sanitized smoke bridge. No evaluator login or SaaS submission was
performed. The default runner found `0` explicitly English-only cases in the
62 imported baseline cases and excluded all 62 from the English-first
RAGChecker path; a direct RAGChecker run needs a separately declared English
fixture or an explicit multilingual model policy.

## Verification

Passed:

- `backend/tests/test_evaluation_foundation.py`: 9 tests passed.
- Python compilation of `backend/evaluation/`: passed.
- Generated JSON Schema validation of the emitted baseline artifact: passed.
- Cloud import count check: 42 cases, 24 pass, 8 degraded, 10 fail.

The baseline CLI intentionally returns exit code `1` because the imported
artifact contains failures. That is an expected baseline signal, not a failed
implementation test.

## Next step

Install `backend/evaluation/requirements-rag-deepeval.txt` in an isolated
evaluation environment and run a three-case DeepEval smoke with an explicitly
configured evaluator model. Then add a tiny English-only RAGChecker smoke if
its model and spaCy requirements are available. Compare those standard scores
with the deterministic artifact; do not change production retrieval or
generation as part of that comparison.
