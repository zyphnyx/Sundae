# Sundae evaluation architecture

Status: foundation implemented and baseline-import path available (2026-08-15).

This layer measures Sundae across heterogeneous PDFs. It does not alter
retrieval, ingestion, OCR, structural scope, generation prompts, ranking, or
acceptance thresholds. Existing evaluation code and artifacts remain available
for regression compatibility.

## Boundary of ownership

Sundae owns the parts that are specific to its product contract:

- product invariants and required/forbidden behaviors;
- canonical evidence slices and document/page/span provenance;
- structural scope and boundary correctness;
- active-ingestion-run isolation;
- citation/source ownership and false-NOT_FOUND rules;
- abstention/degraded behavior and capability contracts;
- run isolation and artifact semantics.

External frameworks own their established metrics:

- DeepEval: contextual precision, contextual recall, contextual relevancy,
  answer relevancy, and faithfulness;
- RAGChecker: claim recall, context precision, context utilization, noise
  sensitivity, hallucination, faithfulness, and completeness diagnosis;
- Ragas: complementary RAG metrics and candidate testset generation;
- docling-eval: parser text/layout/reading-order/table benchmark evaluation.

No established metric is reimplemented in the Sundae invariant layer.

## Existing evaluation inventory

Classification: `KEEP` remains a useful product-specific contract;
`WRAP` is preserved behind the canonical schema; `REPLACE` is the intended
future interface for new work; `LEGACY` is historical compatibility material;
`REMOVE-LATER` is a deletion candidate only after migration and explicit
sign-off.

| Existing path | Mapping | Reason |
| --- | --- | --- |
| `app/services/retrieval_evaluation.py` | KEEP + WRAP | Product-owned page/parent/child/locator coverage; imported into canonical cases where available. |
| `app/services/quality_gate.py` and `answer_acceptance.py` | KEEP + WRAP | Product acceptance, citation, refusal, and source-quality contracts. |
| `scripts/evaluate_quality.py` and `evaluation/quality_v1/` | WRAP + LEGACY | Frozen quality gate and corpus binding; old runner remains authoritative for historical comparison. |
| `scripts/evaluate_holdout.py` and `evaluation/quality_holdout/` | LEGACY + WRAP | Explicit holdout workflow; remains separate from normal smoke/full selection. |
| `scripts/evaluate_retrieval.py` and `evaluation/retrieval_v1/` | WRAP | Read-only retrieval and rollout coverage; no expected values are injected into production routing. |
| `scripts/validate_cloud_structure.py` | KEEP + WRAP | Product structural scope, source ownership, and release-safety invariants. |
| `scripts/evaluate_ocr_corpus.py` and OCR tests | WRAP + LEGACY | Existing page/CER regression evidence; docling-eval may provide broader standard parsing metrics later. |
| `tests/test_eval_set_quality.py` | KEEP | Machine-readable dataset contract and category semantics. |
| `tests/test_retrieval_evaluation.py`, `test_quality_gate.py`, cloud-validator tests | KEEP | Deterministic Sundae-specific invariants. |
| `test_docling_parser.py`, native extraction, two-column, PaddleOCR tests | LEGACY + KEEP | Historical parser/OCR regressions; not replaced or deleted. |
| `scripts/evaluate_accuracy.py` | LEGACY + REPLACE + REMOVE-LATER | Retired direct LLM judge bypasses the production planner; retained only for compatibility until the canonical adapters replace its historical consumers. DeepEval/Ragas own standard judge metrics. |
| `backend/artifacts/cloud-*`, quality reports, traces | LEGACY + WRAP | Pre-existing evidence; imported read-only when supplied to the unified runner. |

The classification is a migration map, not a deletion plan. This task does not
remove any current validator or artifact.

## Canonical schema

`backend/evaluation/core/models.py` is the source model and
`backend/evaluation/core/schema/evaluation-artifact.schema.json` is the
machine-checkable artifact schema. The core concepts are:

- `EvaluationCase`: identity, query, operation, dataset/origin, document IDs,
  capability tags, and expected behavior;
- `ExpectedBehavior`: optional expected answer/facts/evidence/documents,
  structural scope, required/forbidden behaviors, abstention, and active run;
- `ActualRun`: retrieved/ranked evidence, canonical slices, structural trace,
  generated answer, citations, status/reason, provenance, and latency;
- `MetricResult`: owner, status, score, reason, failing layer, and metadata;
- `CaseResult`/`EvaluationArtifact`: per-case and aggregate results with
  dependency/model/git/benchmark metadata.

All answer, structural, and provenance fields are optional. The schema does
not force fake values for parsing-only or unstructured semantic cases.

## PDF capability matrix

`DocumentCapabilityMatrix` uses independent lists, so one document may carry
multiple values in different dimensions:

| Dimension | Values represented |
| --- | --- |
| Text source | clean native, degraded native, scanned, mixed native/scanned |
| Language | Thai, English, multilingual/mixed, unknown |
| Layout | single column, multi-column, complex layout, repeated headers/footers |
| Structure | no reliable hierarchy, flat, numbered, nested, repeated OCR, malformed |
| Content | prose, tables, formulas, key-value/forms, mixed |
| Quality | clean, minor OCR noise, moderate degradation, severe degradation |
| Scale | short, long document, long structural scope |

This is an evaluation stratification model. It is not a production document
classifier and does not change routing.

## Dependency isolation

The backend's locked production requirements are unchanged. Evaluation profiles
are under `backend/evaluation/`:

- `requirements-core.txt` — schema/validation only;
- `requirements-rag-deepeval.txt` — primary DeepEval profile;
- `requirements-rag-ragchecker.txt` — isolated RAGChecker profile;
- `requirements-rag-ragas.txt` — isolated Ragas profile;
- `requirements-document.txt` — isolated docling-eval profile.

`requirements-rag.txt` points to DeepEval only. RAGChecker and Ragas are not
installed into the same environment by default. Missing packages result in
adapter `unavailable`/`skipped` records. The backend does not import any of
these packages at startup.

## Upstream audit

The exact audit record is `backend/evaluation/UPSTREAM_AUDIT.json`:

| Project | Audited version/revision | License | Integration status |
| --- | --- | --- | --- |
| DeepEval | 4.1.3 / v4.1.3 | Apache-2.0 | Primary adapter, conversion smoke and explicit execution path |
| RAGChecker | 0.1.9 / v0.1.9 | Apache-2.0 | Optional deep adapter; English-first, language-stratified |
| Ragas | 0.4.3 / v0.4.3 | Apache-2.0 | Optional complementary adapter; telemetry opt-out by default |
| docling-eval | 1.4.2 / v1.4.2, commit `f998acba3d33fe381edf597de602f7a1d3174c1a` | MIT | Optional page-output bridge and CLI smoke path |

The adapters use the APIs documented by the projects at the audit date. They
do not fork any framework.

## Benchmarks and usage constraints

`backend/evaluation/benchmarks/registry.json` contains:

- OmniDocBench v1.0: document parsing/layout/OCR/reading order/tables/formulas;
  official README says research-only and not commercial. It is on-demand and
  not bundled.
- MIRACL v1.0: multilingual retrieval-only, including Thai and English;
  Apache-2.0. It is not a PDF ingestion benchmark and its scores are kept in a
  separate score family.
- RAGBench: independent industry-domain RAG evidence; current dataset card
  reports CC-BY-4.0. It is external generalization evidence, not a replacement
  for Sundae PDF tests.

Each entry records source, revision, language coverage, dependency profile,
environment-variable dataset path, CI/manual policy, and license notes. No
multi-gigabyte dataset is downloaded automatically.

## Dataset tiers

`backend/evaluation/datasets/registry.json` defines:

1. Tier 1 unit/synthetic fixtures;
2. Tier 2 real regression documents and holdouts;
3. Tier 3 future heterogeneous real-PDF corpus;
4. Tier 4 external benchmarks;
5. Tier 5 deterministic mutation/robustness variants.

The current smoke bridge contains only three small cases from the existing
quality-v1 artifact. No new large corpus was assembled.

## Adapters and language policy

The adapters are lazy modules. DeepEval converts each canonical pair to an
`LLMTestCase` with `input`, `actual_output`, optional `expected_output`, and
`retrieval_context`. Its standard metrics remain standard. Custom product
invariants run in `metrics/deterministic.py` instead of using a judge.

RAGChecker consumes its official `RAGResults` shape and runs only in `deep` or
an explicit manual call. English and Thai are never silently combined; Thai
requires explicit extractor/checker models and is labeled with evaluator
metadata. Ragas rows preserve a synthetic/non-synthetic origin and set
`RAGAS_DO_NOT_TRACK=true` unless telemetry is explicitly enabled. docling-eval
receives exported Sundae page predictions; the adapter does not call Docling's
production parser or download benchmark data.

## Mutations

`backend/evaluation/mutations/deterministic.py` creates copied canonical
variants for whitespace changes, repeated irrelevant context, headers/footers,
chunk boundary shifts, harmless OCR-like substitutions outside relevant
evidence, and irrelevant candidate ordering. It provides comparison checks for
answer status, required facts, abstention, and structural scope. No PDF,
production database, or Supabase state is modified.

## Unified runner and artifacts

Examples from `backend/`:

```powershell
python -m evaluation run --profile smoke
python -m evaluation run --profile regression --input-artifact artifacts/quality-v1-smoke.json
python -m evaluation run --profile deep --execute-external
python -m evaluation run --benchmark miracl
python -m evaluation run --benchmark omnidocbench
```

The runner loads the registry, validates canonical cases, executes deterministic
invariants, records adapter availability/results, and emits one versioned
artifact. It can import old quality/cloud artifacts but does not rewrite them.
There is no single magic score; per-case, per-layer, adapter, outcome, latency,
provenance, and dependency/model metadata remain visible.

The first imported baseline is recorded in
`docs/EVALUATION_BASELINE_20260815.md` and
`backend/evaluation/baselines/baseline-20260815.json`: 62 cases total, 36
pass, 8 degraded, and 18 fail. The failure result is intentionally preserved
from the existing quality-v1 and cloud-validator artifacts.

## CI strategy

| Tier | Contents | Policy |
| --- | --- | --- |
| Fast CI | deterministic invariants, small smoke bridge, optional conversion-only DeepEval | every PR; no remote judge required |
| Regression/scheduled | larger Tier 2/Tier 3 corpus and standard RAG metrics | scheduled or approved regression job |
| Deep/nightly/manual | RAGChecker, broad judge runs, external benchmarks, parsing benchmarks | explicit, cost-controlled, language-stratified |

Developer commits are not made dependent on hundreds of LLM calls.

## Limitations and next boundary

The current backend environment does not have DeepEval, RAGChecker, Ragas, or
docling-eval installed, so baseline external statuses are unavailable/skipped.
The DeepEval adapter's canonical conversion path is executable once its
isolated profile is installed; full scoring still needs a configured local or
remote evaluator model. Existing cloud artifacts may omit canonical evidence
text, so imports preserve that limitation. The next step after baseline is to
install the isolated DeepEval profile and run the three-case smoke adapter,
then compare its standard metrics with the deterministic artifact without
changing any RAG behavior.
