# Sundae evaluation foundation

This package is a read-only, framework-neutral evaluation layer. It owns
Sundae-specific contracts and provenance while adapting standard RAG and
document-processing evaluators when their isolated profiles are available.

Production code under `app/` does not import this package. Optional packages
are imported lazily by their adapters, so an absent framework becomes
`unavailable`/`skipped` in an artifact instead of breaking the backend.

## Run the local foundation

From `backend/`:

```powershell
python -m evaluation run --profile smoke --output artifacts/evaluation-smoke.json
python -m evaluation run --profile regression --input-artifact artifacts/quality-v1-smoke.json
python -m evaluation run --profile deep --execute-external
python -m evaluation run --benchmark miracl --output artifacts/miracl-setup.json
python -m evaluation list-benchmarks
python -m evaluation schema
```

The default smoke run uses three sanitized cases extracted from the existing
quality-v1 local smoke artifact. It does not call Supabase, ingest documents,
or invoke the production RAG path. `--input-artifact` imports old quality and
cloud-validator outputs without mutating them. `--execute-external` is always
explicit and may require an evaluator model/API configuration.

## Dependency profiles

Install profiles in separate virtual environments when possible:

| Profile | File | Purpose |
| --- | --- | --- |
| core | `requirements-core.txt` | schema and JSON validation |
| primary RAG | `requirements-rag-deepeval.txt` | DeepEval standard RAG metrics |
| deep diagnostic | `requirements-rag-ragchecker.txt` | RAGChecker claim-level diagnosis |
| complementary RAG | `requirements-rag-ragas.txt` | Ragas second opinion and testset experiments |
| document | `requirements-document.txt` | docling-eval bridge/CLI |

`requirements-rag.txt` is the primary DeepEval profile; it intentionally does
not combine RAGChecker and Ragas. Existing backend requirements are unchanged.

## Canonical model

`evaluation/core/models.py` defines `EvaluationCase`, `ExpectedBehavior`,
`ActualRun`, `EvidenceRecord`, `DocumentCapabilityMatrix`, `MetricResult`,
`EvaluationOutcome`, `BenchmarkManifest`, and the versioned
`EvaluationArtifact`. The generated machine-checkable schema is at
`evaluation/core/schema/evaluation-artifact.schema.json`.

Fields are optional by capability. A semantic PDF case can omit structural
expectations; a parsing-only case can omit query, answer, and retrieval data.
Every evidence record can carry document/page/span, ingestion-run, parser,
extractor, and content-hash provenance.

## Adapter ownership

- DeepEval is the primary standard harness for contextual precision/recall/
  relevancy, answer relevancy, and faithfulness.
- RAGChecker is a manual/nightly deep diagnostic and remains language
  stratified; its default policy is English-only.
- Ragas is a complementary second opinion and candidate synthetic-testset
  generator. Generated cases must be independently validated and retain
  `origin=synthetic`.
- docling-eval evaluates parser output; it does not replace Sundae's parser.

Sundae-owned deterministic metrics include false-NOT_FOUND, required operand
coverage, evidence expectation coverage, citation source ownership, active
ingestion-run isolation, structural scope/boundary checks, and abstention
correctness. These are not replaced with LLM judges.

## Dataset and benchmark policy

`datasets/registry.json` defines Tier 1 through Tier 5. Existing
`quality_v1`, `quality_holdout`, `retrieval_v1`, OCR, and structural artifacts
remain regression material, not product specification. `benchmarks/registry.json`
records OmniDocBench, MIRACL, and RAGBench without downloading or bundling
their data. License/usage constraints and environment-variable paths are
recorded in that manifest.

## Status semantics

`pass`, `fail`, `degraded`, `skipped`, and `unavailable` are preserved at case,
metric, and adapter levels. The artifact also records first failing layer,
software-defect/source-limited classification where known, per-layer latency,
dependency versions, evaluator model metadata, git commit, and worktree state.
There is no aggregate magic score.

## Lean answer qualification

The experimental answer path uses authorized hybrid retrieval and reranking,
verbatim evidence quotes, claim-linked number/identifier checks, and one batched
semantic support review. Web, SSE, widget, and LINE share this implementation.
Only verified prose and server-assigned citations reach the client; SSE sends
heartbeats during both generation and review. Counts require distinct source
items and complete scope. Comparisons, exact counts, exhaustive lists, and
structural locators cannot use incomplete coverage as a partial answer.

Keep `RAG_ANSWER_PATH=legacy` and `RAG_ANSWER_LEAN_PERCENT=0` until qualification.
For a qualified rollout, set the path to `lean` and increase its stable
organization/bot cohort from 10 to 50 to 100 percent. This flag is independent
of retrieval rollout. Roll back with `RAG_ANSWER_PATH=legacy`; restart the backend
and workers after any flag change because settings are cached. Public requests
cannot override the path; the evaluation runner can.

From `backend/`, compare both paths on the same independently curated dataset,
corpus snapshot, model versions, and configuration:

```powershell
venv\Scripts\python.exe evaluation\run_archetype_benchmark.py --split dev --answer-path legacy --skip-judge
venv\Scripts\python.exe evaluation\run_archetype_benchmark.py --split dev --answer-path lean --skip-judge
```

These are operational runs; `--skip-judge` leaves quality accuracy null.
Judging without that flag sends case questions, reference answers, generated
answers, and retrieved context to the configured Gemini evaluator. Use it only
with authorization for that data transfer. Do not infer correctness from local
answer acceptance or numeric text membership.

For blind qualification, an independent curator should run both paths with
`--split holdout --dataset <private-dataset> --output-raw <private-path-outside-repo>`.
Raw output must be explicit and outside the repository. Public holdout reports
contain aggregates and fingerprints only. Do not inspect holdout case text to
adjust production code. Every run gets a unique ID and refuses to overwrite an
existing output; judge-only resume requires matching generation provenance.

Promotion requires at least 10 percentage points of independent answerable
accuracy improvement, no increase in answered negative cases, zero observed
wrong facts, and p95 latency no more than 20 percent above legacy. Synthetic
tests and development runs do not establish those gates. Missing independent
judgments or runtime/corpus provenance leave qualification pending.

Run `venv\Scripts\python.exe scripts\check_eval_leakage.py` before qualification.
The scanner checks explicit evaluation literals/factual anchors and forbids
production imports of test/evaluation modules; it is not a proof against every
possible form of overfitting. Dataset and Python parse errors fail the scan.

## Known limitations

- Optional frameworks are not installed in the current backend environment;
  conversion and availability paths are testable, while LLM scoring remains
  an isolated setup step.
- Existing cloud artifacts often contain source metadata but not canonical
  evidence text; imports preserve that limitation rather than inventing text.
- RAGChecker's evaluator/model assumptions are primarily English. Thai results
  require an explicitly configured multilingual evaluator and cannot be merged
  silently with English results.
- OmniDocBench is research-only/non-commercial according to its official
  README and must be provisioned manually.
- No full external benchmark or new heterogeneous PDF corpus is bundled.
