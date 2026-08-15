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
