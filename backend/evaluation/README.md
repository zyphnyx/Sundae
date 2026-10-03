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
answers, and retrieved context to the configured independent evaluator. Use it
only with authorization for that data transfer. Do not infer correctness from
local answer acceptance or numeric text membership.

For blind qualification, an independent curator should run both paths with an
explicit dataset and a distinct raw path for each run:

```powershell
venv\Scripts\python.exe evaluation\run_archetype_benchmark.py --split holdout --dataset <private-dataset> --output-raw <private-legacy-raw-outside-repo> --answer-path legacy --skip-judge
venv\Scripts\python.exe evaluation\run_archetype_benchmark.py --split holdout --dataset <private-dataset> --output-raw <private-lean-raw-outside-repo> --answer-path lean --skip-judge
```

`--dataset` and `--output-raw` are mandatory for holdout runs. Environment
configuration never selects a holdout implicitly. The runner rejects the
development dataset path and any holdout file with the same fingerprint as the
development dataset. It validates every output target before reading case text,
redacts private paths from holdout console output and errors, and refuses to
overwrite existing outputs. Raw output must remain outside the repository;
repository ignore rules also cover conventional local raw benchmark filenames
as defense in depth. Public holdout reports contain aggregates and fingerprints
only.

The independent curator owns the private dataset and raw artifacts. Developers
receive only the aggregate public reports and must not inspect holdout case text,
reference answers, retrieved contexts, or raw model output to adjust production
code. A judge-only continuation must use the same explicit dataset and raw file;
resume is allowed only when generation provenance matches exactly.

Promotion requires at least 10 percentage points of independent answerable
accuracy improvement, no increase in answered negative cases, zero observed
wrong facts, and p95 latency no more than 20 percent above legacy. Synthetic
tests and development runs do not establish those gates. Missing independent
judgments or runtime/corpus provenance leave qualification pending.

Run `venv\Scripts\python.exe scripts\check_eval_leakage.py` before qualification.
The scanner checks explicit evaluation literals/factual anchors and forbids
production imports of test/evaluation modules; it is not a proof against every
possible form of overfitting. Dataset and Python parse errors fail the scan.

## Prepared evaluation sequence (not executed by the RAG audit)

Qualification is pending. The audit deliberately excludes live comparisons,
holdout execution, deployment and database migrations. Use Python 3.13 and both
hash-locked manifests in an isolated environment for each checkout. Record any
dependency differences rather than attributing them to the RAG changes.

Prepare detached checkouts of `abe1277`, `428c7d2`, and the repaired commit.
Use the same immutable development dataset, authorized organization/bot,
active corpus snapshot, generation/embedding/reranking model digests, hardware,
context size and warm-up policy. Run each legacy revision twice, interleaving
revisions to reduce runtime drift. Keep every raw file outside the repository,
including development raw files. Do not reuse output names or cached judgments
across changed generation provenance.

From each checkout's `backend/`, set these variables to operator-owned absolute
paths and the corresponding isolated Python executable:

```powershell
$auditPython = 'C:\audit\runtime\Scripts\python.exe'
$auditDev = 'C:\audit\datasets\development.json'
$auditRaw = 'C:\audit\private\revision-run1-raw.json'
$auditReport = 'C:\audit\public\revision-run1-report.json'
$env:SUNDAE_AUDIT_DEV_PATH = $auditDev
$env:RAG_ANSWER_PATH = 'legacy'
$env:RAG_ANSWER_LEAN_PERCENT = '0'
Remove-Item Env:SUNDAE_HOLDOUT_PATH -ErrorAction SilentlyContinue
```

`abe1277` predates the `--dataset`, `--split` and `--answer-path` flags. Its
legacy runner must receive the shared dev dataset through a local module
override, without modifying tracked production files:

```powershell
& $auditPython -c 'import asyncio, os; from pathlib import Path; from evaluation import run_archetype_benchmark as r; r.DATASET_PATH=Path(os.environ["SUNDAE_AUDIT_DEV_PATH"]); asyncio.run(r.main())' --skip-judge --output-raw $auditRaw --output-report $auditReport
```

For `428c7d2` and the repaired commit, use the explicit flags:

```powershell
& $auditPython evaluation\run_archetype_benchmark.py --split dev --dataset $auditDev --answer-path legacy --skip-judge --output-raw $auditRaw --output-report $auditReport
```

Change raw/report names for round 2 and each revision. Historical reports may
contain case text and older metric definitions: keep them private, and have an
independent evaluator judge all runs under the same rubric and aggregate the
same denominators. Historical self-acceptance is not quality evidence.

Then calibrate lean on dev at the repaired commit, keeping production flags
unchanged and selecting the path only in the evaluation CLI:

```powershell
$env:RAG_LEAN_TOP_K = '5'
$env:RAG_LEAN_MIN_RERANK_SCORE = '0'
$env:RAG_LEAN_SEMANTIC_REVIEW = 'true'
& $auditPython evaluation\run_archetype_benchmark.py --split dev --dataset $auditDev --answer-path lean --skip-judge --output-raw $auditRaw --output-report $auditReport
```

Use fresh output paths for every configuration. Review `lean_ollama` by stage
and model, comparing `estimated_prompt_tokens` with `prompt_eval_count` and
recording `eval_count`, omissions, budget failures and dropped-claim reasons.
The estimate is provisional: any underestimation requires recalibration before
qualification. Tune relevance floors on dev only, and compare reviewer-off
with reviewer-on as a labeled experiment. Reviewer-off cannot certify complete
scope for counts, quotations, comparisons, locators or exhaustive requests;
those requests refuse. Restore review to `true` afterward.

An independent curator then executes both paths twice on a newly curated
holdout of at least 60 cases, using the explicit holdout commands above and
unique private raw/public aggregate report paths. The curator supplies aggregate
results; developers never inspect cases. Generation-only `--skip-judge` runs
remain unqualified until independent judgments are complete.

Before the next paired dev run, resolve the three pending source-label disputes
using `notes/source-label-adjudication-v1.md`; require matching authoritative
corpus/page fingerprints and record any new dataset/rubric version. Original
reports remain immutable. Do not merge original and adjudicated scores.

The repaired runner records full AnswerSpec and source-span/role/ownership
diagnostics privately. Inspect pre/post retrieval selection, bounded document
pool coverage, omissions and generation finish reasons to locate the first
failure. A pool of up to 48 parents is not proof of whole-document completeness.
Check `provenance_diagnostics` and require explicit replay verification rather
than inferring parity from complete metadata. Cached judge contracts receive the
same strict validation as fresh judgments; boolean/score disagreement requires
adjudication. Automatic lean rollout requires semantic review. Reviewer-off
remains available only through the internal evaluation override and cannot
establish property/relation safety. Keep the 2,048-token output limit until
measured stage/model token calibration justifies a new versioned configuration.

For each run, retain git commit and dirty state, both lockfile hashes, installed
versions, dataset hash and selected-case fingerprint, corpus/document content
hashes and active ingestion runs, model digests/runtime versions, all settings
and their fingerprint, run IDs, warm/cold policy, hardware, per-stage tokens and
latencies, evaluator model/rubric/harness version and judgment completion.
The runner currently leaves the active corpus fingerprint unset: supply an
independent corpus manifest; absent provenance leaves qualification pending.

Promotion requires zero accepted unsupported/wrong facts, no increase in
answered negatives, at least 10 percentage points higher independent accuracy,
and p95 latency within 20% of legacy. Report unsupported-number rate separately;
the handoff's 2% diagnostic threshold never permits incorrect answers.

Widget deployment additionally requires `WIDGET_SESSION_HMAC_SECRET` set to a
dedicated secret. There is no implicit JWT fallback. To preserve existing
sessions during migration, put the old key in
`WIDGET_SESSION_HMAC_PREVIOUS_SECRET` with an explicit timezone-aware
`WIDGET_SESSION_HMAC_PREVIOUS_SECRET_EXPIRES_AT`; only verification accepts it
before expiry. New sessions always use the dedicated current key. Keep secrets
outside reports and source control. Deploy using both Compose files: Caddy is
the public proxy, backend/worker use container Ollama, and the host Ollama
configuration remains available in the development file.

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
