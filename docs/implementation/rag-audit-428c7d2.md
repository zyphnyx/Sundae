# RAG audit implementation record

## T0 baseline

- Base commit: `428c7d2`; branch: `codex/rag-audit-428c7d2`.
- Runtime: Python 3.13.3, isolated `backend/venv-lock`, installed with
  `pip install --require-hashes -r requirements.lock -r requirements-dev.lock`.
- Offline suite: `pytest tests evaluation/test_benchmark_reliability.py -q
  -p no:cacheprovider`, with a writable workspace `--basetemp` and
  `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1`.
- Baseline: **2,131 passed, 8 failed**, 303.55 seconds.
- Local artifacts: `scratch/rag-audit/baseline-428c7d2.xml`, corresponding log,
  and `baseline-dependencies.txt`. Existing untracked artifacts were preserved.

Pre-existing failures:

- `test_health_readiness.py::test_readiness_requires_locked_schema_and_model`
- `test_line_quality_section_followup.py::test_explicit_section_followup_uses_current_section_with_real_navigation`
- `test_migration_runner.py::test_legacy_manifest_audit_preserves_checksum_anomaly`
- `test_migration_runner.py::test_clean_bootstrap_manifest_verifies_as_a_separate_lineage`
- `test_production_answer_path.py::test_chat_ask_uses_the_planned_spec_through_generation_and_finalizer`
- Three `test_scalar_source_boundary.py::test_scalar_narrowing_preserves_qualifications`
  cases: valve-open condition, cleaning-pressure exception, and valve-open obligation.

## Scope and decisions

- Remove the specialized legacy author/byline path as requested.
- One bounded planner repair for partially specified constraints; only empty
  placeholders may be discarded.
- Production remains `legacy` / `0%`; live evaluation, holdout inspection,
  deployment, and database migrations are outside this implementation.
- Reference patch is a starting point. Quote boundaries, empty normalized
  quotes, all entity-matching sites, relevance fallback, and holdout selection
  receive additional regressions.
- New lean regressions before implementation: **20 failed, 7 passed**.

## Qualification

Pending. Local deterministic tests establish code behavior, not independent
answer quality or the suitability of the token estimate for the served model.

## Implementation evidence

| Task | Failure class and implemented behavior | Focused validation |
| --- | --- | --- |
| T1 | Explicit leakage bans win, allowlist overlap/reason checks; specialized author/byline logic and unused strategies removed | 78 passed; scanner clean |
| T2 | Thai digits and full valid thousands groups; signed decimals remain distinct and requested numbers must match | 2 new failures reproduced; 140 Thai/ownership tests passed after corrections |
| T3 | All 12 weak entity checks use distinctive content ownership, 60% overlap and bilingual identity terms; generic/year-only matches fail | 8 new failures reproduced; 127 focused tests passed |
| T4 | A proven single slot owner accepts arbitrary planner keys; ambiguous/wrong owners and unrelated broad-span claims fail | 4 failures reproduced; 109 ownership tests passed |
| T5 | Whole chunks, multilingual estimate, explicit generation/review/framing reserves, separate omitted-source IDs, stage/model token diagnostics | 37 passed; live calibration remains pending |
| T6 | Conservative OCR normalization, claim dropping, compact evidence and regenerated citations, requested-key schema, language-aware limitations, strict scope with review default on; joined-unit and Thai word numbers checked before review | 84 focused claim/budget/error tests passed; invisible-boundary, scope and numeric bypass failures reproduced then corrected |
| T7 | Generation and review budget/truncation failures receive a specific response; service failures remain retryable | 30 focused claim/error tests passed |
| T8 | Lean top-k 5; floor 0 until calibration; an enabled floor rejects absent/invalid/nonfinite scores rather than falling back silently | 22 retrieval tests passed |
| T9 | Explicit holdout selection, output-first validation, path/fingerprint guards, redacted paths and sanitized public reports; scanner skips private files | 85 integrity/fixture tests and 12 scanner tests passed |
| T10 | Structured LINE outcomes with boolean wrappers; push only on confirmed reply-token rejection for final answers/planner errors; no ambiguous retry | 96 channel tests passed; push failures logged |
| T11 | Production override pins Caddy and narrowly trusts forwarded headers; loopback API/frontend publication; dev topology retained | Trusted/untrusted ASGI tests pass; default/custom merged Compose config valid |
| T12 | Only wholly empty placeholders discarded; zero/exclusions retained; one bounded repair can fill existing constraints without changing decisions/access | 54 planner/delivery tests passed after three additional failures reproduced |
| T13 | Evaluation-integrity rules, frozen property aliases and qualification pending under the stricter gate | Scanner clean; alias contents unchanged |
| T14 | Evaluation-derived fixtures replaced with synthetic greenhouse/nursery/botanical behavior families | 85 combined integrity/fixture tests passed, original assertions preserved |
| T15 | LEAN_VALIDATED; separate widget keys with bounded explicit legacy verification; container Ollama in production; alternative nginx widget SSE; reproducible evaluation procedure | 55 strategy/widget/channel tests passed; no frontend strategy enum dependency found |

Task commits include the failure class, evidence and intentional behavior change.
Follow-up commits retain task scope when validation exposed a remaining gap.
The reference patch was not applied wholesale: its numeric/word joining,
empty-quote acceptance, omitted entity sites and unsafe relevance bypass were
corrected with synthetic regressions.

The behavioral examples are synthetic: repair/refund deadlines and cafeteria
hours exercise ownership; pump/valve capacity, pressure and polarity exercise
lean grounding; laboratory tables and nursery procedures exercise cross-domain
legacy behavior. No new document-specific production aliases were added.

## Intentional compatibility changes

- Author/count questions use the general pipeline. Dedicated author-count and
  byline-routing tests were removed; general counting and grounding tests stay.
- The old citation-marker rejection case was replaced by server citation
  regeneration coverage. English partial answers now carry English limitations.
- Reviewer-off is a development experiment. It cannot certify complete scope
  for counts, comparisons, quotations, exhaustive requests or locators.
- Widget signing requires a dedicated current secret. Missing configuration
  produces HTTP 503; it never silently signs with the Supabase JWT secret.
  Operators may explicitly configure the old key as the previous key with a
  timezone-aware expiry to preserve sessions during migration. New signatures
  always use the current key; expired old signatures fail.
- Development report details keep scalar operational/judgment fields only.
  Questions, reference/generated answers, retrieved text, free-form judge
  explanations and traces remain in the separate raw artifacts.

Runtime defaults were read back: `legacy`, `0%`, lean top-k `5`, floor `0.0`,
semantic review `true`. No production flags were changed, services deployed,
database migrations applied, or qualification/holdout runs executed.

The reproducible historical comparison, calibration and independent holdout
procedure is in `backend/evaluation/README.md`. The older `abe1277` runner does
not support the new flags; its prepared command overrides the dev dataset in
memory and keeps historical outputs private. All three revisions need the same
corpus/model/runtime provenance and independent rubric. Unknown corpus
fingerprints and missing judgments keep qualification pending.

## Final deterministic validation

Final run: **2,277 passed, 8 failed**, 265.98 seconds, 2,285 collected cases.
The exact eight failing IDs match the T0 baseline above: **zero new failures**
and zero baseline failures resolved. Every added test passed.

Compared by test family (ignoring synthetic parameter wording), the suite adds
149 cases and intentionally removes three cases:

- `test_answer_spec::test_author_count_is_derived_only_from_the_cited_complete_byline`
- `test_query_orchestrator::test_author_query_cannot_keep_a_metadata_only_evidence_domain`
- One citation-marker parameter of
  `test_lean_answer::test_invalid_evidence_never_reaches_semantic_reviewer`,
  replaced by citation regeneration coverage.

Run from `backend/` after installing both hash lockfiles:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\venv-lock\Scripts\python.exe -m pytest tests evaluation/test_benchmark_reliability.py evaluation/test_benchmark_input_integrity.py -q -p no:cacheprovider --basetemp=C:\Users\zypny\Desktop\Sundae\scratch\rag-audit\pytest-final-3 --junitxml=C:\Users\zypny\Desktop\Sundae\scratch\rag-audit\final-rag-audit-3.xml
.\venv-lock\Scripts\python.exe scripts\check_eval_leakage.py
```

Use fresh temporary and artifact paths on each rerun. The final leakage scan is
clean (9 explicit bans, 24 explained allowlist entries, 100 total extracted and
explicit anchors); private holdout files are excluded without reading them.
`git diff --check` passes. Removed byline helpers have no remaining callers;
all 12 entity overlap sites are covered, and the frozen alias AST is identical
to `428c7d2`.

An earlier full run exposed a missing-auth fixture that cleared only the single
Gemini key while concurrent runner changes also supported a key list. The
fixture now clears both and asserts no HTTP call; authentication expectations
are unchanged. A separate in-memory check of the committed runner (without
overwriting concurrent edits) passed 54 reliability/integrity/regression tests.
The last adversarial numeric check reproduced two pre-fix failures for joined
English units and Thai word numbers; the correction passed 84 focused tests
before this final full run.

Local evidence is in `scratch/rag-audit/final-rag-audit-3.xml` and the matching
log, with the baseline XML and installed dependency inventory alongside them.
The eight pre-existing failures remain outside this round's behavioral fixes.

## Workspace preservation

Existing untracked evaluation PDFs, datasets, reports and notes were preserved.
Only named task files were staged. Concurrent benchmark runner API-key rotation
and failover edits appeared after the T9 commit; they were preserved and excluded
from these commits. The final suite also checks the current combined workspace.
Raw audit logs, JUnit output and dependency versions remain under the ignored
`scratch/rag-audit/` directory.
