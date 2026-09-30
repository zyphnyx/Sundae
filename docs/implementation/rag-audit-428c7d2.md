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
