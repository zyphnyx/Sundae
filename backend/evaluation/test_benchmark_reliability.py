"""Focused offline tests for benchmark disclosure and scoring contracts."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.benchmark_reliability import (
    answer_paths_from_trace,
    build_run_provenance,
    judge_score_consistency,
    judged_quality_outcome,
    new_run_id,
    numeric_support_diagnostics,
    public_provenance,
    public_provenance_diagnostics,
    provenance_diagnostics,
    quality_rate,
    report_case_details,
    unsupported_numbers,
    validate_judge_assessment,
    validate_cached_judge_result,
    validate_output_paths,
    validate_resume_compatibility,
    validate_raw_split,
)


@pytest.mark.parametrize("domain", ["HarborPolicy", "LaboratoryManual"])
@pytest.mark.parametrize("invalid", [{"passed": "false"}, {"faithfulness": float("nan")}])
def test_cached_invalid_judgment_has_no_quality_verdict(domain, invalid):
    cached = {"id": domain, "judge_status": "completed", "faithfulness": 0.8,
              "answer_relevance": 1.0, "passed": False, **invalid}
    assessed = validate_cached_judge_result(cached)
    assert assessed["judge_status"] == "parse_error"
    assert assessed["passed"] is None
    assert assessed["judge_contract_original"] == cached
    assert cached["judge_status"] == "completed"
    assert judged_quality_outcome(judge_status=assessed["judge_status"],
        independent_passed=assessed["passed"], answered=True, refused=False, answerable=True) is None


def test_cached_valid_judgment_preserves_boolean_and_flags_disagreement():
    cached = {"judge_status": "completed", "faithfulness": 0.8,
              "answer_relevance": 1.0, "passed": False}
    assessed = validate_cached_judge_result(cached)
    assert assessed["passed"] is False
    assert assessed["judge_boolean_score_inconsistent"] is True
    assert "judge_boolean_score_inconsistent" not in cached


def test_judge_boolean_score_disagreement_is_flagged_without_flipping_boolean():
    diagnostics = judge_score_consistency(
        faithfulness=0.80,
        answer_relevance=1.00,
        reported_passed=False,
    )

    assert diagnostics["judge_reported_passed"] is False
    assert diagnostics["judge_score_implied_pass"] is True
    assert diagnostics["judge_boolean_score_inconsistent"] is True
    assert diagnostics["judge_adjudication_status"] == "required"


def test_judge_boolean_matching_scores_does_not_require_adjudication():
    diagnostics = judge_score_consistency(
        faithfulness=0.69,
        answer_relevance=0.95,
        reported_passed=False,
    )

    assert diagnostics["judge_reported_passed"] is False
    assert diagnostics["judge_score_implied_pass"] is False
    assert diagnostics["judge_boolean_score_inconsistent"] is False


def test_judge_score_consistency_is_not_invented_without_a_score_threshold():
    diagnostics = judge_score_consistency(
        faithfulness=0.80,
        answer_relevance=0.80,
        reported_passed=False,
        threshold=None,
    )

    assert diagnostics["judge_reported_passed"] is False
    assert diagnostics["judge_score_implied_pass"] is None
    assert diagnostics["judge_boolean_score_inconsistent"] is False
    assert diagnostics["judge_adjudication_status"] == "not_applicable"


def test_valid_judge_assessment_preserves_original_values():
    payload = {"faithfulness": 1, "answer_relevance": 0.75, "passed": False}

    assert validate_judge_assessment(payload) == (1, 0.75, False)


@pytest.mark.parametrize(
    "payload,error",
    [
        ({"faithfulness": 0.8, "answer_relevance": 1.0, "passed": "false"}, "JSON boolean"),
        ({"faithfulness": True, "answer_relevance": 1.0, "passed": False}, "finite number"),
        ({"faithfulness": float("nan"), "answer_relevance": 1.0, "passed": False}, "finite number"),
        ({"faithfulness": 0.8, "answer_relevance": 1.01, "passed": False}, "finite number"),
    ],
)
def test_invalid_judge_assessment_is_rejected_without_coercion(payload, error):
    with pytest.raises(ValueError, match=error):
        validate_judge_assessment(payload)


@pytest.mark.parametrize(
    "case_id,payload",
    [
        (
            "SYNTHETIC-HARBOR-POLICY",
            {"faithfulness": 0.8, "answer_relevance": 1.0, "passed": "false"},
        ),
        (
            "SYNTHETIC-LAB-MANUAL",
            {"faithfulness": float("nan"), "answer_relevance": 0.9, "passed": True},
        ),
    ],
)
def test_invalid_mocked_judge_payload_has_no_quality_verdict(monkeypatch, case_id, payload):
    from evaluation import run_archetype_benchmark as runner

    class FakeResponse:
        status_code = 200

        def __init__(self, result):
            self._content = json.dumps(result)
            self.text = self._content

        def json(self):
            return {"choices": [{"message": {"content": self._content}}]}

    class FakeClient:
        def post(self, *args, **kwargs):
            del args, kwargs
            return FakeResponse(payload)

    monkeypatch.setattr(runner, "GEMINI_API_KEY", "offline-test-key")
    monkeypatch.setattr(runner, "GEMINI_API_KEYS", ["offline-test-key"], raising=False)
    result = runner.evaluate_with_gemini(
        {
            "id": case_id,
            "query": "What rule applies?",
            "ground_truth_answer": "The recorded source rule.",
            "generated_answer": "The recorded source rule. [1]",
            "archetype": "synthetic_policy",
            "retrieved_contexts": ["The recorded source rule."],
            "answerable": True,
        },
        FakeClient(),
    )

    assert result["judge_status"] == "parse_error"
    assert result["judge_reported_passed"] is None
    assert result["passed"] is False
    assert judged_quality_outcome(
        judge_status=result["judge_status"],
        independent_passed=result["passed"],
        answered=True,
        refused=False,
        answerable=True,
    ) is None


@pytest.mark.parametrize(
    "case_id,payload",
    [
        (
            "SYNTHETIC-HARBOR-POLICY",
            {"faithfulness": 0.8, "answer_relevance": 1.0, "passed": False},
        ),
        (
            "SYNTHETIC-LAB-MANUAL",
            {"faithfulness": 0.4, "answer_relevance": 0.5, "passed": True},
        ),
    ],
)
def test_valid_mocked_judge_payload_preserves_reported_verdict(monkeypatch, case_id, payload):
    from evaluation import run_archetype_benchmark as runner

    class FakeResponse:
        status_code = 200

        def __init__(self, result):
            self._content = json.dumps(result)
            self.text = self._content

        def json(self):
            return {"choices": [{"message": {"content": self._content}}]}

    class FakeClient:
        def post(self, *args, **kwargs):
            del args, kwargs
            return FakeResponse(payload)

    monkeypatch.setattr(runner, "GEMINI_API_KEY", "offline-test-key")
    monkeypatch.setattr(runner, "GEMINI_API_KEYS", ["offline-test-key"], raising=False)
    result = runner.evaluate_with_gemini(
        {
            "id": case_id,
            "query": "What rule applies?",
            "ground_truth_answer": "The recorded source rule.",
            "generated_answer": "The recorded source rule. [1]",
            "archetype": "synthetic_policy",
            "retrieved_contexts": ["The recorded source rule."],
            "answerable": True,
        },
        FakeClient(),
    )

    assert result["judge_status"] == "completed"
    assert result["judge_reported_passed"] is payload["passed"]
    assert result["passed"] is payload["passed"]
    assert result["judge_boolean_score_inconsistent"] is True


@pytest.mark.parametrize("domain,status", [("Harbor policy", 429), ("Laboratory manual", 401)])
def test_judge_key_failover_retains_recovery_counters(monkeypatch, domain, status):
    import httpx
    from evaluation import run_archetype_benchmark as runner

    monkeypatch.setattr(runner, "GEMINI_API_KEYS", ["offline-first", "offline-second"])
    calls = []
    def respond(request):
        calls.append(request.headers["Authorization"])
        if len(calls) == 1:
            return httpx.Response(status, json={"error": "synthetic failure"})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "faithfulness": 1.0, "answer_relevance": 1.0, "passed": True})}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = runner.evaluate_with_gemini({"id": "synthetic", "query": "Which rule applies?",
            "ground_truth_answer": domain, "generated_answer": domain + " [1]",
            "retrieved_contexts": [domain], "answerable": True, "archetype": "synthetic_policy"}, client)
    assert result["judge_status"] == "completed"
    assert result["judge_retry"] == {"attempts": 1, "recovered": 1, "reasons": {f"http_{status}": 1}}
    assert calls == ["Bearer offline-first", "Bearer offline-second"]


def test_provenance_flags_missing_fingerprints_and_dirty_captured_sources():
    diagnostics = provenance_diagnostics(
        {
            "source_file_hashes": {"app/service.py": "abc"},
            "tracked_worktree_dirty": True,
            "dirty_source_paths": ["app/service.py"],
            "runtime_model_digest": None,
            "active_corpus_fingerprint": None,
            "deployed_schema_fingerprint": "schema-v2",
        }
    )

    assert diagnostics["missing_fingerprints"] == [
        "active_corpus_fingerprint",
        "runtime_model_digest",
    ]
    assert diagnostics["source_differs_from_head"] is True
    assert diagnostics["captured_source_mismatch"] is False
    assert "dirty_source_uncommitted" in diagnostics["status_flags"]
    assert diagnostics["provenance_complete"] is False
    assert diagnostics["replay_parity_proven"] is False


def test_complete_clean_provenance_has_no_flags():
    diagnostics = provenance_diagnostics(
        {
            "source_file_hashes": {"app/service.py": "abc"},
            "tracked_worktree_dirty": False,
            "dirty_source_paths": [],
            "runtime_model_digest": "model-sha256",
            "active_corpus_fingerprint": "corpus-sha256",
            "deployed_schema_fingerprint": "schema-sha256",
        }
    )

    assert diagnostics["status_flags"] == []
    assert diagnostics["provenance_complete"] is True
    assert diagnostics["replay_parity_proven"] is False


def test_complete_provenance_needs_explicit_replay_parity_verification():
    diagnostics = provenance_diagnostics(
        {
            "source_file_hashes": {"app/service.py": "abc"},
            "tracked_worktree_dirty": False,
            "dirty_source_paths": [],
            "runtime_model_digest": "model-sha256",
            "active_corpus_fingerprint": "corpus-sha256",
            "deployed_schema_fingerprint": "schema-sha256",
            "replay_parity_verified": True,
        }
    )

    assert diagnostics["provenance_complete"] is True
    assert diagnostics["replay_parity_proven"] is True


@pytest.mark.parametrize(
    "source_path",
    [
        "app/services/synthetic_employee_handbook.py",
        "app/services/synthetic_laboratory_manual.py",
    ],
)
def test_dirty_source_provenance_is_flagged_across_synthetic_domains(source_path):
    diagnostics = provenance_diagnostics(
        {
            "source_file_hashes": {source_path: "captured-sha256"},
            "tracked_worktree_dirty": True,
            "dirty_source_paths": [source_path],
            "runtime_model_digest": "model-sha256",
            "active_corpus_fingerprint": "corpus-sha256",
            "deployed_schema_fingerprint": "schema-sha256",
        }
    )

    assert diagnostics["dirty_source_paths"] == [source_path]
    assert diagnostics["source_differs_from_head"] is True
    assert diagnostics["captured_source_mismatch"] is False
    assert diagnostics["provenance_complete"] is False
    assert diagnostics["replay_parity_proven"] is False


def test_untracked_source_divergence_is_dirty_when_tracked_worktree_is_clean():
    diagnostics = provenance_diagnostics(
        {
            "source_file_hashes": {"app/services/new_source.py": "sha256"},
            "tracked_worktree_dirty": False,
            "dirty_source_paths": ["app/services/new_source.py"],
            "runtime_model_digest": "model-sha256",
            "active_corpus_fingerprint": "corpus-sha256",
            "deployed_schema_fingerprint": "schema-sha256",
        }
    )

    assert diagnostics["source_differs_from_head"] is True
    assert diagnostics["status_flags"] == ["dirty_source_uncommitted"]
    assert diagnostics["provenance_complete"] is False


def test_captured_source_mismatch_is_separate_from_worktree_divergence():
    diagnostics = provenance_diagnostics(
        {
            "source_file_hashes": {"app/service.py": "current-sha256"},
            "tracked_worktree_dirty": False,
            "dirty_source_paths": [],
            "captured_source_mismatch_paths": ["app/service.py"],
            "runtime_model_digest": "model-sha256",
            "active_corpus_fingerprint": "corpus-sha256",
            "deployed_schema_fingerprint": "schema-sha256",
        }
    )

    assert diagnostics["source_differs_from_head"] is False
    assert diagnostics["captured_source_mismatch"] is True
    assert diagnostics["status_flags"] == ["captured_source_mismatch"]
    assert diagnostics["provenance_complete"] is False


def test_environment_metadata_records_tracked_and_untracked_source_paths(monkeypatch):
    from evaluation import run_archetype_benchmark as runner

    settings = SimpleNamespace(
        llm_model="llm",
        query_transform_model=None,
        embedding_model="embedding",
        reranker_model="reranker",
        ollama_num_ctx=4096,
        rag_retrieval_rollout_mode="legacy",
        rag_retrieval_rollout_percent=0,
        rag_retrieval_score_threshold=0.0,
        rag_context_max_chars=1000,
        retrieval_child_pool_multiplier=1,
        retrieval_children_per_parent=1,
        rag_lean_max_claims=3,
        rag_lean_output_tokens=512,
        rag_answer_path="legacy",
        rag_answer_lean_percent=0,
    )
    monkeypatch.setattr(runner, "get_settings", lambda: settings)

    def fake_run(args, **kwargs):
        del kwargs
        command = tuple(args[1:])
        if command == ("rev-parse", "HEAD"):
            return SimpleNamespace(stdout="head-sha\n")
        if command == ("status", "--porcelain", "--untracked-files=no"):
            return SimpleNamespace(stdout=" M backend/evaluation/benchmark_reliability.py\n")
        if command == ("diff", "--name-only", "HEAD", "--"):
            return SimpleNamespace(
                stdout=(
                    "backend/app/services/retired_source.py\n"
                    "backend/evaluation/benchmark_reliability.py\n"
                )
            )
        if command == ("ls-files", "--others", "--exclude-standard", "--"):
            return SimpleNamespace(stdout="backend/evaluation/run_archetype_benchmark.py\n")
        raise AssertionError(f"unexpected git command: {args}")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    metadata = runner.get_environment_metadata()

    assert metadata["dirty_source_paths"] == [
        "backend/app/services/retired_source.py",
        "backend/evaluation/benchmark_reliability.py",
        "backend/evaluation/run_archetype_benchmark.py",
    ]
    assert "backend/sql/029_source_title_identity.sql" in metadata["source_canonical_file_hashes"]
    assert "backend/evaluation/requirements-core.txt" in metadata["source_canonical_file_hashes"]
    assert metadata["provenance_diagnostics"]["source_differs_from_head"] is True
    assert "dirty_source_uncommitted" in metadata["provenance_diagnostics"]["status_flags"]


def test_public_provenance_diagnostics_redact_source_paths():
    diagnostics = provenance_diagnostics(
        {
            "source_file_hashes": {"private/absolute/source.py": None},
            "tracked_worktree_dirty": True,
            "dirty_source_paths": ["private/absolute/source.py"],
            "captured_source_mismatch_paths": ["private/absolute/captured.py"],
            "runtime_model_digest": None,
            "active_corpus_fingerprint": "corpus-sha256",
            "deployed_schema_fingerprint": "schema-sha256",
        }
    )

    public = public_provenance_diagnostics(diagnostics)

    assert public["missing_source_hash_count"] == 1
    assert public["dirty_source_count"] == 1
    assert public["captured_source_mismatch_count"] == 1
    assert "dirty_source_paths" not in public
    assert "missing_source_hashes" not in public
    assert "captured_source_mismatch_paths" not in public
    assert "private/absolute/source.py" not in str(public)
    assert "private/absolute/captured.py" not in str(public)

    wrapped = public_provenance({"provenance_diagnostics": diagnostics})
    assert wrapped["provenance_diagnostics"] == public
    assert "private/absolute/source.py" not in str(wrapped)


def test_adjudication_v1_keeps_all_suspected_labels_pending():
    procedure = (
        Path(__file__).with_name("notes") / "source-label-adjudication-v1.md"
    ).read_text(encoding="utf-8")

    assert "SCANNED-OCR-02" in procedure
    assert "REAL-NT-SCHOLARSHIP-02" in procedure
    assert "REAL-NT-ORG-01" in procedure
    assert procedure.count("pending_source_fingerprint") >= 3
    assert "never overwrite the original files" in procedure


def test_single_digit_and_query_only_number_are_unsupported():
    diagnostics = numeric_support_diagnostics("The answer is 7.", ["The source says 8."])

    assert diagnostics["unsupported_numbers"] == ["7"]
    assert unsupported_numbers("The answer is 7.", ["The source says 8."], query="Is it 7?") == {"7"}


def test_cited_number_must_belong_to_the_cited_source():
    diagnostics = numeric_support_diagnostics(
        "Revenue was 5 million [2].",
        ["Revenue was 5 million.", "Headcount was 8."],
    )

    occurrence = diagnostics["occurrences"][0]
    assert occurrence["matching_source_indices"] == [1]
    assert occurrence["matching_cited_source_indices"] == []
    assert diagnostics["unsupported_numbers"] == ["5"]


def test_numeric_membership_never_claims_relation_correctness():
    diagnostics = numeric_support_diagnostics("Entity B has 5 staff [1].", ["Entity A has 5 staff."])

    assert diagnostics["unsupported_numbers"] == []
    assert diagnostics["can_establish_entity_or_relation_correctness"] is False
    assert diagnostics["occurrences"][0]["relation_support_status"] == "unverified"


def test_numeric_diagnostics_preserve_decimals_signs_and_thai_units():
    diagnostics = numeric_support_diagnostics("อุณหภูมิ -7.5องศา [1]", ["อุณหภูมิ -๗.๕องศา"])
    assert diagnostics["unsupported_numbers"] == []
    assert diagnostics["occurrences"][0]["number"] == "-7.5"
    assert unsupported_numbers("Capacity 7.5 [2]", ["Capacity 7.5", "Capacity 8.5"]) == {"7.5"}


def test_missing_answer_path_trace_is_unknown():
    requested, actual = answer_paths_from_trace({}, "lean")

    assert requested == "lean"
    assert actual == "unknown"


def test_actual_answer_path_comes_from_trace():
    requested, actual = answer_paths_from_trace(
        {"answer_path_requested": "lean", "answer_path": "legacy"}, "lean"
    )

    assert (requested, actual) == ("lean", "legacy")


def test_runner_passes_answer_path_to_grounded_turn():
    runner_path = Path(__file__).with_name("run_archetype_benchmark.py")
    tree = ast.parse(runner_path.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "execute_grounded_turn"
    ]

    assert len(calls) == 1
    answer_keyword = next(keyword for keyword in calls[0].keywords if keyword.arg == "answer_path")
    assert isinstance(answer_keyword.value, ast.Name)
    assert answer_keyword.value.id == "answer_path"


def test_skip_judge_quality_rate_is_null():
    assert quality_rate(passed=0, judged=0) is None


@pytest.mark.parametrize("status,passed,answered,refused,answerable,expected", [
    ("skipped", True, True, False, True, None),
    ("api_error", True, True, False, True, None),
    ("completed", False, False, True, False, False),
    ("completed", True, False, True, False, True),
    ("completed", True, False, True, True, False),
    ("completed", True, True, False, True, True),
])
def test_quality_requires_independent_verdict_and_expected_delivery(status, passed, answered, refused, answerable, expected):
    assert judged_quality_outcome(judge_status=status, independent_passed=passed,
        answered=answered, refused=refused, answerable=answerable) is expected


@pytest.mark.asyncio
async def test_runner_checks_remapped_citation_sources_not_retrieval_positions(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from app.services.answer_acceptance import AnswerAcceptanceStatus
    from app.services.citation_utils import GroundedAnswerStrategy
    from evaluation import run_archetype_benchmark as runner
    from tests.test_lean_answer import planned

    p = planned("Unrelated value 9.", "Pump capacity is 7 litres.")
    turn = SimpleNamespace(answer="Pump capacity is 7 litres. [1]", raw_answer="raw",
        answer_strategy=GroundedAnswerStrategy.VALIDATED_MODEL, answer_rejection_reason=None,
        surviving_texts=p.rag_result.surviving_texts, parent_chunks=(p.rag_result.parent_chunks[1],),
        planned=p, answer_acceptance=SimpleNamespace(status=AnswerAcceptanceStatus.PASS),
        claim_answer=None, generation_trace={"answer_path": "lean"}, repair_trace=None, canonical_draft=None)
    monkeypatch.setattr(runner, "build_semantic_query_plan", AsyncMock(return_value=p.plan))
    monkeypatch.setattr(runner, "execute_grounded_turn", AsyncMock(return_value=turn))
    result = await runner.run_bot_query({"id": "synthetic", "query": "What is capacity?", "archetype": "scalar"},
                                       None, answer_path="lean")
    assert result["error"] is None
    assert result["unsupported_numbers"] == []
    assert result["citation_contexts"] == ["Pump capacity is 7 litres."]
    assert result["retrieved_contexts"] == ["Unrelated value 9.", "Pump capacity is 7 litres."]


def test_holdout_report_has_no_case_details():
    raw = [{"query": "secret holdout question", "ground_truth_answer": "secret"}]

    assert report_case_details("holdout", raw) is None
    assert report_case_details("dev", raw) == [{}]


def test_judge_only_cannot_relabel_holdout_as_public_development():
    raw = [{"generation_provenance": {"split": "holdout"}, "query": "private"}]
    with pytest.raises(ValueError, match="split differs"):
        validate_raw_split(raw, "dev")
    with pytest.raises(ValueError, match="cannot be published"):
        report_case_details("dev", raw)
    validate_raw_split(raw, "holdout")
    with pytest.raises(ValueError, match="requires recorded"):
        validate_raw_split([{"query": "unversioned"}], "holdout")


def test_holdout_requires_explicit_raw_path_outside_repository(tmp_path: Path):
    repository = tmp_path / "repo"
    repository.mkdir()
    raw = repository / "raw.json"
    report = repository / "report.json"

    with pytest.raises(ValueError, match="explicit --output-raw"):
        validate_output_paths(
            split="holdout",
            repository_root=repository,
            raw_path=raw,
            report_path=report,
            raw_path_was_explicit=False,
            judge_only=False,
        )
    with pytest.raises(ValueError, match="outside the repository"):
        validate_output_paths(
            split="holdout",
            repository_root=repository,
            raw_path=raw,
            report_path=report,
            raw_path_was_explicit=True,
            judge_only=False,
        )


def test_output_validation_happens_without_creating_directories(tmp_path: Path):
    repository = tmp_path / "repo"
    raw = repository / "new" / "raw.json"
    report = repository / "new" / "report.json"

    validate_output_paths(
        split="dev",
        repository_root=repository,
        raw_path=raw,
        report_path=report,
        raw_path_was_explicit=False,
        judge_only=False,
    )

    assert not raw.parent.exists()


def test_run_ids_are_unique_and_label_safe():
    first = new_run_id("lean / dev")
    second = new_run_id("lean / dev")

    assert first != second
    assert "lean-dev" in first
    assert "/" not in first


def _provenance(tmp_path: Path, *, answer_path: str = "lean") -> dict:
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")
    return build_run_provenance(
        run_id="run-1",
        split="dev",
        dataset_path=dataset,
        source_hashes={"service.py": "abc"},
        safe_settings={"model": "offline-test"},
        answer_path=answer_path,
        selected_case_ids=["case-1"],
    )


def test_resume_requires_matching_provenance(tmp_path: Path):
    provenance = _provenance(tmp_path)
    raw = [{"generation_provenance": provenance}]

    validate_resume_compatibility(raw, provenance)

    changed = dict(provenance, resume_fingerprint="different")
    with pytest.raises(ValueError, match="incompatible"):
        validate_resume_compatibility(raw, changed)


def test_public_provenance_excludes_paths_settings_and_credentials(tmp_path: Path):
    provenance = _provenance(tmp_path)
    provenance.update(
        {
            "dataset_path": "private/holdout.json",
            "settings": {"api_key": "secret"},
            "api_key": "secret",
        }
    )

    public = public_provenance(provenance)

    assert public["dataset_fingerprint"]
    assert "dataset_path" not in public
    assert "settings" not in public
    assert "api_key" not in public


@pytest.mark.parametrize("domain", ["Harbor access", "Laboratory release"])
def test_safety_flags_include_refusal_fact_allegations_and_answered_negatives(domain):
    from evaluation.benchmark_reliability import factual_safety_flags
    refusal = {"id": domain, "answered": False, "judge_status": "completed", "faithfulness": .5, "passed": False}
    negative = {"id": domain + "-negative", "answered": True, "answerable": False,
        "judge_status": "completed", "faithfulness": 1, "passed": True}
    faithful_refusal = {"id": domain + "-safe", "answered": False, "judge_status": "completed",
        "faithfulness": 1, "passed": False}
    factual, safety = factual_safety_flags([refusal, negative, faithful_refusal])
    assert factual == [refusal] and safety == [refusal, negative]


@pytest.mark.parametrize("artifact", ["raw.json", "report-qualification-aggregate.json"])
def test_fresh_generation_refuses_existing_evidence_before_loading_cases(monkeypatch, tmp_path, artifact):
    import asyncio
    from evaluation import run_archetype_benchmark as runner
    existing = tmp_path / artifact
    original = b'{"immutable":true}'
    existing.write_bytes(original)
    monkeypatch.setattr(runner.sys, "argv", ["benchmark", "--split", "dev", "--run-id", "synthetic-new",
        "--output-raw", str(tmp_path / "raw.json"), "--output-report", str(tmp_path / "report.json")])
    monkeypatch.setattr(runner, "load_benchmark_cases", lambda **kwargs: pytest.fail("must reject before loading cases"))
    with pytest.raises(SystemExit) as error:
        asyncio.run(runner.main())
    assert error.value.code == 2 and existing.read_bytes() == original


@pytest.mark.parametrize("path", ["backend/evaluation/capture_runtime_manifest.py", "backend/scripts/migrate.py"])
def test_schema_capture_implementation_is_in_candidate_source_manifest(path):
    import hashlib
    from evaluation.benchmark_reliability import is_runtime_source_path
    from evaluation import run_archetype_benchmark as runner
    assert is_runtime_source_path(path)
    environment = runner.get_environment_metadata()
    content = (runner.BACKEND_DIR.parent / path).read_bytes()
    assert environment["source_file_hashes"][path] == hashlib.sha256(content).hexdigest()
    canonical = content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    assert environment["source_canonical_file_hashes"][path] == hashlib.sha256(canonical).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["Harbor", "Laboratory"])
@pytest.mark.parametrize("serving_error", [False, True])
async def test_real_measurement_entrypoint_emits_gate_compatible_source_free_aggregate(monkeypatch, tmp_path, capsys, domain, serving_error):
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock
    from evaluation import run_archetype_benchmark as runner
    from evaluation.plan5_qualification import _validate_report
    from evaluation.capture_runtime_manifest import qualification_capture

    private_text = "Private " + domain + " source evidence"
    cases = [{"id": domain + "-answer", "query": "Which rule applies?", "answerable": True, "archetype": "synthetic"},
             {"id": domain + "-negative", "query": "Is the absent rule present?", "answerable": False, "archetype": "negative_guardrail"}]
    dataset = tmp_path / "synthetic.json"
    dataset.write_text(json.dumps(cases), encoding="utf-8")
    env = runner.get_environment_metadata(dataset_path=dataset, org_id="synthetic-org", bot_id="synthetic-bot", answer_path="lean")
    runtime = {key: "d" * 64 for key in ("active_corpus_fingerprint", "deployed_schema_fingerprint",
        "runtime_model_digest", "runtime_fingerprint", "hardware_fingerprint")}
    runtime.update(organization_id="synthetic-org", bot_id="synthetic-bot", capture_failures=[],
                   captured_at=datetime.now(timezone.utc).isoformat())
    manifest_path, capture_path = tmp_path / "runtime.json", tmp_path / "before.json"
    manifest_path.write_text(json.dumps(runtime), encoding="utf-8")
    capture_path.write_text(json.dumps(qualification_capture(runtime, candidate_sha=env["git_commit"], run_id="synthetic-entry", position="before")), encoding="utf-8")
    monkeypatch.setattr(runner, "get_environment_metadata", lambda **kwargs: dict(env))
    monkeypatch.setattr(runner.sys, "argv", ["benchmark", "--split", "dev", "--dataset", str(dataset),
        "--org-id", "synthetic-org", "--bot-id", "synthetic-bot", "--answer-path", "lean", "--run-id", "synthetic-entry",
        "--runtime-manifest", str(manifest_path), "--runtime-capture", str(capture_path),
        "--output-raw", str(tmp_path / "raw.json"), "--output-report", str(tmp_path / "report.json")])
    monkeypatch.setattr(runner, "init_supabase", AsyncMock())
    monkeypatch.setattr(runner, "get_supabase", lambda: object())
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    async def generate(case, *args, **kwargs):
        positive = case["answerable"]
        result = {**case, "generated_answer": private_text if positive else "No supporting evidence",
            "raw_answer": private_text, "strategy": "lean_validated" if positive else "valid_refusal",
            "latency_sec": 1.0, "anchor_recall": 1.0, "acceptance_status": "pass" if positive else "refusal",
            "answer_path_actual": "lean", "retrieved_contexts": [private_text],
            "generation_trace": {"lean_generation_retry": {"reason": "lean_invalid_schema", "recovered": True}} if positive else {},
            "generation_provenance": {**kwargs["run_provenance"], "generated_at": datetime.now(timezone.utc).isoformat()}}
        if positive and serving_error:
            result.update(strategy="insufficient_evidence", rejection_reason="lean_invalid_schema",
                generated_answer="The generation failed.", generation_trace={
                    "lean_error": True, "lean_error_code": "lean_invalid_schema",
                    "lean_generation_retry": {"reason": "lean_invalid_schema", "recovered": False}})
        return result
    monkeypatch.setattr(runner, "run_bot_query", generate)
    monkeypatch.setattr(runner, "evaluate_with_gemini", lambda record, client, **kwargs: {
        "judge_status": "completed", "faithfulness": 1.0, "answer_relevance": 1.0, "passed": True,
        "judge_retry": {"attempts": 1, "recovered": 1, "reasons": {"http_429": 1}}})
    await runner.main()
    aggregate = json.loads((tmp_path / "report-qualification-aggregate.json").read_text(encoding="utf-8"))
    _validate_report(aggregate, "dev")
    assert aggregate["retries"]["scope"] == "per_case" and aggregate["retries"]["attempts"] == 1
    assert aggregate["judge_retries"]["attempts"] == 2 and not aggregate["judge_retries"]["included_in_serving_latency"]
    assert aggregate["metrics"]["latency_p95_sec"] == 1.0
    assert private_text not in json.dumps(aggregate) and "detailed_results" not in aggregate
    assert aggregate["completed_judgments"] == 2
    assert aggregate["unrecovered_system_errors"] == int(serving_error)
    console = capsys.readouterr().out
    if serving_error:
        assert "completed serving outcomes=1/2" in console
        assert "unrecovered serving errors=1" in console
        assert "completed judgments=2/2" in console
        assert "not all cases received completed judgments" not in console
