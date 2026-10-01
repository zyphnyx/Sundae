"""Focused offline tests for benchmark disclosure and scoring contracts."""

import ast
from pathlib import Path

import pytest

from evaluation.benchmark_reliability import (
    answer_paths_from_trace,
    build_run_provenance,
    judged_quality_outcome,
    new_run_id,
    numeric_support_diagnostics,
    public_provenance,
    quality_rate,
    report_case_details,
    unsupported_numbers,
    validate_output_paths,
    validate_resume_compatibility,
    validate_raw_split,
)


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
