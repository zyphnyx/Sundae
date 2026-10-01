"""Offline contracts for benchmark inputs, disclosure, and artifact safety."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.benchmark_reliability import (
    display_path,
    load_benchmark_cases,
    resolve_dataset_path,
    safe_setting,
    validate_dataset_for_split,
    validate_output_paths,
    report_case_details,
)


def test_development_default_ignores_configured_holdout_path(tmp_path: Path):
    dev_dataset = tmp_path / "development.json"
    configured_holdout = tmp_path / "private-holdout.json"

    resolved = resolve_dataset_path(
        split="dev",
        requested_path=None,
        dev_dataset_path=dev_dataset,
        configured_holdout_path=configured_holdout,
    )

    assert resolved == dev_dataset


def test_holdout_dataset_must_be_explicit_even_when_environment_is_configured(tmp_path: Path):
    with pytest.raises(ValueError, match="explicit --dataset"):
        resolve_dataset_path(
            split="holdout",
            requested_path=None,
            dev_dataset_path=tmp_path / "development.json",
            configured_holdout_path=tmp_path / "private-holdout.json",
        )


def test_development_explicit_dataset_cannot_select_configured_holdout_path(
    tmp_path: Path,
):
    private_path = tmp_path / "curator" / "secret-holdout.json"

    with pytest.raises(ValueError) as exc_info:
        resolve_dataset_path(
            split="dev",
            requested_path=private_path,
            dev_dataset_path=tmp_path / "development.json",
            configured_holdout_path=private_path,
        )

    assert "configured holdout" in str(exc_info.value)
    assert str(private_path) not in str(exc_info.value)


def test_development_dataset_cannot_copy_configured_holdout_fingerprint(
    tmp_path: Path,
):
    dev_dataset = tmp_path / "development.json"
    private_path = tmp_path / "curator" / "secret-holdout.json"
    copied_path = tmp_path / "renamed-development.json"
    dev_dataset.write_text('[{"id": "development-anchor"}]', encoding="utf-8")
    private_path.parent.mkdir()
    private_path.write_text('[{"id": "private-anchor"}]', encoding="utf-8")
    copied_path.write_bytes(private_path.read_bytes())

    with pytest.raises(ValueError) as exc_info:
        validate_dataset_for_split(
            "dev",
            copied_path,
            dev_dataset,
            configured_holdout_path=private_path,
        )

    assert "configured holdout fingerprint" in str(exc_info.value)
    assert str(private_path) not in str(exc_info.value)
    assert str(copied_path) not in str(exc_info.value)


def test_holdout_rejects_development_path_and_matching_fingerprint(tmp_path: Path):
    dev_dataset = tmp_path / "development.json"
    copied_dataset = tmp_path / "renamed-holdout.json"
    dev_dataset.write_text('[{"id": "development-anchor"}]', encoding="utf-8")
    copied_dataset.write_bytes(dev_dataset.read_bytes())

    with pytest.raises(ValueError, match="development dataset"):
        validate_dataset_for_split("holdout", dev_dataset, dev_dataset)
    with pytest.raises(ValueError, match="development dataset fingerprint"):
        validate_dataset_for_split("holdout", copied_dataset, dev_dataset)


def test_invalid_output_is_rejected_before_dataset_text_is_loaded(tmp_path: Path, monkeypatch):
    repository = tmp_path / "repo"
    repository.mkdir()
    dataset = tmp_path / "private-holdout.json"
    dataset.write_text('[{"id": "secret-case"}]', encoding="utf-8")
    raw_path = repository / "raw.json"
    report_path = repository / "report.json"
    reads = []
    original_read_text = Path.read_text
    original_read_bytes = Path.read_bytes

    def tracked_read_text(path: Path, *args, **kwargs):
        reads.append(("text", path))
        return original_read_text(path, *args, **kwargs)

    def tracked_read_bytes(path: Path, *args, **kwargs):
        reads.append(("bytes", path))
        return original_read_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", tracked_read_text)
    monkeypatch.setattr(Path, "read_bytes", tracked_read_bytes)

    with pytest.raises(ValueError, match="outside the repository"):
        load_benchmark_cases(
            split="holdout",
            dataset_path=dataset,
            dev_dataset_path=repository / "development.json",
            configured_holdout_path=dataset,
            repository_root=repository,
            raw_path=raw_path,
            report_path=report_path,
            raw_path_was_explicit=True,
            judge_only=False,
        )

    assert reads == []


def test_runner_forwards_configured_holdout_to_input_validation():
    runner_path = Path(__file__).with_name("run_archetype_benchmark.py")
    tree = ast.parse(runner_path.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "load_benchmark_cases"
    ]

    assert len(calls) == 1
    configured_keyword = next(
        keyword
        for keyword in calls[0].keywords
        if keyword.arg == "configured_holdout_path"
    )
    assert isinstance(configured_keyword.value, ast.Name)
    assert configured_keyword.value.id == "configured_holdout_path"


def test_holdout_path_display_and_errors_do_not_disclose_private_paths(tmp_path: Path):
    private_path = tmp_path / "curator" / "secret-holdout.json"
    assert display_path("holdout", private_path, "dataset") == "[private dataset]"
    assert str(private_path) not in display_path("holdout", private_path, "dataset")
    assert display_path("dev", private_path, "dataset") == str(private_path)

    private_path.parent.mkdir()
    private_path.write_text("[]", encoding="utf-8")
    report_path = tmp_path / "public-report.json"
    with pytest.raises(ValueError) as exc_info:
        validate_output_paths(
            split="holdout",
            repository_root=tmp_path / "repository",
            raw_path=private_path,
            report_path=report_path,
            raw_path_was_explicit=True,
            judge_only=False,
        )
    assert str(private_path) not in str(exc_info.value)


@pytest.mark.parametrize(
    "attribute,default",
    [
        ("rag_lean_top_k", 5),
        ("rag_lean_min_rerank_score", 0.0),
        ("rag_lean_semantic_review", True),
    ],
)
def test_transitioning_provenance_settings_have_stable_defaults(attribute: str, default):
    assert safe_setting(SimpleNamespace(), attribute, default) == default
    assert safe_setting(SimpleNamespace(**{attribute: None}), attribute, default) is None


def test_environment_provenance_includes_transitioning_lean_settings(tmp_path: Path, monkeypatch):
    from evaluation import run_archetype_benchmark as runner

    legacy_settings = SimpleNamespace(
        llm_model="generator",
        query_transform_model=None,
        embedding_model="embedding",
        reranker_model="reranker",
        ollama_num_ctx=4096,
        rag_retrieval_rollout_mode="legacy",
        rag_retrieval_rollout_percent=0,
        rag_retrieval_score_threshold=0.0,
        rag_context_max_chars=12000,
        retrieval_child_pool_multiplier=3,
        retrieval_children_per_parent=2,
        rag_lean_max_claims=8,
        rag_lean_output_tokens=512,
        rag_answer_path="legacy",
        rag_answer_lean_percent=0,
    )
    dataset = tmp_path / "development.json"
    dataset.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(runner, "get_settings", lambda: legacy_settings)
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(OSError()))

    settings = runner.get_environment_metadata(dataset_path=dataset)["settings"]

    assert settings["rag_lean_top_k"] == 5
    assert settings["rag_lean_min_rerank_score"] == 0.0
    assert settings["rag_lean_semantic_review"] is True


def test_gitignore_covers_local_eval_environment_and_raw_artifacts():
    repository = Path(__file__).resolve().parents[2]
    entries = set((repository / ".gitignore").read_text(encoding="utf-8").splitlines())

    assert "backend/venv-lock/" in entries
    assert "scratch/rag-audit/" in entries
    assert "backend/evaluation/*raw*.json" in entries
    assert "backend/evaluation/benchmark_baseline_results.json" in entries


def test_committable_development_report_excludes_raw_case_text():
    rows = [{"id": "synthetic-case", "latency_sec": 1.2, "judge_status": "completed",
             "question": "Private question", "answer": "Raw answer", "contexts": ["Raw evidence"],
             "reference_answer": "Expected facts", "judge_explanation": "quotes private text"}]
    assert report_case_details("dev", rows) == [{"id": "synthetic-case", "latency_sec": 1.2,
                                                "judge_status": "completed"}]
