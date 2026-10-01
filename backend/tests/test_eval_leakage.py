# -*- coding: utf-8 -*-
"""Offline contracts for the production evaluation-leakage scanner."""

import json
from pathlib import Path

import pytest
from scripts import check_eval_leakage as leakage

from scripts.check_eval_leakage import LeakageScanError, find_leakages, load_banned_phrases


# Fixture-specific production branches have been removed. New findings must
# receive an explicit code review rather than inheriting a broad exemption.
REVIEWED_BASELINE: set[tuple[str, str]] = set()


def test_no_new_eval_leakage_in_production_code():
    backend_dir = Path(__file__).resolve().parent.parent
    banned, _denylist, _allowlist = load_banned_phrases(backend_dir / "evaluation")
    findings = find_leakages(backend_dir / "app", banned)
    unexpected = [
        finding
        for finding in findings
        if (finding["file"], finding["banned_phrase"]) not in REVIEWED_BASELINE
    ]
    assert not unexpected, "New evaluation leakage:\n" + "\n".join(
        f"{item['file']}:{item['line']} -> {item['banned_phrase']}" for item in unexpected
    )


def test_explicit_denylist_is_detected(tmp_path: Path):
    eval_dir = tmp_path / "evaluation"
    app_dir = tmp_path / "app"
    eval_dir.mkdir()
    app_dir.mkdir()
    (eval_dir / "leakage_denylist.txt").write_text("unique benchmark answer\n", encoding="utf-8")
    (app_dir / "service.py").write_text('VALUE = "unique benchmark answer"\n', encoding="utf-8")

    banned, _denylist, _allowlist = load_banned_phrases(eval_dir)

    assert find_leakages(app_dir, banned)[0]["banned_phrase"] == "unique benchmark answer"


def test_allowlist_cannot_exempt_an_explicit_denylist_phrase(tmp_path: Path):
    (tmp_path / "leakage_denylist.txt").write_text("unique benchmark answer\n", encoding="utf-8")
    (tmp_path / "leakage_allowlist.txt").write_text("unique benchmark answer\n", encoding="utf-8")
    banned, _, _ = load_banned_phrases(tmp_path)
    assert "unique benchmark answer" in banned


def test_allowlist_entries_require_reasons_and_cannot_overlap(tmp_path: Path):
    (tmp_path / "leakage_allowlist.txt").write_text("generic label\n", encoding="utf-8")
    with pytest.raises(LeakageScanError, match="explanation"):
        leakage.validate_leakage_policy(tmp_path)
    (tmp_path / "leakage_allowlist.txt").write_text("generic label # common UI term\n", encoding="utf-8")
    (tmp_path / "leakage_denylist.txt").write_text("generic label\n", encoding="utf-8")
    with pytest.raises(LeakageScanError, match="denylist"):
        leakage.validate_leakage_policy(tmp_path)


def test_repository_allowlist_is_documented_and_disjoint():
    leakage.validate_leakage_policy(Path(__file__).resolve().parents[1] / "evaluation")


def test_scanner_never_opens_holdout_case_text(tmp_path, monkeypatch):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    private = datasets / "holdout_cases.json"
    private.write_text("invalid private JSON", encoding="utf-8")
    configured = datasets / "private_cases.json"
    configured.write_text("invalid configured private JSON", encoding="utf-8")
    monkeypatch.setenv("SUNDAE_HOLDOUT_PATH", str(configured))
    assert load_banned_phrases(tmp_path)[0] == set()


def test_generic_ground_truth_prose_is_not_automatically_banned(tmp_path: Path):
    eval_dir = tmp_path / "evaluation"
    dataset_dir = eval_dir / "datasets"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "cases.json").write_text(
        json.dumps(
            [
                {
                    "id": "case-1",
                    "ground_truth_answer": "พบข้อมูลในเอกสารและมีการระบุอย่างชัดเจน",
                    "key_factual_anchors": [],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    banned, _denylist, _allowlist = load_banned_phrases(eval_dir)

    assert banned == set()


def test_malformed_dataset_fails_closed(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    (dataset_dir / "broken.json").write_text("{", encoding="utf-8")

    with pytest.raises(LeakageScanError, match="could not parse evaluation dataset"):
        load_banned_phrases(tmp_path)


def test_malformed_python_fails_closed(tmp_path: Path):
    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")

    with pytest.raises(LeakageScanError, match="could not parse production source"):
        find_leakages(tmp_path, {"benchmark phrase"})


@pytest.mark.parametrize("statement", [
    "import evaluation.dataset", "from backend.evaluation import answers", "from tests.fixtures import cases",
])
def test_production_cannot_import_evaluation_or_tests(tmp_path: Path, statement: str):
    (tmp_path / "service.py").write_text(statement + "\n", encoding="utf-8")
    assert find_leakages(tmp_path, set())[0]["banned_phrase"] == "production imports evaluation/test code"
