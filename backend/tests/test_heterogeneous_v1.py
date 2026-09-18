"""Offline contract tests for the H1 corpus and frozen manifest."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from evaluation.datasets.loader import load_case_bundle
from evaluation.semantics import EVALUATION_SEMANTICS_VERSION


BACKEND = Path(__file__).resolve().parents[1]
PACKAGE = BACKEND / "evaluation" / "heterogeneous_v1"
TRUTH = PACKAGE / "fixtures_truth.json"
INVENTORY = PACKAGE / "corpus_inventory.json"
MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"


def test_h1_fixture_inventory_has_required_heterogeneous_profiles() -> None:
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    documents = {item["alias"]: item for item in inventory["documents"]}
    assert len(documents) == 18
    assert sum(item["lane"] == "controlled" for item in documents.values()) == 14
    assert sum(item["lane"] == "real_existing_local" for item in documents.values()) == 4
    assert all(item["expected_pages"] >= 2 for item in documents.values() if item["lane"] == "controlled")
    assert {item["alias"] for item in documents.values() if any(page["image_only"] for page in item["observed_source_pages"])} >= {
        "scanned_th",
        "scanned_en",
        "mixed_native_scanned",
        "degraded",
    }
    mixed = documents["mixed_native_scanned"]["observed_source_pages"]
    assert sum(page["native_text_char_count"] > 0 for page in mixed) == 2
    assert sum(page["image_only"] for page in mixed) == 2
    assert documents["long_hierarchy"]["expected_pages"] == 20


def test_h1_truth_distribution_is_source_defined() -> None:
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    assert truth["labels_are_source_derived"] is True
    assert truth["production_output_used_for_labels"] is False
    cases = truth["cases"]
    assert len(cases) == 52
    assert Counter(item["family"] for item in cases) >= Counter({
        "direct_fact": 12,
        "comparison": 8,
        "structured_multi_record": 8,
        "summary_explain": 6,
        "section_locator": 6,
        "unanswerable": 8,
    })
    assert Counter(item["language"] for item in cases) >= Counter({"th": 20, "en": 10, "mixed": 8})
    assert sum(bool(item["adversarial"]) for item in cases) >= 10
    for case in cases:
        if case["expected_abstention"]:
            assert not case["expected_facts"]
            assert not case["expected_evidence"]


def test_frozen_manifest_uses_current_evaluator_contract() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["version"] == "heterogeneous-1.0"
    assert manifest["frozen_before_scored_run"] is True
    assert len(manifest["corpus"]) == 18
    assert len(manifest["cases"]) == 52
    bundles = load_case_bundle(MANIFEST)
    assert len(bundles) == 52
    assert EVALUATION_SEMANTICS_VERSION == "2.1"
    for bundle in bundles:
        case = bundle.case
        live = case.metadata["live"]
        assert live["document_id"]
        assert live["bot_id"]
        assert int(live["page"]) >= 1
        assert case.metadata["h1"]["gold_label_leakage_guard"]


def test_h1_manifest_has_no_external_evaluator_contract() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["thresholds"]["external_evaluation_count"] == 0
    for item in manifest["cases"]:
        assert "external_evaluator" not in item.get("metadata", {})
        assert "judge" not in item.get("metadata", {})

