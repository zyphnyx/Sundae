"""Offline H1.1 superset, coverage, freeze, and no-leakage contract tests."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import fitz

from evaluation.datasets.loader import load_case_bundle


BACKEND = Path(__file__).resolve().parents[1]
H1 = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
H11 = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
TRUTH = BACKEND / "evaluation" / "heterogeneous_v1_1" / "fixtures_truth.json"
VALIDATION = BACKEND / "artifacts" / "evaluation" / "heterogeneous_h1_1" / "heterogeneous-fixture-validation-20260817T131642Z-h1-1.json"
H1_SHA256 = "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _value_hash(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def test_h11_is_frozen_superset_and_h1_cases_are_exactly_unchanged() -> None:
    h1 = _read(H1)
    h11 = _read(H11)
    assert _sha256(H1) == H1_SHA256
    assert h11["version"] == "heterogeneous-1.1"
    assert h11["frozen_before_scored_run"] is True
    assert len(h1["cases"]) == 52
    assert len(h11["cases"]) == 63
    h11_cases = {item["case_id"]: item for item in h11["cases"]}
    for original in h1["cases"]:
        assert h11_cases[original["case_id"]] == original
    assert len(set(h11_cases)) == 63
    assert sum(item["case_id"].startswith("H11-") for item in h11["cases"]) == 11
    expectation_payload = [
        {
            "case_id": item.get("case_id"),
            "query": item.get("query"),
            "expected_behavior": item.get("expected_behavior"),
            "document_profile": item.get("document_profile"),
            "document_ids": item.get("document_ids"),
            "metadata_live": (item.get("metadata") or {}).get("live"),
        }
        for item in h11["cases"]
    ]
    assert _value_hash(expectation_payload) == h11["pre_freeze_expectation_payload_sha256"]


def test_h11_coverage_targets_and_required_intersections_are_met() -> None:
    h11 = _read(H11)
    cases = h11["cases"]

    def aliases(item: dict) -> set[str]:
        return set(item["metadata"].get("h1_1", item["metadata"].get("h1", {})).get("document_aliases", []))

    def primary_table_or_form(item: dict) -> bool:
        item_aliases = aliases(item)
        metadata = item["metadata"].get("h1_1", item["metadata"].get("h1", {}))
        tags = set(metadata.get("tags", []))
        return bool(item_aliases & {"table_dominant", "form_records", "budget_status_table"}) and not (
            item_aliases & {"multicolumn", "long_hierarchy"}
            or "structured_records" in tags
            or metadata.get("case_family") == "structured_multi_record"
            or tags & {"near_duplicate", "conflict"}
        )

    assert sum(len(aliases(item)) > 1 for item in cases) == 8
    assert sum(primary_table_or_form(item) for item in cases) == 8
    assert sum("multicolumn" in aliases(item) for item in cases) == 4
    assert sum("long_hierarchy" in aliases(item) and "long_document" in item["document_profile"]["scale"] for item in cases) == 6
    new_ids = {item["case_id"] for item in cases if item["case_id"].startswith("H11-")}
    assert {"H11-MD-001", "H11-MD-002", "H11-MD-003", "H11-MD-004", "H11-MD-005"} <= new_ids
    assert {"H11-TBL-001", "H11-TBL-002", "H11-TBL-003"} <= new_ids
    assert {"H11-LONG-001", "H11-LONG-002", "H11-LONG-003"} <= new_ids


def test_h11_fixture_validation_passes_without_gold_leakage() -> None:
    validation = _read(VALIDATION)
    truth = _read(TRUTH)
    h11 = _read(H11)
    assert validation["passed"] is True
    assert validation["impossible_expectation_count"] == 0
    assert validation["checks"]["original_case_immutability"] is True
    assert validation["checks"]["coverage"]["target_matrix_met"] is True
    assert truth["labels_are_source_derived"] is True
    assert truth["production_output_used_for_labels"] is False
    assert h11["labels_are_source_derived"] is True
    assert h11["production_output_used_for_labels"] is False
    assert h11["thresholds"]["external_evaluation_count"] == 0
    assert all("external_evaluator" not in item.get("metadata", {}) for item in h11["cases"])


def test_h11_budget_fixture_is_native_and_row_collision_is_source_defined() -> None:
    truth = _read(TRUTH)
    document = next(item for item in truth["documents"] if item["alias"] == "budget_status_table")
    path = BACKEND.parent / document["source_path"]
    with fitz.open(path) as pdf:
        assert pdf.page_count == 2
        text = "\n".join(page.get_text("text") for page in pdf)
    assert "Atlas | 500 | Approved | Finance" in text
    assert "Beacon | 500 | Pending | Operations" in text
    assert document["observed_source_pages"][0]["image_only"] is False


def test_h11_loader_exposes_all_live_bindings() -> None:
    bundles = load_case_bundle(H11)
    assert len(bundles) == 63
    for bundle in bundles:
        live = bundle.case.metadata["live"]
        assert live["document_id"]
        assert live["bot_id"]
        assert int(live["page"]) >= 1
