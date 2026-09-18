"""Validate H1.1 source truth, H1 immutability, bindings, and coverage before freeze."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.validate_heterogeneous_v1 import validate as validate_source_and_ingestion


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
H1_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
H11_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
H11_TRUTH = BACKEND / "evaluation" / "heterogeneous_v1_1" / "fixtures_truth.json"
H1_ACTIVATION = BACKEND / "artifacts" / "evaluation" / "heterogeneous" / "activation.json"
H11_ACTIVATION = BACKEND / "artifacts" / "evaluation" / "heterogeneous_h1_1" / "activation.json"
EXPECTED_H1_MANIFEST_SHA256 = "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929"
NEW_CASE_PREFIX = "H11-"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object JSON: {path}")
    return value


def _hash_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _hash_value(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def _norm(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"\s+", " ", text).strip().casefold()


def _source_text(doc: dict[str, Any], page: int) -> str:
    for item in doc.get("pages") or []:
        if int(item.get("page", -1)) == int(page):
            return "\n".join([str(item.get("heading") or ""), *(str(value) for value in item.get("truth_lines") or [])])
    return ""


def _alias_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["alias"]): item for item in manifest.get("corpus") or []}


def _truth_alias_map(truth: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["alias"]): item for item in truth.get("documents") or []}


def _case_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["case_id"]): item for item in payload.get("cases") or []}


def _immutable_case_rows(h1: dict[str, Any], h11: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    h11_cases = _case_map(h11)
    rows: list[dict[str, Any]] = []
    for original in h1.get("cases") or []:
        case_id = str(original["case_id"])
        observed = h11_cases.get(case_id)
        question_equal = bool(observed) and observed.get("query") == original.get("query")
        expectations_equal = bool(observed) and observed.get("expected_behavior") == original.get("expected_behavior")
        profile_equal = bool(observed) and observed.get("document_profile") == original.get("document_profile")
        bindings_equal = bool(observed) and (
            observed.get("document_ids") == original.get("document_ids")
            and (observed.get("metadata") or {}).get("live") == (original.get("metadata") or {}).get("live")
        )
        exact_equal = bool(observed) and observed == original
        rows.append({
            "case_id": case_id,
            "case_present": observed is not None,
            "question_equal": question_equal,
            "expectations_equal": expectations_equal,
            "profile_equal": profile_equal,
            "document_bindings_equal": bindings_equal,
            "exact_case_equal": exact_equal,
            "h1_case_hash": _hash_value(original),
            "h1_1_case_hash": _hash_value(observed) if observed is not None else None,
            "classification": "UNCHANGED" if exact_equal else "UNEXPECTED_DRIFT",
        })
    return rows, all(
        row["case_present"]
        and row["question_equal"]
        and row["expectations_equal"]
        and row["profile_equal"]
        and row["document_bindings_equal"]
        and row["exact_case_equal"]
        for row in rows
    )


def _new_expectation_checks(
    *,
    h11: dict[str, Any],
    truth: dict[str, Any],
    corpus: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    truth_docs = _truth_alias_map(truth)
    impossible: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for case in h11.get("cases") or []:
        if not str(case.get("case_id", "")).startswith(NEW_CASE_PREFIX):
            continue
        reasons: list[str] = []
        aliases = list((case.get("metadata") or {}).get("h1_1", {}).get("document_aliases") or [])
        if len(aliases) != len(set(aliases)):
            reasons.append("duplicate document alias in case binding")
        if len(case.get("document_ids") or []) != len(aliases):
            reasons.append("document id count does not match document alias count")
        expected = case.get("expected_behavior") or {}
        for target in expected.get("expected_evidence") or []:
            alias = next((name for name in aliases if corpus.get(name, {}).get("filename") == target.get("document_name")), None)
            if alias is None:
                reasons.append(f"expected evidence document is not bound by aliases: {target.get('document_name')}")
                continue
            doc = truth_docs.get(alias)
            if doc is None:
                reasons.append(f"missing truth document: {alias}")
                continue
            expected_pages = int(doc.get("expected_pages") or len(doc.get("pages") or []))
            for page in target.get("pages") or []:
                if not 1 <= int(page) <= expected_pages:
                    reasons.append(f"page {page} outside {alias} range")
                source = _source_text(doc, int(page))
                for fragment in target.get("text_fragments") or []:
                    if _norm(fragment) not in _norm(source):
                        reasons.append(f"source fragment missing: {alias} page {page}: {fragment}")
        if expected.get("expected_abstention") and (expected.get("expected_facts") or expected.get("expected_evidence")):
            reasons.append("abstention case contains positive facts/evidence")
        if case.get("operation") == "SECTION_LOOKUP" and not (expected.get("expected_structural_scope") or {}).get("pages"):
            reasons.append("locator case lacks structural page scope")
        if len(aliases) > 1:
            evidence_aliases = {
                next((name for name in aliases if corpus.get(name, {}).get("filename") == target.get("document_name")), None)
                for target in expected.get("expected_evidence") or []
            }
            evidence_aliases.discard(None)
            if not expected.get("expected_abstention") and not evidence_aliases:
                reasons.append("multi-document answerable case has no owned evidence")
        rows.append({
            "case_id": case.get("case_id"),
            "source_truth_present": not reasons,
            "impossible_reasons": reasons,
            "aliases": aliases,
            "expected_abstention": bool(expected.get("expected_abstention")),
        })
        if reasons:
            impossible.append({"kind": "h1_1_case_expectation", "case_id": case.get("case_id"), "reasons": reasons})
    return rows, impossible


def _coverage(h11: dict[str, Any]) -> dict[str, Any]:
    cases = h11.get("cases") or []
    def aliases(case: dict[str, Any]) -> set[str]:
        return set((case.get("metadata") or {}).get("h1_1", {}).get("document_aliases") or (case.get("metadata") or {}).get("h1", {}).get("document_aliases") or [])
    multi = [case for case in cases if len(aliases(case)) > 1]
    def primary_table_or_form(case: dict[str, Any]) -> bool:
        case_aliases = aliases(case)
        tags = set((case.get("metadata") or {}).get("h1_1", {}).get("tags") or (case.get("metadata") or {}).get("h1", {}).get("tags") or [])
        if case_aliases & {"multicolumn", "long_hierarchy"}:
            return False
        if "structured_records" in tags or (case.get("metadata") or {}).get("h1_1", {}).get("case_family") == "structured_multi_record":
            return False
        if "near_duplicate" in tags or "conflict" in tags:
            return False
        return bool(case_aliases & {"table_dominant", "form_records", "budget_status_table"})
    table = [case for case in cases if primary_table_or_form(case)]
    multicolumn = [case for case in cases if "multicolumn" in aliases(case)]
    long_doc = [case for case in cases if "long_hierarchy" in aliases(case) and "long_document" in set((case.get("document_profile") or {}).get("scale", []))]
    return {
        "documents": len(h11.get("corpus") or []),
        "cases": len(cases),
        "multi_document": len(multi),
        "table_form": len(table),
        "multicolumn": len(multicolumn),
        "long_document": len(long_doc),
        "targets": {
            "multi_document": {"target": 8, "met": len(multi) >= 8},
            "table_form": {"target": 8, "met": len(table) >= 8},
            "multicolumn": {"target": 4, "met": len(multicolumn) >= 4},
            "long_document": {"target": 6, "met": len(long_doc) >= 6},
        },
        "target_matrix_met": len(multi) >= 8 and len(table) >= 8 and len(multicolumn) >= 4 and len(long_doc) >= 6,
    }


def validate(*, manifest_path: Path, truth_path: Path, activation_path: Path, output_path: Path) -> dict[str, Any]:
    h1 = _read(H1_MANIFEST)
    h11 = _read(manifest_path)
    truth = _read(truth_path)
    activation = _read(activation_path)
    source_validation = validate_source_and_ingestion(
        manifest_path=manifest_path,
        truth_path=truth_path,
        activation_path=activation_path,
        output_path=output_path,
    )
    immutability_rows, original_unchanged = _immutable_case_rows(h1, h11)
    corpus = _alias_map(h11)
    new_case_rows, new_impossible = _new_expectation_checks(h11=h11, truth=truth, corpus=corpus)
    coverage = _coverage(h11)
    h1_case_ids = {str(item["case_id"]) for item in h1.get("cases") or []}
    h11_case_ids = [str(item["case_id"]) for item in h11.get("cases") or []]
    new_case_ids = [case_id for case_id in h11_case_ids if case_id not in h1_case_ids]
    activation_docs = activation.get("documents") or {}
    binding_failures = []
    for alias, item in corpus.items():
        if alias not in activation_docs:
            binding_failures.append(f"missing activation binding: {alias}")
            continue
        activated = activation_docs[alias]
        if item.get("document_id") != activated.get("document_id"):
            binding_failures.append(f"manifest/activation document mismatch: {alias}")
        if item.get("lane") == "controlled" and activated.get("status") not in {"ready", None}:
            binding_failures.append(f"controlled document not ready: {alias}")
    new_doc = next((item for item in truth.get("documents", []) if item.get("alias") == "budget_status_table"), None)
    new_doc_profile_ok = bool(new_doc and new_doc.get("expected_pages") == 2 and len(new_doc.get("observed_source_pages") or []) == 2 and all(not page.get("image_only") for page in new_doc.get("observed_source_pages") or []))
    gold_leakage = not (
        bool(truth.get("production_output_used_for_labels"))
        or not bool(truth.get("labels_are_source_derived"))
        or bool(h11.get("production_output_used_for_labels"))
        or not bool(h11.get("labels_are_source_derived"))
        or any("actual_run" in case or "raw_model" in json.dumps(case, ensure_ascii=False) for case in h11.get("cases") or [] if str(case.get("case_id", "")).startswith(NEW_CASE_PREFIX))
    )
    impossible = list(source_validation.get("impossible_expectations") or []) + new_impossible + binding_failures
    checks = {
        "h1_manifest_sha256": _hash_bytes(H1_MANIFEST),
        "manifest_sha256_before_freeze": source_validation.get("checks", {}).get("manifest_sha256_before_freeze"),
        "h1_manifest_immutable": _hash_bytes(H1_MANIFEST) == EXPECTED_H1_MANIFEST_SHA256,
        "h1_version_unchanged": h1.get("version") == "heterogeneous-1.0",
        "h1_case_count": len(h1.get("cases") or []),
        "h1_1_version": h11.get("version"),
        "h1_1_manifest_unfrozen_at_validation": h11.get("frozen_before_scored_run") is False,
        "original_case_immutability": original_unchanged,
        "original_case_count": len(h1_case_ids),
        "h1_1_case_count": len(h11_case_ids),
        "new_case_count": len(new_case_ids),
        "new_case_ids_unique": len(new_case_ids) == len(set(new_case_ids)),
        "case_ids_unique": len(h11_case_ids) == len(set(h11_case_ids)),
        "new_document_count": len([item for item in h11.get("corpus", []) if item.get("alias") not in _alias_map(h1)]),
        "new_document_profile_genuine": new_doc_profile_ok,
        "coverage": coverage,
        "h1_1_activation_binding": not binding_failures,
        "gold_label_leakage_detected": not gold_leakage,
        "source_truth_case_checks": new_case_rows,
        "original_case_matrix": immutability_rows,
        "source_validation_passed": bool(source_validation.get("passed")),
        "canonical_fragment_loss_count": source_validation.get("canonical_fragment_loss_count", 0),
    }
    passed = (
        not impossible
        and checks["h1_manifest_immutable"]
        and checks["h1_version_unchanged"]
        and checks["h1_1_version"] == "heterogeneous-1.1"
        and checks["h1_1_manifest_unfrozen_at_validation"]
        and checks["original_case_immutability"]
        and checks["new_case_count"] == 11
        and checks["new_case_ids_unique"]
        and checks["case_ids_unique"]
        and checks["new_document_count"] == 1
        and checks["new_document_profile_genuine"]
        and checks["coverage"]["target_matrix_met"]
        and checks["h1_1_activation_binding"]
        and gold_leakage
        and checks["source_validation_passed"]
    )
    report = {
        "schema_version": "heterogeneous-fixture-validation-1.1",
        "dataset_version": "heterogeneous-1.1",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "impossible_expectation_count": len(impossible),
        "impossible_expectations": impossible,
        "canonical_fragment_loss_count": source_validation.get("canonical_fragment_loss_count", 0),
        "checks": checks,
        "manifest_path": str(manifest_path.resolve()),
        "truth_path": str(truth_path.resolve()),
        "activation_path": str(activation_path.resolve()),
        "h1_manifest_path": str(H1_MANIFEST.resolve()),
        "h1_manifest_sha256_expected": EXPECTED_H1_MANIFEST_SHA256,
        "freeze_action": "freeze only after this report is passed; no H1.1 scored run is permitted until smoke stability gate passes",
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "impossible_expectation_count": len(impossible), "new_case_count": len(new_case_ids), "coverage": coverage, "output": str(output_path.resolve())}, ensure_ascii=False))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=H11_MANIFEST)
    parser.add_argument("--truth", type=Path, default=H11_TRUTH)
    parser.add_argument("--activation", type=Path, default=H11_ACTIVATION)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = validate(manifest_path=args.manifest, truth_path=args.truth, activation_path=args.activation, output_path=args.output)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
