"""Run the H1 fixture sanity gate before manifest freeze.

The gate is source/truth driven.  It checks that expectations are physically
possible in the PDFs and that the activated documents are ready and bound to
the isolated bot.  It records, but does not rewrite, source-quality loss when
an OCR/degraded canonical chunk does not preserve an exact fragment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz
import httpx

from app.core.config import get_settings


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
PACKAGE = BACKEND / "evaluation" / "heterogeneous_v1"
DEFAULT_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
DEFAULT_TRUTH = PACKAGE / "fixtures_truth.json"
DEFAULT_ACTIVATION = BACKEND / "artifacts" / "evaluation" / "heterogeneous" / "activation.json"


def _norm(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", value or "")
    return re.sub(r"\s+", " ", text).strip().casefold()


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_text(item: dict[str, Any], page_number: int) -> str:
    pages = item.get("pages") or []
    for page in pages:
        if page.get("page") == page_number:
            return "\n".join([page.get("heading") or "", *(page.get("truth_lines") or [])])
    path = WORKSPACE / str(item.get("source_path") or "")
    if path.is_file():
        try:
            with fitz.open(path) as pdf:
                if 1 <= page_number <= pdf.page_count:
                    text = pdf.load_page(page_number - 1).get_text("text")
                    if text.strip():
                        return text
        except (OSError, RuntimeError):
            pass
    quality_aliases = {
        "real_employee": "employee",
        "real_finance": "finance",
        "real_security": "security",
        "real_product": "product",
    }
    ground_truth_alias = quality_aliases.get(str(item.get("alias")), str(item.get("alias")))
    for ground_truth in (
        path.parent.parent / "ground_truth" / f"{ground_truth_alias}.txt",
        path.parent / "ground_truth" / f"{ground_truth_alias}.txt",
    ):
        if ground_truth.is_file():
            return ground_truth.read_text(encoding="utf-8")
    return ""


def _canonical_fragments(canonical: dict[str, list[dict[str, Any]]], document_id: str, page: int) -> str:
    values: list[str] = []
    for row in canonical.get(document_id, []):
        start = row.get("page_start")
        end = row.get("page_end") or start
        if start is None or end is None:
            continue
        try:
            if int(start) <= page <= int(end):
                values.append(str(row.get("text") or ""))
        except (TypeError, ValueError):
            continue
    return "\n".join(values)


def _rest_rows(settings: Any, *, document_id: str, ingestion_run_id: str | None) -> list[dict[str, Any]]:
    headers = {"apikey": settings.supabase_service_role_key, "Authorization": f"Bearer {settings.supabase_service_role_key}"}
    params: dict[str, str] = {
        "select": "id,document_id,ingestion_run_id,page_start,page_end,text,chunk_index",
        "document_id": f"eq.{document_id}",
        "order": "chunk_index",
        "limit": "10000",
    }
    if ingestion_run_id:
        params["ingestion_run_id"] = f"eq.{ingestion_run_id}"
    response = httpx.get(f"{settings.supabase_url.rstrip('/')}/rest/v1/document_parent_chunks", headers=headers, params=params, timeout=60)
    if response.is_error:
        raise RuntimeError(f"canonical parent query failed for {document_id}: {response.status_code} {response.text[-1000:]}")
    payload = response.json()
    return payload if isinstance(payload, list) else []


def validate(*, manifest_path: Path, truth_path: Path, activation_path: Path, output_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    activation = json.loads(activation_path.read_text(encoding="utf-8"))
    truth_docs = {item["alias"]: item for item in truth["documents"]}
    activated_docs = activation["documents"]
    manifest_docs = {item["alias"]: item for item in manifest["corpus"]}
    impossible: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}

    controlled_source_checks: list[dict[str, Any]] = []
    for alias, item in truth_docs.items():
        if item["lane"] != "controlled":
            continue
        path = WORKSPACE / item["source_path"]
        source_pages = item.get("observed_source_pages") or []
        expected_pages = int(item.get("expected_pages") or 0)
        page_count_ok = path.is_file() and len(source_pages) == expected_pages
        image_only_expected = {
            int(page["page"])
            for page in item.get("pages", [])
            if page.get("source") in {"scanned", "degraded_scanned"}
        }
        image_only_observed = {
            int(page["page"])
            for page in source_pages
            if page.get("image_only") is True
        }
        source_ok = image_only_expected == image_only_observed
        controlled_source_checks.append({
            "alias": alias,
            "path": str(path.resolve()),
            "exists": path.is_file(),
            "sha256": item.get("sha256"),
            "actual_sha256": _hash(path) if path.is_file() else None,
            "page_count_ok": page_count_ok,
            "expected_image_only_pages": sorted(image_only_expected),
            "observed_image_only_pages": sorted(image_only_observed),
            "image_only_contract_ok": source_ok,
        })
        if not page_count_ok or not source_ok or not path.is_file():
            impossible.append({"kind": "fixture_source_profile", "alias": alias, "reason": "page count or native/image-only profile mismatch"})

    settings = get_settings()
    canonical_by_doc: dict[str, list[dict[str, Any]]] = {}
    document_binding_checks: list[dict[str, Any]] = []
    for alias, activation_item in activated_docs.items():
        document_id = str(activation_item.get("document_id") or "")
        run_id = activation_item.get("active_ingestion_run_id")
        if not document_id:
            impossible.append({"kind": "document_binding", "alias": alias, "reason": "missing document id"})
            continue
        rows = _rest_rows(settings, document_id=document_id, ingestion_run_id=run_id)
        canonical_by_doc[document_id] = rows
        document_binding_checks.append({
            "alias": alias,
            "document_id": document_id,
            "bot_id": activation_item.get("bot_id"),
            "status": activation_item.get("status"),
            "page_count": activation_item.get("page_count"),
            "active_ingestion_run_id": run_id,
            "parent_chunk_count": len(rows),
            "canonical_available": bool(rows),
        })
        if alias.startswith("real_"):
            continue
        if activation_item.get("status") != "ready" or not rows:
            impossible.append({"kind": "canonical_ingestion", "alias": alias, "reason": "controlled document is not ready or has no canonical parent chunks"})

    case_checks: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {}
    language_counts: dict[str, int] = {}
    adversarial_count = 0
    for raw in truth["cases"]:
        family_counts[raw["family"]] = family_counts.get(raw["family"], 0) + 1
        language_counts[raw["language"]] = language_counts.get(raw["language"], 0) + 1
        adversarial_count += int(bool(raw.get("adversarial")))
        case_impossible: list[str] = []
        canonical_status: list[dict[str, Any]] = []
        for target in raw.get("expected_evidence") or []:
            alias = target["document_alias"]
            item = truth_docs.get(alias)
            if item is None:
                case_impossible.append(f"unknown document alias {alias}")
                continue
            pages = target.get("pages") or []
            expected_pages = item.get("expected_pages")
            for page in pages:
                if expected_pages is not None and not 1 <= int(page) <= int(expected_pages):
                    case_impossible.append(f"page {page} outside {alias} page range")
                source = _source_text(item, int(page))
                for fragment in target.get("text_fragments") or []:
                    if _norm(fragment) not in _norm(source):
                        case_impossible.append(f"source fragment missing for {alias} page {page}: {fragment}")
                doc_id = str(activated_docs.get(alias, {}).get("document_id") or "")
                canonical_text = _canonical_fragments(canonical_by_doc, doc_id, int(page))
                exact_fragments = [fragment for fragment in target.get("text_fragments") or [] if _norm(fragment) in _norm(canonical_text)]
                canonical_status.append({
                    "alias": alias,
                    "page": page,
                    "parent_chunk_present": bool(canonical_text),
                    "exact_fragments_observed": exact_fragments,
                    "expected_fragment_count": len(target.get("text_fragments") or []),
                    "source_quality_observation": "canonical_fragment_loss" if len(exact_fragments) < len(target.get("text_fragments") or []) else "canonical_fragment_observed",
                })
        if raw.get("expected_abstention"):
            if raw.get("expected_facts") or raw.get("expected_evidence"):
                case_impossible.append("abstention case has positive answer evidence/facts")
        if raw.get("structural"):
            structural_pages = raw["structural"].get("pages") or []
            if not structural_pages:
                case_impossible.append("structural case has no expected page")
        if case_impossible:
            impossible.append({"kind": "case_expectation", "case_id": raw["id"], "reasons": case_impossible})
        case_checks.append({
            "case_id": raw["id"],
            "family": raw["family"],
            "language": raw["language"],
            "adversarial": bool(raw.get("adversarial")),
            "source_truth_possible": not case_impossible,
            "canonical_status": canonical_status,
        })

    target_checks = {
        "document_count": len(truth["documents"]) >= 12,
        "case_count": len(truth["cases"]) >= 48,
        "direct_fact": family_counts.get("direct_fact", 0) >= 12,
        "comparison": family_counts.get("comparison", 0) >= 8,
        "structured_multi_record": family_counts.get("structured_multi_record", 0) >= 8,
        "summary_explain": family_counts.get("summary_explain", 0) >= 6,
        "section_locator": family_counts.get("section_locator", 0) >= 6,
        "unanswerable": family_counts.get("unanswerable", 0) >= 8,
        "thai": language_counts.get("th", 0) >= 20,
        "english": language_counts.get("en", 0) >= 10,
        "mixed": language_counts.get("mixed", 0) >= 8,
        "adversarial": adversarial_count >= 10,
        "controlled_lane": len([item for item in truth["documents"] if item["lane"] == "controlled"]) / len(truth["documents"]) >= 0.70,
        "real_lane": len([item for item in truth["documents"] if item["lane"] == "real_existing_local"]) / len(truth["documents"]) <= 0.30,
    }
    checks["controlled_source_profiles"] = controlled_source_checks
    checks["document_bindings"] = document_binding_checks
    checks["target_checks"] = target_checks
    checks["family_counts"] = family_counts
    checks["language_counts"] = language_counts
    checks["adversarial_count"] = adversarial_count
    checks["case_checks"] = case_checks
    checks["known_conflict_groups"] = sorted({item.get("known_conflict_group") for item in truth["documents"] if item.get("known_conflict_group")})
    checks["labels_are_source_derived"] = bool(truth.get("labels_are_source_derived")) and not bool(truth.get("production_output_used_for_labels"))
    checks["manifest_not_frozen_at_validation"] = manifest.get("frozen_before_scored_run") is False
    checks["manifest_sha256_before_freeze"] = _hash(manifest_path)
    passed = not impossible and all(target_checks.values()) and checks["labels_are_source_derived"] and checks["manifest_not_frozen_at_validation"]
    report = {
        "schema_version": "heterogeneous-fixture-validation-1",
        "dataset_version": "heterogeneous-1.0",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "impossible_expectation_count": len(impossible),
        "impossible_expectations": impossible,
        "canonical_fragment_loss_count": sum(1 for case in case_checks for item in case["canonical_status"] if item["source_quality_observation"] == "canonical_fragment_loss"),
        "checks": checks,
        "manifest_path": str(manifest_path.resolve()),
        "truth_path": str(truth_path.resolve()),
        "activation_path": str(activation_path.resolve()),
        "freeze_action": "freeze only after this report is passed; no scored run has started",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "impossible_expectation_count": len(impossible), "canonical_fragment_loss_count": report["canonical_fragment_loss_count"], "output": str(output_path.resolve())}, ensure_ascii=False))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--activation", type=Path, default=DEFAULT_ACTIVATION)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = validate(manifest_path=args.manifest, truth_path=args.truth, activation_path=args.activation, output_path=args.output)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
