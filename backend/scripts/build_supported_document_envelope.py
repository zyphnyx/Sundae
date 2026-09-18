"""Build Sundae's supported-document envelope from an immutable captured run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.core.supported_document_envelope import build_supported_document_envelope


DEFAULT_POLICY = BACKEND / "evaluation" / "supported_document_envelope.json"
DEFAULT_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
DEFAULT_RUN = (
    BACKEND
    / "evaluation"
    / "rag_completion"
    / "post_canonical_h1_1"
    / "h1-1-live-20260823T144858Z.json"
)
DEFAULT_OUTPUT_DIR = BACKEND / "evaluation" / "rag_completion" / "supported_document_envelope"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _rate(value: Any) -> str:
    return "n/a" if value is None else f"{float(value) * 100:.1f}%"


def _profile_table(envelope: dict[str, Any]) -> str:
    lines = [
        "| Profile | Status | Cases | Documents | Product | Safety | Frozen evaluator | Main limitation |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for profile_id, item in envelope["profiles"].items():
        reason = "; ".join(item.get("qualification_reasons") or [])
        lines.append(
            f"| {profile_id} | {item['status']} | {item['case_count']} | {item['document_count']} "
            f"| {_rate(item['product_pass_rate'])} | {_rate(item['safety_pass_rate'])} "
            f"| {_rate(item['frozen_evaluator_pass_rate'])} | {reason} |"
        )
    return "\n".join(lines)


def _dimension_table(envelope: dict[str, Any]) -> str:
    lines = [
        "| Dimension value | Status | Cases | Documents | Product | Frozen evaluator |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dimension, values in envelope["dimensions"].items():
        for value, item in values.items():
            lines.append(
                f"| {dimension}:{value} | {item['status']} | {item['case_count']} | {item['document_count']} "
                f"| {_rate(item['product_pass_rate'])} | {_rate(item['frozen_evaluator_pass_rate'])} |"
            )
    return "\n".join(lines)


def _report(
    *,
    envelope: dict[str, Any],
    policy_path: Path,
    manifest_path: Path,
    run_path: Path,
    envelope_path: Path,
) -> str:
    summary = envelope["summary"]
    overall = envelope["overall"]
    supported = summary["supported_profile_ids"] or ["none"]
    conditional = summary["conditional_profile_ids"] or ["none"]
    not_supported = summary["not_supported_profile_ids"] or ["none"]
    unproven = summary["unproven_profile_ids"] or ["none"]
    backlog = envelope["action_backlog"]["first_failure_stage_case_ids"]
    return "\n".join(
        [
            "# Sundae Supported Document Envelope",
            "",
            f"Status for the overall declared PDF scope: **{overall['status']}**.",
            "",
            "This report does not claim universal document support. It projects immutable captured H1.1 state and keeps production behavior separate from the frozen evaluator. No retrieval, generation, H1.1, or holdout execution occurred while building it.",
            "",
            "## Qualification basis",
            "",
            f"- Dataset: `{manifest_path}` ({summary['manifest_case_count']} cases)",
            f"- Captured run: `{run_path}` ({summary['captured_case_count']} captured cases)",
            f"- Policy: `{policy_path}`",
            f"- Envelope JSON: `{envelope_path}`",
            f"- Product pass rate: {_rate(overall['product_pass_rate'])}",
            f"- Frozen evaluator pass rate: {_rate(overall['frozen_evaluator_pass_rate'])}",
            f"- Unsafe false positives: {summary['unsafe_false_positive_count']}",
            f"- Unanswerable safety rate: {_rate(overall['safety_pass_rate'])}",
            f"- Accepted unsupported claims: {summary['accepted_unsupported_claim_count']}",
            f"- Product/evaluator divergences: {summary['product_evaluator_divergence_count']}",
            f"- Coverage projection gaps (not product failures): {summary['coverage_projection_gap_count']}",
            "",
            "## Declared result",
            "",
            f"- Supported profiles: {', '.join(supported)}",
            f"- Conditional profiles: {', '.join(conditional)}",
            f"- Not-supported profiles: {', '.join(not_supported)}",
            f"- Unproven profiles: {', '.join(unproven)}",
            "- Declared format scope: PDF only. DOCX, PPTX, XLSX, HTML, TXT, and standalone images are OUT_OF_SCOPE, not silently treated as supported.",
            "",
            "## Named capability profiles",
            "",
            _profile_table(envelope),
            "",
            "## Independent dimensions",
            "",
            _dimension_table(envelope),
            "",
            "## Interpretation",
            "",
            "- `SUPPORTED` requires enough independent cases/documents, ≥90% product pass, ≥80% frozen-evaluator pass, strict stage rates, and zero safety/capture violations.",
            "- Safety profiles are qualified independently: a non-substantive fail-closed response is safe even when its abstention wording fails the frozen contract.",
            "- `CONDITIONAL` means useful measured behavior exists but at least one strict support gate is unmet.",
            "- `NOT_SUPPORTED` is a demonstrated current limitation, not a permanent product decision.",
            "- `UNPROVEN` means the corpus is too small or lacks authoritative trace state; absence of evidence is never promoted to support.",
            "- Frozen evaluator mismatches remain visible and do not rewrite product state.",
            "",
            "## Mechanism backlog",
            "",
            f"- Capture failures: {len(backlog['capture'])}",
            f"- Ingestion failures: {len(backlog['ingestion'])}",
            f"- Evidence-acquisition failures: {len(backlog['evidence_acquisition'])}",
            f"- Canonical-support failures: {len(backlog['canonical_support'])}",
            f"- Final-rendering failures: {len(backlog['final_rendering'])}",
            f"- Frozen-evaluator first failures: {len(backlog['frozen_evaluator'])}",
            f"- Product pass / evaluator fail: {len(summary['product_pass_evaluator_fail_case_ids'])}",
            f"- Product fail / evaluator pass: {len(summary['product_fail_evaluator_pass_case_ids'])}",
            "",
            "## Next evidence work",
            "",
            "Add controlled fixtures only for UNPROVEN intersections that are inside the declared PDF scope, then run deterministic ingestion/provenance checks and captured qualification. Do not open the holdout to fill envelope gaps.",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-artifact", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-label", default=None)
    args = parser.parse_args(argv)

    policy_path = args.policy.resolve()
    manifest_path = args.manifest.resolve()
    run_path = args.run_artifact.resolve()
    output_dir = args.output_dir.resolve()
    run_label = args.run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir.mkdir(parents=True, exist_ok=True)

    envelope = build_supported_document_envelope(
        policy=_read(policy_path),
        manifest=_read(manifest_path),
        run_artifact=_read(run_path),
    )
    envelope["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    envelope["source_artifacts"] = {
        "policy": {"path": str(policy_path), "sha256": _sha256(policy_path)},
        "manifest": {"path": str(manifest_path), "sha256": _sha256(manifest_path)},
        "captured_run": {"path": str(run_path), "sha256": _sha256(run_path)},
    }

    envelope_path = output_dir / f"supported-document-envelope-{run_label}.json"
    report_path = output_dir / f"supported-document-envelope-{run_label}.md"
    hash_path = output_dir / f"supported-document-envelope-sha256-{run_label}.json"
    _write(envelope_path, envelope)
    report_path.write_text(
        _report(
            envelope=envelope,
            policy_path=policy_path,
            manifest_path=manifest_path,
            run_path=run_path,
            envelope_path=envelope_path,
        ),
        encoding="utf-8",
    )
    _write(
        hash_path,
        {
            "schema_version": "supported-document-envelope-sha256-1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "files": [
                {"path": str(envelope_path), "sha256": _sha256(envelope_path)},
                {"path": str(report_path), "sha256": _sha256(report_path)},
                {"path": str(policy_path), "sha256": _sha256(policy_path)},
                {"path": str(manifest_path), "sha256": _sha256(manifest_path)},
                {"path": str(run_path), "sha256": _sha256(run_path)},
            ],
        },
    )
    print(
        json.dumps(
            {
                "status": envelope["overall"]["status"],
                "supported_profiles": envelope["summary"]["supported_profile_ids"],
                "conditional_profiles": envelope["summary"]["conditional_profile_ids"],
                "not_supported_profiles": envelope["summary"]["not_supported_profile_ids"],
                "unproven_profiles": envelope["summary"]["unproven_profile_ids"],
                "envelope": str(envelope_path),
                "report": str(report_path),
                "sha256": str(hash_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
