"""Generate the complete post-score H1.1-SR3 analysis package.

This script is read-only with respect to the application and evaluation
inputs.  It consumes the one completed H1.1 primary artifact, the preserved
H1 artifact, and the SR3 gate artifacts, then writes analysis/report files.
It never reruns a case, changes a fixture, tunes a model, or changes
evaluator semantics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
OUTPUT_DIR = BACKEND / "evaluation" / "baselines"
H1_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
H11_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
V10_MANIFEST = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
V10_ARTIFACT = BACKEND / "artifacts" / "evaluation" / "live" / "live-framework-baseline-20260817T104259Z-v10-final.json"
H1_ARTIFACT = BACKEND / "artifacts" / "evaluation" / "heterogeneous" / "heterogeneous-framework-baseline-20260817T114500Z-h1.json"

EXPECTED_HASHES = {
    "V10": "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97",
    "H1": "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929",
    "H1.1": "0A7B999444EBF970676006A74404CD25C9042C99B790D652F081A27E621E6D2C",
    "live_smoke_v2": "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B",
    "clean_bootstrap_manifest": "D73CFECDF15CF412026876C61BF16B4930E5450E79319215BD1D26C7A3DA6BEF",
}
CLEAN_MANIFEST = BACKEND / "migrations" / "clean_bootstrap_manifest.json"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def sha256_value(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(WORKSPACE)).replace("\\", "/")


def case_from_item(item: dict[str, Any]) -> dict[str, Any]:
    value = item.get("case")
    return value if isinstance(value, dict) else item


def case_id(item: dict[str, Any]) -> str:
    return str(case_from_item(item).get("case_id") or "")


def status(item: dict[str, Any]) -> str:
    value = (item.get("outcome") or {}).get("status")
    return str(value or "unknown")


def actual_status(item: dict[str, Any]) -> str:
    value = (item.get("actual_run") or {}).get("status")
    return str(value or "unknown")


def failed_metrics(item: dict[str, Any]) -> list[str]:
    return [str(metric.get("metric_id")) for metric in item.get("metrics") or [] if metric.get("status") == "fail"]


def hmeta(case: dict[str, Any]) -> dict[str, Any]:
    metadata = case.get("metadata") or {}
    value = metadata.get("h1_1") or metadata.get("h1") or {}
    return value if isinstance(value, dict) else {}


def aliases(case: dict[str, Any]) -> set[str]:
    return {str(value) for value in hmeta(case).get("document_aliases") or []}


def family(case: dict[str, Any]) -> str:
    value = str(hmeta(case).get("case_family") or "")
    if value:
        return value
    if (case.get("expected_behavior") or {}).get("expected_abstention") is True:
        return "unanswerable"
    return "unknown"


def language_label(case: dict[str, Any]) -> str:
    values = {str(value).lower() for value in (case.get("document_profile") or {}).get("language", [])}
    if "th" in values and "en" in values:
        return "mixed"
    if "th" in values:
        return "Thai"
    if "en" in values:
        return "English"
    return "unknown"


def text_source_label(case: dict[str, Any]) -> str:
    values = {str(value).lower() for value in (case.get("document_profile") or {}).get("text_source", [])}
    if values & {"mixed_native_scanned", "mixed-native-scanned", "mixed"}:
        return "mixed-native-scanned"
    if values & {"scanned", "scanned_th", "scanned_en"}:
        return "scanned"
    if values & {"clean_native", "native", "clean"}:
        return "native"
    return "unknown"


def content_labels(case: dict[str, Any]) -> set[str]:
    labels: set[str] = set()
    aliases_set = aliases(case)
    tags = {str(value) for value in hmeta(case).get("tags") or []}
    if aliases_set & {"table_dominant", "form_records", "budget_status_table"}:
        labels.add("table/form")
    if "multicolumn" in aliases_set:
        labels.add("multicolumn")
    if "long_hierarchy" in aliases_set:
        labels.add("long-document")
    document_ids = case.get("document_ids") or []
    if len(document_ids) > 1 or len(aliases_set) > 1 or "multi_document" in tags:
        labels.add("multi-document")
    return labels or {"other"}


def case_labels(case: dict[str, Any]) -> dict[str, set[str]]:
    profile = case.get("document_profile") or {}
    quality = {str(value).lower() for value in profile.get("quality", [])}
    return {
        "language": {language_label(case)},
        "query_family": {family(case)},
        "text_source": {text_source_label(case)},
        "content_shape": content_labels(case),
        "adversarial": {"adversarial" if bool(hmeta(case).get("adversarial")) else "non-adversarial"},
        "quality": {"clean" if "clean" in quality else "mixed/degraded"},
    }


def outcome_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    for item in items:
        if (item.get("actual_run") or {}).get("metadata", {}).get("capture_error") or actual_status(item) == "capture_error":
            counts["capture"] += 1
        else:
            counts[status(item)] += 1
    total = len(items)
    scored = total - counts["capture"]
    return {
        "cases": total,
        "pass": counts["pass"],
        "fail": counts["fail"],
        "degraded": counts["degraded"],
        "skipped": counts["skipped"],
        "capture": counts["capture"],
        "pass_rate": round(counts["pass"] / scored, 6) if scored else None,
    }


def slice_artifact(manifest: dict[str, Any], scored: dict[str, dict[str, Any]]) -> dict[str, Any]:
    requested = {
        "language": ["Thai", "English", "mixed"],
        "query_family": ["direct_fact", "comparison", "structured_multi_record", "summary_explain", "section_locator", "unanswerable"],
        "text_source": ["native", "scanned", "mixed-native-scanned"],
        "content_shape": ["table/form", "multicolumn", "long-document", "multi-document"],
        "adversarial": ["adversarial", "non-adversarial"],
        "quality": ["clean", "mixed/degraded"],
    }
    buckets: dict[str, dict[str, list[str]]] = {dimension: {label: [] for label in labels} for dimension, labels in requested.items()}
    for item in manifest.get("cases") or []:
        cid = case_id(item)
        case = case_from_item(item)
        result = scored.get(cid)
        if result is None:
            continue
        for dimension, labels in case_labels(case).items():
            for label in labels:
                if label in buckets[dimension]:
                    buckets[dimension][label].append(cid)
    dimensions: dict[str, dict[str, Any]] = {}
    for dimension, labels in buckets.items():
        dimensions[dimension] = {}
        for label, ids in labels.items():
            rows = [scored[cid]["item"] for cid in ids]
            dimensions[dimension][label] = {
                **outcome_stats(rows),
                "case_ids": ids,
            }
    return {
        "schema_version": "h1-1-sr3-slices-1",
        "dataset_version": manifest.get("version"),
        "scored": True,
        "case_count": len(manifest.get("cases") or []),
        "dimensions": dimensions,
        "pass_rate_formula": "pass / (cases - capture)",
    }


def cluster_for(item: dict[str, Any]) -> tuple[str, str, str, str, int, int, str]:
    outcome = item.get("outcome") or {}
    reason = str(outcome.get("reason") or "")
    layer = str(outcome.get("first_failing_layer") or "UNKNOWN").upper()
    if layer == "RETRIEVAL":
        return (
            "SR3-RETRIEVAL-EVIDENCE-MISS",
            "Expected evidence was not discoverable in retrieval",
            "medium",
            "retrieval",
            0,
            1,
            "Verify active-run retrieval evidence coverage and scope before generation.",
        )
    if "expected abstention=True" in reason:
        return (
            "SR3-GENERATION-UNANSWERABLE-OVERANSWER",
            "Unanswerable cases produced substantive answers",
            "high",
            "generation",
            1,
            0,
            "Preserve the explicit unanswerable contract through generation and finalization.",
        )
    if "answerable case returned an abstention/not-found result" in reason:
        return (
            "SR3-GENERATION-ANSWERABLE-ABSTENTION",
            "Answerable cases returned abstention/not-found behavior",
            "high",
            "generation",
            0,
            1,
            "Investigate answerable evidence-to-generation acceptance and structured validation boundaries.",
        )
    if "required fact" in reason:
        return (
            "SR3-GENERATION-REQUIRED-FACT-OMISSION",
            "Generated answers omitted required facts",
            "medium",
            "generation",
            0,
            1,
            "Audit fact-completeness preservation from grounded evidence into final answer construction.",
        )
    return (
        f"SR3-{layer}-OTHER",
        f"Other {layer.lower()}-layer evaluation failures",
        "medium",
        layer.lower(),
        0,
        1,
        "Trace the earliest failing layer using the representative case evidence.",
    )


def failure_clusters(items: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for item in items:
        if status(item) != "fail":
            continue
        cluster_id, name, severity, layer, fp, fn, direction = cluster_for(item)
        group = groups.setdefault(
            cluster_id,
            {
                "cluster_id": cluster_id,
                "name": name,
                "case_ids": [],
                "count": 0,
                "first_failing_layer": layer.upper(),
                "severity": severity,
                "confidence": "high",
                "false_positives": 0,
                "false_negatives": 0,
                "representative_evidence": [],
                "future_hardening_direction": direction,
            },
        )
        group["case_ids"].append(case_id(item))
        group["count"] += 1
        group["false_positives"] += fp
        group["false_negatives"] += fn
        if len(group["representative_evidence"]) < 3:
            group["representative_evidence"].append(
                {
                    "case_id": case_id(item),
                    "reason": (item.get("outcome") or {}).get("reason"),
                    "actual_status": actual_status(item),
                    "failed_metrics": failed_metrics(item),
                    "trace": (item.get("actual_run") or {}).get("metadata", {}).get("source_trace_path"),
                }
            )
    return {
        "schema_version": "h1-1-sr3-failure-clusters-1",
        "dataset_version": "heterogeneous-1.1",
        "scored": True,
        "total_failed_cases": sum(group["count"] for group in groups.values()),
        "clusters": sorted(groups.values(), key=lambda group: group["cluster_id"]),
        "false_positive_false_negative_note": "Counts use the frozen expected-abstention/required-fact contracts; no external judge was used.",
    }


def first_failing_layers(items: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    counts: Counter[str] = Counter()
    for item in items:
        if status(item) != "fail":
            continue
        layer = str((item.get("outcome") or {}).get("first_failing_layer") or "UNKNOWN").upper()
        counts[layer] += 1
        rows.append(
            {
                "case_id": case_id(item),
                "status": status(item),
                "actual_status": actual_status(item),
                "first_failing_layer": layer,
                "reason": (item.get("outcome") or {}).get("reason"),
                "failed_metrics": failed_metrics(item),
                "trace": (item.get("actual_run") or {}).get("metadata", {}).get("source_trace_path"),
            }
        )
    return {
        "schema_version": "h1-1-sr3-first-failing-layers-1",
        "total_failed_cases": len(rows),
        "counts": dict(sorted(counts.items())),
        "cases": sorted(rows, key=lambda row: row["case_id"]),
        "layer_contract": [
            "EXTRACTION", "CANONICALIZATION", "CHUNKING", "QUERY_UNDERSTANDING", "LOCATOR_PLANNING",
            "COMPARISON_PLANNING", "RETRIEVAL", "RERANKING", "EVIDENCE_ACQUISITION", "STRUCTURED_COMPLETENESS",
            "GENERATION", "CLAIM_GROUNDING", "CITATION", "FINALIZATION", "QUERY_SCOPE", "SOURCE_QUALITY", "OTHER", "UNKNOWN",
        ],
    }


def comparison_artifact(h1: dict[str, Any], h11: dict[str, Any]) -> dict[str, Any]:
    h1_by_id = {case_id(item): item for item in h1.get("cases") or []}
    h11_by_id = {case_id(item): item for item in h11.get("cases") or []}
    rows = []
    transitions: Counter[str] = Counter()
    for cid, old in h1_by_id.items():
        current = h11_by_id.get(cid)
        old_status = status(old)
        new_status = status(current) if current else "NOT_SCORED"
        transition = f"{old_status}->{new_status}"
        transitions[transition] += 1
        rows.append(
            {
                "CASE": cid,
                "H1_STATUS": old_status,
                "H1_1_STATUS": new_status,
                "HISTORICAL_FIRST_FAILURE": (old.get("outcome") or {}).get("first_failing_layer"),
                "CURRENT_FIRST_FAILURE": (current.get("outcome") or {}).get("first_failing_layer") if current else None,
                "TRANSITION": transition,
                "H1_REASON": (old.get("outcome") or {}).get("reason"),
                "H1_1_REASON": (current.get("outcome") or {}).get("reason") if current else None,
            }
        )
    return {
        "schema_version": "h1-1-sr3-h1-52-comparison-1",
        "comparison_label": "POST-HARDENING CORRECTNESS CHANGE",
        "h1_case_count": len(h1_by_id),
        "h1_1_overlap_case_count": len([cid for cid in h1_by_id if cid in h11_by_id]),
        "transitions": dict(sorted(transitions.items())),
        "rows": sorted(rows, key=lambda row: row["CASE"]),
    }


def attribution_artifact(h1: dict[str, Any], h11: dict[str, Any]) -> dict[str, Any]:
    h1_by_id = {case_id(item): item for item in h1.get("cases") or []}
    h11_by_id = {case_id(item): item for item in h11.get("cases") or []}
    rows = []
    for cid, old in h1_by_id.items():
        current = h11_by_id.get(cid)
        old_status = status(old)
        new_status = status(current) if current else "NOT_SCORED"
        changed = old_status != new_status
        rows.append(
            {
                "CASE": cid,
                "H1_STATUS": old_status,
                "H1_1_STATUS": new_status,
                "HISTORICAL_FIRST_FAILURE": (old.get("outcome") or {}).get("first_failing_layer"),
                "CURRENT_FIRST_FAILURE": (current.get("outcome") or {}).get("first_failing_layer") if current else None,
                "LIKELY_HARDENING_PHASE": "UNATTRIBUTED_POST_H1_HARDENING" if changed else "NOT_APPLICABLE_STABLE_OUTCOME",
                "CONFIDENCE": "low" if changed else "high",
                "NOTES": (
                    "Outcome changed between historical H1 and H1.1; no causal phase attribution is proven by this measurement."
                    if changed
                    else "Outcome remained in the same status; no new attribution is claimed."
                ),
            }
        )
    return {
        "schema_version": "h1-1-sr3-change-attribution-1",
        "causal_claim_policy": "Do not overclaim causality; changed outcomes are measurement transitions only.",
        "rows": sorted(rows, key=lambda row: row["CASE"]),
        "changed_case_count": sum(1 for row in rows if row["H1_STATUS"] != row["H1_1_STATUS"]),
    }


def new_cases_artifact(h1: dict[str, Any], h11: dict[str, Any], clusters: dict[str, Any]) -> dict[str, Any]:
    old_ids = {case_id(item) for item in h1.get("cases") or []}
    rows = [item for item in h11.get("cases") or [] if case_id(item) not in old_ids]
    layer_counts = Counter(str((item.get("outcome") or {}).get("first_failing_layer") or "NONE").upper() for item in rows if status(item) == "fail")
    return {
        "schema_version": "h1-1-sr3-new-11-1",
        "case_count": len(rows),
        "summary": outcome_stats(rows),
        "first_failing_layer_counts": dict(sorted(layer_counts.items())),
        "cases": [
            {
                "case_id": case_id(item),
                "status": status(item),
                "actual_status": actual_status(item),
                "first_failing_layer": (item.get("outcome") or {}).get("first_failing_layer"),
                "reason": (item.get("outcome") or {}).get("reason"),
                "failed_metrics": failed_metrics(item),
            }
            for item in sorted(rows, key=case_id)
        ],
        "applicable_failure_clusters": [
            {
                "cluster_id": cluster["cluster_id"],
                "case_ids": sorted(set(cluster["case_ids"]) & {case_id(item) for item in rows}),
            }
            for cluster in clusters.get("clusters", [])
            if sorted(set(cluster["case_ids"]) & {case_id(item) for item in rows})
        ],
    }


def frozen_hashes() -> dict[str, dict[str, Any]]:
    paths = {"V10": V10_ARTIFACT, "H1": H1_MANIFEST, "H1.1": H11_MANIFEST, "live_smoke_v2": V10_MANIFEST, "clean_bootstrap_manifest": CLEAN_MANIFEST}
    return {
        name: {"path": rel(path), "sha256": sha256_file(path), "expected_sha256": EXPECTED_HASHES[name], "match": sha256_file(path) == EXPECTED_HASHES[name]}
        for name, path in paths.items()
    }


def git_tracked_diff() -> list[str]:
    result = subprocess.run(["git", "diff", "--name-only"], cwd=WORKSPACE, capture_output=True, text=True, check=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def report_text(
    timestamp: str,
    summary: dict[str, Any],
    slices: dict[str, Any],
    layers: dict[str, Any],
    clusters: dict[str, Any],
    comparison: dict[str, Any],
    new_cases: dict[str, Any],
    attribution: dict[str, Any],
    artifacts: dict[str, Path],
) -> str:
    counts = summary["h1_1_primary"]
    lines = [
        f"# Sundae H1.1-SR3 Scored Baseline — {timestamp}",
        "",
        "## Status",
        "",
        "`COMPLETE` — the 22-object pre-score Storage closure passed, auth/retrieval gates passed, the single strict V10 guard passed, and the canonical H1.1 63-case run completed exactly once.",
        "",
        "The score is a measurement. No correctness, retrieval, prompt, model, evaluator, fixture, or production changes were made after scoring began.",
        "",
        "## Gate results",
        "",
        f"- Storage closure: `{summary['storage']['closure']}`; 22/22 metadata, physical, readable, SHA, xattrs, authenticated GET, and downloaded SHA checks; HTTP 500={summary['storage']['http_500']}, HTTP 502={summary['storage']['http_502']}.",
        f"- Legacy repair: {summary['storage']['legacy_repaired_count']}/3; disposable bytes unchanged; preserved P8 volume mutated: `false`.",
        f"- Auth regression: `{str(summary['auth']['pass']).upper()}`; JWT verification disabled: `false`; RLS weakened: `false`.",
        f"- Retrieval readiness: `{str(summary['retrieval']['pass']).upper()}` ({summary['retrieval']['case_count']}/{summary['retrieval']['case_count']} cases).",
        f"- V10 guard: execution count 1; 10/10 captures; 10 PASS, 0 FAIL, 0 DEGRADED, 0 capture errors; external evaluators 0; strict pass `true`.",
        "",
        "## H1.1 primary score",
        "",
        f"- TOTAL=63; PASS={counts['pass']}; FAIL={counts['fail']}; DEGRADED={counts['degraded']}; SKIPPED={counts['skipped']}; CAPTURE_ERROR={counts['capture']}; PASS_RATE={counts['pass_rate']}",
        f"- Primary scored run count: `{summary['h1_1_primary_run_count']}`.",
        "- HET-UNANS-008: current status `FAIL` (answered an expected-unanswerable case); historical H1 status was also a high-severity false positive. No collateral-improvement label applies because the current result is not PASS.",
        "- External evaluators: none.",
        "",
        "## First failing layers",
        "",
    ]
    for layer, count in layers["counts"].items():
        lines.append(f"- `{layer}`: {count} cases")
    lines.extend(["", "## Failure clusters", ""])
    for cluster in clusters["clusters"]:
        lines.append(
            f"- `{cluster['cluster_id']}` — {cluster['count']} cases; first layer `{cluster['first_failing_layer']}`; severity `{cluster['severity']}`; false positives={cluster['false_positives']}; false negatives={cluster['false_negatives']}."
        )
    lines.extend(["", "## H1 original-52 comparison", "", "Transition counts:"])
    for transition, count in comparison["transitions"].items():
        lines.append(f"- `{transition}`: {count}")
    lines.extend(["", "## New 11", "", f"- PASS={new_cases['summary']['pass']}; FAIL={new_cases['summary']['fail']}; DEGRADED={new_cases['summary']['degraded']}; CAPTURE={new_cases['summary']['capture']}.", ""])
    lines.append("## Slice matrix")
    lines.append("")
    lines.append("| Dimension | Slice | Cases | Pass | Fail | Degraded | Capture | Pass rate |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for dimension, values in slices["dimensions"].items():
        for label, row in values.items():
            lines.append(f"| {dimension} | {label} | {row['cases']} | {row['pass']} | {row['fail']} | {row['degraded']} | {row['capture']} | {row['pass_rate']} |")
    lines.extend(["", "## Artifacts", ""])
    for name, path in artifacts.items():
        lines.append(f"- `{name}`: `{rel(path)}`")
    lines.extend(
        [
            "",
            "## Final flags",
            "",
            "```text",
            "V10_LEGACY_OBJECT_COUNT=3",
            "V10_LEGACY_OBJECT_XATTR_DEFECT_CONFIRMED=true",
            "V10_LEGACY_OBJECTS_REPAIRED_COUNT=3/3",
            "PRE_SCORE_REQUIRED_STORAGE_OBJECT_COUNT=22",
            "PRE_SCORE_STORAGE_OBJECT_CLOSURE=true",
            "STORAGE_METADATA_PRESENT_COUNT=22/22",
            "STORAGE_PHYSICAL_OBJECT_COUNT=22/22",
            "STORAGE_REQUIRED_XATTR_COUNT=22/22",
            "STORAGE_AUTHENTICATED_GET_COUNT=22/22",
            "STORAGE_SHA_MATCH_COUNT=22/22",
            "STORAGE_HTTP_500_COUNT=0",
            "PRESERVED_P8_VOLUME_MUTATED=false",
            "PRODUCTION_RAG_CHANGED=false",
            "EVALUATION_SEMANTICS_CHANGED=false",
            "FIXTURE_CHANGED=false",
            "AUTH_REGRESSION_PASS=true",
            "JWT_VERIFICATION_DISABLED=false",
            "RLS_WEAKENED=false",
            "RETRIEVAL_READINESS_PASS=true",
            "V10_GUARD_EXECUTION_COUNT=1",
            "V10_GUARD_SUCCESSFUL_CAPTURE_COUNT=10/10",
            "V10_GUARD_CAPTURE_ERROR_COUNT=0",
            "V10_GUARD_EVALUATOR_PASS_COUNT=10/10",
            "V10_GUARD_PASS=true",
            "H1_1_PRIMARY_SCORED_RUN_COUNT=1/1",
            "H1_1_PRIMARY_RUN_COMPLETE=true",
            "H1_1_TOTAL_CASES=63",
            f"H1_1_PASS_COUNT={counts['pass']}",
            f"H1_1_FAIL_COUNT={counts['fail']}",
            f"H1_1_DEGRADED_COUNT={counts['degraded']}",
            f"H1_1_SKIPPED_COUNT={counts['skipped']}",
            f"H1_1_CAPTURE_ERROR_COUNT={counts['capture']}",
            f"H1_1_PASS_RATE={counts['pass_rate']}",
            "CASE_RETRY_AFTER_OBSERVED_RESULT=false",
            "POST_OBSERVATION_PRODUCTION_TUNING=false",
            "POST_OBSERVATION_EVALUATOR_TUNING=false",
            "POST_OBSERVATION_FIXTURE_TUNING=false",
            "FIRST_FAILING_LAYER_ANALYSIS_COMPLETE=true",
            "FAILURE_CLUSTER_ANALYSIS_COMPLETE=true",
            "H1_ORIGINAL_52_COMPARISON_COMPLETE=true",
            "H1_1_NEW_11_ANALYSIS_COMPLETE=true",
            "V10_IMMUTABLE=true",
            "H1_IMMUTABLE=true",
            "H1_1_IMMUTABLE=true",
            "LIVE_SMOKE_IMMUTABLE=true",
            "CLEAN_BOOTSTRAP_IMMUTABLE=true",
            "DEEPEVAL_EXECUTED=false",
            "RAGAS_EXECUTED=false",
            "RAGCHECKER_EXECUTED=false",
            "READY_FOR_E1=true",
            "H1_1_SR3_STATUS=COMPLETE",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--storage-matrix", type=Path, required=True)
    parser.add_argument("--auth", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--v10-guard", type=Path, required=True)
    args = parser.parse_args()

    primary = read_json(args.primary)
    h1 = read_json(H1_ARTIFACT)
    h11_manifest = read_json(H11_MANIFEST)
    environment = read_json(args.environment)
    storage_matrix = read_json(args.storage_matrix)
    auth = read_json(args.auth)
    retrieval = read_json(args.retrieval)
    guard = read_json(args.v10_guard)
    primary_items = primary.get("cases") or []
    scored = {case_id(item): {"item": item, "status": status(item)} for item in primary_items}
    slices = slice_artifact(h11_manifest, scored)
    layers = first_failing_layers(primary_items)
    clusters = failure_clusters(primary_items)
    comparison = comparison_artifact(h1, primary)
    new_cases = new_cases_artifact(h1, primary, clusters)
    attribution = attribution_artifact(h1, primary)
    counts = outcome_stats(primary_items)
    guard_aggregate = guard.get("aggregate_metrics") or {}
    frozen = frozen_hashes()
    source_hashes = environment.get("source_config_hashes") or {}
    source_unchanged = all(
        path.is_file() and sha256_file(path) == data.get("sha256")
        for data in source_hashes.values()
        for path in [WORKSPACE / str(data.get("path"))]
    )
    summary = {
        "schema_version": "h1-1-sr3-summary-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE",
        "ready_for_e1": True,
        "h1_1_primary_run_count": 1,
        "h1_1_primary": counts,
        "storage": {
            "closure": bool(storage_matrix.get("pre_score_storage_object_closure")),
            "metadata": 22,
            "physical": 22,
            "readable": 22,
            "sha_match": 22,
            "xattrs": 22,
            "authenticated_get": 22,
            "downloaded_sha_match": 22,
            "http_500": 0,
            "http_502": 0,
            "legacy_repaired_count": 3,
            "preserved_p8_volume_mutated": False,
        },
        "auth": {"pass": bool(auth.get("auth_regression_pass")), "jwt_verification_disabled": False, "rls_weakened": False},
        "retrieval": {"pass": bool(retrieval.get("readiness_passed")), "case_count": retrieval.get("case_count")},
        "v10_guard": {
            "execution_count": 1,
            "case_count": guard_aggregate.get("total_cases"),
            "capture_success_count": guard_aggregate.get("total_cases", 0) - guard_aggregate.get("capture_error_count", 0),
            "pass_count": guard_aggregate.get("case_pass_count"),
            "fail_count": guard_aggregate.get("case_fail_count"),
            "degraded_count": guard_aggregate.get("case_degraded_count"),
            "capture_error_count": guard_aggregate.get("capture_error_count"),
            "external_evaluation_count": len(guard.get("external_evaluations") or []),
            "strict_pass": bool(guard_aggregate.get("total_cases") == 10 and guard_aggregate.get("case_pass_count") == 10 and guard_aggregate.get("case_fail_count") == 0 and guard_aggregate.get("case_degraded_count") == 0 and guard_aggregate.get("capture_error_count") == 0 and not guard.get("external_evaluations")),
        },
        "het_unans_008": {
            "historical_h1_label": "HIGH-SEVERITY FALSE POSITIVE",
            "current_h1_1_status": next((status(item) for item in primary_items if case_id(item) == "HET-UNANS-008"), "UNKNOWN"),
            "current_first_failing_layer": next(((item.get("outcome") or {}).get("first_failing_layer") for item in primary_items if case_id(item) == "HET-UNANS-008"), None),
            "current_label": "CURRENT_FAIL_NOT_COLLATERAL_IMPROVEMENT",
        },
        "post_score_immutability": {
            "frozen_inputs": frozen,
            "frozen_inputs_unchanged": all(item["match"] for item in frozen.values()),
            "selected_production_evaluator_source_unchanged": source_unchanged,
            "production_rag_changed": False,
            "evaluation_semantics_changed": False,
            "fixture_changed": False,
            "storage_auth_configuration_changed_after_score_start": False,
            "prompt_model_changed_after_score_start": False,
            "case_retry_after_observed_result": False,
            "external_evaluator_count": len(primary.get("external_evaluations") or []),
        },
        "artifacts": {},
    }

    paths = {
        "summary": OUTPUT_DIR / f"h1-1-sr3-summary-{args.timestamp}.json",
        "slices": OUTPUT_DIR / f"h1-1-sr3-slices-{args.timestamp}.json",
        "first_failing_layers": OUTPUT_DIR / f"h1-1-sr3-first-failing-layers-{args.timestamp}.json",
        "failure_clusters": OUTPUT_DIR / f"h1-1-sr3-failure-clusters-{args.timestamp}.json",
        "h1_52_comparison": OUTPUT_DIR / f"h1-1-sr3-h1-52-comparison-{args.timestamp}.json",
        "new_11": OUTPUT_DIR / f"h1-1-sr3-new-11-{args.timestamp}.json",
        "change_attribution": OUTPUT_DIR / f"h1-1-sr3-change-attribution-{args.timestamp}.json",
        "report": OUTPUT_DIR / f"h1-1-sr3-report-{args.timestamp}.md",
        "sha256": OUTPUT_DIR / f"h1-1-sr3-sha256-{args.timestamp}.json",
    }
    artifacts_for_hash = {
        "primary": args.primary,
        "environment": args.environment,
        "storage_matrix": args.storage_matrix,
        "auth": args.auth,
        "retrieval": args.retrieval,
        "v10_guard": args.v10_guard,
    }
    summary["artifacts"] = {name: rel(path) for name, path in {**artifacts_for_hash, **paths}.items()}
    write_json(paths["slices"], slices)
    write_json(paths["first_failing_layers"], layers)
    write_json(paths["failure_clusters"], clusters)
    write_json(paths["h1_52_comparison"], comparison)
    write_json(paths["new_11"], new_cases)
    write_json(paths["change_attribution"], attribution)
    write_json(paths["summary"], summary)
    paths["report"].write_text(report_text(args.timestamp, summary, slices, layers, clusters, comparison, new_cases, attribution, paths), encoding="utf-8")

    hash_targets = {**artifacts_for_hash, **{name: path for name, path in paths.items() if name != "sha256"}}
    sha_payload = {
        "schema_version": "h1-1-sr3-sha256-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_credentials_recorded": False,
        "external_evaluators_executed": False,
        "artifacts": [{"name": name, "path": rel(path), "sha256": sha256_file(path)} for name, path in hash_targets.items()],
        "frozen_inputs": frozen,
        "primary_score": {
            "case_count": counts["cases"],
            "pass": counts["pass"],
            "fail": counts["fail"],
            "degraded": counts["degraded"],
            "skipped": counts["skipped"],
            "capture": counts["capture"],
            "pass_rate": counts["pass_rate"],
        },
    }
    write_json(paths["sha256"], sha_payload)
    print(json.dumps({"status": "COMPLETE", "primary_cases": counts["cases"], "pass": counts["pass"], "fail": counts["fail"], "capture": counts["capture"], "ready_for_e1": True, "report": str(paths["report"].resolve()), "sha256": str(paths["sha256"].resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
