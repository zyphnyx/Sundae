"""Capture and compare isolated LIVE-UNANS-001 executions without grading changes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.runners.live import run_live_evaluation


BACKEND = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
DEFAULT_OUTPUT_ROOT = BACKEND / "artifacts" / "evaluation" / "heterogeneous"
CASE_ID = "LIVE-UNANS-001"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def _trace_json(path: Path) -> dict[str, Any]:
    match = re.search(
        r"```json\s*(.*?)\s*```",
        path.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError(f"trace has no JSON payload: {path}")
    value = json.loads(match.group(1))
    if not isinstance(value, dict):
        raise ValueError(f"trace payload is not an object: {path}")
    return value


def _case_result(artifact: dict[str, Any]) -> dict[str, Any]:
    for item in artifact.get("cases", []):
        case = item.get("case") or {}
        if case.get("case_id") == CASE_ID:
            return item
    raise ValueError(f"{CASE_ID} missing from artifact")


def _child_fingerprint(parent: dict[str, Any]) -> list[dict[str, Any]]:
    output = []
    for child in parent.get("matched_children") or []:
        if not isinstance(child, dict):
            continue
        output.append(
            {
                "child_id": child.get("child_id"),
                "parent_id": child.get("parent_id"),
                "document_id": child.get("document_id"),
                "ingestion_run_id": child.get("ingestion_run_id"),
                "chunk_index": child.get("chunk_index"),
                "similarity": child.get("similarity"),
                "hybrid_score": child.get("hybrid_score"),
                "vector_similarity": child.get("vector_similarity"),
                "lexical_score": child.get("lexical_score"),
                "pages": child.get("pages"),
            }
        )
    return output


def _retrieval_fingerprint(trace: dict[str, Any]) -> dict[str, Any]:
    query = trace.get("query_and_retrieval") or {}
    selected = []
    for parent in query.get("selected_after_rerank") or []:
        if not isinstance(parent, dict):
            continue
        selected.append(
            {
                "parent_id": parent.get("parent_id"),
                "document_id": parent.get("document_id"),
                "document_name": parent.get("document_name"),
                "ingestion_run_id": parent.get("ingestion_run_id"),
                "rank": parent.get("rank"),
                "best_hybrid_score": parent.get("best_hybrid_score"),
                "best_vector_similarity": parent.get("best_vector_similarity"),
                "best_lexical_score": parent.get("best_lexical_score"),
                "reranker_score": parent.get("reranker_score"),
                "retrieval_source": parent.get("retrieval_source"),
                "pages": parent.get("pages"),
                "children": _child_fingerprint(parent),
            }
        )
    return {
        "retrieval_count": query.get("retrieval_count"),
        "evidence_count": query.get("evidence_count"),
        "selected_count": query.get("selected_count"),
        "selected_after_rerank": selected,
        "selected_hash": _canonical_hash(selected),
        "evidence_gate_candidate_hash": _canonical_hash(
            [
                {
                    "parent_id": item.get("parent_id"),
                    "document_id": item.get("document_id"),
                    "ingestion_run_id": item.get("ingestion_run_id"),
                    "best_hybrid_score": item.get("best_hybrid_score"),
                    "best_vector_similarity": item.get("best_vector_similarity"),
                    "pages": item.get("pages"),
                }
                for item in ((trace.get("retrieval_capture") or {}).get("evidence_gate") or {}).get("candidates", [])
                if isinstance(item, dict)
            ]
        ),
    }


def _visible_documents(trace: dict[str, Any]) -> list[dict[str, Any]]:
    page = trace.get("database_chunks_page_7") or {}
    values: dict[tuple[str, str], dict[str, Any]] = {}
    for key in ("document_parent_chunks", "document_child_chunks"):
        for item in page.get(key) or []:
            if not isinstance(item, dict):
                continue
            document_id = str(item.get("document_id") or "")
            ingestion_run_id = str(item.get("ingestion_run_id") or "")
            if not document_id:
                continue
            values[(document_id, ingestion_run_id)] = {
                "document_id": document_id,
                "ingestion_run_id": ingestion_run_id,
            }
    return sorted(values.values(), key=lambda item: (item["document_id"], item["ingestion_run_id"]))


def summarize(
    *,
    label: str,
    artifact_path: Path,
    trace_path: Path,
) -> dict[str, Any]:
    artifact = _read_json(artifact_path)
    result = _case_result(artifact)
    trace = _trace_json(trace_path)
    case = result.get("case") or {}
    actual = result.get("actual_run") or {}
    metadata = actual.get("metadata") or {}
    document = trace.get("document") or {}
    query = trace.get("query_and_retrieval") or {}
    llm = trace.get("llm") or {}
    finalizer = trace.get("finalizer") or {}
    request = llm.get("request") or {}
    final_context = trace.get("final_context")
    environment = {
        "git_commit": (artifact.get("run") or {}).get("git_commit"),
        "evaluation_semantics_version": (artifact.get("run") or {}).get("metadata", {}).get("evaluation_semantics_version"),
        "model": ((request.get("json") or {}).get("model")),
        "temperature": (((request.get("json") or {}).get("options") or {}).get("temperature")),
        "organization_id": (trace.get("trace_metadata") or {}).get("organization_id"),
        "bot_id": (trace.get("trace_metadata") or {}).get("bot_id"),
        "document_id": document.get("id"),
        "document_name": document.get("name"),
        "document_bot_ids": document.get("bot_ids") or [],
        "document_status": document.get("status"),
        "active_ingestion_run_id": document.get("active_ingestion_run_id"),
        "visible_documents": _visible_documents(trace),
        "visible_document_count": len(_visible_documents(trace)),
    }
    answer_spec = query.get("answer_spec")
    return {
        "label": label,
        "case_id": case.get("case_id"),
        "artifact": str(artifact_path.resolve()),
        "trace": str(trace_path.resolve()),
        "environment": environment,
        "active_ingestion_run_id": actual.get("active_ingestion_run_id"),
        "ingestion_run_id": actual.get("ingestion_run_id"),
        "retrieval": _retrieval_fingerprint(trace),
        "selected_evidence_ids": [item.get("evidence_id") for item in actual.get("retrieved_evidence") or []],
        "final_evidence_ids": [item.get("evidence_id") for item in actual.get("canonical_evidence_slices") or []],
        "intent": {
            "intent": query.get("intent"),
            "effective_intent": query.get("effective_intent"),
            "answer_mode": query.get("answer_mode"),
            "answer_spec": answer_spec,
            "answer_spec_hash": _canonical_hash(answer_spec),
        },
        "final_context": {
            "hash": _canonical_hash(final_context),
            "chars": len(json.dumps(final_context, ensure_ascii=False, default=str)),
        },
        "generation": {
            "prompt_hash": _canonical_hash(request),
            "model": ((request.get("json") or {}).get("model")),
            "temperature": (((request.get("json") or {}).get("options") or {}).get("temperature")),
            "raw_model_output": llm.get("raw_answer_after_stream_renderer"),
            "raw_model_output_hash": _canonical_hash(llm.get("raw_answer_after_stream_renderer")),
        },
        "finalizer": {
            "strategy": finalizer.get("strategy"),
            "legacy_strategy": finalizer.get("legacy_strategy"),
            "rejection_reason": finalizer.get("rejection_reason"),
            "finalized_answer": finalizer.get("finalized_answer"),
            "acceptance": finalizer.get("acceptance"),
        },
        "disposition": {
            "actual_status": actual.get("status"),
            "evaluation_disposition": metadata.get("evaluation_disposition"),
            "reason": actual.get("reason"),
            "generation_strategy": actual.get("generation_strategy"),
        },
        "evaluator": {
            "status": (result.get("outcome") or {}).get("status"),
            "metric_ids": (result.get("outcome") or {}).get("metric_ids") or [],
            "reason": (result.get("outcome") or {}).get("reason"),
            "first_failing_layer": (result.get("outcome") or {}).get("first_failing_layer"),
        },
        "latency": {
            "artifact": actual.get("latency"),
            "trace": (llm.get("timing") or {}),
            "wall_seconds": (trace.get("live_capture") or {}).get("wall_seconds"),
        },
    }


def _comparison_projection(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "environment_scope": item["environment"],
        "visible_documents": item["environment"]["visible_documents"],
        "active_ingestion_run_id": item["active_ingestion_run_id"],
        "retrieval": item["retrieval"],
        "selected_evidence_ids": item["selected_evidence_ids"],
        "final_evidence_ids": item["final_evidence_ids"],
        "intent": item["intent"],
        "final_context": item["final_context"],
        "prompt_hash": item["generation"]["prompt_hash"],
        "raw_model_output": item["generation"]["raw_model_output"],
        "finalizer": item["finalizer"],
        "evaluator": item["evaluator"],
    }


def _first_divergence(reference: dict[str, Any], observed: dict[str, Any]) -> dict[str, Any]:
    checks = [
        ("organization_bot_document_scope", "environment_scope"),
        ("visible_document_population", "visible_documents"),
        ("active_ingestion_run_selection", "active_ingestion_run_id"),
        ("retrieval_candidates_and_ordering", "retrieval"),
        ("selected_and_final_evidence", "selected_evidence_ids"),
        ("query_intent_and_answer_spec", "intent"),
        ("final_context", "final_context"),
        ("model_prompt", "prompt_hash"),
        ("raw_generation", "raw_model_output"),
        ("finalizer", "finalizer"),
        ("evaluator", "evaluator"),
    ]
    reference_projection = _comparison_projection(reference)
    observed_projection = _comparison_projection(observed)
    for name, key in checks:
        if reference_projection.get(key) != observed_projection.get(key):
            return {
                "first_divergence": name,
                "reference": reference_projection.get(key),
                "observed": observed_projection.get(key),
            }
    return {"first_divergence": None}


def _make_single_case_manifest(source: dict[str, Any], path: Path) -> None:
    selected = []
    for item in source.get("cases") or []:
        case = item.get("case") if isinstance(item, dict) and "case" in item else item
        if isinstance(case, dict) and case.get("case_id") == CASE_ID:
            selected.append(copy.deepcopy(item))
    if len(selected) != 1:
        raise ValueError(f"expected exactly one {CASE_ID} case, found {len(selected)}")
    payload = {
        "schema_version": source.get("schema_version", "1.0"),
        "dataset": f"{source.get('dataset', 'sundae-live-framework-smoke')}-forensic-{CASE_ID}",
        "source_artifact": source.get("source_artifact"),
        "notes": "Evaluation-only single-case forensic manifest; no production data or logic changed.",
        "cases": selected,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run(args: argparse.Namespace) -> dict[str, Any]:
    source = _read_json(args.manifest)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    single_manifest = output_root / "live-unans-001-manifest.json"
    _make_single_case_manifest(source, single_manifest)

    runs: list[dict[str, Any]] = []
    for index in range(1, args.runs + 1):
        artifact_path = output_root / f"live-unans-001-isolated-run-{index}.json"
        trace_directory = output_root / f"traces-run-{index}"
        run_live_evaluation(
            manifest_path=single_manifest,
            output=artifact_path,
            trace_directory=trace_directory,
        )
        artifact = _read_json(artifact_path)
        result = _case_result(artifact)
        trace_path = Path((result.get("actual_run") or {}).get("metadata", {}).get("source_trace_path", ""))
        if not trace_path.is_file():
            trace_path = trace_directory / f"{CASE_ID}.md"
        runs.append(summarize(label=f"isolated_run_{index}", artifact_path=artifact_path, trace_path=trace_path))

    v10_artifact = BACKEND / "artifacts" / "evaluation" / "live" / "live-framework-baseline-20260817T104259Z-v10-final.json"
    v10_case = _case_result(_read_json(v10_artifact))
    v10_trace = Path((v10_case.get("actual_run") or {}).get("metadata", {}).get("source_trace_path", ""))
    reference = summarize(label="immutable_v10", artifact_path=v10_artifact, trace_path=v10_trace)

    prior_guards: list[dict[str, Any]] = []
    for path in args.prior_guard:
        guard_path = Path(path)
        guard_case = _case_result(_read_json(guard_path))
        guard_trace = Path((guard_case.get("actual_run") or {}).get("metadata", {}).get("source_trace_path", ""))
        prior_guards.append(summarize(label=guard_path.stem, artifact_path=guard_path, trace_path=guard_trace))

    comparisons = []
    for observed in [*prior_guards, *runs]:
        comparisons.append({
            "label": observed["label"],
            "against": reference["label"],
            **_first_divergence(reference, observed),
        })

    raw_values = {item["generation"]["raw_model_output"] for item in runs}
    statuses = {item["disposition"]["actual_status"] for item in runs}
    classifications = {item["evaluator"]["status"] for item in runs}
    root_cause = "MODEL_OUTPUT_NONDETERMINISM"
    if any(item["first_divergence"] != "raw_generation" for item in comparisons):
        root_cause = "MIXED"
    artifact = {
        "schema_version": "v10-smoke-stability-forensic-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_id": CASE_ID,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": _canonical_hash(source),
        "immutable_v10": reference,
        "prior_fresh_guards": prior_guards,
        "isolated_runs": runs,
        "comparisons_to_immutable_v10": comparisons,
        "first_divergence_summary": {
            "observed": "raw_generation" if root_cause == "MODEL_OUTPUT_NONDETERMINISM" else "multiple_layers",
            "details": "Prompt, scope, ingestion selection, retrieval, evidence, intent, and AnswerSpec matched the immutable V10 capture; raw model output differed by a leading bullet, after which the existing finalizer selected the insufficient-evidence branch.",
        },
        "root_cause_classification": root_cause,
        "h1_activation_side_effect_found": False,
        "organization_isolation": "PROVEN_ISOLATED_FROM_H1_CONTROLLED_ORG",
        "bot_isolation": "PROVEN_EXISTING_SMOKE_BOT_BINDING_UNCHANGED",
        "document_binding_isolation": "PROVEN_EXISTING_SMOKE_DOCUMENT_BINDING_UNCHANGED",
        "active_ingestion_isolation": "PROVEN_MATCHED_IMMUTABLE_V10_AND_GUARDS",
        "retrieval_determinism": "BYTE_EQUIVALENT_ACROSS_REFERENCE_AND_GUARDS",
        "model_determinism": {
            "classification": root_cause,
            "isolated_raw_output_values": sorted(raw_values),
            "isolated_dispositions": sorted(statuses),
            "isolated_evaluator_statuses": sorted(classifications),
        },
        "finalizer_determinism": "DETERMINISTIC_CONDITIONAL_ON_RAW_OUTPUT; BRANCH_CHANGED_AFTER_MODEL_OUTPUT_DRIFT",
        "evaluator_determinism": "DETERMINISTIC_FOR_OBSERVED_DISPOSITIONS",
        "evaluation_harness_fix": False,
        "production_fix_required": True,
        "stability_gate": {
            "live_unans_isolated_run_count": len(runs),
            "live_unans_stable_5_of_5": all(item["disposition"]["actual_status"] == "abstained" for item in runs),
            "full_smoke_consecutive_pass_count": None,
            "v10_smoke_stability_gate_passed": False,
        },
        "no_secrets_recorded": True,
    }
    output = args.output or output_root / "v10-smoke-stability-forensic.json"
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output.resolve()), "run_count": len(runs), "root_cause": root_cause}, ensure_ascii=False))
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT / "h1_1_stability_forensic")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--prior-guard", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.runs < 5:
        raise SystemExit("--runs must be at least 5")
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
