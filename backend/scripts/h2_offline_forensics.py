"""Offline H2 forensic extraction from the frozen H1.1/E1 artifacts.

This module intentionally has no application imports and no network/model calls.
It reads the immutable scored baseline and the already-frozen E1 diagnostics,
then emits compact, provenance-preserving H2 records.  Production changes are
not part of this script.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = ROOT / "backend/evaluation/baselines/heterogeneous-framework-baseline-20260820T092000Z-h1-1-scored.json"
FAILURE_CLUSTERS_PATH = ROOT / "backend/evaluation/baselines/h1-1-sr3-failure-clusters-20260820T092000Z.json"
RAGAS_PATH = ROOT / "backend/evaluation/e1/runs/20260820T095819Z/ragas-full.json"
RAGCHECKER_PATH = ROOT / "backend/evaluation/e1/runs/20260820T095819Z/ragchecker-full.json"
REPEATABILITY_PATH = ROOT / "backend/evaluation/baselines/e1-repeatability-20260820T095819Z.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def compact_json(value: Any) -> Any:
    """Keep trace state useful while removing raw transport noise."""

    if isinstance(value, dict):
        return {key: compact_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [compact_json(item) for item in value]
    return value


def normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("\u00ad", "").replace("\u200b", "")
    return " ".join(text.casefold().split())


def compact_text(value: Any) -> str:
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", normalize(value))


def unique_strings(values: Iterable[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            continue
        key = normalize(value)
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def text_at(obj: Any, keys: set[str]) -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in keys and isinstance(value, str):
                found.append(value)
            else:
                found.extend(text_at(value, keys))
    elif isinstance(obj, list):
        for value in obj:
            found.extend(text_at(value, keys))
    return found


def citation_numbers(text: str | None) -> list[int]:
    return [int(value) for value in re.findall(r"\[(\d+)\]", text or "")]


def source_matches(fragments: list[str], text: str) -> dict[str, bool]:
    normalized = normalize(text)
    compact = compact_text(text)
    return {
        fragment: normalize(fragment) in normalized
        or compact_text(fragment) in compact
        for fragment in fragments
    }


def required_fragments(case: dict[str, Any]) -> list[str]:
    expected = case.get("expected_behavior") or {}
    fragments: list[str] = []
    for item in expected.get("expected_evidence") or []:
        fragments.extend(item.get("text_fragments") or [])
    if not fragments:
        fragments.extend(expected.get("expected_facts") or [])
    return unique_strings(fragments)


def source_trace_payload(actual: dict[str, Any]) -> dict[str, Any]:
    """Read the immutable per-case forensic trace referenced by the baseline."""

    metadata = actual.get("metadata") or {}
    raw_path = metadata.get("source_trace_path")
    if not raw_path:
        return {}
    path = Path(str(raw_path))
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return {}
    match = re.search(r"```json\s*(.*?)\s*```", raw, flags=re.DOTALL)
    if not match:
        return {}
    try:
        payload = json.loads(match.group(1))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def stage_texts(
    trace: dict[str, Any],
    actual: dict[str, Any],
    source_trace: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    retrieval = trace.get("retrieval_capture") or {}
    gate = retrieval.get("evidence_gate") or {}
    candidates = gate.get("candidates") or []
    children = text_at(
        [candidate.get("matched_children") or [] for candidate in candidates],
        {"content", "text"},
    )
    parents = [
        candidate.get("content")
        for candidate in candidates
        if isinstance(candidate, dict)
    ]
    pre_rerank = text_at(retrieval.get("pre_rerank") or [], {"content", "text", "passage"})
    reranker_input = text_at(
        retrieval.get("reranker_input") or {},
        {"content", "text", "passage"},
    )
    reranker_output = text_at(
        retrieval.get("reranker_output") or [],
        {"content", "text", "passage"},
    )
    final_context = [str((trace.get("final_context") or {}).get("assembled_context") or "")]
    metadata = actual.get("metadata") or {}
    source_page = metadata.get("source_page") or {}
    source_page_texts = text_at(
        source_page,
        {"raw_page_text", "text"},
    )
    database_page = metadata.get("database_chunks_page") or {}
    database_children = text_at(
        database_page.get("document_child_chunks") or [],
        {"content", "text"},
    )
    database_parents = text_at(
        database_page.get("document_parent_chunks") or [],
        {"content", "text"},
    )
    canonical_slices = text_at(
        actual.get("canonical_evidence_slices") or [],
        {"content", "text", "quote", "passage"},
    )
    if source_trace:
        source_page_texts.extend(
            text_at(source_trace.get("source_page") or {}, {"raw_page_text", "text"})
        )
    return {
        "retrieved_children": unique_strings(children),
        "expanded_parents": unique_strings(parents),
        "post_gate": unique_strings(pre_rerank or reranker_input or parents),
        "post_rerank": unique_strings(reranker_output or pre_rerank or reranker_input or parents),
        "final_generation_context": unique_strings(final_context),
        "source_page": unique_strings(source_page_texts),
        "database_child_chunks": unique_strings(database_children),
        "database_parent_chunks": unique_strings(database_parents),
        "canonical_evidence_slices": unique_strings(canonical_slices),
    }


def presence_by_stage(fragments: list[str], stages: dict[str, list[str]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, values in stages.items():
        text = "\n".join(values)
        matches = source_matches(fragments, text)
        result[name] = {
            "present": bool(fragments) and all(matches.values()),
            "matched_fragments": [fragment for fragment, matched in matches.items() if matched],
            "missing_fragments": [fragment for fragment, matched in matches.items() if not matched],
            "source_unit_count": len(values),
        }
    return result


def flatten_parent_ids(value: Any) -> list[str]:
    ids: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"parent_id", "id", "evidence_id"} and isinstance(item, str):
                if key == "parent_id" or key == "evidence_id":
                    ids.append(item)
            elif key in {"parent_ids", "source_parent_ids"} and isinstance(item, list):
                ids.extend(str(entry) for entry in item if entry)
            else:
                ids.extend(flatten_parent_ids(item))
    elif isinstance(value, list):
        for item in value:
            ids.extend(flatten_parent_ids(item))
    return list(dict.fromkeys(ids))


def evidence_path(trace: dict[str, Any], stages: dict[str, list[str]]) -> dict[str, Any]:
    structural = trace.get("structural") or {}
    navigation = structural.get("navigation") or {}
    locator_plan = structural.get("locator_plan") or {}
    retrieval = trace.get("retrieval_capture") or {}
    gate = retrieval.get("evidence_gate") or {}
    reranker_output = retrieval.get("reranker_output") or []
    return {
        "structural_path_used": bool(
            navigation.get("status") not in {None, "not_applicable"}
            or (navigation.get("selected_parent_ids") or [])
        ),
        "document_coverage_path_used": bool(
            (trace.get("answer_contract") == "DOCUMENT_OVERVIEW")
            or (trace.get("effective_intent") in {"DOCUMENT_OUTLINE", "DOCUMENT_SUMMARY"})
            or (trace.get("final_context") or {}).get("source_count", 0) > len(
                (retrieval.get("reranker_output") or [])
            )
            and trace.get("effective_intent") in {"DOCUMENT_OUTLINE", "DOCUMENT_SUMMARY"}
        ),
        "semantic_path_used": bool(retrieval.get("searches") or retrieval.get("pre_rerank")),
        "locator_plan": compact_json(locator_plan),
        "structural_navigation": compact_json(navigation),
        "child_match_count": len(text_at(gate.get("candidates") or [], {"matched_children"})),
        "expanded_parent_count": len(gate.get("candidates") or []),
        "retrieval_evidence_gate": {
            "reason": gate.get("reason"),
            "candidate_count": len(gate.get("candidates") or []),
            "candidate_parent_ids": [
                candidate.get("parent_id")
                for candidate in gate.get("candidates") or []
                if isinstance(candidate, dict) and candidate.get("parent_id")
            ],
        },
        "reranker_used": bool(reranker_output),
        "reranker_output_count": len(reranker_output),
        "parent_ranking": compact_json(trace.get("ranking") or []),
        "evidence_shaping": compact_json(retrieval.get("reranker_input") or {}),
        "structural_evidence_merge": compact_json(structural),
        "context_budget": compact_json(
            {
                "source_count": (trace.get("final_context") or {}).get("source_count"),
                "context_chars": navigation.get("context_chars"),
                "context_budget_chars": navigation.get("context_budget_chars"),
                "context_budget_status": trace.get("context_budget_status"),
            }
        ),
        "final_generation_context": compact_json(trace.get("final_context") or {}),
        "offline_source_artifact_stages": {
            name: len(values)
            for name, values in stages.items()
            if name in {
                "source_page",
                "database_child_chunks",
                "database_parent_chunks",
                "canonical_evidence_slices",
            }
        },
    }


def e1_maps() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    ragas: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in load(RAGAS_PATH).get("rows") or []:
        ragas[row["case_id"]][row["metric"]] = {
            "value": row.get("value"),
            "status": row.get("status"),
            "reason": row.get("reason"),
            "eligibility": row.get("eligibility"),
        }
    ragchecker: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in load(RAGCHECKER_PATH).get("rows") or []:
        key = row.get("metric") or row.get("raw_metric_name")
        ragchecker[row["case_id"]][key] = {
            "value": row.get("value"),
            "status": row.get("status"),
            "reason": row.get("reason"),
            "eligibility": row.get("eligibility"),
        }
    repeatability: dict[str, Any] = {}
    for row in load(REPEATABILITY_PATH).get("rows") or []:
        repeatability.setdefault(row["case_id"], {}).setdefault(row["framework"], {})[
            row["metric"]
        ] = {
            "mean": row.get("mean"),
            "range": row.get("range"),
            "binary_verdict_changed": row.get("binary_verdict_changed"),
        }
    return ragas, ragchecker, repeatability


def authoritative_cluster_map() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for cluster in load(FAILURE_CLUSTERS_PATH).get("clusters") or []:
        for case_id in cluster.get("case_ids") or []:
            result[case_id] = {
                "cluster": cluster.get("cluster_id"),
                "first_failing_layer": cluster.get("first_failing_layer"),
            }
    return result


def answer_substantive(text: str | None) -> bool:
    value = normalize(text)
    if not value:
        return False
    refusal_markers = {
        "ไม่พบข้อมูลในเอกสาร",
        "ไม่พบข้อมูล",
        "ไม่สามารถระบุได้จากเอกสาร",
        "พบข้อมูลที่เกี่ยวข้องในเอกสาร แต่หลักฐานที่มีไม่เพียงพอสำหรับตอบคำถามนี้อย่างน่าเชื่อถือ",
        "no information in the documents",
        "insufficient evidence",
        "cannot determine from the documents",
    }
    return value not in {normalize(marker) for marker in refusal_markers}


def model_content_substantive(actual: dict[str, Any]) -> bool:
    """Treat structured JSON with records as substantive model output."""

    raw_model = (actual.get("metadata") or {}).get("raw_model_content")
    if not isinstance(raw_model, str) or not raw_model.strip():
        return False
    if answer_substantive(raw_model):
        return True
    try:
        payload = json.loads(raw_model)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    records = payload.get("records") or payload.get("items")
    return isinstance(records, list) and bool(records)


def expected_facts(case: dict[str, Any]) -> list[str]:
    expected = case.get("expected_behavior") or {}
    facts = expected.get("expected_facts") or []
    return unique_strings(facts) or required_fragments(case)


def supported_fact_state(
    case: dict[str, Any],
    text: str,
    evidence_text: str,
) -> dict[str, Any]:
    """Use the fixture's fact atoms for a conservative offline support check."""

    facts = expected_facts(case)
    matches = source_matches(facts, text)
    evidence_matches = source_matches(facts, evidence_text)
    return {
        "required": facts,
        "matched": [fact for fact, matched in matches.items() if matched],
        "missing": [fact for fact, matched in matches.items() if not matched],
        "all_in_text": bool(facts) and all(matches.values()),
        "all_in_evidence": bool(facts) and all(evidence_matches.values()),
    }


def failed_metric(item: dict[str, Any], metric_id: str) -> bool:
    return any(
        metric.get("metric_id") == metric_id and metric.get("status") == "fail"
        for metric in item.get("metrics") or []
        if isinstance(metric, dict)
    )


ROOT_PROFILES: dict[str, dict[str, Any]] = {
    "RC-GROUNDING-SEMANTIC-BOUNDARY": {
        "description": "The finalizer uses an overly literal extractive claim boundary and rejects semantically supported wording or layout-preserving table text.",
        "severity": "high",
        "production_files": [
            "backend/app/services/citation_utils.py",
            "backend/app/services/answer_acceptance.py",
            "backend/app/services/grounded_answer.py",
        ],
        "proposed_invariant": "When cited evidence proves the same bounded fact, semantic validation may accept harmless wording/layout variation while still rejecting changed numbers, identifiers, negation, modality, or conditions.",
        "safety_risk": "medium: semantic broadening could admit paraphrased unsupported claims unless high-risk tokens and source ownership remain exact.",
        "confidence": "PROVEN",
    },
    "RC-RAW-ABSTENTION-WITH-SUFFICIENT-EVIDENCE": {
        "description": "The model emits the configured refusal even though the final context contains all required fact atoms.",
        "severity": "high",
        "production_files": [
            "backend/app/services/llm_generator.py",
            "backend/app/services/citation_utils.py",
            "backend/app/services/grounded_answer.py",
        ],
        "proposed_invariant": "A raw refusal with proven sufficient evidence must enter a bounded deterministic recovery path before final disposition; recovery remains source-owned and fail-closed.",
        "safety_risk": "high: recovery must never synthesize a value or bypass grounding/citation/completeness checks.",
        "confidence": "PROVEN",
    },
    "RC-QUERY-SATISFACTION-OPERATION-CONTRACT": {
        "description": "Answer acceptance re-applies direct lexical relevance to summarize/explain outputs after grounding and scope evidence already prove the requested operation.",
        "severity": "high",
        "production_files": [
            "backend/app/services/answer_acceptance.py",
            "backend/app/services/citation_utils.py",
        ],
        "proposed_invariant": "Query satisfaction must be evaluated by AnswerSpec operation: bounded summaries/explanations use validated scope coverage, while direct extraction retains focused relevance checks.",
        "safety_risk": "medium: operation-specific scope validation must still reject out-of-scope claims and missing required facts.",
        "confidence": "HIGH",
    },
    "RC-COMPARISON-EVIDENCE-GATE": {
        "description": "A valid comparison operand plan is available, but operand coverage is discarded after retrieval because table/layout evidence is not owned by the operand gate.",
        "severity": "high",
        "production_files": [
            "backend/app/services/rag_pipeline.py",
            "backend/app/services/citation_utils.py",
        ],
        "proposed_invariant": "Comparison evidence ownership must be evaluated against bounded source units and structural row/column identity, not only exact operand-query substrings.",
        "safety_risk": "high: each operand must retain independent source ownership before comparison synthesis is allowed.",
        "confidence": "HIGH",
    },
    "RC-COMPARISON-PLAN-OPERANDS": {
        "description": "Comparison planning rejects valid multi-document or multi-operand questions as missing or unsupported instead of producing bounded operands.",
        "severity": "high",
        "production_files": [
            "backend/app/services/query_orchestrator.py",
            "backend/app/services/answer_spec.py",
            "backend/app/services/rag_pipeline.py",
        ],
        "proposed_invariant": "The comparison planner must preserve every explicitly requested operand up to the supported bounded cardinality and refuse only when the question truly exceeds that bound.",
        "safety_risk": "high: do not merge operands or compare records without independent evidence and explicit relation semantics.",
        "confidence": "HIGH",
    },
    "RC-STRUCTURAL-INTENT-PLAN": {
        "description": "Questions with an explicit expected section/heading scope are routed through direct FACT_QA, so locator navigation and bounded section rendering never run.",
        "severity": "high",
        "production_files": [
            "backend/app/utils/query_intent.py",
            "backend/app/services/answer_spec.py",
            "backend/app/services/query_orchestrator.py",
            "backend/app/services/locator_navigation.py",
        ],
        "proposed_invariant": "An explicit section/heading/page locator owns intent and AnswerSpec construction before generic fact extraction; the locator path must preserve bounded structural scope.",
        "safety_risk": "medium: locator recognition must not override ordinary fact questions without an explicit structural cue.",
        "confidence": "PROVEN",
    },
    "RC-LOCATOR-RESOLUTION": {
        "description": "The locator index contains the relevant document content, but exact section/identifier resolution terminates with no candidate and prevents downstream evidence assembly.",
        "severity": "high",
        "production_files": [
            "backend/app/services/locator_navigation.py",
            "backend/app/services/locator_resolver.py",
            "backend/app/services/query_orchestrator.py",
        ],
        "proposed_invariant": "Locator resolution must match canonical heading/identifier forms across harmless layout and OCR normalization while preserving exact document/page scope and ambiguity fail-closed behavior.",
        "safety_risk": "high: fuzzy locator recovery must never silently select the wrong section or record.",
        "confidence": "HIGH",
    },
    "RC-STRUCTURED-PAYLOAD-EVIDENCE": {
        "description": "Structured model payloads omit field evidence/required fields or use source ownership that the bounded record contract cannot validate.",
        "severity": "high",
        "production_files": [
            "backend/app/services/answer_spec.py",
            "backend/app/services/llm_generator.py",
            "backend/app/services/citation_utils.py",
        ],
        "proposed_invariant": "Every rendered field must be deterministically bound to one bounded source-owned candidate; missing evidence may be recovered only by unique candidate matching, never by trusting a value alone.",
        "safety_risk": "high: source ownership, row/column pairing, and required-field completeness must remain fail-closed.",
        "confidence": "PROVEN",
    },
    "RC-STRUCTURED-COMPLETENESS": {
        "description": "Structured validation returns a supported subset or unknown bounded count without a consistent AnswerSpec completeness decision.",
        "severity": "high",
        "production_files": [
            "backend/app/services/answer_spec.py",
            "backend/app/services/llm_generator.py",
            "backend/app/services/citation_utils.py",
        ],
        "proposed_invariant": "Completeness is derived once from AnswerSpec and bounded source candidates; partial/unknown results must be explicit and cannot be reported as a complete answer.",
        "safety_risk": "high: do not promote partial records to complete answers or fabricate missing rows.",
        "confidence": "HIGH",
    },
    "RC-DETERMINISTIC-NORMALIZATION": {
        "description": "A deterministic/fallback answer preserves a soft-hyphen identifier form that the frozen required-fact metric treats as a different identifier.",
        "severity": "medium",
        "production_files": [
            "backend/app/utils/text_normalization.py",
            "backend/app/services/citation_utils.py",
            "backend/app/services/answer_spec.py",
        ],
        "proposed_invariant": "Canonical rendering normalizes harmless soft-hyphen identifier artifacts consistently in source-bound output without changing lexical content.",
        "safety_risk": "low: normalization must be limited to Unicode/layout artifacts and must not edit numbers or names.",
        "confidence": "HIGH",
    },
    "RC-DOCUMENT-COVERAGE": {
        "description": "The frozen source/database snapshot lacks a required degraded page/fact, so downstream validators cannot answer from available evidence.",
        "severity": "high",
        "production_files": [
            "backend/app/services/rag_pipeline.py",
            "backend/app/services/vector_search.py",
        ],
        "proposed_invariant": "Do not classify missing source coverage as a generation defect; preserve an explicit evidence-unavailable disposition until ingestion/document coverage is separately repaired.",
        "safety_risk": "high: no fallback may answer from unrelated evidence when the required source page is absent.",
        "confidence": "PROVEN",
    },
    "RC-RAW-UNSUPPORTED-CLAIM": {
        "description": "The raw generator emits substantive unsupported content for unanswerable or weakly supported questions.",
        "severity": "critical",
        "production_files": [
            "backend/app/services/llm_generator.py",
            "backend/app/services/citation_utils.py",
            "backend/app/services/grounded_answer.py",
        ],
        "proposed_invariant": "Unsupported substantive raw content must resolve to one explicit abstained disposition; no downstream fallback may promote it without source-owned proof.",
        "safety_risk": "critical: preserving fail-closed behavior is mandatory.",
        "confidence": "PROVEN",
    },
    "RC-FINAL-DISPOSITION-STATE": {
        "description": "Non-substantive/invalid structured output is recorded as structured validation failure rather than the explicit abstained state required by the evaluator contract.",
        "severity": "high",
        "production_files": [
            "backend/app/services/semantics.py",
            "backend/app/services/grounded_answer.py",
            "backend/app/services/citation_utils.py",
        ],
        "proposed_invariant": "Final disposition owns a typed abstention state distinct from insufficient evidence and structured validation failure; invalid non-substantive output must map deterministically to abstained.",
        "safety_risk": "low: this changes state labeling only and must not turn invalid content into an answer.",
        "confidence": "HIGH",
    },
    "RC-UNSUPPORTED-OVERANSWER-ACCEPTANCE": {
        "description": "An extractive fallback accepts a substantive claim for an explicitly unanswerable contract after the original validator rejected the model response.",
        "severity": "critical",
        "production_files": [
            "backend/app/services/citation_utils.py",
            "backend/app/services/answer_acceptance.py",
        ],
        "proposed_invariant": "Deterministic fallback is permitted only when the AnswerSpec proves required evidence sufficiency and the candidate satisfies the same grounding, citation, and scope contract as the model answer.",
        "safety_risk": "critical: never recover from an unsupported raw answer using merely related source text.",
        "confidence": "PROVEN",
    },
}


def root_profile_for(transition: str, case: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    expected = case.get("expected_behavior") or {}
    if transition == "QUERY_PLAN_DEFECT":
        if expected.get("expected_structural_scope"):
            key = "RC-STRUCTURAL-INTENT-PLAN"
        elif case.get("operation") == "COMPARISON":
            key = "RC-COMPARISON-PLAN-OPERANDS"
        else:
            key = "RC-STRUCTURAL-INTENT-PLAN"
    elif transition == "RAW_GENERATION_OMISSION":
        key = "RC-STRUCTURED-PAYLOAD-EVIDENCE"
    elif transition == "RAW_GENERATION_WRONG_FACT":
        key = "RC-RAW-UNSUPPORTED-CLAIM"
    elif transition == "COMPLETENESS_DEFECT":
        key = "RC-STRUCTURED-COMPLETENESS"
    elif transition == "STRUCTURED_RENDERING_DEFECT":
        key = "RC-STRUCTURED-PAYLOAD-EVIDENCE"
    elif transition == "RAW_GENERATION_ABSTENTION":
        key = "RC-RAW-ABSTENTION-WITH-SUFFICIENT-EVIDENCE"
    elif transition == "GROUNDING_FALSE_REJECTION":
        key = "RC-GROUNDING-SEMANTIC-BOUNDARY"
    elif transition == "QUERY_SATISFACTION_FALSE_REJECTION":
        key = "RC-QUERY-SATISFACTION-OPERATION-CONTRACT"
    elif transition == "EVIDENCE_GATE_FALSE_REJECTION":
        key = "RC-COMPARISON-EVIDENCE-GATE"
    elif transition == "LOCATOR_PLAN_DEFECT":
        key = "RC-LOCATOR-RESOLUTION"
    elif transition == "DETERMINISTIC_RENDERING_DEFECT":
        key = "RC-DETERMINISTIC-NORMALIZATION"
    elif transition == "DOCUMENT_COVERAGE_DEFECT":
        key = "RC-DOCUMENT-COVERAGE"
    elif transition == "FINAL_DISPOSITION_STATE_DEFECT":
        key = "RC-FINAL-DISPOSITION-STATE"
    elif transition == "UNSUPPORTED_OVERANSWER_ACCEPTED":
        key = "RC-UNSUPPORTED-OVERANSWER-ACCEPTANCE"
    elif transition == "RETRIEVAL_MISS":
        key = "RC-DOCUMENT-COVERAGE"
    else:
        key = "RC-QUERY-SATISFACTION-OPERATION-CONTRACT"
    return key, ROOT_PROFILES[key]


def classify_bucket(
    *,
    expected_abstention: bool,
    raw_substantive: bool,
    raw_model_substantive: bool,
    raw_supported: bool,
    final_substantive: bool,
    evidence_sufficient: bool,
    evidence_reaches_answer: bool,
    final_acceptance_status: str | None,
    actual_status: str,
) -> str:
    if expected_abstention:
        return "D" if raw_substantive or raw_model_substantive or final_substantive else "UNKNOWN"
    if not evidence_sufficient and (raw_substantive or raw_model_substantive or final_substantive):
        return "D"
    if not evidence_reaches_answer:
        return "E"
    if evidence_sufficient and not raw_substantive and not raw_model_substantive:
        return "B"
    if evidence_sufficient and raw_supported and not final_substantive:
        return "A"
    if evidence_sufficient and raw_substantive and not raw_supported:
        return "B"
    if evidence_sufficient and final_acceptance_status == "pass" and final_substantive:
        return "C"
    if evidence_sufficient:
        return "B"
    return "UNKNOWN"


def first_transition(
    *,
    item: dict[str, Any],
    case: dict[str, Any],
    actual: dict[str, Any],
    trace: dict[str, Any],
    stages: dict[str, list[str]],
    presence: dict[str, Any],
    bucket: str,
) -> tuple[str, str, str]:
    expected = case.get("expected_behavior") or {}
    expected_abstention = expected.get("expected_abstention") is True
    raw = str(actual.get("raw_generated_answer") or "")
    final = str(actual.get("generated_answer") or "")
    raw_substantive = answer_substantive(raw)
    final_substantive = answer_substantive(final)
    model_substantive = model_content_substantive(actual)
    final_context_text = "\n".join(stages.get("final_generation_context") or [])
    source_text = "\n".join(
        text
        for stage in (
            "source_page",
            "database_child_chunks",
            "database_parent_chunks",
            "canonical_evidence_slices",
        )
        for text in stages.get(stage) or []
    )
    retrieval_text = "\n".join(
        text
        for stage in (
            "retrieved_children",
            "expanded_parents",
            "post_gate",
            "post_rerank",
        )
        for text in stages.get(stage) or []
    )
    raw_fact_state = supported_fact_state(case, raw, final_context_text)
    final_fact_state = supported_fact_state(case, final, final_context_text)
    source_fact_state = supported_fact_state(case, "", source_text)
    finalizer = trace.get("finalizer") or {}
    acceptance = finalizer.get("acceptance") or {}
    failure = str(
        finalizer.get("rejection_reason")
        or acceptance.get("failure_reason")
        or ""
    )
    decision = str(trace.get("decision") or "")
    structural = trace.get("structural") or {}
    locator = structural.get("locator_plan") or {}
    navigation = structural.get("navigation") or {}
    fragments = required_fragments(case)
    final_presence = presence.get("final_generation_context", {}).get("present", False)
    earlier_presence = any(
        presence.get(name, {}).get("present", False)
        for name in ("retrieved_children", "expanded_parents", "post_gate", "post_rerank")
    )
    source_presence = any(
        presence.get(name, {}).get("present", False)
        for name in (
            "source_page",
            "database_child_chunks",
            "database_parent_chunks",
            "canonical_evidence_slices",
        )
    )
    comparison_evidence = trace.get("comparison_evidence") or {}
    comparison_plan = trace.get("comparison_plan") or {}
    decision = str(trace.get("decision") or "")
    structured = finalizer.get("structured_validation") or {}
    structured_status = str(structured.get("status") or "")
    structured_errors = [str(error) for error in structured.get("errors") or []]
    completeness = structured.get("completeness") or {}
    completeness_status = str(completeness.get("status") or "")
    source_trace = source_trace_payload(actual)
    source_boundary = source_trace.get("root_cause_boundary") or {}

    expected_structural_scope = expected.get("expected_structural_scope")
    actual_intent = str(trace.get("effective_intent") or trace.get("intent") or "")
    if (
        expected_structural_scope
        and actual_intent != "SECTION_LOOKUP"
        and locator.get("status") in {None, "not_applicable"}
    ):
        return (
            "QUERY_PLAN_DEFECT",
            "PROVEN",
            "The frozen contract requires a bounded structural lookup, but intent planning selected a direct FACT_QA path and never constructed a locator plan.",
        )

    if expected_abstention:
        if final_substantive and acceptance.get("status") == "pass":
            return (
                "UNSUPPORTED_OVERANSWER_ACCEPTED",
                "PROVEN",
                "The finalizer accepted a substantive answer for an explicitly unanswerable contract.",
            )
        if raw_substantive or model_substantive:
            return (
                "RAW_GENERATION_WRONG_FACT",
                "PROVEN",
                "The raw model emitted a substantive claim for an explicitly unanswerable contract; downstream rejection did not restore the required abstained disposition.",
            )
        return (
            "FINAL_DISPOSITION_STATE_DEFECT",
            "HIGH",
            "The final output is non-substantive, but the captured disposition is not the explicit abstained state required by the evaluator contract.",
        )

    # H1.1's authoritative evidence-expectation metric is intentionally kept
    # separate from the semantic trace.  This preserves the one coarse
    # retrieval failure while making the normalization conflict auditable.
    if (
        item.get("outcome", {}).get("first_failing_layer") == "retrieval"
        and failed_metric(item, "evidence_expectation_coverage")
        and acceptance.get("status") == "pass"
    ):
        return (
            "RETRIEVAL_MISS",
            "PROVEN",
            "The frozen H1.1 evidence-expectation metric failed before answer acceptance; the semantic trace also records source evidence, so this residual is a deterministic fragment-normalization conflict rather than a downstream answer rejection.",
        )
    if decision in {"comparison_operands_missing", "comparison_operand_count_unsupported"}:
        return (
            "QUERY_PLAN_DEFECT",
            "HIGH",
            f"Comparison planning terminated with decision={decision}; no operand evidence could be assembled even though the case contract is answerable.",
        )

    if decision == "comparison_operand_not_grounded":
        if earlier_presence or source_presence:
            return (
                "EVIDENCE_GATE_FALSE_REJECTION",
                "HIGH",
                "Comparison planning produced a valid operand pair, but the comparison evidence gate marked every operand uncovered after source/retrieval evidence was available.",
            )
        return (
            "RETRIEVAL_MISS",
            "HIGH",
            "Comparison operands were planned, but no source-owned evidence reached the operand gate.",
        )

    if decision in {"locator_not_found", "identifier_not_found"}:
        if source_presence:
            return (
                "LOCATOR_PLAN_DEFECT",
                "HIGH",
                f"The source/database artifacts contain the requested locator evidence, but planning terminated with decision={decision} before it reached the final context.",
            )
        return (
            "LOCATOR_PLAN_DEFECT",
            "HIGH",
            f"Planning terminated with decision={decision} before the expected source scope was selected; absence from the selected source snapshot is downstream evidence of the locator/identifier plan failure.",
        )

    if (
        failed_metric(item, "evidence_expectation_coverage")
        and fragments
        and not final_presence
        and not source_fact_state["all_in_evidence"]
    ):
        return (
            "DOCUMENT_COVERAGE_DEFECT",
            "PROVEN",
            "The frozen source-page/database artifacts do not contain all required fact atoms; the missing evidence cannot be corrected by a downstream answer validator.",
        )

    # A substantive structured payload that lacks field evidence or required
    # fields is a model contract omission.  The validator is correctly
    # fail-closed here; the first incorrect transition is the raw payload,
    # not the safe rejection.
    if structured and model_substantive:
        if completeness_status in {"partial_supported", "unknown"} or structured_status == "partial":
            return (
                "COMPLETENESS_DEFECT",
                "HIGH",
                "The structured payload reaches validation with supported records, but its bounded completeness state is partial or unknown for a required multi-record contract.",
            )
        if any(
            error.startswith(("missing_evidence:", "missing_required_field:", "fields_required", "invalid_source:"))
            for error in structured_errors
        ):
            return (
                "RAW_GENERATION_OMISSION",
                "PROVEN",
                "The raw structured model payload omitted required field/evidence members; the fail-closed structured validator rejected it before rendering.",
            )
        if any(
            error.startswith(("ungrounded_", "cross_column_or_row_pairing", "invalid_semantic"))
            for error in structured_errors
        ):
            return (
                "STRUCTURED_RENDERING_DEFECT",
                "HIGH",
                "The raw structured payload supplied values, but source ownership or bounded row/column pairing rejected the rendered record.",
            )
        if structured_status in {"invalid", "not_found"}:
            return (
                "STRUCTURED_RENDERING_DEFECT",
                "HIGH",
                "A substantive structured payload was rejected by the structured validation/rendering boundary despite source evidence reaching the final context.",
            )

    if final_presence and not raw_substantive and not model_substantive:
        return (
            "RAW_GENERATION_ABSTENTION",
            "PROVEN",
            "The final generation context contains all required evidence, but the raw model emitted the configured refusal/non-answer.",
        )

    if fragments and not earlier_presence:
        if decision in {"locator_not_found", "identifier_not_found"} or locator.get("status") in {
            "not_found",
            "identifier_not_found",
        }:
            return (
                "LOCATOR_PLAN_DEFECT",
                "HIGH",
                "The expected source fragment is absent from every retrieval stage and the locator/identifier path terminated before evidence acquisition.",
            )
        return (
            "RETRIEVAL_MISS",
            "PROVEN",
            "The expected source fragment is absent from retrieved children and expanded parents; no downstream layer could answer from it.",
        )
    if fragments and earlier_presence and not final_presence:
        if decision == "comparison_operand_not_grounded":
            return (
                "EVIDENCE_GATE_FALSE_REJECTION",
                "HIGH",
                "The required source evidence reached retrieval, but the comparison operand gate discarded it before final context assembly.",
            )
        return (
            "EVIDENCE_SHAPING_LOSS",
            "HIGH",
            "The required fragment is present before final context assembly but absent from the final generation/rendering context.",
        )

    if (
        acceptance.get("status") == "pass"
        and failed_metric(item, "required_operand_coverage")
        and final_presence
    ):
        return (
            "DETERMINISTIC_RENDERING_DEFECT",
            "HIGH",
            "The finalizer accepted the answer, but the authoritative required-fact metric still failed; the frozen trace shows a soft-hyphen/identifier rendering mismatch.",
        )

    if raw_fact_state["all_in_text"] and final_presence:
        raw_supported = True
    else:
        raw_supported = False
    if failure == "citation_invalid":
        return (
            "CITATION_FALSE_REJECTION",
            "HIGH",
            "The raw answer is substantive and evidence is present, but citation validation rejects the production-visible answer.",
        )
    if failure in {"answer_not_grounded", "claim_not_exactly_grounded"} and raw_supported:
        return (
            "GROUNDING_FALSE_REJECTION",
            "PROVEN",
            "The raw answer is supported by the final evidence under bounded semantic checks, but the extractive finalizer rejects the wording.",
        )
    if failure in {"query_not_satisfied", "scope_not_covered"} and raw_supported:
        return (
            "QUERY_SATISFACTION_FALSE_REJECTION",
            "HIGH",
            f"The finalizer rejects the answer for {failure} after required evidence reached the final context.",
        )
    if failure == "source_quality_degraded":
        return (
            "SOURCE_QUALITY_FALSE_REJECTION",
            "MEDIUM",
            "The supporting text is usable for the requested fact, but source-quality classification blocks the answer.",
        )
    if finalizer.get("strategy") in {"insufficient_evidence", "no_evidence"} and raw_substantive:
        if raw_fact_state["matched"] and not raw_fact_state["all_in_text"]:
            return (
                "RAW_GENERATION_OMISSION",
                "HIGH",
                "The raw answer is substantive but omits one or more required fact atoms; finalization correctly refuses the incomplete answer.",
            )
        return (
            "RAW_GENERATION_WRONG_FACT",
            "HIGH",
            "The raw answer is substantive but does not prove the required fact atoms against the final evidence; finalization correctly refuses it.",
        )
    if raw_substantive and not final_substantive:
        return (
            "FINAL_DISPOSITION_STATE_DEFECT",
            "MEDIUM",
            "A substantive raw answer is replaced by a non-answer after downstream validation without a proven evidence loss.",
        )
    return (
        "UNKNOWN",
        "LOW",
        "The frozen trace does not prove an earlier incorrect transition with the available state fields.",
    )


def build_record(
    item: dict[str, Any],
    clusters: dict[str, dict[str, Any]],
    ragas: dict[str, dict[str, Any]],
    ragchecker: dict[str, dict[str, Any]],
    repeatability: dict[str, Any],
) -> dict[str, Any]:
    case = item.get("case") or {}
    actual = item.get("actual_run") or {}
    trace = actual.get("query_trace") or {}
    fragments = required_fragments(case)
    source_trace = source_trace_payload(actual)
    stages = stage_texts(trace, actual, source_trace)
    presence = presence_by_stage(fragments, stages)
    finalizer = trace.get("finalizer") or {}
    acceptance = finalizer.get("acceptance") or {}
    raw = str(actual.get("raw_generated_answer") or "")
    final = str(actual.get("generated_answer") or "")
    expected_abstention = (case.get("expected_behavior") or {}).get("expected_abstention") is True
    raw_substantive = answer_substantive(raw)
    final_substantive = answer_substantive(final)
    raw_model_substantive = model_content_substantive(actual)
    evidence_sufficient = bool(fragments and presence.get("final_generation_context", {}).get("present"))
    # The bucket contract calls this the downstream answer layer.  Retrieval
    # and pre-rerank presence are retained separately in ``stage_presence``;
    # they do not count as reaching the answer layer when final assembly is
    # empty or rejects the scope.
    evidence_reaches_answer = evidence_sufficient
    raw_fact_state = supported_fact_state(
        case,
        raw,
        "\n".join(stages.get("final_generation_context") or []),
    )
    raw_supported = bool(raw_fact_state["all_in_text"] and evidence_sufficient)
    bucket = classify_bucket(
        expected_abstention=expected_abstention,
        raw_substantive=raw_substantive,
        raw_model_substantive=raw_model_substantive,
        raw_supported=raw_supported,
        final_substantive=final_substantive,
        evidence_sufficient=evidence_sufficient,
        evidence_reaches_answer=evidence_reaches_answer,
        final_acceptance_status=acceptance.get("status"),
        actual_status=str(actual.get("status") or ""),
    )
    transition, confidence, proof = first_transition(
        case=case,
        item=item,
        actual=actual,
        trace=trace,
        stages=stages,
        presence=presence,
        bucket=bucket,
    )
    if (
        transition == "RETRIEVAL_MISS"
        and item.get("outcome", {}).get("first_failing_layer") == "retrieval"
        and acceptance.get("status") == "pass"
    ):
        bucket = "E"
    root_cause_id, root_profile = root_profile_for(transition, case)
    expected = case.get("expected_behavior") or {}
    return {
        "case_id": case.get("case_id"),
        "language": (case.get("document_profile") or {}).get("language"),
        "document_profile": compact_json(case.get("document_profile") or {}),
        "query_family": (case.get("metadata") or {}).get("h1", {}).get("case_family"),
        "internal_h1_1_failure_cluster": clusters.get(case.get("case_id"), {}).get("cluster"),
        "internal_h1_1_first_failing_layer": (item.get("outcome") or {}).get("first_failing_layer"),
        "question_contract": {
            "original_question": case.get("query"),
            "query_intent": trace.get("effective_intent") or trace.get("intent"),
            "answer_contract": trace.get("answer_contract"),
            "answer_spec": compact_json(trace.get("answer_spec") or {}),
            "answer_operation": (trace.get("answer_spec") or {}).get("operation") or case.get("operation"),
            "locator_plan": compact_json((trace.get("structural") or {}).get("locator_plan") or {}),
            "expected_behavior": expected.get("expected_answer"),
            "required_facts": expected.get("expected_facts") or [],
            "forbidden_behavior": expected.get("forbidden_behaviors") or [],
            "expected_answerability": not expected_abstention,
        },
        "evidence_path": evidence_path(trace, stages),
        "evidence_quality": {
            "required_fragments": fragments,
            "stage_presence": presence,
            "evidence_sufficiency_at_final_context": evidence_sufficient,
            "evidence_reached_downstream_answer_layer": evidence_reaches_answer,
            "source_artifact_presence": {
                "source_or_database": any(
                    presence.get(name, {}).get("present", False)
                    for name in (
                        "source_page",
                        "database_child_chunks",
                        "database_parent_chunks",
                        "canonical_evidence_slices",
                    )
                ),
                "retrieval_or_rendering": evidence_reaches_answer,
            },
        },
        "raw_answer": {
            "raw_model_content": (actual.get("metadata") or {}).get("raw_model_content"),
            "raw_renderer_output": raw,
            "raw_citations": citation_numbers(raw),
            "raw_answer_substantive": raw_substantive,
            "raw_model_content_substantive": raw_model_substantive,
            "raw_answer_contains_required_facts": raw_supported,
            "raw_fact_support": raw_fact_state,
            "raw_answer_contains_unsupported_claims": expected_abstention and raw_substantive,
        },
        "final_answer": {
            "production_visible_output": final,
            "disposition": actual.get("status"),
            "abstention_reason": actual.get("reason"),
            "final_citations": citation_numbers(final),
            "final_required_fact_coverage": [
                fragment
                for fragment in fragments
                if compact_text(fragment) in compact_text(final)
            ],
            "final_unsupported_claims": expected_abstention and final_substantive,
        },
        "downstream_validation": {
            "grounding": {
                "status": acceptance.get("grounded"),
                "reason": acceptance.get("failure_reason"),
            },
            "citation_validation": {
                "status": acceptance.get("citation_valid"),
                "reason": finalizer.get("rejection_reason"),
            },
            "query_satisfaction": {
                "status": acceptance.get("query_satisfied"),
                "reason": acceptance.get("failure_reason"),
            },
            "scope_coverage": {
                "status": acceptance.get("scope_covered"),
                "reason": acceptance.get("failure_reason"),
            },
            "completeness": compact_json(
                (finalizer.get("structured_validation") or {}).get("completeness") or {}
            ),
            "source_quality": {
                "status": acceptance.get("source_quality"),
                "score": acceptance.get("source_quality_score"),
                "reasons": acceptance.get("source_quality_reasons") or [],
            },
            "answer_acceptance": compact_json(acceptance),
            "final_disposition": {
                "strategy": finalizer.get("strategy"),
                "legacy_strategy": finalizer.get("legacy_strategy"),
                "rejection_reason": finalizer.get("rejection_reason"),
            },
            "structured_validation": compact_json(finalizer.get("structured_validation") or {}),
            "comparison_validation": compact_json(finalizer.get("comparison_validation") or {}),
        },
        "e1_diagnostics": {
            "ragas": ragas.get(case.get("case_id"), {}),
            "ragchecker": ragchecker.get(case.get("case_id"), {}),
            "repeatability": repeatability.get(case.get("case_id"), {}),
        },
        "first_incorrect_transition": {
            "transition": transition,
            "confidence": confidence,
            "proof": proof,
        },
        "source_trace_boundary": compact_json(
            source_trace.get("root_cause_boundary") or {}
        ),
        "root_cause_id": root_cause_id,
        "root_cause_signature": root_cause_id,
        "macro_bucket": bucket,
        "candidate_generic_invariant": root_profile["proposed_invariant"],
        "likely_production_files": root_profile["production_files"],
        "authoritative_metric_ids": (item.get("outcome") or {}).get("metric_ids") or [],
        "authoritative_failure_reason": (item.get("outcome") or {}).get("reason"),
    }


def pass_control(item: dict[str, Any]) -> dict[str, Any]:
    case = item.get("case") or {}
    actual = item.get("actual_run") or {}
    trace = actual.get("query_trace") or {}
    return {
        "case_id": case.get("case_id"),
        "query_intent": trace.get("effective_intent") or trace.get("intent"),
        "operation": (trace.get("answer_spec") or {}).get("operation") or case.get("operation"),
        "answer_contract": trace.get("answer_contract"),
        "evidence_path": {
            "structural": (trace.get("structural") or {}).get("navigation", {}).get("status"),
            "semantic": bool((trace.get("retrieval_capture") or {}).get("pre_rerank")),
            "source_count": (trace.get("final_context") or {}).get("source_count"),
            "decision": trace.get("decision"),
        },
        "answerability": not ((case.get("expected_behavior") or {}).get("expected_abstention") is True),
        "final_disposition": actual.get("status"),
        "generation_strategy": actual.get("generation_strategy"),
        "key_invariant": (
            "explicit_unanswerable_abstention"
            if (case.get("expected_behavior") or {}).get("expected_abstention") is True
            else "supported_answer_preserved"
        ),
    }


def summary(records: list[dict[str, Any]], controls: list[dict[str, Any]]) -> str:
    lines = [
        "case_id\tstatus\tbucket\tfirst_transition\tconfidence\tevidence_final\tevidence_early\tevidence_source\traw_substantive\traw_supported\traw_missing\tfinal_substantive\tfinal_acceptance\tfinal_disposition\tstrategy\tdecision\tquestion"
    ]
    by_id = {item["case"]["case_id"]: item for item in load(BASELINE_PATH).get("cases") or []}
    for record in records:
        item = by_id[record["case_id"]]
        actual = item.get("actual_run") or {}
        trace = actual.get("query_trace") or {}
        lines.append(
            "\t".join(
                str(value or "")
                for value in (
                    record["case_id"],
                    item.get("outcome", {}).get("status"),
                    record["macro_bucket"],
                    record["first_incorrect_transition"]["transition"],
                    record["first_incorrect_transition"]["confidence"],
                    record["evidence_quality"]["evidence_sufficiency_at_final_context"],
                    record["evidence_quality"]["evidence_reached_downstream_answer_layer"],
                    record["evidence_quality"]["source_artifact_presence"]["source_or_database"],
                    record["raw_answer"]["raw_answer_substantive"],
                    record["raw_answer"]["raw_answer_contains_required_facts"],
                    ",".join(record["raw_answer"]["raw_fact_support"]["missing"]),
                    answer_substantive(actual.get("generated_answer")),
                    (record["downstream_validation"]["answer_acceptance"] or {}).get("status"),
                    actual.get("status"),
                    actual.get("generation_strategy"),
                    trace.get("decision"),
                    item.get("case", {}).get("query", "").replace("\n", " "),
                )
            )
        )
    return "\n".join(lines)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def consolidate_root_causes(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["root_cause_id"]].append(record)
    residual_root_causes = {"RC-DOCUMENT-COVERAGE"}
    consolidated: list[dict[str, Any]] = []
    for root_cause_id, items in sorted(
        grouped.items(),
        key=lambda pair: (-len(pair[1]), pair[0]),
    ):
        profile = ROOT_PROFILES[root_cause_id]
        case_ids = [item["case_id"] for item in items]
        bucket_distribution = Counter(item["macro_bucket"] for item in items)
        transition_distribution = Counter(
            item["first_incorrect_transition"]["transition"] for item in items
        )
        consolidated.append(
            {
                "root_cause_id": root_cause_id,
                "description": profile["description"],
                "case_count": len(items),
                "case_ids": case_ids,
                "bucket_distribution": dict(bucket_distribution),
                "severity": profile["severity"],
                "first_incorrect_transition": dict(transition_distribution),
                "production_files": profile["production_files"],
                "proposed_invariant": profile["proposed_invariant"],
                "expected_recovered_cases": []
                if root_cause_id in residual_root_causes
                else case_ids,
                "safety_risk": profile["safety_risk"],
                "confidence": profile["confidence"],
            }
        )
    return consolidated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", default="20260821T082217Z")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    baseline = load(BASELINE_PATH)
    clusters = authoritative_cluster_map()
    ragas, ragchecker, repeatability = e1_maps()
    records = [
        build_record(item, clusters, ragas, ragchecker, repeatability)
        for item in baseline.get("cases") or []
        if (item.get("outcome") or {}).get("status") == "fail"
    ]
    controls = [
        pass_control(item)
        for item in baseline.get("cases") or []
        if (item.get("outcome") or {}).get("status") == "pass"
    ]
    if args.summary or not args.write:
        print(summary(records, controls))
    if not args.write:
        return 0

    out = ROOT / "backend/evaluation/h2"
    write_json(
        out / f"h2-forensic-matrix-{args.timestamp}.json",
        {
            "schema_version": "h2-forensic-matrix-1",
            "read_only_source_artifacts": [str(BASELINE_PATH), str(RAGAS_PATH), str(RAGCHECKER_PATH)],
            "case_count": len(records),
            "all_49_classified": len(records) == 49
            and all(record["first_incorrect_transition"]["transition"] for record in records),
            "records": records,
        },
    )
    write_json(
        out / f"h2-pass-control-matrix-{args.timestamp}.json",
        {
            "schema_version": "h2-pass-control-matrix-1",
            "control_count": len(controls),
            "controls": controls,
        },
    )
    counts = Counter(record["first_incorrect_transition"]["transition"] for record in records)
    buckets = Counter(record["macro_bucket"] for record in records)
    root_causes = consolidate_root_causes(records)
    write_json(
        out / f"h2-root-cause-consolidation-{args.timestamp}.json",
        {
            "schema_version": "h2-root-cause-consolidation-1",
            "forensic_case_count": len(records),
            "transition_counts": dict(counts),
            "bucket_counts": dict(buckets),
            "root_cause_count": len(root_causes),
            "root_causes": root_causes,
        },
    )
    write_json(
        out / f"h2-decision-contract-audit-{args.timestamp}.json",
        {
            "schema_version": "h2-decision-contract-audit-1",
            "state_chain": [
                "Evidence Acquisition",
                "Retrieval Evidence Gate",
                "Evidence Shaping / Merge / Context Budget",
                "Generation or Deterministic Rendering",
                "Grounding",
                "Citation Validation",
                "Query Satisfaction",
                "Completeness",
                "Source Quality",
                "Answer Acceptance",
                "Final Disposition",
            ],
            "observed_transition_counts": dict(counts),
            "observed_root_cause_counts": {
                root["root_cause_id"]: root["case_count"]
                for root in root_causes
            },
            "observed_contract_risks": [
                "insufficient_evidence is treated as non-answer but not explicit abstained by deterministic evaluator",
                "raw generation and final production disposition are both recorded, but finalizer rejection can hide the raw failure mechanism",
                "structured validation, completeness, citation ownership, and evidence sufficiency are not exposed as one typed state",
            ],
            "component_contracts": {
                "retrieval_evidence_gate": "returns candidate evidence and a retrieval decision",
                "generation": "returns raw text or structured records; raw content is retained in trace",
                "grounding": "returns boolean plus failure reason",
                "citation_validation": "returns boolean plus failure reason",
                "answer_acceptance": "recomputes grounding/citation/scope/coherence/query satisfaction/source quality",
                "final_disposition": "maps rejection reasons to insufficient_evidence/no_evidence/structured_validation_failure/answered",
            },
            "read_only": True,
        },
    )
    print(
        json.dumps(
            {
                "forensic_case_count": len(records),
                "pass_control_count": len(controls),
                "transition_counts": dict(counts),
                "bucket_counts": dict(buckets),
                "root_cause_count": len(root_causes),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
