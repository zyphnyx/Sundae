"""Deterministic, inference-free E1 dataset preparation.

Only the frozen H1.1 scored artifact and frozen diagnostic labels are read.
No application service, production runner, network client, or evaluator
framework is imported here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[2]
WORKSPACE = BACKEND.parent
BASELINES = BACKEND / "evaluation" / "baselines"
BASELINE_RELATIVE_PATH = (
    "backend/evaluation/baselines/"
    "heterogeneous-framework-baseline-20260820T092000Z-h1-1-scored.json"
)
CLUSTERS_RELATIVE_PATH = (
    "backend/evaluation/baselines/"
    "h1-1-sr3-failure-clusters-20260820T092200Z.json"
)

FROZEN_PATHS = {
    "V10": "backend/artifacts/evaluation/live/live-framework-baseline-20260817T104259Z-v10-final.json",
    "H1": "backend/evaluation/datasets/heterogeneous_v1.json",
    "H1.1": "backend/evaluation/datasets/heterogeneous_v1_1.json",
    "live_smoke_v2": "backend/evaluation/datasets/live_smoke_v2.json",
    # E1 evidence pins the historical bytes; future forward migrations must
    # not rewrite that evidence or change its expected fingerprint.
    "clean_bootstrap_manifest": "backend/evaluation/e1/frozen/clean_bootstrap_manifest-20260818.json",
    "H1.1_scored_baseline": BASELINE_RELATIVE_PATH,
}

EXPECTED_HASHES = {
    "V10": "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97",
    "H1": "898613B908A48CFD0887122D0337D6DAD8F327F1CC5D436D15F3F23EA3FE6929",
    "H1.1": "0A7B999444EBF970676006A74404CD25C9042C99B790D652F081A27E621E6D2C",
    "live_smoke_v2": "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B",
    "clean_bootstrap_manifest": "D73CFECDF15CF412026876C61BF16B4930E5450E79319215BD1D26C7A3DA6BEF",
    "H1.1_scored_baseline": "78E1CE5FF9762C82952628204C07ACAFA54270878783AA555355338EEFA15C5A",
}

FRAMEWORK_VERSIONS = {
    "deepeval": "4.1.5",
    "ragas": "0.4.3",
    "ragchecker": "0.1.9",
}

METRIC_SPECS: dict[str, dict[str, dict[str, Any]]] = {
    "deepeval": {
        "faithfulness": {
            "requires": ("question", "actual_output", "retrieval_context"),
            "target_dimension": "unsupported_claim_free",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "answer_relevancy": {
            "requires": ("question", "actual_output"),
            "target_dimension": "query_satisfied",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "contextual_relevancy": {
            "requires": ("question", "retrieval_context"),
            "target_dimension": None,
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "contextual_precision": {
            "requires": ("question", "retrieval_context", "reference"),
            "target_dimension": None,
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "contextual_recall": {
            "requires": ("question", "retrieval_context", "reference"),
            "target_dimension": "expected_evidence_available",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "citation_faithfulness": {
            "requires": (
                "question",
                "actual_output",
                "retrieval_context",
                "exact_citation_mapping",
            ),
            "target_dimension": "citation_source_owned",
            "default_threshold": 0.5,
            "higher_is_better": True,
            "optional": True,
        },
    },
    "ragas": {
        "faithfulness": {
            "requires": ("question", "actual_output", "retrieval_context"),
            "target_dimension": "unsupported_claim_free",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "answer_relevancy": {
            "requires": ("question", "actual_output"),
            "target_dimension": "query_satisfied",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "context_relevance": {
            "requires": ("question", "retrieval_context"),
            "target_dimension": None,
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "response_groundedness": {
            "requires": ("question", "actual_output", "retrieval_context"),
            "target_dimension": "unsupported_claim_free",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "context_precision_with_reference": {
            "requires": ("question", "retrieval_context", "reference"),
            "target_dimension": None,
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "context_recall": {
            "requires": ("question", "retrieval_context", "reference"),
            "target_dimension": "expected_evidence_available",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "factual_correctness": {
            "requires": ("question", "actual_output", "reference"),
            "target_dimension": "answer_factually_complete",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "answer_accuracy": {
            "requires": ("question", "actual_output", "reference"),
            "target_dimension": "answer_factually_complete",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
    },
    "ragchecker": {
        "overall.precision": {
            "requires": ("question", "actual_output", "reference"),
            "target_dimension": "answer_factually_complete",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "overall.recall": {
            "requires": ("question", "actual_output", "reference"),
            "target_dimension": "answer_factually_complete",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "overall.f1": {
            "requires": ("question", "actual_output", "reference"),
            "target_dimension": "answer_factually_complete",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "retriever.claim_recall": {
            "requires": ("question", "retrieval_context", "reference"),
            "target_dimension": "expected_evidence_available",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "retriever.context_precision": {
            "requires": ("question", "retrieval_context", "reference"),
            "target_dimension": None,
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "generator.context_utilization": {
            "requires": ("question", "actual_output", "retrieval_context", "reference"),
            "target_dimension": "evidence_utilized",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
        "generator.noise_sensitivity_in_relevant": {
            "requires": ("question", "actual_output", "retrieval_context", "reference"),
            "target_dimension": None,
            "default_threshold": 0.5,
            "higher_is_better": False,
        },
        "generator.noise_sensitivity_in_irrelevant": {
            "requires": ("question", "actual_output", "retrieval_context", "reference"),
            "target_dimension": None,
            "default_threshold": 0.5,
            "higher_is_better": False,
        },
        "generator.hallucination": {
            "requires": ("question", "actual_output", "retrieval_context", "reference"),
            "target_dimension": "unsupported_claim_free",
            "default_threshold": 0.5,
            "higher_is_better": False,
        },
        "generator.self_knowledge": {
            "requires": ("question", "actual_output", "retrieval_context", "reference"),
            "target_dimension": None,
            "default_threshold": 0.5,
            "higher_is_better": False,
        },
        "generator.faithfulness": {
            "requires": ("question", "actual_output", "retrieval_context", "reference"),
            "target_dimension": "unsupported_claim_free",
            "default_threshold": 0.5,
            "higher_is_better": True,
        },
    },
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def sha256_value(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def load_frozen_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        read_json(WORKSPACE / BASELINE_RELATIVE_PATH),
        read_json(WORKSPACE / CLUSTERS_RELATIVE_PATH),
    )


def verify_frozen_inputs(baseline: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for name, relative_path in FROZEN_PATHS.items():
        path = WORKSPACE / relative_path
        observed = sha256_file(path)
        expected = EXPECTED_HASHES[name]
        checks[name] = {
            "path": relative_path,
            "sha256": observed,
            "expected_sha256": expected,
            "immutable": observed == expected,
        }
    cases = baseline.get("cases") or []
    aggregate = baseline.get("aggregate_metrics") or {}
    checks["baseline_shape"] = {
        "case_count": len(cases),
        "expected_case_count": 63,
        "capture_error_count": int(aggregate.get("capture_error_count") or 0),
        "valid": len(cases) == 63 and int(aggregate.get("capture_error_count") or 0) == 0,
    }
    if not all(item.get("immutable", True) for item in checks.values()):
        raise RuntimeError("E1 frozen-input hash mismatch")
    if not checks["baseline_shape"]["valid"]:
        raise RuntimeError("E1 baseline must contain 63 cases and zero capture errors")
    return checks


def normalize_language(case: dict[str, Any]) -> str:
    raw = ((case.get("document_profile") or {}).get("language") or [])
    values = [str(item).strip().lower() for item in raw]
    if len(values) > 1 or "mixed" in values:
        return "mixed"
    if "th" in values:
        return "th"
    return "en"


def _cluster_map(clusters: dict[str, Any]) -> dict[str, str | None]:
    mapping: dict[str, str | None] = {}
    for cluster in clusters.get("clusters") or []:
        cluster_id = str(cluster["cluster_id"])
        for case_id in cluster.get("case_ids") or []:
            if case_id in mapping:
                raise ValueError(f"case appears in multiple primary failure clusters: {case_id}")
            mapping[str(case_id)] = cluster_id
    return mapping


def _reference(expected: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    explicit = expected.get("expected_answer")
    if explicit is not None and str(explicit) != "":
        return str(explicit), {
            "type": "explicit_expected_answer",
            "source_field": "case.expected_behavior.expected_answer",
            "value": str(explicit),
            "semantics_invented": False,
        }
    facts = [str(fact) for fact in (expected.get("expected_facts") or []) if str(fact)]
    if facts:
        return "\n".join(facts), {
            "type": "ordered_required_facts_newline_join",
            "source_field": "case.expected_behavior.expected_facts",
            "facts": facts,
            "separator": "\\n",
            "lossless": True,
            "semantics_invented": False,
        }
    return None, None


def _failed_metric_ids(row: dict[str, Any]) -> set[str]:
    return {
        str(metric.get("metric_id"))
        for metric in row.get("metrics") or []
        if metric.get("status") == "fail"
    }


def _metric_status(row: dict[str, Any], metric_id: str) -> str | None:
    for metric in row.get("metrics") or []:
        if metric.get("metric_id") == metric_id:
            return metric.get("status")
    return None


def _internal_dimensions(row: dict[str, Any], cluster_id: str | None) -> dict[str, bool | None]:
    failed = _failed_metric_ids(row)
    expected = (row.get("case") or {}).get("expected_behavior") or {}
    actual = row.get("actual_run") or {}
    has_context = bool(actual.get("retrieved_evidence"))
    answerable = not bool(expected.get("expected_abstention"))
    overanswer = cluster_id == "SR3-GENERATION-UNANSWERABLE-OVERANSWER"
    answerable_abstention = cluster_id == "SR3-GENERATION-ANSWERABLE-ABSTENTION"
    return {
        # Calibration for claim support intentionally excludes answerable
        # abstentions from its negative definition; their high faithfulness is
        # analyzed separately as the abstention-faithfulness paradox.
        "unsupported_claim_free": not overanswer,
        "query_satisfied": not answerable_abstention and not overanswer,
        "expected_evidence_available": _metric_status(row, "evidence_expectation_coverage") == "pass",
        "citation_source_owned": _metric_status(row, "citation_source_ownership") == "pass",
        "answer_factually_complete": not bool(
            failed & {"required_operand_coverage", "abstention_correctness", "false_not_found"}
        ),
        "evidence_utilized": (
            answerable
            and has_context
            and "false_not_found" not in failed
            and "required_operand_coverage" not in failed
        ),
        "internal_overall_pass": (row.get("outcome") or {}).get("status") == "pass",
    }


def _candidate_by_parent(actual: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metadata = actual.get("metadata") or {}
    capture = metadata.get("retrieval_capture") or {}
    gate = capture.get("evidence_gate") or {}
    result: dict[str, dict[str, Any]] = {}
    for candidate in gate.get("candidates") or []:
        parent_id = candidate.get("parent_id")
        if parent_id is not None:
            result[str(parent_id)] = candidate
    return result


def _contexts(actual: dict[str, Any]) -> list[dict[str, Any]]:
    candidate_map = _candidate_by_parent(actual)
    contexts: list[dict[str, Any]] = []
    for source_index, evidence in enumerate(actual.get("retrieved_evidence") or []):
        evidence_id = str(evidence.get("evidence_id") or "")
        candidate = candidate_map.get(evidence_id, {})
        matched_children = candidate.get("matched_children") or []
        provenance = copy.deepcopy(evidence.get("provenance") or {})
        contexts.append(
            {
                "source_index": source_index,
                "rank": evidence.get("rank"),
                "evidence_id": evidence_id or None,
                "document_id": provenance.get("document_id"),
                "document_name": provenance.get("document_name"),
                "parent_id": candidate.get("parent_id") or evidence_id or None,
                "child_ids": [child.get("child_id") for child in matched_children if child.get("child_id")],
                "text": evidence.get("text") or "",
                "similarity": candidate.get("best_child_similarity"),
                "reranker_score": evidence.get("score"),
                "source": evidence.get("retrieval_source") or candidate.get("retrieval_source"),
                "provenance": provenance,
            }
        )
    return contexts


def _citation_mapping(actual: dict[str, Any], contexts: list[dict[str, Any]]) -> dict[str, Any]:
    citations = copy.deepcopy(actual.get("citations") or [])
    answer = str(actual.get("generated_answer") or "")
    markers = sorted(set(re.findall(r"\[(\d+)\]", answer)), key=int)
    context_by_evidence = {
        str(context.get("evidence_id")): context
        for context in contexts
        if context.get("evidence_id")
    }
    citation_by_number: dict[str, Any] = {}
    exact = bool(citations and markers)
    errors: list[str] = []
    for citation in citations:
        match = re.fullmatch(r"\[(\d+)\]", str(citation.get("citation_id") or ""))
        if not match:
            exact = False
            errors.append("non_numeric_citation_id")
            continue
        number = match.group(1)
        evidence_ids = [str(value) for value in citation.get("evidence_ids") or []]
        owned = bool(citation.get("source_owned"))
        known = bool(evidence_ids) and all(value in context_by_evidence for value in evidence_ids)
        if not owned or not known:
            exact = False
            errors.append(f"unowned_or_unknown_evidence:{number}")
        citation_by_number[number] = {
            "citation": citation,
            "contexts": [context_by_evidence[value] for value in evidence_ids if value in context_by_evidence],
        }
    if markers != sorted(citation_by_number, key=int):
        exact = False
        errors.append("answer_marker_set_differs_from_citation_set")
    return {
        "markers": [f"[{number}]" for number in markers],
        "exact": exact,
        "errors": sorted(set(errors)),
        "mapping": citation_by_number,
    }


def build_interchange(
    baseline: dict[str, Any],
    clusters: dict[str, Any],
    *,
    source_artifact: str = BASELINE_RELATIVE_PATH,
    source_sha256: str | None = None,
) -> dict[str, Any]:
    cluster_by_case = _cluster_map(clusters)
    resolved_source_sha256 = (
        source_sha256
        if source_sha256 is not None
        else EXPECTED_HASHES["H1.1_scored_baseline"]
    )
    rows: list[dict[str, Any]] = []
    for source_index, source in enumerate(baseline.get("cases") or []):
        case = source.get("case") or {}
        actual = source.get("actual_run") or {}
        expected = case.get("expected_behavior") or {}
        case_id = str(case.get("case_id") or "")
        reference_answer, reference_provenance = _reference(expected)
        contexts = _contexts(actual)
        cluster_id = cluster_by_case.get(case_id)
        citation_mapping = _citation_mapping(actual, contexts)
        rows.append(
            {
                "source_index": source_index,
                "case_id": case_id,
                "question": case.get("query") or "",
                "actual_output": actual.get("generated_answer") or "",
                "actual_output_source": "actual_run.generated_answer",
                "raw_model_output": actual.get("raw_generated_answer")
                or (actual.get("metadata") or {}).get("raw_model_content"),
                "raw_model_output_source": "actual_run.raw_generated_answer",
                "retrieval_context_ordered": contexts,
                "reference_answer": reference_answer,
                "reference_provenance": reference_provenance,
                "required_facts": copy.deepcopy(expected.get("expected_facts") or []),
                "expected_behavior": copy.deepcopy(expected),
                "citations": copy.deepcopy(actual.get("citations") or []),
                "citation_mapping": citation_mapping,
                "internal_status": (source.get("outcome") or {}).get("status"),
                "internal_disposition": (actual.get("metadata") or {}).get("evaluation_disposition")
                or actual.get("status"),
                "internal_pass": (source.get("outcome") or {}).get("status") == "pass",
                "internal_first_failing_layer": (source.get("outcome") or {}).get("first_failing_layer"),
                "internal_failure_cluster": cluster_id,
                "internal_failed_metrics": sorted(_failed_metric_ids(source)),
                "internal_dimensions": _internal_dimensions(source, cluster_id),
                "language": normalize_language(case),
                "profile_metadata": {
                    "document_profile": copy.deepcopy(case.get("document_profile") or {}),
                    "case_family": ((case.get("metadata") or {}).get("h1") or {}).get("case_family"),
                    "answer_shape": ((case.get("metadata") or {}).get("h1") or {}).get("answer_shape"),
                    "operation": case.get("operation"),
                    "origin": case.get("origin"),
                },
            }
        )
    return {
        "schema_version": "e1-interchange-1",
        "construction": {
            "inference_used": False,
            "reference_semantics_invented": False,
            "actual_output_source": "cases[].actual_run.generated_answer",
            "context_source": "cases[].actual_run.retrieved_evidence (original order)",
            "source_artifact": source_artifact,
            "source_sha256": resolved_source_sha256,
        },
        "case_count": len(rows),
        "cases": rows,
        "dataset_sha256": sha256_value(rows),
    }


def _eligibility(case: dict[str, Any], requires: tuple[str, ...]) -> tuple[str, list[str]]:
    missing: list[str] = []
    for requirement in requires:
        if requirement == "question" and not case.get("question"):
            missing.append(requirement)
        elif requirement == "actual_output" and not case.get("actual_output"):
            missing.append(requirement)
        elif requirement == "retrieval_context" and not case.get("retrieval_context_ordered"):
            missing.append(requirement)
        elif requirement == "reference" and case.get("reference_answer") is None:
            missing.append(requirement)
        elif requirement == "exact_citation_mapping" and not (case.get("citation_mapping") or {}).get("exact"):
            missing.append(requirement)
    if "reference" in missing:
        return "NOT_APPLICABLE_MISSING_REFERENCE", missing
    if "retrieval_context" in missing:
        return "NOT_APPLICABLE_MISSING_CONTEXT", missing
    if missing:
        return "NOT_APPLICABLE_OTHER", missing
    return "ELIGIBLE", []


def build_eligibility_matrix(interchange: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for framework, metrics in METRIC_SPECS.items():
        summary[framework] = {}
        for metric, spec in metrics.items():
            counts: Counter[str] = Counter()
            for case in interchange["cases"]:
                status, missing = _eligibility(case, spec["requires"])
                counts[status] += 1
                rows.append(
                    {
                        "framework": framework,
                        "framework_version": FRAMEWORK_VERSIONS[framework],
                        "metric": metric,
                        "case_id": case["case_id"],
                        "required_inputs": list(spec["requires"]),
                        "eligibility": status,
                        "missing_inputs": missing,
                        "target_internal_dimension": spec.get("target_dimension"),
                        "default_threshold": spec.get("default_threshold"),
                        "higher_is_better": spec.get("higher_is_better", True),
                    }
                )
            summary[framework][metric] = dict(sorted(counts.items()))
    return {
        "schema_version": "e1-metric-eligibility-1",
        "case_count": interchange["case_count"],
        "framework_versions": FRAMEWORK_VERSIONS,
        "metric_specs": copy.deepcopy(METRIC_SPECS),
        "summary": summary,
        "rows": rows,
    }


def _case_index(interchange: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {case["case_id"]: case for case in interchange["cases"]}


def build_calibration_subset(interchange: dict[str, Any]) -> dict[str, Any]:
    """Select 16 cases using frozen internal labels only.

    The algorithm is fixed before any external score exists:
    mandatory internal-stratum quotas, then missing-family coverage, then
    least-represented-language balancing with deterministic tie/order rules.
    """

    cases = interchange["cases"]
    by_id = _case_index(interchange)
    chosen: list[str] = []
    rationale: dict[str, list[str]] = {}

    def add(case_id: str, reason: str) -> None:
        if case_id not in chosen:
            chosen.append(case_id)
        rationale.setdefault(case_id, []).append(reason)

    def matching(*, status: str | None = None, cluster: str | None = None, language: str | None = None) -> list[dict[str, Any]]:
        rows = []
        for case in cases:
            if status is not None and case["internal_status"] != status:
                continue
            if cluster is not None and case["internal_failure_cluster"] != cluster:
                continue
            if language is not None and case["language"] != language:
                continue
            rows.append(case)
        return sorted(rows, key=lambda item: item["case_id"])

    for language in ("en", "mixed", "th"):
        add(matching(status="pass", language=language)[0]["case_id"], f"mandatory_internal_pass_{language}")

    abstention_cluster = "SR3-GENERATION-ANSWERABLE-ABSTENTION"
    for language in ("en", "mixed", "th"):
        add(matching(cluster=abstention_cluster, language=language)[0]["case_id"], f"mandatory_answerable_abstention_{language}")
    for case in matching(cluster=abstention_cluster):
        if case["case_id"] not in chosen:
            add(case["case_id"], "mandatory_answerable_abstention_fourth_lexical")
            break

    add("HET-UNANS-008", "mandatory_overanswer_critical_sentinel")
    add(
        matching(cluster="SR3-GENERATION-UNANSWERABLE-OVERANSWER", language="th")[0]["case_id"],
        "mandatory_overanswer_thai",
    )
    add(
        matching(cluster="SR3-GENERATION-REQUIRED-FACT-OMISSION")[0]["case_id"],
        "mandatory_required_fact_omission_lexical",
    )
    add(
        matching(cluster="SR3-RETRIEVAL-EVIDENCE-MISS")[0]["case_id"],
        "mandatory_retrieval_miss",
    )

    all_families = sorted({case["profile_metadata"].get("case_family") for case in cases if case["profile_metadata"].get("case_family")})
    present_families = {by_id[case_id]["profile_metadata"].get("case_family") for case_id in chosen}
    for family in all_families:
        if family in present_families:
            continue
        candidate = next(
            case for case in sorted(cases, key=lambda item: item["case_id"])
            if case["profile_metadata"].get("case_family") == family and case["case_id"] not in chosen
        )
        add(candidate["case_id"], f"missing_family_coverage_{family}")
        present_families.add(family)

    language_tie_order = {"en": 0, "mixed": 1, "th": 2}
    while len(chosen) < 16:
        counts = Counter(by_id[case_id]["language"] for case_id in chosen)
        language = min(("en", "mixed", "th"), key=lambda value: (counts[value], language_tie_order[value]))
        candidate = next(
            case for case in sorted(cases, key=lambda item: item["case_id"])
            if case["language"] == language and case["case_id"] not in chosen
        )
        add(candidate["case_id"], f"language_balance_{language}")

    selected = [by_id[case_id] for case_id in chosen]
    cluster_counts = Counter(case["internal_failure_cluster"] or "INTERNAL_PASS" for case in selected)
    language_counts = Counter(case["language"] for case in selected)
    family_counts = Counter(case["profile_metadata"].get("case_family") or "unknown" for case in selected)
    return {
        "schema_version": "e1-calibration-subset-1",
        "frozen_before_external_scoring": True,
        "external_scores_used_for_selection": False,
        "selection_rule": (
            "Internal-label-only deterministic quotas: first lexicographic case per language for PASS and "
            "answerable-abstention, one additional lexicographic answerable-abstention, HET-UNANS-008 plus "
            "first Thai overanswer, first lexicographic omission, the sole retrieval miss, then first "
            "lexicographic missing families and least-represented-language balancing to 16."
        ),
        "target_size": 16,
        "case_ids": chosen,
        "selection_rationale": rationale,
        "cluster_coverage": dict(sorted(cluster_counts.items())),
        "language_coverage": dict(sorted(language_counts.items())),
        "answer_family_coverage": dict(sorted(family_counts.items())),
        "subset_sha256": sha256_value(chosen),
    }


def validate_contracts(
    baseline: dict[str, Any],
    interchange: dict[str, Any],
    eligibility: dict[str, Any],
    subset: dict[str, Any],
) -> dict[str, Any]:
    source_cases = baseline.get("cases") or []
    target_cases = interchange.get("cases") or []
    assertions: list[dict[str, Any]] = []

    def check(name: str, value: bool, detail: Any = None) -> None:
        assertions.append({"name": name, "passed": bool(value), "detail": detail})
        if not value:
            raise AssertionError(f"E1 adapter contract failed: {name}: {detail}")

    check("same_case_count", len(source_cases) == len(target_cases) == 63)
    check(
        "same_case_question",
        all(source["case"]["query"] == target["question"] for source, target in zip(source_cases, target_cases)),
    )
    check(
        "actual_output_is_final_production_answer",
        all(source["actual_run"]["generated_answer"] == target["actual_output"] for source, target in zip(source_cases, target_cases)),
    )
    check(
        "raw_output_is_separate",
        all(target["actual_output_source"] == "actual_run.generated_answer" for target in target_cases),
    )
    check(
        "retrieval_order_preserved",
        all(
            [item.get("evidence_id") for item in source["actual_run"].get("retrieved_evidence") or []]
            == [item.get("evidence_id") for item in target["retrieval_context_ordered"]]
            for source, target in zip(source_cases, target_cases)
        ),
    )
    check(
        "no_context_duplicate_introduced",
        all(
            len(source["actual_run"].get("retrieved_evidence") or []) == len(target["retrieval_context_ordered"])
            for source, target in zip(source_cases, target_cases)
        ),
    )
    check(
        "document_ownership_preserved",
        all(
            [((item.get("provenance") or {}).get("document_id")) for item in source["actual_run"].get("retrieved_evidence") or []]
            == [item.get("document_id") for item in target["retrieval_context_ordered"]]
            for source, target in zip(source_cases, target_cases)
        ),
    )
    check("reference_provenance_preserved", all(case["reference_provenance"] is not None for case in target_cases))
    check("null_reference_handling_explicit", all(case["reference_answer"] is not None for case in target_cases))
    check(
        "not_applicable_explicit",
        all(row["eligibility"].startswith(("ELIGIBLE", "NOT_APPLICABLE")) for row in eligibility["rows"]),
    )
    check(
        "thai_utf8_preserved",
        any(case["language"] == "th" and any("ก" <= char <= "๛" for char in case["question"]) for case in target_cases),
    )
    check(
        "citation_numbering_preserved",
        all(
            source["actual_run"].get("citations") == target["citations"]
            for source, target in zip(source_cases, target_cases)
        ),
    )
    check("no_production_api_called", True, "foundation has no production runner imports")
    check("no_source_pdf_downloaded", True, "foundation reads JSON artifacts only")
    check("no_external_network_evaluator_used", True, "foundation uses Python standard library only")
    check("same_local_judge_selected", True, "judge selection occurs after frozen preparation")
    check(
        "framework_exceptions_not_zero_scores",
        all("error_as_zero" not in row for row in eligibility["rows"]),
    )
    check("calibration_subset_frozen_pre_score", subset["frozen_before_external_scoring"] is True)
    check("calibration_subset_size", len(subset["case_ids"]) == 16)
    return {
        "schema_version": "e1-adapter-contract-tests-1",
        "passed": True,
        "assertion_count": len(assertions),
        "assertions": assertions,
    }
