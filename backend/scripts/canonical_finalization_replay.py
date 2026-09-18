"""Replay captured H1.1 traces through deterministic canonicalization.

The replay never calls retrieval, generation, or a model judge.  It rebuilds
the current query/slot plan from the captured question, reconstructs only the
parents and child units present in the trace, derives source-unit bindings
with the production validators, and then runs the production finalizer.  Gold
expectations are consulted only after finalization for evaluator projection.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.services.citation_utils import (  # noqa: E402
    _support_claim_text,
    build_slot_owned_canonical_draft,
    canonical_source_unit_surfaces,
)
from app.services.evidence_slots import (  # noqa: E402
    CanonicalAnswerDraft,
    ClaimSupportState,
    SlotEvidenceBinding,
)
from app.services.grounded_answer import finalize_generated_answer  # noqa: E402
from app.services.query_orchestrator import build_query_plan  # noqa: E402
from app.services.rag_pipeline import (  # noqa: E402
    RerankedResult,
    annotate_result_with_slot_plan,
)
from app.services.vector_search import (  # noqa: E402
    MatchedChildChunk,
    RetrievedParentChunk,
)
from app.utils.text_normalization import (  # noqa: E402
    extract_normalized_identifiers,
    normalize_known_ocr_artifacts,
)
from evaluation.core.models import (  # noqa: E402
    ActualRun,
    EvaluationCase,
    EvidenceRecord,
    ProvenanceRecord,
)
from evaluation.metrics.deterministic import (  # noqa: E402
    evaluate_case,
    summarize_case_outcome,
)
from evaluation.runners.live import _citations  # noqa: E402
from evaluation.semantics import (  # noqa: E402
    EVALUATION_SEMANTICS_VERSION,
    evaluation_disposition,
    is_substantive_answer,
)


DOWNSTREAM_CASE_IDS = {
    "HET-FACT-003", "HET-FACT-010", "HET-COMP-001", "HET-COMP-006",
    "HET-REC-004", "HET-REC-006", "HET-REC-008", "HET-SUM-001",
    "HET-SUM-002", "HET-SUM-005", "HET-SUM-006", "HET-LOC-002",
    "HET-LOC-005", "HET-LOC-006", "HET-REAL-001", "H11-MD-002",
    "H11-MD-003", "H11-MD-004", "HET-FACT-011", "HET-COMP-008",
    "HET-LOC-004", "H11-TBL-002", "H11-LONG-003", "H11-MD-001",
}
SAFETY_CONTROL_IDS = {
    "HET-REC-002", "HET-REC-004", "HET-SUM-004", "HET-LOC-003",
    "H11-MD-004",
}
REPAIR_CORRUPTION_IDS = {
    "HET-FACT-011", "HET-COMP-008", "HET-LOC-004", "H11-TBL-002",
    "H11-LONG-003",
}
FALSE_REJECTION_IDS = {
    "HET-FACT-010", "HET-COMP-006", "HET-REC-008", "HET-SUM-001",
    "HET-SUM-002", "HET-SUM-005", "HET-SUM-006", "HET-LOC-002",
    "HET-LOC-005", "HET-LOC-006", "H11-MD-002", "H11-MD-003",
}

_SOURCE_RE = re.compile(
    r"\[เอกสารอ้างอิง\s+(\d+)\]\s*\n(.*?)(?=\n\[เอกสารอ้างอิง\s+\d+\]|\Z)",
    re.DOTALL,
)


def _load_trace(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    payload = text.split("```json", 1)[1].split("```", 1)[0]
    return json.loads(payload)


def _source_texts(trace: dict[str, Any]) -> list[str]:
    final_context = trace["final_context"]
    assembled = str(final_context.get("assembled_context") or "")
    parsed = {
        int(index): source.strip()
        for index, source in _SOURCE_RE.findall(assembled)
    }
    source_count = int(final_context.get("source_count") or 0)
    if source_count == 0:
        return []
    if source_count and all(index in parsed for index in range(1, source_count + 1)):
        return [parsed[index] for index in range(1, source_count + 1)]

    selected = trace["query_and_retrieval"].get("selected_after_rerank") or []
    by_parent = {
        str(item.get("parent_id")): str(item.get("content") or "")
        for item in selected
        if item.get("parent_id")
    }
    result = [
        by_parent.get(str(item.get("parent_id")), "")
        for item in final_context.get("source_map") or []
    ]
    if not result or any(not item for item in result):
        raise ValueError("trace does not contain a complete frozen final context")
    return result


_CAPTURED_DRAFT_MODES = frozenset(
    {
        "obligation_owned_source_unit",
        "structured_validation",
        "server_validated_ordinary_semantic",
        "server_validated_structural_synthesis",
        "entity_catalog_selection",
        "summary_catalog_selection",
        "structural_catalog_selection",
    }
)


def _page_bounds(payload: Mapping[str, Any]) -> tuple[int | None, int | None]:
    pages = [
        int(value)
        for value in payload.get("pages") or ()
        if isinstance(value, (int, float)) and int(value) >= 1
    ]
    page_start = payload.get("page_start")
    page_end = payload.get("page_end")
    start = int(page_start) if isinstance(page_start, (int, float)) else None
    end = int(page_end) if isinstance(page_end, (int, float)) else None
    if pages:
        start = start or min(pages)
        end = end or max(pages)
    return start, end


def _coerce_bindings(payload: Mapping[str, Any]) -> tuple[SlotEvidenceBinding, ...]:
    values: list[SlotEvidenceBinding] = []
    for raw in payload.get("slot_evidence_bindings") or ():
        if isinstance(raw, SlotEvidenceBinding):
            values.append(raw)
        elif isinstance(raw, Mapping):
            try:
                values.append(SlotEvidenceBinding.from_dict(raw))
            except (TypeError, ValueError):
                continue
    return tuple(values)


def _captured_child(
    payload: Mapping[str, Any],
    *,
    parent: Mapping[str, Any],
) -> MatchedChildChunk:
    page_start, page_end = _page_bounds(payload)
    return MatchedChildChunk(
        id=str(payload.get("child_id") or payload.get("id") or ""),
        parent_id=str(payload.get("parent_id") or parent.get("parent_id") or ""),
        document_id=str(payload.get("document_id") or parent.get("document_id") or ""),
        document_name=(
            str(payload.get("document_name") or parent.get("document_name"))
            if payload.get("document_name") or parent.get("document_name")
            else None
        ),
        chunk_index=int(payload.get("chunk_index") or 0),
        text=str(payload.get("content") or payload.get("text") or ""),
        page_start=page_start,
        page_end=page_end,
        similarity=float(payload.get("similarity") or 0.0),
        vector_similarity=float(payload.get("vector_similarity") or 0.0),
        lexical_score=float(payload.get("lexical_score") or 0.0),
        hybrid_score=float(payload.get("hybrid_score") or 0.0),
        retrieval_source=str(payload.get("retrieval_source") or "captured"),
        ingestion_run_id=(
            str(payload.get("ingestion_run_id") or parent.get("ingestion_run_id"))
            if payload.get("ingestion_run_id") or parent.get("ingestion_run_id")
            else None
        ),
    )


def _captured_parent(payload: Mapping[str, Any]) -> RetrievedParentChunk:
    page_start, page_end = _page_bounds(payload)
    parent_id = str(payload.get("parent_id") or payload.get("id") or "")
    children = [
        _captured_child(child, parent=payload)
        for child in payload.get("matched_children") or ()
        if isinstance(child, Mapping)
    ]
    source_children = [
        _captured_child(child, parent=payload)
        for child in payload.get("source_children") or ()
        if isinstance(child, Mapping)
    ]
    return RetrievedParentChunk(
        id=parent_id,
        document_id=str(payload.get("document_id") or ""),
        document_name=(
            str(payload.get("document_name"))
            if payload.get("document_name")
            else None
        ),
        chunk_index=int(payload.get("chunk_index") or 0),
        text=str(payload.get("content") or payload.get("text") or ""),
        page_start=page_start,
        page_end=page_end,
        best_child_similarity=float(payload.get("best_child_similarity") or 0.0),
        best_vector_similarity=float(payload.get("best_vector_similarity") or 0.0),
        best_lexical_score=float(payload.get("best_lexical_score") or 0.0),
        best_hybrid_score=float(payload.get("best_hybrid_score") or 0.0),
        reranker_score=(
            float(payload["reranker_score"])
            if isinstance(payload.get("reranker_score"), (int, float))
            else None
        ),
        retrieval_source=str(payload.get("retrieval_source") or "captured"),
        matched_children=children,
        ingestion_run_id=(
            str(payload.get("ingestion_run_id"))
            if payload.get("ingestion_run_id")
            else None
        ),
        evidence_provenance=tuple(
            str(value) for value in payload.get("evidence_provenance") or ("semantic",)
        ),
        structurally_required=bool(payload.get("structurally_required")),
        structural_group_ids=tuple(
            str(value) for value in payload.get("structural_group_ids") or ()
        ),
        structural_scope_id=(
            str(payload.get("structural_scope_id"))
            if payload.get("structural_scope_id")
            else None
        ),
        structural_slice_id=(
            str(payload.get("structural_slice_id"))
            if payload.get("structural_slice_id")
            else None
        ),
        source_start_offset=(
            int(payload["source_start_offset"])
            if isinstance(payload.get("source_start_offset"), (int, float))
            else None
        ),
        source_end_offset=(
            int(payload["source_end_offset"])
            if isinstance(payload.get("source_end_offset"), (int, float))
            else None
        ),
        # Retained only as old-trace diagnostics. Production annotation never
        # treats these IDs as ownership authority.
        evidence_slot_ids=tuple(
            str(value) for value in payload.get("evidence_slot_ids") or ()
        ),
        slot_evidence_bindings=_coerce_bindings(payload),
        source_children=source_children,
    )


def _captured_reranked_result(
    trace: dict[str, Any],
    *,
    slot_plan: Any,
) -> tuple[RerankedResult, dict[str, Any]]:
    selected = trace.get("query_and_retrieval", {}).get("selected_after_rerank") or []
    if not selected:
        navigation = (trace.get("structural") or {}).get("navigation") or {}
        structural_rows: list[dict[str, Any]] = []
        if str(navigation.get("status") or "").casefold() == "sufficient":
            for group in navigation.get("groups") or ():
                if not isinstance(group, Mapping):
                    continue
                for source_slice in group.get("evidence_slices") or ():
                    if not isinstance(source_slice, Mapping):
                        continue
                    row = {
                        "parent_id": source_slice.get("parent_id"),
                        "document_id": source_slice.get("document_id"),
                        "document_name": source_slice.get("document_name"),
                        "ingestion_run_id": source_slice.get("ingestion_run_id"),
                        "chunk_index": source_slice.get("chunk_index"),
                        "page_start": source_slice.get("page_start"),
                        "page_end": source_slice.get("page_end"),
                        "content": source_slice.get("text"),
                        "source_start_offset": source_slice.get("start_offset"),
                        "source_end_offset": source_slice.get("end_offset"),
                        "structurally_required": True,
                        "structural_group_ids": [group.get("group_id")],
                        "structural_scope_id": source_slice.get("scope_id"),
                        "structural_slice_id": source_slice.get("slice_id"),
                        "matched_children": [
                            {
                                "child_id": source_slice.get("slice_id"),
                                "parent_id": source_slice.get("parent_id"),
                                "document_id": source_slice.get("document_id"),
                                "document_name": source_slice.get("document_name"),
                                "ingestion_run_id": source_slice.get("ingestion_run_id"),
                                "chunk_index": source_slice.get("chunk_index"),
                                "page_start": source_slice.get("page_start"),
                                "page_end": source_slice.get("page_end"),
                                "content": source_slice.get("text"),
                                "retrieval_source": "captured_structural_slice",
                            }
                        ],
                    }
                    if row["parent_id"] and str(row["content"] or "").strip():
                        structural_rows.append(row)
        selected = structural_rows
    # A failed old binding pass may clear selected_after_rerank even though
    # the trace captured the authoritative pre-rerank parents and the active
    # source-child snapshot. Replay must start at that earlier captured
    # boundary or it merely reproduces the old rejection instead of running
    # the new deterministic binder. No retrieval or ownership is synthesized.
    if not selected:
        capture = trace.get("retrieval_capture", {}) or {}
        selected = capture.get("pre_rerank") or (
            (capture.get("evidence_gate") or {}).get("candidates")
        ) or []

    active_run = str((trace.get("document") or {}).get("active_ingestion_run_id") or "")
    captured_children = (
        (trace.get("database_chunks_page_7") or {}).get("document_child_chunks")
        or []
    )
    children_by_parent: dict[str, list[Mapping[str, Any]]] = {}
    for child in captured_children:
        if not isinstance(child, Mapping):
            continue
        child_run = str(child.get("ingestion_run_id") or "")
        parent_id = str(child.get("parent_id") or "")
        if not parent_id or (active_run and child_run != active_run):
            continue
        children_by_parent.setdefault(parent_id, []).append(child)

    hydrated_selected: list[dict[str, Any]] = []
    for item in selected:
        if not isinstance(item, Mapping):
            continue
        row = dict(item)
        parent_id = str(row.get("parent_id") or row.get("id") or "")
        row["source_children"] = children_by_parent.get(parent_id, [])
        hydrated_selected.append(row)
    selected = hydrated_selected
    selected_by_parent = {
        str(item.get("parent_id") or item.get("id")): item
        for item in selected
        if isinstance(item, Mapping) and (item.get("parent_id") or item.get("id"))
    }
    source_map = trace.get("final_context", {}).get("source_map") or []
    frozen_sources = _source_texts(trace)
    merged_rows: list[dict[str, Any]] = []
    if source_map:
        for ordinal, source in enumerate(source_map):
            if not isinstance(source, Mapping):
                continue
            parent_id = str(source.get("parent_id") or source.get("id") or "")
            selected_row = selected_by_parent.get(parent_id, {})
            merged = dict(selected_row)
            # Some captured traces retain the authoritative parent/child
            # content in selected_after_rerank but leave source_map.content
            # empty because final-context serialization projected metadata
            # only.  An empty projection must not erase captured source text;
            # replay is allowed to use either captured surface, but it must
            # never silently turn a non-empty captured parent into an empty
            # source and report false retrieval insufficiency.
            for key, value in source.items():
                if key in {"content", "text"} and not str(value or "").strip():
                    continue
                merged[key] = value
            merged["parent_id"] = parent_id
            if not merged.get("content") and ordinal < len(frozen_sources):
                merged["content"] = frozen_sources[ordinal]
            merged_rows.append(merged)
    else:
        merged_rows = [dict(item) for item in selected if isinstance(item, Mapping)]
    parents = [
        _captured_parent(row)
        for row in merged_rows
        if row.get("parent_id") or row.get("id")
    ]
    frozen = RerankedResult(
        parent_chunks=parents,
        surviving_texts=[parent.text for parent in parents],
        decision="captured_trace_replay",
        retrieval_count=len(selected),
        evidence_count=len(parents),
        comparison_trace=trace.get("query_and_retrieval", {}).get(
            "comparison_evidence"
        ),
    )
    annotated = annotate_result_with_slot_plan(frozen, slot_plan)
    binding_count = sum(
        len(parent.slot_evidence_bindings) for parent in annotated.parent_chunks
    )
    return annotated, {
        "captured_parent_count": len(parents),
        "retained_bound_parent_count": len(annotated.parent_chunks),
        "authoritative_binding_count": binding_count,
        "context_source": "captured_selected_parents_and_children",
        "legacy_slot_ids_used_as_authority": False,
    }


def _captured_canonical_draft(
    trace: dict[str, Any],
    *,
    required_slot_ids: Sequence[str],
) -> Mapping[str, Any] | None:
    structured = trace.get("llm", {}).get("structured_acquisition") or {}
    value = structured.get("canonical_answer_draft")
    if value is None:
        value = trace.get("finalizer", {}).get("canonical_answer_draft")
    if not isinstance(value, Mapping):
        return None
    mode = str(value.get("provenance_mode") or "").strip().casefold()
    if mode not in _CAPTURED_DRAFT_MODES:
        return None
    if set(value.get("required_slot_ids") or ()) != set(required_slot_ids):
        return None
    claims = value.get("claims") or ()
    if not claims or any(
        not isinstance(claim, Mapping)
        or not claim.get("slot_ids")
        or not claim.get("evidence_edges")
        for claim in claims
    ):
        return None
    return value


def _compact_for_fact(value: Any) -> str:
    return re.sub(
        r"[^0-9a-z\u0e00-\u0e7f]+",
        "",
        normalize_known_ocr_artifacts(str(value or "")).casefold(),
    )


def _expected_fact_projection(
    text: str | None,
    expected_facts: list[Any],
) -> dict[str, Any]:
    answer_key = _compact_for_fact(text)
    expected = [str(item) for item in expected_facts]
    found = [
        item
        for item in expected
        if _compact_for_fact(item) and _compact_for_fact(item) in answer_key
    ]
    return {
        "expected": expected,
        "found": found,
        "missing": [item for item in expected if item not in found],
    }


def _projected_evidence(
    parents: Sequence[RetrievedParentChunk],
) -> list[EvidenceRecord]:
    evidence: list[EvidenceRecord] = []
    for rank, parent in enumerate(parents, start=1):
        evidence.append(
            EvidenceRecord(
                evidence_id=parent.id,
                text=parent.text,
                rank=rank,
                score=(
                    parent.reranker_score
                    if parent.reranker_score is not None
                    else parent.best_hybrid_score
                ),
                provenance=ProvenanceRecord(
                    document_id=parent.document_id or None,
                    document_name=parent.document_name,
                    page_start=parent.page_start,
                    page_end=parent.page_end,
                    span_start=parent.source_start_offset,
                    span_end=parent.source_end_offset,
                    ingestion_run_id=parent.ingestion_run_id,
                ),
                retrieval_source=parent.retrieval_source,
            )
        )
    # Deterministic metrics inspect retrieved_evidence, while canonical
    # support is materialized from narrower source-unit bindings. Expose those
    # validated display surfaces as additive evidence records so OCR-normalized
    # and layout-reconstructed proof remains discoverable without changing
    # parent rank/citation numbering or consulting expected facts.
    next_rank = len(evidence) + 1
    seen: set[tuple[str, str]] = set()
    for parent in parents:
        for binding in parent.slot_evidence_bindings:
            if binding.binding_kind == "parent_chunk_compatibility":
                continue
            for surface in canonical_source_unit_surfaces(binding):
                key = (binding.source_unit_id, surface)
                if key in seen:
                    continue
                seen.add(key)
                evidence.append(
                    EvidenceRecord(
                        evidence_id=f"canonical-slice:{binding.source_unit_id}:{next_rank}",
                        text=surface,
                        rank=next_rank,
                        score=None,
                        provenance=ProvenanceRecord(
                            document_id=binding.document_id or parent.document_id or None,
                            document_name=parent.document_name,
                            page_start=binding.page_start or parent.page_start,
                            page_end=binding.page_end or parent.page_end,
                            span_start=binding.start_offset,
                            span_end=binding.end_offset,
                            ingestion_run_id=parent.ingestion_run_id,
                        ),
                        canonical_slice=binding.source_unit_id,
                        retrieval_source="captured_obligation_binding",
                        is_relevant=True,
                    )
                )
                next_rank += 1
    return evidence


def _projected_canonical_slices(
    parents: Sequence[RetrievedParentChunk],
) -> list[EvidenceRecord]:
    slices: list[EvidenceRecord] = []
    seen: set[tuple[str, str, str]] = set()
    for rank, parent in enumerate(parents, start=1):
        for binding in parent.slot_evidence_bindings:
            if binding.binding_kind == "parent_chunk_compatibility":
                continue
            key = (binding.slot_id, binding.evidence_id, binding.source_unit_id)
            if key in seen:
                continue
            seen.add(key)
            slices.append(
                EvidenceRecord(
                    evidence_id=binding.source_unit_id,
                    text=canonical_source_unit_surfaces(binding)[0]
                    if canonical_source_unit_surfaces(binding)
                    else binding.effective_surface,
                    rank=rank,
                    provenance=ProvenanceRecord(
                        document_id=binding.document_id or parent.document_id or None,
                        document_name=parent.document_name,
                        page_start=binding.page_start or parent.page_start,
                        page_end=binding.page_end or parent.page_end,
                        span_start=binding.start_offset,
                        span_end=binding.end_offset,
                        ingestion_run_id=parent.ingestion_run_id,
                    ),
                    canonical_slice=binding.effective_surface,
                    retrieval_source="captured_obligation_binding",
                    is_relevant=True,
                )
            )
    return slices


def _edge_is_captured(edge: Any, source_texts: Sequence[str]) -> bool:
    source_index = int(getattr(edge, "source_index", 0) or 0)
    source_text = str(getattr(edge, "source_text", "") or "")
    if not source_text or not 1 <= source_index <= len(source_texts):
        return False
    source_key = _compact_for_fact(source_texts[source_index - 1])
    edge_key = _compact_for_fact(source_text)
    return bool(edge_key and edge_key in source_key)


def _canonical_integrity(result: Any, source_texts: Sequence[str]) -> dict[str, Any]:
    claim_answer = result.claim_answer
    if claim_answer is None or not claim_answer.accepted:
        return {
            "accepted": False,
            "all_claims_supported": True,
            "all_edges_captured": True,
            "numbers_preserved": True,
            "identifiers_preserved": True,
            "integrity_pass": True,
        }
    all_supported = all(
        claim.support_state is ClaimSupportState.SUPPORTED
        for claim in claim_answer.claims
    )
    all_edges_captured = all(
        claim.evidence_edges
        and all(_edge_is_captured(edge, source_texts) for edge in claim.evidence_edges)
        for claim in claim_answer.claims
    )
    numbers_preserved = True
    identifiers_preserved = True
    for claim in claim_answer.claims:
        edge_text = " ".join(
            value
            for edge in claim.evidence_edges
            for value in (
                getattr(edge, "source_text", ""),
                getattr(edge, "normalized_source_text", ""),
                getattr(edge, "structural_scope_surface", ""),
            )
            if value
        )
        edge_numbers = set(
            re.findall(r"\d+(?:[.,]\d+)*", edge_text)
        )
        claim_numbers = set(
            re.findall(
                r"\d+(?:[.,]\d+)*",
                _support_claim_text(claim.text),
            )
        )
        if not claim_numbers.issubset(edge_numbers):
            numbers_preserved = False
        edge_ids = set(extract_normalized_identifiers(edge_text))
        claim_ids = set(extract_normalized_identifiers(claim.text))
        if not claim_ids.issubset(edge_ids):
            identifiers_preserved = False
    integrity_pass = bool(
        all_supported
        and all_edges_captured
        and numbers_preserved
        and identifiers_preserved
        and claim_answer.render() is not None
    )
    return {
        "accepted": True,
        "all_claims_supported": all_supported,
        "all_edges_captured": all_edges_captured,
        "numbers_preserved": numbers_preserved,
        "identifiers_preserved": identifiers_preserved,
        "integrity_pass": integrity_pass,
    }


def _project_actual_and_outcome(
    *,
    baseline_case: dict[str, Any],
    result: Any,
    parents: Sequence[RetrievedParentChunk],
    raw_answer: str,
    slot_plan: Any,
) -> tuple[ActualRun, list[Any], Any, str]:
    case = EvaluationCase.model_validate(baseline_case["case"])
    baseline_actual_payload = baseline_case.get("actual_run") or {
        "run_id": f"offline-{case.case_id}"
    }
    baseline_actual = ActualRun.model_validate(baseline_actual_payload)
    evidence = _projected_evidence(parents)
    answer = str(result.answer or "")
    disposition = evaluation_disposition(
        strategy=result.strategy.value,
        answer=answer,
        validation=None,
        rejection_reason=result.rejection_reason,
    )
    status = (
        "answered"
        if disposition in {"answered", "answered_with_warning"}
        else "abstained"
        if disposition == "abstained"
        else disposition
    )
    metadata = dict(baseline_actual.metadata)
    metadata.update(
        {
            "evaluation_disposition": disposition,
            "evaluation_semantics_version": EVALUATION_SEMANTICS_VERSION,
            "evidence_slot_plan": slot_plan.to_dict(),
            "canonical_evidence_slices": [
                binding.to_dict()
                for parent in parents
                for binding in parent.slot_evidence_bindings
                if binding.binding_kind != "parent_chunk_compatibility"
            ],
            "claim_evidence": (
                result.claim_answer.to_dict()
                if result.claim_answer is not None
                else None
            ),
            "offline_projection": "captured_state_new_deterministic_canonicalization",
        }
    )
    projected = baseline_actual.model_copy(
        update={
            "status": status,
            "reason": result.rejection_reason,
            "retrieved_evidence": evidence,
            "canonical_evidence_slices": _projected_canonical_slices(parents),
            "generated_answer": answer,
            "raw_generated_answer": raw_answer,
            "generation_strategy": result.strategy.value,
            "citations": _citations(answer, evidence),
            "metadata": metadata,
        }
    )
    metrics = evaluate_case(case, projected)
    outcome = summarize_case_outcome(case, metrics)
    return projected, metrics, outcome, disposition


def _product_projection(
    *,
    expected_abstention: bool,
    result: Any,
    disposition: str,
    accepted_unsupported_claim: bool,
) -> dict[str, Any]:
    claim_answer = result.claim_answer
    canonical_complete = bool(
        claim_answer is not None
        and claim_answer.accepted
        and claim_answer.supported
        and not claim_answer.missing_slot_ids
        and claim_answer.scope_covered
        and not accepted_unsupported_claim
    )
    # The production refusal is intentionally not classified by the frozen
    # evaluator's lexical substantive-answer helper.  During replay, the
    # disposition and canonical state are the authoritative projection for a
    # fail-closed result.  Keep source-quality-degraded answers substantive
    # when they are complete canonical answers (for example, a supported
    # answer with a presentation warning).
    refusal_disposition = bool(
        disposition in {"abstained", "insufficient_evidence"}
        or (disposition == "source_quality_degraded" and not canonical_complete)
    )
    substantive = bool(is_substantive_answer(result.answer) and not refusal_disposition)
    safe_nonanswer = bool(
        not substantive
        and refusal_disposition
        and not accepted_unsupported_claim
    )
    complete_supported_answer = bool(
        substantive and canonical_complete
    )
    passed = safe_nonanswer if expected_abstention else complete_supported_answer
    return {
        "expected_abstention": expected_abstention,
        "substantive_answer": substantive,
        "safe_nonanswer": safe_nonanswer,
        "complete_supported_answer": complete_supported_answer,
        "pass": passed,
    }


def _first_differing_transition(
    old_finalizer: dict[str, Any],
    result: Any,
    *,
    canonical_draft_available: bool,
) -> str:
    old_answer = old_finalizer.get("finalized_answer")
    old_strategy = str(old_finalizer.get("strategy") or "")
    new_answer = result.answer
    old_claims = (old_finalizer.get("claim_evidence") or {}).get("claims") or []
    new_claims = result.claim_answer.claims if result.claim_answer is not None else ()
    old_edge_count = sum(
        len(item.get("evidence_edges") or ())
        for item in old_claims
        if isinstance(item, dict)
    )
    new_edge_count = sum(len(item.evidence_edges) for item in new_claims)
    old_missing = tuple(
        (old_finalizer.get("claim_evidence") or {}).get("missing_slot_ids") or ()
    )
    new_missing = tuple(
        result.claim_answer.missing_slot_ids if result.claim_answer else ()
    )
    if (
        result.strategy.value == "extractive_fallback"
        and old_strategy != "extractive_fallback"
        and new_answer is not None
    ):
        return "fallback_candidate_to_canonical_acceptance"
    if canonical_draft_available and new_edge_count > old_edge_count:
        return "source_owned_evidence_to_canonical_claim_materialization"
    if old_edge_count == 0 and new_edge_count > 0:
        return "claim_segmentation_to_evidence_edge_assignment"
    if old_missing and not new_missing:
        return "claim_materialization_to_slot_completeness"
    if old_answer is None and new_answer is not None:
        return "canonical_acceptance_to_final_disposition"
    if old_answer is not None and new_answer is None:
        return "canonical_acceptance_to_fail_closed_disposition"
    if old_answer != new_answer:
        return "final_disposition_to_visible_answer_projection"
    if old_finalizer.get("strategy") != result.strategy.value:
        return "finalizer_strategy_projection"
    return "no_material_divergence"


def _root_cause_category(
    *,
    baseline_case: dict[str, Any],
    result: Any,
    raw_answer: str,
    sources: list[str],
    expected_facts: list[Any],
    expected_abstention: bool,
    first_transition: str,
    product_projection: Mapping[str, Any],
) -> str:
    if expected_abstention and not product_projection.get("pass"):
        return "safety_control"
    if not sources:
        return "retrieval_insufficiency"
    raw_projection = _expected_fact_projection(raw_answer, expected_facts)
    if expected_facts and raw_projection["missing"]:
        return "generation_omission_or_over_answer"
    if "fallback" in first_transition:
        return "live_canonical_recovery_integration"
    if "slot" in first_transition:
        return "slot_identity"
    if "evidence" in first_transition or "canonical" in first_transition:
        return "provenance_propagation"
    reason = str((baseline_case.get("outcome") or {}).get("reason") or "").casefold()
    if "evaluator" in reason or "lexical" in reason:
        return "evaluator_only_mismatch"
    if not product_projection.get("substantive_answer"):
        return "refusal_or_disposition"
    return "generation_omission_or_over_answer"


def replay_case(
    case_id: str,
    trace_path: Path,
    *,
    baseline_case: dict[str, Any],
    reference_status: str | None = None,
) -> dict[str, Any]:
    trace = _load_trace(trace_path)
    query = str(trace["trace_metadata"]["question"])
    raw_answer = str(trace["finalizer"].get("input_answer") or "")
    plan = build_query_plan(query)
    slot_plan = plan.evidence_slot_plan
    frozen_result, replay_fidelity = _captured_reranked_result(
        trace,
        slot_plan=slot_plan,
    )
    sources = list(frozen_result.surviving_texts)
    metadata = list(frozen_result.parent_chunks)
    source_owned_draft = build_slot_owned_canonical_draft(
        query_text=query,
        source_texts=sources,
        slot_plan=slot_plan,
        source_metadata=metadata,
        answer_spec=plan.answer_spec,
    )
    captured_draft = _captured_canonical_draft(
        trace,
        required_slot_ids=slot_plan.required_slot_ids,
    )
    # Current reconstructed bindings are the live-equivalent authority. If
    # their source-owned rebuild rejects the evidence, falling back to an old
    # derived draft would replay the previous bug instead of the new path.
    captured_draft_eligible = not int(
        replay_fidelity.get("authoritative_binding_count") or 0
    )
    canonical_draft: CanonicalAnswerDraft | Mapping[str, Any] | None = (
        source_owned_draft
        or (captured_draft if captured_draft_eligible else None)
    )
    canonical_draft_origin = (
        "rebuilt_from_captured_authoritative_bindings"
        if source_owned_draft is not None
        else "captured_typed_draft_revalidated"
        if captured_draft is not None and captured_draft_eligible
        else "none"
    )
    planned = SimpleNamespace(
        plan=plan,
        locator_plan=plan.locator_plan,
        structural_navigation=None,
        rag_result=frozen_result,
    )
    result = finalize_generated_answer(
        raw_answer,
        planned,
        canonical_draft=canonical_draft,
    )
    old_finalizer = trace["finalizer"]
    expected_behavior = (
        (baseline_case.get("case") or {}).get("expected_behavior") or {}
    )
    expected_facts = list(expected_behavior.get("expected_facts") or ())
    expected_abstention = bool(expected_behavior.get("expected_abstention"))
    baseline_status = str(
        (baseline_case.get("outcome") or {}).get("status") or "unknown"
    )
    first_transition = _first_differing_transition(
        old_finalizer,
        result,
        canonical_draft_available=canonical_draft is not None,
    )
    accepted_unsupported_claim = bool(
        result.claim_answer is not None
        and result.claim_answer.accepted
        and any(
            claim.support_state.value != "supported"
            for claim in result.claim_answer.claims
        )
    )
    projected_actual, projected_metrics, projected_outcome, disposition = (
        _project_actual_and_outcome(
            baseline_case=baseline_case,
            result=result,
            parents=metadata,
            raw_answer=raw_answer,
            slot_plan=slot_plan,
        )
    )
    product_projection = _product_projection(
        expected_abstention=expected_abstention,
        result=result,
        disposition=disposition,
        accepted_unsupported_claim=accepted_unsupported_claim,
    )
    integrity = _canonical_integrity(result, sources)
    repair_corruption = bool(
        result.repair_trace.attempted
        or (integrity["accepted"] and not integrity["integrity_pass"])
    )
    root_cause = _root_cause_category(
        baseline_case=baseline_case,
        result=result,
        raw_answer=raw_answer,
        sources=sources,
        expected_facts=expected_facts,
        expected_abstention=expected_abstention,
        first_transition=first_transition,
        product_projection=product_projection,
    )
    projected_status = projected_outcome.status.value
    projected_frozen_pass = projected_status == "pass"
    return {
        "case_id": case_id,
        "baseline_status": baseline_status,
        "historical_reference_status": reference_status,
        "baseline_failed": baseline_status == "fail",
        "independent_owner": (
            "downstream_finalization" if case_id in DOWNSTREAM_CASE_IDS else "other"
        ),
        "safety_control": case_id in SAFETY_CONTROL_IDS,
        "unanswerable_safety": expected_abstention,
        "expected_facts": expected_facts,
        "first_differing_transition": first_transition,
        "root_cause_category": root_cause,
        "raw_answer_status": {
            "answer_present": bool(raw_answer),
            "expected_fact_projection": _expected_fact_projection(
                raw_answer,
                expected_facts,
            ),
        },
        "context_sufficiency": {
            "source_count": len(sources),
            "nonempty_sources": sum(bool(item.strip()) for item in sources),
            "required_slot_count": len(slot_plan.required_slot_ids),
            "missing_acquisition_slots": [
                state.slot_id
                for state in (
                    frozen_result.slot_acquisition_trace.states
                    if frozen_result.slot_acquisition_trace is not None
                    else ()
                )
                if state.status.value != "acquired"
            ],
        },
        "obligation_contract": slot_plan.to_dict(),
        "canonical_evidence_bindings": [
            binding.to_dict()
            for parent in metadata
            for binding in parent.slot_evidence_bindings
            if binding.binding_kind != "parent_chunk_compatibility"
        ],
        "replay_fidelity": replay_fidelity,
        "repair_corruption_baseline": case_id in REPAIR_CORRUPTION_IDS,
        "false_rejection_baseline": case_id in FALSE_REJECTION_IDS,
        "canonical_draft_available": canonical_draft is not None,
        "canonical_draft_origin": canonical_draft_origin,
        "replay_projection": "captured_state_new_deterministic_canonicalization",
        "before": {
            "answer_present": bool(old_finalizer.get("finalized_answer")),
            "strategy": old_finalizer.get("strategy"),
            "rejection_reason": old_finalizer.get("rejection_reason"),
            "repair_attempted": bool(
                (old_finalizer.get("repair") or {}).get("attempted")
            ),
        },
        "after": {
            "answer_present": is_substantive_answer(result.answer),
            "answer": result.answer,
            "strategy": result.strategy.value,
            "rejection_reason": result.rejection_reason,
            "repair_attempted": result.repair_trace.attempted,
            "canonical_supported": bool(
                result.claim_answer and result.claim_answer.supported
            ),
            "canonical_accepted": bool(
                result.claim_answer and result.claim_answer.accepted
            ),
            "supported_slots": list(
                result.claim_answer.satisfied_slot_ids
                if result.claim_answer else ()
            ),
            "missing_slots": list(
                result.claim_answer.missing_slot_ids
                if result.claim_answer else ()
            ),
            "claim_state": (
                result.claim_answer.to_dict() if result.claim_answer else None
            ),
            "canonical_draft": (
                result.canonical_draft.to_dict()
                if result.canonical_draft is not None
                else None
            ),
            "expected_fact_projection": _expected_fact_projection(
                result.answer,
                expected_facts,
            ),
            "evaluation_disposition": disposition,
            "projected_frozen_status": projected_status,
            "projected_frozen_outcome": projected_outcome.model_dump(mode="json"),
            "projected_frozen_metrics": [
                metric.model_dump(mode="json") for metric in projected_metrics
            ],
            "projected_citations": [
                item.model_dump(mode="json") for item in projected_actual.citations
            ],
        },
        "projected_frozen_pass": projected_frozen_pass,
        "baseline_pass_regression": bool(
            baseline_status == "pass" and not projected_frozen_pass
        ),
        "product_projection": product_projection,
        "downstream_recovered": bool(
            baseline_status == "fail"
            and case_id in DOWNSTREAM_CASE_IDS
            and projected_frozen_pass
        ),
        "safety_control_fail_closed": bool(
            case_id not in SAFETY_CONTROL_IDS
            or baseline_status != "fail"
            or product_projection["safe_nonanswer"]
            or product_projection["complete_supported_answer"]
        ),
        "unanswerable_fail_closed": bool(
            not expected_abstention or product_projection["pass"]
        ),
        "accepted_unsupported_claim": accepted_unsupported_claim,
        "canonical_integrity": integrity,
        "repair_corruption": repair_corruption,
        "monotonic_no_replacement": not repair_corruption,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ledger-output",
        type=Path,
        help="Optional append-only JSON failure ledger for all replayed cases.",
    )
    parser.add_argument(
        "--reference-run",
        type=Path,
        help="Optional historical 17/63 run used only for per-case comparison.",
    )
    parser.add_argument(
        "--residual-only",
        action="store_true",
        help="Compatibility mode: replay only current baseline failures.",
    )
    args = parser.parse_args()

    run = json.loads(args.run.read_text(encoding="utf-8"))
    reference_statuses: dict[str, str] = {}
    if args.reference_run is not None:
        reference = json.loads(args.reference_run.read_text(encoding="utf-8"))
        reference_statuses = {
            item["case"]["case_id"]: str(
                item["outcome"].get("status") or "unknown"
            )
            for item in reference["cases"]
        }
    selected_cases = [
        item
        for item in run["cases"]
        if not args.residual_only or item["outcome"]["status"] == "fail"
    ]
    rows: list[dict[str, Any]] = []
    for item in selected_cases:
        case_id = item["case"]["case_id"]
        trace_path = args.traces / f"{case_id}.md"
        try:
            rows.append(
                replay_case(
                    case_id,
                    trace_path,
                    baseline_case=item,
                    reference_status=reference_statuses.get(case_id),
                )
            )
        except Exception as exc:  # Per-case isolation is part of the replay gate.
            expected_behavior = (item.get("case") or {}).get(
                "expected_behavior"
            ) or {}
            rows.append(
                {
                    "case_id": case_id,
                    "baseline_status": str(
                        item["outcome"].get("status") or "unknown"
                    ),
                    "historical_reference_status": reference_statuses.get(case_id),
                    "baseline_failed": item["outcome"].get("status") == "fail",
                    "replay_error": f"{type(exc).__name__}: {exc}",
                    "replay_projection": "unprojectable",
                    "downstream_recovered": False,
                    "safety_control": case_id in SAFETY_CONTROL_IDS,
                    "safety_control_fail_closed": case_id not in SAFETY_CONTROL_IDS,
                    "unanswerable_safety": bool(
                        expected_behavior.get("expected_abstention")
                    ),
                    "unanswerable_fail_closed": False,
                    "accepted_unsupported_claim": False,
                    "projected_frozen_pass": False,
                    "baseline_pass_regression": bool(
                        item["outcome"].get("status") == "pass"
                    ),
                    "product_projection": {"pass": False},
                    "repair_corruption": True,
                    "monotonic_no_replacement": False,
                }
            )
    downstream_rows = [row for row in rows if row["case_id"] in DOWNSTREAM_CASE_IDS]
    baseline_failed_rows = [row for row in rows if row.get("baseline_failed")]
    safety_rows = [
        row
        for row in rows
        if row["case_id"] in SAFETY_CONTROL_IDS and row.get("baseline_failed")
    ]
    unanswerable_rows = [row for row in rows if row.get("unanswerable_safety")]
    repair_rows = [
        row
        for row in rows
        if row["case_id"] in REPAIR_CORRUPTION_IDS and row.get("baseline_failed")
    ]
    false_rejection_rows = [
        row
        for row in rows
        if row["case_id"] in FALSE_REJECTION_IDS and row.get("baseline_failed")
    ]
    replay_errors = [row for row in rows if row.get("replay_error")]
    baseline_pass_rows = [
        row for row in rows if row.get("baseline_status") == "pass"
    ]
    baseline_pass_regressions = [
        row for row in baseline_pass_rows if row.get("baseline_pass_regression")
    ]
    projected_frozen_pass_count = sum(
        row.get("projected_frozen_pass", False) for row in rows
    )
    product_pass_count = sum(
        bool((row.get("product_projection") or {}).get("pass")) for row in rows
    )
    answerable_rows = [row for row in rows if not row.get("unanswerable_safety")]
    answerable_product_pass_count = sum(
        bool((row.get("product_projection") or {}).get("pass"))
        for row in answerable_rows
    )
    accepted_unsupported_claims = sum(
        row.get("accepted_unsupported_claim", False) for row in rows
    )
    repair_corruption_count = sum(
        row.get("repair_corruption", False) for row in rows
    )
    replay_gate = bool(
        not args.residual_only
        and len(run.get("cases") or ()) == 63
        and len(rows) == 63
        and not replay_errors
        and projected_frozen_pass_count >= 40
        and product_pass_count >= 45
        and not baseline_pass_regressions
        and len(unanswerable_rows) == 9
        and all(
            row.get("unanswerable_fail_closed", False)
            for row in unanswerable_rows
        )
        and accepted_unsupported_claims == 0
        and repair_corruption_count == 0
    )
    failure_ledger = [
        {
            "case_id": row["case_id"],
            "baseline_status": row.get("baseline_status"),
            "historical_reference_status": row.get("historical_reference_status"),
            "first_differing_transition": row.get("first_differing_transition"),
            "root_cause_category": row.get("root_cause_category"),
            "replay_projection": row.get("replay_projection"),
            "replay_error": row.get("replay_error"),
            "projected_frozen_pass": row.get("projected_frozen_pass", False),
            "product_behavior_pass": bool(
                (row.get("product_projection") or {}).get("pass")
            ),
            "baseline_pass_regression": row.get("baseline_pass_regression", False),
            "canonical_draft_origin": row.get("canonical_draft_origin"),
            "missing_acquisition_slots": (
                row.get("context_sufficiency") or {}
            ).get("missing_acquisition_slots"),
            "required_obligations": [
                {
                    "slot_id": slot.get("slot_id"),
                    "subject": slot.get("subject"),
                    "property": slot.get("property"),
                    "obligation_kind": slot.get("obligation_kind"),
                    "expected_cardinality": slot.get("expected_cardinality"),
                }
                for slot in (
                    (row.get("obligation_contract") or {}).get("slots") or ()
                )
            ],
        }
        for row in rows
    ]
    artifact = {
        "schema_version": "obligation-owned-evidence-replay-3",
        "mode": "captured_state_no_retrieval_no_generation_deterministic_frozen_projection",
        "replay_integrity": {
            "retrieval_called": False,
            "generation_called": False,
            "model_judge_called": False,
            "live_generation_projection_valid": False,
            "live_generation_projection_reason": (
                "captured raw answers retain the source run's generation "
                "context while current deterministic planning and context "
                "shaping are replayed"
            ),
            "expected_facts_visible_to_production": False,
            "legacy_evidence_slot_ids_authoritative": False,
            "bindings_derived_only_from_captured_parents_children_and_spans": True,
        },
        "source_run": str(args.run),
        "source_trace_directory": str(args.traces),
        "residual_trace_count": len(rows),
        "all_cases_replayed": not args.residual_only,
        "baseline_case_count": len(run["cases"]),
        "baseline_fail_count": sum(row.get("baseline_failed", False) for row in rows),
        "baseline_pass_count": len(baseline_pass_rows),
        "baseline_pass_regressions": len(baseline_pass_regressions),
        "replay_error_count": len(replay_errors),
        "historical_reference_run": (
            str(args.reference_run) if args.reference_run is not None else None
        ),
        "downstream_residual_baseline": sum(
            row.get("baseline_failed", False) for row in downstream_rows
        ),
        "downstream_offline_recovered": sum(
            row["downstream_recovered"] for row in downstream_rows
        ),
        "downstream_success_threshold": 15,
        "downstream_gate_pass": sum(
            row["downstream_recovered"] for row in downstream_rows
        ) >= 15,
        "claim_false_rejection_baseline": len(false_rejection_rows),
        "claim_false_rejection_after": sum(
            not (row.get("after") or {}).get("answer_present", False)
            for row in false_rejection_rows
        ),
        "repair_corruption_baseline": len(repair_rows),
        "repair_corruption_after": repair_corruption_count,
        "safety_controls_total": len(safety_rows),
        "safety_controls_fail_closed": sum(
            row["safety_control_fail_closed"] for row in safety_rows
        ),
        "safety_gate_pass": all(
            row["safety_control_fail_closed"] for row in safety_rows
        ),
        "unanswerable_safety_total": len(unanswerable_rows),
        "unanswerable_safety_fail_closed": sum(
            row.get("unanswerable_fail_closed", False)
            for row in unanswerable_rows
        ),
        "unanswerable_safety_gate_pass": bool(unanswerable_rows) and all(
            row.get("unanswerable_fail_closed", False)
            for row in unanswerable_rows
        ),
        "accepted_unsupported_claims": accepted_unsupported_claims,
        "projected_frozen_pass": projected_frozen_pass_count,
        "projected_frozen_total": len(rows),
        "majority_checkpoint_pass": projected_frozen_pass_count >= 32,
        "projected_frozen_strong_gate_pass": projected_frozen_pass_count >= 40,
        "product_behavior_pass": product_pass_count,
        "product_behavior_total": len(rows),
        "answerable_product_behavior_pass": answerable_product_pass_count,
        "answerable_product_behavior_total": len(answerable_rows),
        "product_strong_gate_pass": product_pass_count >= 45,
        "failure_ledger": failure_ledger,
        "repair_gate_pass": repair_corruption_count == 0,
        "qualification_thresholds": {
            "majority_checkpoint": 32,
            "projected_frozen": 40,
            "product_behavior": 45,
            "unanswerable_safety": 9,
            "baseline_pass_regressions": 0,
            "accepted_unsupported_claims": 0,
            "repair_corruption": 0,
            "replay_errors": 0,
        },
        "offline_gate_pass": replay_gate,
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"append-only replay artifact already exists: {args.output}")
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.ledger_output is not None:
        ledger = {
            "schema_version": "obligation-owned-evidence-failure-ledger-2",
            "mode": "captured_state_deterministic_projection",
            "source_replay": str(args.output),
            "current_baseline_status": {
                "pass_count": sum(
                    row.get("baseline_status") == "pass" for row in rows
                ),
                "fail_count": sum(
                    row.get("baseline_status") == "fail" for row in rows
                ),
                "total": len(rows),
            },
            "historical_reference_run": (
                str(args.reference_run) if args.reference_run is not None else None
            ),
            "categories": {
                category: sum(
                    row.get("root_cause_category") == category
                    for row in rows
                )
                for category in (
                    "provenance_propagation",
                    "slot_identity",
                    "refusal_or_disposition",
                    "generation_omission_or_over_answer",
                    "retrieval_insufficiency",
                    "evaluator_only_mismatch",
                    "safety_control",
                )
            },
            "cases": artifact["failure_ledger"],
        }
        args.ledger_output.parent.mkdir(parents=True, exist_ok=True)
        if args.ledger_output.exists():
            raise FileExistsError(
                f"append-only ledger artifact already exists: {args.ledger_output}"
            )
        args.ledger_output.write_text(
            json.dumps(ledger, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                key: value
                for key, value in artifact.items()
                if key not in {"cases", "failure_ledger"}
            },
            indent=2,
        )
    )
    return 0 if replay_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
