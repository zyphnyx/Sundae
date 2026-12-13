"""Typed requirement, evidence, and claim state for grounded answers.

The classes in this module are deliberately pure.  They describe what the
user asked for and which evidence/claims satisfy it, but they do not search a
corpus or call a model.  Keeping the contract independent from retrieval and
generation prevents requirement lineage from being reconstructed from final
prose after information has already been lost.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from app.services.answer_spec import (
    AnswerSpecification,
    AnswerShape,
    RequestedField,
    explicit_record_blocks,
    explicit_named_collection,
    source_scope_ranges,
    supported_application_collection_request,
    supported_named_collection_request,
)
from app.utils.document_structure import LocatorPlan
from app.utils.query_intent import ComparisonPlan, QueryClassification, QueryIntent
from app.utils.text_normalization import (
    extract_normalized_identifiers,
    normalize_identifier_spacing,
    normalize_known_ocr_artifacts,
    normalize_display_surface,
    semantic_terms,
)


MAX_EVIDENCE_SLOTS = 8
# Acquisition must represent every distinct obligation query up to the same
# bounded-plan ceiling.  A smaller query cap silently dropped valid slots
# before retrieval could fail closed.
MAX_SLOT_SUBQUERIES = MAX_EVIDENCE_SLOTS


class SlotRequirement(str, Enum):
    REQUIRED = "required"
    OPTIONAL = "optional"


class SlotStatus(str, Enum):
    PLANNED = "planned"
    ACQUIRED = "acquired"
    SUPPORTED = "supported"
    UNAVAILABLE = "unavailable"
    CONFLICTING = "conflicting"


@dataclass(frozen=True, slots=True)
class LocatorConstraint:
    kind: str | None
    ordinal: str | None
    name: str | None
    request_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "ordinal": self.ordinal,
            "name": self.name,
            "request_text": self.request_text,
        }


@dataclass(frozen=True, slots=True)
class SourceConstraint:
    """A user-stated scope or exclusion that evidence must preserve."""

    kind: str
    request_text: str
    value: str
    excluded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "request_text": self.request_text,
            "value": self.value,
            "excluded": self.excluded,
        }


@dataclass(frozen=True, slots=True)
class SlotInvariant:
    """One semantic property that a required answer slot must preserve.

    Invariants are intentionally declarative.  They are compiled from the
    user-owned AnswerSpec and source validation metadata; a generator cannot
    add or remove them by changing prose.
    """

    kind: str
    value: str
    required: bool = True
    aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "value": self.value,
            "required": self.required,
            "aliases": list(self.aliases),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SlotInvariant":
        return cls(
            kind=str(payload.get("kind") or ""),
            value=str(payload.get("value") or ""),
            required=bool(payload.get("required", True)),
            aliases=tuple(
                str(value)
                for value in payload.get("aliases", ())
                if str(value).strip()
            ),
        )


def _display_surface(text: str) -> str:
    """Return a stable user-visible OCR surface without losing the raw one."""

    return normalize_display_surface(text)


@dataclass(frozen=True, slots=True)
class SlotEvidenceBinding:
    """Authoritative binding from one obligation to one source unit.

    ``evidence_slot_ids`` on a parent is retained as a legacy trace hint, but
    this object is the ownership authority.  A parent may therefore carry
    several bindings whose source units are different without making the
    whole parent support every requested property.
    """

    slot_id: str
    evidence_id: str
    source_unit_id: str
    parent_id: str | None = None
    source_index: int | None = None
    raw_surface: str = ""
    normalized_surface: str = ""
    display_surface: str = ""
    document_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    row_id: str | None = None
    record_id: str | None = None
    entity_key: str | None = None
    binding_kind: str = "source_unit"
    structural_scope_surface: str | None = None

    def __post_init__(self) -> None:
        raw = str(self.raw_surface or "")
        normalized = str(self.normalized_surface or "")
        if not normalized and raw:
            normalized = normalize_identifier_spacing(
                " ".join(normalize_known_ocr_artifacts(raw).split())
            )
            object.__setattr__(self, "normalized_surface", normalized)
        display = str(self.display_surface or "")
        if not display and raw:
            object.__setattr__(self, "display_surface", _display_surface(raw))

    @property
    def effective_surface(self) -> str:
        return (
            self.display_surface.strip()
            or self.normalized_surface.strip()
            or self.raw_surface.strip()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "evidence_id": self.evidence_id,
            "source_unit_id": self.source_unit_id,
            "parent_id": self.parent_id,
            "source_index": self.source_index,
            "raw_surface": self.raw_surface,
            "normalized_surface": self.normalized_surface,
            "display_surface": self.display_surface,
            "document_id": self.document_id,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "row_id": self.row_id,
            "record_id": self.record_id,
            "entity_key": self.entity_key,
            "binding_kind": self.binding_kind,
            "structural_scope_surface": self.structural_scope_surface,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SlotEvidenceBinding":
        def _int(name: str) -> int | None:
            value = payload.get(name)
            try:
                return int(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        return cls(
            slot_id=str(payload.get("slot_id") or ""),
            evidence_id=str(payload.get("evidence_id") or ""),
            source_unit_id=str(payload.get("source_unit_id") or ""),
            parent_id=(
                str(payload["parent_id"])
                if payload.get("parent_id") is not None
                else None
            ),
            source_index=_int("source_index"),
            raw_surface=str(payload.get("raw_surface") or ""),
            normalized_surface=str(payload.get("normalized_surface") or ""),
            display_surface=str(payload.get("display_surface") or ""),
            document_id=(
                str(payload["document_id"])
                if payload.get("document_id") is not None
                else None
            ),
            page_start=_int("page_start"),
            page_end=_int("page_end"),
            start_offset=_int("start_offset"),
            end_offset=_int("end_offset"),
            row_id=(
                str(payload["row_id"]) if payload.get("row_id") is not None else None
            ),
            record_id=(
                str(payload["record_id"])
                if payload.get("record_id") is not None
                else None
            ),
            entity_key=(
                str(payload["entity_key"])
                if payload.get("entity_key") is not None
                else None
            ),
            binding_kind=str(payload.get("binding_kind") or "source_unit"),
            structural_scope_surface=(
                str(payload["structural_scope_surface"])
                if payload.get("structural_scope_surface") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class EvidenceSlot:
    slot_id: str
    subject: str | None
    property: str
    request_text: str
    retrieval_query: str
    requirement: SlotRequirement
    ordinal: int
    entity_key: str | None = None
    locator_constraints: tuple[LocatorConstraint, ...] = ()
    source_constraints: tuple[SourceConstraint, ...] = ()
    expected_cardinality: str = "one"
    obligation_kind: str = "scalar"
    invariants: tuple[SlotInvariant, ...] = ()
    render_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "subject": self.subject,
            "property": self.property,
            "request_text": self.request_text,
            "retrieval_query": self.retrieval_query,
            "requirement": self.requirement.value,
            "ordinal": self.ordinal,
            "entity_key": self.entity_key,
            "locator_constraints": [
                item.to_dict() for item in self.locator_constraints
            ],
            "source_constraints": [
                item.to_dict() for item in self.source_constraints
            ],
            "expected_cardinality": self.expected_cardinality,
            "obligation_kind": self.obligation_kind,
            "invariants": [item.to_dict() for item in self.invariants],
            "render_label": self.render_label,
        }


@dataclass(frozen=True, slots=True)
class EvidenceSlotPlan:
    slots: tuple[EvidenceSlot, ...] = ()
    operation: str = "extract"
    completeness_policy: str = "all_required"
    decomposition_reason: str = "empty"
    max_subqueries: int = MAX_SLOT_SUBQUERIES
    constraints: tuple[SourceConstraint, ...] = ()
    expected_result_count: int | None = None
    overflowed: bool = False
    slot_evidence_bindings: tuple[SlotEvidenceBinding, ...] = ()
    coverage_mode: str | None = None
    discovered_topic_ids: tuple[str, ...] = ()
    selected_topic_ids: tuple[str, ...] = ()
    required_topic_ids: tuple[str, ...] = ()
    omitted_topic_ids: tuple[str, ...] = ()

    @property
    def omitted_topic_count(self) -> int:
        return len(self.omitted_topic_ids)

    @property
    def required_slots(self) -> tuple[EvidenceSlot, ...]:
        return tuple(
            slot
            for slot in self.slots
            if slot.requirement is SlotRequirement.REQUIRED
        )

    @property
    def required_slot_ids(self) -> tuple[str, ...]:
        return tuple(slot.slot_id for slot in self.required_slots)

    @property
    def has_exclusion_constraint(self) -> bool:
        return any(item.excluded for item in self.constraints)

    @property
    def bindings_by_slot(self) -> dict[str, tuple[SlotEvidenceBinding, ...]]:
        grouped: dict[str, list[SlotEvidenceBinding]] = {}
        for binding in self.slot_evidence_bindings:
            if binding.slot_id:
                grouped.setdefault(binding.slot_id, []).append(binding)
        return {key: tuple(value) for key, value in grouped.items()}

    @property
    def acquisition_queries(self) -> tuple[str, ...]:
        queries: list[str] = []
        for slot in self.slots:
            query = " ".join(slot.retrieval_query.split()).strip()
            if query and query.casefold() not in {
                existing.casefold() for existing in queries
            }:
                queries.append(query)
        # Do not truncate here.  The caller must see every distinct query so
        # an over-limit plan can fail closed explicitly instead of appearing
        # complete after its tail obligations disappear.
        return tuple(queries)

    @property
    def requires_slot_acquisition(self) -> bool:
        return (
            not self.overflowed
            and len(self.acquisition_queries) > 1
            and self.decomposition_reason
            in {
                "comparison_subject_property_matrix",
                "coordinated_requirements",
                "record_fields",
                "summary_facets",
                "bounded_summary_count",
                "structural_requirement",
                "structural_requirements",
                "coordinated_locator_requirements",
                "policy_obligations",
                "column_relation",
                "semantic_specification",
                "semantic_comparison",
            }
        )

    def slot_ids_for_subject(self, subject: str) -> tuple[str, ...]:
        key = _compact(subject)
        if not key:
            return ()
        return tuple(
            slot.slot_id
            for slot in self.slots
            if slot.subject and _compact(slot.subject) == key
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "completeness_policy": self.completeness_policy,
            "decomposition_reason": self.decomposition_reason,
            "max_subqueries": self.max_subqueries,
            "expected_result_count": self.expected_result_count,
            "overflowed": self.overflowed,
            "slot_evidence_bindings": [
                item.to_dict() for item in self.slot_evidence_bindings
            ],
            "coverage_mode": self.coverage_mode,
            "discovered_topic_ids": list(self.discovered_topic_ids),
            "selected_topic_ids": list(self.selected_topic_ids),
            "required_topic_ids": list(self.required_topic_ids),
            "omitted_topic_ids": list(self.omitted_topic_ids),
            "omitted_topic_count": self.omitted_topic_count,
            "required_slot_ids": list(self.required_slot_ids),
            "acquisition_queries": list(self.acquisition_queries),
            "constraints": [item.to_dict() for item in self.constraints],
            "slots": [slot.to_dict() for slot in self.slots],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvidenceSlotPlan":
        def source_constraint(item: Mapping[str, Any]) -> SourceConstraint:
            return SourceConstraint(
                kind=str(item.get("kind") or ""),
                request_text=str(item.get("request_text") or ""),
                value=str(item.get("value") or ""),
                excluded=bool(item.get("excluded", False)),
            )

        slots: list[EvidenceSlot] = []
        for raw in payload.get("slots", ()):
            if not isinstance(raw, Mapping):
                continue
            slots.append(EvidenceSlot(
                slot_id=str(raw.get("slot_id") or ""),
                subject=(str(raw["subject"]) if raw.get("subject") is not None else None),
                property=str(raw.get("property") or "answer"),
                request_text=str(raw.get("request_text") or ""),
                retrieval_query=str(raw.get("retrieval_query") or ""),
                requirement=SlotRequirement(str(raw.get("requirement") or "required")),
                ordinal=int(raw.get("ordinal", len(slots))),
                entity_key=(str(raw["entity_key"]) if raw.get("entity_key") is not None else None),
                locator_constraints=tuple(
                    LocatorConstraint(
                        kind=(str(item["kind"]) if item.get("kind") is not None else None),
                        ordinal=(str(item["ordinal"]) if item.get("ordinal") is not None else None),
                        name=(str(item["name"]) if item.get("name") is not None else None),
                        request_text=str(item.get("request_text") or ""),
                    )
                    for item in raw.get("locator_constraints", ())
                    if isinstance(item, Mapping)
                ),
                source_constraints=tuple(
                    source_constraint(item)
                    for item in raw.get("source_constraints", ())
                    if isinstance(item, Mapping)
                ),
                expected_cardinality=str(raw.get("expected_cardinality") or "one"),
                obligation_kind=str(raw.get("obligation_kind") or "scalar"),
                invariants=tuple(
                    SlotInvariant.from_dict(item)
                    for item in raw.get("invariants", ())
                    if isinstance(item, Mapping)
                ),
                render_label=(str(raw["render_label"]) if raw.get("render_label") is not None else None),
            ))
        return cls(
            slots=tuple(slots),
            operation=str(payload.get("operation") or "extract"),
            completeness_policy=str(payload.get("completeness_policy") or "all_required"),
            decomposition_reason=str(
                payload.get("decomposition_reason")
                if payload.get("decomposition_reason") is not None
                else "persisted"
            ),
            max_subqueries=int(payload.get("max_subqueries", MAX_SLOT_SUBQUERIES)),
            constraints=tuple(
                source_constraint(item)
                for item in payload.get("constraints", ())
                if isinstance(item, Mapping)
            ),
            expected_result_count=(
                int(payload["expected_result_count"])
                if payload.get("expected_result_count") is not None
                else None
            ),
            overflowed=bool(payload.get("overflowed", False)),
            slot_evidence_bindings=tuple(
                SlotEvidenceBinding.from_dict(item)
                for item in payload.get("slot_evidence_bindings", ())
                if isinstance(item, Mapping)
            ),
            coverage_mode=(
                str(payload["coverage_mode"])
                if payload.get("coverage_mode") is not None
                else None
            ),
            discovered_topic_ids=tuple(
                str(item) for item in payload.get("discovered_topic_ids", ())
            ),
            selected_topic_ids=tuple(
                str(item) for item in payload.get("selected_topic_ids", ())
            ),
            required_topic_ids=tuple(
                str(item) for item in payload.get("required_topic_ids", ())
            ),
            omitted_topic_ids=tuple(
                str(item) for item in payload.get("omitted_topic_ids", ())
            ),
        )


@dataclass(frozen=True, slots=True)
class SlotEvidenceState:
    slot_id: str
    status: SlotStatus
    evidence_ids: tuple[str, ...] = ()
    decision: str = "not_attempted"
    retrieval_query: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "status": self.status.value,
            "evidence_ids": list(self.evidence_ids),
            "decision": self.decision,
            "retrieval_query": self.retrieval_query,
        }


@dataclass(frozen=True, slots=True)
class SlotAcquisitionTrace:
    states: tuple[SlotEvidenceState, ...] = ()
    deduplicated_evidence_ids: tuple[str, ...] = ()
    acquisition_path: str = "legacy_single_query"
    canonical_evidence_slices: tuple[SlotEvidenceBinding, ...] = ()
    # Diagnostic-only candidate lineage. These fields explain where a slot
    # disappeared without granting evidence ownership or affecting support.
    # Tuple pairs keep the frozen trace immutable and old trace payloads stay
    # compatible because every field is optional.
    per_slot_gated_parent_ids: tuple[tuple[str, tuple[str, ...]], ...] = ()
    per_parent_matched_child_ids: tuple[tuple[str, tuple[str, ...]], ...] = ()
    per_parent_active_source_child_ids: tuple[
        tuple[str, tuple[str, ...]], ...
    ] = ()
    per_slot_binding_rejection_reason: tuple[tuple[str, str], ...] = ()

    @property
    def unavailable_slot_ids(self) -> tuple[str, ...]:
        return tuple(
            item.slot_id
            for item in self.states
            if item.status in {SlotStatus.UNAVAILABLE, SlotStatus.CONFLICTING}
        )

    @property
    def all_required_acquired(self) -> bool:
        return bool(self.states) and not self.unavailable_slot_ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "acquisition_path": self.acquisition_path,
            "all_required_acquired": self.all_required_acquired,
            "unavailable_slot_ids": list(self.unavailable_slot_ids),
            "deduplicated_evidence_ids": list(self.deduplicated_evidence_ids),
            "canonical_evidence_slices": [
                item.to_dict() for item in self.canonical_evidence_slices
            ],
            "per_slot_gated_parent_ids": {
                slot_id: list(parent_ids)
                for slot_id, parent_ids in self.per_slot_gated_parent_ids
            },
            "per_parent_matched_child_ids": {
                parent_id: list(child_ids)
                for parent_id, child_ids in self.per_parent_matched_child_ids
            },
            "per_parent_active_source_child_ids": {
                parent_id: list(child_ids)
                for parent_id, child_ids in self.per_parent_active_source_child_ids
            },
            "per_slot_binding_rejection_reason": dict(
                self.per_slot_binding_rejection_reason
            ),
            "states": [item.to_dict() for item in self.states],
        }


class ClaimSupportState(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNCERTAIN = "uncertain"
    CONFLICTING = "conflicting"


@dataclass(frozen=True, slots=True)
class EvidenceEdge:
    """A source-owned edge from one answer claim to one evidence unit."""

    evidence_id: str
    source_index: int
    source_text: str
    normalized_source_text: str | None = None
    document_id: str | None = None
    parent_id: str | None = None
    source_unit_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    row_id: str | None = None
    record_id: str | None = None
    entity_key: str | None = None
    support_reason: str = "semantic_entailment"
    structural_scope_surface: str | None = None

    def __post_init__(self) -> None:
        if self.normalized_source_text is None and self.source_text:
            object.__setattr__(
                self,
                "normalized_source_text",
                " ".join(
                    normalize_known_ocr_artifacts(self.source_text).split()
                ),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source_index": self.source_index,
            "source_text": self.source_text,
            "normalized_source_text": self.normalized_source_text,
            "document_id": self.document_id,
            "parent_id": self.parent_id,
            "source_unit_id": self.source_unit_id,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "row_id": self.row_id,
            "record_id": self.record_id,
            "entity_key": self.entity_key,
            "support_reason": self.support_reason,
            "structural_scope_surface": self.structural_scope_surface,
        }


def edge_from_slot_binding(
    binding: SlotEvidenceBinding,
    *,
    source_index: int,
    support_reason: str = "slot_evidence_binding",
) -> EvidenceEdge:
    """Project a validated binding to the legacy canonical edge shape."""

    return EvidenceEdge(
        evidence_id=binding.evidence_id,
        source_index=source_index,
        source_text=(
            binding.effective_surface
            or binding.raw_surface
            or binding.normalized_surface
        ),
        normalized_source_text=binding.normalized_surface or None,
        document_id=binding.document_id,
        parent_id=binding.parent_id,
        source_unit_id=binding.source_unit_id,
        page_start=binding.page_start,
        page_end=binding.page_end,
        row_id=binding.row_id,
        record_id=binding.record_id,
        entity_key=binding.entity_key,
        support_reason=support_reason,
        structural_scope_surface=binding.structural_scope_surface,
    )


@dataclass(frozen=True, slots=True)
class CanonicalClaimDraft:
    """Server-owned claim materialization before final acceptance.

    A draft carries only facts and provenance established by an authoritative
    acquisition/validation path.  It deliberately has no ``supported`` or
    ``accepted`` flag; the finalizer must validate its edges and recompute all
    derived state before delivery.
    """

    text: str
    slot_ids: tuple[str, ...] = ()
    evidence_edges: tuple[EvidenceEdge, ...] = ()
    source_surface_values: tuple[str, ...] = ()
    result_identity: str | None = None
    independently_separable: bool = True

    @property
    def source_indices(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    edge.source_index
                    for edge in self.evidence_edges
                    if edge.source_index is not None
                }
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "slot_ids": list(self.slot_ids),
            "source_indices": list(self.source_indices),
            "source_surface_values": list(self.source_surface_values),
            "result_identity": self.result_identity,
            "independently_separable": self.independently_separable,
            "evidence_edges": [edge.to_dict() for edge in self.evidence_edges],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CanonicalClaimDraft":
        edges: list[EvidenceEdge] = []
        for raw_edge in payload.get("evidence_edges", ()):
            if not isinstance(raw_edge, Mapping):
                continue
            try:
                edges.append(
                    EvidenceEdge(
                        evidence_id=str(raw_edge.get("evidence_id") or ""),
                        source_index=int(raw_edge.get("source_index")),
                        source_text=str(raw_edge.get("source_text") or ""),
                        normalized_source_text=(
                            str(raw_edge["normalized_source_text"])
                            if raw_edge.get("normalized_source_text") is not None
                            else None
                        ),
                        document_id=(
                            str(raw_edge["document_id"])
                            if raw_edge.get("document_id") is not None
                            else None
                        ),
                        parent_id=(
                            str(raw_edge["parent_id"])
                            if raw_edge.get("parent_id") is not None
                            else None
                        ),
                        source_unit_id=(
                            str(raw_edge["source_unit_id"])
                            if raw_edge.get("source_unit_id") is not None
                            else None
                        ),
                        page_start=(
                            int(raw_edge["page_start"])
                            if raw_edge.get("page_start") is not None
                            else None
                        ),
                        page_end=(
                            int(raw_edge["page_end"])
                            if raw_edge.get("page_end") is not None
                            else None
                        ),
                        row_id=(
                            str(raw_edge["row_id"])
                            if raw_edge.get("row_id") is not None
                            else None
                        ),
                        record_id=(
                            str(raw_edge["record_id"])
                            if raw_edge.get("record_id") is not None
                            else None
                        ),
                        entity_key=(
                            str(raw_edge["entity_key"])
                            if raw_edge.get("entity_key") is not None
                            else None
                        ),
                        support_reason=str(
                            raw_edge.get("support_reason") or "server_validated"
                        ),
                        structural_scope_surface=(
                            str(raw_edge["structural_scope_surface"])
                            if raw_edge.get("structural_scope_surface") is not None
                            else None
                        ),
                    )
                )
            except (TypeError, ValueError):
                continue
        return cls(
            text=str(payload.get("text") or ""),
            slot_ids=tuple(
                str(value)
                for value in payload.get("slot_ids", ())
                if str(value).strip()
            ),
            evidence_edges=tuple(edges),
            source_surface_values=tuple(
                str(value)
                for value in payload.get("source_surface_values", ())
                if str(value).strip()
            ),
            result_identity=(
                str(payload["result_identity"])
                if payload.get("result_identity") is not None
                else None
            ),
            independently_separable=bool(
                payload.get("independently_separable", True)
            ),
        )


@dataclass(frozen=True, slots=True)
class CanonicalAnswerDraft:
    """Authoritative source-owned answer state handed to finalization."""

    claims: tuple[CanonicalClaimDraft, ...] = ()
    disposition: str = "answered"
    required_slot_ids: tuple[str, ...] = ()
    operation: str = "extract"
    completeness_policy: str = "all_required"
    expected_result_count: int | None = None
    rendered_answer: str = ""
    provenance_mode: str = "server_validated"
    pruning_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "claims": [claim.to_dict() for claim in self.claims],
            "disposition": self.disposition,
            "required_slot_ids": list(self.required_slot_ids),
            "operation": self.operation,
            "completeness_policy": self.completeness_policy,
            "expected_result_count": self.expected_result_count,
            "rendered_answer": self.rendered_answer,
            "provenance_mode": self.provenance_mode,
            "pruning_applied": self.pruning_applied,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CanonicalAnswerDraft":
        claims = tuple(
            CanonicalClaimDraft.from_dict(item)
            for item in payload.get("claims", ())
            if isinstance(item, Mapping)
        )
        expected = payload.get("expected_result_count")
        try:
            expected_count = int(expected) if expected is not None else None
        except (TypeError, ValueError):
            expected_count = None
        return cls(
            claims=claims,
            disposition=str(payload.get("disposition") or "answered"),
            required_slot_ids=tuple(
                str(value)
                for value in payload.get("required_slot_ids", ())
                if str(value).strip()
            ),
            operation=str(payload.get("operation") or "extract"),
            completeness_policy=str(
                payload.get("completeness_policy") or "all_required"
            ),
            expected_result_count=expected_count,
            rendered_answer=str(payload.get("rendered_answer") or ""),
            provenance_mode=str(
                payload.get("provenance_mode") or "server_validated"
            ),
            pruning_applied=bool(payload.get("pruning_applied", False)),
        )


@dataclass(frozen=True, slots=True)
class ClaimEvidence:
    claim_id: str
    slot_id: str
    text: str
    evidence_ids: tuple[str, ...]
    source_indices: tuple[int, ...]
    support_state: ClaimSupportState
    source_surface_values: tuple[str, ...] = ()
    evidence_edges: tuple[EvidenceEdge, ...] = ()
    slot_ids: tuple[str, ...] = ()
    numeric_literals: tuple[str, ...] = ()
    identifiers: tuple[str, ...] = ()
    polarity: str = "positive"
    conditions: tuple[str, ...] = ()
    modality: str | None = None
    independently_separable: bool = True
    result_identity: str | None = None

    def __post_init__(self) -> None:
        # The legacy scalar/list fields remain a stable trace projection. New
        # finalization code owns evidence through edges and slot_ids.
        if self.evidence_edges:
            object.__setattr__(
                self,
                "evidence_ids",
                tuple(dict.fromkeys(edge.evidence_id for edge in self.evidence_edges)),
            )
            object.__setattr__(
                self,
                "source_indices",
                tuple(sorted({edge.source_index for edge in self.evidence_edges})),
            )
            if not self.source_surface_values:
                object.__setattr__(
                    self,
                    "source_surface_values",
                    tuple(
                        dict.fromkeys(
                            edge.source_text.strip()
                            for edge in self.evidence_edges
                            if edge.source_text.strip()
                        )
                    ),
                )
        if self.slot_ids:
            object.__setattr__(self, "slot_id", self.slot_ids[0])
        elif self.slot_id:
            object.__setattr__(self, "slot_ids", (self.slot_id,))
        if self.result_identity is None and self.evidence_edges:
            identities = tuple(
                dict.fromkeys(
                    str(identity).strip()
                    for edge in self.evidence_edges
                    for identity in (
                        edge.record_id,
                        edge.row_id,
                        edge.entity_key,
                    )
                    if identity is not None and str(identity).strip()
                )
            )
            if len(identities) == 1:
                object.__setattr__(self, "result_identity", identities[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "slot_id": self.slot_id,
            "text": self.text,
            "evidence_ids": list(self.evidence_ids),
            "source_indices": list(self.source_indices),
            "support_state": self.support_state.value,
            "source_surface_values": list(self.source_surface_values),
            "slot_ids": list(self.slot_ids),
            "numeric_literals": list(self.numeric_literals),
            "identifiers": list(self.identifiers),
            "polarity": self.polarity,
            "conditions": list(self.conditions),
            "modality": self.modality,
            "independently_separable": self.independently_separable,
            "result_identity": self.result_identity,
            "evidence_edges": [edge.to_dict() for edge in self.evidence_edges],
        }


@dataclass(frozen=True, slots=True)
class ClaimEvidenceAnswer:
    raw_answer: str = ""
    claims: tuple[ClaimEvidence, ...] = ()
    required_slot_ids: tuple[str, ...] = ()
    satisfied_slot_ids: tuple[str, ...] = ()
    missing_slot_ids: tuple[str, ...] = ()
    operation: str = "extract"
    completeness: str = "unknown"
    completeness_policy: str = "all_required"
    expected_result_count: int | None = None
    citations_valid: bool = False
    scope_covered: bool = False
    query_contract_satisfied: bool = True
    response_bounds_satisfied: bool = False

    @staticmethod
    def _supported_result_count(claims: Sequence[ClaimEvidence]) -> int:
        supported = tuple(
            claim
            for claim in claims
            if claim.support_state is ClaimSupportState.SUPPORTED
        )
        identities = {
            claim.result_identity
            for claim in supported
            if claim.result_identity
        }
        identity_count = len(identities)
        identity_less_count = sum(
            1 for claim in supported if not claim.result_identity
        )
        return identity_count + identity_less_count

    def __post_init__(self) -> None:
        supported_result_count = self._supported_result_count(self.claims)
        result_count_satisfied = bool(
            self.expected_result_count is None
            or supported_result_count >= self.expected_result_count
        )
        supported_slot_ids = tuple(
            dict.fromkeys(
                slot_id
                for claim in self.claims
                if claim.support_state is ClaimSupportState.SUPPORTED
                for slot_id in claim.slot_ids
                if slot_id != "unassigned"
            )
        )
        missing_slot_ids = tuple(
            slot_id
            for slot_id in self.required_slot_ids
            if slot_id not in supported_slot_ids
        )
        if (
            self.expected_result_count is not None
            and not result_count_satisfied
            and self.required_slot_ids
        ):
            missing_slot_ids = tuple(
                dict.fromkeys((*missing_slot_ids, self.required_slot_ids[0]))
            )
        object.__setattr__(self, "satisfied_slot_ids", supported_slot_ids)
        object.__setattr__(self, "missing_slot_ids", missing_slot_ids)
        completeness = (
            "complete"
            if self.claims and not missing_slot_ids and result_count_satisfied
            else "partial_supported"
            if any(
                claim.support_state is ClaimSupportState.SUPPORTED
                for claim in self.claims
            )
            else "incomplete_unsafe"
        )
        object.__setattr__(self, "completeness", completeness)

    @property
    def supported(self) -> bool:
        return bool(self.claims) and all(
            claim.support_state is ClaimSupportState.SUPPORTED
            for claim in self.claims
        )

    @property
    def result_count_satisfied(self) -> bool:
        return bool(
            self.expected_result_count is None
            or self._supported_result_count(self.claims)
            >= self.expected_result_count
        )

    @property
    def partial_delivery_allowed(self) -> bool:
        """Return whether canonical completeness permits a supported subset."""

        return bool(
            self.supported
            and self.completeness == "partial_supported"
            and self.completeness_policy == "explicit_partial_allowed"
            and self.satisfied_slot_ids
        )

    @property
    def accepted(self) -> bool:
        completeness_allows_delivery = bool(
            self.completeness == "complete"
            or self.partial_delivery_allowed
        )
        return bool(
            self.supported
            and self.citations_valid
            and self.query_contract_satisfied
            and self.scope_covered
            and completeness_allows_delivery
        )

    def render(self) -> str | None:
        """Render validated claims without trusting model-owned citations."""

        completeness_allows_delivery = bool(
            self.completeness == "complete"
            or self.partial_delivery_allowed
        )
        if not self.supported or not completeness_allows_delivery:
            return None
        lines: list[str] = []
        rendered_claims: set[tuple[str, tuple[int, ...]]] = set()
        for claim in self.claims:
            text = " ".join(claim.text.split()).strip(" \t#*-•·●▪◦")
            if not text or not claim.source_indices:
                return None
            render_key = (text, claim.source_indices)
            if render_key in rendered_claims:
                continue
            rendered_claims.add(render_key)
            citations = " ".join(f"[{index}]" for index in claim.source_indices)
            # Citation stripping during segmentation can leave terminal
            # punctuation before the citation (``fact [1].`` becomes
            # ``fact .``).  Reattach only that formatting punctuation after
            # the source-owned citation; the substantive canonical claim is
            # unchanged.
            terminal = re.search(r"\s+([.!?。！？])$", text)
            if terminal is not None:
                text = text[: terminal.start()].rstrip()
                lines.append(f"- {text} {citations}{terminal.group(1)}")
            else:
                lines.append(f"- {text} {citations}")
        if not lines:
            return None
        status_lines: list[str] = []
        if self.completeness_policy == "explicit_partial_allowed":
            status_lines = [
                line.strip()
                for line in self.raw_answer.splitlines()
                if line.strip().casefold().startswith(("status:", "สถานะ:"))
            ]
        return "\n".join((*status_lines, *lines))

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "completeness": self.completeness,
            "supported": self.supported,
            "accepted": self.accepted,
            "partial_delivery_allowed": self.partial_delivery_allowed,
            "raw_answer": self.raw_answer,
            "completeness_policy": self.completeness_policy,
            "expected_result_count": self.expected_result_count,
            "supported_result_count": self._supported_result_count(self.claims),
            "result_count_satisfied": self.result_count_satisfied,
            "citations_valid": self.citations_valid,
            "scope_covered": self.scope_covered,
            "query_contract_satisfied": self.query_contract_satisfied,
            "response_bounds_satisfied": self.response_bounds_satisfied,
            "required_slot_ids": list(self.required_slot_ids),
            "satisfied_slot_ids": list(self.satisfied_slot_ids),
            "missing_slot_ids": list(self.missing_slot_ids),
            "claims": [claim.to_dict() for claim in self.claims],
        }


class RepairEligibility(str, Enum):
    NOT_NEEDED = "not_needed"
    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"


@dataclass(frozen=True, slots=True)
class RepairTrace:
    eligibility: RepairEligibility = RepairEligibility.NOT_NEEDED
    attempted: bool = False
    accepted: bool = False
    attempt_count: int = 0
    reason: str = "not_needed"
    failure_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.attempt_count < 0 or self.attempt_count > 1:
            raise ValueError("grounded-answer repair is bounded to one attempt")
        if self.attempted and self.attempt_count != 1:
            raise ValueError("an attempted repair must record exactly one attempt")

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligibility": self.eligibility.value,
            "attempted": self.attempted,
            "accepted": self.accepted,
            "attempt_count": self.attempt_count,
            "reason": self.reason,
            "failure_codes": list(self.failure_codes),
        }


_EXCLUSION_RE = re.compile(
    r"(?:\b(?:without|excluding|exclude|rather\s+than|do\s+not\s+use|"
    r"not\s+using)\b|โดยไม่รวม|ไม่รวม|หากไม่ใช้|โดยไม่ใช้|แทนที่จะใช้)"
    r"\s*(?P<value>[^?;,]{1,120})",
    re.IGNORECASE,
)
_COORDINATED_QUESTION_SPLIT_RE = re.compile(
    r"\s*(?:,\s*)?(?:"
    r"\band\b\s+(?=(?:what|which|who|when|where|how|"
    r"is|are|does|do|must|the|its|their)\b)"
    r"|"
    r"และ\s*(?=(?:ต้อง|มี|คือ|เป็น|ส่ง|ใช้))"
    r")",
    re.IGNORECASE,
)
_EXPLICIT_COUNT_RE = re.compile(
    r"\b(?P<digit>\d{1,3})\s+(?:main\s+)?(?:rules?|items?|points?|steps?|requirements?|records?|forms?|rows?|entries?)\b|"
    r"\b(?P<word>one|two|three|four|five|six|seven|eight)\s+"
    r"(?:main\s+)?(?:rules?|items?|points?|steps?|requirements?|records?|forms?|rows?|entries?)\b|"
    r"(?P<thai_digit>[๐๑๒๓๔๕๖๗๘๙]{1,3})\s*(?:ข้อ|รายการ|ประเด็น|ขั้นตอน)",
    re.IGNORECASE,
)
_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
}

_PROPERTY_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("delivery_window", ("delivery window", "delivery time", "เวลาส่งมอบ", "กรอบเวลา")),
    ("status", ("status", "state", "สถานะ")),
    ("policy", ("policy", "policies", "archive policy", "archive policies", "นโยบาย", "นโยบายการเก็บรักษา", "นโยบายการเก็บถาวร")),
    ("quota", ("quota", "โควตา", "โควต้า")),
    ("region", ("region", "ภูมิภาค")),
    ("name", ("name", "ชื่อ", "รายชื่อ")),
    ("role", ("role", "position", "title", "ตำแหน่ง")),
    ("revision", ("revision", "revisions", "version", "versions", "ฉบับ", "เวอร์ชัน")),
    ("effective_condition", ("effective condition", "condition", "เงื่อนไขที่มีผล", "เงื่อนไข")),
    ("retention_period", ("retention period", "retention", "retained", "ระยะเวลาเก็บรักษา", "อายุการเก็บ")),
    ("archival_period", ("archival period", "archival periods", "archive period", "archival duration", "archive duration", "ระยะเวลาถาวร")),
    ("effective_date", ("effective date", "effective dates", "วันที่มีผล", "วันที่มีผลบังคับใช้")),
    ("date", ("launch date", "start date", "date", "วันที่", "วันเริ่ม", "วันเปิด")),
    ("duration", ("duration", "deadline", "review deadline", "period", "hours", "hour", "ระยะเวลา", "ระยะเวลาสัญญา", "ชั่วโมง", "กำหนดเวลา", "เส้นตาย")),
    ("month_count", ("month count", "number of months", "how many months", "จำนวนเดือน", "กี่เดือน")),
    ("length", ("character length", "password length", "length", "ความยาว")),
    ("character_count", ("character count", "characters", "ตัวอักษร", "จำนวนตัวอักษร")),
    ("weight", ("weight", "mass", "น้ำหนัก")),
    ("limit", ("upper limit", "lower limit", "limit", "threshold", "ขีดจำกัด")),
    ("capacity", ("capacity", "ความจุ")),
    ("risk_tier", ("risk tier", "risk level", "ระดับความเสี่ยง")),
    ("time", ("time", "start time", "end time", "เวลา", "กี่โมง")),
    ("page", ("page", "หน้า")),
    ("location", ("location", "venue", "สถานที่")),
    ("witness_count", ("witness count", "number of witnesses", "witnesses", "พยาน", "จำนวนพยาน")),
    ("count", ("count", "number", "จำนวน")),
    ("amount", ("amount", "total", "ยอดรวม", "จำนวนเงิน")),
    ("allowance", ("allowance", "meal allowance", "lunch allowance", "travel allowance", "daily allowance", "เบี้ยเลี้ยง", "ค่าใช้จ่าย", "วงเงิน")),
    ("queue", ("queue", "คิว")),
    ("target", ("target", "เป้าหมาย")),
    ("identifier", ("identifier", "record id", "item id", "รหัส", "เลขประจำตัว")),
    ("code", ("code", "รหัส")),
    ("approval", ("approval", "approved", "อนุมัติ", "ผู้อนุมัติ")),
    ("proposer", ("proposer", "proposed by", "ผู้เสนอเรื่อง", "ผู้เสนอ")),
    ("signatory", ("signatory", "signed by", "ผู้ลงนาม", "ลงนาม")),
    ("owner", ("delivery owner", "owner", "ผู้รับผิดชอบ", "เจ้าของ")),
    ("exception", ("exception", "ข้อยกเว้น", "ยกเว้น")),
    ("channel", ("channel", "channels", "ช่องทาง")),
    ("response_time", ("response time", "response-time", "เวลาตอบรับ", "เวลาตอบสนอง")),
    ("service_target", ("service target", "service targets", "เป้าหมายบริการ")),
    ("escalation_channel", ("escalation channel", "escalation channels", "ช่องทางยกระดับ")),
    ("heading", ("heading", "หัวข้อ", "หัวเรื่อง")),
    ("section_identity", ("section identity", "section identifier", "เอกลักษณ์ของส่วน")),
    ("column", ("column", "columns", "คอลัมน์")),
)

_NUMERIC_PROPERTIES = frozenset(
    {
        "quota",
        "budget",
        "total_budget",
        "price",
        "duration",
        "delivery_window",
        "retention_period",
        "effective_date",
        "date",
        "target",
        "count",
        "witness_count",
        "amount",
        "allowance",
        "length",
        "character_count",
        "weight",
        "limit",
        "capacity",
    }
)


_COUNT_PROPERTIES = frozenset(
    {"count", "witness_count", "month_count", "length", "character_count"}
)


_QUANTITATIVE_PROPERTIES = frozenset(
    {"weight", "limit", "capacity"}
)


_DURATION_PROPERTIES = frozenset(
    {
        "duration",
        "delivery_window",
        "retention_period",
        "archival_period",
        "month_count",
    }
)


_CHARACTER_COUNT_CUE_RE = re.compile(
    r"\bhow\s+many\s+characters?\b|"
    r"\bcharacter\s+(?:count|length)\b|"
    r"\b(?:minimum|maximum|upper|lower)?\s*length\b|"
    r"กี่ตัวอักษร|จำนวนตัวอักษร|ความยาว|"
    r"รหัสผ่าน[^?\n]*ยาว\s*(?:อย่างน้อย|อย่างมาก)?\s*(?:เท่าไร|เท่าไหร่)",
    re.IGNORECASE,
)
_ELAPSED_TIME_CUE_RE = re.compile(
    r"\bhow\s+many\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\b|"
    r"\bhow\s+long\b|"
    r"\bwithin\s+(?:what|which)\s+time\b|"
    r"\bwithin\s+(?:how\s+many|what|which)\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\b|"
    r"\bwithin\s+\d+\s*(?:minutes?|hours?|days?|weeks?|months?|years?)\b|"
    r"\b(?:deadline|time\s+window|elapsed\s+time)\b|"
    r"ภายใน\s*(?:กี่|\d+)?\s*(?:นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)|"
    r"(?:ใช้เวลา|ครบ|ได้|ต้องทำงาน)?[^?。]{0,40}กี่\s*(?:นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)",
    re.IGNORECASE,
)
_QUANTITY_UNIT_RE = re.compile(
    r"(?<![A-Za-z])(?:"
    r"kg|kgs?|kilograms?|g|grams?|mg|lbs?|pounds?|tons?|tonnes?|"
    r"mm|cm|meters?|metres?|km|inches?|in|feet|ft|"
    r"bytes?|kib|mib|gib|tib|kb|mb|gb|tb|"
    r"characters?|items?|records?|rows?|people|persons?|percent|%|"
    r"usd|eur|thb|บาท|เปอร์เซ็นต์|กรัม|กิโลกรัม|กิโลไบต์|"
    r"เมกะไบต์|กิกะไบต์|นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี"
    r")\b",
    re.IGNORECASE,
)
_TEMPORAL_VALUE_SURFACE_RE = re.compile(
    r"\b(?:within|after|before|by|every|in)\s+"
    r"\d+(?:[.,]\d+)?\s*"
    r"(?:minutes?|hours?|days?|weeks?|months?|years?)\b|"
    r"ภายใน\s*\d+(?:[.,]\d+)?\s*(?:นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)",
    re.IGNORECASE,
)
_THAI_SPELLED_DURATION_RE = re.compile(
    r"(?:(?:ศูนย์|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|ร้อย|พัน|หมื่น|แสน|ล้าน)\s*){1,12}"
    r"(?:นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)"
)


def _requested_value_types(
    query_text: str,
    property_name: str,
) -> tuple[str, ...]:
    """Compile answer-bearing surface shapes from the user-owned request.

    These markers describe the requested value, not a domain value or an
    expected answer.  They are deliberately checked against the captured
    source unit so a heading-only match cannot satisfy a numeric/time/date
    obligation.
    """

    normalized = _normalized(query_text)
    lowered = normalized.casefold()
    value_types: list[str] = []

    query_infers_shape = property_name in {
        "answer",
        "extract",
        "comparison",
        "summary",
        "status",
        "approval",
    }
    character_count_requested = bool(_CHARACTER_COUNT_CUE_RE.search(lowered))
    elapsed_time_requested = bool(_ELAPSED_TIME_CUE_RE.search(lowered))
    count_requested = (
        property_name in _COUNT_PROPERTIES
        or character_count_requested
        or bool(
            re.search(
                r"\b(?:how many|number of|count of)\b|"
                r"จำนวน|กี่(?:คน|ตัว|รายการ|ข้อ|พยาน|ครั้ง|ชิ้น)",
                lowered,
                re.IGNORECASE,
            )
        )
    )
    duration_requested = (
        property_name in _DURATION_PROPERTIES
        or elapsed_time_requested
        or bool(
            re.search(
                r"\bhow long\b|\bduration\b|\b(?:days?|weeks?|months?|years?)\b|"
                r"ระยะเวลา|กี่(?:วัน|สัปดาห์|เดือน|ปี|ชั่วโมง|นาที)",
                lowered,
                re.IGNORECASE,
            )
        )
    )
    time_requested = (
        property_name == "time" and not elapsed_time_requested
        or bool(
            not elapsed_time_requested
            and re.search(
                r"\b(?:what|which|at)\s+time\b|\bstart time\b|\btime\b|"
                r"กี่โมง|เวลา",
                lowered,
                re.IGNORECASE,
            )
            and query_infers_shape
        )
    )
    date_requested = (
        property_name in {"date", "effective_date"}
        or bool(
            re.search(
                r"\b(?:what|which)\s+date\b|\bwhen\b(?!\s+(?:may|can|could|should|must)\b)|\bdate\b|วันที่|วันเริ่ม",
                lowered,
                re.IGNORECASE,
            )
        ) and query_infers_shape
    )
    page_requested = (
        property_name == "page"
        or (
            bool(re.search(r"\b(?:what|which)\s+page\b|\bpage\b|หน้า", lowered))
            and query_infers_shape
        )
    )
    identifier_requested = (
        property_name in {"item", "identifier", "code", "record_id"}
        or bool(
            re.search(
                r"\b(?:id|identifier|record\s+id|item\s+id|code)\b|รหัส|เลขประจำตัว",
                lowered,
                re.IGNORECASE,
            )
        ) and query_infers_shape
    )
    number_requested = (
        property_name in _NUMERIC_PROPERTIES
        or bool(
            re.search(
                r"\b(?:how much|amount|total|numeric|number)\b|เท่าไหร่|เท่าไร|ยอดรวม|จำนวนเงิน",
                lowered,
                re.IGNORECASE,
            )
        ) and query_infers_shape
    )
    # A requested value shape outranks a lexical identifier alias.  For
    # example, ``access code`` names the subject of a character-count
    # question; it is not an identifier-valued answer.
    if count_requested or duration_requested or time_requested or date_requested or page_requested or number_requested:
        identifier_requested = False
    quantity_requested = property_name in _QUANTITATIVE_PROPERTIES
    boolean_requested = bool(
        re.search(
            r"^(?:is|are|was|were|can|could|does|do|will|would|should)\b|"
            r"\b(?:true|false|yes|no)\b|หรือไม่|ไหม\s*[?。]?$",
            lowered,
            re.IGNORECASE,
        )
    ) and query_infers_shape

    if duration_requested:
        value_types.append("duration")
    elif count_requested:
        value_types.append("count")
    elif time_requested:
        value_types.append("time")
    elif date_requested:
        value_types.append("date")
    elif page_requested:
        value_types.append("page")
    elif identifier_requested:
        value_types.append("identifier")
    elif number_requested:
        value_types.append("number")
    if quantity_requested:
        # Keep the ordinary numeric marker for diagnostics and add a typed
        # quantity marker that requires a source-owned unit/qualifier.
        if "number" not in value_types:
            value_types.append("number")
        value_types.append("quantity")
    if boolean_requested:
        value_types.append("boolean")
    return tuple(dict.fromkeys(value_types))


def source_surface_matches_value_types(
    slot: Any,
    text: str,
    scope_text: str = "",
) -> bool:
    """Return whether a source unit has the requested answer-bearing shape."""

    property_name = str(getattr(slot, "property", "") or "").casefold()
    # A coordinated retrieval query covers every slot. Inferring this slot's
    # value shape from it would, for example, require a project-budget value
    # to also contain the duration requested by a sibling slot.
    request_text = str(getattr(slot, "request_text", "") or "").strip()
    types = _requested_value_types(
        request_text or str(getattr(slot, "retrieval_query", "") or ""),
        property_name,
    )
    declared_types = tuple(
        str(getattr(invariant, "value", "") or "").casefold()
        for invariant in tuple(getattr(slot, "invariants", ()) or ())
        if str(getattr(invariant, "kind", "") or "").casefold() == "value_type"
        and getattr(invariant, "required", True)
    )
    types = tuple(dict.fromkeys((*types, *declared_types)))
    if not types:
        return True
    surface = _normalized(text)
    context = _normalized(" ".join(value for value in (scope_text, text) if value))
    has_number = bool(
        re.search(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)*(?![A-Za-z])", surface)
        or re.search(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b", surface, re.IGNORECASE)
        or re.search(r"[๐๑๒๓๔๕๖๗๘๙]", surface)
        or _THAI_SPELLED_DURATION_RE.search(surface)
    )
    has_quantity_unit = bool(_QUANTITY_UNIT_RE.search(surface))
    for value_type in types:
        if value_type in {"number", "count"} and not has_number:
            return False
        if value_type == "quantity" and not (has_number and has_quantity_unit):
            return False
        if value_type == "duration" and not (
            bool(
                re.search(
                    r"\d+(?:[.,]\d+)?\s*(?:business\s+)?(?:minutes?|hours?|days?|weeks?|months?|years?|"
                    r"นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)",
                    surface,
                    re.IGNORECASE,
                )
            )
            or (has_number and bool(re.search(r"duration|period|window|ระยะเวลา|กรอบเวลา", context, re.IGNORECASE)))
            or bool(_THAI_SPELLED_DURATION_RE.search(surface))
        ):
            return False
        if value_type == "time" and not (
            bool(re.search(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*(?:am|pm)\b|\d+\s*(?:โมง|นาฬิกา)", surface, re.IGNORECASE))
            or bool(_TEMPORAL_VALUE_SURFACE_RE.search(surface))
            or (has_number and bool(re.search(r"\btime\b|เวลา|โมง", context, re.IGNORECASE)))
        ):
            return False
        if value_type == "date" and not (
            bool(re.search(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b", surface))
            or bool(_TEMPORAL_VALUE_SURFACE_RE.search(surface))
            or (has_number and bool(re.search(r"date|วันที่|วันเริ่ม|วันเปิด", context, re.IGNORECASE)))
        ):
            return False
        if value_type == "page" and not (
            has_number and bool(re.search(r"\bpage\b|หน้า", context, re.IGNORECASE))
        ):
            return False
        if value_type == "identifier" and not (
            extract_normalized_identifiers(context)
            or bool(
                re.search(
                    r"\b[A-Za-z]{1,}[A-Za-z0-9]*[-_][A-Za-z0-9]+\b|"
                    r"\b[A-Za-z]{2,}\d+[A-Za-z0-9_-]*\b",
                    surface,
                )
            )
            or bool(re.search(r"\b(?:id|identifier|record|item|code)\s*[:#-]?\s*[A-Za-z0-9][A-Za-z0-9_-]*", context, re.IGNORECASE))
        ):
            return False
        if value_type == "boolean" and not re.search(
            r"\b(?:true|false|yes|no|active|inactive|approved|rejected|allowed|denied|enabled|disabled|open|closed)\b|"
            r"\b(?:must|may|can|cannot|prohibited|forbidden|optional|required|mandatory)\b|ใช่|ไม่ใช่|อนุมัติ|ห้าม|ได้|ไม่ได้|เปิด|ปิด",
            surface,
            re.IGNORECASE,
        ):
            return False
    return True


def _property_alias_matches(text: str) -> tuple[tuple[str, str], ...]:
    normalized = _normalized(text)
    matches: list[tuple[int, str, str]] = []
    for property_name, aliases in _PROPERTY_ALIASES:
        for alias in aliases:
            # Latin aliases are tokens, not substrings: ``name`` must not be
            # inferred from ``named`` and ``status`` must not be inferred
            # from an unrelated identifier. Thai aliases remain phrase based.
            if re.search(r"[A-Za-z0-9_]", alias):
                pattern = rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
            elif alias.casefold() == "หน้า":
                # Thai has no whitespace token boundary.  ``หน้า`` inside
                # ``หัวหน้า`` or ``หน้าสแกน`` is not a page-property token.
                # A question surface such as ``หน้าใด`` is nevertheless an
                # explicit page value request, so allow Thai interrogatives
                # and an ordinal after the alias.
                pattern = (
                    rf"{re.escape(alias)}"
                    rf"(?=(?:\s*(?:ใด|ไหน|อะไร|[0-9๐-๙]+))|$)"
                )
            else:
                pattern = re.escape(alias)
            match = re.search(pattern, normalized, re.IGNORECASE)
            if match is not None:
                matches.append((match.start(), property_name, alias))
    return tuple(
        (property_name, alias)
        for _position, property_name, alias in sorted(
            matches,
            key=lambda item: (item[0], -len(item[2])),
        )
    )


def _distinct_property_alias_matches(text: str) -> tuple[tuple[str, str], ...]:
    """Find explicitly named properties without overlapping alias leakage."""

    normalized = _normalized(text)
    candidates: list[tuple[int, int, str, str]] = []
    for property_name, aliases in _PROPERTY_ALIASES:
        for alias in aliases:
            if re.search(r"[A-Za-z0-9_]", alias):
                pattern = rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
            elif alias.casefold() == "หน้า":
                pattern = (
                    rf"{re.escape(alias)}"
                    rf"(?=(?:\s*(?:ใด|ไหน|อะไร|[0-9๐-๙]+))|$)"
                )
            else:
                pattern = re.escape(alias)
            match = re.search(pattern, normalized, re.IGNORECASE)
            if match is not None:
                candidates.append((match.start(), match.end(), property_name, alias))

    selected: list[tuple[int, int, str, str]] = []
    seen_properties: set[str] = set()
    for start, end, property_name, alias in sorted(
        candidates,
        key=lambda item: (item[0], -(item[1] - item[0]), item[2]),
    ):
        if property_name in seen_properties:
            continue
        # A generic alias such as ``date`` or ``count`` must not survive
        # inside a more specific canonical alias such as ``effective date``
        # or ``month count``.
        if any(
            other_start <= start
            and end <= other_end
            and (other_end - other_start) > (end - start)
            for other_start, other_end, _other_property, _other_alias in candidates
        ):
            continue
        selected.append((start, end, property_name, alias))
        seen_properties.add(property_name)
    return tuple(
        (property_name, alias)
        for _start, _end, property_name, alias in sorted(
            selected,
            key=lambda item: (item[0], -(item[1] - item[0]), item[2]),
        )
    )


_EXPLICIT_SUBJECT_PREFIX_RE = re.compile(
    r"(?:\b(?:for|of|on|about)\s+|(?:ของ|สำหรับ)\s*)"
    r"(?P<subject>[^?;,]+?)"
    r"(?=\s+(?:with|and|by|including|in|under|within|according\s+to|per|from|"
    r"ตาม|ใน|พร้อม|และ|กับ)\b|[?;,]|$)",
    re.IGNORECASE,
)
_SHARED_SUBJECT_CLAUSE_RE = re.compile(
    r"(?:,\s*)?\band\s+(?:what|which|who|when|where|how)\b",
    re.IGNORECASE,
)
_QUESTION_PREFIX_RE = re.compile(
    r"^(?:what|which|who|when|where|how)\s+(?:is|are|was|were|does|do)\s+"
    r"(?:the|a|an)\s+",
    re.IGNORECASE,
)
_SUBJECT_NOISE_RE = re.compile(
    r"^(?:the|a|an|this|that|its|their|record|item|entry|row)\s+|"
    r"\s+(?:delivery|status|policy|window|condition|period|duration|"
    r"heading|quota|region|name|control|section|chapter|part|standard|governance)\s*$",
    re.IGNORECASE,
)
_SUBJECT_SOURCE_NOUN_RE = re.compile(
    r"\b(?:document|file|pdf|table|matrix|register|registry|standard|notice|"
    r"handbook|policy|form|sheet|section|chapter|page)\b|"
    r"เอกสาร|ไฟล์|ตาราง|เมทริกซ์|ทะเบียน|มาตรฐาน|ประกาศ|คู่มือ|นโยบาย|"
    r"แบบฟอร์ม|หน้าสแกน|หน้าข้อความ",
    re.IGNORECASE,
)
_SOURCE_SCOPE_TERM_RE = re.compile(
    r"\b(?:table|tables|register|registry|standard|document|source|sheet|"
    r"scan|scanned|page|section|policy|form|record|records|database|"
    r"memo|memorandum|notice|handbook|bulletin)\b|"
    r"\b(?:created|updated|issued|effective|valid)\s+in\s+\d{4}\b",
    re.IGNORECASE,
)
_COMMAND_OR_CONDITION_FRAGMENT_RE = re.compile(
    r"^(?:identify|report|list|show|find|give|specify|describe)\b|"
    r"\b(?:its|their)\b|"
    r"\b(?:record|item|entry|row)\s+(?:created|updated|issued|effective|valid)\b",
    re.IGNORECASE,
)
_QUERY_SCOPE_TAIL_RE = re.compile(
    r"\b(?:in|under|within|according\s+to|per|from)\s+"
    r"(?P<scope>[^?;,]+?)(?=\s+(?:with|and|including|that|which|what)\b|[?;,]|$)",
    re.IGNORECASE,
)
_QUERY_FOR_SCOPE_RE = re.compile(
    r"\bfor\s+(?P<scope>(?:the|a|an)\s+[^?;,]+?)(?=\s+(?:with|and|including|that|which|what)\b|[?;,]|$)",
    re.IGNORECASE,
)
_TEMPORAL_RECORD_CONDITION_RE = re.compile(
    r"\b(?:record|records|item|items|entry|entries)\s+"
    r"(?:created|updated|issued|effective|valid)\s+"
    r"(?:on\s+or\s+(?:after|before)|after|before|in|during)\s+"
    r"(?:\d{4}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?|[A-Za-z]+\s+\d{4})\b|"
    r"(?:รายการ|ระเบียน|ข้อมูล|เอกสาร)\s*"
    r"(?:ที่)?\s*(?:สร้าง|จัดทำ|ออก|มีผล|ใช้ได้)\s*"
    r"(?:ตั้งแต่|ก่อน|หลัง|ในปี|ใน)\s*[0-9๐-๙]{2,4}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?",
    re.IGNORECASE,
)
_CONTROL_REFERENCE_RE = re.compile(
    r"\bcontrol\s*(?P<number>\d{1,3})\b|"
    r"\bcontrols?\s*(?P<number_plural>\d{1,3})\b",
    re.IGNORECASE,
)


def _looks_like_source_scope(value: str) -> bool:
    return bool(_SOURCE_SCOPE_TERM_RE.search(str(value or "")))


def _section_scope_topic(value: str) -> str | None:
    """Extract only the named topic from a bounded section scope.

    ``scope.document`` remains the document/collection constraint.  A
    separate topic is useful for flattened parent chunks because the same
    parent can contain several numbered sections; it must never be derived
    from a marker such as ``the section containing Control 20``.
    """

    cleaned = " ".join(str(value or "").split()).strip(" .,:;?!()[]{}")
    if not cleaned or re.search(r"\bcontaining\b|ที่มี|ซึ่งมี", cleaned, re.IGNORECASE):
        return None
    match = re.search(
        r"^(?:the|a|an)\s+(?P<topic>.+?)\s+"
        r"(?:section|chapter|part)\b",
        cleaned,
        re.IGNORECASE,
    )
    if match is None:
        return None
    topic = " ".join((match.group("topic") or "").split()).strip(" .,:;?!")
    if not topic or _is_unsafe_subject_fragment(topic):
        return None
    return topic


def _policy_document_scope(query_text: str) -> str | None:
    """Keep an archive-policy query on the policy document family."""

    match = re.search(
        r"\b(?:current|effective|applicable)\s+"
        r"(?P<policy>(?:archive|archival)\s+polic(?:y|ies))\b|"
        r"\b(?P<plain>(?:archive|archival)\s+polic(?:y|ies))\b|"
        r"นโยบาย(?:การเก็บถาวร|เก็บรักษา)",
        query_text,
        re.IGNORECASE,
    )
    if match is None:
        return None
    return "archive policy" if match.group("policy") or match.group("plain") else "นโยบายการเก็บถาวร"


def _structural_locator_topic(query_text: str) -> str | None:
    """Build a bounded locator topic from an explicit value surface."""

    if not re.search(
        r"\b(?:section|chapter|part|heading|control)\b|"
        r"หมวด|บท|ส่วน|หัวข้อ|control",
        query_text,
        re.IGNORECASE,
    ):
        return None
    match = re.search(
        r"(?<!\d)(?P<number>\d{1,4})\s+"
        r"(?P<unit>(?:business[- ]?)?(?:day|days|hour|hours|week|weeks|month|months))\b|"
        r"(?P<thai>[0-9๐-๙]+\s*(?:วัน|ชั่วโมง|สัปดาห์|เดือน))",
        query_text,
        re.IGNORECASE,
    )
    if match is None:
        return None
    value = " ".join(
        part
        for part in (
            "review" if re.search(r"\breview\b|ทบทวน|ตรวจ", query_text[: match.start()], re.IGNORECASE) else "",
            match.group("number") or match.group("thai") or "",
            match.group("unit") or "",
        )
        if part
    ).strip()
    return value or None


def _clean_source_scope(value: str) -> str | None:
    cleaned = " ".join(str(value or "").split()).strip(" .,:;?!()[]{}")
    if not cleaned or len(cleaned) > 100:
        return None
    if re.search(r"\b(?:what|which|who|when|where|how)\b|อะไร|ใคร|เมื่อไร|อย่างไร|กี่", cleaned, re.IGNORECASE):
        return None
    return cleaned


def _is_unsafe_subject_fragment(value: str) -> bool:
    cleaned = " ".join(str(value or "").split()).strip()
    if _COMMAND_OR_CONDITION_FRAGMENT_RE.search(cleaned):
        return True
    if _looks_like_source_scope(cleaned):
        # A bounded identifier such as ``record ZX-701`` is an entity; a
        # document/table/condition phrase is source scope, not ownership.
        if re.fullmatch(
            r"(?:the\s+)?(?:record|item|entry|row)\s+[A-Za-z0-9][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*",
            cleaned,
            re.IGNORECASE,
        ):
            return False
        return True
    return False


def _clean_bounded_subject(value: str) -> str | None:
    cleaned = " ".join(str(value or "").split()).strip(" .,:;?!()[]{}")
    # Source collection tails are scope, not entity ownership.  Strip them
    # before applying the unsafe-fragment check so ``North in the registry``
    # can still bind North while the registry remains a source constraint.
    cleaned = re.sub(
        r"\s+(?:in|within|under|according\s+to|per|from)\s+"
        r"(?:the\s+)?[^?;,]*(?:table|matrix|register|registry|document|"
        r"standard|notice|handbook|policy|database|sheet)[^?;,]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s+(?:ใน|จาก|ภายใต้|ตาม)\s*"
        r"(?:ทะเบียน|ตาราง|เอกสาร|มาตรฐาน|ประกาศ|คู่มือ|ฐานข้อมูล|แบบฟอร์ม)"
        r"[^?;,]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .,:;?!()[]{}")
    if _TEMPORAL_RECORD_CONDITION_RE.search(cleaned) or re.fullmatch(
        r"(?:on|in|after|before|or\s+after|or\s+before)\s+"
        r"(?:\d{4}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?|[A-Za-z]+\s+\d{4})",
        cleaned,
        flags=re.IGNORECASE,
    ):
        return None
    if _is_unsafe_subject_fragment(cleaned):
        return None
    cleaned = re.sub(
        r"\s*(?:คือ|เป็น)\s*(?:กี่(?:โมง|ตัวอักษร|ตัว|รายการ|ข้อ)?|จำนวน|เท่าไหร่|เท่าไร)\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .,:;?!()[]{}")
    cleaned = _SUBJECT_NOISE_RE.sub("", cleaned).strip(" .,:;?!()[]{}")
    if _SUBJECT_SOURCE_NOUN_RE.search(cleaned):
        return None
    if cleaned.casefold() in {
        "record",
        "records",
        "item",
        "items",
        "entry",
        "entries",
        "row",
        "rows",
        "form",
        "forms",
        "control",
        "section",
        "chapter",
        "part",
        "standard",
        "governance",
    }:
        return None
    if not cleaned or len(cleaned) > 80:
        return None
    if re.search(
        r"\b(?:what|which|who|when|where|how|is|are|does|do|and)\b|"
        r"อะไร|ใคร|เมื่อไร|อย่างไร|และ|กี่|จำนวน|เท่าไหร่|เท่าไร|โมง|ตัวอักษร",
        cleaned,
        re.IGNORECASE,
    ):
        return None
    return cleaned


def _bounded_query_subject(
    query_text: str,
    answer_spec: AnswerSpecification,
) -> str | None:
    """Extract one explicit subject without promoting a query tail."""

    candidates: list[str] = []
    for match in _EXPLICIT_SUBJECT_PREFIX_RE.finditer(query_text):
        candidate = _clean_bounded_subject(match.group("subject"))
        if candidate:
            candidates.append(candidate)

    # Thai source-scope wording commonly follows an unspaced entity clause
    # (``ของ North ในทะเบียน...``). Preserve the concrete Latin/identifier
    # token before the scope boundary even when the general look-ahead cannot
    # recognize that Thai preposition.
    for match in re.finditer(
        r"(?:ของ|สำหรับ)\s*(?P<subject>[A-Za-z][A-Za-z0-9_-]*)",
        query_text,
        re.IGNORECASE,
    ):
        candidate = _clean_bounded_subject(match.group("subject"))
        if candidate:
            candidates.append(candidate)

    # Shared-subject clauses such as "Project Atlas delivery window, and
    # what is its status" have no ownership preposition before the subject.
    # Locate the first known property and only accept a named prefix when a
    # second interrogative clause proves that the subject is shared.
    if _SHARED_SUBJECT_CLAUSE_RE.search(query_text):
        first_property_start: int | None = None
        for _property_name, aliases in _PROPERTY_ALIASES:
            for alias in aliases:
                pattern = (
                    rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
                    if re.search(r"[A-Za-z0-9_]", alias)
                    else re.escape(alias)
                )
                match = re.search(pattern, query_text, re.IGNORECASE)
                if match is not None and (
                    first_property_start is None
                    or match.start() < first_property_start
                ):
                    first_property_start = match.start()
        if first_property_start is not None:
            prefix = _QUESTION_PREFIX_RE.sub(
                "",
                query_text[:first_property_start],
            ).strip(" ,;:")
            candidate = _clean_bounded_subject(prefix)
            if candidate and re.search(
                r"[A-Z][A-Za-z0-9_-]*|[\u0e00-\u0e7f]{2,}",
                candidate,
            ):
                candidates.append(candidate)

    # Only retain a previously compiled scope when it is already a bounded
    # subject. Broad strings containing requested properties or
    # interrogative tails are deliberately discarded.
    for value in answer_spec.scope.values():
        candidate = _clean_bounded_subject(value)
        if candidate and not re.search(
            r"(?:^|\s)(?:records?|forms?|entries|items?)$",
            candidate,
            re.IGNORECASE,
        ):
            candidates.append(candidate)

    # Scalar noun phrases commonly place the bounded subject immediately
    # before the requested property (``the storage limit``).  Preserve that
    # subject when no stronger ``for/of/on/about`` subject was found; it gives
    # acquisition a source-owned identity for vertical tables without
    # promoting the document scope (``in the service limit table``).
    if not candidates:
        property_matches = _obligation_property_matches(query_text)
        if len(property_matches) == 1:
            alias = property_matches[0][1]
            alias_match = re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
                if re.search(r"[A-Za-z0-9_]", alias)
                else re.escape(alias),
                query_text,
                re.IGNORECASE,
            )
            if alias_match is not None:
                prefix = query_text[:alias_match.start()]
                prefix = re.sub(
                    r"^(?:what|which|who|when|where|how)\s+"
                    r"(?:(?:is|are|was|were|does|do)\s+)?"
                    r"(?:the|a|an)\s+",
                    "",
                    prefix,
                    flags=re.IGNORECASE,
                ).strip(" ,;:")
                candidate = _clean_bounded_subject(prefix)
                # An unmarked Thai noun/verb string before a property is not
                # enough to establish entity ownership (for example
                # ``ระบบหลักเริ่มทำงานกี่โมง``).  Explicit ``ของ/สำหรับ``
                # ownership remains supported above; this fallback is only
                # for bounded Latin/identifier-style subjects.
                if candidate and re.search(r"[A-Za-z0-9]", candidate):
                    candidates.append(candidate)

    unique = tuple(dict.fromkeys(_compact(item) for item in candidates if item))
    if len(unique) != 1:
        return None
    return next(item for item in candidates if _compact(item) == unique[0])


_EXPLICIT_SUBJECT_PREFIX_RE = re.compile(
    r"(?:\b(?:for|of|on|about)\s+|(?:ของ|สำหรับ)\s*)"
    r"(?P<subject>[^?;,]+?)"
    r"(?=\s+(?:with|and|by|including|in|under|within|according\s+to|per|from|"
    r"ตาม|พร้อม|และ|กับ)\b|[?;,]|$)",
    re.IGNORECASE,
)
_SHARED_SUBJECT_CLAUSE_RE = re.compile(
    r"(?:,\s*)?\band\s+(?:what|which|who|when|where|how)\b",
    re.IGNORECASE,
)
_QUESTION_PREFIX_RE = re.compile(
    r"^(?:what|which|who|when|where|how)\s+(?:is|are|was|were|does|do)\s+"
    r"(?:the|a|an)\s+",
    re.IGNORECASE,
)
_SUBJECT_NOISE_RE = re.compile(
    r"^(?:the|a|an|this|that|its|their|record|item|entry|row)\s+|"
    r"\s+(?:delivery|status|policy|window|condition|period|duration|"
    r"heading|quota|region|name|control|section|chapter|part|standard|governance)\s*$",
    re.IGNORECASE,
)


def _clean_bounded_subject(value: str) -> str | None:
    cleaned = " ".join(str(value or "").split()).strip(" .,:;?!()[]{}")
    if _is_unsafe_subject_fragment(cleaned):
        return None
    cleaned = re.sub(
        r"\s*(?:คือ|เป็น)\s*(?:กี่(?:โมง|ตัวอักษร|ตัว|รายการ|ข้อ)?|จำนวน|เท่าไหร่|เท่าไร)\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .,:;?!()[]{}")
    cleaned = _SUBJECT_NOISE_RE.sub("", cleaned).strip(" .,:;?!()[]{}")
    if cleaned.casefold() in {
        "record",
        "records",
        "item",
        "items",
        "entry",
        "entries",
        "row",
        "rows",
        "form",
        "forms",
        "control",
        "section",
        "chapter",
        "part",
        "standard",
        "governance",
    }:
        return None
    if not cleaned or len(cleaned) > 80:
        return None
    if re.search(
        r"\b(?:what|which|who|when|where|how|is|are|does|do|and)\b|"
        r"อะไร|ใคร|เมื่อไร|อย่างไร|และ|กี่|จำนวน|เท่าไหร่|เท่าไร|โมง|ตัวอักษร",
        cleaned,
        re.IGNORECASE,
    ):
        return None
    return cleaned


def _bounded_query_subject(
    query_text: str,
    answer_spec: AnswerSpecification,
) -> str | None:
    """Extract one explicit subject without promoting a query tail."""

    candidates: list[str] = []
    for match in _EXPLICIT_SUBJECT_PREFIX_RE.finditer(query_text):
        candidate = _clean_bounded_subject(match.group("subject"))
        if candidate:
            candidates.append(candidate)

    # Shared-subject clauses such as "Project Atlas delivery window, and
    # what is its status" have no ownership preposition before the subject.
    # Locate the first known property and only accept a named prefix when a
    # second interrogative clause proves that the subject is shared.
    if _SHARED_SUBJECT_CLAUSE_RE.search(query_text):
        first_property_start: int | None = None
        for _property_name, aliases in _PROPERTY_ALIASES:
            for alias in aliases:
                pattern = (
                    rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
                    if re.search(r"[A-Za-z0-9_]", alias)
                    else re.escape(alias)
                )
                match = re.search(pattern, query_text, re.IGNORECASE)
                if match is not None and (
                    first_property_start is None
                    or match.start() < first_property_start
                ):
                    first_property_start = match.start()
        if first_property_start is not None:
            prefix = _QUESTION_PREFIX_RE.sub(
                "",
                query_text[:first_property_start],
            ).strip(" ,;:")
            candidate = _clean_bounded_subject(prefix)
            # An unmarked Thai noun/verb string before a property is not
            # enough to establish entity ownership (for example
            # ``ระบบหลักเริ่มทำงานกี่โมง``).  Explicit ``ของ/สำหรับ``
            # ownership remains supported above; this fallback is only
            # for bounded Latin/identifier-style subjects.
            if candidate and re.search(r"[A-Za-z0-9]", candidate):
                candidates.append(candidate)

    # Only retain a previously compiled scope when it is already a bounded
    # subject. Broad strings containing requested properties or
    # interrogative tails are deliberately discarded.
    for value in answer_spec.scope.values():
        candidate = _clean_bounded_subject(value)
        if candidate and not re.search(
            r"(?:^|\s)(?:records?|forms?|entries|items?)$",
            candidate,
            re.IGNORECASE,
        ):
            candidates.append(candidate)

    # Scalar noun phrases commonly place the bounded subject immediately
    # before the requested property (``the storage limit``). Preserve that
    # subject when no stronger ``for/of/on/about`` subject was found; it gives
    # acquisition a source-owned identity for vertical tables without
    # promoting the document scope (``in the service limit table``).
    if not candidates:
        property_matches = _obligation_property_matches(query_text)
        if len(property_matches) == 1:
            alias = property_matches[0][1]
            alias_match = re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
                if re.search(r"[A-Za-z0-9_]", alias)
                else re.escape(alias),
                query_text,
                re.IGNORECASE,
            )
            if alias_match is not None:
                prefix = query_text[:alias_match.start()]
                prefix = re.sub(
                    r"^(?:what|which|who|when|where|how)\s+"
                    r"(?:(?:is|are|was|were|does|do)\s+)?"
                    r"(?:the|a|an)\s+",
                    "",
                    prefix,
                    flags=re.IGNORECASE,
                ).strip(" ,;:")
                candidate = _clean_bounded_subject(prefix)
                # An unmarked Thai noun/verb string before a property is not
                # enough to establish entity ownership (for example
                # ``ระบบหลักเริ่มทำงานกี่โมง``).  Explicit ``ของ/สำหรับ``
                # ownership remains supported above; this fallback is only
                # for bounded Latin/identifier-style subjects.
                if candidate and re.search(r"[A-Za-z0-9]", candidate):
                    candidates.append(candidate)

    unique = tuple(dict.fromkeys(_compact(item) for item in candidates if item))
    if len(unique) != 1:
        return None
    return next(item for item in candidates if _compact(item) == unique[0])


def _clean_bounded_subject(value: str) -> str | None:
    """Keep entity ownership separate from source and temporal scope."""

    cleaned = " ".join(str(value or "").split()).strip(" .,:;?!()[]{}")
    cleaned = re.sub(
        r"\s+(?:in|within|under|according\s+to|per|from)\s+"
        r"(?:the\s+)?[^?;,]*(?:table|matrix|register|registry|document|"
        r"standard|notice|handbook|policy|database|sheet)[^?;,]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s+(?:ใน|จาก|ภายใต้|ตาม)\s*"
        r"(?:ทะเบียน|ตาราง|เอกสาร|มาตรฐาน|ประกาศ|คู่มือ|ฐานข้อมูล|แบบฟอร์ม)"
        r"[^?;,]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .,:;?!()[]{}")
    if _TEMPORAL_RECORD_CONDITION_RE.search(cleaned) or re.fullmatch(
        r"(?:on|in|after|before|or\s+after|or\s+before)\s+"
        r"(?:\d{4}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?|[A-Za-z]+\s+\d{4})",
        cleaned,
        flags=re.IGNORECASE,
    ):
        return None
    if _is_unsafe_subject_fragment(cleaned):
        return None
    cleaned = re.sub(
        r"\s*(?:คือ|เป็น)\s*(?:กี่(?:โมง|ตัวอักษร|ตัว|รายการ|ข้อ)?|จำนวน|เท่าไหร่|เท่าไร)\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .,:;?!()[]{}")
    cleaned = _SUBJECT_NOISE_RE.sub("", cleaned).strip(" .,:;?!()[]{}")
    if _SUBJECT_SOURCE_NOUN_RE.search(cleaned):
        return None
    if cleaned.casefold() in {
        "record",
        "records",
        "item",
        "items",
        "entry",
        "entries",
        "row",
        "rows",
        "form",
        "forms",
        "control",
        "section",
        "chapter",
        "part",
        "standard",
        "governance",
    }:
        return None
    if not cleaned or len(cleaned) > 80:
        return None
    if re.search(
        r"\b(?:what|which|who|when|where|how|is|are|does|do|and)\b|"
        r"อะไร|ใคร|เมื่อไร|อย่างไร|และ|กี่|จำนวน|เท่าไหร่|เท่าไร|โมง|ตัวอักษร",
        cleaned,
        re.IGNORECASE,
    ):
        return None
    return cleaned


def _normalized(text: str) -> str:
    # OCR repair can expose Thai SARA AM as a decomposed sequence (``จํานวน``)
    # after the first compatibility pass.  Recompose after the repair so
    # query aliases and captured source surfaces use the same canonical form.
    repaired = normalize_known_ocr_artifacts(
        unicodedata.normalize("NFKC", text or "")
    )
    # Unicode compatibility normalization expands Thai SARA AM (U+0E33)
    # into NIKHAHIT + AA.  Python's NFC does not recompose that Thai pair, so
    # restore the single code point explicitly for stable phrase matching.
    repaired = repaired.replace("\u0e4d\u0e32", "\u0e33")
    return " ".join(unicodedata.normalize("NFC", repaired).split())


def _compact(text: str) -> str:
    return re.sub(
        r"[^0-9a-z\u0e00-\u0e7f]+",
        "",
        _normalized(text).casefold(),
    )


_OPERAND_IDENTITY_STOPWORDS = frozenset(
    {
        "what",
        "which",
        "time",
        "status",
        "service",
        "target",
        "targets",
        "channel",
        "channels",
        "policy",
        "policies",
        "record",
        "records",
        "page",
        "pages",
        "column",
        "columns",
    }
)


def operand_identity_proven(requested: str, source: str) -> bool:
    """Prove one comparison operand inside one exact source-owned unit.

    Binding and canonicalization share this predicate so a source unit cannot
    be accepted during acquisition and rejected later solely because the
    surrounding descriptive phrase was translated.  Cross-language matching
    still requires a stable Latin operand token in the exact unit; query
    relevance or parent-wide context is never sufficient.
    """

    requested_key = _compact(requested)
    source_key = _compact(source)
    if not requested_key or not source_key:
        return False
    requested_identifiers = extract_normalized_identifiers(requested)
    if requested_identifiers and not requested_identifiers.issubset(
        extract_normalized_identifiers(source)
    ):
        return False
    requested_terms = tuple(
        term
        for term in semantic_terms(_normalized(requested))
        if term not in _OPERAND_IDENTITY_STOPWORDS
    )
    source_terms = tuple(
        term
        for term in semantic_terms(_normalized(source))
        if term not in _OPERAND_IDENTITY_STOPWORDS
    )
    negation_terms = {"not", "no", "never", "without", "ไม่", "มิ", "ห้าม"}
    requested_negation = {
        term for term in requested_terms
        if term in negation_terms or term.startswith("ไม่")
    }
    source_negation = {
        term for term in source_terms
        if term in negation_terms or term.startswith("ไม่")
    }
    if requested_negation and not source_negation:
        return False
    if requested_key in source_key:
        return True
    requested_thai = "".join(re.findall(r"[\u0e00-\u0e7f]", requested_key))
    source_thai = "".join(re.findall(r"[\u0e00-\u0e7f]", source_key))
    if len(requested_thai) >= 6 and len(source_thai) >= 6:
        ngrams = {
            requested_thai[index : index + 3]
            for index in range(len(requested_thai) - 2)
        }
        if ngrams:
            shared = sum(gram in source_thai for gram in ngrams)
            if shared / len(ngrams) >= 0.5:
                return True
    requested_latin = {
        token for token in requested_terms
        if re.fullmatch(r"[a-z][a-z0-9_-]{3,}", token)
    }
    source_latin = {
        token for token in source_terms
        if re.fullmatch(r"[a-z][a-z0-9_-]{3,}", token)
    }
    if (
        re.search(r"[\u0e00-\u0e7f]", requested)
        and requested_latin & source_latin
    ):
        return True
    requested_tokens = set(requested_terms)
    source_tokens = set(source_terms)
    return bool(
        requested_tokens
        and len(requested_tokens & source_tokens) / len(requested_tokens) >= 0.75
    )


def _stable_slot_id(payload: Mapping[str, Any]) -> str:
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    return f"slot-{digest}"


_SCALAR_TOPIC_STOPWORDS = frozenset(
    {
        "what",
        "which",
        "who",
        "when",
        "where",
        "how",
        "long",
        "many",
        "much",
        "is",
        "are",
        "was",
        "were",
        "does",
        "do",
        "did",
        "be",
        "been",
        "being",
        "the",
        "a",
        "an",
        "for",
        "of",
        "on",
        "about",
        "and",
        "or",
        "to",
        "within",
        "under",
        "from",
        "according",
        "per",
        "based",
        "as",
        "stated",
        "in",
        "must",
        "should",
        "may",
        "can",
        "could",
        "would",
        "please",
        "tell",
        "give",
        "report",
        "find",
        "show",
        "list",
        "retained",
        "applies",
    }
)


def _scalar_topic_scope(query_text: str) -> str | None:
    """Extract a bounded subject-matter scope for an unowned scalar query.

    A scalar question can be relevant to several documents without making
    every matching value an answer.  When no explicit entity/source scope was
    compiled, retain the small noun phrase around the requested property as
    a typed acquisition constraint.  This is deliberately lexical and
    source-verifiable; it is not a model- or expected-fact-derived subject.
    """

    normalized = _normalized(query_text).strip(" ?!.,;:")
    if not normalized:
        return None
    property_name = ""
    property_alias = ""
    property_matches = _obligation_property_matches(normalized)
    if len(property_matches) == 1:
        property_name, property_alias = property_matches[0]
        if not property_alias:
            return None
        work = re.sub(
            re.escape(property_alias),
            " ",
            normalized,
            flags=re.IGNORECASE,
        )
    else:
        # Some languages express the requested value only through an
        # interrogative shape (for example ``...ลาพักร้อนได้กี่วัน``).  Keep
        # the noun/topic before that shape as a bounded acquisition scope;
        # never turn the entire question into an unowned answer slot.
        value_cue = re.search(
            r"กี่(?:ตัวอักษร|ตัว|รายการ|ข้อ|พยาน|ครั้ง|ชิ้น|วัน|เดือน|ปี|ชั่วโมง|นาที|โมง)?|"
            r"เท่าไหร่|เท่าไร|how\s+many|how\s+long|what\s+time",
            normalized,
            re.IGNORECASE,
        )
        if value_cue is None:
            explicit_topic = re.fullmatch(
                r"แล้ว\s*(?P<topic>.+?)\s*(?:ล่ะ|ละ)", normalized,
            )
            if explicit_topic is None:
                return None
            work = explicit_topic.group("topic").strip()
        else:
            work = normalized[: value_cue.start()]
        work = re.sub(r"(?:ได้|คือ|เป็น|เท่ากับ)\s*$", "", work).strip()

    # A source noun tail is a search boundary, not part of the subject.  In
    # Thai the boundary is often unspaced (``...ในหน้าสแกนของประกาศ``), so
    # cut at the first preposition that leads into a known source surface.
    work = re.sub(
        r"(?:ใน|จาก|ตาม|ของ)(?=[^\n]{0,100}(?:หน้าสแกน|หน้าข้อความ|ประกาศ|เอกสาร|มาตรฐาน|ทะเบียน|ตาราง|แบบฟอร์ม))[^\n]*$",
        " ",
        work,
        flags=re.IGNORECASE,
    )

    # Thai has no whitespace tokenization.  A leading noun phrase before a
    # modal/action/value cue is the safest bounded topic surface (for
    # example, ``กรณีฉุกเฉิน`` in an emergency-notification question).
    thai_cue = re.search(
        r"(?:ต้อง|ให้|คือ|เป็น|ภายใน|ก่อน|หลัง|กี่|จำนวน|เท่าไร|เท่าไหร่|"
        r"เริ่ม|ทำงาน|แจ้ง|กำหนด|ตรวจสอบ|เก็บ)",
        work,
    )
    if thai_cue is not None and re.search(r"[฀-๿]", work[: thai_cue.start() + 1]):
        work = work[: thai_cue.start()]

    tokens = re.findall(
        r"[A-Za-z][A-Za-z0-9_-]{1,}|[฀-๿]{2,}",
        work,
    )
    kept = [
        token
        for token in tokens
        if token.casefold() not in _SCALAR_TOPIC_STOPWORDS
        and token.casefold() not in {property_name.casefold(), property_alias.casefold()}
    ]
    if not kept:
        return None
    topic = " ".join(kept).strip()
    if len(_compact(topic)) < 3:
        return None
    if re.fullmatch(r"(?:topic|question|answer|information|data)", topic, re.IGNORECASE):
        return None
    return topic


def collection_request_supported(slot: Any) -> bool:
    """Use captured query ownership, not a field label or inferred scope."""
    constraints = tuple(getattr(slot, "source_constraints", ()) or ())
    if not any(c.kind == "scope.collection" for c in constraints):
        return True
    requests = [c.value for c in constraints if c.kind == "collection.request"]
    return len(requests) == 1 and supported_named_collection_request(requests[0])


def collection_source_spans(slot: Any, text: str) -> tuple[tuple[str, int, int], ...]:
    """Prove one complete labeled collection using exact original offsets.

    Shared by acquisition and acceptance; replaces the permissive bullet-prefix
    parser. Parent end is not a closure for an uncounted bullet collection.
    """
    if not collection_request_supported(slot) or slot.property != "name":
        return ()
    labels = [c.value for c in slot.source_constraints if c.kind == "scope.collection"]
    requests = [c.value for c in slot.source_constraints if c.kind == "collection.request"]
    if len(labels) != 1 or len(requests) != 1:
        return ()
    recognized = explicit_named_collection(requests[0])
    if recognized is None:
        return ()
    count = recognized[0]
    def label_key(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", value.casefold()).rstrip("s")
    lines = list(re.finditer(r"[^\r\n]+", text))
    matches = [(i, line) for i, line in enumerate(lines)
               if ":" in line.group() and label_key(line.group().partition(":")[0]) == label_key(labels[0])]
    if len(matches) != 1:
        return ()
    index, line = matches[0]
    label, _, body = line.group().partition(":")
    following = [m for m in lines[index + 1:] if m.group().strip()]
    # Only a separately labeled optional collection closes this bounded
    # required/mandatory list. Notes and arbitrary prose are not boundaries.
    closing = re.compile(r"\s*optional(?:\s+(?:[A-Za-z -]+\s+)?(?:items?|documents?))?\s*:", re.I)
    forbidden = re.compile(r"\b(?:if|unless|except|when|without|not|only|or|including|such|must|may|and)\b", re.I)
    values: list[tuple[str, int, int]] = []
    if body.strip():
        if count is None and not body.rstrip().endswith("."):
            return ()
        if following and not closing.match(following[0].group()):
            return ()
        if re.search(r"[()]|[,;]\s*[,;]|^\s*[,;]|[,;]\s*\.?\s*$", body):
            return ()
        for item in re.finditer(r"[^,;]+", body):
            raw = item.group()
            value = raw.strip().removesuffix(".").strip()
            value = re.sub(r"^and\s+", "", value, flags=re.I)
            start = line.start() + len(label) + 1 + item.start() + raw.find(value)
            values.append((value, start, start + len(value)))
    else:
        closed = False
        for item in following:
            if closing.match(item.group()):
                closed = True
                break
            bullet = re.fullmatch(r"\s*[-*•]\s+(?P<value>\S[^\r\n]*)", item.group())
            if bullet is None:
                return ()
            value = bullet.group("value").strip().removesuffix(".").strip()
            start = item.start() + bullet.start("value")
            values.append((value, start, start + len(value)))
        if count is None and not closed:
            return ()
    if not values or any(not re.fullmatch(r"[A-Za-z][A-Za-z -]{0,80}", v)
                         or forbidden.search(v) for v, _, _ in values):
        return ()
    if len({label_key(v) for v, _, _ in values}) != len(values):
        return ()
    if count is not None and len(values) != count:
        return ()
    return tuple(values)


def application_collection_category(slot: Any) -> str | None:
    """Return the application category owned by the answer specification."""

    values = [
        str(constraint.value or "").strip().casefold()
        for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
        if constraint.kind == "scope.application_category"
    ]
    if len(values) != 1 or values[0] not in {
        "documents",
        "eligibility",
        "procedure",
    }:
        return None
    return values[0]


def application_collection_request_supported(slot: Any) -> bool:
    requests = [
        str(constraint.value or "")
        for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
        if constraint.kind == "scope.application_request"
    ]
    return len(requests) == 1 and supported_application_collection_request(
        requests[0]
    )


_APPLICATION_HEADING_PATTERNS = {
    "documents": re.compile(
        r"(?:เอกสาร|หลักฐาน).*(?:สมัคร|application)|"
        r"(?:สมัคร|application).*(?:เอกสาร|หลักฐาน|documents?)",
        re.IGNORECASE,
    ),
    "eligibility": re.compile(
        r"คุณสมบัติ.*(?:ผู้สมัคร|ผู้มีสิทธิ์)|(?:ผู้สมัคร|ผู้มีสิทธิ์).*คุณสมบัติ|"
        r"\b(?:eligibility|applicant\s+qualifications?)\b",
        re.IGNORECASE,
    ),
    "procedure": re.compile(
        r"(?:ขั้นตอน|วิธีการ|วิธี).*(?:สมัคร|application)|"
        r"(?:สมัคร|application).*(?:ขั้นตอน|procedure|process)",
        re.IGNORECASE,
    ),
}
_APPLICATION_MAJOR_HEADING_RE = re.compile(
    r"^\s*(?P<major>[0-9๐-๙]+)[.)]\s+(?P<body>\S.*)$"
)
_APPLICATION_MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(?P<body>\S.*)$")
_APPLICATION_TABLE_BLOCK_RE = re.compile(
    r"\[Table column\s+(?P<column>[0-9]+)\]\s*"
    r"(?P<body>[\s\S]*?)\s*"
    r"\[/Table column\s+(?P=column)\]",
    re.IGNORECASE,
)
_APPLICATION_TABLE_HEADER_RE = re.compile(
    r"\[Table header\s+(?P<id>[^\]]+)\]\s*"
    r"(?P<body>[\s\S]*?)\s*"
    r"\[/Table header\s+(?P=id)\]",
    re.IGNORECASE,
)
_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def _application_number(value: str) -> int | None:
    try:
        return int(str(value or "").translate(_THAI_DIGITS))
    except ValueError:
        return None


def _application_source_groups(
    sources: Sequence[tuple[str, str | None, str | None, int | None]],
) -> tuple[tuple[tuple[int, str, str | None, str | None, int], ...], ...]:
    """Group captured parents by one verified document/run and contiguity."""

    by_identity: dict[
        tuple[str, str], list[tuple[int, str, str | None, str | None, int]]
    ] = {}
    for position, source in enumerate(sources):
        text, document_id, ingestion_run_id, chunk_index = source
        if (
            not str(text or "").strip()
            or not str(document_id or "").strip()
            or not str(ingestion_run_id or "").strip()
            or chunk_index is None
        ):
            continue
        by_identity.setdefault(
            (str(document_id), str(ingestion_run_id)), []
        ).append(
            (position, str(text), document_id, ingestion_run_id, int(chunk_index))
        )

    groups: list[tuple[tuple[int, str, str | None, str | None, int], ...]] = []
    for rows in by_identity.values():
        ordered = sorted(rows, key=lambda row: row[4])
        current: list[tuple[int, str, str | None, str | None, int]] = []
        for row in ordered:
            if current and row[4] != current[-1][4] + 1:
                groups.append(tuple(current))
                current = []
            current.append(row)
        if current:
            groups.append(tuple(current))
    return tuple(groups)


def _application_section_lines(
    group: Sequence[tuple[int, str, str | None, str | None, int]],
    category: str,
) -> tuple[str, list[tuple[int, str, int, int]], int, int] | None:
    """Locate one explicitly closed category section and retain local offsets."""

    lines = [
        (position, match.group(), match.start(), match.end())
        for position, text, _document_id, _run_id, _chunk_index in group
        for match in re.finditer(r"[^\r\n]+", text)
    ]
    candidates: list[tuple[int, str | None]] = []
    pattern = _APPLICATION_HEADING_PATTERNS[category]
    table_depth = 0
    for index, (_position, raw, _start, _end) in enumerate(lines):
        stripped = raw.strip()
        if re.fullmatch(r"\[Table (?:column|row|header)[^\]]*\]", stripped, re.I):
            table_depth += 1
            continue
        if re.fullmatch(r"\[/Table (?:column|row|header)[^\]]*\]", stripped, re.I):
            table_depth = max(0, table_depth - 1)
            continue
        if table_depth:
            continue
        major = _APPLICATION_MAJOR_HEADING_RE.match(raw)
        markdown = _APPLICATION_MARKDOWN_HEADING_RE.match(raw)
        body = major.group("body") if major else markdown.group("body") if markdown else ""
        if body and pattern.search(body):
            candidates.append((index, major.group("major") if major else None))
    if len(candidates) != 1:
        return None
    heading_index, major_surface = candidates[0]
    boundary_index: int | None = None
    table_depth = 0
    for index in range(heading_index + 1, len(lines)):
        raw = lines[index][1]
        stripped = raw.strip()
        if re.fullmatch(r"\[Table (?:column|row|header)[^\]]*\]", stripped, re.I):
            table_depth += 1
            continue
        if re.fullmatch(r"\[/Table (?:column|row|header)[^\]]*\]", stripped, re.I):
            table_depth = max(0, table_depth - 1)
            continue
        if table_depth:
            continue
        major = _APPLICATION_MAJOR_HEADING_RE.match(raw)
        markdown = _APPLICATION_MARKDOWN_HEADING_RE.match(raw)
        if markdown is not None or (
            major is not None and major.group("major") != major_surface
        ):
            boundary_index = index
            break
    if boundary_index is None:
        return None
    major = str(_application_number(major_surface) or "")
    return major, lines, heading_index, boundary_index


def _application_numbered_spans(
    *,
    category: str,
    major: str,
    source_texts: Mapping[int, str],
    lines: Sequence[tuple[int, str, int, int]],
    heading_index: int,
    boundary_index: int,
) -> tuple[tuple[int, str, str, int, int], ...]:
    if not major:
        return ()
    item_re = re.compile(
        rf"^\s*{re.escape(major)}[.]\s*(?P<minor>[0-9๐-๙]+)\s+"
        r"(?P<body>\S.*)$"
    )
    starts: list[tuple[int, int, int]] = []
    for index in range(heading_index + 1, boundary_index):
        match = item_re.match(lines[index][1])
        if match is not None:
            minor = _application_number(match.group("minor"))
            if minor is None:
                return ()
            starts.append((index, minor, match.start("body")))
    if len(starts) < 2 or [minor for _index, minor, _start in starts] != list(
        range(1, len(starts) + 1)
    ):
        return ()

    spans: list[tuple[int, str, str, int, int]] = []
    for ordinal, (start_index, minor, body_start) in enumerate(starts):
        stop_index = (
            starts[ordinal + 1][0]
            if ordinal + 1 < len(starts)
            else boundary_index
        )
        item_lines = list(lines[start_index:stop_index])
        if category == "procedure":
            marker = next(
                (
                    offset
                    for offset, (_position, raw, _start, _end) in enumerate(item_lines)
                    if re.match(r"\s*\[Table ", raw, re.I)
                ),
                None,
            )
            if marker is not None:
                item_lines = item_lines[:marker]
        by_source: dict[int, list[tuple[str, int, int]]] = {}
        for line_offset, (position, raw, start, end) in enumerate(item_lines):
            if not raw.strip() or re.match(r"\s*\[/?Table ", raw, re.I):
                continue
            local_start = start + (body_start if line_offset == 0 else len(raw) - len(raw.lstrip()))
            value = raw[local_start - start :].strip()
            if not value:
                continue
            value_start = start + raw.find(value)
            by_source.setdefault(position, []).append((value, value_start, value_start + len(value)))
        if not by_source:
            return ()
        item_key = f"{category}:{major}.{minor}"
        for position, fragments in by_source.items():
            start = fragments[0][1]
            end = fragments[-1][2]
            value = source_texts[position][start:end]
            spans.append((position, item_key, value, start, end))
    return tuple(spans)


def _application_document_spans(
    *,
    group: Sequence[tuple[int, str, str | None, str | None, int]],
    lines: Sequence[tuple[int, str, int, int]],
    heading_index: int,
    boundary_index: int,
) -> tuple[tuple[int, str, str, int, int], ...]:
    section_ranges: dict[int, tuple[int, int]] = {}
    for position, _raw, start, end in lines[heading_index:boundary_index]:
        current = section_ranges.get(position)
        section_ranges[position] = (
            min(current[0], start) if current else start,
            max(current[1], end) if current else end,
        )

    row_blocks: list[tuple[int, str, str, int, int]] = []
    header_scopes: set[str] = set()
    for position, text, _document_id, _run_id, _chunk_index in group:
        section_range = section_ranges.get(position)
        if section_range is None:
            continue
        section_start, section_end = section_range
        for header in _APPLICATION_TABLE_HEADER_RE.finditer(text):
            if section_start <= header.start() and header.end() <= section_end:
                header_scopes.add(" ".join(header.group("id").split()).strip())
        for marker, row_id, body, body_start, body_end in explicit_record_blocks(text):
            if (
                marker.casefold() == "table row"
                and section_start <= body_start
                and body_end <= section_end
            ):
                row_blocks.append((position, row_id, body, body_start, body_end))

    if row_blocks:
        row_proof = _application_document_row_spans(row_blocks, header_scopes)
        # Explicit row ownership is authoritative. Malformed rows must not be
        # bypassed by an injected or stale column representation.
        return row_proof

    section_positions = {line[0] for line in lines[heading_index:boundary_index]}
    table_blocks: dict[int, list[tuple[int, re.Match[str]]]] = {}
    for position, text, _document_id, _run_id, _chunk_index in group:
        if position not in section_positions:
            continue
        for match in _APPLICATION_TABLE_BLOCK_RE.finditer(text):
            table_blocks.setdefault(int(match.group("column")), []).append((position, match))
    if len(table_blocks.get(1, ())) != 1 or len(table_blocks.get(2, ())) != 1:
        return ()
    ordinal_lines = [
        line.strip()
        for line in table_blocks[1][0][1].group("body").splitlines()
        if line.strip()
    ]
    ordinals = [
        number
        for line in ordinal_lines
        if (number := _application_number(line)) is not None
    ]
    if len(ordinals) < 2 or ordinals != list(range(1, len(ordinals) + 1)):
        return ()

    position, descriptions = table_blocks[2][0]
    body = descriptions.group("body")
    body_start = descriptions.start("body")
    values: list[tuple[str, int, int]] = []
    for match in re.finditer(r"[^\r\n]+", body):
        value = match.group().strip()
        if not value or re.fullmatch(r"(?:ประเภท\s*เอกสาร|documents?)", value, re.I):
            continue
        start = body_start + match.start() + match.group().find(value)
        values.append((value, start, start + len(value)))
    if len(values) != len(ordinals):
        return ()
    for column in (3, 4):
        blocks = table_blocks.get(column, ())
        if not blocks:
            continue
        if len(blocks) != 1:
            return ()
        column_values = [
            line.strip()
            for line in blocks[0][1].group("body").splitlines()
            if line.strip()
        ]
        if column_values and not _application_number(column_values[0]):
            column_values = column_values[1:]
        if len(column_values) != len(ordinals):
            return ()
    return tuple(
        (position, f"documents:{ordinal}", value, start, end)
        for ordinal, (value, start, end) in zip(ordinals, values)
    )


def _application_table_scope(row_id: str) -> str:
    if re.search(r"[.]r[0-9]+$", row_id, re.I):
        return re.sub(r"[.]r[0-9]+$", "", row_id, flags=re.I)
    if re.search(r"[.][0-9]+$", row_id):
        return re.sub(r"[.][0-9]+$", "", row_id)
    return ""


def _application_field_kind(label: str) -> str | None:
    normalized = re.sub(
        r"[\s/]+", "", unicodedata.normalize("NFKC", label)
    ).casefold()
    # NFKC decomposes Thai SARA AM (ำ) into NIKHAHIT + SARA AA. Restore the
    # display form so semantic label literals remain stable.
    normalized = normalized.replace("ํา", "ำ")
    if re.fullmatch(r"(?:ลำดับ(?:ที่)?|order|no[.]?|number)", normalized):
        return "ordinal"
    if re.search(r"(?:ประเภท)?เอกสาร|หลักฐาน|documents?|attachments?", normalized):
        return "description"
    if re.search(r"ประเภทไฟล์|filetype|format", normalized):
        return "file_type"
    if re.fullmatch(r"(?:จำนวน|quantity|count)", normalized):
        return "quantity"
    return None


def _application_row_fields(
    body: str, body_start: int
) -> dict[str, tuple[str, int, int]]:
    label_re = re.compile(r"(?m)^\s*(?P<label>[^:\r\n]{1,80}):\s*")
    labels = list(label_re.finditer(body))
    fields: dict[str, tuple[str, int, int]] = {}
    for index, match in enumerate(labels):
        kind = _application_field_kind(match.group("label"))
        if kind is None or kind in fields:
            continue
        value_start = match.end()
        value_end = labels[index + 1].start() if index + 1 < len(labels) else len(body)
        raw_value = body[value_start:value_end]
        leading = len(raw_value) - len(raw_value.lstrip())
        trailing = len(raw_value.rstrip())
        value = raw_value.strip()
        if value:
            start = body_start + value_start + leading
            fields[kind] = (value, start, body_start + value_start + trailing)
    return fields


def _application_document_row_spans(
    row_blocks: Sequence[tuple[int, str, str, int, int]],
    header_scopes: set[str],
) -> tuple[tuple[int, str, str, int, int], ...]:
    scopes = {_application_table_scope(row_id) for _p, row_id, *_rest in row_blocks}
    if "" in scopes or len(scopes) != 1 or not scopes.issubset(header_scopes):
        return ()

    parsed: list[tuple[int, int, str, int, int]] = []
    for position, _row_id, body, body_start, _body_end in row_blocks:
        fields = _application_row_fields(body, body_start)
        ordinal_field = fields.get("ordinal")
        description_field = fields.get("description")
        if ordinal_field is None or description_field is None:
            return ()
        ordinal = _application_number(ordinal_field[0])
        if ordinal is None:
            return ()
        description, start, end = description_field
        parsed.append((position, ordinal, description, start, end))

    ordinals = [ordinal for _position, ordinal, _value, _start, _end in parsed]
    if len(parsed) < 2 or ordinals != list(range(1, len(parsed) + 1)):
        return ()
    return tuple(
        (position, f"documents:{ordinal}", value, start, end)
        for position, ordinal, value, start, end in parsed
    )


def _application_bullet_spans(
    *,
    category: str,
    lines: Sequence[tuple[int, str, int, int]],
    heading_index: int,
    boundary_index: int,
) -> tuple[tuple[int, str, str, int, int], ...]:
    values: list[tuple[int, str, str, int, int]] = []
    for position, raw, start, _end in lines[heading_index + 1 : boundary_index]:
        if not raw.strip():
            continue
        match = re.fullmatch(r"\s*[-*•]\s+(?P<value>\S.*)", raw)
        if match is None:
            return ()
        value = match.group("value").strip()
        value_start = start + match.start("value")
        values.append(
            (
                position,
                f"{category}:bullet:{len(values) + 1}",
                value,
                value_start,
                value_start + len(value),
            )
        )
    return tuple(values) if len(values) >= 2 else ()


def application_collection_source_proof(
    slot: Any,
    sources: Sequence[tuple[str, str | None, str | None, int | None]],
) -> tuple[
    tuple[tuple[int, str, str, int, int], ...],
    tuple[int, ...],
]:
    """Prove one complete application collection across captured parents.

    Each returned tuple is ``(source_position, item_key, surface, start, end)``.
    Parent order may differ from chunk order; offsets always address the
    original parent text. Ambiguous or competing complete collections fail
    closed.
    """

    category = application_collection_category(slot)
    if (
        category is None
        or not application_collection_request_supported(slot)
        or str(getattr(slot, "obligation_kind", "")) != "record_field"
    ):
        return (), ()
    proofs: list[
        tuple[tuple[tuple[int, str, str, int, int], ...], tuple[int, ...]]
    ] = []
    for group in _application_source_groups(sources):
        section = _application_section_lines(group, category)
        if section is None:
            continue
        major, lines, heading_index, boundary_index = section
        if category == "documents":
            proof = _application_document_spans(
                group=group,
                lines=lines,
                heading_index=heading_index,
                boundary_index=boundary_index,
            )
            if not proof:
                proof = _application_bullet_spans(
                    category=category,
                    lines=lines,
                    heading_index=heading_index,
                    boundary_index=boundary_index,
                )
        else:
            proof = _application_numbered_spans(
                category=category,
                major=major,
                source_texts={position: text for position, text, *_rest in group},
                lines=lines,
                heading_index=heading_index,
                boundary_index=boundary_index,
            )
            if not proof:
                proof = _application_bullet_spans(
                    category=category,
                    lines=lines,
                    heading_index=heading_index,
                    boundary_index=boundary_index,
                )
        if proof:
            proof_positions = tuple(
                dict.fromkeys(
                    line[0]
                    for line in lines[heading_index : boundary_index + 1]
                )
            )
            proofs.append((proof, proof_positions))
    if len(proofs) != 1:
        return (), ()
    return proofs[0]


def application_collection_source_spans(
    slot: Any,
    sources: Sequence[tuple[str, str | None, str | None, int | None]],
) -> tuple[tuple[int, str, str, int, int], ...]:
    """Return item spans from the shared complete-collection proof."""

    spans, _proof_positions = application_collection_source_proof(slot, sources)
    return spans


def _source_constraints(
    query_text: str,
    answer_spec: AnswerSpecification,
) -> tuple[SourceConstraint, ...]:
    constraints: list[SourceConstraint] = []
    for key, value in answer_spec.scope.items():
        if key == "collection":
            # The full explicit label is source ownership, including "items".
            constraints.append(SourceConstraint(kind="scope.collection", request_text=value, value=value))
            constraints.append(SourceConstraint(kind="collection.request", request_text=query_text, value=query_text))
            continue
        if key == "application_request":
            constraints.append(
                SourceConstraint(
                    kind="scope.application_request",
                    request_text=query_text,
                    value=query_text,
                )
            )
            continue
        bounded_value = _clean_bounded_subject(value)
        if bounded_value and not re.search(
            r"(?:^|\s)(?:records?|forms?|entries|items?)$",
            bounded_value,
            re.IGNORECASE,
        ):
            constraints.append(
                SourceConstraint(
                    kind=f"scope.{key}",
                    request_text=bounded_value,
                    value=bounded_value,
                )
            )
    constraints.extend(
        SourceConstraint(
            kind=f"{item.kind}.{item.key}",
            request_text=item.value,
            value=item.value,
        )
        for item in (*answer_spec.qualifiers, *answer_spec.relations)
        if item.value
    )
    if answer_spec.record_type:
        constraints.append(
            SourceConstraint(
                kind="scope.record_type",
                request_text=answer_spec.record_type,
                value=answer_spec.record_type,
            )
        )
    constraints.extend(
        SourceConstraint(
            kind="filter",
            request_text=value,
            value=value,
        )
        for value in answer_spec.filters
        if value
    )
    constraints.extend(_filter_constraints(query_text))
    # Temporal predicates on a record collection select the source set; they
    # are not a requested record field and must not become entity ownership.
    for match in _TEMPORAL_RECORD_CONDITION_RE.finditer(query_text):
        value = " ".join(match.group(0).split()).strip(" .?!")
        if value:
            constraints.append(
                SourceConstraint(
                    kind="condition.record_temporal",
                    request_text=value,
                    value=value,
                )
            )
    # Keep document/register/table and temporal source scope separate from
    # entity ownership.  Only a bounded, non-interrogative tail is retained.
    for matcher in (_QUERY_SCOPE_TAIL_RE, _QUERY_FOR_SCOPE_RE):
        for match in matcher.finditer(query_text):
            value = _clean_source_scope(match.group("scope"))
            # ``for a record created in 2026`` is a temporal source
            # predicate, not a document name.  Treating it as
            # ``scope.document`` makes the local binder demand a literal
            # document title and rejects the policy revision that proves the
            # predicate.
            if value and _looks_like_source_scope(value):
                constraints.append(
                    SourceConstraint(
                        # Keep the legacy scope diagnostic while the typed
                        # condition.record_temporal entry above carries the
                        # predicate semantics used for ownership checks.
                        kind="scope.document",
                        request_text=value,
                        value=value,
                    )
                )
            section_topic = _section_scope_topic(value or "")
            if section_topic:
                constraints.append(
                    SourceConstraint(
                        kind="scope.topic",
                        request_text=section_topic,
                        value=section_topic,
                    )
                )
    policy_scope = _policy_document_scope(query_text)
    if policy_scope:
        constraints.append(
            SourceConstraint(
                kind="scope.document",
                request_text=policy_scope,
                value=policy_scope,
            )
        )
    if answer_spec.operation.casefold() == "explain" and not any(
        item.kind == "scope.document" for item in constraints
    ):
        explain_match = re.search(
            r"\b(?:explain|describe)\s+(?:the|a|an)\s+"
            r"(?P<topic>[^?.,;]+?)(?=\s+(?:for|in|under|according\s+to)\b|[?.,;]|$)",
            query_text,
            re.IGNORECASE,
        )
        if explain_match is None:
            explain_match = re.search(
                r"^(?:ช่วย)?อธิบาย\s+(?P<topic>.+?)(?=\s+ใน(?:รายงาน|เอกสาร))",
                query_text, re.IGNORECASE,
            )
        explain_topic = _clean_source_scope(
            explain_match.group("topic") if explain_match else ""
        )
        if explain_topic:
            constraints.append(
                SourceConstraint(
                    kind="scope.topic",
                    request_text=explain_topic,
                    value=explain_topic,
                )
            )
    for match in _EXCLUSION_RE.finditer(query_text):
        value = " ".join(match.group("value").split()).strip(" .?!")
        if value:
            constraints.append(
                SourceConstraint(
                    kind="exclusion",
                    request_text=match.group(0).strip(),
                    value=value,
                    excluded=True,
                )
            )
    # A concrete control/section marker is a source-unit boundary.  Keep it
    # as typed scope metadata so a neighboring control cannot satisfy the
    # same month/heading obligation merely because it shares a parent page.
    control_match = _CONTROL_REFERENCE_RE.search(query_text)
    if control_match is not None:
        control_number = (
            control_match.group("number")
            or control_match.group("number_plural")
            or ""
        )
        if control_number:
            constraints.append(
                SourceConstraint(
                    kind="scope.control",
                    request_text=f"Control {control_number}",
                    value=f"Control {control_number}",
                )
            )
    # A subjectless scalar query still has a bounded topical obligation in
    # many natural questions (``How long are incident records retained?``).
    # Keep that topic separate from the answer property so unrelated temporal
    # values cannot all satisfy the same scalar slot.  Explicit entity/source
    # scopes and multi-obligation plans remain governed by their stronger
    # typed contracts above.
    has_explicit_source_scope = bool(
        answer_spec.scope
        or _QUERY_SCOPE_TAIL_RE.search(query_text)
        or re.search(
            r"\b(?:in|under|within|according\s+to|per|from)\s+"
            r"[^?;,]+\b(?:document|file|pdf|table|matrix|register|registry|"
            r"standard|notice|handbook|policy|form|sheet|section|page)\b",
            query_text,
            re.IGNORECASE,
        )
    )
    structural_reference = bool(
        re.search(
            r"\b(?:section|chapter|part|heading|control|page|standard|governance)\b|"
            r"section\s*\d+|control\s*\d+|หมวด|บท|ส่วน|หัวข้อ|มาตรฐาน|"
            r"หน้าสแกน|(?<!หัว)หน้า(?:ที่|ใด|ไหน|\s*[0-9๐-๙])",
            query_text,
            re.IGNORECASE,
        )
    )
    if (
        answer_spec.answer_shape is AnswerShape.SCALAR
        and answer_spec.operation.casefold() == "extract"
        and not has_explicit_source_scope
        and not structural_reference
        and _bounded_query_subject(query_text, answer_spec) is None
    ):
        topic = _scalar_topic_scope(query_text)
        if topic:
            constraints.append(
                SourceConstraint(
                    kind="scope.topic",
                    request_text=topic,
                    value=topic,
                )
            )
    locator_topic = _structural_locator_topic(query_text)
    if locator_topic:
        constraints.append(
            SourceConstraint(
                kind="scope.topic",
                request_text=locator_topic,
                value=locator_topic,
            )
        )
    return tuple(
        {
            (item.kind, item.value.casefold(), item.excluded): item
            for item in constraints
        }.values()
    )


def _expected_count(query_text: str) -> int | None:
    collection = explicit_named_collection(query_text)
    if collection is not None:
        return collection[0]
    match = _EXPLICIT_COUNT_RE.search(query_text)
    if match is None:
        return None
    word = (match.group("word") or "").casefold()
    if word:
        return _NUMBER_WORDS.get(word)
    value = match.group("digit") or match.group("thai_digit")
    try:
        return int(value.translate(_THAI_DIGITS))
    except (TypeError, ValueError):
        return None


def _locator_constraints(locator_plan: LocatorPlan) -> tuple[LocatorConstraint, ...]:
    return tuple(
        LocatorConstraint(
            kind=mention.kind,
            ordinal=mention.ordinal,
            name=mention.name,
            request_text=mention.raw_text,
        )
        for mention in locator_plan.mentions
    )


def _slot_invariants(
    *,
    query_text: str,
    value_query_text: str | None = None,
    subject: str | None,
    property_name: str,
    constraints: Sequence[SourceConstraint],
) -> tuple[SlotInvariant, ...]:
    """Compile non-negotiable answer properties from typed user state."""

    invariants: list[SlotInvariant] = []

    entity = subject or ""
    if entity.strip():
        invariants.append(SlotInvariant("entity", entity.strip()))

    identifier_source = entity or query_text
    identifiers = sorted(extract_normalized_identifiers(identifier_source))
    for identifier in identifiers:
        invariants.append(SlotInvariant("identifier", identifier))

    lowered = _normalized(query_text).casefold()
    for value_type in _requested_value_types(
        value_query_text or query_text,
        property_name,
    ):
        invariants.append(SlotInvariant("value_type", value_type))
    if property_name in {
        "duration",
        "delivery_window",
        "retention_period",
        "archival_period",
        "month_count",
    }:
        unit_surface = value_query_text or query_text
        unit_match = re.search(
            r"\bhow\s+many\s+(?P<en>minutes?|hours?|days?|weeks?|months?|years?)\b|"
            r"กี่\s*(?P<thai>นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)",
            unit_surface,
            re.IGNORECASE,
        )
        if unit_match is not None:
            raw_unit = (unit_match.group("en") or unit_match.group("thai") or "").casefold()
            unit_aliases = {
                "minute": ("minute", "minutes", "นาที"),
                "hour": ("hour", "hours", "ชั่วโมง"),
                "day": ("day", "days", "วัน"),
                "week": ("week", "weeks", "สัปดาห์"),
                # Month/year conversion is fixed and lossless when the
                # original source surface is retained (1 year = 12 months).
                "month": ("month", "months", "เดือน", "year", "years", "ปี"),
                "year": ("year", "years", "ปี", "month", "months", "เดือน"),
            }
            canonical_unit = next(
                (
                    unit
                    for unit, aliases in unit_aliases.items()
                    if raw_unit in aliases
                ),
                None,
            )
            if canonical_unit is not None:
                invariants.append(
                    SlotInvariant(
                        "duration_unit",
                        canonical_unit,
                        aliases=unit_aliases[canonical_unit],
                    )
                )
    if any(token in lowered for token in ("condition", "เงื่อนไข", "effective", "มีผล", "if ", "unless", "เมื่อ", "หาก")):
        invariants.append(SlotInvariant("condition", "requested_condition"))
    if any(token in lowered for token in ("must", "ต้อง", "may", "อาจ", "should", "ควร", "can ", "สามารถ")):
        invariants.append(SlotInvariant("modality", "requested_modality"))
    if re.search(r"\b(?:not|never|without|prohibit|forbid)\b|ไม่|ห้าม|ยกเว้น", lowered):
        invariants.append(SlotInvariant("polarity", "requested_polarity"))
    # Exclusion phrases constrain projection and must not create a positive
    # aggregate requirement.  In Thai, ``ไม่รวม`` contains the bare token
    # ``รวม``; scanning the original query therefore manufactured a
    # ``total`` qualifier for requests that explicitly said to exclude a
    # field.  Remove only the already-parsed exclusion spans before looking
    # for an aggregate cue.
    positive_qualifier_surface = _EXCLUSION_RE.sub("", lowered)
    if re.search(
        r"\b(?:total|totals|sum|aggregate|overall)\b|รวม|ยอดรวม|ทั้งหมด",
        positive_qualifier_surface,
    ):
        invariants.append(
            SlotInvariant(
                "qualifier",
                "total",
                aliases=(
                    "totals",
                    "sum",
                    "aggregate",
                    "overall",
                    "รวม",
                    "ยอดรวม",
                    "ทั้งหมด",
                ),
            )
        )

    for constraint in constraints:
        kind = constraint.kind.casefold()
        if constraint.excluded or kind == "exclusion":
            invariants.append(
                SlotInvariant("exclusion", constraint.value, aliases=(constraint.request_text,))
            )
        elif kind.startswith("scope"):
            # ``scope.document``/``scope.source`` are required source scope,
            # not entity ownership.  Entity scope remains authoritative only
            # for the explicitly typed entity/subject keys.
            if kind in {"scope.entity", "scope.subject"}:
                invariants.append(SlotInvariant("entity", constraint.value))
        elif kind.startswith("qualifier"):
            invariants.append(SlotInvariant("qualifier", constraint.value))
        elif kind.startswith("condition"):
            invariants.append(SlotInvariant("condition", constraint.value))
        elif kind.startswith("relation") or kind.startswith("filter"):
            invariants.append(SlotInvariant(kind.split(".", 1)[0], constraint.value))

    deduped: list[SlotInvariant] = []
    seen: set[tuple[str, str]] = set()
    for invariant in invariants:
        key = (invariant.kind.casefold(), _compact(invariant.value))
        if not key[1] or key in seen:
            continue
        seen.add(key)
        deduped.append(invariant)
    return tuple(deduped)


def _new_slot(
    *,
    subject: str | None,
    property_name: str,
    request_text: str,
    retrieval_query: str,
    ordinal: int,
    requirement: SlotRequirement = SlotRequirement.REQUIRED,
    entity_key: str | None = None,
    locators: Sequence[LocatorConstraint] = (),
    constraints: Sequence[SourceConstraint] = (),
    expected_cardinality: str = "one",
    obligation_kind: str = "scalar",
    render_label: str | None = None,
    invariant_text: str | None = None,
    derive_text_invariants: bool = True,
) -> EvidenceSlot:
    full_invariant_text = (invariant_text or request_text) if derive_text_invariants else ""
    focused_value_text = request_text if derive_text_invariants else ""
    if property_name in {"answer", "extract", "comparison", "summary"}:
        focused_value_text = full_invariant_text
    elif property_name == "time" and _ELAPSED_TIME_CUE_RE.search(full_invariant_text):
        focused_value_text = full_invariant_text
    invariants = _slot_invariants(
        query_text=full_invariant_text,
        value_query_text=focused_value_text,
        subject=subject,
        property_name=property_name,
        constraints=constraints,
    )
    normalized_payload = {
        "subject": _normalized(subject or "").casefold(),
        "property": _normalized(property_name).casefold(),
        "request": _normalized(request_text).casefold(),
        "entity_key": _normalized(entity_key or "").casefold(),
        "locator": [item.to_dict() for item in locators],
        "constraints": [item.to_dict() for item in constraints],
        "cardinality": expected_cardinality,
        "requirement": requirement.value,
        "obligation_kind": obligation_kind,
        "invariants": [item.to_dict() for item in invariants],
    }
    return EvidenceSlot(
        slot_id=_stable_slot_id(normalized_payload),
        subject=subject,
        property=property_name,
        request_text=request_text,
        retrieval_query=retrieval_query,
        requirement=requirement,
        ordinal=ordinal,
        entity_key=entity_key,
        locator_constraints=tuple(locators),
        source_constraints=tuple(constraints),
        expected_cardinality=expected_cardinality,
        obligation_kind=obligation_kind,
        invariants=invariants,
        render_label=render_label or property_name,
    )


def _comparison_slots(
    query_text: str,
    comparison_plan: ComparisonPlan,
    *,
    locators: Sequence[LocatorConstraint],
    constraints: Sequence[SourceConstraint],
    requested_properties: Sequence[str] = (),
) -> list[EvidenceSlot]:
    properties = tuple(
        item
        for item in (
            requested_properties or comparison_plan.requested_properties
        )
        if _compact(item)
    ) or ("operand_description",)
    # ``records`` names the compared collection; it does not by itself ask
    # for every row in each operand.  Keep one source-unit result per
    # operand/property unless the user explicitly requests enumeration.
    comparison_cardinality = (
        "many"
        if re.search(
            r"\b(?:record|records|item|items|entry|entries|row|rows|each|every|all|list)\b|"
            r"\b(?:\d+|one|two|three|four|five|six|seven|eight)\s+"
            r"(?:records?|rows?|entries|items?)\b|"
            r"รายการ|ระเบียน|แต่ละ|ทุก",
            query_text,
            re.IGNORECASE,
        )
        else "one"
    )
    raw_topics: list[str] = []
    for constraint in constraints:
        if getattr(constraint, "excluded", False):
            continue
        kind = str(getattr(constraint, "kind", "") or "").casefold()
        value = " ".join(str(getattr(constraint, "value", "") or "").split())
        if value and (kind == "scope.subject" or kind.startswith("topic.")):
            raw_topics.append(value)
    unique_topics: list[str] = []
    for value in dict.fromkeys(raw_topics):
        val_cf = value.casefold()
        if any(val_cf != other.casefold() and val_cf in other.casefold() for other in raw_topics):
            continue
        unique_topics.append(value)
    slots: list[EvidenceSlot] = []
    for operand in comparison_plan.operands:
        for property_name in properties:
            base_parts = [operand.retrieval_query]
            existing_cf = f"{operand.retrieval_query} {property_name}".casefold()
            for topic in unique_topics:
                if topic.casefold() not in existing_cf:
                    base_parts.append(topic)
            if property_name and property_name != "operand_description":
                base_parts.append(property_name)
            retrieval_query = " ".join(part for part in base_parts if part) or operand.retrieval_query
            slots.append(
                _new_slot(
                    subject=operand.text,
                    property_name=property_name,
                    request_text=query_text,
                    retrieval_query=retrieval_query,
                    ordinal=len(slots),
                    entity_key=_compact(operand.text) or None,
                    locators=locators,
                    constraints=constraints,
                    expected_cardinality=comparison_cardinality,
                    obligation_kind=(
                        "comparison_operand_description"
                        if property_name == "operand_description"
                        else "comparison_operand_property"
                    ),
                    render_label=property_name,
                )
            )
    return slots


def _bounded_plural_operands(query_text: str) -> tuple[str, ...]:
    match = re.search(
        r"(?:\b(?:for|of|from)\s+|(?:สำหรับ|ของ)\s*)"
        r"(?P<operands>[^?;,]+?)(?=\?|$)",
        query_text,
        re.IGNORECASE,
    )
    if match is not None:
        operand_text = match.group("operands")
    else:
        # Bounded plural projections also occur as noun phrases without a
        # comparison verb or an ownership preposition, e.g. ``Central and
        # South quota totals``.  Only accept the prefix before an explicitly
        # named property; the property itself is never an operand.
        property_matches = _distinct_property_alias_matches(query_text)
        if not property_matches:
            return ()
        first_property = property_matches[0][1]
        alias_positions = [
            match.start()
            for match in re.finditer(
                re.escape(property_matches[0][1]),
                query_text,
                re.IGNORECASE,
            )
        ]
        if not alias_positions:
            return ()
        prefix = query_text[: min(alias_positions)].strip(" ,;:?")
        prefix = re.sub(
            r"^(?:what|which|list|show|give|total(?:s)?|values?)\s+(?:are|is)?\s*",
            "",
            prefix,
            flags=re.IGNORECASE,
        ).strip(" ,;:?")
        if not prefix:
            return ()
        operand_text = prefix
    values = re.split(r"\s+(?:and|&|และ)\s+|,\s*", operand_text)
    cleaned: list[str] = []
    property_keys = {
        _compact(alias)
        for _property_name, alias in _distinct_property_alias_matches(query_text)
    }
    for value in values:
        candidate = _clean_bounded_subject(value)
        if (
            not candidate
            or _compact(candidate) in property_keys
            or re.search(
                r"\b(?:what|which|who|status|quota|policy|total|totals|value|values)\b",
                candidate,
                re.IGNORECASE,
            )
        ):
            return ()
        cleaned.append(candidate)
    if len(cleaned) < 2 or len(set(_compact(item) for item in cleaned)) != len(cleaned):
        return ()
    return tuple(cleaned)


def _bounded_plural_property_matrix(
    query_text: str,
    answer_spec: AnswerSpecification,
) -> tuple[tuple[str, str], ...]:
    properties = _obligation_property_matches(query_text)
    operands = _bounded_plural_operands(query_text)
    if len(operands) < 2 or not properties:
        return ()
    if answer_spec.answer_shape in {AnswerShape.RECORD, AnswerShape.RECORDS}:
        return ()
    return tuple((subject, property_name) for subject in operands for property_name, _alias in properties)


def _coordinated_clauses(query_text: str) -> tuple[str, ...]:
    clauses = tuple(
        item.strip(" ,;?.!")
        for item in _COORDINATED_QUESTION_SPLIT_RE.split(query_text)
        if item.strip(" ,;?.!")
    )
    if not 2 <= len(clauses) <= MAX_SLOT_SUBQUERIES:
        return ()
    # Each subquery must retain meaningful user text.  This avoids splitting
    # ordinary noun coordination such as "policy and procedure".
    if any(len(_compact(clause)) < 4 for clause in clauses):
        return ()
    return clauses


def _coordinated_clause_topic(query_text: str, property_name: str) -> str | None:
    """Extract a bounded source topic for a subjectless coordinated clause.

    Interrogative clauses such as ``how long are incident records retained``
    have no ``for/of`` entity prefix, but the collection noun is still an
    answer-obligation boundary.  Preserve that noun phrase as a typed source
    constraint so a nearby duration from an unrelated policy cannot satisfy
    the clause.  This never creates an entity or a value; it only narrows the
    source unit that may prove the requested property.
    """

    if property_name not in {
        "retention_period",
        "archival_period",
        "duration",
        "month_count",
    }:
        return None
    match = re.search(
        r"\bhow\s+long\s+(?:is|are|was|were)?\s*"
        r"(?P<topic>[^?;,]+?)\s+"
        r"(?:retained|kept|stored|archived|preserved)\b",
        query_text,
        re.IGNORECASE,
    )
    if match is not None:
        topic = " ".join((match.group("topic") or "").split()).strip(" .?!")
    elif re.search(r"[\u0e00-\u0e7f]", query_text):
        # Thai coordinated duration clauses commonly omit an explicit noun
        # boundary (``ลาพักร้อนได้กี่วัน`` / ``ทำงานครบกี่เดือนก่อนใช้สิทธิ์``).
        # Remove only interrogative value syntax; the remaining clause is the
        # source topic and keeps the two obligations from sharing any nearby
        # duration merely because their value types match.
        topic = re.sub(
            r"กี่\s*(?:นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)(?:\s*ต่อ\s*ปี)?",
            " ",
            query_text,
        )
        topic = re.sub(
            r"^(?:และ|หรือ)\s*|[?؟]+$",
            "",
            " ".join(topic.split()),
        ).strip(" .?!")
        topic = re.sub(r"(?:ได้|คือ|เท่าไร|เท่าไหร่)\s*$", "", topic).strip()
        entitlement_match = re.search(
            r"(?P<topic>ลา[\u0e00-\u0e7f]{2,30})\s*(?:ได้|มีสิทธิ์|มีสิทธิ)?",
            topic,
        )
        if re.search(r"ทำงาน|อายุงาน", topic) and re.search(r"ใช้สิทธิ", topic):
            topic = "ทำงานครบ ใช้สิทธิ์"
        elif entitlement_match is not None:
            topic = entitlement_match.group("topic")
    else:
        return None
    topic = re.sub(
        r"^(?:the|a|an)\s+|\s+(?:the|a|an)$",
        "",
        topic,
        flags=re.IGNORECASE,
    ).strip()
    if not topic or len(topic) > 80:
        return None
    if re.search(r"\b(?:how|what|which|when|where|why)\b", topic, re.IGNORECASE):
        return None
    return topic


def _coordinated_locator_topic(query_text: str) -> str | None:
    """Extract the bounded subject of a page/locator question.

    Locator questions often coordinate a page/heading with a second value,
    while the source topic appears in a relative clause (for example, the
    Thai equivalent of “the page stating the destruction condition in the
    scanned document”).  Preserve that topic as an acquisition constraint so
    a generic ``page`` value from a neighboring document cannot satisfy the
    locator slot.
    """

    patterns = (
        r"(?:identify|find|locate|which|what)\s+(?:the\s+)?"
        r"(?:page|section|heading)\b[^?;,]*?"
        r"(?:that|which)\s+(?:states?|contains?|mentions?)\s+"
        r"(?P<topic>[^?;,]+?)\s+(?:in|within|from|under)\s+"
        r"(?:the\s+)?(?:scanned|scan|source|document)\b",
        r"(?:ระบุ|กล่าวถึง)\s*(?P<topic>[^?;,]+?)\s*"
        r"ใน\s*(?:เอกสาร)?(?:สแกน|ต้นฉบับ)",
        r"(?:ระบุ|หา)\s*(?:หน้า|หัวข้อ|ส่วน)?[^?;,]*?"
        r"(?:ระบุ|กล่าวถึง|มี)\s*(?P<topic>[^?;,]+?)\s+"
        r"ใน(?:เอกสาร)?(?:สแกน|ต้นฉบับ|เอกสารต้นฉบับ)?",
    )
    for pattern in patterns:
        match = re.search(pattern, query_text, re.IGNORECASE)
        if match is None:
            continue
        topic = " ".join((match.group("topic") or "").split()).strip(" .,:;?!")
        topic = re.sub(
            r"^(?:the|a|an|ที่|ซึ่ง|หน้า|หัวข้อ)\s+|"
            r"\s+(?:the|a|an|ที่|ซึ่ง)$",
            "",
            topic,
            flags=re.IGNORECASE,
        ).strip(" .,:;?!")
        if topic and len(topic) <= 80 and not re.search(
            r"\b(?:what|which|who|when|where|how)\b|อะไร|ใคร|เมื่อไร|อย่างไร|กี่",
            topic,
            re.IGNORECASE,
        ):
            return topic
    return None


def _compound_property_requirements(
    query_text: str,
    answer_spec: AnswerSpecification,
) -> tuple[tuple[str, str], ...]:
    """Recognize named scalar properties without inventing a domain schema."""

    matches = _obligation_property_matches(query_text)
    if len(matches) < 2:
        return ()
    # A property matrix is a requirement only when the wording coordinates
    # properties. This excludes a single property mentioned in source scope
    # from becoming an accidental second obligation.
    if not re.search(
        r",|\band\b|\bwith\b|และ|พร้อม|รวมถึง|ประกอบด้วย",
        query_text,
        re.IGNORECASE,
    ):
        return ()
    if answer_spec.answer_shape in {AnswerShape.RECORD, AnswerShape.RECORDS}:
        return ()
    return matches


def _column_relation_requirements(
    query_text: str,
) -> tuple[str, tuple[str, ...]]:
    """Compile a column/entity relation without treating a column as prose.

    Questions such as ``which column contains the South escalation channel``
    have two answer obligations: the column relation and the requested
    channel value.  The source may name the entity in one row and the value
    in a corresponding column on another row/page, so the planner preserves
    the entity as a typed relation instead of leaving it in an unassigned
    free-prose slot.
    """

    match = re.search(
        r"\b(?:which|what)\s+column\s+(?:contains|has|holds|includes)\s+"
        r"(?P<target>[^?;,]+)",
        query_text,
        re.IGNORECASE,
    )
    if match is None:
        match = re.search(
            r"(?:คอลัมน์ไหน|คอลัมน์ใด|คอลัมน์อะไร)\s*(?:มี|ระบุ|แสดง)?\s*"
            r"(?P<target>[^?;,]+)",
            query_text,
            re.IGNORECASE,
        )
    if match is None:
        return None, ()
    target = " ".join((match.group("target") or "").split()).strip(" .?!")
    if not target:
        return None, ()
    target_properties = _obligation_property_matches(target)
    target_aliases = tuple(alias for _property, alias in target_properties)
    subject_text = target
    for alias in sorted(target_aliases, key=len, reverse=True):
        subject_text = re.sub(re.escape(alias), " ", subject_text, flags=re.IGNORECASE)
    subject = _clean_bounded_subject(subject_text)
    properties = ["column"]
    if any(
        property_name in {"escalation_channel", "channel"}
        for property_name, _alias in target_properties
    ):
        properties.append("escalation_channel")
    return subject, tuple(properties)


_POLICY_SCOPE_CUE_RE = re.compile(
    r"\b(?:archive|archival|retention|policy|policies|obsolete|effective)\b|"
    r"นโยบาย|เก็บรักษา|ถาวร|ฉบับ|เวอร์ชัน",
    re.IGNORECASE,
)


def _policy_obligation_requirements(
    query_text: str,
    property_matches: Sequence[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    """Compile policy identity/value obligations around a record predicate.

    ``records created in ...`` is a source predicate.  When that predicate is
    combined with an archive-policy question, the requested output is the
    policy identity/revision and period—not a synthetic record collection.
    """

    policy_summary = bool(
        re.search(
            r"\b(?:archive|archival)\s+polic(?:y|ies)\b|"
            r"นโยบาย(?:การเก็บรักษา|การเก็บถาวร|เก็บรักษา|เก็บถาวร)",
            query_text,
            re.IGNORECASE,
        )
        and re.search(
            r"\b(?:exception|exceptions)\b|ข้อยกเว้น|ยกเว้น",
            query_text,
            re.IGNORECASE,
        )
    )
    if not _TEMPORAL_RECORD_CONDITION_RE.search(query_text) and not policy_summary:
        return ()
    if not _POLICY_SCOPE_CUE_RE.search(query_text):
        return ()
    matches_by_property: dict[str, tuple[str, str]] = {}
    for property_name, alias in property_matches:
        matches_by_property.setdefault(property_name, (property_name, alias))
    requirements: list[tuple[str, str]] = []
    if "revision" in matches_by_property:
        requirements.append(matches_by_property["revision"])
    elif "policy" in matches_by_property:
        requirements.append(matches_by_property["policy"])
    elif "archive_policy" in matches_by_property:
        # ``archive policy`` is a concrete surface for the same policy
        # identity obligation.  Keep the canonical property stable so
        # policy acquisition/draft code does not need domain-specific keys.
        requirements.append(("policy", matches_by_property["archive_policy"][1]))
    for property_name in ("retention_period", "archival_period", "duration"):
        if property_name in matches_by_property:
            requirements.append(matches_by_property[property_name])
    if policy_summary:
        if not any(
            property_name in matches_by_property
            for property_name in ("retention_period", "archival_period", "duration")
        ):
            # A policy question that explicitly asks for its exception still
            # requests the policy's core retention value.  Keep it as a
            # separate obligation so the exception cannot make the answer
            # appear complete while the period is missing.
            requirements.append(("archival_period", "archival period"))
        if "exception" in matches_by_property:
            requirements.append(matches_by_property["exception"])
        else:
            requirements.append(("exception", "exception"))
    # A temporal boundary in ``records created on/after ...`` is a selection
    # condition for the policy obligation, not an answer field.  Only an
    # explicit request for the effective date creates its own output slot;
    # the record predicate remains represented by the source constraints and
    # policy invariants.
    if "effective_date" in matches_by_property:
        requirements.append(
            matches_by_property.get(
                "effective_date",
                ("effective_date", "effective date"),
            )
        )
    # An explicitly requested effective condition is output-bearing.  A
    # temporal record predicate alone remains a filter and is not promoted.
    if (
        "effective_condition" in matches_by_property
        and re.search(r"effective\s+condition|เงื่อนไขที่มีผล", query_text, re.IGNORECASE)
    ):
        requirements.append(matches_by_property["effective_condition"])
    return tuple(dict.fromkeys(requirements))


def _structural_obligation_requirements(
    query_text: str,
    property_matches: Sequence[tuple[str, str]],
    locators: Sequence[LocatorConstraint],
) -> tuple[tuple[str, str], ...]:
    """Keep structural identity and requested values as separate slots."""

    matches = list(dict.fromkeys(property_matches))
    structural_query = bool(
        locators
        or any(property_name == "heading" for property_name, _alias in matches)
        or re.search(
            r"\b(?:section|chapter|part|heading|control)\s*[0-9A-Za-z-]*|"
            r"ระบุ\s*(?:section|chapter|ส่วน|หมวด|บท)|"
            r"หัวข้อ|หมวด|บท|ส่วน",
            query_text,
            re.IGNORECASE,
        )
    )
    if not structural_query:
        return ()

    has_heading = any(property_name == "heading" for property_name, _alias in matches)
    if (
        locators
        and not has_heading
        and re.search(
            r"\b(?:identify|specify|report|locate|find|which)\b\s+"
            r"(?:the\s+)?(?:section|chapter|part)\b|"
            r"ระบุ\s*(?:section|chapter|ส่วน|หมวด|บท)",
            query_text,
            re.IGNORECASE,
        )
    ):
        locator_text = " ".join(
            item.request_text for item in locators if item.request_text
        ).strip()
        if locator_text:
            matches.insert(0, ("section_identity", locator_text))
    if (
        not has_heading
        and not any(property_name == "section_identity" for property_name, _alias in matches)
        and re.search(
            r"\bwhich\s+(?:section|chapter|part)\b.*\b(?:states?|contains?|lists?|has|covers?)\b|"
            r"\b(?:which|what)\s+(?:section|chapter|part)\b",
            query_text,
            re.IGNORECASE,
        )
    ):
        matches.insert(0, ("section_identity", "section"))
    return tuple(matches)


def _structural_property_owner(query_text: str, property_alias: str) -> str | None:
    """Extract ownership attached to one requested structural property."""

    alias = " ".join(str(property_alias or "").split()).strip()
    if not alias:
        return None
    alias_pattern = (
        rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
        if re.search(r"[A-Za-z0-9_]", alias)
        else re.escape(alias)
    )
    match = re.search(
        rf"{alias_pattern}\s*(?:of|for|ของ|สำหรับ)\s*"
        r"(?P<owner>[^?;,]+)",
        query_text,
        re.IGNORECASE,
    )
    if match is None:
        return None
    owner = re.split(
        r"\s+(?:and|with|including|in|under|within|according\s+to|per|from)\b|"
        r"(?:และ|พร้อม|รวมถึง|ใน|ภายใต้|ตาม)",
        match.group("owner"),
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    owner = re.sub(r"^(?:the|a|an)\s+", "", owner, flags=re.IGNORECASE)
    owner = _clean_source_scope(owner)
    if (
        not owner
        or len(_compact(owner)) < 3
        or _distinct_property_alias_matches(owner)
        or re.search(
            r"\b(?:what|which|who|when|where|how)\b|"
            r"อะไร|ใคร|เมื่อไร|อย่างไร|กี่|เท่าไหร่|เท่าไร",
            owner,
            re.IGNORECASE,
        )
    ):
        return None
    return owner


def _summary_facet_requirements(spec: AnswerSpecification) -> tuple[tuple[str, str], ...]:
    """Compile the specification's facets; never rediscover them from the query."""
    requirements: list[tuple[str, str]] = []
    for field in spec.requested_fields:
        label = field.description
        matches = _distinct_property_alias_matches(label)
        # A label such as working hours is a topic, not a scalar duration.
        exact = next((key for key, alias in matches if _compact(alias) == _compact(label)), None)
        requirements.append((exact or field.key, label))
    return tuple(requirements)


_FILTER_CLAUSE_RE = re.compile(
    r"\b(?:with|where|having|has|whose)\b(?P<body>[^?;]+?)(?=,|\?|$)|"
    r"(?:ที่มี|ที่เป็น|ซึ่งมี|ซึ่งเป็น)\s*(?P<thai_body>[^?;,]+?)"
    r"(?=\s*(?:และ\s*(?:บอก|ระบุ|แสดง|รายงาน|มี)|,|\?|$))",
    re.IGNORECASE,
)
_RECORD_STATUS_SELECTOR_RE = re.compile(
    r"\b(?:which|what)\s+(?:record|records|item|items|entry|entries|row|rows)\s+"
    r"(?:is|are|has|have)\s+(?P<value>[^?;,]+?)"
    r"(?:\s+status)?(?=\s*(?:,|;|\?|$))",
    re.IGNORECASE,
)
_FILTER_FILLER_RE = re.compile(
    r"\b(?:the|a|an|record|records|item|items|entry|entries|row|rows|"
    r"and|or|that|which|what|who|when|where|how|is|are|was|were|"
    r"does|do|its|their)\b",
    re.IGNORECASE,
)
_CONDITION_CLAUSE_RE = re.compile(
    r"\b(?:if|when|unless|provided\s+that|หาก|เมื่อ|ถ้า)\s+"
    r"(?P<condition>[^?;,]+?)(?=\s+(?:and|with|including|what|which)\b|[?;,]|$)",
    re.IGNORECASE,
)


def _filter_constraints(query_text: str) -> tuple[SourceConstraint, ...]:
    """Compile predicate values as constraints, never as output fields."""

    constraints: list[SourceConstraint] = []
    for clause in _FILTER_CLAUSE_RE.finditer(query_text):
        body = clause.group("body") or clause.group("thai_body") or ""
        # In a comparison, ``with Cedar service target`` is the second
        # operand, not a predicate such as ``target=Cedar``.  A genuine
        # comparison filter still has the property at the beginning of the
        # clause (``with status Active``), whereas an operand places it after
        # the entity label.  Keep the distinction generic and lexical.
        is_english_with = clause.group("body") is not None
        comparison_prefix = query_text[: clause.start()]
        comparison_operand_clause = bool(
            is_english_with
            and re.search(r"\bcompare(?:d|s|ing)?\b|\bversus\b|\bvs\.?\b|"
                          r"\bdiffer(?:s|ent)?\b|\bbetween\b", comparison_prefix,
                          re.IGNORECASE)
            and any(
                match.start() > 0
                for _property_name, _alias in _distinct_property_alias_matches(body)
                for match in re.finditer(
                    re.escape(_alias), body, re.IGNORECASE
                )
            )
        )
        if comparison_operand_clause:
            continue
        for segment in re.split(r"\s+(?:and|or)\s+|[,;]", body, flags=re.IGNORECASE):
            if re.match(r"^\s*(?:what|which|who|when|where|how)\b", segment, re.IGNORECASE):
                continue
            matches = _distinct_property_alias_matches(segment)
            if len(matches) != 1:
                continue
            property_name, alias = matches[0]
            residual = re.sub(re.escape(alias), " ", segment, flags=re.IGNORECASE)
            residual = _FILTER_FILLER_RE.sub(" ", residual)
            residual = " ".join(residual.split()).strip(" .:?-_")
            if (
                not residual
                or re.search(r"\b(?:and|or)\b|และ|ของ", residual, re.IGNORECASE)
                or _distinct_property_alias_matches(residual)
            ):
                continue
            constraints.append(
                SourceConstraint(
                    kind=f"filter.{property_name}",
                    request_text=segment.strip(),
                    value=residual,
                )
            )
    for match in _RECORD_STATUS_SELECTOR_RE.finditer(query_text):
        value = " ".join((match.group("value") or "").split()).strip(" .:?!")
        if not value:
            continue
        value = re.sub(r"\s+status$", "", value, flags=re.IGNORECASE).strip()
        if value:
            constraints.append(
                SourceConstraint(
                    kind="filter.status",
                    request_text=match.group(0).strip(),
                    value=value,
                )
            )
    for match in _CONDITION_CLAUSE_RE.finditer(query_text):
        # Interrogative inversion asks for a condition/time; it does not
        # supply a predicate value (unlike "when the cover is locked").
        if re.match(r"when\s+(?:may|can|could|must|should|do|does|did|is|are|was|were|will|would|has|have)\b", match.group(0), re.IGNORECASE):
            continue
        value = _clean_source_scope(match.group("condition"))
        if value:
            constraints.append(
                SourceConstraint(
                    kind="condition",
                    request_text=match.group(0).strip(),
                    value=value,
                )
            )
    return tuple(
        {
            (item.kind, item.value.casefold(), item.excluded): item
            for item in constraints
        }.values()
    )


def _filter_property_keys(query_text: str) -> frozenset[str]:
    return frozenset(
        item.kind.split(".", 1)[1]
        for item in _filter_constraints(query_text)
        if item.kind.startswith("filter.")
    )


def _canonicalize_requested_property(
    property_name: str,
    description: str,
) -> str:
    """Prefer a specific canonical alias over a generic spec key."""

    matches = _distinct_property_alias_matches(description)
    if not matches:
        return property_name
    for candidate, _alias in matches:
        if candidate != "answer":
            return candidate
    return property_name


def _obligation_property_matches(
    query_text: str,
    locators: Sequence[LocatorConstraint] = (),
) -> tuple[tuple[str, str], ...]:
    """Keep answer properties while removing aliases used only as scope."""

    matches = _distinct_property_alias_matches(query_text)

    def alias_occurrences(alias: str) -> tuple[int, ...]:
        normalized = _normalized(query_text)
        if re.search(r"[A-Za-z0-9_]", alias):
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
        elif alias.casefold() == "หน้า":
            pattern = rf"{re.escape(alias)}(?=(?:\s*(?:ใด|ไหน|อะไร|[0-9๐-๙]+))|$)"
        else:
            pattern = re.escape(alias)
        return tuple(
            match.start()
            for match in re.finditer(pattern, normalized, re.IGNORECASE)
        )

    # A property named only inside an explicit exclusion is a prohibited
    # evidence source, not a positive answer obligation.  Keep the property
    # when another occurrence exists outside the excluded clause.
    exclusion_ranges = tuple(
        (match.start(), match.end())
        for match in _EXCLUSION_RE.finditer(query_text)
    )
    if exclusion_ranges:
        matches = tuple(
            item
            for item in matches
            if (
                not (positions := alias_occurrences(item[1]))
                or any(
                    not any(start <= position < end for start, end in exclusion_ranges)
                    for position in positions
                )
            )
        )

    page_is_scope = bool(
        any(locator.kind == "page" for locator in locators)
        or re.search(
            r"\b(?:in|on|within|from)\s+(?:the\s+)?page\b|หน้าสแกน|หน้า\s*\d",
            query_text,
            re.IGNORECASE,
        )
    )
    if page_is_scope:
        matches = tuple(item for item in matches if item[0] != "page")
    # A lexical property can occur only inside a source-container tail, e.g.
    # ``the service limit matrix``.  That noun names where to search, not an
    # additional answer obligation.  Preserve the same alias when it occurs
    # before the scope marker (``what is the limit in the matrix``).
    scope_ranges = source_scope_ranges(query_text)

    if scope_ranges:
        scoped: list[tuple[str, str]] = []
        for item in matches:
            positions = alias_occurrences(item[1])
            # Keep an alias when it occurs both in the requested answer and
            # again in a source-container noun (e.g. ``status of Beacon in
            # the budget status register``).  The old any-in-scope test
            # removed the property entirely as soon as the document title
            # repeated the same word.
            has_outside_occurrence = any(
                not any(start <= position < end for start, end in scope_ranges)
                for position in positions
            )
            if not positions or has_outside_occurrence:
                scoped.append(item)
        matches = tuple(scoped)
    # ``how many months ... retained`` asks for one numeric duration.  The
    # participle ``retained`` supplies semantic context for that value; it is
    # not a second answer slot alongside ``month_count``/``duration``.
    explicit_value_shape = any(
        property_name in {"month_count", "duration", "time", "count", "date"}
        for property_name, _alias in matches
    )
    if explicit_value_shape:
        matches = tuple(
            item
            for item in matches
            if not (
                item[0] == "retention_period"
                and item[1].casefold() == "retained"
            )
        )
    return matches


def _scalar_property_match(
    query_text: str,
    property_matches: Sequence[tuple[str, str]],
) -> tuple[str, str]:
    """Select the requested scalar property, excluding contextual scope nouns."""

    if not property_matches:
        # Interrogative value shapes are still typed obligations when the
        # question does not contain a lexical field alias, e.g. ``within how
        # many days`` or ``how many hours``.  Do not fall back to an opaque
        # answer slot and lose the duration invariant.
        if _ELAPSED_TIME_CUE_RE.search(query_text):
            return ("duration", "duration")
        if _CHARACTER_COUNT_CUE_RE.search(query_text):
            return ("character_count", "characters")
        return ("answer", query_text)
    # Interrogative value shape is stronger than a later lexical noun.  This
    # prevents ``access code`` from stealing a character-count question and
    # prevents contextual nouns from becoming the answer property.
    if _CHARACTER_COUNT_CUE_RE.search(query_text):
        shape_matches = [
            item
            for item in property_matches
            if item[0] in _COUNT_PROPERTIES
        ]
        if shape_matches:
            return max(
                shape_matches,
                key=lambda item: (
                    re.search(re.escape(item[1]), query_text, re.IGNORECASE).start()
                    if re.search(re.escape(item[1]), query_text, re.IGNORECASE)
                    else -1,
                    len(item[1]),
                ),
            )
        return (
            ("character_count", "characters")
            if re.search(r"characters?|ตัวอักษร|ตัวอักษร", query_text, re.IGNORECASE)
            else ("length", "length")
        )
    if _ELAPSED_TIME_CUE_RE.search(query_text):
        specific_temporal = next(
            (
                (property_name, alias)
                for property_name, alias in reversed(tuple(property_matches))
                if property_name in _DURATION_PROPERTIES
                and property_name not in {"duration", "month_count"}
            ),
            None,
        )
        if specific_temporal is not None:
            return specific_temporal
        explicit_unit_question = bool(
            re.search(
                r"\bhow\s+(?:many\s+(?:minutes?|hours?|days?|weeks?|months?|years?)|long)\b|"
                r"กี่\s*(?:นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)",
                query_text,
                re.IGNORECASE,
            )
        )
        if explicit_unit_question:
            temporal_alias = next(
                (
                    alias
                    for property_name, alias in reversed(tuple(property_matches))
                    if property_name in {"time", *_DURATION_PROPERTIES}
                ),
                "duration",
            )
            return ("duration", temporal_alias)
        time_match = next(
            (item for item in reversed(tuple(property_matches)) if item[0] == "time"),
            None,
        )
        return time_match or ("duration", "duration")
    context_marker = re.search(
        r"\b(?:according\s+to|under|per|based\s+on|as\s+stated\s+in)\b|"
        r"ตาม|ภายใต้|อ้างอิง",
        query_text,
        re.IGNORECASE,
    )
    if context_marker is not None:
        before_context: list[tuple[int, str, str]] = []
        for property_name, alias in property_matches:
            alias_match = re.search(re.escape(alias), query_text, re.IGNORECASE)
            if alias_match is not None and alias_match.start() < context_marker.start():
                before_context.append((alias_match.start(), property_name, alias))
        if before_context:
            _position, property_name, alias = max(
                before_context,
                key=lambda item: (item[0], len(item[2])),
            )
            return property_name, alias
        # If all named properties occur in the context tail, do not promote
        # that tail to the requested answer property.
        return ("answer", query_text[: context_marker.start()].strip() or query_text)
    return max(
        property_matches,
        key=lambda item: (
            re.search(re.escape(item[1]), query_text, re.IGNORECASE).start()
            if re.search(re.escape(item[1]), query_text, re.IGNORECASE)
            else -1,
            len(item[1]),
        ),
    )


def _explicit_record_projection_fields(
    query_text: str,
    answer_spec: AnswerSpecification,
) -> tuple[tuple[str, str, bool], ...]:
    """Recover an explicit ID/field list when record heuristics add noise."""

    has_identifier_label = bool(
        re.search(
            r"\b(?:id|identifier|record\s+id|item\s+id)\b|รหัส(?!ผ่าน)",
            query_text,
            re.IGNORECASE,
        )
    )
    has_bounded_record_identity = bool(
        re.search(
            r"\b(?:record|item|row|entry)\s+[A-Za-z0-9][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*\b",
            query_text,
            re.IGNORECASE,
        )
    )
    if not (has_identifier_label or has_bounded_record_identity):
        return ()
    marker = re.search(
        r"\b(?:with|including|specify|list|show|ระบุ|แสดง)\b\s+(?P<tail>[^?]+)",
        query_text,
        re.IGNORECASE,
    )
    field_text = marker.group("tail") if marker is not None else query_text
    filter_keys = _filter_property_keys(query_text)
    matches = [
        item
        for item in _obligation_property_matches(field_text)
        if item[0] not in filter_keys
    ]
    if re.search(r"\brisk\b|ความเสี่ยง", field_text, re.IGNORECASE) and not any(
        property_name == "risk_tier" for property_name, _alias in matches
    ) and "risk_tier" not in filter_keys:
        matches.append(("risk_tier", "risk"))
    fields: list[tuple[str, str, bool]] = []
    if has_identifier_label:
        fields.append(("item", "ID", True))
    requested_by_key = {
        str(getattr(field, "key", "") or ""): field
        for field in getattr(answer_spec, "requested_fields", ())
    }
    for property_name, alias in matches:
        if has_identifier_label and property_name in {"identifier", "record_id", "code"}:
            # The explicit record-ID label is already represented by the
            # synthetic ``item`` identity field; do not create a duplicate
            # identifier output obligation.
            continue
        field = requested_by_key.get(property_name)
        fields.append(
            (
                property_name,
                str(getattr(field, "description", "") or alias)
                if field is not None
                else alias,
                bool(getattr(field, "required", True)) if field is not None else True,
            )
        )
    return (
        tuple(dict.fromkeys(fields))
        if fields
        and (len(fields) > 1 or has_bounded_record_identity or has_identifier_label)
        else ()
    )


def build_evidence_slot_plan(
    query_text: str,
    classification: QueryClassification,
    answer_spec: AnswerSpecification,
    locator_plan: LocatorPlan,
) -> EvidenceSlotPlan:
    """Derive bounded, stable requirements only from typed user state."""

    normalized = _normalized(query_text)
    operation = answer_spec.operation.casefold()
    procedure_match = re.search(
        r"(?:ขั้นตอน(?:การ)?|\b(?:steps\s+(?:to|for)|procedure\s+for)\s+)"
        r"(?P<topic>.+?)(?=\s*(?:ตามนโยบาย|ตามเอกสาร|\baccording\s+to\b|\bunder\b)|$)",
        normalized, re.IGNORECASE,
    ) if operation == "explain" else None
    constraints = _source_constraints(normalized, answer_spec)
    if procedure_match:
        procedure_topic = procedure_match.group("topic").strip(" .?!")
        constraints = (*constraints, SourceConstraint(
            kind="scope.topic", request_text=procedure_topic, value=procedure_topic))
    locators = _locator_constraints(locator_plan)
    expected_count = _expected_count(normalized)
    # Quoting one bounded named heading requests its contents. Conjunctions
    # inside the title are not coordinated field requests. Additional explicit
    # requests must still take the ordinary obligation compiler below.
    if (
        operation == "extract"
        and len(locators) == 1 and locators[0].name
        and expected_count is None
        and re.match(
            r"(?:ขอ\s*)?(?:คัดลอก|คัดข้อความ|ยกข้อความ|ขอข้อความทั้งหมดของ|quote\b|copy\b)",
            normalized,
            re.IGNORECASE,
        )
        and not re.search(r"\b(?:and|then)\s+(?:report|state|give|show|list|tell)\b|และ\s*(?:บอก|ระบุ|แสดง|รายงาน|ขอ)", normalized, re.IGNORECASE)
    ):
        slot = _new_slot(
            subject=None, property_name="answer", request_text=normalized,
            retrieval_query=normalized, ordinal=0, entity_key=None,
            locators=locators, constraints=constraints,
            obligation_kind="structural_locator", render_label="answer",
            invariant_text=normalized,
        )
        return EvidenceSlotPlan(slots=(slot,), operation=operation,
                                decomposition_reason="structural_requirement", constraints=constraints)
    slots: list[EvidenceSlot] = []
    decomposition_reason = "simple_scalar"
    subject = _bounded_query_subject(normalized, answer_spec)
    property_matches = _obligation_property_matches(normalized, locators)
    explicit_projection_fields = _explicit_record_projection_fields(
        normalized,
        answer_spec,
    )
    explicit_record_projection = bool(
        explicit_projection_fields
        or (
            answer_spec.answer_shape in {AnswerShape.RECORD, AnswerShape.RECORDS}
            and answer_spec.requested_fields
        )
    )
    scalar_value_shape_question = bool(
        _CHARACTER_COUNT_CUE_RE.search(normalized)
        or _ELAPSED_TIME_CUE_RE.search(normalized)
    ) and not re.search(
        r"\b(?:list|each|every|record|records|item|items|row|rows|entry|entries)\b|"
        r"รายการ|แต่ละ|ทุก",
        normalized,
        re.IGNORECASE,
    )
    if scalar_value_shape_question:
        explicit_record_projection = False
    plural_matrix = (() if operation == "summarize" and not answer_spec.is_records
                     else _bounded_plural_property_matrix(normalized, answer_spec))
    clauses = _coordinated_clauses(normalized)
    summary_facets = _summary_facet_requirements(answer_spec) if operation == "summarize" else ()
    policy_requirements = _policy_obligation_requirements(
        normalized,
        property_matches,
    )
    structural_requirements = _structural_obligation_requirements(
        normalized,
        property_matches,
        locators,
    )
    column_relation_subject, column_relation_properties = _column_relation_requirements(
        normalized
    )

    comparison_plan = classification.comparison_plan
    if comparison_plan is not None and comparison_plan.is_valid:
        operand_keys = tuple(
            _compact(operand.text)
            for operand in comparison_plan.operands
            if _compact(operand.text)
        )
        relative_temporal_operands = bool(
            operand_keys
            and set(operand_keys)
            <= {
                "old",
                "older",
                "previous",
                "current",
                "new",
                "newer",
                "latest",
            }
        )
        comparison_alias_properties = tuple(
            property_name
            for property_name, alias in property_matches
            if not (
                relative_temporal_operands
                and re.fullmatch(
                    r"(?:archive\s+)?polic(?:y|ies)|revisions?|versions?",
                    alias,
                    re.IGNORECASE,
                )
            )
            if not any(
                alias_key
                and (
                    alias_key in operand_key
                    or operand_key in alias_key
                )
                for alias_key in (_compact(alias),)
                for operand_key in operand_keys
            )
            and not any(
                _compact(alias) in _compact(requested_property)
                or _compact(requested_property) in _compact(alias)
                for requested_property in comparison_plan.requested_properties
            )
        )
        comparison_properties = tuple(
            dict.fromkeys(
                (
                    *comparison_plan.requested_properties,
                    *comparison_alias_properties,
                )
            )
        )
        slots = _comparison_slots(
            normalized,
            comparison_plan,
            locators=locators,
            constraints=constraints,
            requested_properties=comparison_properties,
        )
        decomposition_reason = "comparison_subject_property_matrix"
    elif column_relation_properties:
        # Preserve both sides of a source-column relation. The source may
        # name the entity in one row and expose the requested value in a
        # corresponding column on another row/page.
        for property_name in column_relation_properties:
            alias = "column" if property_name == "column" else "escalation channel"
            slots.append(
                _new_slot(
                    subject=column_relation_subject,
                    property_name=property_name,
                    request_text=alias,
                    retrieval_query=" ".join(
                        part
                        for part in (column_relation_subject, alias)
                        if part
                    ),
                    ordinal=len(slots),
                    entity_key=_compact(column_relation_subject or "") or None,
                    locators=locators,
                    constraints=constraints,
                    obligation_kind="column_relation",
                    render_label=alias,
                    invariant_text=normalized,
                )
            )
        decomposition_reason = "column_relation"
    elif policy_requirements:
        for property_name, alias in policy_requirements:
            slots.append(
                _new_slot(
                    subject=None,
                    property_name=property_name,
                    request_text=alias,
                    retrieval_query=" ".join((alias, normalized)),
                    ordinal=len(slots),
                    locators=locators,
                    constraints=constraints,
                    expected_cardinality=answer_spec.cardinality,
                    obligation_kind="policy_obligation",
                    render_label=alias,
                    invariant_text=normalized,
                )
            )
        decomposition_reason = "policy_obligations"
    elif explicit_record_projection:
        retrieval_subject = subject or next(iter(answer_spec.scope.values()), None)
        requested_fields = (
            explicit_projection_fields
            if explicit_projection_fields
            else tuple(
                (
                    requested.key,
                    requested.description,
                    requested.required,
                )
                for requested in answer_spec.requested_fields
                if requested.key not in _filter_property_keys(normalized)
            )
        )
        for requested_key, requested_description, requested_required in requested_fields:
            # AnswerSpec keys are already authoritative field identities.  Do
            # not remap an explicit key such as ``project`` to a broader
            # lexical family such as ``name`` merely because its display
            # description contains a generic label.  Canonicalize only
            # planner-derived aliases that are not present in the typed spec.
            requested_field_keys = {
                str(getattr(field, "key", "") or "")
                for field in getattr(answer_spec, "requested_fields", ())
            }
            if requested_key != "item" and requested_key not in requested_field_keys:
                requested_key = _canonicalize_requested_property(
                    requested_key,
                    requested_description,
                )
            retrieval_query = " ".join(
                part for part in (retrieval_subject, requested_description)
                if part
            ) or normalized
            slots.append(
                _new_slot(
                    subject=subject,
                    property_name=requested_key,
                    request_text=requested_description,
                    retrieval_query=retrieval_query,
                    requirement=(
                        SlotRequirement.REQUIRED
                        if requested_required
                        else SlotRequirement.OPTIONAL
                    ),
                    ordinal=len(slots),
                    entity_key=_compact(subject or "") or None,
                    locators=locators,
                    constraints=constraints,
                    expected_cardinality=(
                        f"exact:{expected_count}"
                        if expected_count is not None
                        else answer_spec.cardinality
                    ),
                    obligation_kind="record_field",
                    render_label=requested_description,
                    invariant_text=normalized,
                )
            )
        decomposition_reason = "record_fields"
    elif plural_matrix:
        for plural_subject, property_name in plural_matrix:
            slots.append(
                _new_slot(
                    subject=plural_subject,
                    property_name=property_name,
                    request_text=normalized,
                    retrieval_query=" ".join((plural_subject, property_name)),
                    ordinal=len(slots),
                    entity_key=_compact(plural_subject) or None,
                    locators=locators,
                    constraints=constraints,
                    obligation_kind="record_field",
                    render_label=property_name,
                    invariant_text=normalized,
                )
            )
        decomposition_reason = "record_fields"
    else:
        if (
            structural_requirements
            and len(structural_requirements) >= 2
            and operation != "summarize"
        ):
            for property_name, alias in structural_requirements:
                retrieval_parts = [alias]
                if property_name == "section_identity":
                    retrieval_parts.append("heading")
                if subject:
                    retrieval_parts.insert(0, subject)
                slot_constraints = constraints
                if property_name not in {"heading", "section_identity"}:
                    property_owner = _structural_property_owner(normalized, alias)
                    if property_owner:
                        slot_constraints = tuple(
                            dict.fromkeys(
                                (
                                    *constraints,
                                    SourceConstraint(
                                        kind="owner.property",
                                        request_text=property_owner,
                                        value=property_owner,
                                    ),
                                )
                            )
                        )
                slots.append(
                    _new_slot(
                        subject=subject,
                        property_name=property_name,
                        request_text=alias,
                        retrieval_query=" ".join(retrieval_parts),
                        ordinal=len(slots),
                        entity_key=_compact(subject or "") or None,
                        locators=locators,
                        constraints=slot_constraints,
                        obligation_kind="structural_requirement",
                        render_label=alias,
                        invariant_text=normalized,
                    )
                )
            decomposition_reason = "structural_requirements"
        else:
            page_match = next(
                (item for item in property_matches if item[0] == "page"),
                None,
            )
            witness_match = next(
                (item for item in property_matches if item[0] == "witness_count"),
                None,
            )
            if (
                page_match is not None
                and witness_match is not None
                and re.search(r",|\band\b|และ", normalized, re.IGNORECASE)
            ):
                locator_topic = _coordinated_locator_topic(normalized)
                locator_constraints = constraints
                if locator_topic:
                    locator_constraints = tuple(
                        dict.fromkeys(
                            (
                                *constraints,
                                SourceConstraint(
                                    kind="scope.topic",
                                    request_text=locator_topic,
                                    value=locator_topic,
                                ),
                            )
                        )
                    )
                for property_name, alias in (page_match, witness_match):
                    slots.append(
                        _new_slot(
                            subject=subject,
                            property_name=property_name,
                            request_text=alias,
                            retrieval_query=" ".join(
                                part for part in (subject, alias) if part
                            ),
                            ordinal=len(slots),
                            entity_key=_compact(subject or "") or None,
                            locators=locators,
                            constraints=locator_constraints,
                            obligation_kind="coordinated_locator_value",
                            render_label=alias,
                            invariant_text=normalized,
                        )
                    )
                decomposition_reason = "coordinated_locator_requirements"
            elif clauses and operation not in {"summarize", "compare"} and not procedure_match:
                for clause in clauses:
                    clause_properties = _distinct_property_alias_matches(clause)
                    property_name, alias = _scalar_property_match(
                        clause,
                        clause_properties,
                    )
                    clause_subject = _bounded_query_subject(clause, answer_spec)
                    if clause_subject is None and re.search(
                        r"\b(?:its|their|the same|ดังกล่าว|นั้น|นี้)\b|"
                        r"ของมัน|ของพวกเขา|ดังกล่าว",
                        clause,
                        re.IGNORECASE,
                    ):
                        # Pronoun clauses intentionally inherit the single
                        # subject already proven by the preceding clause.
                        clause_subject = subject
                    # Whole-query scalar topic inference may describe only
                    # the first coordinated clause.  Each clause owns its
                    # local topic; carrying the first topic into every slot
                    # lets an unrelated duration satisfy all obligations.
                    clause_constraints = tuple(
                        constraint
                        for constraint in constraints
                        if constraint.kind.casefold() != "scope.topic"
                    )
                    if clause_subject is None:
                        clause_topic = _coordinated_clause_topic(
                            clause,
                            property_name,
                        )
                        if clause_topic:
                            clause_constraints = tuple(
                                dict.fromkeys(
                                    (
                                        *clause_constraints,
                                        SourceConstraint(
                                            kind="scope.topic",
                                            request_text=clause_topic,
                                            value=clause_topic,
                                        ),
                                    )
                                )
                            )
                    slots.append(
                        _new_slot(
                            subject=clause_subject,
                            property_name=property_name,
                            request_text=clause,
                            retrieval_query=" ".join(
                                part for part in (clause_subject, clause) if part
                            ),
                            ordinal=len(slots),
                            entity_key=_compact(clause_subject or "") or None,
                            locators=locators,
                            constraints=clause_constraints,
                            obligation_kind="coordinated_clause",
                            render_label=alias,
                            invariant_text=normalized,
                        )
                    )
                decomposition_reason = "coordinated_requirements"
            elif (
                (compound_properties := _compound_property_requirements(normalized, answer_spec))
                and operation not in {"summarize", "compare"}
                and not procedure_match
            ):
                for property_name, alias in compound_properties:
                    slots.append(
                        _new_slot(
                            subject=subject,
                            property_name=property_name,
                            request_text=alias,
                            retrieval_query=" ".join(
                                part for part in (subject, alias) if part
                            ),
                            ordinal=len(slots),
                            entity_key=_compact(subject or "") or None,
                            locators=locators,
                            constraints=constraints,
                            obligation_kind="coordinated_property",
                            render_label=alias,
                            invariant_text=normalized,
                        )
                    )
                decomposition_reason = "coordinated_requirements"
            elif summary_facets and operation == "summarize":
                facet_parts = tuple(field.description for field in answer_spec.requested_fields)
                for facet_index, (property_name, alias) in enumerate(summary_facets):
                    facet_constraints = constraints
                    facet_topic = (
                        facet_parts[facet_index]
                        if facet_index < len(facet_parts)
                        else alias
                    )
                    if facet_topic and len(_compact(facet_topic)) >= 4:
                        facet_constraints = tuple(
                            dict.fromkeys(
                                (
                                    *constraints,
                                    SourceConstraint(
                                        kind="scope.topic",
                                        request_text=facet_topic,
                                        value=facet_topic,
                                    ),
                                )
                            )
                        )
                    slots.append(
                        _new_slot(
                            subject=None,
                            property_name=property_name,
                            request_text=alias,
                            retrieval_query=" ".join((normalized, alias)),
                            ordinal=len(slots),
                            entity_key=None,
                            locators=locators,
                            constraints=facet_constraints,
                            expected_cardinality=(
                                f"exact:{expected_count}"
                                if expected_count is not None
                                else answer_spec.cardinality
                            ),
                            obligation_kind="summary_facet",
                            render_label=alias,
                            invariant_text=normalized,
                        )
                    )
                decomposition_reason = "summary_facets"
            else:
                cardinality = (
                    f"exact:{expected_count}"
                    if expected_count is not None
                    else answer_spec.cardinality
                )
                scalar_property = ("answer", normalized) if procedure_match else _scalar_property_match(normalized, property_matches)
                property_name, property_alias = scalar_property
                if operation == "summarize" and property_name == "answer" and not locators and expected_count is None:
                    # The existing summary specification owns the operation.
                    # A source-title subject inferred by scalar heuristics is
                    # not an entity, and a collection still needs local topic
                    # ownership rather than permission to bind every paragraph.
                    subject = None
                    topic = re.sub(
                        r"^(?:ช่วย)?(?:สรุป|ย่อความ)\s*|"
                        r"^(?:summari[sz]e|summary|overview|recap)\s+(?:(?:of|the)\s+)*",
                        "", normalized, flags=re.IGNORECASE,
                    )
                    topic = re.split(
                        r"\s+\b(?:in|under|from|according\s+to|of)\b|"
                        r"(?:ใน|ตาม|ของ)\s*(?:นโยบาย|เอกสาร|รายงาน|คู่มือ|ไฟล์)",
                        topic, maxsplit=1, flags=re.IGNORECASE,
                    )[0].strip(" .?!")
                    if topic:
                        cleaned_topic = re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", topic.casefold())
                        if cleaned_topic and cleaned_topic not in {
                            "document", "thisdocument", "thedocument", "all", "everything",
                            "alldocument", "alltopics", "allsections", "wholedocument", "entiredocument",
                            "summary", "summarize", "fullsummary", "completesummary",
                            "เอกสาร", "เอกสารนี้", "ในเอกสารนี้", "ของเอกสารนี้",
                            "เนื้อหาของเอกสารนี้", "เนื้อหาทั้งหมดของเอกสารนี้", "เนื้อหาทั้งหมด",
                            "ทั้งหมดของเอกสารนี้", "ทุกหัวข้อในเอกสารนี้", "ทุกหัวข้อของเอกสารนี้",
                            "ทุกส่วนของเอกสารนี้", "ทุกส่วนในเอกสารนี้", "ทั้งหมด", "ทุกหัวข้อ",
                            "ทุกหมวด", "ทุกส่วน", "ทุกบท", "ครบถ้วน", "ครบทุกหัวข้อ",
                            "สาระสำคัญ", "ภาพรวม", "ย่อความ", "สรุป", "สรุปทั้งหมด",
                        }:
                            constraints = tuple(dict.fromkeys((*constraints, SourceConstraint(
                                kind="scope.topic", request_text=topic, value=topic))))
                slots.append(
                    _new_slot(
                        subject=subject,
                        property_name=property_name,
                        request_text=property_alias,
                        retrieval_query=" ".join(
                            part for part in (subject, property_alias)
                            if part
                        ) or normalized,
                        ordinal=0,
                        entity_key=_compact(subject or "") or None,
                        locators=locators,
                        constraints=constraints,
                        expected_cardinality=cardinality,
                        obligation_kind=(
                            "bounded_summary"
                            if expected_count is not None
                            else "summary_collection"
                            if operation in {"explain", "analyze", "summarize"}
                            and property_name in {"answer", "extract", "summary"}
                            and not locators
                            else "structural_locator"
                            if locators
                            else "scalar"
                        ),
                        render_label=property_alias,
                        invariant_text=normalized,
                    )
                )
                decomposition_reason = (
                    "bounded_summary_count"
                    if expected_count is not None
                    else "structural_requirement"
                    if locators
                    else "simple_scalar"
                )
        # The remainder of this branch is intentionally nested above so all
        # structural/property alternatives share one bounded slot builder.
        # ``slots`` is already complete here.

    overflowed = len(slots) > MAX_EVIDENCE_SLOTS
    completeness_policy = _slot_plan_completeness_policy(
        answer_spec=answer_spec,
        classification=classification,
        slots=slots,
        locators=locators,
        constraints=constraints,
        expected_result_count=expected_count,
    )
    return EvidenceSlotPlan(
        slots=tuple(slots),
        operation=operation,
        completeness_policy=completeness_policy,
        decomposition_reason=decomposition_reason,
        max_subqueries=MAX_SLOT_SUBQUERIES,
        constraints=constraints,
        expected_result_count=expected_count,
        overflowed=overflowed,
    )


def merge_slot_ids(*groups: Iterable[str]) -> tuple[str, ...]:
    """Return a stable union used when physical evidence is deduplicated."""

    return tuple(
        dict.fromkeys(
            value
            for group in groups
            for value in group
            if value
        )
    )


def _slot_plan_completeness_policy(
    *,
    answer_spec: AnswerSpecification,
    classification: QueryClassification,
    slots: Sequence[EvidenceSlot],
    locators: Sequence[LocatorConstraint],
    constraints: Sequence[SourceConstraint],
    expected_result_count: int | None,
) -> str:
    """Honor explicit partial delivery except for indivisible obligations."""

    if not answer_spec.allow_partial:
        return "all_required"
    strict_count = bool(
        expected_result_count is not None
        or answer_spec.operation.casefold() in {"count", "calculate"}
        or answer_spec.cardinality.casefold() == "all"
        or any(
            str(slot.expected_cardinality).casefold().startswith("exact:")
            or str(slot.property).casefold() in _COUNT_PROPERTIES
            for slot in slots
        )
    )
    strict_comparison = bool(
        classification.intent is QueryIntent.COMPARISON
        or answer_spec.answer_shape is AnswerShape.COMPARISON
        or answer_spec.operation.casefold() == "compare"
    )
    exhaustive_collection = any(
        constraint.kind in {
            "scope.collection",
            "scope.application_request",
        }
        for constraint in constraints
    )
    if strict_count or strict_comparison or exhaustive_collection or locators:
        return "all_required"
    return "explicit_partial_allowed"


def build_semantic_evidence_slot_plan(
    *,
    request_text: str,
    retrieval_query: str,
    answer_spec: AnswerSpecification,
    classification: QueryClassification,
    locator_plan: LocatorPlan,
) -> EvidenceSlotPlan:
    """Compile an already-validated semantic specification into obligations.

    Unlike ``build_evidence_slot_plan`` this function never infers intent,
    answer shape, fields, filters, or scope from the user's wording. Exact
    structural locators remain deterministic because they are source identity,
    not language interpretation.
    """

    constraints: list[SourceConstraint] = [
        SourceConstraint(
            kind=f"scope.{key}",
            request_text=value,
            value=value,
        )
        for key, value in answer_spec.scope.items()
        if str(value).strip()
    ]
    constraints.extend(
        SourceConstraint(
            kind=f"{item.kind}.{item.key}",
            request_text=item.description,
            value=item.value,
        )
        for item in (*answer_spec.qualifiers, *answer_spec.relations)
        if item.value.strip()
    )
    constraints.extend(
        SourceConstraint(
            kind="filter.semantic",
            request_text=value,
            value=value,
            excluded=value.casefold().startswith(("exclude:", "except:")),
        )
        for value in answer_spec.filters
        if value.strip()
    )
    locator_constraints = _locator_constraints(locator_plan)

    if classification.intent is QueryIntent.COMPARISON:
        comparison_plan = classification.comparison_plan or ComparisonPlan()
        slots = _comparison_slots(
            request_text,
            comparison_plan,
            locators=locator_constraints,
            constraints=constraints,
            requested_properties=tuple(
                field.description for field in answer_spec.requested_fields
            ),
        )
        return EvidenceSlotPlan(
            slots=tuple(slots),
            operation=answer_spec.operation,
            completeness_policy="all_required",
            decomposition_reason="semantic_comparison",
            constraints=tuple(constraints),
            overflowed=len(slots) > MAX_EVIDENCE_SLOTS,
        )

    fields = answer_spec.requested_fields or (
        RequestedField(
            key="answer",
            description=request_text,
            required=True,
        ),
    )
    obligation_kind = (
        "summary_collection"
        if answer_spec.answer_shape is AnswerShape.SUMMARY
        else "record_field"
        if answer_spec.answer_shape in {AnswerShape.RECORD, AnswerShape.RECORDS}
        else "structural_locator"
        if locator_constraints
        else "scalar"
    )
    subject = (
        answer_spec.scope.get("entity")
        or answer_spec.scope.get("subject")
    )
    slots = tuple(
        _new_slot(
            subject=subject,
            property_name=(
                field.key
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", field.key)
                else _canonicalize_requested_property(field.key, field.description)
            ),
            request_text=field.description or request_text,
            retrieval_query=retrieval_query,
            ordinal=index,
            requirement=(
                SlotRequirement.REQUIRED
                if field.required
                else SlotRequirement.OPTIONAL
            ),
            entity_key=subject,
            locators=locator_constraints,
            constraints=constraints,
            expected_cardinality=answer_spec.cardinality,
            obligation_kind=obligation_kind,
            render_label=field.description or field.key,
            invariant_text=request_text,
            derive_text_invariants=False,
        )
        for index, field in enumerate(fields[:MAX_EVIDENCE_SLOTS])
    )
    completeness_policy = _slot_plan_completeness_policy(
        answer_spec=answer_spec,
        classification=classification,
        slots=slots,
        locators=locator_constraints,
        constraints=constraints,
        expected_result_count=None,
    )
    return EvidenceSlotPlan(
        slots=slots,
        operation=answer_spec.operation,
        completeness_policy=completeness_policy,
        decomposition_reason="semantic_specification",
        constraints=tuple(constraints),
        overflowed=len(fields) > MAX_EVIDENCE_SLOTS,
    )


def scalar_bindings_have_conflicting_numbers(slot: Any, bindings: Iterable[SlotEvidenceBinding]) -> bool:
    """Detect contradictory numbers in otherwise identical scalar statements.

    A matching statement retains its units and conditions. Different wording
    or units do not establish a numerical contradiction through this check.
    Ranking cannot decide between different values of the same statement.
    """
    if slot.obligation_kind != "scalar" or slot.expected_cardinality != "one":
        return False
    values_by_statement: dict[str, set[tuple[str, ...]]] = {}
    number_re = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)*(?![A-Za-z])")
    for binding in bindings:
        if binding.slot_id != slot.slot_id:
            continue
        surface = _normalized(binding.effective_surface).casefold()
        values = tuple(number_re.findall(surface))
        if not values:
            continue
        statement = number_re.sub("<number>", surface)
        values_by_statement.setdefault(statement, set()).add(values)
    return any(len(values) > 1 for values in values_by_statement.values())


def merge_slot_bindings(
    *groups: Iterable[SlotEvidenceBinding],
) -> tuple[SlotEvidenceBinding, ...]:
    """Stable additive union keyed by slot and authoritative source unit."""

    seen: set[tuple[str, str, str, str | None, str | None]] = set()
    merged: list[SlotEvidenceBinding] = []
    for group in groups:
        for binding in group:
            if not isinstance(binding, SlotEvidenceBinding):
                continue
            key = (
                binding.slot_id,
                binding.evidence_id,
                binding.source_unit_id,
                binding.row_id,
                binding.record_id,
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(binding)
    return tuple(merged)
