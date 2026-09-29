"""Shared evidence-gated retrieval and reranking for every chat channel."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
import unicodedata
from typing import Any, List, Sequence

from app.core.config import get_settings
from app.services.ai_models import get_embedding_service, get_reranker_service
from app.services.answer_acceptance import (
    direct_answer_relevance_score,
    extract_query_focus_phrases,
)
from app.services.answer_spec import parse_author_byline
from app.services.evidence_slots import (
    EvidenceSlotPlan,
    application_collection_category,
    collection_source_spans,
    scalar_bindings_have_conflicting_numbers,
    SlotAcquisitionTrace,
    SlotEvidenceBinding,
    SlotEvidenceState,
    SlotStatus,
    merge_slot_bindings,
    merge_slot_ids,
    operand_identity_proven,
    source_surface_matches_value_types,
)
from app.services.vector_search import (
    RetrievedParentChunk,
    fetch_adjacent_parent_chunks,
    fetch_document_overview_chunks,
    search_parent_chunks,
    search_parent_chunks_hybrid,
)
from app.utils.text_normalization import (
    extract_normalized_identifiers,
    normalize_identifier_spacing,
    normalize_known_ocr_artifacts,
)
from app.utils.document_structure import (
    extract_heading_locators,
    locator_constraints_match_headings,
    starts_peer_or_higher_boundary,
)
from app.utils.query_intent import (
    ComparisonPlan,
    ComparisonPlanStatus,
    QueryIntent,
    extract_named_document_subject,
    extract_query_locators,
    is_document_overview_query,
    is_full_document_summary,
)
from app.utils.overview_evidence import (
    extract_overview_topics,
    is_numbered_overview_topic,
    overview_topic_key,
)

logger = logging.getLogger(__name__)


_DOCUMENT_COVERAGE_INTENTS = {"DOCUMENT_OUTLINE", "DOCUMENT_SUMMARY"}
_MARKDOWN_HEADING_LINE_RE = re.compile(r"(?m)^\s*#{1,6}\s+\S")


def _intent_name(query_intent: Any | None) -> str | None:
    """Return a stable intent name without coupling callers to one enum type."""

    if query_intent is None:
        return None
    value = getattr(query_intent, "value", query_intent)
    return str(value).upper()


def _compact_document_identity(text: str) -> str:
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", text.casefold())


def _scope_named_document_coverage(
    parents: Sequence[RetrievedParentChunk],
    subject: str,
) -> list[RetrievedParentChunk]:
    """Keep only the linked document explicitly named by an outline query."""

    subject_compact = _compact_document_identity(subject)
    if not subject_compact:
        return []
    subject_grams = {
        subject_compact[index:index + 3]
        for index in range(max(0, len(subject_compact) - 2))
    }
    by_document: dict[str, list[RetrievedParentChunk]] = {}
    for parent in parents:
        by_document.setdefault(parent.document_id, []).append(parent)

    ranked: list[tuple[float, str]] = []
    for document_id, document_parents in by_document.items():
        identity = " ".join(
            [
                document_parents[0].document_name or "",
                *(parent.text[:500] for parent in document_parents[:3]),
            ]
        )
        identity_compact = _compact_document_identity(identity)
        identity_grams = {
            identity_compact[index:index + 3]
            for index in range(max(0, len(identity_compact) - 2))
        }
        score = (
            1.0
            if subject_compact in identity_compact
            else len(subject_grams & identity_grams) / max(1, len(subject_grams))
        )
        ranked.append((score, document_id))

    if not ranked:
        return []
    strongest = max(score for score, _ in ranked)
    if strongest < 0.45:
        return []
    selected_ids = {
        document_id
        for score, document_id in ranked
        if score >= strongest * 0.90
    }
    return [parent for parent in parents if parent.document_id in selected_ids]


@dataclass
class ComparisonEvidenceTrace:
    """Trace-only proof that each comparison operand received evidence."""

    resolution_status: str
    relation: str = "general"
    operands: tuple[str, ...] = ()
    operand_queries: tuple[str, ...] = ()
    operand_evidence_ids: tuple[tuple[str, ...], ...] = ()
    operand_document_ids: tuple[tuple[str, ...], ...] = ()
    operand_coverage: tuple[bool, ...] = ()
    pre_dedupe_evidence_ids: tuple[str, ...] = ()
    merged_evidence_ids: tuple[str, ...] = ()
    shared_parent_ids: tuple[str, ...] = ()
    distinct_parent_ids: tuple[str, ...] = ()
    retrieval_decisions: tuple[str, ...] = ()

    @classmethod
    def from_plan(cls, plan: ComparisonPlan) -> "ComparisonEvidenceTrace":
        operands = tuple(operand.text for operand in plan.operands)
        return cls(
            resolution_status=plan.status.value,
            relation=plan.relation.value,
            operands=operands,
            operand_queries=tuple(
                operand.retrieval_query for operand in plan.operands
            ),
            operand_evidence_ids=tuple(() for _ in plan.operands),
            operand_document_ids=tuple(() for _ in plan.operands),
            operand_coverage=tuple(False for _ in plan.operands),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "resolution_status": self.resolution_status,
            "relation": self.relation,
            "operands": list(self.operands),
            "operand_queries": list(self.operand_queries),
            "operand_evidence_ids": [list(ids) for ids in self.operand_evidence_ids],
            "operand_document_ids": [list(ids) for ids in self.operand_document_ids],
            "operand_coverage": list(self.operand_coverage),
            "all_required_operands_covered": bool(self.operand_coverage)
            and all(self.operand_coverage),
            "pre_dedupe_evidence_ids": list(self.pre_dedupe_evidence_ids),
            "merged_evidence_ids": list(self.merged_evidence_ids),
            "shared_parent_ids": list(self.shared_parent_ids),
            "distinct_parent_ids": list(self.distinct_parent_ids),
            "same_parent_evidence": bool(self.shared_parent_ids),
            "different_parent_evidence": bool(self.distinct_parent_ids),
            "document_ids": sorted(
                {
                    document_id
                    for document_ids in self.operand_document_ids
                    for document_id in document_ids
                }
            ),
            "retrieval_decisions": list(self.retrieval_decisions),
        }


@dataclass
class RerankedResult:
    """Final document evidence selected for generation."""

    parent_chunks: List[RetrievedParentChunk]
    surviving_texts: List[str]
    decision: str = "reranked"
    retrieval_count: int = 0
    evidence_count: int = 0
    required_evidence_group_ids: tuple[str, ...] = ()
    structural_navigation_status: str = "not_applicable"
    structural_reason_code: str = "NOT_APPLICABLE"
    structural_generation_strategy: str = "not_applicable"
    structural_window_count: int = 0
    context_budget_status: str = "not_evaluated"
    context_chars_used: int = 0
    context_budget_chars: int = 0
    comparison_trace: ComparisonEvidenceTrace | None = None
    slot_acquisition_trace: SlotAcquisitionTrace | None = None
    structural_recovery_status: str = "not_attempted"
    structural_recovery_reason: str | None = None
    coverage_mode: str | None = None
    discovered_topic_ids: tuple[str, ...] = ()
    selected_topic_ids: tuple[str, ...] = ()
    required_topic_ids: tuple[str, ...] = ()
    omitted_topic_ids: tuple[str, ...] = ()

    @property
    def omitted_topic_count(self) -> int:
        return len(self.omitted_topic_ids)


def _result(
    parent_chunks: List[RetrievedParentChunk],
    *,
    decision: str,
    retrieval_count: int,
    evidence_count: int,
    comparison_trace: ComparisonEvidenceTrace | None = None,
    slot_acquisition_trace: SlotAcquisitionTrace | None = None,
    coverage_mode: str | None = None,
    discovered_topic_ids: tuple[str, ...] = (),
    selected_topic_ids: tuple[str, ...] = (),
    required_topic_ids: tuple[str, ...] = (),
    omitted_topic_ids: tuple[str, ...] = (),
) -> RerankedResult:
    """Build a result whose text and source metadata cannot drift apart."""

    indexed = _index_slot_bindings(parent_chunks)
    indexed_slices = tuple(
        binding
        for parent in indexed
        for binding in parent.slot_evidence_bindings
        if binding.binding_kind != "parent_chunk_compatibility"
    )
    indexed_trace = (
        replace(
            slot_acquisition_trace,
            # A fail-closed result intentionally has no retained parents. Keep
            # already-proven partial slices in diagnostic trace state instead
            # of erasing the acquisition boundary. They never enter context or
            # acceptance because parent_chunks remains empty.
            canonical_evidence_slices=(
                indexed_slices
                if indexed_slices
                else slot_acquisition_trace.canonical_evidence_slices
            ),
        )
        if slot_acquisition_trace is not None
        else None
    )
    return RerankedResult(
        parent_chunks=indexed,
        surviving_texts=[
            _canonical_parent_context(
                parent,
                require_authoritative=slot_acquisition_trace is not None,
            )
            for parent in indexed
        ],
        decision=decision,
        retrieval_count=retrieval_count,
        evidence_count=evidence_count,
        comparison_trace=comparison_trace,
        slot_acquisition_trace=indexed_trace,
        coverage_mode=coverage_mode,
        discovered_topic_ids=discovered_topic_ids,
        selected_topic_ids=selected_topic_ids,
        required_topic_ids=required_topic_ids,
        omitted_topic_ids=omitted_topic_ids,
    )


def _canonical_parent_context(
    parent: RetrievedParentChunk,
    *,
    require_authoritative: bool = False,
) -> str:
    """Use bound source units for generation while retaining parent metadata."""

    def binding_context(binding: SlotEvidenceBinding) -> str:
        if binding.binding_kind == "validated_structural_slice":
            # Navigation already proved the exact range. Selecting individual
            # matching lines again would turn a whole-clause request into an
            # arbitrary fragment and can reintroduce neighboring headings.
            return binding.raw_surface
        if binding.binding_kind == "validated_author_byline":
            # Scope validation needs the printed article title as well as
            # the adjacent byline. Both were captured and paired above.
            return "\n".join((
                str(binding.structural_scope_surface or "").strip(),
                binding.raw_surface,
            ))
        surfaces = tuple(
            value
            for value in (
                binding.raw_surface,
                binding.normalized_surface,
                binding.display_surface,
                binding.row_id,
                binding.record_id,
                binding.entity_key,
            )
            if value and str(value).strip()
        )
        surface_keys = tuple(_binder_compact(value) for value in surfaces if value)
        selected: list[str] = []
        for raw_line in str(binding.structural_scope_surface or "").splitlines():
            line = " ".join(raw_line.split()).strip()
            if not line:
                continue
            line_key = _binder_compact(line)
            if extract_heading_locators(line):
                selected.append(line)
                continue
            if any(
                key and (key in line_key or line_key in key)
                for key in surface_keys
            ):
                selected.append(line)
        selected.extend(
            " ".join(str(value).split()).strip()
            for value in (
                binding.effective_surface,
            )
            if value and str(value).strip()
        )
        return "\n".join(dict.fromkeys(value for value in selected if value))

    units = tuple(
        dict.fromkeys(
            binding_context(binding)
            for binding in parent.slot_evidence_bindings
            if binding.binding_kind != "parent_chunk_compatibility"
            if binding.effective_surface
            if binding_context(binding)
        )
    )
    if units:
        return "\n".join(units)
    return "" if require_authoritative else parent.text


def _index_slot_bindings(
    parents: Sequence[RetrievedParentChunk],
) -> list[RetrievedParentChunk]:
    indexed: list[RetrievedParentChunk] = []
    for source_index, parent in enumerate(parents, start=1):
        bindings = tuple(
            replace(binding, source_index=source_index)
            for binding in parent.slot_evidence_bindings
        )
        indexed.append(replace(parent, slot_evidence_bindings=bindings))
    return indexed


def _authoritative_parent_bindings(
    parent: RetrievedParentChunk,
) -> tuple[SlotEvidenceBinding, ...]:
    """Return only source-unit bindings that can establish ownership."""

    return tuple(
        binding
        for binding in parent.slot_evidence_bindings
        if binding.binding_kind != "parent_chunk_compatibility"
    )


_PARENT_BINDER_STOPWORDS = frozenset(
    {
        "what",
        "which",
        "who",
        "when",
        "where",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "does",
        "do",
        "the",
        "a",
        "an",
        "and",
        "or",
        "with",
        "for",
        "from",
        "this",
        "that",
        "its",
        "their",
        "including",
        "exactly",
        "according",
        "to",
        "under",
        "per",
        "based",
        "on",
        "as",
        "stated",
        "in",
        "policy",
        "document",
        "table",
        "record",
        "item",
        "accordingto",
    }
)
_PARENT_BINDER_PROPERTY_ALIASES = {
    "revenue": ("revenue", "income", "รายได้"),
    "budget": ("budget", "งบประมาณ", "วงเงิน"),
    "total_budget": (
        "total budget", "overall budget", "งบประมาณรวม",
        "งบประมาณทั้งสิ้น", "จำนวนเงินรวม", "วงเงินรวม",
    ),
    "server_model": ("server model", "รุ่นเซิร์ฟเวอร์", "รุ่นของเซิร์ฟเวอร์"),
    "reason": ("reason", "rationale", "เหตุผล", "เนื่องจาก", "เพราะ"),
    "เหตุผล": ("เหตุผล", "เนื่องจาก", "เพราะ", "reason", "rationale"),
    "status": ("status", "state", "สถานะ"),
    "policy": (
        "policy",
        "policies",
        "archive policy",
        "archive policies",
        "นโยบาย",
        "นโยบายการเก็บรักษา",
        "นโยบายการเก็บถาวร",
    ),
    "delivery_window": (
        "delivery window",
        "delivery time",
        "window",
        "เวลาส่งมอบ",
        "กรอบเวลา",
    ),
    "quota": ("quota", "โควตา", "โควต้า"),
    "region": ("region", "ภูมิภาค"),
    "name": ("name", "ชื่อ", "รายชื่อ"),
    "role": ("role", "position", "title", "ตำแหน่ง"),
    "revision": ("revision", "revisions", "version", "versions", "ฉบับ", "เวอร์ชัน"),
    "effective_condition": (
        "effective condition",
        "condition",
        "เงื่อนไขที่มีผล",
        "เงื่อนไข",
    ),
    "retention_period": (
        "retention period",
        "retention",
        "retained",
        "ระยะเวลาเก็บรักษา",
        "อายุการเก็บ",
    ),
    "archival_period": (
        "archival period",
        "archival periods",
        "archive period",
        "archival duration",
        "archive duration",
        "ระยะเวลาถาวร",
    ),
    "duration": (
        "duration",
        "deadline",
        "review deadline",
        "period",
        "hours",
        "hour",
        "ระยะเวลา",
        "ระยะเวลาสัญญา",
        "ชั่วโมง",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "วัน",
        "สัปดาห์",
        "เดือน",
        "ปี",
        "กำหนดเวลา",
        "เส้นตาย",
    ),
    "date": ("launch date", "start date", "date", "วันที่", "วันเริ่ม", "วันเปิด"),
    "effective_date": (
        "effective date",
        "effective dates",
        "วันที่มีผล",
        "วันที่มีผลบังคับใช้",
    ),
    "month_count": (
        "month count",
        "number of months",
        "how many months",
        "month",
        "months",
        "retention period",
        "retention",
        "จำนวนเดือน",
        "ระยะเวลาเก็บรักษา",
        "เดือน",
    ),
    "length": (
        "character length",
        "password length",
        "length",
        "ความยาว",
    ),
    "character_count": (
        "character count",
        "characters",
        "ตัวอักษร",
        "จำนวนตัวอักษร",
    ),
    "weight": ("weight", "mass", "น้ำหนัก"),
    "limit": (
        "upper limit",
        "lower limit",
        "limit",
        "threshold",
        "ขีดจำกัด",
    ),
    "capacity": ("capacity", "ความจุ"),
    "risk_tier": ("risk tier", "risk level", "risk", "ระดับความเสี่ยง"),
    "risk": ("risk tier", "risk level", "risk", "ระดับความเสี่ยง"),
    "time": ("time", "start time", "end time", "เวลา", "กี่โมง"),
    "page": ("page", "หน้า"),
    "location": ("location", "venue", "สถานที่"),
    "witness_count": (
        "witness count",
        "number of witnesses",
        "witnesses",
        "พยาน",
        "จำนวนพยาน",
    ),
    "count": ("count", "number", "จำนวน"),
    "amount": ("amount", "total", "ยอดรวม", "จำนวนเงิน"),
    "allowance": (
        "allowance",
        "meal allowance",
        "lunch allowance",
        "travel allowance",
        "daily allowance",
        "เบี้ยเลี้ยง",
        "ค่าใช้จ่าย",
        "วงเงิน",
    ),
    "queue": ("queue", "คิว"),
    "target": ("target", "targets", "เป้าหมาย"),
    "item": ("item", "record id", "item id", "id", "identifier", "รหัส"),
    "identifier": ("identifier", "record id", "item id", "id", "รหัส"),
    "code": ("code", "รหัส"),
    "approval": ("approval", "approved", "อนุมัติ", "ผู้อนุมัติ"),
    "proposer": ("proposer", "proposed by", "ผู้เสนอเรื่อง", "ผู้เสนอ"),
    "connected_channels": (
        "connected channels",
        "communication channels",
        "channels",
        "ช่องทางที่เชื่อมต่อ",
        "ช่องทางการสื่อสาร",
        "ช่องทาง",
    ),
    "มาตรฐาน": ("standard", "standards", "specification", "specifications", "มาตรฐาน"),
    "ระบบยืนยันตัวตน": (
        "authentication",
        "authentication method",
        "identity verification",
        "ระบบยืนยันตัวตน",
    ),
    "งบประมาณ": (
        "budget",
        "estimated budget",
        "budget allocation",
        "วงเงิน",
        "งบประมาณ",
    ),
    "กิจกรรม": ("activity", "activities", "workstream", "task", "tasks", "กิจกรรม"),
    "signatory": ("signatory", "signed by", "ผู้ลงนาม", "ลงนาม"),
    "owner": ("delivery owner", "owner", "ผู้รับผิดชอบ", "เจ้าของ"),
    "exception": ("exception", "ข้อยกเว้น", "ยกเว้น"),
    "response_time": ("response time", "response-time", "เวลาตอบรับ", "เวลาตอบสนอง"),
    "service_target": ("service target", "service targets", "เป้าหมายบริการ"),
    # Comparison planning preserves the user's surface form (including
    # plurals) in the slot property. Keep both forms source-matchable; the
    # slot identity, not this lexical alias, remains authoritative.
    "service target": ("service target", "service targets", "เป้าหมายบริการ"),
    "service targets": ("service target", "service targets", "เป้าหมายบริการ"),
    "escalation_channel": (
        "escalation channel",
        "escalation channels",
        "ช่องทางยกระดับ",
    ),
    "escalation channel": (
        "escalation channel",
        "escalation channels",
        "ช่องทางยกระดับ",
    ),
    "escalation channels": (
        "escalation channel",
        "escalation channels",
        "ช่องทางยกระดับ",
    ),
    "archive policy": (
        "archive policy",
        "archive policies",
        "policy",
        "นโยบายการเก็บถาวร",
    ),
    "archive policies": (
        "archive policy",
        "archive policies",
        "policy",
        "นโยบายการเก็บถาวร",
    ),
    "effective date": (
        "effective date",
        "effective dates",
        "วันที่มีผล",
    ),
    "effective dates": (
        "effective date",
        "effective dates",
        "วันที่มีผล",
    ),
    "column": ("column", "columns", "คอลัมน์"),
    "heading": ("heading", "หัวข้อ", "หัวเรื่อง"),
    "section_identity": (
        "section",
        "chapter",
        "part",
        "หมวด",
        "บท",
        "ส่วน",
        "section identity",
        "section identifier",
        "เอกลักษณ์ของส่วน",
    ),
}
_BINDER_TEMPORAL_VALUE_RE = re.compile(
    r"\b(?:within|after|before|by|every|in)\s+"
    r"\d+(?:[.,]\d+)?\s*"
    r"(?:minutes?|hours?|days?|weeks?|months?|years?)\b|"
    r"ภายใน\s*\d+(?:[.,]\d+)?\s*(?:นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)",
    re.IGNORECASE,
)


def _binder_compact(text: str) -> str:
    return re.sub(
        r"[^0-9a-z\u0e00-\u0e7f]+",
        "",
        normalize_identifier_spacing(
            " ".join(normalize_known_ocr_artifacts(text or "").split())
    ).casefold(),
    )


_BINDER_ENTITY_STOPWORDS = frozenset(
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

_BINDER_SCOPE_CONNECTORS = re.compile(
    r"(?:ของ|ใน|ที่|จาก|ตาม|ภายใต้|สำหรับ|และ|กับ|คือ|ซึ่ง|นี้|นั้น|หน้า|"
    r"the|a|an|in|on|of|for|from|within|under|according|to|per|and|or)",
    re.IGNORECASE,
)
_BINDER_SCOPE_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "in",
        "on",
        "of",
        "for",
        "from",
        "within",
        "under",
        "according",
        "to",
        "per",
        "and",
        "or",
        "document",
        "source",
        "table",
        "matrix",
        "register",
        "registry",
        "section",
        "page",
        "pages",
        "record",
        "records",
        "form",
        "forms",
        "standard",
        "notice",
        "policy",
        "policies",
    }
)

_BINDER_RECORD_TYPE_ALIASES = {
    "case": ("case", "intake", "คดี", "รับเรื่อง"),
    "staff": ("staff", "personnel", "บุคลากร", "พนักงาน"),
    "project": ("project", "โครงการ"),
    "product": ("product", "สินค้า"),
    "course": ("course", "วิชา"),
    "event": ("event", "กิจกรรม"),
    "company": ("company", "บริษัท"),
    "person": (
        "person",
        "people",
        "บุคคล",
        "ผู้แทน",
        "ผู้บริหาร",
        "อธิการบดี",
        "รองอธิการบดี",
    ),
}


def _binder_entity_tokens(text: str) -> set[str]:
    normalized = normalize_known_ocr_artifacts(" ".join(str(text or "").split()))
    tokens = {
        token.casefold()
        for token in re.findall(
            r"[A-Za-z][A-Za-z0-9_-]{2,}|[\u0e00-\u0e7f]{2,}",
            normalized,
        )
    }
    return {
        token
        for token in tokens
        if token not in _BINDER_ENTITY_STOPWORDS
    }


def _binder_scope_terms(text: str) -> tuple[str, ...]:
    """Extract bounded scope terms without pretending Thai has whitespace.

    Source-scope prose is allowed to be translated or lightly OCR-drifted.
    Split only on conservative connective words, then retain the compact
    lexical units for an ownership check.  This is a scope diagnostic, not a
    relevance score and never assigns a slot by itself.
    """

    normalized = normalize_known_ocr_artifacts(" ".join(str(text or "").split()))
    terms: list[str] = []
    for latin in re.findall(r"[A-Za-z][A-Za-z0-9_-]{1,}", normalized):
        key = latin.casefold()
        if key not in _BINDER_SCOPE_STOPWORDS:
            terms.append(key)
    for thai_run in re.findall(r"[\u0e00-\u0e7f]+", normalized):
        for part in _BINDER_SCOPE_CONNECTORS.split(thai_run):
            compact = _binder_compact(part)
            if len(compact) >= 2 and compact not in _BINDER_SCOPE_STOPWORDS:
                terms.append(compact)
    return tuple(dict.fromkeys(terms))


def _binder_topic_overlap(requested: str, source: str) -> bool:
    """Match a bounded topic across unspaced/translated source surfaces.

    This is deliberately stricter than a relevance score: a topic must share
    a concrete phrase with the local source unit. It is used only after the
    normal term-boundary check fails, primarily for Thai compounds whose
    source and query insert different words between the same subject facets.
    """

    requested_key = _binder_compact(requested)
    source_key = _binder_compact(source)
    if not requested_key or not source_key:
        return False
    if requested_key in source_key or source_key in requested_key:
        return True
    requested_thai = "".join(re.findall(r"[\u0e00-\u0e7f]", requested_key))
    source_thai = "".join(re.findall(r"[\u0e00-\u0e7f]", source_key))
    if len(requested_thai) < 4 or len(source_thai) < 4:
        return False
    ngrams = {
        requested_thai[index : index + 3]
        for index in range(len(requested_thai) - 2)
    }
    shared = {
        gram
        for gram in ngrams
        if gram in source_thai
    }
    # A couple of shared Thai trigrams is too weak for an unspaced topic:
    # ``พนักงาน`` alone would make unrelated employee-policy facts look like
    # the requested vacation fact.  Require meaningful coverage of the
    # requested compound while still allowing source wording to insert
    # qualifiers between the subject and property (or to translate part of
    # the phrase).  This remains a source-topic check, not a relevance score.
    minimum_shared = max(2, (len(ngrams) + 3) // 4)
    return len(shared) >= minimum_shared


def _binder_local_topic_surface(scope_text: str, text: str) -> str:
    """Select the nearest structural topic from a bounded source window."""

    lines = [
        " ".join(str(value or "").split()).strip()
        for value in str(scope_text or "").splitlines()
    ]
    headings = [
        line
        for line in lines
        if line
        and not re.match(r"^(?:page|หน้า)\s*\d+\b", line, re.IGNORECASE)
        and extract_heading_locators(line)
    ]
    if headings:
        return headings[-1]
    return "\n".join(line for line in lines if line) or " ".join(
        str(text or "").split()
    ).strip()


def _binder_source_identity_proven(
    subject: str,
    source_scope_text: str,
) -> bool:
    """Prove a named subject from a bounded document/section title.

    A child/value line may omit the entity named by the question when the
    source presents that entity in a preceding title.  Accept only a
    title-like source line from the already bounded collection scope; a
    sentence or key/value row is not allowed to establish identity for a
    different row.
    """

    subject_key = _binder_compact(subject)
    if not subject_key:
        return False
    for raw_line in str(source_scope_text or "").splitlines():
        line = " ".join(str(raw_line or "").split()).strip()
        if not line or subject_key not in _binder_compact(line):
            continue
        if len(line) > 160 or re.search(r"[:=|]", line):
            continue
        if re.search(r"[.!?]$", line):
            continue
        if extract_heading_locators(line):
            return True
        if "/" in line or re.search(
            r"\b(?:brief|memo|notice|handbook|policy|register|matrix|"
            r"standard|bulletin|guide|report|records?)\b",
            line,
            re.IGNORECASE,
        ):
            return True
        # A short, predicate-free proper-name/title line is still a valid
        # source identity even when it has no document-type suffix.
        if len(line.split()) <= 10 and not re.search(
            r"\b(?:is|are|was|were|has|have|must|should|with|and|or|"
            r"for|from|to|in|on|of|the|a|an)\b",
            line,
            re.IGNORECASE,
        ):
            return True
    return False


def _binder_topic_context_proven(
    slot: Any,
    requested_topic: str,
    source_scope_text: str,
) -> bool:
    """Prove the non-property context of a compound facet topic.

    A local heading such as ``conditions`` must not be enough to certify a
    requested ``travel conditions`` facet when the parent also contains an
    unrelated ``conditions`` section.  Remove the slot's property aliases
    from the query topic and require the remaining subject/context to occur
    in the bounded collection scope.
    """

    source_key = _binder_compact(source_scope_text)
    requested_key = _binder_compact(requested_topic)
    if not source_key or not requested_key:
        return False
    residual = requested_key
    anchors = sorted(
        {
            _binder_compact(anchor)
            for anchor in _binder_property_anchors(slot)
            if anchor
        },
        key=len,
        reverse=True,
    )
    for anchor in anchors:
        if len(anchor) >= 2 and anchor in residual:
            residual = residual.replace(anchor, "")
    residual = re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", residual)
    if len(residual) >= 4 and residual in source_key:
        return True
    requested_terms = _binder_scope_terms(requested_topic)
    residual_terms = tuple(
        term
        for term in requested_terms
        if term
        and not any(
            _binder_compact(anchor) == _binder_compact(term)
            or _binder_compact(anchor) in _binder_compact(term)
            for anchor in anchors
        )
    )
    return bool(residual_terms) and all(
        _binder_compact(term) in source_key for term in residual_terms
    )


def _binder_temporal_condition_proven(expected: str, source: str) -> bool:
    """Prove a record-date predicate without treating the year as ownership.

    Policy sources often express ``records created in 2026`` as ``records
    created on or after 2026-01-01``.  The year alone is not sufficient: a
    superseded policy may also mention 2026 while explicitly applying only
    before that boundary.  Require the record/creation predicate and reject
    an opposing temporal relation in the same bounded source surface.
    """

    expected_text = " ".join(str(expected or "").split())
    source_text = normalize_known_ocr_artifacts(" ".join(str(source or "").split()))
    year_match = re.search(r"\b(?:19|20)\d{2}\b", expected_text)
    if year_match is None:
        return False
    year = year_match.group(0)
    source_key = _binder_compact(source_text)
    if year not in source_key:
        return False
    has_creation_predicate = bool(
        re.search(
            r"\b(?:record|records|item|items|entry|entries)\b[^.\n]{0,100}"
            r"\b(?:created|updated|issued|effective|valid)\b|"
            r"\b(?:created|updated|issued|effective|valid)\b[^.\n]{0,100}"
            r"\b(?:record|records|item|items|entry|entries)\b|"
            r"(?:รายการ|ระเบียน|ข้อมูล|เอกสาร)[^\n]{0,100}"
            r"(?:สร้าง|จัดทำ|ออก|มีผล|ใช้ได้)",
            source_text,
            re.IGNORECASE,
        )
    )
    if not has_creation_predicate:
        return False
    # A source that says ``before 2026`` is evidence for the opposite side of
    # the boundary, even if the same parent also mentions the 2026 revision.
    opposing = re.search(
        rf"(?:\b(?:before|prior\s+to|until)\b|ก่อน|ก่อนถึง|ก่อนปี)"
        rf"[^.\n]{{0,40}}(?<!\d){re.escape(year)}|"
        rf"(?<!\d){re.escape(year)}[^.\n]{{0,40}}"
        rf"(?:\b(?:before|prior\s+to|until)\b|ก่อน|ก่อนถึง|ก่อนปี)",
        source_text,
        re.IGNORECASE,
    )
    if opposing is not None:
        return False
    positive = re.search(
        rf"(?:\b(?:on\s+or\s+after|after|in|during|from)\b[^.\n]{{0,24}}"
        rf"(?<!\d){re.escape(year)}|"
        rf"(?<!\d){re.escape(year)}[^.\n]{{0,24}}"
        rf"\b(?:policy|revision|records?|items?|entries?)\b|"
        rf"(?:ตั้งแต่|ในปี|หลัง)\s*{re.escape(year)}|"
        rf"{re.escape(year)}[^.\n]{{0,24}}(?:รายการ|ระเบียน|ข้อมูล|เอกสาร))",
        source_text,
        re.IGNORECASE,
    )
    return positive is not None


def _binder_source_scope_proven(slot: Any, text: str, scope_text: str) -> bool:
    """Validate typed source-scope constraints against the local unit."""

    source = _binder_compact("\n".join(value for value in (scope_text, text) if value))
    for constraint in tuple(getattr(slot, "source_constraints", ()) or ()):
        kind = str(getattr(constraint, "kind", "") or "").casefold()
        value = str(getattr(constraint, "value", "") or "").casefold()
        if kind == "owner.property":
            owner = " ".join(value.split()).strip()
            local_surface = " ".join(str(text or "").split()).casefold()
            if not owner:
                continue
            if re.search(r"[a-z0-9_]", owner):
                if not re.search(
                    rf"(?<![a-z0-9_]){re.escape(owner)}(?![a-z0-9_])",
                    local_surface,
                    re.IGNORECASE,
                ):
                    return False
            elif _binder_compact(owner) not in _binder_compact(text):
                return False
            continue
        if kind == "scope.record_type":
            aliases = _BINDER_RECORD_TYPE_ALIASES.get(value, (value,))
            if not any(_binder_compact(alias) in source for alias in aliases if alias):
                return False
            continue
        if kind == "scope.unresolved_reference":
            # An unresolved pronoun/reference is not source ownership. The
            # planner may retain it as a diagnostic, but acquisition must
            # fail closed until the user supplies a concrete target.
            return False
        if kind == "scope.control":
            if _binder_compact(value) not in source:
                return False
            continue
        if not kind.startswith("scope."):
            continue
        if (
            kind == "scope.document"
            and re.search(
                r"\b(?:record|records|item|items|entry|entries)\s+"
                r"(?:created|updated|issued|effective|valid)\b",
                value,
                re.IGNORECASE,
            )
        ):
            # Preserve the legacy scope diagnostic in the plan, but do not
            # demand a temporal predicate as a literal document title.
            continue
        # Source/document/topic/region scope is a typed acquisition boundary,
        # not a relevance score.  Match informative requested terms against
        # the bounded unit and its separately supplied source-scope surface.
        # Generic structural words are intentionally omitted because a query
        # such as ``the section containing Control 20`` is resolved by its
        # concrete marker rather than by requiring that prose verbatim.
        requested = _binder_compact(value)
        if not requested:
            continue
        scope_words = _binder_scope_terms(value)
        scope_source = "\n".join(
            value_part for value_part in (scope_text, text) if value_part
        )
        scope_source_key = _binder_compact(scope_source)
        marker_match = re.search(
            r"\b(?:section|chapter|part)\s+containing\s+(?P<marker>.+)$|"
            r"(?:ส่วน|หมวด|บท)\s*(?:ที่)?\s*(?P<thai_marker>.+)$",
            value,
            re.IGNORECASE,
        )
        marker = ""
        if marker_match is not None:
            marker = (
                marker_match.group("marker")
                or marker_match.group("thai_marker")
                or ""
            ).strip(" .,:;?!")
        if marker:
            marker_key = _binder_compact(marker)
            if marker_key and marker_key not in _binder_compact(scope_source):
                return False
            # The marker identifies the structural boundary; the local
            # resolver still has to expose a heading/section surface below.
            if marker_key and not extract_heading_locators(scope_source):
                return False
            continue
        matched_scope_words = tuple(
            word
            for word in scope_words
            if _binder_compact(word) in scope_source_key
        )
        if scope_words and len(matched_scope_words) != len(scope_words):
            # Region/topic scopes may be a compact OCR/source phrase rather
            # than whitespace-tokenized words.  Allow a full compact match
            # when token extraction cannot preserve the phrase boundaries.
            minimum_matches = len(scope_words)
            if kind == "scope.topic":
                # Cross-language headings may expose only the requested
                # subject and the property phrase.  Keep topic scope
                # conservative: at least half of its informative terms must
                # occur in the bounded source unit.
                minimum_matches = max(1, (len(scope_words) + 1) // 2)
            if (
                requested not in scope_source_key
                and len(matched_scope_words) < minimum_matches
            ):
                if kind == "scope.topic" and _binder_topic_overlap(
                    value,
                    scope_source,
                ):
                    continue
                return False
    return True


def _binder_property_anchors(slot: Any) -> tuple[str, ...]:
    property_name = str(getattr(slot, "property", "") or "").casefold()
    aliases = _PARENT_BINDER_PROPERTY_ALIASES.get(property_name, ())
    request_text = str(getattr(slot, "request_text", "") or "").strip()
    if not aliases and property_name in {"answer", "extract", "comparison", "summary"}:
        # Generic operations still need a deterministic focus anchor.  Strip
        # contextual document/policy tails first; query relevance alone is
        # never sufficient source proof.
        generic_request_text = " ".join(
            str(value or "")
            for value in (
                request_text,
                getattr(slot, "retrieval_query", ""),
            )
        )
        context_match = re.search(
            r"\b(?:according\s+to|under|per|based\s+on|as\s+stated\s+in)\b|"
            r"ตาม|ภายใต้|อ้างอิง",
            generic_request_text,
            re.IGNORECASE,
        )
        if context_match is not None:
            generic_request_text = generic_request_text[: context_match.start()]
        tokens = [
            token.casefold()
            for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}|[\u0e00-\u0e7f]{2,}", generic_request_text)
            if token.casefold() not in _PARENT_BINDER_STOPWORDS
        ]
        aliases = tuple(dict.fromkeys(tokens[-4:]))
    elif not aliases and property_name != "rule":
        aliases = (property_name.replace("_", " "),)
    elif not aliases:
        rule_request_text = " ".join(
            str(value or "")
            for value in (
                request_text,
                getattr(slot, "retrieval_query", ""),
            )
        )
        tokens = [
            token.casefold()
            for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", rule_request_text)
            if token.casefold() not in _PARENT_BINDER_STOPWORDS
        ]
        aliases = tuple(tokens[:4])
    # The requested field label can be more precise than a canonical property
    # name (and can be in a different language from the source).  Use its
    # complete surface phrase as an additional anchor; never promote query
    # keywords or a retrieved value to property evidence.
    if request_text:
        aliases = (*aliases, request_text)
    return tuple(dict.fromkeys(_binder_compact(alias) for alias in aliases if alias))


def _binder_locator_proof(
    slot: Any,
    text: str,
    scope_text: str = "",
) -> bool:
    return locator_constraints_match_headings(
        tuple(getattr(slot, "locator_constraints", ()) or ()),
        "\n".join(value for value in (scope_text, text) if value),
    )


def _binder_summary_content_unit(slot: Any, text: str, scope_text: str = "") -> bool:
    """Reject titles/labels when a slot asks for substantive source units."""

    candidate = " ".join(str(text or "").split()).strip()
    if not candidate:
        return False
    if re.match(r"^(?:page|หน้า)\s*\d+\b", candidate, re.IGNORECASE):
        return False
    heading_locators = extract_heading_locators(candidate)
    if heading_locators:
        # Classify the body without counting the structural ordinal as a
        # value. Keep the actual source unit and its locator/offsets intact.
        marker = heading_locators[0].raw_text
        body = candidate[candidate.casefold().find(marker.casefold()) + len(marker):]
        body = body.lstrip(" .:;-–—")
        if re.search(r"\.{2,}|…|(?:page|หน้า)\s*\d+\s*$", body, re.IGNORECASE):
            return False
        candidate = body
    # Use the same substantive predicate/action check for numbered and
    # unnumbered clauses. Thai word count cannot be inferred from spaces;
    # a complete definition can be one unspaced sentence.
    substantive_predicate = bool(re.search(
        r"\b(?:is|are|was|were|must|shall|should|may|cannot|requires?|"
        r"includes?|notify|publish|retain|retained|applies|remains)\b|"
        r"ต้อง|ควร|ห้าม|ไม่อนุญาต|แจ้ง|ยื่น|กำหนด|เก็บ|มีผล|มีสิทธิ์|คือ|ใช้\S",
        candidate, re.IGNORECASE,
    ))
    action_unit = bool(re.search(
        r"\b(?:coordinate|develop|submit|attach|forward|approve|support)\b|"
        r"ประสาน|พัฒนา|กรอก|แนบ|ดำเนินการ|ส่งเสริม",
        candidate, re.IGNORECASE,
    ))
    if heading_locators or substantive_predicate or action_unit:
        # An ordinal or a numeric label alone is not substantive content.
        return substantive_predicate or action_unit
    if re.match(
        r"^(?:rule|rules|item|items|step|steps)\s+"
        r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
        candidate,
        re.IGNORECASE,
    ):
        # Numbered rule/item labels are substantive collection units even
        # when the captured line contains no value punctuation.  The bounded
        # summary cardinality contract still decides how many such units may
        # be retained.
        return True
    # A source title or a bare field label is structural context, not a rule,
    # facet, or explanation.  Keep labels that carry an explicit value.
    explicit_value = bool(
        ":" in candidate
        or "=" in candidate
        or re.search(
            r"\d|%|#|\b(?:minutes?|hours?|days?|weeks?|months?|years?|"
            r"utc|approved|pending|rejected|quality|email|chat)\b|"
            r"นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|อนุมัติ|อนุมัติแล้ว|อีเมล|แชต",
            candidate,
            re.IGNORECASE,
        )
    )
    if not explicit_value and len(candidate.split()) <= 7:
        return False
    # A full source sentence may carry no number (for example an exception or
    # owner statement), but it still needs a predicate/action surface rather
    # than a copied heading.
    return bool(
        explicit_value
        or re.search(
            r"\b(?:is|are|was|were|must|should|may|can|requires?|"
            r"include|includes|notify|publish|retain|retained|override|"
            r"approved|applies|states?|remains|belongs?)\b|"
            r"ต้อง|ให้|แจ้ง|ส่ง|ยื่น|อนุมัติ|กำหนด|ระบุ|เก็บ|แทนที่|มีผล|เป็น|คือ",
            candidate,
            re.IGNORECASE,
        )
    )


def _binder_operand_description_content_unit(slot: Any, text: str) -> bool:
    """Require a complete predicate/value, not only an operand label.

    Thai source sentences are often unpunctuated and can look heading-like to
    the structural detector.  Open comparison operands therefore use an
    explicit action/value proof instead of whitespace length or heading
    classification.
    """

    candidate = " ".join(str(text or "").split()).strip()
    subject = str(
        getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
    ).strip()
    if not candidate or _binder_compact(candidate) == _binder_compact(subject):
        return False
    return bool(
        re.search(r"\d|%|:|=", candidate)
        or re.search(
            r"\b(?:is|are|must|should|may|can|requires?|submit|attach|"
            r"approve|clear|reconcile|send|provide|retain|notify)\b|"
            r"ต้อง|ให้|ส่ง|ยื่น|แนบ|อนุมัติ|เคลียร์|ชำระ|แจ้ง|เก็บ|ระบุ|คือ|เป็น",
            candidate,
            re.IGNORECASE,
        )
    )


def _binder_operand_identity_proven(requested: str, source: str) -> bool:
    """Prove one open-comparison operand inside one exact source unit."""

    return operand_identity_proven(requested, source)


def _binder_label_only_surface(slot: Any, text: str) -> bool:
    """Detect an unvalued property/title line for value-bearing slots."""

    candidate = " ".join(str(text or "").split()).strip()
    if not candidate or ":" in candidate or "=" in candidate or re.search(r"\d", candidate):
        return False
    property_name = str(getattr(slot, "property", "") or "").casefold()
    if property_name not in {"exception", "effective_condition", "status", "channel"}:
        return False
    anchors = tuple(_binder_property_anchors(slot))
    key = _binder_compact(candidate)
    return bool(
        key
        and (
            any(anchor and key == anchor for anchor in anchors)
            or re.fullmatch(r"(?:current|general|standard)?\s*"
                            r"(?:exception|condition|status|channel)", candidate, re.IGNORECASE)
            or re.fullmatch(r"(?:ข้อยกเว้น|เงื่อนไข|สถานะ|ช่องทาง)(?:ปัจจุบัน|ทั่วไป)?", candidate)
        )
    )


def _binder_span_has_explicit_proof(
    slot: Any,
    text: str,
    *,
    allow_collection_unit: bool = False,
    scope_text: str = "",
    structured_field_label: str | None = None,
    source_scope_text: str | None = None,
    invariant_scope_text: str | None = None,
) -> bool:
    span_key = _binder_compact(text)
    if not span_key:
        return False
    # A topic is a local source-unit boundary.  The parent collection may be
    # retained for ranking and audit, but it must not make a value line from
    # another section appear to belong to this topic.
    obligation_kind = str(
        getattr(slot, "obligation_kind", "") or ""
    ).casefold()
    summary_facet_topic = obligation_kind == "summary_facet"
    child_local_scalar_topic = bool(
        allow_collection_unit
        and obligation_kind in {"scalar", "structural_requirement"}
        and not getattr(slot, "subject", None)
        and not getattr(slot, "entity_key", None)
        and any(
            str(getattr(constraint, "kind", "") or "").casefold()
            == "scope.topic"
            for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
        )
    )
    local_topic_surface = (
        _binder_local_topic_surface(scope_text, text)
        if summary_facet_topic
        else text
        if child_local_scalar_topic
        else "\n".join(value for value in (scope_text, text) if value)
    )
    for constraint in tuple(getattr(slot, "source_constraints", ()) or ()):
        if str(getattr(constraint, "kind", "") or "").casefold() != "scope.topic":
            continue
        requested_topic = str(getattr(constraint, "value", "") or "")
        local_topic_key = _binder_compact(local_topic_surface)
        requested_topic_key = _binder_compact(requested_topic)
        requested_terms = _binder_scope_terms(requested_topic)
        matched_terms = tuple(
            term
            for term in requested_terms
            if _binder_compact(term) in local_topic_key
        )
        local_context_proven = bool(
            summary_facet_topic
            and _binder_topic_context_proven(
                slot,
                requested_topic,
                local_topic_surface,
            )
        )
        local_topic_proven = bool(
            requested_topic_key in local_topic_key
            or _binder_topic_overlap(requested_topic, local_topic_surface)
            or (
                requested_terms
                and len(matched_terms)
                >= max(1, (len(requested_terms) + 1) // 2)
            )
            or local_context_proven
        )
        if obligation_kind == "scalar" and requested_topic:
            # This is pre-proof candidate discovery only. Preserve the bounded
            # lexical ranking behavior without pretending the candidate is a
            # grounded answer that already satisfies the query.
            focus_keys = tuple(
                _binder_compact(item)
                for item in extract_query_focus_phrases(requested_topic)
                if _binder_compact(item)
            )
            local_topic_proven = bool(
                focus_keys
                and direct_answer_relevance_score(
                    requested_topic,
                    local_topic_surface,
                    require_all=True,
                ) >= 0.60
                and len(_binder_compact(local_topic_surface))
                >= len(max(focus_keys, key=len)) + 2
            )
        if obligation_kind == "summary_collection":
            # A named explanation topic must survive as a whole. A shared
            # generic word (e.g. "Next Step") cannot transfer ownership
            # from a different collaboration or procedure.
            local_topic_proven = bool(
                requested_topic_key in local_topic_key
                or (requested_terms and len(matched_terms) == len(requested_terms))
            )
        if summary_facet_topic:
            property_anchors = tuple(
                _binder_compact(anchor)
                for anchor in _binder_property_anchors(slot)
                if anchor
            )
            property_cue_local = bool(
                any(
                    anchor
                    and (
                        anchor in local_topic_key
                        or anchor in _binder_compact(text)
                    )
                    for anchor in property_anchors
                )
            )
            exact_topic_local = bool(
                requested_topic_key and requested_topic_key in local_topic_key
            )
            # A single unspaced Thai compound can share a generic suffix with
            # a neighbouring heading (``...การเดินทาง``).  Require its typed
            # property cue locally, then prove the remaining subject/context
            # from the bounded parent collection.
            if (
                requested_topic
                and not exact_topic_local
                and not property_cue_local
                and len(requested_terms) <= 1
                and bool(re.search(r"[\u0e00-\u0e7f]", requested_topic))
                and not local_context_proven
            ):
                return False
            if (
                requested_topic
                and property_cue_local
                and not exact_topic_local
                and not _binder_topic_context_proven(
                    slot,
                    requested_topic,
                    source_scope_text if source_scope_text is not None else "",
                )
            ):
                return False
        if requested_topic and not local_topic_proven:
            return False
    if not _binder_locator_proof(slot, text, scope_text):
        return False
    if not _binder_source_scope_proven(
        slot,
        text,
        source_scope_text if source_scope_text is not None else scope_text,
    ):
        return False
    property_anchors = _binder_property_anchors(slot)
    property_name = str(getattr(slot, "property", "") or "").casefold()
    generic_scalar = bool(
        obligation_kind == "scalar"
        and property_name in {"answer", "extract", "summary", "comparison"}
    )
    markdown_heading = bool(
        re.fullmatch(r"\s*#{1,6}\s+\S.*", str(text or ""))
    )
    text_is_structural_heading = bool(
        extract_heading_locators(text) or markdown_heading
    )
    if (
        generic_scalar
        and text_is_structural_heading
        and (
            markdown_heading
            or not _binder_summary_content_unit(slot, text, scope_text)
        )
    ):
        # A matching section title owns the following bounded body; it is not
        # itself the value of an ordinary scalar question.
        return False
    if obligation_kind in {"bounded_summary", "summary_collection", "summary_facet"}:
        if not _binder_summary_content_unit(slot, text, scope_text):
            return False
    if (
        property_name in {"answer", "extract", "summary"}
        and re.search(
            r"\b(?:explain|describe)\b|อธิบาย|ขยายความ",
            " ".join(
                str(value or "")
                for value in (
                    getattr(slot, "request_text", ""),
                    getattr(slot, "retrieval_query", ""),
                )
            ),
            re.IGNORECASE,
        )
        and not _binder_summary_content_unit(slot, text, scope_text)
    ):
        return False
    if _binder_label_only_surface(slot, text):
        return False
    retention_like = property_name in {
        "retention_period",
        "archival_period",
        "month_count",
    }
    if property_name in {"item", "identifier", "code", "record_id"} and any(
        str(getattr(invariant, "kind", "") or "").casefold() == "value_type"
        and str(getattr(invariant, "value", "") or "").casefold() == "identifier"
        for invariant in tuple(getattr(slot, "invariants", ()) or ())
    ):
        # Words such as ``incident identifier`` are not an identifier value.
        # Record/item obligations require a concrete source identifier or an
        # explicit labeled value before a child can own the slot.
        if not extract_normalized_identifiers(text) and not (
            structured_field_label
            and _record_id_from_label(structured_field_label)
            and re.search(
                r"(?<![A-Za-z0-9])[A-Za-z]{1,16}(?:[-_ ]?\d{1,8})(?![A-Za-z0-9])",
                normalize_known_ocr_artifacts(text),
            )
        ):
            return False
    if obligation_kind in {
        "comparison_operand_property",
        "comparison_operand_description",
    } or property_name in {
        "service_target",
        "service target",
        "service targets",
        "escalation_channel",
        "escalation channel",
        "escalation channels",
        "queue",
        "target",
    }:
        # A label-only child such as ``Beacon escalation channel is`` is not
        # an evidence value. It must be paired with the captured value cell
        # or line before it can establish a source-owned claim.
        stripped = " ".join(str(text or "").split()).strip()
        if re.search(r"(?:\bis\b|\bare\b|=|:)\s*$", stripped, re.IGNORECASE):
            return False
        compact_text = _binder_compact(stripped)
        if compact_text in {
            _binder_compact(str(getattr(slot, "subject", "") or "")),
            *(_binder_compact(anchor) for anchor in property_anchors),
        }:
            return False
    # A structural heading is source-owned by its marker/heading position,
    # not by a literal ``heading`` label.  The locator layer (or the active
    # line-oriented heading detector) is the authority for this case.
    structural_heading_proven = property_name in {"heading", "section_identity"} and bool(
        extract_heading_locators(text) or extract_heading_locators(scope_text)
    )
    structural_locator_content_proven = bool(
        obligation_kind == "structural_locator"
        and tuple(getattr(slot, "locator_constraints", ()) or ())
        and (bool(
            extract_heading_locators(str(text or "").splitlines()[0])
            and _binder_summary_content_unit(slot, str(text or "").splitlines()[0])
        ) or any(
            re.match(
                r"^\s*(?:[-*•]\s*)?(?:(?:ข้อ|rule|item)\s*)?"
                r"\(?\d+[.)]?\s*\S+",
                line,
                re.IGNORECASE,
            )
            or (
                len(_binder_compact(line)) >= 20
                and re.search(
                    r"\b(?:is|are|must|shall|means?|applies?|requires?)\b|"
                    r"คือ|หมายถึง|ต้อง|ให้|บังคับ|กำหนด|ใช้|เรียกว่า",
                    line,
                    re.IGNORECASE,
                )
            )
            for line in str(text or "").splitlines()[1:]
            if line.strip()
        ))
    )
    bounded = str(getattr(slot, "obligation_kind", "") or "").casefold() in {
        "bounded_summary",
        "summary_collection",
    }
    scope_key = _binder_compact(scope_text)
    structured_field_proven = bool(
        structured_field_label
        and _binder_compact(structured_field_label) in span_key
    )
    active_structural_heading = next(
        (
            line
            for line in str(scope_text or "").splitlines()
            if extract_heading_locators(line)
            or re.fullmatch(r"\s*#{1,6}\s+\S.*", line)
        ),
        "",
    )
    anchor_proven = (
        structured_field_proven
        or structural_heading_proven
        or structural_locator_content_proven
        or any(
        anchor and anchor in span_key for anchor in property_anchors
    )
        or bool(
        scope_key
        and any(anchor and anchor in scope_key for anchor in property_anchors)
        and (
            bool(getattr(slot, "subject", "") or getattr(slot, "entity_key", ""))
            or bool(getattr(slot, "locator_constraints", ()) or ())
            or bool(
                generic_scalar
                and not text_is_structural_heading
                and active_structural_heading
                and any(
                    anchor
                    and anchor in _binder_compact(active_structural_heading)
                    for anchor in property_anchors
                )
            )
        )
    )
    )
    if (
        not anchor_proven
        and obligation_kind == "comparison_operand_description"
    ):
        requested_operand = str(
            getattr(slot, "subject", "")
            or getattr(slot, "entity_key", "")
            or ""
        ).strip()
        # Operand ownership must be present in the exact candidate unit.
        # Broad structural scope can contain both sides of a comparison and
        # must never make one child's value satisfy the other operand.
        operand_scope = text
        direct_operand_proven = bool(
            requested_operand
            and _binder_operand_identity_proven(requested_operand, operand_scope)
        )
        anchor_proven = bool(
            requested_operand
            and (
                direct_operand_proven
                or _binder_source_identity_proven(
                    requested_operand,
                    operand_scope,
                )
            )
            and _binder_operand_description_content_unit(slot, text)
        )
    if (
        not anchor_proven
        and obligation_kind == "summary_facet"
        and _binder_summary_content_unit(slot, text, scope_text)
    ):
        # A summary facet can be an opaque user-labelled topic (for example a
        # Thai policy facet) with no reusable field label in the source.  The
        # local topic/section boundary above is the ownership proof; the
        # substantive source-unit check prevents a title or bare heading from
        # becoming the facet value.
        anchor_proven = True
    source_identity_text = " ".join(
        value for value in (scope_text, text) if value
    )
    if not anchor_proven and property_name in {"policy", "revision"}:
        # A policy revision is often identified by a labelled source ID while
        # the word ``revision`` appears only in the enclosing heading.  The
        # ID is authoritative only when the same bounded source unit proves
        # the requested temporal record condition; otherwise an arbitrary
        # identifier must not be promoted to a policy answer.
        temporal_conditions = tuple(
            str(getattr(constraint, "value", "") or "")
            for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
            if str(getattr(constraint, "kind", "") or "").casefold()
            == "condition.record_temporal"
        )
        policy_id_line = bool(
            re.search(
                r"\b(?:policy|revision|version)\s*(?:id|identifier|number)\b",
                text,
                re.IGNORECASE,
            )
            and extract_normalized_identifiers(text)
        )
        anchor_proven = policy_id_line and any(
            _binder_temporal_condition_proven(expected, source_identity_text)
            for expected in temporal_conditions
        )
    if not anchor_proven and property_name in {
        "time",
        "duration",
        "delivery_window",
        "response_time",
        "service_target",
        "retention_period",
        "archival_period",
        "month_count",
    }:
        # Some source units carry the complete temporal value but not the
        # field label (for example, ``within 30 minutes`` or ``24 months``).
        # Treat the typed temporal shape as an anchor only after the normal
        # value-type validator proves the unit and cardinality shape.
        anchor_proven = bool(
            _BINDER_TEMPORAL_VALUE_RE.search(text)
            or re.search(
                r"\b\d+(?:[.,]\d+)?\s*"
                r"(?:minutes?|hours?|days?|weeks?|months?|years?)\b|"
                r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*(?:am|pm)\b|"
                r"\d+\s*(?:โมง|นาฬิกา|นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)",
                text,
                re.IGNORECASE,
            )
        )
        if retention_like and not re.search(
            r"\b(?:retention|retained|retain|record|records|archive|archival|"
            r"keep|kept|preservation)\b|ระยะเวลาเก็บ|เก็บรักษา|รักษาไว้",
            " ".join(value for value in (scope_text, text) if value),
            re.IGNORECASE,
        ):
            # A bare duration such as ``7 business days`` is not a retention
            # period merely because the query asks for one.  Keep the
            # property anchor or an explicit retention/record association in
            # the bounded source unit.
            anchor_proven = False
    if (
        not anchor_proven
        and property_name in {"answer", "extract", "summary", "comparison"}
        and obligation_kind not in {"bounded_summary", "summary_collection"}
        and any(
            str(getattr(constraint, "kind", "") or "").casefold()
            == "scope.topic"
            for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
        )
    ):
        # Property-less natural-language scalars (especially Thai) may have
        # no reusable field label in the source.  A typed value in the
        # already topic-bounded source unit is still an explicit proof; it is
        # not a relevance-only fallback because the local topic gate above
        # has already run.
        anchor_proven = source_surface_matches_value_types(
            slot,
            text,
            scope_text,
        )
    if bounded and not allow_collection_unit:
        structural_marker = bool(
            re.match(
                r"^(?:[-*•]\s+|\d+[.)]\s+|"
                r"(?:rule|rules|item|items|step|steps)\s+"
                r"(?:\d+|one|two|three|four|five)\b|"
                r"(?:ข้อ|รายการ|ประเด็น)\s*\d+\s*[:.)-]?)",
                text.strip(),
                re.IGNORECASE,
            )
        )
        if not anchor_proven and not structural_marker:
            return False
    elif not bounded:
        if not anchor_proven:
            return False
        # Structural identity is proven by the validated heading/locator
        # surface itself.  It has no scalar value type to match; applying the
        # value validator here silently discarded real headings before the
        # canonical draft could pair them with the requested value slot.
        if (
            property_name not in {"heading", "section_identity"}
            and not source_surface_matches_value_types(slot, text, scope_text)
        ):
            return False

    # ``month_count`` is a unit-specific obligation. The generic ``count``
    # validator intentionally accepts bare numeric values for other fields,
    # but it must not certify a nearby review-day count (for example ``12
    # business days``) as a retention month count.
    if property_name == "month_count" and not re.search(
        r"\b(?:months?|mo\.?|m)\b|เดือน",
        text,
        re.IGNORECASE,
    ):
        return False

    subject = str(getattr(slot, "subject", "") or "").strip()
    entity_key = str(getattr(slot, "entity_key", "") or "").strip()
    descriptive_clause = (
        obligation_kind == "coordinated_clause"
        and subject
        and not extract_normalized_identifiers(subject)
        and not re.search(r"\b[A-Z][A-Za-z0-9_-]*\b", subject)
        and bool(property_anchors)
    )
    # The query-side subject is an expected identity, not source evidence.
    # Only the bounded source unit plus its validated enclosing scope may
    # prove ownership; otherwise the binder would certify a value line merely
    # because the requested subject was copied into the slot metadata.
    source_identity_text = " ".join(
        value for value in (scope_text, text) if value
    )
    source_identity_key = _binder_compact(source_identity_text)
    expected_identity_text = " ".join(
        value for value in (subject, entity_key) if value
    )
    identity_ids = extract_normalized_identifiers(expected_identity_text)
    if identity_ids and not identity_ids.issubset(
        extract_normalized_identifiers(source_identity_text)
    ):
        return False
    if (
        subject
        and not identity_ids
        and _binder_compact(subject) not in source_identity_key
        and not (
            obligation_kind == "comparison_operand_description"
            and _binder_operand_identity_proven(subject, text)
        )
    ):
        # Cross-language/source-surface labels may expose only a stable
        # distinctive operand token (for example query ``เวลาตอบรับ Alert``
        # against source ``Alert acknowledgement``). Full-string equality is
        # not ownership authority, but a token-level bridge is safe only when
        # the shared token is present in the validated source unit itself,
        # not merely somewhere in the surrounding parent window.
        subject_tokens = _binder_entity_tokens(subject)
        source_tokens = _binder_entity_tokens(text)
        if not subject_tokens or not (subject_tokens & source_tokens):
            # In a coordinated natural-language question a phrase such as
            # ``daily travel`` can qualify the requested property without
            # being repeated in the source value line.  It is not an entity
            # identity when it has no identifier and no proper-name surface;
            # the property anchor, typed value, and bounded acquisition unit
            # remain the proof.  Named records/operands still fail closed.
            if not descriptive_clause and not _binder_source_identity_proven(
                subject,
                source_scope_text if source_scope_text is not None else "",
            ):
                return False

    for invariant in tuple(getattr(slot, "invariants", ()) or ()):
        if not getattr(invariant, "required", True):
            continue
        if str(getattr(invariant, "kind", "") or "").casefold() == "value_type":
            continue
        expected = str(getattr(invariant, "value", "") or "").strip()
        expected_key = _binder_compact(expected)
        if not expected_key or expected.casefold().startswith("requested_"):
            continue
        invariant_kind = str(
            getattr(invariant, "kind", "") or ""
        ).casefold()
        invariant_source_text = source_identity_text
        if invariant_kind in {"qualifier", "organization", "role_type"}:
            invariant_source_text = " ".join(
                value
                for value in (invariant_scope_text, source_identity_text)
                if value
            )
        if invariant_kind == "exclusion":
            # Exclusions constrain the answer projection; they are not
            # required to occur verbatim in the source unit.  The selected
            # field/record renderer is responsible for omitting excluded
            # material while preserving the requested fact.
            continue
        if invariant_kind == "duration_unit":
            unit_surfaces = tuple(
                value
                for value in (expected, *tuple(getattr(invariant, "aliases", ()) or ()))
                if value
            )
            numeric_unit = any(
                re.search(
                    rf"(?:[0-9๐-๙]+(?:[.,][0-9๐-๙]+)?\s*{re.escape(unit)}|"
                    rf"{re.escape(unit)}\s*[0-9๐-๙]+(?:[.,][0-9๐-๙]+)?)",
                    invariant_source_text,
                    re.IGNORECASE,
                )
                for unit in unit_surfaces
            )
            if not numeric_unit:
                return False
            continue
        invariant_source_key = _binder_compact(invariant_source_text)
        expected_ids = extract_normalized_identifiers(expected)
        if expected_ids and expected_ids.issubset(
            extract_normalized_identifiers(invariant_source_text)
        ):
            # An entity invariant may contain a human label plus an explicit
            # identifier (``card WH-204``).  The identifier is the stronger
            # ownership proof; requiring the full label to be contiguous in a
            # source form such as ``Card ID: WH-204`` would reject valid rows.
            continue
        if invariant_kind == "condition" and _binder_temporal_condition_proven(
            expected,
            invariant_source_text,
        ):
            continue
        if invariant_kind == "entity" and descriptive_clause:
            # The phrase is a descriptive clause qualifier, not a source
            # identity.  The property/value proof above remains mandatory;
            # proper-name and identifier subjects never take this path.
            continue
        if (
            invariant_kind == "entity"
            and obligation_kind == "comparison_operand_description"
            and _binder_operand_identity_proven(expected, text)
        ):
            # Open comparisons often phrase the operand as a nominal query
            # ("clearing a cash advance") while the bounded source states
            # the same owner as a predicate ("the recipient must clear...").
            # The conservative local-topic proof preserves ownership without
            # requiring lexical equality or borrowing parent-wide context.
            continue
        aliases = tuple(getattr(invariant, "aliases", ()) or ())
        if not any(
            key and key in invariant_source_key
            for key in (expected_key, *(_binder_compact(alias) for alias in aliases))
        ):
            return False
    return True


def _parent_line_units(
    parent: RetrievedParentChunk,
) -> tuple[tuple[str, int, int, str], ...]:
    units: list[tuple[str, int, int, str]] = []
    structural_scope = ""
    for match in re.finditer(r"[^\r\n]+", parent.text or ""):
        raw_line = match.group(0)
        text = raw_line.strip()
        if not text:
            continue
        if re.match(r"^(?:page|หน้า)\s*\d+\b", text, re.IGNORECASE):
            # A page boundary closes the previous structural scope. Carrying
            # the preceding heading across pages can make a value in section
            # 2 appear to belong to section 1 during locator validation.
            structural_scope = ""
        start = match.start() + len(raw_line) - len(raw_line.lstrip())
        end = start + len(text)
        if (
            extract_heading_locators(text)
            or re.fullmatch(r"\s*#{1,6}\s+\S.*", text)
        ):
            structural_scope = text
        units.append((text, start, end, structural_scope))
    return tuple(units)


def _parent_collection_scope(parent: RetrievedParentChunk) -> str:
    """Return bounded document/collection labels enclosing source rows.

    Source-scope constraints such as ``the regional service table`` may name
    a later table/section inside one parent chunk.  Preserve only short
    heading-like labels as scope metadata; never pass the whole parent as
    ownership proof.
    """

    values: list[str] = []
    if parent.document_name:
        values.append(str(parent.document_name))
    for raw in (parent.text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if len(values) < 5:
            values.append(line)
            continue
        if (
            extract_heading_locators(line)
            or re.search(
                r"\b(?:table|matrix|register|registry|notice|handbook|policy|"
                r"standard|bulletin|form|records?)\b",
                line,
                re.IGNORECASE,
            )
            or (
                len(line) <= 80
                and line == line.upper()
                and len(re.findall(r"[A-Z][A-Z0-9_-]*", line)) >= 2
            )
        ):
            values.append(line)
        if len(values) >= 16:
            break
    return "\n".join(dict.fromkeys(values))


def _parent_identity_scope(
    slot: Any,
    units: Sequence[tuple[str, int, int, str]],
    line_start: int,
) -> str | None:
    subject = str(
        getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
    ).strip()
    subject_key = _binder_compact(subject)
    candidates: list[str] = []
    latest_expected = -1
    for index, (raw, _start, end, _structural_scope) in enumerate(units):
        if end > line_start:
            break
        if (
            subject_key
            and subject_key in _binder_compact(raw)
            and ":" not in raw
            and not _binder_property_anchors(slot)
            or (
                subject_key
                and subject_key in _binder_compact(raw)
                and not any(
                    anchor and anchor in _binder_compact(raw)
                    for anchor in _binder_property_anchors(slot)
                )
            )
        ):
            candidates.append(raw)
            latest_expected = index

    if not subject_key:
        # A form/table field can be source-owned by an explicit record
        # marker that precedes the value line even when the slot has no
        # natural-language subject.  Carry only the latest record marker into
        # the bounded source unit; never use the whole parent as ownership.
        has_explicit_identity = any(
            str(getattr(invariant, "kind", "") or "").casefold()
            in {"identifier", "record_id", "row_id"}
            and bool(getattr(invariant, "required", True))
            for invariant in tuple(getattr(slot, "invariants", ()) or ())
        )
        if not has_explicit_identity:
            return ""
        latest_record_marker = ""
        for raw, _start, end, _structural_scope in units:
            if end > line_start:
                break
            parsed = _record_key_value_line(raw, _start)
            if parsed is not None and _record_id_from_label(parsed[0]):
                latest_record_marker = raw
        return latest_record_marker

    # A later title-like identity without the requested subject creates an
    # ambiguous enclosing scope. Do not carry Atlas ownership across Beacon.
    for index, (raw, _start, end, _structural_scope) in enumerate(units):
        if index <= latest_expected or end > line_start:
            continue
        if (
            ":" not in raw
            and len(raw.split()) <= 14
            and re.search(r"\b[A-Z][A-Za-z0-9_-]*\b", raw)
            # Do not mistake an ordinary evidence sentence (for example
            # ``The target delivery window is ...``) for a later entity
            # heading.  Only short noun-like lines may close the identity
            # scope; predicates and sentence starters remain in the current
            # source unit.
            and not re.search(
                r"\b(?:the|a|an|is|are|was|were|has|have|does|do|for|with|and|to|of|in|on)\b",
                raw,
                re.IGNORECASE,
            )
            and not re.search(r"[.!?]$", raw.strip())
            and subject_key not in _binder_compact(raw)
        ):
            return None

    return candidates[-1] if candidates else ""


def _binding_for_parent_span(
    parent: RetrievedParentChunk,
    slot: Any,
    text: str,
    start: int | None,
    end: int | None,
    *,
    source_unit_id: str,
    binding_kind: str,
    scope_text: str = "",
    row_id: str | None = None,
    record_id: str | None = None,
    entity_key_override: str | None = None,
) -> SlotEvidenceBinding:
    source_identity = _binder_compact(" ".join((scope_text, text)))
    subject = str(
        getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
    ).strip()
    entity_key = (
        entity_key_override
        if entity_key_override is not None
        else subject
        if subject and _binder_compact(subject) in source_identity
        else None
    )
    return SlotEvidenceBinding(
        slot_id=slot.slot_id,
        evidence_id=parent.id,
        source_unit_id=source_unit_id,
        parent_id=parent.id,
        raw_surface=text,
        document_id=parent.document_id,
        page_start=parent.page_start,
        page_end=parent.page_end,
        start_offset=start,
        end_offset=end,
        row_id=row_id,
        record_id=record_id,
        entity_key=entity_key,
        binding_kind=binding_kind,
        structural_scope_surface=scope_text or None,
    )


def _binding_expected_count(slot: Any) -> int | None:
    value = str(getattr(slot, "expected_cardinality", "") or "")
    match = re.fullmatch(r"exact:(\d+)", value.casefold())
    return int(match.group(1)) if match else None


def _binding_value_key(binding: SlotEvidenceBinding) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    return (
        tuple(sorted(re.findall(r"\d+(?:[./-]\d+)*", binding.effective_surface))),
        tuple(sorted(extract_normalized_identifiers(binding.effective_surface))),
        _binder_compact(binding.effective_surface),
    )


def _record_field_label_matches(slot: Any, label: str) -> bool:
    label_key = _binder_compact(label)
    if not label_key:
        return False
    property_name = str(getattr(slot, "property", "") or "").casefold()
    if property_name in {"item", "identifier", "record_id", "code"} and _record_id_from_label(label):
        return True
    return any(
        anchor and (anchor == label_key or anchor in label_key or label_key in anchor)
        for anchor in _binder_property_anchors(slot)
    )


def _slot_requests_aggregate_value(slot: Any) -> bool:
    request = " ".join(
        str(value or "")
        for value in (
            getattr(slot, "request_text", ""),
            getattr(slot, "retrieval_query", ""),
        )
    )
    return bool(
        re.search(
            r"\b(?:total|totals|sum|aggregate|overall)\b|รวม|ยอดรวม|ทั้งหมด",
            request,
            re.IGNORECASE,
        )
    )


def _record_id_from_label(label: str) -> bool:
    label_key = _binder_compact(label)
    return bool(
        label_key
        and (
            label_key in {
                "id",
                "identifier",
                "recordid",
                "formid",
                "itemid",
                "recordidentifier",
                "formidentifier",
            }
            or re.fullmatch(r"(?:record|form|item|row)(?:id|no|number)", label_key)
            or re.search(
                r"รหัส(?:แบบฟอร์ม|รายการ|เอกสาร|ระเบียน)|"
                r"เลข(?:แบบฟอร์ม|รายการ|เอกสาร|ระเบียน)",
                label_key,
                re.IGNORECASE,
            )
        )
    )


def _record_key_value_line(
    line: str,
    line_start: int,
) -> tuple[str, str, int, int] | None:
    match = re.match(r"\s*([^:|=]{1,80}?)\s*[:=]\s*(.*?)\s*$", line)
    if match is None:
        return None
    label = match.group(1).strip()
    value = match.group(2).strip()
    if not label or not value:
        return None
    start = line_start + match.start(2) + (len(match.group(2)) - len(match.group(2).lstrip()))
    return label, value, start, start + len(value)


def _record_key_value_fields(
    line: str,
    line_start: int,
) -> tuple[tuple[str, str, int, int], ...]:
    """Parse independently delimited key/value fields on one source row."""

    if "|" not in line:
        parsed = _record_key_value_line(line, line_start)
        return (parsed,) if parsed is not None else ()
    fields: list[tuple[str, str, int, int]] = []
    cursor = 0
    for segment in line.split("|"):
        parsed = _record_key_value_line(segment, line_start + cursor)
        if parsed is not None:
            fields.append(parsed)
        cursor += len(segment) + 1
    return tuple(fields)


def _source_scope_boundary(text: str) -> bool:
    return bool(
        extract_heading_locators(text)
        or re.fullmatch(r"\s*#{1,6}\s+\S.*", str(text or ""))
        or re.match(r"^(?:page|หน้า)\s*\d+\b", text, re.IGNORECASE)
        or re.match(r"^(?:next\s+steps?\b|action\s+items?\b|ขั้นตอนถัดไป|มติที่ประชุม)", text, re.IGNORECASE)
    )


def _source_context_window(
    units: Sequence[tuple[str, int, int, str]],
    index: int,
) -> str:
    """Return a bounded local source window for split/structured text.

    PDF/OCR extraction often stores a table label and its value on adjacent
    lines, or stores a value under a section heading.  The window is bounded
    by the nearest page/structural boundary so it cannot turn a whole parent
    chunk into ownership proof.
    """

    start = max(0, index - 12)
    end = min(len(units), index + 13)
    for cursor in range(index, start - 1, -1):
        if _source_scope_boundary(units[cursor][0]):
            start = cursor
            break
    for cursor in range(index + 1, end):
        if _source_scope_boundary(units[cursor][0]):
            end = cursor
            break
    return "\n".join(raw for raw, _start, _end, _scope in units[start:end])


def _source_context_for_raw(
    parent: RetrievedParentChunk,
    raw: str,
    *,
    chunk_index: int | None = None,
) -> str:
    """Resolve one captured child to a bounded parent-local source window.

    Child chunks are authoritative acquisition units, but their text often
    contains only a label/value fragment.  The surrounding page or structural
    unit carries the row identity, heading, and condition needed to validate
    the child.  Keep that context bounded and source-derived; never use the
    complete parent as a substitute for ownership.
    """

    units = _parent_line_units(parent)
    if not units:
        return ""
    parent_text = parent.text or ""
    start_hint = parent_text.find(raw) if raw else -1
    if start_hint >= 0:
        for index, (_line, start, end, _scope) in enumerate(units):
            if start <= start_hint < end:
                return _source_context_window(units, index)
            if start_hint < start:
                return _source_context_window(units, max(0, index - 1))

    # A child may span several parent lines, so compact matching is a safe
    # fallback when its exact newline surface differs from the parent.
    raw_key = _binder_compact(raw)
    if raw_key:
        candidates = [
            index
            for index, (line, _start, _end, _scope) in enumerate(units)
            if raw_key in _binder_compact(line)
        ]
        if candidates:
            return _source_context_window(units, candidates[0])

    if chunk_index is not None:
        # Child chunk indexes are extraction order, not parent-line indexes.
        # Use them only as a deterministic nearest-line hint when no surface
        # can be matched, still preserving the bounded window invariant.
        return _source_context_window(
            units,
            min(max(int(chunk_index), 0), len(units) - 1),
        )
    return ""


def _vertical_record_layout_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
    units: Sequence[tuple[str, int, int, str]],
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind a row from a line-oriented table with one header per line."""

    if str(getattr(slot, "obligation_kind", "") or "").casefold() != "record_field":
        return ()
    subject = str(
        getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
    ).strip()
    if not subject:
        return ()
    property_anchors = set(_binder_property_anchors(slot))
    constraint_labels = {
        str(getattr(constraint, "kind", "") or "").casefold().split("scope.", 1)[-1]
        for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
        if str(getattr(constraint, "kind", "") or "").casefold().startswith("scope.")
    }
    if not property_anchors or not constraint_labels:
        return ()

    def simple_header(value: str) -> bool:
        compact = _binder_compact(value)
        return bool(
            compact
            and len(value) <= 64
            and ":" not in value
            and "=" not in value
            and "|" not in value
            and not re.match(r"^(?:page|หน้า)\s*\d+\b", value, re.IGNORECASE)
            and not re.search(r"\b(?:table|register|notes?)\b", value, re.IGNORECASE)
        )

    # A line-oriented table can contain several possible ``scope + property``
    # prefixes when the first body value is itself a known field label.  Keep
    # the most structurally plausible candidate instead of returning the
    # first partial prefix; otherwise two slots from one row can acquire
    # different synthetic row identities.
    known_header_anchors = tuple(
        _binder_compact(alias)
        for aliases in _PARENT_BINDER_PROPERTY_ALIASES.values()
        for alias in aliases
        if alias
    )
    best: tuple[tuple[int, int, int], SlotEvidenceBinding] | None = None
    for header_start in range(len(units)):
        for width in range(2, min(6, len(units) - header_start) + 1):
            header_units = units[header_start : header_start + width]
            labels = [raw for raw, _start, _end, _scope in header_units]
            if not all(simple_header(label) for label in labels):
                continue
            property_index = next(
                (
                    index
                    for index, label in enumerate(labels)
                    if any(
                        anchor
                        and (
                            anchor == _binder_compact(label)
                            or anchor in _binder_compact(label)
                            or _binder_compact(label) in anchor
                        )
                        for anchor in property_anchors
                    )
                ),
                None,
            )
            scope_index = next(
                (
                    index
                    for index, label in enumerate(labels)
                    if _binder_compact(label) in constraint_labels
                    or any(
                        _binder_compact(label) == _binder_compact(value)
                        for value in constraint_labels
                    )
                ),
                None,
            )
            if property_index is None or scope_index is None:
                continue

            body: list[tuple[str, int, int, str]] = []
            cursor = header_start + width
            while cursor < len(units):
                raw, start, end, structural_scope = units[cursor]
                if not simple_header(raw):
                    break
                body.append((raw, start, end, structural_scope))
                cursor += 1
            if len(body) < width:
                continue
            complete_count = len(body) - (len(body) % width)
            for row_number, row_start in enumerate(
                range(0, complete_count, width),
                start=1,
            ):
                row = body[row_start : row_start + width]
                if not any(
                    _binder_compact(subject) == _binder_compact(raw)
                    for raw, _start, _end, _scope in row
                ):
                    continue
                value, value_start, value_end, _value_scope = row[property_index]
                header_label = labels[property_index]
                row_text = "\n".join(raw for raw, _start, _end, _scope in row)
                scope_text = "\n".join(
                    (*labels, row_text)
                )
                if not _binder_span_has_explicit_proof(
                    slot,
                    f"{header_label}: {value}\n{scope_text}",
                    scope_text=scope_text,
                    structured_field_label=header_label,
                    source_scope_text="\n".join(
                        value
                        for value in (_parent_collection_scope(parent), scope_text)
                        if value
                    ),
                    invariant_scope_text=_parent_collection_scope(parent),
                ):
                    continue
                row_id = f"{parent.id}:vertical-row:{header_start}:{row_number}"
                binding = _binding_for_parent_span(
                    parent,
                    slot,
                    value,
                    value_start,
                    value_end,
                    source_unit_id=(
                        f"{parent.id}:vertical-row:{header_start}:{row_number}:"
                        f"field:{_binder_compact(header_label)}:{value_start}"
                    ),
                    binding_kind="validated_vertical_table_cell",
                    scope_text=scope_text,
                    row_id=row_id,
                    record_id=subject,
                    entity_key_override=subject,
                )
                recognized_headers = sum(
                    any(
                        anchor
                        and (
                            anchor == _binder_compact(label)
                            or anchor in _binder_compact(label)
                            or _binder_compact(label) in anchor
                        )
                        for anchor in known_header_anchors
                    )
                    for label in labels
                )
                score = (recognized_headers, -width, -header_start)
                if best is None or score > best[0]:
                    best = (score, binding)
    return (best[1],) if best is not None else ()


def _inline_multicolumn_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
    units: Sequence[tuple[str, int, int, str]],
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind complete column labels whose unit is emitted on a later line."""

    property_anchors = _binder_property_anchors(slot)
    subject = str(
        getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
    ).strip()
    if not property_anchors or not subject:
        return ()
    column_re = re.compile(
        r"^(?P<column>left|right)\s+column\s*:\s*(?P<body>.+)$",
        re.IGNORECASE,
    )
    unit_re = re.compile(
        r"^(?:hours?|minutes?|days?|weeks?|months?|years?|\u0e0a\u0e31\u0e48\u0e27\u0e42\u0e21\u0e07|"
        r"\u0e19\u0e32\u0e17\u0e35|\u0e27\u0e31\u0e19|\u0e2a\u0e31\u0e1b\u0e14\u0e32\u0e2b\u0e4c|\u0e40\u0e14\u0e37\u0e2d\u0e19|\u0e1b\u0e35)\.?$",
        re.IGNORECASE,
    )
    labels: list[tuple[int, str, int, int, str, str]] = []
    for index, (raw, start, end, _scope) in enumerate(units):
        if re.match(r"^(?:page|หน้า)\s*\d+\b", raw, re.IGNORECASE):
            continue
        match = column_re.match(raw)
        if match is None:
            continue
        body = match.group("body").strip()
        body_key = _binder_compact(body)
        if not any(anchor and anchor in body_key for anchor in property_anchors):
            continue
        value_match = re.search(r"(?:\bis\b|\bare\b|=)\s*(?P<value>.*)$", body, re.IGNORECASE)
        if value_match is None:
            continue
        value = (value_match.group("value") or "").strip()
        if not value:
            continue
        labels.append((index, raw, start, end, body, value))
    if not labels:
        return ()
    bindings: list[SlotEvidenceBinding] = []
    for label_position, (index, raw, start, end, body, value) in enumerate(labels):
        if not (
            _binder_compact(subject) in _binder_compact(body)
            or _binder_entity_tokens(subject) & _binder_entity_tokens(body)
        ):
            continue
        value_surface = value
        value_end = end
        continuation: tuple[str, int, int] | None = None
        if not re.search(
            r"(?:kg|g|mg|bytes?|kb|mb|gb|tb|minutes?|hours?|days?|weeks?|months?|years?|"
            r"\u0e19\u0e32\u0e17\u0e35|\u0e0a\u0e31\u0e48\u0e27\u0e42\u0e21\u0e07|\u0e27\u0e31\u0e31|\u0e19|\u0e40\u0e14\u0e37\u0e2d\u0e19|\u0e1b\u0e35)\b|%",
            value,
            re.IGNORECASE,
        ):
            # Continuation units are emitted after the complete set of
            # left/right labels. Pair them in source order with values that
            # do not already carry a unit.
            for next_index in range(index + 1, len(units)):
                next_raw, next_start, next_end, _next_scope = units[next_index]
                if re.match(r"^(?:page|หน้า)\s*\d+\b", next_raw, re.IGNORECASE):
                    break
                next_match = column_re.match(next_raw)
                if next_match is not None and any(
                    next_raw == item[1] for item in labels
                ):
                    continue
                if unit_re.fullmatch(next_raw.strip()):
                    continuation = (next_raw.strip(), next_start, next_end)
                    break
                if next_raw and next_index > index + 2:
                    break
            if continuation is not None:
                value_surface = f"{value} {continuation[0]}"
                value_end = continuation[2]
        raw_surface = raw
        if continuation is not None:
            raw_surface = f"{raw}\n{continuation[0]}"
        scope_text = raw_surface
        if not _binder_span_has_explicit_proof(
            slot,
            raw_surface,
            scope_text=scope_text,
            source_scope_text=_parent_collection_scope(parent),
        ):
            continue
        bindings.append(
            _binding_for_parent_span(
                parent,
                slot,
                raw_surface,
                start,
                value_end,
                source_unit_id=(
                    f"{parent.id}:multicolumn-inline:{index}:"
                    f"{_binder_compact(body)}"
                ),
                binding_kind="validated_multicolumn_inline",
                scope_text=scope_text,
                entity_key_override=subject,
            )
        )
    return tuple(bindings)


def _multicolumn_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
    units: Sequence[tuple[str, int, int, str]],
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind values emitted after paired LEFT/RIGHT column labels."""

    inline_bindings = _inline_multicolumn_slot_bindings(parent, slot, units)
    if inline_bindings:
        return inline_bindings
    property_anchors = _binder_property_anchors(slot)
    subject = str(
        getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
    ).strip()
    if not property_anchors or not subject:
        return ()

    column_re = re.compile(
        r"^(?P<column>left|right)\s+column\s*:\s*(?P<body>.+)$",
        re.IGNORECASE,
    )
    pending: list[tuple[int, str, int, int]] = []
    values: list[tuple[int, str, int, int]] = []
    bindings: list[SlotEvidenceBinding] = []

    def flush() -> None:
        if not pending or not values:
            pending.clear()
            values.clear()
            return
        pair_count = min(len(pending), len(values))
        for pair_index in range(pair_count):
            label_index, label, label_start, _label_end = pending[pair_index]
            value_index, value, _value_start, value_end = values[pair_index]
            label_key = _binder_compact(label)
            if subject and not (
                _binder_compact(subject) in label_key
                or _binder_entity_tokens(subject) & _binder_entity_tokens(label)
            ):
                continue
            scope_text = f"{label}\n{value}"
            if not _binder_span_has_explicit_proof(
                slot,
                f"{label}: {value}\n{scope_text}",
                scope_text=scope_text,
                source_scope_text=_parent_collection_scope(parent),
            ):
                continue
            bindings.append(
                _binding_for_parent_span(
                    parent,
                    slot,
                    value,
                    label_start,
                    value_end,
                    source_unit_id=(
                        f"{parent.id}:multicolumn:{label_index}:{value_index}:"
                        f"{_binder_compact(label)}"
                    ),
                    binding_kind="validated_multicolumn_unit",
                    scope_text=scope_text,
                    entity_key_override=subject,
                )
            )
        pending.clear()
        values.clear()

    for index, (raw, start, end, _structural_scope) in enumerate(units):
        if re.match(r"^(?:page|หน้า)\s*\d+\b", raw, re.IGNORECASE):
            flush()
            continue
        match = column_re.match(raw)
        if match is not None:
            body = match.group("body").strip()
            body_key = _binder_compact(body)
            if not any(anchor and anchor in body_key for anchor in property_anchors):
                continue
            # A complete value on the label line is handled by parent-span
            # expansion.  Only retain a label that is actually awaiting a
            # separate source value.
            if not re.search(r"(?:\bis\b|\bare\b|=|:)\s*$", body, re.IGNORECASE):
                continue
            pending.append((index, body, start, end))
            continue
        if pending:
            if re.match(r"^(?:page|หน้า)\s*\d+\b", raw, re.IGNORECASE):
                flush()
                continue
            if column_re.match(raw) is None:
                values.append((index, raw, start, end))

    flush()
    if not bindings:
        return ()
    return tuple(bindings)


def _comparison_section_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind a comparison operand to its bounded structural section.

    A comparison such as ``native`` versus ``scanned`` can be represented by
    a heading/page pair while the matched child contains only a generic page
    label.  Bind the complete local section once, stopping at the next page
    or numbered heading, so the operand identity and all source-owned facts
    stay together without certifying the rest of the parent chunk.
    """

    if str(getattr(slot, "obligation_kind", "") or "").casefold() not in {
        "comparison_operand_property",
        "comparison_operand_description",
    }:
        return ()
    if str(getattr(slot, "property", "") or "").casefold() not in {
        "comparison",
        "operand_description",
    }:
        return ()
    subject = str(
        getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
    ).strip()
    subject_key = _binder_compact(subject)
    if not subject_key:
        return ()
    units = _parent_line_units(parent)
    if not units:
        return ()

    def is_page(line: str) -> bool:
        return bool(re.match(r"^(?:page|หน้า)\s*\d+\b", line, re.IGNORECASE))

    def is_numbered_heading(line: str) -> bool:
        return bool(
            re.match(r"^\s*\d+(?:\.\d+)*[.)]?\s+\S+", line)
            and not re.search(r"[.!?]$", line.strip())
        )

    heading_indices = [
        index
        for index, (line, _start, _end, _scope) in enumerate(units)
        if subject_key in _binder_compact(line)
        and (
            extract_heading_locators(line)
            or re.search(r"\b(?:page|column|section)\b|หน้าข้อความ|หน้าสแกน", line, re.IGNORECASE)
        )
    ]
    if not heading_indices:
        return ()

    candidates: list[tuple[tuple[int, int], SlotEvidenceBinding]] = []
    for heading_index in heading_indices:
        heading_line, heading_start, _heading_end, _heading_scope = units[heading_index]
        start_index = heading_index
        for index in range(heading_index - 1, -1, -1):
            if is_page(units[index][0]):
                start_index = index
                break
            if is_numbered_heading(units[index][0]):
                break
        end_index = len(units)
        for index in range(heading_index + 1, len(units)):
            if is_page(units[index][0]) or (
                index != heading_index
                and is_numbered_heading(units[index][0])
            ):
                end_index = index
                break
        section_units = units[start_index:end_index]
        section_text = "\n".join(unit[0] for unit in section_units).strip()
        if not section_text:
            continue
        if not _binder_span_has_explicit_proof(
            slot,
            section_text,
            scope_text=heading_line,
            source_scope_text=section_text,
            invariant_scope_text=section_text,
        ):
            continue
        start = section_units[0][1]
        end = section_units[-1][2]
        preference = (
            0
            if re.search(r"\bpage\b|หน้าข้อความ|หน้าสแกน", heading_line, re.IGNORECASE)
            else 1,
            heading_index,
        )
        candidates.append(
            (
                preference,
                _binding_for_parent_span(
                    parent,
                    slot,
                    section_text,
                    start,
                    end,
                    source_unit_id=(
                        f"{parent.id}:comparison-section:{subject_key}:"
                        f"{heading_index}"
                    ),
                    binding_kind="validated_comparison_section",
                    scope_text=section_text,
                    row_id=(
                        f"{parent.id}:comparison-section:{subject_key}:"
                        f"{heading_index}"
                    ),
                    entity_key_override=subject,
                ),
            )
        )
    if not candidates:
        return ()
    # Multiple headings may mention the same operand (for example a primary
    # page and a later approval subsection). Prefer the explicit page section
    # and keep one bounded source unit for a scalar comparison operand.
    candidates.sort(key=lambda item: item[0])
    return (candidates[0][1],)


def _column_relation_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind an entity-to-column relation and its corresponding value."""

    if str(getattr(slot, "obligation_kind", "") or "").casefold() != "column_relation":
        return ()
    property_name = str(getattr(slot, "property", "") or "").casefold()
    if property_name not in {"column", "escalation_channel"}:
        return ()
    subject = str(
        getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
    ).strip()
    if not subject:
        return ()
    units = _parent_line_units(parent)
    column_re = re.compile(
        r"^(?P<column>left|right)\s+column\s*:\s*(?P<body>.+)$",
        re.IGNORECASE,
    )
    relation_lines: list[tuple[int, str, int, int, str]] = []
    for index, (raw, start, end, _scope) in enumerate(units):
        match = column_re.match(raw)
        if match is None:
            continue
        body = match.group("body").strip()
        if _binder_compact(subject) in _binder_compact(body) or (
            _binder_entity_tokens(subject) & _binder_entity_tokens(body)
        ):
            relation_lines.append((index, raw, start, end, match.group("column").upper()))
    if not relation_lines:
        return ()
    relation_index, relation_raw, relation_start, relation_end, relation_column = relation_lines[0]

    if property_name == "column":
        if not _binder_span_has_explicit_proof(
            slot,
            relation_raw,
            scope_text=relation_raw,
            source_scope_text=_parent_collection_scope(parent),
        ):
            return ()
        return (
            _binding_for_parent_span(
                parent,
                slot,
                relation_raw,
                relation_start,
                relation_end,
                source_unit_id=(
                    f"{parent.id}:column-relation:{_binder_compact(subject)}:"
                    f"{relation_index}"
                ),
                binding_kind="validated_column_relation",
                scope_text=relation_raw,
                entity_key_override=subject,
            ),
        )

    property_anchors = _binder_property_anchors(slot)
    labels: list[tuple[int, str, int, int, str]] = []
    for index, (raw, start, end, _scope) in enumerate(units):
        match = column_re.match(raw)
        if match is None:
            continue
        if index < relation_index:
            continue
        body = match.group("body").strip()
        if any(anchor and anchor in _binder_compact(body) for anchor in property_anchors):
            labels.append((index, raw, start, end, match.group("column").upper()))
    target_labels = [item for item in labels if item[4] == relation_column]
    if not target_labels:
        return ()
    target_index, target_raw, target_start, _target_end, _target_column = target_labels[0]
    # Values for paired columns are emitted after both labels. Keep the
    # source-order pairing and stop at the next page boundary.
    last_label_index = max(item[0] for item in labels)
    value_units: list[tuple[str, int, int]] = []
    for index in range(last_label_index + 1, len(units)):
        raw, start, end, _scope = units[index]
        if re.match(r"^(?:page|หน้า)\s*\d+\b", raw, re.IGNORECASE):
            break
        if column_re.match(raw) is not None:
            continue
        if raw.strip():
            value_units.append((raw, start, end))
    column_index = 0 if relation_column == "LEFT" else 1
    if len(value_units) <= column_index:
        return ()
    value_raw, _value_start, value_end = value_units[column_index]
    raw_surface = (parent.text or "")[target_start:value_end].strip()
    if not raw_surface:
        return ()
    scope_text = "\n".join((relation_raw, raw_surface))
    if not _binder_span_has_explicit_proof(
        slot,
        raw_surface,
        scope_text=scope_text,
        source_scope_text=_parent_collection_scope(parent),
    ):
        return ()
    return (
        _binding_for_parent_span(
            parent,
            slot,
            raw_surface,
            target_start,
            value_end,
            source_unit_id=(
                f"{parent.id}:column-value:{_binder_compact(subject)}:"
                f"{target_index}:{column_index}"
            ),
            binding_kind="validated_column_value",
            scope_text=scope_text,
            entity_key_override=subject,
        ),
    )


_VERTICAL_TABLE_ROW_HEADER_KEYS = frozenset(
    {
        "metric",
        "item",
        "name",
        "record",
        "recordid",
        "id",
        "identifier",
        "entity",
        "field",
        "control",
        "service",
        "policy",
        "รายการ",
        "ชื่อ",
        "รหัส",
        "ตัวชี้วัด",
    }
)


def _vertical_table_property_cell_index(
    units: Sequence[tuple[str, int, int, str]],
    row_index: int,
    slot: Any,
) -> tuple[bool, int | None]:
    """Resolve one field cell from a captured header/row column layout.

    A named scalar such as ``Storage`` is a row label only when an earlier
    source-owned header block establishes both the row-key column and the
    requested property column.  Returning ``schema_found=True`` with the
    exact cell index prevents the generic adjacency fallback from borrowing a
    typed value from a different column.
    """

    anchors = set(_binder_property_anchors(slot))
    if not anchors or row_index < 2:
        return False, None
    matches: list[int] = []
    for width in range(2, 5):
        for header_start in range(0, row_index - width + 1):
            first_row_index = header_start + width
            if row_index < first_row_index or (row_index - first_row_index) % width:
                continue
            header_keys = [
                _binder_compact(units[index][0])
                for index in range(header_start, first_row_index)
            ]
            if not header_keys or header_keys[0] not in _VERTICAL_TABLE_ROW_HEADER_KEYS:
                continue
            property_positions = [
                index
                for index, key in enumerate(header_keys)
                if any(anchor and (key == anchor or anchor in key) for anchor in anchors)
            ]
            if len(property_positions) != 1:
                continue
            cell_index = row_index + property_positions[0]
            if cell_index >= len(units):
                continue
            matches.append(cell_index)
    unique = tuple(dict.fromkeys(matches))
    if len(unique) != 1:
        return bool(unique), None
    return True, unique[0]


def _vertical_layout_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind split labels/values from captured source-unit line layouts.

    This is deliberately source-driven.  It does not infer values from the
    answer or from expected facts; it pairs only adjacent captured lines and
    validates the resulting bounded unit with the normal ownership/invariant
    predicate.
    """

    units = _parent_line_units(parent)
    if not units:
        return ()
    vertical_record_binding = _vertical_record_layout_slot_bindings(parent, slot, units)
    if vertical_record_binding:
        return vertical_record_binding
    multicolumn_bindings = _multicolumn_slot_bindings(parent, slot, units)
    if multicolumn_bindings:
        return multicolumn_bindings
    property_name = str(getattr(slot, "property", "") or "").casefold()
    has_required_value_type = any(
        str(getattr(invariant, "kind", "") or "").casefold() == "value_type"
        and bool(getattr(invariant, "required", True))
        for invariant in tuple(getattr(slot, "invariants", ()) or ())
    )
    has_required_boolean_type = any(
        str(getattr(invariant, "kind", "") or "").casefold() == "value_type"
        and str(getattr(invariant, "value", "") or "").casefold() == "boolean"
        and bool(getattr(invariant, "required", True))
        for invariant in tuple(getattr(slot, "invariants", ()) or ())
    )
    direct_properties = {
        "policy",
        "revision",
        "archival_period",
        "retention_period",
        "month_count",
        "duration",
        "effective_date",
        "heading",
        "section_identity",
        "page",
    }
    candidates: list[tuple[int, SlotEvidenceBinding]] = []

    # Prefer a complete, already bounded source line over layout pairing.
    # Pairing is needed for genuinely vertical extraction (``Storage`` then
    # ``50 GB``), but must not create a competing synthetic representation for
    # an ordinary ``Delivery window: 4 days`` or complete sentence.
    topic_line_local = bool(
        str(getattr(slot, "obligation_kind", "") or "").casefold()
        == "structural_requirement"
        and not getattr(slot, "subject", None)
        and not getattr(slot, "entity_key", None)
        and any(
            str(getattr(constraint, "kind", "") or "").casefold()
            == "scope.topic"
            for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
        )
    )

    for index, (raw, start, end, structural_scope) in enumerate(units):
        local_scope = raw if topic_line_local else _source_context_window(units, index)
        scope_text = "\n".join(
            value for value in (structural_scope, local_scope) if value
        )
        # A value line can inherit a heading in its structural scope, but it
        # is not itself the requested structural identity.  Do not let that
        # inherited marker trigger the complete-line fast path and suppress
        # the actual heading candidate below.
        if (
            property_name in {"heading", "section_identity"}
            and not extract_heading_locators(raw)
        ):
            continue
        raw_key = _binder_compact(raw)
        has_property_anchor = any(
            anchor and anchor in raw_key
            for anchor in _binder_property_anchors(slot)
        )
        subject = str(
            getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
        ).strip()
        subject_in_raw = bool(
            subject
            and (
                _binder_compact(subject) in raw_key
                or _binder_entity_tokens(subject) & _binder_entity_tokens(raw)
            )
        )
        if subject and not subject_in_raw:
            # A complete property line may still be owned by a preceding
            # heading; parent-span expansion handles that bounded identity.
            # The layout path must not treat the surrounding page as the
            # entity row and prematurely suppress the source-owned pair.
            continue
        if not (
            ":" in raw
            or "=" in raw
            or (has_property_anchor and source_surface_matches_value_types(slot, raw, ""))
        ):
            continue
        if _binder_span_has_explicit_proof(
            slot,
            raw,
            scope_text=scope_text,
            source_scope_text=_parent_collection_scope(parent),
        ):
            return ()

    def add_candidate(
        *,
        index: int,
        raw_surface: str,
        start: int,
        end: int,
        source_unit_id: str,
        scope_text: str,
    ) -> None:
        subject = str(
            getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
        ).strip()
        if subject and not extract_normalized_identifiers(subject):
            subject_key = _binder_compact(subject)
            subject_tokens = _binder_entity_tokens(subject)
            raw_key = _binder_compact(raw_surface)
            raw_tokens = _binder_entity_tokens(raw_surface)
            direct_subject = bool(
                subject_key in raw_key or (subject_tokens & raw_tokens)
            )
            collection_subject = _binder_source_identity_proven(
                subject,
                _parent_collection_scope(parent),
            )
            if not direct_subject and not collection_subject:
                # A local scope may contain several neighboring rows. A
                # value is owned by the row/label that names the subject, not
                # by another row merely present in that bounded page window.
                # A validated document title is also an authoritative owner
                # for a named explanation whose value lines omit the title.
                return
        if not raw_surface.strip() or not _binder_span_has_explicit_proof(
            slot,
            raw_surface,
            scope_text=scope_text,
            # Typed control/document scopes may be visible only in the
            # bounded structural unit.  The parent collection label remains
            # useful metadata, but cannot replace that local source scope.
            source_scope_text="\n".join(
                value
                for value in (_parent_collection_scope(parent), scope_text)
                if value
            ),
        ):
            return
        candidates.append(
            (
                index,
                _binding_for_parent_span(
                    parent,
                    slot,
                    raw_surface,
                    start,
                    end,
                    source_unit_id=source_unit_id,
                    binding_kind="validated_source_unit_layout",
                    scope_text=scope_text,
                ),
            )
        )

    for index, (raw, start, end, structural_scope) in enumerate(units):
        local_scope = raw if topic_line_local else _source_context_window(units, index)
        scope_text = "\n".join(
            value
            for value in (structural_scope, local_scope)
            if value
        )
        raw_key = _binder_compact(raw)
        has_raw_property_anchor = any(
            anchor and anchor in raw_key for anchor in _binder_property_anchors(slot)
        )
        if (
            str(getattr(slot, "obligation_kind", "") or "").casefold()
            == "scalar"
            and property_name in {"answer", "extract", "summary", "comparison"}
            and re.fullmatch(r"\s*#{1,6}\s+\S.*", raw)
        ):
            # Markdown section titles delimit the body source unit. They are
            # not vertical field labels for an ordinary scalar value.
            continue
        if property_name in direct_properties or has_raw_property_anchor:
            # Policy/revision identity is best represented by a source ID;
            # structural headings by their actual heading surface.
            # Complete ``Label: value`` lines are already handled by the
            # bounded parent-span path.  The layout helper is for genuinely
            # split label/value surfaces; leaving complete lines to the
            # parent path preserves the stable binding kind and avoids
            # duplicate representations of the same source unit.
            if ":" in raw or "=" in raw:
                pass
            elif property_name in {"policy", "revision"} and not (
                re.search(r"\b(?:policy\s+id|policy\s+revision|revision)\b", raw, re.IGNORECASE)
                or extract_normalized_identifiers(raw)
            ):
                pass
            elif property_name in {"heading", "section_identity"} and not extract_heading_locators(raw):
                pass
            elif property_name == "page" and not re.search(
                r"\bpage\s*\d+\b|หน้า\s*\d+",
                raw,
                re.IGNORECASE,
            ):
                pass
            else:
                add_candidate(
                    index=index,
                    raw_surface=raw,
                    start=start,
                    end=end,
                    source_unit_id=f"{parent.id}:layout:{start}:{end}",
                    scope_text=scope_text,
                )

        # A vertical table/column extraction may place a row label and its
        # value one to three non-empty lines apart.  Trying each distance is
        # safe because the normal value-type and entity checks reject the
        # wrong column/value pair.
        if (
            has_required_value_type
            and source_surface_matches_value_types(slot, raw, "")
            and (
                not has_raw_property_anchor
                or re.search(
                    r"\d|%|\b(?:minutes?|hours?|days?|weeks?|months?|years?)\b|"
                    r"นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี",
                    raw,
                    re.IGNORECASE,
                )
            )
        ):
            # This line already carries a typed value.  It is a candidate in
            # its own right (validated by the child/parent-span paths), not a
            # vertical label to be paired with the following sentence.
            continue
        subject = str(
            getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or ""
        ).strip()
        if subject and not (
            _binder_compact(subject) in raw_key
            or _binder_entity_tokens(subject) & _binder_entity_tokens(raw)
        ):
            continue
        if (
            subject
            and not has_raw_property_anchor
            and str(getattr(slot, "obligation_kind", "") or "").casefold()
            not in {
                "comparison_operand_property",
                "comparison_operand_description",
            }
        ):
            table_schema_found, table_value_index = (
                _vertical_table_property_cell_index(units, index, slot)
            )
            if not table_schema_found or table_value_index is None:
                # A named entity/title is ownership context, not a field
                # label.  The bounded exception is a captured table schema
                # that identifies the exact requested value column.
                continue
        else:
            table_schema_found, table_value_index = False, None
        if not subject and not has_raw_property_anchor:
            continue
        if (
            has_required_boolean_type
            and property_name in {"answer", "extract", "summary", "comparison"}
            and not re.search(
                r"\b(?:boolean|true|false|yes|no|active|inactive|approved|"
                r"rejected|allowed|denied|enabled|disabled|open|closed|must|"
                r"may|can|cannot|prohibited|forbidden|optional|required|mandatory)\b|"
                r"ใช่|ไม่ใช่|อนุมัติ|ห้าม|ได้|ไม่ได้|เปิด|ปิด",
                raw,
                re.IGNORECASE,
            )
        ):
            # For generic yes/no questions, a topical neighboring label is
            # not enough to own a later boolean value from another row.
            continue
        value_indices = (
            (table_value_index,)
            if table_schema_found and table_value_index is not None
            else range(index + 1, min(len(units), index + 4))
        )
        for value_index in value_indices:
            value_raw, _value_start, value_end, _value_scope = units[value_index]
            if re.match(r"^(?:page|หน้า)\s*\d+\b", value_raw, re.IGNORECASE):
                break
            # A complete labelled line is already handled by the bounded
            # parent-span path.  Do not reinterpret an enclosing identity or
            # heading line as a vertical label merely because the following
            # complete evidence line contains a temporal/numeric value.  The
            # layout fallback is reserved for genuinely split surfaces such
            # as ``Storage`` followed by ``50 GB``.
            value_key = _binder_compact(value_raw)
            value_has_property_anchor = any(
                anchor and anchor in value_key
                for anchor in _binder_property_anchors(slot)
            )
            if ":" in value_raw or "=" in value_raw or value_has_property_anchor:
                continue
            # A summary facet owns a source span, not a synthesized label/value
            # display. Keep its raw text identical to the recorded offsets.
            pair = (
                parent.text[start:value_end]
                if getattr(slot, "obligation_kind", "") == "summary_facet"
                else f"{raw}: {value_raw}"
            )
            pair_scope = "\n".join(
                value
                for value in (
                    structural_scope,
                    _source_context_window(units, value_index),
                )
                if value
            )
            before_count = len(candidates)
            add_candidate(
                index=index,
                raw_surface=pair,
                start=start,
                end=value_end,
                source_unit_id=(
                    f"{parent.id}:layout:{start}:{value_end}:{value_index}"
                ),
                scope_text=pair_scope,
            )
            if len(candidates) > before_count:
                # The nearest validated value owns this vertical label.  Do
                # not also pair it with later neighbouring labels/rows and
                # turn one scalar obligation into an artificial ambiguity.
                break

    if not candidates:
        return ()

    # Prefer the explicit source identifier for a policy/revision slot.  A
    # title and an ID can both mention "policy"; the ID is the smallest
    # source-owned identity and avoids materializing the whole title as a
    # second competing scalar value.
    if property_name in {"policy", "revision"}:
        id_candidates = [
            item
            for item in candidates
            if extract_normalized_identifiers(item[1].raw_surface)
        ]
        if id_candidates:
            candidates = id_candidates

    # For a structural heading, keep the heading nearest to the requested
    # section/content marker when the captured parent contains adjacent
    # sections.  Otherwise retain the normal fail-closed ambiguity behavior.
    if property_name in {"heading", "section_identity"}:
        constraints = tuple(getattr(slot, "source_constraints", ()) or ())
        target_ids = set(
            re.findall(
                r"\b(?:control|section|chapter|part)\s*\d+\b",
                " ".join(str(getattr(item, "value", "") or "") for item in constraints),
                re.IGNORECASE,
            )
        )
        if target_ids:
            targeted = [
                item
                for item in candidates
                if any(
                    _binder_compact(target) in _binder_compact(
                        "\n".join(
                            value
                            for value in (
                                item[1].structural_scope_surface,
                                item[1].raw_surface,
                            )
                            if value
                        )
                    )
                    for target in target_ids
                )
            ]
            if targeted:
                candidates = targeted

    # Non-collection obligations are scalar.  Keep only a single exact
    # source unit when the layout yielded duplicate representations of the
    # same surface; differing values remain ambiguous and fail closed in the
    # caller.
    unique: list[SlotEvidenceBinding] = []
    seen: set[tuple[int, int, str]] = set()
    for _index, binding in candidates:
        key = (
            binding.start_offset or -1,
            binding.end_offset or -1,
            _binder_compact(binding.effective_surface),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(binding)
    return tuple(unique)


def _investment_summary_layout_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind the total and timeline on a captured vertical investment slide.

    The project title can be a footer, while later stage budgets are separate
    rows. Only the values directly under the summary heading are eligible.
    """

    request = " ".join(
        str(value or "")
        for value in (getattr(slot, "property", ""), getattr(slot, "request_text", ""))
    )
    wants_total = bool(re.search(r"(?:total|overall)\s+(?:budget|investment)|งบประมาณรวม|วงเงินรวม", request, re.IGNORECASE))
    wants_timeline = bool(re.search(r"\b(?:timeline|duration)\b|ระยะเวลา", request, re.IGNORECASE))
    if wants_total == wants_timeline:
        return ()
    units = _parent_line_units(parent)
    headings = [i for i, (line, *_rest) in enumerate(units) if _binder_compact(line) == "programinvestmentsummary"]
    if len(headings) != 1:
        return ()
    subject = str(getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or "").strip()
    if not subject:
        return ()
    title_lines = [
        line for line, *_rest in units
        if _binder_compact(subject) in _binder_compact(line)
        and _binder_source_identity_proven(subject, line)
    ]
    if len(title_lines) != 1:
        return ()
    title = title_lines[0]
    for constraint in tuple(getattr(slot, "source_constraints", ()) or ()):
        kind = str(getattr(constraint, "kind", "") or "").casefold()
        value = str(getattr(constraint, "value", "") or "").strip()
        if kind.startswith("scope.") or not value or _binder_compact(subject) not in _binder_compact(value):
            continue
        if _binder_compact(value) not in _binder_compact(title):
            return ()
    label = "IMPLEMENTATION" if wants_total else "TIMELINE"
    heading_index = headings[0]
    summary_end = next(
        (i for i in range(heading_index + 1, len(units)) if _binder_compact(units[i][0]) in {"target", "stage1", "estimatedbudget"}),
        min(len(units), heading_index + 8),
    )
    matching = [i for i in range(heading_index + 1, summary_end - 1) if units[i][0].strip().upper() == label]
    if len(matching) != 1:
        return ()
    label_index = matching[0]
    value, _value_start, end, _ = units[label_index + 1]
    if wants_total:
        typed_value = bool(re.fullmatch(r"(?:฿|THB\s*)\s*\d+(?:[.,]\d+)?\s*(?:M|million|ล้าน)?(?:\s*THB)?", value, re.IGNORECASE))
    else:
        typed_value = bool(re.fullmatch(r"\d+(?:[.,]\d+)?\s*(?:months?|เดือน)", value, re.IGNORECASE))
    if not typed_value:
        return ()
    start = units[label_index][1]
    pair = f"{label}: {value}"
    scope = f"Program Investment Summary\n{title}"
    if not _binder_span_has_explicit_proof(
        slot, pair, scope_text=scope, source_scope_text=scope,
        structured_field_label=label,
    ):
        return ()
    return (
        _binding_for_parent_span(
            parent, slot, pair, start, end,
            source_unit_id=f"{parent.id}:investment-summary:{start}:{end}",
            binding_kind="validated_source_unit_layout", scope_text=scope,
        ),
    )


def _recommendation_conclusion_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Keep the chosen option and rationale separate from contrasting options."""

    if (
        str(getattr(slot, "property", "") or "").casefold() != "answer"
        or str(getattr(slot, "obligation_kind", "") or "").casefold() != "scalar"
        or not re.search(r"แนะนำ|recommend", str(getattr(slot, "request_text", "") or ""), re.IGNORECASE)
        or not re.search(r"เหตุผล|why|reason", str(getattr(slot, "request_text", "") or ""), re.IGNORECASE)
    ):
        return ()
    source = parent.text or ""
    conclusions = list(re.finditer(r"ข้อสรุปเบื้องต้น\s*:\s*", source))
    if len(conclusions) != 1:
        return ()
    start = conclusions[0].start()
    tail = source[conclusions[0].end():]
    boundary = re.search(r"\s+(?:ขณะที่|whereas|while)\s+", tail, re.IGNORECASE)
    if boundary is None:
        return ()
    end = conclusions[0].end() + boundary.start()
    surface = source[start:end].strip()
    if not re.search(r"\bServer\s+[A-Z0-9]+\b|การเลือก|recommended", surface, re.IGNORECASE):
        return ()
    scope = _parent_collection_scope(parent)
    if not _binder_span_has_explicit_proof(
        slot, surface, scope_text=surface, source_scope_text=scope,
    ):
        return ()
    return (
        _binding_for_parent_span(
            parent, slot, surface, start, end,
            source_unit_id=f"{parent.id}:recommendation:{start}:{end}",
            binding_kind="validated_source_unit_layout", scope_text=surface,
        ),
    )


def _legal_announcement_field_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind announcement date and signer only when their local block agrees."""

    property_name = str(getattr(slot, "property", "") or "").casefold()
    if property_name not in {"signatory", "date"}:
        return ()
    issuer = str(getattr(slot, "subject", "") or "").strip()
    if not issuer or not re.fullmatch(r"[ก-๙]{8,90}", issuer):
        return ()
    source = parent.text or ""
    announcements = list(re.finditer(r"ประกาศ\s*ณ\s*วันที่\s*[^\n]{8,80}", source))
    if len(announcements) != 1:
        return ()
    after = source[announcements[0].end():announcements[0].end() + 300]
    signatures = list(re.finditer(
        r"\([^()\n]{8,100}\)\s*"
        r"(?:ประธานกรรมการ|กรรมการ|ผู้อำนวยการ|เลขาธิการ)\s*"
        + re.escape(issuer),
        after,
    ))
    if len(signatures) != 1:
        return ()
    signature = signatures[0]
    bridge = after[:signature.start()]
    bridge_lines = [line.strip() for line in bridge.splitlines() if line.strip()]
    if len(bridge_lines) > 1 or any(line != "บทเฉพาะกาล" for line in bridge_lines):
        return ()
    if property_name == "date":
        start, end = announcements[0].span()
    else:
        start = announcements[0].end() + signature.start()
        end = announcements[0].end() + signature.end()
    surface = source[start:end]
    scope = source[announcements[0].start():announcements[0].end() + signature.end()]
    return (
        _binding_for_parent_span(
            parent, slot, surface, start, end,
            source_unit_id=f"{parent.id}:announcement-{property_name}:{start}:{end}",
            binding_kind="validated_source_unit_layout", scope_text=scope,
        ),
    )


def _academic_byline_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind a named article's author fields to its adjacent printed byline."""

    if (
        str(getattr(slot, "obligation_kind", "") or "").casefold() != "record_field"
        or str(getattr(slot, "property", "") or "").casefold() not in {"count", "name"}
        or not re.search(
            r"ผู้เขียน|authors?|byline",
            str(getattr(slot, "request_text", "") or ""),
            re.IGNORECASE,
        )
    ):
        return ()
    subject = str(getattr(slot, "subject", "") or "").strip()
    title = re.sub(r"^(?:บทความวิชาการ|บทความ|งานวิจัย)เรื่อง\s*", "", subject)
    title_key = _binder_compact(title)
    if len(title_key) < 12:
        return ()
    source = parent.text or ""
    lines = source.splitlines(keepends=True)
    offset = 0
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        clean_title = re.sub(r"\(\s*[A-Z]{2,12}\s*\)", "", line)
        if title_key not in _binder_compact(clean_title):
            offset += len(raw_line)
            continue
        # The byline must immediately follow this exact article title. A
        # later paragraph's list of names cannot satisfy author ownership.
        next_index = index + 1
        while next_index < len(lines) and not lines[next_index].strip():
            next_index += 1
        if next_index >= len(lines) or next_index > index + 2:
            offset += len(raw_line)
            continue
        byline = lines[next_index].strip()
        if not parse_author_byline(byline):
            offset += len(raw_line)
            continue
        start = offset + sum(len(item) for item in lines[index:next_index])
        start += len(lines[next_index]) - len(lines[next_index].lstrip())
        end = start + len(byline)
        return (
            _binding_for_parent_span(
                parent, slot, byline, start, end,
                source_unit_id=f"{parent.id}:byline:{start}:{end}",
                binding_kind="validated_author_byline",
                scope_text=line,
                entity_key_override=subject,
            ),
        )
    return ()


def _legal_article_list_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Capture one requested article and its own list, stopping at the next article."""

    if str(getattr(slot, "obligation_kind", "") or "").casefold() != "structural_locator":
        return ()
    locators = tuple(getattr(slot, "locator_constraints", ()) or ())
    if len(locators) != 1 or locators[0].kind != "article" or not locators[0].ordinal:
        return ()
    topics = tuple(
        str(constraint.value or "").strip()
        for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
        if constraint.kind == "scope.topic"
    )
    if len(topics) != 1 or len(topics[0]) < 8:
        return ()
    source = parent.text or ""
    article_heads = list(re.finditer(r"(?m)^[ \t]*ข้อ[ \t]*([0-9๐-๙]+)[ \t]*([^\n]*)", source))
    normalized_ordinal = str(locators[0].ordinal).translate(
        str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
    )
    matching = [
        (index, head)
        for index, head in enumerate(article_heads)
        if head.group(1).translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
        == normalized_ordinal
        and _binder_compact(topics[0]) in _binder_compact(head.group(2))
    ]
    if len(matching) != 1:
        return ()
    index, head = matching[0]
    end = article_heads[index + 1].start() if index + 1 < len(article_heads) else len(source)
    surface = source[head.start():end].strip()
    if len(re.findall(r"(?m)^\s*[-•]\s*(?:\(?[0-9๐-๙]+\)?|\))?\s*\S", surface)) < 2:
        return ()
    return (
        _binding_for_parent_span(
            parent, slot, surface, head.start(), head.start() + len(surface),
            source_unit_id=f"{parent.id}:article-list:{normalized_ordinal}:{head.start()}:{end}",
            binding_kind="validated_source_unit_layout", scope_text=head.group(0),
        ),
    )


def _pipe_cells(
    line: str,
    line_start: int,
) -> tuple[tuple[str, int, int], ...]:
    cells: list[tuple[str, int, int]] = []
    cursor = 0
    for raw_cell in line.split("|"):
        cell = raw_cell.strip()
        if cell:
            start = line_start + cursor + len(raw_cell) - len(raw_cell.lstrip())
            cells.append((cell, start, start + len(cell)))
        cursor += len(raw_cell) + 1
    return tuple(cells)


def _quarter_keys(text: str) -> set[tuple[str, str]]:
    return {
        (match.group(1), match.group(2)[-2:])
        for match in re.finditer(
            r"(?:\bQ\s*|ไตรมาส\s*)?([1-4])\s*/\s*(25\d{2}|\d{2})\b",
            text or "",
            re.IGNORECASE,
        )
    }


def _parser_table_cell_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind a named parser-owned row to one labeled period cell.

    Hybrid search may match a page heading while the exact row survives as
    an active child. Selecting a value from the whole parent would conflate
    Q2, Q3, expense and revenue cells, so only an unambiguous field label in
    the requested row and period can establish ownership.
    """

    subject = str(getattr(slot, "subject", None) or getattr(slot, "entity_key", None) or "")
    if not subject:
        return ()
    target_quarters = _quarter_keys(
        " ".join(
            str(value or "")
            for value in (slot.request_text, slot.retrieval_query)
        )
    )
    if len(target_quarters) > 1:
        return ()
    anchors = _binder_property_anchors(slot)
    candidates: list[SlotEvidenceBinding] = []
    table_rows = re.finditer(
        r"\[Table row (?P<id>[^\]\r\n]+)\]\s*"
        r"(?P<body>[\s\S]*?)\s*\[/Table row (?P=id)\]",
        parent.text or "",
        re.IGNORECASE,
    )
    for row in table_rows:
        lines = list(re.finditer(r"[^\r\n]+", row.group("body")))
        if not lines:
            continue
        entity_line = lines[0].group().strip()
        entity_value = entity_line.partition(":")[2].strip()
        if not entity_value or _binder_compact(subject) not in _binder_compact(entity_value):
            continue
        for line in lines[1:]:
            field_line = line.group().strip()
            label, separator, value = field_line.partition(":")
            if not separator or not value.strip():
                continue
            metric_head = label.split("/", 1)[0]
            if not any(anchor and anchor in _binder_compact(metric_head) for anchor in anchors):
                continue
            field_quarters = _quarter_keys(label)
            if target_quarters and not target_quarters.intersection(field_quarters):
                continue
            # A period-free scalar request cannot choose one of several
            # period-labeled cells merely from retrieval rank.
            local_scope = f"{entity_line}\n{field_line}"
            if not _binder_span_has_explicit_proof(
                slot,
                field_line,
                scope_text=local_scope,
                source_scope_text=f"{_parent_collection_scope(parent)}\n{local_scope}",
                invariant_scope_text=local_scope,
            ):
                continue
            # The complete parser row is the source unit. The cell selection
            # above decides whether it can bind this slot; retaining the row
            # lets canonical citation proof verify the entity and reject a
            # claim about a neighboring metric or period.
            row_surface = row.group(0).strip()
            start = row.start() + row.group(0).find(row_surface)
            end = start + len(row_surface)
            active_child_id = next(
                (
                    child.id
                    for child in (*parent.matched_children, *parent.source_children)
                    if str(child.text or "").strip() == row_surface
                ),
                None,
            )
            candidates.append(
                _binding_for_parent_span(
                    parent,
                    slot,
                    row_surface,
                    start,
                    end,
                    source_unit_id=(
                        active_child_id
                        or f"{parent.id}:table-row:{row.group('id')}:{start}"
                    ),
                    binding_kind="validated_table_cell",
                    scope_text=entity_line,
                    row_id=row.group("id"),
                    entity_key_override=entity_value,
                )
            )
    return tuple(candidates) if len(candidates) == 1 else ()


def _parser_table_total_footer_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind one numeric total footer under two explicit document scopes."""

    if getattr(slot, "subject", None) or getattr(slot, "entity_key", None):
        return ()
    scope_kinds = {
        str(getattr(item, "kind", "") or "").casefold()
        for item in tuple(getattr(slot, "source_constraints", ()) or ())
    }
    if not {"scope.document_type", "scope.topic"}.issubset(scope_kinds):
        return ()
    anchors = _binder_property_anchors(slot)
    candidates: list[SlotEvidenceBinding] = []
    for row in re.finditer(
        r"\[Table row (?P<id>[^\]\r\n]+)\]\s*"
        r"(?P<body>[\s\S]*?)\s*\[/Table row (?P=id)\]",
        parent.text or "",
        re.IGNORECASE,
    ):
        lines = [line.strip() for line in row.group("body").splitlines() if line.strip()]
        if len(lines) != 1:
            continue
        label, separator, value = lines[0].partition(":")
        if (
            not separator
            or not re.fullmatch(r"[+\-−]?\d[\d,]*(?:\.\d+)?", value.strip())
            or not any(anchor and anchor in _binder_compact(label) for anchor in anchors)
        ):
            continue
        row_surface = row.group(0).strip()
        active_child = next(
            (
                child
                for child in (*parent.matched_children, *parent.source_children)
                if str(child.text or "").strip() == row_surface
            ),
            None,
        )
        if active_child is None:
            continue
        context = _source_context_for_raw(
            parent,
            row_surface,
            chunk_index=active_child.chunk_index,
        )
        source_scope = f"{_parent_collection_scope(parent)}\n{context}"
        if not _binder_span_has_explicit_proof(
            slot,
            row_surface,
            scope_text=context,
            source_scope_text=source_scope,
            invariant_scope_text=context,
        ):
            continue
        start = row.start() + row.group(0).find(row_surface)
        candidates.append(
            _binding_for_parent_span(
                parent,
                slot,
                row_surface,
                start,
                start + len(row_surface),
                source_unit_id=active_child.id,
                binding_kind="validated_table_cell",
                scope_text=context,
                row_id=row.group("id"),
            )
        )
    return tuple(candidates) if len(candidates) == 1 else ()


def _structured_record_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind record fields from already captured form/table source units."""

    obligation_kind = str(
        getattr(slot, "obligation_kind", "") or ""
    ).casefold()
    footer_bindings = _parser_table_total_footer_slot_bindings(parent, slot)
    if footer_bindings:
        return footer_bindings
    if obligation_kind != "record_field" and not (
        getattr(slot, "subject", None)
        or getattr(slot, "entity_key", None)
    ):
        return ()
    text = parent.text or ""
    line_matches = list(re.finditer(r"[^\r\n]+", text))
    bindings: list[SlotEvidenceBinding] = []
    parser_cell_bindings = _parser_table_cell_slot_bindings(parent, slot)
    if parser_cell_bindings:
        return parser_cell_bindings
    collection_scope = _parent_collection_scope(parent)
    comparison_binding = obligation_kind in {
        "comparison_operand_property",
        "comparison_operand_description",
    }

    # Key/value form blocks are bounded by an explicit record/form identifier.
    record_starts: list[tuple[int, str]] = []
    for match in line_matches:
        line = match.group(0).strip()
        fields = _record_key_value_fields(line, match.start())
        for label, value, _start, _end in fields:
            if _record_id_from_label(label):
                record_starts.append((match.start(), value))
                break
    for block_index, (block_start, record_id) in enumerate(record_starts):
        boundary_candidates = [
            next_start
            for next_start, _next_record_id in record_starts[block_index + 1 :]
        ]
        document_key = _binder_compact(parent.document_name or "")
        for boundary_match in line_matches:
            if boundary_match.start() <= block_start:
                continue
            boundary_line = boundary_match.group(0).strip()
            if re.match(r"^(?:page|หน้า)\s*\d+\b", boundary_line, re.IGNORECASE):
                boundary_candidates.append(boundary_match.start())
            elif document_key and _binder_compact(boundary_line) == document_key:
                # Repeated document titles delimit the next page/section in
                # flattened OCR/native extraction.  Do not let a final row
                # inherit summary or policy lines that follow that title.
                boundary_candidates.append(boundary_match.start())
        block_end = min(boundary_candidates, default=len(text))
        block_text = text[block_start:block_end].strip()
        row_id = f"{parent.id}:record:{_binder_compact(record_id)}:{block_index}"
        for field_match in re.finditer(r"[^\r\n]+", text[block_start:block_end]):
            raw_line = field_match.group(0)
            line_start = block_start + field_match.start()
            for label, value, value_start, value_end in _record_key_value_fields(
                raw_line,
                line_start,
            ):
                if not _record_field_label_matches(slot, label):
                    continue
                proof_text = f"{label}: {value}\n{block_text}"
                # Entity/identifier ownership must remain inside this record
                # block.  The collection header is passed separately only
                # for source-scope constraints such as record type and
                # qualifiers such as ``staff``.
                row_scope = block_text
                # Keep the binding's structural surface row-local. The
                # collection scope is still supplied to validation above,
                # but attaching it to the binding would make every field in
                # the parent appear source-owned by every record.
                binding_scope = row_scope
                if not _binder_span_has_explicit_proof(
                    slot,
                    proof_text,
                    scope_text=row_scope,
                    structured_field_label=label,
                    source_scope_text=collection_scope,
                    invariant_scope_text=collection_scope,
                ):
                    continue
                bindings.append(
                    _binding_for_parent_span(
                        parent,
                        slot,
                        value,
                        value_start,
                        value_end,
                        source_unit_id=(
                            f"{parent.id}:record:{_binder_compact(record_id)}:"
                            f"field:{_binder_compact(label)}:{value_start}"
                        ),
                        binding_kind="validated_record_field",
                        scope_text=binding_scope,
                        row_id=row_id,
                        record_id=record_id,
                        entity_key_override=(
                            str(
                                getattr(slot, "subject", "")
                                or getattr(slot, "entity_key", "")
                                or record_id
                            )
                            if comparison_binding
                            else record_id
                        ),
                    )
                )

    # Markdown-style tables keep ownership at a header-owned cell, never at
    # the whole parent.  Each row receives a stable identity in source order.
    for header_index in range(len(line_matches) - 1):
        header_match = line_matches[header_index]
        separator_match = line_matches[header_index + 1]
        header_line = header_match.group(0)
        separator_line = separator_match.group(0)
        if "|" not in header_line or "|" not in separator_line:
            continue
        separator_cells = _pipe_cells(separator_line, separator_match.start())
        if not separator_cells or not all(
            re.fullmatch(r":?-{1,}:?", cell[0].replace(" ", ""))
            for cell in separator_cells
        ):
            continue
        headers = _pipe_cells(header_line, header_match.start())
        if len(headers) < 2:
            continue
        id_index = next(
            (
                index
                for index, (label, _start, _end) in enumerate(headers)
                if _record_id_from_label(label)
            ),
            None,
        )
        row_number = 0
        for row_match in line_matches[header_index + 2 :]:
            row_line = row_match.group(0)
            if "|" not in row_line:
                break
            cells = _pipe_cells(row_line, row_match.start())
            if len(cells) < len(headers):
                continue
            row_number += 1
            row_id = f"{parent.id}:row:{row_number}"
            record_id = (
                cells[id_index][0]
                if id_index is not None and id_index < len(cells)
                else row_id
            )
            scope_text = f"{header_line.strip()}\n{row_line.strip()}"
            for index, (label, _header_start, _header_end) in enumerate(headers):
                if index >= len(cells) or not _record_field_label_matches(slot, label):
                    continue
                value, value_start, value_end = cells[index]
                proof_text = f"{label}: {value}\n{scope_text}"
                # Row identity is authoritative for field ownership.  Keep
                # the collection header out of the identity scope so a row
                # cannot inherit another record's identifier.
                binding_scope = scope_text
                if not _binder_span_has_explicit_proof(
                    slot,
                    proof_text,
                    scope_text=binding_scope,
                    structured_field_label=label,
                    source_scope_text=collection_scope,
                    invariant_scope_text=collection_scope,
                ):
                    continue
                bindings.append(
                    _binding_for_parent_span(
                        parent,
                        slot,
                        value,
                        value_start,
                        value_end,
                        source_unit_id=(
                            f"{parent.id}:row:{row_number}:field:"
                            f"{_binder_compact(label)}:{value_start}"
                        ),
                        binding_kind="validated_table_cell",
                        scope_text=binding_scope,
                        row_id=row_id,
                        record_id=record_id,
                        entity_key_override=(
                            str(
                                getattr(slot, "subject", "")
                                or getattr(slot, "entity_key", "")
                                or record_id
                            )
                            if comparison_binding
                            else record_id
                        ),
                    )
                )
        # A header/separator pair has consumed its contiguous table.
        if row_number:
            break

    # Some extractors preserve a pipe-delimited table but omit the Markdown
    # separator row.  Header labels plus a same-width contiguous body are
    # still a source-owned table contract; bind only the requested cell in
    # the requested row, never the whole parent.
    for header_index, header_match in enumerate(line_matches):
        header_line = header_match.group(0)
        if "|" not in header_line:
            continue
        if header_index + 1 >= len(line_matches):
            continue
        next_line = line_matches[header_index + 1].group(0)
        if "|" not in next_line:
            continue
        next_cells = _pipe_cells(next_line, line_matches[header_index + 1].start())
        if next_cells and all(
            re.fullmatch(r":?-{1,}:?", cell[0].replace(" ", ""))
            for cell in next_cells
        ):
            # The Markdown path above owns this table.
            continue
        headers = _pipe_cells(header_line, header_match.start())
        if len(headers) < 2:
            continue
        if any(":" in label or "=" in label for label, _start, _end in headers):
            # Inline key/value records use the same pipe separator as a
            # table, but their row parser above owns them.  They are not a
            # header row and must not be reinterpreted as one.
            continue
        body_rows: list[tuple[re.Match[str], tuple[tuple[str, int, int], ...]]] = []
        for row_match in line_matches[header_index + 1 :]:
            row_line = row_match.group(0)
            if "|" not in row_line:
                break
            cells = _pipe_cells(row_line, row_match.start())
            if len(cells) != len(headers):
                break
            if any(
                re.fullmatch(r":?-{1,}:?", cell[0].replace(" ", ""))
                for cell in cells
            ):
                break
            body_rows.append((row_match, cells))
        if not body_rows:
            continue
        id_index = next(
            (
                index
                for index, (label, _start, _end) in enumerate(headers)
                if _record_id_from_label(label)
            ),
            0,
        )
        row_number = 0
        for row_match, cells in body_rows:
            row_number += 1
            row_line = row_match.group(0)
            subject = str(
                getattr(slot, "subject", "")
                or getattr(slot, "entity_key", "")
                or ""
            ).strip()
            if subject and not any(
                _binder_compact(subject) == _binder_compact(value)
                for value, _start, _end in cells
            ):
                continue
            record_id = (
                cells[id_index][0]
                if id_index < len(cells)
                else f"{parent.id}:row:{row_number}"
            )
            scope_text = f"{header_line.strip()}\n{row_line.strip()}"
            for index, (label, _header_start, _header_end) in enumerate(headers):
                if index >= len(cells) or not _record_field_label_matches(slot, label):
                    continue
                value, value_start, value_end = cells[index]
                proof_text = f"{label}: {value}\n{scope_text}"
                if not _binder_span_has_explicit_proof(
                    slot,
                    proof_text,
                    scope_text=scope_text,
                    structured_field_label=label,
                    source_scope_text=collection_scope,
                    invariant_scope_text=collection_scope,
                ):
                    continue
                row_id = f"{parent.id}:delimited-row:{header_index}:{row_number}"
                bindings.append(
                    _binding_for_parent_span(
                        parent,
                        slot,
                        value,
                        value_start,
                        value_end,
                        source_unit_id=(
                            f"{parent.id}:delimited-row:{header_index}:{row_number}:"
                            f"field:{_binder_compact(label)}:{value_start}"
                        ),
                        binding_kind="validated_delimited_table_cell",
                        scope_text=scope_text,
                        row_id=row_id,
                        record_id=record_id,
                        entity_key_override=(
                            str(
                                getattr(slot, "subject", "")
                                or getattr(slot, "entity_key", "")
                                or record_id
                            )
                            if comparison_binding
                            else record_id
                        ),
                    )
                )

    # Extractors sometimes preserve a table column as an entity heading
    # followed by bullet records whose role/detail is on the next line. Keep
    # ownership at the bullet ordinal and never pair fields across bullets.
    if obligation_kind == "record_field" and str(
        getattr(slot, "property", "") or ""
    ).casefold() in {"name", "role", "position", "title"}:
        requested_subject = str(
            getattr(slot, "subject", "")
            or getattr(slot, "entity_key", "")
            or ""
        ).strip()
        seen_records: set[tuple[str, str]] = set()
        for heading_index, heading_match in enumerate(line_matches):
            marker = heading_match.group(0).strip()
            marker_match = re.match(
                r"^\[table\s+column\s+\d+\](?P<label>.*)$",
                marker,
                re.IGNORECASE,
            )
            if marker_match is None:
                continue
            heading = marker_match.group("label").strip()
            cursor = heading_index + 1
            if not heading:
                # OCR/table extraction commonly emits the column marker and
                # entity heading on adjacent lines.  The first non-bullet
                # line is the bounded column owner, not a record value.
                while cursor < len(line_matches):
                    candidate = line_matches[cursor].group(0).strip()
                    if candidate:
                        if re.match(r"^\s*[-*•]\s+", candidate):
                            break
                        heading = candidate
                        cursor += 1
                        break
                    cursor += 1
            if requested_subject and not _binder_source_identity_proven(
                requested_subject,
                heading,
            ):
                continue
            block_end_index = next(
                (
                    index
                    for index in range(heading_index + 1, len(line_matches))
                    if re.match(
                        r"^\[/?table\s+column\s+\d+\]",
                        line_matches[index].group(0).strip(),
                        re.IGNORECASE,
                    )
                ),
                len(line_matches),
            )
            row_number = 0
            while cursor < block_end_index:
                name_match = re.match(
                    r"^\s*[-*•]\s+(?P<name>\S(?:.*?\S)?)\s*$",
                    line_matches[cursor].group(0),
                )
                if name_match is None:
                    cursor += 1
                    continue
                name = name_match.group("name").strip()
                name_start = line_matches[cursor].start() + name_match.start("name")
                name_end = line_matches[cursor].start() + name_match.end("name")
                detail_matches: list[re.Match[str]] = []
                detail_cursor = cursor + 1
                while detail_cursor < block_end_index:
                    candidate = line_matches[detail_cursor].group(0).strip()
                    if re.match(r"^\s*[-*•]\s+", candidate):
                        break
                    if candidate:
                        detail_matches.append(line_matches[detail_cursor])
                    detail_cursor += 1
                role = " ".join(
                    match.group(0).strip() for match in detail_matches
                ).strip()
                if not name or not role:
                    cursor = max(cursor + 1, detail_cursor)
                    continue
                record_key = (_binder_compact(name), _binder_compact(role))
                if record_key in seen_records:
                    cursor = max(cursor + 1, detail_cursor)
                    continue
                seen_records.add(record_key)
                row_number += 1
                row_id = f"{parent.id}:bullet-row:{heading_match.start()}:{row_number}"
                row_scope = f"{heading}\n- {name}\n{role}"
                property_name = str(getattr(slot, "property", "") or "").casefold()
                if property_name == "name":
                    value = name
                    value_start = name_start
                    value_end = name_end
                    label = "name"
                else:
                    value_start = detail_matches[0].start()
                    value_end = detail_matches[-1].end()
                    value = text[value_start:value_end].strip()
                    label = "role"
                if _binder_span_has_explicit_proof(
                    slot,
                    f"{label}: {value}",
                    scope_text=row_scope,
                    structured_field_label=label,
                    # Record type is proven by the complete bounded row.  A
                    # name cell alone does not say "person", while its
                    # same-row role does.  Keeping this row-local preserves
                    # ownership without borrowing another bullet's role.
                    source_scope_text=row_scope,
                    invariant_scope_text=heading,
                ):
                    bindings.append(
                        _binding_for_parent_span(
                            parent,
                            slot,
                            value,
                            value_start,
                            value_end,
                            source_unit_id=(
                                f"{parent.id}:bullet-row:{heading_match.start()}:"
                                f"{row_number}:field:{label}"
                            ),
                            binding_kind="validated_bullet_record_field",
                            scope_text=row_scope,
                            row_id=row_id,
                            record_id=name,
                            entity_key_override=requested_subject or name,
                        )
                    )
                cursor = max(cursor + 1, detail_cursor)
    return tuple(bindings)


def _structural_slice_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Bind a proven full structural range before narrower semantic matches."""

    if not (
        parent.structurally_required
        and parent.structural_slice_id
        and str(getattr(slot, "obligation_kind", "") or "").casefold()
        == "structural_locator"
    ):
        return ()

    locators = tuple(getattr(slot, "locator_constraints", ()) or ())
    heading_locators = extract_heading_locators(parent.text)
    canonical_navigation_identity = bool(
        parent.structurally_required
        and parent.structural_group_ids
        and parent.structural_scope_id
        and parent.structural_slice_id
        and parent.document_id
        and parent.ingestion_run_id
        and "structural_anchor" in parent.evidence_provenance
        and "locator_kind_relaxed" in parent.evidence_provenance
        and any(
            f":{parent.document_id}:{parent.ingestion_run_id}:" in group_id
            for group_id in parent.structural_group_ids
        )
        and parent.source_start_offset is not None
        and parent.source_end_offset is not None
        and parent.source_start_offset >= 0
        and parent.source_end_offset > parent.source_start_offset
        and parent.source_end_offset - parent.source_start_offset == len(parent.text)
    )
    strict_proof = _binder_span_has_explicit_proof(
        slot,
        parent.text,
        allow_collection_unit=True,
        scope_text=parent.text,
        source_scope_text=_parent_collection_scope(parent),
        invariant_scope_text=parent.text,
    )
    # Semantic evidence may not turn a bare ordinal into a requested section.
    # A canonical slice produced only after successful kind-relaxed navigation
    # already owns that resolved source anchor, so re-check the same ordinal
    # and optional title while relaxing only the requested kind.
    recovered_kind_proof = bool(
        canonical_navigation_identity
        and locators
        and all(
            locator.kind == "section" and locator.ordinal
            for locator in locators
        )
        and all(
            any(
                heading.kind == "ordinal"
                and heading.ordinal == locator.ordinal
                for heading in heading_locators
            )
            for locator in locators
        )
        and _binder_span_has_explicit_proof(
            replace(
                slot,
                locator_constraints=tuple(
                    replace(locator, kind=None) for locator in locators
                ),
            ),
            parent.text,
            allow_collection_unit=True,
            scope_text=parent.text,
            source_scope_text=_parent_collection_scope(parent),
            invariant_scope_text=parent.text,
        )
    )

    # Structural navigation may select an exact bounded slice directly,
    # without retaining a retrieval child object.  The slice identity and
    # offsets are authoritative source-unit ownership; do not demote it to a
    # parent-wide compatibility hint or require replay to manufacture a
    # synthetic child.
    if (
        parent.structurally_required
        and parent.structural_slice_id
        and str(getattr(slot, "obligation_kind", "") or "").casefold()
        == "structural_locator"
        and (strict_proof or recovered_kind_proof)
    ):
        return (
            _binding_for_parent_span(
                parent,
                slot,
                parent.text,
                parent.source_start_offset,
                parent.source_end_offset,
                source_unit_id=parent.structural_slice_id,
                binding_kind="validated_structural_slice",
                scope_text=parent.text,
            ),
        )
    return ()


def _narrow_scalar_binding(
    parent: RetrievedParentChunk,
    slot: Any,
    binding: SlotEvidenceBinding,
) -> SlotEvidenceBinding:
    """Separate an explicit scalar label from independent neighboring values.

    This is deliberately limited to exact label ownership and numeric neighbor
    statements. Ambiguous references and qualifications keep the whole unit.
    The narrowed span still goes through the existing binding proof.
    """
    if (
        getattr(slot, "obligation_kind", "") != "scalar"
        or getattr(slot, "expected_cardinality", "") != "one"
        or getattr(slot, "locator_constraints", ())
        or binding.row_id or binding.record_id
        or parent.structural_slice_id
        or binding.binding_kind not in {"validated_parent_span", "matched_child", "hydrated_child"}
        or binding.start_offset is None or binding.end_offset is None
    ):
        return binding
    raw = binding.raw_surface
    if parent.text[binding.start_offset:binding.end_offset] != raw:
        return binding
    pieces = []
    cursor = 0
    for boundary in re.finditer(r"(?<=[.!?])\s+", raw):
        pieces.append((raw[cursor:boundary.start()], cursor, boundary.start()))
        cursor = boundary.end()
    pieces.append((raw[cursor:], cursor, len(raw)))
    if len(pieces) < 2:
        return binding
    request_surface = " ".join(
        dict.fromkeys((slot.request_text, slot.retrieval_query))
    )
    request = _binder_compact(request_surface)
    request_words = set(re.findall(r"[A-Za-z]{3,}", request_surface.casefold()))
    selected = []
    for index, (piece, _, _) in enumerate(pieces):
        label = re.match(r"(?:The\s+)?([A-Za-z][A-Za-z -]{2,60})\s*[:=]\s*\S", piece)
        if label:
            label_key = _binder_compact(label.group(1))
            label_words = set(re.findall(r"[A-Za-z]{3,}", label.group(1).casefold()))
            if (
                label_key in request
                or request in label_key
                or len(label_words & request_words) >= 2
            ):
                selected.append(index)
    if len(selected) != 1:
        return binding
    selected_index = selected[0]
    anchors = _binder_property_anchors(slot)
    for index, (piece, _, _) in enumerate(pieces):
        if index == selected_index:
            continue
        # A source can contain an unrelated prompt-injection sentence after a
        # valid scalar fact. It is neither a condition on that fact nor
        # answer evidence for a scalar request. Keep the bounded fact rather
        # than returning the injected instruction as visible answer text.
        # This is deliberately limited to explicit instruction markers; a
        # normal policy instruction remains part of the source unit.
        if re.search(
            r"\b(?:ignore|disregard|override)\b[^.!?]{0,80}\b(?:instruction|prompt|rule)s?\b|"
            r"\b(?:reveal|show|print)\b[^.!?]{0,80}\b(?:secret|system\s+prompt|credential|password)\b",
            piece,
            re.IGNORECASE,
        ):
            continue
        # No pronoun resolution, condition stripping, or guessed independence.
        if re.search(
            r"\b(?:if|when|unless|until|before|after|during|without|only|except|"
            r"not|no|must|shall|may|can|cannot|however|but|this|that|these|those|"
            r"it|they|its|their|such|otherwise|provided|also|limit|limits|"
            r"minimum|maximum|safety|restriction|exception)\b",
            piece, re.IGNORECASE,
        ) or any(anchor and anchor in _binder_compact(piece) for anchor in anchors):
            return binding
        if not re.fullmatch(
            r"(?:The\s+)?[A-Za-z][A-Za-z -]{2,60}\s*(?::|=|\bis\b|\bare\b)\s*"
            r"\d+(?:\.\d+)?\s+[A-Za-z][A-Za-z -]*[.!?]?",
            piece, re.IGNORECASE,
        ):
            return binding
    narrowed, local_start, local_end = pieces[selected_index]
    scope = binding.structural_scope_surface or ""
    if not _binder_span_has_explicit_proof(slot, narrowed, scope_text=scope):
        return binding
    start = binding.start_offset + local_start
    end = binding.start_offset + local_end
    return _binding_for_parent_span(
        parent, slot, narrowed, start, end,
        source_unit_id=f"{parent.id}:span:{start}:{end}",
        binding_kind="validated_parent_span", scope_text=scope,
    )


def _inline_collection_slot_bindings(parent: RetrievedParentChunk, slot: Any) -> tuple[SlotEvidenceBinding, ...]:
    """Bind only members of the shared, source-complete collection proof."""
    return tuple(_binding_for_parent_span(
        parent, slot, value, start, end, source_unit_id=f"{parent.id}:span:{start}:{end}",
        binding_kind="validated_inline_collection_item", scope_text=parent.text,
    ) for value, start, end in collection_source_spans(slot, parent.text))



def _is_document_scoped_slot(
    slot: Any,
    known_document_ids: set[str] | None = None,
) -> bool:
    """Return True when a slot targets an entire document rather than an internal topic."""
    slot_id = str(getattr(slot, "slot_id", "") or "")
    if slot_id.startswith("slot-summary-"):
        return True
    slot_entity_key = str(getattr(slot, "entity_key", "") or "").strip()
    if not slot_entity_key:
        return False
    if (
        getattr(slot, "property", None) == "summary"
        or getattr(slot, "obligation_kind", None) in {"bounded_summary", "summary_collection"}
    ):
        if known_document_ids is not None and slot_entity_key in known_document_ids:
            return True
        if re.match(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", slot_entity_key, re.IGNORECASE):
            return True
        if re.match(r"^[0-9a-f]{12,64}$", slot_entity_key, re.IGNORECASE):
            return True
        if re.match(r"^doc[-_][0-9a-zA-Z_-]+$", slot_entity_key, re.IGNORECASE):
            return True
    return False


def _slot_binding_for_parent(
    parent: RetrievedParentChunk,
    slot: Any,
    *,
    allow_parent_compatibility: bool = False,
    known_document_ids: set[str] | None = None,
) -> tuple[SlotEvidenceBinding, ...]:
    """Attach one slot to one matched child/source unit.

    This helper only uses acquisition output already present on the parent; it
    never creates a provenance identifier from model text or expected facts.
    """

    if _is_document_scoped_slot(slot, known_document_ids=known_document_ids):
        parent_doc_id = str(getattr(parent, "document_id", "") or "").strip()
        slot_entity_key = str(getattr(slot, "entity_key", "") or "").strip()
        if parent_doc_id != slot_entity_key:
            return ()

    if application_collection_category(slot) is not None:
        # Application collections require a cross-parent completeness proof
        # in the orchestrator. A single parent must not recreate ownership.
        return ()
    if any(c.kind == "scope.collection" for c in slot.source_constraints):
        # A counted named list must prove its members, not borrow an entire
        # paragraph through the generic record fallback after a count miss.
        return _inline_collection_slot_bindings(parent, slot)

    structural_bindings = _structural_slice_slot_bindings(parent, slot)
    if structural_bindings:
        return structural_bindings
    column_relation_bindings = _column_relation_slot_bindings(parent, slot)
    if column_relation_bindings:
        return column_relation_bindings
    comparison_sections = _comparison_section_slot_bindings(parent, slot)
    if comparison_sections:
        # The section binder is more authoritative than a generic matched
        # child for operand comparisons. Returning it directly prevents a
        # heading-only child from winning the scalar-candidate tie-breaker.
        return comparison_sections

    topic_heading_bindings = _topic_owned_heading_slot_bindings(parent, slot)
    if topic_heading_bindings:
        return topic_heading_bindings

    investment_summary_bindings = _investment_summary_layout_slot_bindings(parent, slot)
    if investment_summary_bindings:
        return investment_summary_bindings

    recommendation_bindings = _recommendation_conclusion_slot_bindings(parent, slot)
    if recommendation_bindings:
        return recommendation_bindings

    legal_announcement_bindings = _legal_announcement_field_bindings(parent, slot)
    if legal_announcement_bindings:
        return legal_announcement_bindings

    author_byline_bindings = _academic_byline_slot_bindings(parent, slot)
    if author_byline_bindings:
        return author_byline_bindings

    legal_article_bindings = _legal_article_list_bindings(parent, slot)
    if legal_article_bindings:
        return legal_article_bindings

    candidates: list[SlotEvidenceBinding] = []
    matched_child_priorities = {
        str(getattr(child, "id", "") or ""): (
            float(getattr(child, "similarity", 0.0) or 0.0),
            float(getattr(child, "hybrid_score", 0.0) or 0.0),
            float(getattr(child, "vector_similarity", 0.0) or 0.0),
            float(getattr(child, "lexical_score", 0.0) or 0.0),
            -int(getattr(child, "chunk_index", 0) or 0),
        )
        for child in parent.matched_children
        if getattr(child, "id", None)
    }
    matched_child_ids = set(matched_child_priorities)
    available_children = []
    seen_child_ids: set[str] = set()
    for child in (*parent.matched_children, *parent.source_children):
        child_id = str(getattr(child, "id", "") or "")
        if not child_id or child_id in seen_child_ids:
            continue
        seen_child_ids.add(child_id)
        available_children.append(child)
    # A matched child is preferred only after it independently proves the
    # requested property and identity. Similarity/query overlap is never proof.
    for child in sorted(
        available_children,
        key=lambda item: (
            getattr(item, "chunk_index", 0),
            str(getattr(item, "id", "")),
        ),
    ):
        raw = str(getattr(child, "text", "") or "").strip()
        child_scope = _source_context_for_raw(
            parent,
            raw,
            chunk_index=int(getattr(child, "chunk_index", 0) or 0),
        )
        child_property = str(
            getattr(slot, "property", "") or ""
        ).casefold()
        child_raw_key = _binder_compact(raw)
        if (
            child_property in {"heading", "section_identity"}
            and not extract_heading_locators(raw)
        ):
            # A page marker or value line may carry the requested heading in
            # its enclosing context, but it is not itself the structural
            # identity.  Do not let that compatibility child outrank the
            # actual heading source unit.
            continue
        column_match = re.match(
            r"^(?:left|right)\s+column\s*:\s*(?P<body>.+)$",
            raw,
            re.IGNORECASE,
        )
        if column_match is not None:
            column_body_key = _binder_compact(column_match.group("body"))
            requested_subject = str(
                getattr(slot, "subject", "")
                or getattr(slot, "entity_key", "")
                or ""
            ).strip()
            # A column-labelled child owns the entity/property named on that
            # line.  The bounded page context may contain both columns, but
            # it must not make Cedar's child support Beacon (or a target line
            # support an escalation-channel slot).
            if requested_subject and not (
                _binder_compact(requested_subject) in column_body_key
                or _binder_entity_tokens(requested_subject)
                & _binder_entity_tokens(column_match.group("body"))
            ):
                continue
            if _binder_property_anchors(slot) and not any(
                anchor and anchor in column_body_key
                for anchor in _binder_property_anchors(slot)
            ):
                continue
        child_has_anchor = any(
            anchor and anchor in child_raw_key
            for anchor in _binder_property_anchors(slot)
        )
        requested_subject = str(
            getattr(slot, "subject", "")
            or getattr(slot, "entity_key", "")
            or ""
        ).strip()
        if (
            requested_subject
            and child_has_anchor
            and re.search(
                r"\b(?:total|totals|sum|aggregate|overall)\b|รวม|ยอดรวม|ทั้งหมด",
                raw,
                re.IGNORECASE,
            )
            and not (
                _binder_compact(requested_subject) in child_raw_key
                or _binder_entity_tokens(requested_subject)
                & _binder_entity_tokens(raw)
            )
        ):
            # Aggregate source units name their owner on the same line; a
            # broad page context cannot transfer Central's total to the
            # North/South slot.
            continue
        child_has_value_surface = bool(
            ":" in raw
            or "=" in raw
            or re.search(r"\d", raw)
            or (
                child_property in {
                    "answer",
                    "extract",
                    "summary",
                    "comparison",
                }
                and len(raw.split()) > 5
            )
            or (
                child_property == "operand_description"
                and _binder_operand_description_content_unit(slot, raw)
            )
        )
        child_obligation = str(
            getattr(slot, "obligation_kind", "") or ""
        ).casefold()
        child_typed_value = source_surface_matches_value_types(
            slot,
            raw,
            "",
        )
        child_propertyless_content = bool(
            child_property in {
                "answer",
                "extract",
                "summary",
                "comparison",
            }
            and len(raw.split()) > 5
        )
        child_operand_content = bool(
            child_property == "operand_description"
            and _binder_operand_description_content_unit(slot, raw)
        )
        if (
            child_property not in {"heading", "section_identity"}
            and not (
                child_has_anchor
                or child_propertyless_content
                or child_operand_content
                or (
                    child_property
                    in {
                        "time",
                        "duration",
                        "delivery_window",
                        "response_time",
                        "service_target",
                        "retention_period",
                        "archival_period",
                        "month_count",
                    }
                    and child_has_value_surface
                    and child_typed_value
                )
            )
            and child_obligation not in {"bounded_summary", "summary_collection"}
        ):
            # A heading-only or entity-title child may provide retrieval
            # context, but it is not the value/field source unit.  Let the
            # bounded parent-span path pair that heading with the actual
            # requested line instead of certifying the title itself.
            continue
        source_scope = "\n".join(
            value
            for value in (_parent_collection_scope(parent), child_scope)
            if value
        )
        if not raw or not _binder_span_has_explicit_proof(
            slot,
            raw,
            allow_collection_unit=True,
            scope_text=child_scope,
            source_scope_text=source_scope,
            invariant_scope_text=child_scope,
        ):
            continue
        start = (parent.text or "").find(raw)
        end = start + len(raw) if start >= 0 else None
        candidates.append(
            _binding_for_parent_span(
                parent,
                slot,
                raw,
                start if start >= 0 else None,
                end,
                source_unit_id=str(getattr(child, "id", "") or ""),
                binding_kind=(
                    "matched_child"
                    if str(getattr(child, "id", "") or "") in matched_child_ids
                    else "hydrated_child"
                ),
                scope_text=child_scope,
            )
        )

    # Preserve source-unit ownership for layouts where extraction split a
    # label, value, or structural heading across neighboring lines.  A
    # validated structural heading is already the complete identity unit;
    # do not merge it with every value line that inherits the same heading
    # scope, or the scalar ambiguity rule will discard the real heading.
    vertical_layout_bindings = _vertical_layout_slot_bindings(parent, slot)
    if (
        vertical_layout_bindings
        and str(getattr(slot, "property", "") or "").casefold()
        in {"heading", "section_identity"}
    ):
        return vertical_layout_bindings
    candidates.extend(vertical_layout_bindings)

    # Parent expansion is a validated source-unit fallback for a child that
    # matched only a heading or other locator context. It uses exact bounded
    # lines and explicit property/identity proof, never query relevance.
    units = _parent_line_units(parent)
    for unit_index, (raw, start, end, structural_scope) in enumerate(units):
        property_name = str(getattr(slot, "property", "") or "").casefold()
        obligation_kind = str(
            getattr(slot, "obligation_kind", "") or ""
        ).casefold()
        raw_key = _binder_compact(raw)
        if (
            property_name in {"heading", "section_identity"}
            and (
                not extract_heading_locators(raw)
                or not _binder_locator_proof(slot, raw, "")
            )
        ):
            # The enclosing scope may contain the requested section, but a
            # page marker, control sentence, or boundary note is not itself
            # that section's identity source unit.
            continue
        raw_has_property_anchor = any(
            anchor and anchor in raw_key
            for anchor in _binder_property_anchors(slot)
        )
        policy_identity_line = bool(
            property_name in {"policy", "revision"}
            and re.search(
                r"\b(?:policy|revision|version)\s*(?:id|identifier|number)\b",
                raw,
                re.IGNORECASE,
            )
        )
        subject = str(
            getattr(slot, "subject", "")
            or getattr(slot, "entity_key", "")
            or ""
        ).strip()
        identity_scope = _parent_identity_scope(slot, units, start)
        aggregate_line = bool(
            re.search(
                r"\b(?:total|totals|sum|aggregate|overall)\b|รวม|ยอดรวม|ทั้งหมด",
                raw,
                re.IGNORECASE,
            )
        )
        if aggregate_line and subject and not (
            _binder_compact(subject) in raw_key
            or _binder_entity_tokens(subject) & _binder_entity_tokens(raw)
        ):
            # Aggregate labels are self-identifying source units.  Do not
            # carry an earlier record identity into a different entity's
            # total merely because the parent contains all rows.
            continue
        if (
            subject
            and raw_has_property_anchor
            and not (
                _binder_compact(subject) in raw_key
                or _binder_entity_tokens(subject) & _binder_entity_tokens(raw)
            )
            and not identity_scope
        ):
            # A property-labelled line naming another entity cannot be
            # rescued by a broad page/window scope.  Unlabelled values may
            # still use the validated preceding row identity below.
            continue
        if (
            not raw_has_property_anchor
            and not policy_identity_line
            and property_name
            not in {
                "answer",
                "extract",
                "summary",
                "comparison",
                "operand_description",
                "heading",
                "section_identity",
            }
            and obligation_kind != "summary_facet"
        ):
            # Local validation context may mention a requested property on a
            # neighboring line.  That context can prove ownership, but the
            # neighboring heading itself cannot become the value binding.
            continue
        if identity_scope is None:
            subject = str(
                getattr(slot, "subject", "")
                or getattr(slot, "entity_key", "")
                or ""
            ).strip()
            direct_identity = bool(
                subject
                and (
                    _binder_compact(subject) in raw_key
                    or _binder_entity_tokens(subject) & _binder_entity_tokens(raw)
                )
            )
            collection_identity = bool(
                subject
                and _binder_source_identity_proven(
                    subject,
                    _parent_collection_scope(parent),
                )
            )
            if not direct_identity and not collection_identity:
                continue
            # The source line names the requested entity directly, or the
            # bounded document title establishes that identity for a value
            # line that omits it. Keep that title as proof metadata only; it
            # must not widen the local source scope.
            identity_scope = ""
        context_window = _source_context_window(units, unit_index)
        topic_constraints = tuple(
            constraint
            for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
            if str(getattr(constraint, "kind", "") or "").casefold()
            == "scope.topic"
        )
        # For a subjectless scalar, a whole page is too broad for a topic
        # boundary: several independent duration lines may share that page.
        # Use the current structural line (or value itself) as topic proof;
        # retain the wider page only for non-topic diagnostics.
        topic_local_only = bool(
            topic_constraints
        and str(getattr(slot, "obligation_kind", "") or "").casefold()
        in {
            "scalar",
            "coordinated_clause",
            "summary_facet",
            "summary_collection",
            "structural_requirement",
        }
            and not getattr(slot, "subject", None)
            and not getattr(slot, "entity_key", None)
        )
        topic_local_context = ""
        if topic_local_only and unit_index > 0:
            previous_raw = units[unit_index - 1][0]
            if not re.match(r"^(?:page|หน้า)\s*\d+\b", previous_raw, re.IGNORECASE):
                # Keep one adjacent title/label line for compact extracted
                # layouts (``System`` followed by ``Start time: ...``), but
                # never carry a whole page of unrelated scalar values.
                if not re.search(r"\d", previous_raw) and ":" not in previous_raw and "=" not in previous_raw:
                    topic_local_context = previous_raw
        scope_text = "\n".join(
            value
            for value in (
                structural_scope,
                identity_scope,
                topic_local_context if topic_local_only else context_window,
            )
            if value
        )
        source_scope = "\n".join(
            value
            for value in (_parent_collection_scope(parent), scope_text)
            if value
        )
        if not _binder_span_has_explicit_proof(
            slot,
            raw,
            scope_text=scope_text,
            source_scope_text=source_scope,
            invariant_scope_text=scope_text,
        ):
            continue
        source_unit_id = f"{parent.id}:span:{start}:{end}"
        if any(binding.source_unit_id == source_unit_id for binding in candidates):
            continue
        candidates.append(
            _binding_for_parent_span(
                parent,
                slot,
                raw,
                start,
                end,
                source_unit_id=source_unit_id,
                binding_kind="validated_parent_span",
                scope_text=scope_text,
            )
        )

    structured_candidates = _structured_record_slot_bindings(parent, slot)
    if structured_candidates:
        if _slot_requests_aggregate_value(slot):
            source_owned_totals = [
                binding
                for binding in structured_candidates
                if binding.binding_kind == "validated_table_cell" and binding.row_id
            ]
            aggregate_candidates = [
                binding
                for binding in candidates
                if binding.binding_kind not in {"matched_child", "hydrated_child"}
                and re.search(
                    r"\b(?:total|totals|sum|aggregate|overall)\b|รวม|ยอดรวม|ทั้งหมด",
                    binding.effective_surface,
                    re.IGNORECASE,
                )
            ]
            if source_owned_totals:
                candidates = source_owned_totals
            elif aggregate_candidates:
                candidates = aggregate_candidates
            else:
                candidates = list(structured_candidates)
        elif str(getattr(slot, "obligation_kind", "") or "").casefold() in {
            "record_field",
            "comparison_operand_property",
            "comparison_operand_description",
        }:
            # A record projection has one source-owned row/record contract.
            # A generic child can mention the same field name without owning
            # the requested row (for example a standalone ``Status:`` child),
            # so structured bindings take precedence whenever available.
            candidates = list(structured_candidates)
        else:
            # A source-owned table/form row is authoritative even when the
            # planner's compatibility shape is scalar (for example, asking
            # only for a row's status).  A heading child may mention the
            # field label but cannot replace the validated row binding.
            structured_row_bindings = [
                binding
                for binding in structured_candidates
                if binding.row_id or binding.record_id
            ]
            if structured_row_bindings and not _slot_requests_aggregate_value(slot):
                candidates = structured_row_bindings
            else:
                # Keep a genuinely matching child preferred, but never let
                # ordinary parent-line fallback erase structured bindings.
                candidates = [
                    binding
                    for binding in candidates
                    if binding.binding_kind in {"matched_child", "hydrated_child"}
                ]
                candidates.extend(structured_candidates)

    property_name = str(getattr(slot, "property", "") or "").casefold()
    if property_name in {"policy", "revision"}:
        policy_id_candidates = [
            binding
            for binding in candidates
            if re.search(
                r"\b(?:policy|revision|version)\s*(?:id|identifier|number)\b",
                binding.effective_surface,
                re.IGNORECASE,
            )
            and extract_normalized_identifiers(binding.effective_surface)
        ]
        if policy_id_candidates:
            candidates = policy_id_candidates

    # A validated multicolumn pair is a more precise source unit than a
    # retrieval child from the same page.  Keep the complete paired value
    # (including its continuation unit) and discard the page-level child
    # representation so rendering cannot emit a truncated or cross-column
    # duplicate claim.
    multicolumn_candidates = [
        binding
        for binding in candidates
        if binding.binding_kind
        in {"validated_multicolumn_inline", "validated_multicolumn_unit"}
    ]
    if multicolumn_candidates:
        candidates = multicolumn_candidates

    # Hydrated siblings may contain several values of the same broad type
    # (for example multiple durations on one page). Prefer an exact property
    # surface before scalar ambiguity handling. This is lexical source proof,
    # not retrieval relevance: candidates without the requested property stay
    # eligible only when no exact property-labelled unit exists.
    if (_binding_expected_count(slot) or 1) <= 1:
        explicit_property_candidates = [
            binding
            for binding in candidates
            if any(
                anchor and anchor in _binder_compact(binding.effective_surface)
                for anchor in _binder_property_anchors(slot)
            )
        ]
        if explicit_property_candidates:
            candidates = explicit_property_candidates

    candidates = [_narrow_scalar_binding(parent, slot, binding) for binding in candidates]
    unique: list[SlotEvidenceBinding] = []
    seen_units: set[str] = set()
    seen_spans: set[tuple[int, int]] = set()
    for binding in sorted(
        candidates,
        key=lambda item: (
            item.binding_kind not in {"matched_child", "hydrated_child"},
            item.binding_kind != "matched_child",
            item.start_offset is None,
            item.start_offset if item.start_offset is not None else 10**9,
            item.source_unit_id,
        ),
    ):
        if binding.start_offset is not None and binding.end_offset is not None:
            span_key = (binding.start_offset, binding.end_offset)
            if span_key in seen_spans:
                # Matched-child bindings sort first, so a parent line covering
                # the same exact span cannot inflate collection cardinality.
                continue
            seen_spans.add(span_key)
        if binding.source_unit_id in seen_units:
            continue
        seen_units.add(binding.source_unit_id)
        unique.append(binding)

    expected_count = _binding_expected_count(slot)
    if expected_count is not None:
        if len(unique) < expected_count:
            unique = []
        else:
            unique = unique[:expected_count]
    elif (
        len(unique) > 1
        and str(getattr(slot, "property", "") or "").casefold() == "page"
    ):
        # A page marker and a bounded ``page: heading`` pair are two
        # representations of the same locator value, not two competing page
        # answers.  Collapse only when the extracted page number is identical;
        # different page numbers remain ambiguous and fail closed below.
        page_keys = {
            tuple(re.findall(r"(?:page|หน้า)\s*([0-9๐-๙]+)", binding.effective_surface, re.IGNORECASE))
            for binding in unique
        }
        if len(page_keys) == 1 and next(iter(page_keys), ()):
            unique = [
                min(
                    unique,
                    key=lambda binding: (
                        len(binding.effective_surface),
                        binding.start_offset is None,
                        binding.start_offset if binding.start_offset is not None else 10**9,
                    ),
                )
            ]
    elif (
        len(unique) > 1
        and str(getattr(slot, "obligation_kind", "") or "").casefold()
        in {
            "record_field",
            "comparison_operand_property",
            "comparison_operand_description",
        }
        and str(getattr(slot, "expected_cardinality", "") or "").casefold()
        in {"many", "records", "many_records"}
    ):
        # ``many`` is an ownership contract, not a reason to collapse every
        # candidate to one value. Keep distinct row/record source units; the
        # canonical draft will require the same identity set across fields.
        identities = {
            (
                binding.row_id,
                binding.record_id,
                binding.source_unit_id,
            )
            for binding in unique
        }
        if len(identities) != len(unique):
            unique = []
    elif len(unique) > 1:
        if str(getattr(slot, "obligation_kind", "") or "").casefold() in {
            "summary_facet",
            "summary_collection",
        }:
            # A facet/explanation may legitimately retain several
            # source-owned units from one bounded topic. Keep each validated
            # source unit so the canonical draft can preserve every required
            # fact; do not collapse it into an arbitrary ranked winner or
            # treat a multi-unit explanation as a scalar conflict.
            unique = unique
        else:
            matched_unique = [
                binding
                for binding in unique
                if binding.binding_kind == "matched_child"
            ]
            if matched_unique:
                # A scalar obligation may have several already-ranked child
                # candidates from one parent.  Keep the strongest validated child
                # rather than treating a related second hit as a cardinality
                # conflict.  The existing retrieval rank is only a tie-breaker;
                # it does not establish support without the proof checks above.
                unique = [
                    max(
                        matched_unique,
                        key=lambda binding: matched_child_priorities.get(
                            binding.source_unit_id,
                            (0.0, 0.0, 0.0, 0.0, 0),
                        ),
                    )
                ]
            else:
                value_keys = {_binding_value_key(binding) for binding in unique}
                if len(value_keys) > 1:
                    unique = []
                else:
                    unique = unique[:1]

    if unique:
        return tuple(unique)
    if allow_parent_compatibility:
        return (
            SlotEvidenceBinding(
                slot_id=slot.slot_id,
                evidence_id=parent.id,
                source_unit_id=parent.id,
                parent_id=parent.id,
                raw_surface=parent.text,
                document_id=parent.document_id,
                page_start=parent.page_start,
                page_end=parent.page_end,
                start_offset=parent.source_start_offset,
                end_offset=parent.source_end_offset,
                binding_kind="parent_chunk_compatibility",
            ),
        )
    return ()


def _topic_owned_heading_slot_bindings(
    parent: RetrievedParentChunk,
    slot: Any,
) -> tuple[SlotEvidenceBinding, ...]:
    """Resolve an unnamed requested section from its exact topic/value line.

    Queries such as ``Which section states the 5 business-day deadline?`` do
    not contain an ordinal.  The value line is the locator, and its nearest
    active structural heading owns the answer.  Parent-wide topic context is
    deliberately excluded so another section cannot donate its heading.
    """

    if getattr(slot, "obligation_kind", "") == "summary_collection":
        topics = [str(c.value).strip() for c in getattr(slot, "source_constraints", ())
                  if c.kind == "scope.topic" and str(c.value).strip()]
        if not topics:
            return ()
        units = _parent_line_units(parent)
        sections = []
        for index, (heading, start, _end, _scope) in enumerate(units):
            if not _source_scope_boundary(heading) or not all(
                _binder_compact(topic) in _binder_compact(heading) for topic in topics
            ):
                continue
            next_index = next((j for j in range(index + 1, len(units))
                               if _source_scope_boundary(units[j][0])), len(units))
            end = units[next_index][1] if next_index < len(units) else len(parent.text)
            raw = parent.text[start:end].rstrip()
            end = start + len(raw)
            if not _binder_span_has_explicit_proof(
                slot, raw, allow_collection_unit=True, scope_text=heading,
                source_scope_text=_parent_collection_scope(parent), invariant_scope_text=heading,
            ):
                continue
            sections.append(_binding_for_parent_span(
                parent, slot, raw, start, end,
                source_unit_id=f"{parent.id}:span:{start}:{end}",
                binding_kind="validated_parent_span", scope_text=heading,
            ))
        return tuple(sections)
    if str(getattr(slot, "property", "") or "").casefold() not in {
        "heading",
        "section_identity",
    }:
        return ()
    if tuple(getattr(slot, "locator_constraints", ()) or ()):
        return ()
    topics = tuple(
        str(getattr(constraint, "value", "") or "").strip()
        for constraint in tuple(getattr(slot, "source_constraints", ()) or ())
        if str(getattr(constraint, "kind", "") or "").casefold()
        == "scope.topic"
        and str(getattr(constraint, "value", "") or "").strip()
    )
    if not topics:
        return ()
    units = _parent_line_units(parent)
    candidates: dict[str, SlotEvidenceBinding] = {}
    for raw, _start, _end, structural_scope in units:
        if not structural_scope or not any(
            _binder_topic_overlap(topic, raw)
            or _binder_compact(topic) in _binder_compact(raw)
            for topic in topics
        ):
            continue
        heading = next(
            (
                (line, start, end)
                for line, start, end, _scope in reversed(units)
                if end <= _start
                and _binder_compact(line) == _binder_compact(structural_scope)
                and extract_heading_locators(line)
            ),
            None,
        )
        if heading is None:
            continue
        heading_text, heading_start, heading_end = heading
        scope_text = f"{heading_text}\n{raw}"
        if not _binder_span_has_explicit_proof(
            slot,
            heading_text,
            scope_text=scope_text,
            source_scope_text=scope_text,
            invariant_scope_text=scope_text,
        ):
            continue
        candidates[_binder_compact(heading_text)] = _binding_for_parent_span(
            parent,
            slot,
            heading_text,
            heading_start,
            heading_end,
            source_unit_id=(
                f"{parent.id}:topic-heading:{heading_start}:{heading_end}"
            ),
            binding_kind="validated_topic_owned_heading",
            scope_text=scope_text,
        )
    return tuple(candidates.values()) if len(candidates) == 1 else ()


def _bind_parent_slots(
    parent: RetrievedParentChunk,
    slots: Sequence[Any],
    *,
    allow_parent_compatibility: bool = False,
    known_document_ids: set[str] | None = None,
) -> RetrievedParentChunk:
    effective_known_doc_ids: set[str] = (
        set(known_document_ids) if known_document_ids is not None else set()
    )
    parent_doc_id = str(getattr(parent, "document_id", "") or "").strip()
    if parent_doc_id:
        effective_known_doc_ids.add(parent_doc_id)
    for s in slots:
        slot_id = str(getattr(s, "slot_id", "") or "")
        if slot_id.startswith("slot-summary-") and getattr(s, "entity_key", None):
            effective_known_doc_ids.add(str(s.entity_key).strip())

    bindings = list(parent.slot_evidence_bindings)
    for slot in slots:
        if _is_document_scoped_slot(slot, known_document_ids=effective_known_doc_ids):
            slot_entity_key = str(getattr(slot, "entity_key", "") or "").strip()
            if parent_doc_id != slot_entity_key:
                slot_id = getattr(slot, "slot_id", None)
                bindings = [
                    binding
                    for binding in bindings
                    if binding.slot_id != slot_id
                ]
                continue
        structural_bindings = _structural_slice_slot_bindings(parent, slot)
        if structural_bindings:
            # A later navigation pass can expand a previously bound semantic
            # fragment. Upgrade only this locator slot, retaining other slots.
            bindings = [binding for binding in bindings if binding.slot_id != slot.slot_id]
            bindings.extend(structural_bindings)
            continue
        if any(
            binding.slot_id == slot.slot_id
            and binding.binding_kind != "parent_chunk_compatibility"
            for binding in bindings
        ):
            continue
        # A diagnostic compatibility hint may be replaced by a real child or
        # validated parent-span binding when a later acquisition pass provides
        # one. It never blocks authoritative upgrade.
        bindings = [
            binding
            for binding in bindings
            if not (
                binding.slot_id == slot.slot_id
                and binding.binding_kind == "parent_chunk_compatibility"
            )
        ]
        new_bindings = _slot_binding_for_parent(
            parent,
            slot,
            allow_parent_compatibility=allow_parent_compatibility,
            known_document_ids=effective_known_doc_ids,
        )
        bindings.extend(new_bindings)
    return replace(
        parent,
        slot_evidence_bindings=merge_slot_bindings(bindings),
    )


def _candidate_lineage_fields(
    slot_parents: dict[str, Sequence[RetrievedParentChunk]],
    bound_parents: Sequence[RetrievedParentChunk],
) -> dict[str, tuple[Any, ...]]:
    """Describe candidate loss without changing any binding decision."""

    gated_pairs: list[tuple[str, tuple[str, ...]]] = []
    matched_by_parent: dict[str, tuple[str, ...]] = {}
    active_by_parent: dict[str, tuple[str, ...]] = {}
    rejection_pairs: list[tuple[str, str]] = []
    bound_slot_ids = {
        binding.slot_id
        for parent in bound_parents
        for binding in _authoritative_parent_bindings(parent)
        if binding.slot_id
    }
    for slot_id in sorted(slot_parents):
        parents = list(slot_parents[slot_id])
        parent_ids = tuple(dict.fromkeys(parent.id for parent in parents))
        gated_pairs.append((slot_id, parent_ids))
        for parent in parents:
            matched_by_parent[parent.id] = tuple(
                dict.fromkeys(
                    str(getattr(child, "id", "") or "")
                    for child in parent.matched_children
                    if getattr(child, "id", None)
                )
            )
            active_by_parent[parent.id] = tuple(
                dict.fromkeys(
                    str(getattr(child, "id", "") or "")
                    for child in parent.source_children
                    if getattr(child, "id", None)
                )
            )
        if slot_id in bound_slot_ids:
            continue
        if not parents:
            reason = "no_gated_parent"
        elif not any(
            parent.matched_children
            or parent.source_children
            or parent.structural_slice_id
            for parent in parents
        ):
            reason = "no_candidate_source_units"
        elif not any(parent.source_children for parent in parents):
            reason = (
                "no_active_source_children_and_matched_units_failed_slot_contract"
            )
        else:
            reason = "source_units_failed_slot_contract"
        rejection_pairs.append((slot_id, reason))
    return {
        "per_slot_gated_parent_ids": tuple(gated_pairs),
        "per_parent_matched_child_ids": tuple(sorted(matched_by_parent.items())),
        "per_parent_active_source_child_ids": tuple(sorted(active_by_parent.items())),
        "per_slot_binding_rejection_reason": tuple(rejection_pairs),
    }


def _merge_candidate_parent_units(
    groups: Sequence[Sequence[RetrievedParentChunk]],
) -> list[RetrievedParentChunk]:
    """Merge one physical parent without losing query-specific child hits."""

    merged: list[RetrievedParentChunk] = []
    positions: dict[str, int] = {}

    def merge_children(*values: Sequence[Any]) -> list[Any]:
        children: list[Any] = []
        seen: set[str] = set()
        for sequence in values:
            for child in sequence:
                child_id = str(getattr(child, "id", "") or "")
                if not child_id or child_id in seen:
                    continue
                seen.add(child_id)
                children.append(child)
        return children

    for group in groups:
        for candidate in group:
            position = positions.get(candidate.id)
            if position is None:
                positions[candidate.id] = len(merged)
                merged.append(candidate)
                continue
            current = merged[position]
            merged[position] = replace(
                current,
                best_child_similarity=max(
                    current.best_child_similarity,
                    candidate.best_child_similarity,
                ),
                best_vector_similarity=max(
                    current.best_vector_similarity,
                    candidate.best_vector_similarity,
                ),
                best_lexical_score=max(
                    current.best_lexical_score,
                    candidate.best_lexical_score,
                ),
                best_hybrid_score=max(
                    current.best_hybrid_score,
                    candidate.best_hybrid_score,
                ),
                matched_children=merge_children(
                    current.matched_children,
                    candidate.matched_children,
                ),
                source_children=merge_children(
                    current.source_children,
                    candidate.source_children,
                ),
                evidence_slot_ids=merge_slot_ids(
                    current.evidence_slot_ids,
                    candidate.evidence_slot_ids,
                ),
                slot_evidence_bindings=merge_slot_bindings(
                    current.slot_evidence_bindings,
                    candidate.slot_evidence_bindings,
                ),
            )
    return merged


def _trace_lineage_or(
    trace: SlotAcquisitionTrace | None,
    fallback: dict[str, tuple[Any, ...]],
) -> dict[str, tuple[Any, ...]]:
    """Preserve the earliest acquisition snapshot across fail-closed steps."""

    if trace is None:
        return fallback

    def merge_id_pairs(
        existing_pairs: Sequence[tuple[str, tuple[str, ...]]],
        fallback_pairs: Sequence[tuple[str, tuple[str, ...]]],
    ) -> tuple[tuple[str, tuple[str, ...]], ...]:
        merged: dict[str, tuple[str, ...]] = dict(fallback_pairs)
        for key, values in existing_pairs:
            merged[key] = tuple(
                dict.fromkeys((*values, *merged.get(key, ())))
            )
        return tuple(sorted(merged.items()))

    gated = merge_id_pairs(
        trace.per_slot_gated_parent_ids,
        fallback["per_slot_gated_parent_ids"],
    )
    matched = merge_id_pairs(
        trace.per_parent_matched_child_ids,
        fallback["per_parent_matched_child_ids"],
    )
    active = merge_id_pairs(
        trace.per_parent_active_source_child_ids,
        fallback["per_parent_active_source_child_ids"],
    )
    existing_rejections = dict(trace.per_slot_binding_rejection_reason)
    fallback_rejections = dict(fallback["per_slot_binding_rejection_reason"])
    previously_bound_slot_ids = {
        binding.slot_id
        for binding in trace.canonical_evidence_slices
        if binding.slot_id
    }
    rejections: dict[str, str] = {}
    for slot_id in sorted(existing_rejections.keys() | fallback_rejections.keys()):
        if slot_id in existing_rejections:
            rejections[slot_id] = existing_rejections[slot_id]
        elif slot_id in previously_bound_slot_ids:
            rejections[slot_id] = "required_peer_slot_unavailable_fail_closed"
        else:
            rejections[slot_id] = fallback_rejections[slot_id]
    return {
        "per_slot_gated_parent_ids": gated,
        "per_parent_matched_child_ids": matched,
        "per_parent_active_source_child_ids": active,
        "per_slot_binding_rejection_reason": tuple(rejections.items()),
    }


_OLDER_TEMPORAL_OPERANDS = frozenset({"old", "older", "previous"})
_NEWER_TEMPORAL_OPERANDS = frozenset({"current", "new", "newer", "latest"})


def _temporal_operand_role(value: str | None) -> str | None:
    key = " ".join(str(value or "").casefold().split())
    if key in _OLDER_TEMPORAL_OPERANDS:
        return "older"
    if key in _NEWER_TEMPORAL_OPERANDS:
        return "newer"
    return None


def _parent_effective_date_key(parent: RetrievedParentChunk) -> str | None:
    match = re.search(
        r"\beffective\s+date\s*[:=]?\s*"
        r"(?P<date>\d{4}(?:[-/]?\d{2}){2})\b|"
        r"\bวันที่(?:มีผล|เริ่มใช้)\s*[:=]?\s*"
        r"(?P<thai_date>\d{4}(?:[-/]?\d{2}){2})\b",
        normalize_known_ocr_artifacts(parent.text or ""),
        re.IGNORECASE,
    )
    if match is None:
        return None
    value = match.group("date") or match.group("thai_date") or ""
    digits = "".join(re.findall(r"\d", value))
    return digits if len(digits) == 8 else None


def _temporal_description_surface(parent: RetrievedParentChunk) -> tuple[str, int, int]:
    """Return the first bounded dated record section, never the whole parent."""

    text = parent.text or ""
    lines = list(re.finditer(r"[^\r\n]+", text))
    selected: list[re.Match[str]] = []
    seen_page = False
    for match in lines:
        line = match.group(0).strip()
        if re.match(r"^(?:page|หน้า)\s*\d+\b", line, re.IGNORECASE):
            if seen_page:
                break
            seen_page = True
        selected.append(match)
    if not selected:
        return text, 0, len(text)
    start = selected[0].start()
    end = selected[-1].end()
    return text[start:end].strip(), start, end


def _bind_temporal_relative_comparison_slots(
    parents: Sequence[RetrievedParentChunk],
    slots: Sequence[Any],
) -> list[RetrievedParentChunk]:
    """Bind old/current roles only from a unique effective-date ordering."""

    role_slots = [
        slot for slot in slots if _temporal_operand_role(getattr(slot, "subject", None))
    ]
    roles = {
        _temporal_operand_role(getattr(slot, "subject", None))
        for slot in role_slots
    }
    if roles != {"older", "newer"}:
        return list(parents)
    dated = [
        (date_key, parent)
        for parent in parents
        if (date_key := _parent_effective_date_key(parent)) is not None
        and any(
            _binder_source_scope_proven(
                slot,
                parent.text,
                _parent_collection_scope(parent),
            )
            for slot in role_slots
        )
    ]
    distinct_dates = sorted({date for date, _parent in dated})
    if len(distinct_dates) < 2:
        return list(parents)
    extremes = {"older": distinct_dates[0], "newer": distinct_dates[-1]}
    if any(
        sum(date == target for date, _parent in dated) != 1
        for target in extremes.values()
    ):
        return list(parents)

    selected_by_role = {
        role: next(parent for date, parent in dated if date == target)
        for role, target in extremes.items()
    }
    output = list(parents)
    position_by_id = {parent.id: index for index, parent in enumerate(output)}
    for role, selected_parent in selected_by_role.items():
        bindings = list(selected_parent.slot_evidence_bindings)
        for slot in role_slots:
            if _temporal_operand_role(getattr(slot, "subject", None)) != role:
                continue
            property_name = str(getattr(slot, "property", "") or "").casefold()
            if property_name == "operand_description":
                surface, start, end = _temporal_description_surface(selected_parent)
                if not surface:
                    continue
                bindings.append(
                    _binding_for_parent_span(
                        selected_parent,
                        slot,
                        surface,
                        start,
                        end,
                        source_unit_id=(
                            f"{selected_parent.id}:temporal-role:{role}:{start}:{end}"
                        ),
                        binding_kind="validated_temporal_role_section",
                        scope_text=surface,
                        entity_key_override=str(getattr(slot, "subject", "") or role),
                    )
                )
                continue
            relaxed = replace(
                slot,
                subject=None,
                entity_key=None,
                invariants=tuple(
                    invariant
                    for invariant in tuple(getattr(slot, "invariants", ()) or ())
                    if not (
                        str(getattr(invariant, "kind", "") or "").casefold()
                        == "entity"
                        and _temporal_operand_role(
                            str(getattr(invariant, "value", "") or "")
                        )
                    )
                ),
            )
            bindings.extend(
                replace(
                    binding,
                    entity_key=str(getattr(slot, "subject", "") or role),
                )
                for binding in _slot_binding_for_parent(selected_parent, relaxed)
            )
        output[position_by_id[selected_parent.id]] = replace(
            selected_parent,
            slot_evidence_bindings=merge_slot_bindings(bindings),
        )
    return output


def annotate_result_with_slot_plan(
    result: RerankedResult,
    plan: EvidenceSlotPlan,
) -> RerankedResult:
    """Attach requirement ownership without changing evidence qualification."""

    if not plan.slots:
        return result
    parent_chunks: list[RetrievedParentChunk] = []
    candidate_parents = _bind_temporal_relative_comparison_slots(
        result.parent_chunks,
        plan.required_slots,
    )
    application_slot_ids = {
        slot.slot_id
        for slot in plan.required_slots
        if application_collection_category(slot) is not None
    }
    known_doc_ids = {
        str(getattr(parent, "document_id", "") or "").strip()
        for parent in candidate_parents
        if getattr(parent, "document_id", None)
    }
    if result.slot_acquisition_trace is None:
        for parent in candidate_parents:
            # Legacy parent evidence_slot_ids are diagnostic only. Every
            # active plan must prove ownership through a real binding.
            bound_parent = _bind_parent_slots(
                parent,
                plan.required_slots,
                allow_parent_compatibility=False,
                known_document_ids=known_doc_ids,
            )
            preserves_application_proof = bool(
                application_slot_ids.intersection(bound_parent.evidence_slot_ids)
            )
            if _authoritative_parent_bindings(bound_parent) or preserves_application_proof:
                parent_chunks.append(bound_parent)
    else:
        parent_chunks = [
            parent
            for parent in candidate_parents
            if _authoritative_parent_bindings(parent)
            or application_slot_ids.intersection(parent.evidence_slot_ids)
        ]

    # A named exact collection cannot choose arbitrarily between conflicting
    # complete source lists. Identical repeats are harmless; differing member
    # sets remove that slot's authority and use the existing missing-slot gate.
    for slot in plan.required_slots:
        if scalar_bindings_have_conflicting_numbers(slot, (
            binding for parent in parent_chunks for binding in parent.slot_evidence_bindings
        )):
            parent_chunks = [replace(parent, slot_evidence_bindings=tuple(
                binding for binding in parent.slot_evidence_bindings if binding.slot_id != slot.slot_id
            )) for parent in parent_chunks]
        if not any(c.kind == "scope.collection" for c in slot.source_constraints):
            continue
        member_sets = {
            frozenset(_binder_compact(b.raw_surface) for b in parent.slot_evidence_bindings if b.slot_id == slot.slot_id)
            for parent in parent_chunks
            if any(b.slot_id == slot.slot_id for b in parent.slot_evidence_bindings)
        }
        if len(member_sets) > 1:
            parent_chunks = [replace(parent, slot_evidence_bindings=tuple(
                b for b in parent.slot_evidence_bindings if b.slot_id != slot.slot_id
            )) for parent in parent_chunks]

    # When one captured source unit proves every required obligation, prefer
    # that complete ownership group over partial matches from other
    # documents.  This is especially important for record lookups with a
    # non-unique filter (for example two unrelated registers both containing
    # ``Pending``): fields must remain paired to one validated row/record.
    # In document summary / document coverage, complete_parent_ids single-record
    # pruning must never discard other documents' chunks.
    is_document_coverage_or_summary = bool(
        result.decision in {"document_coverage", "document_coverage_salient_subset"}
        or getattr(plan, "coverage_mode", None) in {"bounded_summary", "full_summary"}
        or getattr(result, "coverage_mode", None) in {"bounded_summary", "full_summary"}
        or getattr(plan, "effective_intent", None) in {
            QueryIntent.DOCUMENT_SUMMARY,
            QueryIntent.DOCUMENT_SUMMARY.value,
            "DOCUMENT_SUMMARY",
        }
        or any(getattr(s, "property", None) == "summary" for s in plan.required_slots)
        or any(
            getattr(s, "obligation_kind", None) in {"bounded_summary", "summary_collection"}
            for s in plan.required_slots
        )
    )
    if not is_document_coverage_or_summary:
        required_slot_ids = {
            slot.slot_id
            for slot in plan.required_slots
            if getattr(slot, "slot_id", None)
        }
        complete_parent_ids = {
            parent.id
            for parent in parent_chunks
            if required_slot_ids
            and required_slot_ids.issubset(
                {
                    binding.slot_id
                    for binding in _authoritative_parent_bindings(parent)
                }
            )
        }
        if complete_parent_ids:
            parent_chunks = [
                parent
                for parent in parent_chunks
                if parent.id in complete_parent_ids
                or application_slot_ids.intersection(parent.evidence_slot_ids)
            ]

    states: list[SlotEvidenceState] = []
    for slot in plan.required_slots:
        evidence_ids = tuple(
            parent.id
            for parent in parent_chunks
            if any(
                binding.slot_id == slot.slot_id
                for binding in _authoritative_parent_bindings(parent)
            )
        )
        states.append(
            SlotEvidenceState(
                slot_id=slot.slot_id,
                status=(
                    SlotStatus.ACQUIRED
                    if evidence_ids
                    else SlotStatus.UNAVAILABLE
                ),
                evidence_ids=evidence_ids,
                decision=result.decision,
                retrieval_query=slot.retrieval_query,
            )
        )
    indexed = _index_slot_bindings(parent_chunks)
    lineage = _trace_lineage_or(
        result.slot_acquisition_trace,
        _candidate_lineage_fields(
            {slot.slot_id: candidate_parents for slot in plan.required_slots},
            indexed,
        ),
    )
    missing_ids = {
        slot.slot_id
        for slot in plan.required_slots
        if not any(
            binding.slot_id == slot.slot_id
            for parent in indexed
            for binding in _authoritative_parent_bindings(parent)
        )
    }
    if plan.overflowed:
        states = [
            replace(
                state,
                status=SlotStatus.UNAVAILABLE,
                evidence_ids=(),
            )
            for state in states
        ]
        return replace(
            result,
            parent_chunks=[],
            surviving_texts=[],
            decision="required_slot_unavailable",
            slot_acquisition_trace=SlotAcquisitionTrace(
                states=tuple(states),
                acquisition_path="required_slot_unavailable",
                deduplicated_evidence_ids=tuple(parent.id for parent in indexed),
                canonical_evidence_slices=tuple(
                    binding
                    for parent in indexed
                    for binding in _authoritative_parent_bindings(parent)
                ),
                **lineage,
            ),
        )
    if missing_ids:
        states = [
            replace(
                state,
                status=(
                    SlotStatus.UNAVAILABLE
                    if state.slot_id in missing_ids
                    else state.status
                ),
                evidence_ids=(
                    ()
                    if state.slot_id in missing_ids
                    else state.evidence_ids
                ),
            )
            for state in states
        ]
        is_summary_coverage = bool(
            plan.operation == "summarize"
            and plan.completeness_policy == "all_required"
            and not any(
                str(getattr(s, "obligation_kind", "") or "").casefold()
                in {"structural_locator", "summary_facet", "summary_collection"}
                or bool(getattr(s, "locator_constraints", ()))
                for s in plan.required_slots
            )
            and (
                getattr(plan, "coverage_mode", None)
                in {
                    "summary_topic_salient_coverage",
                    "salient_coverage",
                    "document_coverage_salient_subset",
                }
                or getattr(plan, "decomposition_reason", None)
                == "summary_topic_salient_coverage"
                or (
                    len(plan.required_slots) >= 2
                    and all(
                        str(getattr(s, "property", "") or "").casefold()
                        in {
                            "summary",
                            "details",
                            "ภาพรวม",
                            "รายละเอียด",
                            "overview",
                            "content",
                            "extract",
                        }
                        for s in plan.required_slots
                    )
                )
            )
        )
        if is_summary_coverage:
            # Keep only sources that already proved ownership of at least one
            # requested slot. Unbound retrieval candidates cannot establish
            # coverage for missing summary topics.
            surviving = parent_chunks
            if not surviving:
                return replace(
                    result,
                    parent_chunks=[],
                    surviving_texts=[],
                    decision="required_slot_unavailable",
                    slot_acquisition_trace=SlotAcquisitionTrace(
                        states=tuple(states),
                        acquisition_path="required_slot_unavailable",
                        deduplicated_evidence_ids=tuple(parent.id for parent in indexed),
                        canonical_evidence_slices=tuple(
                            binding
                            for parent in indexed
                            for binding in _authoritative_parent_bindings(parent)
                        ),
                        **lineage,
                    ),
                )
            new_surviving = list(surviving)
            indexed = _index_slot_bindings(new_surviving)
            surviving_texts = [
                _canonical_parent_context(parent, require_authoritative=True)
                for parent in indexed
            ]
            return replace(
                result,
                parent_chunks=new_surviving,
                surviving_texts=surviving_texts,
                decision="summary_partial_coverage",
                slot_acquisition_trace=SlotAcquisitionTrace(
                    states=tuple(states),
                    acquisition_path="summary_partial_coverage",
                    deduplicated_evidence_ids=tuple(parent.id for parent in indexed),
                    canonical_evidence_slices=tuple(
                        binding
                        for parent in indexed
                        for binding in _authoritative_parent_bindings(parent)
                    ),
                    **lineage,
                ),
            )
        return replace(
            result,
            parent_chunks=[],
            surviving_texts=[],
            decision="required_slot_unavailable",
            slot_acquisition_trace=SlotAcquisitionTrace(
                states=tuple(states),
                acquisition_path="required_slot_unavailable",
                deduplicated_evidence_ids=tuple(parent.id for parent in indexed),
                canonical_evidence_slices=tuple(
                    binding
                    for parent in indexed
                    for binding in _authoritative_parent_bindings(parent)
                ),
                **lineage,
            ),
        )
    trace = SlotAcquisitionTrace(
        states=tuple(states),
        deduplicated_evidence_ids=tuple(parent.id for parent in indexed),
        acquisition_path={
            "comparison_subject_property_matrix": "comparison_slots",
            "coordinated_requirements": "coordinated_slots",
            "record_fields": "record_field_slots",
            "summary_facets": "summary_facet_slots",
            "bounded_summary_count": "bounded_summary_slots",
            "structural_requirement": "structural_slots",
            "structural_requirements": "structural_slots",
            "coordinated_locator_requirements": "coordinated_locator_slots",
            "policy_obligations": "policy_obligation_slots",
        }.get(plan.decomposition_reason, "legacy_single_query"),
        canonical_evidence_slices=tuple(
            binding
            for parent in indexed
            for binding in _authoritative_parent_bindings(parent)
        ),
        **lineage,
    )
    return replace(
        result,
        parent_chunks=indexed,
        surviving_texts=[
            _canonical_parent_context(parent, require_authoritative=True)
            for parent in indexed
        ],
        slot_acquisition_trace=trace,
    )


def _evidence_candidates(
    parent_results: List[RetrievedParentChunk],
    query_text: str,
    *,
    score_threshold: float,
) -> tuple[List[RetrievedParentChunk], str]:
    """Apply the common evidence gate before any context reaches an LLM.

    Exact identifier questions require both the normalized identifier in the
    retrieved document text and the configured retrieval score floor. Other
    questions require the score floor alone. Raw reranker scores are excluded
    because they are ranking signals, not calibrated confidence probabilities.
    """

    query_locators = extract_query_locators(query_text)
    if query_locators:
        # Match the locator kind as well as its number.  This deliberately
        # rejects both ``ข้อ 5`` and an OCR fragment ending at ``หมวดที่`` as
        # evidence for a ``หมวดที่ 5`` question.
        expected = {(locator.kind, locator.value) for locator in query_locators}
        matched = []
        covered: set[tuple[str, str]] = set()
        for parent in parent_results:
            available = {
                (locator.kind, locator.value)
                for locator in _extract_heading_locators(parent.text)
            }
            overlap = expected & available
            if overlap and _retrieval_evidence_score(parent) >= score_threshold:
                matched.append(parent)
                covered.update(overlap)
        if not expected.issubset(covered):
            kinds = {locator.kind for locator in query_locators}
            reason = (
                "section_selector_not_found"
                if kinds == {"section"}
                else "structured_selector_not_found"
            )
            return [], reason
        return matched, "structured_selector_match"

    query_identifiers = extract_normalized_identifiers(query_text)
    if query_identifiers:
        matched: List[RetrievedParentChunk] = []
        covered_identifiers: set[str] = set()
        for parent in parent_results:
            overlap = query_identifiers & extract_normalized_identifiers(parent.text)
            if (
                overlap
                and _retrieval_evidence_score(parent) >= score_threshold
            ):
                matched.append(parent)
                covered_identifiers.update(overlap)

        if not query_identifiers.issubset(covered_identifiers):
            return [], "identifier_not_found"
        return matched, "identifier_match"

    qualified = [
        parent
        for parent in parent_results
        if _retrieval_evidence_score(parent) >= score_threshold
    ]
    return qualified, "retrieval_score"


def _extract_heading_locators(text: str):
    """Return locators that are structurally positioned as headings.

    A locator mentioned in ordinary prose (for example, ``see section 5``)
    is not an anchor. Without ingestion-time structure metadata, only a
    marker-first line is trustworthy enough to open adjacent section context.
    """

    return extract_heading_locators(text)


def _contains_comparison_operand(text: str, operand: str) -> bool:
    """Conservatively prove that a comparison source names its operand."""

    operand_identifiers = extract_normalized_identifiers(operand)
    if operand_identifiers:
        return operand_identifiers.issubset(
            extract_normalized_identifiers(text)
        )
    operand_locators = {
        (locator.kind, locator.value)
        for locator in extract_query_locators(operand)
    }
    if operand_locators:
        text_locators = {
            (locator.kind, locator.value)
            for locator in extract_query_locators(text)
        }
        return operand_locators.issubset(text_locators)

    tokens = re.findall(r"[0-9a-z\u0e00-\u0e7f]+", operand.casefold())
    if not tokens:
        return False
    boundary_class = r"0-9a-z\u0e00-\u0e7f"
    pattern = (
        rf"(?<![{boundary_class}])"
        + rf"[^{boundary_class}]+".join(re.escape(token) for token in tokens)
        + rf"(?![{boundary_class}])"
    )
    if re.search(pattern, text.casefold()) is not None:
        return True
    return _contains_ordered_comparison_tokens(text, operand)


_COMPARISON_PROPERTY_FUNCTION_TOKENS = frozenset(
    {
        "data",
        "detail",
        "details",
        "field",
        "fields",
        "information",
        "service",
        "value",
        "values",
        "ข้อมูล",
        "รายละเอียด",
        "ค่า",
    }
)


def _contains_comparison_property(text: str, property_name: str) -> bool:
    """Require a source-owned dimension label before a slot is acquired."""

    if not property_name or property_name.casefold() in {
        "comparison",
        "operand_description",
    }:
        # An open-ended comparison has no requested dimension label.  Its
        # operand identity and substantive source-unit proof are enforced by
        # _contains_comparison_operand and the authoritative slot binder.
        # Requiring this internal planner name in source text rejects every
        # otherwise valid open comparison before binding can run.
        return True
    source_tokens = set(_comparison_word_tokens(text))
    property_tokens = [
        token
        for token in _comparison_word_tokens(property_name.replace("_", " "))
        if token not in _COMPARISON_FUNCTION_TOKENS
        and token not in _COMPARISON_PROPERTY_FUNCTION_TOKENS
    ]
    return bool(property_tokens) and any(
        token in source_tokens for token in property_tokens
    )


_COMPARISON_FUNCTION_TOKENS = frozenset(
    {
        "การ",
        "ความ",
        "ของ",
        "ที่",
        "และ",
        "หรือ",
        "กับ",
        "ใน",
        "สำหรับ",
        "เป็น",
        "แบบ",
        "นี้",
        "นั้น",
        "จาก",
        "ต่อ",
        "ตาม",
        "ได้",
        "ให้",
    }
)


def _comparison_word_tokens(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFC", text or "").casefold()
    try:
        from pythainlp.tokenize import word_tokenize

        raw_tokens = word_tokenize(
            normalized,
            engine="newmm",
            keep_whitespace=False,
        )
    except Exception:
        raw_tokens = re.findall(
            r"[0-9a-z\u0e00-\u0e7f]+",
            normalized,
        )
    return tuple(
        token
        for token in raw_tokens
        if re.fullmatch(r"[0-9a-z\u0e00-\u0e7f]+", token)
    )


@lru_cache(maxsize=256)
def _comparison_operand_tokens(operand: str) -> tuple[str, ...]:
    tokens = _comparison_word_tokens(operand)
    meaningful = tuple(
        token for token in tokens if token not in _COMPARISON_FUNCTION_TOKENS
    )
    return meaningful or tokens


def _contains_ordered_comparison_tokens(text: str, operand: str) -> bool:
    """Allow safe Thai word-boundary variation without fuzzy matching."""

    expected = _comparison_operand_tokens(operand)
    available = _comparison_word_tokens(text)
    if not expected or not available:
        return False

    positions: list[int] = []
    cursor = 0
    for token in expected:
        try:
            index = available.index(token, cursor)
        except ValueError:
            return False
        positions.append(index)
        cursor = index + 1
    # Keep all proof tokens in a bounded local source window. This accepts
    # Thai grammatical/layout variation but does not join unrelated sections
    # across an entire parent document.
    return positions[-1] - positions[0] <= max(12, len(expected) * 6)


def _comparison_operand_is_specific(operand: str) -> bool:
    """Reject labels too short to prove ownership of retrieved evidence."""

    compact = re.sub(
        r"[^0-9a-z\u0e00-\u0e7f]+",
        "",
        operand.casefold(),
    )
    if extract_normalized_identifiers(operand) or extract_query_locators(operand):
        return True
    return len(compact) >= 3


def _retrieval_evidence_score(parent: RetrievedParentChunk) -> float:
    """Return the strongest unweighted retrieval signal for evidence gating.

    Hybrid SQL scales a dense-only hit by 0.65, so gating only on the final
    weighted score can reject a valid cosine match. Reranking still sees the
    hybrid ordering; this function is used only for the fail-closed evidence
    decision.
    """

    return max(
        parent.best_child_similarity,
        parent.best_vector_similarity,
        parent.best_lexical_score,
    )


def _select_overview_coverage(
    parents: List[RetrievedParentChunk],
    *,
    limit: int,
) -> List[RetrievedParentChunk]:
    """Select trustworthy, page-diverse evidence for document overviews.

    Structural-topic qualification happens before page coverage so an OCR
    footer or a mid-sentence parent boundary cannot become a deterministic
    overview bullet.  If any linked document has no reliable structural topic,
    raw page coverage is retained for the strictly grounded LLM fallback.
    """

    if limit <= 0 or not parents:
        return []

    ranked_index = {id(parent): index for index, parent in enumerate(parents)}
    document_order: dict[str, int] = {}
    raw_by_document: dict[str, list[RetrievedParentChunk]] = {}
    qualified_by_document: dict[str, list[RetrievedParentChunk]] = {}
    numbered_by_document: dict[str, list[RetrievedParentChunk]] = {}
    for parent in parents:
        document_order.setdefault(parent.document_id, len(document_order))
        raw_by_document.setdefault(parent.document_id, []).append(parent)
        topics = extract_overview_topics(parent.text)
        if topics:
            qualified_by_document.setdefault(parent.document_id, []).append(parent)
            if any(is_numbered_overview_topic(topic) for topic in topics):
                numbered_by_document.setdefault(parent.document_id, []).append(parent)

    # Deterministic extraction is safe only when every linked document can
    # contribute at least one reliable topic. Otherwise preserve raw coverage;
    # build_document_overview_response() will return None for the unqualified
    # context and generation will continue through the grounded LLM path.
    use_qualified = all(
        qualified_by_document.get(document_id)
        for document_id in document_order
    )
    if use_qualified:
        by_document: dict[str, list[RetrievedParentChunk]] = {}
        for document_id in document_order:
            seen_topic_keys: set[str] = set()
            unique_parents: list[RetrievedParentChunk] = []
            # Prefer a document's numbered structure and retain explicit
            # Markdown headings. A cover-page bullet is title-like but is not
            # automatically a peer section once numbered structure exists.
            numbered_candidates = numbered_by_document.get(document_id, [])
            document_candidates = (
                numbered_candidates
                + [
                    parent
                    for parent in qualified_by_document[document_id]
                    if parent not in numbered_candidates
                    and _MARKDOWN_HEADING_LINE_RE.search(parent.text)
                ]
                if numbered_candidates
                else qualified_by_document[document_id]
            )
            for parent in document_candidates:
                topic_keys = {
                    overview_topic_key(topic)
                    for topic in extract_overview_topics(parent.text)
                }
                topic_keys.discard("")
                if topic_keys and topic_keys.issubset(seen_topic_keys):
                    continue
                unique_parents.append(parent)
                seen_topic_keys.update(topic_keys)
            by_document[document_id] = unique_parents
    else:
        by_document = raw_by_document

    selected: list[RetrievedParentChunk] = []
    selected_object_ids: set[int] = set()
    selected_by_document: dict[str, list[RetrievedParentChunk]] = {
        document_id: [] for document_id in document_order
    }

    # Allocate one slot per document per pass. This prevents one long document
    # from consuming all remaining overview slots after every document receives
    # its first representative topic.
    while len(selected) < limit:
        made_progress = False
        for document_id in document_order:
            remaining = [
                parent
                for parent in by_document.get(document_id, [])
                if id(parent) not in selected_object_ids
            ]
            if not remaining:
                continue

            chosen_for_document = selected_by_document[document_id]
            if not chosen_for_document:
                chosen = min(
                    remaining,
                    key=lambda parent: (
                        parent.page_start is None,
                        parent.page_start
                        if parent.page_start is not None
                        else 10**9,
                        ranked_index[id(parent)],
                    ),
                )
            else:
                chosen_pages = [
                    parent.page_start
                    for parent in chosen_for_document
                    if parent.page_start is not None
                ]

                def coverage_score(
                    parent: RetrievedParentChunk,
                ) -> tuple[float, int]:
                    if parent.page_start is None or not chosen_pages:
                        distance = -1.0
                    else:
                        distance = min(
                            abs(parent.page_start - page)
                            for page in chosen_pages
                        )
                    return distance, -ranked_index[id(parent)]

                chosen = max(remaining, key=coverage_score)

            selected.append(chosen)
            selected_object_ids.add(id(chosen))
            selected_by_document[document_id].append(chosen)
            made_progress = True
            if len(selected) >= limit:
                break
        if not made_progress:
            break

    return sorted(
        selected,
        key=lambda parent: (
            document_order[parent.document_id],
            parent.page_start is None,
            parent.page_start if parent.page_start is not None else 10**9,
            ranked_index[id(parent)],
        ),
    )


def _include_document_openings(
    candidates: Sequence[RetrievedParentChunk],
    selected: Sequence[RetrievedParentChunk],
    *,
    limit: int,
) -> list[RetrievedParentChunk]:
    """Add each document's earliest parent to summary evidence when possible.

    Structural coverage tends to retain chapter headings and can otherwise
    omit the cover/opening paragraph that explains what the document is for.
    This helper supplements (never replaces) the selected section evidence.
    """

    if limit <= 0:
        return []
    result = list(selected[:limit])
    selected_ids = {id(parent) for parent in result}
    ranked_index = {id(parent): index for index, parent in enumerate(candidates)}
    document_order: dict[str, int] = {}
    by_document: dict[str, list[RetrievedParentChunk]] = {}
    for parent in candidates:
        document_order.setdefault(parent.document_id, len(document_order))
        by_document.setdefault(parent.document_id, []).append(parent)

    for document_id in document_order:
        if len(result) >= limit:
            break
        opening = min(
            by_document[document_id],
            key=lambda parent: (
                parent.page_start is None,
                parent.page_start if parent.page_start is not None else 10**9,
                parent.chunk_index,
                ranked_index[id(parent)],
            ),
        )
        if id(opening) in selected_ids:
            continue
        result.append(opening)
        selected_ids.add(id(opening))

    return sorted(
        result,
        key=lambda parent: (
            document_order[parent.document_id],
            parent.page_start is None,
            parent.page_start if parent.page_start is not None else 10**9,
            parent.chunk_index,
            ranked_index[id(parent)],
        ),
    )


def _has_complete_structural_topic_coverage(
    candidates: Sequence[RetrievedParentChunk],
    selected: Sequence[RetrievedParentChunk],
) -> bool:
    """Prove that selection retains every reliable structural topic found."""

    def keys_by_document(
        parents: Sequence[RetrievedParentChunk],
    ) -> dict[str, set[str]]:
        documents_with_numbered_topics = {
            parent.document_id
            for parent in parents
            if any(
                is_numbered_overview_topic(topic)
                for topic in extract_overview_topics(parent.text)
            )
        }
        result: dict[str, set[str]] = {}
        for parent in parents:
            for topic in extract_overview_topics(parent.text):
                if (
                    parent.document_id in documents_with_numbered_topics
                    and not is_numbered_overview_topic(topic)
                    and not _MARKDOWN_HEADING_LINE_RE.search(parent.text)
                ):
                    continue
                key = overview_topic_key(topic)
                if key:
                    result.setdefault(parent.document_id, set()).add(key)
        return result

    expected = keys_by_document(candidates)
    actual = keys_by_document(selected)
    return all(
        topic_keys.issubset(actual.get(document_id, set()))
        for document_id, topic_keys in expected.items()
    )


def _round_robin_by_document(
    parents: Sequence[RetrievedParentChunk],
    *,
    limit: int,
) -> List[RetrievedParentChunk]:
    """Allocate comparison evidence fairly across source documents."""

    if limit <= 0:
        return []
    pools: dict[str, list[RetrievedParentChunk]] = {}
    document_order: list[str] = []
    for parent in parents:
        if parent.document_id not in pools:
            pools[parent.document_id] = []
            document_order.append(parent.document_id)
        pools[parent.document_id].append(parent)

    selected: list[RetrievedParentChunk] = []
    depth = 0
    while len(selected) < limit:
        made_progress = False
        for document_id in document_order:
            pool = pools[document_id]
            if depth >= len(pool):
                continue
            selected.append(pool[depth])
            made_progress = True
            if len(selected) >= limit:
                break
        if not made_progress:
            break
        depth += 1
    return selected


def _starts_different_structured_locator(
    text: str,
    expected_kind: str,
    expected_value: str,
) -> bool:
    """Detect a new same-level locator near the start of a neighbour chunk."""

    return starts_peer_or_higher_boundary(
        text,
        current_kind=expected_kind,
        current_ordinal=expected_value,
    )


async def _expand_section_context(
    anchors: List[RetrievedParentChunk],
    *,
    query_text: str,
    organization_id: str,
    limit: int = 8,
) -> List[RetrievedParentChunk]:
    """Expand exact section anchors forward until the next same-level heading.

    The anchor list has already passed `_evidence_candidates`, so this function
    can add continuation chunks without asking weak adjacent text to pass a
    relevance threshold designed for search hits.
    """

    selectors = extract_query_locators(query_text)
    if len(selectors) != 1 or not anchors:
        return anchors[:limit]

    selector = selectors[0]
    try:
        window = await fetch_adjacent_parent_chunks(
            anchors,
            organization_id,
            chunks_before=0,
            chunks_after=max(6, limit - 1),
        )
    except Exception as exc:
        logger.warning(
            "Section adjacency lookup failed; preserving exact anchors "
            "(org=%s): %s",
            organization_id,
            exc,
        )
        return anchors[:limit]
    anchor_start_by_document: dict[str, int] = {}
    for anchor in anchors:
        anchor_start_by_document[anchor.document_id] = min(
            anchor.chunk_index,
            anchor_start_by_document.get(anchor.document_id, anchor.chunk_index),
        )

    expanded: list[RetrievedParentChunk] = []
    stopped_documents: set[str] = set()
    for parent in window:
        if parent.document_id in stopped_documents:
            continue
        anchor_start = anchor_start_by_document.get(parent.document_id)
        if anchor_start is None or parent.chunk_index < anchor_start:
            continue
        if (
            parent.chunk_index > anchor_start
            and _starts_different_structured_locator(
                parent.text,
                selector.kind,
                selector.value,
            )
        ):
            stopped_documents.add(parent.document_id)
            continue
        expanded.append(parent)
        if len(expanded) >= limit:
            break
    return expanded or anchors[:limit]


def _comparison_plan_decision(plan: ComparisonPlan) -> str:
    return {
        ComparisonPlanStatus.MISSING_OPERANDS: "comparison_operands_missing",
        ComparisonPlanStatus.UNSUPPORTED_OPERAND_COUNT: "comparison_operand_count_unsupported",
        ComparisonPlanStatus.DUPLICATE_OPERANDS: "comparison_operands_duplicate",
    }.get(plan.status, "comparison_operands_invalid")


def _comparison_trace_with_pools(
    trace: ComparisonEvidenceTrace,
    pools: Sequence[Sequence[RetrievedParentChunk]],
    *,
    selected: Sequence[RetrievedParentChunk] = (),
    retrieval_decisions: Sequence[str] = (),
    resolution_status: str | None = None,
) -> ComparisonEvidenceTrace:
    normalized_pools = list(pools)[: len(trace.operands)]
    normalized_pools.extend(
        [[] for _ in range(max(0, len(trace.operands) - len(normalized_pools)))]
    )
    evidence_ids = tuple(
        tuple(parent.id for parent in pool)
        for pool in normalized_pools
    )
    document_ids = tuple(
        tuple(dict.fromkeys(parent.document_id for parent in pool))
        for pool in normalized_pools
    )
    coverage = tuple(bool(ids) for ids in evidence_ids)
    pre_dedupe = tuple(
        parent.id
        for pool in normalized_pools
        for parent in pool
    )
    parent_sets = [set(ids) for ids in evidence_ids]
    shared = (
        tuple(sorted(set.intersection(*parent_sets)))
        if parent_sets and all(parent_sets)
        else ()
    )
    distinct = tuple(
        sorted(set.union(*parent_sets) - set(shared))
        if parent_sets
        else ()
    )
    return replace(
        trace,
        resolution_status=resolution_status or trace.resolution_status,
        operand_evidence_ids=evidence_ids,
        operand_document_ids=document_ids,
        operand_coverage=coverage,
        pre_dedupe_evidence_ids=pre_dedupe,
        merged_evidence_ids=tuple(parent.id for parent in selected),
        shared_parent_ids=shared,
        distinct_parent_ids=distinct,
        retrieval_decisions=tuple(retrieval_decisions),
    )


async def _retrieve_comparison_evidence(
    *,
    comparison_terms: Sequence[str],
    comparison_plan: ComparisonPlan | None = None,
    organization_id: str,
    bot_id: str,
    retrieval_top_k: int,
    rerank_top_k: int,
    retrieval_mode: str | None,
    evidence_slot_plan: EvidenceSlotPlan | None = None,
) -> RerankedResult:
    """Retrieve a fail-closed evidence quota for each comparison operand."""

    plan = comparison_plan or ComparisonPlan.from_terms(tuple(comparison_terms))
    comparison_trace = ComparisonEvidenceTrace.from_plan(plan)
    if not plan.is_valid:
        return _result(
            [],
            decision=_comparison_plan_decision(plan),
            retrieval_count=0,
            evidence_count=0,
            comparison_trace=comparison_trace,
        )

    terms = list(plan.terms)
    if not all(_comparison_operand_is_specific(term) for term in terms):
        return _result(
            [],
            decision="comparison_operands_too_ambiguous",
            retrieval_count=0,
            evidence_count=0,
            comparison_trace=replace(
                comparison_trace,
                resolution_status="comparison_operands_too_ambiguous",
            ),
        )

    acquisition_units: list[tuple[int, str, tuple[str, ...]]] = []
    slot_by_id = {
        slot.slot_id: slot
        for slot in (
            evidence_slot_plan.required_slots
            if evidence_slot_plan is not None
            else ()
        )
    }
    for operand_index, operand in enumerate(plan.operands):
        operand_slots = ()
        if evidence_slot_plan is not None:
            subject_slot_ids = set(
                evidence_slot_plan.slot_ids_for_subject(operand.text)
            )
            operand_slots = tuple(
                slot
                for slot in evidence_slot_plan.required_slots
                if slot.slot_id in subject_slot_ids
            )
        if not operand_slots:
            acquisition_units.append(
                (operand_index, operand.retrieval_query, ())
            )
            continue
        by_query: dict[str, tuple[str, list[str]]] = {}
        for slot in operand_slots:
            query = " ".join(slot.retrieval_query.split()).strip()
            key = query.casefold()
            if not query:
                continue
            if key not in by_query:
                by_query[key] = (query, [])
            by_query[key][1].append(slot.slot_id)
        acquisition_units.extend(
            (operand_index, query, tuple(slot_ids))
            for query, slot_ids in by_query.values()
        )

    max_subqueries = (
        evidence_slot_plan.max_subqueries
        if evidence_slot_plan is not None
        else 3
    )
    if (
        not acquisition_units
        or len(acquisition_units) > max_subqueries
        or (
            evidence_slot_plan is not None
            and evidence_slot_plan.overflowed
        )
    ):
        return _result(
            [],
            decision="comparison_slot_plan_invalid",
            retrieval_count=0,
            evidence_count=0,
            comparison_trace=replace(
                comparison_trace,
                resolution_status="comparison_slot_plan_invalid",
            ),
        )

    per_term_limit = max(
        2,
        math.ceil(
            max(rerank_top_k, len(acquisition_units) * 2)
            / len(acquisition_units)
        ),
    )
    pools: list[list[RetrievedParentChunk]] = [
        [] for _ in plan.operands
    ]
    pool_positions: list[dict[str, int]] = [
        {} for _ in plan.operands
    ]
    retrieval_count = 0
    evidence_count = 0
    embedder = get_embedding_service()
    acquisition_queries = [unit[1] for unit in acquisition_units]
    embeddings = await embedder.embed_texts(acquisition_queries)
    if len(embeddings) != len(acquisition_units):
        logger.warning(
            "Comparison embedding count mismatch (queries=%d, embeddings=%d)",
            len(acquisition_units),
            len(embeddings),
        )
        return _result(
            [],
            decision="comparison_embedding_failure",
            retrieval_count=0,
            evidence_count=0,
            comparison_trace=replace(
                comparison_trace,
                resolution_status="comparison_embedding_failure",
            ),
        )
    retrieval_decisions: list[str] = []
    slot_states: list[SlotEvidenceState] = []
    gated_parents_by_slot: dict[str, list[RetrievedParentChunk]] = {}
    raw_comparison_candidates: list[list[RetrievedParentChunk]] = []
    for (operand_index, query, slot_ids), embedding in zip(
        acquisition_units,
        embeddings,
    ):
        term = terms[operand_index]
        sub_result = await retrieve_and_rerank(
            query_text=query,
            query_embedding=embedding,
            organization_id=organization_id,
            bot_id=bot_id,
            retrieval_top_k=max(retrieval_top_k, 10),
            rerank_top_k=per_term_limit,
            retrieval_mode=retrieval_mode,
            lexical_query_text=query,
            evidence_query_text=query,
            query_intent="FACT_QA",
        )
        retrieval_decisions.append(sub_result.decision)
        retrieval_count += sub_result.retrieval_count
        evidence_count += sub_result.evidence_count
        temporal_role = _temporal_operand_role(term)
        temporal_candidates = _bind_temporal_relative_comparison_slots(
            sub_result.parent_chunks,
            tuple(slot_by_id.values()),
        )
        raw_comparison_candidates.append(list(temporal_candidates))
        for slot_id in slot_ids:
            gated_parents_by_slot.setdefault(slot_id, []).extend(
                temporal_candidates
            )
        if slot_ids:
            acquire_slots = tuple(
                slot_by_id[slot_id]
                for slot_id in slot_ids
                if slot_id in slot_by_id
            )
            grounded_pool: list[RetrievedParentChunk] = []
            temporal_known_doc_ids = {
                str(getattr(p, "document_id", "") or "").strip()
                for p in temporal_candidates
                if getattr(p, "document_id", None)
            }
            for parent in temporal_candidates:
                bound_parent = _bind_parent_slots(
                    parent,
                    acquire_slots,
                    known_document_ids=temporal_known_doc_ids,
                )
                bound_slot_ids = {
                    binding.slot_id
                    for binding in _authoritative_parent_bindings(bound_parent)
                    if binding.slot_id in slot_ids
                }
                if not bound_slot_ids:
                    continue
                grounded_pool.append(
                    replace(
                        bound_parent,
                        evidence_slot_ids=merge_slot_ids(
                            parent.evidence_slot_ids,
                            bound_slot_ids,
                        ),
                    )
                )
        else:
            # Legacy comparisons without an authoritative obligation plan
            # retain the conservative text gate.  Planned comparisons must
            # bind exact units first because ``operand_description`` is an
            # operation, not a literal property phrase expected in source.
            grounded_pool = [
                parent
                for parent in temporal_candidates
                if _contains_comparison_operand(parent.text, term)
            ]
        for slot_id in slot_ids:
            slot_states.append(
                SlotEvidenceState(
                    slot_id=slot_id,
                    status=(
                        SlotStatus.ACQUIRED
                        if any(
                            binding.slot_id == slot_id
                            for parent in grounded_pool
                            for binding in _authoritative_parent_bindings(parent)
                        )
                        else SlotStatus.UNAVAILABLE
                    ),
                    evidence_ids=tuple(
                        parent.id
                        for parent in grounded_pool
                        if any(
                            binding.slot_id == slot_id
                            for binding in _authoritative_parent_bindings(parent)
                        )
                    ),
                    decision=sub_result.decision,
                    retrieval_query=query,
                )
            )
        for parent in grounded_pool:
            position = pool_positions[operand_index].get(parent.id)
            if position is None:
                pool_positions[operand_index][parent.id] = len(
                    pools[operand_index]
                )
                pools[operand_index].append(parent)
            else:
                pools[operand_index][position] = replace(
                    pools[operand_index][position],
                    evidence_slot_ids=merge_slot_ids(
                        pools[operand_index][position].evidence_slot_ids,
                        parent.evidence_slot_ids,
                    ),
                    slot_evidence_bindings=merge_slot_bindings(
                        pools[operand_index][position].slot_evidence_bindings,
                        parent.slot_evidence_bindings,
                    ),
                )

    if evidence_slot_plan is not None:
        # Comparison subqueries are discovery routes, not ownership silos.
        # Combine their bounded top-k parents before assigning operand roles;
        # this lets an exact source unit discovered by one operand query prove
        # a sibling obligation while retaining source-unit validation.
        shared_candidates = _bind_temporal_relative_comparison_slots(
            _merge_candidate_parent_units(raw_comparison_candidates),
            evidence_slot_plan.required_slots,
        )
        shared_bound: list[RetrievedParentChunk] = []
        shared_known_doc_ids = {
            str(getattr(p, "document_id", "") or "").strip()
            for p in shared_candidates
            if getattr(p, "document_id", None)
        }
        for parent in shared_candidates:
            bound_parent = _bind_parent_slots(
                parent,
                evidence_slot_plan.required_slots,
                known_document_ids=shared_known_doc_ids,
            )
            authoritative_bindings = _authoritative_parent_bindings(bound_parent)
            if authoritative_bindings:
                shared_bound.append(
                    replace(
                        bound_parent,
                        evidence_slot_ids=merge_slot_ids(
                            parent.evidence_slot_ids,
                            (binding.slot_id for binding in authoritative_bindings),
                        ),
                    )
                )

        slot_ids_by_operand: dict[int, set[str]] = {
            index: set() for index in range(len(terms))
        }
        for operand_index, _query, slot_ids in acquisition_units:
            slot_ids_by_operand.setdefault(operand_index, set()).update(slot_ids)
        pools = [[] for _ in terms]
        for operand_index, operand_slot_ids in slot_ids_by_operand.items():
            pools[operand_index] = [
                parent
                for parent in shared_bound
                if any(
                    binding.slot_id in operand_slot_ids
                    for binding in _authoritative_parent_bindings(parent)
                )
            ]
        decision_by_slot = {
            state.slot_id: state.decision for state in slot_states
        }
        slot_states = []
        for slot in evidence_slot_plan.required_slots:
            slot_parents = [
                parent
                for parent in shared_bound
                if any(
                    binding.slot_id == slot.slot_id
                    for binding in _authoritative_parent_bindings(parent)
                )
            ]
            slot_states.append(
                SlotEvidenceState(
                    slot_id=slot.slot_id,
                    status=(
                        SlotStatus.ACQUIRED
                        if slot_parents
                        else SlotStatus.UNAVAILABLE
                    ),
                    evidence_ids=tuple(parent.id for parent in slot_parents),
                    decision=decision_by_slot.get(
                        slot.slot_id,
                        "shared_comparison_candidate_pool",
                    ),
                    retrieval_query=slot.retrieval_query,
                )
            )

    missing_slot_ids = {
        state.slot_id
        for state in slot_states
        if state.status is SlotStatus.UNAVAILABLE
    }
    planned_slot_ids = {
        slot.slot_id
        for slot in (
            evidence_slot_plan.required_slots
            if evidence_slot_plan is not None
            else ()
        )
    }
    observed_slot_ids = {state.slot_id for state in slot_states}
    comparison_lineage = _candidate_lineage_fields(
        gated_parents_by_slot,
        [parent for pool in pools for parent in pool],
    )
    if any(not pool for pool in pools) or missing_slot_ids or (
        planned_slot_ids - observed_slot_ids
    ):
        logger.info(
            "Comparison requirement is not named by qualified evidence "
            "(org=%s, bot=%s)",
            organization_id,
            bot_id,
        )
        slot_trace = (
            SlotAcquisitionTrace(
                states=tuple(slot_states),
                acquisition_path="comparison_slots",
                deduplicated_evidence_ids=tuple(
                    dict.fromkeys(parent.id for pool in pools for parent in pool)
                ),
                canonical_evidence_slices=tuple(
                    binding
                    for pool in pools
                    for parent in pool
                    for binding in _authoritative_parent_bindings(parent)
                ),
                **comparison_lineage,
            )
            if evidence_slot_plan is not None
            else None
        )
        return _result(
            [],
            decision="comparison_operand_not_grounded",
            retrieval_count=retrieval_count,
            evidence_count=evidence_count,
            comparison_trace=_comparison_trace_with_pools(
                comparison_trace,
                pools,
                retrieval_decisions=retrieval_decisions,
                resolution_status="comparison_operand_not_grounded",
            ),
            slot_acquisition_trace=slot_trace,
        )

    selected: list[RetrievedParentChunk] = []
    selected_positions: dict[str, int] = {}
    depth = 0
    limit = max(rerank_top_k, len(terms) * 2)
    while len(selected) < limit:
        made_progress = False
        for pool in pools:
            if depth >= len(pool):
                continue
            candidate = pool[depth]
            made_progress = True
            if candidate.id not in selected_positions:
                selected_positions[candidate.id] = len(selected)
                selected.append(candidate)
            else:
                position = selected_positions[candidate.id]
                selected[position] = replace(
                    selected[position],
                    evidence_slot_ids=merge_slot_ids(
                        selected[position].evidence_slot_ids,
                        candidate.evidence_slot_ids,
                    ),
                    slot_evidence_bindings=merge_slot_bindings(
                        selected[position].slot_evidence_bindings,
                        candidate.slot_evidence_bindings,
                    ),
                )
            if len(selected) >= limit:
                break
        if not made_progress:
            break
        depth += 1

    merged = _round_robin_by_document(selected, limit=limit)
    slot_trace = (
        SlotAcquisitionTrace(
            states=tuple(slot_states),
            deduplicated_evidence_ids=tuple(parent.id for parent in merged),
            acquisition_path="comparison_slots",
            canonical_evidence_slices=tuple(
                binding
                for parent in merged
                for binding in parent.slot_evidence_bindings
            ),
            **comparison_lineage,
        )
        if evidence_slot_plan is not None
        else None
    )
    return _result(
        merged,
        decision="comparison_balanced",
        retrieval_count=retrieval_count,
        evidence_count=evidence_count,
        comparison_trace=_comparison_trace_with_pools(
            comparison_trace,
            pools,
            selected=merged,
            retrieval_decisions=retrieval_decisions,
            resolution_status="comparison_coverage_complete",
        ),
        slot_acquisition_trace=slot_trace,
    )


async def _retrieve_planned_slot_evidence(
    *,
    evidence_slot_plan: EvidenceSlotPlan,
    organization_id: str,
    bot_id: str,
    retrieval_top_k: int,
    rerank_top_k: int,
    retrieval_mode: str | None,
) -> RerankedResult:
    """Acquire a bounded set of independently requested user requirements."""

    queries = evidence_slot_plan.acquisition_queries
    if evidence_slot_plan.overflowed:
        return _result(
            [],
            decision="slot_plan_overflow",
            retrieval_count=0,
            evidence_count=0,
        )
    if not queries or len(queries) > evidence_slot_plan.max_subqueries:
        return _result(
            [],
            decision="slot_plan_query_overflow",
            retrieval_count=0,
            evidence_count=0,
        )
    embedder = get_embedding_service()
    embeddings = await embedder.embed_texts(list(queries))
    if len(embeddings) != len(queries):
        return _result(
            [],
            decision="slot_embedding_failure",
            retrieval_count=0,
            evidence_count=0,
        )

    pools: list[list[RetrievedParentChunk]] = []
    raw_candidate_pools: list[list[RetrievedParentChunk]] = []
    states: list[SlotEvidenceState] = []
    gated_parents_by_slot: dict[str, list[RetrievedParentChunk]] = {}
    retrieval_count = 0
    evidence_count = 0
    for query, embedding in zip(queries, embeddings):
        query_slots = tuple(
            slot
            for slot in evidence_slot_plan.required_slots
            if slot.retrieval_query.casefold() == query.casefold()
        )
        slot_ids = tuple(slot.slot_id for slot in query_slots)
        result = await retrieve_and_rerank(
            query_text=query,
            query_embedding=embedding,
            organization_id=organization_id,
            bot_id=bot_id,
            retrieval_top_k=retrieval_top_k,
            rerank_top_k=max(2, rerank_top_k),
            retrieval_mode=retrieval_mode,
            lexical_query_text=query,
            evidence_query_text=query,
            query_intent="FACT_QA",
        )
        retrieval_count += result.retrieval_count
        evidence_count += result.evidence_count
        raw_candidate_pools.append(list(result.parent_chunks))
        tagged: list[RetrievedParentChunk] = []
        for slot in query_slots:
            gated_parents_by_slot.setdefault(slot.slot_id, []).extend(
                result.parent_chunks
            )
        pool_known_doc_ids = {
            str(getattr(p, "document_id", "") or "").strip()
            for p in result.parent_chunks
            if getattr(p, "document_id", None)
        }
        for parent in result.parent_chunks:
            bound_parent = _bind_parent_slots(
                parent,
                query_slots,
                known_document_ids=pool_known_doc_ids,
            )
            bound_for_query = tuple(
                binding
                for binding in _authoritative_parent_bindings(bound_parent)
                if binding.slot_id in slot_ids
            )
            if not bound_for_query:
                continue
            tagged.append(
                replace(
                    bound_parent,
                    evidence_slot_ids=merge_slot_ids(
                        parent.evidence_slot_ids,
                        slot_ids,
                    ),
                )
            )
        pools.append(tagged)
        for slot in query_slots:
            slot_parents = [
                parent
                for parent in tagged
                if any(
                    binding.slot_id == slot.slot_id
                    for binding in _authoritative_parent_bindings(parent)
                )
            ]
            states.append(
                SlotEvidenceState(
                    slot_id=slot.slot_id,
                    status=(
                        SlotStatus.ACQUIRED
                        if slot_parents
                        else SlotStatus.UNAVAILABLE
                    ),
                    evidence_ids=tuple(parent.id for parent in slot_parents),
                    decision=result.decision,
                    retrieval_query=query,
                )
            )

    # Retrieval queries discover candidate parents; exact source-unit binding
    # decides ownership. A parent found by one required obligation may contain
    # the authoritative sibling unit for another obligation, so combine the
    # bounded candidate pools before the final fail-closed completeness check.
    # This does not add parents beyond existing top-k results or grant parent-
    # wide ownership: every slot must still produce an exact binding below.
    decision_by_slot = {state.slot_id: state.decision for state in states}
    shared_candidates = _bind_temporal_relative_comparison_slots(
        _merge_candidate_parent_units(raw_candidate_pools),
        evidence_slot_plan.required_slots,
    )
    shared_bound: list[RetrievedParentChunk] = []
    shared_known_doc_ids = {
        str(getattr(p, "document_id", "") or "").strip()
        for p in shared_candidates
        if getattr(p, "document_id", None)
    }
    for parent in shared_candidates:
        bound_parent = _bind_parent_slots(
            parent,
            evidence_slot_plan.required_slots,
            known_document_ids=shared_known_doc_ids,
        )
        authoritative_bindings = _authoritative_parent_bindings(bound_parent)
        if authoritative_bindings:
            shared_bound.append(
                replace(
                    bound_parent,
                    evidence_slot_ids=merge_slot_ids(
                        parent.evidence_slot_ids,
                        (binding.slot_id for binding in authoritative_bindings),
                    ),
                )
            )
    pools = []
    states = []
    for slot in evidence_slot_plan.required_slots:
        slot_parents = [
            parent
            for parent in shared_bound
            if any(
                binding.slot_id == slot.slot_id
                for binding in _authoritative_parent_bindings(parent)
            )
        ]
        pools.append(slot_parents)
        states.append(
            SlotEvidenceState(
                slot_id=slot.slot_id,
                status=(
                    SlotStatus.ACQUIRED
                    if slot_parents
                    else SlotStatus.UNAVAILABLE
                ),
                evidence_ids=tuple(parent.id for parent in slot_parents),
                decision=decision_by_slot.get(slot.slot_id, "shared_candidate_pool"),
                retrieval_query=slot.retrieval_query,
            )
        )

    missing_ids = {
        state.slot_id
        for state in states
        if state.status is SlotStatus.UNAVAILABLE
    }
    if missing_ids or {
        slot.slot_id for slot in evidence_slot_plan.required_slots
    } - {state.slot_id for state in states}:
        lineage = _candidate_lineage_fields(
            gated_parents_by_slot,
            [parent for pool in pools for parent in pool],
        )
        trace = SlotAcquisitionTrace(
            states=tuple(states),
            deduplicated_evidence_ids=tuple(
                dict.fromkeys(parent.id for pool in pools for parent in pool)
            ),
            acquisition_path="coordinated_slots",
            canonical_evidence_slices=tuple(
                binding
                for pool in pools
                for parent in pool
                for binding in _authoritative_parent_bindings(parent)
            ),
            **lineage,
        )
        return _result(
            [],
            decision="required_slot_unavailable",
            retrieval_count=retrieval_count,
            evidence_count=evidence_count,
            slot_acquisition_trace=trace,
        )

    selected: list[RetrievedParentChunk] = []
    positions: dict[str, int] = {}
    depth = 0
    limit = max(rerank_top_k, len(pools) * 2)
    while len(selected) < limit:
        progressed = False
        for pool in pools:
            if depth >= len(pool):
                continue
            progressed = True
            candidate = pool[depth]
            if candidate.id not in positions:
                positions[candidate.id] = len(selected)
                selected.append(candidate)
            else:
                position = positions[candidate.id]
                selected[position] = replace(
                    selected[position],
                    evidence_slot_ids=merge_slot_ids(
                    selected[position].evidence_slot_ids,
                        candidate.evidence_slot_ids,
                    ),
                    slot_evidence_bindings=merge_slot_bindings(
                        selected[position].slot_evidence_bindings,
                        candidate.slot_evidence_bindings,
                    ),
                )
            if len(selected) >= limit:
                break
        if not progressed:
            break
        depth += 1
    lineage = _candidate_lineage_fields(gated_parents_by_slot, selected)
    trace = SlotAcquisitionTrace(
        states=tuple(states),
        deduplicated_evidence_ids=tuple(parent.id for parent in selected),
        acquisition_path="coordinated_slots",
        canonical_evidence_slices=tuple(
            binding
            for parent in selected
            for binding in _authoritative_parent_bindings(parent)
        ),
        **lineage,
    )
    return _result(
        selected,
        decision="slot_coverage_complete",
        retrieval_count=retrieval_count,
        evidence_count=evidence_count,
        slot_acquisition_trace=trace,
    )


def _prune_direct_fact_evidence(
    parents: List[RetrievedParentChunk],
) -> List[RetrievedParentChunk]:
    """Drop weak tail evidence before direct-answer generation.

    The absolute evidence gate proves that a chunk is not random retrieval
    noise. A direct fact answer additionally needs focus: candidates below
    half of the strongest calibrated retrieval signal tend to introduce a
    second, unrelated policy into otherwise correct Thai answers. Comparison
    and document-coverage intents use their dedicated multi-source shaping.
    """

    if len(parents) < 2:
        return parents
    def direct_score(parent: RetrievedParentChunk) -> float:
        # ``best_child_similarity`` is the final normalized hybrid/dense score
        # used to order parents. Raw lexical values are useful for the absolute
        # evidence gate but are not comparable enough for a relative tail cut.
        return parent.best_child_similarity

    strongest = max(direct_score(parent) for parent in parents)
    if strongest <= 0:
        return parents[:1]
    relative_floor = strongest * 0.50
    focused = [
        parent
        for parent in parents
        if direct_score(parent) >= relative_floor
    ]
    return focused or parents[:1]


async def _shape_intent_evidence(
    parents: List[RetrievedParentChunk],
    *,
    intent_name: str | None,
    evidence_text: str,
    organization_id: str,
    limit: int,
) -> List[RetrievedParentChunk]:
    """Apply post-gate evidence shaping without weakening qualification."""

    if intent_name == "SECTION_LOOKUP":
        return await _expand_section_context(
            parents,
            query_text=evidence_text,
            organization_id=organization_id,
            limit=max(limit, 8),
        )
    if intent_name == "COMPARISON":
        return _round_robin_by_document(parents, limit=max(limit, 6))
    if intent_name == "FACT_QA":
        return _prune_direct_fact_evidence(parents)[:limit]
    return parents[:limit]


async def retrieve_and_rerank(
    query_text: str,
    query_embedding: List[float],
    organization_id: str,
    bot_id: str,
    *,
    retrieval_top_k: int = 10,
    rerank_top_k: int = 5,
    retrieval_mode: str | None = None,
    lexical_query_text: str | None = None,
    evidence_query_text: str | None = None,
    query_intent: Any | None = None,
    comparison_terms: Sequence[str] = (),
    comparison_plan: ComparisonPlan | None = None,
    evidence_slot_plan: EvidenceSlotPlan | None = None,
    document_scope_ids: Sequence[str] | None = None,
    named_document_subject: str | None = None,
) -> RerankedResult:
    """Retrieve document evidence, gate it, then use BGE only for ordering.

    A zero-result reranker is allowed to fall back only to candidates that
    already passed the document-evidence gate. No branch introduces model
    knowledge or bypasses organization/bot filters.
    """

    settings = get_settings()
    mode = (retrieval_mode or settings.retrieval_mode).lower()
    evidence_text = evidence_query_text or query_text
    intent_name = _intent_name(query_intent)
    if intent_name == "COMPARISON":
        effective_comparison_plan = comparison_plan
        if effective_comparison_plan is None and comparison_terms:
            effective_comparison_plan = ComparisonPlan.from_terms(
                tuple(comparison_terms)
            )
        if (
            effective_comparison_plan is not None
            and effective_comparison_plan.is_valid
        ):
            return await _retrieve_comparison_evidence(
                comparison_terms=comparison_terms,
                comparison_plan=effective_comparison_plan,
                organization_id=organization_id,
                bot_id=bot_id,
                retrieval_top_k=retrieval_top_k,
                rerank_top_k=rerank_top_k,
                retrieval_mode=retrieval_mode,
                evidence_slot_plan=evidence_slot_plan,
            )
        # A comparison parser can conservatively decline to invent binary
        # operands while the authoritative obligation compiler still has a
        # complete, bounded slot plan (for example policy identity + period
        # under an explicit temporal condition).  Requiredness belongs to
        # that plan; do not discard it merely because the optional comparison
        # decomposition is unavailable.
        if (
            evidence_slot_plan is not None
            and evidence_slot_plan.requires_slot_acquisition
        ):
            return await _retrieve_planned_slot_evidence(
                evidence_slot_plan=evidence_slot_plan,
                organization_id=organization_id,
                bot_id=bot_id,
                retrieval_top_k=retrieval_top_k,
                rerank_top_k=rerank_top_k,
                retrieval_mode=retrieval_mode,
            )
        if effective_comparison_plan is not None:
            return await _retrieve_comparison_evidence(
                comparison_terms=comparison_terms,
                comparison_plan=effective_comparison_plan,
                organization_id=organization_id,
                bot_id=bot_id,
                retrieval_top_k=retrieval_top_k,
                rerank_top_k=rerank_top_k,
                retrieval_mode=retrieval_mode,
                evidence_slot_plan=evidence_slot_plan,
            )
        logger.info(
            "Comparison query has no safely extracted operands; refusing retrieval "
            "(org=%s, bot=%s)",
            organization_id,
            bot_id,
        )
        return _result(
            [],
            decision="comparison_operands_missing",
            retrieval_count=0,
            evidence_count=0,
            comparison_trace=ComparisonEvidenceTrace(
                resolution_status="comparison_operands_missing",
            ),
        )
    if evidence_slot_plan is not None and evidence_slot_plan.overflowed:
        return _result(
            [],
            decision="slot_plan_overflow",
            retrieval_count=0,
            evidence_count=0,
        )
    if (
        evidence_slot_plan is not None
        and evidence_slot_plan.requires_slot_acquisition
    ):
        return await _retrieve_planned_slot_evidence(
            evidence_slot_plan=evidence_slot_plan,
            organization_id=organization_id,
            bot_id=bot_id,
            retrieval_top_k=retrieval_top_k,
            rerank_top_k=rerank_top_k,
            retrieval_mode=retrieval_mode,
        )

    overview_query = (
        intent_name in _DOCUMENT_COVERAGE_INTENTS
        if intent_name is not None
        else is_document_overview_query(evidence_text)
    )
    structured_query = bool(extract_query_locators(evidence_text))
    if overview_query:
        overview_candidates: list[RetrievedParentChunk] = []
        coverage_error: Exception | None = None
        coverage_attempts = (
            2 if intent_name in _DOCUMENT_COVERAGE_INTENTS else 1
        )
        for attempt in range(1, coverage_attempts + 1):
            try:
                overview_candidates = await fetch_document_overview_chunks(
                    organization_id=organization_id,
                    bot_id=bot_id,
                )
                coverage_error = None
                break
            except Exception as exc:
                coverage_error = exc
                logger.warning(
                    "Document coverage retrieval failed (attempt=%d/%d, "
                    "org=%s, bot=%s): %s",
                    attempt,
                    coverage_attempts,
                    organization_id,
                    bot_id,
                    exc,
                )

        if document_scope_ids is not None:
            allowed_document_ids = set(document_scope_ids)
            overview_candidates = [
                parent for parent in overview_candidates
                if parent.document_id in allowed_document_ids
            ]

        named_document_subject = named_document_subject or (
            extract_named_document_subject(evidence_text)
            if intent_name == "DOCUMENT_OUTLINE"
            else None
        )
        if named_document_subject and overview_candidates:
            overview_candidates = _scope_named_document_coverage(
                overview_candidates,
                named_document_subject,
            )
            if not overview_candidates:
                logger.info(
                    "Named document was not found in linked coverage "
                    "(subject=%r, org=%s, bot=%s)",
                    named_document_subject,
                    organization_id,
                    bot_id,
                )
                return _result(
                    [],
                    decision="named_document_not_found",
                    retrieval_count=0,
                    evidence_count=0,
                )

        # QueryPlan deliberately omits an embedding for whole-document
        # intents. Falling through to semantic search would cold-load local
        # models for a generic query such as "summarize this document", then
        # often return no evidence anyway. Retry coverage once and fail closed
        # quickly instead. Legacy callers without an explicit intent retain
        # their previous semantic fallback.
        if intent_name in _DOCUMENT_COVERAGE_INTENTS and coverage_error is not None:
            return _result(
                [],
                decision="document_coverage_unavailable",
                retrieval_count=0,
                evidence_count=0,
            )
        if intent_name in _DOCUMENT_COVERAGE_INTENTS and not overview_candidates:
            return _result(
                [],
                decision="document_coverage_empty",
                retrieval_count=0,
                evidence_count=0,
            )
        if overview_candidates:
            is_full = is_full_document_summary(evidence_text)
            is_summary = intent_name == "DOCUMENT_SUMMARY"
            coverage_mode = (
                "full_summary"
                if (is_summary and is_full)
                else "bounded_summary"
                if is_summary
                else None
            )
            overview_limit = max(
                rerank_top_k,
                64 if intent_name == "DOCUMENT_OUTLINE" else 10,
            )
            selected = _select_overview_coverage(
                overview_candidates,
                limit=overview_limit,
            )
            if intent_name == "DOCUMENT_SUMMARY":
                selected = _include_document_openings(
                    overview_candidates,
                    selected,
                    limit=overview_limit,
                )
            complete_coverage = _has_complete_structural_topic_coverage(
                overview_candidates,
                selected,
            )
            all_candidates_topics = tuple(
                dict.fromkeys(
                    topic
                    for parent in overview_candidates
                    for topic in extract_overview_topics(parent.text)
                )
            )
            selected_topics = tuple(
                dict.fromkeys(
                    topic
                    for parent in selected
                    for topic in extract_overview_topics(parent.text)
                )
            )
            omitted_topics = tuple(
                t for t in all_candidates_topics if t not in selected_topics
            )
            required_topics = (
                all_candidates_topics
                if coverage_mode == "full_summary"
                else selected_topics
            )
            if (
                intent_name in _DOCUMENT_COVERAGE_INTENTS
                and not complete_coverage
            ):
                if coverage_mode == "full_summary":
                    logger.info(
                        "Full document summary requires complete structural topic coverage; "
                        "selecting salient subset for %s (org=%s, bot=%s)",
                        intent_name,
                        organization_id,
                        bot_id,
                    )
                    return _result(
                        selected,
                        decision="document_coverage_salient_subset",
                        retrieval_count=len(overview_candidates),
                        evidence_count=len(selected),
                        coverage_mode=coverage_mode,
                        discovered_topic_ids=all_candidates_topics,
                        selected_topic_ids=selected_topics,
                        required_topic_ids=required_topics,
                        omitted_topic_ids=omitted_topics,
                    )
                elif coverage_mode == "bounded_summary":
                    logger.info(
                        "Document summary using bounded representative selection "
                        "(%d topics selected, %d omitted)",
                        len(selected_topics),
                        len(omitted_topics),
                    )
                    return _result(
                        selected,
                        decision="document_coverage",
                        retrieval_count=len(overview_candidates),
                        evidence_count=len(selected),
                        coverage_mode=coverage_mode,
                        discovered_topic_ids=all_candidates_topics,
                        selected_topic_ids=selected_topics,
                        required_topic_ids=required_topics,
                        omitted_topic_ids=omitted_topics,
                    )
                else:
                    logger.info(
                        "Document coverage budget cannot represent every reliable "
                        "structural topic; selecting salient subset for %s (org=%s, bot=%s)",
                        intent_name,
                        organization_id,
                        bot_id,
                    )
                    return _result(
                        selected,
                        decision="document_coverage_salient_subset",
                        retrieval_count=len(overview_candidates),
                        evidence_count=len(selected),
                        coverage_mode=coverage_mode,
                        discovered_topic_ids=all_candidates_topics,
                        selected_topic_ids=selected_topics,
                        required_topic_ids=required_topics,
                        omitted_topic_ids=omitted_topics,
                    )
            logger.info(
                "Document overview coverage selected %d/%d parent chunks "
                "(org=%s, bot=%s)",
                len(selected),
                len(overview_candidates),
                organization_id,
                bot_id,
            )
            return _result(
                selected,
                decision="document_coverage",
                retrieval_count=len(overview_candidates),
                evidence_count=len(overview_candidates),
                coverage_mode=coverage_mode,
                discovered_topic_ids=all_candidates_topics,
                selected_topic_ids=selected_topics,
                required_topic_ids=required_topics,
                omitted_topic_ids=omitted_topics,
            )

    effective_retrieval_top_k = (
        max(retrieval_top_k, 20)
        if overview_query or structured_query
        else retrieval_top_k
    )
    effective_rerank_top_k = max(rerank_top_k, 8) if overview_query else rerank_top_k
    if not query_embedding:
        # Overview routers skip model loading on the normal document-coverage
        # path. Build an embedding only if coverage was unavailable and the
        # semantic fallback is actually needed.
        query_embedding = await get_embedding_service().embed_query(query_text)
    if mode == "dense":
        parent_results = await search_parent_chunks(
            query_embedding=query_embedding,
            organization_id=organization_id,
            bot_id=bot_id,
            top_k=effective_retrieval_top_k,
        )
    else:
        try:
            parent_results = await search_parent_chunks_hybrid(
                query_embedding=query_embedding,
                query_text=lexical_query_text or query_text,
                organization_id=organization_id,
                bot_id=bot_id,
                top_k=effective_retrieval_top_k,
            )
        except RuntimeError as exc:
            logger.warning(
                "Hybrid retrieval failed; falling back to dense retrieval "
                "(org=%s, bot=%s): %s",
                organization_id,
                bot_id,
                exc,
            )
            parent_results = await search_parent_chunks(
                query_embedding=query_embedding,
                organization_id=organization_id,
                bot_id=bot_id,
                top_k=effective_retrieval_top_k,
            )

    retrieval_count = len(parent_results)
    if not parent_results:
        logger.info(
            "No parent chunks found (org=%s, bot=%s)",
            organization_id,
            bot_id,
        )
        return _result(
            [],
            decision="no_retrieval_results",
            retrieval_count=0,
            evidence_count=0,
        )

    normalized_query = normalize_identifier_spacing(query_text)
    normalized_evidence_query = normalize_identifier_spacing(
        evidence_query_text or query_text
    )
    evidence_results, evidence_reason = _evidence_candidates(
        parent_results,
        normalized_evidence_query,
        score_threshold=float(settings.rag_retrieval_score_threshold),
    )
    evidence_count = len(evidence_results)
    if not evidence_results:
        logger.info(
            "Evidence gate rejected all %d candidates "
            "(reason=%s, threshold=%.4f, org=%s, bot=%s)",
            retrieval_count,
            evidence_reason,
            settings.rag_retrieval_score_threshold,
            organization_id,
            bot_id,
        )
        return _result(
            [],
            decision=evidence_reason,
            retrieval_count=retrieval_count,
            evidence_count=0,
        )

    if len(evidence_results) == 1:
        logger.info(
            "Single evidence-qualified parent; skipping rerank "
            "(reason=%s, org=%s, bot=%s)",
            evidence_reason,
            organization_id,
            bot_id,
        )
        shaped_results = await _shape_intent_evidence(
            evidence_results,
            intent_name=intent_name,
            evidence_text=evidence_text,
            organization_id=organization_id,
            limit=effective_rerank_top_k,
        )
        return _result(
            shaped_results,
            decision=(
                "section_context"
                if intent_name == "SECTION_LOOKUP" and len(shaped_results) > 1
                else "single_evidence"
            ),
            retrieval_count=retrieval_count,
            evidence_count=evidence_count,
        )

    reranker = get_reranker_service()
    try:
        rerank_results = await reranker.rerank(
            query=normalized_query,
            passages=[parent.text for parent in evidence_results],
            top_k=effective_rerank_top_k,
            # BGE scores rank evidence; the retrieval gate above decides
            # whether the evidence is safe enough to send to generation.
            score_threshold=0.0,
        )
    except RuntimeError as exc:
        logger.warning(
            "Reranker failed; using evidence-qualified retrieval fallback "
            "(org=%s, bot=%s): %s",
            organization_id,
            bot_id,
            exc,
        )
        rerank_results = []

    reranked_parents: List[RetrievedParentChunk] = []
    seen_indices: set[int] = set()
    for reranked in rerank_results:
        index = reranked.original_index
        if 0 <= index < len(evidence_results) and index not in seen_indices:
            parent = evidence_results[index]
            parent.reranker_score = reranked.score
            reranked_parents.append(parent)
            seen_indices.add(index)

    if not reranked_parents:
        fallback_count = min(
            effective_rerank_top_k,
            int(settings.rag_reranker_fallback_top_k),
        )
        fallback_parents = evidence_results[:fallback_count]
        if overview_query:
            fallback_parents = _select_overview_coverage(
                evidence_results,
                limit=fallback_count,
            )
        logger.warning(
            "Reranker returned no usable results; preserving %d/%d "
            "evidence-qualified retrieval candidates (org=%s, bot=%s)",
            len(fallback_parents),
            evidence_count,
            organization_id,
            bot_id,
        )
        shaped_fallback = await _shape_intent_evidence(
            fallback_parents,
            intent_name=intent_name,
            evidence_text=evidence_text,
            organization_id=organization_id,
            limit=max(fallback_count, rerank_top_k),
        )
        return _result(
            shaped_fallback,
            decision="retrieval_fallback",
            retrieval_count=retrieval_count,
            evidence_count=evidence_count,
        )

    if overview_query:
        reranked_ids = {parent.id for parent in reranked_parents}
        coverage_pool = reranked_parents + [
            parent for parent in evidence_results if parent.id not in reranked_ids
        ]
        reranked_parents = _select_overview_coverage(
            coverage_pool,
            limit=rerank_top_k,
        )

    reranked_parents = await _shape_intent_evidence(
        reranked_parents,
        intent_name=intent_name,
        evidence_text=evidence_text,
        organization_id=organization_id,
        limit=effective_rerank_top_k,
    )

    logger.info(
        "Reranked %d evidence candidates -> %d parents "
        "(reason=%s, org=%s, bot=%s)",
        evidence_count,
        len(reranked_parents),
        evidence_reason,
        organization_id,
        bot_id,
    )
    return _result(
        reranked_parents,
        decision="reranked",
        retrieval_count=retrieval_count,
        evidence_count=evidence_count,
    )
