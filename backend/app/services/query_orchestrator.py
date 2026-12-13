"""Shared query planning and retrieval for every Sundae chat channel.

The orchestrator keeps intent classification, conversation-aware resolution,
query transformation, embedding, and evidence retrieval in one place.  It
never uses previous assistant answers as evidence; history is used only to
turn a short user follow-up into a standalone retrieval question.
"""

from __future__ import annotations

import hashlib
import json
import logging
import inspect
import math
import re
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any, Awaitable, Callable, Sequence

from supabase import AsyncClient

from app.core.config import get_settings
from app.core.database import get_supabase
from app.services.ai_models import get_embedding_service
from app.services.answer_outcome import planner_retry_metadata
from app.services.answer_spec import (
    AnswerSpecification,
    AnswerShape,
    ApplicationRequestKind,
    RequestedField,
    SemanticConstraint,
    answer_spec_from_dict,
    application_category_reply,
    build_answer_spec,
    classify_application_request,
)
from app.services.evidence_slots import (
    MAX_EVIDENCE_SLOTS,
    EvidenceSlot,
    EvidenceSlotPlan,
    SlotEvidenceBinding,
    SlotRequirement,
    SlotStatus,
    SourceConstraint,
    application_collection_category,
    application_collection_source_proof,
    build_evidence_slot_plan,
    build_semantic_evidence_slot_plan,
)
from app.services.citation_utils import extract_summary_source_units
from app.services.locator_navigation import (
    StructuralNavigationResult,
    StructuralNavigationStatus,
    apply_context_budget,
    merge_structural_evidence,
    navigate_locator_plan,
)
from app.services.query_transformer import (
    TransformedQuery,
    fallback_transformed_query,
    transform_query,
)
from app.services.locator_resolver import (
    resolve_locator_plan,
    resolve_locator_plan_with_kind_relaxation_against_parents,
)
from app.services.rag_pipeline import (
    _PARENT_BINDER_PROPERTY_ALIASES,
    RerankedResult,
    annotate_result_with_slot_plan,
    retrieve_and_rerank,
)
from app.services.retrieval_rollout import (
    RetrievalRolloutMode,
    RetrievalRolloutTrace,
    choose_retrieval_rollout,
)
from app.utils.query_intent import (
    AnswerContract,
    ComparisonPlan,
    QueryClassification,
    QueryIntent,
    QueryLocator,
    classify_query,
    extract_query_locators,
    is_document_overview_query,
    is_full_document_summary,
)
from app.utils.document_structure import (
    LocatorPlan,
    LocatorResolutionStatus,
    build_locator_plan,
    canonical_structural_heading,
)
from app.services.semantic_query_planner import (
    SEMANTIC_PLAN_VERSION,
    AuthorizedDocument,
    PlannedField,
    SemanticDecision,
    SemanticPlanFn,
    SemanticPlannerError,
    plan_semantic_query,
)
from app.services.title_identity import (
    _ANCHOR_STOPWORDS,
    _FILENAME_EXT_RE,
    _GENERIC_DOC_TYPE_TOKENS,
    _KNOWN_FILE_EXT_RE,
    _LATIN_UPPER_ACRONYM_RE,
    _THAI_ORG_ABBREV_RE,
    _anchor_norm,
    _canonical_year,
    _computed_title_acronyms,
    _expand_thai_statutory_prefixes,
    _explicit_filename_reference_matches_document,
    _extract_embedded_period_values,
    _filename_stem_period_values,
    _fold_sara_am,
    _is_generic_doc_term,
    _period_for_title_mention,
    _period_surface,
    _phrase_in_query,
    _split_parenthesized_reference,
    TITLE_IDENTITY_VERSION,
    SourceTitleIdentity,
    active_title_identities,
    anchored_named_document_ids,
    document_edition_reference_in_query,
    filename_identity_surfaces,
    is_page_furniture_title,
    literal_reference_in_query,
    matching_document_ids,
    normalize_title_identity,
    split_title_period,
    title_phrase_in_query,
)
from app.utils.text_normalization import normalize_thai_nfkc, semantic_terms
from app.utils.overview_evidence import extract_overview_topics, overview_topic_key

logger = logging.getLogger(__name__)

TransformFn = Callable[[str], Awaitable[TransformedQuery]]
RetrieveFn = Callable[..., Awaitable[RerankedResult]]
LocatorResolverFn = Callable[..., Awaitable[LocatorPlan]]
LocatorNavigationFn = Callable[..., Awaitable[StructuralNavigationResult]]
StatusFn = Callable[[str, dict[str, Any]], Awaitable[None] | None]


@dataclass(frozen=True)
class QueryPlan:
    """A grounded routing decision for one user turn."""

    original_query: str
    standalone_query: str
    classification: QueryClassification
    effective_classification: QueryClassification
    previous_query: str | None = None
    history_used: bool = False
    unresolved_follow_up: bool = False
    answer_spec: AnswerSpecification | None = None
    locator_plan: LocatorPlan = field(default_factory=LocatorPlan)
    evidence_slot_plan: EvidenceSlotPlan = field(default_factory=EvidenceSlotPlan)
    plan_version: str = "legacy-rules-v1"
    evidence_domains: tuple[str, ...] = ("document_content",)
    resolved_documents: tuple[AuthorizedDocument, ...] = ()
    verified_document_ids: tuple[str, ...] = ()
    retrieval_query: str | None = None
    clarification_reason: str | None = None
    direct_answer: str | None = None
    no_content_answer: str | None = None
    planner_retry: dict[str, Any] | None = None

    @property
    def intent(self) -> QueryIntent:
        return self.classification.intent

    @property
    def effective_intent(self) -> QueryIntent:
        return self.effective_classification.intent

    @property
    def comparison_terms(self) -> tuple[str, ...] | None:
        return self.effective_classification.comparison_terms

    @property
    def comparison_plan(self) -> ComparisonPlan | None:
        return self.effective_classification.comparison_plan

    @property
    def answer_contract(self) -> AnswerContract:
        return self.effective_classification.answer_contract

    @property
    def answer_subject(self) -> str | None:
        return self.effective_classification.answer_subject

    @property
    def answer_shape(self) -> str:
        """Return the shape-first answer policy for new and old callers."""

        if self.answer_spec is None:
            return "scalar"
        return self.answer_spec.answer_shape.value

    @property
    def user_message_metadata(self) -> dict[str, Any]:
        """Persist the resolved turn so later follow-ups can chain safely."""

        metadata = {
            "query_plan_version": self.plan_version,
            "query_intent": self.intent.value,
            "effective_query_intent": self.effective_intent.value,
            "standalone_query": self.standalone_query,
            "answer_contract": self.answer_contract.value,
            "answer_subject": self.answer_subject,
            "comparison_terms": list(self.comparison_terms or ()),
            "evidence_domains": list(self.evidence_domains),
            "resolved_document_ids": [
                document.id for document in self.resolved_documents
            ],
            "resolved_documents": [
                document.to_dict() for document in self.resolved_documents
            ],
            "verified_document_ids": list(self.verified_document_ids),
            "retrieval_query": self.retrieval_query,
            "clarification_reason": self.clarification_reason,
            "direct_answer": self.direct_answer,
            "no_content_answer": self.no_content_answer,
        }
        if self.answer_spec is not None:
            metadata["answer_spec"] = self.answer_spec.to_dict()
        retry = planner_retry_metadata(self.planner_retry)
        if retry is not None:
            metadata["planner_retry"] = retry
        if self.evidence_slot_plan.slots or self.plan_version == SEMANTIC_PLAN_VERSION:
            metadata["evidence_slot_plan"] = self.evidence_slot_plan.to_dict()
        return metadata


@dataclass(frozen=True)
class PlannedRetrieval:
    """Query plan plus its transformed query and selected document evidence."""

    plan: QueryPlan
    transformed_query: TransformedQuery
    query_embedding: list[float]
    rag_result: RerankedResult
    timings: "QueryTimings" = field(default_factory=lambda: QueryTimings())
    locator_plan: LocatorPlan = field(default_factory=LocatorPlan)
    structural_navigation: StructuralNavigationResult | None = None
    rollout_trace: RetrievalRolloutTrace | None = None
    answer_path: str = "legacy"


@dataclass(frozen=True)
class QueryTimings:
    """Wall-clock timings for the observable query-planning seams."""

    history_seconds: float = 0.0
    classification_seconds: float = 0.0
    locator_resolution_seconds: float = 0.0
    structural_navigation_seconds: float = 0.0
    transform_seconds: float = 0.0
    embedding_seconds: float = 0.0
    retrieval_seconds: float = 0.0
    total_seconds: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "history_seconds": round(self.history_seconds, 6),
            "classification_seconds": round(self.classification_seconds, 6),
            "locator_resolution_seconds": round(
                self.locator_resolution_seconds,
                6,
            ),
            "structural_navigation_seconds": round(
                self.structural_navigation_seconds,
                6,
            ),
            "transform_seconds": round(self.transform_seconds, 6),
            "embedding_seconds": round(self.embedding_seconds, 6),
            "retrieval_seconds": round(self.retrieval_seconds, 6),
            "total_seconds": round(self.total_seconds, 6),
        }


@dataclass(frozen=True, slots=True)
class _DocumentCoverageSection:
    """One exact heading-owned section from a selected coverage parent."""

    parent_position: int
    document_id: str
    topic: str
    topic_key: str
    heading_surface: str
    heading_start: int
    heading_end: int
    body_start: int
    body_end: int


def _coverage_sections(
    parent: Any,
    *,
    parent_position: int,
    structural_boundaries_only: bool,
) -> tuple[_DocumentCoverageSection, ...]:
    """Return exact topic ranges without treating prose as structure."""

    text = str(getattr(parent, "text", "") or "")
    headings: list[tuple[str, str, int, int]] = []
    for match in re.finditer(r"[^\r\n]+", text):
        raw_line = match.group(0)
        left_trim = len(raw_line) - len(raw_line.lstrip())
        surface = raw_line.strip()
        if not surface:
            continue
        if structural_boundaries_only and not (
            canonical_structural_heading(surface) is not None
            or re.fullmatch(r"#{1,6}\s+\S.*", surface)
        ):
            continue
        topics = extract_overview_topics(surface)
        if len(topics) != 1:
            continue
        start = match.start() + left_trim
        headings.append((topics[0], surface, start, start + len(surface)))

    document_id = str(getattr(parent, "document_id", "") or "").strip()
    sections: list[_DocumentCoverageSection] = []
    for index, (topic, surface, start, end) in enumerate(headings):
        sections.append(
            _DocumentCoverageSection(
                parent_position=parent_position,
                document_id=document_id,
                topic=topic,
                topic_key=overview_topic_key(topic),
                heading_surface=surface,
                heading_start=start,
                heading_end=end,
                body_start=end,
                body_end=(
                    headings[index + 1][2]
                    if index + 1 < len(headings)
                    else len(text)
                ),
            )
        )
    return tuple(section for section in sections if section.topic_key)


def _exact_summary_spans(
    text: str,
    *,
    start: int,
    end: int,
) -> tuple[tuple[str, int, int], ...]:
    """Map safe summary units to maximal, exact, non-overlapping slices."""

    body = text[start:end]
    spans: set[tuple[int, int]] = set()
    for unit in extract_summary_source_units(body):
        tokens = unit.split()
        if not tokens:
            continue
        match = re.search(r"\s+".join(re.escape(token) for token in tokens), body)
        if match is None:
            continue
        spans.add((start + match.start(), start + match.end()))
    maximal_spans = [
        span
        for span in spans
        if not any(
            other != span
            and other[0] <= span[0]
            and span[1] <= other[1]
            for other in spans
        )
    ]
    return tuple(
        (text[span_start:span_end], span_start, span_end)
        for span_start, span_end in sorted(maximal_spans)
    )


def _coverage_slot_id(
    *,
    intent: QueryIntent,
    document_id: str,
    topic_key: str,
) -> str:
    payload = "\x1f".join((intent.value, document_id, topic_key))
    return f"slot-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _has_explicit_topic_constraint(plan: EvidenceSlotPlan) -> bool:
    generic_document_scopes = {
        "document",
        "thisdocument",
        "thedocument",
        "all",
        "everything",
        "alldocument",
        "entiredocument",
        "documentcontent",
        "allsections",
        "alltopics",
        "completesummary",
        "fullsummary",
        "เอกสาร",
        "เอกสารนี้",
        "ในเอกสารนี้",
        "ของเอกสารนี้",
        "เนื้อหาของเอกสารนี้",
        "เนื้อหาทั้งหมดของเอกสารนี้",
        "เนื้อหาทั้งหมด",
        "ทั้งหมดของเอกสารนี้",
        "ทุกหัวข้อในเอกสารนี้",
        "ทุกหัวข้อของเอกสารนี้",
        "ทุกส่วนของเอกสารนี้",
        "ทุกส่วนในเอกสารนี้",
        "ทั้งหมด",
        "ทุกหัวข้อ",
        "ทุกหมวด",
        "ทุกส่วน",
        "ทุกบท",
        "ครบถ้วน",
        "ครบทุกหัวข้อ",
    }
    for constraint in plan.constraints:
        if constraint.kind.casefold() != "scope.topic" or constraint.excluded:
            continue
        value = re.sub(
            r"[^0-9a-z\u0e00-\u0e7f]+",
            "",
            constraint.value.casefold(),
        )
        if value and value not in generic_document_scopes:
            return True
    return False


def _has_explicit_identity_syntax(reference: str, query: str) -> bool:
    """Quoted names and filenames carry explicit identity, rather than topic."""
    if re.search(r"\.(?:pdf|docx?|xlsx?|pptx?|txt|md)\b", reference, re.IGNORECASE):
        return True
    for opening, closing in (("\"", "\""), ("'", "'"), ("“", "”"), ("‘", "’"), ("«", "»")):
        for match in re.finditer(re.escape(opening) + r"([^\n]+?)" + re.escape(closing), query):
            if literal_reference_in_query(reference, match.group(1)):
                return True
    return False


def _is_unresolved_deictic_reference(query: str) -> bool:
    """Check if query is solely an unresolved deictic reference to 'this document' without descriptive content."""
    q = query.strip().casefold()
    prefix_pat = r"^(?:ช่วย(?:บอก|อธิบาย|ดู|หา)?|อยาก(?:จะ)?(?:ทราบ|รู้)|ขอ(?:ทราบ|ถาม|ดู)?|บอก(?:ให้)?หน่อย(?:ว่า)?)\s*"
    topic_prefix = r"^(?:สรุป)?(?:ภาพรวม|เนื้อหา|สาระสำคัญ|ข้อมูล)?(?:ของ)?\s*"
    suffix_pat = r"\s*(?:(?:ให้)?หน่อย(?:ครับ|ค่ะ|คะ|นะครับ|นะคะ)?|ครับ|ค่ะ|คะ|นะครับ|นะคะ|เกี่ยวกับอะไร|คืออะไร|มีอะไรบ้าง|ว่าอย่างไร|เป็นอย่างไร|\?)*$"
    core = re.sub(prefix_pat, "", q, flags=re.IGNORECASE).strip()
    core = re.sub(topic_prefix, "", core, flags=re.IGNORECASE).strip()
    core = re.sub(suffix_pat, "", core, flags=re.IGNORECASE).strip()

    deictic_cores = {
        "เอกสารนี้", "เอกสารนั้น", "เอกสารดังกล่าว", "เอกสารที่แนบมา", "เอกสารที่แนบ",
        "ไฟล์นี้", "ไฟล์นั้น", "ไฟล์ดังกล่าว", "ไฟล์ที่แนบมา", "ไฟล์ที่แนบ",
        "ฉบับนี้", "ฉบับนั้น", "ฉบับดังกล่าว",
        "pdf นี้", "pdf นั้น", "deck นี้", "deck นั้น",
        "เอกสาร", "ไฟล์", "ฉบับ",
        "this document", "the document", "the attached document", "this file", "the file", "the attached file", "this pdf", "this deck",
    }
    if core in deictic_cores:
        return True
    en_patterns = [
        r"^(?:what\s+is\s+)?(?:this|the\s+attached|attached|the)\s+(?:document|file|pdf|deck)(?:\s+about|\s+summary|\s+content)?\??$",
        r"^(?:summarize|overview\s+of|tell\s+me\s+about)\s+(?:this|the\s+attached|attached|the)\s+(?:document|file|pdf|deck)\??$",
    ]
    return any(re.search(pat, q, re.IGNORECASE) for pat in en_patterns)


def _synthesize_document_level_summary_slots(
    plan: QueryPlan,
    result: RerankedResult,
    document_ids: set[str],
) -> tuple[QueryPlan, RerankedResult, str | None]:
    slots: list[EvidenceSlot] = []
    bindings_by_parent: dict[int, list[SlotEvidenceBinding]] = {}
    seen_labels: set[str] = set()
    for ordinal, doc_id in enumerate(sorted(document_ids), start=1):
        doc_parents = [
            (pos, parent)
            for pos, parent in enumerate(result.parent_chunks)
            if str(parent.document_id).strip() == doc_id
        ]
        first_parent = doc_parents[0][1] if doc_parents else None
        raw_name = str(getattr(first_parent, "document_name", "") or "").strip()
        clean_name = re.sub(r"\.[a-zA-Z0-9]+$", "", raw_name).strip() if raw_name else doc_id
        base_label = clean_name or doc_id
        if base_label in seen_labels:
            render_label = f"{base_label} ({doc_id})"
        else:
            render_label = base_label
        seen_labels.add(render_label)
        slot_id = f"slot-summary-{hashlib.sha256(doc_id.encode('utf-8')).hexdigest()[:12]}"
        slot = EvidenceSlot(
            slot_id=slot_id,
            subject=None,
            property="summary",
            request_text=plan.original_query,
            retrieval_query=f"{plan.standalone_query} {render_label}".strip(),
            requirement=SlotRequirement.REQUIRED,
            ordinal=ordinal,
            entity_key=doc_id,
            source_constraints=(
                SourceConstraint(
                    kind="scope.topic",
                    request_text=plan.original_query,
                    value=render_label,
                ),
            ),
            expected_cardinality="one",
            obligation_kind="bounded_summary",
            render_label=render_label,
        )
        slots.append(slot)
        for pos, parent in doc_parents:
            parent_text = str(parent.text or "")
            spans = _exact_summary_spans(parent_text, start=0, end=len(parent_text))
            if not spans and parent_text.strip():
                spans = ((parent_text.strip(), 0, len(parent_text)),)
            elif not spans:
                spans = ()
            bindings_by_parent.setdefault(pos, []).extend(
                SlotEvidenceBinding(
                    slot_id=slot_id,
                    evidence_id=parent.id,
                    source_unit_id=f"{parent.id}:span:{start}:{end}",
                    parent_id=parent.id,
                    raw_surface=surface,
                    document_id=doc_id,
                    page_start=parent.page_start,
                    page_end=parent.page_end,
                    start_offset=start,
                    end_offset=end,
                    entity_key=doc_id,
                    binding_kind="validated_parent_span",
                    structural_scope_surface=render_label,
                )
                for surface, start, end in spans
            )

    original_constraints = tuple(
        constraint
        for constraint in plan.evidence_slot_plan.constraints
        if not (
            constraint.kind.casefold() == "scope.topic"
            and not constraint.excluded
        )
    )
    selected_topics = tuple(dict.fromkeys(slot.render_label for slot in slots))
    is_full = is_full_document_summary(plan.standalone_query) or is_full_document_summary(plan.original_query)
    coverage_slot_plan = EvidenceSlotPlan(
        slots=tuple(slots),
        operation=plan.evidence_slot_plan.operation,
        completeness_policy="all_required" if (is_full or len(slots) <= 1) else "explicit_partial_allowed",
        decomposition_reason="content_grounded_summary",
        max_subqueries=plan.evidence_slot_plan.max_subqueries,
        constraints=original_constraints,
        expected_result_count=len(slots),
        overflowed=False,
        coverage_mode="bounded_summary",
        discovered_topic_ids=selected_topics,
        selected_topic_ids=selected_topics,
        required_topic_ids=selected_topics,
        omitted_topic_ids=(),
    )
    bound_parents = [
        replace(
            parent,
            evidence_slot_ids=tuple(
                binding.slot_id for binding in bindings_by_parent.get(position, ())
            ),
            slot_evidence_bindings=tuple(bindings_by_parent.get(position, ())),
        )
        for position, parent in enumerate(result.parent_chunks)
    ]
    updated_result = replace(
        result,
        parent_chunks=bound_parents,
        coverage_mode="bounded_summary",
        discovered_topic_ids=selected_topics,
        selected_topic_ids=selected_topics,
        required_topic_ids=selected_topics,
        omitted_topic_ids=(),
    )
    return replace(plan, evidence_slot_plan=coverage_slot_plan), updated_result, None


def _materialize_document_coverage_ownership(
    plan: QueryPlan,
    result: RerankedResult,
) -> tuple[QueryPlan, RerankedResult, str | None]:
    """Compile selected whole-document topics into source-owned obligations."""

    if plan.effective_intent not in {
        QueryIntent.DOCUMENT_OUTLINE,
        QueryIntent.DOCUMENT_SUMMARY,
    }:
        return plan, result, None
    if (
        result.decision not in {"document_coverage", "document_coverage_salient_subset"}
        or not result.parent_chunks
        or result.retrieval_count <= 0
        or (
            result.decision == "document_coverage"
            and result.evidence_count != result.retrieval_count
        )
        or any(
            parent.retrieval_source != "document_coverage"
            for parent in result.parent_chunks
        )
        or _has_explicit_topic_constraint(plan.evidence_slot_plan)
    ):
        return plan, result, None

    if any(not str(parent.document_id or "").strip() for parent in result.parent_chunks):
        return (
            plan,
            replace(result, parent_chunks=[], surviving_texts=[]),
            "document_coverage_topics_unavailable",
        )

    is_summary = plan.effective_intent is QueryIntent.DOCUMENT_SUMMARY
    sections = tuple(
        section
        for position, parent in enumerate(result.parent_chunks)
        for section in _coverage_sections(
            parent,
            parent_position=position,
            structural_boundaries_only=is_summary,
        )
    )
    document_ids = {
        str(parent.document_id).strip()
        for parent in result.parent_chunks
    }
    documents_with_topics = {section.document_id for section in sections}

    if is_summary:
        # For multi-document summaries, compile document-level obligations rather than
        # decomposing into granular topic slots across multiple distinct documents.
        if len(document_ids) > 1:
            logger.info(
                "Multi-document summary coverage detected (documents=%s); "
                "materializing document-level summary slots for %d chunks.",
                document_ids,
                len(result.parent_chunks),
            )
            return _synthesize_document_level_summary_slots(plan, result, document_ids)

        presentation_sections = tuple(
            section
            for position, parent in enumerate(result.parent_chunks)
            for section in _coverage_sections(
                parent,
                parent_position=position,
                structural_boundaries_only=False,
            )
        )
        presentation_docs_with_topics = {
            section.document_id for section in presentation_sections
        }
        presentation_topics = {
            (section.document_id, section.topic_key)
            for section in presentation_sections
        }
        structural_topics = {
            (section.document_id, section.topic_key) for section in sections
        }

        # If structural boundaries alone do not cover all documents, attempt presentation fallback
        if (not sections or document_ids != documents_with_topics) and (
            presentation_sections and document_ids == presentation_docs_with_topics
        ):
            sections = presentation_sections
            documents_with_topics = presentation_docs_with_topics
            logger.info(
                "Falling back to presentation topic boundaries for document summary."
            )
        elif presentation_topics != structural_topics and sections:
            logger.info(
                "Presentation topics diverged from structural boundaries; "
                "proceeding with surviving structural boundaries."
            )

        # If topics still do not cover all documents (e.g. lecture slides, unstructured text, or mixed multi-doc),
        # gracefully synthesize document-level summary slots and bind all retrieved chunks
        # instead of destructively wiping parent_chunks to [].
        if not sections or document_ids != documents_with_topics:
            logger.info(
                "Document coverage topic boundaries unavailable for all retrieved documents "
                "(documents=%s, documents_with_topics=%s); materializing content-grounded document slots for %d chunks.",
                document_ids,
                documents_with_topics,
                len(result.parent_chunks),
            )
            return _synthesize_document_level_summary_slots(plan, result, document_ids)

        ordered_sections_check: list[_DocumentCoverageSection] = []
        for section in sections:
            identity = (section.document_id, section.topic_key)
            if not any((s.document_id, s.topic_key) == identity for s in ordered_sections_check):
                ordered_sections_check.append(section)

        is_full = is_full_document_summary(plan.standalone_query) or is_full_document_summary(plan.original_query)
        has_markdown_headings = any(
            re.fullmatch(r"#{1,6}\s+\S.*", s.heading_surface)
            for s in sections
        )

        # General summary handling:
        # 1. Multi-document summaries always synthesize document-level obligations.
        # 2. Documents without explicit full scope or markdown structural boundaries synthesize document-level slots.
        if (
            len(document_ids) > 1
            or (not is_full and not has_markdown_headings)
        ):
            logger.info(
                "Document summary coverage: materializing content-grounded document slots for %d chunks "
                "(documents=%d, ordered_sections=%d, is_full=%s, has_markdown_headings=%s).",
                len(result.parent_chunks),
                len(document_ids),
                len(ordered_sections_check),
                is_full,
                has_markdown_headings,
            )
            return _synthesize_document_level_summary_slots(plan, result, document_ids)
    elif not sections or document_ids != documents_with_topics:
        return (
            plan,
            replace(result, parent_chunks=[], surviving_texts=[]),
            "document_coverage_topics_unavailable",
        )

    ordered_sections: list[_DocumentCoverageSection] = []
    occurrences: dict[tuple[str, str], list[_DocumentCoverageSection]] = {}
    for section in sections:
        identity = (section.document_id, section.topic_key)
        if identity not in occurrences:
            ordered_sections.append(section)
            occurrences[identity] = []
        occurrences[identity].append(section)

    is_full = is_full_document_summary(plan.standalone_query) or is_full_document_summary(plan.original_query)
    coverage_mode = (
        "full_summary"
        if (is_summary and is_full)
        else "bounded_summary"
        if is_summary
        else None
    )

    slots: list[EvidenceSlot] = []
    bindings_by_parent: dict[int, list[SlotEvidenceBinding]] = {}
    for ordinal, representative in enumerate(ordered_sections, start=1):
        identity = (representative.document_id, representative.topic_key)
        slot_id = _coverage_slot_id(
            intent=plan.effective_intent,
            document_id=representative.document_id,
            topic_key=representative.topic_key,
        )
        selected = representative
        if is_summary:
            exact_spans: tuple[tuple[str, int, int], ...] = ()
            for candidate in occurrences[identity]:
                parent_text = result.parent_chunks[candidate.parent_position].text
                exact_spans = _exact_summary_spans(
                    parent_text,
                    start=candidate.body_start,
                    end=candidate.body_end,
                )
                if exact_spans:
                    selected = candidate
                    break
            if not exact_spans:
                continue
            selected_spans = exact_spans
            binding_kind = "validated_parent_span"
            slots.append(
                EvidenceSlot(
                    slot_id=slot_id,
                    subject=None,
                    property="summary",
                    request_text=plan.original_query,
                    retrieval_query=f"{plan.standalone_query} {representative.topic}",
                    requirement=SlotRequirement.REQUIRED,
                    ordinal=ordinal,
                    entity_key=representative.topic_key,
                    source_constraints=(
                        SourceConstraint(
                            kind="scope.topic",
                            request_text=plan.original_query,
                            value=representative.topic,
                        ),
                    ),
                    expected_cardinality="one",
                    obligation_kind=coverage_mode or "bounded_summary",
                    render_label=representative.topic,
                )
            )
        else:
            selected_spans = (
                (
                    selected.heading_surface,
                    selected.heading_start,
                    selected.heading_end,
                ),
            )
            binding_kind = "validated_topic_owned_heading"
            slots.append(
                EvidenceSlot(
                    slot_id=slot_id,
                    subject=None,
                    property="heading",
                    request_text=plan.original_query,
                    retrieval_query=f"{plan.standalone_query} {representative.topic}",
                    requirement=SlotRequirement.REQUIRED,
                    ordinal=ordinal,
                    entity_key=representative.topic_key,
                    source_constraints=(
                        SourceConstraint(
                            kind="scope.topic",
                            request_text=plan.original_query,
                            value=representative.topic,
                        ),
                    ),
                    expected_cardinality="one",
                    obligation_kind="structural_requirement",
                    render_label=representative.topic,
                )
            )

        parent = result.parent_chunks[selected.parent_position]
        bindings_by_parent.setdefault(selected.parent_position, []).extend(
            SlotEvidenceBinding(
                slot_id=slot_id,
                evidence_id=parent.id,
                source_unit_id=f"{parent.id}:span:{start}:{end}",
                parent_id=parent.id,
                raw_surface=surface,
                document_id=parent.document_id,
                page_start=parent.page_start,
                page_end=parent.page_end,
                start_offset=start,
                end_offset=end,
                entity_key=representative.topic_key,
                binding_kind=binding_kind,
                structural_scope_surface=representative.heading_surface,
            )
            for surface, start, end in selected_spans
        )

    original_constraints = tuple(
        constraint
        for constraint in plan.evidence_slot_plan.constraints
        if not (
            constraint.kind.casefold() == "scope.topic"
            and not constraint.excluded
        )
    )
    discovered_topics = tuple(dict.fromkeys(s.topic for s in ordered_sections))
    selected_topics = tuple(dict.fromkeys(slot.render_label for slot in slots))
    omitted_topics = tuple(t for t in discovered_topics if t not in selected_topics)
    if result.omitted_topic_ids:
        omitted_topics = tuple(dict.fromkeys((*result.omitted_topic_ids, *omitted_topics)))
    if result.discovered_topic_ids:
        discovered_topics = tuple(dict.fromkeys((*result.discovered_topic_ids, *discovered_topics)))
    required_topics = (
        discovered_topics
        if coverage_mode == "full_summary"
        else selected_topics
    )

    coverage_slot_plan = EvidenceSlotPlan(
        slots=tuple(slots),
        operation=plan.evidence_slot_plan.operation,
        completeness_policy="all_required",
        decomposition_reason=(
            "structural_summary_topics"
            if is_summary
            else "structural_requirements"
        ),
        max_subqueries=plan.evidence_slot_plan.max_subqueries,
        constraints=original_constraints,
        expected_result_count=len(slots),
        overflowed=False,
        coverage_mode=coverage_mode,
        discovered_topic_ids=discovered_topics,
        selected_topic_ids=selected_topics,
        required_topic_ids=required_topics,
        omitted_topic_ids=omitted_topics,
    )
    bound_parents = [
        replace(
            parent,
            evidence_slot_ids=tuple(
                binding.slot_id for binding in bindings_by_parent.get(position, ())
            ),
            slot_evidence_bindings=tuple(bindings_by_parent.get(position, ())),
        )
        for position, parent in enumerate(result.parent_chunks)
    ]
    failure_decision = None
    if is_summary and not any(bindings_by_parent.values()):
        failure_decision = "document_summary_topic_unavailable"

    decision = result.decision
    if is_summary and is_full and omitted_topics:
        decision = "document_coverage_salient_subset"

    updated_result = replace(
        result,
        parent_chunks=bound_parents,
        coverage_mode=coverage_mode,
        discovered_topic_ids=discovered_topics,
        selected_topic_ids=selected_topics,
        required_topic_ids=required_topics,
        omitted_topic_ids=omitted_topics,
        decision=decision,
    )
    return (
        replace(plan, evidence_slot_plan=coverage_slot_plan),
        updated_result,
        failure_decision,
    )


def _materialize_application_collection_ownership(
    plan: QueryPlan,
    result: RerankedResult,
) -> tuple[QueryPlan, RerankedResult, str | None]:
    """Bind a complete selected application category from captured parents."""

    required = plan.evidence_slot_plan.required_slots
    if len(required) != 1:
        return plan, result, None
    slot = required[0]
    category = application_collection_category(slot)
    if category is None:
        return plan, result, None
    sources = tuple(
        (
            parent.text,
            parent.document_id,
            parent.ingestion_run_id,
            parent.chunk_index,
        )
        for parent in result.parent_chunks
    )
    spans, proof_positions = application_collection_source_proof(slot, sources)
    if not spans:
        return (
            plan,
            replace(result, parent_chunks=[], surviving_texts=[]),
            "application_collection_incomplete",
        )

    item_keys = tuple(dict.fromkeys(item_key for _p, item_key, _v, _s, _e in spans))
    bindings_by_parent: dict[int, list[SlotEvidenceBinding]] = {}
    for position, item_key, surface, start, end in spans:
        parent = result.parent_chunks[position]
        bindings_by_parent.setdefault(position, []).append(
            SlotEvidenceBinding(
                slot_id=slot.slot_id,
                evidence_id=parent.id,
                source_unit_id=f"{parent.id}:application:{item_key}:{start}:{end}",
                parent_id=parent.id,
                raw_surface=surface,
                document_id=parent.document_id,
                page_start=parent.page_start,
                page_end=parent.page_end,
                start_offset=start,
                end_offset=end,
                entity_key=item_key,
                binding_kind="validated_application_collection_item",
                structural_scope_surface=category,
            )
        )
    bound_parents = [
        replace(
            parent,
            evidence_slot_ids=(slot.slot_id,) if position in proof_positions else (),
            slot_evidence_bindings=tuple(bindings_by_parent.get(position, ())),
        )
        for position, parent in enumerate(result.parent_chunks)
    ]
    slot_plan = replace(
        plan.evidence_slot_plan,
        expected_result_count=len(item_keys),
        decomposition_reason="application_category_collection",
    )
    return (
        replace(plan, evidence_slot_plan=slot_plan),
        replace(result, parent_chunks=bound_parents),
        None,
    )


async def _emit_status(
    callback: StatusFn | None,
    stage: str,
    **details: Any,
) -> None:
    if callback is None:
        return
    try:
        result = callback(stage, details)
        if inspect.isawaitable(result):
            await result
    except Exception as exc:
        logger.debug("Query status callback failed at %s: %s", stage, exc)


def _contains_thai(text: str) -> bool:
    return any("\u0e00" <= character <= "\u0e7f" for character in text)


def _query_without_locator_mentions(text: str, locator_plan: LocatorPlan) -> str:
    """Relax locator kind markers while preserving their identity payload.

    A failed ``section 4`` lookup should search semantically for ``4`` and the
    remaining user subject, not embed the already disproven ``section`` kind
    and not discard the ordinal altogether.  Named headings similarly retain
    the user-provided name.  The later resolver still requires one canonical
    active-run candidate, so this changes acquisition recall without weakening
    structural acceptance.
    """

    output = text
    for mention in sorted(
        locator_plan.mentions,
        key=lambda item: item.span[0],
        reverse=True,
    ):
        start, end = mention.span
        if 0 <= start < end <= len(output):
            identity = mention.ordinal or mention.name or ""
            output = f"{output[:start]} {identity} {output[end:]}"
    return " ".join(output.split()) or text


def _roman_to_int(value: str) -> int | None:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    previous = 0
    for character in reversed(value.upper()):
        current = values.get(character)
        if current is None:
            return None
        if current < previous:
            total -= current
        else:
            total += current
            previous = current
    return total or None


def _int_to_roman(value: int) -> str:
    pairs = (
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
        (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    )
    output: list[str] = []
    remaining = value
    for amount, token in pairs:
        while remaining >= amount:
            output.append(token)
            remaining -= amount
    return "".join(output)


def _shift_locator(locator: QueryLocator, offset: int) -> str:
    if locator.value.isdigit():
        shifted = max(1, int(locator.value) + offset)
        rendered_value = str(shifted)
    else:
        numeric = _roman_to_int(locator.value)
        if numeric is None:
            return locator.raw_text
        shifted = max(1, numeric + offset)
        rendered_value = _int_to_roman(shifted)

    return re.sub(
        r"(?:[0-9๐-๙]{1,4}|[ivxlcdm]{1,8})\s*$",
        rendered_value,
        locator.raw_text,
        flags=re.IGNORECASE,
    )


def resolve_follow_up_query(
    user_query: str,
    previous_query: str,
    classification: QueryClassification,
) -> str:
    """Resolve a conservative follow-up without asking an LLM to invent context."""

    normalized = " ".join(user_query.split())
    if (
        not classification.locators
        and classify_query(user_query).answer_contract is AnswerContract.CLARIFY
    ):
        # A subjectless follow-up inherits the previous user scope while
        # retaining the new question, rather than answering the old turn.
        return f"{' '.join(previous_query.split())} {normalized}"
    locators = classification.locators
    if len(locators) == 1:
        offset = 0
        if re.search(r"ถัดไป|ต่อไป|\bnext\b", normalized, re.IGNORECASE):
            offset = 1
        elif re.search(r"ก่อนหน้า|ที่แล้ว|\bprevious\b", normalized, re.IGNORECASE):
            offset = -1
        locator_text = _shift_locator(locators[0], offset)
        if re.search(
            r"(?:คัดข้อความ|ขอข้อความ(?:ทั้งหมด|ครบ)?|quote|verbatim|"
            r"entire\s+(?:section|chapter)|full\s+(?:section|chapter))",
            previous_query,
            re.IGNORECASE,
        ):
            # Keep the user's literal-quotation operation and document scope;
            # only advance the explicit ordinal proven by the prior turn.
            return re.sub(
                re.escape(locators[0].raw_text),
                locator_text,
                " ".join(previous_query.split()),
                count=1,
            )
        if _contains_thai(user_query + previous_query):
            return f"{locator_text} กล่าวถึงอะไร"
        return f"What does {locator_text} say?"

    attribute_refinement = re.fullmatch(
        r"(?:แล้ว\s*)?(?:ชื่อ(?:อะไร|ใคร)?|ตำแหน่ง(?:อะไร|ใด)?|"
        r"ชื่อ\s*(?:และ|กับ)\s*ตำแหน่ง)"
        r"(?:\s*(?:และ|กับ)\s*(?:ชื่อ|ตำแหน่ง)(?:อะไร|ใด)?)?"
        r"(?:\s*บ้าง)?[?.!]*|"
        r"(?:and\s+)?(?:what\s+are\s+)?(?:their\s+)?"
        r"(?:names?|positions?|roles?)"
        r"(?:\s+and\s+(?:names?|positions?|roles?))?[?.!]*",
        normalized,
        re.IGNORECASE,
    )
    if attribute_refinement:
        # Carry only the previous user question, never assistant prose. Keep
        # the new requested attributes instead of silently replacing them with
        # the prior query as the old resolver did.
        return f"{' '.join(previous_query.split())} {normalized}"

    # No single trusted locator is available. Reuse the previous *user query*
    # verbatim; never import prior assistant prose or manufacture a subject.
    return " ".join(previous_query.split())


def build_query_plan(
    user_query: str,
    *,
    previous_query: str | None = None,
) -> QueryPlan:
    """Classify a turn and resolve FOLLOW_UP into a standalone query."""

    previous_application_kind = classify_application_request(previous_query or "")
    selected_application_kind = (
        application_category_reply(user_query)
        if previous_application_kind is ApplicationRequestKind.AMBIGUOUS
        else ApplicationRequestKind.NONE
    )
    classification = classify_query(user_query, previous_query=previous_query)
    standalone_query = user_query
    history_used = False
    unresolved_follow_up = (
        previous_query is None
        and classify_query(user_query, previous_query="context-present").intent
        is QueryIntent.FOLLOW_UP
    )

    if selected_application_kind is not ApplicationRequestKind.NONE:
        thai = bool(re.search(r"[\u0e00-\u0e7f]", user_query))
        standalone_query = {
            ApplicationRequestKind.DOCUMENTS: (
                "สมัครต้องใช้เอกสารอะไรบ้าง"
                if thai else "Which documents are required to apply?"
            ),
            ApplicationRequestKind.ELIGIBILITY: (
                "ผู้สมัครต้องมีคุณสมบัติอะไรบ้าง"
                if thai else "What qualifications are required to apply?"
            ),
            ApplicationRequestKind.PROCEDURE: (
                "ขั้นตอนการสมัครมีอะไรบ้าง"
                if thai else "What are the steps to apply?"
            ),
        }[selected_application_kind]
        classification = QueryClassification(
            intent=QueryIntent.FOLLOW_UP,
            confidence=0.99,
            reason="application_category_follow_up",
            answer_contract=AnswerContract.DIRECT,
        )
        history_used = True
    elif classification.intent is QueryIntent.FOLLOW_UP and previous_query:
        standalone_query = resolve_follow_up_query(
            user_query,
            previous_query,
            classification,
        )
        history_used = True

    effective = classify_query(standalone_query)
    if classify_application_request(standalone_query) is ApplicationRequestKind.AMBIGUOUS:
        effective = replace(
            effective,
            answer_contract=AnswerContract.CLARIFY,
            reason="ambiguous_application_scope",
        )
    if effective.intent is QueryIntent.FOLLOW_UP:
        # Defensive fallback: a standalone query cannot remain contextual.
        effective = QueryClassification(
            intent=QueryIntent.FACT_QA,
            confidence=0.50,
            reason="unresolved_follow_up_fallback",
        )

    answer_spec = build_answer_spec(standalone_query, effective)
    locator_plan = build_locator_plan(standalone_query)
    evidence_slot_plan = (
        EvidenceSlotPlan()
        if effective.answer_contract is AnswerContract.CLARIFY
        and classify_application_request(standalone_query)
        is ApplicationRequestKind.AMBIGUOUS
        else build_evidence_slot_plan(
            standalone_query,
            effective,
            answer_spec,
            locator_plan,
        )
    )
    return QueryPlan(
        original_query=user_query,
        standalone_query=standalone_query,
        classification=classification,
        effective_classification=effective,
        previous_query=previous_query if history_used else None,
        history_used=history_used,
        unresolved_follow_up=unresolved_follow_up,
        answer_spec=answer_spec,
        locator_plan=locator_plan,
        evidence_slot_plan=evidence_slot_plan,
    )


async def load_authorized_documents(
    *,
    organization_id: str,
    bot_id: str,
    supabase: AsyncClient | None = None,
) -> tuple[AuthorizedDocument, ...]:
    """Load the complete bot-linked inventory within the authorized tenant."""

    client = supabase or get_supabase()
    page_size = 200
    start = 0
    document_rows: list[dict[str, Any]] = []
    while True:
        response = await (
            client.table("documents")
            .select("id, name, status, active_ingestion_run_id")
            .eq("organization_id", organization_id)
            .contains("bot_ids", [bot_id])
            .order("name")
            .range(start, start + page_size - 1)
        ).execute()
        rows = response.data or []
        for row in rows:
            document_id = str(row.get("id") or "").strip()
            if not document_id:
                continue
            document_rows.append(dict(row))
        if len(rows) < page_size:
            break
        start += page_size
        if start >= 2000:
            raise SemanticPlannerError("document_inventory_too_large")
    active_pairs = {
        (str(row.get("id") or ""), str(row.get("active_ingestion_run_id") or ""))
        for row in document_rows
        if row.get("id") and row.get("active_ingestion_run_id")
    }
    identities_by_pair: dict[tuple[str, str], list[SourceTitleIdentity]] = {}
    if active_pairs:
        try:
            identity_rows = []
            ordered_pairs = sorted(active_pairs)
            for batch_start in range(0, len(ordered_pairs), 100):
                batch_pairs = ordered_pairs[batch_start:batch_start + 100]
                title_offset = 0
                while True:
                    identity_response = await (
                        client.table("document_title_identities")
                        .select("document_id, ingestion_run_id, title, identity_kind, page_number, source_block_ids, candidate_order, extractor_version")
                        .eq("organization_id", organization_id)
                        .in_("document_id", sorted({item[0] for item in batch_pairs}))
                        .in_("ingestion_run_id", sorted({item[1] for item in batch_pairs}))
                        .order("document_id").order("candidate_order")
                        .range(title_offset, title_offset + 199)
                    ).execute()
                    title_rows = list(identity_response.data or [])
                    identity_rows.extend(title_rows)
                    if len(title_rows) < 200:
                        break
                    title_offset += 200
                    if title_offset > 1200:
                        raise SemanticPlannerError("document_identity_inventory_too_large")
            for row in identity_rows:
                pair = (
                    str(row.get("document_id") or ""),
                    str(row.get("ingestion_run_id") or ""),
                )
                # The two IN filters form a superset when several documents
                # are loaded; require the exact active document/run pair here.
                if pair not in active_pairs or row.get("extractor_version") != TITLE_IDENTITY_VERSION:
                    continue
                if is_page_furniture_title(str(row.get("title") or "")):
                    continue
                identities_by_pair.setdefault(pair, []).append(
                    SourceTitleIdentity(
                        title=str(row.get("title") or "").strip(),
                        identity_kind=str(row.get("identity_kind") or "first_page_heading"),
                        page_number=int(row.get("page_number") or 1),
                        source_block_ids=tuple(
                            str(value) for value in (row.get("source_block_ids") or ())
                        ),
                        candidate_order=int(row.get("candidate_order") or 0),
                        ingestion_run_id=pair[1],
                        extractor_version=row["extractor_version"],
                    )
                )
        except Exception as exc:
            if str(getattr(exc, "code", "")) not in {"42P01", "PGRST205"}:
                raise SemanticPlannerError("document_identity_inventory_unavailable") from exc
            # Compatibility is limited to the explicitly absent additive table.
            # Transport, authorization and malformed responses must fail closed.
            logger.info("Source title identity migration is not deployed; using filename inventory")

    return tuple(
        AuthorizedDocument(
            id=str(row.get("id") or ""),
            name=str(row.get("name") or "Untitled document").strip(),
            status=str(row.get("status") or "unknown").strip().casefold(),
            active_ingestion_run_id=(
                str(row["active_ingestion_run_id"])
                if row.get("active_ingestion_run_id")
                else None
            ),
            title_identities=tuple(
                identities_by_pair.get(
                    (
                        str(row.get("id") or ""),
                        str(row.get("active_ingestion_run_id") or ""),
                    ),
                    (),
                )
            ),
        )
        for row in document_rows
    )


def _semantic_classification(decision: SemanticDecision) -> QueryClassification:
    intent_map = {
        "fact_qa": QueryIntent.FACT_QA,
        "document_metadata": QueryIntent.FACT_QA,
        "document_overview": QueryIntent.DOCUMENT_SUMMARY,
        "document_outline": QueryIntent.DOCUMENT_OUTLINE,
        "section_lookup": QueryIntent.SECTION_LOOKUP,
        "comparison": QueryIntent.COMPARISON,
        "clarify": QueryIntent.FACT_QA,
        "refuse": QueryIntent.FACT_QA,
    }
    contract = (
        AnswerContract.CLARIFY
        if decision.intent == "clarify"
        else AnswerContract.REFUSE
        if decision.intent == "refuse"
        else AnswerContract.DIRECT
    )
    comparison_plan = (
        ComparisonPlan.from_terms(decision.comparison_terms)
        if decision.intent == "comparison"
        else None
    )
    return QueryClassification(
        intent=intent_map[decision.intent],
        confidence=decision.confidence,
        reason=f"{SEMANTIC_PLAN_VERSION}:{decision.intent}",
        # Structural locator extraction is deterministic and does not infer
        # semantic intent. The model-owned decision above remains the only
        # live owner of question meaning.
        locators=extract_query_locators(decision.standalone_query),
        comparison_terms=(
            comparison_plan.terms
            if comparison_plan is not None and comparison_plan.is_valid
            else None
        ),
        comparison_plan=comparison_plan,
        answer_contract=contract,
        answer_subject=decision.subject,
    )


def _semantic_answer_spec(decision: SemanticDecision) -> AnswerSpecification:
    shape = AnswerShape(decision.answer_shape)
    qualifiers = tuple(
        SemanticConstraint(
            kind=item.kind,
            key=item.key,
            value=item.value,
            description=item.description,
        )
        for item in decision.qualifiers
    )
    relations = tuple(
        SemanticConstraint(
            kind=item.kind,
            key=item.key,
            value=item.value,
            description=item.description,
        )
        for item in decision.relations
    )
    filters = list(decision.filters)
    filters.extend(
        f"exclude:{item.value}"
        for item in (*decision.qualifiers, *decision.relations)
        if item.excluded
    )
    from app.services.lean_verification import _COUNT_REQUEST, _QUOTATION_REQUEST

    scope = dict(decision.scope)
    if decision.subject and "subject" not in scope:
        scope["subject"] = decision.subject
    _non_strict_partial_default = (
        decision.operation.casefold() in {"extract", "summarize", "explain", "analyze"}
        and shape is not AnswerShape.COMPARISON
        and decision.cardinality.casefold() != "all"
        and not decision.cardinality.casefold().startswith("exact:")
        and not _QUOTATION_REQUEST.search(decision.standalone_query)
        and not _COUNT_REQUEST.search(decision.standalone_query)
        and (
            shape in {AnswerShape.RECORDS, AnswerShape.SUMMARY}
            or sum(1 for item in decision.requested_fields if item.required) >= 2
        )
    )
    effective_allow_partial = bool(decision.allow_partial or _non_strict_partial_default)
    return AnswerSpecification(
        answer_shape=shape,
        operation=decision.operation,
        response_language=decision.response_language,
        cardinality=decision.cardinality,
        requested_fields=tuple(
            RequestedField(
                # A Thai day-count label is the same typed duration field.
                # Keeping the literal label made source acquisition and
                # claim assignment disagree even when both saw the same
                # source-owned deadline clause.
                key=("duration" if item.key.strip() == "จำนวนวัน" else item.key),
                description=item.description,
                required=item.required,
            )
            for item in decision.requested_fields
        ),
        scope=scope,
        qualifiers=qualifiers,
        relations=relations,
        filters=tuple(filters),
        allow_partial=effective_allow_partial,
        unsupported_qualifier_policy="refusal",
        confidence=decision.confidence,
        planner_reason=f"{SEMANTIC_PLAN_VERSION}:{decision.intent}",
        render_style=(
            "application_collection"
            if decision.scope.get("application_category")
            in {"documents", "eligibility", "procedure"}
            else "semantic"
        ),
    )


def _thai(text: str) -> bool:
    return bool(re.search(r"[\u0e00-\u0e7f]", text or ""))


def _document_inventory_answer(
    query: str,
    documents: tuple[AuthorizedDocument, ...],
) -> str:
    thai = _thai(query)
    if not documents:
        return (
            "บอทนี้ยังไม่ได้ผูกเอกสารครับ"
            if thai else "This bot does not have any linked documents yet."
        )
    lines = []
    for document in documents:
        status = "พร้อมใช้งาน" if document.ready else document.status
        lines.append(f"- {document.name} ({status})")
    heading = (
        "เอกสารที่ผูกกับบอทนี้มีดังนี้:"
        if thai else "This bot has the following linked documents:"
    )
    return f"{heading}\n" + "\n".join(lines)


def _clarification_answer(
    query: str,
    reason: str | None,
    documents: tuple[AuthorizedDocument, ...],
) -> str:
    thai = _thai(query)
    if reason == "multiple_documents" and documents:
        choices = "\n".join(f"- {item.name}" for item in documents)
        prompt = (
            "หมายถึงเอกสารฉบับใดครับ?"
            if thai else "Which document do you mean?"
        )
        return f"{prompt}\n{choices}"
    if reason == "document_not_found":
        choices = "\n".join(f"- {item.name}" for item in documents)
        prompt = (
            "ไม่พบชื่อเอกสารที่ระบุในเอกสารที่บอทนี้เข้าถึงได้ กรุณาเลือกเอกสารครับ"
            if thai
            else "I could not match that title to an accessible document. Please choose a document."
        )
        return f"{prompt}\n{choices}" if choices else prompt
    if reason == "document_reference_unproven":
        choices = "\n".join(f"- {item.name}" for item in documents)
        prompt = (
            "กรุณาระบุชื่อเอกสารที่ต้องการ หรือระบุหัวข้อที่ต้องการสรุปครับ"
            if thai else "Please name the document or specify the topic you want summarized."
        )
        return f"{prompt}\n{choices}" if choices else prompt
    if reason == "application_category":
        return (
            "ต้องการทราบคุณสมบัติผู้สมัคร เอกสารที่ต้องเตรียม หรือขั้นตอนการสมัครครับ?"
            if thai
            else "Do you want the eligibility requirements, required documents, or application steps?"
        )
    return (
        "กรุณาระบุข้อมูลที่ต้องการเพิ่มเติมครับ"
        if thai else "Please clarify what information you need."
    )


def _unavailable_document_answer(
    query: str,
    documents: tuple[AuthorizedDocument, ...],
) -> str:
    thai = _thai(query)
    if not documents:
        return (
            "บอทนี้ยังไม่มีเอกสารที่พร้อมใช้ตอบคำถามครับ"
            if thai else "This bot has no documents ready for answering yet."
        )
    names = ", ".join(document.name for document in documents)
    return (
        f"พบเอกสาร {names} แต่เนื้อหายังไม่พร้อมสำหรับตอบคำถามครับ"
        if thai
        else f"I found {names}, but its content is not ready for answering yet."
    )


def _content_evidence_unavailable_answer(
    query: str,
    documents: tuple[AuthorizedDocument, ...],
) -> str:
    names = ", ".join(document.name for document in documents)
    if _thai(query):
        return (
            f"เอกสารคือ {names} แต่ยังไม่มีหลักฐานจากเนื้อหาที่เพียงพอ"
            "สำหรับตอบคำถามนี้ครับ"
        )
    return (
        f"The document is {names}, but its content does not provide enough "
        "evidence to answer this question."
    )


_WRAPPED_REF_LEAD_RE = re.compile(
    r"^(?:(?:ตาม|จาก|ใน|ของ|แห่ง|ภายใต้|สำหรับ|เกี่ยวกับ|เรื่อง|ว่าด้วย|under|from|in|per|according\s+to)\s*)?"
    r"(?:(?:เอกสาร|ไฟล์|document|file)\s*[:：]?\s*)?",
    re.IGNORECASE,
)
_WRAPPED_REF_TRAIL_LOCATOR_RE = re.compile(
    r"\s*(?:มาตรา|ข้อ|หมวด|ส่วน(?:ที่)?|ตาราง|หน้า|ภาคผนวก|"
    r"section|article|clause|chapter|rule|table|page|appendix)\s*[0-9๐-๙ivxlcdm]+.*$",
    re.IGNORECASE,
)
_PAREN_STRUCTURAL_LOCATOR_RE = re.compile(
    r"^(?:มาตรา|ข้อ(?:บังคับ)?|หมวด|ส่วน(?:ที่)?|ตาราง|หน้า|ภาคผนวก|บท(?:ที่)?|"
    r"section|article|clause|chapter|part|table|page|appendix|rule)\b",
    re.IGNORECASE,
)
_FICTIONAL_DOC_MARKER_RE = re.compile(
    r"\b(?:fictional|nonexistent|missing|unknown|imaginary|fake|bogus)\b",
    re.IGNORECASE,
)


def _strip_wrapped_document_reference(reference_text: str) -> str:
    """Strip boundary prepositions, artifact labels, and trailing locator clauses from a planner reference."""
    cleaned = str(reference_text or "").strip(" '\"“”‘’")
    cleaned = _WRAPPED_REF_LEAD_RE.sub("", cleaned).strip()
    cleaned = _WRAPPED_REF_TRAIL_LOCATOR_RE.sub("", cleaned).strip(" \t:;-–—,.")
    return cleaned


def _recover_query_unique_document_identity(
    user_query: str,
    documents: Sequence[AuthorizedDocument],
    effective_reference_text: str | None,
) -> tuple[tuple[str, ...], str | None]:
    """Recover unique query-verified document identity when the planner wrapped a valid title/filename."""
    if not effective_reference_text:
        return (), effective_reference_text
    query_only_matches = matching_document_ids(user_query, documents, reference_text=None)
    if len(query_only_matches) != 1:
        return (), effective_reference_text
    cand_doc = next((d for d in documents if str(d.id) == query_only_matches[0]), None)
    if cand_doc is None:
        return (), effective_reference_text

    eff_clean = str(effective_reference_text).strip(" '\"“”‘’")
    # Guard 1: reject conflicting or missing explicit filenames inside effective_reference_text.
    if _KNOWN_FILE_EXT_RE.search(eff_clean):
        if _explicit_filename_reference_matches_document(eff_clean, cand_doc, documents, eff_clean) is None:
            return (), effective_reference_text

    # Guard 2: reject conflicting year, quarter, or edition qualifiers inside effective_reference_text.
    req_periods = tuple(dict.fromkeys((*split_title_period(eff_clean)[1], *_extract_embedded_period_values(eff_clean))))
    if req_periods:
        file_surfaces = filename_identity_surfaces(str(getattr(cand_doc, "name", "") or ""))
        cand_surfaces = [*file_surfaces, *(str(getattr(i, "title", "") or "") for i in active_title_identities(cand_doc))]
        observed: dict[str, set[str]] = {}
        for surface in cand_surfaces:
            for key, val in split_title_period(surface)[1]:
                observed.setdefault(key, set()).add(val)
        if file_surfaces:
            for key, val in _filename_stem_period_values(file_surfaces[-1]):
                observed.setdefault(key, set()).add(val)
        for key, val in req_periods:
            obs_set = observed.get(key, set())
            if key == "year":
                canon_obs = {_canonical_year(o) for o in obs_set}
                canon_v = _canonical_year(val)
                if canon_obs != {canon_v} and not (
                    len(val) == 2 and len(canon_obs) == 1 and any(o.endswith(val) for o in (obs_set | canon_obs))
                ):
                    return (), effective_reference_text
            elif obs_set != {val}:
                return (), effective_reference_text

    # Guard 3: reject if the reference base names any other corpus document.
    stripped_ref = _strip_wrapped_document_reference(eff_clean)
    check_keys = {
        normalize_title_identity(split_title_period(candidate)[0])
        for candidate in (eff_clean, stripped_ref)
        if candidate and split_title_period(candidate)[0]
    }
    check_keys.discard("")
    if check_keys:
        for other in documents:
            if str(getattr(other, "id", "")) == str(cand_doc.id):
                continue
            other_surfaces = (
                *filename_identity_surfaces(str(getattr(other, "name", "") or "")),
                *(str(getattr(i, "title", "") or "") for i in active_title_identities(other)),
            )
            if any(
                normalize_title_identity(split_title_period(surf)[0]) in check_keys
                for surf in other_surfaces
                if split_title_period(surf)[0]
            ):
                return (), effective_reference_text

    # Guard 4: accept only if wrapper-stripped ref verifies cand_doc OR wrapper was non-literal model formatting.
    if stripped_ref and stripped_ref != eff_clean:
        if matching_document_ids(user_query, (cand_doc,), reference_text=stripped_ref) == (str(cand_doc.id),):
            return query_only_matches, stripped_ref
    paren_split = _split_parenthesized_reference(eff_clean)
    if paren_split is not None:
        outer_raw, inner_raw = paren_split
        inner_clean = inner_raw.strip(" '\"“”‘’")
        outer_cand = _strip_wrapped_document_reference(outer_raw) or outer_raw.strip(" '\"“”‘’")
        if (
            inner_clean
            and outer_cand
            and not _KNOWN_FILE_EXT_RE.search(inner_clean)
            and not _FICTIONAL_DOC_MARKER_RE.search(inner_clean)
        ):
            inner_base = split_title_period(inner_clean)[0]
            inner_key = normalize_title_identity(inner_base) if inner_base else ""
            inner_conflicts_other = bool(
                inner_key
                and any(
                    str(getattr(other, "id", "")) != str(cand_doc.id)
                    and any(
                        (surf_base := split_title_period(surf)[0])
                        and normalize_title_identity(surf_base) == inner_key
                        for surf in (
                            *filename_identity_surfaces(str(getattr(other, "name", "") or "")),
                            *(str(getattr(i, "title", "") or "") for i in active_title_identities(other)),
                        )
                    )
                    for other in documents
                )
            )
            if (
                not inner_conflicts_other
                and matching_document_ids(user_query, (cand_doc,), reference_text=outer_cand) == (str(cand_doc.id),)
            ):
                cand_file_surfaces = filename_identity_surfaces(str(getattr(cand_doc, "name", "") or ""))
                exact_filename_in_query = bool(
                    cand_file_surfaces
                    and _FILENAME_EXT_RE.search(cand_file_surfaces[0])
                    and _phrase_in_query(cand_file_surfaces[0], user_query, require_distinctive=False)
                )
                is_structural_inner = bool(_PAREN_STRUCTURAL_LOCATOR_RE.match(inner_clean))
                if exact_filename_in_query or is_structural_inner:
                    return query_only_matches, outer_cand
    if not literal_reference_in_query(effective_reference_text, user_query):
        return query_only_matches, None
    return (), effective_reference_text


_CROSS_SCRIPT_DOC_CLASSES: tuple[tuple[str, str, str], ...] = (
    ("act", r"\b(?:acts?|statutes?|legislation|laws?)\b", r"พระราชบัญญัติ|พ\.?\s*ร\.?\s*บ\.?|พระราชกำหนด|พ\.?\s*ร\.?\s*ก\.?|กฎหมาย"),
    ("standard", r"\bstandards?\b", r"มาตรฐาน"),
    ("report", r"\breports?\b", r"รายงาน"),
    ("manual", r"\b(?:manuals?|guides?|guidelines?|handbooks?)\b", r"คู่มือ|แนวทาง"),
    ("regulation", r"\b(?:regulations?|rules?|charters?|bylaws?)\b", r"ระเบียบ|ข้อบังคับ"),
    ("notification", r"\b(?:notifications?|announcements?|orders?|directives?)\b", r"ประกาศ|คำสั่ง"),
    ("policy", r"\bpolic(?:y|ies)\b", r"นโยบาย"),
)


def _canonical_doc_title(document: AuthorizedDocument) -> str | None:
    for ident in active_title_identities(document):
        title = str(getattr(ident, "title", "") or "").strip()
        if title:
            base, _ = split_title_period(title)
            return base or title
    stems = filename_identity_surfaces(str(getattr(document, "name", "") or ""))
    if stems:
        base, _ = split_title_period(stems[-1])
        return base or stems[-1]
    return None


def _doc_observed_periods(document: AuthorizedDocument) -> dict[str, set[str]]:
    file_surfaces = filename_identity_surfaces(str(getattr(document, "name", "") or ""))
    cand_surfaces = [*file_surfaces, *(str(getattr(i, "title", "") or "") for i in active_title_identities(document))]
    observed: dict[str, set[str]] = {}
    for surface in cand_surfaces:
        for key, val in split_title_period(surface)[1]:
            observed.setdefault(key, set()).add(val)
    if file_surfaces:
        for key, val in _filename_stem_period_values(file_surfaces[-1]):
            observed.setdefault(key, set()).add(val)
    return observed


def _periods_match_observed(req_periods: Sequence[tuple[str, str]], observed: Mapping[str, set[str]]) -> bool:
    for key, val in req_periods:
        obs_set = observed.get(key, set())
        if key == "year":
            canon_obs = {_canonical_year(o) for o in obs_set}
            canon_v = _canonical_year(val)
            if (
                canon_obs != {canon_v}
                and not (len(canon_obs) > 1 and canon_v in canon_obs)
                and not (
                    len(val) == 2 and len(canon_obs) == 1 and any(o.endswith(val) for o in (obs_set | canon_obs))
                )
            ):
                return False
        elif obs_set != {val}:
            return False
    return True


def _validate_planner_natural_title_candidate(
    user_query: str,
    documents: Sequence[AuthorizedDocument],
    effective_reference_text: str | None,
    decision: SemanticDecision,
    *,
    cross_script: bool,
) -> dict[str, Any] | None:
    """Run shared fail-closed validation on a planner-proposed natural-title candidate."""
    if not effective_reference_text or len(decision.document_ids) != 1 or decision.intent == "clarify":
        return None
    if float(getattr(decision, "confidence", 0.0) or 0.0) < 0.7:
        return None
    eff_clean = normalize_thai_nfkc(str(effective_reference_text or "")).strip(" '\"“”‘’")
    if not eff_clean or _KNOWN_FILE_EXT_RE.search(eff_clean) or _FICTIONAL_DOC_MARKER_RE.search(eff_clean):
        return None
    cand_doc = next((d for d in documents if str(d.id) == decision.document_ids[0]), None)
    if cand_doc is None:
        return None
    cand_titles = [
        str(getattr(i, "title", "") or "").strip()
        for i in active_title_identities(cand_doc)
        if str(getattr(i, "title", "") or "").strip()
    ]
    if not cand_titles:
        return None
    eff_thai = bool(re.search(r"[\u0e00-\u0e7f]", eff_clean))
    has_same_script_title = any(bool(re.search(r"[\u0e00-\u0e7f]", t)) == eff_thai for t in cand_titles)
    if cross_script and has_same_script_title:
        return None
    if not cross_script and not has_same_script_title:
        return None

    ref_base, base_periods = split_title_period(eff_clean)
    req_periods = tuple(dict.fromkeys((
        *base_periods,
        *_extract_embedded_period_values(eff_clean),
        *(_period_for_title_mention(user_query, ref_base) if ref_base else ()),
    )))
    cand_observed = _doc_observed_periods(cand_doc)
    if req_periods and not _periods_match_observed(req_periods, cand_observed):
        return None

    file_surfaces = filename_identity_surfaces(str(getattr(cand_doc, "name", "") or ""))
    cand_surfaces = [*file_surfaces, *cand_titles]
    cand_surface_digits = " ".join(cand_surfaces).translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    cand_acrs = {
        acr.casefold()
        for s in cand_surfaces
        for acr in (
            *re.findall(r"(?<![A-Za-z0-9])([A-Z]{2,10})(?![A-Za-z0-9])", s),
            *_computed_title_acronyms(s),
        )
    } | {
        re.sub(r"\.", "", m.group(1)).casefold()
        for s in cand_surfaces
        for m in _THAI_ORG_ABBREV_RE.finditer(s)
    }

    eff_expanded = _expand_thai_statutory_prefixes(eff_clean)
    eff_acrs = [
        m.group(1)
        for m in _LATIN_UPPER_ACRONYM_RE.finditer(eff_expanded)
        if m.group(1) not in {"TH", "EN", "BE", "CE", "FY"}
        and m.group(1).casefold() not in _ANCHOR_STOPWORDS
    ]
    if any(acr.casefold() not in cand_acrs for acr in eff_acrs):
        return None
    eff_thai_abbrs = [
        m.group(1)
        for m in _THAI_ORG_ABBREV_RE.finditer(eff_expanded)
        if m.group(1).casefold() not in _ANCHOR_STOPWORDS
    ]
    if any(re.sub(r"\.", "", abbr).casefold() not in cand_acrs for abbr in eff_thai_abbrs):
        return None

    period_nums = {
        _canonical_year(v) if k == "year" else v
        for k, v in req_periods
    } | {v for _k, v in req_periods}
    eff_nums = {
        n
        for n in re.findall(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])", _period_surface(eff_clean))
        if n not in period_nums and _canonical_year(n) not in period_nums
    }
    if any(not re.search(rf"(?<!\d){re.escape(n)}(?!\d)", cand_surface_digits) for n in eff_nums):
        return None

    return {
        "eff_clean": eff_clean,
        "ref_base": ref_base,
        "eff_thai": eff_thai,
        "cand_doc": cand_doc,
        "cand_surfaces": cand_surfaces,
        "req_periods": req_periods,
        "cand_observed": cand_observed,
        "eff_acrs": eff_acrs,
        "eff_thai_abbrs": eff_thai_abbrs,
        "eff_nums": eff_nums,
    }


def _recover_cross_lingual_natural_title_identity(
    user_query: str,
    documents: Sequence[AuthorizedDocument],
    effective_reference_text: str | None,
    decision: SemanticDecision,
) -> tuple[tuple[str, ...], str | None]:
    """Resolve one planner-selected document when the natural title is translated across Thai/English scripts."""
    ctx = _validate_planner_natural_title_candidate(
        user_query, documents, effective_reference_text, decision, cross_script=True,
    )
    if ctx is None:
        return (), None
    eff_clean = ctx["eff_clean"]
    eff_thai = ctx["eff_thai"]
    cand_doc = ctx["cand_doc"]
    cand_surfaces = ctx["cand_surfaces"]
    req_periods = ctx["req_periods"]
    cand_observed = ctx["cand_observed"]
    eff_acrs = ctx["eff_acrs"]
    eff_nums = ctx["eff_nums"]

    anchor_ok = False
    # Path A: matching canonical year + doc-type class uniquely selecting cand_doc
    req_canon_years = {_canonical_year(v) for k, v in req_periods if k == "year"}
    cand_canon_years = {_canonical_year(y) for y in cand_observed.get("year", set())}
    matched_years = req_canon_years & cand_canon_years
    eff_classes = {
        cname
        for cname, en_pat, th_pat in _CROSS_SCRIPT_DOC_CLASSES
        if re.search(th_pat if eff_thai else en_pat, eff_clean, re.IGNORECASE)
    }
    if matched_years and eff_classes:
        for yr in matched_years:
            for cname, en_pat, th_pat in _CROSS_SCRIPT_DOC_CLASSES:
                if cname not in eff_classes:
                    continue
                target_pat = en_pat if eff_thai else th_pat
                if not any(re.search(target_pat, s, re.IGNORECASE) for s in cand_surfaces):
                    continue
                other_match = any(
                    str(other.id) != str(cand_doc.id)
                    and yr in {_canonical_year(y) for y in _doc_observed_periods(other).get("year", set())}
                    and any(
                        re.search(target_pat, s, re.IGNORECASE)
                        for s in (*filename_identity_surfaces(str(getattr(other, "name", "") or "")),
                                  *(str(getattr(i, "title", "") or "") for i in active_title_identities(other)))
                    )
                    for other in documents
                )
                if not other_match:
                    anchor_ok = True
                    break
            if anchor_ok:
                break

    # Path B: unique shared ASCII token, filename stem token, acronym, or numeric code
    if not anchor_ok:
        cand_ascii_tokens = {
            tok.casefold()
            for s in cand_surfaces
            for tok in re.findall(r"[A-Za-z0-9]{3,}", s.casefold())
            if tok not in _ANCHOR_STOPWORDS and tok not in _GENERIC_DOC_TYPE_TOKENS and not tok.isdigit()
        }
        shared_anchors: set[str] = {
            tok.casefold()
            for tok in re.findall(r"[A-Za-z0-9]{3,}", eff_clean.casefold())
            if tok in cand_ascii_tokens
        } | set(eff_nums) | {a.casefold() for a in eff_acrs}
        if shared_anchors:
            other_has_all = any(
                str(other.id) != str(cand_doc.id)
                and all(
                    tok in {
                        t.casefold()
                        for s in (*filename_identity_surfaces(str(getattr(other, "name", "") or "")),
                                  *(str(getattr(i, "title", "") or "") for i in active_title_identities(other)))
                        for t in (
                            *re.findall(r"[A-Za-z0-9]{3,}", s.casefold()),
                            *re.findall(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])", _period_surface(s)),
                            *_computed_title_acronyms(s),
                        )
                    }
                    for tok in shared_anchors
                )
                for other in documents
            )
            if not other_has_all:
                anchor_ok = True

    if not anchor_ok:
        return (), None
    return (str(cand_doc.id),), _canonical_doc_title(cand_doc)


def _recover_same_script_natural_title_identity(
    user_query: str,
    documents: Sequence[AuthorizedDocument],
    effective_reference_text: str | None,
    decision: SemanticDecision,
) -> tuple[tuple[str, ...], str | None]:
    """Resolve one planner-selected document from a same-script natural-title paraphrase."""
    ctx = _validate_planner_natural_title_candidate(
        user_query, documents, effective_reference_text, decision, cross_script=False,
    )
    if ctx is None:
        return (), None
    if _has_explicit_identity_syntax(ctx["eff_clean"], user_query):
        # Quoted phrases and filenames assert an explicit literal title, never a paraphrase.
        return (), None
    eff_clean = ctx["eff_clean"]
    ref_base = ctx["ref_base"] or eff_clean
    eff_thai = ctx["eff_thai"]
    cand_doc = ctx["cand_doc"]
    cand_surfaces = ctx["cand_surfaces"]
    req_periods = ctx["req_periods"]
    cand_observed = ctx["cand_observed"]
    eff_acrs = ctx["eff_acrs"]
    eff_thai_abbrs = ctx["eff_thai_abbrs"]
    eff_nums = ctx["eff_nums"]

    acr_surface_keys = {
        re.sub(r"\.", "", a).casefold()
        for a in (*eff_thai_abbrs, *eff_acrs)
    }
    ref_base_expanded = _expand_thai_statutory_prefixes(ref_base)
    ref_content_terms: set[str] = set()
    for term in semantic_terms(ref_base_expanded):
        cf = term.casefold()
        if _is_generic_doc_term(cf) or re.sub(r"\.", "", cf) in acr_surface_keys:
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", cf):
            continue
        if cf.isascii():
            if len(cf) >= 3:
                ref_content_terms.add(cf)
        elif len(cf) >= 2:
            ref_content_terms.add(cf)

    def _matched_terms_for_doc(doc: AuthorizedDocument) -> set[str]:
        surfaces = [
            *filename_identity_surfaces(str(getattr(doc, "name", "") or "")),
            *(str(getattr(i, "title", "") or "") for i in active_title_identities(doc)),
        ]
        if not surfaces:
            return set()
        expanded_surfaces = [_expand_thai_statutory_prefixes(s) for s in surfaces]
        doc_fold = _fold_sara_am(_anchor_norm(" ".join(expanded_surfaces)).casefold())
        doc_spaceless = re.sub(r"\s+", "", doc_fold)
        doc_terms = {
            t.casefold()
            for surf in expanded_surfaces
            for t in semantic_terms(surf)
        }
        hits: set[str] = set()
        for term in ref_content_terms:
            if term in doc_terms:
                hits.add(term)
            elif re.search(r"[\u0e00-\u0e7f]", term) and len(term) >= 3 and _fold_sara_am(term) in doc_spaceless:
                hits.add(term)
        return hits

    cand_matched = _matched_terms_for_doc(cand_doc)
    unmatched = ref_content_terms - cand_matched
    other_matched_counts: list[int] = []
    for other in documents:
        if str(other.id) == str(cand_doc.id):
            continue
        other_hits = _matched_terms_for_doc(other)
        if unmatched and (other_hits & unmatched):
            # Another document literally owns a qualifier absent from cand_doc.
            return (), None
        other_matched_counts.append(len(other_hits))
    best_other_count = max(other_matched_counts, default=0)

    req_canon_years = {_canonical_year(v) for k, v in req_periods if k == "year"}
    cand_canon_years = {_canonical_year(y) for y in cand_observed.get("year", set())}
    matched_years = req_canon_years & cand_canon_years
    has_strong_abbr = bool(eff_acrs or eff_thai_abbrs or eff_nums)

    # Path A: unique same-script doc-type + canonical year with distinctive support (zero contradictions)
    eff_classes = {
        cname
        for cname, en_pat, th_pat in _CROSS_SCRIPT_DOC_CLASSES
        if re.search(th_pat if eff_thai else en_pat, eff_clean, re.IGNORECASE)
    }
    if matched_years and eff_classes and (
        bool(has_strong_abbr)
        or (len(ref_content_terms) == 0)
        or (len(cand_matched) >= max(1, len(ref_content_terms) - 1))
    ):
        for yr in matched_years:
            for cname, en_pat, th_pat in _CROSS_SCRIPT_DOC_CLASSES:
                if cname not in eff_classes:
                    continue
                target_pat = th_pat if eff_thai else en_pat
                if not any(re.search(target_pat, s, re.IGNORECASE) for s in cand_surfaces):
                    continue
                other_match = any(
                    str(other.id) != str(cand_doc.id)
                    and yr in {_canonical_year(y) for y in _doc_observed_periods(other).get("year", set())}
                    and any(
                        re.search(target_pat, s, re.IGNORECASE)
                        for s in (*filename_identity_surfaces(str(getattr(other, "name", "") or "")),
                                  *(str(getattr(i, "title", "") or "") for i in active_title_identities(other)))
                    )
                    for other in documents
                )
                if not other_match and len(cand_matched) >= best_other_count:
                    return (str(cand_doc.id),), _canonical_doc_title(cand_doc)

    # Path B: majority distinctive content overlap with strict unique margin over all other docs
    if not ref_content_terms:
        return (), None
    required_hits = max(1, math.ceil(len(ref_content_terms) * 0.6))
    if len(cand_matched) < required_hits or len(cand_matched) <= best_other_count:
        return (), None
    if len(ref_content_terms) == 1:
        sole_term = next(iter(cand_matched))
        if len(sole_term) < 5 and not (has_strong_abbr or matched_years):
            return (), None
    return (str(cand_doc.id),), _canonical_doc_title(cand_doc)


def _is_comparison_decision(decision: SemanticDecision) -> bool:
    return (
        decision.intent == "comparison"
        or decision.operation == "compare"
        or decision.answer_shape == "comparison"
    )


def _distinct_comparison_documents(
    user_query: str,
    documents: Sequence[AuthorizedDocument],
    matched_ids: Sequence[str],
) -> bool:
    """Return True when matched IDs map to >=2 distinct named documents in the query."""
    matched_set = set(matched_ids)
    matched_docs = [doc for doc in documents if doc.id in matched_set]
    if len(matched_docs) < 2:
        return False
    per_doc_surfaces: list[frozenset[str]] = []
    for doc in matched_docs:
        surfaces = {
            normalize_title_identity(surface)
            for surface in (
                *filename_identity_surfaces(str(getattr(doc, "name", "") or "")),
                *(str(ident.title or "") for ident in active_title_identities(doc)),
            )
            if surface and title_phrase_in_query(surface, user_query)
        }
        if not surfaces:
            stem = re.sub(r"\.[^./\\]+$", "", str(getattr(doc, "name", "") or "").strip())
            if stem:
                surfaces = {normalize_title_identity(stem)}
        if not surfaces:
            return False
        per_doc_surfaces.append(frozenset(surfaces))
    return len(set(per_doc_surfaces)) >= 2


def _is_partial_comparison_operand_match(
    decision: SemanticDecision,
    documents: Sequence[AuthorizedDocument],
    matched_id: str,
) -> bool:
    """Detect when a comparison targets multiple documents but only one operand matched."""
    if len(documents) <= 1:
        return False
    if any(
        str(getattr(rel, "kind", "") or "").casefold() == "comparison"
        and str(getattr(rel, "key", "") or "").casefold() in {"document", "documents", "file", "files"}
        for rel in (decision.relations or ())
    ):
        return True
    terms = tuple(str(t).strip() for t in (decision.comparison_terms or ()) if str(t).strip())
    if len(terms) < 2:
        return False
    matched_doc = next((doc for doc in documents if doc.id == matched_id), None)
    if matched_doc is None:
        return False
    term_hits = [bool(matching_document_ids(term, (matched_doc,))) for term in terms]
    return any(term_hits) and not all(term_hits)


def _filter_semantic_document_scope(
    plan: QueryPlan,
    rag_result: RerankedResult,
) -> tuple[RerankedResult, bool]:
    """Keep semantic evidence inside the server-resolved ready documents."""

    if plan.plan_version != SEMANTIC_PLAN_VERSION:
        return rag_result, False
    allowed_document_ids = {
        document.id for document in plan.resolved_documents if document.ready
    }
    selected_pairs = [
        (parent, source_text)
        for parent, source_text in zip(
            rag_result.parent_chunks,
            rag_result.surviving_texts,
        )
        if parent.document_id in allowed_document_ids
    ]
    unchanged = (
        len(selected_pairs) == len(rag_result.parent_chunks)
        and len(rag_result.parent_chunks) == len(rag_result.surviving_texts)
    )
    if unchanged:
        return rag_result, False
    return (
        replace(
            rag_result,
            parent_chunks=[item[0] for item in selected_pairs],
            surviving_texts=[item[1] for item in selected_pairs],
            evidence_count=len(selected_pairs),
            decision=(
                rag_result.decision
                if selected_pairs
                else "resolved_document_scope_empty"
            ),
        ),
        True,
    )


async def build_semantic_query_plan(
    user_query: str,
    *,
    organization_id: str,
    bot_id: str,
    previous_query: str | None = None,
    supabase: AsyncClient | None = None,
    semantic_plan_fn: SemanticPlanFn | None = None,
    authorized_documents: tuple[AuthorizedDocument, ...] | None = None,
    selected_document_ids: tuple[str, ...] = (),
) -> QueryPlan:
    """Build the single semantic plan used by every live chat channel."""

    try:
        documents = (
            authorized_documents
            if authorized_documents is not None
            else await load_authorized_documents(
                organization_id=organization_id,
                bot_id=bot_id,
                supabase=supabase,
            )
        )
    except SemanticPlannerError:
        raise
    except Exception as exc:
        raise SemanticPlannerError("document_inventory_unavailable") from exc
    planner = semantic_plan_fn or plan_semantic_query
    from app.services.semantic_query_planner import validate_selected_document_ids, reconcile_document_selection
    selected_document_ids = validate_selected_document_ids(selected_document_ids, documents)
    decision = await planner(
        user_query=user_query,
        previous_query=previous_query,
        authorized_documents=documents,
        **({'selected_document_ids': selected_document_ids} if selected_document_ids else {}),
    )
    decision = reconcile_document_selection(decision, user_query=user_query, authorized_documents=documents,
                                            selected_document_ids=selected_document_ids)
    # The planner proposes semantic scope, while the server owns inventory
    # facts. A one-document inventory cannot be ambiguous for the reason
    # "multiple_documents"; normalize that contradiction without inspecting
    # the user's wording.
    if (
        decision.intent == "clarify"
        and decision.clarification_reason == "multiple_documents"
        and len(documents) <= 1
        and decision.evidence_domains == ("document_metadata",)
    ):
        decision = replace(
            decision,
            intent="document_metadata",
            clarification_reason=None,
        )
    elif (
        decision.intent == "document_metadata"
        and decision.cardinality == "one"
        and len(decision.document_ids) > 1
    ):
        # A single requested metadata record cannot resolve to several
        # authorized documents. Cardinality and inventory are validated server
        # facts, so fail into a deterministic choice prompt.
        decision = replace(
            decision,
            intent="clarify",
            clarification_reason="multiple_documents",
        )
    elif (
        decision.intent == "clarify"
        and decision.clarification_reason == "multiple_documents"
        and decision.document_reference_kind != "deictic"
        and not _is_unresolved_deictic_reference(user_query)
    ):
        decision = replace(
            decision,
            intent=(
                "comparison"
                if _is_comparison_decision(decision)
                else "document_overview"
                if decision.operation == "summarize" or decision.answer_shape == "summary"
                else "fact_qa"
            ),
            clarification_reason=None,
            evidence_domains=("document_content",) if not decision.evidence_domains else decision.evidence_domains,
        )
    elif (
        decision.intent == "clarify"
        and decision.clarification_reason == "ambiguous_reference"
        and previous_query
        and decision.standalone_query.strip().casefold()
        != user_query.strip().casefold()
    ):
        # The model has already resolved the implicit reference into a
        # standalone subject. Asking for the same referent again would
        # contradict its own normalized query.
        decision = replace(
            decision,
            intent="fact_qa",
            clarification_reason=None,
        )
    elif (
        decision.intent == "document_overview"
        and decision.operation == "extract"
        and decision.answer_shape == "scalar"
    ):
        decision = replace(
            decision,
            intent="fact_qa",
        )
    elif (
        is_document_overview_query(user_query)
        and decision.intent in {"fact_qa", "clarify"}
        and not extract_query_locators(user_query)
        and not (decision.intent == "clarify" and (
            decision.document_reference_kind == 'deictic' or _is_unresolved_deictic_reference(user_query)))
    ):
        decision = replace(
            decision,
            intent="document_overview",
            operation="summarize",
            answer_shape="summary",
            evidence_domains=("document_content",),
            clarification_reason=None,
        )
    scope_reference = next((str(value).strip() for key, value in decision.scope.items()
                            if str(key).casefold() in {'document', 'document_name', 'file', 'file_name'}
                            and value and literal_reference_in_query(str(value).strip(), user_query)), None)
    effective_reference_text = ((decision.document_reference_text
                                 if decision.document_reference_kind == 'named' else None)
                                or scope_reference)
    edition_req = document_edition_reference_in_query(
        user_query,
        documents,
        reference_text=effective_reference_text,
    )
    if edition_req is not None:
        edition_base, edition_periods = edition_req
        if decision.document_reference_kind in {"topical", "none"}:
            decision = replace(decision, document_reference_kind="named")
        if not decision.document_reference_text:
            decision = replace(decision, document_reference_text=effective_reference_text or edition_base)
        period_str = f"{edition_base} " + " ".join(f"{k} {v}" for k, v in edition_periods)
        decision = replace(
            decision,
            scope={
                **{k: v for k, v in decision.scope.items() if str(k).casefold() not in {"document", "document_name", "file", "file_name"}},
                "document": edition_base,
                "document_edition_reference": period_str,
            },
        )

    # Summaries described by content do not require an exact inventory name.
    # Explicit quoted identities/filenames and bare deictic ambiguity retain
    # their identity checks. No inferred title grants ownership.
    if (decision.intent == "document_overview"
            and decision.document_reference_kind in {"named", "none", "topical"}
            and decision.document_reference_kind != "deictic"
        and not _is_unresolved_deictic_reference(user_query)):
        identity_values = [decision.document_reference_text, *(str(value)
            for key, value in decision.scope.items()
            if str(key).casefold() in {"document", "document_name", "file", "file_name"})]
        explicit_identity = any(_has_explicit_identity_syntax(value, user_query)
                                for value in identity_values if value)
        proven_identity = matching_document_ids(user_query, documents,
            reference_text=effective_reference_text)
        if not explicit_identity and not proven_identity and not edition_req:
            proposed_names = {normalize_title_identity(name)
                for document in documents
                for name in (document.name, re.sub(r"\.[^./\\]+$", "", document.name),
                             *(identity.title for identity in document.active_title_identities)) if name}
            decision = replace(decision, document_reference_kind="topical", document_reference_text=None,
                document_ids=(), scope={key: value for key, value in decision.scope.items()
                    if str(key).casefold() not in {"document", "document_name", "file", "file_name"}},
                subject=(None if decision.subject and normalize_title_identity(decision.subject) in proposed_names
                         else decision.subject),
                standalone_query=(user_query if normalize_title_identity(decision.standalone_query) in proposed_names
                                  else decision.standalone_query),
                retrieval_query=(user_query if normalize_title_identity(decision.retrieval_query) in proposed_names
                                 else decision.retrieval_query))
    identity_matches = matching_document_ids(user_query, documents,
        reference_text=effective_reference_text)
    if (
        not identity_matches
        and scope_reference
        and scope_reference != effective_reference_text
        and _FILENAME_EXT_RE.search(scope_reference.strip(" '\"“”‘’"))
    ):
        eff_clean = (effective_reference_text or "").strip(" '\"“”‘’")
        eff_base = split_title_period(eff_clean)[0] if eff_clean else ""
        eff_key = normalize_title_identity(eff_base) if eff_base else ""
        eff_conflicts = bool(_KNOWN_FILE_EXT_RE.search(eff_clean)) or (
            bool(eff_key)
            and any(
                normalize_title_identity(split_title_period(surf)[0]) == eff_key
                for doc in documents
                for surf in (
                    *filename_identity_surfaces(str(getattr(doc, "name", "") or "")),
                    *(str(getattr(ident, "title", "") or "") for ident in active_title_identities(doc)),
                )
            )
        )
        if not eff_conflicts:
            scope_matches = matching_document_ids(user_query, documents, reference_text=scope_reference)
            if len(scope_matches) == 1:
                identity_matches = scope_matches
                effective_reference_text = scope_reference
    resolved_canonical_title: str | None = None
    if not identity_matches and effective_reference_text:
        recovered_matches, recovered_ref = _recover_query_unique_document_identity(
            user_query, documents, effective_reference_text,
        )
        if recovered_matches:
            identity_matches = recovered_matches
            effective_reference_text = recovered_ref
    if not identity_matches and effective_reference_text:
        anchored_matches = anchored_named_document_ids(
            user_query, documents, reference_text=effective_reference_text,
        )
        if not anchored_matches:
            stripped_ref = _strip_wrapped_document_reference(effective_reference_text)
            if stripped_ref and stripped_ref != effective_reference_text:
                anchored_matches = anchored_named_document_ids(
                    user_query, documents, reference_text=stripped_ref,
                )
        if len(anchored_matches) == 1:
            cand_doc = next((d for d in documents if str(d.id) == anchored_matches[0]), None)
            if cand_doc is not None:
                identity_matches = anchored_matches
                resolved_canonical_title = _canonical_doc_title(cand_doc)
    if not identity_matches and effective_reference_text:
        x_matches, x_title = _recover_cross_lingual_natural_title_identity(
            user_query, documents, effective_reference_text, decision,
        )
        if len(x_matches) == 1:
            identity_matches = x_matches
            resolved_canonical_title = x_title
    if not identity_matches and effective_reference_text:
        s_matches, s_title = _recover_same_script_natural_title_identity(
            user_query, documents, effective_reference_text, decision,
        )
        if len(s_matches) == 1:
            identity_matches = s_matches
            resolved_canonical_title = s_title
    if decision.document_reference_kind == "topical" and not identity_matches and not edition_req:
        # A document name proposed from inventory is not identity evidence for
        # a topical request. Retain any name the user actually wrote so an
        # unproven explicit reference still clarifies instead of broadening.
        decision = replace(decision, scope={key: value for key, value in decision.scope.items()
            if str(key).casefold() not in {"document", "document_name", "file", "file_name"}
            or literal_reference_in_query(str(value), user_query)})
    if decision.document_reference_kind == "named" and decision.document_reference_text and not any(
        str(key).casefold() in {"document", "document_name", "file", "file_name"} for key in decision.scope
    ):
        decision = replace(decision, scope={**decision.scope, "document": decision.document_reference_text})
    explicit_document_scope = (
        decision.document_reference_kind == "named"
        or edition_req is not None
        or any(
            str(value).strip()
            for key, value in decision.scope.items()
            if str(key).casefold() in {"document", "document_name", "file", "file_name"}
        )
    )
    if (
        len(identity_matches) == 1
        and _is_comparison_decision(decision)
        and not explicit_document_scope
        and _is_partial_comparison_operand_match(decision, documents, identity_matches[0])
    ):
        # Failure class: COMPARISON_PARTIAL_IDENTITY_SINGLE_DOC_LOCKOUT.
        # Partial lexical match on one operand of a cross-document comparison
        # must not lock retrieval out of the other compared document(s).
        identity_matches = ()
        decision = replace(decision, document_ids=())
    if len(identity_matches) == 1:
        decision = replace(decision, document_ids=identity_matches)
        if decision.intent == 'clarify' and decision.clarification_reason in {
                'multiple_documents', 'document_not_found', 'document_reference_unproven'}:
            decision = replace(
                decision,
                intent=(
                    'comparison'
                    if _is_comparison_decision(decision)
                    else 'document_overview'
                    if decision.operation == 'summarize' or decision.answer_shape == 'summary'
                    else 'fact_qa'
                ),
                clarification_reason=None,
            )
        # Identity and edition are separately verified by the title matcher.
        # Keep the source-backed base in document scope for downstream ownership;
        # retain the written edition reference without requiring every chunk to
        # repeat it as part of the lexical document title.
        from app.services.title_identity import composite_document_title
        base_ref = effective_reference_text or (edition_req[0] if edition_req else None)
        if base_ref:
            base_title, periods = split_title_period(base_ref)
            if not periods and edition_req and edition_req[1]:
                periods = edition_req[1]
                edition_str = f"{base_title} " + " ".join(f"{k} {v}" for k, v in periods)
            else:
                edition_str = base_ref
            composite_base = next((composite_document_title(user_query, document, base_ref)
                                   for document in documents if document.id == identity_matches[0]), None)
            if composite_base:
                base_title = composite_base
                decision = replace(decision, subject=(None if decision.subject == base_ref
                                                      else decision.subject),
                    scope={key: value for key, value in decision.scope.items()
                           if not (key == 'subject' and value == base_ref)})
            if periods or composite_base or resolved_canonical_title:
                final_doc_title = resolved_canonical_title or base_title
                decision = replace(decision, scope={
                    **{key: value for key, value in decision.scope.items()
                       if str(key).casefold() not in {'document', 'document_name', 'file', 'file_name'}},
                    'document': final_doc_title, 'document_edition_reference': edition_str})
    elif len(identity_matches) > 1:
        if _is_comparison_decision(decision) and _distinct_comparison_documents(user_query, documents, identity_matches):
            # Failure class: COMPARISON_MULTI_DOC_FALSE_CLARIFICATION.
            # Naming >=2 distinct documents for comparison is explicit multi-doc
            # scope, not an ambiguous single-document reference.
            matched_set = set(identity_matches)
            fallback_terms = tuple(
                _canonical_doc_title(doc) or re.sub(r"\.[^./\\]+$", "", str(doc.name or "").strip())
                for doc in documents
                if doc.id in matched_set
            )
            decision = replace(
                decision,
                intent="comparison",
                document_ids=identity_matches,
                clarification_reason=None,
                scope={
                    key: value for key, value in decision.scope.items()
                    if str(key).casefold() not in {"document", "document_name", "file", "file_name"}
                },
                comparison_terms=decision.comparison_terms or fallback_terms,
                evidence_domains=("document_content",) if not decision.evidence_domains else decision.evidence_domains,
            )
        else:
            decision = replace(
                decision,
                intent="clarify",
                document_ids=identity_matches,
                clarification_reason="multiple_documents",
            )
    elif explicit_document_scope:
        decision = replace(
            decision,
            intent="clarify",
            document_ids=(),
            clarification_reason="document_not_found",
        )
    elif (decision.intent == "document_metadata" and decision.cardinality == "one"
          and not decision.document_ids and len(documents) > 1):
        decision = replace(decision, intent="clarify", clarification_reason="multiple_documents")
    elif decision.intent in {"document_overview", "document_outline"} and decision.document_reference_kind != "topical":
        if decision.document_reference_kind == "deictic" and len(decision.document_ids) == 1:
            pass  # The common policy already bound this to selected context or the sole inventory document.
        else:
            decision = replace(decision, intent="clarify", document_ids=(),
                clarification_reason="document_reference_unproven")

    if decision.intent == "document_overview" and decision.document_ids:
        selected_names = {
            normalize_title_identity(name)
            for document in documents
            if document.id in decision.document_ids
            for name in (
                document.name.strip(),
                re.sub(r"\.[^./\\]+$", "", document.name.strip()),
                *(identity.title for identity in document.active_title_identities),
            )
            if name
        }
        if decision.subject and normalize_title_identity(decision.subject) in selected_names:
            # Server-selected identity is not a content topic that every
            # paragraph must repeat, even when the upload name is unrelated.
            decision = replace(decision, subject=None)
        if normalize_title_identity(decision.standalone_query) in selected_names:
            decision = replace(
                decision,
                standalone_query=user_query,
                retrieval_query=(user_query
                    if normalize_title_identity(decision.retrieval_query) in selected_names
                    else decision.retrieval_query),
            )

    classification = _semantic_classification(decision)
    answer_spec = _semantic_answer_spec(decision)
    locator_plan = build_locator_plan(decision.standalone_query)

    selected_ids = set(decision.document_ids)
    if decision.intent == "clarify" and identity_matches:
        selected_ids = set(identity_matches)
    elif decision.intent == "clarify" or (
        decision.intent == "document_metadata"
        and decision.cardinality == "many"
        and not identity_matches
    ):
        selected_ids.clear()
    elif decision.intent in {"document_overview", "document_outline"} and selected_ids and decision.document_reference_kind != "deictic":
        # The planner proposes document_ids based only on its prompt schema, but
        # has not read document contents. If none of the selected document names
        # or stems appear in the user query, check if any other document is mentioned.
        # If no documents are mentioned by name, clear selected_ids to let content
        # retrieval and reranking find the right document instead of locking into a guess.
        matching_docs = set(identity_matches)
        if matching_docs:
            selected_ids = matching_docs
            decision = replace(decision, document_ids=tuple(matching_docs))
        else:
            selected_ids.clear()
            decision = replace(decision, document_ids=())
    if decision.intent == "clarify" and decision.clarification_reason in {
        "document_not_found", "document_reference_unproven"
    }:
        resolved_documents = ()
    else:
        resolved_documents = tuple(
            document for document in documents
            if not selected_ids or document.id in selected_ids
        )
    verified_document_ids = tuple(
        document.id for document in resolved_documents
        if document.id in set(identity_matches)
    )
    ready_documents = tuple(document for document in resolved_documents if document.ready)

    direct_answer = None
    no_content_answer = None
    if decision.intent == "clarify":
        clarify_docs = documents if decision.clarification_reason == "document_not_found" else resolved_documents
        direct_answer = _clarification_answer(
            user_query,
            decision.clarification_reason,
            clarify_docs,
        )
    elif decision.intent == "document_metadata" and decision.evidence_domains == ("document_metadata",):
        direct_answer = _document_inventory_answer(user_query, resolved_documents)
    elif "document_content" in decision.evidence_domains and not ready_documents:
        direct_answer = _unavailable_document_answer(user_query, resolved_documents)
    elif "document_metadata" in decision.evidence_domains:
        no_content_answer = _content_evidence_unavailable_answer(
            user_query,
            resolved_documents,
        )

    evidence_slot_plan = (
        EvidenceSlotPlan()
        if direct_answer is not None or "document_content" not in decision.evidence_domains
        else build_semantic_evidence_slot_plan(
            request_text=decision.standalone_query,
            retrieval_query=decision.retrieval_query,
            answer_spec=answer_spec,
            classification=classification,
            locator_plan=locator_plan,
        )
    )
    history_used = bool(previous_query and decision.standalone_query != user_query)
    return QueryPlan(
        original_query=user_query,
        standalone_query=decision.standalone_query,
        classification=classification,
        effective_classification=classification,
        previous_query=previous_query if history_used else None,
        history_used=history_used,
        unresolved_follow_up=False,
        answer_spec=answer_spec,
        locator_plan=locator_plan,
        evidence_slot_plan=evidence_slot_plan,
        plan_version=SEMANTIC_PLAN_VERSION,
        evidence_domains=decision.evidence_domains,
        resolved_documents=resolved_documents,
        verified_document_ids=verified_document_ids,
        retrieval_query=decision.retrieval_query,
        clarification_reason=decision.clarification_reason,
        direct_answer=direct_answer,
        no_content_answer=no_content_answer,
        planner_retry=planner_retry_metadata(decision.planner_retry),
    )


def query_plan_from_metadata(
    *,
    original_query: str,
    metadata: dict[str, Any],
) -> QueryPlan:
    """Reconstruct a persisted plan without another semantic model call."""

    version = str(metadata.get("query_plan_version") or "legacy-rules-v1")
    standalone = str(metadata.get("standalone_query") or original_query)
    if version != SEMANTIC_PLAN_VERSION:
        return build_query_plan(standalone)

    try:
        intent = QueryIntent(str(metadata.get("effective_query_intent") or "FACT_QA"))
        contract = AnswerContract(str(metadata.get("answer_contract") or "DIRECT"))
        comparison_terms = tuple(
            str(value) for value in metadata.get("comparison_terms", ()) if str(value)
        )
        comparison_plan = (
            ComparisonPlan.from_terms(comparison_terms)
            if comparison_terms
            else None
        )
        classification = QueryClassification(
            intent=intent,
            confidence=1.0,
            reason=f"{SEMANTIC_PLAN_VERSION}:persisted",
            locators=extract_query_locators(standalone),
            comparison_terms=comparison_terms or None,
            comparison_plan=comparison_plan,
            answer_contract=contract,
            answer_subject=(
                str(metadata["answer_subject"])
                if metadata.get("answer_subject") is not None
                else None
            ),
        )
        raw_spec = metadata.get("answer_spec") or {}
        raw_slots = metadata.get("evidence_slot_plan") or {}
        documents = tuple(
            AuthorizedDocument(
                id=str(item.get("id") or ""),
                name=str(item.get("name") or "Untitled document"),
                status=str(item.get("status") or "unknown"),
                active_ingestion_run_id=(
                    str(item["active_ingestion_run_id"])
                    if item.get("active_ingestion_run_id")
                    else None
                ),
                title_identities=tuple(
                    SourceTitleIdentity(
                        title=str(identity.get("title") or ""),
                        identity_kind=str(identity.get("identity_kind") or "first_page_heading"),
                        page_number=int(identity.get("page_number") or 1),
                        source_block_ids=tuple(
                            str(value)
                            for value in (identity.get("source_block_ids") or ())
                        ),
                        candidate_order=int(identity.get("candidate_order") or 0),
                        ingestion_run_id=(
                            str(identity["ingestion_run_id"])
                            if identity.get("ingestion_run_id")
                            else None
                        ),
                        extractor_version=identity["extractor_version"],
                    )
                    for identity in (item.get("title_identities") or ())
                    if isinstance(identity, dict) and identity.get("title")
                    and identity.get("extractor_version") == TITLE_IDENTITY_VERSION
                ),
            )
            for item in metadata.get("resolved_documents", ())
            if isinstance(item, dict) and item.get("id")
        )
        resolved_document_ids = {document.id for document in documents}
        verified_document_ids = tuple(dict.fromkeys(
            str(value)
            for value in metadata.get("verified_document_ids", ())
            if str(value) in resolved_document_ids
        ))
        return QueryPlan(
            original_query=original_query,
            standalone_query=standalone,
            classification=classification,
            effective_classification=classification,
            answer_spec=answer_spec_from_dict(raw_spec),
            locator_plan=build_locator_plan(standalone),
            evidence_slot_plan=EvidenceSlotPlan.from_dict(raw_slots),
            plan_version=version,
            evidence_domains=tuple(
                str(value) for value in metadata.get("evidence_domains", ())
                if str(value)
            ),
            resolved_documents=documents,
            verified_document_ids=verified_document_ids,
            retrieval_query=(
                str(metadata["retrieval_query"])
                if metadata.get("retrieval_query") is not None
                else standalone
            ),
            clarification_reason=(
                str(metadata["clarification_reason"])
                if metadata.get("clarification_reason") is not None
                else None
            ),
            direct_answer=(
                str(metadata["direct_answer"])
                if metadata.get("direct_answer") is not None
                else None
            ),
            no_content_answer=(
                str(metadata["no_content_answer"])
                if metadata.get("no_content_answer") is not None
                else None
            ),
            planner_retry=planner_retry_metadata(metadata.get("planner_retry")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise SemanticPlannerError("invalid_persisted_semantic_plan") from exc


async def load_previous_user_query(
    *,
    session_id: str | None,
    organization_id: str,
    bot_id: str,
    platform_user_id: str | None = None,
    supabase: AsyncClient | None = None,
) -> str | None:
    """Load authorized planning context before the current turn is persisted.

    The latest user request is always included. When the next assistant message
    is a persisted CLARIFY response, include it as interpretation context too;
    assistant prose is never passed to retrieval as evidence.
    """

    if not session_id:
        return None
    client = supabase or get_supabase()
    try:
        session_query = (
            client.table("chat_sessions")
            .select("id")
            .eq("id", session_id)
            .eq("organization_id", organization_id)
            .eq("bot_id", bot_id)
        )
        if platform_user_id:
            session_query = session_query.eq("platform_user_id", platform_user_id)
        session_response = await session_query.limit(1).execute()
        if not session_response.data:
            return None

        message_response = await (
            client.table("chat_messages")
            .select("content, metadata, created_at")
            .eq("session_id", session_id)
            .eq("organization_id", organization_id)
            .eq("role", "user")
            .order("created_at", desc=True)
            .limit(1)
        ).execute()
        if not message_response.data:
            return None
        row = message_response.data[0]
        metadata = row.get("metadata")
        previous_user_query = ""
        if isinstance(metadata, dict):
            standalone_query = metadata.get("standalone_query")
            if isinstance(standalone_query, str) and standalone_query.strip():
                previous_user_query = standalone_query.strip()
        if not previous_user_query:
            previous_user_query = str(row.get("content") or "").strip()
        if not previous_user_query:
            return None

        clarification_response = await (
            client.table("chat_messages")
            .select("content, metadata, created_at")
            .eq("session_id", session_id)
            .eq("organization_id", organization_id)
            .eq("role", "assistant")
            .order("created_at", desc=True)
            .limit(1)
        ).execute()
        if clarification_response.data:
            assistant_row = clarification_response.data[0]
            assistant_metadata = assistant_row.get("metadata")
            assistant_created = str(assistant_row.get("created_at") or "")
            user_created = str(row.get("created_at") or "")
            is_later = bool(
                assistant_created
                and user_created
                and assistant_created > user_created
            )
            is_clarification = (
                isinstance(assistant_metadata, dict)
                and assistant_metadata.get("answer_contract") == "CLARIFY"
            )
            assistant_content = str(assistant_row.get("content") or "").strip()
            if is_later and is_clarification and assistant_content:
                return json.dumps(
                    {
                        "previous_user_query": previous_user_query,
                        "assistant_clarification": assistant_content,
                    },
                    ensure_ascii=False,
                )
        return previous_user_query
    except Exception as exc:
        # History improves a follow-up but must never make a standalone query
        # unavailable. The classifier will safely fall back to FACT_QA.
        logger.warning(
            "Could not load prior user query (session=%s, org=%s, bot=%s): %s",
            session_id,
            organization_id,
            bot_id,
            exc,
        )
        return None


def _source_proven_scalar_alternative(
    plan: QueryPlan,
    result: RerankedResult,
) -> QueryPlan | None:
    """Narrow an explicit property disjunction to a source-acquired option."""

    spec = plan.answer_spec
    slots = plan.evidence_slot_plan.slots
    trace = result.slot_acquisition_trace
    if (
        plan.plan_version != SEMANTIC_PLAN_VERSION
        or spec is None
        or spec.answer_shape is not AnswerShape.SCALAR
        or result.decision != "required_slot_unavailable"
        or trace is None
        or not 2 <= len(slots) <= 3
        or len(spec.requested_fields) != len(slots)
        or any(slot.requirement is not SlotRequirement.REQUIRED for slot in slots)
        or len({(slot.subject, slot.entity_key) for slot in slots}) != 1
    ):
        return None

    query = plan.original_query.casefold()
    positions: list[tuple[int, int]] = []
    for slot in slots:
        property_name = slot.property.strip().casefold()
        if not property_name:
            return None
        # The semantic planner may use an English field key for a Thai
        # question. Match the explicit user-side disjunction using the same
        # bounded property vocabulary used by source-unit acquisition.
        spans = [
            (match.start(), match.end())
            for alias in (
                property_name,
                *_PARENT_BINDER_PROPERTY_ALIASES.get(property_name, ()),
            )
            if len(alias.strip()) >= 3
            for match in re.finditer(re.escape(alias.casefold()), query)
        ]
        if not spans:
            return None
        positions.append(max(spans, key=lambda span: (span[1] - span[0], -span[0])))
    positions.sort()
    if any(
        re.fullmatch(r"\s*(?:หรือ|or)\s*", query[end:next_start]) is None
        for (_start, end), (next_start, _next_end) in zip(positions, positions[1:])
    ):
        return None

    acquired_ids = {
        state.slot_id
        for state in trace.states
        if state.status is SlotStatus.ACQUIRED and state.evidence_ids
    }
    selected = tuple(slot for slot in slots if slot.slot_id in acquired_ids)
    if not selected or len(selected) == len(slots):
        return None
    selected_properties = {slot.property.casefold() for slot in selected}
    selected_fields = tuple(
        field for field in spec.requested_fields
        if field.key.casefold() in selected_properties
    )
    if len(selected_fields) != len(selected):
        return None
    return replace(
        plan,
        answer_spec=replace(spec, requested_fields=selected_fields),
        evidence_slot_plan=replace(plan.evidence_slot_plan, slots=selected),
    )


async def plan_and_retrieve(
    *,
    user_query: str,
    organization_id: str,
    bot_id: str,
    session_id: str | None = None,
    platform_user_id: str | None = None,
    previous_query: str | None = None,
    query_plan: QueryPlan | None = None,
    load_history: bool = True,
    supabase: AsyncClient | None = None,
    retrieval_top_k: int = 10,
    rerank_top_k: int = 5,
    transform_fn: TransformFn | None = None,
    semantic_plan_fn: SemanticPlanFn | None = None,
    embedding_service_factory: Callable[[], Any] | None = None,
    retrieve_fn: RetrieveFn | None = None,
    locator_resolver_fn: LocatorResolverFn | None = None,
    locator_navigation_fn: LocatorNavigationFn | None = None,
    context_budget_chars: int | None = None,
    rollout_mode: RetrievalRolloutMode | str | None = None,
    rollout_percent: int | None = None,
    status_callback: StatusFn | None = None,
    answer_path: str = "legacy",
) -> PlannedRetrieval:
    """Plan and retrieve through one policy path shared by every channel."""

    answer_path = str(answer_path).casefold().strip()
    if answer_path not in {"legacy", "lean"}:
        raise ValueError("answer_path must be 'legacy' or 'lean'")

    started_at = perf_counter()
    history_seconds = 0.0
    classification_seconds = 0.0
    locator_resolution_seconds = 0.0
    structural_navigation_seconds = 0.0
    transform_seconds = 0.0
    embedding_seconds = 0.0
    retrieval_seconds = 0.0

    def current_timings() -> QueryTimings:
        return QueryTimings(
            history_seconds=history_seconds,
            classification_seconds=classification_seconds,
            locator_resolution_seconds=locator_resolution_seconds,
            structural_navigation_seconds=structural_navigation_seconds,
            transform_seconds=transform_seconds,
            embedding_seconds=embedding_seconds,
            retrieval_seconds=retrieval_seconds,
            total_seconds=perf_counter() - started_at,
        )

    if query_plan is not None:
        if query_plan.original_query != user_query:
            raise ValueError("query_plan does not belong to user_query")
        plan = query_plan
    else:
        await _emit_status(status_callback, "classifying")
        if load_history and previous_query is None and session_id:
            history_started_at = perf_counter()
            previous_query = await load_previous_user_query(
                session_id=session_id,
                organization_id=organization_id,
                bot_id=bot_id,
                platform_user_id=platform_user_id,
                supabase=supabase,
            )
            history_seconds = perf_counter() - history_started_at
        classification_started_at = perf_counter()
        plan = (
            await build_semantic_query_plan(
                user_query,
                organization_id=organization_id,
                bot_id=bot_id,
                previous_query=previous_query,
                supabase=supabase,
                semantic_plan_fn=semantic_plan_fn,
            )
            if semantic_plan_fn is not None
            else build_query_plan(user_query, previous_query=previous_query)
        )
        classification_seconds = perf_counter() - classification_started_at
    transform_impl = transform_fn or transform_query
    embedding_factory = embedding_service_factory or get_embedding_service
    retrieve_impl = retrieve_fn or retrieve_and_rerank
    navigation_impl = locator_navigation_fn or navigate_locator_plan
    settings = get_settings()
    rollout_decision = choose_retrieval_rollout(
        organization_id=organization_id,
        bot_id=bot_id,
        mode=rollout_mode or settings.rag_retrieval_rollout_mode,
        percentage=(
            settings.rag_retrieval_rollout_percent
            if rollout_percent is None
            else rollout_percent
        ),
    )
    rollout_trace = RetrievalRolloutTrace.from_decision(rollout_decision)
    configured_budget = (
        settings.rag_context_max_chars
        if context_budget_chars is None
        else max(0, int(context_budget_chars))
    )

    if plan.direct_answer is not None:
        transformed = fallback_transformed_query(
            plan.retrieval_query or plan.standalone_query,
            "server_owned_direct_answer",
        )
        return PlannedRetrieval(
            plan=plan,
            transformed_query=transformed,
            query_embedding=[],
            rag_result=RerankedResult(
                parent_chunks=[],
                surviving_texts=[],
                decision="server_owned_direct_answer",
                retrieval_count=0,
                evidence_count=0,
            ),
            timings=current_timings(),
            locator_plan=plan.locator_plan,
            rollout_trace=rollout_trace,
            answer_path=answer_path,
        )

    if plan.answer_contract in {AnswerContract.REFUSE, AnswerContract.CLARIFY}:
        decision = (
            "policy_refusal"
            if plan.answer_contract is AnswerContract.REFUSE
            else "follow_up_history_missing"
            if plan.unresolved_follow_up
            else "clarification_required"
        )
        transformed = fallback_transformed_query(plan.standalone_query, decision)
        rag_result = RerankedResult(
            parent_chunks=[],
            surviving_texts=[],
            decision=decision,
            retrieval_count=0,
            evidence_count=0,
        )
        logger.info(
            "Query contract short-circuited retrieval contract=%s org=%s bot=%s",
            plan.answer_contract.value,
            organization_id,
            bot_id,
        )
        return PlannedRetrieval(
            plan=plan,
            transformed_query=transformed,
            query_embedding=[],
            rag_result=rag_result,
            timings=current_timings(),
            locator_plan=plan.locator_plan,
            rollout_trace=rollout_trace,
            answer_path=answer_path,
        )

    if plan.unresolved_follow_up:
        transformed = fallback_transformed_query(
            plan.original_query,
            "follow_up_history_missing",
        )
        rag_result = RerankedResult(
            parent_chunks=[],
            surviving_texts=[],
            decision="follow_up_history_missing",
            retrieval_count=0,
            evidence_count=0,
        )
        logger.info(
            "Contextual follow-up has no authorized prior user turn; "
            "refusing retrieval (org=%s, bot=%s)",
            organization_id,
            bot_id,
        )
        return PlannedRetrieval(
            plan=plan,
            transformed_query=transformed,
            query_embedding=[],
            rag_result=rag_result,
            timings=current_timings(),
            locator_plan=plan.locator_plan,
            rollout_trace=rollout_trace,
            answer_path=answer_path,
        )

    if answer_path == "lean":
        from app.services.lean_retrieval import plan_lean_retrieval

        return await plan_lean_retrieval(
            plan=plan,
            organization_id=organization_id,
            bot_id=bot_id,
            supabase=supabase,
            retrieval_top_k=retrieval_top_k,
            rerank_top_k=rerank_top_k,
            transform_fn=(
                None
                if plan.plan_version == SEMANTIC_PLAN_VERSION and (transform_fn is None or transform_impl is transform_query)
                else transform_impl
            ),
            embedding_factory=embedding_factory,
            retrieve_fn=retrieve_impl,
            locator_resolver_fn=locator_resolver_fn or resolve_locator_plan,
            navigation_fn=navigation_impl,
            context_budget_chars=configured_budget,
            status_callback=status_callback,
        )

    locator_plan = plan.locator_plan
    structural_navigation = StructuralNavigationResult(
        status=StructuralNavigationStatus.NOT_APPLICABLE,
        reason="locator_not_applicable",
        context_budget_chars=configured_budget,
    )
    structural_recovery_pending = False
    if locator_plan.mentions and rollout_decision.candidate_evaluated:
        resolver_impl = locator_resolver_fn or resolve_locator_plan
        locator_started_at = perf_counter()
        try:
            locator_plan = await resolver_impl(
                locator_plan,
                organization_id=organization_id,
                bot_id=bot_id,
                supabase=supabase,
            )
        except Exception as exc:
            locator_plan = locator_plan.with_error(str(exc))
            logger.warning(
                "Locator resolution failed closed (org=%s, bot=%s): %s",
                organization_id,
                bot_id,
                exc,
            )
        finally:
            locator_resolution_seconds = perf_counter() - locator_started_at
        locator_plan = replace(locator_plan, shadow_mode=False)
        plan = replace(plan, locator_plan=locator_plan)
        logger.debug("Locator trace: %s", locator_plan.as_dict())

        await _emit_status(status_callback, "navigating_structure")
        navigation_started_at = perf_counter()
        try:
            structural_navigation = await navigation_impl(
                locator_plan,
                organization_id=organization_id,
                bot_id=bot_id,
                context_budget_chars=configured_budget,
                supabase=supabase,
            )
        except Exception as exc:
            structural_navigation = StructuralNavigationResult(
                status=StructuralNavigationStatus.ERROR,
                reason="structural_navigation_error",
                context_budget_chars=configured_budget,
            )
            logger.warning(
                "Structural navigation failed closed (org=%s, bot=%s): %s",
                organization_id,
                bot_id,
                exc,
            )
        finally:
            structural_navigation_seconds = perf_counter() - navigation_started_at

        rollout_trace = rollout_trace.with_candidate(
            status=structural_navigation.status.value,
            decision=f"locator_{structural_navigation.status.value}",
            parent_ids=(
                parent.id for parent in structural_navigation.parent_chunks
            ),
        )

        if (
            structural_navigation.status is not StructuralNavigationStatus.SUFFICIENT
            and not rollout_decision.shadow_enabled
        ):
            status = structural_navigation.status
            if (
                status is StructuralNavigationStatus.NOT_FOUND
                and locator_plan.status is LocatorResolutionStatus.NOT_FOUND
            ):
                # The evidence gate below uses the question with only the
                # parsed locator span removed. This preserves the user's
                # subject/property terms while avoiding the exact-kind gate
                # that has already proven unavailable.
                structural_recovery_pending = True
                logger.info(
                    "Locator kind was not found; attempting one bounded "
                    "semantic-candidate recovery (org=%s, bot=%s)",
                    organization_id,
                    bot_id,
                )
            elif status is StructuralNavigationStatus.AMBIGUOUS:
                logger.info(
                    "Initial locator navigation ambiguous; continuing through hybrid retrieval "
                    "(org=%s, bot=%s)",
                    organization_id,
                    bot_id,
                )
            else:
                decision = f"locator_{status.value}"
                transformed = fallback_transformed_query(plan.standalone_query, decision)
                rag_result = RerankedResult(
                    parent_chunks=[],
                    surviving_texts=[],
                    decision=decision,
                    retrieval_count=0,
                    evidence_count=0,
                    structural_navigation_status=status.value,
                    structural_reason_code=structural_navigation.reason_code.value,
                    structural_generation_strategy=(
                        structural_navigation.generation_strategy
                    ),
                    structural_window_count=structural_navigation.window_count,
                    context_budget_status=(
                        "structural_too_broad"
                        if status is StructuralNavigationStatus.CONTEXT_TOO_BROAD
                        else "not_assembled"
                    ),
                    context_budget_chars=configured_budget,
                )
                logger.info(
                    "Locator navigation stopped retrieval status=%s reason=%s "
                    "org=%s bot=%s",
                    status.value,
                    structural_navigation.reason,
                    organization_id,
                    bot_id,
                )
                return PlannedRetrieval(
                    plan=plan,
                    transformed_query=transformed,
                    query_embedding=[],
                    rag_result=rag_result,
                    timings=current_timings(),
                    locator_plan=locator_plan,
                    structural_navigation=structural_navigation,
                    rollout_trace=rollout_trace,
                    answer_path=answer_path,
                )

    skip_primary_embedding = plan.effective_intent in {
        QueryIntent.DOCUMENT_OUTLINE,
        QueryIntent.DOCUMENT_SUMMARY,
        QueryIntent.COMPARISON,
    } or plan.evidence_slot_plan.requires_slot_acquisition

    retrieval_input_query = (
        _query_without_locator_mentions(plan.standalone_query, locator_plan)
        if structural_recovery_pending
        else (plan.retrieval_query or plan.standalone_query)
    )

    if skip_primary_embedding:
        transformed = fallback_transformed_query(
            retrieval_input_query,
            f"intent_{plan.effective_intent.value.lower()}",
        )
        query_embedding: list[float] = []
    elif plan.plan_version == SEMANTIC_PLAN_VERSION:
        transformed = fallback_transformed_query(
            retrieval_input_query,
            "semantic_planner_query",
        )
        query_embedding = []
        await _emit_status(status_callback, "embedding_query")
        embedding_started_at = perf_counter()
        query_embedding = await embedding_factory().embed_query(
            transformed.canonical_query
        )
        embedding_seconds = perf_counter() - embedding_started_at
    else:
        await _emit_status(status_callback, "rewriting")
        transform_started_at = perf_counter()
        try:
            transformed = await transform_impl(retrieval_input_query)
        except Exception as exc:
            logger.warning(
                "Query transform failed; using deterministic fallback "
                "(intent=%s): %s",
                plan.effective_intent.value,
                exc,
            )
            transformed = fallback_transformed_query(
                retrieval_input_query,
                "orchestrator_fallback",
            )
        transform_seconds = perf_counter() - transform_started_at
        await _emit_status(status_callback, "embedding_query")
        embedding_started_at = perf_counter()
        query_embedding = await embedding_factory().embed_query(
            transformed.canonical_query
        )
        embedding_seconds = perf_counter() - embedding_started_at

    await _emit_status(status_callback, "retrieving")
    retrieval_started_at = perf_counter()
    retrieval_kwargs = dict(
        query_text=transformed.canonical_query,
        query_embedding=query_embedding,
        organization_id=organization_id,
        bot_id=bot_id,
        retrieval_top_k=retrieval_top_k,
        rerank_top_k=rerank_top_k,
        lexical_query_text=transformed.lexical_query,
        evidence_query_text=(
            retrieval_input_query
            if structural_recovery_pending
            else plan.standalone_query
        ),
        query_intent=plan.effective_intent,
        comparison_terms=plan.comparison_terms or (),
        comparison_plan=plan.comparison_plan,
        evidence_slot_plan=plan.evidence_slot_plan,
    )
    if (
        retrieve_impl is retrieve_and_rerank
        and plan.plan_version == SEMANTIC_PLAN_VERSION
        and plan.effective_intent in {
            QueryIntent.DOCUMENT_SUMMARY,
            QueryIntent.DOCUMENT_OUTLINE,
        }
    ):
        # Scope coverage before topic discovery. Filtering selected parents
        # afterward leaves omitted-topic diagnostics from unrelated files.
        retrieval_kwargs["document_scope_ids"] = tuple(
            document.id for document in plan.resolved_documents
        )
        if plan.effective_intent is QueryIntent.DOCUMENT_SUMMARY:
            named_subjects = tuple(dict.fromkeys(
                str(slot.subject).strip()
                for slot in plan.evidence_slot_plan.required_slots
                if slot.subject
                and len(str(slot.subject).strip()) >= 12
                and re.search(
                    r"(?:เอกสาร|ไฟล์)(?:เรื่อง|ชื่อ)?\s*"
                    + re.escape(str(slot.subject).strip()),
                    plan.standalone_query,
                )
            ))
            if len(named_subjects) == 1:
                retrieval_kwargs["named_document_subject"] = named_subjects[0]
    rag_result = await retrieve_impl(**retrieval_kwargs)
    rag_result, _ = _filter_semantic_document_scope(plan, rag_result)
    plan, rag_result, coverage_failure_decision = (
        _materialize_document_coverage_ownership(plan, rag_result)
    )
    plan, rag_result, application_failure_decision = (
        _materialize_application_collection_ownership(plan, rag_result)
    )
    rag_result = annotate_result_with_slot_plan(
        rag_result,
        plan.evidence_slot_plan,
    )
    ownership_failure_decision = (
        coverage_failure_decision or application_failure_decision
    )
    if ownership_failure_decision is not None:
        rag_result = replace(
            rag_result,
            parent_chunks=[],
            surviving_texts=[],
            decision=ownership_failure_decision,
        )

    # Slot acquisition runs during annotation, after the initial hybrid
    # search. Only then is an explicit "A or B" choice source-proven.
    alternative_plan = _source_proven_scalar_alternative(plan, rag_result)
    if alternative_plan is not None:
        retry_result = await retrieve_impl(
            **{
                **retrieval_kwargs,
                "evidence_slot_plan": alternative_plan.evidence_slot_plan,
            }
        )
        retry_result, _ = _filter_semantic_document_scope(
            alternative_plan, retry_result
        )
        alternative_plan, retry_result, retry_coverage_failure = (
            _materialize_document_coverage_ownership(
                alternative_plan, retry_result
            )
        )
        alternative_plan, retry_result, retry_application_failure = (
            _materialize_application_collection_ownership(
                alternative_plan, retry_result
            )
        )
        retry_result = annotate_result_with_slot_plan(
            retry_result, alternative_plan.evidence_slot_plan
        )
        if (
            retry_coverage_failure is None
            and retry_application_failure is None
            and retry_result.parent_chunks
            and retry_result.surviving_texts
        ):
            logger.info(
                "Source-proven scalar alternative acquired org=%s bot=%s",
                organization_id,
                bot_id,
            )
            plan = alternative_plan
            rag_result = retry_result
    retrieval_seconds = perf_counter() - retrieval_started_at

    if structural_recovery_pending:
        recovered_plan = resolve_locator_plan_with_kind_relaxation_against_parents(
            locator_plan,
            rag_result.parent_chunks,
        )
        recovery_started_at = perf_counter()
        try:
            recovered_navigation = await navigation_impl(
                recovered_plan,
                organization_id=organization_id,
                bot_id=bot_id,
                context_budget_chars=configured_budget,
                supabase=supabase,
            )
        except Exception as exc:
            recovered_navigation = StructuralNavigationResult(
                status=StructuralNavigationStatus.ERROR,
                reason="structural_recovery_navigation_error",
                context_budget_chars=configured_budget,
            )
            logger.warning(
                "Structural recovery navigation failed closed "
                "(org=%s, bot=%s): %s",
                organization_id,
                bot_id,
                exc,
            )
        structural_navigation_seconds += perf_counter() - recovery_started_at
        if recovered_navigation.status is StructuralNavigationStatus.SUFFICIENT:
            locator_plan = replace(recovered_plan, shadow_mode=False)
            plan = replace(plan, locator_plan=locator_plan)
            structural_navigation = recovered_navigation
            rag_result = replace(
                rag_result,
                structural_recovery_status="recovered",
                structural_recovery_reason="unique_semantic_candidate_kind_relaxed",
            )
            logger.info(
                "Structural locator recovered from one semantic candidate "
                "(org=%s, bot=%s)",
                organization_id,
                bot_id,
            )
        elif recovered_navigation.status is StructuralNavigationStatus.AMBIGUOUS:
            structural_navigation = recovered_navigation
            locator_plan = replace(recovered_plan, shadow_mode=False)
            plan = replace(plan, locator_plan=locator_plan)
            rag_result = replace(
                rag_result,
                structural_recovery_status="ambiguous",
                structural_recovery_reason=recovered_navigation.reason,
            )
            logger.info(
                "Structural semantic recovery ambiguous; falling through to hybrid candidates "
                "(org=%s, bot=%s)",
                organization_id,
                bot_id,
            )
        else:
            structural_navigation = recovered_navigation
            locator_plan = replace(recovered_plan, shadow_mode=False)
            plan = replace(plan, locator_plan=locator_plan)
            status = recovered_navigation.status
            if status is StructuralNavigationStatus.AMBIGUOUS:
                plan = replace(
                    plan,
                    effective_classification=replace(
                        plan.effective_classification,
                        answer_contract=AnswerContract.CLARIFY,
                        reason=(
                            f"{plan.effective_classification.reason}:"
                            "locator_recovery_ambiguous"
                        ),
                    ),
                )
            decision = f"locator_{status.value}"
            failed_recovery_result = replace(
                rag_result,
                parent_chunks=[],
                surviving_texts=[],
                decision=decision,
                structural_navigation_status=status.value,
                structural_reason_code=recovered_navigation.reason_code.value,
                structural_generation_strategy=(
                    recovered_navigation.generation_strategy
                ),
                structural_window_count=recovered_navigation.window_count,
                context_budget_status="not_assembled",
                context_budget_chars=configured_budget,
                structural_recovery_status="failed",
                structural_recovery_reason=recovered_navigation.reason,
            )
            logger.info(
                "Structural semantic recovery failed closed status=%s "
                "reason=%s org=%s bot=%s",
                status.value,
                recovered_navigation.reason,
                organization_id,
                bot_id,
            )
            return PlannedRetrieval(
                plan=plan,
                transformed_query=transformed,
                query_embedding=query_embedding,
                rag_result=failed_recovery_result,
                timings=current_timings(),
                locator_plan=locator_plan,
                structural_navigation=structural_navigation,
                rollout_trace=rollout_trace,
                answer_path=answer_path,
            )

    legacy_result = apply_context_budget(
        rag_result,
        context_budget_chars=configured_budget,
    )
    if structural_navigation.status is StructuralNavigationStatus.SUFFICIENT:
        candidate_result = merge_structural_evidence(
            rag_result,
            structural_navigation,
            context_budget_chars=configured_budget,
        )
    elif locator_plan.mentions and rollout_decision.candidate_evaluated:
        candidate_result = merge_structural_evidence(
            rag_result,
            structural_navigation,
            context_budget_chars=configured_budget,
        )
    else:
        candidate_result = legacy_result

    if structural_navigation.status is StructuralNavigationStatus.SUFFICIENT:
        # Structural navigation runs after semantic acquisition and may add
        # authoritative parents that did not exist during the first binding
        # pass. Rebuild ownership from the merged source units; the previous
        # trace describes a superseded evidence set and must not veto binding
        # the newly selected structural evidence.
        candidate_result = annotate_result_with_slot_plan(
            replace(candidate_result, slot_acquisition_trace=None),
            plan.evidence_slot_plan,
        )

    if rollout_decision.candidate_evaluated:
        rollout_trace = rollout_trace.with_candidate(
            status=structural_navigation.status.value,
            decision=candidate_result.decision,
            parent_ids=(parent.id for parent in candidate_result.parent_chunks),
        )
    rollout_trace = rollout_trace.with_legacy(
        parent_ids=(parent.id for parent in legacy_result.parent_chunks),
    )

    if rollout_decision.shadow_enabled:
        rag_result = legacy_result
        logger.info(
            "Retrieval shadow comparison mode=%s candidate_decision=%s "
            "candidate_parents=%d legacy_parents=%d overlap=%s org=%s bot=%s",
            rollout_decision.mode.value,
            candidate_result.decision,
            len(rollout_trace.candidate_parent_ids),
            len(rollout_trace.legacy_parent_ids),
            rollout_trace.parent_overlap,
            organization_id,
            bot_id,
        )
    elif rollout_decision.candidate_enabled:
        rag_result = (
            candidate_result
            if candidate_result.parent_chunks
            else legacy_result
        )
    else:
        rag_result = legacy_result

    # Structural navigation and rollout selection happen after the first
    # retrieval filter and can add parents. Reassert the authorized document
    # selection at the final evidence boundary, then rebuild slot ownership so
    # stale bindings cannot reference a removed source.
    rag_result, semantic_scope_changed = _filter_semantic_document_scope(
        plan,
        rag_result,
    )
    if semantic_scope_changed:
        rag_result = annotate_result_with_slot_plan(
            replace(rag_result, slot_acquisition_trace=None),
            plan.evidence_slot_plan,
        )

    logger.info(
        "Query policy selected observed=%s effective=%s history_used=%s "
        "decision=%s locator_status=%s locator_mentions=%d rollout_path=%s "
        "org=%s bot=%s",
        plan.intent.value,
        plan.effective_intent.value,
        plan.history_used,
        rag_result.decision,
        locator_plan.status.value,
        len(locator_plan.mentions),
        rollout_decision.returned_path,
        organization_id,
        bot_id,
    )
    return PlannedRetrieval(
        plan=plan,
        transformed_query=transformed,
        query_embedding=query_embedding,
        rag_result=rag_result,
        timings=current_timings(),
        locator_plan=locator_plan,
        structural_navigation=structural_navigation,
        rollout_trace=rollout_trace,
        answer_path=answer_path,
    )
