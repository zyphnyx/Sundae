"""Shared query planning and retrieval for every Sundae chat channel.

The orchestrator keeps intent classification, conversation-aware resolution,
query transformation, embedding, and evidence retrieval in one place.  It
never uses previous assistant answers as evidence; history is used only to
turn a short user follow-up into a standalone retrieval question.
"""

from __future__ import annotations

import hashlib
import logging
import inspect
import re
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any, Awaitable, Callable

from supabase import AsyncClient

from app.core.config import get_settings
from app.core.database import get_supabase
from app.services.ai_models import get_embedding_service
from app.services.answer_spec import (
    AnswerSpecification,
    ApplicationRequestKind,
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
    SourceConstraint,
    application_collection_category,
    application_collection_source_proof,
    build_evidence_slot_plan,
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
)
from app.utils.document_structure import (
    LocatorPlan,
    LocatorResolutionStatus,
    build_locator_plan,
    canonical_structural_heading,
)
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
            "query_intent": self.intent.value,
            "effective_query_intent": self.effective_intent.value,
            "standalone_query": self.standalone_query,
            "answer_contract": self.answer_contract.value,
        }
        if self.answer_spec is not None:
            metadata["answer_spec"] = self.answer_spec.to_dict()
        if self.evidence_slot_plan.slots:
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
        "เอกสาร",
        "เอกสารนี้",
        "ในเอกสารนี้",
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
        result.decision != "document_coverage"
        or not result.parent_chunks
        or result.retrieval_count <= 0
        or result.evidence_count != result.retrieval_count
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
    if is_summary:
        presentation_topics = {
            (section.document_id, section.topic_key)
            for position, parent in enumerate(result.parent_chunks)
            for section in _coverage_sections(
                parent,
                parent_position=position,
                structural_boundaries_only=False,
            )
        }
        structural_topics = {
            (section.document_id, section.topic_key) for section in sections
        }
        if presentation_topics != structural_topics:
            return (
                plan,
                replace(result, parent_chunks=[], surviving_texts=[]),
                "document_summary_topic_unavailable",
            )
    document_ids = {
        str(parent.document_id).strip()
        for parent in result.parent_chunks
    }
    documents_with_topics = {section.document_id for section in sections}
    if not sections or document_ids != documents_with_topics:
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

    slots: list[EvidenceSlot] = []
    bindings_by_parent: dict[int, list[SlotEvidenceBinding]] = {}
    missing_summary_topic = False
    for ordinal, representative in enumerate(ordered_sections, start=1):
        identity = (representative.document_id, representative.topic_key)
        slot_id = _coverage_slot_id(
            intent=plan.effective_intent,
            document_id=representative.document_id,
            topic_key=representative.topic_key,
        )
        slots.append(
            EvidenceSlot(
                slot_id=slot_id,
                subject=None,
                property="summary" if is_summary else "heading",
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
                expected_cardinality="many" if is_summary else "one",
                obligation_kind=(
                    "summary_collection" if is_summary else "structural_requirement"
                ),
                render_label=representative.topic,
            )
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
                missing_summary_topic = True
                continue
            selected_spans = exact_spans
            binding_kind = "validated_parent_span"
        else:
            selected_spans = (
                (
                    selected.heading_surface,
                    selected.heading_start,
                    selected.heading_end,
                ),
            )
            binding_kind = "validated_topic_owned_heading"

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
    coverage_slot_plan = EvidenceSlotPlan(
        slots=tuple(slots),
        operation=plan.evidence_slot_plan.operation,
        completeness_policy="all_required",
        decomposition_reason=(
            "summary_facets" if is_summary else "structural_requirements"
        ),
        max_subqueries=plan.evidence_slot_plan.max_subqueries,
        constraints=original_constraints,
        expected_result_count=len(slots),
        overflowed=len(slots) > MAX_EVIDENCE_SLOTS,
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
    if coverage_slot_plan.overflowed:
        failure_decision = "document_coverage_slot_overflow"
    elif missing_summary_topic:
        failure_decision = "document_summary_topic_unavailable"
    return (
        replace(plan, evidence_slot_plan=coverage_slot_plan),
        replace(result, parent_chunks=bound_parents),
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


async def load_previous_user_query(
    *,
    session_id: str | None,
    organization_id: str,
    bot_id: str,
    platform_user_id: str | None = None,
    supabase: AsyncClient | None = None,
) -> str | None:
    """Load the latest user turn from an exactly scoped, authorized session."""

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
        if isinstance(metadata, dict):
            standalone_query = metadata.get("standalone_query")
            if isinstance(standalone_query, str) and standalone_query.strip():
                return standalone_query.strip()

        content = str(row.get("content") or "").strip()
        return content or None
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
    embedding_service_factory: Callable[[], Any] | None = None,
    retrieve_fn: RetrieveFn | None = None,
    locator_resolver_fn: LocatorResolverFn | None = None,
    locator_navigation_fn: LocatorNavigationFn | None = None,
    context_budget_chars: int | None = None,
    rollout_mode: RetrievalRolloutMode | str | None = None,
    rollout_percent: int | None = None,
    status_callback: StatusFn | None = None,
) -> PlannedRetrieval:
    """Plan and retrieve through one policy path shared by every channel."""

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
        plan = build_query_plan(user_query, previous_query=previous_query)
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
            else:
                if status is StructuralNavigationStatus.AMBIGUOUS:
                    plan = replace(
                        plan,
                        effective_classification=replace(
                            plan.effective_classification,
                            answer_contract=AnswerContract.CLARIFY,
                            reason=(
                                f"{plan.effective_classification.reason}:"
                                "locator_ambiguous"
                            ),
                        ),
                    )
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
                )

    skip_primary_embedding = plan.effective_intent in {
        QueryIntent.DOCUMENT_OUTLINE,
        QueryIntent.DOCUMENT_SUMMARY,
        QueryIntent.COMPARISON,
    } or plan.evidence_slot_plan.requires_slot_acquisition

    retrieval_input_query = (
        _query_without_locator_mentions(plan.standalone_query, locator_plan)
        if structural_recovery_pending
        else plan.standalone_query
    )

    if skip_primary_embedding:
        transformed = fallback_transformed_query(
            retrieval_input_query,
            f"intent_{plan.effective_intent.value.lower()}",
        )
        query_embedding: list[float] = []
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
    rag_result = await retrieve_impl(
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
    retrieval_seconds = perf_counter() - retrieval_started_at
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
        rag_result = candidate_result
    else:
        rag_result = legacy_result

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
    )
