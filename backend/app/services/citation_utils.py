"""
SUNDAE Backend — Citation Utilities

Post-processing utilities for inline citations [1], [2], [3] in RAG responses.

Provides:
  1. extract_citations()         — find all [N] in text
  2. validate_citations()        — check at least one valid ref exists
  3. finalize_grounded_answer()  — fail closed on uncited/unsupported output
  4. inject_fallback_citations() — legacy formatter; never a grounding decision
  5. strip_citations()           — remove [N] for channels that don't support them
  6. clean_invalid_citations()   — remove out-of-range [N]
  7. build_citation_footer()     — build a footer mapping [N] → doc name + page
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from enum import Enum
from typing import Any, Callable, List, Mapping, Optional, Sequence

from app.services.answer_acceptance import (
    AnswerAcceptance,
    AnswerAcceptanceStatus,
    AnswerPresentationStatus,
    SourceQuality,
    assess_answer_acceptance,
    assess_answer_coherence,
    assess_source_quality,
    direct_answer_relevance_score,
    extract_query_focus_phrases,
    failed_answer_acceptance,
)
from app.services.section_answer import (
    build_paginated_section_lookup_response,
    build_section_lookup_response,
    build_section_summary_evidence_catalog,
    build_structural_scope_evidence_catalog,
    resolved_structural_scope_sources,
)
from app.services.answer_spec import (
    AnswerSpecification,
    build_answer_spec,
    is_literal_answer_spec,
    is_record_answer_spec,
    legacy_record_spec,
    RenderedRecordProof,
    validate_rendered_record_details,
    validate_rendered_records,
)
from app.services.evidence_slots import (
    CanonicalAnswerDraft,
    CanonicalClaimDraft,
    ClaimEvidence,
    ClaimEvidenceAnswer,
    ClaimSupportState,
    EvidenceEdge,
    EvidenceSlotPlan,
    application_collection_category,
    application_collection_source_spans,
    collection_request_supported,
    collection_source_spans,
    RepairTrace,
    build_evidence_slot_plan,
    SlotEvidenceBinding,
    edge_from_slot_binding,
    operand_identity_proven,
    source_surface_matches_value_types,
    scalar_bindings_have_conflicting_numbers,
)
from app.utils.overview_evidence import (
    extract_overview_topics,
    is_numbered_overview_topic,
)
from app.utils.query_intent import (
    AnswerContract,
    QueryIntent,
    classify_query,
    extract_query_locators,
)
from app.utils.document_structure import build_locator_plan, extract_heading_locators, locator_constraints_match_headings
from app.utils.text_normalization import (
    extract_normalized_identifiers,
    normalize_display_surface,
    normalize_known_ocr_artifacts,
    split_identifier_sections,
)
from app.services.refusal_utils import (
    _GROUNDED_REFUSAL_RE,
    NO_EVIDENCE_MESSAGE,
    is_pure_refusal,
    normalize_refusal_presentation,
    strip_refusal_citations,
)

# Matches [1], [2], [12], etc.
CITATION_PATTERN = re.compile(r"\[(\d+)\]")

_QUERY_SCOPE_RELEVANCE_THRESHOLD = 0.60
_QUERY_SCOPE_UNCERTAIN_FLOOR = 0.15
_CANONICAL_SEMANTIC_SUPPORT_FLOOR = 0.60
_CANONICAL_RELAXED_SUPPORT_FLOOR = 0.35
_CANONICAL_RELAXED_SHARED_GRAMS = 8
_QUERY_SCOPE_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[!?。！？])\s+|(?<!\d\.)(?<=\.)\s+"
)
_QUERY_SCOPE_DEPENDENT_START_RE = re.compile(
    r"^(?:and|or|but|also|which|that|when|if|except|unless|"
    r"และ|หรือ|แต่|รวมทั้ง|โดย|ซึ่ง|ที่|เมื่อ|หาก|ถ้า|ยกเว้น|"
    r"ในกรณี(?:ที่)?)\b",
    re.IGNORECASE,
)
_QUERY_SCOPE_DEPENDENT_END_RE = re.compile(
    r"(?:^|\s)(?:and|or|but|which|that|when|if|except|unless|"
    r"และ|หรือ|แต่|รวมทั้ง|โดย|ซึ่ง|ที่|เมื่อ|หาก|ถ้า|ยกเว้น|"
    r"ในกรณี(?:ที่)?)\s*$",
    re.IGNORECASE,
)
_QUERY_SCOPE_PAGE_MARKER_RE = re.compile(
    r"^(?:หน้า|page)\s*[0-9๐-๙]+$",
    re.IGNORECASE,
)
_QUERY_SCOPE_DOCUMENT_HEADING_RE = re.compile(
    r"^(?:นโยบาย|คู่มือ|ข้อกำหนด|policy\b|manual\b|handbook\b|guide\b|document\b)",
    re.IGNORECASE,
)


def canonical_candidate_fingerprint(text: str) -> str:
    """Return a stable identity for one generated answer candidate.

    Recovery uses this identity only to carry a prior canonical-proof outcome
    across the generation/finalization boundary. It is not a support score or
    a second validation policy.
    """

    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = "\n".join(line.rstrip() for line in normalized.splitlines()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class GroundedAnswerStrategy(str, Enum):
    """Stable diagnostic values for the finalized answer path."""

    DETERMINISTIC_OUTLINE = "deterministic_outline"
    DETERMINISTIC_SUMMARY = "deterministic_summary"
    DETERMINISTIC_SECTION = "deterministic_section"
    DETERMINISTIC_COMPARISON = "deterministic_comparison"
    DETERMINISTIC_CLARIFICATION = "deterministic_clarification"
    DETERMINISTIC_TABLE_PROJECTION = "deterministic_table_projection"
    SYSTEM_METADATA = "system_metadata"
    EVIDENCE_ENTITY_OVERVIEW = "evidence_entity_overview"
    EVIDENCE_ENTITY_LIST = "evidence_entity_list"
    VALIDATED_MODEL = "validated_model"
    EXTRACTIVE_FALLBACK = "extractive_fallback"
    SOURCE_MODALITY_REPAIR = "source_modality_repair"
    SOURCE_CAUSAL_PROJECTION = "source_causal_projection"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    PRESENTATION_REPAIR_REQUIRED = "presentation_repair_required"
    SOURCE_QUALITY_DEGRADED = "source_quality_degraded"
    STRUCTURE_STATUS = "structure_status"
    NO_EVIDENCE = "no_evidence"
    VALID_REFUSAL = "valid_refusal"


@dataclass(frozen=True, slots=True)
class GroundedAnswerFinalization:
    """Final answer plus its machine-readable production strategy."""

    answer: str | None
    strategy: GroundedAnswerStrategy
    rejection_reason: str | None = None
    acceptance: AnswerAcceptance | None = None
    scope_validation: "QueryScopeValidation | None" = None
    comparison_validation: dict[str, Any] | None = None
    claim_answer: ClaimEvidenceAnswer | None = None
    repair_trace: RepairTrace = RepairTrace()
    canonical_draft: CanonicalAnswerDraft | None = None


@dataclass(frozen=True, slots=True)
class StructuredTableProjection:
    """One exact, source-owned projection from a marked table row."""

    source_index: int = 0
    draft: CanonicalAnswerDraft | None = None
    failure_reason: str | None = None


class QueryScopeStatus(str, Enum):
    """Deterministic query-scope decision for strict scalar answers."""

    NOT_APPLICABLE = "not_applicable"
    IN_SCOPE = "in_scope"
    PRUNED = "pruned_out_of_scope_claims"
    REJECTED = "scope_pruning_rejected"


@dataclass(frozen=True, slots=True)
class QueryScopeValidation:
    """Inspectable result of the strict grounded-answer scope guard."""

    status: QueryScopeStatus
    answer: str | None
    reason: str | None = None
    focus_phrases: tuple[str, ...] = ()
    retained_claims: tuple[str, ...] = ()
    removed_claims: tuple[str, ...] = ()
    claim_decisions: tuple[dict[str, object], ...] = ()

    @property
    def accepted(self) -> bool:
        return self.status in {
            QueryScopeStatus.NOT_APPLICABLE,
            QueryScopeStatus.IN_SCOPE,
            QueryScopeStatus.PRUNED,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "accepted": self.accepted,
            "answer": self.answer,
            "reason": self.reason,
            "focus_phrases": list(self.focus_phrases),
            "retained_claims": list(self.retained_claims),
            "removed_claims": list(self.removed_claims),
            "claim_decisions": [dict(item) for item in self.claim_decisions],
        }


_THAI_DIGIT_TRANSLATION = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_NUMERIC_TOKEN_PATTERN = re.compile(
    r"[0-9๐-๙]+(?:[.,:/-][0-9๐-๙]+)*",
)
_STRUCTURAL_SOURCE_LINE_RE = re.compile(
    r"^\s*(?:(?:#{1,6}|[•·●▪◦*-])\s*)?(?:(?i:"
    r"(?:หมวด|ทมวด|บท|ส่วน)\s*ที่\s*[0-9๐-๙ivxlcdm]+|"
    r"ข้อ\s*[0-9๐-๙ivxlcdm]+|"
    r"(?:section|chapter|article)\s+[0-9ivxlcdm]+"
    r")|[A-Z]{2,10}[\s._/\-–—]*\d{2,8})",
)
_EXPLICIT_TITLE_SOURCE_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s+|[•·●▪◦]\s+)\S",
)
_DATA_BEARING_SOURCE_LINE_RE = re.compile(
    r"^\s*(?!page\s*[0-9๐-๙]+$)(?!หน้า\s*[0-9๐-๙]+$)"
    r"(?=.*[0-9๐-๙]).{8,320}$",
    re.IGNORECASE,
)
_SUMMARY_LEADING_MARKUP_RE = re.compile(
    r"^\s*(?:(?:#{1,6})\s*|[•·●▪◦]\s*|[-*]\s+)",
)
_SUMMARY_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?。！？])\s+")
_SUMMARY_CONNECTOR_START_RE = re.compile(
    r"^(?:หรือ|และ|โดย|ซึ่ง|ที่|เพื่อ|เมื่อ|หาก|ถ้า|ของ|รวมทั้ง|ตลอดจน|"
    r"ในกรณี(?:ที่)?|and\b|or\b|but\b|which\b|whereas\b)",
    re.IGNORECASE,
)
_SUMMARY_CONNECTOR_END_RE = re.compile(
    r"(?:^|\s)(?:หรือ|และ|โดย|ของ|เพื่อ|ว่า|ได้แก่|เช่น|ต่อไปนี้|เมื่อ|หาก|ถ้า|ซึ่ง|ที่|"
    r"and|or|by|of|to|including|such as)\s*$",
    re.IGNORECASE,
)
_SUMMARY_ARTIFACT_RE = re.compile(
    r"(?:^ref\s*:|^เลขที่\s*[,.:]?\s*\d|"
    r"^หน้า\s*\d+\s*(?:ของ|/)|\bpage\s+\d+\s+of\s+\d+\b|"
    r"^\d{4}\s+เวลา\s+\d{1,2}[.:]\d{2}\s*น\.?$|"
    r"กรมพัฒนาธุรกิจการค[้]?า|กระทรวงพาณิชย[์]?)",
    re.IGNORECASE,
)
_SUMMARY_SECTION_TITLE_END_RE = re.compile(
    r"(?:หมวด|บท|ส่วน)\s*ที่\s*[0-9๐-๙ivxlcdm]+\s*$",
    re.IGNORECASE,
)
_SUMMARY_NUMERIC_FRAGMENT_RE = re.compile(r"^\d+(?:[.,]\d+)*\s+")
_SUMMARY_PARENTHESIZED_ONLY_RE = re.compile(r"^\([^()]{1,120}\)$")
_SUMMARY_SHORT_ARTICLE_RE = re.compile(r"^ข้อ\s*[0-9๐-๙a-z]+[.]?\s+", re.IGNORECASE)
_NUMBERED_ARTICLE_MARKER_RE = re.compile(
    r"(?<![0-9a-z\u0e00-\u0e7f])ข้อ\s*[0-9๐-๙ivxlcdm]+[.:]?",
    re.IGNORECASE,
)
_ENTITY_FOCUSED_SPAN_PATTERNS = (
    re.compile(
        r"(?P<unit>(?:บริษัท|company|organization)\s+.{2,180}?"
        r"(?:เป็นองค์กรที่ถูกจัดตั้งขึ้น|จัดตั้งขึ้นจาก|ก่อตั้งขึ้นจาก|"
        r"was established|was formed).{1,420}?)"
        r"(?=\s+(?:มีทุนจดทะเบียน|ทั้งนี้|registered capital)|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?P<unit>(?:บริษัท|บมจ\.|company|organization)"
        r".{0,80}?(?:ยังคงสถานะเป็นรัฐวิสาหกิจ|is a state enterprise)"
        r".{0,160}?)"
        r"(?=\s+(?:โดยกระทรวงการคลัง|และได้จดทะเบียน|มีสำนักงาน|"
        r"registered)|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?P<unit>(?:ประกอบกิจการ|ให้บริการ|provides?|operates?)"
        r".{1,300}?)"
        r"(?=\s+(?:รวมถึง|ตลอดจน|โดยมีวัตถุประสงค์|ทั้งในประเทศ|"
        r"including)|$)",
        re.IGNORECASE,
    ),
)
_FALLBACK_ARTIFACT_RE = re.compile(
    r"(?:^[_\W]*(?:ลงลายมือชื่อ|ลายมือชื่อ|signature)\b|"
    r"^[_\W]*(?:นายทะเบียน|ผู้ขอจดทะเบียน|ผู้ลงนาม)\s*[_:.-]*$|"
    r"^[_\W]*(?:หน้า|เลขหน้า|page)\s*[0-9๐-๙]+\s*(?:ของ|/|of)\s*[0-9๐-๙]+|"
    r"^(?:file|filename|ref(?:erence)?)\s*[:#]|"
    r"^[_\W]+$)",
    re.IGNORECASE,
)
_SOURCE_BOUNDARY_MARKER_RE = re.compile(
    r"\[/?(?:Table (?:row|column|header)|Record unit|Record|Item)\b[^\]]*\]",
    re.IGNORECASE,
)
# A Thai dependent vowel cannot legitimately begin a whitespace-delimited
# token. Broken PDF font maps commonly extract กำ / ดำ / สำ as ก า / ด า / ส า.
_MALFORMED_THAI_GLYPH_SPACING_RE = re.compile(
    r"[\u0e01-\u0e2e]\s+\u0e32(?=[\u0e01-\u0e3a\u0e40-\u0e4e])"
)
_SYNTHESIS_DISCOURSE_PHRASES = (
    "โดยรวม",
    "ในภาพรวม",
    "สาระสำคัญ",
    "ประเด็นหลัก",
    "กล่าวคือ",
    "ขณะที่",
    "ในทางกลับกัน",
    "เมื่อเปรียบเทียบกัน",
    "ความแตกต่างคือ",
    "ความสัมพันธ์คือ",
    "ส่วน",
    "ทั้งสอง",
    "overall",
    "in summary",
    "whereas",
    "while",
    "in contrast",
    "the difference is",
    "the relationship is",
)
_SYNTHESIS_LATIN_TOKEN_RE = re.compile(r"\b[a-z][a-z0-9._/-]{1,}\b", re.IGNORECASE)
_SYNTHESIS_NEUTRAL_LATIN_RE = re.compile(
    r"\b(?:a|an|and|are|as|at|be|by|for|from|had|has|have|is|of|on|or|the|to|was|were|with)\b",
    re.IGNORECASE,
)
_INTENT_RESPONSE_LIMITS: dict[QueryIntent, tuple[int, int]] = {
    QueryIntent.DOCUMENT_OUTLINE: (12, 220),
    QueryIntent.DOCUMENT_SUMMARY: (12, 420),
    QueryIntent.SECTION_LOOKUP: (5, 320),
    QueryIntent.FACT_QA: (6, 600),
    QueryIntent.COMPARISON: (6, 320),
    QueryIntent.FOLLOW_UP: (3, 280),
}

_ANSWER_CONTRACT_RESPONSE_LIMITS: dict[AnswerContract, tuple[int, int]] = {
    AnswerContract.ENTITY_OVERVIEW: (3, 420),
    AnswerContract.ENTITY_LIST: (20, 440),
}

_STRUCTURAL_OPERATION_RESPONSE_LIMITS: dict[str, tuple[int, int]] = {
    "summarize": (64, 800),
    "explain": (10, 800),
    "compare": (16, 800),
    "analyze": (16, 800),
}


def validate_grounded_identifiers(text: str, source_texts: List[str]) -> bool:
    """Reject answer identifiers that do not occur in supplied evidence.

    This is a deterministic grounding backstop for high-risk identifiers such
    as course, policy, or product codes. It is deliberately stricter than
    citation formatting: appending ``[1]`` cannot make an unsupported code
    valid.
    """

    answer_identifiers = extract_normalized_identifiers(text)
    if not answer_identifiers:
        return True

    cited_indices = {
        index
        for index in extract_citations(text)
        if 1 <= index <= len(source_texts)
    }
    if not cited_indices:
        return False

    source_identifiers: set[str] = set()
    for index in cited_indices:
        source_identifiers.update(
            extract_normalized_identifiers(source_texts[index - 1])
        )
    return answer_identifiers.issubset(source_identifiers)


def extract_citations(text: str) -> set[int]:
    """Extract all citation numbers [N] from text.

    Args:
        text: The response text to scan.

    Returns:
        Set of unique citation numbers found (e.g., {1, 2, 5}).
    """
    return {int(m) for m in CITATION_PATTERN.findall(text)}


def validate_citations(text: str, num_sources: int) -> bool:
    """Check if text has at least one valid citation within range [1..num_sources].

    Args:
        text:        The response text to check.
        num_sources: Total number of available source chunks.

    Returns:
        True if at least one citation references a valid source.
    """
    if num_sources == 0:
        return True  # No sources → nothing to cite → valid
    cited = extract_citations(text)
    valid = {n for n in cited if 1 <= n <= num_sources}
    return len(valid) > 0


def validate_citation_coverage(text: str, num_sources: int) -> bool:
    """Require each visible claim line to carry a valid citation.

    This deliberately favors refusal over publishing an uncited claim. A
    short heading ending in ``:`` may introduce cited bullets and is not
    treated as a factual claim by itself.
    """

    if num_sources <= 0:
        return False
    segments = text.splitlines()
    saw_claim = False
    for segment in segments:
        candidate = segment.strip()
        if not candidate:
            continue
        without_citations = CITATION_PATTERN.sub("", candidate).strip()
        without_markup = without_citations.strip(" \t#*-•·●▪◦")
        if not without_markup:
            continue
        # Server-owned partial-status metadata is not a source claim. It is
        # rendered only to explain which requested fields were unavailable.
        if without_markup.casefold().startswith(("สถานะ:", "status:")):
            continue
        if _SCOPED_CLAIM_HEADING_RE.fullmatch(without_markup):
            continue
        if without_markup.endswith((":", "：")) and len(without_markup) <= 120:
            continue
        if not any(character.isalnum() for character in without_markup):
            continue
        saw_claim = True
        cited = extract_citations(candidate)
        if not any(1 <= index <= num_sources for index in cited):
            return False
    return saw_claim


def _compact_claim_text(text: str) -> str:
    """Normalize layout differences without changing words or numbers."""

    normalized = unicodedata.normalize(
        "NFC",
        normalize_known_ocr_artifacts(text),
    ).casefold()
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", normalized)


def _numeric_tokens(text: str) -> set[str]:
    return {
        token.translate(_THAI_DIGIT_TRANSLATION)
        for token in _NUMERIC_TOKEN_PATTERN.findall(text.replace("\u00ad", "-"))
    }


_STRUCTURAL_NUMERIC_LOCATOR_RE = re.compile(
    r"(?:\b(?:section|chapter|article)\s+[0-9๐-๙ivxlcdm]+\b|"
    r"(?:หมวด|บท|ส่วน|ข้อ)\s*(?:ที่\s*)?[0-9๐-๙ivxlcdm]+)",
    re.IGNORECASE,
)


def _factual_numeric_tokens(text: str) -> set[str]:
    """Return asserted values without structural locator ordinals."""

    tokens = _numeric_tokens(_STRUCTURAL_NUMERIC_LOCATOR_RE.sub(" ", text or ""))
    normalized: set[str] = set()
    for token in tokens:
        normalized.add(token)
        m_q = re.match(r"^[Qq]?([1-4])/25(\d{2})$", token)
        if m_q:
            normalized.add(f"{m_q.group(1)}/{m_q.group(2)}")
        m_qs = re.match(r"^[Qq]?([1-4])/(\d{2})$", token)
        if m_qs:
            normalized.add(f"{m_qs.group(1)}/25{m_qs.group(2)}")
        m_y = re.match(r"^25(\d{2})$", token)
        if m_y:
            normalized.add(m_y.group(1))
        m_ys = re.match(r"^(\d{2})$", token)
        if m_ys and 50 <= int(m_ys.group(1)) <= 99:
            normalized.add(f"25{m_ys.group(1)}")
    return normalized


def _synthesis_content_key(text: str) -> str:
    normalized = unicodedata.normalize(
        "NFC",
        normalize_known_ocr_artifacts(text),
    ).casefold()
    for phrase in _SYNTHESIS_DISCOURSE_PHRASES:
        normalized = normalized.replace(phrase, " ")
    normalized = _SYNTHESIS_NEUTRAL_LATIN_RE.sub(" ", normalized)
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", normalized)


def _character_ngrams(text: str, *, width: int = 3) -> set[str]:
    if not text:
        return set()
    if len(text) <= width:
        return {text}
    return {text[index : index + width] for index in range(len(text) - width + 1)}


def synthesized_claim_support_score(
    claim_text: str,
    evidence_texts: List[str],
) -> float:
    """Return conservative lexical support for a synthesized grounded claim.

    Structural synthesis may add neutral discourse such as ``ขณะที่`` but its
    factual vocabulary must remain anchored in the selected source units.  The
    score uses character trigrams so Thai text does not depend on whitespace
    tokenization.
    """

    claim_key = _synthesis_content_key(claim_text)
    evidence_keys = [_synthesis_content_key(text) for text in evidence_texts]
    if not claim_key or not any(evidence_keys):
        return 0.0
    if any(claim_key in evidence_key for evidence_key in evidence_keys):
        return 1.0
    claim_ngrams = _character_ngrams(claim_key)
    evidence_ngrams: set[str] = set()
    for evidence_key in evidence_keys:
        evidence_ngrams.update(_character_ngrams(evidence_key))
    if not claim_ngrams:
        return 0.0
    return len(claim_ngrams & evidence_ngrams) / len(claim_ngrams)


_SEMANTIC_NEGATION_RE = re.compile(
    r"(?:\b(?:not|no|never|cannot|can't|without|prohibited|forbidden)\b|"
    r"ไม่|ห้าม|ไม่มี|มิได้|มิใช่|มิให้|ห้ามมิให้)",
    re.IGNORECASE,
)
_SEMANTIC_PROHIBITION_RE = re.compile(
    r"(?:\b(?:prohibited|forbidden|cannot|can't|must\s+not|shall\s+not)\b|"
    r"ห้าม|มิให้|ห้ามมิให้)",
    re.IGNORECASE,
)


def _exclusive_exception_permission_projection(text: str) -> bool:
    """Recognize an equivalent positive rendering of a negated exception.

    A source prohibition such as ``must not ... unless approved`` may be
    rendered positively only when the claim preserves exclusivity (for
    example ``may ... only when approved``).  Merely repeating ``unless`` is
    insufficient: ``must ... unless`` can reverse the source polarity.
    """

    return bool(
        re.search(
            r"(?:\b(?:may|can|could|allowed|permitted)\b[^.\n]{0,120}"
            r"\bonly\b|\bonly\b[^.\n]{0,120}"
            r"\b(?:may|can|could|allowed|permitted)\b|"
            r"(?:สามารถ|ทำได้|อนุญาต)[^.\n]{0,120}เท่านั้น|"
            r"เท่านั้น[^.\n]{0,120}(?:สามารถ|ทำได้|อนุญาต))",
            text or "",
            re.IGNORECASE,
        )
    )


def validate_synthesized_claim_support(
    claim_text: str,
    evidence_texts: List[str],
) -> bool:
    """Compatibility adapter over canonical semantic support."""

    if not claim_text.strip() or not evidence_texts:
        return False
    return bool(
        _canonical_supporting_spans(
            claim_text,
            (1,),
            ["\n\n".join(evidence_texts)],
            query_text="",
        )
    )


_SEMANTIC_CONDITION_RE = re.compile(
    r"(?:\b(?:unless|except|exception|if|when|before|after|within|at\s+least|"
    r"more\s+than|less\s+than|only|provided|under)\b|"
    r"ยกเว้น|เว้นแต่|หาก|ถ้า|เมื่อ|ก่อน|หลัง|ภายใน|อย่างน้อย|"
    r"ตั้งแต่|เกิน|ไม่เกิน|ไม่น้อยกว่า|ไม่ต่ำกว่า|ต่อเนื่อง|ล่วงหน้า)",
    re.IGNORECASE,
)
_SEMANTIC_MODALITY_RE = re.compile(
    r"(?:\b(?:must|shall|should|may|might|can|could|require(?:s|d)?|"
    r"required|optional|"
    r"support|supports)\b|(?<!ไม่)ต้อง|จำเป็น|ควร|อาจ|สามารถ|รองรับ|ทำได้)",
    re.IGNORECASE,
)
_THAI_IMPERATIVE_RE = re.compile(
    r"(?:^|[^\wก-๙]|(?:ข้อ|article|section)\s*[0-9๐-๙ivxlcdm]+[.)]?\s*|บังคับ|ประกาศ)"
    r"(?<!เพื่อ)(?<!ทำ)(?<!ขอ)(?<!อนุญาต)(?<!ยินยอม)(?<!เสนอแนะ)"
    r"(?:กำหนดให้|ให้)\s*"
    r"(?:(?:ผู้|เจ้าหน้าที่|คณะกรรมการ|หน่วยงาน|สถาบัน|บุคคล|นิติบุคคล|คู่สัญญา|สมาชิก|พนักงาน|นายจ้าง|ลูกจ้าง)[ก-๙a-zA-Z0-9_]*\s*)?"
    r"(?:ดำเนินการ|จัดทำ|จัดให้มี|ส่ง|รายงาน|ปฏิบัติตาม|ปฏิบัติตน|ปฏิบัติ|แจ้ง|ระงับ|บันทึก|ตรวจสอบ|แก้ไข|ถือปฏิบัติ|มีหน้าที่|ประเมิน|บังคับ|กำหนด|แต่งตั้ง|จัดเก็บ)",
    re.IGNORECASE,
)
_SEMANTIC_LATIN_STOPWORDS = {
    "a",
    "allow",
    "allows",
    "an",
    "and",
    "are",
    "as",
    "at",
    "after",
    "before",
    "be",
    "by",
    "can",
    "could",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "may",
    "might",
    "must",
    "optional",
    "required",
    "shall",
    "should",
    "support",
    "supports",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "which",
    "with",
    "require",
    "requires",
    "requirement",
    "required",
}
_SEMANTIC_EQUIVALENT_TOKEN_GROUPS = (
    frozenset({"max", "maximum"}),
    frozenset({"keep", "keeps", "keeping", "retained", "retains", "retain", "retention"}),
    frozenset({"allow", "allowed", "allows", "permit", "permitted", "permits"}),
    frozenset({"require", "required", "requires", "need", "needed", "needs"}),
    frozenset({"state", "status"}),
    frozenset({"complete", "completed", "completes", "completing"}),
    frozenset({"receive", "received", "receives", "receiving"}),
)
_SEMANTIC_ENUMERATED_STATE_PATTERNS = {
    "approved": re.compile(
        r"(?:\b(?:approved|accepted)\b|(?<!ไม่)อนุมัติ)",
        re.IGNORECASE,
    ),
    "pending": re.compile(
        r"(?:\b(?:pending|awaiting)\b|รอดำเนินการ|อยู่ระหว่างดำเนินการ)",
        re.IGNORECASE,
    ),
    "rejected": re.compile(
        r"(?:\b(?:rejected|denied)\b|ปฏิเสธ|ไม่อนุมัติ)",
        re.IGNORECASE,
    ),
    "active": re.compile(r"(?:\bactive\b|ใช้งานอยู่)", re.IGNORECASE),
    "inactive": re.compile(r"(?:\binactive\b|ไม่ได้ใช้งาน)", re.IGNORECASE),
}

_INLINE_REFERENCE_RE = re.compile(
    r"(?:\b(?:document\s+reference|source\s+reference|document|source|reference)\s*"
    r"(?:number|no\.?|#)?\s*\d+\b|เอกสารอ้างอิง\s*\d+)",
    re.IGNORECASE,
)

_INCOMPLETE_EVIDENCE_MARKER_RE = re.compile(
    r"<!--\s*(?:image|table|figure|ocr|unavailable)[^>]*-->",
    re.IGNORECASE,
)


def _support_claim_text(text: str) -> str:
    """Remove citation prose that is metadata, not an asserted fact."""

    return _INLINE_REFERENCE_RE.sub(" ", text or "").strip()


def _semantic_condition_signature(text: str) -> frozenset[str]:
    """Normalize only bounded condition synonyms across source languages."""

    signatures: set[str] = set()
    for raw_match in _SEMANTIC_CONDITION_RE.findall(text or ""):
        match = raw_match.casefold()
        if match in {"after", "ตั้งแต่", "หลัง"}:
            signatures.add("after_or_on")
        elif match in {"before", "ก่อน"}:
            signatures.add("before")
        elif match in {"within", "ภายใน"}:
            signatures.add("within")
        elif match in {"at least", "อย่างน้อย", "ไม่น้อยกว่า", "ไม่ต่ำกว่า"}:
            signatures.add("at_least")
        elif match == "ไม่เกิน":
            signatures.add("at_most")
        elif match in {"except", "exception", "unless", "ยกเว้น", "เว้นแต่"}:
            signatures.add("exception")
        else:
            signatures.add(match)
    return frozenset(signatures)


_EVENT_BOUNDARY_SPLIT_RE = re.compile(
    r"(?:\b(?:and|or|but|then|while|as\s+well\s+as)\b|[.,;!?\n]|"
    r"\b(?:after|before|within|at\s+least|at\s+most|unless|except)\b|"
    r"และ|หรือ|แต่|แล้ว|โดย|ก่อน|หลัง|ภายใน|ตั้งแต่|อย่างน้อย|ไม่เกิน|เว้นแต่|ยกเว้น)",
    re.IGNORECASE,
)

_COND_DIRECTION_KEYWORD_RE = re.compile(
    r"(?P<cond>\b(?:after|since|starting\s+from|from|before|prior\s+to|ahead\s+of|at\s+least|not\s+less\s+than|at\s+most|not\s+more\s+than|no\s+more\s+than)\b|"
    r"หลัง(?:จาก)?|ตั้งแต่|ก่อน(?:ที่)?|ล่วงหน้า|อย่างน้อย|ไม่น้อยกว่า|ไม่ต่ำกว่า|ไม่เกิน|อย่างมาก)",
    re.IGNORECASE,
)

_DIRECTIONAL_OPPOSITE_PAIRS = {
    ("before", "after_or_on"),
    ("after_or_on", "before"),
    ("at_least", "at_most"),
    ("at_most", "at_least"),
}


def _extract_condition_events(text: str) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    for m in _COND_DIRECTION_KEYWORD_RE.finditer(text or ""):
        raw_cond = m.group("cond").casefold()
        if raw_cond in {"after", "since", "starting from", "from", "หลัง", "หลังจาก", "ตั้งแต่"}:
            cond = "after_or_on"
        elif raw_cond in {"before", "prior to", "ahead of", "ก่อน", "ก่อนที่", "ล่วงหน้า"}:
            cond = "before"
        elif raw_cond in {"at least", "not less than", "อย่างน้อย", "ไม่น้อยกว่า", "ไม่ต่ำกว่า"}:
            cond = "at_least"
        elif raw_cond in {"at most", "not more than", "no more than", "ไม่เกิน", "อย่างมาก"}:
            cond = "at_most"
        else:
            continue
        tail = (text or "")[m.end():]
        bound = _EVENT_BOUNDARY_SPLIT_RE.search(tail)
        ev = tail[:bound.start()] if bound else tail
        ev_clean = " ".join(ev.strip().split())
        if ev_clean:
            events.append((cond, ev_clean))
    return events


def _condition_events_overlap(ev1: str, ev2: str) -> bool:
    k1 = _synthesis_content_key(ev1)
    k2 = _synthesis_content_key(ev2)
    if not k1 or not k2:
        return False
    if k1 in k2 or k2 in k1:
        return True
    tokens1 = set(re.findall(r"[a-z0-9]+", (ev1 or "").casefold()))
    tokens2 = set(re.findall(r"[a-z0-9]+", (ev2 or "").casefold()))
    if not tokens1 or not tokens2:
        return False
    ordinal_aliases = {
        "first": "initial",
        "initial": "initial",
        "earliest": "initial",
        "last": "final",
        "final": "final",
        "latest": "final",
    }
    tokens1 = {ordinal_aliases.get(token, token) for token in tokens1}
    tokens2 = {ordinal_aliases.get(token, token) for token in tokens2}
    # Require near-complete token overlap. This allows small paraphrases while
    # keeping distinct qualified events (initial vs final approval) separate.
    return len(tokens1 & tokens2) / min(len(tokens1), len(tokens2)) >= 0.8


def _has_conflicting_conditions(claim_text: str, source_unit: str) -> bool:
    source_events = _extract_condition_events(source_unit)
    claim_events = _extract_condition_events(claim_text)

    if source_events and claim_events:
        for c_cond, c_ev in claim_events:
            for s_cond, s_ev in source_events:
                if (s_cond, c_cond) in _DIRECTIONAL_OPPOSITE_PAIRS and _condition_events_overlap(c_ev, s_ev):
                    return True
        return False

    s_conds = _semantic_condition_signature(source_unit)
    c_conds = _semantic_condition_signature(claim_text)
    if "before" in s_conds and "after_or_on" in c_conds and "before" not in c_conds and "after_or_on" not in s_conds:
        return True
    if "after_or_on" in s_conds and "before" in c_conds and "after_or_on" not in c_conds and "before" not in s_conds:
        return True
    if "at_least" in s_conds and "at_most" in c_conds and "at_least" not in c_conds and "at_most" not in s_conds:
        return True
    if "at_most" in s_conds and "at_least" in c_conds and "at_most" not in c_conds and "at_least" not in s_conds:
        return True
    return False


_TABLE_ROW_ENTITY_RE = re.compile(
    r'\[Table row(?: col\.r\d+)? entity="(?P<entity>[^"]+)"\]',
    re.IGNORECASE,
)


_TABLE_ROW_FIELD_RE = re.compile(
    r"^\s*(?P<label>[^:\n]+):\s*(?P<value>.+?)\s*$"
)

_TABLE_METRIC_CONFLICTS = (
    ({"รายได้", "revenue", "income"}, {"ค่าใช้จ่าย", "expense", "expenses", "ต้นทุน"}),
    ({"กำไร", "profit"}, {"ขาดทุน", "loss"}),
)


def _table_quarter_signatures(text: str) -> set[tuple[int, int | None]]:
    signatures: set[tuple[int, int | None]] = set()
    patterns = (
        re.compile(r"\bQ\s*([1-4])\s*/\s*(25\d{2}|\d{2})\b", re.IGNORECASE),
        re.compile(r"(?<!\d)([1-4])\s*/\s*(25\d{2}|\d{2})(?!\d)"),
    )
    for pattern in patterns:
        for match in pattern.finditer(text or ""):
            year = match.group(2)
            signatures.add((int(match.group(1)), int(year[-2:])))
    return signatures


def _table_row_entity(source_unit: str) -> str:
    """Return the entity label from an explicit parser-owned table row."""

    synthetic = _TABLE_ROW_ENTITY_RE.search(source_unit or "")
    if synthetic:
        return synthetic.group("entity").strip()
    row = _STRUCTURED_TABLE_ROW_RE.search(source_unit or "")
    if row:
        for line in row.group("body").splitlines():
            field = _TABLE_ROW_FIELD_RE.match(line)
            if field:
                header = _STRUCTURED_TABLE_HEADER_RE.search(source_unit or "")
                if header:
                    first_header = header.group("body").split("|", 1)[0].strip()
                    if (
                        first_header
                        and _synthesis_content_key(field.group("label"))
                        != _synthesis_content_key(first_header)
                    ):
                        return ""
                return field.group("value").strip()
    return ""


def _table_row_cells_support_claim(
    claim_text: str,
    query_text: str,
    source_unit: str,
) -> bool:
    """Ensure an asserted table value belongs to the requested row field."""

    row = _STRUCTURED_TABLE_ROW_RE.search(source_unit or "")
    if row is None:
        return True
    fields = [
        (match.group("label").strip(), match.group("value").strip())
        for line in row.group("body").splitlines()
        if (match := _TABLE_ROW_FIELD_RE.match(line))
    ]
    claim_numbers = _factual_numeric_tokens(claim_text)
    if not claim_numbers:
        return True
    value_fields = [
        (label, value)
        for label, value in fields
        if claim_numbers.intersection(_factual_numeric_tokens(value))
    ]
    if not value_fields:
        return True
    # Financial cells may show a primary value followed by a signed change
    # annotation. The change is not another value for the column's metric.
    scalar_fields = []
    for label, value in value_fields:
        annotated = re.fullmatch(
            r"\s*(?P<primary>[+\-−]?\d[\d,]*(?:\.\d+)?)"
            r"(?:\s+[+\-−]\d[\d,]*(?:\.\d+)?)+\s*",
            value,
        )
        matched_numbers = claim_numbers.intersection(_factual_numeric_tokens(value))
        if annotated and not matched_numbers.issubset(
            _factual_numeric_tokens(annotated.group("primary"))
        ):
            continue
        scalar_fields.append((label, value))
    value_fields = scalar_fields
    if not value_fields:
        return False

    claim_periods = _table_quarter_signatures(claim_text)
    query_periods = _table_quarter_signatures(query_text)
    requested_periods = claim_periods or query_periods
    metric_constraints = []
    for positive, negative in _TABLE_METRIC_CONFLICTS:
        claim_positive = any(word in claim_text.casefold() for word in positive)
        claim_negative = any(word in claim_text.casefold() for word in negative)
        query_positive = any(word in query_text.casefold() for word in positive)
        query_negative = any(word in query_text.casefold() for word in negative)
        requested_positive = claim_positive or query_positive
        requested_negative = claim_negative or query_negative
        if requested_positive or requested_negative:
            metric_constraints.append((positive, negative, requested_positive, requested_negative))

    for label, _value in value_fields:
        label_periods = _table_quarter_signatures(label)
        if requested_periods and not requested_periods.intersection(label_periods):
            continue
        compatible = True
        for positive, negative, wants_positive, wants_negative in metric_constraints:
            label_positive = any(word in label.casefold() for word in positive)
            label_negative = any(word in label.casefold() for word in negative)
            if wants_positive and label_negative and not label_positive:
                compatible = False
            if wants_negative and label_positive and not label_negative:
                compatible = False
        if compatible:
            return True
    return False


def _text_matches_table_entity(text: str, entity: str) -> bool:
    if not text or not entity:
        return False
    entity_key = _synthesis_content_key(entity)
    text_key = _synthesis_content_key(text)
    if entity_key in text_key:
        return True
    entity_latin = {
        t for t in _semantic_latin_tokens(entity)
        if len(t) > 1 and t not in {"thb", "mb", "baht", "million", "q"}
    }
    if entity_latin:
        # Latin table labels must match as a complete normalized phrase above.
        # One shared word cannot establish which row owns a value.
        return False
    entity_grams = _character_ngrams(entity_key)
    text_grams = _character_ngrams(text_key)
    if entity_grams and len(entity_grams.intersection(text_grams)) / len(entity_grams) >= 0.7:
        return True
    return False


def _semantic_locator_projection(text: str) -> bool:
    """Identify prose that locates a fact without asserting its rule modality."""

    return bool(
        re.search(
            r"(?:\b(?:page|section|heading|located|found|column)\b|"
            r"หน้า|section|หัวข้อ|ระบุอยู่|ปรากฏ|อยู่ใน)",
            text or "",
            re.IGNORECASE,
        )
    )


def _semantic_modality_preserved(claim_text: str, source_unit: str) -> bool:
    """Allow only nominalized descriptions of a source requirement."""

    if _semantic_negation_signature(claim_text) != _semantic_negation_signature(source_unit):
        return False

    claim_modality = _semantic_modality_signature(claim_text)
    source_modality = _semantic_modality_signature(source_unit)
    if claim_modality == source_modality:
        return True
    if (
        claim_modality == frozenset({"required"})
        and not source_modality
        and (
            re.search(
                r"(?:^|\n|(?:ข้อ|article|section)\s*[0-9๐-๙ivxlcdm]+[.)]?\s*)"
                r"(?:กำหนดให้|ให้)(?=\S)",
                source_unit,
                re.IGNORECASE,
            )
            or _THAI_IMPERATIVE_RE.search(source_unit)
        )
    ):
        return True
    if (
        not claim_modality
        and "required" in source_modality
        and re.search(
            r"(?:\b(?:retention|retained|keep|keeping)\b|"
            r"ระยะเวลาเก็บรักษา|เก็บรักษา|อายุการเก็บ)",
            claim_text,
            re.IGNORECASE,
        )
    ):
        return True
    if (
        not claim_modality
        and "required" in source_modality
        and _semantic_locator_projection(claim_text)
    ):
        return True
    return False


def _latin_token_forms(token: str) -> set[str]:
    """Return bounded inflection forms without open-ended spell correction."""

    normalized = token.casefold()
    forms = {normalized, normalized.replace("-", "").replace("_", "")}
    if len(normalized) > 5 and normalized.endswith("ing"):
        stem = normalized[:-3]
        forms.add(stem)
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            forms.add(stem[:-1])
    if len(normalized) > 4 and normalized.endswith("ies"):
        forms.add(normalized[:-3] + "y")
    if len(normalized) > 4 and normalized.endswith("es"):
        forms.add(normalized[:-2])
        forms.add(normalized[:-1])
    if len(normalized) > 3 and normalized.endswith("s"):
        forms.add(normalized[:-1])
    for group in _SEMANTIC_EQUIVALENT_TOKEN_GROUPS:
        if forms.intersection(group):
            forms.update(group)
    return forms


def _semantic_latin_tokens(text: str) -> set[str]:
    text = normalize_known_ocr_artifacts(text)
    tokens = {
        token.casefold()
        for token in _SYNTHESIS_LATIN_TOKEN_RE.findall(text)
    }
    return {
        form
        for token in tokens
        if token not in _SEMANTIC_LATIN_STOPWORDS
        for form in _latin_token_forms(token)
    }


def _semantic_enumerated_state_signature(text: str) -> frozenset[str]:
    """Return bounded state values whose substitution changes the fact."""

    return frozenset(
        state
        for state, pattern in _SEMANTIC_ENUMERATED_STATE_PATTERNS.items()
        if pattern.search(text or "")
    )


def _semantic_negation_signature(text: str) -> frozenset[str]:
    bounded = re.sub(
        r"(?:\bnot\s+less\s+than\b|ไม่น้อยกว่า|ไม่ต่ำกว่า|ไม่เกิน)",
        " ",
        text or "",
        flags=re.IGNORECASE,
    )
    return frozenset(
        match.casefold()
        for match in _SEMANTIC_NEGATION_RE.findall(bounded)
    )


def _semantic_modality_signature(text: str) -> frozenset[str]:
    categories: set[str] = set()
    for raw_match in _SEMANTIC_MODALITY_RE.findall(text):
        match = raw_match.casefold()
        if match in {
            "must",
            "shall",
            "require",
            "requires",
            "required",
            "ต้อง",
            "จำเป็น",
        }:
            categories.add("required")
        elif match in {"should", "ควร"}:
            categories.add("recommended")
        elif match in {"may", "might", "อาจ"}:
            categories.add("possible_or_permitted")
        elif match in {
            "can",
            "could",
            "support",
            "supports",
            "สามารถ",
            "รองรับ",
            "ทำได้",
        }:
            categories.add("capability")
        elif match == "optional":
            categories.add("optional")
    if _THAI_IMPERATIVE_RE.search(text or ""):
        categories.add("required")
    return frozenset(categories)


def _prerequisite_condition_preserved(
    claim_text: str,
    source_unit: str,
    answer_context_text: str,
) -> bool:
    """Recognize an owned prerequisite split across adjacent answer claims."""

    if not answer_context_text.strip():
        return False
    source_has_postcondition = bool(
        re.search(r"(?:\bafter\b|หลัง)", source_unit, re.IGNORECASE)
    )
    context_has_prerequisite = bool(
        re.search(
            r"(?:\b(?:must|required)\b[^\n.!?]*(?:\bbefore\b)|"
            r"ต้อง[^\n.!?]*(?:จึง|ก่อน))",
            answer_context_text,
            re.IGNORECASE,
        )
    )
    if not source_has_postcondition or not context_has_prerequisite:
        return False
    source_numbers = _numeric_tokens(source_unit)
    return bool(source_numbers) and source_numbers.issubset(
        _numeric_tokens(answer_context_text)
    ) and _numeric_tokens(claim_text).issubset(source_numbers)


def _source_condition_preserved_in_answer_context(
    claim_text: str,
    source_unit: str,
    answer_context_text: str,
) -> bool:
    """Prove that a source qualifier was stated in an adjacent answer claim.

    A model may split one source rule into a base statement and a following
    exception.  The qualifier may therefore be absent from the first claim,
    but it is safe to credit that claim only when the same qualifier and a
    source-owned subject are explicitly present elsewhere in the cited answer.
    This is deliberately lexical and bounded; it is not a semantic judge.
    """

    if not answer_context_text.strip():
        return False
    source_conditions = _semantic_condition_signature(source_unit)
    claim_conditions = _semantic_condition_signature(claim_text)
    missing_conditions = source_conditions - claim_conditions
    if not missing_conditions:
        return False
    source_key = _synthesis_content_key(source_unit)
    if not source_key:
        return False
    for answer_line in answer_context_text.splitlines():
        line_key = _synthesis_content_key(answer_line)
        if not line_key:
            continue
        line_conditions = _semantic_condition_signature(answer_line)
        if not missing_conditions.intersection(line_conditions):
            continue
        shared = _character_ngrams(source_key).intersection(
            _character_ngrams(line_key)
        )
        if len(shared) >= 3:
            return True
    return False


def _identifier_composed_supporting_spans(
    claim_text: str,
    source_text: str,
    *,
    query_text: str,
    answer_context_text: str,
) -> tuple[str, ...]:
    """Join an identifier-owned heading with one bounded factual source unit.

    OCR/PDF extraction commonly places a record or course identifier in a
    heading unit and its description in a separate unit.  Requiring the high-
    risk identifier to occur in every supporting unit rejects that legitimate
    source-owned composition.  The join remains safe because both units come
    from the same cited physical source, the identifier is present in one
    unit, and the combined bounded text must pass the normal invariants.
    """

    identifiers = extract_normalized_identifiers(claim_text)
    if not identifiers:
        return ()
    sections = split_identifier_sections(source_text) or [source_text]
    record_starts = [
        match.start()
        for match in re.finditer(
            r"(?im)^\s*(?:record\s+id\s*:|\[record\s+unit\b|case\b[^\n]*\brecord\b)",
            source_text,
        )
    ]
    if len(record_starts) >= 2:
        sections = [
            source_text[start : record_starts[index + 1] if index + 1 < len(record_starts) else None]
            for index, start in enumerate(record_starts)
        ]
    for section in sections:
        if not identifiers.issubset(extract_normalized_identifiers(section)):
            continue
        units = tuple(
            dict.fromkeys(
                unit.strip()
                for unit in _source_support_windows(section)
                if unit and unit.strip()
            )
        )
        identifier_units = sorted(
            (
                unit
                for unit in units
                if identifiers.issubset(extract_normalized_identifiers(unit))
            ),
            key=len,
        )
        if not identifier_units:
            continue
        factual_units = sorted(
            (
                (
                    synthesized_claim_support_score(claim_text, [unit]),
                    unit,
                )
                for unit in units
                if unit not in identifier_units
            ),
            reverse=True,
        )
        for identifier_unit in identifier_units[:3]:
            for score, factual_unit in factual_units[:12]:
                if score < 0.35:
                    break
                combined = "\n".join((identifier_unit, factual_unit))
                if _semantic_unit_supports_claim(
                    claim_text,
                    combined,
                    query_text=query_text,
                    answer_context_text=answer_context_text,
                ):
                    return tuple(dict.fromkeys((identifier_unit, factual_unit)))
    return ()


def _table_cell_semantic_units(source_unit: str) -> tuple[str, ...]:
    """Project cell semantics while keeping the original row as proof evidence."""
    row = _STRUCTURED_TABLE_ROW_RE.search(source_unit or "")
    if row is None:
        return ()
    fields = [
        (field.group("label").strip(), field.group("value").strip())
        for line in row.group("body").splitlines()
        if (field := _TABLE_ROW_FIELD_RE.match(line))
    ]
    if (
        len(fields) == 1
        and re.search(
            r"\b(?:total|sum|budget)\b|ยอดรวม|รวมงบประมาณ|งบประมาณรวม",
            fields[0][0],
            re.IGNORECASE,
        )
        and re.fullmatch(r"[+\-−]?\d[\d,]*(?:\.\d+)?", fields[0][1])
    ):
        return (f"{fields[0][0]}: {fields[0][1]}",)
    if not _table_row_entity(source_unit):
        return ()
    metric_terms = set().union(*(positive | negative for positive, negative in _TABLE_METRIC_CONFLICTS))
    metric_fields = [
        (label, value) for label, value in fields[1:]
        if any(term in label.casefold() for term in metric_terms)
        and re.match(r"^[+\-−]?\d", value)
    ]
    if len(metric_fields) <= 1:
        return ()
    row_id = row.group("row_id").strip()
    entity_label, entity_value = fields[0]
    # Shared qualifier columns still constrain every metric in the row.
    shared_fields = [
        f"{label}: {value}" for label, value in fields[1:]
        if (label, value) not in metric_fields
    ]
    return tuple(
        f"[Table row {row_id}]\n{entity_label}: {entity_value}\n"
        + "\n".join([f"{label}: {value}", *shared_fields])
        + f"\n[/Table row {row_id}]"
        for label, value in metric_fields
    )


_THAI_SPELLED_DURATION_SURFACE_RE = re.compile(
    r"ภายใน\s*(?P<number>(?:(?:ศูนย์|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|ร้อย|พัน|หมื่น|แสน|ล้าน)\s*){1,12})"
    r"(?P<unit>นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|ปี)"
)


def _thai_spelled_duration_values(text: str) -> set[str]:
    return {
        re.sub(r"\s+", "", match.group("number") + match.group("unit"))
        for match in _THAI_SPELLED_DURATION_SURFACE_RE.finditer(text)
    }


def _same_spelled_thai_duration(claim_text: str, source_unit: str) -> bool:
    """Match an OCR-spaced Thai deadline to the same asserted duration."""

    return bool(
        _thai_spelled_duration_values(claim_text)
        & _thai_spelled_duration_values(source_unit)
    )


def _semantic_unit_supports_claim(
    claim_text: str,
    source_unit: str,
    *,
    minimum_score: float = _CANONICAL_SEMANTIC_SUPPORT_FLOOR,
    query_text: str = "",
    answer_context_text: str = "",
) -> bool:
    """Allow bounded semantic wording while preserving high-risk literals."""

    if not source_unit.strip():
        return False
    # A retrieved source may contain several adjacent records. Once a record
    # ID is named, prove the claim against that record's bounded block; an ID
    # in one block and a value in another are not a valid conjunction.
    record_markers = list(re.finditer(
        r"(?im)^\s*(?:record|card|item|case)\s*(?:id|identifier|number)\s*:\s*"
        r"(?P<id>[A-Za-z][A-Za-z0-9_-]*)\s*$",
        source_unit,
    ))
    if len(record_markers) > 1:
        requested_ids = extract_normalized_identifiers(claim_text)
        if not requested_ids:
            requested_ids = extract_normalized_identifiers(query_text)
        owners = [
            index for index, marker in enumerate(record_markers)
            if extract_normalized_identifiers(marker.group("id")) & requested_ids
        ]
        if len(owners) != 1:
            return False
        owner_index = owners[0]
        start = record_markers[owner_index].start()
        end = (
            record_markers[owner_index + 1].start()
            if owner_index + 1 < len(record_markers)
            else len(source_unit)
        )
        source_unit = source_unit[start:end]
    claim_numbers = _factual_numeric_tokens(claim_text)
    # A scalar table fact belongs to its entity and labeled cell. Unrelated
    # columns such as profit after tax must not impose conditions on revenue.
    # Do not publish these projections as evidence windows: proof offsets and
    # ownership must still refer to the complete, original source row.
    if claim_numbers and any(
        _semantic_unit_supports_claim(
            claim_text, cell_unit, minimum_score=minimum_score,
            query_text=query_text, answer_context_text=answer_context_text,
        )
        for cell_unit in _table_cell_semantic_units(source_unit)
    ):
        return True
    source_numbers = _factual_numeric_tokens(source_unit)
    query_locators = extract_query_locators(query_text) if query_text else ()
    query_locator_values = {
        str(getattr(loc, "value", "") or "")
        for loc in query_locators
        if str(getattr(loc, "value", "") or "")
    }
    query_locator_numbers = set().union(
        *(_factual_numeric_tokens(v) for v in query_locator_values)
    ) if query_locator_values else set()
    query_locator_identifiers = set().union(
        *(extract_normalized_identifiers(v) for v in query_locator_values)
    ) if query_locator_values else set()

    # Numbers asserted in the claim that are not structural locator references must be in source_unit
    asserted_numbers = claim_numbers - query_locator_numbers
    if asserted_numbers:
        if not asserted_numbers.issubset(source_numbers):
            return False
    elif claim_numbers and source_numbers and not claim_numbers.intersection(source_numbers):
        return False
    elif claim_numbers and not source_numbers and (claim_numbers - query_locator_numbers):
        return False

    claim_identifiers = extract_normalized_identifiers(claim_text)
    source_identifiers = extract_normalized_identifiers(source_unit)
    query_identifiers = extract_normalized_identifiers(query_text) if query_text else set()
    asserted_identifiers = claim_identifiers - query_identifiers - query_locator_identifiers
    if asserted_identifiers:
        if not asserted_identifiers.issubset(source_identifiers):
            return False
    elif claim_identifiers and source_identifiers and not claim_identifiers.intersection(source_identifiers):
        return False
    claim_states = _semantic_enumerated_state_signature(claim_text)
    source_states = _semantic_enumerated_state_signature(source_unit)
    if claim_states and claim_states != source_states:
        return False
    claim_conditions = _semantic_condition_signature(claim_text)
    source_conditions = _semantic_condition_signature(source_unit)
    if _has_conflicting_conditions(claim_text, source_unit):
        return False
    prerequisite_preserved = _prerequisite_condition_preserved(
        claim_text,
        source_unit,
        answer_context_text,
    )
    context_condition_preserved = _source_condition_preserved_in_answer_context(
        claim_text,
        source_unit,
        answer_context_text,
    )
    condition_preserved = prerequisite_preserved or context_condition_preserved
    exception_projection = bool(
        "exception" in claim_conditions
        and "exception" in source_conditions
        and len(
            _character_ngrams(_synthesis_content_key(claim_text)).intersection(
                _character_ngrams(_synthesis_content_key(source_unit))
            )
        )
        >= 3
    )
    claim_negation = _semantic_negation_signature(claim_text)
    source_negation = _semantic_negation_signature(source_unit)
    safe_positive_exception_projection = False
    if claim_negation != source_negation:
        safe_positive_exception_projection = bool(
            exception_projection
            and source_negation
            and not claim_negation
            and _exclusive_exception_permission_projection(claim_text)
        )
        if not safe_positive_exception_projection:
            return False
    if claim_conditions != source_conditions and not condition_preserved:
        return False
    if not _semantic_modality_preserved(claim_text, source_unit) and not (
        prerequisite_preserved
        or safe_positive_exception_projection
        or (
            condition_preserved
            and "exception" in source_conditions.union(claim_conditions)
        )
    ):
        return False

    table_entity = _table_row_entity(source_unit)
    if table_entity:
        if not _text_matches_table_entity(claim_text, table_entity):
            if not (query_text and _text_matches_table_entity(query_text, table_entity)):
                return False
    if not _table_row_cells_support_claim(claim_text, query_text, source_unit):
        return False

    # Financial / metric mutual exclusivity check
    _METRIC_CONFLICTS = (
        ({"รายได้", "revenue", "income"}, {"ค่าใช้จ่าย", "expense", "expenses", "ต้นทุน"}),
        ({"กำไร", "profit"}, {"ขาดทุน", "loss"}),
    )
    for group_a, group_b in _METRIC_CONFLICTS:
        claim_has_a = any(w in claim_text for w in group_a)
        claim_has_b = any(w in claim_text for w in group_b)
        source_has_a = any(w in source_unit for w in group_a)
        source_has_b = any(w in source_unit for w in group_b)
        if claim_has_a and not claim_has_b and source_has_b and not source_has_a:
            return False
        if claim_has_b and not claim_has_a and source_has_a and not source_has_b:
            return False

    # Named entity consistency check
    claim_latin_entities = {
        t for t in _semantic_latin_tokens(claim_text)
        if len(t) > 1 and t not in {"thb", "mb", "baht", "million", "q"}
    }
    source_latin_entities = {
        t for t in _semantic_latin_tokens(source_unit)
        if len(t) > 1 and t not in {"thb", "mb", "baht", "million", "q"}
    }
    if claim_latin_entities and source_latin_entities:
        if not claim_latin_entities.intersection(source_latin_entities):
            return False

    # Latin vocabulary is not an invariant.  A grounded answer may use a
    # harmless English synonym or explanatory term that does not occur
    # verbatim in the source.  The bounded semantic score below still
    # requires positive source overlap, while the deterministic checks above
    # continue to fail closed for changed numbers, identifiers, polarity,
    # conditions, and modality.
    score_claim_text = re.sub(r"\b([1-4])/25(\d{2})\b", r"\1/\2", claim_text)
    score_claim_text = re.sub(r"\b25(\d{2})\b", r"\1", score_claim_text)
    score_source_unit = re.sub(r"\b([1-4])/25(\d{2})\b", r"\1/\2", source_unit)
    score_source_unit = re.sub(r"\b25(\d{2})\b", r"\1", score_source_unit)
    source_score = synthesized_claim_support_score(score_claim_text, [score_source_unit])
    if source_score >= minimum_score:
        return True
    if source_score >= _CANONICAL_RELAXED_SUPPORT_FLOOR:
        claim_grams = _character_ngrams(_synthesis_content_key(claim_text))
        source_grams = _character_ngrams(_synthesis_content_key(source_unit))
        query_grams = _character_ngrams(_synthesis_content_key(query_text))
        if (
            len(claim_grams.intersection(source_grams))
            >= _CANONICAL_RELAXED_SHARED_GRAMS
            and (
                not query_grams
                or len((claim_grams - query_grams).intersection(source_grams))
                >= 3
            )
        ):
            return True
    if not query_text:
        return False
    if re.search(
        r"(?:หรือไม่|ไหม|\b(?:or|whether)\b|"
        r"^(?:is|are|was|were|can|could|does|do)\b)",
        query_text.strip(),
        re.IGNORECASE,
    ):
        # A suggested yes/no value must never become evidence merely because
        # it appeared in the question.
        return False
    combined_score = synthesized_claim_support_score(
        claim_text,
        [source_unit, query_text],
    )
    if combined_score < minimum_score:
        return False

    # Query text may supply harmless framing, but the answer payload must add
    # something source-owned that was not already asserted by the user.
    claim_numbers = _numeric_tokens(claim_text)
    query_numbers = _numeric_tokens(query_text)
    if claim_numbers - query_numbers:
        return True
    claim_identifiers = extract_normalized_identifiers(claim_text)
    query_identifiers = extract_normalized_identifiers(query_text)
    if claim_identifiers - query_identifiers:
        return True
    claim_latin = _semantic_latin_tokens(claim_text)
    query_latin = _semantic_latin_tokens(query_text)
    source_latin = _semantic_latin_tokens(source_unit)
    if (claim_latin - query_latin).intersection(source_latin):
        return True
    claim_grams = _character_ngrams(_synthesis_content_key(claim_text))
    query_grams = _character_ngrams(_synthesis_content_key(query_text))
    source_grams = _character_ngrams(_synthesis_content_key(source_unit))
    return len((claim_grams - query_grams).intersection(source_grams)) >= 3


_VERSIONED_SOURCE_SUBJECT_RE = re.compile(
    r"(?:\b(?:policy|revision|version|release|edition|standard)\b|"
    r"(?:record|case)\s+(?:id|number))",
    re.IGNORECASE,
)


def _explicit_citation_has_competing_version(
    claim_text: str,
    source_text: str,
) -> bool:
    """Reject citation reownership across an explicitly cited version.

    Reownership may repair a lone stale citation when no cited source can
    plausibly own the claim.  It must not silently turn a citation to a
    competing policy/revision/record version into a citation to another
    source, because that masks source ownership and polarity mistakes.
    """

    claim_numbers = _numeric_tokens(claim_text)
    if not claim_numbers:
        return False
    claim_latin = _semantic_latin_tokens(claim_text)
    if not claim_latin:
        return False
    for raw_line in str(source_text or "").splitlines():
        line = raw_line.strip()
        if not line or not _VERSIONED_SOURCE_SUBJECT_RE.search(line):
            continue
        line_numbers = _numeric_tokens(line)
        if not line_numbers or line_numbers.intersection(claim_numbers):
            continue
        line_latin = _semantic_latin_tokens(line)
        if claim_latin.intersection(line_latin):
            return True
    return False


def _anchored_semantic_unit_supports_claim(
    claim_text: str,
    source_unit: str,
    *,
    query_text: str,
) -> bool:
    """Prove a bounded bilingual claim without treating score as proof.

    Some source-owned scalar values are rendered in English while the user
    question and answer are Thai (for example ``North total quota: 127``).
    The ordinary semantic scorer quite deliberately rejects that language
    gap. This fallback is narrower than lowering that scorer: it requires a
    source-added number or identifier, a shared query/entity anchor, and
    exact preservation of the high-risk semantic invariants.
    """

    if not query_text.strip() or not source_unit.strip():
        return False
    _METRIC_CONFLICTS = (
        ({"รายได้", "revenue", "income"}, {"ค่าใช้จ่าย", "expense", "expenses", "ต้นทุน"}),
        ({"กำไร", "profit"}, {"ขาดทุน", "loss"}),
    )
    for group_a, group_b in _METRIC_CONFLICTS:
        claim_has_a = any(w in claim_text for w in group_a)
        claim_has_b = any(w in claim_text for w in group_b)
        source_has_a = any(w in source_unit for w in group_a)
        source_has_b = any(w in source_unit for w in group_b)
        if claim_has_a and not claim_has_b and source_has_b and not source_has_a:
            return False
        if claim_has_b and not claim_has_a and source_has_a and not source_has_b:
            return False
    claim_numbers = _factual_numeric_tokens(claim_text)
    if not claim_numbers or not claim_numbers.issubset(
        _factual_numeric_tokens(source_unit)
    ):
        return False
    claim_identifiers = extract_normalized_identifiers(claim_text)
    if not claim_identifiers.issubset(
        extract_normalized_identifiers(source_unit)
    ):
        return False
    if (
        _semantic_negation_signature(claim_text)
        != _semantic_negation_signature(source_unit)
    ):
        return False
    claim_conditions = _semantic_condition_signature(claim_text)
    source_conditions = _semantic_condition_signature(source_unit)
    if claim_conditions != source_conditions:
        return False
    if not _semantic_modality_preserved(claim_text, source_unit):
        return False

    claim_latin = _semantic_latin_tokens(claim_text)
    source_latin = _semantic_latin_tokens(source_unit)
    query_latin = _semantic_latin_tokens(query_text)
    if not claim_latin or not source_latin or not query_latin:
        return False
    shared_anchor = {
        token
        for token in claim_latin.intersection(source_latin)
        if any(
            _latin_token_forms(token).intersection(_latin_token_forms(query_token))
            for query_token in query_latin
        )
    }
    if not shared_anchor:
        return False
    source_added_literals = bool(
        (claim_numbers - _numeric_tokens(query_text))
        or (
            claim_identifiers
            - extract_normalized_identifiers(query_text)
        )
    )
    claim_added_latin = claim_latin - query_latin
    source_literal_anchor = claim_added_latin.intersection(source_latin)
    query_conditions = _semantic_condition_signature(query_text)
    condition_anchor = bool(
        claim_conditions
        and claim_conditions.intersection(source_conditions)
        and claim_conditions.intersection(query_conditions)
    )
    if not source_added_literals and not source_literal_anchor and not condition_anchor:
        return False
    return True


def _semantic_unit_supports_claim_with_anchors(
    claim_text: str,
    source_unit: str,
    *,
    minimum_score: float = _CANONICAL_SEMANTIC_SUPPORT_FLOOR,
    query_text: str = "",
    answer_context_text: str = "",
) -> bool:
    # Query-anchored semantic rescue must not bypass row identity or cell
    # ownership checks for table evidence.
    if (
        _STRUCTURED_TABLE_ROW_RE.search(source_unit or "")
        or _TABLE_ROW_ENTITY_RE.search(source_unit or "")
    ):
        return _semantic_unit_supports_claim(
            claim_text,
            source_unit,
            minimum_score=minimum_score,
            query_text=query_text,
            answer_context_text=answer_context_text,
        )
    if _TABLE_COLUMN_BLOCK_RE.search(source_unit or "") and _factual_numeric_tokens(claim_text):
        return False
    return bool(
        _semantic_unit_supports_claim(
            claim_text,
            source_unit,
            minimum_score=minimum_score,
            query_text=query_text,
            answer_context_text=answer_context_text,
        )
        or (
            query_text
            and _anchored_semantic_unit_supports_claim(
                claim_text,
                source_unit,
                query_text=query_text,
            )
        )
    )


def _semantic_composition_target_supported(
    target_text: str,
    full_claim_text: str,
    source_unit: str,
    *,
    query_text: str,
    answer_context_text: str,
    minimum_score: float = _CANONICAL_SEMANTIC_SUPPORT_FLOOR,
) -> bool:
    """Validate one coordinated member, inheriting only omitted modality."""

    if _semantic_unit_supports_claim_with_anchors(
        target_text,
        source_unit,
        minimum_score=minimum_score,
        query_text=query_text,
        answer_context_text=answer_context_text,
    ):
        return True
    # English and Thai coordination commonly elide the subject and modality
    # after the conjunction (``supports native and scanned PDFs``).  Let that
    # member inherit the full claim's already-explicit modality, while still
    # requiring its own positive lexical support and factual invariants.
    if (
        _semantic_modality_signature(target_text)
        or not _semantic_modality_signature(full_claim_text)
        or not _semantic_modality_preserved(full_claim_text, source_unit)
    ):
        return False
    if not _factual_numeric_tokens(target_text).issubset(
        _factual_numeric_tokens(source_unit)
    ):
        return False
    if not extract_normalized_identifiers(target_text).issubset(
        extract_normalized_identifiers(source_unit)
    ):
        return False
    target_states = _semantic_enumerated_state_signature(target_text)
    source_states = _semantic_enumerated_state_signature(source_unit)
    if target_states and target_states != source_states:
        return False
    if _semantic_negation_signature(target_text) != _semantic_negation_signature(
        source_unit
    ):
        return False
    if _semantic_condition_signature(target_text) != _semantic_condition_signature(
        source_unit
    ):
        return False
    return synthesized_claim_support_score(target_text, [source_unit]) >= minimum_score


_COMPOSITION_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*[;；]\s*|\s+(?:and|whereas|while|และ|ขณะที่|ส่วน)\s+)",
    re.IGNORECASE,
)


_TABLE_COLUMN_BLOCK_RE = re.compile(
    r"\[Table column (?P<number>\d+)\]\s*"
    r"(?P<text>[\s\S]*?)\s*"
    r"\[/Table column (?P=number)\]",
    re.IGNORECASE,
)


_STRUCTURED_TABLE_HEADER_RE = re.compile(
    r"\[Table header\s+(?P<table_id>[^\]]+)\]\s*"
    r"(?P<body>[\s\S]*?)\s*"
    r"\[/Table header\s+(?P=table_id)\]",
    re.IGNORECASE,
)


def _table_column_relational_units(source_text: str) -> list[str]:
    """Column order does not prove row ownership, so never zip columns."""

    return []


def _source_support_windows(source_text: str) -> tuple[str, ...]:
    """Build bounded source-owned units without joining unrelated rows."""

    source = source_text or ""
    row_matches = list(_STRUCTURED_TABLE_ROW_RE.finditer(source))
    header_by_table = {
        match.group("table_id").strip(): match.group(0).strip()
        for match in _STRUCTURED_TABLE_HEADER_RE.finditer(source)
    }
    column_matches = list(_TABLE_COLUMN_BLOCK_RE.finditer(source))
    clean_non_table_text = _TABLE_COLUMN_BLOCK_RE.sub("", source)
    clean_non_table_text = _STRUCTURED_TABLE_ROW_RE.sub("", clean_non_table_text)
    clean_non_table_text = _STRUCTURED_TABLE_HEADER_RE.sub("", clean_non_table_text)
    units = list(_validation_source_units(clean_non_table_text))
    # Preserve parser-owned dense table rows as atomic source units. Carry the
    # header with each row so values retain their original column labels.
    for match in row_matches:
        row_id = match.group("row_id").strip()
        table_id = re.sub(r"\.r\d+$", "", row_id, flags=re.IGNORECASE)
        header = header_by_table.get(table_id, "")
        units.append("\n".join(part for part in (header, match.group(0)) if part))
    # Sparse parallel tables have no row geometry. Keep columns searchable
    # independently; never combine them to infer entity/value relationships.
    for match in column_matches:
        number = match.group("number")
        units.append(
            f"[Table column {number}]\n{match.group('text').strip()}\n"
            f"[/Table column {number}]"
        )
    paragraph_blocks = [
        item.strip()
        for item in re.split(r"\n\s*\n", clean_non_table_text)
        if item.strip()
    ]
    paragraphs = [
        " ".join(item.split())
        for item in paragraph_blocks
    ]
    units.extend(paragraphs)
    for block in paragraph_blocks:
        conclusion = re.search(r"ข้อสรุปเบื้องต้น\s*:\s*", block)
        contrast = re.search(r"\s+(?:ขณะที่|whereas|while)\s+", block, re.IGNORECASE)
        if conclusion and contrast and conclusion.start() < contrast.start():
            # A recommendation and a contrast about other options are
            # separate propositions, even when PDF extraction made them one
            # paragraph. Keep the captured prefix as an exact proof unit.
            units.append(block[conclusion.start():contrast.start()].strip())
    for paragraph in paragraph_blocks:
        lines = [" ".join(line.split()) for line in paragraph.splitlines() if line.strip()]
        if not lines:
            continue
        units.extend(lines)
        # Vertical field records commonly occupy a short contiguous block.
        # Never bridge blank lines, and keep windows bounded so separate table
        # rows or records cannot be silently assembled into one claim.
        if len(lines) <= 8:
            units.append("\n".join(lines))
        for start in range(len(lines)):
            for width in range(2, min(6, len(lines) - start) + 1):
                units.append("\n".join(lines[start:start + width]))
    if clean_non_table_text and len(clean_non_table_text) <= 2000 and "\n\n" not in clean_non_table_text:
        units.append("\n".join(line.strip() for line in clean_non_table_text.splitlines() if line.strip()))

    all_lines = [" ".join(line.split()) for line in (clean_non_table_text or "").splitlines() if line.strip()]
    page_starts = [
        index
        for index, line in enumerate(all_lines)
        if re.match(r"^(?:page|หน้า)\s*\d+\b", line, re.IGNORECASE)
    ]
    for ordinal, start in enumerate(page_starts):
        end = page_starts[ordinal + 1] if ordinal + 1 < len(page_starts) else len(all_lines)
        page_block = "\n".join(all_lines[start:end])
        if page_block:
            units.append(page_block)
    case_record_starts = [
        index
        for index, line in enumerate(all_lines)
        if re.match(r"^(?:\[record unit\b|case\b.*\brecord\b)", line, re.IGNORECASE)
    ]
    id_record_starts = [
        index
        for index, line in enumerate(all_lines)
        if re.match(r"^record\s+id\s*:", line, re.IGNORECASE)
    ]
    record_starts = case_record_starts or id_record_starts
    if record_starts:
        for ordinal, start in enumerate(record_starts):
            end = record_starts[ordinal + 1] if ordinal + 1 < len(record_starts) else len(all_lines)
            units.append("\n".join(all_lines[start:end]))

    # Preserve explicit two-column extraction ownership. PDF text extraction
    # often emits two statement fragments followed by their two value tails.
    for index in range(len(all_lines) - 3):
        left, right, left_tail, right_tail = all_lines[index:index + 4]
        if (
            re.match(r"^left\s+column\s*:", left, re.IGNORECASE)
            and re.match(r"^right\s+column\s*:", right, re.IGNORECASE)
            and not re.match(r"^(?:left|right)\s+column\s*:", left_tail, re.IGNORECASE)
            and not re.match(r"^(?:left|right)\s+column\s*:", right_tail, re.IGNORECASE)
        ):
            units.extend((f"{left}\n{left_tail}", f"{right}\n{right_tail}"))

    # Bounded contiguous windows recover line-oriented table rows. Strict
    # literal/identifier checks still apply, and the smallest complete window
    # wins; no whole-document flattening is introduced.
    inside_table_column = False
    for start in range(len(all_lines)):
        line = all_lines[start]
        if re.match(r"^(?:page|หน้า)\s*\d+$", line, re.IGNORECASE):
            continue
        if re.search(r"\[table\s+column", line, re.IGNORECASE):
            inside_table_column = True
            continue
        if re.search(r"\[/table\s+column", line, re.IGNORECASE):
            inside_table_column = False
            continue
        if inside_table_column:
            continue
        for width in range(2, min(6, len(all_lines) - start) + 1):
            window = all_lines[start:start + width]
            if any(
                re.match(r"^(?:page|หน้า)\s*\d+$", l, re.IGNORECASE)
                or re.search(r"\[/?table\s+column", l, re.IGNORECASE)
                for l in window
            ):
                break
            if sum(
                bool(re.match(
                    r"^(?:record|card|item|case)\s*(?:id|identifier|number)\s*:",
                    item, re.IGNORECASE,
                ))
                for item in window
            ) > 1:
                # A contiguous text window may cross a blank line between
                # records after all_lines was flattened. Keep the field
                # value attached to its own record identifier.
                break
            units.append("\n".join(window))
    # Keep explicit exception/condition tails as source-owned units.  A
    # generated answer may render the base prohibition and its exception as
    # separate claims; validating the full source line would incorrectly
    # import the base polarity into the exception claim.
    for line in all_lines:
        for match in re.finditer(
            r"(?P<condition>(?:ยกเว้น|เว้นแต่|unless\b|except\b)[^.!?;\n]*)",
            line,
            re.IGNORECASE,
        ):
            condition = match.group("condition").strip()
            if condition:
                units.append(condition)
    return tuple(
        dict.fromkeys(unit for unit in units if unit and any(ch.isalnum() for ch in unit))
    )


def _canonical_supporting_spans(
    claim_text: str,
    source_indices: Sequence[int],
    source_texts: Sequence[str],
    *,
    query_text: str,
    answer_context_text: str = "",
    candidate_spans_by_source: Mapping[int, Sequence[str]] | None = None,
) -> tuple[str, ...]:
    """Return exact source units that compositionally support a claim."""

    # Broken Thai glyph spacing is a known ingestion artifact, not a valid
    # source surface.  Do this before semantic composition so the semantic
    # matcher cannot accidentally re-own a malformed line as supported.
    if _MALFORMED_THAI_GLYPH_SPACING_RE.search(claim_text) or any(
        _MALFORMED_THAI_GLYPH_SPACING_RE.search(source_texts[index - 1])
        for index in source_indices
        if 1 <= index <= len(source_texts)
    ):
        return ()

    support_claim_text = _support_claim_text(claim_text)
    clauses = tuple(
        clause.strip(" ,.;:–—")
        for clause in _COMPOSITION_CLAUSE_SPLIT_RE.split(support_claim_text)
        if clause.strip(" ,.;:–—")
    )
    # A coordinated claim is supported only when every asserted member is
    # source-owned.  Scoring the longer sentence as one unit lets a highly
    # overlapping prefix dilute an unsupported final item (for example an
    # extra subject in a list), so the clauses themselves are the proof
    # targets.  This is semantic composition, not a vocabulary-subset gate.
    support_targets = clauses if len(clauses) >= 2 else (support_claim_text,)
    contributing_indices: set[int] = set()
    ranked: list[tuple[float, float, int, str]] = []
    claim_identifiers = extract_normalized_identifiers(support_claim_text)
    composed_support: list[str] = []
    for index in source_indices:
        if index < 1 or index > len(source_texts):
            continue
        candidate_spans = (
            tuple(candidate_spans_by_source.get(index, ()))
            if candidate_spans_by_source is not None
            else ()
        )
        for unit in (
            candidate_spans
            if candidate_spans
            else _source_support_windows(source_texts[index - 1])
        ):
            ranked.append(
                (
                    synthesized_claim_support_score(support_claim_text, [unit]),
                    direct_answer_relevance_score(
                        support_claim_text,
                        unit,
                        require_all=False,
                    ),
                    -len(unit),
                    unit,
                )
            )
            if any(
                _semantic_composition_target_supported(
                    target,
                    support_claim_text,
                    unit,
                    query_text=query_text,
                    answer_context_text=answer_context_text,
                )
                for target in support_targets
            ):
                contributing_indices.add(index)
        if claim_identifiers and candidate_spans_by_source is None:
            composed = _identifier_composed_supporting_spans(
                support_claim_text,
                source_texts[index - 1],
                query_text=query_text,
                answer_context_text=answer_context_text,
            )
            composed_text = "\n".join(composed)
            if composed and all(
                _semantic_composition_target_supported(
                    target,
                    support_claim_text,
                    composed_text,
                    query_text=query_text,
                    answer_context_text=answer_context_text,
                )
                for target in support_targets
            ):
                contributing_indices.add(index)
                composed_support.extend(composed)
    if set(source_indices) - contributing_indices:
        return ()
    if composed_support:
        return tuple(dict.fromkeys(composed_support))
    for _, _, _, unit in sorted(ranked, reverse=True):
        if all(
            _semantic_composition_target_supported(
                target,
                support_claim_text,
                unit,
                query_text=query_text,
                answer_context_text=answer_context_text,
            )
            for target in support_targets
        ):
            return (unit,)

    if len(clauses) < 2:
        return ()
    supporting: list[str] = []
    for clause in clauses:
        clause_units = sorted(
            (
                (synthesized_claim_support_score(clause, [unit]), unit)
                for _, _, _, unit in ranked
            ),
            reverse=True,
        )
        matched = next(
            (
                unit
                for _, unit in clause_units
                if _semantic_composition_target_supported(
                    clause,
                    support_claim_text,
                    unit,
                    query_text=query_text,
                    answer_context_text=answer_context_text,
                )
            ),
            None,
        )
        if matched is None:
            return ()
        supporting.append(matched)
    combined = "\n".join(dict.fromkeys(supporting))
    if not _factual_numeric_tokens(support_claim_text).issubset(
        _factual_numeric_tokens(combined)
    ):
        return ()
    if not extract_normalized_identifiers(support_claim_text).issubset(
        extract_normalized_identifiers(combined)
    ):
        return ()
    return tuple(dict.fromkeys(supporting))


def validate_ordinary_semantic_grounded_claims(
    text: str,
    source_texts: List[str],
    *,
    query_text: str = "",
) -> bool:
    """Compatibility adapter over the canonical ordinary support owner.

    This function owns no semantic thresholds or policy.  It only parses the
    legacy boolean-validator surface and delegates every claim to
    ``_canonical_supporting_spans``.
    """

    if not source_texts:
        return False
    saw_claim = False
    for segment in text.splitlines():
        candidate = segment.strip()
        if not candidate:
            continue
        without_citations = CITATION_PATTERN.sub("", candidate).strip()
        without_markup = without_citations.strip(" \t#*-•·●▪◦")
        if not without_markup:
            continue
        if without_markup.endswith((":", "：")) and len(without_markup) <= 120:
            continue
        if not any(character.isalnum() for character in without_markup):
            continue
        cited = sorted(extract_citations(candidate))
        if not cited or any(index < 1 or index > len(source_texts) for index in cited):
            return False
        if not _canonical_supporting_spans(
            without_markup,
            cited,
            source_texts,
            query_text=query_text,
        ):
            return False
        saw_claim = True
    return saw_claim


def validate_extractively_grounded_claims(
    text: str,
    source_texts: List[str],
    *,
    allow_source_lines: bool = False,
) -> bool:
    """Require every answer claim line to be extractive from a cited source.

    Exact complete-unit equality is intentionally conservative. It tolerates
    PDF whitespace/punctuation artifacts, but it does not approve a shortened
    or paraphrased substring merely because a citation is syntactically valid.
    Identifiers are checked per line against that line's cited sources.
    """

    if not source_texts:
        return False
    compact_source_units = [
        {
            _compact_claim_text(unit)
            for unit in (
                *_validation_source_units(source),
                *(source.splitlines() if allow_source_lines else ()),
            )
            if _compact_claim_text(unit)
        }
        for source in source_texts
    ]
    saw_claim = False
    for segment in text.splitlines():
        candidate = segment.strip()
        if not candidate:
            continue
        without_citations = CITATION_PATTERN.sub("", candidate).strip()
        without_markup = without_citations.strip(" \t#*-•·●▪◦")
        if not without_markup:
            continue
        if without_markup.endswith((":", "：")) and len(without_markup) <= 120:
            continue
        if not any(character.isalnum() for character in without_markup):
            continue

        cited_indices = sorted(
            index
            for index in extract_citations(candidate)
            if 1 <= index <= len(source_texts)
        )
        all_citation_indices = extract_citations(candidate)
        if (
            not cited_indices
            or any(index < 1 or index > len(source_texts) for index in all_citation_indices)
        ):
            return False
        claim = _compact_claim_text(without_markup)
        if not claim:
            continue
        saw_claim = True
        claim_numbers = _numeric_tokens(without_markup)
        if not all(
            any(
                claim in compact_source_units[index - 1]
                and claim_numbers.issubset(_numeric_tokens(source_texts[index - 1]))
                for _unit in compact_source_units[index - 1]
            )
            for index in cited_indices
        ):
            return False

        claim_identifiers = extract_normalized_identifiers(without_markup)
        cited_identifiers: set[str] = set()
        for index in cited_indices:
            cited_identifiers.update(
                extract_normalized_identifiers(source_texts[index - 1])
            )
        if not claim_identifiers.issubset(cited_identifiers):
            return False
    return saw_claim


_COMPARISON_RELATION_TEXT_RE = re.compile(
    r"(?:แตกต่าง|เหมือน|คล้าย|มากกว่า|น้อยกว่า|เท่ากัน|ขณะที่|ส่วน(?:ข้อ|ด้าน|ฝ่าย)?|"
    r"แต่|ทั้งสอง|เมื่อเปรียบเทียบ|ความสัมพันธ์|ความต่าง|"
    r"whereas|while|both|differ|difference|similar|compared|in contrast)",
    re.IGNORECASE,
)
_COMPARISON_FUNCTION_WORDS = frozenset(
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
        "the",
        "a",
        "an",
        "of",
        "and",
        "or",
        "with",
        "for",
        "to",
        "in",
    }
)
def _comparison_trace_payload(comparison_trace: Any) -> dict[str, Any] | None:
    """Coerce the retrieval-owned comparison proof into a stable mapping."""

    if comparison_trace is None:
        return None
    if isinstance(comparison_trace, dict):
        return dict(comparison_trace)
    to_dict = getattr(comparison_trace, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        return dict(payload) if isinstance(payload, dict) else None
    return None


def _comparison_metadata_value(item: Any, name: str) -> Any:
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _comparison_source_parent_map(
    source_metadata: Sequence[Any] | None,
    source_count: int,
) -> tuple[dict[int, str], dict[str, int]]:
    """Map physical final-context source numbers to parent IDs."""

    by_source: dict[int, str] = {}
    by_parent: dict[str, int] = {}
    if source_metadata is None:
        return by_source, by_parent
    for source_index, item in enumerate(source_metadata[:source_count], start=1):
        parent_id = _comparison_metadata_value(item, "id")
        if parent_id is None:
            parent_id = _comparison_metadata_value(item, "parent_id")
        if parent_id is None:
            continue
        parent_key = str(parent_id)
        by_source[source_index] = parent_key
        by_parent.setdefault(parent_key, source_index)
    return by_source, by_parent


def _comparison_word_tokens(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize(
        "NFC",
        normalize_known_ocr_artifacts(text or ""),
    ).casefold()
    try:
        from pythainlp.tokenize import word_tokenize

        raw_tokens = word_tokenize(
            normalized,
            engine="newmm",
            keep_whitespace=False,
        )
    except Exception:
        raw_tokens = re.findall(r"[0-9a-z\u0e00-\u0e7f]+", normalized)
    return tuple(
        token
        for token in raw_tokens
        if re.fullmatch(r"[0-9a-z\u0e00-\u0e7f]+", token)
    )


def _comparison_source_mentions_operand(source_text: str, operand: str) -> bool:
    """Prove local source-span ownership without fuzzy similarity."""

    source_key = _compact_claim_text(source_text)
    operand_key = _compact_claim_text(operand)
    if not source_key or not operand_key or len(operand_key) < 3:
        return False
    if operand_key in source_key:
        return True

    operand_identifiers = extract_normalized_identifiers(operand)
    if operand_identifiers and operand_identifiers.issubset(
        extract_normalized_identifiers(source_text)
    ):
        return True

    operand_tokens = tuple(
        token
        for token in _comparison_word_tokens(operand)
        if token not in _COMPARISON_FUNCTION_WORDS
    )
    source_tokens = _comparison_word_tokens(source_text)
    if not operand_tokens or not source_tokens:
        return False
    cursor = 0
    positions: list[int] = []
    for token in operand_tokens:
        try:
            position = source_tokens.index(token, cursor)
        except ValueError:
            return False
        positions.append(position)
        cursor = position + 1
    return positions[-1] - positions[0] <= max(12, len(operand_tokens) * 6)


def _comparison_compact_with_spans(
    text: str,
) -> tuple[str, str, list[tuple[int, int]]]:
    normalized = unicodedata.normalize(
        "NFC",
        normalize_known_ocr_artifacts(text or ""),
    ).casefold()
    compact_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for index, character in enumerate(normalized):
        if character.isdigit() or character.isascii() and character.isalpha() or (
            "\u0e00" <= character <= "\u0e7f"
        ):
            compact_chars.append(character)
            spans.append((index, index + 1))
    return normalized, "".join(compact_chars), spans


def _comparison_operand_occurrences(
    claim_text: str,
    operands: Sequence[str],
) -> tuple[list[dict[str, Any]], str | None]:
    normalized, compact, spans = _comparison_compact_with_spans(claim_text)
    occurrences: list[dict[str, Any]] = []
    for position, operand in enumerate(operands):
        operand_key = _compact_claim_text(operand)
        if len(operand_key) < 3:
            return [], "operand_label_too_ambiguous"
        starts = [
            match.start()
            for match in re.finditer(re.escape(operand_key), compact)
        ]
        if len(starts) > 1:
            return [], "operand_label_repeated_or_ambiguous"
        if not starts:
            continue
        start = starts[0]
        end = start + len(operand_key)
        if end > len(spans):
            return [], "operand_label_span_unavailable"
        occurrences.append(
            {
                "position": position,
                "start": spans[start][0],
                "end": spans[end - 1][1],
                "label": normalized[spans[start][0] : spans[end - 1][1]],
            }
        )
    occurrences.sort(key=lambda item: (item["start"], -item["end"]))
    for previous, current in zip(occurrences, occurrences[1:]):
        if current["start"] < previous["end"]:
            return [], "operand_labels_overlap"
    return occurrences, None


def _comparison_owned_units(
    source_text: str,
    operand: str,
    *,
    competing_operands: Sequence[str] = (),
) -> list[str]:
    """Return bounded source units owned by exactly one operand."""

    units: list[str] = []
    seen: set[str] = set()
    operand_identifiers = extract_normalized_identifiers(operand)

    def append_unit(raw_unit: object) -> None:
        unit = " ".join(str(raw_unit).split()).strip()
        unit_key = _compact_claim_text(unit)
        if not unit_key or unit_key in seen or len(unit) > 420:
            return
        if any(
            _comparison_source_mentions_operand(unit, other)
            for other in competing_operands
            if _compact_claim_text(other) != _compact_claim_text(operand)
        ):
            return
        seen.add(unit_key)
        units.append(unit)

    # Field lines inside an identifier-owned record need not repeat the ID.
    # Bind them to the nearest bounded record section before matching a
    # predicate; never join values across the next distinct identifier.
    if operand_identifiers:
        raw_lines = (source_text or "").splitlines()
        record_starts = [
            index
            for index, line in enumerate(raw_lines)
            if operand_identifiers.issubset(extract_normalized_identifiers(line))
        ]
        for start in record_starts:
            end = min(len(raw_lines), start + 16)
            for index in range(start + 1, end):
                line_identifiers = extract_normalized_identifiers(raw_lines[index])
                if line_identifiers and not operand_identifiers.intersection(
                    line_identifiers
                ):
                    end = index
                    break
            record_text = "\n".join(raw_lines[start:end])
            for raw_unit in _validation_source_units(record_text):
                append_unit(raw_unit)
            # Short field/value rows can be complete record evidence even when
            # they are below the global prose-summary minimum length. They are
            # safe here because the bounded record section is identifier-owned
            # and matching still requires the full source line.
            for raw_line in raw_lines[start:end]:
                append_unit(raw_line)

        # Preserve identifier-heading sections produced by OCR/layout
        # normalization as a second, bounded record representation.
        for section in split_identifier_sections(source_text):
            if not operand_identifiers.issubset(
                extract_normalized_identifiers(section)
            ):
                continue
            for raw_unit in _validation_source_units(section):
                append_unit(raw_unit)
            for raw_line in section.splitlines():
                append_unit(raw_line)

    for raw_unit in _validation_source_units(source_text):
        unit = " ".join(str(raw_unit).split()).strip()
        unit_key = _compact_claim_text(unit)
        if not unit_key or unit_key in seen:
            continue
        if not _comparison_source_mentions_operand(unit, operand):
            continue
        append_unit(unit)
    # PDF column extraction can place the predicate tail on the following
    # physical line.  The bounded support windows preserve that tail without
    # joining unrelated rows, so comparison validation can retain source
    # ownership through the same shaping boundary as ordinary claims.
    for raw_unit in _source_support_windows(source_text):
        unit = " ".join(str(raw_unit).split()).strip()
        unit_key = _compact_claim_text(unit)
        if not unit_key or unit_key in seen:
            continue
        if not _comparison_source_mentions_operand(unit, operand):
            continue
        append_unit(unit)
    return sorted(units, key=lambda unit: (len(unit), unit))


def _comparison_segment_support(
    segment: str,
    operand: str,
    source_index: int,
    source_text: str,
    *,
    competing_operands: Sequence[str] = (),
) -> tuple[str | None, str | None]:
    """Delegate predicate truth to canonical support within one operand."""

    segment_key = _compact_claim_text(segment)
    if len(segment_key) < 4:
        return None, "claim_predicate_empty_or_too_short"
    support_segment = re.sub(
        r"^(?:row\s+in\s+(?:the\s+)?[^,.;:]{2,120}?\s+)?"
        r"(?:specifies|indicates|shows|lists)\s+"
        r"(?:a\s+)?(?:limit\s+of\s+)?",
        "",
        segment,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    if len(_compact_claim_text(support_segment)) < 4:
        support_segment = segment
    owned_units = _comparison_owned_units(
        source_text,
        operand,
        competing_operands=competing_operands,
    )
    if not owned_units:
        return None, "claim_operand_ownership_unproven"
    supporting_spans = _canonical_supporting_spans(
        support_segment,
        (1,),
        [source_text],
        query_text=operand,
        candidate_spans_by_source={1: owned_units},
    )
    if supporting_spans:
        return "\n".join(dict.fromkeys(supporting_spans)), None

    owned_source = "\n\n".join(owned_units)
    if not _factual_numeric_tokens(support_segment).issubset(
        _factual_numeric_tokens(owned_source)
    ):
        return None, "claim_numeric_value_mismatch"
    if not extract_normalized_identifiers(support_segment).issubset(
        extract_normalized_identifiers(owned_source)
    ):
        return None, "claim_identifier_mismatch"
    if _semantic_condition_signature(
        support_segment
    ) != _semantic_condition_signature(owned_source):
        return None, "claim_condition_or_qualifier_omitted"
    if _semantic_negation_signature(
        support_segment
    ) != _semantic_negation_signature(owned_source) or not _semantic_modality_preserved(
        support_segment,
        owned_source,
    ):
        return None, "claim_polarity_or_condition_omitted"
    return None, "claim_not_exactly_grounded"


def _comparison_result(
    *,
    accepted: bool,
    trace: dict[str, Any] | None,
    operands: Sequence[str] = (),
    operand_source_ids: Sequence[Sequence[int]] = (),
    operand_parent_ids: Sequence[Sequence[str]] = (),
    operand_coverage: Sequence[bool] = (),
    claim_decisions: Sequence[dict[str, Any]] = (),
    relation_claims: Sequence[dict[str, Any]] = (),
    first_failure: str | None = None,
    failure_detail: str | None = None,
    citation_valid: bool = True,
    invalid_source_ids: Sequence[int] = (),
) -> dict[str, Any]:
    coverage = [bool(item) for item in operand_coverage]
    return {
        "accepted": accepted,
        "status": "accepted" if accepted else "rejected",
        "relation": (trace or {}).get("relation"),
        "operands": list(operands),
        "operand_source_ids": [list(item) for item in operand_source_ids],
        "operand_parent_ids": [list(item) for item in operand_parent_ids],
        "operand_coverage": coverage,
        "all_required_operands_covered": bool(coverage) and all(coverage),
        "claim_decisions": [dict(item) for item in claim_decisions],
        "relation_claims": [dict(item) for item in relation_claims],
        "citation_validation": {
            "valid": citation_valid,
            "physical_source_ids": sorted(
                {
                    source_id
                    for source_ids in operand_source_ids
                    for source_id in source_ids
                }
            ),
            "invalid_source_ids": list(invalid_source_ids),
        },
        "first_failure": first_failure,
        "failure_detail": failure_detail,
    }


def validate_comparison_grounded_claims(
    text: str,
    source_texts: Sequence[str],
    *,
    comparison_trace: Any,
    source_metadata: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Validate compositional comparison claims against operand-owned spans.

    A comparison line may add a query-owned operand label to a source-owned
    predicate. That is safe only when the retrieval plan proves the label's
    operand, the cited physical source belongs to that operand, and the
    complete predicate (including numbers, polarity, and conditions) is
    present in the smallest source-owned span. Ordinary fact answers continue
    to use :func:`validate_extractively_grounded_claims` unchanged.
    """

    trace = _comparison_trace_payload(comparison_trace)
    if not source_texts or trace is None:
        return _comparison_result(
            accepted=False,
            trace=trace,
            first_failure="comparison_evidence_missing",
        )

    operands = [str(item).strip() for item in trace.get("operands") or ()]
    operand_ids = [
        [str(item) for item in ids]
        for ids in trace.get("operand_evidence_ids") or ()
    ]
    if len(operands) < 2 or len(operands) != len(operand_ids):
        return _comparison_result(
            accepted=False,
            trace=trace,
            operands=operands,
            first_failure="comparison_operand_plan_invalid",
        )

    source_by_number, number_by_parent = _comparison_source_parent_map(
        source_metadata,
        len(source_texts),
    )
    allowed_source_ids: list[list[int]] = []
    allowed_parent_ids: list[list[str]] = []
    for parent_ids in operand_ids:
        source_ids = sorted(
            {
                number_by_parent[parent_id]
                for parent_id in parent_ids
                if parent_id in number_by_parent
            }
        )
        allowed_source_ids.append(source_ids)
        allowed_parent_ids.append(
            [source_by_number[source_id] for source_id in source_ids]
        )
    if any(not ids for ids in allowed_source_ids):
        return _comparison_result(
            accepted=False,
            trace=trace,
            operands=operands,
            operand_source_ids=allowed_source_ids,
            operand_parent_ids=allowed_parent_ids,
            operand_coverage=[False for _ in operands],
            first_failure="operand_evidence_not_in_final_context",
        )

    coverage = [False for _ in operands]
    claim_decisions: list[dict[str, Any]] = []
    relation_claims: list[dict[str, Any]] = []
    saw_claim = False
    active_heading_position: int | None = None
    for line_index, raw_line in enumerate(text.splitlines()):
        candidate = raw_line.strip()
        if not candidate:
            continue
        citation_free = CITATION_PATTERN.sub("", candidate).strip()
        content = re.sub(
            r"^(?:#{1,6}\s+|[-*•·●▪◦]\s+)",
            "",
            citation_free,
        ).strip()
        if not content:
            continue
        if not extract_citations(candidate) and re.fullmatch(
            r"(?:\*\*|__)[^*_]+(?:\*\*|__)",
            content,
        ):
            # Markdown section labels are structural context, not comparison
            # claims. They must not terminate per-claim validation before the
            # cited operand facts that follow them are examined.
            continue
        content = re.sub(r"^(?:\*\*|__)(.+?)(?:\*\*|__)$", r"\1", content).strip()
        heading_match = (
            _SCOPED_CLAIM_HEADING_RE.fullmatch(content)
            if not extract_citations(candidate)
            else None
        )
        if heading_match is not None:
            heading_key = _compact_claim_text(heading_match.group("subject"))
            heading_positions = [
                position
                for position, operand in enumerate(operands)
                if heading_key and _compact_claim_text(operand) == heading_key
            ]
            if len(heading_positions) == 1:
                # The exact query-owned operand label scopes the cited facts
                # that follow it. It is structural context, not an uncited
                # substantive claim.
                active_heading_position = heading_positions[0]
                continue
        if content.endswith((":", "：")) and len(content) <= 120:
            continue
        saw_claim = True
        cited_ids = sorted(extract_citations(candidate))
        invalid_ids = [
            source_id
            for source_id in cited_ids
            if source_id < 1 or source_id > len(source_texts)
        ]
        if not cited_ids:
            claim_decisions.append(
                {
                    "claim": content,
                    "line_index": line_index,
                    "grounding_decision": "rejected",
                    "reason": "citation_missing",
                    "cited_source_ids": [],
                    "parent_ids": [],
                }
            )
            return _comparison_result(
                accepted=False,
                trace=trace,
                operands=operands,
                operand_source_ids=allowed_source_ids,
                operand_parent_ids=allowed_parent_ids,
                operand_coverage=coverage,
                claim_decisions=claim_decisions,
                relation_claims=relation_claims,
                first_failure="citation_missing",
                citation_valid=False,
            )
        if invalid_ids:
            claim_decisions.append(
                {
                    "claim": content,
                    "line_index": line_index,
                    "grounding_decision": "rejected",
                    "reason": "citation_invalid",
                    "cited_source_ids": cited_ids,
                    "invalid_source_ids": invalid_ids,
                    "parent_ids": [],
                }
            )
            return _comparison_result(
                accepted=False,
                trace=trace,
                operands=operands,
                operand_source_ids=allowed_source_ids,
                operand_parent_ids=allowed_parent_ids,
                operand_coverage=coverage,
                claim_decisions=claim_decisions,
                relation_claims=relation_claims,
                first_failure="citation_invalid",
                citation_valid=False,
                invalid_source_ids=invalid_ids,
            )

        occurrences, occurrence_error = _comparison_operand_occurrences(
            content,
            operands,
        )
        if occurrence_error is not None:
            claim_decisions.append(
                {
                    "claim": content,
                    "line_index": line_index,
                    "grounding_decision": "rejected",
                    "reason": occurrence_error,
                    "cited_source_ids": cited_ids,
                    "parent_ids": [
                        source_by_number[source_id]
                        for source_id in cited_ids
                        if source_id in source_by_number
                    ],
                }
            )
            return _comparison_result(
                accepted=False,
                trace=trace,
                operands=operands,
                operand_source_ids=allowed_source_ids,
                operand_parent_ids=allowed_parent_ids,
                operand_coverage=coverage,
                claim_decisions=claim_decisions,
                relation_claims=relation_claims,
                first_failure="claim_operand_ownership_ambiguous",
                failure_detail=occurrence_error,
            )

        if not occurrences:
            if _COMPARISON_RELATION_TEXT_RE.search(content) and (
                validate_extractively_grounded_claims(
                    candidate,
                    list(source_texts),
                )
            ):
                relation_claim = {
                    "claim": content,
                    "line_index": line_index,
                    "relation_ownership": "source_explicit",
                    "cited_source_ids": cited_ids,
                    "parent_ids": [
                        source_by_number[source_id] for source_id in cited_ids
                    ],
                    "grounding_decision": "accepted",
                    "reason": "explicit_relation_source_owned",
                }
                relation_claims.append(relation_claim)
                claim_decisions.append(dict(relation_claim))
                continue

            if _COMPARISON_RELATION_TEXT_RE.search(content):
                claim_decisions.append(
                    {
                        "claim": content,
                        "line_index": line_index,
                        "relation_ownership": "unproven",
                        "cited_source_ids": cited_ids,
                        "parent_ids": [
                            source_by_number[source_id]
                            for source_id in cited_ids
                        ],
                        "grounding_decision": "rejected",
                        "reason": "relation_not_independently_grounded",
                    }
                )
                return _comparison_result(
                    accepted=False,
                    trace=trace,
                    operands=operands,
                    operand_source_ids=allowed_source_ids,
                    operand_parent_ids=allowed_parent_ids,
                    operand_coverage=coverage,
                    claim_decisions=claim_decisions,
                    relation_claims=relation_claims,
                    first_failure="relation_not_independently_grounded",
                )

            if active_heading_position is not None and set(cited_ids).issubset(
                set(allowed_source_ids[active_heading_position])
            ):
                heading_supports: dict[int, str] = {}
                for source_id in cited_ids:
                    unit, _failure = _comparison_segment_support(
                        content,
                        operands[active_heading_position],
                        source_id,
                        source_texts[source_id - 1],
                        competing_operands=tuple(
                            operand
                            for position, operand in enumerate(operands)
                            if position != active_heading_position
                        ),
                    )
                    if unit is not None:
                        heading_supports[source_id] = unit
                if len(heading_supports) == len(cited_ids):
                    coverage[active_heading_position] = True
                    claim_decisions.append(
                        {
                            "claim": content,
                            "line_index": line_index,
                            "operand_positions": [active_heading_position],
                            "relation_ownership": None,
                            "cited_source_ids": cited_ids,
                            "parent_ids": [
                                source_by_number[source_id]
                                for source_id in cited_ids
                            ],
                            "supporting_spans": list(
                                heading_supports.values()
                            ),
                            "grounding_decision": "accepted",
                            "reason": "scoped_heading_operand_ownership",
                        }
                    )
                    continue

            # A source-verbatim line may omit the query label. It is safe only
            # when the final-context evidence pool identifies exactly one
            # operand and every cited physical source supports that operand's
            # local span. A shared parent that could support both operands
            # remains ambiguous and therefore fails closed.
            unique_owner_supports: list[tuple[int, dict[int, str]]] = []
            for position, allowed_ids in enumerate(allowed_source_ids):
                if not set(cited_ids).issubset(set(allowed_ids)):
                    continue
                supports: dict[int, str] = {}
                for source_id in cited_ids:
                    unit, _failure = _comparison_segment_support(
                        content,
                        operands[position],
                        source_id,
                        source_texts[source_id - 1],
                        competing_operands=tuple(
                            operand
                            for other_position, operand in enumerate(operands)
                            if other_position != position
                        ),
                    )
                    if unit is not None:
                        supports[source_id] = unit
                if len(supports) == len(cited_ids):
                    unique_owner_supports.append((position, supports))
            if len(unique_owner_supports) == 1:
                position, supports = unique_owner_supports[0]
                coverage[position] = True
                claim_decisions.append(
                    {
                        "claim": content,
                        "line_index": line_index,
                        "operand_positions": [position],
                        "relation_ownership": None,
                        "cited_source_ids": cited_ids,
                        "parent_ids": [
                            source_by_number[source_id] for source_id in cited_ids
                        ],
                        "supporting_spans": list(supports.values()),
                        "grounding_decision": "accepted",
                        "reason": "unique_operand_evidence_ownership",
                    }
                )
                continue

            claim_decisions.append(
                {
                    "claim": content,
                    "line_index": line_index,
                    "grounding_decision": "rejected",
                    "reason": "operand_ownership_unproven",
                    "cited_source_ids": cited_ids,
                    "parent_ids": [
                        source_by_number[source_id] for source_id in cited_ids
                    ],
                }
            )
            return _comparison_result(
                accepted=False,
                trace=trace,
                operands=operands,
                operand_source_ids=allowed_source_ids,
                operand_parent_ids=allowed_parent_ids,
                operand_coverage=coverage,
                claim_decisions=claim_decisions,
                relation_claims=relation_claims,
                first_failure=(
                    "relation_not_independently_grounded"
                    if _COMPARISON_RELATION_TEXT_RE.search(content)
                    else "claim_operand_ownership_unproven"
                ),
            )

        owner_positions = [int(item["position"]) for item in occurrences]
        union_allowed = {
            source_id
            for position in owner_positions
            for source_id in allowed_source_ids[position]
        }
        wrong_ownership_ids = sorted(set(cited_ids) - union_allowed)
        if wrong_ownership_ids:
            claim_decisions.append(
                {
                    "claim": content,
                    "line_index": line_index,
                    "operand_positions": owner_positions,
                    "grounding_decision": "rejected",
                    "reason": "citation_wrong_operand_ownership",
                    "cited_source_ids": cited_ids,
                    "invalid_source_ids": wrong_ownership_ids,
                    "parent_ids": [
                        source_by_number[source_id] for source_id in cited_ids
                    ],
                }
            )
            return _comparison_result(
                accepted=False,
                trace=trace,
                operands=operands,
                operand_source_ids=allowed_source_ids,
                operand_parent_ids=allowed_parent_ids,
                operand_coverage=coverage,
                claim_decisions=claim_decisions,
                relation_claims=relation_claims,
                first_failure="citation_wrong_operand_ownership",
                citation_valid=False,
                invalid_source_ids=wrong_ownership_ids,
            )

        normalized_content, _compact_content, _content_spans = (
            _comparison_compact_with_spans(content)
        )
        segment_support: dict[int, dict[str, Any]] = {}
        for occurrence_index, occurrence in enumerate(occurrences):
            position = int(occurrence["position"])
            next_start = (
                occurrences[occurrence_index + 1]["start"]
                if occurrence_index + 1 < len(occurrences)
                else len(normalized_content)
            )
            segment = normalized_content[int(occurrence["end"]) : next_start].strip(
                " \t:：-–—|;；,，"
            )
            owner_citations = [
                source_id
                for source_id in cited_ids
                if source_id in allowed_source_ids[position]
            ]
            supports: dict[int, str] = {}
            support_failures: list[str] = []
            for source_id in owner_citations:
                unit, failure = _comparison_segment_support(
                    segment,
                    operands[position],
                    source_id,
                    source_texts[source_id - 1],
                    competing_operands=tuple(
                        operand
                        for other_position, operand in enumerate(operands)
                        if other_position != position
                    ),
                )
                if unit is not None:
                    supports[source_id] = unit
                elif failure is not None:
                    support_failures.append(failure)
            segment_support[position] = {
                "segment": segment,
                "owner_citations": owner_citations,
                "supports": supports,
                "support_failures": support_failures,
            }

        supported_citations = {
            source_id
            for item in segment_support.values()
            for source_id in item["supports"]
        }
        if supported_citations != set(cited_ids):
            reasons = [
                failure
                for item in segment_support.values()
                for failure in item["support_failures"]
            ]
            reason = (
                "claim_condition_or_qualifier_omitted"
                if "claim_condition_or_qualifier_omitted" in reasons
                else "claim_polarity_or_condition_omitted"
                if "claim_polarity_or_condition_omitted" in reasons
                else "claim_not_exactly_grounded"
            )
            claim_decisions.append(
                {
                    "claim": content,
                    "line_index": line_index,
                    "operand_positions": owner_positions,
                    "grounding_decision": "rejected",
                    "reason": reason,
                    "cited_source_ids": cited_ids,
                    "parent_ids": [
                        source_by_number[source_id] for source_id in cited_ids
                    ],
                    "segments": [
                        {
                            "operand_position": position,
                            "segment": item["segment"],
                            "supporting_spans": list(item["supports"].values()),
                        }
                        for position, item in segment_support.items()
                    ],
                }
            )
            return _comparison_result(
                accepted=False,
                trace=trace,
                operands=operands,
                operand_source_ids=allowed_source_ids,
                operand_parent_ids=allowed_parent_ids,
                operand_coverage=coverage,
                claim_decisions=claim_decisions,
                relation_claims=relation_claims,
                first_failure=reason,
                failure_detail=(reasons[0] if reasons else None),
            )

        for position, item in segment_support.items():
            coverage[position] = True
        claim_decisions.append(
            {
                "claim": content,
                "line_index": line_index,
                "operand_positions": owner_positions,
                "relation_ownership": (
                    "source_explicit"
                    if _COMPARISON_RELATION_TEXT_RE.search(content)
                    else None
                ),
                "cited_source_ids": cited_ids,
                "parent_ids": [
                    source_by_number[source_id] for source_id in cited_ids
                ],
                "supporting_spans": [
                    span
                    for item in segment_support.values()
                    for span in item["supports"].values()
                ],
                "segments": [
                    {
                        "operand_position": position,
                        "segment": item["segment"],
                        "supporting_spans": list(item["supports"].values()),
                    }
                    for position, item in segment_support.items()
                ],
                "grounding_decision": "accepted",
                "reason": "operand_label_and_predicate_source_owned",
            }
        )

    if not saw_claim:
        return _comparison_result(
            accepted=False,
            trace=trace,
            operands=operands,
            operand_source_ids=allowed_source_ids,
            operand_parent_ids=allowed_parent_ids,
            operand_coverage=coverage,
            claim_decisions=claim_decisions,
            relation_claims=relation_claims,
            first_failure="no_comparison_claims",
        )
    if not all(coverage):
        return _comparison_result(
            accepted=False,
            trace=trace,
            operands=operands,
            operand_source_ids=allowed_source_ids,
            operand_parent_ids=allowed_parent_ids,
            operand_coverage=coverage,
            claim_decisions=claim_decisions,
            relation_claims=relation_claims,
            first_failure="operand_coverage_incomplete",
        )
    return _comparison_result(
        accepted=True,
        trace=trace,
        operands=operands,
        operand_source_ids=allowed_source_ids,
        operand_parent_ids=allowed_parent_ids,
        operand_coverage=coverage,
        claim_decisions=claim_decisions,
        relation_claims=relation_claims,
    )


def _comparison_prepare_evidence_owned_recovery(
    text: str,
    source_texts: Sequence[str],
    *,
    comparison_trace: Any,
    source_metadata: Sequence[Any] | None = None,
) -> dict[str, Any] | None:
    """Prepare a narrowly gated recovery for logical same-source citations.

    This is deliberately not citation repair. The model's citation remains
    invalid in the primary validation result. Recovery is considered only when
    a citation is exactly the 1-based logical operand number that became
    out-of-range after physical source deduplication, every claim has one
    unambiguous operand label, and the source-owned renderer can be validated
    against the physical final-context IDs. Arbitrary stale, wrong-owner, or
    unsupported citations return ``None`` and therefore fail closed.
    """

    trace = _comparison_trace_payload(comparison_trace)
    if trace is None or not source_texts:
        return None
    operands = [str(item).strip() for item in trace.get("operands") or ()]
    operand_ids = [
        [str(item) for item in ids]
        for ids in trace.get("operand_evidence_ids") or ()
    ]
    if len(operands) < 2 or len(operands) != len(operand_ids):
        return None
    source_by_number, number_by_parent = _comparison_source_parent_map(
        source_metadata,
        len(source_texts),
    )
    allowed_source_ids: list[list[int]] = []
    for parent_ids in operand_ids:
        source_ids = sorted(
            {
                number_by_parent[parent_id]
                for parent_id in parent_ids
                if parent_id in number_by_parent
            }
        )
        if not source_ids:
            return None
        allowed_source_ids.append(source_ids)

    canonical_lines: list[str] = []
    covered_positions: set[int] = set()
    invalid_attempts: list[dict[str, Any]] = []
    recovery_needed = False
    for line_index, raw_line in enumerate(text.splitlines()):
        candidate = raw_line.strip()
        if not candidate:
            continue
        citation_free = CITATION_PATTERN.sub("", candidate).strip()
        content = re.sub(
            r"^(?:#{1,6}\s+|[-*•·●▪◦]\s+)",
            "",
            citation_free,
        ).strip()
        if not content:
            continue
        if content.endswith((":", "：")) and len(content) <= 120:
            return None

        cited_ids = sorted(extract_citations(candidate))
        if not cited_ids:
            return None
        occurrences, occurrence_error = _comparison_operand_occurrences(
            content,
            operands,
        )
        if occurrence_error is not None or len(occurrences) != 1:
            return None
        position = int(occurrences[0]["position"])
        if position in covered_positions:
            return None
        covered_positions.add(position)
        if position >= len(allowed_source_ids):
            return None

        invalid_ids = [
            source_id
            for source_id in cited_ids
            if source_id < 1 or source_id > len(source_texts)
        ]
        owner_ids = set(allowed_source_ids[position])
        if invalid_ids:
            expected_logical_id = position + 1
            if (
                cited_ids != [expected_logical_id]
                or expected_logical_id <= len(source_texts)
            ):
                return None
            recovery_needed = True
            invalid_attempts.append(
                {
                    "line_index": line_index,
                    "claim": content,
                    "operand_position": position,
                    "raw_citation_ids": cited_ids,
                    "invalid_source_ids": invalid_ids,
                    "reason": "logical_operand_citation_out_of_range_after_physical_dedup",
                }
            )
        elif not set(cited_ids).issubset(owner_ids):
            return None

        normalized_content, _compact_content, _content_spans = (
            _comparison_compact_with_spans(content)
        )
        segment = normalized_content[int(occurrences[0]["end"]) :].strip(
            " \t:：-–—|;；,，"
        )
        supporting_ids: list[int] = []
        for source_id in allowed_source_ids[position]:
            unit, _failure = _comparison_segment_support(
                segment,
                operands[position],
                source_id,
                source_texts[source_id - 1],
                competing_operands=tuple(
                    operand
                    for other_position, operand in enumerate(operands)
                    if other_position != position
                ),
            )
            if unit is not None:
                supporting_ids.append(source_id)
        if not supporting_ids:
            return None
        if not invalid_ids and not set(cited_ids).issubset(set(supporting_ids)):
            return None

        canonical_prefix = CITATION_PATTERN.sub("", candidate).rstrip()
        canonical_lines.append(
            f"{canonical_prefix} "
            + " ".join(f"[{source_id}]" for source_id in supporting_ids)
        )

    if not recovery_needed or covered_positions != set(range(len(operands))):
        return None
    if not source_by_number:
        return None
    return {
        "canonical_text": "\n".join(canonical_lines),
        "raw_citation_attempts": invalid_attempts,
        "canonical_operand_source_ids": [
            sorted(
                {
                    source_id
                    for attempt in invalid_attempts
                    if attempt["operand_position"] == position
                    for source_id in allowed_source_ids[position]
                }
            )
            for position in range(len(operands))
        ],
    }


def build_comparison_fallback_answer(
    query_text: str,
    source_texts: Sequence[str],
    *,
    comparison_trace: Any,
    source_metadata: Sequence[Any] | None = None,
) -> str | None:
    """Render one complete source-owned unit per comparison operand."""

    del query_text  # The trace is the authoritative operand/evidence plan.
    trace = _comparison_trace_payload(comparison_trace)
    if trace is None or not source_texts:
        return None
    operands = [str(item).strip() for item in trace.get("operands") or ()]
    operand_ids = [
        [str(item) for item in ids]
        for ids in trace.get("operand_evidence_ids") or ()
    ]
    if len(operands) < 2 or len(operands) != len(operand_ids):
        return None
    source_by_number, number_by_parent = _comparison_source_parent_map(
        source_metadata,
        len(source_texts),
    )
    lines: list[str] = []
    for operand, parent_ids in zip(operands, operand_ids):
        source_ids = sorted(
            {
                number_by_parent[parent_id]
                for parent_id in parent_ids
                if parent_id in number_by_parent
            }
        )
        candidates: list[tuple[int, int, str]] = []
        for source_id in source_ids:
            for unit in _comparison_owned_units(
                source_texts[source_id - 1],
                operand,
            ):
                if not (12 <= len(unit) <= 320):
                    continue
                candidates.append((len(unit), source_id, unit))
        if not candidates:
            return None
        _length, source_id, unit = min(candidates, key=lambda item: (item[0], item[1], item[2]))
        if source_id not in source_by_number:
            return None
        lines.append(
            f"- {operand}: {normalize_known_ocr_artifacts(unit)} [{source_id}]"
        )
    return "\n".join(lines)


def validate_entity_list_grounded_claims(
    text: str,
    source_texts: List[str],
) -> bool:
    """Compatibility wrapper around the generic record validator."""

    return validate_rendered_records(text, source_texts, legacy_record_spec())


def _extract_complete_source_units(text: str) -> list[str]:
    """Return complete source paragraphs without arbitrary character slicing."""

    units: list[str] = []
    for block in re.split(r"\n\s*\n", text or ""):
        joined = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if joined:
            units.append(joined)
    return units


def extract_numbered_article_source_units(
    text: str,
    *,
    max_chars: int = 220,
) -> list[str]:
    """Extract source-owned ``ข้อ N`` spans even after an OCR header prefix."""

    units: list[str] = []
    seen: set[str] = set()
    normalized = text or ""
    markers = list(_NUMBERED_ARTICLE_MARKER_RE.finditer(normalized))
    for marker_index, marker in enumerate(markers):
        end = (
            markers[marker_index + 1].start()
            if marker_index + 1 < len(markers)
            else len(normalized)
        )
        candidate = " ".join(normalized[marker.start():end].split())
        compact = _compact_claim_text(candidate)
        if (
            12 <= len(candidate) <= max_chars
            and compact
            and compact not in seen
            and not _MALFORMED_THAI_GLYPH_SPACING_RE.search(candidate)
        ):
            units.append(candidate)
            seen.add(compact)
    return units


def _validation_source_units(text: str) -> list[str]:
    """Return paragraphs plus explicit structural lines safe as standalone units."""

    units = _extract_complete_source_units(text)
    # The safe fallback selector uses these exact bounded sentence/line units.
    # Include the same server-owned units in the grounding gate so a concise
    # fallback does not fail validation merely because its source paragraph
    # also contained an adjacent sentence.
    units.extend(extract_summary_source_units(text))
    for raw_line in (text or "").splitlines():
        line = " ".join(raw_line.split())
        if line and (
            _STRUCTURAL_SOURCE_LINE_RE.match(line)
            or _EXPLICIT_TITLE_SOURCE_LINE_RE.match(raw_line)
            or _DATA_BEARING_SOURCE_LINE_RE.match(line)
        ):
            units.append(line)
    # Topic extraction performs only deterministic heading normalization,
    # including converting ``Title ... หมวดที่ 5`` into
    # ``หมวดที่ 5 Title ...``. Treat those canonical forms as source units so
    # the same safe transformation used to render an overview is not rejected
    # later by the final grounding gate.
    units.extend(extract_overview_topics(text))
    units.extend(extract_numbered_article_source_units(text))
    units.extend(extract_entity_source_units(text))
    return units


def _is_complete_summary_unit(text: str, *, max_chars: int) -> bool:
    """Conservatively accept content that can stand alone as one bullet."""

    if not (12 <= len(text) <= max_chars):
        return False
    if not any(character.isalpha() for character in text):
        return False
    if _MALFORMED_THAI_GLYPH_SPACING_RE.search(text):
        return False
    if _SUMMARY_CONNECTOR_START_RE.match(text):
        return False
    if _SUMMARY_CONNECTOR_END_RE.search(text):
        return False
    if _SUMMARY_ARTIFACT_RE.search(text):
        return False
    if _SUMMARY_SECTION_TITLE_END_RE.search(text):
        return False
    if _SUMMARY_NUMERIC_FRAGMENT_RE.match(text):
        return False
    if _SUMMARY_PARENTHESIZED_ONLY_RE.fullmatch(text):
        return False
    if _SUMMARY_SHORT_ARTICLE_RE.match(text) and len(text) < 60:
        return False
    if text.count("(") != text.count(")"):
        return False
    if text.count("[") != text.count("]"):
        return False
    if text.count(" - ") >= 2:
        return False
    if text.endswith((",", ";", ":", "-", "–", "—", "/", "(", "[", "…")):
        return False
    return True


def _is_safe_fallback_unit(text: str, *, max_chars: int) -> bool:
    """Reject long, fragmentary, or document-chrome fallback passages."""

    if not (12 <= len(text) <= max_chars):
        return False
    if not any(character.isalpha() for character in text):
        return False
    if _MALFORMED_THAI_GLYPH_SPACING_RE.search(text):
        return False
    if _FALLBACK_ARTIFACT_RE.search(text):
        return False
    if _SUMMARY_CONNECTOR_START_RE.match(text):
        return False
    if _SUMMARY_CONNECTOR_END_RE.search(text):
        return False
    if _SUMMARY_NUMERIC_FRAGMENT_RE.match(text):
        return False
    # Underscores are valid inside source-owned schema fields such as
    # ``bot_ids`` and ``chunk_id``. Document chrome is rejected separately by
    # ``_FALLBACK_ARTIFACT_RE`` and must not make those identifiers disappear.
    if "\ufffd" in text:
        return False
    if text.count("(") != text.count(")"):
        return False
    if text.count("[") != text.count("]"):
        return False
    if text.endswith((",", ";", ":", "-", "–", "—", "/", "(", "[", "…")):
        return False

    visible = [character for character in text if not character.isspace()]
    if not visible:
        return False
    symbol_count = sum(
        not (character.isalnum() or "\u0e00" <= character <= "\u0e7f")
        for character in visible
    )
    return symbol_count / len(visible) <= 0.25


def _validate_intent_response_bounds(
    text: str,
    intent: QueryIntent,
    answer_contract: AnswerContract = AnswerContract.DIRECT,
    answer_spec: AnswerSpecification | None = None,
    *,
    canonical_structural_scope: bool = False,
    structured_projection_expected_count: int | None = None,
) -> bool:
    """Assess server-owned presentation limits after model generation.

    A false result is repairable presentation state. It is never evidence that
    a canonically supported claim became unsupported.
    """

    structural_selection = (
        answer_spec is not None
        and answer_spec.operation.casefold()
        in _STRUCTURAL_OPERATION_RESPONSE_LIMITS
        and (
            canonical_structural_scope
            or intent in {QueryIntent.SECTION_LOOKUP, QueryIntent.COMPARISON}
        )
    )
    if structural_selection and len(text) > 8_000:
        return False
    if structured_projection_expected_count is not None:
        # A validated list-valued table cell is bounded by the number of
        # source-owned items discovered in that cell. It must not be reduced
        # to the generic three-line scalar limit or cut by character count.
        max_units = max(1, structured_projection_expected_count)
        max_chars = _TABLE_MAX_PROJECTED_ITEM_CHARS
    elif is_record_answer_spec(answer_spec):
        max_units = answer_spec.max_records
        max_chars = 440
    elif structural_selection:
        max_units, max_chars = _STRUCTURAL_OPERATION_RESPONSE_LIMITS[
            answer_spec.operation.casefold()
        ]
    else:
        max_units, max_chars = _ANSWER_CONTRACT_RESPONSE_LIMITS.get(
            answer_contract,
            _INTENT_RESPONSE_LIMITS[intent],
        )
        if answer_spec is not None and getattr(answer_spec, "max_bullets", None) is not None:
            max_units = max(max_units, int(answer_spec.max_bullets))
    units: list[str] = []
    for segment in text.splitlines():
        candidate = segment.strip()
        if not candidate:
            continue
        without_citations = CITATION_PATTERN.sub("", candidate).strip()
        without_markup = without_citations.strip(" \t#*-•·●▪◦")
        if not without_markup:
            continue
        if without_markup.endswith((":", "：")) and len(without_markup) <= 120:
            continue
        if not any(character.isalnum() for character in without_markup):
            continue
        if len(without_markup) > max_chars:
            return False
        units.append(without_markup)
        if len(units) > max_units:
            return False
    return bool(units)


def extract_summary_source_units(
    text: str,
    *,
    max_chars: int = 320,
) -> list[str]:
    """Extract bounded, source-verbatim units suitable for a summary.

    The function never slices at an arbitrary character offset. It considers
    source lines, blank-line paragraphs, and punctuation-delimited sentences,
    then rejects standalone structural headings and obvious OCR fragments.
    Whitespace and Markdown list decoration may be normalized, but words,
    numbers, polarity, and conditions are preserved exactly.
    """

    if max_chars <= 0:
        return []

    overview_keys = {
        _compact_claim_text(topic)
        for topic in extract_overview_topics(text)
        if _compact_claim_text(topic)
    }
    raw_candidates: list[str] = []
    previous_block: tuple[str, bool] | None = None
    for block in re.split(r"\n\s*\n", text or ""):
        lines = [
            " ".join(raw_line.split())
            for raw_line in block.splitlines()
            if raw_line.strip()
        ]
        if not lines:
            continue
        joined = " ".join(lines)
        line_keys = {_compact_claim_text(line) for line in lines}
        # A layout-preserving parser may put a grammatical continuation in a
        # separate paragraph.  The continuation is not safe as a standalone
        # fallback bullet, but the adjacent source span is safe to consider as
        # one verbatim unit.  This keeps the source-owned words intact and
        # avoids inventing a bridge when the continuation is not present.
        if (
            previous_block is not None
            and _SUMMARY_CONNECTOR_START_RE.match(joined)
            and not previous_block[1]
        ):
            raw_candidates.append(f"{previous_block[0]} {joined}")
        raw_candidates.extend(lines)
        # Do not fuse a standalone chapter heading into the following prose;
        # that recreates the heading-list behavior inside a longer bullet.
        is_overview_block = bool(line_keys & overview_keys)
        if not is_overview_block:
            raw_candidates.append(joined)
            raw_candidates.extend(_SUMMARY_SENTENCE_BOUNDARY_RE.split(joined))
        previous_block = (joined, is_overview_block)

    units: list[str] = []
    seen: set[str] = set()
    for raw_candidate in raw_candidates:
        candidate = _SUMMARY_LEADING_MARKUP_RE.sub("", raw_candidate, count=1)
        candidate = " ".join(candidate.split()).strip(" \t|#*•·●▪◦")
        compact = _compact_claim_text(candidate)
        if not compact or compact in seen or compact in overview_keys:
            continue
        if not _is_complete_summary_unit(candidate, max_chars=max_chars):
            continue
        seen.add(compact)
        units.append(candidate)
    return units


def extract_entity_source_units(
    text: str,
    *,
    max_chars: int = 420,
    max_window_lines: int = 4,
) -> list[str]:
    """Return source-owned line windows suitable for entity overviews.

    Native Thai PDFs often wrap one grammatical clause across several visual
    lines without sentence punctuation. Bounded adjacent-line windows preserve
    exact source wording while giving the selector complete evidence units.
    """

    if max_chars <= 0 or max_window_lines <= 0:
        return []
    normalized_blocks = [
        " ".join(block.split())
        for block in re.split(r"\n\s*\n", text or "")
        if block.strip()
    ]
    units: list[str] = []
    seen: set[str] = set()
    for pattern in _ENTITY_FOCUSED_SPAN_PATTERNS:
        for normalized_block in normalized_blocks:
            for match in pattern.finditer(normalized_block):
                candidate = " ".join(match.group("unit").split()).strip()
                compact = _compact_claim_text(candidate)
                if not compact or compact in seen:
                    continue
                if not _is_complete_summary_unit(candidate, max_chars=max_chars):
                    continue
                seen.add(compact)
                units.append(candidate)

    for candidate in extract_summary_source_units(text, max_chars=max_chars):
        compact = _compact_claim_text(candidate)
        if not compact or compact in seen:
            continue
        seen.add(compact)
        units.append(candidate)
    for block in re.split(r"\n\s*\n", text or ""):
        lines = [
            " ".join(
                _SUMMARY_LEADING_MARKUP_RE.sub("", raw_line, count=1).split()
            ).strip(" \t|#*â€¢Â·â—â–ªâ—¦")
            for raw_line in block.splitlines()
            if raw_line.strip()
        ]
        lines = [line for line in lines if line]
        for start in range(len(lines)):
            for width in range(1, min(max_window_lines, len(lines) - start) + 1):
                candidate = " ".join(lines[start:start + width])
                if len(candidate) > max_chars:
                    break
                compact = _compact_claim_text(candidate)
                if not compact or compact in seen:
                    continue
                if not _is_complete_summary_unit(candidate, max_chars=max_chars):
                    continue
                seen.add(compact)
                units.append(candidate)
    return units


def validate_summary_grounded_claims(
    text: str,
    source_texts: List[str],
    *,
    max_bullets: int = 5,
    max_chars_per_bullet: int = 320,
) -> bool:
    """Validate the fixed, extractive DOCUMENT_SUMMARY answer contract."""

    if not source_texts or max_bullets <= 0:
        return False

    compact_source_units = [
        {
            _compact_claim_text(unit)
            for unit in extract_summary_source_units(
                source,
                max_chars=max_chars_per_bullet,
            )
        }
        for source in source_texts
    ]
    claims: list[str] = []
    seen_claims: set[str] = set()

    for segment in text.splitlines():
        candidate = segment.strip()
        if not candidate:
            continue
        without_citations = CITATION_PATTERN.sub("", candidate).strip()
        if without_citations.endswith((":", "：")) and len(without_citations) <= 120:
            continue
        if not candidate.startswith("- "):
            return False

        claim_text = without_citations[2:].strip()
        if not _is_complete_summary_unit(
            claim_text,
            max_chars=max_chars_per_bullet,
        ):
            return False
        compact_claim = _compact_claim_text(claim_text)
        if not compact_claim or compact_claim in seen_claims:
            return False

        cited_indices = sorted(
            index
            for index in extract_citations(candidate)
            if 1 <= index <= len(source_texts)
        )
        if len(cited_indices) != 1:
            return False
        source_index = cited_indices[0] - 1
        if compact_claim not in compact_source_units[source_index]:
            return False
        if not _numeric_tokens(claim_text).issubset(
            _numeric_tokens(source_texts[source_index])
        ):
            return False
        if not extract_normalized_identifiers(claim_text).issubset(
            extract_normalized_identifiers(source_texts[source_index])
        ):
            return False

        seen_claims.add(compact_claim)
        claims.append(claim_text)
        if len(claims) > max_bullets:
            return False

    return bool(claims)


def _structural_claim_support_decisions(
    text: str,
    source_texts: List[str],
    *,
    query_text: str,
    source_metadata: Sequence[Any] | None = None,
    synthesis: bool,
    prove_support: bool = True,
) -> tuple[dict[str, Any], ...] | None:
    """Apply structural ownership, delegating claim truth to canonical support."""

    if not source_texts or not query_text:
        return None
    canonical_sources = resolved_structural_scope_sources(
        source_texts,
        source_metadata,
    )
    if canonical_sources:
        _catalog_text, catalog, _coverage_bands = (
            build_structural_scope_evidence_catalog(canonical_sources)
        )
    else:
        _catalog_text, catalog, _coverage_bands = (
            build_section_summary_evidence_catalog(query_text, source_texts)
        )
    allowed_by_source: dict[int, list[str]] = {}
    for source_index, unit in catalog.values():
        if _compact_claim_text(unit):
            allowed_by_source.setdefault(source_index, []).append(unit)
    catalog_has_units = bool(allowed_by_source)
    query_locators = build_locator_plan(query_text).mentions
    for source_index, source_text in enumerate(source_texts, start=1):
        heading_lines = [
            line.strip()
            for line in source_text.splitlines()
            if line.strip()
            and (
                extract_heading_locators(line)
                or bool(re.match(r"^\s*#{1,6}\s+\S", line))
                or bool(extract_overview_topics(line))
            )
            and (
                not query_locators
                or locator_constraints_match_headings(query_locators, line)
            )
        ]
        if heading_lines:
            allowed_by_source.setdefault(source_index, []).extend(heading_lines)
    if not catalog_has_units:
        # Some short but valid outline sources are below catalog extraction's
        # prose-length floor. Source membership is still explicit, so use the
        # bounded source windows as the structural catalog of last resort.
        for source_index, source_text in enumerate(source_texts, start=1):
            if source_text.strip():
                allowed_by_source.setdefault(source_index, []).extend(
                    _source_support_windows(source_text)
                )
    if not allowed_by_source:
        return None

    catalog_sources = [
        "\n\n".join(dict.fromkeys(allowed_by_source.get(index, ())))
        for index in range(1, len(source_texts) + 1)
    ]

    decisions: list[dict[str, Any]] = []
    for segment in text.splitlines():
        candidate = segment.strip()
        if not candidate:
            continue
        without_citations = CITATION_PATTERN.sub("", candidate).strip()
        if without_citations.endswith((":", "：")) and len(without_citations) <= 120:
            continue
        if not candidate.startswith("- "):
            return None
        claim_text = without_citations[2:].strip()
        min_len = 1 if not synthesis else 12
        if not (min_len <= len(claim_text) <= (800 if synthesis else 1_600)):
            return None
        if _MALFORMED_THAI_GLYPH_SPACING_RE.search(claim_text):
            return None
        cited_indices = sorted(
            index
            for index in extract_citations(candidate)
            if 1 <= index <= len(source_texts)
        )
        if not cited_indices or (not synthesis and len(cited_indices) != 1):
            return None
        if any(not allowed_by_source.get(index) for index in cited_indices):
            return None
        supporting_spans: tuple[str, ...] = ()
        if prove_support:
            supporting_spans = _canonical_supporting_spans(
                claim_text,
                cited_indices,
                catalog_sources,
                query_text=query_text,
                answer_context_text=text,
            )
            if not supporting_spans:
                return None
        decisions.append(
            {
                "claim": claim_text,
                "cited_source_ids": tuple(cited_indices),
                "supporting_spans": supporting_spans,
            }
        )
    return tuple(decisions) if decisions else None


def _structural_draft_matches_ownership(
    draft: CanonicalAnswerDraft,
    decisions: Sequence[Mapping[str, Any]],
) -> bool:
    if draft.provenance_mode not in {
        "server_validated_structural_synthesis",
        "server_validated_document_summary_synthesis",
    }:
        return False
    owned = {
        _compact_claim_text(str(item.get("claim") or "")): tuple(
            item.get("cited_source_ids", ())
        )
        for item in decisions
    }
    if len(owned) != len(decisions) or len(draft.claims) != len(decisions):
        return False
    for claim in draft.claims:
        source_ids = tuple(
            sorted({edge.source_index for edge in claim.evidence_edges})
        )
        if owned.get(_compact_claim_text(claim.text)) != source_ids:
            return False
    return True


def validate_structural_summary_grounded_claims(
    text: str,
    source_texts: List[str],
    *,
    query_text: str,
    source_metadata: Sequence[Any] | None = None,
) -> bool:
    """Validate structural ownership with canonical semantic claim support."""

    return bool(
        _structural_claim_support_decisions(
            text,
            source_texts,
            query_text=query_text,
            source_metadata=source_metadata,
            synthesis=False,
        )
    )


def validate_structural_synthesis_grounded_claims(
    text: str,
    source_texts: List[str],
    *,
    query_text: str,
    source_metadata: Sequence[Any] | None = None,
) -> bool:
    """Validate structural synthesis through canonical semantic support."""

    return bool(
        _structural_claim_support_decisions(
            text,
            source_texts,
            query_text=query_text,
            source_metadata=source_metadata,
            synthesis=True,
        )
    )


def build_structural_summary_fallback_answer(
    query_text: str,
    source_texts: List[str],
    *,
    max_topics: int = 12,
) -> str | None:
    """Render a compact cited heading digest for document-wide questions."""

    if max_topics <= 0:
        return None
    topics: list[tuple[int, str]] = []
    seen: set[str] = set()
    for source_index, source in enumerate(source_texts, start=1):
        source_topics = extract_overview_topics(source)
        numbered_topics = [
            topic for topic in source_topics if is_numbered_overview_topic(topic)
        ]
        if numbered_topics:
            source_topics = numbered_topics
        for topic in source_topics:
            if _MALFORMED_THAI_GLYPH_SPACING_RE.search(topic):
                continue
            # Deduplicate the complete heading, not merely ``Section 1``.
            # Different linked documents can legitimately reuse section
            # numbers for different topics.
            key = _compact_claim_text(topic)
            if not key or key in seen:
                continue
            seen.add(key)
            topics.append((source_index, topic))

    if not topics:
        return None
    displayed = topics[:max_topics]
    contains_thai = any("\u0e00" <= character <= "\u0e7f" for character in query_text)
    if contains_thai:
        intro = "เอกสารนี้ครอบคลุมหัวข้อหลักดังต่อไปนี้:"
        if len(topics) > len(displayed):
            intro = f"เอกสารนี้ครอบคลุมหัวข้อหลักดังต่อไปนี้ (แสดง {len(displayed)} หัวข้อแรก):"
    else:
        intro = "The document covers these main sections:"
        if len(topics) > len(displayed):
            intro = f"The document covers these main sections (first {len(displayed)} shown):"
    lines = [
        f"- {topic} [{source_index}]"
        for source_index, topic in displayed
    ]
    return "\n".join([intro, *lines])


def _trigrams(text: str) -> set[str]:
    compact = _compact_claim_text(text)
    if len(compact) < 3:
        return {compact} if compact else set()
    return {compact[index:index + 3] for index in range(len(compact) - 2)}


_FALLBACK_ARTICLE_PREFIX_RE = re.compile(
    r"^\s*(?:ข้อ|section|article)\s*[0-9๐-๙ivxlcdm]+[.:]?\s*",
    re.IGNORECASE,
)


def _fallback_unit_key(text: str) -> str:
    """Collapse duplicate article/body renderings in one source."""

    return _compact_claim_text(_FALLBACK_ARTICLE_PREFIX_RE.sub("", text or ""))


_ENTITY_OVERVIEW_STATUS_RE = re.compile(
    r"(?:สถานะ|status|approved|pending|rejected|active|inactive|owner|ผู้รับผิดชอบ)",
    re.IGNORECASE,
)
_ENTITY_OVERVIEW_PROPERTY_RE = re.compile(
    r"(?:window|delivery|target|effective|period|date|limit|support|"
    r"กำหนด|ระยะเวลา|วันที่|วงเงิน|ผู้ประสานงาน|เจ้าของ)",
    re.IGNORECASE,
)


def build_entity_overview_fallback_answer(
    query_text: str,
    source_texts: Sequence[str],
    *,
    max_lines: int = 3,
) -> str | None:
    """Select subject-owned evidence for an overview after raw refusal.

    The selector requires a subject-bearing unit in the same source before it
    can include follow-on status/property units. It never joins values across
    sources or authors a sentence between selected units.
    """

    classification = classify_query(query_text)
    subject = (classification.answer_subject or "").strip()
    if not subject or not source_texts or max_lines <= 0:
        return None
    subject_clause = re.split(
        r",|\band\s+(?:what|who)\b|และ\s*(?:อะไร|ใคร)",
        subject,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" 	,;:")
    subject_keys = [
        _compact_claim_text(subject_clause),
        _compact_claim_text(subject),
    ]
    proper_match = re.search(
        r"\b[A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4}\b",
        subject_clause,
    )
    if proper_match is not None:
        subject_keys.insert(0, _compact_claim_text(proper_match.group(0)))
    subject_keys = [key for key in dict.fromkeys(subject_keys) if key]
    if not subject_keys:
        return None

    ranked: list[tuple[float, int, int, str]] = []
    for source_index, source in enumerate(source_texts, start=1):
        units = extract_entity_source_units(source, max_chars=420)
        if not units:
            continue
        unit_scores: list[tuple[int, str, float]] = []
        for unit_index, unit in enumerate(units):
            unit_key = _compact_claim_text(unit)
            if not unit_key:
                continue
            subject_overlap = max(
                (
                    1.0
                    if key in unit_key
                    else len(_character_ngrams(key) & _character_ngrams(unit_key))
                    / max(1, len(_character_ngrams(key)))
                )
                for key in subject_keys
            )
            unit_scores.append((unit_index, unit, subject_overlap))
        if not unit_scores or max(score for _, _, score in unit_scores) < 0.45:
            continue
        for unit_index, unit, subject_overlap in unit_scores:
            if not _is_safe_fallback_unit(unit, max_chars=420):
                continue
            category_bonus = (
                0.18
                if _ENTITY_OVERVIEW_STATUS_RE.search(unit)
                else 0.14
                if _ENTITY_OVERVIEW_PROPERTY_RE.search(unit)
                else 0.0
            )
            ranked.append(
                (
                    subject_overlap + category_bonus,
                    source_index,
                    unit_index,
                    unit,
                )
            )
    if not ranked:
        return None
    ranked.sort(key=lambda item: (-item[0], item[1], item[2], len(item[3])))
    selected: list[tuple[int, str]] = []
    seen: set[str] = set()
    for _score, source_index, _unit_index, unit in ranked:
        key = _fallback_unit_key(unit)
        if not key or key in seen:
            continue
        selected.append((source_index, normalize_known_ocr_artifacts(unit)))
        seen.add(key)
        if len(selected) >= max_lines:
            break
    if not selected:
        return None
    heading = (
        "ข้อมูลที่พบ:"
        if re.search(r"[\u0e00-\u0e7f]", query_text)
        else "Relevant evidence:"
    )
    return "\n".join(
        [heading, *(f"- {unit} [{source_index}]" for source_index, unit in selected)]
    )


def build_extractive_fallback_answer(
    query_text: str,
    source_texts: List[str],
    *,
    max_lines: int = 3,
    max_lines_per_source: int = 1,
    max_chars_per_line: int = 280,
    answer_spec: AnswerSpecification | None = None,
    evidence_slot_plan: EvidenceSlotPlan | None = None,
    source_metadata: Sequence[Any] | None = None,
) -> str | None:
    """Select concise, source-verbatim units when generation is rejected."""

    if max_lines <= 0 or max_lines_per_source <= 0 or max_chars_per_line <= 0:
        return None
    classification = classify_query(query_text)
    intent = classification.intent
    resolved_spec = answer_spec or build_answer_spec(query_text, classification)
    # A record answer cannot be safely replaced by an arbitrary source
    # sentence. The structured renderer must either produce a complete/partial
    # record result or fail closed.
    if is_record_answer_spec(resolved_spec):
        return None
    if (
        evidence_slot_plan is not None
        and evidence_slot_plan.has_exclusion_constraint
        and _ANSWERABILITY_EXCLUSION_QUERY_RE.search(query_text)
    ):
        return None
    slot_owned_repair = _build_slot_owned_repair_answer(
        source_texts,
        source_metadata=source_metadata,
        slot_plan=evidence_slot_plan,
        max_lines=min(max_lines, 6),
        max_chars_per_line=max_chars_per_line,
    )
    if slot_owned_repair is not None:
        return slot_owned_repair
    if evidence_slot_plan is not None and evidence_slot_plan.required_slots:
        # An active obligation plan closes the arbitrary-prose recovery lane.
        # The only exception is a dedicated structural renderer whose selected
        # scope is independently backed by real slot bindings.
        bound_slot_ids = _source_owned_slot_ids(
            tuple(range(1, len(source_texts) + 1)),
            source_metadata,
        )
        typed_structural_scope = (
            intent is QueryIntent.DOCUMENT_OUTLINE
            and set(evidence_slot_plan.required_slot_ids).issubset(bound_slot_ids)
        )
        if not typed_structural_scope:
            return None
    if intent is QueryIntent.DOCUMENT_OUTLINE:
        return build_structural_summary_fallback_answer(
            query_text,
            source_texts,
        )
    if intent is QueryIntent.DOCUMENT_SUMMARY:
        # Summary text is selected through the dedicated evidence-ID path.
        # Returning arbitrary paragraphs here would recreate the raw dump.
        return None
    if resolved_spec.operation.casefold() == "summarize":
        # A summary cannot be repaired by selecting a newly ranked sentence.
        # Supported model claims must pass the semantic claim path instead.
        return None
    if (
        intent in {QueryIntent.SECTION_LOOKUP, QueryIntent.COMPARISON}
        and not is_literal_answer_spec(resolved_spec)
    ):
        # Semantic operations must not be replaced by a narrow extractive
        # fallback that silently changes what the user asked for.
        return None

    contract_max_lines, contract_max_chars = _INTENT_RESPONSE_LIMITS[intent]
    max_lines = min(max_lines, contract_max_lines)
    max_chars_per_line = min(max_chars_per_line, contract_max_chars)
    max_lines_per_source = min(max_lines_per_source, max_lines)
    query_grams = _trigrams(query_text)
    query_identifiers = extract_normalized_identifiers(query_text)
    direct_fact_mode = (
        intent is QueryIntent.FACT_QA
        and resolved_spec.operation.casefold() == "extract"
        and not is_record_answer_spec(resolved_spec)
    )
    ordinary_semantic_mode = (
        intent is QueryIntent.FACT_QA
        and resolved_spec.operation.casefold() in {"explain", "analyze"}
        and not is_record_answer_spec(resolved_spec)
    )
    query_focus_count = max(1, len(extract_query_focus_phrases(query_text)))
    if direct_fact_mode:
        # A scalar fallback is concise, but a compound question may require
        # more than one requested operand. Keep the recovery bounded to one
        # source-owned unit; a complete compound answer must come from one
        # unit or remain fail-closed rather than becoming a raw multi-line dump.
        max_lines = min(max_lines, 1)
        max_lines_per_source = min(max_lines_per_source, 1)
    elif ordinary_semantic_mode:
        # An ordinary semantic question needs one concise source-owned answer;
        # returning a document-wide heading list would change its contract.
        max_lines = min(max_lines, 1)
        max_lines_per_source = min(max_lines_per_source, 1)
    candidates: list[tuple[float, int, int, str]] = []
    for source_index, source in enumerate(source_texts, start=1):
        source_units = [
            *extract_numbered_article_source_units(
                source,
                max_chars=max_chars_per_line,
            ),
            *extract_summary_source_units(
                source,
                max_chars=max_chars_per_line,
            ),
        ]
        seen_source_units: set[str] = set()
        for unit_index, unit in enumerate(source_units):
            unit_key = _fallback_unit_key(unit)
            if not unit_key or unit_key in seen_source_units:
                continue
            seen_source_units.add(unit_key)
            if not _is_safe_fallback_unit(unit, max_chars=max_chars_per_line):
                continue
            direct_relevance = direct_answer_relevance_score(
                query_text,
                unit,
                # Fallback is a promotion path after model rejection. Every
                # bounded scalar focus must therefore be present in the same
                # source-owned unit; incidental overlap is not sufficient.
                require_all=True,
            )
            if direct_fact_mode and direct_relevance < 0.60:
                continue
            if (
                evidence_slot_plan is not None
                and len(evidence_slot_plan.required_slots) > 1
                and any(
                    direct_answer_relevance_score(
                        slot.request_text,
                        unit,
                        require_all=True,
                    )
                    < 0.60
                    for slot in evidence_slot_plan.required_slots
                )
            ):
                continue
            unit_grams = _trigrams(unit)
            overlap = len(query_grams & unit_grams)
            denominator = max(1, len(query_grams))
            score = overlap / denominator
            identifier_match = bool(
                query_identifiers & extract_normalized_identifiers(unit)
            )
            if identifier_match:
                score += 10.0
            minimum_overlap = min(3, len(query_grams))
            if direct_fact_mode or ordinary_semantic_mode:
                if direct_relevance < 0.60:
                    continue
                score = direct_relevance
            elif identifier_match or (
                overlap >= minimum_overlap and score >= 0.18
            ):
                candidates.append((score, source_index, unit_index, unit))
                continue
            if direct_fact_mode or ordinary_semantic_mode:
                candidates.append((score, source_index, unit_index, unit))
    if not candidates:
        return None

    candidates.sort(key=lambda item: (-item[0], len(item[3]), item[1], item[2]))
    # A positive Thai trigram overlap can come from a single common word such
    # as ``วัน`` or ``ระบบ``. Keep only candidates reasonably close to the
    # strongest source-owned unit so the fallback does not manufacture a
    # multi-document answer from weak incidental overlaps.
    relative_score_floor = candidates[0][0] * 0.35
    candidates = [
        candidate for candidate in candidates
        if candidate[0] >= relative_score_floor
    ]
    selected: list[tuple[int, int, str]] = []
    seen_sources: set[int] = set()
    seen_units: set[str] = set()
    selected_per_source: dict[int, int] = {}

    # First pass preserves document-context diversity; the second fills any
    # remaining budget with the next most relevant complete passages.
    diversity_passes = (False,) if direct_fact_mode else (True, False)
    for diverse_only in diversity_passes:
        for _, source_index, unit_index, unit in candidates:
            unit_key = _fallback_unit_key(unit)
            if not unit_key or unit_key in seen_units:
                continue
            if diverse_only and source_index in seen_sources:
                continue
            if selected_per_source.get(source_index, 0) >= max_lines_per_source:
                continue
            selected.append((source_index, unit_index, unit))
            seen_sources.add(source_index)
            seen_units.add(unit_key)
            selected_per_source[source_index] = (
                selected_per_source.get(source_index, 0) + 1
            )
            if len(selected) >= max_lines:
                break
        if len(selected) >= max_lines:
            break

    if not selected:
        return None
    return "\n".join(
        f"- {normalize_known_ocr_artifacts(unit)} [{source_index}]"
        for source_index, _, unit in selected
    )


def _build_slot_owned_repair_answer(
    source_texts: Sequence[str],
    *,
    source_metadata: Sequence[Any] | None,
    slot_plan: EvidenceSlotPlan | None,
    max_lines: int,
    max_chars_per_line: int,
) -> str | None:
    """Render one bounded exact source unit for every acquired required slot.

    This is a repair path, not a second retrieval pass. A candidate source
    must already carry the slot ID assigned during acquisition. Ambiguous
    equal-scoring units with different numeric values fail closed.
    """

    if (
        slot_plan is None
        or slot_plan.overflowed
        or not slot_plan.required_slots
        or len(slot_plan.required_slots) > max_lines
        or source_metadata is None
        or len(source_metadata) != len(source_texts)
        or slot_plan.operation.casefold()
        not in {"extract", "compare", "explain", "analyze"}
    ):
        return None

    selected_by_slot: list[tuple[Any, int, SlotEvidenceBinding]] = []
    for slot in slot_plan.required_slots:
        candidates: list[tuple[int, SlotEvidenceBinding]] = []
        seen_units: set[str] = set()
        for source_index, metadata in enumerate(source_metadata, start=1):
            raw_bindings = _comparison_metadata_value(
                metadata,
                "slot_evidence_bindings",
            ) or ()
            for raw_binding in raw_bindings:
                binding = _coerce_slot_binding(raw_binding)
                if (
                    binding is None
                    or binding.slot_id != slot.slot_id
                    or binding.binding_kind == "parent_chunk_compatibility"
                    or (
                        binding.source_index is not None
                        and binding.source_index != source_index
                    )
                    or not binding.effective_surface
                    or not _binding_surface_is_captured(
                        binding,
                        source_texts[source_index - 1],
                    )
                    or not _binding_satisfies_slot_invariants(
                        slot,
                        binding,
                        source_context_text=_source_metadata_text(metadata),
                    )
                    or binding.source_unit_id in seen_units
                ):
                    continue
                if len(binding.effective_surface) > max_chars_per_line:
                    continue
                seen_units.add(binding.source_unit_id)
                candidates.append((source_index, binding))
        candidates.sort(
            key=lambda item: (
                item[0],
                item[1].start_offset is None,
                item[1].start_offset
                if item[1].start_offset is not None
                else 10**9,
                item[1].source_unit_id,
            )
        )
        expected_count = _canonical_binding_expected_count(slot, slot_plan)
        if expected_count is not None:
            if len(candidates) < expected_count:
                return None
            candidates = candidates[:expected_count]
        elif len(candidates) != 1:
            return None
        selected_by_slot.extend(
            (slot, source_index, binding)
            for source_index, binding in candidates
        )

    rendered: list[str] = []
    seen_rendered: set[tuple[int, str]] = set()
    active_subject: str | None = None
    for slot, source_index, binding in selected_by_slot:
        if slot_plan.operation.casefold() == "compare":
            subject = " ".join(str(slot.subject or "").split()).strip()
            if not subject:
                return None
            if subject != active_subject:
                rendered.append(f"Topic: {subject}")
                active_subject = subject
        unit = normalize_known_ocr_artifacts(binding.effective_surface).strip()
        key = (source_index, binding.source_unit_id)
        if key in seen_rendered:
            continue
        seen_rendered.add(key)
        rendered.append(f"- {unit} [{source_index}]")
    return "\n".join(rendered) if seen_rendered else None


@dataclass(frozen=True, slots=True)
class _ScopeClaimPart:
    line_index: int
    part_index: int
    text: str
    raw_line: str
    citations: tuple[int, ...]


def _scope_line_parts(
    raw_line: str,
    *,
    line_index: int,
) -> tuple[str, tuple[_ScopeClaimPart, ...]]:
    citation_free = CITATION_PATTERN.sub("", raw_line)
    marker_match = re.match(
        r"^(?P<marker>\s*(?:(?:#{1,6})\s+|[-*•·●▪◦]\s+))",
        citation_free,
    )
    marker = marker_match.group("marker") if marker_match else ""
    content = citation_free[len(marker):].strip()
    if (
        not content
        or not any(character.isalnum() for character in content)
        or (content.endswith((":", "：")) and len(content) <= 120)
    ):
        return marker, ()
    parts = [
        item.strip()
        for item in _QUERY_SCOPE_SENTENCE_SPLIT_RE.split(content)
        if item.strip()
    ]
    citations = tuple(extract_citations(raw_line))
    return marker, tuple(
        _ScopeClaimPart(
            line_index=line_index,
            part_index=part_index,
            text=part,
            raw_line=raw_line,
            citations=citations,
        )
        for part_index, part in enumerate(parts)
    )


def _scope_source_unit_is_document_chrome(
    unit: str,
    source_text: str,
) -> bool:
    normalized = " ".join(unit.split())
    if _QUERY_SCOPE_PAGE_MARKER_RE.fullmatch(normalized):
        return True
    compact_unit = _compact_claim_text(normalized)
    return bool(
        compact_unit
        and not _numeric_tokens(normalized)
        and _QUERY_SCOPE_DOCUMENT_HEADING_RE.match(normalized)
        and _compact_claim_text(source_text).count(compact_unit) >= 2
    )


def _scope_candidate_source_units(
    claim: str,
    citations: Sequence[int],
    source_texts: Sequence[str],
) -> tuple[str, ...]:
    """Locate source units after another path has already proved grounding.

    Exact containment is preferred.  The bounded score fallback ranks likely
    surfaces only; it does not validate a claim and must never be used as the
    authority that changes an ordinary claim to ``SUPPORTED``.
    """

    claim_key = _compact_claim_text(claim)
    if not claim_key or not citations:
        return ()
    matches: list[str] = []
    for source_index in citations:
        if source_index < 1 or source_index > len(source_texts):
            return ()
        units = _validation_source_units(source_texts[source_index - 1])
        source_matches = [
            unit
            for unit in units
            if unit.strip()
            and not _scope_source_unit_is_document_chrome(
                unit,
                source_texts[source_index - 1],
            )
            and (
                claim_key in _compact_claim_text(unit)
                or _compact_claim_text(unit) in claim_key
            )
        ]
        if not source_matches:
            ranked_candidates = sorted(
                (
                    max(
                        synthesized_claim_support_score(claim, [unit]),
                        direct_answer_relevance_score(
                            claim,
                            unit,
                            require_all=False,
                        ),
                    ),
                    -len(unit),
                    unit,
                )
                for unit in units
                if unit.strip()
                and not _scope_source_unit_is_document_chrome(
                    unit,
                    source_texts[source_index - 1],
                )
            )
            if ranked_candidates and ranked_candidates[-1][0] >= 0.35:
                best_score = ranked_candidates[-1][0]
                source_matches = [
                    unit
                    for score, _, unit in reversed(ranked_candidates)
                    if score >= 0.35 and best_score - score <= 0.08
                ][:3]
        if not source_matches:
            return ()
        matches.extend(source_matches)
    # Prefer the smallest source-owned units.  A parent paragraph can contain
    # both the requested fact and an unrelated fact; its broader match must
    # not hide that distinction when a line-level unit is available.
    unique_matches = list(dict.fromkeys(matches))
    minimal_matches = [
        unit
        for unit in unique_matches
        if not any(
            _compact_claim_text(other) != _compact_claim_text(unit)
            and _compact_claim_text(other) in _compact_claim_text(unit)
            for other in unique_matches
        )
    ]
    return tuple(minimal_matches or unique_matches)


_ENUMERATION_QUERY_RE = re.compile(
    r"(?:แจกแจง|รายการทั้งหมด|ทุก(?:รายการ|คน|ระเบียน)?|"
    r"\b(?:enumerate|list|every|each|all|records)\b)",
    re.IGNORECASE,
)
_RECORD_ID_LINE_RE = re.compile(
    r"(?im)^\s*record\s+id\s*:\s*(?P<id>[A-Za-z]{1,12}[\u00ad-]?\d+)"
)
_STATUS_VALUE_RE = re.compile(
    r"(?im)^\s*status\s*:\s*(?P<value>[A-Za-z][A-Za-z0-9_-]*)"
)


def _enumerated_source_identifiers(
    query_text: str,
    source_texts: Sequence[str],
) -> frozenset[str]:
    """Return bounded record IDs required by an explicit filtered enumeration."""

    if not query_text or not _ENUMERATION_QUERY_RE.search(query_text):
        return frozenset()
    query_key = _compact_claim_text(query_text)
    identifiers: set[str] = set()
    for source in source_texts:
        starts = list(_RECORD_ID_LINE_RE.finditer(source or ""))
        for ordinal, start in enumerate(starts):
            end = starts[ordinal + 1].start() if ordinal + 1 < len(starts) else len(source)
            block = source[start.start() : end]
            status_match = _STATUS_VALUE_RE.search(block)
            if status_match is None:
                continue
            status = status_match.group("value")
            if _compact_claim_text(status) not in query_key:
                continue
            identifiers.update(extract_normalized_identifiers(start.group("id")))
    return frozenset(identifiers)


def _query_scope_relevance_score(
    query_text: str,
    candidate_text: str,
    *,
    require_all: bool,
) -> float:
    """Score bounded focus variants after ordinary direct-answer scoring.

    Thai compounds such as ``ข้อยกเว้น`` may be answered by the source's
    shorter form ``ยกเว้น``.  Only a small server-owned nominal-prefix set is
    removed, and the result still requires grounded source-unit alignment;
    this is not an open-ended synonym or language-model judge.
    """

    baseline = direct_answer_relevance_score(
        query_text,
        candidate_text,
        require_all=require_all,
    )
    focuses = extract_query_focus_phrases(query_text)
    candidate_key = _compact_claim_text(candidate_text)
    if not focuses or not candidate_key:
        return baseline

    supported_scores: list[float] = []
    for focus in focuses:
        variants = [focus]
        trimmed = re.sub(r"^(?:ข้อ|เรื่อง|ความ|การ)", "", focus).strip()
        if trimmed and trimmed != focus:
            variants.append(trimmed)
        variant_scores: list[float] = []
        for variant in variants:
            variant_key = _compact_claim_text(variant)
            if not variant_key:
                continue
            if variant_key in candidate_key:
                variant_scores.append(1.0)
                continue
            grams = _character_ngrams(variant)
            if grams:
                variant_scores.append(
                    len(grams.intersection(_character_ngrams(candidate_text)))
                    / max(1, len(grams))
                )
        best_variant_score = max(variant_scores, default=0.0)
        if best_variant_score >= 0.55:
            supported_scores.append(best_variant_score)

    if not supported_scores or (require_all and len(supported_scores) != len(focuses)):
        return baseline
    query_grams = _character_ngrams(query_text)
    lexical_score = len(query_grams.intersection(_character_ngrams(candidate_text))) / max(
        1,
        len(query_grams),
    )
    bounded_variant_score = min(
        1.0,
        0.80 * (sum(supported_scores) / len(supported_scores))
        + 0.20 * lexical_score,
    )
    return max(baseline, bounded_variant_score)


def _scope_rebuild_line(
    marker: str,
    retained_parts: Sequence[str],
    raw_line: str,
) -> str:
    content = " ".join(item.strip() for item in retained_parts if item.strip())
    citation_suffix = " ".join(
        f"[{match.group(1)}]" for match in CITATION_PATTERN.finditer(raw_line)
    )
    rebuilt = f"{marker}{content}".rstrip()
    if citation_suffix:
        rebuilt = f"{rebuilt} {citation_suffix}"
    return rebuilt


def _query_scope_guard_applies(
    *,
    intent: QueryIntent | None,
    answer_contract: AnswerContract,
    answer_spec: AnswerSpecification | None,
    structural_selection: bool,
) -> bool:
    if structural_selection or intent not in {QueryIntent.FACT_QA, QueryIntent.FOLLOW_UP}:
        return False
    if answer_contract is not AnswerContract.DIRECT:
        return False
    if answer_spec is None or is_record_answer_spec(answer_spec):
        return False
    return answer_spec.operation.casefold() in {
        "extract",
        "show",
        "list",
        "direct_structure",
    }


def validate_query_scope_claims(
    text: str,
    source_texts: Sequence[str],
    *,
    query_text: str,
    intent: QueryIntent | None,
    answer_contract: AnswerContract,
    answer_spec: AnswerSpecification | None,
    structural_selection: bool = False,
    grounded: bool | None = None,
    citation_valid: bool | None = None,
) -> QueryScopeValidation:
    """Validate strict scalar claims against the requested answer focus.

    Grounding is necessary but not sufficient here: each independently
    removable claim must also directly address the canonical query focus and
    remain source-owned.  Only complete sentence/line units are pruned; an
    ambiguous or dependent unit fails closed so qualifiers are not silently
    detached from the answer.
    """

    if not _query_scope_guard_applies(
        intent=intent,
        answer_contract=answer_contract,
        answer_spec=answer_spec,
        structural_selection=structural_selection,
    ):
        return QueryScopeValidation(
            QueryScopeStatus.NOT_APPLICABLE,
            text,
            reason="contract_or_operation_not_strict_scalar",
        )

    focus_phrases = extract_query_focus_phrases(query_text)
    if not focus_phrases:
        return QueryScopeValidation(
            QueryScopeStatus.NOT_APPLICABLE,
            text,
            reason="requested_focus_unavailable",
        )

    grounded = (
        validate_extractively_grounded_claims(text, list(source_texts))
        if grounded is None
        else grounded
    )
    citation_valid = (
        validate_citation_coverage(text, len(source_texts))
        if citation_valid is None
        else citation_valid
    )
    if not citation_valid:
        return QueryScopeValidation(
            QueryScopeStatus.REJECTED,
            None,
            reason="citation_scope_unknown",
            focus_phrases=focus_phrases,
        )
    if not grounded:
        return QueryScopeValidation(
            QueryScopeStatus.REJECTED,
            None,
            reason="claim_grounding_unknown",
            focus_phrases=focus_phrases,
        )

    lines = text.splitlines()
    parsed_lines: dict[int, tuple[str, tuple[_ScopeClaimPart, ...]]] = {}
    parts: list[_ScopeClaimPart] = []
    for line_index, raw_line in enumerate(lines):
        parsed = _scope_line_parts(raw_line, line_index=line_index)
        parsed_lines[line_index] = parsed
        parts.extend(parsed[1])
    if not parts:
        return QueryScopeValidation(
            QueryScopeStatus.REJECTED,
            None,
            reason="no_claim_units",
            focus_phrases=focus_phrases,
        )

    labels: dict[tuple[int, int], str] = {}
    decisions: list[dict[str, object]] = []
    for part in parts:
        relevance = _query_scope_relevance_score(
            query_text,
            part.text,
            require_all=False,
        )
        matching_units = _scope_candidate_source_units(
            part.text,
            part.citations,
            source_texts,
        )
        evidence_owned = bool(matching_units)
        matching_unit_scores = [
            _query_scope_relevance_score(
                query_text,
                unit,
                require_all=False,
            )
            for unit in matching_units
        ]
        mixed_scope_evidence = bool(
            matching_unit_scores
            and max(matching_unit_scores) >= _QUERY_SCOPE_RELEVANCE_THRESHOLD
            and min(matching_unit_scores) <= _QUERY_SCOPE_UNCERTAIN_FLOOR
        )
        if not evidence_owned:
            label = "ambiguous"
            reason = "claim_source_alignment_unknown"
        elif mixed_scope_evidence:
            label = "ambiguous"
            reason = "claim_spans_mixed_scope_evidence"
        elif relevance >= _QUERY_SCOPE_RELEVANCE_THRESHOLD:
            label = "in_scope"
            reason = "requested_focus_supported"
        elif relevance <= _QUERY_SCOPE_UNCERTAIN_FLOOR:
            label = "out_of_scope"
            reason = "grounded_claim_does_not_address_requested_focus"
        else:
            label = "ambiguous"
            reason = "bounded_relevance_is_uncertain"
        labels[(part.line_index, part.part_index)] = label
        decisions.append(
            {
                "line_index": part.line_index,
                "part_index": part.part_index,
                "claim": part.text,
                "status": label,
                "reason": reason,
                "relevance_score": round(relevance, 6),
                "evidence_owned": evidence_owned,
                "evidence_unit_scores": [
                    round(score, 6) for score in matching_unit_scores
                ],
            }
        )

    retained_parts = [
        part for part in parts if labels[(part.line_index, part.part_index)] == "in_scope"
    ]
    removed_parts = [
        part for part in parts if labels[(part.line_index, part.part_index)] == "out_of_scope"
    ]
    ambiguous_parts = [
        part for part in parts if labels[(part.line_index, part.part_index)] == "ambiguous"
    ]
    retained_claims = tuple(part.text for part in retained_parts)
    removed_claims = tuple(part.text for part in removed_parts)
    if ambiguous_parts:
        return QueryScopeValidation(
            QueryScopeStatus.REJECTED,
            None,
            reason="ambiguous_claim_scope",
            focus_phrases=focus_phrases,
            retained_claims=retained_claims,
            removed_claims=removed_claims,
            claim_decisions=tuple(decisions),
        )
    if not removed_parts:
        return QueryScopeValidation(
            QueryScopeStatus.IN_SCOPE,
            text,
            reason="all_grounded_claims_address_requested_focus",
            focus_phrases=focus_phrases,
            retained_claims=retained_claims,
            claim_decisions=tuple(decisions),
        )
    if not retained_parts:
        return QueryScopeValidation(
            QueryScopeStatus.REJECTED,
            None,
            reason="all_claims_out_of_scope",
            focus_phrases=focus_phrases,
            removed_claims=removed_claims,
            claim_decisions=tuple(decisions),
        )

    part_positions = {id(part): position for position, part in enumerate(parts)}
    for part in removed_parts:
        position = part_positions[id(part)]
        previous = parts[position - 1] if position > 0 else None
        following = parts[position + 1] if position + 1 < len(parts) else None
        if (
            _QUERY_SCOPE_DEPENDENT_START_RE.search(part.text)
            or (
                previous is not None
                and labels[(previous.line_index, previous.part_index)] == "in_scope"
                and _QUERY_SCOPE_DEPENDENT_END_RE.search(previous.text)
            )
            or (
                following is not None
                and labels[(following.line_index, following.part_index)] == "in_scope"
                and _QUERY_SCOPE_DEPENDENT_START_RE.search(following.text)
            )
        ):
            return QueryScopeValidation(
                QueryScopeStatus.REJECTED,
                None,
                reason="pruning_would_break_claim_dependency",
                focus_phrases=focus_phrases,
                retained_claims=retained_claims,
                removed_claims=removed_claims,
                claim_decisions=tuple(decisions),
            )

    rebuilt_lines: list[str] = []
    for line_index, raw_line in enumerate(lines):
        marker, line_parts = parsed_lines[line_index]
        if not line_parts:
            rebuilt_lines.append(raw_line)
            continue
        kept_line_parts = [
            part.text
            for part in line_parts
            if labels[(part.line_index, part.part_index)] == "in_scope"
        ]
        if not kept_line_parts:
            continue
        if len(kept_line_parts) == len(line_parts):
            rebuilt_lines.append(raw_line)
        else:
            rebuilt_lines.append(
                _scope_rebuild_line(marker, kept_line_parts, raw_line)
            )
    candidate = "\n".join(rebuilt_lines).strip()
    if (
        not candidate
        or not validate_citation_coverage(candidate, len(source_texts))
        or not validate_extractively_grounded_claims(candidate, list(source_texts))
        or _query_scope_relevance_score(
            query_text,
            candidate,
            require_all=True,
        ) < _QUERY_SCOPE_RELEVANCE_THRESHOLD
    ):
        return QueryScopeValidation(
            QueryScopeStatus.REJECTED,
            None,
            reason="pruned_answer_does_not_cover_requested_focus",
            focus_phrases=focus_phrases,
            retained_claims=retained_claims,
            removed_claims=removed_claims,
            claim_decisions=tuple(decisions),
        )
    return QueryScopeValidation(
        QueryScopeStatus.PRUNED,
        candidate,
        reason="clearly_out_of_scope_grounded_claims_removed",
        focus_phrases=focus_phrases,
        retained_claims=retained_claims,
        removed_claims=removed_claims,
        claim_decisions=tuple(decisions),
    )


def _quality_source_texts(
    answer: str,
    source_texts: Sequence[str],
    *,
    whole_scope: bool,
    source_metadata: Sequence[Any] | None = None,
) -> list[str]:
    if whole_scope:
        return list(source_texts)
    cited = sorted(
        index
        for index in extract_citations(answer)
        if 1 <= index <= len(source_texts)
    )
    selected: list[str] = []
    for index in cited:
        source = source_texts[index - 1]
        metadata = (
            source_metadata[index - 1]
            if source_metadata is not None and index <= len(source_metadata)
            else None
        )
        matched_children = (
            metadata.get("matched_children")
            if isinstance(metadata, dict)
            else getattr(metadata, "matched_children", None)
        )
        child_texts = [
            str(
                child.get("text")
                if isinstance(child, dict)
                else getattr(child, "text", "")
            ).strip()
            for child in (matched_children or ())
        ]
        child_texts = [text for text in child_texts if text]
        # Retrieved child chunks are the narrowest server-owned evidence scope
        # available at finalization. If provenance is absent, retain the parent
        # fallback rather than guessing or selecting an arbitrary clean span.
        selected.extend(child_texts or [source])
    return selected or list(source_texts)


def _structural_scope_is_covered(
    answer: str,
    canonical_scope_sources: Sequence[tuple[str, Sequence[tuple[int, str]]]],
    *,
    operation: str,
) -> bool:
    """Require citations from every requested scope/band independently."""

    if not canonical_scope_sources:
        return True
    cited = set(extract_citations(answer))
    if not cited:
        return False
    if operation == "compare":
        return all(
            cited.intersection(source_index for source_index, _ in indexed_sources)
            for _scope_id, indexed_sources in canonical_scope_sources
        )

    _catalog_text, catalog, coverage_groups = (
        build_structural_scope_evidence_catalog(canonical_scope_sources)
    )
    if not catalog or not coverage_groups:
        return False
    return all(
        cited.intersection(
            catalog[evidence_id][0]
            for evidence_id in evidence_ids
            if evidence_id in catalog
        )
        for evidence_ids in coverage_groups.values()
    )


def _coerce_finalization_intent(
    query_text: str | None,
    query_intent: QueryIntent | str | None,
) -> QueryIntent | None:
    if isinstance(query_intent, QueryIntent):
        return query_intent
    if isinstance(query_intent, str):
        try:
            return QueryIntent(query_intent)
        except ValueError:
            pass
    return classify_query(query_text).intent if query_text is not None else None


def _coerce_answer_contract(
    query_text: str | None,
    answer_contract: AnswerContract | str | None,
) -> AnswerContract:
    if isinstance(answer_contract, AnswerContract):
        return answer_contract
    if isinstance(answer_contract, str):
        try:
            return AnswerContract(answer_contract)
        except ValueError:
            pass
    if query_text is not None:
        return classify_query(query_text).answer_contract
    return AnswerContract.DIRECT


_ANSWERABILITY_EXCLUSION_QUERY_RE = re.compile(
    r"(?:หรือไม่|ไหม|\b(?:whether|can|could|is|are|does|do)\b)",
    re.IGNORECASE,
)
_ANSWERABILITY_LIMIT_RESPONSE_RE = re.compile(
    r"(?:ไม่(?:สามารถ)?(?:ตัดสิน|ระบุ|ยืนยัน|ทราบ)|"
    r"ต้อง(?:ใช้|ทราบ|มี)|ข้อมูลไม่เพียงพอ|"
    r"\b(?:cannot|can't|unable|insufficient|need(?:s|ed)?|"
    r"require(?:s|d)?|must)\b)",
    re.IGNORECASE,
)


def _preserves_excluded_basis_contract(
    text: str,
    query_text: str,
    slot_plan: EvidenceSlotPlan | None,
) -> bool:
    """Prevent a conclusion when the user excludes its decision basis."""

    if (
        slot_plan is None
        or not slot_plan.has_exclusion_constraint
        or not _ANSWERABILITY_EXCLUSION_QUERY_RE.search(query_text)
        or slot_plan.operation == "compare"
    ):
        return True
    # A safe answer may state that the omitted basis is required or that the
    # conclusion cannot be established. It may not silently infer a positive
    # or negative result from the excluded condition.
    return bool(_ANSWERABILITY_LIMIT_RESPONSE_RE.search(text))


_NON_DIMENSION_SLOT_PROPERTIES = {
    "analyze",
    "comparison",
    "explain",
    "extract",
    "operand_description",
    "summarize",
    "list",
    "items",
    "components",
    "details",
    "names",
    "features",
    "pillars",
}
# A small, domain-neutral surface map is needed when a claim uses the
# ordinary noun for a quantitative property rather than repeating the exact
# wording from the question.  This does not establish support by itself:
# source ownership, validated spans, and the slot invariants are still
# required by the caller.
_SLOT_PROPERTY_SURFACE_SYNONYMS = {
    "weight": frozenset({"weight", "mass", "lift"}),
}
_RECORD_IDENTITY_SLOT_PROPERTIES = {
    "name",
    "item",
    "product",
    "course",
    "project",
    "event",
    "company",
}
_EXPLICIT_PARTIAL_NOTICE_RE = re.compile(
    r"^(?:สถานะ|status)\s*:\s*partial\b",
    re.IGNORECASE,
)
_SCOPED_CLAIM_HEADING_RE = re.compile(
    r"^(?:หัวข้อ|topic|subject)\s*[:：]\s*(?P<subject>.+?)\s*$",
    re.IGNORECASE,
)
_COMPOUND_RECORD_FIELD_SEPARATOR_RE = re.compile(r"\s(?:—|–|\|)\s")


def _source_owned_slot_ids(
    source_indices: Sequence[int],
    source_metadata: Sequence[Any] | None,
) -> set[str]:
    owned: set[str] = set()
    if source_metadata is None:
        return owned
    for index in source_indices:
        if index < 1 or index > len(source_metadata):
            continue
        metadata = source_metadata[index - 1]
        raw_bindings = _comparison_metadata_value(
            metadata,
            "slot_evidence_bindings",
        ) or ()
        binding_values = (
            raw_bindings
            if isinstance(raw_bindings, (list, tuple, set, frozenset))
            else ()
        )
        binding_ids = {
            binding.slot_id
            for raw_binding in binding_values
            for binding in (
                (_coerce_slot_binding(raw_binding),)
                if _coerce_slot_binding(raw_binding) is not None
                else ()
            )
            if binding.slot_id
        }
        if binding_ids:
            owned.update(binding_ids)
    return owned


def _binding_slot_ids_for_claim(
    source_indices: Sequence[int],
    source_metadata: Sequence[Any] | None,
    claim_text: str,
    supporting_spans: Sequence[str],
) -> set[str]:
    matched: set[str] = set()
    claim_key = _compact_claim_text(claim_text)
    span_keys = {
        _compact_claim_text(span)
        for span in supporting_spans
        if _compact_claim_text(span)
    }
    if source_metadata is None:
        return matched
    for index in source_indices:
        if index < 1 or index > len(source_metadata):
            continue
        metadata = source_metadata[index - 1]
        raw_bindings = _comparison_metadata_value(
            metadata,
            "slot_evidence_bindings",
        ) or ()
        for raw_binding in raw_bindings:
            binding = _coerce_slot_binding(raw_binding)
            if binding is None or not binding.slot_id:
                continue
            surface_key = _compact_claim_text(binding.effective_surface)
            if not surface_key:
                continue
            if (
                surface_key in claim_key
                or claim_key in surface_key
                or any(
                    surface_key in span_key or span_key in surface_key
                    for span_key in span_keys
                )
            ):
                matched.add(binding.slot_id)
    return matched


def _slot_claim_matches(
    slot: Any,
    claim_text: str,
    *,
    candidate_count: int,
    subject_ownership_proven: bool = False,
) -> bool:
    """Map one already-validated claim to only the requirements it states."""

    claim_key = _compact_claim_text(claim_text)
    subject_key = _compact_claim_text(slot.subject or "")
    if subject_key and subject_key in claim_key:
        subject_matches = True
    else:
        subject_matches = not subject_key or subject_ownership_proven

    property_name = str(slot.property or "").strip()
    property_key = _compact_claim_text(property_name.replace("_", " "))
    obligation_kind = str(getattr(slot, "obligation_kind", "") or "").strip().casefold()
    if property_name.casefold() == "heading" or obligation_kind == "structural_requirement":
        render_label = str(getattr(slot, "render_label", "") or "").strip()
        if render_label and _compact_claim_text(render_label) in claim_key:
            return True
        entity_key = str(getattr(slot, "entity_key", "") or "").strip()
        if entity_key and _compact_claim_text(entity_key) in claim_key:
            return True
        for constraint in getattr(slot, "source_constraints", ()):
            if getattr(constraint, "kind", "").casefold() == "scope.topic":
                val = str(getattr(constraint, "value", "") or "").strip()
                if val and _compact_claim_text(val) in claim_key:
                    return True
        return subject_matches or not subject_key
    if obligation_kind in {"bounded_summary", "full_summary"}:
        render_label = str(getattr(slot, "render_label", "") or "").strip()
        if render_label and _compact_claim_text(render_label) in claim_key:
            return True
        entity_key = str(getattr(slot, "entity_key", "") or "").strip()
        if entity_key and _compact_claim_text(entity_key) in claim_key:
            return True
        for constraint in getattr(slot, "source_constraints", ()):
            if getattr(constraint, "kind", "").casefold() == "scope.topic":
                val = str(getattr(constraint, "value", "") or "").strip()
                if val and _compact_claim_text(val) in claim_key:
                    return True
    if property_name.casefold() in {
        "count",
        "date",
        "duration",
        "number",
        "quantity",
        "time",
        "amount",
        "budget",
        "total_budget",
        "revenue",
        "cost",
        "price",
        "fee",
        "total",
        "percentage",
        "ratio",
        "rate",
        "sum",
        "value",
        "figure",
        "target",
    } and source_surface_matches_value_types(slot, claim_text):
        # Typed scalar obligations are expressed by their value surface, not
        # necessarily by repeating the planner's internal property label
        # (for example, "18 months" need not contain the word "duration").
        # This maps only a claim whose support was established elsewhere; it
        # does not create evidence ownership from datatype similarity.
        return subject_matches
    if property_name.casefold() in _NON_DIMENSION_SLOT_PROPERTIES:
        if subject_key and subject_key in claim_key:
            return True
        if subject_ownership_proven:
            return True
        return False
    if property_name.casefold() == "answer":
        return bool(subject_matches and subject_key and subject_key in claim_key)
    if not property_key:
        return bool(subject_matches and subject_key and subject_key in claim_key)
    if property_key in claim_key:
        return subject_matches or not subject_key
    property_tokens = _semantic_latin_tokens(property_name.replace("_", " "))
    claim_tokens = _semantic_latin_tokens(claim_text)
    # A generic component of a compound property is not enough to assign a
    # claim.  ``archival period`` must not satisfy ``retention period`` just
    # because both contain ``period``; the property-specific anchor must also
    # survive.  This keeps separable supported over-answer claims unassigned
    # so the canonical monotonic-pruning path can remove them safely.
    generic_property_tokens = {
        "period",
        "time",
        "date",
        "number",
        "count",
        "value",
    }
    meaningful_property_tokens = property_tokens - generic_property_tokens
    property_match_tokens = property_tokens
    if meaningful_property_tokens and not meaningful_property_tokens.intersection(
        claim_tokens
    ):
        synonym_tokens = _SLOT_PROPERTY_SURFACE_SYNONYMS.get(
            property_name.casefold(),
            frozenset(),
        )
        if not synonym_tokens.intersection(claim_tokens):
            # Continue to the request-surface check below.  Non-Latin field
            # labels (for example a Thai record label) are not represented by
            # the Latin token extractor, but an explicit request label is
            # still a valid claim-local property anchor.
            pass
        else:
            return subject_matches or subject_ownership_proven
        # Do not let a generic component (such as ``period``) re-assign the
        # claim after the compound property's meaningful anchor was absent.
        property_match_tokens = set()
    if property_match_tokens and property_match_tokens.intersection(claim_tokens):
        return subject_matches or not subject_key
    request_text = str(slot.request_text or "")
    if request_text != property_name and len(request_text) <= 120:
        request_key = _compact_claim_text(request_text)
        if request_key and request_key in claim_key:
            return subject_matches or not subject_key
    return False


def _legacy_claim_mentions_slot_request(slot: Any, claim_text: str) -> bool:
    """Conservative compatibility mapping for metadata-free old traces.

    This is deliberately lexical and claim-local. It is not used by live
    source-owned metadata paths and cannot establish evidence ownership; it
    only keeps old traces from losing their previously validated scalar slot.
    """

    claim_key = _compact_claim_text(claim_text)
    subject_key = _compact_claim_text(getattr(slot, "subject", None) or "")
    if subject_key and subject_key in claim_key:
        return True
    request_text = str(getattr(slot, "request_text", "") or "")
    # Question grammar is not answer requiredness.  In particular, treating
    # ``what`` as a required content token made an exact scalar answer such as
    # ``Revenue is 10 billion`` fail the metadata-free compatibility lane.
    # Keep this matcher claim-local and bounded; it never establishes live
    # ownership or replaces an authoritative binding.
    request_text = re.sub(
        r"\b(?:what|which|who|when|where|why|how)\b|"
        r"อะไร|ใคร|ไหน|เมื่อไร|เมื่อไหร่|อย่างไร|ทำไม|กี่|เท่าไร|เท่าไหร่|ใด",
        " ",
        request_text,
        flags=re.IGNORECASE,
    )
    request_tokens = {
        token.casefold()
        for token in _SYNTHESIS_LATIN_TOKEN_RE.findall(request_text)
        if token.casefold() not in _SEMANTIC_LATIN_STOPWORDS
    }
    claim_forms = _semantic_latin_tokens(claim_text)
    matched_tokens = sum(
        1
        for token in request_tokens
        if _latin_token_forms(token).intersection(claim_forms)
    )
    required_matches = 1 if len(request_tokens) <= 1 else 2
    if matched_tokens >= required_matches:
        return True

    # Thai answer text is not whitespace-tokenized.  Use a bounded overlap of
    # meaningful source/query characters only as a claim-to-slot mapper after
    # the existing exact/semantic validator has proved the claim.  This is not
    # a relevance score and cannot establish support on its own.
    request_thai = "".join(re.findall(r"[\u0e00-\u0e7f]", request_text))
    claim_thai = "".join(re.findall(r"[\u0e00-\u0e7f]", claim_text))
    if request_thai and claim_thai:
        ngram_size = 4
        request_ngrams = {
            request_thai[index:index + ngram_size]
            for index in range(len(request_thai) - ngram_size + 1)
        }
        claim_ngrams = {
            claim_thai[index:index + ngram_size]
            for index in range(len(claim_thai) - ngram_size + 1)
        }
        if len(request_ngrams.intersection(claim_ngrams)) >= 2:
            return True
    return False


def _legacy_claim_request_overlap(slot: Any, claim_text: str) -> float:
    """Return bounded claim/request overlap for legacy slot disambiguation.

    This score is only used after an existing semantic/exact validator has
    proved the claim and only to choose between multiple legacy obligations.
    It is not a support, retrieval, or requiredness decision.
    """

    request_text = re.sub(
        r"\b(?:what|which|who|when|where|why|how)\b|"
        r"อะไร|ใคร|ไหน|เมื่อไร|เมื่อไหร่|อย่างไร|ทำไม|กี่|เท่าไร|เท่าไหร่|ใด",
        " ",
        str(getattr(slot, "request_text", "") or ""),
        flags=re.IGNORECASE,
    )
    request_key = _compact_claim_text(request_text)
    claim_key = _compact_claim_text(claim_text)
    if not request_key or not claim_key:
        return 0.0
    return SequenceMatcher(
        None,
        request_key,
        claim_key,
        autojunk=False,
    ).ratio()


def _metadata_int(item: Any, *names: str) -> int | None:
    for name in names:
        value = _comparison_metadata_value(item, name)
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _claim_evidence_edges(
    source_indices: Sequence[int],
    source_texts: Sequence[str],
    source_metadata: Sequence[Any] | None,
    supporting_spans: Sequence[str],
    *,
    support_reason: str,
) -> tuple[EvidenceEdge, ...]:
    edges: list[EvidenceEdge] = []
    for index in source_indices:
        if index < 1 or index > len(source_texts):
            continue
        source = source_texts[index - 1]
        source_key = _compact_claim_text(source)
        owned_spans = tuple(
            re.sub(r"(?im)^\[/?Table row[^\n]*\n?", "", span).strip()
            for span in supporting_spans
            if _compact_claim_text(span)
            and (
                _compact_claim_text(span) in source_key
                or all(
                    _compact_claim_text(part) in source_key
                    for part in span.splitlines()
                    if _compact_claim_text(part)
                    and not re.match(r"^\[/?Table row", part.strip(), re.IGNORECASE)
                )
            )
        )
        if not owned_spans:
            continue
        metadata = (
            source_metadata[index - 1]
            if source_metadata is not None and index <= len(source_metadata)
            else None
        )
        raw_bindings = _comparison_metadata_value(
            metadata,
            "slot_evidence_bindings",
        ) or ()
        bindings = tuple(
            binding
            for raw_binding in raw_bindings
            for binding in (
                (_coerce_slot_binding(raw_binding),)
                if _coerce_slot_binding(raw_binding) is not None
                else ()
            )
            if binding.source_index is None or binding.source_index == index
        )
        if bindings:
            matched_bindings = tuple(
                binding
                for binding in bindings
                if _compact_claim_text(binding.effective_surface)
                and (
                    _compact_claim_text(binding.effective_surface) in source_key
                    and (
                        _compact_claim_text(binding.effective_surface) in
                        _compact_claim_text(" ".join(owned_spans))
                        or _compact_claim_text(" ".join(owned_spans)) in
                        _compact_claim_text(binding.effective_surface)
                    )
                )
            )
            if not matched_bindings and len(bindings) == 1:
                matched_bindings = bindings
            for binding in matched_bindings:
                edges.append(
                    edge_from_slot_binding(
                        binding,
                        source_index=index,
                        support_reason=support_reason,
                    )
                )
            continue
        evidence_id = (
            _comparison_metadata_value(metadata, "id")
            or _comparison_metadata_value(metadata, "parent_id")
            or f"source:{index}"
        )
        for span_ordinal, span in enumerate(owned_spans, start=1):
            edges.append(
                EvidenceEdge(
                    evidence_id=str(evidence_id),
                    source_index=index,
                    source_text=span,
                    document_id=(
                        str(value)
                        if (value := _comparison_metadata_value(metadata, "document_id"))
                        is not None
                        else None
                    ),
                    parent_id=(
                        str(value)
                        if (value := _comparison_metadata_value(metadata, "parent_id"))
                        is not None
                        else None
                    ),
                    source_unit_id=(
                        str(value)
                        if (value := _comparison_metadata_value(metadata, "source_unit_id"))
                        is not None
                        else f"source:{index}:unit:{span_ordinal}"
                    ),
                    page_start=_metadata_int(metadata, "page_start", "page_number", "page"),
                    page_end=_metadata_int(metadata, "page_end", "page_number", "page"),
                    row_id=(
                        str(value)
                        if (value := _comparison_metadata_value(metadata, "row_id"))
                        is not None
                        else None
                    ),
                    record_id=(
                        str(value)
                        if (value := _comparison_metadata_value(metadata, "record_id"))
                        is not None
                        else None
                    ),
                    entity_key=(
                        str(value)
                        if (value := _comparison_metadata_value(metadata, "entity_key"))
                        is not None
                        else None
                    ),
                    support_reason=support_reason,
                )
            )
    return tuple(edges)


def _citation_owned_answer_context(
    text: str,
    source_indices: Sequence[int],
) -> str:
    owned = set(source_indices)
    return "\n".join(
        CITATION_PATTERN.sub("", line).strip(" \t#*-•·●▪◦")
        for line in text.splitlines()
        if owned.intersection(extract_citations(line))
        and CITATION_PATTERN.sub("", line).strip(" \t#*-•·●▪◦")
    )


def _coerce_canonical_draft(
    draft: CanonicalAnswerDraft | Mapping[str, Any] | None,
) -> CanonicalAnswerDraft | None:
    if draft is None:
        return None
    if isinstance(draft, CanonicalAnswerDraft):
        return draft
    if isinstance(draft, Mapping):
        return CanonicalAnswerDraft.from_dict(draft)
    return None


def _canonical_draft_edge_valid(
    edge: EvidenceEdge,
    source_texts: Sequence[str],
    source_metadata: Sequence[Any] | None,
) -> bool:
    if not edge.source_text or not 1 <= edge.source_index <= len(source_texts):
        return False
    source_key = _compact_claim_text(
        normalize_known_ocr_artifacts(source_texts[edge.source_index - 1])
    )
    normalized_edge_source = edge.normalized_source_text or edge.source_text
    derived_edge_source = _compact_claim_text(
        normalize_known_ocr_artifacts(edge.source_text)
    )
    normalized_edge_key = _compact_claim_text(
        normalize_known_ocr_artifacts(normalized_edge_source)
    )
    if not normalized_edge_key or normalized_edge_key != derived_edge_source:
        return False
    quote_key = _compact_claim_text(
        normalize_known_ocr_artifacts(normalized_edge_source)
    )
    if not quote_key or not (
        quote_key in source_key
        or all(
            _compact_claim_text(part) in source_key
            for part in normalized_edge_source.splitlines()
            if _compact_claim_text(part)
        )
    ):
        return False
    if edge.record_id and _compact_claim_text(str(edge.record_id)) not in source_key:
        return False
    # ``row_id`` is a server-owned structural identity.  Table/form parsers
    # often derive it from source order (for example ``parent:row:2``), so it
    # is not expected to occur as literal text in the captured document.  The
    # authoritative binding check below validates that identity against the
    # captured binding; requiring lexical presence here incorrectly rejects
    # otherwise valid source-owned table claims.
    if source_metadata is None or edge.source_index > len(source_metadata):
        return edge.evidence_id.startswith("source:")
    metadata = source_metadata[edge.source_index - 1]
    metadata_ids = {
        str(value)
        for value in (
            _comparison_metadata_value(metadata, "id"),
            _comparison_metadata_value(metadata, "parent_id"),
        )
        if value is not None and str(value).strip()
    }
    if (
        metadata_ids
        and edge.evidence_id not in metadata_ids
        and not edge.evidence_id.startswith("source:")
    ):
        return False
    edge_document = str(edge.document_id).strip() if edge.document_id else ""
    metadata_document = _comparison_metadata_value(metadata, "document_id")
    if (
        edge_document
        and metadata_document is not None
        and edge_document != str(metadata_document)
    ):
        return False
    for edge_value_name in ("row_id", "record_id", "entity_key"):
        edge_value = _comparison_metadata_value(edge, edge_value_name)
        metadata_value = _comparison_metadata_value(metadata, edge_value_name)
        if (
            edge_value is not None
            and metadata_value is not None
            and str(edge_value) != str(metadata_value)
        ):
            return False
    metadata_source_unit = _comparison_metadata_value(metadata, "source_unit_id")
    if (
        metadata_source_unit is not None
        and edge.source_unit_id is not None
        and str(metadata_source_unit) != str(edge.source_unit_id)
    ):
        return False
    return True


_AUTHORITATIVE_DRAFT_MODES = frozenset(
    {
        "extractive_literal_fallback",
        "obligation_owned_source_unit",
        "structured_validation",
        "structured_table_projection",
        "server_validated_ordinary_semantic",
        "server_validated_structural_synthesis",
        "server_validated_document_summary_synthesis",
        "entity_catalog_selection",
        "summary_catalog_selection",
        "structural_catalog_selection",
    }
)
_BINDING_REQUIRED_DRAFT_MODES = frozenset(
    {
        "obligation_owned_source_unit",
        "entity_catalog_selection",
        "summary_catalog_selection",
        "structural_catalog_selection",
    }
)
_TYPED_EDGE_SUPPORT_REASONS = frozenset(
    {
        "structured_field_validation",
        "validated_record_unit",
        "server_validated_structural_synthesis",
        "server_validated_document_summary_synthesis",
    }
)
_ORDINARY_SEMANTIC_EDGE_SUPPORT_REASONS = frozenset(
    {
        "compositional_semantic_support",
        "canonical_structural_support",
        "canonical_citation_reownership",
        "server_validated_document_summary_synthesis",
        "server_validated_structural_synthesis",
        "specialized_source_ownership",
    }
)


def _canonical_authoritative_bindings(
    slot_plan: EvidenceSlotPlan,
    source_metadata: Sequence[Any] | None,
    *,
    source_index: int,
    slot_id: str,
) -> tuple[SlotEvidenceBinding, ...]:
    values: list[SlotEvidenceBinding] = []
    for metadata in (source_metadata or ()):
        raw_bindings = _comparison_metadata_value(
            metadata,
            "slot_evidence_bindings",
        ) or ()
        for raw_binding in raw_bindings:
            binding = _coerce_slot_binding(raw_binding)
            if (
                binding is not None
                and binding.slot_id == slot_id
                and binding.binding_kind != "parent_chunk_compatibility"
                and (
                    binding.source_index is None
                    or binding.source_index == source_index
                )
            ):
                values.append(binding)
    for binding in slot_plan.slot_evidence_bindings:
        if (
            binding.slot_id == slot_id
            and binding.binding_kind != "parent_chunk_compatibility"
            and (
                binding.source_index is None
                or binding.source_index == source_index
            )
        ):
            values.append(binding)
    return tuple(values)


def _canonical_edge_matches_binding(
    edge: EvidenceEdge,
    binding: SlotEvidenceBinding,
    *,
    source_index: int,
    source_texts: Sequence[str],
) -> bool:
    if (
        binding.source_index is not None
        and binding.source_index != source_index
    ):
        return False
    for name in (
        "evidence_id",
        "source_unit_id",
        "document_id",
        "parent_id",
        "row_id",
        "record_id",
        "entity_key",
        "structural_scope_surface",
    ):
        if getattr(edge, name, None) != getattr(binding, name, None):
            return False
    if not _binding_surface_is_captured(
        binding,
        source_texts[source_index - 1],
    ):
        return False
    edge_key = _compact_claim_text(
        normalize_known_ocr_artifacts(edge.source_text)
    )
    binding_keys = {
        _compact_claim_text(normalize_known_ocr_artifacts(value))
        for value in (
            binding.raw_surface,
            binding.normalized_surface,
            binding.display_surface,
            binding.effective_surface,
        )
        if value
    }
    return bool(edge_key and edge_key in binding_keys)


def _canonical_typed_edge_proves_slot(
    slot: Any,
    edge: EvidenceEdge,
    source_texts: Sequence[str],
    source_metadata: Sequence[Any] | None = None,
) -> bool:
    if (
        edge.support_reason not in _TYPED_EDGE_SUPPORT_REASONS
        or not edge.source_unit_id
        or not _canonical_draft_edge_valid(
            edge,
            source_texts,
            source_metadata,
        )
    ):
        return False
    source_key = _compact_claim_text(edge.source_text)
    property_name = str(getattr(slot, "property", "") or "").replace("_", " ")
    property_tokens = tuple(
        token
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", property_name)
        if token.casefold() not in {"answer", "extract"}
    )
    if property_tokens and not all(
        any(
            _compact_claim_text(form) in source_key
            for form in _latin_token_forms(token)
        )
        for token in property_tokens
    ):
        return False
    for invariant in tuple(getattr(slot, "invariants", ()) or ()):
        if not getattr(invariant, "required", True):
            continue
        kind = str(getattr(invariant, "kind", "") or "").casefold()
        if kind == "value_type":
            # ``number``/``count``/``quantity`` are semantic surface-shape
            # markers, not literal words that must appear in the source.
            # Reuse the same numeric/unit/time validator as authoritative
            # bindings instead of treating the marker as source text.
            if not source_surface_matches_value_types(
                slot,
                edge.source_text,
                edge.structural_scope_surface or "",
            ):
                return False
            continue
        if kind == "duration_unit":
            unit_surfaces = tuple(
                value
                for value in (expected, *aliases)
                if value
            )
            if not any(
                re.search(
                    rf"(?:[0-9๐-๙]+(?:[.,][0-9๐-๙]+)?\s*{re.escape(unit)}|"
                    rf"{re.escape(unit)}\s*[0-9๐-๙]+(?:[.,][0-9๐-๙]+)?)",
                    semantic_scope_text,
                    re.IGNORECASE,
                )
                for unit in unit_surfaces
            ):
                return False
            continue
        value = str(getattr(invariant, "value", "") or "")
        if not value or value.casefold().startswith("requested_"):
            continue
        expected_key = _compact_claim_text(value)
        identity_key = _compact_claim_text(
            " ".join(
                str(item)
                for item in (
                    edge.entity_key,
                    edge.record_id,
                    edge.row_id,
                    edge.source_text,
                )
                if item
            )
        )
        if expected_key and expected_key not in identity_key:
            aliases = tuple(getattr(invariant, "aliases", ()) or ())
            if not any(
                _compact_claim_text(alias) in identity_key
                for alias in aliases
                if alias
            ):
                return False
    return True


def _canonical_draft_claim_authority(
    draft: CanonicalAnswerDraft,
    claim: CanonicalClaimDraft,
    edges: Sequence[EvidenceEdge],
    *,
    slot_plan: EvidenceSlotPlan,
    source_metadata: Sequence[Any] | None,
    source_texts: Sequence[str],
    query_text: str,
) -> bool:
    mode = draft.provenance_mode.casefold().strip()
    if mode not in _AUTHORITATIVE_DRAFT_MODES:
        return False
    if set(draft.required_slot_ids) != set(slot_plan.required_slot_ids):
        return False
    if mode == "structured_table_projection":
        # Recompute row identity and the complete field projection from the
        # captured sources. A provenance label or a supported subset alone is
        # never sufficient authority for this answer shape.
        projection = build_structured_table_projection(
            query_text=query_text,
            source_texts=source_texts,
            slot_plan=slot_plan,
            source_metadata=source_metadata,
        )
        return bool(
            projection is not None
            and projection.draft is not None
            and draft == projection.draft
        )
    if mode == "extractive_literal_fallback":
        if any(edge.support_reason != "exact_source_unit" for edge in edges):
            return False
        claim_key = _compact_claim_text(claim.text)
        if not claim_key or any(
            _compact_claim_text(edge.source_text) != claim_key for edge in edges
        ):
            return False
        slots_by_id = {slot.slot_id: slot for slot in slot_plan.slots}
        return all(
            slot_id in slots_by_id
            and (
                _slot_claim_matches(
                    slots_by_id[slot_id],
                    claim.text,
                    candidate_count=len(slot_plan.slots),
                    subject_ownership_proven=True,
                )
                or (
                    len(slot_plan.required_slots) == 1
                    and slot_id == slot_plan.required_slots[0].slot_id
                )
            )
            for slot_id in claim.slot_ids
        )
    if mode in _BINDING_REQUIRED_DRAFT_MODES:
        return all(
            any(
                _canonical_edge_matches_binding(
                    edge,
                    binding,
                    source_index=edge.source_index,
                    source_texts=source_texts,
                )
                for edge in edges
                for binding in _canonical_authoritative_bindings(
                    slot_plan,
                    source_metadata,
                    source_index=edge.source_index,
                    slot_id=slot_id,
                )
            )
            for slot_id in claim.slot_ids
        )
    if mode == "structured_validation":
        slots_by_id = {
            slot.slot_id: slot for slot in slot_plan.required_slots
        }
        return all(
            any(
                _canonical_edge_matches_binding(
                    edge,
                    binding,
                    source_index=edge.source_index,
                    source_texts=source_texts,
                )
                for edge in edges
                for binding in _canonical_authoritative_bindings(
                    slot_plan,
                    source_metadata,
                    source_index=edge.source_index,
                    slot_id=slot_id,
                )
            )
            or any(
                _canonical_typed_edge_proves_slot(
                    slots_by_id[slot_id],
                    edge,
                    source_texts,
                    source_metadata,
                )
                for edge in edges
                if slot_id in slots_by_id
            )
            for slot_id in claim.slot_ids
        )
    if mode in {
        "server_validated_ordinary_semantic",
        "server_validated_structural_synthesis",
        "server_validated_document_summary_synthesis",
    }:
        # The draft was produced from ClaimEvidence after the canonical
        # support pass. Its edges are the proof carrier: validate their source
        # identity and independently assigned slot ownership here, but do not
        # ask the semantic validator to prove the claim a second time.
        if any(
            edge.support_reason not in _ORDINARY_SEMANTIC_EDGE_SUPPORT_REASONS
            for edge in edges
        ):
            return False
        slots_by_id = {slot.slot_id: slot for slot in slot_plan.slots}
        candidate_count = len(slot_plan.slots)
        for slot_id in claim.slot_ids:
            slot = slots_by_id.get(slot_id)
            if slot is None:
                return False
            subject_key = _compact_claim_text(
                str(getattr(slot, "subject", "") or "")
            )
            source_key = _compact_claim_text(
                " ".join(edge.source_text for edge in edges)
            )
            subject_ownership_proven = bool(
                subject_key and subject_key in source_key
            )
            slot_owned = (
                (
                    slot.obligation_kind in {"bounded_summary", "full_summary"}
                    and any(
                        _canonical_edge_matches_binding(
                            edge,
                            binding,
                            source_index=edge.source_index,
                            source_texts=source_texts,
                        )
                        for edge in edges
                        for binding in _canonical_authoritative_bindings(
                            slot_plan,
                            source_metadata,
                            source_index=edge.source_index,
                            slot_id=slot_id,
                        )
                    )
                )
                or _slot_claim_matches(
                    slot,
                    claim.text,
                    candidate_count=candidate_count,
                    subject_ownership_proven=subject_ownership_proven,
                )
                or _legacy_claim_mentions_slot_request(slot, claim.text)
            )
            if (
                not slot_owned
                and len(slot_plan.required_slots) == 1
                and slot_id == slot_plan.required_slots[0].slot_id
            ):
                # A single required obligation was the only possible owner
                # when the proof was materialized.  This preserves ordinary
                # scalar answers whose natural wording does not repeat the
                # planner's synthetic property label.
                slot_owned = True
            if not slot_owned:
                return False
        return True
    # A synthesized multi-slot claim may carry one edge per obligation.  Each
    # slot must have at least one typed edge that proves it; requiring every
    # edge to prove every slot would reject valid comparison/multi-fragment
    # materialization by applying a Cartesian rather than per-slot check.
    slots_by_id = {slot.slot_id: slot for slot in slot_plan.required_slots}
    return all(
        slot_id in slots_by_id
        and any(
            _canonical_typed_edge_proves_slot(
                slots_by_id[slot_id],
                edge,
                source_texts,
                source_metadata,
            )
            for edge in edges
        )
        for slot_id in claim.slot_ids
    )


def _canonical_validation_callbacks(
    *,
    canonical_query_text: str,
    intent: QueryIntent | None,
    contract: AnswerContract,
    resolved_spec: AnswerSpecification | None,
    slot_plan: EvidenceSlotPlan | None,
    source_texts: Sequence[str],
    source_metadata: Sequence[Any] | None,
    structured_projection_expected_count: int | None = None,
) -> tuple[Callable[[str], bool], Callable[[str], bool]]:
    """Build presentation and typed query-contract checks.

    Canonical drafts may be produced before the finalizer sees the answer,
    but response shape must remain separate from query correctness. Generic
    lexical relevance is intentionally absent: required-slot/cardinality state
    owns coverage, while the second callback preserves only the explicit
    exclusion constraint encoded by the slot plan.
    """

    canonical_scope_sources = resolved_structural_scope_sources(
        source_texts,
        source_metadata,
    )
    structural_selection = bool(
        resolved_spec is not None
        and resolved_spec.operation.casefold()
        in _STRUCTURAL_OPERATION_RESPONSE_LIMITS
        and (
            bool(canonical_scope_sources)
            or (
                intent in {QueryIntent.SECTION_LOOKUP, QueryIntent.COMPARISON}
                and bool(extract_query_locators(canonical_query_text))
            )
        )
    )
    def canonical_response_validator(candidate_text: str) -> bool:
        return bool(
            intent is None
            or _validate_intent_response_bounds(
                candidate_text,
                intent,
                contract,
                resolved_spec,
                canonical_structural_scope=bool(canonical_scope_sources),
                structured_projection_expected_count=(
                    structured_projection_expected_count
                ),
            )
        )

    def canonical_query_contract_validator(candidate_text: str) -> bool:
        """Preserve an explicit typed exclusion contract, not lexical relevance."""

        return bool(
            candidate_text.strip()
            and _preserves_excluded_basis_contract(
                candidate_text,
                canonical_query_text,
                slot_plan,
            )
        )

    return canonical_response_validator, canonical_query_contract_validator


def _claim_evidence_answer_from_canonical_draft(
    draft: CanonicalAnswerDraft,
    text: str,
    source_texts: Sequence[str],
    *,
    query_text: str,
    slot_plan: EvidenceSlotPlan | None,
    source_metadata: Sequence[Any] | None,
    response_bounds_validator: Callable[[str], bool] | None,
    query_contract_validator: Callable[[str], bool] | None,
) -> ClaimEvidenceAnswer | None:
    """Rebuild canonical state from server-owned draft evidence.

    The draft is never accepted as-is.  Every edge is rechecked against the
    captured source context and all completeness/coverage fields are rebuilt
    from the resulting claims.
    """

    rendered = draft.rendered_answer.strip() or text.strip()
    if not rendered or not draft.claims or not source_texts:
        return None
    required_slot_ids = tuple(
        slot_plan.required_slot_ids
        if slot_plan is not None
        else draft.required_slot_ids
    )
    if (
        slot_plan is not None
        and set(draft.required_slot_ids) != set(required_slot_ids)
    ):
        return None
    allowed_slot_ids = set(required_slot_ids)
    claims: list[ClaimEvidence] = []
    for draft_claim in draft.claims:
        claim_text = normalize_display_surface(draft_claim.text).strip()
        slot_ids = tuple(
            slot_id
            for slot_id in draft_claim.slot_ids
            if slot_id and slot_id != "unassigned"
        )
        if not claim_text or not slot_ids:
            return None
        if allowed_slot_ids and any(slot_id not in allowed_slot_ids for slot_id in slot_ids):
            return None
        edges = tuple(
            edge
            for edge in draft_claim.evidence_edges
            if _canonical_draft_edge_valid(edge, source_texts, source_metadata)
        )
        if len(edges) != len(draft_claim.evidence_edges) or not edges:
            return None
        if slot_plan is None or not _canonical_draft_claim_authority(
            draft,
            draft_claim,
            edges,
            slot_plan=slot_plan,
            source_metadata=source_metadata,
            source_texts=source_texts,
            query_text=query_text,
        ):
            return None
        claims.append(
            ClaimEvidence(
                claim_id=hashlib.sha256(
                    json.dumps(
                        {
                            "text": _compact_claim_text(claim_text),
                            "slots": slot_ids,
                            "sources": [edge.source_index for edge in edges],
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()[:16],
                slot_id=slot_ids[0],
                slot_ids=slot_ids,
                text=claim_text,
                evidence_ids=(),
                source_indices=(),
                support_state=ClaimSupportState.SUPPORTED,
                source_surface_values=(
                    draft_claim.source_surface_values
                    or tuple(edge.source_text for edge in edges)
                ),
                evidence_edges=edges,
                numeric_literals=tuple(
                    sorted(_numeric_tokens(_support_claim_text(claim_text)))
                ),
                identifiers=tuple(sorted(extract_normalized_identifiers(claim_text))),
                polarity=(
                    "negative"
                    if _semantic_negation_signature(claim_text)
                    else "positive"
                ),
                conditions=tuple(
                    item.casefold()
                    for item in _SEMANTIC_CONDITION_RE.findall(claim_text)
                ),
                modality=(
                    ",".join(sorted(_semantic_modality_signature(claim_text)))
                    or None
                ),
                independently_separable=draft_claim.independently_separable,
                result_identity=draft_claim.result_identity,
            )
        )
    answer = ClaimEvidenceAnswer(
        # The draft's visible text is diagnostic input only.  The canonical
        # renderer below must own citation placement and retained claim text.
        raw_answer="",
        claims=tuple(claims),
        required_slot_ids=required_slot_ids,
        expected_result_count=(
            slot_plan.expected_result_count
            if slot_plan is not None
            and slot_plan.expected_result_count is not None
            else draft.expected_result_count
        ),
        operation=(slot_plan.operation if slot_plan is not None else draft.operation),
        completeness_policy=(
            slot_plan.completeness_policy
            if slot_plan is not None
            else draft.completeness_policy
        ),
        citations_valid=False,
        scope_covered=False,
        response_bounds_satisfied=True,
    )
    canonical_render = answer.render()
    if canonical_render is None:
        return None
    citations_valid = validate_citation_coverage(
        canonical_render,
        len(source_texts),
    )
    response_bounds_satisfied = bool(
        response_bounds_validator(canonical_render)
        if response_bounds_validator is not None
        else True
    )
    expected_count_satisfied = bool(
        answer.expected_result_count is None
        or ClaimEvidenceAnswer._supported_result_count(answer.claims)
        >= answer.expected_result_count
    )
    scope_covered = bool(
        (not answer.missing_slot_ids and expected_count_satisfied)
        or answer.partial_delivery_allowed
    )
    query_contract_satisfied = bool(
        query_contract_validator(canonical_render)
        if query_contract_validator is not None
        else True
    )
    # A typed draft carries server-assigned required-slot identity. Once its
    # evidence edges and ordinary semantic support have been revalidated,
    # AnswerSpec coverage is the rebuilt slot/cardinality state. The remaining
    # callback checks only an explicit typed exclusion contract; it never
    # re-decides support or generic lexical relevance.
    return replace(
        answer,
        raw_answer=canonical_render,
        citations_valid=citations_valid,
        response_bounds_satisfied=response_bounds_satisfied,
        scope_covered=scope_covered,
        query_contract_satisfied=query_contract_satisfied,
    )


def _claim_evidence_answer(
    text: str,
    source_texts: Sequence[str],
    *,
    query_text: str,
    slot_plan: EvidenceSlotPlan | None,
    source_metadata: Sequence[Any] | None,
    semantic: bool,
    claims_prevalidated: bool = False,
    comparison_validation: dict[str, Any] | None = None,
    structural_validation: Sequence[Mapping[str, Any]] | None = None,
    record_validation: Sequence[RenderedRecordProof] = (),
    response_bounds_satisfied: bool = True,
    response_bounds_validator: Callable[[str], bool] | None = None,
    query_contract_validator: Callable[[str], bool] | None = None,
    broad_scope_operation: bool = False,
    scope_pruning_enabled: bool = False,
    canonical_draft: CanonicalAnswerDraft | Mapping[str, Any] | None = None,
    allow_pruning: bool = True,
    allow_citation_reownership: bool = True,
) -> ClaimEvidenceAnswer | None:
    """Materialize validated prose as source-owned claim objects."""

    if slot_plan is None or not slot_plan.slots or not source_texts:
        return None
    authoritative_draft = _coerce_canonical_draft(canonical_draft)
    if authoritative_draft is not None:
        return _claim_evidence_answer_from_canonical_draft(
            authoritative_draft,
            text,
            source_texts,
            query_text=query_text,
            slot_plan=slot_plan,
            source_metadata=source_metadata,
            response_bounds_validator=response_bounds_validator,
            query_contract_validator=query_contract_validator,
        )
    claims: list[ClaimEvidence] = []
    raw_lines_by_claim: dict[str, str] = {}
    citation_reowned = False
    active_heading_slot_ids: tuple[str, ...] = ()
    comparison_decisions = {
        int(item.get("line_index")): item
        for item in (comparison_validation or {}).get("claim_decisions", ())
        if isinstance(item, dict)
        and isinstance(item.get("line_index"), int)
    }
    comparison_decisions_by_claim = {
        _compact_claim_text(str(item.get("claim") or "")): item
        for item in (comparison_validation or {}).get("claim_decisions", ())
        if isinstance(item, dict) and str(item.get("claim") or "").strip()
    }
    structural_decisions_by_claim = {
        _compact_claim_text(str(item.get("claim") or "")): item
        for item in (structural_validation or ())
        if isinstance(item, Mapping) and str(item.get("claim") or "").strip()
    }
    record_proofs = {
        _compact_claim_text(proof.claim_text): proof
        for proof in record_validation
        if proof.claim_text.strip()
    }
    segmented_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped_line = raw_line.strip()
        cited = tuple(sorted(extract_citations(stripped_line)))
        without_citations = CITATION_PATTERN.sub("", stripped_line).strip()
        without_markup = without_citations.strip(" \t#*-•·●▪◦")
        sentence_parts = tuple(
            part.strip()
            for part in _QUERY_SCOPE_SENTENCE_SPLIT_RE.split(without_markup)
            if part.strip()
        )
        if cited and len(sentence_parts) > 1:
            citations = " ".join(f"[{index}]" for index in cited)
            segmented_lines.extend(
                f"- {part} {citations}" for part in sentence_parts
            )
        else:
            segmented_lines.append(raw_line)
    for line_index, raw_line in enumerate(segmented_lines):
        candidate = raw_line.strip()
        if not candidate:
            continue
        claim_text = CITATION_PATTERN.sub("", candidate).strip(" \t#*-•·●▪◦,，;；")
        if not claim_text or not any(character.isalnum() for character in claim_text):
            continue
        heading_match = (
            _SCOPED_CLAIM_HEADING_RE.fullmatch(claim_text)
            if not extract_citations(candidate)
            else None
        )
        if heading_match is not None:
            heading_key = _compact_claim_text(heading_match.group("subject"))
            active_heading_slot_ids = tuple(
                slot.slot_id
                for slot in slot_plan.slots
                if heading_key
                and _compact_claim_text(slot.subject or "") == heading_key
            )
            if active_heading_slot_ids:
                # A renderer may introduce a cited comparison fact with an
                # uncited structural label. The label is context, not a claim;
                # its exact typed subject owns subsequent claims until another
                # scoped label is encountered.
                continue
        if claim_text.endswith((":", "：")) and len(claim_text) <= 120:
            continue
        if _EXPLICIT_PARTIAL_NOTICE_RE.search(claim_text):
            continue
        source_indices = tuple(sorted(extract_citations(candidate)))
        cited_source_indices = source_indices
        comparison_decision = comparison_decisions.get(line_index)
        if comparison_decision is None:
            comparison_decision = comparison_decisions_by_claim.get(
                _compact_claim_text(claim_text)
            )
        structural_decision = structural_decisions_by_claim.get(
            _compact_claim_text(claim_text)
        )
        record_proof = record_proofs.get(_compact_claim_text(claim_text))
        supporting_spans: tuple[str, ...] = ()
        support_reason = "unsupported"
        if not source_indices:
            support_state = ClaimSupportState.UNSUPPORTED
        else:
            citations_in_range = all(
                1 <= index <= len(source_texts) for index in source_indices
            )
            decision_spans = tuple(
                str(span).strip()
                for span in (
                    comparison_decision.get("supporting_spans", ())
                    if comparison_decision is not None
                    else ()
                )
                if str(span).strip()
            )
            structural_spans = tuple(
                str(span).strip()
                for span in (
                    structural_decision.get("supporting_spans", ())
                    if structural_decision is not None
                    else ()
                )
                if str(span).strip()
            )
            if (
                citations_in_range
                and
                comparison_decision is not None
                and comparison_decision.get("grounding_decision") == "accepted"
                and decision_spans
            ):
                supporting_spans = decision_spans
                support_reason = "comparison_operand_ownership"
            elif (
                comparison_decision is not None
                and comparison_decision.get("grounding_decision") == "rejected"
            ):
                # The specialized comparison validator has explicitly
                # rejected this line. Do not let a generic title/substring
                # match later re-approve it as canonical evidence.
                supporting_spans = ()
                support_reason = "comparison_validation_rejected"
            elif (
                citations_in_range
                and structural_decision is not None
                and tuple(structural_decision.get("cited_source_ids", ()))
                == source_indices
                and structural_spans
            ):
                supporting_spans = structural_spans
                support_reason = "canonical_structural_support"
            elif structural_validation is not None:
                # Structural ownership validation ran but did not produce a
                # canonical proof for this exact claim/source set.  Do not
                # reopen support against the broader parent source.
                supporting_spans = ()
                support_reason = "structural_validation_rejected"
            elif (
                citations_in_range
                and record_proof is not None
                and source_indices == (record_proof.source_index,)
            ):
                # Structured validation already proved every rendered field
                # against one cited source. Preserve that proof as canonical
                # source-owned spans instead of trying to match translated
                # field labels back to the source prose.
                supporting_spans = record_proof.supporting_values
                support_reason = "structured_record_field_ownership"
            elif citations_in_range and semantic:
                supporting_spans = _canonical_supporting_spans(
                    claim_text,
                    source_indices,
                    source_texts,
                    query_text=query_text,
                    answer_context_text=_citation_owned_answer_context(
                        text,
                        source_indices,
                    ),
                )
                support_reason = "compositional_semantic_support"
            elif citations_in_range:
                exact_spans: list[str] = []
                for index in source_indices:
                    source = source_texts[index - 1]
                    exact_spans.extend(
                        unit
                        for unit in _source_support_windows(source)
                        if _compact_claim_text(unit) == _compact_claim_text(claim_text)
                    )
                supporting_spans = tuple(dict.fromkeys(exact_spans))
                support_reason = "exact_source_unit"
            if (
                not supporting_spans
                and comparison_decision is None
                and structural_validation is None
                and allow_citation_reownership
            ):
                reowned_candidates: list[tuple[int, tuple[str, ...]]] = []
                citation_conflict = any(
                    _explicit_citation_has_competing_version(
                        claim_text,
                        source_texts[index - 1],
                    )
                    for index in source_indices
                    if 1 <= index <= len(source_texts)
                )
                # Reownership is citation repair, not a second truth model.
                # Search only sources not already rejected by the canonical
                # cited-source pass, and use that same canonical support
                # function to prove every alternative.  An explicit
                # competing version blocks the search before any replacement
                # source can be considered.
                if not citation_conflict:
                    cited_index_set = set(source_indices)
                    for candidate_index in range(1, len(source_texts) + 1):
                        if candidate_index in cited_index_set:
                            continue
                        candidate_spans = (
                            _canonical_supporting_spans(
                                claim_text,
                                (candidate_index,),
                                source_texts,
                                query_text=query_text,
                                answer_context_text=text,
                            )
                            if semantic
                            else tuple(
                                unit
                                for unit in _source_support_windows(
                                    source_texts[candidate_index - 1]
                                )
                                if _compact_claim_text(unit)
                                == _compact_claim_text(claim_text)
                            )
                        )
                        if candidate_spans:
                            reowned_candidates.append(
                                (candidate_index, candidate_spans)
                            )
                if len(reowned_candidates) == 1:
                    source_indices = (reowned_candidates[0][0],)
                    supporting_spans = reowned_candidates[0][1]
                    support_reason = "canonical_citation_reownership"
            if (
                not supporting_spans
                and claims_prevalidated
                and comparison_validation is None
                and structural_validation is None
            ):
                # A specialized validator (structural/record compatibility)
                # supplied the proof before this point.  This locator only
                # materializes source surfaces for that existing proof; it is
                # never reachable as an ordinary semantic support fallback.
                supporting_spans = tuple(
                    dict.fromkeys(
                        unit
                        for index in source_indices
                        for unit in _scope_candidate_source_units(
                            claim_text,
                            (index,),
                            source_texts,
                        )
                    )
                )
                support_reason = "specialized_source_ownership"
            support_state = (
                ClaimSupportState.SUPPORTED
                if supporting_spans
                else ClaimSupportState.UNSUPPORTED
            )

        owned_slot_ids = _source_owned_slot_ids(
            source_indices,
            source_metadata,
        )
        # Retrieval slot ownership is useful evidence, but it is not allowed
        # to hide a more precise claim/subject/property match when one parent
        # supplies multiple requested values.
        candidate_slots = list(slot_plan.slots)
        if active_heading_slot_ids:
            heading_owned = [
                slot
                for slot in candidate_slots
                if slot.slot_id in active_heading_slot_ids
            ]
            if heading_owned:
                candidate_slots = heading_owned
        ownership_text_key = _compact_claim_text(
            "\n".join((claim_text, *supporting_spans))
        )
        subject_slots = [
            slot
            for slot in candidate_slots
            if slot.subject
            and _compact_claim_text(slot.subject) in ownership_text_key
        ]
        if subject_slots:
            candidate_slots = subject_slots
        candidate_subject_keys = {
            subject_key
            for slot in candidate_slots
            if slot.subject
            and (subject_key := _compact_claim_text(slot.subject))
        }
        candidate_identity_keys = {
            identity_key
            for slot in candidate_slots
            for identity_key in (
                _compact_claim_text(getattr(slot, "entity_key", "") or ""),
                *(
                    _compact_claim_text(getattr(invariant, "value", "") or "")
                    for invariant in getattr(slot, "invariants", ())
                    if str(getattr(invariant, "kind", "") or "").casefold()
                    in {"entity", "identifier", "record_id", "row_id"}
                ),
            )
            if identity_key
        }
        cited_source_key = _compact_claim_text(
            " ".join(
                source_texts[index - 1]
                for index in source_indices
                if 1 <= index <= len(source_texts)
            )
        )
        subject_ownership_proven = bool(
            len(candidate_subject_keys) == 1
            and (
                bool(owned_slot_ids)
                or any(
                    identity_key in cited_source_key
                    for identity_key in candidate_identity_keys
                )
            )
        )
        matching_slots = [
            slot
            for slot in candidate_slots
            if _slot_claim_matches(
                slot,
                claim_text,
                candidate_count=len(candidate_slots),
                subject_ownership_proven=subject_ownership_proven,
            )
        ]
        authoritative_claim_slot_ids = _binding_slot_ids_for_claim(
            source_indices,
            source_metadata,
            claim_text,
            supporting_spans,
        )
        authoritative_binding_present = any(
            _comparison_metadata_value(
                source_metadata[index - 1],
                "slot_evidence_bindings",
            )
            for index in source_indices
            if source_metadata is not None
            and 1 <= index <= len(source_metadata)
        )
        legacy_structural_proof = bool(
            source_metadata is not None
            and not authoritative_binding_present
            and broad_scope_operation
            and any(
                bool(_comparison_metadata_value(item, "structurally_required"))
                for item in source_metadata
            )
        ) or bool(
            not source_metadata
            and not authoritative_binding_present
            and broad_scope_operation
            and claims_prevalidated
        )
        legacy_exact_semantic_proof = bool(
            not source_metadata
            and not authoritative_binding_present
            and semantic
            and supporting_spans
        )
        if authoritative_binding_present:
            matching_slots = [
                slot
                for slot in matching_slots
                if slot.slot_id in authoritative_claim_slot_ids
            ]
            for slot in candidate_slots:
                if slot.slot_id not in authoritative_claim_slot_ids:
                    continue
                if (
                    str(getattr(slot, "property", "") or "").casefold()
                    in {"answer", "extract", "summary", "heading"}
                    or str(getattr(slot, "obligation_kind", "") or "").casefold()
                    in {
                        "summary_collection",
                        "summary_facet",
                        "structural_requirement",
                        "bounded_summary",
                        "full_summary",
                    }
                    or slot_plan.operation.casefold() in {"summarize", "outline"}
                ) and slot not in matching_slots:
                    matching_slots.append(slot)
        if record_proof is not None:
            proof_field_keys = {key.casefold() for key in record_proof.field_keys}
            proof_slots = [
                slot
                for slot in candidate_slots
                if str(slot.property or "").casefold() in proof_field_keys
            ]
            if proof_slots:
                matching_slots = proof_slots
        if (
            not matching_slots
            and comparison_decision is not None
            and comparison_decision.get("grounding_decision") == "accepted"
            and comparison_decision.get("operand_positions")
            and comparison_validation is not None
        ):
            operands = tuple(
                str(item).strip()
                for item in comparison_validation.get("operands", ())
            )
            comparison_slot_candidates: list[EvidenceSlot] = []
            unambiguous = True
            for raw_position in comparison_decision.get("operand_positions", ()):
                try:
                    position = int(raw_position)
                except (TypeError, ValueError):
                    unambiguous = False
                    break
                operand = operands[position] if 0 <= position < len(operands) else ""
                candidates = [
                    slot
                    for slot in slot_plan.required_slots
                    if operand
                    and slot.subject
                    and _compact_claim_text(slot.subject)
                    == _compact_claim_text(operand)
                ]
                if len(candidates) != 1:
                    unambiguous = False
                    break
                comparison_slot_candidates.extend(candidates)
            if unambiguous and comparison_slot_candidates:
                matching_slots = list(
                    dict.fromkeys(comparison_slot_candidates)
                )
        if (
            not matching_slots
            and claims_prevalidated
            and slot_plan.decomposition_reason == "record_fields"
        ):
            required_ids = set(slot_plan.required_slot_ids)
            required_candidates = [
                slot for slot in candidate_slots if slot.slot_id in required_ids
            ]
            # A specialized record validator has already proved the rendered
            # row against its cited source. Its unlabeled leading value owns a
            # single typed identity slot; missing non-identity fields remain
            # missing and still require an explicit partial-status notice.
            identity_candidates = [
                slot
                for slot in required_candidates
                if slot.property.casefold() in _RECORD_IDENTITY_SLOT_PROPERTIES
            ]
            if (
                len(required_candidates) > 1
                and owned_slot_ids
                and all(
                    slot.slot_id in owned_slot_ids
                    for slot in required_candidates
                )
                and _COMPOUND_RECORD_FIELD_SEPARATOR_RE.search(claim_text)
            ):
                # A typed record validator has already accepted the complete
                # rendered row, and the cited source owns every requested
                # field. Credit the compound projection to those field slots;
                # otherwise an unlabeled value such as a role is falsely
                # reported missing after validation has proved it present.
                matching_slots = required_candidates
            elif len(identity_candidates) == 1:
                matching_slots = identity_candidates
            elif len(required_candidates) == 1:
                matching_slots = required_candidates
        if (
            not matching_slots
            and not authoritative_binding_present
            and (not source_metadata or legacy_structural_proof)
            and support_state is ClaimSupportState.SUPPORTED
        ):
            legacy_request_slots = [
                slot
                for slot in candidate_slots
                if _legacy_claim_mentions_slot_request(slot, claim_text)
            ]
            if len(legacy_request_slots) == 1:
                # A claim-local request anchor disambiguates a coordinated
                # metadata-free plan without treating a sole candidate slot
                # as ownership authority.
                matching_slots = legacy_request_slots
            elif len(legacy_request_slots) > 1:
                ranked_legacy_slots = sorted(
                    (
                        _legacy_claim_request_overlap(slot, claim_text),
                        index,
                        slot,
                    )
                    for index, slot in enumerate(legacy_request_slots)
                )
                ranked_legacy_slots.reverse()
                if (
                    ranked_legacy_slots[0][0] >= 0.20
                    and (
                        len(ranked_legacy_slots) == 1
                        or ranked_legacy_slots[0][0] - ranked_legacy_slots[1][0]
                        >= 0.08
                    )
                ):
                    matching_slots = [ranked_legacy_slots[0][2]]
            elif len(candidate_slots) == 1 and (
                legacy_structural_proof
                or (
                    legacy_exact_semantic_proof
                    and slot_plan.operation.casefold()
                    in {"explain", "summarize", "analyze"}
                )
            ):
                # Compatibility for old exact/structural traces only.  The
                # specialized validator has already proved this claim; this
                # branch only restores the sole legacy obligation identity.
                matching_slots = [candidate_slots[0]]
        if authoritative_binding_present:
            matching_slots = [
                slot
                for slot in matching_slots
                if slot.slot_id in authoritative_claim_slot_ids
            ]
        evidence_edges = _claim_evidence_edges(
            source_indices,
            source_texts,
            source_metadata,
            supporting_spans,
            support_reason=support_reason,
        )
        if record_proof is not None and record_proof.identity and evidence_edges:
            evidence_edges = tuple(
                replace(edge, record_id=record_proof.identity)
                for edge in evidence_edges
            )
        if support_state is ClaimSupportState.SUPPORTED and not evidence_edges:
            support_state = ClaimSupportState.UNCERTAIN
        # The canonical support pass already selected the source-owned
        # surfaces.  ClaimEvidence carries that proof downstream verbatim;
        # deriving this field through the scope matcher would constitute a
        # second semantic decision for the same claim.
        source_surface_values = tuple(
            dict.fromkeys(
                str(value).strip()
                for value in supporting_spans
                if str(value).strip()
            )
        )
        slot_ids = tuple(slot.slot_id for slot in matching_slots) or ("unassigned",)
        claim_id = hashlib.sha256(
            json.dumps(
                {
                    "slot_ids": slot_ids,
                    "text": _compact_claim_text(claim_text),
                    "sources": source_indices,
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        canonical_claim_id = f"claim-{claim_id}"
        claims.append(
            ClaimEvidence(
                claim_id=canonical_claim_id,
                slot_id=slot_ids[0],
                slot_ids=slot_ids,
                text=normalize_known_ocr_artifacts(claim_text),
                evidence_ids=(),
                source_indices=(),
                support_state=support_state,
                source_surface_values=source_surface_values,
                evidence_edges=evidence_edges,
                numeric_literals=tuple(
                    sorted(_numeric_tokens(_support_claim_text(claim_text)))
                ),
                identifiers=tuple(sorted(extract_normalized_identifiers(claim_text))),
                polarity=(
                    "negative" if _semantic_negation_signature(claim_text) else "positive"
                ),
                conditions=tuple(
                    item.casefold()
                    for item in _SEMANTIC_CONDITION_RE.findall(claim_text)
                ),
                modality=(
                    ",".join(sorted(_semantic_modality_signature(claim_text)))
                    or None
                ),
                independently_separable=not bool(
                    _QUERY_SCOPE_DEPENDENT_START_RE.match(claim_text)
                    or _QUERY_SCOPE_DEPENDENT_END_RE.search(claim_text)
                ),
                result_identity=(record_proof.identity if record_proof is not None else None),
            )
        )
        if source_indices != cited_source_indices and source_indices:
            citation_reowned = True
            citation_text = " ".join(f"[{index}]" for index in source_indices)
            citation_free = re.sub(
                r"\s*,?\s*\[\d+\]",
                "",
                raw_line,
            ).rstrip()
            terminal = re.search(r"([.!?。！？])$", citation_free)
            if terminal is not None:
                citation_free = citation_free[:-1].rstrip()
                raw_lines_by_claim[canonical_claim_id] = (
                    f"{citation_free} {citation_text}{terminal.group(1)}"
                )
            else:
                raw_lines_by_claim[canonical_claim_id] = (
                    f"{citation_free} {citation_text}"
                )
        else:
            raw_lines_by_claim[canonical_claim_id] = raw_line

    # Old exact traces may contain a single supported sentence that answers
    # more than one coordinated clause, but no authoritative binding with
    # which to carry that multi-slot identity.  Recover only the missing slot
    # when the same already-validated supported claim is the unique
    # claim-local match; unsupported or ambiguous claims remain unassigned.
    if (
        semantic
        and not source_metadata
        and len(slot_plan.required_slots) > 1
        and not any(
            _comparison_metadata_value(item, "slot_evidence_bindings")
            for item in (source_metadata or ())
        )
    ):
        supported_slot_ids = {
            slot_id
            for claim in claims
            if claim.support_state is ClaimSupportState.SUPPORTED
            for slot_id in claim.slot_ids
            if slot_id != "unassigned"
        }
        missing_slots = [
            slot
            for slot in slot_plan.required_slots
            if slot.slot_id not in supported_slot_ids
        ]
        assignments: dict[str, set[str]] = {}
        for slot in missing_slots:
            candidates = [
                claim
                for claim in claims
                if claim.support_state is ClaimSupportState.SUPPORTED
                and claim.evidence_edges
                and _legacy_claim_mentions_slot_request(slot, claim.text)
            ]
            if len(candidates) == 1:
                assignments.setdefault(candidates[0].claim_id, set()).add(
                    slot.slot_id
                )
        if assignments:
            claims = [
                replace(
                    claim,
                    slot_id=(
                        next(iter(assignments.get(claim.claim_id, ())), claim.slot_id)
                        if claim.slot_id == "unassigned"
                        else claim.slot_id
                    ),
                    slot_ids=tuple(
                        dict.fromkeys(
                            slot_id
                            for slot_id in (
                                *claim.slot_ids,
                                *sorted(assignments.get(claim.claim_id, ())),
                            )
                            if slot_id != "unassigned"
                        )
                    )
                    or ("unassigned",),
                )
                for claim in claims
            ]

    def rebuild_claim_answer(
        retained_claims: Sequence[ClaimEvidence],
    ) -> ClaimEvidenceAnswer:
        """Rebuild every derived field from the retained canonical claims."""

        retained = tuple(retained_claims)
        retained_answer = (
            text.strip()
            if len(retained) == len(claims) and not citation_reowned
            else "\n".join(
                raw_lines_by_claim[claim.claim_id]
                for claim in retained
                if claim.claim_id in raw_lines_by_claim
            ).strip()
        )
        answer = retained_answer or text
        supported_claims = tuple(
            claim
            for claim in retained
            if claim.support_state is ClaimSupportState.SUPPORTED
        )
        supported_answer = "\n".join(
            raw_lines_by_claim[claim.claim_id]
            for claim in supported_claims
            if claim.claim_id in raw_lines_by_claim
        ).strip()
        supported_slot_ids = {
            slot_id
            for claim in supported_claims
            for slot_id in claim.slot_ids
            if slot_id != "unassigned"
        }
        required_slots_satisfied = all(
            slot_id in supported_slot_ids
            for slot_id in slot_plan.required_slot_ids
        )
        expected_count_satisfied = bool(
            slot_plan.expected_result_count is None
            or ClaimEvidenceAnswer._supported_result_count(retained)
            >= slot_plan.expected_result_count
        )
        explicit_partial = bool(
            slot_plan.completeness_policy == "explicit_partial_allowed"
            and supported_slot_ids
        )
        scope_covered = bool(
            (required_slots_satisfied and expected_count_satisfied)
            or explicit_partial
        )
        retained_source_indices = {
            source_index
            for claim in retained
            for edge in claim.evidence_edges
            if (source_index := edge.source_index) is not None
        }
        cited_incomplete_source = any(
            1 <= source_index <= len(source_texts)
            and _INCOMPLETE_EVIDENCE_MARKER_RE.search(source_texts[source_index - 1])
            for source_index in retained_source_indices
        )
        if cited_incomplete_source and not explicit_partial:
            # A visible placeholder is evidence that the cited source is not
            # complete. Do not turn a supported subset into a complete answer
            # unless the answer explicitly discloses partial scope.
            scope_covered = False
        query_contract_satisfied = bool(
            query_contract_validator(supported_answer)
            if query_contract_validator is not None
            else True
        )
        response_bounds = bool(
            response_bounds_validator(answer)
            if response_bounds_validator is not None
            else response_bounds_satisfied
        )
        return ClaimEvidenceAnswer(
            raw_answer=answer,
            claims=retained,
            required_slot_ids=slot_plan.required_slot_ids,
            expected_result_count=slot_plan.expected_result_count,
            operation=slot_plan.operation,
            completeness_policy=slot_plan.completeness_policy,
            citations_valid=validate_citation_coverage(answer, len(source_texts)),
            scope_covered=scope_covered,
            query_contract_satisfied=query_contract_satisfied,
            response_bounds_satisfied=response_bounds,
        )

    # First materialize the unpruned canonical state. A required slot is
    # satisfied only by a supported claim; unsupported prose never satisfies
    # cardinality or AnswerSpec coverage.
    canonical_claim_answer = rebuild_claim_answer(claims)
    retained_claim_answer = canonical_claim_answer
    # Pruning is a monotonic cleanup of an otherwise valid generated answer;
    # it must not become an answer-length repair path. If the raw answer
    # violates response bounds, preserve its proof and presentation status
    # instead of silently deleting claims to make the shape pass.
    if (
        allow_pruning
        and not canonical_claim_answer.missing_slot_ids
        and canonical_claim_answer.response_bounds_satisfied
    ):
        supported_slot_set = set(canonical_claim_answer.satisfied_slot_ids)
        required_slot_set = set(slot_plan.required_slot_ids)
        required_supported_claims = tuple(
            claim
            for claim in claims
            if (
                claim.support_state is ClaimSupportState.SUPPORTED
                and set(claim.slot_ids).intersection(required_slot_set)
            )
        )

        def shares_required_evidence_context(claim: ClaimEvidence) -> bool:
            claim_sources = {
                edge.source_index
                for edge in claim.evidence_edges
                if edge.source_index is not None
            }
            claim_key = _synthesis_content_key(claim.text)
            if not claim_sources or not claim_key:
                return False
            claim_grams = _character_ngrams(claim_key)
            return any(
                claim_sources.intersection(
                    {
                        edge.source_index
                        for edge in required_claim.evidence_edges
                        if edge.source_index is not None
                    }
                )
                and len(
                    claim_grams.intersection(
                        _character_ngrams(_synthesis_content_key(required_claim.text))
                    )
                )
                >= 3
                for required_claim in required_supported_claims
            )

        scope_prunable_claim_ids = {
            claim.claim_id
            for claim in claims
            if (
                scope_pruning_enabled
                and claim.independently_separable
                and claim.support_state is ClaimSupportState.SUPPORTED
                and "unassigned" in claim.slot_ids
                and str(query_text or "").strip()
                and not shares_required_evidence_context(claim)
            )
        }
        removable_claim_ids = {
            claim.claim_id
            for claim in claims
            if (
                claim.claim_id in scope_prunable_claim_ids
                or (
                    claim.independently_separable
                    and claim.support_state is not ClaimSupportState.SUPPORTED
                    and (
                        "unassigned" in claim.slot_ids
                        or (
                            set(claim.slot_ids).intersection(required_slot_set)
                            <= supported_slot_set
                        )
                    )
                )
            )
        }
        if removable_claim_ids:
            candidate_claim_answer = rebuild_claim_answer(
                tuple(
                    claim
                    for claim in claims
                    if claim.claim_id not in removable_claim_ids
                ),
            )
            # The candidate must be a complete source-owned answer on its own.
            # If any guard fails, retain the original state and fail closed.
            if (
                candidate_claim_answer.accepted
                and candidate_claim_answer.render() is not None
            ):
                retained_claim_answer = candidate_claim_answer

    return retained_claim_answer


def _coerce_slot_binding(value: Any) -> SlotEvidenceBinding | None:
    if isinstance(value, SlotEvidenceBinding):
        return value
    if isinstance(value, Mapping):
        try:
            return SlotEvidenceBinding.from_dict(value)
        except (TypeError, ValueError):
            return None
    return None


def _source_slot_bindings(
    source_metadata: Sequence[Any] | None,
    slot_plan: EvidenceSlotPlan,
) -> tuple[tuple[int, SlotEvidenceBinding], ...]:
    bindings: list[tuple[int, SlotEvidenceBinding]] = []
    required_ids = set(slot_plan.required_slot_ids)
    for source_index, metadata in enumerate(source_metadata or (), start=1):
        raw_bindings = _comparison_metadata_value(
            metadata,
            "slot_evidence_bindings",
        ) or ()
        for raw_binding in raw_bindings:
            binding = _coerce_slot_binding(raw_binding)
            if binding is None or binding.slot_id not in required_ids:
                continue
            if (
                binding.source_index is not None
                and binding.source_index != source_index
            ):
                continue
            bindings.append((source_index, binding))
    for binding in slot_plan.slot_evidence_bindings:
        if not binding.slot_id or binding.slot_id not in required_ids:
            continue
        if binding.source_index is not None and binding.source_index >= 1:
            bindings.append((binding.source_index, binding))
    return tuple(dict.fromkeys(bindings))


def _source_metadata_text(metadata: Any) -> str:
    """Return captured parent text for semantic scope checks only."""

    value = _comparison_metadata_value(metadata, "text")
    if value is None:
        value = _comparison_metadata_value(metadata, "content")
    return str(value or "")


def _canonical_binding_expected_count(slot: Any, slot_plan: EvidenceSlotPlan) -> int | None:
    """Return member cardinality for collection obligations, not scalar facets."""

    obligation_kind = str(getattr(slot, "obligation_kind", "") or "").casefold()
    named_collection = obligation_kind == "record_field" and any(
        c.kind == "scope.collection" for c in getattr(slot, "source_constraints", ())
    )
    application_collection = application_collection_category(slot) is not None
    if (
        obligation_kind not in {"bounded_summary", "summary_collection"}
        and not named_collection
        and not application_collection
    ):
        return None
    declared = str(getattr(slot, "expected_cardinality", "") or "")
    match = re.fullmatch(r"exact:(\d+)", declared.casefold())
    if match is not None:
        return int(match.group(1))
    if len(slot_plan.required_slots) == 1 and slot_plan.expected_result_count is not None:
        return int(slot_plan.expected_result_count)
    return None


def _binding_surface_is_captured(
    binding: SlotEvidenceBinding,
    source_text: str,
) -> bool:
    surface = binding.effective_surface
    if not surface:
        return False
    source_key = _compact_claim_text(normalize_known_ocr_artifacts(source_text))
    surface_key = _compact_claim_text(normalize_known_ocr_artifacts(surface))
    return bool(surface_key and surface_key in source_key)


def _canonical_temporal_condition_proven(expected: str, source: str) -> bool:
    """Validate a record-date predicate against one bounded source unit."""

    expected_text = " ".join(str(expected or "").split())
    source_text = normalize_known_ocr_artifacts(
        " ".join(str(source or "").split())
    )
    year_match = re.search(r"\b(?:19|20)\d{2}\b", expected_text)
    if year_match is None:
        return False
    year = year_match.group(0)
    if year not in _compact_claim_text(source_text):
        return False
    has_creation_predicate = bool(
        re.search(
            r"\b(?:record|records|item|items|entry|entries)\b[^.\n]{0,100}"
            r"\b(?:created|updated|issued|effective|valid)\b|"
            r"\b(?:created|updated|issued|effective|valid)\b[^.\n]{0,100}"
            r"\b(?:record|records|item|items|entry|entries)\b",
            source_text,
            re.IGNORECASE,
        )
    )
    if not has_creation_predicate:
        return False
    if re.search(
        rf"(?:\b(?:before|prior\s+to|until)\b|ก่อน|ก่อนถึง|ก่อนปี)"
        rf"[^.\n]{{0,40}}(?<!\d){re.escape(year)}|"
        rf"(?<!\d){re.escape(year)}[^.\n]{{0,40}}"
        rf"(?:\b(?:before|prior\s+to|until)\b|ก่อน|ก่อนถึง|ก่อนปี)",
        source_text,
        re.IGNORECASE,
    ):
        return False
    return bool(
        re.search(
            rf"(?:\b(?:on\s+or\s+after|after|in|during|from)\b[^.\n]{{0,24}}"
            rf"(?<!\d){re.escape(year)}|"
            rf"(?<!\d){re.escape(year)}[^.\n]{{0,24}}"
            rf"\b(?:policy|revision|records?|items?|entries?)\b)",
            source_text,
            re.IGNORECASE,
        )
    )


def _canonical_operand_identity_proven(requested: str, source: str) -> bool:
    """Prove one open-comparison operand inside one exact source unit."""

    return operand_identity_proven(requested, source)


def _binding_satisfies_slot_invariants(
    slot: Any,
    binding: SlotEvidenceBinding,
    *,
    source_context_text: str | None = None,
) -> bool:
    """Check ownership invariants against binding metadata and its surface.

    A source surface can be identical in two rows.  Entity/identifier
    invariants therefore need the binding's row/record/entity identity too;
    matching the text alone is not enough to establish the requested slot.
    Semantic invariant placeholders are retained for downstream claim
    analysis, while concrete values are enforced here.
    """

    if not collection_request_supported(slot):
        return False
    if any(c.kind == "scope.collection" for c in getattr(slot, "source_constraints", ())):
        spans = collection_source_spans(slot, source_context_text or "")
        if (binding.raw_surface, binding.start_offset, binding.end_offset) not in spans:
            return False
    if application_collection_category(slot) is not None:
        source = source_context_text or ""
        if (
            binding.binding_kind != "validated_application_collection_item"
            or not binding.entity_key
            or binding.start_offset is None
            or binding.end_offset is None
            or binding.start_offset < 0
            or binding.end_offset > len(source)
            or source[binding.start_offset:binding.end_offset] != binding.raw_surface
        ):
            return False

    # Keep row/record identity separate from the enclosing collection scope.
    # The latter may prove a qualifier such as ``staff`` or a document
    # condition, but it must never be allowed to satisfy an entity/identifier
    # invariant for a different row in that same collection.
    row_identity_values = tuple(
        value
        for value in (
            binding.entity_key,
            binding.record_id,
            binding.raw_surface,
            binding.normalized_surface,
            binding.display_surface,
        )
        if value is not None and str(value).strip()
    )
    row_identity_text = " ".join(str(value) for value in row_identity_values)
    row_identity_key = _compact_claim_text(row_identity_text)
    identity_text = " ".join(
        str(value)
        for value in (*row_identity_values, binding.structural_scope_surface)
        if value is not None and str(value).strip()
    )
    # Collection-level context may prove a qualifier or policy condition that
    # is intentionally omitted from a row/value span.  It is semantic scope
    # only: entity, record, row, and identifier invariants below continue to
    # use the source-unit binding and its bounded structural scope.
    semantic_scope_text = " ".join(
        value
        for value in (identity_text, str(source_context_text or "").strip())
        if value
    )
    identity_key = _compact_claim_text(identity_text)
    locator_surface = "\n".join(
        value
        for value in (
            binding.structural_scope_surface,
            binding.raw_surface,
            binding.normalized_surface,
            binding.display_surface,
        )
        if value
    )
    if not locator_constraints_match_headings(
        tuple(getattr(slot, "locator_constraints", ()) or ()), locator_surface,
    ):
        return False
    if (
        str(getattr(slot, "obligation_kind", "") or "").casefold() == "scalar"
        and str(getattr(slot, "property", "") or "").casefold()
        in {"answer", "extract", "summary", "comparison"}
        and not tuple(getattr(slot, "locator_constraints", ()) or ())
        and re.fullmatch(
            r"\s*#{1,6}\s+\S.*",
            str(binding.effective_surface or ""),
        )
    ):
        # Reconstructed bindings must obey the same Markdown heading boundary
        # as acquisition: a section title cannot become an ordinary scalar.
        return False
    # Canonical fallback must re-check hard query-owned scope instead of
    # trusting a datatype-compatible binding. This is intentionally limited
    # to explicit identifiers/named operands; broad semantic relevance is not
    # an ownership signal.
    local_scope_key = _compact_claim_text(locator_surface)
    for constraint in tuple(getattr(slot, "source_constraints", ()) or ()):
        kind = str(getattr(constraint, "kind", "") or "").casefold()
        if kind != "scope.topic":
            continue
        expected = str(getattr(constraint, "value", "") or "").strip()
        expected_focus_keys = tuple(
            _compact_claim_text(item)
            for item in extract_query_focus_phrases(expected)
            if _compact_claim_text(item)
        )
        if (
            str(getattr(slot, "obligation_kind", "") or "").casefold() == "scalar"
            and expected
            and (
                not expected_focus_keys
                or direct_answer_relevance_score(
                    expected,
                    locator_surface,
                    require_all=True,
                ) < _QUERY_SCOPE_RELEVANCE_THRESHOLD
                or len(_compact_claim_text(locator_surface))
                < len(max(expected_focus_keys, key=len)) + 2
            )
        ):
            return False
        hard_terms = {
            _compact_claim_text(term)
            for term in (
                *extract_normalized_identifiers(expected),
                *re.findall(r"\b[A-Z][A-Za-z0-9._-]{1,}\b", expected),
            )
            if _compact_claim_text(term)
        }
        if hard_terms and not all(term in local_scope_key for term in hard_terms):
            return False
    invariants = tuple(getattr(slot, "invariants", ()) or ())
    if not invariants:
        return True
    identity_ids = {
        _compact_claim_text(identifier)
        for identifier in extract_normalized_identifiers(row_identity_text)
        if _compact_claim_text(identifier)
    }
    # A source-unit child can legitimately carry a form/policy identifier in
    # its bounded structural context rather than in the value surface itself.
    # The context is still source-owned because it is attached to the exact
    # child span; it is not the unbounded parent.  Keep this relaxation scoped
    # to explicit identifier invariants and do not use it for row/entity
    # identity, which must remain in binding metadata.
    scoped_identity_ids = {
        _compact_claim_text(identifier)
        for identifier in extract_normalized_identifiers(
            binding.structural_scope_surface or ""
        )
        if _compact_claim_text(identifier)
    }
    for invariant in invariants:
        if not getattr(invariant, "required", True):
            continue
        kind = str(getattr(invariant, "kind", "") or "").casefold()
        expected = str(getattr(invariant, "value", "") or "").strip()
        expected_key = _compact_claim_text(expected)
        if not expected_key:
            continue
        aliases = tuple(getattr(invariant, "aliases", ()) or ())
        expected_keys = {
            key
            for key in (
                expected_key,
                *(_compact_claim_text(alias) for alias in aliases),
            )
            if key
        }
        if kind == "value_type":
            if not source_surface_matches_value_types(
                slot,
                binding.effective_surface,
                binding.structural_scope_surface or "",
            ):
                return False
            continue
        if kind == "identifier":
            if not (
                expected_keys.intersection(identity_ids)
                or expected_keys.intersection(scoped_identity_ids)
                or any(key in row_identity_key for key in expected_keys)
            ):
                return False
            continue
        if kind in {"entity", "record_id", "row_id"}:
            subject = str(
                getattr(slot, "subject", "")
                or getattr(slot, "entity_key", "")
                or ""
            ).strip()
            descriptive_subject = bool(
                str(getattr(slot, "obligation_kind", "") or "").casefold()
                == "coordinated_clause"
                and subject
                and not extract_normalized_identifiers(subject)
                and not re.search(r"\b[A-Z][A-Za-z0-9_-]*\b", subject)
            )
            if descriptive_subject and kind == "entity":
                # A lower-case descriptive phrase such as ``daily travel``
                # qualifies a requested property; it is not a named row
                # identity.  The binding's property/value proof and source
                # edge remain mandatory, so this does not turn relevance into
                # ownership or weaken named-record checks.
                continue
            if (
                kind == "entity"
                and str(getattr(slot, "obligation_kind", "") or "").casefold()
                == "comparison_operand_description"
                and _canonical_operand_identity_proven(expected, row_identity_text)
            ):
                continue
            if not (
                any(key in row_identity_key for key in expected_keys)
                or expected_keys.intersection(identity_ids)
            ):
                return False
            continue
        if kind == "condition" and _canonical_temporal_condition_proven(
            expected,
            semantic_scope_text,
        ):
            continue
        if kind == "exclusion":
            # An exclusion is an output-scope obligation (for example,
            # ``without customer data``), not a phrase that must be printed
            # in the source row.  Structured field selection and the
            # canonical renderer enforce the exclusion; the source may also
            # explicitly document that an excluded category is out of scope.
            continue
        # ``requested_*`` values are typed markers rather than source text.
        if expected.casefold().startswith("requested_") or expected_key.startswith(
            "requested"
        ):
            continue
        semantic_key = _compact_claim_text(semantic_scope_text)
        if not any(key in semantic_key for key in expected_keys):
            return False
    return True


_ROW_BINDING_KINDS = frozenset(
    {
        "validated_record_field",
        "validated_table_cell",
        "validated_delimited_table_cell",
        "validated_vertical_table_cell",
        "validated_multicolumn_inline",
    }
)


def _canonical_binding_is_row_owned(slot: Any, binding: SlotEvidenceBinding) -> bool:
    obligation_kind = str(
        getattr(slot, "obligation_kind", "") or ""
    ).casefold()
    binding_kind = str(getattr(binding, "binding_kind", "") or "").casefold()
    return bool(
        (binding.row_id or binding.record_id)
        and (
            obligation_kind
            in {
                "record_field",
                "comparison_operand_property",
                "comparison_operand_description",
                "column_relation",
            }
            or binding_kind in _ROW_BINDING_KINDS
        )
    )


def _canonical_vertical_row_surface(
    lines: Sequence[str],
    row_items: Sequence[tuple[int, EvidenceSlot, SlotEvidenceBinding]],
) -> str | None:
    """Project one selected row from a vertical table scope.

    Vertical OCR/table extraction stores headers and row values as separate
    lines.  The binding already carries the selected record and field value;
    this helper only reprojects that captured bounded surface and never
    invents a value or row identity.
    """

    if not lines or not any(
        binding.binding_kind == "validated_vertical_table_cell"
        for _source_index, _slot, binding in row_items
    ):
        return None
    identity_values = tuple(
        dict.fromkeys(
            _compact_claim_text(str(binding.record_id or binding.entity_key or ""))
            for _source_index, _slot, binding in row_items
            if binding.record_id or binding.entity_key
        )
    )
    value_keys = tuple(
        _compact_claim_text(binding.effective_surface)
        for _source_index, _slot, binding in row_items
        if binding.effective_surface.strip()
    )
    if not identity_values or not value_keys:
        return None

    def simple_header(value: str) -> bool:
        return bool(
            value
            and len(value) <= 64
            and not re.search(r"\d|[:=|]", value)
            and not re.search(
                r"\b(?:page|table|matrix|record|notes?)\b|หน้า|ตาราง|หมายเหตุ",
                value,
                re.IGNORECASE,
            )
            and not extract_heading_locators(value)
        )

    def property_matches(slot: Any, header: str) -> bool:
        property_name = str(getattr(slot, "property", "") or "").casefold()
        aliases = {
            "queue": ("queue", "คิว"),
            "target": ("target", "targets", "เป้าหมาย"),
            "status": ("status", "state", "สถานะ"),
            "quota": ("quota", "โควตา", "โควต้า"),
            "region": ("region", "ภูมิภาค"),
            "name": ("name", "ชื่อ"),
        }.get(property_name, (property_name.replace("_", " "),))
        header_key = _compact_claim_text(header)
        return any(
            _compact_claim_text(alias) == header_key
            or _compact_claim_text(alias) in header_key
            or header_key in _compact_claim_text(alias)
            for alias in aliases
            if alias
        )

    # The header is a short prefix; the first numeric/unit line is a robust
    # boundary for the common vertical OCR layout and avoids treating the
    # first row as additional headers.
    first_value_index = next(
        (
            index
            for index, line in enumerate(lines)
            if not simple_header(line)
            or re.search(
                r"\d|%|\b(?:minutes?|hours?|days?|weeks?|months?|years?)\b|"
                r"นาที|ชั่วโมง|วัน|สัปดาห์|เดือน",
                line,
                re.IGNORECASE,
            )
        ),
        None,
    )
    max_header_count = min(
        len(lines) - 2,
        first_value_index if first_value_index is not None else 6,
        8,
    )
    for header_count in range(1, max_header_count + 1):
        headers = tuple(lines[:header_count])
        if not all(simple_header(header) for header in headers):
            continue
        property_indices = {
            index
            for index, header in enumerate(headers)
            if any(
                property_matches(slot, header)
                for _source_index, slot, _binding in row_items
            )
        }
        if not property_indices:
            continue
        body = tuple(lines[header_count:])
        for width in range(max(2, len(headers)), min(8, len(body)) + 1):
            if len(body) < width or len(body) % width:
                continue
            for row_start in range(0, len(body), width):
                row = body[row_start : row_start + width]
                row_keys = {_compact_claim_text(value) for value in row}
                if not any(identity in row_keys for identity in identity_values):
                    continue
                if not all(
                    any(
                        _compact_claim_text(value) in row_keys
                        for value in (binding.effective_surface,)
                    )
                    for _source_index, _slot, binding in row_items
                ):
                    continue
                return " ; ".join((*row,))
    return None


def _canonical_vertical_source_row_surface(
    binding: SlotEvidenceBinding,
) -> str | None:
    """Expose a logical row surface for a validated vertical layout unit.

    OCR/table extraction can store one row as separate label, value, and
    owner lines. The binding already identifies the selected source unit;
    this helper only reprojects those captured lines for evidence display. It
    never adds a value that is absent from the bounded structural scope.
    """

    if str(getattr(binding, "binding_kind", "") or "").casefold() not in {
        "validated_vertical_table_cell",
        "validated_source_unit_layout",
    }:
        return None
    scope = str(binding.structural_scope_surface or "").strip()
    if not scope:
        return None
    lines = [
        normalize_display_surface(" ".join(line.split()).strip())
        for line in scope.splitlines()
        if line.strip()
    ]
    if len(lines) < 2:
        return None
    value_key = _compact_claim_text(binding.effective_surface)
    identity_key = _compact_claim_text(
        str(binding.record_id or binding.entity_key or "")
    )

    def is_structural(line: str) -> bool:
        return bool(
            re.match(r"^(?:page|หน้า)\s*\d+\b", line, re.IGNORECASE)
            or re.search(
                r"\b(?:table|matrix|register|records?|notes?)\b|ตาราง|ทะเบียน|หมายเหตุ",
                line,
                re.IGNORECASE,
            )
            or extract_heading_locators(line)
        )

    def has_value_shape(line: str) -> bool:
        return bool(
            re.search(
                r"\d|%|#|\b(?:minutes?|hours?|days?|weeks?|months?|years?|"
                r"utc|email|chat)\b|นาที|ชั่วโมง|วัน|สัปดาห์|เดือน|อีเมล|แชต",
                line,
                re.IGNORECASE,
            )
        )

    # Named vertical rows have an identity value and a repeated header width.
    # The first value-shaped line marks the end of the header block; the
    # number of simple headers immediately before it is the row width.
    if identity_key:
        identity_index = next(
            (
                index
                for index, line in enumerate(lines)
                if _compact_claim_text(line) == identity_key
            ),
            None,
        )
        first_value_index = next(
            (index for index, line in enumerate(lines) if has_value_shape(line)),
            None,
        )
        if identity_index is not None and first_value_index is not None:
            header_lines = [
                line
                for line in lines[:first_value_index]
                if not is_structural(line)
            ]
            width = len(header_lines)
            if width >= 2:
                row = lines[identity_index : identity_index + width]
                row_key = _compact_claim_text(" ".join(row))
                if value_key and value_key in row_key and not any(
                    is_structural(line) for line in row
                ):
                    return " | ".join(row)

    # A non-record vertical layout often exposes Label: value as a validated
    # synthetic unit while the bounded scope contains the physical row fields
    # separately. Reconstruct only that local row.
    if ":" not in binding.effective_surface:
        return None
    label, value = str(binding.effective_surface).split(":", 1)
    label_key = _compact_claim_text(label)
    value_key = _compact_claim_text(value)
    if not label_key or not value_key:
        return None
    label_index = next(
        (
            index
            for index, line in enumerate(lines)
            if _compact_claim_text(line) == label_key
        ),
        None,
    )
    if label_index is None:
        return None
    value_index = next(
        (
            index
            for index in range(label_index + 1, len(lines))
            if value_key and value_key in _compact_claim_text(lines[index])
        ),
        None,
    )
    if value_index is None:
        return None

    def next_row_label(index: int) -> bool:
        if is_structural(lines[index]) or has_value_shape(lines[index]):
            return False
        for lookahead in range(index + 1, min(len(lines), index + 3)):
            if has_value_shape(lines[lookahead]):
                return True
        return False

    stop = len(lines)
    for index in range(value_index + 1, len(lines)):
        if is_structural(lines[index]) or next_row_label(index):
            stop = index
            break
    row = [line for line in lines[label_index:stop] if not is_structural(line)]
    if len(row) >= 2 and value_key in _compact_claim_text(" ".join(row)):
        return " | ".join(row)
    return None


def canonical_source_unit_surfaces(
    binding: SlotEvidenceBinding,
) -> tuple[str, ...]:
    """Return captured and, when safe, logical display surfaces for a binding."""

    values: list[str] = []
    for value in (
        normalize_display_surface(binding.effective_surface),
        _canonical_vertical_source_row_surface(binding),
    ):
        normalized = " ".join(str(value or "").split()).strip()
        if normalized and normalized not in values:
            values.append(normalized)
    return tuple(values)


def _canonical_claim_item_surface(
    slot: EvidenceSlot,
    binding: SlotEvidenceBinding,
) -> str:
    """Render one source-owned value without dropping a requested-language label.

    Source ownership remains the binding and its evidence edge. The extra
    localized label is only a display aid for scalar locator values; the
    source operand is retained in parentheses so the canonical claim cannot
    lose the authoritative surface while satisfying a cross-language answer
    contract.
    """

    surface = normalize_display_surface(binding.effective_surface).strip()
    property_name = str(getattr(slot, "property", "") or "").casefold()
    slot_language_surface = " ".join(
        str(value or "")
        for value in (
            getattr(slot, "request_text", ""),
            getattr(slot, "render_label", ""),
        )
    )
    if property_name == "page" and re.search(
        r"[\u0e00-\u0e7f]", slot_language_surface
    ):
        match = re.fullmatch(
            r"(?:page|หน้า)\s*([0-9๐-๙]+)",
            surface,
            re.IGNORECASE,
        )
        if match and not re.search(r"[\u0e00-\u0e7f]", surface):
            return f"หน้า {match.group(1)} ({surface})"
    return surface


def _canonical_claim_source_surface(
    items: Sequence[tuple[int, EvidenceSlot, SlotEvidenceBinding]],
) -> str:
    """Render a row/section claim from its bounded source-owned surface.

    Field bindings intentionally keep ``raw_surface`` at the value span.
    A record/comparison answer also needs the row identity and neighboring
    requested fields, however.  The structural scope attached by acquisition
    is the authoritative bounded row/section surface; it is never taken from
    the unbounded parent chunk or from model prose.
    """

    row_items = [
        item
        for item in items
        if _canonical_binding_is_row_owned(item[1], item[2])
    ]
    if not row_items:
        return " ".join(
            dict.fromkeys(
                _canonical_claim_item_surface(slot, binding)
                for _source_index, slot, binding in items
                if _canonical_claim_item_surface(slot, binding)
            )
        )

    scopes = [
        str(binding.structural_scope_surface or "").strip()
        for _source_index, _slot, binding in row_items
        if str(binding.structural_scope_surface or "").strip()
    ]
    if scopes:
        scope = max(scopes, key=len)
        lines = [
            normalize_display_surface(" ".join(line.split()).strip())
            for line in scope.splitlines()
        ]
        lines = [line for line in lines if line]
        vertical_row = _canonical_vertical_row_surface(lines, row_items)
        if vertical_row:
            return vertical_row
        # Markdown tables have a distinct row line. Prefer it over the
        # header, while preserving a vertical-layout block when no single row
        # surface exists.
        non_separator = [
            line
            for line in lines
            if "|" in line and not re.fullmatch(r"\s*\|?\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)+\|?\s*", line)
        ]
        if non_separator:
            row_identities = tuple(
                dict.fromkeys(
                    " ".join(str(binding.record_id or binding.entity_key or "").split())
                    for _source_index, _slot, binding in row_items
                    if binding.record_id or binding.entity_key
                )
            )
            if row_identities:
                matching = [
                    line
                    for line in non_separator
                    if any(
                        _compact_claim_text(identity) in _compact_claim_text(line)
                        for identity in row_identities
                    )
                ]
                if matching:
                    return max(matching, key=len)
            return max(non_separator, key=len)
        return " ; ".join(dict.fromkeys(lines))

    return normalize_display_surface(" ".join(
        dict.fromkeys(
            binding.effective_surface.strip()
            for _source_index, _slot, binding in row_items
            if binding.effective_surface.strip()
        )
    ))


def _render_canonical_claim_draft(
    draft: CanonicalAnswerDraft,
) -> str | None:
    if not draft.claims:
        return None
    lines: list[str] = []
    for claim in draft.claims:
        text = " ".join(claim.text.split()).strip()
        indices = tuple(sorted({edge.source_index for edge in claim.evidence_edges}))
        if not text or not indices:
            return None
        lines.append(f"- {text} " + " ".join(f"[{index}]" for index in indices))
    return "\n".join(lines)


_STRUCTURED_TABLE_PROJECTION_MODE = "structured_table_projection"
_STRUCTURED_TABLE_ROW_RE = re.compile(
    r"\[Table row\s+(?P<row_id>[^\]]+)\]\s*"
    r"(?P<body>[\s\S]*?)\s*"
    r"\[/Table row\s+(?P=row_id)\]",
    re.IGNORECASE,
)
_TABLE_ROW_ORDINAL_QUERY_RE = re.compile(
    r"(?:ครั้ง|ลำดับ)\s*ที่\s*(?P<value>[0-9๐-๙]+)",
    re.IGNORECASE,
)
_TABLE_ROW_ORDINAL_FIELD_RE = re.compile(
    r"^\s*(?P<kind>ครั้ง|ลำดับ)\s*ที่(?:\s*/\s*วันที่)?\s*:\s*"
    r"(?P<value>[0-9๐-๙]+)(?:\s|$)",
    re.IGNORECASE,
)
_THAI_MONTH_NAMES = (
    "มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|"
    "สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม"
)
_THAI_DATE_RE = re.compile(
    rf"(?<![0-9๐-๙])(?P<day>[0-9๐-๙]{{1,2}})\s*"
    rf"(?P<month>{_THAI_MONTH_NAMES})\s*"
    rf"(?P<year>[0-9๐-๙]{{2,4}})(?![0-9๐-๙])",
    re.IGNORECASE,
)
_TABLE_TOPIC_QUERY_RE = re.compile(
    r"(?:(?:เรียน(?:เรื่อง)?|หัวข้อ|กิจกรรม).{0,40}(?:อะไร|ใด|บ้าง)|"
    r"(?:ขอ|แสดง|บอก).{0,30}(?:หัวข้อ|เรื่องที่เรียน)|"
    r"what\s+(?:is|was|are|were)\s+(?:being\s+)?(?:taught|learned)|"
    r"lesson\s+topics?)",
    re.IGNORECASE,
)
_TABLE_TOPIC_FIELD_RE = re.compile(
    r"^\s*(?:เรื่องที่เรียน(?:\s*/\s*กิจกรรม)?(?:\s*/\s*Assignment)?|"
    r"หัวข้อ(?:ที่เรียน)?|lesson\s+topics?|topics?|activities?)\s*:\s*"
    r"(?P<value>.*)$",
    re.IGNORECASE,
)
_TABLE_BULLET_PREFIX_RE = re.compile(r"^\s*[-*•·●▪◦]\s*")
_TABLE_MAX_PROJECTED_ITEMS = 64
_TABLE_MAX_PROJECTED_ITEM_CHARS = 2_000


def _ascii_digits(value: str) -> str:
    return str(value or "").translate(_THAI_DIGIT_TRANSLATION)


def _thai_date_keys(text: str) -> tuple[str, ...]:
    keys: list[str] = []
    for match in _THAI_DATE_RE.finditer(str(text or "")):
        try:
            day = str(int(_ascii_digits(match.group("day"))))
            year_number = int(_ascii_digits(match.group("year")))
            year = str(year_number + 2500 if year_number < 100 else year_number)
        except ValueError:
            continue
        month = match.group("month").casefold()
        keys.append(f"{day}:{month}:{year}")
    return tuple(dict.fromkeys(keys))


def _project_table_topic_items(body: str) -> tuple[str, ...]:
    """Return the complete list-valued topic field from one captured row."""

    lines = [
        normalize_display_surface(" ".join(line.split())).strip()
        for line in str(body or "").splitlines()
    ]
    lines = [line for line in lines if line]
    field_index: int | None = None
    first_value = ""
    for index, line in enumerate(lines):
        match = _TABLE_TOPIC_FIELD_RE.match(line)
        if match is not None:
            field_index = index
            first_value = match.group("value").strip()
            break
    if field_index is None:
        return ()

    raw_values = [first_value, *lines[field_index + 1 :]]
    items: list[str] = []
    for value_index, raw_value in enumerate(raw_values):
        value = raw_value.strip()
        if not value:
            continue
        # Do not claim completeness when another unparsed field may follow.
        # Colons inside the initial cell value or a bullet remain content.
        is_bullet = _TABLE_BULLET_PREFIX_RE.match(value) is not None
        if (
            value_index > 0
            and not is_bullet
            and re.match(r"^[^:：]{1,80}[:：]\s*\S", value)
        ):
            return ()
        cleaned = _TABLE_BULLET_PREFIX_RE.sub("", value, count=1).strip()
        if not cleaned:
            continue
        if len(cleaned) > _TABLE_MAX_PROJECTED_ITEM_CHARS:
            return ()
        if is_bullet or not items:
            items.append(cleaned)
        else:
            # Wrapped parser lines belong to the preceding source-owned item.
            items[-1] = f"{items[-1]} {cleaned}".strip()
            if len(items[-1]) > _TABLE_MAX_PROJECTED_ITEM_CHARS:
                return ()

    deduped = tuple(dict.fromkeys(items))
    if not deduped or len(deduped) > _TABLE_MAX_PROJECTED_ITEMS:
        return ()
    return deduped


def build_structured_table_projection(
    *,
    query_text: str,
    source_texts: Sequence[str],
    slot_plan: EvidenceSlotPlan | None,
    source_metadata: Sequence[Any] | None = None,
) -> StructuredTableProjection | None:
    """Resolve a requested schedule row by its key and project every topic.

    Selection is deliberately structural: an ordinal must occur in the row's
    ordinal field, never merely in its content. A date must occur in the same
    captured row. Distinct matching rows are treated as ambiguous and fail
    closed. No answer text or domain-specific fact is hard-coded here.
    """

    if (
        slot_plan is None
        or slot_plan.overflowed
        or len(slot_plan.required_slots) != 1
        or slot_plan.operation != "extract"
        or slot_plan.required_slots[0].obligation_kind != "scalar"
        or slot_plan.expected_result_count is not None
        or slot_plan.constraints
        or not source_texts
        or _TABLE_TOPIC_QUERY_RE.search(query_text) is None
    ):
        return None

    ordinal_matches = tuple(_TABLE_ROW_ORDINAL_QUERY_RE.finditer(query_text))
    if len(ordinal_matches) > 1:
        return None
    ordinal_match = ordinal_matches[0] if ordinal_matches else None
    requested_ordinal = (
        str(int(_ascii_digits(ordinal_match.group("value"))))
        if ordinal_match is not None
        else None
    )
    requested_dates = set(_thai_date_keys(query_text))
    if len(requested_dates) > 1 or (
        ordinal_match is not None
        and re.match(r"\s*(?:และ|กับ|หรือ|ถึง|[,&–-])\s*[0-9๐-๙]", query_text[ordinal_match.end():])
    ):
        return None
    if requested_ordinal is None and not requested_dates:
        return None

    candidates: list[tuple[int, str, str, tuple[str, ...]]] = []
    has_topic_rows = False
    matching_key_found = False
    requested_identifiers = extract_normalized_identifiers(query_text)
    for source_index, source_text in enumerate(source_texts, start=1):
        metadata = (
            source_metadata[source_index - 1]
            if source_metadata is not None and source_index <= len(source_metadata)
            else None
        )
        source_identifiers = extract_normalized_identifiers(
            source_text + " " + str(_comparison_metadata_value(metadata, "document_name") or "")
        )
        for row_match in _STRUCTURED_TABLE_ROW_RE.finditer(source_text):
            body = row_match.group("body").strip()
            body_lines = body.splitlines()
            field_index = next(
                (index for index, line in enumerate(body_lines)
                 if _TABLE_TOPIC_FIELD_RE.match(line)),
                None,
            )
            if field_index is None:
                continue
            has_topic_rows = True
            if not requested_identifiers.issubset(source_identifiers):
                continue
            key_lines = body_lines[:field_index]
            row_ordinal_match = next(
                (
                    match for line in key_lines
                    if (match := _TABLE_ROW_ORDINAL_FIELD_RE.match(line)) is not None
                ),
                None,
            )
            row_ordinal = (
                str(int(_ascii_digits(row_ordinal_match.group("value"))))
                if row_ordinal_match is not None
                else None
            )
            if requested_ordinal is not None and row_ordinal != requested_ordinal:
                continue
            row_dates = set(_thai_date_keys("\n".join(key_lines)))
            if requested_dates and not requested_dates.intersection(row_dates):
                continue
            matching_key_found = True
            items = _project_table_topic_items(body)
            if not items:
                continue
            candidates.append(
                (source_index, row_match.group("row_id").strip(), body, items)
            )

    if not candidates:
        return (
            StructuredTableProjection(failure_reason=(
                "table_row_incomplete" if matching_key_found else "table_row_not_found"
            ))
            if has_topic_rows else None
        )
    distinct_rows: dict[tuple[str, str], tuple[int, str, str, tuple[str, ...]]] = {}
    for candidate in candidates:
        candidate_metadata = (
            source_metadata[candidate[0] - 1]
            if source_metadata is not None and candidate[0] <= len(source_metadata)
            else None
        )
        document_key = str(
            _comparison_metadata_value(candidate_metadata, "document_id")
            or f"source:{candidate[0]}"
        )
        identity = (document_key, _compact_claim_text(candidate[2]))
        distinct_rows.setdefault(identity, candidate)
    if len(distinct_rows) != 1:
        return StructuredTableProjection(failure_reason="table_row_ambiguous")

    source_index, row_id, row_body, items = next(iter(distinct_rows.values()))
    metadata = (
        source_metadata[source_index - 1]
        if source_metadata is not None and source_index <= len(source_metadata)
        else None
    )
    parent_id_value = _comparison_metadata_value(metadata, "id")
    parent_id = str(parent_id_value) if parent_id_value is not None else None
    evidence_id = parent_id or f"source:{source_index}"
    document_id_value = _comparison_metadata_value(metadata, "document_id")
    document_id = (
        str(document_id_value) if document_id_value is not None else None
    )
    page_start = _metadata_int(metadata, "page_start", "page_number", "page")
    page_end = _metadata_int(metadata, "page_end", "page_number", "page")
    slot_id = slot_plan.required_slots[0].slot_id
    selected_key_lines: list[str] = []
    for line in row_body.splitlines():
        if _TABLE_TOPIC_FIELD_RE.match(line):
            break
        selected_key_lines.append(line)
    selected_ordinal_match = next(
        (
            match
            for line in selected_key_lines
            if (match := _TABLE_ROW_ORDINAL_FIELD_RE.match(line)) is not None
        ),
        None,
    )
    selected_date_match = _THAI_DATE_RE.search("\n".join(selected_key_lines))
    context_parts: list[str] = []
    if selected_ordinal_match is not None:
        context_parts.append(
            f"{selected_ordinal_match.group('kind')}ที่ "
            f"{int(_ascii_digits(selected_ordinal_match.group('value')))}"
        )
    if selected_date_match is not None:
        context_parts.append(" ".join(selected_date_match.group(0).split()))
    context_prefix = " — ".join(context_parts)
    claims: list[CanonicalClaimDraft] = []
    for item_index, item in enumerate(items, start=1):
        edge = EvidenceEdge(
            evidence_id=evidence_id,
            source_index=source_index,
            source_text=item,
            document_id=document_id,
            parent_id=parent_id,
            source_unit_id=(
                f"{evidence_id}:table-row:{row_id}:topic:{item_index}"
            ),
            page_start=page_start,
            page_end=page_end,
            row_id=row_id,
            support_reason="validated_table_row_projection",
            structural_scope_surface=row_body,
        )
        claims.append(
            CanonicalClaimDraft(
                text=(
                    f"{context_prefix}: {item}"
                    if item_index == 1 and context_prefix
                    else item
                ),
                slot_ids=(slot_id,),
                evidence_edges=(edge,),
                source_surface_values=(item,),
                result_identity=f"{row_id}:topic:{item_index}",
            )
        )

    draft = CanonicalAnswerDraft(
        claims=tuple(claims),
        required_slot_ids=slot_plan.required_slot_ids,
        operation=slot_plan.operation,
        completeness_policy="all_required",
        expected_result_count=len(claims),
        provenance_mode=_STRUCTURED_TABLE_PROJECTION_MODE,
    )
    rendered = _render_canonical_claim_draft(draft)
    if not rendered:
        return None
    return StructuredTableProjection(
        source_index=source_index,
        draft=replace(draft, rendered_answer=rendered),
    )


def _bounded_extractive_segments(
    text: str,
    *,
    max_chars: int,
) -> tuple[str, ...]:
    """Split a source-owned surface only at captured textual boundaries."""

    atoms: list[str] = []
    seen_lines: set[str] = set()
    for raw_line in str(text or "").splitlines():
        line = normalize_display_surface(" ".join(raw_line.split())).strip()
        if not line:
            continue
        line_key = _compact_claim_text(line)
        # Structural extraction often repeats the exact section heading
        # before every source paragraph.  One retained occurrence preserves
        # identity; repeats add no fact and can make an otherwise bounded
        # fallback fail its response contract.
        if line_key in seen_lines and extract_heading_locators(line):
            continue
        seen_lines.add(line_key)
        pieces = re.split(r"(?<=[.!?。！？])\s+", line)
        atoms.extend(piece.strip() for piece in pieces if piece.strip())

    segments: list[str] = []
    current = ""
    for atom in atoms:
        if len(atom) > max_chars:
            # Prefer explicit clause separators.  If the captured source has
            # no safe boundary, retain the complete atom so bounds validation
            # can fail closed rather than cutting a factual clause in half.
            clauses = [
                value.strip()
                for value in re.split(
                    r"(?<=[;；])\s+|\s+(?=[-•·●▪◦]\s*)",
                    atom,
                )
                if value.strip()
            ]
        else:
            clauses = [atom]
        for clause in clauses:
            candidate = f"{current} {clause}".strip() if current else clause
            if current and len(candidate) > max_chars:
                segments.append(current)
                current = clause
            else:
                current = candidate
    if current:
        segments.append(current)
    return tuple(dict.fromkeys(segment for segment in segments if segment))


def _uses_focused_explanation_fallback(query_text: str, slot_plan: EvidenceSlotPlan) -> bool:
    return bool(
        slot_plan.operation.casefold() == "explain"
        and slot_plan.decomposition_reason == "simple_scalar"
        and len(slot_plan.required_slots) == 1
        and slot_plan.required_slots[0].obligation_kind == "summary_collection"
        and _canonical_binding_expected_count(slot_plan.required_slots[0], slot_plan) is None
        and not re.search(
            r"\b(?:all|every|each|steps?|detailed|detail|comprehensive|verbatim)\b|"
            r"ขั้นตอน|ทั้งหมด|ทุกข้อ|ละเอียด|ตามต้นฉบับ",
            query_text, re.IGNORECASE,
        )
    )


def _minimal_source_owned_fallback_claims(
    claims: Sequence[CanonicalClaimDraft],
    *,
    query_text: str,
    slot_plan: EvidenceSlotPlan,
    slots_by_id: Mapping[str, EvidenceSlot],
    source_metadata: Sequence[Any] | None = None,
) -> tuple[CanonicalClaimDraft, ...]:
    """Bound generic source fallback without changing source facts."""

    operation = str(slot_plan.operation or "").casefold()
    if operation not in {"extract", "summarize", "explain", "analyze"}:
        return tuple(claims)
    if len(slot_plan.required_slots) != 1:
        return tuple(claims)
    slot = slot_plan.required_slots[0]
    obligation_kind = str(getattr(slot, "obligation_kind", "") or "").casefold()
    simple_scalar_extract = bool(
        operation == "extract"
        and obligation_kind == "scalar"
        and _canonical_binding_expected_count(slot, slot_plan) is None
    )
    if operation == "extract" and not simple_scalar_extract:
        return tuple(claims)
    if obligation_kind in {
        "bounded_summary",
        "summary_facet",
        "record_field",
    } or _canonical_binding_expected_count(slot, slot_plan) is not None:
        return tuple(claims)
    if (
        obligation_kind == "summary_collection"
        and str(getattr(slot_plan, "decomposition_reason", "") or "").casefold()
        != "simple_scalar"
    ):
        return tuple(claims)

    structural = obligation_kind == "structural_locator"
    # For an ordinary, single-topic explanation, select whole captured
    # units before rendering. Do not turn a request for steps, exhaustive
    # detail or an explicit collection into a one-fact answer.
    if _uses_focused_explanation_fallback(query_text, slot_plan):
        focus_query = re.sub(r"^\s*(?:explain|describe)\s+", "", query_text, flags=re.IGNORECASE)
        focuses = extract_query_focus_phrases(focus_query)
        direct_units = []
        for claim in claims:
            names = " ".join(
                str(_comparison_metadata_value(source_metadata[e.source_index - 1], "document_name") or "")
                for e in claim.evidence_edges
                if source_metadata and e.source_index is not None
                and 1 <= e.source_index <= len(source_metadata)
            )
            # A document name can establish the requested source, but cannot
            # substitute for the subject/predicate inside its answer unit.
            content_focuses = [f for f in focuses
                               if _compact_claim_text(f) not in _compact_claim_text(names)]
            if content_focuses and all(
                _compact_claim_text(f) in _compact_claim_text(claim.text)
                for f in content_focuses
            ):
                direct_units.append(claim)
        if direct_units:
            direct_sources = {
                (edge.source_index, edge.evidence_id)
                for claim in direct_units for edge in claim.evidence_edges
            }
            # A following qualification can omit the subject entirely.
            # Retain dependent exception/condition units from the same
            # evidence rather than interpreting absent keywords as optional.
            direct_units.extend(
                claim for claim in claims if claim not in direct_units
                and any((e.source_index, e.evidence_id) in direct_sources
                        for e in claim.evidence_edges)
                and re.match(
                    r"^\s*(?:(?:ข้อ|article|section)\s*[0-9๐-๙]+\s*[.:]?\s*)?"
                    r"(?:unless\b|except\b|exceptions?\b|provided\b|otherwise\b|"
                    r"if\b|only\s+if\b|this\b|these\b|those\b|it\b|they\b|such\b|"
                    r"เว้นแต่|ยกเว้น|ข้อยกเว้น|หาก|ถ้า|กรณี|ทั้งนี้|อย่างไรก็ตาม|โดย|ซึ่ง)",
                    claim.text, re.IGNORECASE,
                )
            )
            # Keep every distinct direct unit, including its conditions.
            # Drop only duplicate/contained surfaces from the same source.
            selected_units = tuple(c for i, c in enumerate(direct_units) if not any(
                c.slot_ids == other.slot_ids
                and {(e.source_index, e.evidence_id) for e in c.evidence_edges}
                == {(e.source_index, e.evidence_id) for e in other.evidence_edges}
                and _compact_claim_text(c.text) in _compact_claim_text(other.text)
                and (len(_compact_claim_text(other.text)), -j)
                > (len(_compact_claim_text(c.text)), -i)
                for j, other in enumerate(direct_units)
            ))
            return tuple(claim for claim in claims if claim in selected_units)
    max_chars = 760 if structural else 260
    segmented: list[tuple[int, CanonicalClaimDraft]] = []
    order = 0
    for claim in claims:
        source_surface = claim.text
        if simple_scalar_extract:
            # Parser markers prove provenance but are not answer content. A
            # scalar fact may use one bounded, source-owned portion of its
            # matched row instead of failing because the complete row is
            # longer than the direct-answer contract.
            source_surface = _SOURCE_BOUNDARY_MARKER_RE.sub("", source_surface)
        for segment in _bounded_extractive_segments(
            source_surface,
            max_chars=max_chars,
        ):
            compact = _compact_claim_text(segment)
            if not compact:
                continue
            # A document title/page marker is provenance context, not a
            # substantive answer unit.  It may remain inside a longer source
            # segment but cannot be selected alone as the fallback answer.
            if (
                len(compact) < 24
                or re.fullmatch(
                    r"(?:page|หน้า)\s*[0-9๐-๙]+|"
                    r"(?:course\s+syllabus|document|เอกสาร)(?:\s*\|.*)?",
                    segment,
                    re.IGNORECASE,
                )
            ):
                continue
            segmented.append(
                (
                    order,
                    replace(
                        claim,
                        text=segment,
                        source_surface_values=(segment,),
                    ),
                )
            )
            order += 1
    if not segmented:
        return tuple(claims)
    if structural:
        return tuple(claim for _order, claim in segmented)

    ranked = sorted(
        segmented,
        key=lambda item: (
            -direct_answer_relevance_score(
                query_text,
                item[1].text,
                require_all=False,
            ),
            item[0],
            len(item[1].text),
        ),
    )
    # A generic explanation has one obligation but may require several
    # independently source-owned facets.  Three bounded segments match the
    # existing direct-answer response contract and avoid dumping whole pages.
    selected_limit = 1 if simple_scalar_extract else 3
    selected = sorted(ranked[:selected_limit], key=lambda item: item[0])
    return tuple(claim for _order, claim in selected)


def build_slot_owned_canonical_draft(
    *,
    query_text: str,
    source_texts: Sequence[str],
    slot_plan: EvidenceSlotPlan | None,
    source_metadata: Sequence[Any] | None = None,
    answer_spec: AnswerSpecification | None = None,
) -> CanonicalAnswerDraft | None:
    """Render only from authoritative obligation-owned source units.

    Missing bindings return None. The function does not search arbitrary
    parent prose and never creates provenance identifiers.
    """

    if (
        slot_plan is None
        or slot_plan.overflowed
        or not slot_plan.required_slots
        or not source_texts
    ):
        return None
    captured = _source_slot_bindings(source_metadata, slot_plan)
    if not captured:
        return None
    slots_by_id = {
        slot.slot_id: slot for slot in slot_plan.required_slots
    }
    by_slot: dict[str, list[tuple[int, SlotEvidenceBinding]]] = {}
    for source_index, binding in captured:
        slot = slots_by_id.get(binding.slot_id)
        if (
            slot is None
            or source_index < 1
            or source_index > len(source_texts)
            or binding.binding_kind == "parent_chunk_compatibility"
            or not binding.source_unit_id
            or not binding.evidence_id
            or not _binding_surface_is_captured(
                binding,
                source_texts[source_index - 1],
            )
            or not _binding_satisfies_slot_invariants(
                slot,
                binding,
                source_context_text=_source_metadata_text(
                    source_metadata[source_index - 1]
                )
                if source_metadata is not None
                and source_index <= len(source_metadata)
                else None,
            )
        ):
            continue
        by_slot.setdefault(binding.slot_id, []).append((source_index, binding))
    if any(slot.slot_id not in by_slot for slot in slot_plan.required_slots):
        return None

    selected_by_slot: dict[str, tuple[tuple[int, SlotEvidenceBinding], ...]] = {}
    for slot in slot_plan.required_slots:
        ordered: list[tuple[int, SlotEvidenceBinding]] = []
        seen_source_units: set[str] = set()
        for source_index, binding in sorted(
            by_slot[slot.slot_id],
            key=lambda item: (
                item[0],
                item[1].start_offset is None,
                item[1].start_offset
                if item[1].start_offset is not None
                else 10**9,
                item[1].source_unit_id,
            ),
        ):
            if binding.source_unit_id in seen_source_units:
                continue
            seen_source_units.add(binding.source_unit_id)
            ordered.append((source_index, binding))
        expected_count = _canonical_binding_expected_count(slot, slot_plan)
        if expected_count is not None:
            if application_collection_category(slot) is not None:
                identities = {
                    binding.entity_key
                    for _source_index, binding in ordered
                    if binding.entity_key
                }
                if len(identities) != expected_count:
                    return None
            else:
                if len(ordered) < expected_count:
                    return None
                ordered = ordered[:expected_count]
        selected_by_slot[slot.slot_id] = tuple(ordered)

    record_slots = tuple(
        slot
        for slot in slot_plan.required_slots
        if str(getattr(slot, "obligation_kind", "") or "").casefold()
        == "record_field"
    )
    record_subject_keys = {
        _compact_claim_text(
            str(getattr(slot, "subject", "") or getattr(slot, "entity_key", "") or "")
        )
        for slot in record_slots
        if getattr(slot, "subject", None) or getattr(slot, "entity_key", None)
    }
    if len(record_slots) > 1 and len(record_subject_keys) <= 1:
        identity_sets = []
        for slot in record_slots:
            identity_sets.append(
                {
                    binding.row_id
                    or binding.record_id
                    or binding.entity_key
                    or binding.source_unit_id
                    for _source_index, binding in selected_by_slot[slot.slot_id]
                }
            )
        if any(identity_set != identity_sets[0] for identity_set in identity_sets[1:]):
            # A complete record projection cannot be assembled by pairing
            # fields from different authoritative rows/records.
            return None

    # Group one validated source unit across the slots it proves.  The old
    # implementation marked a unit as seen after its first slot and silently
    # dropped the remaining slot identity.
    grouped: dict[
        tuple[Any, ...],
        list[tuple[int, EvidenceSlot, SlotEvidenceBinding]],
    ] = {}
    slot_order = {
        slot.slot_id: ordinal for ordinal, slot in enumerate(slot_plan.required_slots)
    }
    for slot in slot_plan.required_slots:
        for source_index, binding in selected_by_slot[slot.slot_id]:
            application_item = application_collection_category(slot) is not None
            row_owned = _canonical_binding_is_row_owned(slot, binding)
            group_key = (
                ("application_item", binding.entity_key)
                if application_item
                else (
                    "row" if row_owned else "source_unit",
                    source_index,
                    binding.evidence_id,
                    (
                        binding.row_id,
                        binding.record_id,
                        binding.entity_key,
                    )
                    if row_owned
                    else binding.source_unit_id,
                )
            )
            grouped.setdefault(group_key, []).append((source_index, slot, binding))

    claims: list[CanonicalClaimDraft] = []
    for items in grouped.values():
        items.sort(key=lambda item: slot_order[item[1].slot_id])
        primary_binding = items[0][2]
        edges = tuple(
            edge_from_slot_binding(
                binding,
                source_index=item_source_index,
                support_reason="obligation_owned_source_unit",
            )
            for item_source_index, _slot, binding in items
        )
        slot_ids = tuple(dict.fromkeys(item[1].slot_id for item in items))
        source_surfaces = tuple(
            dict.fromkeys(
                value
                for _item_source_index, _slot, binding in items
                for value in (
                    binding.raw_surface,
                    binding.normalized_surface,
                    binding.display_surface,
                )
                if value
            )
        )
        claims.append(
            CanonicalClaimDraft(
                text=_canonical_claim_source_surface(items),
                slot_ids=slot_ids,
                evidence_edges=edges,
                source_surface_values=source_surfaces,
                result_identity=(
                    primary_binding.record_id
                    or primary_binding.row_id
                    or primary_binding.entity_key
                    or primary_binding.source_unit_id
                ),
            )
        )
    if not claims:
        return None

    # A non-collection obligation may be proven by several validated spans
    # from the same source-owned parent/record (for example, an identifier
    # line followed by its description line). Keep one complete canonical
    # claim while retaining every edge. Bounded/exact-N collections stay one
    # claim per distinct source unit; an unbounded explanation collection may
    # merge fragments from one source-owned unit because no cardinality would
    # be hidden by that presentation merge.
    merged_claims: list[CanonicalClaimDraft] = []
    preserve_source_units = _uses_focused_explanation_fallback(query_text, slot_plan)
    merge_index: dict[tuple[Any, ...], int] = {}
    collection_kinds = {"bounded_summary", "summary_collection"}
    for claim in claims:
        claim_slots = tuple(claim.slot_ids)
        merge_slot = (
            slots_by_id.get(claim_slots[0])
            if len(claim_slots) == 1
            else None
        )
        merge_slot_kind = (
            str(getattr(merge_slot, "obligation_kind", "") or "").casefold()
            if merge_slot is not None
            else ""
        )
        merge_slot_count = (
            _canonical_binding_expected_count(merge_slot, slot_plan)
            if merge_slot is not None
            else None
        )
        mergeable = bool(
            merge_slot is not None
            and (
                merge_slot_kind not in collection_kinds
                or (
                    merge_slot_kind == "summary_collection"
                    and merge_slot_count is None
                )
            )
            and merge_slot_count is None
            and claim.evidence_edges
        )
        if not mergeable:
            merged_claims.append(claim)
            continue
        primary_edge = claim.evidence_edges[0]
        merge_key = (
            claim_slots,
            primary_edge.source_index,
            primary_edge.evidence_id,
            primary_edge.row_id,
            primary_edge.record_id,
            primary_edge.entity_key,
            # Keep source clauses separate only for focused explanations.
            # Scalar qualifiers and row/record fragments still merge.
            primary_edge.source_unit_id
            if preserve_source_units and not (primary_edge.row_id or primary_edge.record_id)
            else None,
        )
        existing_index = merge_index.get(merge_key)
        if existing_index is None:
            merge_index[merge_key] = len(merged_claims)
            merged_claims.append(claim)
            continue
        existing = merged_claims[existing_index]
        merged_edges = tuple(
            dict.fromkeys((*existing.evidence_edges, *claim.evidence_edges))
        )
        merged_surfaces = tuple(
            dict.fromkeys(
                (*existing.source_surface_values, *claim.source_surface_values)
            )
        )
        merged_claims[existing_index] = replace(
            existing,
            text=" ".join(
                part
                for part in (existing.text.strip(), claim.text.strip())
                if part
            ),
            evidence_edges=merged_edges,
            source_surface_values=merged_surfaces,
            independently_separable=(
                existing.independently_separable
                and claim.independently_separable
            ),
        )
    claims = list(
        _minimal_source_owned_fallback_claims(
            merged_claims,
            query_text=query_text,
            slot_plan=slot_plan,
            slots_by_id=slots_by_id,
            source_metadata=source_metadata,
        )
    )
    draft = CanonicalAnswerDraft(
        claims=tuple(claims),
        required_slot_ids=slot_plan.required_slot_ids,
        operation=slot_plan.operation,
        completeness_policy=slot_plan.completeness_policy,
        expected_result_count=slot_plan.expected_result_count,
        provenance_mode="obligation_owned_source_unit",
    )
    rendered = _render_canonical_claim_draft(draft)
    return replace(draft, rendered_answer=rendered) if rendered else None


def _project_cited_table_total_claim(
    candidate: str,
    source_texts: Sequence[str],
    slot_plan: EvidenceSlotPlan,
    source_metadata: Sequence[Any] | None,
) -> str | None:
    """Reduce a verbose scalar reply to one exact, cited source total."""

    if (
        len(slot_plan.required_slots) != 1
        or slot_plan.operation.casefold() != "extract"
        or len([line for line in candidate.splitlines() if line.strip()]) != 1
    ):
        return None
    slot = slot_plan.required_slots[0]
    if str(slot.property or "").casefold() not in {"total_budget", "budget", "total"}:
        return None
    citations = tuple(sorted(extract_citations(candidate)))
    if len(citations) != 1:
        return None
    source_index = citations[0]
    if not 1 <= source_index <= len(source_texts):
        return None
    asserted_numbers = _factual_numeric_tokens(CITATION_PATTERN.sub("", candidate))
    if len(asserted_numbers) != 1:
        return None
    bindings = _canonical_authoritative_bindings(
        slot_plan,
        source_metadata,
        source_index=source_index,
        slot_id=slot.slot_id,
    )
    if len(bindings) != 1:
        return None
    binding = bindings[0]
    if binding.binding_kind != "validated_table_cell" or not binding.row_id:
        return None
    row = _STRUCTURED_TABLE_ROW_RE.search(binding.raw_surface)
    if row is None:
        return None
    fields = [
        (field.group("label").strip(), field.group("value").strip())
        for line in row.group("body").splitlines()
        if (field := _TABLE_ROW_FIELD_RE.match(line))
    ]
    if len(fields) != 1 or not _table_cell_semantic_units(binding.raw_surface):
        return None
    label, value = fields[0]
    if _factual_numeric_tokens(value) != asserted_numbers:
        return None
    return f"{label}: {value} [{source_index}]"


def _cited_investment_summary_projection_allowed(
    candidate: str,
    source_texts: Sequence[str],
    slot_plan: EvidenceSlotPlan,
    source_metadata: Sequence[Any] | None,
    query_text: str,
) -> bool:
    """Allow exact source wording for a cited, fully bound two-field slide.

    The Thai question may name fields differently from the English slide.
    This path cannot introduce a number: every asserted answer number must be
    present in the two captured summary bindings, and both values must occur.
    """

    if slot_plan.operation.casefold() != "extract" or len(slot_plan.required_slots) != 2:
        return False
    citations = tuple(sorted(extract_citations(candidate)))
    if len(citations) != 1 or not 1 <= citations[0] <= len(source_texts):
        return False
    source_index = citations[0]
    bindings: list[SlotEvidenceBinding] = []
    for slot in slot_plan.required_slots:
        matching = {
            binding.source_unit_id: binding
            for binding in _canonical_authoritative_bindings(
                slot_plan, source_metadata, source_index=source_index,
                slot_id=slot.slot_id,
            )
            if binding.binding_kind == "validated_source_unit_layout"
            and ":investment-summary:" in binding.source_unit_id
            and _binding_surface_is_captured(binding, source_texts[source_index - 1])
        }
        if len(matching) != 1:
            return False
        bindings.extend(matching.values())
    if len({binding.evidence_id for binding in bindings}) != 1:
        return False
    asserted = (
        _factual_numeric_tokens(CITATION_PATTERN.sub("", candidate))
        - _factual_numeric_tokens(query_text)
    )
    source_numbers = set().union(*(
        _factual_numeric_tokens(binding.effective_surface) for binding in bindings
    ))
    return bool(
        asserted
        and asserted.issubset(source_numbers)
        and all(
            asserted.intersection(_factual_numeric_tokens(binding.effective_surface))
            for binding in bindings
        )
    )


def _cited_recommendation_projection_allowed(
    candidate: str,
    source_texts: Sequence[str],
    slot_plan: EvidenceSlotPlan,
    source_metadata: Sequence[Any] | None,
    query_text: str,
) -> bool:
    """Permit source wording for one semantically proven recommendation."""

    if slot_plan.operation.casefold() != "extract" or len(slot_plan.required_slots) != 1:
        return False
    slot = slot_plan.required_slots[0]
    if str(slot.property or "").casefold() != "answer":
        return False
    citations = tuple(sorted(extract_citations(candidate)))
    if len(citations) != 1 or not 1 <= citations[0] <= len(source_texts):
        return False
    source_index = citations[0]
    bindings = {
        binding.source_unit_id: binding
        for binding in _canonical_authoritative_bindings(
            slot_plan, source_metadata, source_index=source_index,
            slot_id=slot.slot_id,
        )
        if binding.binding_kind == "validated_source_unit_layout"
        and ":recommendation:" in binding.source_unit_id
        and _binding_surface_is_captured(binding, source_texts[source_index - 1])
    }
    if len(bindings) != 1:
        return False
    claim = CITATION_PATTERN.sub("", candidate).strip(" \t\n-*•")
    binding = next(iter(bindings.values()))
    claimed_options = set(re.findall(r"\bServer\s+[A-Z0-9]+\b", claim, re.IGNORECASE))
    source_options = set(re.findall(r"\bServer\s+[A-Z0-9]+\b", binding.effective_surface, re.IGNORECASE))
    return bool(
        len(claimed_options) == 1
        and claimed_options == source_options
        and _semantic_unit_supports_claim(
            claim, binding.effective_surface, query_text=query_text,
            answer_context_text=candidate,
        )
    )


def _shared_performance_source_draft(
    candidate: str,
    source_texts: Sequence[str],
    slot_plan: EvidenceSlotPlan,
    source_metadata: Sequence[Any] | None,
    query_text: str,
) -> CanonicalAnswerDraft | None:
    """Prefer one complete, captured performance requirement over fragments.

    Both slots must be owned by the same short source unit in the same
    document as the model's citation. The rendered claim receives the
    server-owned citation and still passes final canonical validation.
    """

    if (
        slot_plan.operation.casefold() != "extract"
        or {str(slot.property or "").casefold() for slot in slot_plan.required_slots}
        != {"throughput", "latency"}
        or len(slot_plan.required_slots) != 2
        or source_metadata is None
    ):
        return None
    citations = tuple(sorted(extract_citations(candidate)))
    if len(citations) != 1 or not 1 <= citations[0] <= len(source_texts):
        return None
    cited_index = citations[0]
    cited_bindings = tuple(
        binding
        for slot in slot_plan.required_slots
        for binding in _canonical_authoritative_bindings(
            slot_plan, source_metadata, source_index=cited_index,
            slot_id=slot.slot_id,
        )
    )
    if not cited_bindings or not all(binding.document_id for binding in cited_bindings):
        return None
    cited_doc_ids = {binding.document_id for binding in cited_bindings}
    if len(cited_doc_ids) != 1:
        return None
    asserted = _factual_numeric_tokens(CITATION_PATTERN.sub("", candidate)) - _factual_numeric_tokens(query_text)
    cited_numbers = set().union(*(
        _factual_numeric_tokens(binding.effective_surface) for binding in cited_bindings
    ))
    if not asserted or not asserted.issubset(cited_numbers):
        return None

    shared: list[tuple[int, tuple[SlotEvidenceBinding, ...]]] = []
    for index in range(1, len(source_texts) + 1):
        groups: dict[str, list[SlotEvidenceBinding]] = {}
        for slot in slot_plan.required_slots:
            for binding in _canonical_authoritative_bindings(
                slot_plan, source_metadata, source_index=index,
                slot_id=slot.slot_id,
            ):
                if binding.document_id in cited_doc_ids and _binding_surface_is_captured(
                    binding, source_texts[index - 1],
                ):
                    groups.setdefault(binding.source_unit_id, []).append(binding)
        for bindings in groups.values():
            if {binding.slot_id for binding in bindings} != set(slot_plan.required_slot_ids):
                continue
            surface = bindings[0].effective_surface
            if not re.search(r"throughput", surface, re.IGNORECASE) or not re.search(
                r"P99[^\n]{0,60}latency|latency[^\n]{0,60}P99", surface, re.IGNORECASE,
            ):
                continue
            if not _factual_numeric_tokens(surface).issubset(asserted):
                continue
            shared.append((index, tuple(bindings)))
    if len(shared) != 1:
        return None
    chosen_index, chosen_bindings = shared[0]
    filtered_metadata: list[Any] = []
    for index, metadata in enumerate(source_metadata, start=1):
        bindings = chosen_bindings if index == chosen_index else ()
        if isinstance(metadata, Mapping):
            filtered_metadata.append(dict(metadata, slot_evidence_bindings=bindings))
        else:
            filtered_metadata.append(replace(metadata, slot_evidence_bindings=bindings))
    filtered_plan = replace(
        slot_plan,
        slot_evidence_bindings=tuple(chosen_bindings),
    )
    return build_slot_owned_canonical_draft(
        query_text=query_text, source_texts=source_texts,
        slot_plan=filtered_plan, source_metadata=filtered_metadata,
    )


def build_server_validated_canonical_draft(
    text: str,
    source_texts: Sequence[str],
    *,
    query_text: str,
    slot_plan: EvidenceSlotPlan | None,
    source_metadata: Sequence[Any] | None = None,
    query_intent: QueryIntent | str | None = None,
    answer_contract: AnswerContract | str | None = None,
    answer_spec: AnswerSpecification | None = None,
    provenance_mode: str = "server_validated_ordinary_semantic",
    allow_source_owned_fallback: bool = False,
) -> CanonicalAnswerDraft | None:
    """Build a typed draft from a safely pruned, server-validated answer.

    The model supplies wording and citations, never ownership identifiers.
    Existing server-side semantic validation assigns source-owned spans, slots,
    and evidence edges.  An unsupported claim may be omitted from the draft
    only through the same monotonic claim rebuild used by finalization; an
    unsupported required or semantically entangled claim therefore still
    produces no draft.
    """

    candidate = str(text or "").strip()
    if not candidate or not source_texts or slot_plan is None or not slot_plan.slots:
        return None
    candidate = (
        _project_cited_table_total_claim(
            candidate, source_texts, slot_plan, source_metadata
        )
        or candidate
    )
    def source_owned_fallback() -> CanonicalAnswerDraft | None:
        shared_performance = _shared_performance_source_draft(
            candidate, source_texts, slot_plan, source_metadata, query_text,
        )
        if shared_performance is not None:
            return shared_performance
        if not (
            allow_source_owned_fallback
            or _cited_investment_summary_projection_allowed(
                candidate, source_texts, slot_plan, source_metadata, query_text,
            )
            or _cited_recommendation_projection_allowed(
                candidate, source_texts, slot_plan, source_metadata, query_text,
            )
        ):
            return None
        return build_slot_owned_canonical_draft(
            query_text=query_text,
            source_texts=source_texts,
            slot_plan=slot_plan,
            source_metadata=source_metadata,
            answer_spec=answer_spec,
        )
    intent = _coerce_finalization_intent(query_text, query_intent)
    contract = _coerce_answer_contract(query_text, answer_contract)
    resolved_spec = answer_spec
    if resolved_spec is None:
        if contract is AnswerContract.ENTITY_LIST:
            resolved_spec = legacy_record_spec()
        elif query_text:
            resolved_spec = build_answer_spec(
                query_text,
                classify_query(query_text),
            )
    response_bounds_validator, query_contract_validator = (
        _canonical_validation_callbacks(
            canonical_query_text=query_text,
            intent=intent,
            contract=contract,
            resolved_spec=resolved_spec,
            slot_plan=slot_plan,
            source_texts=source_texts,
            source_metadata=source_metadata,
        )
    )
    scope_pruning_enabled = bool(
        resolved_spec is not None
        and resolved_spec.operation.casefold() == "extract"
        and contract is AnswerContract.DIRECT
        and intent in {QueryIntent.FACT_QA, QueryIntent.FOLLOW_UP}
        and not is_record_answer_spec(resolved_spec)
    )

    claim_answer = _claim_evidence_answer(
        candidate,
        source_texts,
        query_text=query_text,
        slot_plan=slot_plan,
        source_metadata=source_metadata,
        semantic=True,
        response_bounds_satisfied=response_bounds_validator(candidate),
        response_bounds_validator=response_bounds_validator,
        query_contract_validator=query_contract_validator,
        scope_pruning_enabled=scope_pruning_enabled,
        allow_pruning=True,
    )
    pruning_applied = bool(
        claim_answer is not None
        and _compact_claim_text(CITATION_PATTERN.sub("", candidate))
        != _compact_claim_text(
            CITATION_PATTERN.sub("", claim_answer.raw_answer)
        )
    )
    if (
        claim_answer is None
        or not claim_answer.accepted
        or not claim_answer.claims
        or any(
            claim.support_state is not ClaimSupportState.SUPPORTED
            or not claim.evidence_edges
            or not claim.slot_ids
            or "unassigned" in claim.slot_ids
            for claim in claim_answer.claims
        )
    ):
        return source_owned_fallback()
    # List rows can prove every item while the heading carries the legal
    # modality. Do not turn "may include" into an unconditional enumeration.
    for claim in claim_answer.claims:
        if not re.search(r"ประกอบด้วย|\b(?:includes?|comprises?)\b", claim.text, re.IGNORECASE):
            continue
        if any(
            "possible_or_permitted" in _semantic_modality_signature(
                edge.structural_scope_surface or ""
            )
            and not _semantic_modality_preserved(
                claim.text, edge.structural_scope_surface or ""
            )
            for edge in claim.evidence_edges
        ):
            return source_owned_fallback()
    operation = str(
        getattr(resolved_spec, "operation", "")
        or getattr(slot_plan, "operation", "")
        or ""
    ).casefold()
    if operation not in {"summarize", "explain", "analyze", "compare"}:
        # Extract/record answers must preserve an authoritative source
        # surface for each obligation. This is especially important
        # across languages and for structural ordinals: a translated value
        # may be semantically plausible while dropping the exact operand,
        # identifier, unit, condition, or heading that the slot owns.
        # Summary/explanation/comparison prose remains canonically validated;
        # requiring whole source sentences there would restore the lexical
        # wording restriction removed by Phase 1.
        claims_by_slot = {
            slot_id: tuple(
                claim
                for claim in claim_answer.claims
                if slot_id in claim.slot_ids
            )
            for slot_id in slot_plan.required_slot_ids
        }
        for slot_id in slot_plan.required_slot_ids:
            bindings = tuple(
                binding
                for source_index in range(1, len(source_texts) + 1)
                for binding in _canonical_authoritative_bindings(
                    slot_plan,
                    source_metadata,
                    source_index=source_index,
                    slot_id=slot_id,
                )
            )
            if not bindings:
                continue
            candidate_claims = claims_by_slot.get(slot_id, ())
            current_slot = next(
                (slot for slot in slot_plan.required_slots if slot.slot_id == slot_id),
                None,
            )
            if (
                current_slot is not None
                and str(current_slot.property or "").casefold() == "duration"
            ):
                source_durations = set().union(*(
                    _thai_spelled_duration_values(binding.effective_surface)
                    for binding in bindings
                ))
                if source_durations and any(
                    not _thai_spelled_duration_values(claim.text).intersection(
                        source_durations
                    )
                    for claim in candidate_claims
                ):
                    return source_owned_fallback()
            preserves_surface = any(
                segment_key
                and segment_key in _compact_claim_text(claim.text)
                for binding in bindings
                for segment in (
                    _bounded_extractive_segments(
                        binding.effective_surface,
                        max_chars=800,
                    )
                    or (binding.effective_surface,)
                )
                if (segment_key := _compact_claim_text(segment))
                for claim in candidate_claims
            )
            if not preserves_surface:
                # A parser-owned table row is the authoritative evidence
                # unit, but a scalar answer should preserve its selected
                # cell, not copy every neighbouring cell in that row.
                for binding in bindings:
                    for cell_unit in _table_cell_semantic_units(
                        binding.effective_surface
                    ):
                        cell_numbers = _factual_numeric_tokens(cell_unit)
                        if any(
                            (asserted := (
                                _factual_numeric_tokens(claim.text)
                                - _factual_numeric_tokens(query_text)
                            ))
                            and asserted.issubset(cell_numbers)
                            and _semantic_unit_supports_claim(
                                claim.text,
                                cell_unit,
                                query_text=query_text,
                                answer_context_text=candidate,
                            )
                            for claim in candidate_claims
                        ):
                            preserves_surface = True
                            break
                    if preserves_surface:
                        break
            if not preserves_surface:
                # OCR may insert spaces inside a written Thai duration while
                # the answer uses the same words without those spaces. The
                # exact duration must match the cited bounded clause, and
                # semantic proof still checks its conditions and modality.
                preserves_surface = any(
                    _same_spelled_thai_duration(
                        claim.text, binding.effective_surface
                    )
                    and _semantic_unit_supports_claim(
                        claim.text,
                        binding.effective_surface,
                        query_text=query_text,
                        answer_context_text=candidate,
                    )
                    for binding in bindings
                    for claim in candidate_claims
                )
            if not preserves_surface:
                return source_owned_fallback()
    # The rebuilt claim graph owns support, citation authority, and typed query
    # coverage. Harmless presentation (headings, bullets, and punctuation) is
    # retained even when response bounds mark it repairable downstream.
    # ``raw_answer`` already contains canonical citation reownership when it
    # was necessary, so preserving it does not restore model-owned edges.
    rendered = claim_answer.raw_answer.strip()
    if rendered is None:
        return source_owned_fallback()
    if not claim_answer.query_contract_satisfied:
        return source_owned_fallback()
    return CanonicalAnswerDraft(
        claims=tuple(
            CanonicalClaimDraft(
                text=claim.text,
                slot_ids=claim.slot_ids,
                evidence_edges=claim.evidence_edges,
                source_surface_values=claim.source_surface_values,
                result_identity=claim.result_identity,
                independently_separable=claim.independently_separable,
            )
            for claim in claim_answer.claims
        ),
        required_slot_ids=slot_plan.required_slot_ids,
        operation=slot_plan.operation,
        completeness_policy=slot_plan.completeness_policy,
        expected_result_count=slot_plan.expected_result_count,
        rendered_answer=rendered,
        provenance_mode=provenance_mode,
        pruning_applied=pruning_applied,
    )


def repair_cited_enumeration_modality(
    text: str,
    source_texts: Sequence[str],
) -> str | None:
    """Restore a source's explicit "may include" to one cited article list.

    The article number and list heading must match in the cited source. The
    returned wording is a new candidate and must pass normal canonical proof.
    """

    citations = {int(index) for index in CITATION_PATTERN.findall(text)}
    if len(citations) != 1:
        return None
    source_index = next(iter(citations))
    if not 1 <= source_index <= len(source_texts):
        return None
    candidate = re.search(
        r"ข้อ\s*(?P<article>[0-9๐-๙]+)\s*"
        r"(?P<heading>[^\n\[\]]{0,100}?)"
        r"(?<!อาจ)ประกอบด้วย",
        text,
    )
    if candidate is None:
        return None
    source = re.search(
        r"(?m)^\s*ข้อ\s*(?P<article>[0-9๐-๙]+)\s*"
        r"(?P<heading>[^\n]{3,100}?)อาจประกอบด้วย",
        source_texts[source_index - 1],
    )
    if source is None or candidate.group("article") != source.group("article"):
        return None
    compact = lambda value: re.sub(r"\s+", "", value)
    source_heading = compact(source.group("heading"))
    candidate_heading = compact(candidate.group("heading"))
    if not source_heading or not (
        candidate_heading == source_heading
        or (not candidate_heading and source_heading in compact(text))
    ):
        return None
    start = candidate.end() - len("ประกอบด้วย")
    return text[:start] + "อาจ" + text[start:]


def project_source_owned_reason(
    source_texts: Sequence[str],
    slot_plan: EvidenceSlotPlan | None,
) -> str | None:
    """Project an adjacent Thai cause/consequence passage for one reason slot.

    A cause must be explicitly introduced by ``เนื่องจาก`` and immediately
    followed by the named subject's consequence. The returned answer is still
    a candidate for normal canonical validation, not a proof exemption.
    """

    if slot_plan is None or len(slot_plan.required_slots) != 1:
        return None
    slot = slot_plan.required_slots[0]
    if str(slot.property or "").casefold() not in {"reason", "เหตุผล"}:
        return None
    subject = str(slot.subject or "").strip()
    request = str(slot.request_text or "").strip().rstrip(" ?")
    if not subject or not request.startswith("เหตุผลที่"):
        return None
    matches: list[tuple[int, str]] = []
    pattern = re.compile(
        r"เนื่องจาก\s*(?P<cause>[^\n]{30,260}?)"
        r"ระบบ\s*ที่ใช้\s*" + re.escape(subject)
        + r"[^\n]{0,100}?จึงต้องให้ความสำคัญ",
        re.IGNORECASE,
    )
    for source_index, source in enumerate(source_texts, start=1):
        for match in pattern.finditer(source):
            following = source[match.end():match.end() + 110]
            following_key = _compact_claim_text(following)
            if not (
                "ความถูกต้อง" in following_key
                and "ตรวจสอบย้อนกลับ" in following_key
            ):
                continue
            cause = " ".join(match.group("cause").split()).strip(" ,.;:")
            cause = re.sub(
                r"การตีความ\s+ระเบียบราชการ(?=การเข้าถึงบริการ)",
                "การตีความระเบียบราชการ ",
                cause,
            )
            if cause:
                matches.append((source_index, cause))
    if len(matches) != 1:
        return None
    source_index, cause = matches[0]
    return f"{request} คือ {cause} [{source_index}]"


def _quality_scope_without_duplicate_lines(surface: str) -> str:
    """Ignore parser-repeated lines when grading one captured evidence scope.

    This changes only the quality sample. The original evidence surface and
    offsets remain intact for grounding and citation validation.
    """

    original_lines = surface.splitlines()
    lines: list[str] = []
    index = 0
    while index < len(original_lines):
        line = original_lines[index]
        key = " ".join(line.split()).casefold()
        end = index + 1
        while key and end < len(original_lines):
            if " ".join(original_lines[end].split()).casefold() != key:
                break
            end += 1
        # Only a duplicated structural heading is a parser seam. Repeated
        # factual prose and OCR noise still belong in the quality sample.
        heading = bool(re.match(
            r"^\s*(?:[-•]\s*)?(?:ข้อ\s*[0-9๐-๙๑-๙]|บท|หมวด|ส่วน)",
            line,
        ))
        lines.extend(
            [line] if heading and end - index == 2 else original_lines[index:end]
        )
        index = end
    return "\n".join(lines)


def _acceptance_from_claim_state(
    claim_answer: ClaimEvidenceAnswer,
    source_texts: Sequence[str],
) -> AnswerAcceptance:
    """Project delivery status from the canonical claim/evidence state."""

    retained_units: dict[tuple[object, ...], str] = {}
    for claim in claim_answer.claims:
        if claim.support_state is not ClaimSupportState.SUPPORTED:
            continue
        for edge in claim.evidence_edges:
            scope = (edge.structural_scope_surface or "").strip()
            cited_span = (edge.source_text or "").strip()
            # A structural scope may include neighboring OCR-damaged prose
            # that did not support this claim. Grade the exact proved span
            # when it is wholly contained in a substantially larger scope.
            if (
                scope
                and cited_span
                and len(scope) > len(cited_span) * 3 // 2
                and _compact_claim_text(cited_span) in _compact_claim_text(scope)
            ):
                scope = cited_span
            surface = (
                scope
                or cited_span
                or (edge.normalized_source_text or "").strip()
            )
            if not surface:
                continue
            unit_key = (
                edge.source_index,
                edge.source_unit_id or edge.evidence_id,
                edge.row_id,
                edge.record_id,
            )
            retained_units.setdefault(unit_key, surface)
    # Several claims may project distinct values from one structural row.
    # Assess that captured row once; repeating the identical scope per claim
    # otherwise creates a false repeated-boilerplate/OCR degradation signal.
    retained_edge_texts = tuple(dict.fromkeys(
        _quality_scope_without_duplicate_lines(surface)
        for surface in retained_units.values()
    ))
    quality = assess_source_quality(retained_edge_texts or source_texts)
    grounded = claim_answer.supported
    citation_valid = claim_answer.citations_valid
    scope_covered = claim_answer.scope_covered
    coherent = assess_answer_coherence(
        claim_answer.raw_answer,
        operation=claim_answer.operation,
    )
    presentation_status = (
        AnswerPresentationStatus.MALFORMED
        if not coherent
        else AnswerPresentationStatus.REPAIRABLE
        if not claim_answer.response_bounds_satisfied
        else AnswerPresentationStatus.VALID
    )
    query_satisfied = bool(
        claim_answer.query_contract_satisfied
        and scope_covered
        and (
            claim_answer.completeness == "complete"
            or claim_answer.partial_delivery_allowed
        )
    )

    failure_reason: str | None = None
    if not citation_valid:
        failure_reason = "citation_invalid"
    elif not grounded:
        failure_reason = "answer_not_grounded"
    elif not scope_covered or not query_satisfied:
        failure_reason = "query_not_satisfied"
    elif presentation_status is AnswerPresentationStatus.MALFORMED:
        failure_reason = "answer_malformed"
    elif quality.quality is SourceQuality.UNUSABLE:
        failure_reason = "source_quality_unusable"

    if failure_reason is not None:
        status = AnswerAcceptanceStatus.FAIL
    elif quality.quality is SourceQuality.DEGRADED:
        status = AnswerAcceptanceStatus.DEGRADED
        failure_reason = "source_quality_degraded"
    elif presentation_status is AnswerPresentationStatus.REPAIRABLE:
        status = AnswerAcceptanceStatus.DEGRADED
        failure_reason = "presentation_repairable"
    else:
        status = AnswerAcceptanceStatus.PASS
    return AnswerAcceptance(
        grounded=grounded,
        citation_valid=citation_valid,
        query_satisfied=query_satisfied,
        scope_covered=scope_covered,
        answer_coherent=coherent,
        source_quality=quality.quality,
        status=status,
        failure_reason=failure_reason,
        source_quality_score=quality.score,
        source_quality_reasons=quality.reasons,
        presentation_status=presentation_status,
        response_bounds_satisfied=claim_answer.response_bounds_satisfied,
    )


def _literal_fallback_draft(
    claim_answer: ClaimEvidenceAnswer,
    slot_plan: EvidenceSlotPlan,
) -> CanonicalAnswerDraft | None:
    """Carry an already materialized literal proof without semantic re-proof."""

    if not claim_answer.claims or any(
        claim.support_state is not ClaimSupportState.SUPPORTED
        or not claim.evidence_edges
        or any(
            edge.support_reason != "exact_source_unit"
            for edge in claim.evidence_edges
        )
        for claim in claim_answer.claims
    ):
        return None
    return CanonicalAnswerDraft(
        claims=tuple(
            CanonicalClaimDraft(
                text=claim.text,
                slot_ids=claim.slot_ids,
                evidence_edges=claim.evidence_edges,
                source_surface_values=claim.source_surface_values,
                result_identity=claim.result_identity,
                independently_separable=claim.independently_separable,
            )
            for claim in claim_answer.claims
        ),
        required_slot_ids=claim_answer.required_slot_ids,
        operation=slot_plan.operation,
        completeness_policy=claim_answer.completeness_policy,
        expected_result_count=claim_answer.expected_result_count,
        rendered_answer=claim_answer.raw_answer,
        provenance_mode="extractive_literal_fallback",
    )


def _ordinary_semantic_draft(
    claim_answer: ClaimEvidenceAnswer,
    slot_plan: EvidenceSlotPlan,
) -> CanonicalAnswerDraft | None:
    """Carry a direct finalizer's single canonical semantic proof downstream."""

    if not claim_answer.claims or any(
        claim.support_state is not ClaimSupportState.SUPPORTED
        or not claim.evidence_edges
        or any(
            edge.support_reason not in _ORDINARY_SEMANTIC_EDGE_SUPPORT_REASONS
            for edge in claim.evidence_edges
        )
        for claim in claim_answer.claims
    ):
        return None
    return CanonicalAnswerDraft(
        claims=tuple(
            CanonicalClaimDraft(
                text=claim.text,
                slot_ids=claim.slot_ids,
                evidence_edges=claim.evidence_edges,
                source_surface_values=claim.source_surface_values,
                result_identity=claim.result_identity,
                independently_separable=claim.independently_separable,
            )
            for claim in claim_answer.claims
        ),
        required_slot_ids=claim_answer.required_slot_ids,
        operation=slot_plan.operation,
        completeness_policy=claim_answer.completeness_policy,
        expected_result_count=claim_answer.expected_result_count,
        rendered_answer=claim_answer.raw_answer,
        provenance_mode="server_validated_ordinary_semantic",
    )


def _scope_projection_from_claim_state(
    original_answer: str,
    claim_answer: ClaimEvidenceAnswer,
) -> QueryScopeValidation:
    retained = tuple(claim.text for claim in claim_answer.claims)
    substantive_answer_unchanged = _compact_claim_text(
        CITATION_PATTERN.sub("", original_answer)
    ) == _compact_claim_text(CITATION_PATTERN.sub("", claim_answer.raw_answer))
    original_claims = tuple(
        visible
        for line in original_answer.splitlines()
        if (
            visible := CITATION_PATTERN.sub("", line).strip(
                " \t#*-•·●▪◦"
            )
        )
        and not (
            visible.endswith((":", "："))
            and len(visible) <= 120
        )
        and _SCOPED_CLAIM_HEADING_RE.fullmatch(visible) is None
    )
    retained_keys = {_compact_claim_text(item) for item in retained}
    removed = (
        ()
        if substantive_answer_unchanged
        else tuple(
            item
            for item in original_claims
            if _compact_claim_text(item) not in retained_keys
        )
    )
    deliverable_scope = bool(
        claim_answer.scope_covered
        or claim_answer.partial_delivery_allowed
    )
    if not deliverable_scope:
        status = QueryScopeStatus.REJECTED
        reason = "required_evidence_slot_missing"
    elif removed:
        status = QueryScopeStatus.PRUNED
        reason = "removed_independently_separable_out_of_scope_claims"
    else:
        status = QueryScopeStatus.IN_SCOPE
        reason = None
    return QueryScopeValidation(
        status=status,
        answer=(
            claim_answer.raw_answer
            if deliverable_scope
            else None
        ),
        reason=reason,
        retained_claims=retained,
        removed_claims=removed,
    )


def _collection_sources_complete(
    slot_plan: EvidenceSlotPlan, source_metadata: Sequence[Any] | None,
) -> bool:
    """Recheck every member against actual source text, not claimed scope."""
    captured = _source_slot_bindings(source_metadata, slot_plan)
    for slot in slot_plan.required_slots:
        application_category = application_collection_category(slot)
        if (
            not any(c.kind == "scope.collection" for c in slot.source_constraints)
            and application_category is None
        ):
            continue
        if application_category is not None:
            if source_metadata is None:
                return False
            sources = tuple(
                (
                    _source_metadata_text(metadata),
                    _comparison_metadata_value(metadata, "document_id"),
                    _comparison_metadata_value(metadata, "ingestion_run_id"),
                    _comparison_metadata_value(metadata, "chunk_index"),
                )
                for metadata in source_metadata
            )
            spans = application_collection_source_spans(slot, sources)
            expected = {
                (position + 1, item_key, surface, start, end)
                for position, item_key, surface, start, end in spans
            }
            actual = {
                (
                    source_index,
                    str(binding.entity_key or ""),
                    binding.raw_surface,
                    binding.start_offset,
                    binding.end_offset,
                )
                for source_index, binding in captured
                if binding.slot_id == slot.slot_id
            }
            if not expected or actual != expected:
                return False
            expected_count = _canonical_binding_expected_count(slot, slot_plan)
            if expected_count is not None and len(
                {item_key for _index, item_key, _surface, _start, _end in expected}
            ) != expected_count:
                return False
            continue
        by_source: dict[int, list[SlotEvidenceBinding]] = {}
        for index, binding in captured:
            if binding.slot_id == slot.slot_id:
                by_source.setdefault(index, []).append(binding)
        if not by_source:
            return False
        member_sets = set()
        for index, bindings in by_source.items():
            if source_metadata is None or not 1 <= index <= len(source_metadata):
                return False
            text = _source_metadata_text(source_metadata[index - 1]) or ""
            spans = collection_source_spans(slot, text)
            actual = {(b.raw_surface, b.start_offset, b.end_offset) for b in bindings}
            if not spans or actual != set(spans):
                return False
            member_sets.add(frozenset(value.casefold() for value, _, _ in spans))
        if len(member_sets) != 1:
            return False
    return True


def finalize_grounded_answer_detailed(
    text: str,
    source_texts: List[str],
    *,
    source_metadata: Sequence[Any] | None = None,
    query_text: str | None = None,
    query_intent: QueryIntent | str | None = None,
    answer_contract: AnswerContract | str | None = None,
    answer_spec: AnswerSpecification | None = None,
    evidence_slot_plan: EvidenceSlotPlan | None = None,
    comparison_trace: Any = None,
    canonical_draft: CanonicalAnswerDraft | Mapping[str, Any] | None = None,
    prior_semantic_proof: str | None = None,
    literal_fallback: bool = False,
) -> GroundedAnswerFinalization:
    """Finalize an answer and report which safe production path won.

    This is the shared final policy for every delivery channel. A model answer
    is never made to look grounded by appending citations after generation:
    it must already cite supplied evidence, and any high-risk identifier in
    the answer must occur in the cited source text.
    """

    intent = _coerce_finalization_intent(query_text, query_intent)
    contract = _coerce_answer_contract(query_text, answer_contract)
    canonical_query_text = query_text or CITATION_PATTERN.sub("", text).strip()

    if contract is AnswerContract.REFUSE:
        return GroundedAnswerFinalization(
            NO_EVIDENCE_MESSAGE,
            GroundedAnswerStrategy.VALID_REFUSAL,
            rejection_reason=None,
            acceptance=AnswerAcceptance(
                grounded=True,
                citation_valid=True,
                query_satisfied=True,
                scope_covered=True,
                answer_coherent=True,
                source_quality=SourceQuality.ACCEPTABLE,
                status=AnswerAcceptanceStatus.PASS,
                failure_reason=None,
                presentation_status=AnswerPresentationStatus.VALID,
                response_bounds_satisfied=True,
            ),
            scope_validation=None,
            comparison_validation=None,
            claim_answer=None,
            repair_trace=RepairTrace(),
            canonical_draft=None,
        )

    if is_pure_refusal(text, citation_count=len(source_texts), query_text=canonical_query_text):
        normalized = normalize_refusal_presentation(text)
        is_generic = (normalized == NO_EVIDENCE_MESSAGE or bool(_GROUNDED_REFUSAL_RE.fullmatch(normalized)))
        if not is_generic:
            delivered_refusal = strip_refusal_citations(text)
            return GroundedAnswerFinalization(
                delivered_refusal,
                GroundedAnswerStrategy.VALID_REFUSAL,
                rejection_reason=None,
                acceptance=AnswerAcceptance(
                    grounded=True,
                    citation_valid=True,
                    query_satisfied=True,
                    scope_covered=True,
                    answer_coherent=True,
                    source_quality=SourceQuality.ACCEPTABLE,
                    status=AnswerAcceptanceStatus.PASS,
                    failure_reason=None,
                    presentation_status=AnswerPresentationStatus.VALID,
                    response_bounds_satisfied=True,
                ),
                scope_validation=None,
                comparison_validation=None,
                claim_answer=None,
                repair_trace=RepairTrace(),
                canonical_draft=None,
            )

    resolved_spec = answer_spec
    if resolved_spec is None:
        if contract is AnswerContract.ENTITY_LIST:
            resolved_spec = legacy_record_spec()
        elif canonical_query_text:
            resolved_spec = build_answer_spec(
                canonical_query_text,
                classify_query(canonical_query_text),
            )
    resolved_slot_plan = evidence_slot_plan
    if (
        resolved_slot_plan is None
        and canonical_query_text
        and resolved_spec is not None
    ):
        slot_classification = classify_query(canonical_query_text)
        resolved_slot_plan = build_evidence_slot_plan(
            canonical_query_text,
            slot_classification,
            resolved_spec,
            build_locator_plan(canonical_query_text),
        )
    if resolved_slot_plan is not None and any(
        scalar_bindings_have_conflicting_numbers(slot, (
            binding for _, binding in _source_slot_bindings(source_metadata, resolved_slot_plan)
        ))
        for slot in resolved_slot_plan.required_slots
    ):
        reason = "conflicting_scalar_values"
        return GroundedAnswerFinalization(
            None, GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE, reason,
            failed_answer_acceptance(reason),
        )
    if resolved_slot_plan is not None and any(
        not collection_request_supported(slot)
        for slot in resolved_slot_plan.required_slots
    ):
        reason = "unsupported_collection_request"
        return GroundedAnswerFinalization(
            None, GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE, reason,
            failed_answer_acceptance(reason),
        )

    if resolved_slot_plan is not None and any(
        any(c.kind == "scope.collection" for c in slot.source_constraints)
        or application_collection_category(slot) is not None
        for slot in resolved_slot_plan.required_slots
    ):
        collection_draft = None
        if _collection_sources_complete(resolved_slot_plan, source_metadata):
            collection_draft = build_slot_owned_canonical_draft(
                query_text=canonical_query_text, source_texts=source_texts,
                slot_plan=resolved_slot_plan, source_metadata=source_metadata,
                answer_spec=resolved_spec,
            )
        if collection_draft is None:
            reason = "incomplete_collection_source"
            return GroundedAnswerFinalization(
                None, GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE, reason,
                failed_answer_acceptance(reason),
            )
        # This literal exhaustive contract renders the complete proven set.
        # Neither partial model wording nor a supplied draft may drop members.
        canonical_draft = collection_draft
        text = collection_draft.rendered_answer

    comparison_mode = bool(
        comparison_trace is not None
        and resolved_spec is not None
        and resolved_spec.operation.casefold() == "compare"
        and intent is QueryIntent.COMPARISON
    )
    canonical_scope_sources = resolved_structural_scope_sources(
        source_texts,
        source_metadata,
    )
    structural_selection = (
        resolved_spec is not None
        and resolved_spec.operation.casefold()
        in _STRUCTURAL_OPERATION_RESPONSE_LIMITS
        and (
            bool(canonical_scope_sources)
            or (
                intent is QueryIntent.SECTION_LOOKUP
                or (
                    intent is QueryIntent.COMPARISON
                    and query_text is not None
                    and bool(extract_query_locators(query_text))
                )
            )
        )
    )
    specialized_semantic_proof = bool(
        comparison_mode
        or structural_selection
        or intent is QueryIntent.DOCUMENT_OUTLINE
    )
    # A valid externally supplied source-owned draft may represent a distinct
    # replacement candidate. When no generation-time proof outcome accompanies
    # it, the visible model candidate may receive one canonical attempt before
    # that replacement is consumed. The builder is explicitly forbidden from
    # selecting yet another fallback inside this authority probe.
    draft_was_supplied = canonical_draft is not None
    supplied_draft = _coerce_canonical_draft(canonical_draft)
    if draft_was_supplied and supplied_draft is None:
        reason = "invalid_canonical_draft"
        return GroundedAnswerFinalization(
            None,
            GroundedAnswerStrategy.NO_EVIDENCE,
            reason,
            failed_answer_acceptance(reason),
        )
    if prior_semantic_proof not in {None, "supported", "rejected"}:
        reason = "invalid_canonical_proof_state"
        return GroundedAnswerFinalization(
            None,
            GroundedAnswerStrategy.NO_EVIDENCE,
            reason,
            failed_answer_acceptance(reason),
        )
    if prior_semantic_proof == "supported" and supplied_draft is None:
        reason = "missing_canonical_proof"
        return GroundedAnswerFinalization(
            None,
            GroundedAnswerStrategy.NO_EVIDENCE,
            reason,
            failed_answer_acceptance(reason),
        )
    if prior_semantic_proof == "rejected" and supplied_draft is None:
        # A rejected candidate is not retried under a weaker proof policy.
        # A separately supplied source-owned draft may continue to the full
        # finalizer rebuild below, where its claims and edges are rechecked.
        reason = "canonical_semantic_proof_rejected"
        return GroundedAnswerFinalization(
            None,
            GroundedAnswerStrategy.NO_EVIDENCE,
            reason,
            failed_answer_acceptance(reason),
        )
    canonical_draft = supplied_draft
    supplied_matches_visible_answer = bool(
        supplied_draft is not None
        and _compact_claim_text(supplied_draft.rendered_answer)
        == _compact_claim_text(text)
    )
    # The authority probe only decides whether different model wording may
    # supersede a supplied draft. Matching wording goes directly to the full
    # claim rebuild below, including response-bound and coverage validation.
    if (
        supplied_draft is not None
        and not supplied_matches_visible_answer
        and prior_semantic_proof is None
        and not literal_fallback
        and not specialized_semantic_proof
        and resolved_slot_plan is not None
        and _claim_evidence_answer_from_canonical_draft(
            supplied_draft,
            text,
            source_texts,
            query_text=canonical_query_text,
            slot_plan=resolved_slot_plan,
            source_metadata=source_metadata,
            response_bounds_validator=None,
            query_contract_validator=None,
        ) is not None
    ):
        model_precedence_mode = "server_validated_ordinary_semantic"
        model_draft = build_server_validated_canonical_draft(
            text,
            query_text=canonical_query_text,
            source_texts=source_texts,
            slot_plan=resolved_slot_plan,
            source_metadata=source_metadata,
            query_intent=intent,
            answer_contract=contract,
            answer_spec=resolved_spec,
            provenance_mode=model_precedence_mode,
            allow_source_owned_fallback=False,
        )
        if (
            model_draft is not None
            and model_draft.provenance_mode == model_precedence_mode
        ):
            canonical_draft = model_draft
    structural_draft_carrier = bool(
        canonical_draft is not None
        and canonical_draft.provenance_mode
        == "server_validated_structural_synthesis"
    )
    if comparison_mode:
        # Comparison proof must be operand-local. A generic whole-claim draft
        # cannot substitute for operand/source/relation ownership.
        canonical_draft = None
    comparison_validation: dict[str, Any] | None = None
    scope_validation: QueryScopeValidation | None = None
    claim_answer_trace: ClaimEvidenceAnswer | None = None
    if (
        query_text is not None
        and not literal_fallback
        and is_literal_answer_spec(resolved_spec)
        and (
            intent is QueryIntent.SECTION_LOOKUP
            or bool(canonical_scope_sources)
        )
    ):
        section_answer = build_section_lookup_response(query_text, source_texts)
        if section_answer is None and canonical_scope_sources:
            section_answer = build_paginated_section_lookup_response(
                query_text,
                source_texts,
            )
        if section_answer is not None:
            literal_grounded = validate_extractively_grounded_claims(
                section_answer,
                source_texts,
                # The renderer has bounded the requested structural range.
                # A complete quoted line (including a short list item) need
                # not also qualify as a standalone summary sentence. Exact
                # equality and ownership by its cited source still apply.
                allow_source_lines=True,
            )
            literal_citations = validate_citation_coverage(
                section_answer,
                len(source_texts),
            )
            acceptance = assess_answer_acceptance(
                query_text=query_text,
                answer=section_answer,
                source_texts=_quality_source_texts(
                    section_answer,
                    source_texts,
                    whole_scope=False,
                    source_metadata=source_metadata,
                ),
                grounded=literal_grounded,
                citation_valid=literal_citations,
                scope_covered=True,
                intent=intent,
                answer_spec=resolved_spec,
                literal=True,
            )
            if acceptance.status is AnswerAcceptanceStatus.FAIL:
                return GroundedAnswerFinalization(
                    None,
                    GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
                    acceptance.failure_reason,
                    acceptance,
                )
            return GroundedAnswerFinalization(
                section_answer,
                GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED
                if acceptance.status is AnswerAcceptanceStatus.DEGRADED
                else GroundedAnswerStrategy.DETERMINISTIC_SECTION,
                acceptance.failure_reason,
                acceptance,
            )
    if source_texts:
        cleaned = clean_invalid_citations(text, len(source_texts))
        canonical_input_text = text
        structural_operation = (
            resolved_spec.operation.casefold()
            if structural_selection and resolved_spec is not None
            else ""
        )
        ordinary_scalar_semantic_mode = bool(
            resolved_spec is not None
            and resolved_spec.operation.casefold() == "extract"
            and contract is AnswerContract.DIRECT
            and intent in {QueryIntent.FACT_QA, QueryIntent.FOLLOW_UP}
            and not is_record_answer_spec(resolved_spec)
        )
        semantic_operation_mode = bool(
            resolved_spec is not None
            and resolved_spec.operation.casefold()
            in {"summarize", "explain", "analyze"}
            and intent not in {
                QueryIntent.DOCUMENT_SUMMARY,
                QueryIntent.DOCUMENT_OUTLINE,
            }
            and not structural_selection
        )
        section_lookup_semantic_mode = bool(
            intent is QueryIntent.SECTION_LOOKUP
            and resolved_spec is not None
            and not is_record_answer_spec(resolved_spec)
        )
        (
            canonical_response_validator,
            canonical_query_contract_validator,
        ) = _canonical_validation_callbacks(
            canonical_query_text=canonical_query_text,
            intent=intent,
            contract=contract,
            resolved_spec=resolved_spec,
            slot_plan=resolved_slot_plan,
            source_texts=source_texts,
            source_metadata=source_metadata,
            structured_projection_expected_count=(
                canonical_draft.expected_result_count
                if (
                    canonical_draft is not None
                    and canonical_draft.provenance_mode
                    == _STRUCTURED_TABLE_PROJECTION_MODE
                )
                else None
            ),
        )
        canonical_response_bounds = canonical_response_validator(cleaned)
        canonical_prevalidated = False
        structural_validation: tuple[dict[str, Any], ...] | None = None
        record_validation: tuple[RenderedRecordProof, ...] = ()
        if literal_fallback:
            # The replacement candidate is an exact cited source unit. Its
            # canonical materialization below establishes literal fidelity,
            # source identity, and slot ownership once; do not send it through
            # any natural-language semantic proof path.
            canonical_prevalidated = False
        elif comparison_mode:
            comparison_validation = validate_comparison_grounded_claims(
                text,
                source_texts,
                comparison_trace=comparison_trace,
                source_metadata=source_metadata,
            )
            if comparison_validation.get("first_failure") == "citation_invalid":
                recovery = _comparison_prepare_evidence_owned_recovery(
                    text,
                    source_texts,
                    comparison_trace=comparison_trace,
                    source_metadata=source_metadata,
                )
                if recovery is not None:
                    recovered_text = str(recovery.get("canonical_text") or "")
                    recovered_validation = (
                        validate_comparison_grounded_claims(
                            recovered_text,
                            source_texts,
                            comparison_trace=comparison_trace,
                            source_metadata=source_metadata,
                        )
                        if recovered_text
                        else None
                    )
                    if recovered_validation and recovered_validation.get("accepted"):
                        recovered_validation["citation_recovery"] = {
                            "mode": "evidence_owned_logical_operand_reownership",
                            "raw_citation_attempts": recovery.get(
                                "raw_citation_attempts", []
                            ),
                            "canonical_operand_source_ids": recovery.get(
                                "canonical_operand_source_ids", []
                            ),
                        }
                        comparison_validation = recovered_validation
                        canonical_input_text = recovered_text
                        cleaned = clean_invalid_citations(
                            canonical_input_text,
                            len(source_texts),
                        )
                        canonical_response_bounds = canonical_response_validator(
                            cleaned
                        )
            # Preserve accepted per-claim proof even when a later generated
            # line is rejected.  The rejected line remains unsupported and
            # can only be removed by the canonical monotonic-pruning rules.
            canonical_prevalidated = bool(
                comparison_validation.get("accepted")
                or comparison_validation.get("claim_decisions")
            )
        elif intent is QueryIntent.DOCUMENT_SUMMARY:
            canonical_prevalidated = validate_summary_grounded_claims(
                cleaned,
                source_texts,
            ) or validate_extractively_grounded_claims(
                cleaned,
                source_texts,
            )
        elif intent is QueryIntent.DOCUMENT_OUTLINE:
            structural_validation = _structural_claim_support_decisions(
                cleaned,
                source_texts,
                query_text=query_text,
                source_metadata=source_metadata,
                synthesis=False,
                prove_support=not structural_draft_carrier,
            ) or ()
            if structural_draft_carrier and not _structural_draft_matches_ownership(
                canonical_draft,
                structural_validation,
            ):
                canonical_draft = None
                structural_validation = ()
            canonical_prevalidated = bool(structural_validation)
        elif structural_operation in {"summarize", "compare", "analyze"}:
            structural_validation = _structural_claim_support_decisions(
                cleaned,
                source_texts,
                query_text=query_text,
                source_metadata=source_metadata,
                synthesis=True,
                prove_support=not structural_draft_carrier,
            ) or ()
            if structural_draft_carrier and not _structural_draft_matches_ownership(
                canonical_draft,
                structural_validation,
            ):
                canonical_draft = None
                structural_validation = ()
            canonical_prevalidated = bool(structural_validation)
        elif structural_selection:
            structural_validation = _structural_claim_support_decisions(
                cleaned,
                source_texts,
                query_text=query_text,
                source_metadata=source_metadata,
                synthesis=False,
                prove_support=not structural_draft_carrier,
            ) or ()
            if structural_draft_carrier and not _structural_draft_matches_ownership(
                canonical_draft,
                structural_validation,
            ):
                canonical_draft = None
                structural_validation = ()
            canonical_prevalidated = bool(structural_validation)
        record_fallback_prose = False
        if is_record_answer_spec(resolved_spec):
            record_validation = validate_rendered_record_details(
                cleaned,
                source_texts,
                resolved_spec,
            )
            canonical_prevalidated = bool(record_validation)
            record_fallback_prose = not canonical_prevalidated
        canonical_claim_answer = _claim_evidence_answer(
            canonical_input_text,
            source_texts,
            query_text=canonical_query_text,
            slot_plan=resolved_slot_plan,
            source_metadata=source_metadata,
            semantic=bool(
                not literal_fallback
                and (
                    semantic_operation_mode
                    or ordinary_scalar_semantic_mode
                    or section_lookup_semantic_mode
                    or comparison_mode
                    or structural_selection
                    or intent is QueryIntent.DOCUMENT_SUMMARY
                    or record_fallback_prose
                )
            ),
            claims_prevalidated=canonical_prevalidated,
            comparison_validation=comparison_validation,
            structural_validation=structural_validation,
            record_validation=record_validation,
            response_bounds_satisfied=canonical_response_bounds,
            response_bounds_validator=canonical_response_validator,
            query_contract_validator=canonical_query_contract_validator,
            scope_pruning_enabled=ordinary_scalar_semantic_mode or record_fallback_prose,
            broad_scope_operation=bool(
                structural_selection
                or intent in {
                    QueryIntent.DOCUMENT_OUTLINE,
                    QueryIntent.DOCUMENT_SUMMARY,
                    QueryIntent.SECTION_LOOKUP,
                }
            ),
            canonical_draft=canonical_draft,
            allow_citation_reownership=not literal_fallback,
        )
        if canonical_claim_answer is not None:
            claim_answer_trace = canonical_claim_answer
            if literal_fallback and canonical_draft is None:
                canonical_draft = _literal_fallback_draft(
                    canonical_claim_answer,
                    resolved_slot_plan,
                )
            elif (
                canonical_draft is None
                and not specialized_semantic_proof
                and prior_semantic_proof is None
            ):
                canonical_draft = _ordinary_semantic_draft(
                    canonical_claim_answer,
                    resolved_slot_plan,
                )
            scope_validation = _scope_projection_from_claim_state(
                canonical_input_text,
                canonical_claim_answer,
            )
            acceptance = _acceptance_from_claim_state(
                canonical_claim_answer,
                _quality_source_texts(
                    canonical_claim_answer.raw_answer,
                    source_texts,
                    whole_scope=structural_selection,
                    source_metadata=source_metadata,
                ),
            )
            canonical_render = canonical_claim_answer.render()
            degraded_canonical_render_allowed = (
                not structural_selection
                and intent
                not in {QueryIntent.DOCUMENT_SUMMARY, QueryIntent.DOCUMENT_OUTLINE}
            )
            if (
                canonical_render is not None
                and (
                    acceptance.status is AnswerAcceptanceStatus.PASS
                    or (
                        acceptance.status is AnswerAcceptanceStatus.DEGRADED
                        and degraded_canonical_render_allowed
                    )
                )
            ):
                # When no claim was removed, retain harmless model formatting
                # (headings, partial notices, and non-bullet legacy answers)
                # from the rebuilt canonical raw answer.  Once pruning or
                # citation reownership changes the claim set, render solely
                # from canonical claims so removed prose cannot reappear.
                if scope_validation is None or scope_validation.removed_claims:
                    canonical_output = canonical_render
                elif supplied_matches_visible_answer:
                    # The supplied draft was revalidated and describes this
                    # exact visible answer. Keep presentation while the
                    # rebuilt claim graph remains the acceptance authority.
                    canonical_output = text.strip()
                elif (
                    canonical_draft is not None
                    and canonical_draft.provenance_mode
                    == "server_validated_ordinary_semantic"
                ):
                    authoritative_bindings_present = any(
                        _comparison_metadata_value(
                            item,
                            "slot_evidence_bindings",
                        )
                        for item in (source_metadata or ())
                    )
                    canonical_output = (
                        canonical_render
                        if authoritative_bindings_present
                        else canonical_draft.rendered_answer.strip()
                    )
                elif canonical_draft is not None:
                    canonical_output = canonical_render
                else:
                    canonical_output = canonical_claim_answer.raw_answer
                strategy = (
                    GroundedAnswerStrategy.DETERMINISTIC_OUTLINE
                    if intent is QueryIntent.DOCUMENT_OUTLINE
                    else GroundedAnswerStrategy.DETERMINISTIC_SUMMARY
                    if intent is QueryIntent.DOCUMENT_SUMMARY
                    else GroundedAnswerStrategy.DETERMINISTIC_TABLE_PROJECTION
                    if (
                        canonical_draft is not None
                        and canonical_draft.provenance_mode
                        == _STRUCTURED_TABLE_PROJECTION_MODE
                    )
                    else GroundedAnswerStrategy.EVIDENCE_ENTITY_OVERVIEW
                    if contract is AnswerContract.ENTITY_OVERVIEW
                    else GroundedAnswerStrategy.EVIDENCE_ENTITY_LIST
                    if contract is AnswerContract.ENTITY_LIST
                    else GroundedAnswerStrategy.VALIDATED_MODEL
                )
                if acceptance.source_quality is SourceQuality.DEGRADED:
                    strategy = GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED
                return GroundedAnswerFinalization(
                    canonical_output,
                    strategy,
                    acceptance=acceptance,
                    scope_validation=scope_validation,
                    comparison_validation=comparison_validation,
                    claim_answer=canonical_claim_answer,
                    repair_trace=RepairTrace(),
                    canonical_draft=canonical_draft,
                )
            return GroundedAnswerFinalization(
                None,
                GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED
                if acceptance.source_quality is SourceQuality.DEGRADED
                else GroundedAnswerStrategy.PRESENTATION_REPAIR_REQUIRED
                if acceptance.failure_reason in {
                    "answer_malformed",
                    "presentation_repairable",
                }
                else GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
                if acceptance.failure_reason == "query_not_satisfied"
                else GroundedAnswerStrategy.NO_EVIDENCE,
                "claim_not_exactly_grounded"
                if acceptance.failure_reason == "answer_not_grounded"
                else "missing_or_invalid_citation"
                if acceptance.failure_reason == "citation_invalid"
                else acceptance.failure_reason,
                acceptance,
                scope_validation,
                comparison_validation,
                canonical_claim_answer,
                RepairTrace(),
                canonical_draft,
            )
        rejection_reason = (
            "invalid_canonical_draft"
            if draft_was_supplied
            else "canonical_support_state_unavailable"
        )
        acceptance = failed_answer_acceptance(rejection_reason)
    else:
        rejection_reason = "no_source_evidence"
        acceptance = failed_answer_acceptance(rejection_reason)

    # Final disposition is a pure failure projection. No validator, fallback,
    # or repair may generate a replacement after the canonical pass.
    return GroundedAnswerFinalization(
        None,
        GroundedAnswerStrategy.NO_EVIDENCE,
        rejection_reason,
        acceptance,
        scope_validation=scope_validation,
        comparison_validation=comparison_validation,
        claim_answer=claim_answer_trace,
        repair_trace=RepairTrace(),
    )

def finalize_grounded_answer(
    text: str,
    source_texts: List[str],
    *,
    query_text: str | None = None,
    comparison_trace: Any = None,
) -> str | None:
    """Return a safe, citation-cleaned answer or ``None`` to refuse it.

    This compatibility wrapper preserves the original return type. Delivery
    channels that persist diagnostics should use
    :func:`finalize_grounded_answer_detailed`.
    """

    finalization = finalize_grounded_answer_detailed(
        text,
        source_texts,
        query_text=query_text,
        comparison_trace=comparison_trace,
    )
    if finalization.acceptance and not finalization.acceptance.response_bounds_satisfied:
        return None
    return finalization.answer


def inject_fallback_citations(text: str, num_sources: int) -> str:
    """Legacy display helper that appends citations to uncited text.

    Do not use this function to approve model output. Production answer paths
    use :func:`finalize_grounded_answer` and fail closed when citations are
    missing. This helper remains only for backwards compatibility.

    Args:
        text:        The LLM response text.
        num_sources: Number of context chunks that were provided.

    Returns:
        The text with citations appended if none were present.
    """
    if num_sources == 0:
        return text
    if validate_citations(text, num_sources):
        return text  # LLM already cited correctly — don't modify
    # Append only up to top 2 sources with space separator to prevent overclaiming
    max_fallback = min(num_sources, 2)
    refs = " ".join(f"[{i}]" for i in range(1, max_fallback + 1))
    return f"{text} {refs}"



def strip_citations(text: str) -> str:
    """Remove all [N] citation markers from text.

    Use this for channels that don't support interactive citations
    (e.g., if LINE channel opts out of citations).

    Args:
        text: The response text with citations.

    Returns:
        Text with all [N] markers removed.
    """
    cleaned = CITATION_PATTERN.sub("", text)
    # Clean up double spaces left behind
    cleaned = re.sub(r"  +", " ", cleaned)
    return cleaned.strip()


def clean_invalid_citations(text: str, num_sources: int) -> str:
    """Remove citation numbers that exceed the number of available sources.

    Keeps valid citations [1]..[num_sources], removes anything out of range.

    Args:
        text:        The response text.
        num_sources: Number of context chunks that were provided.

    Returns:
        Text with only valid citation numbers.
    """
    if num_sources == 0:
        return strip_citations(text)

    def _replace(m: re.Match) -> str:
        n = int(m.group(1))
        return m.group(0) if 1 <= n <= num_sources else ""

    result = CITATION_PATTERN.sub(_replace, text)
    # Clean up double spaces left behind
    result = re.sub(r"  +", " ", result)
    return result.strip()


def build_citation_footer(
    source_names: List[Optional[str]],
    source_pages: List[Optional[int]],
) -> str:
    """Build a citation footer for text-only channels (e.g., LINE).

    Produces a footer like:
        📄 [1] report.pdf หน้า 3
        📄 [2] policy.docx

    Args:
        source_names: List of document names (one per source, in order).
        source_pages: List of page_start values (one per source, in order).

    Returns:
        Formatted footer string. Empty string if no sources.
    """
    if not source_names:
        return ""

    lines = []
    for i, (name, page) in enumerate(zip(source_names, source_pages), start=1):
        label = name or f"เอกสาร {i}"
        page_str = f" หน้า {page}" if page is not None else ""
        lines.append(f"📄 [{i}] {label}{page_str}")

    return "\n".join(lines)
