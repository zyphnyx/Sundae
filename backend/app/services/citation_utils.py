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

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional, Sequence

from app.services.answer_acceptance import (
    AnswerAcceptance,
    AnswerAcceptanceStatus,
    assess_answer_acceptance,
    direct_answer_relevance_score,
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
    validate_rendered_records,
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
from app.utils.text_normalization import (
    extract_normalized_identifiers,
    normalize_known_ocr_artifacts,
)

# Matches [1], [2], [12], etc.
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


class GroundedAnswerStrategy(str, Enum):
    """Stable diagnostic values for the finalized answer path."""

    DETERMINISTIC_OUTLINE = "deterministic_outline"
    DETERMINISTIC_SUMMARY = "deterministic_summary"
    DETERMINISTIC_SECTION = "deterministic_section"
    DETERMINISTIC_COMPARISON = "deterministic_comparison"
    DETERMINISTIC_CLARIFICATION = "deterministic_clarification"
    EVIDENCE_ENTITY_OVERVIEW = "evidence_entity_overview"
    EVIDENCE_ENTITY_LIST = "evidence_entity_list"
    VALIDATED_MODEL = "validated_model"
    EXTRACTIVE_FALLBACK = "extractive_fallback"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    SOURCE_QUALITY_DEGRADED = "source_quality_degraded"
    STRUCTURE_STATUS = "structure_status"
    NO_EVIDENCE = "no_evidence"


@dataclass(frozen=True, slots=True)
class GroundedAnswerFinalization:
    """Final answer plus its machine-readable production strategy."""

    answer: str | None
    strategy: GroundedAnswerStrategy
    rejection_reason: str | None = None
    acceptance: AnswerAcceptance | None = None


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
_SYNTHESIS_DISCOURSE_WORDS = {
    "การ",
    "ของ",
    "ข้อ",
    "กำหนด",
    "คือ",
    "จึง",
    "ซึ่ง",
    "ดังนั้น",
    "โดย",
    "โดยรวม",
    "ที่",
    "ทั้ง",
    "เป็น",
    "เพื่อ",
    "เมื่อ",
    "และ",
    "หรือ",
    "อยู่",
    "อาจ",
    "ให้",
    "ให้การ",
    "ได้",
    "ไม่",
    "มี",
    "จาก",
    "ใน",
    "กับ",
    "แต่",
    "ส่วน",
    "ขณะที่",
    "ภาพรวม",
    "สาระสำคัญ",
    "ประเด็นหลัก",
    "ว่าการ",
}

_INTENT_RESPONSE_LIMITS: dict[QueryIntent, tuple[int, int]] = {
    QueryIntent.DOCUMENT_OUTLINE: (12, 220),
    QueryIntent.DOCUMENT_SUMMARY: (5, 320),
    QueryIntent.SECTION_LOOKUP: (5, 320),
    QueryIntent.FACT_QA: (3, 280),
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
        for token in _NUMERIC_TOKEN_PATTERN.findall(text)
    }


def _synthesis_content_key(text: str) -> str:
    normalized = unicodedata.normalize(
        "NFC",
        normalize_known_ocr_artifacts(text),
    ).casefold()
    for phrase in _SYNTHESIS_DISCOURSE_PHRASES:
        normalized = normalized.replace(phrase, " ")
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", normalized)


def _character_ngrams(text: str, *, width: int = 3) -> set[str]:
    if not text:
        return set()
    if len(text) <= width:
        return {text}
    return {text[index : index + width] for index in range(len(text) - width + 1)}


def _unsupported_thai_synthesis_terms(
    claim_text: str,
    evidence_text: str,
) -> set[str]:
    try:
        from pythainlp.tokenize import word_tokenize

        tokens = word_tokenize(claim_text, engine="newmm", keep_whitespace=False)
    except (ImportError, LookupError):
        tokens = re.findall(r"[\u0e00-\u0e7f]{2,}", claim_text)
    evidence_key = _synthesis_content_key(evidence_text)
    unsupported: set[str] = set()
    for raw_token in tokens:
        token = re.sub(r"[^\u0e00-\u0e7f]+", "", raw_token).casefold()
        if len(token) < 2 or token in _SYNTHESIS_DISCOURSE_WORDS:
            continue
        if token not in evidence_key:
            unsupported.add(token)
    return unsupported


def _thai_synthesis_novelty_ratio(
    claim_text: str,
    evidence_text: str,
) -> float:
    """Measure novel Thai wording while tolerating ordinary paraphrase/OCR noise."""

    try:
        from pythainlp.tokenize import word_tokenize

        raw_tokens = word_tokenize(claim_text, engine="newmm", keep_whitespace=False)
    except (ImportError, LookupError):
        raw_tokens = re.findall(r"[\u0e00-\u0e7f]{2,}", claim_text)
    tokens = [
        re.sub(r"[^\u0e00-\u0e7f]+", "", raw_token).casefold()
        for raw_token in raw_tokens
    ]
    content_tokens = [
        token
        for token in tokens
        if len(token) >= 2 and token not in _SYNTHESIS_DISCOURSE_WORDS
    ]
    if not content_tokens:
        return 0.0
    unsupported = _unsupported_thai_synthesis_terms(claim_text, evidence_text)
    novel_chars = sum(len(token) for token in content_tokens if token in unsupported)
    total_chars = sum(len(token) for token in content_tokens)
    return novel_chars / total_chars if total_chars else 0.0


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


def validate_synthesized_claim_support(
    claim_text: str,
    evidence_texts: List[str],
    *,
    minimum_score: float = 0.60,
) -> bool:
    """Fail closed when a synthesized claim introduces unsupported facts."""

    if not claim_text.strip() or not evidence_texts:
        return False
    combined_evidence = "\n".join(evidence_texts)
    if not _numeric_tokens(claim_text).issubset(_numeric_tokens(combined_evidence)):
        return False
    if not extract_normalized_identifiers(claim_text).issubset(
        extract_normalized_identifiers(combined_evidence)
    ):
        return False
    claim_latin = {
        token.casefold() for token in _SYNTHESIS_LATIN_TOKEN_RE.findall(claim_text)
    }
    evidence_latin = {
        token.casefold()
        for token in _SYNTHESIS_LATIN_TOKEN_RE.findall(combined_evidence)
    }
    if not claim_latin.issubset(evidence_latin):
        return False
    # Exact Thai-token containment is too brittle for legitimate synthesis and
    # native-PDF OCR variants (for example หุ้น/หุน). Keep a bounded novelty
    # gate in addition to strict numeric/identifier checks and lexical support.
    if _thai_synthesis_novelty_ratio(claim_text, combined_evidence) > 0.35:
        return False
    return synthesized_claim_support_score(claim_text, evidence_texts) >= minimum_score


def validate_extractively_grounded_claims(
    text: str,
    source_texts: List[str],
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
            for unit in _validation_source_units(source)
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
        if not cited_indices:
            return False
        claim = _compact_claim_text(without_markup)
        if not claim:
            continue
        saw_claim = True
        claim_numbers = _numeric_tokens(without_markup)
        if not any(
            claim in compact_source_units[index - 1]
            and claim_numbers.issubset(_numeric_tokens(source_texts[index - 1]))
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
) -> bool:
    """Enforce server-owned response size limits after model generation."""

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
    if is_record_answer_spec(answer_spec):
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
        if _MALFORMED_THAI_GLYPH_SPACING_RE.search(without_markup):
            return False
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
    for block in re.split(r"\n\s*\n", text or ""):
        lines = [
            " ".join(raw_line.split())
            for raw_line in block.splitlines()
            if raw_line.strip()
        ]
        if not lines:
            continue
        raw_candidates.extend(lines)
        joined = " ".join(lines)
        line_keys = {_compact_claim_text(line) for line in lines}
        # Do not fuse a standalone chapter heading into the following prose;
        # that recreates the heading-list behavior inside a longer bullet.
        if not (line_keys & overview_keys):
            raw_candidates.append(joined)
            raw_candidates.extend(_SUMMARY_SENTENCE_BOUNDARY_RE.split(joined))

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


def validate_structural_summary_grounded_claims(
    text: str,
    source_texts: List[str],
    *,
    query_text: str,
    source_metadata: Sequence[Any] | None = None,
) -> bool:
    """Validate exact model-selected units from resolved structural spans."""

    if not source_texts or not query_text:
        return False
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
    allowed_by_source: dict[int, set[str]] = {}
    for source_index, unit in catalog.values():
        compact = _compact_claim_text(unit)
        if compact:
            allowed_by_source.setdefault(source_index, set()).add(compact)
    if not allowed_by_source:
        return False

    saw_claim = False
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
        if not (12 <= len(claim_text) <= 1_600):
            return False
        if _MALFORMED_THAI_GLYPH_SPACING_RE.search(claim_text):
            return False
        cited_indices = sorted(
            index
            for index in extract_citations(candidate)
            if 1 <= index <= len(source_texts)
        )
        if len(cited_indices) != 1:
            return False
        source_index = cited_indices[0]
        compact_claim = _compact_claim_text(claim_text)
        if compact_claim not in allowed_by_source.get(source_index, set()):
            return False
        if not _numeric_tokens(claim_text).issubset(
            _numeric_tokens(source_texts[source_index - 1])
        ):
            return False
        if not extract_normalized_identifiers(claim_text).issubset(
            extract_normalized_identifiers(source_texts[source_index - 1])
        ):
            return False
        saw_claim = True
    return saw_claim


def validate_structural_synthesis_grounded_claims(
    text: str,
    source_texts: List[str],
    *,
    query_text: str,
    source_metadata: Sequence[Any] | None = None,
) -> bool:
    """Validate synthesized structural claims against only their cited scope.

    Evidence IDs are validated before rendering by the generation service. This
    final backstop reconstructs the same locator-scoped catalog, verifies every
    number and identifier, and requires strong Thai-safe lexical support from
    the cited source-owned units. Extra unrelated citations are rejected.
    """

    if not source_texts or not query_text:
        return False
    canonical_sources = resolved_structural_scope_sources(
        source_texts,
        source_metadata,
    )
    if canonical_sources:
        _catalog_text, catalog, _coverage_groups = (
            build_structural_scope_evidence_catalog(canonical_sources)
        )
    else:
        _catalog_text, catalog, _coverage_groups = (
            build_section_summary_evidence_catalog(query_text, source_texts)
        )
    allowed_by_source: dict[int, list[str]] = {}
    for source_index, unit in catalog.values():
        allowed_by_source.setdefault(source_index, []).append(unit)
    if not allowed_by_source:
        return False

    saw_claim = False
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
        if not (12 <= len(claim_text) <= 800):
            return False
        if _MALFORMED_THAI_GLYPH_SPACING_RE.search(claim_text):
            return False

        cited_indices = sorted(
            index
            for index in extract_citations(candidate)
            if 1 <= index <= len(source_texts)
        )
        if not cited_indices:
            return False
        cited_units = [
            unit
            for source_index in cited_indices
            for unit in allowed_by_source.get(source_index, [])
        ]
        if not cited_units or not validate_synthesized_claim_support(
            claim_text,
            cited_units,
        ):
            return False
        if any(
            synthesized_claim_support_score(
                claim_text,
                allowed_by_source.get(source_index, []),
            )
            < 0.15
            for source_index in cited_indices
        ):
            return False
        saw_claim = True
    return saw_claim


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


def build_extractive_fallback_answer(
    query_text: str,
    source_texts: List[str],
    *,
    max_lines: int = 3,
    max_lines_per_source: int = 1,
    max_chars_per_line: int = 280,
    answer_spec: AnswerSpecification | None = None,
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
    if intent is QueryIntent.DOCUMENT_OUTLINE:
        return build_structural_summary_fallback_answer(
            query_text,
            source_texts,
        )
    if intent is QueryIntent.DOCUMENT_SUMMARY:
        # Summary text is selected through the dedicated evidence-ID path.
        # Returning arbitrary paragraphs here would recreate the raw dump.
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
    if direct_fact_mode:
        # A scalar fallback is one direct answer, not a diverse retrieval dump.
        max_lines = 1
        max_lines_per_source = 1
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
            unit_key = _compact_claim_text(unit)
            if not unit_key or unit_key in seen_source_units:
                continue
            seen_source_units.add(unit_key)
            if not _is_safe_fallback_unit(unit, max_chars=max_chars_per_line):
                continue
            direct_relevance = direct_answer_relevance_score(query_text, unit)
            if direct_fact_mode and direct_relevance < 0.60:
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
            if direct_fact_mode:
                score = direct_relevance
            minimum_overlap = min(3, len(query_grams))
            if direct_fact_mode or identifier_match or (
                overlap >= minimum_overlap and score >= 0.18
            ):
                candidates.append((score, source_index, unit_index, unit))
    if not candidates:
        return None

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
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
            unit_key = _compact_claim_text(unit)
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


def _quality_source_texts(
    answer: str,
    source_texts: Sequence[str],
    *,
    whole_scope: bool,
) -> list[str]:
    if whole_scope:
        return list(source_texts)
    cited = sorted(
        index
        for index in extract_citations(answer)
        if 1 <= index <= len(source_texts)
    )
    selected = [source_texts[index - 1] for index in cited]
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


def finalize_grounded_answer_detailed(
    text: str,
    source_texts: List[str],
    *,
    source_metadata: Sequence[Any] | None = None,
    query_text: str | None = None,
    query_intent: QueryIntent | str | None = None,
    answer_contract: AnswerContract | str | None = None,
    answer_spec: AnswerSpecification | None = None,
) -> GroundedAnswerFinalization:
    """Finalize an answer and report which safe production path won.

    This is the shared final policy for every delivery channel. A model answer
    is never made to look grounded by appending citations after generation:
    it must already cite supplied evidence, and any high-risk identifier in
    the answer must occur in the cited source text.
    """

    intent = _coerce_finalization_intent(query_text, query_intent)
    contract = _coerce_answer_contract(query_text, answer_contract)
    resolved_spec = answer_spec
    if resolved_spec is None:
        if contract is AnswerContract.ENTITY_LIST:
            resolved_spec = legacy_record_spec()
        elif query_text is not None:
            resolved_spec = build_answer_spec(query_text, classify_query(query_text))
    canonical_scope_sources = resolved_structural_scope_sources(
        source_texts,
        source_metadata,
    )
    if (
        query_text is not None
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
        citation_coverage = validate_citation_coverage(cleaned, len(source_texts))
        structural_selection = (
            resolved_spec is not None
            and resolved_spec.operation.casefold()
            in _STRUCTURAL_OPERATION_RESPONSE_LIMITS
            and (
                bool(canonical_scope_sources)
                or (
                    intent in {QueryIntent.SECTION_LOOKUP, QueryIntent.COMPARISON}
                    and query_text is not None
                    and bool(extract_query_locators(query_text))
                )
            )
        )
        structural_operation = (
            resolved_spec.operation.casefold()
            if structural_selection and resolved_spec is not None
            else ""
        )
        claims_are_grounded = (
            validate_summary_grounded_claims(cleaned, source_texts)
            if intent is QueryIntent.DOCUMENT_SUMMARY
            else validate_structural_synthesis_grounded_claims(
                cleaned,
                source_texts,
                query_text=query_text,
                source_metadata=source_metadata,
            )
            if structural_operation in {"summarize", "compare", "analyze"}
            else validate_structural_summary_grounded_claims(
                cleaned,
                source_texts,
                query_text=query_text,
                source_metadata=source_metadata,
            )
            if structural_selection
            else validate_rendered_records(
                cleaned,
                source_texts,
                resolved_spec,
            )
            if is_record_answer_spec(resolved_spec)
            else validate_extractively_grounded_claims(cleaned, source_texts)
        )
        response_bounds = (
            intent is None
            or _validate_intent_response_bounds(
                cleaned,
                intent,
                contract,
                resolved_spec,
                canonical_structural_scope=bool(canonical_scope_sources),
            )
        )
        scope_covered = (
            _structural_scope_is_covered(
                cleaned,
                canonical_scope_sources,
                operation=structural_operation,
            )
            if structural_selection
            else True
        )
        acceptance = assess_answer_acceptance(
            query_text=query_text or "",
            answer=cleaned,
            source_texts=_quality_source_texts(
                cleaned,
                source_texts,
                whole_scope=structural_selection,
            ),
            grounded=claims_are_grounded,
            citation_valid=citation_coverage,
            scope_covered=scope_covered,
            intent=intent,
            answer_spec=resolved_spec,
            response_bounds_satisfied=response_bounds,
        )
        if acceptance.status is AnswerAcceptanceStatus.PASS:
            strategy = (
                GroundedAnswerStrategy.DETERMINISTIC_OUTLINE
                if intent is QueryIntent.DOCUMENT_OUTLINE
                else GroundedAnswerStrategy.DETERMINISTIC_SUMMARY
                if intent is QueryIntent.DOCUMENT_SUMMARY
                else GroundedAnswerStrategy.EVIDENCE_ENTITY_OVERVIEW
                if contract is AnswerContract.ENTITY_OVERVIEW
                else GroundedAnswerStrategy.EVIDENCE_ENTITY_LIST
                if contract is AnswerContract.ENTITY_LIST
                else GroundedAnswerStrategy.VALIDATED_MODEL
            )
            return GroundedAnswerFinalization(
                cleaned,
                strategy,
                acceptance=acceptance,
            )
        if acceptance.status is AnswerAcceptanceStatus.DEGRADED:
            return GroundedAnswerFinalization(
                None,
                GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED,
                acceptance.failure_reason,
                acceptance,
            )
        rejection_reason = (
            "missing_or_invalid_citation"
            if acceptance.failure_reason == "citation_invalid"
            else "claim_not_exactly_grounded"
            if acceptance.failure_reason == "answer_not_grounded"
            else "answer_contract_bounds_exceeded"
            if not response_bounds
            else acceptance.failure_reason
            or "answer_quality_rejected"
        )
    else:
        rejection_reason = "no_source_evidence"
        acceptance = failed_answer_acceptance(rejection_reason)
    if query_text is None:
        return GroundedAnswerFinalization(
            None,
            GroundedAnswerStrategy.NO_EVIDENCE,
            rejection_reason,
            acceptance,
        )
    if contract is AnswerContract.ENTITY_OVERVIEW or is_record_answer_spec(resolved_spec):
        return GroundedAnswerFinalization(
            None,
            GroundedAnswerStrategy.NO_EVIDENCE,
            rejection_reason,
            acceptance,
        )
    fallback = build_extractive_fallback_answer(
        query_text,
        source_texts,
        answer_spec=resolved_spec,
    )
    if fallback:
        fallback_grounded = validate_extractively_grounded_claims(
            fallback,
            source_texts,
        )
        fallback_citations = validate_citation_coverage(
            fallback,
            len(source_texts),
        )
        fallback_acceptance = assess_answer_acceptance(
            query_text=query_text,
            answer=fallback,
            source_texts=_quality_source_texts(
                fallback,
                source_texts,
                whole_scope=False,
            ),
            grounded=fallback_grounded,
            citation_valid=fallback_citations,
            scope_covered=True,
            intent=intent,
            answer_spec=resolved_spec,
            literal=is_literal_answer_spec(resolved_spec),
        )
        if fallback_acceptance.status is AnswerAcceptanceStatus.PASS:
            return GroundedAnswerFinalization(
                fallback,
                GroundedAnswerStrategy.EXTRACTIVE_FALLBACK,
                rejection_reason,
                fallback_acceptance,
            )
        if fallback_acceptance.status is AnswerAcceptanceStatus.DEGRADED:
            return GroundedAnswerFinalization(
                fallback if is_literal_answer_spec(resolved_spec) else None,
                GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED,
                fallback_acceptance.failure_reason,
                fallback_acceptance,
            )
        acceptance = fallback_acceptance
        rejection_reason = fallback_acceptance.failure_reason or rejection_reason
    ordinary_fact_failure = bool(
        source_texts
        and intent is QueryIntent.FACT_QA
        and contract is AnswerContract.DIRECT
        and not is_record_answer_spec(resolved_spec)
    )
    return GroundedAnswerFinalization(
        None,
        GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
        if ordinary_fact_failure
        or rejection_reason in {"query_not_satisfied", "answer_incoherent"}
        or (acceptance is not None and acceptance.failure_reason == "query_not_satisfied")
        else GroundedAnswerStrategy.NO_EVIDENCE,
        rejection_reason,
        acceptance,
    )


def finalize_grounded_answer(
    text: str,
    source_texts: List[str],
    *,
    query_text: str | None = None,
) -> str | None:
    """Return a safe, citation-cleaned answer or ``None`` to refuse it.

    This compatibility wrapper preserves the original return type. Delivery
    channels that persist diagnostics should use
    :func:`finalize_grounded_answer_detailed`.
    """

    return finalize_grounded_answer_detailed(
        text,
        source_texts,
        query_text=query_text,
    ).answer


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
