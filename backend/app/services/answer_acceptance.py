"""Operation-aware answer acceptance independent from retrieval.

Grounding and citation validity prove where an answer came from.  They do not
prove that the answer addresses the question, covers the requested scope, is
coherent, or is based on usable source text.  This module keeps those quality
dimensions explicit so production finalization and offline release gates use
the same deterministic vocabulary without introducing a second RAG path.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from app.services.answer_spec import AnswerSpecification, AnswerShape
from app.utils.query_intent import QueryIntent
from app.utils.text_normalization import (
    extract_normalized_identifiers,
    normalize_known_ocr_artifacts,
)


class SourceQuality(str, Enum):
    ACCEPTABLE = "acceptable"
    DEGRADED = "degraded"
    UNUSABLE = "unusable"


class AnswerAcceptanceStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    DEGRADED = "degraded"


class AnswerPresentationStatus(str, Enum):
    """Presentation state kept separate from factual and query correctness."""

    VALID = "valid"
    REPAIRABLE = "repairable"
    MALFORMED = "malformed"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True, slots=True)
class SourceQualityAssessment:
    quality: SourceQuality
    score: float
    reasons: tuple[str, ...] = ()
    repeated_text_ratio: float = 0.0
    artifact_line_ratio: float = 0.0
    suspicious_token_ratio: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "quality": self.quality.value,
            "score": round(self.score, 6),
            "reasons": list(self.reasons),
            "repeated_text_ratio": round(self.repeated_text_ratio, 6),
            "artifact_line_ratio": round(self.artifact_line_ratio, 6),
            "suspicious_token_ratio": round(self.suspicious_token_ratio, 6),
        }


@dataclass(frozen=True, slots=True)
class AnswerAcceptance:
    grounded: bool
    citation_valid: bool
    query_satisfied: bool
    scope_covered: bool
    answer_coherent: bool
    source_quality: SourceQuality
    status: AnswerAcceptanceStatus
    failure_reason: str | None = None
    source_quality_score: float = 0.0
    source_quality_reasons: tuple[str, ...] = ()
    presentation_status: AnswerPresentationStatus = AnswerPresentationStatus.VALID
    response_bounds_satisfied: bool = True

    @property
    def passed(self) -> bool:
        return self.status is AnswerAcceptanceStatus.PASS

    def to_dict(self) -> dict[str, object]:
        return {
            "grounded": self.grounded,
            "citation_valid": self.citation_valid,
            "query_satisfied": self.query_satisfied,
            "scope_covered": self.scope_covered,
            "answer_coherent": self.answer_coherent,
            "presentation": self.presentation_status.value,
            "response_bounds_satisfied": self.response_bounds_satisfied,
            "source_quality": self.source_quality.value,
            "source_quality_score": round(self.source_quality_score, 6),
            "source_quality_reasons": list(self.source_quality_reasons),
            "status": self.status.value,
            "passed": self.passed,
            "failure_reason": self.failure_reason,
        }


_CITATION_RE = re.compile(r"\[(\d+)\]")
_STRUCTURAL_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:(?:หมวด|บท|ส่วน)\s*ที่\s*[0-9๐-๙ivxlcdm]+|"
    r"(?:section|chapter|part|appendix)\s+[0-9ivxlcdm]+)\b",
    re.IGNORECASE,
)
_ARTIFACT_LINE_RE = re.compile(
    r"^(?:ref(?:erence)?\s*[:#]|page\s*\d+|หน้า\s*\d+|"
    r"ลงลายมือชื่อ|ลายมือชื่อ|signature|ผู้ขอจดทะเบียน|ผู้ลงนาม|"
    r"กรรมการผู้ขอจดทะเบียน|[_\W]*\d+[_\W]*)$",
    re.IGNORECASE,
)
_PAGE_MARKER_RE = re.compile(r"^(?:page|หน้า)\s*\d+\s*$", re.IGNORECASE)
_MIXED_SCRIPT_TOKEN_RE = re.compile(
    r"(?=[A-Za-z_\u0E00-\u0E7F]*[A-Za-z])"
    r"(?=[A-Za-z_\u0E00-\u0E7F]*[\u0E00-\u0E7F])"
    r"[A-Za-z_\u0E00-\u0E7F]+"
)
_MALFORMED_BYTE_RE = re.compile(r"(?:\ufffd|(?:Ã.|Â.|à¸|à¹){2,})")
_SPACED_DIGIT_RE = re.compile(r"(?<!\d)\d\s+\d(?!\d)")
_DANGLING_START_RE = re.compile(
    r"^(?:และ|หรือ|โดย(?!(?:รวม|สรุป))|ซึ่ง|ที่|ของ|เพื่อ|เมื่อ|หาก|แต่|รวมทั้ง|"
    r"and\b|or\b|which\b|because\b|including\b)",
    re.IGNORECASE,
)
_DANGLING_END_RE = re.compile(
    r"(?:^|\s)(?:และ|หรือ|โดย|ซึ่ง|ที่|ของ|เพื่อ|เมื่อ|หาก|ว่า|ได้แก่|"
    r"and|or|by|of|to|which|including)\s*$",
    re.IGNORECASE,
)
_THAI_DANGLING_SUFFIX_RE = re.compile(
    r"(?:และ|หรือ|โดย|ซึ่ง|เพื่อ|เมื่อ|หาก|ได้แก่|ดังต่อไปนี้)\s*$",
    re.IGNORECASE,
)
_COMPARISON_RELATION_RE = re.compile(
    r"(?:แตกต่าง|เหมือน|คล้าย|มากกว่า|น้อยกว่า|เท่ากัน|ขณะที่|ส่วน(?:ข้อ|ด้าน|ฝ่าย)?|"
    r"แต่|ทั้งสอง|เมื่อเปรียบเทียบ|ความสัมพันธ์|ความต่าง|"
    r"whereas|while|both|differ|difference|similar|compared|in contrast)",
    re.IGNORECASE,
)
_THAI_QUESTION_END_RE = re.compile(
    r"(?:ว่ายังไงบ้าง|ว่าอย่างไรบ้าง|ว่ายังไง|ว่าอย่างไร|อย่างไร|ยังไง|"
    r"เท่าไหร่|เท่าไร|กี่|อะไรบ้าง|อะไร|ผู้ใด|ใครบ้าง|ใคร|เมื่อไหร่|เมื่อไร|"
    r"ที่ไหน|แห่งใด|หรือไม่|ไหม|ใดบ้าง|ใด)\s*[?.!。！？]*$",
    re.IGNORECASE,
)
_THAI_COUNT_QUESTION_RE = re.compile(r"(?:กี่|จำนวนเท่าใด)", re.IGNORECASE)
_THAI_QUANTIFIER_TRAILING_RE = re.compile(
    r"(?:ได้|ใช้เวลา|ใช้เวลานาน|ต้องใช้เวลา|คือ|เป็น)\s*$",
    re.IGNORECASE,
)
_QUESTION_CLAUSE_SPLIT_RE = re.compile(
    r"\s+(?:และ\s*|and\s+)(?=(?:ต้อง|จำเป็น|ได้|มี|ใช้|ส่ง|what|which|how|is|are|the|[A-Za-z]))",
    re.IGNORECASE,
)
_ENGLISH_ABOUT_QUERY_RE = re.compile(
    r"^what\s+(?:is|are)\s+(?:this|the|a|an)\s+(?P<subject>.+?)\s+about\s*[?.!]*$",
    re.IGNORECASE,
)
_THAI_PREDICATE_RE = re.compile(r"(?:ต้อง\s*มี|มี|คือ|เป็น|หมายถึง|เท่ากับ)")
_ENGLISH_QUESTION_WORD_RE = re.compile(
    r"\b(?:what|which|who|whom|when|where|why|how|much|many)\b",
    re.IGNORECASE,
)
_ENGLISH_STOP_WORDS = {
    "a", "an", "are", "be", "does", "do", "has", "have", "is", "of",
    "the", "to", "was", "were", "would", "should", "must", "please",
    "about", "by", "for", "from", "in", "including", "into", "its",
    "on", "per", "that", "this", "these", "those", "with", "without",
    "and", "or", "each",
}
_QUANTITATIVE_QUESTION_RE = re.compile(
    r"(?:เท่าไหร่|เท่าไร|กี่|จำนวนเท่าใด|how\s+(?:much|many))",
    re.IGNORECASE,
)
_THAI_DEFINITION_QUERY_RE = re.compile(
    r"^(?P<term>.+?)\s*(?P<relation>หมายถึง|คือ|เรียกว่า)\s*"
    r"(?:อะไร|อย่างไร|ว่าอะไร)?\s*[?.!。！？]*$",
    re.IGNORECASE,
)
_ENGLISH_DEFINITION_QUERY_RE = re.compile(
    r"^(?:what\s+does\s+(?P<what_term>.+?)\s+mean|"
    r"what\s+is\s+(?P<what_is_term>.+?)|define\s+(?P<define_term>.+?))"
    r"\s*[?.!]*$",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize(
        "NFKC",
        normalize_known_ocr_artifacts(text or ""),
    )
    return " ".join(unicodedata.normalize("NFC", normalized).casefold().split())


def _compact(text: str) -> str:
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", _normalize(text))


def _ngrams(text: str, width: int = 3) -> set[str]:
    compact = _compact(text)
    if not compact:
        return set()
    if len(compact) <= width:
        return {compact}
    return {compact[index:index + width] for index in range(len(compact) - width + 1)}


def _claim_lines(answer: str) -> list[str]:
    claims: list[str] = []
    for raw_line in (answer or "").splitlines():
        line = _CITATION_RE.sub("", raw_line).strip()
        line = line.strip(" \t#*-•·●▪◦")
        if not line:
            continue
        if line.casefold().startswith(("สถานะ:", "status:")):
            continue
        if line.endswith((":", "：")) and len(line) <= 120:
            continue
        if any(character.isalnum() for character in line):
            claims.append(line)
    return claims


def assess_source_quality(source_texts: Sequence[str]) -> SourceQualityAssessment:
    """Classify source legibility without attempting OCR repair."""

    text = "\n".join(item for item in source_texts if item)
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    alpha_count = sum(character.isalpha() for character in text)
    # Short scalar/record evidence can still be substantive (for example, a
    # person's name). Reject only effectively empty glyph runs here; the
    # operation-specific validator decides whether the content answers the
    # query.
    if alpha_count < 4 or not lines:
        return SourceQualityAssessment(
            quality=SourceQuality.UNUSABLE,
            score=1.0,
            reasons=("no_substantive_content",),
        )

    repeatable_lines = [
        line for line in lines
        if not _STRUCTURAL_HEADING_RE.match(line)
        and not re.match(r"^\[/?(?:table|column|row)\b", line, re.IGNORECASE)
        and len(_compact(line)) >= 10
    ]
    counts: dict[str, tuple[int, int]] = {}
    for line in repeatable_lines:
        key = _compact(line)
        count, chars = counts.get(key, (0, len(line)))
        counts[key] = (count + 1, chars)
    repeated_chars = sum(max(0, count - 1) * chars for count, chars in counts.values())
    repeated_ratio = repeated_chars / max(1, len(text))

    # Standalone page markers are extraction metadata, not source corruption.
    # They must not downgrade otherwise readable evidence merely because a
    # parent chunk spans several pages.
    artifact_lines = sum(
        bool(_ARTIFACT_LINE_RE.match(line)) and not _PAGE_MARKER_RE.match(line)
        for line in lines
    )
    artifact_ratio = artifact_lines / max(1, len(lines))
    tokens = re.findall(r"\S+", text)
    suspicious_tokens = sum(bool(_MIXED_SCRIPT_TOKEN_RE.search(token)) for token in tokens)
    suspicious_ratio = suspicious_tokens / max(1, len(tokens))
    malformed_bytes = len(_MALFORMED_BYTE_RE.findall(text))
    spaced_digits = len(_SPACED_DIGIT_RE.findall(text))

    reasons: list[str] = []
    score = 0.0
    if repeated_ratio >= 0.20:
        reasons.append("repeated_boilerplate_domination")
        score += min(0.45, repeated_ratio)
    if artifact_ratio >= 0.20:
        reasons.append("document_chrome_domination")
        score += min(0.30, artifact_ratio)
    # Two mixed Thai/Latin tokens are already strong evidence of damaged text
    # (for example ``Coกdนct`` and ``Nom่กลบกg``).  A ratio floor made
    # long summaries hide exactly this corruption, allowing visibly damaged
    # source to receive a clean PASS.  A single mixed token remains tolerated
    # for compact product names or identifiers in otherwise readable text.
    if suspicious_tokens >= 2:
        reasons.append("mixed_script_corruption")
        score += min(0.30, suspicious_ratio * 2.0)
    if malformed_bytes:
        reasons.append("malformed_text_encoding")
        score += min(0.60, malformed_bytes / max(1, len(text)) * 20.0)
    # Layout extraction commonly separates one date digit ("2 3 พ.ค."). It
    # becomes a quality signal only when fragmented numbers dominate the
    # source, rather than downgrading otherwise readable legal text.
    fragmented_numeric_text = bool(
        spaced_digits >= 4
        and spaced_digits / max(1, len(lines)) >= 0.25
    )
    # Spaced dates alone are usually layout noise in otherwise readable text.
    # Treat them as material only when another independent corruption or
    # boilerplate signal is present.
    if fragmented_numeric_text and reasons:
        reasons.append("fragmented_numeric_text")
        score += min(0.20, spaced_digits / max(1, len(lines)))

    score = min(1.0, score)
    quality = SourceQuality.DEGRADED if reasons else SourceQuality.ACCEPTABLE
    return SourceQualityAssessment(
        quality=quality,
        score=score,
        reasons=tuple(reasons),
        repeated_text_ratio=repeated_ratio,
        artifact_line_ratio=artifact_ratio,
        suspicious_token_ratio=suspicious_ratio,
    )


def extract_query_focus_phrases(query_text: str) -> tuple[str, ...]:
    """Extract the property/subject a scalar answer must explicitly address."""

    normalized = _normalize(_CITATION_RE.sub("", query_text))
    if not normalized:
        return ()
    conversational_topic = re.fullmatch(
        r"แล้ว\s*(?P<topic>.+?)\s*(?:ล่ะ|ละ)[?.!]*", normalized,
    )
    if conversational_topic is not None:
        # Keep the current explicit topic. These discourse particles are
        # neither source facts nor instructions to borrow the previous topic.
        normalized = conversational_topic.group("topic").strip()
    about_match = _ENGLISH_ABOUT_QUERY_RE.match(normalized)
    if about_match is not None:
        subject = about_match.group("subject").strip()
        if len(_compact(subject)) >= 2:
            return (subject,)
    definition = _definition_question(normalized)
    if definition is not None:
        term, _relations = definition
        return (term,)

    # A multi-part quantitative question has more than one required operand.
    # Keep the property immediately before each count word instead of treating
    # the whole sentence as one brittle lexical phrase. This preserves the
    # requested operands while allowing the answer to use the source's own
    # wording (for example, ``กี่เดือน`` answered by ``1 ปี``).
    quantitative_focuses: list[str] = []
    clauses = _QUESTION_CLAUSE_SPLIT_RE.split(normalized)
    if len(clauses) > 1 or _THAI_COUNT_QUESTION_RE.search(normalized):
        for clause in clauses:
            count_match = _THAI_COUNT_QUESTION_RE.search(clause)
            if count_match is None:
                continue
            focus = clause[:count_match.start()].strip(" ?.!。！？")
            focus = _THAI_QUANTIFIER_TRAILING_RE.sub("", focus).strip()
            if len(_compact(focus)) >= 2:
                quantitative_focuses.append(focus)
    if quantitative_focuses:
        return tuple(dict.fromkeys(quantitative_focuses))

    thai_trimmed = _THAI_QUESTION_END_RE.sub("", normalized).strip(" ?.!。！？")
    thai_trimmed = re.sub(r"(?:ได้)?หรือไม่\s*$", "", thai_trimmed).strip()
    predicate_matches = list(_THAI_PREDICATE_RE.finditer(thai_trimmed))
    for match in reversed(predicate_matches):
        candidate = thai_trimmed[match.end():].strip()
        candidate_key = _compact(candidate)
        # A trailing generic predicate fragment (for example ``มีผล`` inside
        # an exclusion clause) is not a safe answer focus. Continue to the
        # preceding predicate so subject and condition stay attached.
        if len(candidate_key) >= 4 and candidate_key not in {
            "ผล",
            "ข้อมูล",
            "เรื่อง",
        }:
            return (candidate,)

    english_property_focuses: list[str] = []
    english_clauses = re.split(
        r",\s*(?:and\s+)?(?=(?:what|which|who|when|where|how)\b)",
        normalized,
        flags=re.IGNORECASE,
    )
    for clause in english_clauses:
        property_match = re.match(
            r"^(?:what|which|who|when|where|how\s+(?:much|many))\s+"
            r"(?:is|are|was|were|does|do)\s+(?P<body>.+?)\s*[?.!]*$",
            clause,
            re.IGNORECASE,
        )
        if property_match is None:
            continue
        body = property_match.group("body").strip()
        parts = re.split(
            r"\s+(?:for|on|in|from|under|of)\s+",
            body,
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        property_phrase = re.sub(
            r"^(?:the|a|an)\s+",
            "",
            parts[0].strip(" ,;:"),
            flags=re.IGNORECASE,
        ).strip()
        if len(_compact(property_phrase)) >= 2:
            english_property_focuses.append(property_phrase)
        if len(parts) > 1:
            qualifier = parts[1].strip(" ,;:")
            qualifier = re.split(
                r"\s+(?:in|under|of)\s+",
                qualifier,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
            # Add a qualifier only when the query gives a bounded identity or
            # numeric operand. Generic document nouns such as ``the table``
            # should not make a scalar answer fail lexical relevance.
            qualifier_identifiers = extract_normalized_identifiers(qualifier)
            if qualifier and (
                re.search(r"\d", qualifier)
                or qualifier_identifiers
            ):
                english_property_focuses.append(
                    sorted(qualifier_identifiers)[0]
                    if qualifier_identifiers
                    else qualifier
                )
    if english_property_focuses:
        return tuple(dict.fromkeys(english_property_focuses))

    english = _ENGLISH_QUESTION_WORD_RE.sub(" ", normalized)
    english_tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", english)
        if token not in _ENGLISH_STOP_WORDS
    ]
    if english_tokens:
        return tuple(english_tokens[-3:])

    fallback = re.sub(
        r"^(?:ขอทราบ|โปรดบอก|ช่วยบอก|กรุณาบอก|อยากทราบ)",
        "",
        thai_trimmed,
    ).strip()
    fallback = re.sub(r"(?:สามารถ|โปรด|กรุณา|ช่วย)", "", fallback).strip()
    return (fallback,) if len(_compact(fallback)) >= 2 else ()


def _definition_question(
    query_text: str,
) -> tuple[str, tuple[str, ...]] | None:
    normalized = _normalize(_CITATION_RE.sub("", query_text))
    thai_match = _THAI_DEFINITION_QUERY_RE.match(normalized)
    if thai_match is not None:
        term = re.sub(
            r"^(?:คำว่า|นิยาม(?:ของ)?|ความหมาย(?:ของ)?)\s*",
            "",
            thai_match.group("term"),
        ).strip(" \"'“”")
        relation = thai_match.group("relation")
        relations = {
            "หมายถึง": ("หมายถึง", "คือ", "เรียกว่า"),
            "คือ": ("คือ", "หมายถึง", "เรียกว่า", "เป็น"),
            "เรียกว่า": ("เรียกว่า", "คือ", "หมายถึง"),
        }[relation]
        if len(_compact(term)) >= 2:
            return term, relations

    english_match = _ENGLISH_DEFINITION_QUERY_RE.match(normalized)
    if english_match is None:
        return None
    term = next(
        (
            value
            for value in english_match.groupdict().values()
            if value is not None
        ),
        "",
    ).strip(" \"'")
    # ``What is the X for/on/in Y?`` asks for a bounded property, not a
    # dictionary-style definition of the entire phrase. Let the property
    # focus extractor preserve X and the bounded identifier/scope Y.
    if english_match.group("what_is_term") is not None and re.search(
        r"\s+(?:for|on|in|from|under|with|of)\s+",
        term,
        re.IGNORECASE,
    ):
        return None
    term = re.sub(r"^(?:the|a|an)\s+", "", term, flags=re.IGNORECASE)
    if len(_compact(term)) < 2:
        return None
    return term, ("means", "isdefinedas", "refersto", "is")


def _definition_candidate_is_direct(
    candidate_text: str,
    *,
    term: str,
    relations: Sequence[str],
) -> bool:
    candidate = _compact(candidate_text)
    term_key = _compact(term)
    search_from = 0
    while True:
        term_position = candidate.find(term_key, search_from)
        if term_position < 0:
            return False
        prefix = candidate[:term_position]
        tail = candidate[term_position + len(term_key):]
        # ``หุ้นของบริษัทเป็น...`` defines the shares, not the company. The
        # requested term must own the predicate rather than appear inside a
        # Thai possessive phrase.
        if not prefix.endswith("ของ"):
            for relation in relations:
                relation_key = _compact(relation)
                if not tail.startswith(relation_key):
                    continue
                value = tail[len(relation_key):]
                if len(value) >= 2:
                    return True
        search_from = term_position + max(1, len(term_key))


def _focus_is_supported(focus: str, answer: str) -> bool:
    focus_key = _compact(focus)
    answer_key = _compact(answer)
    if not focus_key or not answer_key:
        return False
    if focus_key in answer_key:
        return True
    # Thai compounds are often answered with the source's shorter predicate
    # after a generic subject prefix. Keep the variant set deliberately small;
    # it is a lexical layout tolerance, not open-ended synonym matching.
    variants = [focus]
    trimmed = re.sub(
        r"^(?:ข้อ|เรื่อง|ความ|การ|พนักงาน|บริษัท|หน่วยงาน|เอกสาร|นโยบาย)",
        "",
        focus,
    ).strip()
    if trimmed and trimmed != focus and len(_compact(trimmed)) >= 2:
        variants.append(trimmed)
    for variant in variants[1:]:
        variant_key = _compact(variant)
        if variant_key and variant_key in answer_key:
            return True
    focus_grams = _ngrams(focus)
    if not focus_grams:
        return False
    return len(focus_grams & _ngrams(answer)) / len(focus_grams) >= 0.55


def direct_answer_relevance_score(
    query_text: str,
    candidate_text: str,
    *,
    require_all: bool = True,
) -> float:
    """Score whether one candidate directly states the requested scalar property."""

    normalized_query = _normalize(query_text)
    definition = (
        None
        if _ENGLISH_ABOUT_QUERY_RE.match(normalized_query)
        else _definition_question(query_text)
    )
    if definition is not None:
        term, relations = definition
        if not _definition_candidate_is_direct(
            candidate_text,
            term=term,
            relations=relations,
        ):
            return 0.0
        query_grams = _ngrams(query_text)
        lexical_score = len(query_grams & _ngrams(candidate_text)) / max(
            1,
            len(query_grams),
        )
        return min(1.0, 0.90 + 0.10 * lexical_score)

    focuses = extract_query_focus_phrases(query_text)
    if not focuses or not candidate_text.strip():
        return 0.0
    supported = [focus for focus in focuses if _focus_is_supported(focus, candidate_text)]
    if not supported:
        return 0.0
    if require_all and len(supported) != len(focuses):
        return 0.0

    focus_scores: list[float] = []
    candidate_key = _compact(candidate_text)
    for focus in supported:
        focus_key = _compact(focus)
        if focus_key and focus_key in candidate_key:
            focus_scores.append(1.0)
            continue
        grams = _ngrams(focus)
        focus_scores.append(
            len(grams & _ngrams(candidate_text)) / max(1, len(grams))
        )
    focus_score = sum(focus_scores) / len(focus_scores)
    query_grams = _ngrams(query_text)
    lexical_score = len(query_grams & _ngrams(candidate_text)) / max(1, len(query_grams))

    if _QUANTITATIVE_QUESTION_RE.search(query_text):
        if not re.search(r"[0-9๐-๙]", candidate_text):
            return 0.0
        # A number must be present. When the requested property is expressed
        # with harmless wording variation, the grounding validator remains the
        # authority for whether that number belongs to the cited evidence.
        # Do not require byte-level placement when the focus was matched by
        # bounded character overlap rather than exact substring equality.

    return min(1.0, 0.80 * focus_score + 0.20 * lexical_score)


def assess_answer_coherence(
    answer: str,
    *,
    operation: str,
    literal: bool = False,
    structured_record: bool = False,
    comparison_descriptive: bool = False,
    answer_spec: AnswerSpecification | None = None,
) -> bool:
    """Return whether the answer is structurally usable, not whether it is pretty.

    This compatibility API deliberately excludes bullet-count, response-length,
    and terminal-punctuation preferences. Those are presentation concerns and
    cannot overturn factual support or typed query coverage.
    """

    claims = _claim_lines(answer)
    if not claims:
        return False
    if literal:
        # Literal extraction preserves source wording, but fidelity does not
        # make an incomplete list introduction a complete answer.  Keep the
        # source unchanged and reject a clean PASS when the extract ends with
        # a continuation marker such as "ดังต่อไปนี้". A list introduction is
        # complete when its numbered items actually follow. Source-quality
        # handling below can still expose a degraded literal without repair.
        return all(
            len(_compact(claim)) >= 2
            and not _MALFORMED_BYTE_RE.search(claim)
            and not _DANGLING_START_RE.match(claim)
            and (
                not (_DANGLING_END_RE.search(claim) or _THAI_DANGLING_SUFFIX_RE.search(claim))
                or (
                    re.search(r"(?:เมื่อ|ได้แก่|ดังต่อไปนี้)\s*$", claim)
                    and index + 1 < len(claims)
                    and re.match(r"^\(?[0-9๐-๙]+[.)]\s*\S", claims[index + 1])
                )
            )
            and claim.count("(") == claim.count(")")
            and claim.count("[") == claim.count("]")
            for index, claim in enumerate(claims)
        )
    if structured_record:
        # Record syntax and source ownership have already been checked by
        # ``validate_rendered_records``. A short value such as "Alice" is a
        # complete field, not an incomplete prose sentence.
        return all(
            len(_compact(claim)) >= 2 and not _MALFORMED_BYTE_RE.search(claim)
            for claim in claims
        )
    for claim in claims:
        if not any(character.isalnum() for character in claim):
            return False
        if _MALFORMED_BYTE_RE.search(claim):
            return False
        if (
            _DANGLING_START_RE.match(claim)
            or _DANGLING_END_RE.search(claim)
            or _THAI_DANGLING_SUFFIX_RE.search(claim)
        ):
            return False
        if claim.count("(") != claim.count(")") or claim.count("[") != claim.count("]"):
            return False
    return True


def assess_query_satisfaction(
    query_text: str,
    answer: str,
    *,
    intent: QueryIntent | None,
    answer_spec: AnswerSpecification | None,
    grounded: bool,
    scope_covered: bool,
    answer_coherent: bool,
    literal: bool = False,
    semantic_scope_validated: bool = False,
    comparison_descriptive: bool = False,
) -> bool:
    # Presentation validity is evaluated independently. A malformed rendering
    # may be withheld or repaired, but it cannot make a grounded fact cease to
    # satisfy a typed query contract.
    if not grounded:
        return False
    if not query_text.strip():
        return scope_covered
    if literal:
        return scope_covered
    if intent in {QueryIntent.DOCUMENT_OUTLINE, QueryIntent.DOCUMENT_SUMMARY}:
        return scope_covered
    operation = (answer_spec.operation if answer_spec is not None else "extract").casefold()
    if semantic_scope_validated:
        # Canonical callers have already assigned supported claims to typed
        # slots/operands and computed required-slot/cardinality coverage.
        # Re-reading wording here would create a second query truth model.
        return scope_covered
    if operation in {"summarize", "explain", "analyze"}:
        if intent in {
            QueryIntent.DOCUMENT_OUTLINE,
            QueryIntent.DOCUMENT_SUMMARY,
            QueryIntent.SECTION_LOOKUP,
        }:
            return scope_covered
        return direct_answer_relevance_score(query_text, answer) >= 0.60
    if operation == "compare" or intent is QueryIntent.COMPARISON:
        return scope_covered and (
            comparison_descriptive
            or bool(_COMPARISON_RELATION_RE.search(answer))
        )
    if answer_spec is not None and answer_spec.record_type == "entity":
        # Entity-overview selection has already proven subject ownership and
        # source category coverage; the selected units need not repeat every
        # requested attribute verbatim in one line.
        return scope_covered
    if answer_spec is not None and answer_spec.answer_shape in {
        AnswerShape.RECORD,
        AnswerShape.RECORDS,
    }:
        return scope_covered

    focuses = extract_query_focus_phrases(query_text)
    if not focuses or direct_answer_relevance_score(query_text, answer) < 0.60:
        return False
    answer_key = _compact(answer)
    strongest_focus = max((_compact(item) for item in focuses), key=len)
    return len(answer_key) >= len(strongest_focus) + 2


def assess_answer_acceptance(
    *,
    query_text: str,
    answer: str,
    source_texts: Sequence[str],
    grounded: bool,
    citation_valid: bool,
    scope_covered: bool,
    intent: QueryIntent | None,
    answer_spec: AnswerSpecification | None,
    literal: bool = False,
    response_bounds_satisfied: bool = True,
    semantic_scope_validated: bool = False,
    comparison_descriptive: bool = False,
) -> AnswerAcceptance:
    operation = (answer_spec.operation if answer_spec is not None else "extract").casefold()
    source_assessment = assess_source_quality(source_texts)
    structured_record = bool(
        answer_spec is not None
        and answer_spec.answer_shape in {AnswerShape.RECORD, AnswerShape.RECORDS}
    )
    coherent = assess_answer_coherence(
        answer,
        operation=operation,
        literal=literal,
        structured_record=structured_record,
        comparison_descriptive=comparison_descriptive,
        answer_spec=answer_spec,
    )
    presentation_status = (
        AnswerPresentationStatus.MALFORMED
        if not coherent
        else AnswerPresentationStatus.REPAIRABLE
        if not response_bounds_satisfied
        else AnswerPresentationStatus.VALID
    )
    query_satisfied = assess_query_satisfaction(
        query_text,
        answer,
        intent=intent,
        answer_spec=answer_spec,
        grounded=grounded,
        scope_covered=scope_covered,
        answer_coherent=coherent,
        literal=literal,
        semantic_scope_validated=semantic_scope_validated,
        comparison_descriptive=comparison_descriptive,
    )

    failure_reason: str | None = None
    if not citation_valid:
        failure_reason = "citation_invalid"
    elif not grounded:
        failure_reason = "answer_not_grounded"
    elif not scope_covered:
        failure_reason = "scope_not_covered"
    elif not query_satisfied:
        failure_reason = "query_not_satisfied"
    elif presentation_status is AnswerPresentationStatus.MALFORMED:
        failure_reason = "answer_malformed"
    elif source_assessment.quality is SourceQuality.UNUSABLE:
        failure_reason = "source_quality_unusable"

    degraded_literal_fragment = bool(
        literal
        and source_assessment.quality is SourceQuality.DEGRADED
        and failure_reason in {"answer_malformed", "query_not_satisfied"}
    )
    if failure_reason is not None and not degraded_literal_fragment:
        status = AnswerAcceptanceStatus.FAIL
    elif source_assessment.quality is SourceQuality.DEGRADED:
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
        source_quality=source_assessment.quality,
        status=status,
        failure_reason=failure_reason,
        source_quality_score=source_assessment.score,
        source_quality_reasons=source_assessment.reasons,
        presentation_status=presentation_status,
        response_bounds_satisfied=response_bounds_satisfied,
    )


def failed_answer_acceptance(reason: str) -> AnswerAcceptance:
    """Build an explicit all-false result for no-answer/status paths."""

    return AnswerAcceptance(
        grounded=False,
        citation_valid=False,
        query_satisfied=False,
        scope_covered=False,
        answer_coherent=False,
        source_quality=SourceQuality.UNUSABLE,
        status=AnswerAcceptanceStatus.FAIL,
        failure_reason=reason,
        source_quality_score=1.0,
        source_quality_reasons=("no_accepted_answer",),
        presentation_status=AnswerPresentationStatus.NOT_APPLICABLE,
        response_bounds_satisfied=False,
    )
