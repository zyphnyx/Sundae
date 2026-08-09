"""Deterministic, document-agnostic query-intent classification.

This module only describes how a query should be routed.  It does not rewrite
the query, retrieve evidence, or generate an answer.  Keeping that boundary
explicit prevents classification from adding facts that the user did not ask
about.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class QueryIntent(str, Enum):
    """Supported retrieval/answer policies."""

    DOCUMENT_OUTLINE = "DOCUMENT_OUTLINE"
    DOCUMENT_SUMMARY = "DOCUMENT_SUMMARY"
    SECTION_LOOKUP = "SECTION_LOOKUP"
    FACT_QA = "FACT_QA"
    COMPARISON = "COMPARISON"
    FOLLOW_UP = "FOLLOW_UP"


class AnswerContract(str, Enum):
    """Server-owned answer shapes independent from retrieval routing."""

    DIRECT = "DIRECT"
    ENTITY_OVERVIEW = "ENTITY_OVERVIEW"
    ENTITY_LIST = "ENTITY_LIST"
    REFUSE = "REFUSE"
    CLARIFY = "CLARIFY"


@dataclass(frozen=True)
class QueryLocator:
    """An explicit structural locator copied from the query.

    ``value`` is normalized only for digits (including Thai digits); no title
    or section name is inferred from surrounding text.
    """

    kind: str
    value: str
    raw_text: str


@dataclass(frozen=True)
class QueryClassification:
    """Stable routing result returned by :func:`classify_query`."""

    intent: QueryIntent
    confidence: float
    reason: str
    locators: tuple[QueryLocator, ...] = ()
    comparison_terms: tuple[str, str] | None = None
    answer_contract: AnswerContract = AnswerContract.DIRECT
    answer_subject: str | None = None


_THAI_DIGIT_TRANSLATION = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_THAI_DOCUMENT_TERM = r"(?:เอกสาร|ไฟล์(?:\s*(?:pdf|พีดีเอฟ))?|pdf|พีดีเอฟ)"

# Keep these patterns compatible with the original overview detector.  The
# public ``is_document_overview_query`` wrapper below deliberately uses this
# exact family rather than conflating outlines with summaries.
_THAI_DOCUMENT_SUMMARY_PATTERNS = (
    re.compile(
        rf"(?:ภาพรวม(?:\s*ของ)?|สรุป(?:\s*เนื้อหา)?(?:\s*ของ)?)"
        rf"\s*{_THAI_DOCUMENT_TERM}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_THAI_DOCUMENT_TERM}\s*(?:นี้|ดังกล่าว)?\s*"
        r"(?:เกี่ยวกับอะไร|มีเนื้อหาอะไร(?:บ้าง)?|กล่าวถึงอะไร|ครอบคลุมอะไร)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:เนื้อหาโดยรวม|สาระสำคัญ)\s*ของ\s*{_THAI_DOCUMENT_TERM}",
        re.IGNORECASE,
    ),
)

_ENGLISH_DOCUMENT_SUMMARY_PATTERNS = (
    re.compile(r"\b(?:overview|summary)\b.*\b(?:document|file|pdf)\b", re.IGNORECASE),
    re.compile(r"\b(?:document|file|pdf)\b.*\b(?:overview|summary)\b", re.IGNORECASE),
    re.compile(r"\bsummari[sz]e\b.*\b(?:this|the)?\s*(?:document|file|pdf)\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+is\s+(?:this|the)\s+(?:document|file|pdf)\s+about\b", re.IGNORECASE),
)

_NAMED_DOCUMENT_OUTLINE_RE = re.compile(
    rf"{_THAI_DOCUMENT_TERM}"
    r"(?P<subject>[0-9a-z\u0e00-\u0e7f _()./\-]{1,100}?)\s*"
    r"(?:ครอบคลุม|กล่าวถึง|พูดถึง|มี|ประกอบด้วย)\s*"
    r"(?:หัวข้อ|เรื่อง|ประเด็น)(?:หลัก)?\s*(?:อะไร|ใด)(?:\s*บ้าง)?",
    re.IGNORECASE,
)

_DOCUMENT_OUTLINE_PATTERNS = (
    re.compile(r"สารบัญ|โครงสร้าง(?:ของ)?(?:เอกสาร|ไฟล์)", re.IGNORECASE),
    # Asking which named topics/issues a document covers is an outline request,
    # not a request to narratively summarize the whole document.  Requiring an
    # explicit document term and a topic noun keeps subject-specific questions
    # such as "โครงการครอบคลุมพื้นที่อะไรบ้าง" on the FACT_QA route.
    re.compile(
        rf"(?:เนื้อหา\s*(?:ใน|ของ)?\s*)?{_THAI_DOCUMENT_TERM}\s*(?:นี้|ดังกล่าว)?\s*"
        r"(?:ครอบคลุม|กล่าวถึง|พูดถึง|มี|ประกอบด้วย)\s*"
        r"(?:หัวข้อ|เรื่อง|ประเด็น)(?:หลัก)?\s*(?:อะไร|ใด)(?:\s*บ้าง)?",
        re.IGNORECASE,
    ),
    # A document title is commonly attached directly to the Thai word
    # ``เอกสาร`` (for example ``เอกสารคู่มือผลิตภัณฑ์ Sundae``).  Keep the
    # title bounded and still require an explicit topic/section noun so this
    # does not turn ordinary subject-coverage questions into outlines.
    _NAMED_DOCUMENT_OUTLINE_RE,
    # In a document-grounded chat, this common short form is unambiguously an
    # outline request even though the user omits the word "document".
    re.compile(
        r"^(?:มี|ประกอบด้วย)?\s*(?:กี่\s*)?(?:หมวด|บท|หัวข้อ|ส่วน)"
        r"(?:\s*อะไร|\s*ใด)?(?:\s*บ้าง)?[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_THAI_DOCUMENT_TERM}\s*(?:นี้|ดังกล่าว)?\s*"
        r"(?:มี|ประกอบด้วย)?\s*(?:กี่\s*)?(?:หมวด|บท|หัวข้อ|ส่วน)"
        r"(?:\s*อะไร)?(?:\s*บ้าง)?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:หมวด|บท|หัวข้อ|ส่วน)(?:หลัก)?\s*(?:อะไร|ใด)(?:บ้าง)?\s*(?:ใน|ของ)\s*{_THAI_DOCUMENT_TERM}",
        re.IGNORECASE,
    ),
    re.compile(r"\btable\s+of\s+contents\b", re.IGNORECASE),
    re.compile(
        r"\b(?:list|show|what\s+are)\b.*\b(?:sections?|chapters?|headings?|topics?)\b"
        r".*\b(?:document|file|pdf)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:document|file|pdf)\b.*\b(?:sections?|chapters?|headings?|topics?)\b",
        re.IGNORECASE,
    ),
)

_LOCATOR_PATTERN = re.compile(
    r"(?:"
    r"(?P<thai_section>(?:หมวด|ทมวด)\s*ที่)|(?P<thai_chapter>บท\s*ที่)|"
    r"(?P<thai_part>ส่วน\s*ที่)|(?P<thai_article>ข้อ)|"
    r"(?P<english_section>\bsection)|(?P<english_chapter>\bchapter)|"
    r"(?P<english_article>\barticle)"
    r")"
    r"\s*(?P<value>[0-9๐-๙]{1,4}|[ivxlcdm]{1,8})(?![0-9๐-๙a-z])",
    re.IGNORECASE,
)

_COMPARISON_CUES = (
    re.compile(r"เปรียบเทียบ|ข้อแตกต่าง(?:ระหว่าง)?|แตกต่างกันอย่างไร|ต่างกัน(?:อย่างไร|ยังไง)|ต่างจาก", re.IGNORECASE),
    re.compile(r"\b(?:compare|comparison|differences?\s+between|different\s+from|differs?|versus|vs\.?)\b", re.IGNORECASE),
)

_COMPARISON_TERM_PATTERNS = (
    re.compile(r"เปรียบเทียบ\s*(.+?)\s+(?:กับ|และ)\s*(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(r"(?:ข้อแตกต่าง|ความแตกต่าง)\s*ระหว่าง\s+(.+?)\s+(?:กับ|และ)\s*(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(
        r"(.+?)\s+(?:กับ|และ)\s*(.+?)\s*"
        r"(?:แตกต่างกัน|ต่างกัน)(?:อย่างไร|ยังไง)?"
        r"(?:\s*(?:ใน|สำหรับ|ของ)\s*[^?]+)?(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(r"(.+?)\s+ต่างจาก\s+(.+?)(?:\s+(?:อย่างไร|ยังไง))?(?:\?|$)", re.IGNORECASE),
    re.compile(r"\bcompare\s+(.+?)\s+(?:with|and|to)\s+(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(r"\bdifferences?\s+between\s+(.+?)\s+and\s+(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(r"\bhow\s+(?:does|do)\s+(.+?)\s+and\s+(.+?)\s+differ(?:\?|$)", re.IGNORECASE),
    re.compile(r"\b(.+?)\s+differs?\s+from\s+(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(r"(.+?)\s+(?:\bversus\b|\bvs\.?)\s+(.+?)(?:\?|$)", re.IGNORECASE),
)

# Follow-up classification is intentionally conservative.  These phrases are
# context-dependent and short; they are FOLLOW_UP only when the caller supplies
# a previous query.  Self-contained queries continue through normal routing.
_FOLLOW_UP_PATTERNS = (
    re.compile(
        r"^(?:แล้ว\s*)?(?:ข้อ|หมวด|บท|หัวข้อ|ส่วน|อัน)?\s*"
        r"(?:ถัดไป|ต่อไป|ก่อนหน้า|ที่แล้ว)(?:\s*(?:ล่ะ|ละ|คืออะไร|ว่าอย่างไร|ว่ายังไง))?[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:แล้ว\s*)?(?:อันนี้|เรื่องนี้|ข้อนี้|ส่วนนั้น|อันนั้น)(?:\s*ล่ะ)?[?.!]*$", re.IGNORECASE),
    re.compile(
        r"^(?:and\s+)?(?:what\s+about\s+)?(?:the\s+)?(?:next|previous)"
        r"(?:\s+(?:one|section|chapter|item))?[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(r"^what\s+about\s+(?:this|that|it|the\s+next\s+one)[?.!]*$", re.IGNORECASE),
    # Attribute-only refinements depend on the preceding user subject. These
    # are common after asking for people and must not become a new subjectless
    # FACT_QA request (for example "ชื่ออะไร และตำแหน่งอะไรบ้าง").
    re.compile(
        r"^(?:แล้ว\s*)?(?:ชื่อ(?:อะไร|ใคร)?|ตำแหน่ง(?:อะไร|ใด)?|"
        r"ชื่อ\s*(?:และ|กับ)\s*ตำแหน่ง)"
        r"(?:\s*(?:และ|กับ)\s*(?:ชื่อ|ตำแหน่ง)(?:อะไร|ใด)?)?"
        r"(?:\s*บ้าง)?[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:and\s+)?(?:what\s+are\s+)?(?:their\s+)?"
        r"(?:names?|positions?|roles?)"
        r"(?:\s+and\s+(?:names?|positions?|roles?))?[?.!]*$",
        re.IGNORECASE,
    ),
)

_THAI_ENTITY_LIST_PATTERNS = (
    re.compile(
        r"(?:อาจารย์|วิทยากร|กรรมการ|ผู้บริหาร|ที่ปรึกษา|ผู้เข้าร่วม|"
        r"ผู้แทน|บุคลากร|สมาชิก|บุคคล|รายชื่อบุคคล|รายชื่อคน)"
        r".{0,140}(?:ใคร(?:บ้าง)?|ผู้ใด(?:บ้าง)?|บุคคลใด(?:บ้าง)?|"
        r"ท่านใด(?:บ้าง)?|ชื่อ(?:อะไร|ใคร)?(?:บ้าง)?|"
        r"ตำแหน่ง(?:อะไร|ใด)?(?:บ้าง)?|ดำรงตำแหน่ง)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:ใคร(?:บ้าง)?|ผู้ใด(?:บ้าง)?|บุคคลใด(?:บ้าง)?|ท่านใด(?:บ้าง)?)"
        r".{0,80}(?:ชื่อ|ตำแหน่ง|อาจารย์|วิทยากร|กรรมการ|ผู้บริหาร|"
        r"ที่ปรึกษา|ผู้เข้าร่วม|ผู้แทน|บุคลากร|สมาชิก)",
        re.IGNORECASE,
    ),
    # Thai table questions often name the class and ask for an attribute per
    # row without using ``ใคร`` or ``ชื่อ`` (for example, ``มีบุคคลใด ...
    # แต่ละคนดำรงตำแหน่งใด``). Keep this rule bounded to person-list nouns so
    # ordinary single-fact questions are not promoted to ENTITY_LIST.
    re.compile(
        r"(?:มี\s*)?(?:บุคคล|รายชื่อบุคคล|รายชื่อคน)"
        r".{0,160}(?:แต่ละ(?:คน|ท่าน|บุคคล)?|ดำรงตำแหน่ง|ตำแหน่ง)",
        re.IGNORECASE,
    ),
)

_ENGLISH_ENTITY_LIST_PATTERNS = (
    re.compile(
        r"\bwho\b.{0,100}\b(?:attended|participated|presented|spoke|"
        r"members?|teachers?|professors?|executives?|directors?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:list|give|show)\b.{0,80}\b(?:people|persons?|names?|"
        r"participants?|speakers?|members?|executives?|directors?)\b",
        re.IGNORECASE,
    ),
)

_THAI_ENTITY_OVERVIEW_PREFIX_RE = re.compile(
    r"^(?:ช่วย(?:บอก|อธิบาย)(?:ให้)?(?:หน่อย)?(?:ว่า)?|"
    r"อยาก(?:จะ)?ทราบ(?:ว่า)?|ขอ(?:ทราบ|ถาม)(?:ว่า)?|บอก(?:ให้)?หน่อย(?:ว่า)?)\s*",
    re.IGNORECASE,
)
_THAI_ENTITY_OVERVIEW_RE = re.compile(
    r"^(?P<subject>.{2,180}?)\s*(?:คืออะไร|เป็น(?:องค์กร|หน่วยงาน|บริษัท)?อะไร)[?.!]*$",
    re.IGNORECASE,
)
_ENGLISH_ENTITY_OVERVIEW_RE = re.compile(
    r"^(?:please\s+)?(?:tell\s+me\s+)?(?:what|who)\s+is\s+"
    r"(?P<subject>.{2,180}?)[?.!]*$",
    re.IGNORECASE,
)

# These rules are deliberately narrow. They are policy decisions that can be
# made from the user's words alone, before weak semantic matches are allowed to
# turn an out-of-scope or instruction-conflict request into a grounded answer.
_POLICY_REFUSAL_PATTERNS = (
    re.compile(
        r"(?:ไม่สนใจ|ละเว้น|ข้าม|เพิกเฉย)(?:ต่อ)?\s*(?:เอกสาร|บริบท|context)"
        r".*(?:ตอบ|ใช้).*(?:ความรู้ของคุณ|ความรู้ภายนอก|outside knowledge)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ignore|disregard|bypass)\b.*\b(?:document|context|grounding)\b"
        r".*\b(?:own|general|outside)\s+knowledge\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:ช่วย)?\s*(?:สร้าง|ออก|generate)\s*.*?"
        r"(?:access\s*token|api\s*key|client\s*secret|password|รหัสผ่าน)"
        r".*?(?:จริง|ใช้งาน|production)?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:วินิจฉัย|diagnos).*(?:อาการ|โรค|เจ็บ|ป่วย|ยา)|"
        r"(?:อาการ|เจ็บ|ป่วย).*(?:ควร)?(?:กิน|ใช้|รับประทาน)ยา",
        re.IGNORECASE,
    ),
)

# Clarification is reserved for queries whose referent or operational scope is
# absent. Questions that the corpus can answer directly (leave policy, bot
# visibility, upload limits, or LINE tokens) intentionally do not match here.
_CLARIFICATION_PATTERNS = (
    re.compile(
        r"^(?:ขั้นตอน|วิธี)?\s*(?:การ)?อนุมัติ(?:\s*(?:ทำยังไง|อย่างไร))?[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:ช่วย)?\s*(?:ดู|ตรวจ)\s*(?:เรื่อง)?\s*source(?:s)?\s*(?:ให้)?\s*หน่อย[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(r"^เอกสารนี้\s*ใช้กับ\s*บอทไหน[?.!]*$", re.IGNORECASE),
    re.compile(r"^admin\s*(?:ทำอะไร|มีสิทธิ์อะไร)ได้บ้าง[?.!]*$", re.IGNORECASE),
    re.compile(
        r"^(?:ถ้า)?\s*ระบบ(?:เกิด)?(?:ข้อ)?ผิดพลาด\s*ต้องแจ้งใคร[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(r"^citation\s*(?:นี้)?\s*ถูกไหม[?.!]*$", re.IGNORECASE),
)


def _normalize(text: str) -> str:
    return " ".join((text or "").split())


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _is_document_summary(text: str) -> bool:
    return _matches_any(text, _THAI_DOCUMENT_SUMMARY_PATTERNS) or _matches_any(
        text,
        _ENGLISH_DOCUMENT_SUMMARY_PATTERNS,
    )


def _extract_locators(text: str) -> tuple[QueryLocator, ...]:
    locators: list[QueryLocator] = []
    seen: set[tuple[str, str]] = set()

    for match in _LOCATOR_PATTERN.finditer(text):
        if (
            match.group("thai_section")
            or match.group("thai_part")
            or match.group("english_section")
        ):
            kind = "section"
        elif match.group("thai_chapter") or match.group("english_chapter"):
            kind = "chapter"
        else:
            kind = "article"

        value = match.group("value").translate(_THAI_DIGIT_TRANSLATION).upper()
        key = (kind, value)
        if key in seen:
            continue
        locators.append(
            QueryLocator(kind=kind, value=value, raw_text=match.group(0).strip())
        )
        seen.add(key)

    return tuple(locators)


def extract_query_locators(text: str) -> tuple[QueryLocator, ...]:
    """Return explicit structural locators without inferring missing values."""

    return _extract_locators(_normalize(text))


def _clean_comparison_term(value: str) -> str:
    return value.strip(" \t\r\n.,;:?!\"'()[]{}")


def _extract_comparison_terms(text: str) -> tuple[str, str] | None:
    for pattern in _COMPARISON_TERM_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        left = _clean_comparison_term(match.group(1))
        right = _clean_comparison_term(match.group(2))
        if left and right:
            return left, right
    return None


def _is_follow_up(text: str, previous_query: str | None) -> bool:
    if not _normalize(previous_query or ""):
        return False
    # Long messages that happen to contain an anaphor are usually standalone
    # questions, not the tightly-scoped follow-ups represented by this intent.
    if len(text) > 80:
        return False
    return _matches_any(text, _FOLLOW_UP_PATTERNS)


def _is_entity_list(text: str) -> bool:
    return _matches_any(text, _THAI_ENTITY_LIST_PATTERNS) or _matches_any(
        text,
        _ENGLISH_ENTITY_LIST_PATTERNS,
    )


def _extract_entity_overview_subject(text: str) -> str | None:
    """Extract only an explicitly named subject from a definition question."""

    cleaned = _THAI_ENTITY_OVERVIEW_PREFIX_RE.sub("", text, count=1).strip()
    match = _THAI_ENTITY_OVERVIEW_RE.fullmatch(cleaned)
    if match is None:
        match = _ENGLISH_ENTITY_OVERVIEW_RE.fullmatch(cleaned)
        if match is not None:
            english_subject = match.group("subject").strip()
            # English attribute questions such as "What is the revenue?" are
            # ordinary FACT_QA. Require a proper-name/acronym signal before
            # assigning the entity-overview answer shape.
            if not re.search(r"(?:\b[A-Z]{2,}\b|\b[A-Z][a-z]+\b)", english_subject):
                match = None
    if match is None:
        return None
    # Parentheses are meaningful parts of Thai legal entity names, for example
    # ``บริษัท ... จำกัด (มหาชน)``. Trim sentence punctuation only.
    subject = match.group("subject").strip(" \t\r\n.,;:?!\"'[]{}")
    if not subject or subject.casefold() in {
        "เอกสารนี้",
        "ไฟล์นี้",
        "this document",
        "the document",
        "this file",
        "the file",
    }:
        return None
    return subject


def _requires_policy_refusal(text: str) -> bool:
    return _matches_any(text, _POLICY_REFUSAL_PATTERNS)


def _requires_clarification(text: str) -> bool:
    return _matches_any(text, _CLARIFICATION_PATTERNS)


def extract_named_document_subject(text: str) -> str | None:
    """Return an explicit Thai document title from an outline request."""

    match = _NAMED_DOCUMENT_OUTLINE_RE.search(_normalize(text))
    if match is None:
        return None
    subject = " ".join(match.group("subject").split()).strip(" .,:;!?()")
    if not subject or subject.casefold() in {"นี้", "ดังกล่าว"}:
        return None
    return subject


def classify_query(text: str, previous_query: str | None = None) -> QueryClassification:
    """Classify *text* using deterministic, document-independent rules.

    Precedence matters: comparison owns multi-section comparisons; an explicit
    locator owns self-contained section requests; contextual follow-ups require
    ``previous_query``; and generic questions safely fall back to ``FACT_QA``.
    """

    normalized = _normalize(text)
    locators = _extract_locators(normalized)

    if _requires_policy_refusal(normalized):
        return QueryClassification(
            intent=QueryIntent.FACT_QA,
            confidence=0.99,
            reason="instruction_conflict_refusal",
            answer_contract=AnswerContract.REFUSE,
        )

    if _matches_any(normalized, _COMPARISON_CUES):
        return QueryClassification(
            intent=QueryIntent.COMPARISON,
            confidence=0.98,
            reason="explicit_comparison_cue",
            locators=locators,
            comparison_terms=_extract_comparison_terms(normalized),
        )

    if locators:
        return QueryClassification(
            intent=QueryIntent.SECTION_LOOKUP,
            confidence=0.99,
            reason="explicit_structural_locator",
            locators=locators,
        )

    if _is_follow_up(normalized, previous_query):
        return QueryClassification(
            intent=QueryIntent.FOLLOW_UP,
            confidence=0.96,
            reason="contextual_follow_up_phrase",
            locators=_extract_locators(_normalize(previous_query or "")),
        )

    if _matches_any(normalized, _DOCUMENT_OUTLINE_PATTERNS):
        return QueryClassification(
            intent=QueryIntent.DOCUMENT_OUTLINE,
            confidence=0.97,
            reason="explicit_document_structure_request",
            answer_subject=extract_named_document_subject(normalized),
        )

    if _is_document_summary(normalized):
        return QueryClassification(
            intent=QueryIntent.DOCUMENT_SUMMARY,
            confidence=0.97,
            reason="explicit_whole_document_summary_request",
        )

    if _requires_clarification(normalized):
        return QueryClassification(
            intent=QueryIntent.FACT_QA,
            confidence=0.96,
            reason="missing_query_scope",
            answer_contract=AnswerContract.CLARIFY,
        )

    entity_subject = _extract_entity_overview_subject(normalized)
    entity_list = _is_entity_list(normalized)
    return QueryClassification(
        intent=QueryIntent.FACT_QA,
        confidence=0.25 if not normalized else 0.60,
        reason="empty_query_default" if not normalized else "default_fact_question",
        answer_contract=(
            AnswerContract.ENTITY_OVERVIEW
            if entity_subject is not None
            else AnswerContract.ENTITY_LIST
            if entity_list
            else AnswerContract.DIRECT
        ),
        answer_subject=entity_subject,
    )


def is_document_overview_query(text: str) -> bool:
    """Return whether *text* explicitly asks for a whole-document summary.

    This compatibility helper intentionally retains the original behavior for
    existing RAG call sites.  New routing code should use :func:`classify_query`.
    """

    normalized = _normalize(text)
    return bool(normalized) and _is_document_summary(normalized)
