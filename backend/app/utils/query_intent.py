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

from app.utils.document_structure import extract_explicit_locator_mentions
from app.utils.text_normalization import normalize_known_ocr_artifacts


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


class ComparisonRelation(str, Enum):
    """Relationship requested between comparison operands."""

    DIFFERENCE = "difference"
    SIMILARITY = "similarity"
    PROS_CONS = "pros_cons"
    WHICH_IS_MORE = "which_is_more"
    WHICH_IS_LESS = "which_is_less"
    GENERAL = "general"


class ComparisonPlanStatus(str, Enum):
    """Validation state for a comparison operand plan."""

    VALID = "valid"
    MISSING_OPERANDS = "missing_operands"
    UNSUPPORTED_OPERAND_COUNT = "unsupported_operand_count"
    DUPLICATE_OPERANDS = "duplicate_operands"


@dataclass(frozen=True)
class ComparisonOperand:
    """One user-named side of a comparison and its safe retrieval query."""

    position: int
    text: str
    retrieval_query: str
    required: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "position": self.position,
            "text": self.text,
            "retrieval_query": self.retrieval_query,
            "required": self.required,
        }


@dataclass(frozen=True)
class ComparisonPlan:
    """Typed, fail-closed comparison operands carried through retrieval."""

    relation: ComparisonRelation = ComparisonRelation.GENERAL
    operands: tuple[ComparisonOperand, ...] = ()
    status: ComparisonPlanStatus = ComparisonPlanStatus.MISSING_OPERANDS
    reason: str = ""
    requested_properties: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        # Keep comparison acquisition bounded. The renderer and evidence
        # trace can preserve three independent operands without inventing a
        # fourth-side schema; larger lists remain explicitly unsupported.
        return (
            self.status is ComparisonPlanStatus.VALID
            and 2 <= len(self.operands) <= 3
            and all(operand.text and operand.retrieval_query for operand in self.operands)
        )

    @property
    def terms(self) -> tuple[str, ...]:
        return tuple(operand.retrieval_query for operand in self.operands)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "reason": self.reason or None,
            "relation": self.relation.value,
            "operand_count": len(self.operands),
            "required_operand_count": sum(operand.required for operand in self.operands),
            "requested_properties": list(self.requested_properties),
            "operands": [operand.to_dict() for operand in self.operands],
        }

    @classmethod
    def from_terms(
        cls,
        terms: tuple[str, ...] | list[str] | None,
        *,
        relation: ComparisonRelation = ComparisonRelation.GENERAL,
        requested_properties: tuple[str, ...] | list[str] = (),
    ) -> "ComparisonPlan":
        normalized = tuple(
            str(term).strip(" \t\r\n.,;:?!\"'()[]{}")
            for term in (terms or ())
            if str(term).strip(" \t\r\n.,;:?!\"'()[]{}")
        )
        operands = tuple(
            ComparisonOperand(
                position=index,
                text=term,
                retrieval_query=term,
            )
            for index, term in enumerate(normalized)
        )
        if len(operands) < 2:
            return cls(
                relation=relation,
                operands=operands,
                status=ComparisonPlanStatus.MISSING_OPERANDS,
                reason="fewer_than_two_operands",
                requested_properties=tuple(requested_properties),
            )
        if len(operands) > 3:
            return cls(
                relation=relation,
                operands=operands,
                status=ComparisonPlanStatus.UNSUPPORTED_OPERAND_COUNT,
                reason="comparison_operand_limit_exceeded",
                requested_properties=tuple(requested_properties),
            )
        if len({operand.retrieval_query.casefold() for operand in operands}) != len(operands):
            return cls(
                relation=relation,
                operands=operands,
                status=ComparisonPlanStatus.DUPLICATE_OPERANDS,
                reason="operands_are_identical",
                requested_properties=tuple(requested_properties),
            )
        return cls(
            relation=relation,
            operands=operands,
            status=ComparisonPlanStatus.VALID,
            reason="bounded_operands_resolved",
            requested_properties=tuple(requested_properties),
        )


@dataclass(frozen=True)
class QueryClassification:
    """Stable routing result returned by :func:`classify_query`."""

    intent: QueryIntent
    confidence: float
    reason: str
    locators: tuple[QueryLocator, ...] = ()
    comparison_terms: tuple[str, ...] | None = None
    comparison_plan: ComparisonPlan | None = None
    answer_contract: AnswerContract = AnswerContract.DIRECT
    answer_subject: str | None = None


_THAI_DOCUMENT_TERM = r"(?:เอกสาร|ไฟล์(?:\s*(?:pdf|พีดีเอฟ))?|pdf|พีดีเอฟ)"

# Keep these patterns compatible with the original overview detector.  The
# public ``is_document_overview_query`` wrapper below deliberately uses this
# exact family rather than conflating outlines with summaries.
_THAI_DOCUMENT_SUMMARY_PATTERNS = (
    re.compile(
        rf"(?:ช่วย|ขอ|รบกวน)?\s*(?:ภาพรวม|สรุป|ย่อความ)"
        r"(?:\s*(?:เนื้อหา|ประเด็น|หัวข้อ|ข้อมูล|สาระสำคัญ|ทั้งหมด|ทุกหัวข้อ|ทุกหมวด|ทุกส่วน|ครบถ้วน))*(?:\s*(?:ของ|ใน))?"
        rf"\s*{_THAI_DOCUMENT_TERM}"
        r"(?:\s*(?:ให้หน่อย|ให้ที|ที|หน่อย|ด้วย))?\s*(?:ครับ|ค่ะ|นะ|นะคะ)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:ช่วย|ขอ|รบกวน)?\s*(?:สรุป|ภาพรวม|ย่อความ)\s*(?:เนื้อหา|ประเด็น|ข้อมูล|สาระสำคัญ|เอกสาร|ไฟล์)?"
        r"\s*(?:ทั้งหมด|ทุกหัวข้อ|ทุกส่วน|ทุกหมวด|สาระสำคัญ)?"
        r"(?:\s*(?:ให้หน่อย|ให้ที|ที|หน่อย|ด้วย))?\s*(?:ครับ|ค่ะ|นะ|นะคะ)?[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_THAI_DOCUMENT_TERM}\s*(?:นี้|ดังกล่าว)?\s*"
        r"(?:เกี่ยวกับอะไร|มีเนื้อหาอะไร(?:บ้าง)?|กล่าวถึงอะไร|ครอบคลุมอะไร|มีอะไรบ้าง)",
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
    re.compile(
        r"^(?:summarize\s+(?:all|everything|it)|complete\s+summary|full\s+summary|summarize|summary)[?.!]*$",
        re.IGNORECASE,
    ),
)

_FULL_DOCUMENT_SUMMARY_PATTERNS = (
    re.compile(
        r"ทั้งหมด|ทุกหัวข้อ|สรุปทั้งหมด|ทุกหมวด|ทุกบท|ทุกส่วน|ครบถ้วน|ครบทุกหัวข้อ|ครบทุกส่วน|ครบทุกประเด็น",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:all(?:\s+(?:sections?|topics?|chapters?|parts?|content))?|"
        r"every\s+(?:section|topic|chapter|part)|"
        r"complete\s+summary|full\s+summary|entire\s+document|whole\s+document|"
        r"summarize\s+all|summarize\s+everything|all\s+sections|all\s+topics)\b",
        re.IGNORECASE,
    ),
)

_NAMED_DOCUMENT_OUTLINE_RE = re.compile(
    rf"{_THAI_DOCUMENT_TERM}"
    r"(?P<subject>[0-9a-z\u0e00-\u0e7f _()./\-]{1,100}?)\s*"
    r"(?:ครอบคลุม|กล่าวถึง|พูดถึง|มี|ประกอบด้วย)\s*"
    r"(?:หัวข้อ|เรื่อง|ประเด็น)(?:หลัก)?\s*(?:อะไร|ใด)(?:\s*บ้าง)?",
    re.IGNORECASE,
)

_DOCUMENT_OUTLINE_PATTERNS = (
    re.compile(
        r"^(?:what|which)\s+(?:major\s+)?topics\s+"
        r"(?:does\s+(?:this|that|the)\s+(?:document|file|pdf)\s+cover|"
        r"are\s+covered\s+in\s+(?:this|that|the)\s+(?:document|file|pdf))[?.!]*$",
        re.IGNORECASE,
    ),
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

_COMPARISON_CUES = (
    re.compile(
        r"เปรียบเทียบ|ข้อแตกต่าง(?:ระหว่าง)?|ความแตกต่าง(?:ระหว่าง)?|"
        r"แตกต่างกัน(?:อย่างไร|ยังไง|ตรงไหน)?|"
        r"ต่างกัน(?:อย่างไร|ยังไง|ตรงไหน)?|แตกต่างจาก|ต่างจาก|เทียบกับ|"
        r"ข้อดีข้อเสีย|เหมือน(?:กัน)?|คล้าย(?:กัน)?|อันไหน(?:ดีกว่า|มากกว่า|น้อยกว่า)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:compare(?:d|s|ing)?|comparison|differences?\s+between|"
        r"different\s+from|differs?|versus|vs\.?|similar(?:ities)?|"
        r"pros?\s+and\s+cons?|which\s+is\s+(?:better|worse|more|less))\b",
        re.IGNORECASE,
    ),
)

_STRUCTURAL_SCOPE_CUES = (
    re.compile(
        r"(?:หา|ค้นหา|ระบุ|แสดง|ดู)\s*(?:heading|หัวข้อ|หมวด|บท|ส่วน|หน้า|คอลัมน์)"
        r"|(?:หน้า(?!ที่)|คอลัมน์|หัวข้อ|heading)\s*(?:ใด|ไหน|ที่|ของ)"
        r"|(?:หมวด|บท|ส่วน)\s*(?:ใด|ไหน)\s*(?:ที่|ซึ่ง)?\s*ระบุ",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:which|what|find|locate|identify|show)\b\s+(?:the\s+)?"
        r"(?:section|chapter|heading|page|column)\b"
        r"|\b(?:section|chapter|heading|page|column)\b.{0,80}\b"
        r"(?:contains?|states?|lists?|has|for)\b",
        re.IGNORECASE,
    ),
)

_COMPARISON_TERM_PATTERNS = (
    re.compile(r"เปรียบเทียบ\s*(.+?)\s*(?:กับ|และ)\s*(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(r"(?:ข้อแตกต่าง|ความแตกต่าง)\s*ระหว่าง\s*(.+?)\s*(?:กับ|และ)\s*(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(
        r"ระหว่าง\s*(.+?)\s*(?:กับ|และ)\s*(.+?)\s*"
        r"(?:เหมือน(?:กัน)?|คล้าย(?:กัน)?|(?:มี\s*)?ข้อดี\s*ข้อเสีย|"
        r"อันไหน(?:จะ)?(?:ดีกว่า|แย่กว่า|มากกว่า|น้อยกว่า))"
        r"(?:\s*(?:อย่างไร|ยังไง|อะไร(?:บ้าง)?))?(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"ระหว่าง\s*(.+?)\s*(?:กับ|และ)\s*(.+?)\s*"
        r"(?:แตกต่างกัน|ต่างกัน)(?:ตรงไหน|อย่างไร|ยังไง)?"
        r"(?:\s*(?:ใน|สำหรับ|ของ)\s*[^?]+)?(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(.+?)\s*(?:กับ|และ)\s*(.+?)\s*"
        r"(?:แตกต่างกัน|ต่างกัน)(?:ตรงไหน|อย่างไร|ยังไง)?"
        r"(?:\s*(?:ใน|สำหรับ|ของ)\s*[^?]+)?(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(.+?)\s*(?:แตกต่างจาก|ต่างจาก)\s*(.+?)"
        r"(?:\s*(?:เป็นอย่างไร|อย่างไร|ยังไง))?(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(.+?)\s*เทียบกับ\s*(.+?)"
        r"(?:\s*(?:เป็นอย่างไร|อย่างไร|ยังไง))?(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(.+?)\s*(?:กับ|และ)\s*(.+?)\s*"
        r"(?:เหมือน(?:กัน)?|คล้าย(?:กัน)?|(?:มี\s*)?ข้อดี\s*ข้อเสีย|"
        r"อันไหน(?:จะ)?(?:ดีกว่า|แย่กว่า|มากกว่า|น้อยกว่า))"
        r"(?:\s*(?:อย่างไร|ยังไง|อะไร(?:บ้าง)?))?(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcompare\s+(.+?)\s+(?:with|and|to)\s+(.+?)\s*"
        r"(?:[:,-]\s*)?(?:pros?\s+and\s+cons?|similar(?:ities)?|"
        r"which\s+is\s+(?:better|worse|more|less))(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(r"\bcompare\s+(.+?)\s+(?:with|and|to)\s+(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(r"\bdifferences?\s+between\s+(.+?)\s+and\s+(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(
        r"\bhow\s+(?:does|do)\s+(.+?)\s+differ\s+from\s+(.+?)(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(r"\bhow\s+(?:does|do)\s+(.+?)\s+and\s+(.+?)\s+differ(?:\?|$)", re.IGNORECASE),
    re.compile(r"\b(.+?)\s+differs?\s+from\s+(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(
        r"\b(.+?)\s+and\s+(.+?)\s+are\s+different(?:\s+from\s+each\s+other)?(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(.+?)\s+and\s+(.+?)\s+are\s+similar(?:\s+to\s+each\s+other)?(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhich\s+is\s+(?:better|worse|more|less)\s*[,\-:]?\s*"
        r"(.+?)\s+or\s+(.+?)(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(r"(.+?)\s+(?:\bversus\b|\bvs\.?)\s+(.+?)(?:\?|$)", re.IGNORECASE),
)

_COMPARISON_IDENTIFIER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z]{2,10}[-./ ]?\d{2,8})(?![A-Za-z0-9])"
)
_COMPARISON_LIST_TRIGGER_RE = re.compile(
    r"(?:\bcompare\b|\bbetween\b|\bwhat\s+differs?\s+between\b|เปรียบเทียบ)",
    re.IGNORECASE,
)
_COMPARISON_LIST_STOP_RE = re.compile(
    r"\s*(?:[:,]\s*(?:pros?|cons?|similar|differences?|which)\b|"
    r"\s+by\s+|\s+including\s+|\s+with\s+respect\s+to\s+|"
    r"\s+without\s+|\s+excluding\s+|\s+โดยไม่รวม\s+|\s+ตาม\s+)",
    re.IGNORECASE,
)
_COMPARISON_ATTRIBUTE_TAIL_RE = re.compile(
    r"\s+and\s+(?P<attribute_tail>"
    r"(?:the\s+|each\s+|their\s+|its\s+)?"
    r"(?:[a-z]+\s+){0,2}(?:channel|channels|quota|status|dates?|fields?))\b.*$",
    re.IGNORECASE,
)
_COMPARISON_RELATION_TAIL_RE = re.compile(
    r"\s+(?:(?:แตก)?ต่างกัน(?:อย่างไร|ยังไง|ตรงไหน)?|"
    r"เหมือนกัน(?:อย่างไร|ยังไง)?|เป็นอย่างไร|"
    r"มีข้อดีข้อเสีย(?:อะไรบ้าง)?)\s*$",
    re.IGNORECASE,
)
_COMPARISON_PROPERTY_MARKER_RE = re.compile(
    r"(?:\b(?:including|by|with\s+respect\s+to|focusing\s+on)\b|"
    r"รวมถึง|ตาม(?:ด้าน|หัวข้อ)?)\s+(?P<properties>[^?;]+)",
    re.IGNORECASE,
)
_COMPARISON_PROPERTY_STOP_RE = re.compile(
    r"\s+(?:\b(?:without|excluding|except)\b|โดยไม่รวม|ไม่รวม)\s+",
    re.IGNORECASE,
)
_COMPARISON_IDENTIFIER_PROPERTY_RE = re.compile(
    r"^(?:compare|เปรียบเทียบ)\s+(?P<property>.+?)\s*(?:of|ของ)\s+"
    r"(?=[A-Za-z]{2,10}[-./ ]?\d{2,8})",
    re.IGNORECASE,
)
_COMPARISON_COLLECTION_DESCRIPTOR_RE = re.compile(
    r"^(?:(?:staff|archive)\s+)?(?:records?|rows?|pages?|items?|entries?|"
    r"polic(?:y|ies)|revisions?|versions?|รายการ|ระเบียน|แถว|หน้า)$",
    re.IGNORECASE,
)

# Follow-up classification is intentionally conservative.  These phrases are
# context-dependent and short; they are FOLLOW_UP only when the caller supplies
# a previous query.  Self-contained queries continue through normal routing.
_FOLLOW_UP_PATTERNS = (
    re.compile(
        r"^(?:แล้ว\s*)?(?:ข้อ|หมวด|บท|หัวข้อ|ส่วน|อัน)?\s*"
        r"(?:ถัดไป|ต่อไป|ก่อนหน้า|ที่แล้ว)(?:\s*(?:ล่ะ|ละ|คืออะไร|ว่าอย่างไร|ว่ายังไง))?"
        r"(?:\s*(?:ขอ|เอา)?\s*(?:(?:ข้อความ(?:ครบ|ทั้งหมด)?|คัดข้อความ(?:ครบ)?)(?:\s*เหมือนเดิม)?|เหมือนเดิม))?[?.!]*$",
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
    r"^(?P<subject>.{2,180}?)\s*(?:คืออะไร|เป็น(?:องค์กร|หน่วยงาน|บริษัท)?อะไร)"
    r"(?:\s*ใช้ทำอะไร)?[?.!]*$",
    re.IGNORECASE,
)
_THAI_ATTRIBUTE_PREAMBLE_RE = re.compile(
    r"^(?:วัตถุประสงค์|เป้าหมาย|บทบาท|หน้าที่|ประโยชน์|นิยาม|ความหมาย|ข้อกำหนด|เงื่อนไข|หลักการ|ผลประโยชน์|รายได้|กำไร|ยอดขาย|นโยบาย|ผลการดำเนินงาน|ขอบเขต|ขั้นตอน|วิธีการ)(?:หลัก|สำคัญ)?(?:ของ|แห่ง|ใน)",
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
    return " ".join(normalize_known_ocr_artifacts(text or "").split())


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _is_document_summary(text: str) -> bool:
    return _matches_any(text, _THAI_DOCUMENT_SUMMARY_PATTERNS) or _matches_any(
        text,
        _ENGLISH_DOCUMENT_SUMMARY_PATTERNS,
    )


def is_full_document_summary(text: str) -> bool:
    """Detect whether a query explicitly requests complete whole-document coverage."""
    return _matches_any(text, _FULL_DOCUMENT_SUMMARY_PATTERNS)


def _extract_locators(text: str) -> tuple[QueryLocator, ...]:
    return tuple(
        QueryLocator(
            kind=mention.kind or "",
            value=mention.ordinal or "",
            raw_text=mention.raw_text,
        )
        for mention in extract_explicit_locator_mentions(text)
    )


def extract_query_locators(text: str) -> tuple[QueryLocator, ...]:
    """Return explicit structural locators without inferring missing values."""

    return _extract_locators(_normalize(text))


def _clean_comparison_term(value: str) -> str:
    cleaned = value.strip(" \t\r\n.,;:?!\"'()[]{}")
    # Source containers qualify an operand but are not part of its identity.
    cleaned = re.sub(
        r"\s+(?:in|within|from|under|according\s+to|per|of)\s+"
        r"(?:the\s+)?[^?;,]*(?:table|matrix|register|registry|document|"
        r"standard|notice|handbook|policy|database|sheet)[^?;,]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s+(?:ใน|จาก|ภายใต้|ตาม)\s*"
        r"(?:ตาราง|ทะเบียน|เอกสาร|มาตรฐาน|ประกาศ|คู่มือ|ฐานข้อมูล|แบบฟอร์ม)"
        r"[^?;,]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" \t\r\n.,;:?!\"'()[]{}")


def _comparison_relation(text: str) -> ComparisonRelation:
    """Extract only the relationship explicitly requested by the user."""

    normalized = text.casefold()
    if re.search(r"ข้อดี\s*ข้อเสีย|pros?\s+and\s+cons?", normalized, re.IGNORECASE):
        return ComparisonRelation.PROS_CONS
    if re.search(
        r"อันไหน(?:จะ)?(?:ดี|มากกว่า|สูงกว่า)|\bwhich\s+is\s+(?:better|more|higher|greater)\b|"
        r"\b(?:more|higher|greater)\s+(?:than|important)\b",
        normalized,
        re.IGNORECASE,
    ):
        return ComparisonRelation.WHICH_IS_MORE
    if re.search(
        r"อันไหน(?:จะ)?(?:แย่กว่า|น้อยกว่า|ต่ำกว่า)|\bwhich\s+is\s+(?:worse|less|lower)\b|"
        r"\b(?:less|lower)\s+(?:than|important)\b",
        normalized,
        re.IGNORECASE,
    ):
        return ComparisonRelation.WHICH_IS_LESS
    if re.search(
        r"เหมือน(?:กัน)?|คล้าย(?:กัน)?|similar(?:ities)?|same\s+as|alike",
        normalized,
        re.IGNORECASE,
    ):
        return ComparisonRelation.SIMILARITY
    if re.search(
        r"แตกต่าง|ต่างกัน|ต่างจาก|ข้อแตกต่าง|ความแตกต่าง|"
        r"difference|different|differ",
        normalized,
        re.IGNORECASE,
    ):
        return ComparisonRelation.DIFFERENCE
    return ComparisonRelation.GENERAL


def _comparison_pair(text: str) -> tuple[str, str] | None:
    for pattern in _COMPARISON_TERM_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        left = _clean_comparison_term(match.group(1))
        right = _clean_comparison_term(match.group(2))
        if left and right:
            return left, right
    return None


def _comparison_list_operands(text: str) -> tuple[str, ...] | None:
    """Extract a bounded explicit list without dropping a named operand."""

    identifier_matches = tuple(
        dict.fromkeys(
            match.group(0).strip(" .,:;?!")
            for match in _COMPARISON_IDENTIFIER_RE.finditer(text)
        )
    )
    if len(identifier_matches) >= 2:
        return identifier_matches

    trigger = _COMPARISON_LIST_TRIGGER_RE.search(text)
    if trigger is None:
        return None
    body = text[trigger.end() :].strip(" \t\r\n?.!")
    body = _COMPARISON_LIST_STOP_RE.split(body, maxsplit=1)[0]
    body = _COMPARISON_ATTRIBUTE_TAIL_RE.sub("", body).strip(" \t,;")
    body = _COMPARISON_RELATION_TAIL_RE.sub("", body).strip(" \t,;")
    body = _clean_comparison_term(body)
    if not body:
        return None

    property_for_operands = re.fullmatch(
        r"(?P<descriptor>.+?)\s+(?:for|of)\s+(?P<operands>[^?;,]+)",
        body,
        flags=re.IGNORECASE,
    )
    if property_for_operands is not None:
        descriptor = re.sub(
            r"^(?:the|each|their|its)\s+",
            "",
            property_for_operands.group("descriptor").strip(),
            flags=re.IGNORECASE,
        ).strip()
        operand_text = property_for_operands.group("operands")
        operand_values = [
            _clean_comparison_term(item).strip()
            for item in re.split(
                r"\s*(?:,|;|\band\b|และ|กับ)\s*",
                operand_text,
                flags=re.IGNORECASE,
            )
            if item.strip()
        ]
        segments = [
            f"{value} {descriptor}".strip()
            for value in operand_values
        ]
    else:
        segments = [
            _clean_comparison_term(item).strip()
            for item in re.split(
                r"\s*(?:,|;|\band\b|และ|กับ)\s*",
                body,
                flags=re.IGNORECASE,
            )
        ]
    segments = [
        re.sub(r"^(?:the|a|an)\s+", "", item, flags=re.IGNORECASE).strip()
        for item in segments
        if item
    ]
    if len(segments) < 2:
        return None
    if len(segments) == 2:
        left_tokens = segments[0].split()
        right_tokens = segments[1].split()
        # In ``North and South staff records`` and similar forms, the right
        # operand carries a shared descriptor. Bind that descriptor to the
        # left operand as well, while leaving already repeated suffixes alone.
        if len(left_tokens) == 1 and len(right_tokens) > 1:
            segments[0] = f"{segments[0]} {' '.join(right_tokens[1:])}".strip()
        elif len(left_tokens) < len(right_tokens):
            shared_suffix: list[str] = []
            for left, right in zip(reversed(left_tokens), reversed(right_tokens)):
                if left.casefold() != right.casefold():
                    break
                shared_suffix.insert(0, right)
            if not shared_suffix:
                shared_suffix = right_tokens[1:]
            if shared_suffix:
                segments[0] = f"{segments[0]} {' '.join(shared_suffix)}".strip()
    return tuple(segments)


def _clean_comparison_property(value: str) -> str:
    cleaned = re.sub(
        r"^(?:the|each|their|its|both|ด้าน|หัวข้อ)\s+",
        "",
        _clean_comparison_term(value),
        flags=re.IGNORECASE,
    ).strip()
    if _COMPARISON_COLLECTION_DESCRIPTOR_RE.fullmatch(cleaned):
        return ""
    return cleaned


def _extract_comparison_properties(text: str) -> tuple[str, ...]:
    """Keep only dimensions explicitly present in the comparison request."""

    properties: list[str] = []
    identifier_property = _COMPARISON_IDENTIFIER_PROPERTY_RE.search(text)
    if identifier_property is not None:
        value = _clean_comparison_property(identifier_property.group("property"))
        if value:
            properties.append(value)

    marker = _COMPARISON_PROPERTY_MARKER_RE.search(text)
    if marker is not None:
        tail = _COMPARISON_PROPERTY_STOP_RE.split(
            marker.group("properties"),
            maxsplit=1,
        )[0]
        for item in re.split(r"\s*(?:,|;|\band\b|และ)\s*", tail, flags=re.IGNORECASE):
            value = _clean_comparison_property(item)
            if value:
                properties.append(value)

    # The trailing-attribute matcher is a fallback for requests without an
    # explicit property marker. Running both can reinterpret the final named
    # operand as a property (for example, ``A, B, and C including status``).
    if marker is None:
        attribute_tail = _COMPARISON_ATTRIBUTE_TAIL_RE.search(text)
        if attribute_tail is not None:
            value = _clean_comparison_property(attribute_tail.group("attribute_tail"))
            if value:
                properties.append(value)

    return tuple(
        {
            value.casefold(): value
            for value in properties
            if value
        }.values()
    )


def _strip_comparison_property_tail(value: str) -> str:
    marker = _COMPARISON_PROPERTY_MARKER_RE.search(value)
    if marker is not None:
        value = value[:marker.start()]
    value = _COMPARISON_ATTRIBUTE_TAIL_RE.sub("", value)
    return _clean_comparison_term(value)


def _normalize_comparison_operands(
    values: tuple[str, ...],
) -> tuple[tuple[str, ...], str | None]:
    """Separate shared entity descriptors from independent side labels.

    A two-word-or-longer common suffix such as ``service target`` is a
    requested dimension, not part of both entity identities.  A one-word
    suffix remains attached (``Alpha process``) to preserve established
    specific operand behavior.
    """

    cleaned = tuple(
        re.sub(
            r"^(?:the|a|an)\s+",
            "",
            _strip_comparison_property_tail(value),
            flags=re.IGNORECASE,
        ).strip()
        for value in values
    )
    if len(cleaned) < 2 or any(not value for value in cleaned):
        return cleaned, None
    tokenized = [value.split() for value in cleaned]
    suffix: list[str] = []
    for candidate_tokens in zip(*(reversed(tokens) for tokens in tokenized)):
        if len({token.casefold() for token in candidate_tokens}) != 1:
            break
        suffix.insert(0, candidate_tokens[0])
    descriptor = " ".join(suffix)
    collection_descriptor = bool(
        descriptor
        and _COMPARISON_COLLECTION_DESCRIPTOR_RE.fullmatch(descriptor)
    )
    if (
        (len(suffix) < 2 and not collection_descriptor)
        or any(len(tokens) <= len(suffix) for tokens in tokenized)
    ):
        return cleaned, None
    entities = tuple(
        " ".join(tokens[:-len(suffix)]).strip()
        for tokens in tokenized
    )
    property_name = (
        None
        if collection_descriptor
        else descriptor
    )
    return entities, property_name


def _contains_additional_operand_marker(value: str) -> bool:
    """Reject a binary match that still contains a third list item."""

    return bool(
        re.search(
            r"[,;、]|กับ|และ|\b(?:and|or|with)\b",
            value,
            re.IGNORECASE,
        )
    )


def _build_comparison_plan(text: str) -> ComparisonPlan:
    relation = _comparison_relation(text)
    requested_properties = list(_extract_comparison_properties(text))
    if re.match(r"^เทียบกับ", text, re.IGNORECASE):
        return ComparisonPlan(
            relation=relation,
            status=ComparisonPlanStatus.MISSING_OPERANDS,
            reason="comparison_prefix_has_no_left_operand",
        )
    listed = _comparison_list_operands(text)
    if listed is not None and len(listed) >= 2:
        normalized_terms, common_property = _normalize_comparison_operands(
            tuple(listed)
        )
        if common_property:
            requested_properties.insert(0, common_property)
        if (
            {item.casefold() for item in normalized_terms}
            <= {"old", "older", "previous", "current", "new", "newer", "latest"}
            and re.search(r"\b(?:polic(?:y|ies)|revisions?|versions?)\b", text, re.IGNORECASE)
        ):
            # ``old/current archive policies`` names two temporally ordered
            # source records.  The policy noun is their collection identity,
            # while the comparison still requests each record's substantive
            # description in addition to explicitly named dimensions.
            requested_properties.insert(0, "operand_description")
        return ComparisonPlan.from_terms(
            normalized_terms,
            relation=relation,
            requested_properties=tuple(dict.fromkeys(requested_properties)),
        )

    pair = _comparison_pair(text)
    if pair is None:
        return ComparisonPlan(
            relation=relation,
            status=ComparisonPlanStatus.MISSING_OPERANDS,
            reason="no_binary_operand_pair",
        )

    left, right = pair
    normalized_terms, common_property = _normalize_comparison_operands(
        (left, right)
    )
    left, right = normalized_terms
    if common_property:
        requested_properties.insert(0, common_property)
    if (
        {item.casefold() for item in normalized_terms}
        <= {"old", "older", "previous", "current", "new", "newer", "latest"}
        and re.search(r"\b(?:polic(?:y|ies)|revisions?|versions?)\b", text, re.IGNORECASE)
    ):
        requested_properties.insert(0, "operand_description")
    if _contains_additional_operand_marker(left) or _contains_additional_operand_marker(right):
        return ComparisonPlan(
            relation=relation,
            status=ComparisonPlanStatus.UNSUPPORTED_OPERAND_COUNT,
            reason="additional_operand_marker_in_binary_match",
        )
    return ComparisonPlan.from_terms(
        (left, right),
        relation=relation,
        requested_properties=tuple(dict.fromkeys(requested_properties)),
    )


def _extract_comparison_terms(text: str) -> tuple[str, ...] | None:
    """Compatibility projection for callers that consume planned terms."""

    plan = _build_comparison_plan(text)
    if not plan.is_valid:
        return None
    return plan.terms


_SUBJECTLESS_NOTICE_QUERY_RE = re.compile(
    r"^(?:แล้ว\s*)?(?:ต้อง|ควร)?\s*(?:แจ้ง|ขออนุมัติ)\s*ล่วงหน้า\s*(?:อย่างน้อย)?\s*"
    r"(?:กี่วัน|นานเท่าไร|นานเท่าไหร่)(?:\s*(?:ครับ|คะ|ค่ะ))?[?.!]*$|"
    r"^(?:how\s+(?:much|many\s+days?)\s+(?:advance\s+)?notice\s+(?:is\s+required|do\s+i\s+need)|"
    r"how\s+far\s+in\s+advance\s+(?:must|should)\s+i\s+(?:notify|apply))[?.!]*$",
    re.IGNORECASE,
)


def _is_follow_up(text: str, previous_query: str | None) -> bool:
    if not _normalize(previous_query or ""):
        return False
    # Long messages that happen to contain an anaphor are usually standalone
    # questions, not the tightly-scoped follow-ups represented by this intent.
    if len(text) > 80:
        return False
    return bool(_SUBJECTLESS_NOTICE_QUERY_RE.fullmatch(text)) or _matches_any(text, _FOLLOW_UP_PATTERNS)


def _is_entity_list(text: str) -> bool:
    # Definitional questions asking what a term means/covers are fact/definition QA, not directory lists.
    if re.search(r"หมายความ(?:ถึง|ว่า)|หมายถึง|มีความหมายว่า|\bmeans?\b|\brefers?\s+to\b|\bdefinition\s+of\b", text, re.IGNORECASE):
        return False
    return _matches_any(text, _THAI_ENTITY_LIST_PATTERNS) or _matches_any(
        text,
        _ENGLISH_ENTITY_LIST_PATTERNS,
    )


def _extract_entity_overview_subject(text: str) -> str | None:
    """Extract only an explicitly named subject from a definition question."""

    cleaned = _THAI_ENTITY_OVERVIEW_PREFIX_RE.sub("", text, count=1).strip()
    match = _THAI_ENTITY_OVERVIEW_RE.fullmatch(cleaned)
    if match is not None:
        thai_subject = match.group("subject").strip()
        # Thai attribute questions such as "วัตถุประสงค์ของ..." or "เป้าหมายของ..."
        # ask for an attribute of a named source item, not an overview of the
        # whole item. Keep the direct scalar contract so the bounded property gate can run.
        if _THAI_ATTRIBUTE_PREAMBLE_RE.search(thai_subject):
            match = None
    if match is None:
        match = _ENGLISH_ENTITY_OVERVIEW_RE.fullmatch(cleaned)
        if match is not None:
            english_subject = match.group("subject").strip()
            # A definition-shaped prefix can contain a second coordinated
            # interrogative clause. That is a multi-obligation fact request,
            # not an entity overview, and the whole clause must not become a
            # broad answer scope.
            if re.search(
                r"(?:,|\band\b)\s*(?:what|which|who|when|where|how)\b",
                english_subject,
                re.IGNORECASE,
            ):
                match = None
            # English attribute questions such as "What is the revenue?" are
            # ordinary FACT_QA. Require a proper-name/acronym signal before
            # assigning the entity-overview answer shape.
            if match is not None and not re.search(
                r"(?:\b[A-Z]{2,}\b|\b[A-Z][a-z]+\b)",
                english_subject,
            ):
                match = None
            elif match is not None and re.match(
                r"^(?:the|a|an)\b",
                english_subject,
                re.IGNORECASE,
            ) and re.search(
                r"\b(?:for|on|in|from|under|with|of)\b",
                english_subject,
                re.IGNORECASE,
            ):
                # ``What is the maximum lift weight on card WH-204?`` asks
                # for an attribute of a named source item, not an overview of
                # the whole item. Keep the direct scalar contract so the
                # bounded property/identifier gate can run.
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
    return (
        bool(_SUBJECTLESS_NOTICE_QUERY_RE.fullmatch(text))
        or _matches_any(text, _CLARIFICATION_PATTERNS)
        or _matches_any(text, _FOLLOW_UP_PATTERNS)
    )


def extract_named_document_subject(text: str) -> str | None:
    """Return an explicit Thai document title from an outline request."""

    match = _NAMED_DOCUMENT_OUTLINE_RE.search(_normalize(text))
    if match is None:
        return None
    subject = " ".join(match.group("subject").split()).strip(" .,:;!?()")
    # A separately written demonstrative describes the selected document; it
    # is not part of its title. Preserve attached title characters rather
    # than stripping arbitrary Thai suffixes from document names.
    subject = re.sub(r"\s+(?:นี้|ดังกล่าว)$", "", subject).strip()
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

    # Without conversation history, a bounded relative-navigation phrase has
    # no source locator to advance.  Clarify before broad similarity matching
    # sees a trailing "เหมือนเดิม".
    if not _normalize(previous_query or "") and _matches_any(
        normalized, _FOLLOW_UP_PATTERNS
    ):
        return QueryClassification(
            intent=QueryIntent.FACT_QA,
            confidence=0.96,
            reason="missing_query_scope",
            answer_contract=AnswerContract.CLARIFY,
        )

    # Relative navigation may end in "เหมือนเดิม" (same as before).  It is
    # contextual, not a comparison, when it fits a bounded follow-up phrase.
    if _is_follow_up(normalized, previous_query):
        return QueryClassification(
            intent=QueryIntent.FOLLOW_UP,
            confidence=0.96,
            reason="contextual_follow_up_phrase",
            locators=_extract_locators(_normalize(previous_query or "")),
        )

    if _matches_any(normalized, _COMPARISON_CUES):
        comparison_plan = _build_comparison_plan(normalized)
        return QueryClassification(
            intent=QueryIntent.COMPARISON,
            confidence=0.98,
            reason="explicit_comparison_cue",
            locators=locators,
            comparison_terms=(
                comparison_plan.terms if comparison_plan.is_valid else None
            ),
            comparison_plan=comparison_plan,
        )

    if locators:
        return QueryClassification(
            intent=QueryIntent.SECTION_LOOKUP,
            confidence=0.99,
            reason="explicit_structural_locator",
            locators=locators,
        )

    if _matches_any(normalized, _DOCUMENT_OUTLINE_PATTERNS):
        return QueryClassification(
            intent=QueryIntent.DOCUMENT_OUTLINE,
            confidence=0.97,
            reason="explicit_document_structure_request",
            answer_subject=extract_named_document_subject(normalized),
        )

    if _matches_any(normalized, _STRUCTURAL_SCOPE_CUES):
        return QueryClassification(
            intent=QueryIntent.SECTION_LOOKUP,
            confidence=0.96,
            reason="explicit_structural_scope_cue",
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
