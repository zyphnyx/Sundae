"""Document-aware structural locator models and conservative text parsing.

This module describes *where* evidence may exist.  It deliberately has no
answer-routing, retrieval, or generation dependencies so locator extraction
cannot be erased by an unrelated answer-intent classification.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass, replace
from enum import Enum
from time import perf_counter
from typing import Any, Iterable, Sequence

from app.utils.text_normalization import normalize_known_ocr_artifacts


class LocatorSpecificity(str, Enum):
    EXACT = "exact"
    UNDERSPECIFIED = "underspecified"
    NAMED = "named"


class LocatorResolutionStatus(str, Enum):
    NOT_APPLICABLE = "not_applicable"
    UNRESOLVED = "unresolved"
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    NOT_FOUND = "not_found"
    ERROR = "error"


class StructuralReasonCode(str, Enum):
    """Stable reasons that keep structural existence separate from failures."""

    NOT_APPLICABLE = "NOT_APPLICABLE"
    LOCATOR_NOT_FOUND = "LOCATOR_NOT_FOUND"
    LOCATOR_AMBIGUOUS = "LOCATOR_AMBIGUOUS"
    STRUCTURE_FOUND = "STRUCTURE_FOUND"
    STRUCTURE_BOUNDARY_INCOMPLETE = "STRUCTURE_BOUNDARY_INCOMPLETE"
    STRUCTURE_TOO_LARGE_FOR_SINGLE_PASS = "STRUCTURE_TOO_LARGE_FOR_SINGLE_PASS"
    EVIDENCE_INSUFFICIENT = "EVIDENCE_INSUFFICIENT"
    GENERATION_VALIDATION_FAILED = "GENERATION_VALIDATION_FAILED"
    ACTIVE_RUN_MISMATCH = "ACTIVE_RUN_MISMATCH"
    ERROR = "ERROR"


@dataclass(frozen=True)
class LocatorMention:
    """A query span that may identify a document location."""

    raw_text: str
    span: tuple[int, int]
    kind: str | None = None
    ordinal: str | None = None
    name: str | None = None
    specificity: LocatorSpecificity = LocatorSpecificity.EXACT

    @property
    def value(self) -> str:
        """Compatibility alias used by existing typed-locator code."""

        return self.ordinal or ""


@dataclass(frozen=True)
class StructuralAnchor:
    """A structure marker proven to occur in an active parent chunk."""

    document_id: str
    ingestion_run_id: str
    parent_id: str
    chunk_index: int
    raw_heading: str
    kind: str
    ordinal: str | None = None
    title: str | None = None
    document_name: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    structural_level: int | None = None
    detection_source: str = "text_heading"
    char_offset: int = 0
    line_end_offset: int = 0
    parent_order: int = 0
    source_order: int = 0
    normalized_title: str = ""
    anchor_id: str = ""
    scope_id: str = ""
    continuation_count: int = 0
    continuation_parent_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class StructuralSpan:
    """Half-open source range owned by one canonical structural anchor."""

    start_parent_id: str
    start_chunk_index: int
    start_offset: int
    end_parent_id: str
    end_chunk_index: int
    end_offset: int
    page_start: int | None = None
    page_end: int | None = None
    boundary_complete: bool = True
    boundary_reason: str = "document_end"


@dataclass(frozen=True)
class StructuralEvidenceSlice:
    """A text-precise slice that retains citation ownership of its parent."""

    slice_id: str
    scope_id: str
    anchor_id: str
    parent_id: str
    document_id: str
    ingestion_run_id: str
    document_name: str | None
    chunk_index: int
    page_start: int | None
    page_end: int | None
    start_offset: int
    end_offset: int
    text: str


@dataclass(frozen=True)
class StructuralScope:
    """Canonical source-ordered evidence owned by one structural anchor."""

    scope_id: str
    anchor: StructuralAnchor
    span: StructuralSpan
    evidence_slices: tuple[StructuralEvidenceSlice, ...]
    child_anchor_ids: tuple[str, ...] = ()
    next_boundary_anchor_id: str | None = None
    parent_count: int = 0
    char_count: int = 0
    reason_code: StructuralReasonCode = StructuralReasonCode.STRUCTURE_FOUND

    @property
    def boundary_complete(self) -> bool:
        return self.span.boundary_complete

    @property
    def text(self) -> str:
        return "\n\n".join(
            item.text for item in self.evidence_slices if item.text.strip()
        )


@dataclass(frozen=True)
class DocumentStructureIndex:
    """One active-run structural inventory and its exact source spans."""

    document_id: str
    ingestion_run_id: str
    document_name: str | None
    anchors: tuple[StructuralAnchor, ...]
    scopes: tuple[StructuralScope, ...]
    raw_anchors: tuple[StructuralAnchor, ...] = ()
    parent_count: int = 0
    rows_read: int = 0
    source_char_count: int = 0
    source_digest: str = ""
    build_seconds: float = 0.0

    def scope_for_anchor(self, anchor: StructuralAnchor) -> StructuralScope | None:
        return next(
            (scope for scope in self.scopes if scope.scope_id == anchor.scope_id),
            None,
        )

    def as_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        def anchor_payload(anchor: StructuralAnchor) -> dict[str, Any]:
            return asdict(anchor)

        def slice_payload(item: StructuralEvidenceSlice) -> dict[str, Any]:
            payload = asdict(item)
            if not include_text:
                payload.pop("text", None)
            return payload

        return {
            "document_id": self.document_id,
            "ingestion_run_id": self.ingestion_run_id,
            "document_name": self.document_name,
            "parent_count": self.parent_count,
            "rows_read": self.rows_read,
            "source_char_count": self.source_char_count,
            "source_digest": self.source_digest,
            "build_seconds": self.build_seconds,
            "raw_anchor_count": len(self.raw_anchors),
            "canonical_anchor_count": len(self.anchors),
            "anchors": [anchor_payload(anchor) for anchor in self.anchors],
            "scopes": [
                {
                    "scope_id": scope.scope_id,
                    "anchor_id": scope.anchor.anchor_id,
                    "kind": scope.anchor.kind,
                    "ordinal": scope.anchor.ordinal,
                    "title": scope.anchor.title,
                    "span": asdict(scope.span),
                    "parent_count": scope.parent_count,
                    "char_count": scope.char_count,
                    "reason_code": scope.reason_code.value,
                    "child_anchor_ids": list(scope.child_anchor_ids),
                    "next_boundary_anchor_id": scope.next_boundary_anchor_id,
                    "evidence_slices": [
                        slice_payload(item) for item in scope.evidence_slices
                    ],
                }
                for scope in self.scopes
            ],
        }


@dataclass(frozen=True)
class LocatorResolution:
    mention: LocatorMention
    status: LocatorResolutionStatus
    candidates: tuple[StructuralAnchor, ...] = ()
    selected: tuple[StructuralAnchor, ...] = ()
    candidate_scopes: tuple[StructuralScope, ...] = ()
    selected_scopes: tuple[StructuralScope, ...] = ()
    confidence: float = 0.0
    reason: str = "unresolved"


@dataclass(frozen=True)
class LocatorPlan:
    """Shadow-safe location plan carried independently from answer intent."""

    mentions: tuple[LocatorMention, ...] = ()
    resolutions: tuple[LocatorResolution, ...] = ()
    status: LocatorResolutionStatus = LocatorResolutionStatus.NOT_APPLICABLE
    shadow_mode: bool = True
    error: str | None = None
    index_metrics: tuple[dict[str, Any], ...] = ()
    query_text: str | None = None

    def with_resolutions(
        self,
        resolutions: Iterable[LocatorResolution],
    ) -> "LocatorPlan":
        resolved = tuple(resolutions)
        if not self.mentions:
            status = LocatorResolutionStatus.NOT_APPLICABLE
        elif any(item.status is LocatorResolutionStatus.AMBIGUOUS for item in resolved):
            status = LocatorResolutionStatus.AMBIGUOUS
        elif any(item.status is LocatorResolutionStatus.NOT_FOUND for item in resolved):
            status = LocatorResolutionStatus.NOT_FOUND
        elif resolved and all(
            item.status is LocatorResolutionStatus.RESOLVED for item in resolved
        ):
            status = LocatorResolutionStatus.RESOLVED
        else:
            status = LocatorResolutionStatus.UNRESOLVED
        return replace(self, resolutions=resolved, status=status, error=None)

    def with_error(self, message: str) -> "LocatorPlan":
        return replace(
            self,
            status=LocatorResolutionStatus.ERROR,
            error=" ".join((message or "unknown locator resolver error").split()),
        )

    def as_dict(self) -> dict:
        """Return enum-safe trace data without exposing it through chat APIs."""

        payload = asdict(self)
        payload["status"] = self.status.value
        for mention, serialized in zip(self.mentions, payload["mentions"]):
            serialized["specificity"] = mention.specificity.value
        for resolution, serialized in zip(self.resolutions, payload["resolutions"]):
            serialized["status"] = resolution.status.value
            serialized["mention"]["specificity"] = (
                resolution.mention.specificity.value
            )

        def enum_safe(value: Any) -> Any:
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, dict):
                return {key: enum_safe(item) for key, item in value.items()}
            if isinstance(value, list):
                return [enum_safe(item) for item in value]
            if isinstance(value, tuple):
                return [enum_safe(item) for item in value]
            return value

        return enum_safe(payload)


_THAI_DIGIT_TRANSLATION = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_ORDINAL_VALUE = r"[0-9๐-๙]{1,4}(?:\.[0-9๐-๙]{1,4})*|[ivxlcdm]{1,8}"

# Match paired locator references supplying both an ordinal and an explicit parenthesized
# or quoted heading name, e.g. "Section 5.3 (Optimizer)" or "ข้อ ๓๔ (วิธีตลาดอิเล็กทรอนิกส์)".
_PAIRED_LOCATOR_NAMED_PATTERN = re.compile(
    r"(?:"
    r"(?P<thai_section>(?:หมวด|ทมวด)\s*ที่)|(?P<thai_chapter>บท\s*ที่)|"
    r"(?P<thai_part>ส่วน\s*ที่)|(?P<thai_article>ข้อ(?:\s*ที่)?)|"
    r"(?P<thai_statutory_section>มาตรา(?:\s*ที่)?)|(?P<thai_statutory_rule>กฎ(?:\s*ที่)?)|"
    r"(?P<thai_generic>หัวข้อ\s*(?:ที่)?)|"
    r"(?P<english_section>\bsection)|(?P<english_part>\bpart)|"
    r"(?P<english_chapter>\bchapter)|"
    r"(?P<english_article>\barticle)|"
    r"(?P<english_generic>\bheading)"
    r")"
    rf"\s*(?P<value>{_ORDINAL_VALUE})"
    r"\s*(?:\((?P<paren_name>[^()\n]{2,120})\)|[\"“](?P<quote_name>[^\"“”\n]{2,120})[\"”])",
    re.IGNORECASE,
)

_CONVERSATIONAL_PAREN_RE = re.compile(
    r"^\s*(?:in\s+plain\s+english|plain\s+english|in\s+english|in\s+thai|concise(?:ly)?|brief(?:ly)?|"
    r"summary|summarize|detailed?|overview|in\s+detail|อย่างย่อ|ฉบับย่อ|สรุป|แบบย่อ|ภาษาไทย|ภาษาอังกฤษ|สั้น\s*ๆ|สั้นๆ|ละเอียด|คำอธิบาย)\s*$",
    re.IGNORECASE,
)

# Keep exact marker kinds shared by classification, planning and navigation.
# Thai article references use both "ข้อ 18" and "ข้อที่ 18"; the optional
# particle does not change the requested article or its ordinal.
_EXPLICIT_LOCATOR_PATTERN = re.compile(
    r"(?:"
    r"(?P<thai_section>(?:หมวด|ทมวด)\s*ที่)|(?P<thai_chapter>บท\s*ที่)|"
    r"(?P<thai_part>ส่วน\s*ที่)|(?P<thai_article>ข้อ(?:\s*ที่)?)|"
    r"(?P<thai_statutory_section>มาตรา(?:\s*ที่)?)|(?P<thai_statutory_rule>กฎ(?:\s*ที่)?)|"
    r"(?P<english_section>\bsection)|(?P<english_part>\bpart)|"
    r"(?P<english_chapter>\bchapter)|"
    r"(?P<english_article>\barticle)"
    r")"
    rf"\s*(?P<value>{_ORDINAL_VALUE})(?![0-9๐-๙a-z])",
    re.IGNORECASE,
)

# These nouns signal only that an ordinal may be structural.  They never map
# to a concrete anchor kind; actual active-document anchors must resolve that.
_UNDERSPECIFIED_ORDINAL_PATTERN = re.compile(
    r"(?P<label>ข้อกำหนด|หัวข้อ|รายการ|ลำดับ|requirement|item)"
    r"\s*(?:ที่|หมายเลข|number|no\.?\s*)?\s*"
    rf"(?P<value>{_ORDINAL_VALUE})(?![0-9๐-๙a-z])",
    re.IGNORECASE,
)

# Keep an explicitly supplied ordinal and heading title together.  Resolving
# either half independently could select a different section than the one the
# user named. The source delimiter is mandatory so ordinary prose after
# ``หัวข้อ 2`` is not promoted into a structural title.
_THAI_ORDINAL_NAMED_HEADING_PATTERN = re.compile(
    r"หัวข้อ\s*(?:ที่\s*)?(?P<value>" + _ORDINAL_VALUE + r")\s+"
    r"(?P<name>[^\n]{2,160}?)(?=\s+(?:ใน|จาก|ของ|ตาม))",
    re.IGNORECASE,
)

_NAMED_HEADING_PATTERNS = (
    # Literal quotation commands may put the explicit heading in straight or
    # typographic quotes, before or after the word ``section``.  The heading
    # must still be delimited by a source/preposition or the end of the
    # request; never infer it from ordinary quoted prose.
    re.compile(
        r"\b(?:quote|copy)\s+(?:(?:the\s+)?(?:entire|full|complete)\s*"
        r"(?:section\s+)?|all\s+of\s+)[\"'“](?P<name>[^\"'“”\n]{2,160})[\"'”]"
        r"(?=\s*(?:(?:section\s+)?(?:from|in)\b|verbatim\b|exactly\b|[.!?]?\s*$))",
        re.IGNORECASE,
    ),
    # Thai requests have no quotation marks in normal use. Require both a
    # literal-copy verb and an explicit heading noun, then stop at a source
    # delimiter rather than treating the document title as part of the name.
    re.compile(
        r"(?:ขอ\s*)?(?:คัดลอก|คัดข้อความ|ยกข้อความ|ขอข้อความทั้งหมดของ)\s*"
        r"(?:ข้อความ\s*)?(?:ทั้ง\s*)?(?:ส่วน|หัวข้อ|หมวด)\s+"
        r"(?P<name>[^\"'“”\n]{2,160}?)(?=\s*(?:จาก|ของ|ตาม)|\s*$)",
        re.IGNORECASE,
    ),
    # An explicit copy/quote command and a source delimiter bound an
    # unquoted heading. Never infer an abbreviated title from its contents.
    re.compile(
        r"(?:คัดลอก|ยกข้อความ)\s*(?:ข้อความ)?\s*(?:ส่วน|หัวข้อ|หมวด)\s+"
        r"(?P<name>[^\"“”\n]{2,160}?)(?=\s*(?:ตามต้นฉบับ|จากเอกสาร|จากรายงาน|จากนโยบาย))",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:quote|copy)\s+(?:the\s+)?(?:section|heading|chapter)\s+"
        r"(?P<name>[^\"“”\n]{2,160}?)(?=\s+(?:from|verbatim)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:หัวข้อ|เรื่อง)\s*[\"“](?P<name>[^\"”]{2,160})[\"”]",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:heading|section|chapter)\s+(?:named|titled)\s+"
        r"[\"“](?P<name>[^\"”]{2,160})[\"”]",
        re.IGNORECASE,
    ),
)

_LEADING_HEADING_DECORATION_RE = re.compile(
    r"^\s*(?:(?:#{1,6})\s*|[•·●▪◦]\s*|[-*]\s+)",
)
_MARKER_PREFIX_STRIP = " \t:;,.-–—|#*•·●▪◦()[]"
_MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(?P<title>\S.*)$")
_ORDINAL_LEADING_HEADING_RE = re.compile(
    r"^\s*(?P<ordinal>[0-9๐-๙]{1,4}(?:\.[0-9๐-๙]{1,4})+|[0-9๐-๙]{1,4}(?=[.)]))[.)]?\s+(?P<title>\S.{1,180})$"
)
_NUMERIC_UNIT_PREFIX_RE = re.compile(
    r"^(?:ล้าน|พัน|แสน|หมื่น|ร้อย|บาท|ตัน|คน|ราย|แห่ง|เรื่อง|ฉบับ|ครั้ง|ปี|เดือน|วัน|"
    r"ชั่วโมง|นาที|วินาที|กิโลกรัม|กรัม|ลิตร|เมตร|ตาราง|องศา|เปอร์เซ็นต์|ร้อยละ|เท่า|"
    r"million|billion|trillion|thousand|percent|baht|usd|tons?|kg|km|hours?|days?|years?|months?)\b",
    re.IGNORECASE,
)
_RUNNING_CITATION_TAIL_RE = re.compile(
    r"^\s*(?:\([^()\n]{1,40}\)|[,]|"
    r"วรรค\s*(?:ที่\s*)?(?:[0-9๐-๙]+|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|แรก|ท้าย)|"
    r"อนุมาตรา\s*[0-9๐-๙]+)"
)
_GENERIC_ORDINAL_LEADING_HEADING_RE = re.compile(
    r"^\s*(?P<label>หัวข้อ|requirement|item)\s*"
    r"(?:ที่|หมายเลข|number|no\.?\s*)?\s*"
    r"(?P<ordinal>" + _ORDINAL_VALUE + r")\s+(?P<title>\S.{1,180})$",
    re.IGNORECASE,
)
_STRUCTURAL_LEVELS = {
    "chapter": 1,
    "section": 2,
    "article": 3,
    "named": None,
    "ordinal": None,
}

_TOC_HEADING_KEYWORD_RE = re.compile(
    r"^\s*(?:สารบั+ญ|สารบรรณ|ตารางสารบัญ|table\s+of\s+contents|contents)\b",
    re.IGNORECASE | re.MULTILINE,
)

_TOC_LINE_ENTRY_RE = re.compile(
    r"^\s*(?:(?:(?:หมวด|ส่วน|บท|ข้อ|มาตรา|หัวข้อ|section|chapter|part|article)\s*(?:ที่\s*)?)?[0-9๐-๙]+(?:\.[0-9๐-๙]+)*|[ivxlcdm]+|[•·●▪◦\-])[.)]?\s+"
    r"(?P<title>.+?)(?:\.{2,}|…|·{2,}|\s{2,})\s*(?P<page>[0-9๐-๙]{1,4})\s*$",
    re.IGNORECASE,
)

_MARKDOWN_TABLE_INDICATOR_RE = re.compile(
    r"(?:\|[^\n]+\|\n\s*\|(?:\s*:?-+:?\s*\|)+\n|^\s*\|[^\n]+\|\s*$)",
    re.MULTILINE,
)

_CURRENCY_OR_MEASUREMENT_UNIT_RE = re.compile(
    r"\b(?:บาท|thb|usd|eur|gbp|jpy|aud|cad|chf|cny|hkd|sgd|\$|€|£|¥|บ\.|สต\.|"
    r"เปอร์เซ็นต์|ร้อยละ|%|ชิ้น|กล่อง|ตัน|กิโลกรัม|กก\.|กรัม|ลิตร|เมตร|ตร\.ม\.|ตร\.กม\.|"
    r"คน|ราย|แห่ง|เครื่อง|ตัว|อัน|เล่ม|ฉบับ|เดือน|วัน|ปี|ชม\.|ชั่วโมง|นาที|ครั้ง|เท่า)\s*$",
    re.IGNORECASE,
)

_PRICE_OR_FEE_TABLE_INDICATOR_RE = re.compile(
    r"\b(?:fees?|prices?|costs?|rates?|pricing|charges?|fares?|tuition|salary|salaries|ค่าบริการ|ค่าธรรมเนียม|ราคา|อัตราค่า|เบี้ย|ค่ารักษาพยาบาล)\b"
    r"|(?:\b(?:usd|thb|eur|gbp|jpy|aud|cad|chf|cny|hkd|sgd)\b|[฿$€£¥])",
    re.IGNORECASE,
)

_HAS_DOT_LEADER_OR_PAGE_RE = re.compile(
    r"(?:\.{2,}|…|·{2,}|\b(?:page|p\.|หน้า)\s*[0-9๐-๙]+)",
    re.IGNORECASE,
)

_STRUCTURAL_PREFIX_RE = re.compile(
    r"^\s*(?:หมวด|ส่วน|บท|ข้อ|มาตรา|หัวข้อ|section|chapter|part|article)\b",
    re.IGNORECASE,
)


def _normalise_ordinal(value: str) -> str:
    return value.translate(_THAI_DIGIT_TRANSLATION).upper()


def _leading_ordinal_heading(line: str) -> LocatorMention | None:
    """Recognize a bounded non-structural numbered/list heading.

    Native/PDF layouts often contain agenda items or numbered lists such as
    ``1. Heading``.  The line-oriented and length-bounded rule keeps ordinary
    prose references out of the inventory, but the result intentionally does
    not receive an explicit structural marker kind.  Explicit section markers
    must remain authoritative when the same ordinal appears in both forms.
    """

    match = _ORDINAL_LEADING_HEADING_RE.fullmatch(line or "")
    if match is None:
        return None
    title = " ".join(match.group("title").split()).strip()
    if len(title) < 3 or not any(character.isalpha() for character in title):
        return None
    if "." in match.group("ordinal") and _NUMERIC_UNIT_PREFIX_RE.match(title):
        return None
    ordinal = _normalise_ordinal(match.group("ordinal"))
    return LocatorMention(
        raw_text=match.group(0).strip(),
        span=(0, len(line)),
        kind="ordinal",
        ordinal=ordinal,
        specificity=LocatorSpecificity.EXACT,
    )


def is_navigational_toc_chunk(text: str) -> bool:
    """Identify if a chunk is predominantly a Table of Contents (navigational index).

    Uses multiple structural signals:
    1. Rejects tables (markdown pipes, currency/measurement units).
    2. Rejects long continuous narrative prose (>60% of lines are full sentences).
    3. Requires explicit TOC headers or high density of numbered lines ending in page numbers.
    """
    if not text or len(text.strip()) < 10:
        return False

    raw_text = text.strip()

    # Tables with markdown borders or separators are data tables, never a TOC.
    if _MARKDOWN_TABLE_INDICATOR_RE.search(raw_text):
        return False

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not lines:
        return False

    # Check for price/fee or measurement units at end of lines
    unit_line_count = sum(1 for line in lines if _CURRENCY_OR_MEASUREMENT_UNIT_RE.search(line))
    if unit_line_count >= len(lines) * 0.3:
        return False

    has_toc_header = bool(_TOC_HEADING_KEYWORD_RE.search(raw_text))
    if not has_toc_header and _PRICE_OR_FEE_TABLE_INDICATOR_RE.search(raw_text):
        return False

    toc_entry_count = 0
    ordinal_heading_count = 0
    prose_sentence_count = 0

    for line in lines:
        undecorated = _LEADING_HEADING_DECORATION_RE.sub("", line, count=1).strip()
        if _leading_ordinal_heading(undecorated) is not None:
            ordinal_heading_count += 1
        m = _TOC_LINE_ENTRY_RE.match(undecorated)
        if m:
            if has_toc_header:
                toc_entry_count += 1
            else:
                if _HAS_DOT_LEADER_OR_PAGE_RE.search(undecorated) or _STRUCTURAL_PREFIX_RE.match(undecorated):
                    toc_entry_count += 1
        elif len(line) > 80 and not re.search(r"\.{2,}|…|·{2,}", line):
            prose_sentence_count += 1

    if prose_sentence_count >= 3 and prose_sentence_count > (toc_entry_count + ordinal_heading_count):
        return False

    if has_toc_header and (toc_entry_count >= 2 or ordinal_heading_count >= 3 or len(lines) <= 5):
        return True

    if toc_entry_count >= 3 and toc_entry_count >= len(lines) * 0.4:
        return True

    return False



def _leading_generic_ordinal_heading(line: str) -> LocatorMention | None:
    """Recognize a generic numbered heading only when it starts its line."""

    match = _GENERIC_ORDINAL_LEADING_HEADING_RE.fullmatch(line or "")
    if match is None:
        return None
    title = " ".join(match.group("title").split()).strip()
    if len(title) < 2:
        return None
    ordinal = _normalise_ordinal(match.group("ordinal"))
    return LocatorMention(
        raw_text=(match.group("label") + " " + match.group("ordinal")).strip(),
        span=(0, len(line)),
        kind="ordinal",
        ordinal=ordinal,
        specificity=LocatorSpecificity.EXACT,
    )


def extract_explicit_locator_mentions(text: str) -> tuple[LocatorMention, ...]:
    mentions: list[LocatorMention] = []
    seen: set[tuple[str, str]] = set()
    for match in _EXPLICIT_LOCATOR_PATTERN.finditer(text or ""):
        if (
            match.group("thai_section")
            or match.group("thai_part")
            or match.group("english_section")
            or match.group("english_part")
        ):
            kind = "section"
        elif match.group("thai_chapter") or match.group("english_chapter"):
            kind = "chapter"
        else:
            kind = "article"
        ordinal = _normalise_ordinal(match.group("value"))
        key = (kind, ordinal)
        if key in seen:
            continue
        seen.add(key)
        mentions.append(
            LocatorMention(
                raw_text=match.group(0).strip(),
                span=match.span(),
                kind=kind,
                ordinal=ordinal,
                specificity=LocatorSpecificity.EXACT,
            )
        )
    return tuple(mentions)


def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
    return any(span[0] < other[1] and other[0] < span[1] for other in occupied)


def extract_locator_mentions(text: str) -> tuple[LocatorMention, ...]:
    """Extract exact and provisional locations without inferring anchor kind."""

    source = text or ""
    paired_matches = [
        match
        for match in _PAIRED_LOCATOR_NAMED_PATTERN.finditer(source)
        if not (match.group("paren_name") and _CONVERSATIONAL_PAREN_RE.match(match.group("paren_name")))
    ]
    paired_spans = [match.span() for match in paired_matches]
    named_ordinal_matches = list(_THAI_ORDINAL_NAMED_HEADING_PATTERN.finditer(source))
    provisional_matches = list(_UNDERSPECIFIED_ORDINAL_PATTERN.finditer(source))
    named_ordinal_spans = [match.span() for match in named_ordinal_matches]
    provisional_spans = [match.span() for match in provisional_matches]
    mentions = [
        mention
        for mention in extract_explicit_locator_mentions(source)
        if not _overlaps(mention.span, provisional_spans)
        and not _overlaps(mention.span, paired_spans)
    ]
    occupied = [item.span for item in mentions]

    for match in paired_matches:
        name = " ".join((match.group("paren_name") or match.group("quote_name") or "").split()).strip()
        if not name:
            continue
        if (
            match.group("thai_section")
            or match.group("thai_part")
            or match.group("english_section")
            or match.group("english_part")
        ):
            kind = "section"
        elif match.group("thai_chapter") or match.group("english_chapter"):
            kind = "chapter"
        elif (
            match.group("thai_article")
            or match.group("thai_statutory_section")
            or match.group("thai_statutory_rule")
            or match.group("english_article")
        ):
            kind = "article"
        else:
            kind = None
        mentions.append(
            LocatorMention(
                raw_text=match.group(0).strip(),
                span=match.span(),
                kind=kind,
                ordinal=_normalise_ordinal(match.group("value")),
                name=name,
                specificity=LocatorSpecificity.EXACT if kind else LocatorSpecificity.UNDERSPECIFIED,
            )
        )
        occupied.append(match.span())

    for match in named_ordinal_matches:
        name = " ".join(match.group("name").split()).strip()
        if not name:
            continue
        mentions.append(
            LocatorMention(
                raw_text=match.group(0).strip(),
                span=match.span(),
                ordinal=_normalise_ordinal(match.group("value")),
                name=name,
                specificity=LocatorSpecificity.UNDERSPECIFIED,
            )
        )
        occupied.append(match.span())

    # Prefer the full provisional phrase over an exact-looking substring.
    # For example, the existing ``ข้อ 2`` parser sees that substring inside
    # ``หัวข้อ 2``; the locator layer must still leave the anchor kind unknown.
    for match in provisional_matches:
        if _overlaps(match.span(), named_ordinal_spans) or _overlaps(match.span(), occupied):
            continue
        mentions.append(
            LocatorMention(
                raw_text=match.group(0).strip(),
                span=match.span(),
                ordinal=_normalise_ordinal(match.group("value")),
                specificity=LocatorSpecificity.UNDERSPECIFIED,
            )
        )
        occupied.append(match.span())

    for pattern in _NAMED_HEADING_PATTERNS:
        for match in pattern.finditer(source):
            if _overlaps(match.span(), occupied):
                continue
            name = " ".join(match.group("name").split()).strip()
            if not name:
                continue
            mentions.append(
                LocatorMention(
                    raw_text=match.group(0).strip(),
                    span=match.span(),
                    name=name,
                    specificity=LocatorSpecificity.NAMED,
                )
            )
            occupied.append(match.span())

    return tuple(sorted(mentions, key=lambda item: item.span))


def build_locator_plan(text: str) -> LocatorPlan:
    mentions = extract_locator_mentions(text)
    return LocatorPlan(
        mentions=mentions,
        query_text=text,
        status=(
            LocatorResolutionStatus.UNRESOLVED
            if mentions
            else LocatorResolutionStatus.NOT_APPLICABLE
        ),
    )


def _marker_first_lines(text: str) -> list[tuple[LocatorMention, str]]:
    accepted: list[tuple[LocatorMention, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_line in (text or "").splitlines() or [text or ""]:
        line = " ".join(raw_line.split())
        line = _LEADING_HEADING_DECORATION_RE.sub("", line, count=1)
        if not line:
            continue
        # A wrapped citation remains part of its running sentence. Commas,
        # semicolons, or a dangling conjunction cannot terminate a structural
        # heading even when the next visual line starts with a locator marker.
        if re.search(r"(?:[,;]\s*(?:(?:and|or|และ|หรือ)\s*)?|\b(?:and|or)\s*)$", line, re.IGNORECASE):
            continue
        leading_ordinal = _leading_ordinal_heading(line)
        if leading_ordinal is not None:
            key = (leading_ordinal.kind or "", leading_ordinal.ordinal or "")
            if key not in seen:
                accepted.append((leading_ordinal, line))
                seen.add(key)
        generic_ordinal = _leading_generic_ordinal_heading(line)
        if generic_ordinal is not None:
            key = (generic_ordinal.kind or "", generic_ordinal.ordinal or "")
            if key not in seen:
                accepted.append((generic_ordinal, line))
                seen.add(key)
        for mention in extract_explicit_locator_mentions(line):
            index = line.casefold().find(mention.raw_text.casefold())
            if index < 0 or line[:index].strip(_MARKER_PREFIX_STRIP):
                continue
            # A subsection qualifier or comma immediately following the locator
            # denotes a running-sentence citation, not a structural heading.
            tail = line[index + len(mention.raw_text):]
            if _RUNNING_CITATION_TAIL_RE.match(tail):
                continue
            key = (mention.kind or "", mention.ordinal or "")
            if key not in seen:
                accepted.append((mention, line))
                seen.add(key)
    return accepted


def extract_heading_locators(text: str) -> tuple[LocatorMention, ...]:
    """Return exact locators positioned at the beginning of source lines."""

    return tuple(mention for mention, _line in _marker_first_lines(text))


def locator_constraints_match_headings(locators: Sequence[Any], text: str) -> bool:
    """Validate ordinal and full title ownership on the same source heading."""
    if not locators:
        return True
    # Locator mentions carry the ordinal marker, not the heading title.
    # Keep each marker paired with its own line so another section cannot
    # donate a requested name through broad context.
    mentions = tuple((mention, line) for line in text.splitlines()
                     for mention in extract_heading_locators(line))

    def matches(locator: Any, mention: Any, heading_line: str) -> bool:
        marker_start = heading_line.casefold().find(mention.raw_text.casefold())
        title = heading_line[marker_start + len(mention.raw_text):] if marker_start >= 0 else ""
        name_matches = not locator.name or normalized_heading_key(locator.name) in {
            normalized_heading_key(title), normalized_heading_key(heading_line),
        }
        if (not locator.kind or locator.kind == mention.kind) and (
            not locator.ordinal or locator.ordinal == mention.ordinal
        ):
            return name_matches
        # Ingested native headings are sometimes represented as ``12. ...``
        # even when the user asks for ``section 12``.  The leading ordinal is
        # safe structural evidence only when the heading text itself names a
        # section/chapter/part; this is not a general kind relaxation.
        if (
            locator.kind in {"section", "article"}
            and mention.kind == "ordinal"
            and locator.ordinal
            and locator.ordinal == mention.ordinal
            and (
                "." in locator.ordinal
                or (
                    locator.kind == "section"
                    and re.search(r"\b(?:section|chapter|part)\b|หมวด|บท|ส่วน", mention.raw_text, re.IGNORECASE)
                )
            )
        ):
            return name_matches
        return False

    for locator in locators:
        if not any(
            matches(locator, mention, line)
            for mention, line in mentions
        ):
            return False
    return True


def canonical_structural_heading(raw_line: str) -> str | None:
    """Return one marker-first canonical heading using the shared parser.

    This is the display-level companion to structural anchor extraction.  It
    intentionally accepts the same marker syntax and position rules as the
    index so overview rendering cannot disagree with navigation boundaries.
    """

    line = _LEADING_HEADING_DECORATION_RE.sub("", raw_line or "", count=1)
    line = re.sub(r"ทมวด[ \t]*ที่", "หมวดที่", line)
    compact = " ".join(line.split()).strip(" \t|#*•·●▪◦")
    if not compact:
        return None
    leading_ordinal = _leading_ordinal_heading(compact)
    if leading_ordinal is not None:
        title = _title_after_marker(compact, leading_ordinal)
        marker = f"{leading_ordinal.ordinal}."
        return f"{marker} {title}" if title else marker
    for mention in extract_explicit_locator_mentions(compact):
        marker_index = compact.casefold().find(mention.raw_text.casefold())
        if marker_index < 0 or compact[:marker_index].strip(_MARKER_PREFIX_STRIP):
            continue
        title = _title_after_marker(compact, mention)
        if mention.kind == "section":
            if re.match(r"^ส่วน", mention.raw_text, re.IGNORECASE):
                marker = f"ส่วนที่ {mention.ordinal}"
            elif re.match(r"^(?:หมวด|ทมวด)", mention.raw_text, re.IGNORECASE):
                marker = f"หมวดที่ {mention.ordinal}"
            elif re.match(r"^part", mention.raw_text, re.IGNORECASE):
                marker = f"Part {mention.ordinal}"
            else:
                marker = f"Section {mention.ordinal}"
        elif mention.kind == "chapter":
            marker = (
                f"บทที่ {mention.ordinal}"
                if re.match(r"^บท", mention.raw_text, re.IGNORECASE)
                else f"Chapter {mention.ordinal}"
            )
        else:
            marker = (
                f"ข้อ {mention.ordinal}"
                if re.match(r"^ข้อ", mention.raw_text, re.IGNORECASE)
                else f"Article {mention.ordinal}"
            )
        return f"{marker} {title}" if title else marker
    return None


def _title_after_marker(line: str, mention: LocatorMention) -> str | None:
    leading_ordinal = _leading_ordinal_heading(line)
    if (
        leading_ordinal is not None
        and mention.kind == leading_ordinal.kind
        and mention.ordinal == leading_ordinal.ordinal
    ):
        match = _ORDINAL_LEADING_HEADING_RE.fullmatch(line)
        return match.group("title").strip() if match is not None else None
    index = line.casefold().find(mention.raw_text.casefold())
    if index < 0:
        return None
    title = line[index + len(mention.raw_text) :].strip(" \t:;,.-–—|#*")
    return title or None


def extract_structural_anchors(
    text: str,
    *,
    document_id: str,
    ingestion_run_id: str,
    parent_id: str,
    chunk_index: int,
    document_name: str | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
) -> tuple[StructuralAnchor, ...]:
    """Extract conservative marker-first and Markdown anchors from one parent."""

    anchors: list[StructuralAnchor] = []
    seen: set[tuple[str, str | None, str]] = set()
    for mention, line in _marker_first_lines(text):
        title = _title_after_marker(line, mention)
        key = (mention.kind or "", mention.ordinal, (title or "").casefold())
        if key in seen:
            continue
        seen.add(key)
        anchors.append(
            StructuralAnchor(
                document_id=document_id,
                ingestion_run_id=ingestion_run_id,
                parent_id=parent_id,
                chunk_index=chunk_index,
                raw_heading=line,
                kind=mention.kind or "named",
                ordinal=mention.ordinal,
                title=title,
                document_name=document_name,
                page_start=page_start,
                page_end=page_end,
                structural_level=_STRUCTURAL_LEVELS.get(mention.kind or "named"),
            )
        )

    for raw_line in (text or "").splitlines():
        match = _MARKDOWN_HEADING_RE.match(raw_line)
        if match is None:
            continue
        title = " ".join(match.group("title").split()).strip(" #")
        if len(title) < 2 or extract_explicit_locator_mentions(title):
            continue
        key = ("named", None, title.casefold())
        if key in seen:
            continue
        seen.add(key)
        anchors.append(
            StructuralAnchor(
                document_id=document_id,
                ingestion_run_id=ingestion_run_id,
                parent_id=parent_id,
                chunk_index=chunk_index,
                raw_heading=title,
                kind="named",
                title=title,
                document_name=document_name,
                page_start=page_start,
                page_end=page_end,
                detection_source="markdown_heading",
            )
        )
    return tuple(anchors)


def normalized_heading_key(value: str | None) -> str:
    normalized = unicodedata.normalize(
        "NFKC",
        normalize_known_ocr_artifacts(value or ""),
    ).translate(_THAI_DIGIT_TRANSLATION)
    return re.sub(
        r"[^0-9a-z\u0e00-\u0e7f]+",
        "",
        normalized.casefold(),
    )


def structural_level_for_kind(kind: str | None) -> int | None:
    """Return the generic hierarchy level used for boundary navigation."""

    return _STRUCTURAL_LEVELS.get(kind or "")


def starts_peer_or_higher_boundary(
    text: str,
    *,
    current_kind: str,
    current_ordinal: str | None,
) -> bool:
    """Prove that a neighbouring parent starts a peer/higher-level anchor.

    Only marker-first headings in the leading source lines count. References
    later in prose are deliberately excluded from structural navigation.
    """

    current_level = structural_level_for_kind(current_kind)
    if current_level is None:
        return False
    leading_text = "\n".join((text or "").splitlines()[:4])[:500]
    for mention in extract_heading_locators(leading_text):
        if mention.kind == current_kind and mention.ordinal == current_ordinal:
            continue
        candidate_level = structural_level_for_kind(mention.kind)
        if candidate_level is not None and candidate_level <= current_level:
            return True
    return False


@dataclass(frozen=True)
class _StructureSourceParent:
    parent_id: str
    document_id: str
    ingestion_run_id: str
    document_name: str | None
    chunk_index: int
    page_start: int | None
    page_end: int | None
    text: str


def _stable_structure_id(prefix: str, *parts: object) -> str:
    payload = "\x1f".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
    return f"{prefix}:{digest}"


def _source_parent(parent: Any) -> _StructureSourceParent:
    run_id = str(getattr(parent, "ingestion_run_id", "") or "")
    if not run_id:
        raise ValueError("Structural indexing requires an active ingestion run ID.")
    return _StructureSourceParent(
        parent_id=str(getattr(parent, "id")),
        document_id=str(getattr(parent, "document_id")),
        ingestion_run_id=run_id,
        document_name=getattr(parent, "document_name", None),
        chunk_index=int(getattr(parent, "chunk_index", 0)),
        page_start=getattr(parent, "page_start", None),
        page_end=getattr(parent, "page_end", None),
        text=str(getattr(parent, "text", "") or ""),
    )


def _line_anchor_occurrences(
    source: _StructureSourceParent,
    *,
    parent_order: int,
) -> list[StructuralAnchor]:
    """Extract every marker-first occurrence with exact parent offsets."""

    anchors: list[StructuralAnchor] = []
    line_start = 0
    is_toc_source = is_navigational_toc_chunk(source.text)
    for raw_with_ending in source.text.splitlines(keepends=True):
        current_line_start = line_start
        line_start += len(raw_with_ending)
        raw_line = raw_with_ending.rstrip("\r\n")
        undecorated = _LEADING_HEADING_DECORATION_RE.sub(
            "",
            raw_line,
            count=1,
        )
        compact_line = " ".join(undecorated.split())
        if compact_line:
            # A wrapped citation remains part of its running sentence. Commas,
            # semicolons, or a dangling conjunction cannot terminate a structural heading.
            if re.search(r"(?:[,;]\s*(?:(?:and|or|และ|หรือ)\s*)?|(?:and|or)\s*)$", compact_line, re.IGNORECASE):
                continue
            line_mentions = list(extract_explicit_locator_mentions(undecorated))
            leading_ordinal = _leading_ordinal_heading(compact_line)
            if leading_ordinal is not None:
                line_mentions.insert(0, leading_ordinal)
            generic_ordinal = _leading_generic_ordinal_heading(compact_line)
            if generic_ordinal is not None:
                line_mentions.insert(0, generic_ordinal)
            for mention in line_mentions:
                marker_index = undecorated.casefold().find(
                    mention.raw_text.casefold()
                )
                if marker_index < 0:
                    continue
                if undecorated[:marker_index].strip(_MARKER_PREFIX_STRIP):
                    continue
                # A subsection qualifier or comma immediately following the locator
                # denotes a running-sentence citation, not a structural heading.
                tail = undecorated[marker_index + len(mention.raw_text):]
                if _RUNNING_CITATION_TAIL_RE.match(tail):
                    continue
                raw_marker_index = raw_line.casefold().find(
                    mention.raw_text.casefold()
                )
                if raw_marker_index < 0:
                    raw_marker_index = max(0, len(raw_line) - len(undecorated))
                title = _title_after_marker(compact_line, mention)
                detection_source = "text_heading"
                toc_line_match = _TOC_LINE_ENTRY_RE.match(compact_line)
                if is_toc_source or (
                    toc_line_match is not None
                    and (_HAS_DOT_LEADER_OR_PAGE_RE.search(compact_line) or _STRUCTURAL_PREFIX_RE.match(compact_line))
                ):
                    trailing_page_match = re.search(r"(?:\.{2,}|…|·{2,}|\s{2,})\s*([0-9๐-๙]{1,4})\s*$", title)
                    if trailing_page_match:
                        title = title[:trailing_page_match.start()].strip(" \t:;,.-–—·. …")
                    detection_source = "toc_entry"
                anchors.append(
                    StructuralAnchor(
                        document_id=source.document_id,
                        ingestion_run_id=source.ingestion_run_id,
                        parent_id=source.parent_id,
                        chunk_index=source.chunk_index,
                        raw_heading=compact_line,
                        kind=mention.kind or "named",
                        ordinal=mention.ordinal,
                        title=title,
                        document_name=source.document_name,
                        page_start=source.page_start,
                        page_end=source.page_end,
                        structural_level=structural_level_for_kind(mention.kind),
                        detection_source=detection_source,
                        char_offset=current_line_start + raw_marker_index,
                        line_end_offset=current_line_start + len(raw_line),
                        parent_order=parent_order,
                        normalized_title=normalized_heading_key(title),
                    )
                )

        markdown_match = _MARKDOWN_HEADING_RE.match(raw_line)
        if markdown_match is not None and not extract_explicit_locator_mentions(
            markdown_match.group("title")
        ):
            title = " ".join(markdown_match.group("title").split()).strip(" #")
            if len(title) >= 2:
                hash_count = len(raw_line.lstrip()) - len(
                    raw_line.lstrip().lstrip("#")
                )
                anchors.append(
                    StructuralAnchor(
                        document_id=source.document_id,
                        ingestion_run_id=source.ingestion_run_id,
                        parent_id=source.parent_id,
                        chunk_index=source.chunk_index,
                        raw_heading=title,
                        kind="named",
                        title=title,
                        document_name=source.document_name,
                        page_start=source.page_start,
                        page_end=source.page_end,
                        structural_level=max(1, hash_count),
                        detection_source="markdown_heading",
                        char_offset=current_line_start + len(raw_line) - len(raw_line.lstrip()),
                        line_end_offset=current_line_start + len(raw_line),
                        parent_order=parent_order,
                        normalized_title=normalized_heading_key(title),
                    )
                )

    # ``splitlines(keepends=True)`` returns no rows for an empty source and
    # correctly accounts for a final line without a newline. No fallback anchor
    # is manufactured from arbitrary prose.
    return anchors


def _same_continuation_anchor(
    current: StructuralAnchor,
    candidate: StructuralAnchor,
) -> bool:
    if current.kind != candidate.kind:
        return False
    if current.ordinal is not None or candidate.ordinal is not None:
        return current.ordinal == candidate.ordinal
    return bool(
        current.normalized_title
        and current.normalized_title == candidate.normalized_title
    )


def _deduplicate_continuation_anchors(
    raw_anchors: Sequence[StructuralAnchor],
) -> tuple[StructuralAnchor, ...]:
    """Collapse only repetitions inside the same still-active hierarchy."""

    canonical: list[StructuralAnchor] = []
    active_by_level: dict[int, int] = {}
    for source_order, raw_anchor in enumerate(raw_anchors):
        level = raw_anchor.structural_level or 100
        active_index = active_by_level.get(level)
        if active_index is not None and _same_continuation_anchor(
            canonical[active_index],
            raw_anchor,
        ):
            existing = canonical[active_index]
            continuation_ids = tuple(
                dict.fromkeys(
                    (*existing.continuation_parent_ids, raw_anchor.parent_id)
                )
            )
            richer = (
                raw_anchor
                if len(raw_anchor.raw_heading) > len(existing.raw_heading)
                else existing
            )
            canonical[active_index] = replace(
                existing,
                raw_heading=richer.raw_heading,
                title=richer.title,
                normalized_title=richer.normalized_title,
                continuation_count=existing.continuation_count + 1,
                continuation_parent_ids=continuation_ids,
            )
            continue

        for active_level in tuple(active_by_level):
            if active_level >= level:
                del active_by_level[active_level]
        anchor_id = _stable_structure_id(
            "anchor",
            raw_anchor.document_id,
            raw_anchor.ingestion_run_id,
            raw_anchor.parent_id,
            raw_anchor.char_offset,
            raw_anchor.kind,
            raw_anchor.ordinal or raw_anchor.normalized_title,
        )
        canonical.append(
            replace(
                raw_anchor,
                source_order=source_order,
                anchor_id=anchor_id,
            )
        )
        active_by_level[level] = len(canonical) - 1
    return tuple(canonical)


def _is_ordinal_subordinate(
    current: StructuralAnchor,
    candidate: StructuralAnchor,
) -> bool:
    """Return True when candidate ordinal is nested inside a dotted ordinal heading."""
    if not (
        current.kind == "ordinal"
        and candidate.kind == "ordinal"
        and current.ordinal
        and candidate.ordinal
        and "." in current.ordinal
    ):
        return False
    if candidate.ordinal.startswith(current.ordinal + "."):
        return True
    current_parts = current.ordinal.split(".")
    if "." in candidate.ordinal:
        cand_parts = candidate.ordinal.split(".")
        return (
            len(cand_parts) > len(current_parts)
            and cand_parts[0] == current_parts[0]
        )
    return (
        candidate.ordinal.isdigit()
        and current_parts[0].isdigit()
        and int(candidate.ordinal) <= int(current_parts[0])
    )


def _next_scope_boundary(
    anchors: Sequence[StructuralAnchor],
    index: int,
) -> StructuralAnchor | None:
    current = anchors[index]
    current_level = current.structural_level or 100
    for candidate in anchors[index + 1 :]:
        if _is_ordinal_subordinate(current, candidate):
            continue
        candidate_level = candidate.structural_level or 100
        if candidate_level <= current_level:
            return candidate
    return None


def _scope_slices(
    parents: Sequence[_StructureSourceParent],
    *,
    anchor: StructuralAnchor,
    boundary: StructuralAnchor | None,
    scope_id: str,
) -> tuple[tuple[StructuralEvidenceSlice, ...], bool]:
    start_order = anchor.parent_order
    end_order = boundary.parent_order if boundary is not None else len(parents) - 1
    slices: list[StructuralEvidenceSlice] = []
    boundary_complete = True
    previous_chunk_index: int | None = None
    for parent_order in range(start_order, end_order + 1):
        parent = parents[parent_order]
        start_offset = anchor.char_offset if parent_order == start_order else 0
        end_offset = (
            boundary.char_offset
            if boundary is not None and parent_order == boundary.parent_order
            else len(parent.text)
        )
        start_offset = max(0, min(start_offset, len(parent.text)))
        end_offset = max(start_offset, min(end_offset, len(parent.text)))
        if previous_chunk_index is not None and parent.chunk_index != previous_chunk_index + 1:
            boundary_complete = False
        previous_chunk_index = parent.chunk_index
        sliced_text = parent.text[start_offset:end_offset].strip()
        if not sliced_text:
            continue
        slice_id = _stable_structure_id(
            "slice",
            scope_id,
            parent.parent_id,
            start_offset,
            end_offset,
        )
        slices.append(
            StructuralEvidenceSlice(
                slice_id=slice_id,
                scope_id=scope_id,
                anchor_id=anchor.anchor_id,
                parent_id=parent.parent_id,
                document_id=parent.document_id,
                ingestion_run_id=parent.ingestion_run_id,
                document_name=parent.document_name,
                chunk_index=parent.chunk_index,
                page_start=parent.page_start,
                page_end=parent.page_end,
                start_offset=start_offset,
                end_offset=end_offset,
                text=sliced_text,
            )
        )
    return tuple(slices), boundary_complete


def build_document_structure_index(
    parents: Sequence[Any],
) -> DocumentStructureIndex:
    """Build one canonical index from source-ordered active parent rows."""

    started_at = perf_counter()
    sources = sorted(
        (_source_parent(parent) for parent in parents),
        key=lambda item: (item.chunk_index, item.page_start or 0, item.parent_id),
    )
    if not sources:
        raise ValueError("Cannot build a document structure index without parents.")
    identities = {
        (source.document_id, source.ingestion_run_id) for source in sources
    }
    if len(identities) != 1:
        raise ValueError(
            "A DocumentStructureIndex must contain exactly one document and active run."
        )
    document_id, ingestion_run_id = next(iter(identities))

    raw_anchors: list[StructuralAnchor] = []
    for parent_order, source in enumerate(sources):
        raw_anchors.extend(
            _line_anchor_occurrences(source, parent_order=parent_order)
        )
    raw_anchors.sort(
        key=lambda item: (item.parent_order, item.char_offset, item.line_end_offset)
    )
    canonical = list(_deduplicate_continuation_anchors(raw_anchors))
    scoped_anchors: list[StructuralAnchor] = []
    for anchor in canonical:
        scope_id = _stable_structure_id("scope", anchor.anchor_id)
        scoped_anchors.append(replace(anchor, scope_id=scope_id))

    scopes: list[StructuralScope] = []
    for anchor_index, anchor in enumerate(scoped_anchors):
        boundary = _next_scope_boundary(scoped_anchors, anchor_index)
        slices, boundary_complete = _scope_slices(
            sources,
            anchor=anchor,
            boundary=boundary,
            scope_id=anchor.scope_id,
        )
        if boundary is None:
            end_parent = sources[-1]
            end_offset = len(end_parent.text)
            boundary_reason = "document_end"
        else:
            end_parent = sources[boundary.parent_order]
            end_offset = boundary.char_offset
            boundary_reason = "peer_or_higher_heading"
        if not slices:
            boundary_complete = False
        last_slice = slices[-1] if slices else None
        span = StructuralSpan(
            start_parent_id=anchor.parent_id,
            start_chunk_index=anchor.chunk_index,
            start_offset=anchor.char_offset,
            end_parent_id=end_parent.parent_id,
            end_chunk_index=end_parent.chunk_index,
            end_offset=end_offset,
            page_start=anchor.page_start,
            page_end=(last_slice.page_end if last_slice is not None else anchor.page_end),
            boundary_complete=boundary_complete,
            boundary_reason=(
                boundary_reason if boundary_complete else "source_order_gap"
            ),
        )
        current_level = anchor.structural_level or 100
        boundary_order = (
            boundary.source_order if boundary is not None else len(raw_anchors) + 1
        )
        child_anchor_ids = tuple(
            candidate.anchor_id
            for candidate in scoped_anchors[anchor_index + 1 :]
            if candidate.source_order < boundary_order
            and (
                (candidate.structural_level or 100) > current_level
                or _is_ordinal_subordinate(anchor, candidate)
            )
        )
        reason_code = (
            StructuralReasonCode.STRUCTURE_FOUND
            if boundary_complete
            else StructuralReasonCode.STRUCTURE_BOUNDARY_INCOMPLETE
        )
        scopes.append(
            StructuralScope(
                scope_id=anchor.scope_id,
                anchor=anchor,
                span=span,
                evidence_slices=slices,
                child_anchor_ids=child_anchor_ids,
                next_boundary_anchor_id=(
                    boundary.anchor_id if boundary is not None else None
                ),
                parent_count=len({item.parent_id for item in slices}),
                char_count=sum(len(item.text) for item in slices),
                reason_code=reason_code,
            )
        )

    source_text = "\x1e".join(source.text for source in sources)
    return DocumentStructureIndex(
        document_id=document_id,
        ingestion_run_id=ingestion_run_id,
        document_name=sources[0].document_name,
        anchors=tuple(scoped_anchors),
        scopes=tuple(scopes),
        raw_anchors=tuple(raw_anchors),
        parent_count=len(sources),
        rows_read=len(sources),
        source_char_count=sum(len(source.text) for source in sources),
        source_digest=hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        build_seconds=perf_counter() - started_at,
    )


def build_document_structure_indexes(
    parents: Sequence[Any],
) -> tuple[DocumentStructureIndex, ...]:
    """Build isolated indexes for every ``(document_id, active_run_id)``."""

    grouped: dict[tuple[str, str], list[Any]] = {}
    for parent in parents:
        document_id = str(getattr(parent, "document_id", "") or "")
        run_id = str(getattr(parent, "ingestion_run_id", "") or "")
        if not document_id or not run_id:
            continue
        grouped.setdefault((document_id, run_id), []).append(parent)
    return tuple(
        build_document_structure_index(grouped[key]) for key in sorted(grouped)
    )
