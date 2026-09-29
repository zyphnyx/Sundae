"""Generic, evidence-first answer specifications and record validation.

The query classifier still owns high-level routing (summary, comparison,
section lookup, and policy decisions).  This module owns the orthogonal
question: what shape of answer did the user request?  Record extraction is
therefore driven by a specification rather than by a domain-specific contract
such as ``name + position``.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from app.utils.query_intent import AnswerContract, QueryClassification, QueryIntent
from app.utils.text_normalization import normalize_known_ocr_artifacts


class AnswerShape(str, Enum):
    SCALAR = "scalar"
    RECORD = "record"
    RECORDS = "records"
    SUMMARY = "summary"
    COMPARISON = "comparison"


class ApplicationRequestKind(str, Enum):
    """One planning decision for natural-language application requests."""

    NONE = "none"
    AMBIGUOUS = "ambiguous"
    DOCUMENTS = "documents"
    ELIGIBILITY = "eligibility"
    PROCEDURE = "procedure"


_APPLICATION_CUE_RE = re.compile(
    r"สมัคร|ผู้สมัคร|ใบสมัคร|\b(?:application|apply|applying)\b",
    re.IGNORECASE,
)
_APPLICATION_COUNT_RE = re.compile(
    r"กี่\s*(?:ฉบับ|รายการ|อย่าง|ข้อ)?|\bhow\s+many\b",
    re.IGNORECASE,
)
_APPLICATION_CATEGORY_PATTERNS = (
    (
        ApplicationRequestKind.DOCUMENTS,
        re.compile(
            r"เอกสาร|หลักฐาน|สิ่งที่ต้องแนบ|"
            r"\b(?:documents?|paperwork|attachments?|supporting\s+materials?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        ApplicationRequestKind.ELIGIBILITY,
        re.compile(
            r"คุณสมบัติ|มีสิทธิ์|สิทธิ์สมัคร|"
            r"\b(?:qualifications?|eligibility|eligible)\b",
            re.IGNORECASE,
        ),
    ),
    (
        ApplicationRequestKind.PROCEDURE,
        re.compile(
            r"ขั้นตอน(?:การสมัคร|สมัคร)?|วิธี(?:การ)?สมัคร|ช่องทางสมัคร|"
            r"\b(?:steps?|procedure|process|how\s+to)\b",
            re.IGNORECASE,
        ),
    ),
)
_AMBIGUOUS_APPLICATION_NEED_RE = re.compile(
    r"(?:ต้อง|ควร)(?:การ)?\s*(?:มี|ใช้|เตรียม)?\s*อะไร(?:บ้าง)?|"
    r"\bwhat\b[^?]{0,80}\b(?:need(?:ed)?|required|prepare|ready)\b|"
    r"\b(?:need(?:ed)?|required)\b[^?]{0,80}\bwhat\b",
    re.IGNORECASE,
)
_UNSUPPORTED_APPLICATION_COLLECTION_RE = re.compile(
    r"ยกเว้น|เว้นแต่|เฉพาะ|ถ้า|หาก|กรณี|จากเอกสาร|จากประกาศ|"
    r"(?:และ|พร้อม)(?:อธิบาย|สรุป|เปรียบเทียบ|คำนวณ)|"
    r"\b(?:except|unless|only|if|when|from\s+(?:the\s+)?(?:other\s+)?"
    r"(?:document|manual|policy)|and\s+(?:explain|summarize|compare|calculate))\b",
    re.IGNORECASE,
)


def classify_application_request(text: str) -> ApplicationRequestKind:
    """Classify answer scope once; retrieval never reinterprets the query."""

    normalized = " ".join((text or "").split())
    if not normalized or not _APPLICATION_CUE_RE.search(normalized):
        return ApplicationRequestKind.NONE
    if _APPLICATION_COUNT_RE.search(normalized):
        return ApplicationRequestKind.NONE
    for kind, pattern in _APPLICATION_CATEGORY_PATTERNS:
        if pattern.search(normalized):
            return kind
    if _AMBIGUOUS_APPLICATION_NEED_RE.search(normalized):
        return ApplicationRequestKind.AMBIGUOUS
    return ApplicationRequestKind.NONE


def application_category_reply(text: str) -> ApplicationRequestKind:
    """Resolve only a bounded category reply to a prior application question."""

    normalized = " ".join((text or "").split()).strip(" .?!")
    normalized = re.sub(
        r"(?:ครับ|ค่ะ|คะ|จ้ะ|please)$",
        "",
        normalized,
        flags=re.IGNORECASE,
    ).strip()
    for kind, pattern in _APPLICATION_CATEGORY_PATTERNS:
        if pattern.fullmatch(normalized):
            return kind
    return ApplicationRequestKind.NONE


def supported_application_collection_request(text: str) -> bool:
    """Return whether the bounded category contract covers the whole request."""

    normalized = " ".join((text or "").split())
    return bool(normalized) and _UNSUPPORTED_APPLICATION_COLLECTION_RE.search(
        normalized
    ) is None


@dataclass(frozen=True, slots=True)
class RequestedField:
    """One user-requested field in a structured answer."""

    key: str
    description: str
    required: bool = False
    value_type: str = "string"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "description": self.description,
            "required": self.required,
            "value_type": self.value_type,
        }


@dataclass(frozen=True, slots=True)
class SemanticConstraint:
    """A meaning-bearing requirement independent from output fields.

    A field proves that a value occurs in the source.  A semantic constraint
    proves that the value belongs to the requested scope, qualifier, or
    relation.  Keeping these separate prevents a grounded name from being
    silently promoted to a grounded answer to a narrower question.
    """

    kind: str
    key: str
    value: str
    description: str
    aliases: tuple[str, ...] = ()
    required: bool = True

    @property
    def constraint_id(self) -> str:
        return f"{self.kind}.{self.key}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "key": self.key,
            "value": self.value,
            "description": self.description,
            "aliases": list(self.aliases),
            "required": self.required,
        }


@dataclass(frozen=True, slots=True)
class AnswerSpecification:
    """Server-owned description of the requested answer shape."""

    answer_shape: AnswerShape
    operation: str = "extract"
    cardinality: str = "one"
    record_type: str | None = None
    requested_fields: tuple[RequestedField, ...] = ()
    scope: Mapping[str, str] = field(default_factory=dict)
    qualifiers: tuple[SemanticConstraint, ...] = ()
    relations: tuple[SemanticConstraint, ...] = ()
    filters: tuple[str, ...] = ()
    # Complete answers are the safe default.  Callers must opt into partial
    # delivery from an explicit user request (or an explicitly constructed
    # compatibility spec); a missing field must not silently become optional.
    allow_partial: bool = False
    unsupported_qualifier_policy: str = "partial"
    max_records: int = 20
    confidence: float = 0.0
    planner_reason: str = "fallback"
    render_style: str = "generic"

    @property
    def is_records(self) -> bool:
        return self.answer_shape in {
            AnswerShape.RECORD,
            AnswerShape.RECORDS,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer_shape": self.answer_shape.value,
            "operation": self.operation,
            "cardinality": self.cardinality,
            "record_type": self.record_type,
            "requested_fields": [field.to_dict() for field in self.requested_fields],
            "scope": dict(self.scope),
            "qualifiers": [item.to_dict() for item in self.qualifiers],
            "relations": [item.to_dict() for item in self.relations],
            "filters": list(self.filters),
            "allow_partial": self.allow_partial,
            "unsupported_qualifier_policy": self.unsupported_qualifier_policy,
            "max_records": self.max_records,
            "confidence": self.confidence,
            "planner_reason": self.planner_reason,
            "render_style": self.render_style,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


def answer_spec_from_dict(payload: Mapping[str, Any]) -> AnswerSpecification:
    """Rebuild persisted planner state without reinterpreting user prose."""

    def constraints(name: str) -> tuple[SemanticConstraint, ...]:
        values = payload.get(name, ())
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            return ()
        result: list[SemanticConstraint] = []
        for value in values:
            if not isinstance(value, Mapping):
                continue
            result.append(SemanticConstraint(
                kind=str(value.get("kind") or ""),
                key=str(value.get("key") or ""),
                value=str(value.get("value") or ""),
                description=str(value.get("description") or value.get("value") or ""),
                aliases=tuple(str(item) for item in value.get("aliases", ()) if str(item)),
                required=bool(value.get("required", True)),
            ))
        return tuple(result)

    raw_fields = payload.get("requested_fields", ())
    fields = tuple(
        RequestedField(
            key=str(item.get("key") or ""),
            description=str(item.get("description") or ""),
            required=bool(item.get("required", False)),
            value_type=str(item.get("value_type") or "string"),
        )
        for item in raw_fields
        if isinstance(item, Mapping) and str(item.get("key") or "")
    )
    return AnswerSpecification(
        answer_shape=AnswerShape(str(payload.get("answer_shape") or "scalar")),
        operation=str(payload.get("operation") or "extract"),
        cardinality=str(payload.get("cardinality") or "one"),
        record_type=(str(payload["record_type"]) if payload.get("record_type") else None),
        requested_fields=fields,
        scope={str(key): str(value) for key, value in dict(payload.get("scope") or {}).items()},
        qualifiers=constraints("qualifiers"),
        relations=constraints("relations"),
        filters=tuple(str(value) for value in payload.get("filters", ()) if str(value)),
        allow_partial=bool(payload.get("allow_partial", False)),
        unsupported_qualifier_policy=str(payload.get("unsupported_qualifier_policy") or "partial"),
        max_records=int(payload.get("max_records", 20)),
        confidence=float(payload.get("confidence", 0.0)),
        planner_reason=str(payload.get("planner_reason") or "persisted"),
        render_style=str(payload.get("render_style") or "generic"),
    )


LITERAL_ANSWER_OPERATIONS = frozenset({"extract", "show", "list", "direct_structure"})


def is_literal_answer_spec(spec: AnswerSpecification | None) -> bool:
    """Return whether grounded evidence may be rendered without synthesis."""

    return spec is not None and spec.operation.casefold() in LITERAL_ANSWER_OPERATIONS


_NAMED_COLLECTION_COMMAND_RE = re.compile(
    r"\b(?:list|name|enumerate|show)\s+(?:all|every|the\s+complete)\s+"
    r"(?:(?P<count>[1-9][0-9]?|one|two|three|four|five|six|seven|eight)\s+"
    r"(?P<counted_label>[A-Za-z][A-Za-z -]{1,100}?\s+items?)"
    r"|(?P<label>(?:required|mandatory)\s+(?:[A-Za-z][A-Za-z -]{0,60}?\s+)?"
    r"(?:items?|documents?)))\b", re.IGNORECASE,
)


def supported_named_collection_request(query_text: str) -> bool:
    """The bounded shortcut must account for the entire original request."""
    matches = list(_NAMED_COLLECTION_COMMAND_RE.finditer(query_text))
    if len(matches) != 1:
        return False
    match = matches[0]
    prefix, suffix = query_text[:match.start()].strip(), query_text[match.end():].strip()
    label = match.group("counted_label") or match.group("label")
    return bool(
        re.fullmatch(
            r"(?:(?:which documents must I bring\?\s*)?"
            r"(?:(?:could|can|would) you\s*)?(?:please\s*)?)", prefix, re.IGNORECASE,
        )
        and re.fullmatch(r"[,.!?]*\s*(?:please)?[.!?]*", suffix, re.IGNORECASE)
        and not re.search(
            r"\b(?:and|or|with|without|from|in|of|before|after|except|excluding|only|if|unless|for)\b",
            label, re.IGNORECASE,
        )
    )


def explicit_named_collection(query_text: str) -> tuple[int | None, str] | None:
    """Recognize a named exhaustive collection without inventing its size."""
    # Detection deliberately retains unsupported tails. Binding and canonical
    # acceptance use the whole-request guard; generic fallback must not erase
    # an exclusion just because this shortcut cannot implement it.
    match = _NAMED_COLLECTION_COMMAND_RE.search(query_text)
    if match is None:
        return None
    if match.group("count"):
        count = match.group("count").casefold()
        words = {
            word: number
            for number, word in enumerate(
                ("one", "two", "three", "four", "five", "six", "seven", "eight"),
                1,
            )
        }
        return (int(count) if count.isdigit() else words[count], match.group("counted_label").strip())
    return (None, " ".join(match.group("label").split()))


def source_scope_ranges(query_text: str) -> tuple[tuple[int, int], ...]:
    """Locate source-container text without consuming later answer requests.

    Shared by answer planning and obligation compilation so a nested source
    title cannot become a facet in one layer and a requested field in another.
    """
    ranges = []
    markers = re.finditer(
        r"\b(?:in|within|from|under|according\s+to|per)\b(?!\s+\d{4})|"
        r"(?:ใน|ตาม)\s*(?:ตาราง|ทะเบียน|เอกสาร|มาตรฐาน|ประกาศ|คู่มือ|ฐานข้อมูล|นโยบาย|รายงาน|หมวด|บท|ส่วน|หัวข้อ)|"
        r"ตามต้นฉบับ", query_text, re.IGNORECASE,
    )
    for marker in markers:
        start = marker.start()
        tail = query_text[start:]
        if re.match(r"\b(?:in|within)\s+(?:what|which|how)\b|\b(?:in|within)\s+\d", tail, re.IGNORECASE):
            continue
        terminator = re.search(
            r"\s*,\s*(?=(?:what|which|who|when|where|how)\b)|"
            r"\s+(?:what|which|who|when|where|how)\b|"
            r"\s+(?:and|,|;|that|which|what|who|when|where|how)\s+"
            r"(?:what|which|who|when|where|how|report|tell|state|show|identify|specify|list|give)\b|"
            r"\s*(?:และ\s*(?:บอก|ระบุ|แสดง|รายงาน|มี|ขอ)|คือ|เท่าไร|เท่าไหร่)",
            tail, re.IGNORECASE,
        )
        end = start + terminator.start() if terminator else len(query_text)
        if end > start:
            ranges.append((start, end))
    return tuple(ranges)


def _summary_requested_fields(text: str) -> tuple[RequestedField, ...]:
    """Preserve explicitly requested facet surfaces before evidence planning."""
    marker = re.search(
        r"\b(?:include|including|cover|covering)\b|รวมถึง|ประกอบด้วย|พร้อม", text, re.IGNORECASE,
    )
    explicit_facets = marker is not None
    if marker is None:
        marker = _SUMMARY_OPERATION_RE.search(text)
    body = text[marker.end():] if marker else text
    for start, end in reversed(source_scope_ranges(body)):
        body = body[:start] + " " * (end - start) + body[end:]
    body = re.sub(r"^(?:of|about|the|this|ของ|เรื่อง|เกี่ยวกับ)\s+", "", body.strip(), flags=re.IGNORECASE)
    # 'between A and B' names a relationship, not two summary obligations.
    if not explicit_facets and re.search(r"\bbetween\b|ระหว่าง", body, re.IGNORECASE):
        return ()
    body = re.sub(r",?\s*\bexactly\s+(?:\d+|one|two|three|four|five|six|seven|eight)\s+\w+\s*$", "", body, flags=re.IGNORECASE)
    parts = tuple(p.strip(" ,;?.!:") for p in re.split(r"\s*(?:,|\band\b|และ)\s*", body, flags=re.IGNORECASE) if p.strip(" ,;?.!:"))
    if len(parts) < 2 and not explicit_facets:
        return ()
    # Do not truncate: the existing slot limit must reject an overflow.
    return tuple(RequestedField(key=part, description=part, required=True) for part in parts)


@dataclass(frozen=True, slots=True)
class FieldEvidence:
    source: int
    quote: str


@dataclass(frozen=True, slots=True)
class SemanticIssue:
    """A requested semantic constraint that was not explicitly satisfied."""

    kind: str
    key: str
    requested: str
    observed: str | None = None
    source: int | None = None
    quote: str | None = None
    reason: str = "unsupported"

    @property
    def constraint_id(self) -> str:
        return f"{self.kind}.{self.key}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "key": self.key,
            "requested": self.requested,
            "observed": self.observed,
            "source": self.source,
            "quote": self.quote,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class StructuredRecord:
    fields: Mapping[str, str | None]
    evidence: Mapping[str, FieldEvidence | None]
    semantic_evidence: Mapping[str, FieldEvidence | None] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class UnpairedValue:
    field: str
    value: str
    source: int


class StructuredCompletenessStatus(str, Enum):
    """Evidence-bounded completeness states for a structured result."""

    COMPLETE = "complete"
    PARTIAL_SUPPORTED = "partial_supported"
    INCOMPLETE_UNSAFE = "incomplete_unsafe"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class StructuredCompleteness:
    """Deterministic completeness evidence for a bounded record scope."""

    status: StructuredCompletenessStatus = StructuredCompletenessStatus.UNKNOWN
    expected_bounded_record_count: int | None = None
    returned_record_count: int = 0
    max_records_applied: bool = False
    partial_reason: str | None = None
    candidate_record_count: int | None = None
    deduplicated_record_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "expected_bounded_record_count": self.expected_bounded_record_count,
            "returned_record_count": self.returned_record_count,
            "max_records_applied": self.max_records_applied,
            "partial_reason": self.partial_reason,
            "candidate_record_count": self.candidate_record_count,
            "deduplicated_record_count": self.deduplicated_record_count,
        }


@dataclass(frozen=True, slots=True)
class StructuredValidationResult:
    """Validated extraction result and its quality state."""

    status: str
    records: tuple[StructuredRecord, ...] = ()
    unpaired_values: tuple[UnpairedValue, ...] = ()
    unsupported_constraints: tuple[SemanticIssue, ...] = ()
    missing_fields: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    completeness: StructuredCompleteness = field(default_factory=StructuredCompleteness)
    parsed_record_count: int = 0
    validated_record_count: int = 0
    rejected_record_count: int = 0
    deduplicated_record_count: int = 0
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RenderedRecordProof:
    """Source-owned proof for one server-rendered structured record line.

    The legacy record validator exposed only a boolean.  That was sufficient
    for a pass/fail gate, but it discarded the field-to-source relationship
    needed by canonical ClaimEvidence materialization.  Keep this proof
    deliberately small and immutable so the finalizer can rebuild evidence
    edges without reinterpreting model prose.
    """

    claim_text: str
    source_index: int
    field_values: tuple[tuple[str, str], ...]
    supporting_values: tuple[str, ...]
    identity: str | None = None

    @property
    def field_keys(self) -> tuple[str, ...]:
        return tuple(key for key, _value in self.field_values)


# These are semantic field families, not domain routes.  They allow common
# Thai/English paraphrases to converge on the same safe key while unknown
# requested fields still receive a dynamic key derived from their description.
_FIELD_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("name", ("ชื่อ", "รายชื่อ", "ใคร", "บุคคล", "ผู้แทน", "คน")),
    ("product", ("สินค้า", "ผลิตภัณฑ์", "product")),
    ("course", ("วิชา", "รายวิชา", "course")),
    ("project", ("โครงการ", "project")),
    ("event", ("กิจกรรม", "event")),
    ("company", ("บริษัท", "องค์กร", "หน่วยงาน", "company", "organization")),
    # ``owner`` is a separate semantic field.  Keeping ``ผู้รับผิดชอบ`` and
    # ``owner`` out of the role family prevents project records from being
    # silently planned as name/position pairs.
    ("role", ("ตำแหน่ง", "บทบาท", "หน้าที่", "role", "position")),
    ("price", ("ราคา", "ค่าบริการ", "มูลค่า", "price", "cost")),
    ("day", ("วันเรียน", "วันที่เรียน", "วัน", "day")),
    ("time", ("เวลา", "time")),
    ("room", ("ห้องเรียน", "ห้อง", "room")),
    ("owner", ("ผู้รับผิดชอบ", "เจ้าของ", "owner")),
    ("budget", ("งบประมาณ", "budget")),
    ("status", ("สถานะ", "status")),
    ("quota", ("โควตา", "โควต้า", "quota")),
    ("region", ("ภูมิภาค", "region")),
    ("queue", ("คิว", "queue")),
    ("target", ("เป้าหมาย", "target")),
    (
        "channel",
        ("ช่องทาง", "ช่องทางแจ้งเหตุ", "ช่องทางยกระดับ", "channel"),
    ),
    (
        "retention_period",
        ("ระยะเวลาเก็บรักษา", "อายุการเก็บ", "retention period", "retention"),
    ),
    ("effective_date", ("วันที่มีผล", "effective date")),
    ("revision", ("ฉบับ", "เวอร์ชัน", "revision", "revisions", "version", "versions")),
    ("condition", ("เงื่อนไข", "condition", "เงื่อนไขที่มีผล", "effective condition")),
    ("duration", ("ระยะเวลา", "duration", "term")),
    ("approval", ("การอนุมัติ", "approval", "approved", "ผู้อนุมัติ")),
    ("exception", ("ข้อยกเว้น", "exception", "exceptions")),
    ("heading", ("หัวข้อ", "heading", "section heading")),
    ("risk_tier", ("risk tier", "risk level", "ระดับความเสี่ยง", "ความเสี่ยง")),
    ("date", ("วันที่", "วันจัด", "วันเริ่ม", "date")),
    ("location", ("สถานที่", "ที่จัด", "สถานที่จัด", "location", "venue")),
    (
        "registration_number",
        ("เลขทะเบียน", "เลขจดทะเบียน", "เลขที่จดทะเบียน", "registration number"),
    ),
    ("missing_fields", ("ข้อมูลที่ขาด", "ส่วนที่ขาด", "ขาดข้อมูล", "missing")),
)

_FAMILY_DESCRIPTIONS: dict[str, str] = {
    "name": "ชื่อหรือรายการที่เป็นเจ้าของข้อมูล",
    "product": "ชื่อสินค้า",
    "course": "ชื่อรายวิชา",
    "project": "ชื่อโครงการ",
    "event": "ชื่อกิจกรรม",
    "company": "ชื่อบริษัทหรือองค์กร",
    "role": "ตำแหน่ง บทบาท หรือหน้าที่",
    "price": "ราคา หรือมูลค่า",
    "day": "วันที่หรือวันเรียน",
    "time": "เวลา",
    "room": "ห้องหรือห้องเรียน",
    "owner": "ผู้รับผิดชอบ",
    "budget": "งบประมาณ",
    "status": "สถานะ",
    "quota": "โควตาหรือขีดจำกัดของรายการ",
    "region": "ภูมิภาค",
    "queue": "คิว",
    "target": "เป้าหมายหรือระยะเวลาบริการ",
    "channel": "ช่องทาง",
    "retention_period": "ระยะเวลาเก็บรักษา",
    "effective_date": "วันที่มีผล",
    "revision": "ฉบับหรือ revision ของนโยบาย",
    "condition": "เงื่อนไขหรือเงื่อนไขที่มีผล",
    "duration": "ระยะเวลา",
    "approval": "การอนุมัติหรือผู้อนุมัติ",
    "exception": "ข้อยกเว้น",
    "heading": "หัวข้อหรือ heading",
    "risk_tier": "ระดับความเสี่ยง",
    "date": "วันที่จัดหรือวันที่เกี่ยวข้อง",
    "location": "สถานที่",
    "registration_number": "เลขทะเบียน",
    "missing_fields": "ข้อมูลหรือฟิลด์ที่ขาด",
}

_RECORD_CUE_RE = re.compile(
    r"แต่ละ|รายการ|รายชื่อ|ใคร|ใครบ้าง|ผู้ใด|บุคคลใด|พร้อม|ข้อมูลไม่ครบ|"
    r"แจกแจง|ชื่อ\s*(?:และ|กับ)|"
    r"\b(?:record|item|entry|row)\s+(?:id|identifier|number|no\.?)\b|"
    r"\b(?:record|item|entry|row)\s+[A-Za-z0-9][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*\b|"
    r"\b(?:record|item|entry|row)s?\s+(?:is|are|has|have|with)\b|"
    r"\b(?:each|list|who|which|with|per)\b",
    re.IGNORECASE,
)
_MANY_CUE_RE = re.compile(
    r"บ้าง|แต่ละ|รายชื่อ|หลาย|แจกแจง|ใคร|ใครบ้าง|ผู้ใด|บุคคลใด|รายการใด|"
    r"\b(?:each|list|who|all|records)\b",
    re.IGNORECASE,
)
_TEMPORAL_RECORD_SCOPE_RE = re.compile(
    r"\b(?:record|records|item|items|entry|entries)\s+"
    r"(?:created|updated|issued|effective|valid)\s+"
    r"(?:on\s+or\s+(?:after|before)|after|before|in|during)\s+"
    r"(?:\d{4}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?|[A-Za-z]+\s+\d{4})\b|"
    r"(?:รายการ|ระเบียน|ข้อมูล|เอกสาร)\s*(?:ที่)?\s*"
    r"(?:สร้าง|จัดทำ|ออก|มีผล|ใช้ได้)\s*"
    r"(?:ตั้งแต่|ก่อน|หลัง|ในปี|ใน)\s*[0-9๐-๙]{2,4}",
    re.IGNORECASE,
)
_FIELD_SEPARATOR_RE = re.compile(r"(?:พร้อม|และ|กับ|รวมถึง|with|and|&|,|/)", re.IGNORECASE)
_FIELD_REQUEST_RE = re.compile(
    r"(?:มี|พร้อม|และ|กับ|รวมถึง|ประกอบด้วย|ระบุ|แสดง|with|and)\s*"
    r"(?P<tail>[^?]+?)(?=\s*(?:อะไร|ใด|บ้าง|เท่าไร|เท่าไหร่|which|what|$))",
    re.IGNORECASE,
)
_ENGLISH_WHICH_FIELDS_RE = re.compile(
    r"\bwhich\s+(?P<fields>[^?]+?)\s+"
    r"(?:belong(?:s)?|are|is|have|has)\b",
    re.IGNORECASE,
)
_RECORD_DESCRIPTOR_PHRASE_RE = re.compile(
    r"^(?:(?:the|a|an|each|any)\s+)?"
    r"(?:[A-Za-z0-9_-]+\s+){0,4}"
    r"(?:record|records|item|items|entry|entries|row|rows)"
    r"(?:\s+(?:id|identifier|number|no\.?))?$",
    re.IGNORECASE,
)
_SCOPE_RE = re.compile(
    r"(?:จาก|ของ|ฝั่ง|ในส่วน(?:ของ)?|สำหรับ|from|of|for)\s+"
    r"(?P<scope>[^?;,]+?)"
    r"(?=\s+(?:พร้อม|และ|กับ|แต่ละ|มี|ที่|ซึ่ง|with|and)\b|[?;,]|$)",
    re.IGNORECASE,
)
_FILTER_INCOMPLETE_RE = re.compile(
    r"(?:ข้อมูลไม่ครบ|ไม่ครบ|ขาดข้อมูล|missing|incomplete)",
    re.IGNORECASE,
)
_PARTIAL_REQUEST_RE = re.compile(
    r"\b(?:partial|available|what\s+you\s+can\s+find|if\s+available|"
    r"some\s+results|best\s+effort)\b|"
    r"เท่าที่มี|เฉพาะที่พบ|ถ้ามี|บางส่วน|ผลลัพธ์ที่พบ",
    re.IGNORECASE,
)
_ENGLISH_REGION_SCOPE_RE = re.compile(
    r"\b(?:the\s+)?(?P<scope>[A-Za-z][A-Za-z0-9_-]{1,48})\s+region\b",
    re.IGNORECASE,
)

# Answer operations describe what the caller wants done with already-grounded
# evidence.  They deliberately do not mention document structure: LocatorPlan
# owns where evidence comes from, while this module owns how it is answered.
_SUMMARY_OPERATION_RE = re.compile(
    r"(?:สรุป|ย่อความ|ใจความสำคัญ|สาระสำคัญ|"
    r"\b(?:summari[sz]e|summary|overview|recap)\b)",
    re.IGNORECASE,
)
_EXPLAIN_OPERATION_RE = re.compile(
    r"(?:อธิบาย|ขยายความ|แจกแจง|หมายความว่า|เกี่ยวกับอะไร|จำกัดอะไร|"
    r"กำหนดอะไร|มีผลอย่างไร|เพราะอะไร|ทำไม|"
    r"\b(?:explain|describe|elaborate|what does|how does|why)\b|"
    r"\bwhat\s+(?:is|are)\s+(?:this|the|a|an)\s+.+\s+about\b)",
    re.IGNORECASE,
)
_ANALYZE_OPERATION_RE = re.compile(
    r"(?:วิเคราะห์|ประเมิน|ตีความ|\b(?:analy[sz]e|assess|evaluate|interpret)\b)",
    re.IGNORECASE,
)
_LITERAL_OPERATION_RE = re.compile(
    r"(?:แสดง|คัดลอก|คัดข้อความ|ยกข้อความ|ขอข้อความทั้งหมดของ|อ่านข้อความ|ถอดข้อความ|"
    r"กล่าว(?:ไว้)?ว่า(?:อะไร|อย่างไร|ยังไง)(?:บ้าง)?|"
    r"ระบุ(?:ไว้)?ว่า(?:อะไร|อย่างไร|ยังไง)(?:บ้าง)?|"
    r"เขียน(?:ไว้)?ว่า(?:อะไร|อย่างไร|ยังไง)(?:บ้าง)?|"
    r"\b(?:show|display|extract|quote|list|transcribe)\b)",
    re.IGNORECASE,
)
_OPEN_QUESTION_RE = re.compile(
    r"(?:อะไร|อย่างไร|เพราะเหตุใด|เหตุใด|\b(?:what|how|why|which|where)\b)",
    re.IGNORECASE,
)


def _infer_answer_operation(
    text: str,
    classification: QueryClassification,
) -> str:
    """Infer an answer operation independently from structural location."""

    if classification.intent is QueryIntent.COMPARISON:
        return "compare"
    if _SUMMARY_OPERATION_RE.search(text):
        return "summarize"
    if _ANALYZE_OPERATION_RE.search(text):
        return "analyze"
    if _LITERAL_OPERATION_RE.search(text):
        return "extract"
    if _EXPLAIN_OPERATION_RE.search(text):
        return "explain"
    if classification.intent is QueryIntent.DOCUMENT_SUMMARY:
        return "summarize"
    if (
        classification.intent is QueryIntent.SECTION_LOOKUP
        and _OPEN_QUESTION_RE.search(text)
    ):
        return "explain"
    return "extract"


def _explicit_partial_requested(text: str) -> bool:
    return bool(_PARTIAL_REQUEST_RE.search(text or ""))


def _compact(text: str) -> str:
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", (text or "").casefold())


_RECORD_SEPARATOR = "\x00"


def _record_skeleton(text: str) -> str:
    """Fold harmless layout noise while preserving lexical boundaries.

    The older ``_compact`` helper is intentionally broad because it is also
    used by query planning.  Structured evidence needs a stricter variant:
    punctuation, bullets, repeated whitespace, soft hyphens, and NBSPs may be
    ignored, but adjacent lexical characters must remain distinguishable so
    ``ประธาน`` cannot match ``รองประธาน`` and ``119`` cannot match ``1199``.
    """

    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = normalized.replace("\u00ad", "")
    normalized = normalized.replace("\u00a0", " ")
    normalized = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", normalized)
    parts: list[str] = []
    pending_separator = False
    for character in normalized.casefold():
        category = unicodedata.category(character)
        lexical = character.isalnum() or category.startswith("M")
        if lexical:
            if pending_separator and parts and parts[-1] != _RECORD_SEPARATOR:
                parts.append(_RECORD_SEPARATOR)
            parts.append(character)
            pending_separator = False
        else:
            pending_separator = True
    return "".join(parts).strip(_RECORD_SEPARATOR)


@dataclass(frozen=True, slots=True)
class _RecordEvidenceMatch:
    start: int
    end: int
    line_start: int
    line_end: int


def _record_skeleton_with_lines(text: str) -> tuple[str, tuple[int, ...]]:
    """Return a folded source plus the source line owning each character."""

    raw_lines = str(text or "").splitlines() or [str(text or "")]
    pieces: list[str] = []
    owners: list[int] = []
    for line_index, raw_line in enumerate(raw_lines):
        folded = _record_skeleton(raw_line)
        if folded:
            pieces.append(folded)
            owners.extend([line_index] * len(folded))
        if line_index < len(raw_lines) - 1:
            if pieces and pieces[-1] != _RECORD_SEPARATOR:
                pieces.append(_RECORD_SEPARATOR)
                owners.append(line_index)
    return "".join(pieces), tuple(owners)


def _record_negation_prefix(skeleton: str, start: int) -> bool:
    """Reject a value matched only inside an explicitly negated phrase."""

    prefix = skeleton[:start].rstrip(_RECORD_SEPARATOR)
    if not prefix:
        return False
    for marker in (
        "not",
        "no",
        "ไม่",
        "มิใช่",
        "มิได้",
        "ไม่มี",
        "ห้าม",
        "ยกเว้น",
    ):
        marker_skeleton = _record_skeleton(marker)
        if prefix == marker_skeleton or prefix.endswith(
            _RECORD_SEPARATOR + marker_skeleton
        ):
            return True
    return False


def _record_find_matches(
    source: str,
    needle: str,
    *,
    reject_negated: bool = True,
    require_boundary: bool = True,
) -> tuple[_RecordEvidenceMatch, ...]:
    """Find source-owned occurrences with safe lexical boundaries."""

    skeleton, owners = _record_skeleton_with_lines(source)
    needle_skeleton = _record_skeleton(needle)
    needle_chars = [
        character
        for character in needle_skeleton
        if character != _RECORD_SEPARATOR
    ]
    if not skeleton or not needle_chars:
        return ()
    # ``separator*`` between lexical characters allows line wrapping and
    # punctuation inside a quote (for example ``1,199``) without erasing the
    # lexical boundaries used by the checks below.
    pattern = ("[" + re.escape(_RECORD_SEPARATOR) + "]*").join(
        re.escape(character) for character in needle_chars
    )
    matches: list[_RecordEvidenceMatch] = []
    for match in re.finditer(pattern, skeleton):
        start = match.start()
        end = match.end()
        while end > start and skeleton[end - 1] == _RECORD_SEPARATOR:
            end -= 1
        if require_boundary:
            before = skeleton[start - 1] if start > 0 else _RECORD_SEPARATOR
            after = skeleton[end] if end < len(skeleton) else _RECORD_SEPARATOR
            if before != _RECORD_SEPARATOR or after != _RECORD_SEPARATOR:
                continue
            if reject_negated and _record_negation_prefix(skeleton, start):
                continue
        if not owners or end <= start:
            continue
        matches.append(
            _RecordEvidenceMatch(
                start=start,
                end=end,
                line_start=owners[start],
                line_end=owners[end - 1],
            )
        )
    return tuple(matches)


def _record_text_supported(
    source: str,
    value: str,
    *,
    reject_negated: bool = True,
    require_boundary: bool = True,
) -> bool:
    return bool(
        _record_find_matches(
            source,
            value,
            reject_negated=reject_negated,
            require_boundary=require_boundary,
        )
    )


def _coerce_source_index(value: Any) -> int | None:
    """Accept only an integral source ID from the final context map."""

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    if isinstance(value, str) and not re.fullmatch(r"[+-]?\d+", value.strip()):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _stable_dynamic_key(description: str) -> str:
    compact = _compact(description)
    if not compact:
        return "field"
    digest = hashlib.sha1(compact.encode("utf-8")).hexdigest()[:8]
    return f"field_{digest}"


def _field_alias_offset(text: str, alias: str) -> int:
    """Return a compact offset without matching ASCII aliases inside words."""

    normalized = " ".join((text or "").split())
    normalized_alias = " ".join((alias or "").split())
    alias_compact = _compact(normalized_alias)
    if not alias_compact:
        return -1
    if re.fullmatch(r"[A-Za-z0-9]+(?:\s+[A-Za-z0-9]+)*", normalized_alias):
        alias_pattern = r"\s+".join(
            re.escape(part) for part in normalized_alias.split()
        )
        match = re.search(
            rf"(?<![A-Za-z0-9]){alias_pattern}(?![A-Za-z0-9])",
            normalized,
            re.IGNORECASE,
        )
        return len(_compact(normalized[: match.start()])) if match else -1
    return _compact(normalized).find(alias_compact)


def _family_for_phrase(phrase: str) -> str | None:
    compact = _compact(phrase)
    if not compact:
        return None
    # Longest aliases first prevents ``วัน`` from winning over ``วันเรียน``.
    matches: list[tuple[int, str]] = []
    for family, aliases in _FIELD_FAMILIES:
        for alias in aliases:
            alias_compact = _compact(alias)
            if alias_compact and _field_alias_offset(phrase, alias) >= 0:
                matches.append((len(alias_compact), family))
    return max(matches, default=(0, None))[1]


def _field_from_phrase(phrase: str, *, required: bool = False) -> RequestedField | None:
    cleaned = " ".join((phrase or "").split()).strip(" \t\r\n:;,.?()[]{}")
    if not cleaned:
        return None
    family = _family_for_phrase(cleaned)
    if family is None:
        key = _stable_dynamic_key(cleaned)
        description = cleaned
    else:
        key = family
        description = _FAMILY_DESCRIPTIONS[family]
    return RequestedField(key=key, description=description, required=required)


def _rendered_field_aliases(field: RequestedField) -> tuple[str, ...]:
    """Return bounded labels that can own a rendered field value."""

    aliases: list[str] = [field.key, field.description]
    family = field.key.casefold()
    for family_key, family_aliases in _FIELD_FAMILIES:
        if family_key == family:
            aliases.extend(family_aliases)
            break
    if family in {"item", "record", "record_id", "identifier", "id"}:
        aliases.extend(("record id", "record", "item", "id", "รหัส", "รายการ"))
    return tuple(dict.fromkeys(alias for alias in aliases if alias.strip()))


def _rendered_field_key(
    label: str,
    fields: Sequence[RequestedField],
) -> str | None:
    """Map one model-rendered label to exactly one requested field."""

    label_key = _compact(label)
    if not label_key:
        return None
    matches: list[str] = []
    for field in fields:
        if any(
            _compact(alias) == label_key
            or _compact(alias) in label_key
            or label_key in _compact(alias)
            for alias in _rendered_field_aliases(field)
        ):
            matches.append(field.key)
            continue
        if _family_for_phrase(label) == field.key:
            matches.append(field.key)
    unique = tuple(dict.fromkeys(matches))
    return unique[0] if len(unique) == 1 else None


def _source_field_value_supported(
    source: str,
    value: str,
    field: RequestedField,
) -> bool:
    """Require a value to occur under its declared source field label."""

    value_key = _record_skeleton(value)
    if not value_key:
        return False
    aliases = tuple(
        _record_skeleton(alias)
        for alias in _rendered_field_aliases(field)
        if _record_skeleton(alias)
    )
    lines = str(source or "").splitlines() or [str(source or "")]
    normalized_lines = [
        _record_skeleton(normalize_known_ocr_artifacts(line))
        for line in lines
    ]
    for line_index, line in enumerate(normalized_lines):
        if not line or value_key not in line:
            continue
        value_offset = line.find(value_key)
        if any(
            alias in line and line.find(alias) <= value_offset
            for alias in aliases
        ):
            return True
        if line_index > 0:
            previous = normalized_lines[line_index - 1]
            if any(alias in previous for alias in aliases):
                return True
    return False


def _identity_field(text: str) -> RequestedField | None:
    normalized = text.casefold()
    # ``record``/``item`` names the source-owned identifier unless the user
    # explicitly asks for a person's or customer's name.  Treating every
    # ``which`` question as a name field caused structured extraction to bind
    # a customer value where the requested record ID was the actual key.
    if re.search(r"\b(?:record|item)\b", normalized, re.IGNORECASE) and not re.search(
        r"\b(?:name|names|who|customer)\b|ชื่อ|รายชื่อ|ใคร",
        normalized,
        re.IGNORECASE,
    ):
        return RequestedField(
            key="item",
            description="รหัสหรือชื่อรายการต้นทาง",
            required=True,
        )
    if re.search(
        r"\u0e1c\u0e39\u0e49\u0e43\u0e14|\u0e17\u0e48\u0e32\u0e19\u0e43\u0e14",
        normalized,
    ):
        return RequestedField(
            key="name",
            description=_FAMILY_DESCRIPTIONS["name"],
            required=True,
        )
    for family in ("product", "course", "project", "event", "company"):
        aliases = dict(_FIELD_FAMILIES)[family]
        if any(_compact(alias) in _compact(normalized) for alias in aliases):
            return RequestedField(
                key=family,
                description=_FAMILY_DESCRIPTIONS[family],
                required=True,
            )
    which_fields = _ENGLISH_WHICH_FIELDS_RE.search(normalized)
    if which_fields is not None and re.search(
        r"\band\b",
        which_fields.group("fields"),
        re.IGNORECASE,
    ):
        # ``Which queue and target ...`` asks for the named columns, not for
        # an extra synthetic ``name`` field. The dynamic field extractor owns
        # those column labels below.
        return None
    if re.search(r"ชื่อ|รายชื่อ|\bname(?:s)?\b|ใคร|บุคคล|ผู้แทน|คน|who|which|list", normalized, re.IGNORECASE):
        return RequestedField(
            key="name",
            description=_FAMILY_DESCRIPTIONS["name"],
            required=True,
        )
    if re.search(r"รายการ|item|record", normalized, re.IGNORECASE):
        return RequestedField(
            key="item",
            description="ชื่อรายการ",
            required=True,
        )
    return None


def _extract_known_fields(text: str) -> list[RequestedField]:
    found: list[tuple[int, int, RequestedField]] = []
    normalized = " ".join(text.split())
    for family, aliases in _FIELD_FAMILIES:
        best: tuple[int, str] | None = None
        for alias in aliases:
            alias_compact = _compact(alias)
            offset = _field_alias_offset(normalized, alias)
            if offset >= 0 and (best is None or len(alias_compact) > len(best[1])):
                best = (offset, alias)
        if best is not None:
            alias_length = len(_compact(best[1]))
            found.append(
                (
                    best[0],
                    alias_length,
                    RequestedField(
                        key=family,
                        description=_FAMILY_DESCRIPTIONS[family],
                        required=False,
                    ),
                )
            )
    selected: list[tuple[int, int, RequestedField]] = []
    for offset, length, field in sorted(found, key=lambda item: (-item[1], item[0])):
        if any(
            existing_offset <= offset
            and offset + length <= existing_offset + existing_length
            for existing_offset, existing_length, _ in selected
        ):
            continue
        selected.append((offset, length, field))
    return [field for _, _, field in sorted(selected, key=lambda item: item[0])]


_FILTER_FIELD_CLAUSE_RE = re.compile(
    r"\b(?:with|where|having|has|whose)\b(?P<body>[^?;]+?)(?=,|\?|$)|"
    r"(?:ที่มี)\s*(?P<thai_body>[^?;,]+?)(?=,|\?|$)",
    re.IGNORECASE,
)
_FILTER_FIELD_FILLER_RE = re.compile(
    r"\b(?:the|a|an|record|records|item|items|entry|entries|row|rows|"
    r"and|or|that|which|what|who|when|where|how|is|are|was|were|"
    r"does|do|its|their)\b",
    re.IGNORECASE,
)


def _filter_field_keys(text: str) -> frozenset[str]:
    """Identify fields used with a concrete predicate value, not projection."""

    keys: set[str] = set()
    for clause in _FILTER_FIELD_CLAUSE_RE.finditer(text):
        body = clause.group("body") or clause.group("thai_body") or ""
        for segment in re.split(r"\s+(?:and|or)\s+|[,;]", body, flags=re.IGNORECASE):
            if re.match(r"^\s*(?:what|which|who|when|where|how)\b", segment, re.IGNORECASE):
                continue
            fields = _extract_known_fields(segment)
            if len(fields) != 1:
                continue
            field = fields[0]
            residual = segment
            aliases = dict(_FIELD_FAMILIES).get(field.key, ())
            for alias in aliases:
                residual = re.sub(re.escape(alias), " ", residual, flags=re.IGNORECASE)
            residual = _FILTER_FIELD_FILLER_RE.sub(" ", residual)
            residual = " ".join(residual.split()).strip(" .:?-_")
            if residual:
                keys.add(field.key)
    return frozenset(keys)


def _dedupe_fields(fields: Iterable[RequestedField]) -> tuple[RequestedField, ...]:
    output: list[RequestedField] = []
    seen: set[str] = set()
    for item in fields:
        if item.key in seen:
            continue
        seen.add(item.key)
        output.append(item)
    return tuple(output)


def _extract_dynamic_fields(
    text: str,
    *,
    known_keys: set[str],
) -> list[RequestedField]:
    """Keep explicitly requested, previously unseen field phrases.

    The planner deliberately does not maintain a domain registry.  When a
    question asks for a field outside the common semantic families, the
    phrase becomes a stable opaque key and remains visible in the spec for
    the model and validator to handle.
    """

    dynamic: list[RequestedField] = []

    def add_phrase(phrase: str) -> None:
        cleaned = re.sub(
            r"^(?:แต่ละ|รายการ|รายชื่อ|ข้อมูล|บุคคล|คน|ของ|the|a)\s+",
            "",
            phrase.strip(),
            flags=re.IGNORECASE,
        ).strip(" \t\r\n:;,.?()[]{}")
        if not cleaned or len(cleaned) > 80:
            return
        # In English ``which`` questions the phrase before ``has/is/are``
        # is often the record subject (for example ``staff record`` or
        # ``record ID``), not another requested column.  Treating that
        # descriptor as a dynamic field creates a synthetic required slot
        # which makes an otherwise valid source-owned record impossible to
        # complete.  Keep genuine unknown column phrases, but never promote
        # a bounded record/row/item descriptor into one.
        if _RECORD_DESCRIPTOR_PHRASE_RE.fullmatch(cleaned):
            return
        if cleaned.casefold() in {
            "\u0e1c\u0e39\u0e49",
            "\u0e1c\u0e39\u0e49\u0e43\u0e14",
            "\u0e17\u0e48\u0e32\u0e19",
            "\u0e17\u0e48\u0e32\u0e19\u0e43\u0e14",
            "record",
            "records",
            "item",
            "items",
            "person",
            "people",
        }:
            return
        field = _field_from_phrase(cleaned, required=True)
        if field is None or field.key in known_keys:
            return
        # If a phrase contains a known semantic alias, the known field
        # already owns it; only retain genuinely new descriptions.
        if _family_for_phrase(cleaned) is not None:
            return
        dynamic.append(field)
        known_keys.add(field.key)

    for match in _FIELD_REQUEST_RE.finditer(text):
        tail = match.group("tail")
        for phrase in _FIELD_SEPARATOR_RE.split(tail):
            add_phrase(phrase)

    # English table questions frequently put the requested columns directly
    # after ``which`` rather than using ``with``/``and`` field grammar.
    for match in _ENGLISH_WHICH_FIELDS_RE.finditer(text):
        for phrase in re.split(
            r"\s+and\s+|\s*,\s*",
            match.group("fields"),
            flags=re.IGNORECASE,
        ):
            add_phrase(phrase)
    return dynamic


_SCOPE_PREFIXES = (
    "\u0e08\u0e32\u0e01",       # จาก
    "\u0e02\u0e2d\u0e07",       # ของ
    "\u0e1d\u0e31\u0e48\u0e07",     # ฝั่ง
    "\u0e43\u0e19\u0e2a\u0e48\u0e27\u0e19",  # ในส่วน
    "\u0e2a\u0e33\u0e2b\u0e23\u0e31\u0e1a",  # สำหรับ
    "from",
    "of",
    "for",
)
_SCOPE_STOPS = (
    "\u0e1e\u0e23\u0e49\u0e2d\u0e21",    # พร้อม
    "\u0e41\u0e25\u0e30",    # และ
    "\u0e01\u0e31\u0e1a",     # กับ
    "\u0e41\u0e15\u0e48\u0e25\u0e30",  # แต่ละ
    "\u0e21\u0e35",          # มี
    "\u0e17\u0e35\u0e48",      # ที่
    "\u0e0b\u0e36\u0e48\u0e07",    # ซึ่ง
    "with",
    "and",
)
_SEMANTIC_SCOPE_RE = re.compile(
    r"(?:"
    + "|".join(re.escape(item) for item in _SCOPE_PREFIXES)
    + r")\s*(?P<scope>[^?;,]+?)"
    + r"(?=\s*(?:"
    + "|".join(re.escape(item) for item in _SCOPE_STOPS)
    + r")|[?;,]|$)",
    re.IGNORECASE,
)


_LEADING_ORGANIZATION_SCOPE_RE = re.compile(
    r"^(?P<scope>[^?;,]+?)"
    r"(?=\s*(?:\u0e21\u0e35|\u0e43\u0e04\u0e23|\u0e1c\u0e39\u0e49\u0e43\u0e14|"
    r"\u0e23\u0e32\u0e22\u0e0a\u0e37\u0e48\u0e2d|who|which|what|has|are|is)\b)",
    re.IGNORECASE,
)
_ORGANIZATION_SCOPE_HINTS = (
    "\u0e21\u0e2b\u0e32\u0e27\u0e34\u0e17\u0e22\u0e32\u0e25\u0e31\u0e22",  # มหาวิทยาลัย
    "\u0e1a\u0e23\u0e34\u0e29\u0e31\u0e17",  # บริษัท
    "\u0e2d\u0e07\u0e04\u0e4c\u0e01\u0e23",  # องค์กร
    "\u0e2b\u0e19\u0e48\u0e27\u0e22\u0e07\u0e32\u0e19",  # หน่วยงาน
    "\u0e2a\u0e16\u0e32\u0e1a\u0e31\u0e19",  # สถาบัน
    "university",
    "company",
    "organization",
    "institute",
)


_DEICTIC_SCOPE_VALUES = frozenset(
    {
        "นี้",
        "นั้น",
        "ดังกล่าว",
        "ส่วนนี้",
        "ส่วนดังกล่าว",
        "this",
        "that",
        "aforementioned",
    }
)


def _is_deictic_scope(value: str) -> bool:
    compact = _compact(value)
    return not compact or compact in {
        _compact(item) for item in _DEICTIC_SCOPE_VALUES
    }


def _extract_scope(text: str) -> dict[str, str]:
    scopes: dict[str, str] = {}
    # Accept both ``จาก X`` and Thai text without a space, such as ``จากX``.
    for match in _SEMANTIC_SCOPE_RE.finditer(text):
        value = " ".join(match.group("scope").split()).strip(" -–—")
        if value and len(value) <= 120 and not _is_deictic_scope(value):
            scopes["organization"] = value
            break
    if not scopes:
        match = _ENGLISH_REGION_SCOPE_RE.search(text)
        if match:
            value = " ".join(match.group("scope").split()).strip(" -–—")
            if value and not _is_deictic_scope(value):
                scopes["region"] = value
    if not scopes:
        match = _LEADING_ORGANIZATION_SCOPE_RE.search(text)
        if match:
            value = " ".join(match.group("scope").split()).strip(" -â€“â€”")
            compact = _compact(value)
            if (
                value
                and len(value) <= 120
                and not _is_deictic_scope(value)
                and any(_compact(hint) in compact for hint in _ORGANIZATION_SCOPE_HINTS)
            ):
                scopes["organization"] = value
    return scopes


_SEMANTIC_QUALIFIER_FAMILIES: dict[str, tuple[str, ...]] = {
    "role_type": (
        "\u0e2d\u0e32\u0e08\u0e32\u0e23\u0e22\u0e4c",      # อาจารย์
        "\u0e1c\u0e39\u0e49\u0e1a\u0e23\u0e34\u0e2b\u0e32\u0e23",  # ผู้บริหาร
        "\u0e1e\u0e19\u0e31\u0e01\u0e07\u0e32\u0e19",      # พนักงาน
        "\u0e40\u0e08\u0e49\u0e32\u0e2b\u0e19\u0e49\u0e32\u0e17\u0e35\u0e48", # เจ้าหน้าที่
        "\u0e19\u0e31\u0e01\u0e28\u0e36\u0e01\u0e29\u0e32",      # นักศึกษา
        "\u0e1a\u0e38\u0e04\u0e25\u0e32\u0e01\u0e23",        # บุคลากร
        "\u0e01\u0e23\u0e23\u0e21\u0e01\u0e32\u0e23",        # กรรมการ
        "\u0e1c\u0e39\u0e49\u0e41\u0e17\u0e19",            # ผู้แทน
        "faculty",
        "executive",
        "employee",
        "staff",
        "student",
        "representative",
    ),
}
_SEMANTIC_RELATION_FAMILIES: dict[str, tuple[str, ...]] = {
    "participation": (
        "\u0e21\u0e32\u0e17\u0e33\u0e07\u0e32\u0e19",       # มาทำงาน
        "\u0e40\u0e02\u0e49\u0e32\u0e23\u0e48\u0e27\u0e21",       # เข้าร่วม
        "\u0e23\u0e48\u0e27\u0e21\u0e07\u0e32\u0e19",         # ร่วมงาน
        "\u0e1c\u0e39\u0e49\u0e40\u0e02\u0e49\u0e32\u0e23\u0e48\u0e27\u0e21", # ผู้เข้าร่วม
        "\u0e17\u0e33\u0e07\u0e32\u0e19",                 # ทำงาน
        "participated",
        "attended",
        "worked",
    ),
    "approval": (
        "\u0e40\u0e1b\u0e47\u0e19\u0e1c\u0e39\u0e49\u0e2d\u0e19\u0e38\u0e21\u0e31\u0e15\u0e34", # เป็นผู้อนุมัติ
        "\u0e1c\u0e39\u0e49\u0e2d\u0e19\u0e38\u0e21\u0e31\u0e15\u0e34",       # ผู้อนุมัติ
        "\u0e2d\u0e19\u0e38\u0e21\u0e31\u0e15\u0e34",                 # อนุมัติ
        "approver",
        "approved",
    ),
}


def _extract_semantic_constraints(
    text: str,
) -> tuple[tuple[SemanticConstraint, ...], tuple[SemanticConstraint, ...]]:
    """Extract semantic requirements without turning them into output fields."""

    normalized = " ".join((text or "").split())

    def extract(
        families: Mapping[str, tuple[str, ...]],
        kind: str,
        description: str,
    ) -> tuple[SemanticConstraint, ...]:
        constraints: list[SemanticConstraint] = []
        for key, aliases in families.items():
            matches = [
                match
                for alias in aliases
                for match in re.finditer(re.escape(alias), normalized, re.IGNORECASE)
            ]
            if not matches:
                continue
            match = min(matches, key=lambda item: (item.start(), -len(item.group(0))))
            value = " ".join(match.group(0).split())
            constraints.append(
                SemanticConstraint(
                    kind=kind,
                    key=key,
                    value=value,
                    description=description,
                    aliases=tuple(
                        alias
                        for alias in aliases
                        if alias.casefold() != value.casefold()
                    ),
                )
            )
        return tuple(constraints)

    return (
        extract(_SEMANTIC_QUALIFIER_FAMILIES, "qualifier", "entity qualifier"),
        extract(
            _SEMANTIC_RELATION_FAMILIES,
            "relation",
            "entity relation or event predicate",
        ),
    )


def _infer_record_type(text: str) -> str | None:
    compact = _compact(text)
    if re.search(r"\b(?:case|case\s+intake)\s+records?\b", text, re.IGNORECASE):
        return "case"
    if re.search(r"\b(?:staff|personnel)\s+records?\b|บุคลากร", text, re.IGNORECASE):
        return "staff"
    for family in ("product", "course", "project", "event", "company"):
        if any(_compact(alias) in compact for alias in dict(_FIELD_FAMILIES)[family]):
            return family
    if any(token in compact for token in ("บุคคล", "ผู้แทน", "อาจารย์", "วิทยากร", "กรรมการ", "ใคร")):
        return "person"
    return None


def _is_generic_record_question(text: str, classification: QueryClassification) -> bool:
    if classification.intent is QueryIntent.SECTION_LOOKUP:
        # Structural questions such as ``Which section contains ...`` may
        # mention a column/page/heading and must stay on the bounded structural
        # route rather than becoming an arbitrary record schema.
        return False
    if classification.answer_contract is AnswerContract.ENTITY_LIST:
        return True
    # A temporal phrase attached to ``records`` is a source predicate.  It
    # does not by itself request a record projection: questions asking which
    # policy/revision/value applies must remain scalar obligations.  Keep the
    # record route for explicit collection/record-selection wording.
    if _TEMPORAL_RECORD_SCOPE_RE.search(text) and not re.search(
        r"\b(?:list|show|return|give|provide|specify|enumerate)\b|"
        r"แจกแจง|รายชื่อ|รายการ(?:ทั้งหมด|ใด)?|"
        r"\bwhich\s+(?:record|item|entry|row)s?\b",
        text,
        re.IGNORECASE,
    ):
        return False
    fields = _extract_known_fields(text)
    identity = _identity_field(text)
    projected_field_keys = {field.key for field in fields}
    if identity is not None:
        projected_field_keys.add(identity.key)
    # ``item`` is the synthetic source-record identity introduced by wording
    # such as ``status of record ZX-701``. It is not a second requested field;
    # only an explicit multi-field projection should enter the record route.
    projected_value_keys = projected_field_keys - {"item"}
    coordinated_record_selector = bool(
        re.search(r"\bwhich\s+(?:record|item|entry|row)\b", text, re.IGNORECASE)
        and re.search(r"\band\b|และ", text, re.IGNORECASE)
    )
    qualifiers, relations = _extract_semantic_constraints(text)
    semantic_record_shape = bool(
        (qualifiers or relations)
        and identity is not None
        and (
            _RECORD_CUE_RE.search(text)
            or (relations and re.search(r"(?:ใด|\bwhich\b)", text, re.IGNORECASE))
        )
    )
    return bool(
        semantic_record_shape
        or (
            _RECORD_CUE_RE.search(text)
            and (
                len(projected_value_keys) >= 2
                or _MANY_CUE_RE.search(text)
                or coordinated_record_selector
            )
        )
    )


def build_answer_spec(
    text: str,
    classification: QueryClassification | None = None,
) -> AnswerSpecification:
    """Build a shape-first specification without relying on a domain route."""

    normalized = " ".join((text or "").split())
    classification = classification or QueryClassification(
        intent=QueryIntent.FACT_QA,
        confidence=0.0,
        reason="planner_default",
    )
    record_question = _is_generic_record_question(normalized, classification)
    operation = _infer_answer_operation(normalized, classification)
    application_kind = classify_application_request(normalized)
    projection_fields: list[RequestedField] = []
    projection_identity = _identity_field(normalized)
    if projection_identity is not None:
        projection_fields.append(projection_identity)
    projection_fields.extend(_extract_known_fields(normalized))
    explicit_record_projection = bool(
        record_question and len(_dedupe_fields(projection_fields)) >= 2
    )
    # Explicit high-level operations own the output shape. A source noun such
    # as "records" inside the requested scope must not turn a summary or
    # comparison into an unrelated row-extraction schema. Explicit multi-field
    # projections remain records even when the user asks to "summarize" them.
    if operation == "summarize" and not explicit_record_projection:
        return AnswerSpecification(
            answer_shape=AnswerShape.SUMMARY,
            operation="summarize",
            cardinality="many",
            requested_fields=_summary_requested_fields(normalized),
            allow_partial=False,
            confidence=0.99,
            planner_reason="high_level_summary_intent",
        )
    if operation == "compare":
        return AnswerSpecification(
            answer_shape=AnswerShape.COMPARISON,
            operation="compare",
            cardinality="many",
            record_type=_infer_record_type(normalized),
            allow_partial=_explicit_partial_requested(normalized),
            confidence=0.99,
            planner_reason="high_level_comparison_intent",
        )
    if application_kind in {
        ApplicationRequestKind.DOCUMENTS,
        ApplicationRequestKind.ELIGIBILITY,
        ApplicationRequestKind.PROCEDURE,
    }:
        labels = {
            ApplicationRequestKind.DOCUMENTS: ("name", "เอกสารที่ต้องใช้สมัคร"),
            ApplicationRequestKind.ELIGIBILITY: ("name", "คุณสมบัติผู้สมัคร"),
            ApplicationRequestKind.PROCEDURE: ("step", "ขั้นตอนการสมัคร"),
        }
        field_key, description = labels[application_kind]
        return AnswerSpecification(
            answer_shape=AnswerShape.RECORDS,
            operation="extract",
            cardinality="many",
            requested_fields=(
                RequestedField(field_key, description, required=True),
            ),
            scope={
                "application_category": application_kind.value,
                "application_request": normalized,
            },
            allow_partial=False,
            confidence=0.98,
            planner_reason="application_category_collection",
            render_style="application_collection",
        )
    if operation in {"explain", "analyze"} and not record_question:
        return AnswerSpecification(
            answer_shape=AnswerShape.SCALAR,
            operation=operation,
            cardinality="one",
            allow_partial=_explicit_partial_requested(normalized),
            confidence=max(0.90, classification.confidence),
            planner_reason=f"explicit_{operation}_operation",
        )
    if classification.intent in {
        QueryIntent.DOCUMENT_OUTLINE,
        QueryIntent.SECTION_LOOKUP,
        QueryIntent.FOLLOW_UP,
    }:
        return AnswerSpecification(
            answer_shape=AnswerShape.SCALAR,
            operation="extract",
            cardinality="one",
            confidence=0.95,
            planner_reason="non_record_compatibility_route",
        )
    if classification.answer_contract is AnswerContract.ENTITY_OVERVIEW:
        return AnswerSpecification(
            answer_shape=AnswerShape.SCALAR,
            operation="extract",
            cardinality="one",
            # Entity identity belongs to scope; it is not a literal source
            # record type that every definition must contain.
            record_type=None,
            requested_fields=(
                RequestedField(
                    key="overview",
                    description="ข้อมูลที่อธิบายสิ่งที่ถาม",
                    required=True,
                ),
            ),
            scope={"entity": classification.answer_subject or normalized},
            allow_partial=_explicit_partial_requested(normalized),
            confidence=0.95,
            planner_reason="entity_overview_compatibility_route",
        )

    collection = explicit_named_collection(normalized)
    if collection is not None:
        _count, label = collection
        return AnswerSpecification(
            answer_shape=AnswerShape.RECORDS, operation="extract", cardinality="many",
            requested_fields=(RequestedField("name", label, required=True),),
            scope={"collection": label}, allow_partial=False,
            confidence=0.95, planner_reason="explicit_named_collection",
        )

    if not _is_generic_record_question(normalized, classification):
        return AnswerSpecification(
            answer_shape=AnswerShape.SCALAR,
            operation="extract",
            cardinality="one",
            confidence=classification.confidence,
            planner_reason="scalar_fact_default",
        )

    fields: list[RequestedField] = []
    identity = _identity_field(normalized)
    if identity is not None:
        fields.append(identity)
    fields.extend(_extract_known_fields(normalized))
    fields.extend(
        _extract_dynamic_fields(
            normalized,
            known_keys={field.key for field in fields},
        )
    )
    scope = _extract_scope(normalized)
    fields = [field for field in _dedupe_fields(fields) if field.key not in scope]

    # If the grammar clearly asks for a list but no known semantic family is
    # available, retain a dynamic value field instead of silently downgrading
    # to scalar QA. Its key is stable for equivalent wording.
    if not fields:
        fields.append(
            RequestedField(
                key=_stable_dynamic_key(normalized),
                description="ข้อมูลตามรายการที่ผู้ใช้ร้องขอ",
                required=True,
            )
        )
    fields = list(_dedupe_fields(fields))
    filter_field_keys = _filter_field_keys(normalized)
    fields = [field for field in fields if field.key not in filter_field_keys]
    qualifiers, relations = _extract_semantic_constraints(normalized)
    # Every field explicitly requested by the user is required for a
    # complete record.  ``allow_partial`` controls whether the record is
    # retained when one of those fields is absent; it must not turn a
    # requested field into an silently optional one.
    fields = [
        RequestedField(
            key=item.key,
            description=item.description,
            required=True,
            value_type=item.value_type,
        )
        for item in fields
    ]
    filters: list[str] = []
    if _FILTER_INCOMPLETE_RE.search(normalized):
        filters.append("completeness:incomplete")
    many = bool(_MANY_CUE_RE.search(normalized))
    return AnswerSpecification(
        answer_shape=AnswerShape.RECORDS if many else AnswerShape.RECORD,
        operation="extract",
        cardinality="many" if many else "one",
        record_type=_infer_record_type(normalized),
        requested_fields=tuple(fields),
        scope=scope,
        qualifiers=qualifiers,
        relations=relations,
        filters=tuple(filters),
        allow_partial=_explicit_partial_requested(normalized),
        unsupported_qualifier_policy="partial",
        max_records=20,
        confidence=max(0.55, classification.confidence),
        planner_reason="generic_record_grammar",
        render_style=(
            "legacy_pair"
            if {item.key for item in fields} >= {"name", "role"}
            and len(fields) <= 2
            else "generic"
        ),
    )


def legacy_record_spec() -> AnswerSpecification:
    """Compatibility spec for callers that only know ``ENTITY_LIST``."""

    return AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="extract",
        cardinality="many",
        record_type=None,
        requested_fields=(
            RequestedField("name", "ชื่อหรือรายการที่เป็นเจ้าของข้อมูล", required=True),
            RequestedField("role", "ตำแหน่ง บทบาท หรือหน้าที่", required=False),
        ),
        allow_partial=False,
        max_records=20,
        confidence=1.0,
        planner_reason="legacy_entity_list_alias",
        render_style="legacy_pair",
    )


def _strip_json_wrapper(raw: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>\s*", "", raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()
    return cleaned


def _source_column(source: str, value: str) -> int | None:
    columns = _source_marker_ids(source, value, "Table column")
    for column in sorted(columns):
        try:
            return int(column)
        except ValueError:
            continue
    return None


def _source_marker_ids(source: str, value: str, marker: str) -> set[str]:
    """Return every explicit structural marker that owns a value."""

    if not _record_skeleton(value):
        return set()
    pattern = re.compile(
        rf"\[{re.escape(marker)}\s+(?P<id>[^\]]+)\]\s*"
        rf"(?P<body>[\s\S]*?)\s*\[/{re.escape(marker)}\s+(?P=id)\]",
        re.IGNORECASE,
    )
    owners: set[str] = set()
    for match in pattern.finditer(source):
        if _record_text_supported(match.group("body"), value, reject_negated=False):
            owners.add(match.group("id").strip())
    return owners


def _source_marker(source: str, value: str, marker: str) -> str | None:
    """Return an explicit layout/section marker that owns a value."""

    owners = _source_marker_ids(source, value, marker)
    return next(iter(sorted(owners)), None)


def _semantic_constraints_for_spec(
    spec: AnswerSpecification,
) -> tuple[SemanticConstraint, ...]:
    scope_constraints = tuple(
        SemanticConstraint(
            kind="scope",
            key=key,
            value=value,
            description="entity scope",
        )
        for key, value in spec.scope.items()
        if value
    )
    return scope_constraints + tuple(spec.qualifiers) + tuple(spec.relations)


def _lookup_semantic_evidence(
    raw_semantic: Any,
    constraint: SemanticConstraint,
) -> Any:
    if not isinstance(raw_semantic, Mapping):
        return None
    direct = raw_semantic.get(constraint.constraint_id)
    if direct is not None:
        return direct
    direct = raw_semantic.get(constraint.key)
    if direct is not None:
        return direct
    nested = raw_semantic.get(constraint.kind)
    if isinstance(nested, Mapping):
        return nested.get(constraint.key)
    if isinstance(nested, list):
        for item in nested:
            if isinstance(item, Mapping) and (
                item.get("key") == constraint.key
                or item.get("constraint_id") == constraint.constraint_id
            ):
                return item.get("evidence") or item
    return None


def _semantic_match_status(
    constraint: SemanticConstraint,
    quote: str,
) -> str:
    quote_compact = _compact(quote)
    requested = _compact(constraint.value)
    if requested and requested in quote_compact:
        return "supported"
    if constraint.kind == "scope" and constraint.key == "subject":
        # A title may print a parenthetical acronym between two words that
        # the user omitted ("โมเดลภาษาขนาดใหญ่(LLM)ใน..."). Keep every other
        # title character exact rather than using a fuzzy subject match.
        without_acronyms = re.sub(r"\(\s*[A-Z]{2,12}\s*\)", "", quote)
        title = re.sub(
            r"^(?:บทความวิชาการ|บทความ|งานวิจัย)เรื่อง\s*",
            "",
            constraint.value.strip(),
        )
        if _compact(title) and _compact(title) in _compact(without_acronyms):
            return "supported"
    for alias in constraint.aliases:
        alias_compact = _compact(alias)
        if alias_compact and alias_compact in quote_compact:
            return "near_match"
    return "unsupported"


def parse_author_byline(quote: str) -> tuple[str, ...]:
    """Read a bounded author list from one quoted byline, without OCR footnotes."""

    if "\n" in quote or not re.search(r",|\b(?:and)\b|และ", quote, re.IGNORECASE):
        return ()
    parts = re.split(r"\s*(?:,|\band\b|และ)\s*", quote, flags=re.IGNORECASE)
    names = tuple(
        re.sub(r"(?<=[A-Za-z\u0e00-\u0e7f])[0-9\u0e50-\u0e59]+$", "", part.strip()).strip()
        for part in parts
    )
    if len(names) < 2 or any(not name or len(_record_skeleton(name)) < 3 for name in names):
        return ()
    return names


def _derived_author_field_supported(
    value: str,
    quote: str,
    field: RequestedField,
) -> bool:
    label = f"{field.key} {field.description}".casefold()
    if not re.search(r"ผู้เขียน|authors?|byline", label):
        return False
    names = parse_author_byline(quote)
    if not names:
        return False
    if re.search(r"จำนวน|กี่คน|count|number|how many", label):
        return bool(re.fullmatch(r"[0-9\u0e50-\u0e59]+", value.strip())) and int(value) == len(names)
    value_names = parse_author_byline(value)
    return bool(value_names) and tuple(map(_record_skeleton, value_names)) == tuple(
        map(_record_skeleton, names)
    )


def _value_supported(
    value: str,
    evidence: FieldEvidence,
    source_texts: list[str],
    spec: AnswerSpecification,
    field: RequestedField | None = None,
) -> bool:
    """Validate one field against its declared source and evidence quote.

    Scope, qualifier, and relation evidence are intentionally not checked
    here.  They are semantic constraints and are validated independently
    below; applying them to every field makes a deictic scope such as
    ``นี้`` turn otherwise source-owned fields into false ungrounded errors.
    """

    if not (1 <= evidence.source <= len(source_texts)):
        return False
    source = source_texts[evidence.source - 1]
    if not _record_skeleton(value) or not _record_skeleton(evidence.quote):
        return False
    if not _record_text_supported(source, evidence.quote, reject_negated=False):
        return False
    if _record_text_supported(evidence.quote, value) and _record_text_supported(source, value):
        return True
    return bool(field and _derived_author_field_supported(value, evidence.quote, field))


_PAIRING_MARKERS = (
    "Table row",
    "Record",
    "Record unit",
    "Item",
    "Section",
    "Organization",
)


def _marker_sets_share_owner(
    source: str,
    values: Iterable[str],
    marker: str,
) -> bool | None:
    owner_sets = [
        _source_marker_ids(source, value, marker)
        for value in values
        if value
    ]
    owner_sets = [owners for owners in owner_sets if owners]
    if len(owner_sets) < 2:
        return None
    return bool(set.intersection(*owner_sets))


def _match_is_between(
    left: _RecordEvidenceMatch,
    right: _RecordEvidenceMatch,
    candidate: _RecordEvidenceMatch,
) -> bool:
    lower = min(left.end, right.end)
    upper = max(left.start, right.start)
    return lower <= candidate.start < upper


def _adjacent_legal_announcement_pairing(
    record: StructuredRecord,
    source: str,
    spec: AnswerSpecification,
) -> bool:
    """Prove an announcement date and signer across one repeated page heading."""

    issuer = str(spec.scope.get("subject") or "").strip()
    if not issuer or len(spec.requested_fields) != 2:
        return False
    signatory_key = next((
        field.key for field in spec.requested_fields
        if re.search(r"signatory|signed by|ผู้ลงนาม", f"{field.key} {field.description}", re.IGNORECASE)
    ), None)
    date_key = next((
        field.key for field in spec.requested_fields
        if field.key != signatory_key
        and re.search(r"date|วันที่ประกาศ", f"{field.key} {field.description}", re.IGNORECASE)
    ), None)
    if not signatory_key or not date_key:
        return False
    signer_evidence = record.evidence.get(signatory_key)
    date_evidence = record.evidence.get(date_key)
    if not signer_evidence or not date_evidence:
        return False
    announcements = list(re.finditer(r"ประกาศ[ \t]*ณ[ \t]*วันที่[^\n]{8,80}", source))
    if len(announcements) != 1:
        return False
    announcement = announcements[0]
    tail = source[announcement.end():announcement.end() + 300]
    signatures = list(re.finditer(
        r"\([^()\n]{8,100}\)[ \t]*"
        r"(?:ประธานกรรมการ|กรรมการ|ผู้อำนวยการ|เลขาธิการ)[ \t]*"
        + re.escape(issuer),
        tail,
    ))
    if len(signatures) != 1:
        return False
    signature = signatures[0]
    bridge = tail[:signature.start()]
    bridge_lines = [line.strip() for line in bridge.splitlines() if line.strip()]
    if len(bridge_lines) > 1 or any(line != "บทเฉพาะกาล" for line in bridge_lines):
        return False
    return bool(
        _record_text_supported(announcement.group(0), date_evidence.quote, reject_negated=False)
        and _record_text_supported(signature.group(0), signer_evidence.quote, reject_negated=False)
        and _record_text_supported(signature.group(0), record.fields.get(signatory_key) or "", reject_negated=False)
        and _record_text_supported(announcement.group(0), record.fields.get(date_key) or "", reject_negated=False)
    )


def _record_pairing_supported(
    record: StructuredRecord,
    source: str,
    spec: AnswerSpecification,
) -> bool:
    """Require field evidence to belong to one bounded record unit.

    Explicit parser markers are authoritative.  For unmarked text, the first
    requested field acts as the record anchor and every other field must be in
    a small line-bounded span with no intervening anchor.  This handles
    ordinary ``name / role`` blocks without using a broad character-distance
    heuristic that can pair neighboring records.
    """

    populated = [
        (key, value, record.evidence.get(key))
        for key, value in record.fields.items()
        if value and record.evidence.get(key) is not None
    ]
    if len(populated) <= 1:
        return True

    values = [value for _, value, _ in populated if value]
    for marker in _PAIRING_MARKERS:
        shared = _marker_sets_share_owner(source, values, marker)
        if shared is False:
            return False

    columns = _marker_sets_share_owner(source, values, "Table column")
    if columns is False:
        return False

    semantic_values = [
        evidence.quote
        for evidence in record.semantic_evidence.values()
        if evidence is not None
    ]
    if semantic_values and columns is not None:
        field_columns = set.intersection(
            *[
                _source_marker_ids(source, value, "Table column")
                for value in values
                if _source_marker_ids(source, value, "Table column")
            ]
        )
        semantic_columns = set.union(
            *[
                _source_marker_ids(source, value, "Table column")
                for value in semantic_values
                if _source_marker_ids(source, value, "Table column")
            ]
            or [set()]
        )
        if field_columns and semantic_columns and not field_columns.intersection(
            semantic_columns
        ):
            return False

    # Native PDF extraction frequently preserves record boundaries as an
    # unmarked ``Record ID:``/``Policy ID:`` line rather than an explicit
    # bracketed row marker.  Treat those source-owned blocks as authoritative
    # before applying the tighter line-span fallback below.  Every populated
    # field must still occur in one common block; values spread across blocks
    # remain rejected.
    unmarked_starts = list(_UNMARKED_RECORD_START_RE.finditer(source))
    if unmarked_starts:
        start_lines = [source[:match.start()].count("\n") for match in unmarked_starts]
        owner_sets: list[set[int]] = []
        for _key, value, evidence in populated:
            matches = _record_find_matches(source, value or "")
            if evidence is not None:
                matches = matches + _record_find_matches(
                    source,
                    evidence.quote or "",
                )
            owners = {
                max(
                    index
                    for index, start_line in enumerate(start_lines)
                    if start_line <= match.line_start
                )
                for match in matches
            }
            if not owners:
                owner_sets = []
                break
            owner_sets.append(owners)
        if owner_sets and set.intersection(*owner_sets):
            return True

    matches_by_key = {
        key: _record_find_matches(source, evidence.quote or "")
        for key, _, evidence in populated
        if evidence is not None
    }
    if any(not matches for matches in matches_by_key.values()):
        return False

    if (
        re.search(r"ประกาศ[ \t]*ณ[ \t]*วันที่", source)
        and any(re.search(r"signatory|signed by|ผู้ลงนาม", f"{field.key} {field.description}", re.IGNORECASE)
                for field in spec.requested_fields)
        and any(re.search(r"date|วันที่ประกาศ", f"{field.key} {field.description}", re.IGNORECASE)
                for field in spec.requested_fields)
    ):
        return _adjacent_legal_announcement_pairing(record, source, spec)

    anchor_key, anchor_value, anchor_evidence = populated[0]
    anchor_matches = _record_find_matches(source, anchor_value or "")
    if not anchor_matches and anchor_evidence is not None:
        anchor_matches = matches_by_key.get(anchor_key, ())
    if not anchor_matches:
        return False

    max_line_span = max(2, len(populated))
    for anchor in anchor_matches:
        compatible = True
        for key, value, _evidence in populated[1:]:
            target_matches = matches_by_key.get(key, ())
            if not any(
                max(anchor.line_end, target.line_end)
                - min(anchor.line_start, target.line_start)
                <= max_line_span
                and not any(
                    other.start != anchor.start
                    and _match_is_between(anchor, target, other)
                    for other in anchor_matches
                )
                for target in target_matches
            ):
                compatible = False
                break
        if compatible:
            return True
    return False


def _record_relation_supported(
    record: StructuredRecord,
    source_texts: list[str],
    spec: AnswerSpecification,
) -> bool:
    populated = [
        (key, value, record.evidence.get(key))
        for key, value in record.fields.items()
        if value and record.evidence.get(key) is not None
    ]
    sources = {evidence.source for _, _, evidence in populated if evidence is not None}
    if len(populated) <= 1 and not sources:
        return True
    if len(sources) != 1:
        return False
    semantic_sources = {
        evidence.source
        for evidence in record.semantic_evidence.values()
        if evidence is not None
    }
    # A qualifier/relation from a different source is not proof that it
    # belongs to this record. Keep the conservative fail-closed behavior used
    # for cross-column and cross-row field pairing.
    if semantic_sources and not semantic_sources.issubset(sources):
        return False
    source = source_texts[next(iter(sources)) - 1]
    return _record_pairing_supported(record, source, spec)


_STRUCTURED_SCOPE_BLOCK_RE = re.compile(
    r"\[(?P<marker>Table column|Table row|Record unit|Record|Item)\s+"
    r"(?P<id>[^\]]+)\]\s*(?P<body>[\s\S]*?)\s*"
    r"\[/(?P=marker)\s+(?P=id)\]",
    re.IGNORECASE,
)
_STRUCTURED_RECORD_BLOCK_RE = re.compile(
    r"\[(?P<marker>Table row|Record unit|Record|Item)\s+"
    r"(?P<id>[^\]]+)\]\s*(?P<body>[\s\S]*?)\s*"
    r"\[/(?P=marker)\s+(?P=id)\]",
    re.IGNORECASE,
)


def explicit_record_blocks(
    source_text: str,
) -> tuple[tuple[str, str, str, int, int], ...]:
    """Return explicit source-owned record bodies with absolute offsets.

    The tuple fields are ``(marker, row_id, body, body_start, body_end)``.
    Keeping this reader shared prevents category-specific evidence code from
    inventing a second interpretation of table-row boundaries.
    """

    return tuple(
        (
            match.group("marker"),
            " ".join(match.group("id").split()).strip(),
            match.group("body"),
            match.start("body"),
            match.end("body"),
        )
        for match in _STRUCTURED_RECORD_BLOCK_RE.finditer(source_text)
    )
_UNMARKED_RECORD_START_RE = re.compile(
    r"^\s*(?:record\s+id|policy\s+id|item\s+id|id)\s*:",
    re.IGNORECASE | re.MULTILINE,
)
_EXPLICIT_RECORD_ID_VALUE_RE = re.compile(
    r"^\s*(?:record|policy|item)\s+id\s*:\s*"
    r"(?P<value>[^|,;\s]+)",
    re.IGNORECASE,
)
_STRUCTURED_BULLET_RE = re.compile(
    r"^\s*[-*•·●▪◦]\s+(?P<value>.+?)\s*$"
)
_MARKDOWN_TABLE_ROW_RE = re.compile(r"^\s*\|(?P<body>.*?)\|\s*$")
_MARKDOWN_TABLE_SEPARATOR_RE = re.compile(r"^:?-{3,}:?$")
_MAX_MARKDOWN_TABLE_LINE_LENGTH = 4096
_MAX_MARKDOWN_TABLE_ROWS = 128
_REPEATED_OCR_DIGIT_RUN_RE = re.compile(
    r"(?<![\w])(?P<digit>\d)(?:\s+(?P=digit))+(?![\w])"
)
_STRUCTURED_ANCHOR_KEYS = frozenset(
    {"name", "product", "course", "project", "event", "company", "item"}
)


@dataclass(frozen=True, slots=True)
class StructuredRecordCandidate:
    """One source-owned record boundary discovered before model generation."""

    candidate_id: str
    source_index: int
    raw_text: str
    evidence_text: str
    structural_group: str
    row_id: str | None = None
    line_start: int | None = None
    line_end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "source_index": self.source_index,
            "structural_group": self.structural_group,
            "row_id": self.row_id,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "text_sha256": hashlib.sha256(
                self.raw_text.encode("utf-8", errors="replace")
            ).hexdigest(),
        }


@dataclass(frozen=True, slots=True)
class StructuredRecordDiscovery:
    """Deterministic candidate discovery and its completeness boundary."""

    candidates: tuple[StructuredRecordCandidate, ...] = ()
    bounded: bool = False
    raw_candidate_count: int = 0
    scoped_block_count: int = 0

    @property
    def expected_unique_count(self) -> int:
        return len(self.candidates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bounded": self.bounded,
            "raw_candidate_count": self.raw_candidate_count,
            "expected_unique_count": self.expected_unique_count,
            "scoped_block_count": self.scoped_block_count,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def _markdown_table_cells(line: str) -> list[str] | None:
    """Return bounded Markdown table cells without interpreting their fields."""

    if len(line) > _MAX_MARKDOWN_TABLE_LINE_LENGTH:
        return None
    match = _MARKDOWN_TABLE_ROW_RE.match(line)
    if match is None:
        return None
    cells = [cell.strip() for cell in match.group("body").split("|")]
    return cells if cells else None


def _is_markdown_table_separator(cells: Sequence[str]) -> bool:
    return bool(cells) and all(
        _MARKDOWN_TABLE_SEPARATOR_RE.fullmatch(cell.replace(" ", ""))
        for cell in cells
    )


def _markdown_table_row_identity(value: str) -> str:
    """Fold bounded row noise without interpreting domain fields.

    OCR sometimes inserts a repeated isolated digit between two source
    phrases (for example ``9 9``).  Removing only that narrow artifact before
    the existing lexical fold lets duplicate source rows dedupe while
    preserving meaningful single or non-repeated numeric values.
    """

    normalized = unicodedata.normalize("NFKC", str(value or ""))
    normalized = _REPEATED_OCR_DIGIT_RUN_RE.sub(" ", normalized)
    return _compact(normalized)


def _markdown_table_scope_blocks(
    source: str,
    spec: AnswerSpecification,
) -> list[str]:
    """Build source-owned scoped blocks from bounded Markdown table rows.

    Some parser paths preserve a table as Markdown rather than the explicit
    ``[Table column N]`` representation.  Header matching establishes the
    requested column; each selected body row remains its own candidate.  No
    field names, row values, or cross-column pairs are inferred here.
    """

    scope_values = [
        value
        for value in spec.scope.values()
        if value and not _is_deictic_scope(value)
    ]
    if not scope_values:
        return []

    lines = source.splitlines()
    blocks: list[str] = []
    index = 0
    while index < len(lines):
        header = _markdown_table_cells(lines[index])
        if header is None or len(header) < 2:
            index += 1
            continue

        separator_index = index + 1
        while separator_index < len(lines) and not lines[separator_index].strip():
            separator_index += 1
        separator = (
            _markdown_table_cells(lines[separator_index])
            if separator_index < len(lines)
            else None
        )
        if (
            separator is None
            or len(separator) != len(header)
            or not _is_markdown_table_separator(separator)
        ):
            index += 1
            continue

        matching_columns = [
            column_index
            for column_index, value in enumerate(header)
            if all(
                _record_text_supported(
                    value,
                    scope_value,
                    reject_negated=False,
                    require_boundary=False,
                )
                for scope_value in scope_values
            )
        ]
        if not matching_columns:
            index = separator_index + 1
            continue

        rows: list[list[str]] = []
        cursor = separator_index + 1
        while cursor < len(lines) and len(rows) < _MAX_MARKDOWN_TABLE_ROWS:
            if not lines[cursor].strip():
                cursor += 1
                continue
            row = _markdown_table_cells(lines[cursor])
            if row is None or len(row) != len(header):
                break
            if row == header or _is_markdown_table_separator(row):
                break
            rows.append(row)
            cursor += 1

        for column_index in matching_columns:
            selected_rows: list[str] = []
            seen_row_identities: set[str] = set()
            for row in rows:
                row_text = row[column_index].strip()
                if not row_text:
                    continue
                row_identity = _markdown_table_row_identity(row_text)
                if row_identity and row_identity in seen_row_identities:
                    continue
                if row_identity:
                    seen_row_identities.add(row_identity)
                selected_rows.append(row_text)
            if not selected_rows:
                continue
            marker_id = f"markdown-{index}-{column_index + 1}"
            # Keep each source row as an explicit record-shaped unit.  The
            # bounded Markdown parser does not interpret fields or pair
            # columns; using the existing record-unit shape preserves the row
            # boundary and gives acquisition the same source-owned
            # representation as explicit table-column markers.
            body = "\n".join(
                "\n".join(
                    (
                        f"[Record unit {marker_id}-{row_index}]",
                        row_text.strip(),
                        f"[/Record unit {marker_id}-{row_index}]",
                    )
                )
                for row_index, row_text in enumerate(selected_rows, start=1)
            )
            blocks.append(
                f"[Table column {marker_id}]\n"
                f"{header[column_index].strip()}\n"
                f"{body}\n"
                f"[/Table column {marker_id}]"
            )

        index = max(cursor, index + 1)
    return blocks


def _source_has_structured_scope(source: str, spec: AnswerSpecification) -> bool:
    """Return whether a source contains an authoritative structured scope."""

    return bool(
        any(
            match.group("marker").casefold() == "table column"
            for match in _STRUCTURED_SCOPE_BLOCK_RE.finditer(source)
        )
        or _markdown_table_scope_blocks(source, spec)
    )


def _record_scope_blocks(
    source: str,
    spec: AnswerSpecification,
) -> tuple[list[str], bool]:
    """Select an evidence-bounded structural scope for completeness."""

    markers = list(_STRUCTURED_SCOPE_BLOCK_RE.finditer(source))
    columns = [
        match
        for match in markers
        if match.group("marker").casefold() == "table column"
    ]
    scope_values = [
        value
        for value in spec.scope.values()
        if value and not _is_deictic_scope(value)
    ]
    if columns:
        if scope_values:
            matching = [
                match.group("body")
                for match in columns
                if all(
                    _record_text_supported(
                        match.group("body"),
                        value,
                        reject_negated=False,
                        require_boundary=False,
                    )
                    for value in scope_values
                )
            ]
            # This source is simply outside the requested scope; callers may
            # continue checking other retrieved sources.
            return matching, True
        if len(columns) == 1:
            return [columns[0].group("body")], True
        # Without an explicit scope, counting bullets across independent
        # columns would claim a completeness boundary the query did not set.
        return [], False
    markdown_blocks = _markdown_table_scope_blocks(source, spec)
    if markdown_blocks:
        return markdown_blocks, True
    if scope_values and not all(
        _record_text_supported(
            source,
            value,
            reject_negated=False,
            require_boundary=False,
        )
        for value in scope_values
    ):
        return [], True
    return [source], True


def _vertical_table_candidate_blocks(
    scoped_text: str,
    spec: AnswerSpecification,
) -> list[str]:
    """Recover bounded rows from a line-oriented table representation.

    Some PDF extractors emit a table as one header/value per line instead of
    Markdown or explicit row markers.  This helper only groups rows after a
    locally detected header run containing at least two requested fields. It
    never pairs arbitrary values across the whole source and applies any
    already-planned scope before returning candidates.
    """

    requested_labels = {
        _compact(field.description)
        for field in spec.requested_fields
        if _compact(field.description)
    }
    requested_labels.update(
        _compact(field.key)
        for field in spec.requested_fields
        if not field.key.startswith("field_") and _compact(field.key)
    )
    if len(requested_labels) < 2:
        return []

    lines = [" ".join(line.split()).strip() for line in scoped_text.splitlines()]
    lines = [line for line in lines if line]
    if len(lines) < 4:
        return []

    def is_simple_header(line: str) -> bool:
        compact = _compact(line)
        return bool(
            compact
            and len(line) <= 64
            and not re.search(r"[|:;,]", line)
            and not re.match(r"^(?:page|หน้า)\s*\d+$", line, re.IGNORECASE)
            and "table" not in compact
            and "notes" not in compact
        )

    windows: list[tuple[int, int, int]] = []
    expected_width = len(requested_labels) + 1
    for start in range(len(lines)):
        for width in range(2, min(6, len(lines) - start) + 1):
            window = lines[start : start + width]
            if not all(is_simple_header(line) for line in window):
                continue
            hits = sum(_compact(line) in requested_labels for line in window)
            if hits < 2:
                continue
            has_leading_key = _compact(window[0]) not in requested_labels
            score = (
                0 if width == expected_width and has_leading_key else 1,
                abs(width - expected_width),
                start,
            )
            windows.append((score[0] * 1000 + score[1], start, width))
    if not windows:
        return []
    _score, header_start, header_width = min(windows)

    row_values: list[str] = []
    cursor = header_start + header_width
    while cursor < len(lines):
        line = lines[cursor]
        compact = _compact(line)
        if (
            re.match(r"^(?:page|หน้า)\s*\d+$", line, re.IGNORECASE)
            or "table" in compact
            or "notes" in compact
            or compact in {"control", "frequency", "evidence"}
        ):
            break
        if not is_simple_header(line):
            break
        row_values.append(line)
        cursor += 1

    if len(row_values) < header_width:
        return []

    scope_values = [
        value
        for value in spec.scope.values()
        if value and not _is_deictic_scope(value)
    ]
    blocks: list[str] = []
    complete_count = len(row_values) - (len(row_values) % header_width)
    for row_start in range(0, complete_count, header_width):
        block = "\n".join(row_values[row_start : row_start + header_width])
        if scope_values and not all(
            _record_text_supported(
                block,
                value,
                reject_negated=False,
                require_boundary=False,
            )
            for value in scope_values
        ):
            continue
        blocks.append(block)
    return blocks


def _record_candidate_blocks(
    scoped_text: str,
    spec: AnswerSpecification,
) -> list[str]:
    """Extract deterministic record units without parsing a domain table."""

    marker_blocks = [
        body
        for _marker, _row_id, body, _start, _end in explicit_record_blocks(
            scoped_text
        )
        if _record_skeleton(body)
    ]
    if marker_blocks:
        return [block for block in marker_blocks if _record_skeleton(block)]

    # Native extraction often preserves one record per ``Record ID:`` line
    # without adding explicit row markers.  Split only at this source-owned
    # record-start grammar; the bounded block still carries every following
    # field until the next record start and is validated normally below.
    unmarked_starts = list(_UNMARKED_RECORD_START_RE.finditer(scoped_text))
    if unmarked_starts:
        unmarked_candidates: list[str] = []
        for start_index, match in enumerate(unmarked_starts):
            end = (
                unmarked_starts[start_index + 1].start()
                if start_index + 1 < len(unmarked_starts)
                else len(scoped_text)
            )
            block = scoped_text[match.start() : end].strip()
            if _record_skeleton(block):
                unmarked_candidates.append(block)
        if unmarked_candidates:
            return unmarked_candidates

    vertical_candidates = _vertical_table_candidate_blocks(scoped_text, spec)
    if vertical_candidates:
        return vertical_candidates

    if not spec.requested_fields:
        return []
    anchor_key = spec.requested_fields[0].key
    if anchor_key not in _STRUCTURED_ANCHOR_KEYS:
        return []
    lines = scoped_text.splitlines()
    candidates: list[str] = []
    start: int | None = None
    for index, line in enumerate(lines + [""]):
        bullet = _STRUCTURED_BULLET_RE.match(line)
        if bullet:
            if start is not None:
                block = "\n".join(lines[start:index]).strip()
                if _record_skeleton(block):
                    candidates.append(block)
            start = index
            continue
        if index == len(lines) and start is not None:
            block = "\n".join(lines[start:index]).strip()
            if _record_skeleton(block):
                candidates.append(block)
            start = None
            continue
        if start is None:
            continue
        if line.strip().startswith("[") and not line.strip().startswith("[/"):
            block = "\n".join(lines[start:index]).strip()
            if _record_skeleton(block):
                candidates.append(block)
            start = None
    if candidates:
        return candidates
    markdown_candidates: list[str] = []
    for line in lines:
        cells = _markdown_table_cells(line)
        if cells is None or len(cells) != 1:
            continue
        value = cells[0].strip()
        if value and not _is_markdown_table_separator(cells):
            markdown_candidates.append(value)
    if markdown_candidates:
        return [
            candidate
            for candidate in markdown_candidates
            if _record_skeleton(candidate)
        ]

    # A compact, bounded source containing only one record-shaped block is
    # deterministic enough to count as one.  Larger unmarked text remains
    # UNKNOWN rather than letting a model's record count define completeness.
    nonempty_lines = [line.strip() for line in lines if line.strip()]
    constraint_count = len(_semantic_constraints_for_spec(spec))
    compact_limit = len(spec.requested_fields) + constraint_count + 1
    if nonempty_lines and len(nonempty_lines) <= compact_limit:
        return ["\n".join(nonempty_lines)]
    return []


def _record_scope_evidence_text(
    scoped_text: str,
    spec: AnswerSpecification,
) -> str:
    """Keep only source lines that state the requested semantic scope."""

    constraints = _semantic_constraints_for_spec(spec)
    if not constraints:
        return ""
    selected: list[str] = []
    for line in scoped_text.splitlines():
        normalized = line.strip()
        if not normalized:
            continue
        if any(
            _record_text_supported(
                normalized,
                constraint.value,
                reject_negated=False,
                require_boundary=False,
            )
            for constraint in constraints
        ):
            if normalized not in selected:
                selected.append(normalized)
    return "\n".join(selected)


def _record_line_span(scoped_text: str, candidate: str, cursor: int) -> tuple[int | None, int | None, int]:
    """Return a local line span while preserving order for duplicate text."""

    start = scoped_text.find(candidate, cursor)
    if start < 0:
        return None, None, cursor
    end = start + len(candidate)
    return (
        scoped_text.count("\n", 0, start) + 1,
        scoped_text.count("\n", 0, end) + 1,
        end,
    )


def _explicit_record_row_id(
    scoped_text: str,
    candidate: str,
    cursor: int,
) -> str | None:
    """Return the source marker owning one candidate body, when present."""

    start = scoped_text.find(candidate, cursor)
    if start < 0:
        return None
    end = start + len(candidate)
    for match in _STRUCTURED_RECORD_BLOCK_RE.finditer(scoped_text):
        if match.start("body") <= start and end <= match.end("body"):
            row_id = " ".join(match.group("id").split()).strip()
            return row_id or None
    return None


def discover_structured_record_candidates(
    source_texts: Sequence[str],
    spec: AnswerSpecification,
) -> StructuredRecordDiscovery:
    """Discover bounded record units without interpreting domain fields.

    The existing structural markers and bullet boundaries are deliberately
    reused here.  This function only establishes safe candidate boundaries;
    field values, evidence quotes, pairing, and semantic constraints remain
    the responsibility of :func:`parse_and_validate_records`.
    """

    if not spec.is_records:
        return StructuredRecordDiscovery()

    candidates: list[StructuredRecordCandidate] = []
    seen: set[tuple[int, str, str]] = set()
    structured_candidate_ids: set[str] = set()
    structured_raw_candidate_count = 0
    raw_candidate_count = 0
    scoped_block_count = 0
    for source_index, source in enumerate(source_texts, start=1):
        scoped_blocks, bounded = _record_scope_blocks(source, spec)
        if not bounded:
            return StructuredRecordDiscovery(
                candidates=(),
                bounded=False,
                raw_candidate_count=raw_candidate_count,
                scoped_block_count=scoped_block_count,
            )
        source_has_structured_scope = _source_has_structured_scope(source, spec)
        for scope_index, scoped_text in enumerate(scoped_blocks, start=1):
            scoped_block_count += 1
            raw_candidates = _record_candidate_blocks(scoped_text, spec)
            raw_candidate_count += len(raw_candidates)
            if source_has_structured_scope:
                structured_raw_candidate_count += len(raw_candidates)
            scope_evidence = _record_scope_evidence_text(scoped_text, spec)
            structural_group = f"source-{source_index}-scope-{scope_index}"
            cursor = 0
            group_candidate_index = 0
            for raw_candidate in raw_candidates:
                row_id = _explicit_record_row_id(
                    scoped_text,
                    raw_candidate,
                    cursor,
                )
                line_start, line_end, cursor = _record_line_span(
                    scoped_text,
                    raw_candidate,
                    cursor,
                )
                normalized_key = _record_skeleton(raw_candidate)
                if not normalized_key:
                    continue
                dedupe_key = (source_index, structural_group, normalized_key)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                group_candidate_index += 1
                evidence_parts = [part for part in (scope_evidence, raw_candidate) if part]
                candidate = StructuredRecordCandidate(
                    candidate_id=(
                        f"source-{source_index}-scope-{scope_index}-"
                        f"candidate-{group_candidate_index}"
                    ),
                    source_index=source_index,
                    raw_text=raw_candidate,
                    evidence_text="\n".join(evidence_parts),
                    structural_group=structural_group,
                    row_id=row_id,
                    line_start=line_start,
                    line_end=line_end,
                )
                candidates.append(candidate)
                if source_has_structured_scope:
                    structured_candidate_ids.add(candidate.candidate_id)
    if not scoped_block_count:
        return StructuredRecordDiscovery(
            candidates=(),
            bounded=True,
            raw_candidate_count=raw_candidate_count,
            scoped_block_count=scoped_block_count,
        )
    if structured_candidate_ids:
        # An explicit/column-scoped table boundary is stronger than a nearby
        # bullet found only because the organization name appeared elsewhere
        # in the retrieved context.  Prefer the authoritative structural
        # scope rather than offering the model a cross-scope candidate.
        candidates = [
            candidate
            for candidate in candidates
            if candidate.candidate_id in structured_candidate_ids
        ]
        raw_candidate_count = structured_raw_candidate_count
    return StructuredRecordDiscovery(
        candidates=tuple(candidates),
        bounded=True,
        raw_candidate_count=raw_candidate_count,
        scoped_block_count=scoped_block_count,
    )


def _record_value_from_model(raw_value: Any) -> str | None:
    """Normalize a model field without treating a placeholder as evidence."""

    if raw_value in (None, ""):
        return None
    value = " ".join(str(raw_value).split())
    if value.casefold() in {
        "null",
        "none",
        "n/a",
        "na",
        "not available",
        "unknown",
        "ไม่ระบุ",
        "ไม่มีข้อมูล",
        "-",
    }:
        return None
    return value or None


def _candidate_quote_for_value(candidate: StructuredRecordCandidate, value: str) -> str | None:
    """Return one complete source line that owns a candidate value."""

    for raw_line in candidate.evidence_text.splitlines():
        line = " ".join(raw_line.split()).strip()
        if line and _record_text_supported(
            line,
            value,
            reject_negated=False,
            require_boundary=False,
        ):
            return line
    if _record_text_supported(
        candidate.evidence_text,
        value,
        reject_negated=False,
        require_boundary=False,
    ):
        return " ".join(candidate.evidence_text.split())
    return None


def _candidate_item_value(candidate: StructuredRecordCandidate) -> str | None:
    """Return an explicit source-owned record identifier, if one exists."""

    for raw_line in candidate.raw_text.splitlines():
        match = _EXPLICIT_RECORD_ID_VALUE_RE.match(raw_line)
        if match is None:
            continue
        value = normalize_known_ocr_artifacts(match.group("value").strip())
        return value or None
    return None


def _repair_records_from_unique_candidates(
    raw_records: list[Any],
    spec: AnswerSpecification,
    source_texts: list[str],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Supply omitted evidence only after a unique bounded match is proven.

    This is deliberately a metadata repair, not a value repair: every model
    value must already occur in one and only one source-owned candidate.  If
    two candidates match, or a required value is absent, the original payload
    remains fail-closed.
    """

    discovery = discover_structured_record_candidates(source_texts, spec)
    if not discovery.bounded or not discovery.candidates:
        return raw_records, []

    repaired_records: list[Any] = []
    decisions: list[dict[str, Any]] = []
    constraints = _semantic_constraints_for_spec(spec)
    for record_index, raw_record in enumerate(raw_records, start=1):
        if not isinstance(raw_record, dict):
            repaired_records.append(raw_record)
            continue
        raw_fields = raw_record.get("fields")
        if not isinstance(raw_fields, dict):
            repaired_records.append(raw_record)
            continue
        requested_keys = {field.key for field in spec.requested_fields}
        normalized_fields = dict(raw_fields)
        for raw_key, raw_value in raw_fields.items():
            raw_key_text = str(raw_key).strip().casefold()
            if not raw_key_text or raw_key_text in requested_keys:
                continue
            alias_candidates = [
                requested_key
                for requested_key in requested_keys
                if requested_key.endswith(f"_{raw_key_text}")
                or raw_key_text.endswith(f"_{requested_key}")
            ]
            if (
                len(alias_candidates) == 1
                and alias_candidates[0] not in normalized_fields
            ):
                normalized_fields[alias_candidates[0]] = raw_value
        raw_fields = normalized_fields
        values = {
            key: _record_value_from_model(value)
            for key, value in raw_fields.items()
            if key in requested_keys
        }
        populated = {key: value for key, value in values.items() if value is not None}
        identity_hint = None
        if values.get("item") is None:
            identity_hint = _record_value_from_model(raw_fields.get("name"))
        if not populated:
            if identity_hint is None:
                repaired_records.append(raw_record)
                continue

        raw_evidence = raw_record.get("evidence")
        raw_evidence = raw_evidence if isinstance(raw_evidence, dict) else {}
        raw_semantic = raw_record.get("semantic_evidence")
        if raw_semantic is None:
            raw_semantic = raw_record.get("constraint_evidence")
        raw_semantic = raw_semantic if isinstance(raw_semantic, dict) else {}

        matching_candidates: list[StructuredRecordCandidate] = []
        for candidate in discovery.candidates:
            matches = True
            for key, value in populated.items():
                raw_ev = raw_evidence.get(key)
                if isinstance(raw_ev, Mapping):
                    source_index = _coerce_source_index(raw_ev.get("source"))
                    quote = " ".join(str(raw_ev.get("quote") or "").split())
                    if source_index is not None and source_index != candidate.source_index:
                        matches = False
                        break
                    if quote and not _record_text_supported(
                        candidate.evidence_text,
                        quote,
                        reject_negated=False,
                        require_boundary=False,
                    ):
                        matches = False
                        break
                if not _record_text_supported(
                    candidate.evidence_text,
                    value,
                    reject_negated=False,
                    require_boundary=False,
                ):
                    matches = False
                    break
            if matches and identity_hint is not None and not _record_text_supported(
                candidate.evidence_text,
                identity_hint,
                reject_negated=False,
                require_boundary=False,
            ):
                matches = False
            if not matches:
                continue
            for constraint in constraints:
                raw_semantic_evidence = _lookup_semantic_evidence(
                    raw_semantic,
                    constraint,
                )
                if not isinstance(raw_semantic_evidence, Mapping):
                    continue
                source_index = _coerce_source_index(raw_semantic_evidence.get("source"))
                quote = " ".join(
                    str(raw_semantic_evidence.get("quote") or "").split()
                )
                if source_index is not None and source_index != candidate.source_index:
                    matches = False
                    break
                if quote and not _record_text_supported(
                    candidate.evidence_text,
                    quote,
                    reject_negated=False,
                    require_boundary=False,
                ):
                    matches = False
                    break
            if matches:
                matching_candidates.append(candidate)

        decision: dict[str, Any] = {
            "record_index": record_index,
            "candidate_count": len(matching_candidates),
            "candidate_ids": [candidate.candidate_id for candidate in matching_candidates],
            "repaired": False,
        }
        if len(matching_candidates) != 1:
            decision["reason"] = (
                "no_unique_candidate"
                if not matching_candidates
                else "ambiguous_candidate"
            )
            decisions.append(decision)
            repaired_records.append(raw_record)
            continue

        candidate = matching_candidates[0]
        repaired = dict(raw_record)
        repaired_fields = dict(raw_fields)
        repaired_evidence = dict(raw_evidence)
        repaired_semantic = dict(raw_semantic)
        repaired_keys: list[str] = []
        for key, value in populated.items():
            raw_ev = repaired_evidence.get(key)
            if isinstance(raw_ev, Mapping) and _coerce_source_index(raw_ev.get("source")) is not None:
                continue
            quote = _candidate_quote_for_value(candidate, value)
            if quote is None:
                continue
            repaired_evidence[key] = {
                "source": candidate.source_index,
                "quote": quote,
            }
            repaired_keys.append(f"field:{key}")
        if "item" in requested_keys and values.get("item") is None:
            item_value = _candidate_item_value(candidate)
            item_quote = (
                _candidate_quote_for_value(candidate, item_value)
                if item_value is not None
                else None
            )
            if item_value is not None and item_quote is not None:
                repaired_fields["item"] = item_value
                repaired_evidence["item"] = {
                    "source": candidate.source_index,
                    "quote": item_quote,
                }
                repaired_keys.append("field:item")
        for constraint in constraints:
            if _lookup_semantic_evidence(repaired_semantic, constraint) is not None:
                continue
            quote = _candidate_quote_for_value(candidate, constraint.value)
            if quote is None:
                for alias in constraint.aliases:
                    quote = _candidate_quote_for_value(candidate, alias)
                    if quote is not None:
                        break
            if quote is not None:
                repaired_semantic[constraint.constraint_id] = {
                    "source": candidate.source_index,
                    "quote": quote,
                }
                repaired_keys.append(f"semantic:{constraint.constraint_id}")
        if repaired_keys:
            repaired["fields"] = repaired_fields
            repaired["evidence"] = repaired_evidence
            repaired["semantic_evidence"] = repaired_semantic
            decision.update(
                {
                    "repaired": True,
                    "candidate_id": candidate.candidate_id,
                    "keys": repaired_keys,
                    "reason": "unique_source_owned_candidate",
                }
            )
        else:
            decision["reason"] = "candidate_already_complete"
        decisions.append(decision)
        repaired_records.append(repaired)
    return repaired_records, decisions


def record_has_complete_required_fields(
    record: StructuredRecord,
    spec: AnswerSpecification,
) -> bool:
    """Return whether a validated record can count toward candidate coverage."""

    return all(
        record.fields.get(field.key) not in (None, "")
        and record.evidence.get(field.key) is not None
        for field in spec.requested_fields
        if field.required
    )


def record_matches_structured_candidate(
    record: StructuredRecord,
    candidate: StructuredRecordCandidate,
    spec: AnswerSpecification,
) -> bool:
    """Match a validated record to one candidate without fuzzy field joins."""

    if not record_has_complete_required_fields(record, spec):
        return False
    populated = False
    for field in spec.requested_fields:
        value = record.fields.get(field.key)
        evidence = record.evidence.get(field.key)
        if value in (None, ""):
            continue
        if evidence is None or evidence.source != candidate.source_index:
            return False
        populated = True
        if not _record_text_supported(
            candidate.evidence_text,
            evidence.quote,
            reject_negated=False,
            require_boundary=False,
        ) or not _record_text_supported(
            candidate.evidence_text,
            str(value),
            reject_negated=False,
            require_boundary=False,
        ):
            return False
    if not populated:
        return False
    for evidence in record.semantic_evidence.values():
        if evidence is None or evidence.source != candidate.source_index:
            return False
        if not _record_text_supported(
            candidate.evidence_text,
            evidence.quote,
            reject_negated=False,
            require_boundary=False,
        ):
            return False
    return True


def _estimate_bounded_record_count(
    source_texts: list[str],
    spec: AnswerSpecification,
) -> tuple[int | None, int | None]:
    """Estimate expected records only where source structure makes it safe."""

    if not spec.is_records or spec.cardinality != "many":
        return None, None
    candidate_keys: set[tuple[int, str]] = set()
    raw_count = 0
    saw_bounded_scope = False
    structured_scope_by_source = [
        _source_has_structured_scope(source, spec) for source in source_texts
    ]
    any_structured_scope = any(structured_scope_by_source)
    for source_index, source in enumerate(source_texts, start=1):
        if any_structured_scope and not structured_scope_by_source[source_index - 1]:
            # Match discovery: once an authoritative table scope is present,
            # nearby unbounded bullets from other retrieved passages cannot
            # define the expected record count for that scoped query.
            continue
        scoped_blocks, bounded = _record_scope_blocks(source, spec)
        if not bounded:
            return None, None
        for scoped_text in scoped_blocks:
            candidates = _record_candidate_blocks(scoped_text, spec)
            if not candidates:
                continue
            saw_bounded_scope = True
            raw_count += len(candidates)
            for candidate in candidates:
                candidate_keys.add((source_index, _record_skeleton(candidate)))
    if not saw_bounded_scope:
        return None, None
    return len(candidate_keys), raw_count


def _completeness_for_result(
    spec: AnswerSpecification,
    source_texts: list[str],
    *,
    returned_record_count: int,
    parsed_record_count: int,
    deduplicated_record_count: int,
) -> StructuredCompleteness:
    # Preserve the pre-AnswerSpec compatibility surface used by callers that
    # only provide the legacy ENTITY_LIST contract.  New planned record
    # queries carry a generic AnswerSpecification and receive the strict
    # evidence-bounded completeness policy below.
    if spec.planner_reason == "legacy_entity_list_alias":
        return StructuredCompleteness(
            status=(
                StructuredCompletenessStatus.COMPLETE
                if returned_record_count
                else StructuredCompletenessStatus.INCOMPLETE_UNSAFE
            ),
            returned_record_count=returned_record_count,
            partial_reason=None if returned_record_count else "no_valid_record",
            deduplicated_record_count=deduplicated_record_count,
        )
    expected, candidate_count = _estimate_bounded_record_count(source_texts, spec)
    max_records_applied = bool(
        parsed_record_count > spec.max_records
        or (expected is not None and expected > spec.max_records)
    )
    if spec.cardinality != "many":
        if returned_record_count > 1:
            # ``one`` is an answer contract, not a rendering hint.  Keeping
            # two independently validated rows would silently change the
            # requested cardinality and could make an unrelated row appear
            # to satisfy the answer.  The caller must fail closed and ask
            # the source-owned acquisition path to disambiguate instead.
            return StructuredCompleteness(
                status=StructuredCompletenessStatus.INCOMPLETE_UNSAFE,
                expected_bounded_record_count=expected,
                returned_record_count=returned_record_count,
                max_records_applied=max_records_applied,
                partial_reason="multiple_records_for_single_cardinality",
                candidate_record_count=candidate_count,
                deduplicated_record_count=deduplicated_record_count,
            )
        status = (
            StructuredCompletenessStatus.COMPLETE
            if returned_record_count
            else StructuredCompletenessStatus.INCOMPLETE_UNSAFE
        )
        return StructuredCompleteness(
            status=status,
            expected_bounded_record_count=expected,
            returned_record_count=returned_record_count,
            max_records_applied=max_records_applied,
            partial_reason=None if returned_record_count else "no_valid_record",
            candidate_record_count=candidate_count,
            deduplicated_record_count=deduplicated_record_count,
        )
    if expected is None:
        return StructuredCompleteness(
            status=(
                StructuredCompletenessStatus.UNKNOWN
                if returned_record_count
                else StructuredCompletenessStatus.INCOMPLETE_UNSAFE
            ),
            expected_bounded_record_count=None,
            returned_record_count=returned_record_count,
            max_records_applied=max_records_applied,
            partial_reason=(
                "bounded_record_count_unknown"
                if returned_record_count
                else "no_valid_record"
            ),
            candidate_record_count=None,
            deduplicated_record_count=deduplicated_record_count,
        )
    if expected > spec.max_records and returned_record_count >= spec.max_records:
        return StructuredCompleteness(
            status=StructuredCompletenessStatus.COMPLETE,
            expected_bounded_record_count=expected,
            returned_record_count=returned_record_count,
            max_records_applied=True,
            partial_reason="truncated_by_limit",
            candidate_record_count=candidate_count,
            deduplicated_record_count=deduplicated_record_count,
        )
    if returned_record_count >= expected:
        return StructuredCompleteness(
            status=StructuredCompletenessStatus.COMPLETE,
            expected_bounded_record_count=expected,
            returned_record_count=returned_record_count,
            max_records_applied=max_records_applied,
            candidate_record_count=candidate_count,
            deduplicated_record_count=deduplicated_record_count,
        )
    return StructuredCompleteness(
        status=(
            StructuredCompletenessStatus.PARTIAL_SUPPORTED
            if returned_record_count and spec.allow_partial
            else StructuredCompletenessStatus.INCOMPLETE_UNSAFE
        ),
        expected_bounded_record_count=expected,
        returned_record_count=returned_record_count,
        max_records_applied=max_records_applied,
        partial_reason="missing_supported_records",
        candidate_record_count=candidate_count,
        deduplicated_record_count=deduplicated_record_count,
    )


def parse_and_validate_records(
    raw_response: str,
    spec: AnswerSpecification,
    source_texts: list[str],
) -> StructuredValidationResult:
    """Parse model JSON and validate fields, ownership, pairing, and coverage."""

    cleaned = _strip_json_wrapper(raw_response)
    try:
        payload = json.loads(cleaned)
    except (TypeError, ValueError, json.JSONDecodeError):
        return StructuredValidationResult(status="invalid", errors=("invalid_json",))
    if not isinstance(payload, dict):
        return StructuredValidationResult(status="invalid", errors=("object_required",))

    raw_records = payload.get("records")
    compatibility_items = raw_records is None and isinstance(payload.get("items"), list)
    if raw_records is None:
        raw_records = payload.get("items")
    if not isinstance(raw_records, list):
        return StructuredValidationResult(status="invalid", errors=("records_required",))

    repair_decisions: list[dict[str, Any]] = []
    if not compatibility_items and spec.is_records:
        raw_records, repair_decisions = _repair_records_from_unique_candidates(
            raw_records,
            spec,
            source_texts,
        )

    fields_by_key = {item.key: item for item in spec.requested_fields}
    valid_records: list[StructuredRecord] = []
    errors: list[str] = []
    unsupported_constraints: list[SemanticIssue] = []
    missing: set[str] = set()
    seen: set[tuple[str, ...]] = set()
    field_decisions: list[dict[str, Any]] = []
    semantic_decisions: list[dict[str, Any]] = []
    pairing_decisions: list[dict[str, Any]] = []
    duplicate_count = 0
    accepted_before_dedupe = 0
    processed_records = 0

    records_to_validate = raw_records[: spec.max_records]
    for record_index, raw_record in enumerate(records_to_validate, start=1):
        processed_records += 1
        if not isinstance(raw_record, dict):
            errors.append("record_not_object")
            pairing_decisions.append(
                {
                    "record_index": record_index,
                    "status": "rejected",
                    "reason": "record_not_object",
                }
            )
            continue
        raw_fields = raw_record.get("fields")
        raw_evidence = raw_record.get("evidence")
        raw_semantic = raw_record.get("semantic_evidence")
        if raw_semantic is None:
            raw_semantic = raw_record.get("constraint_evidence")
        if compatibility_items:
            # The old ENTITY_LIST payload remains accepted at the boundary;
            # internally it is converted into the same generic record shape.
            raw_fields = {
                "name": raw_record.get("name"),
                "role": raw_record.get("position"),
            }
            source_value = raw_record.get("source")
            raw_evidence = {
                key: (
                    {"source": source_value, "quote": value}
                    if value not in (None, "")
                    else None
                )
                for key, value in raw_fields.items()
            }
            raw_semantic = {}
        if not isinstance(raw_fields, dict):
            errors.append("fields_required")
            pairing_decisions.append(
                {
                    "record_index": record_index,
                    "status": "rejected",
                    "reason": "fields_required",
                }
            )
            continue
        if not isinstance(raw_evidence, dict):
            raw_evidence = {}

        fields: dict[str, str | None] = {}
        evidence_map: dict[str, FieldEvidence | None] = {}
        semantic_evidence_map: dict[str, FieldEvidence | None] = {}
        semantic_issues: list[SemanticIssue] = []
        record_invalid = False
        for key, field_spec in fields_by_key.items():
            raw_value = raw_fields.get(key)
            value = _record_value_from_model(raw_value)
            fields[key] = value
            raw_ev = raw_evidence.get(key)
            if value is None:
                evidence_map[key] = None
                if field_spec.required:
                    missing.add(field_spec.description)
                if field_spec.required and not spec.allow_partial:
                    record_invalid = True
                    errors.append(f"missing_required_field:{key}")
                field_decisions.append(
                    {
                        "record_index": record_index,
                        "field": key,
                        "value": None,
                        "decision": "missing",
                        "reason": "required_field_missing"
                        if field_spec.required
                        else "optional_field_missing",
                    }
                )
                continue
            if not isinstance(raw_ev, dict):
                # Generic ``records`` must carry field-level evidence. Only
                # the legacy ``items`` alias may derive a quote from its value.
                if not compatibility_items:
                    record_invalid = True
                    errors.append(f"missing_evidence:{key}")
                    field_decisions.append(
                        {
                            "record_index": record_index,
                            "field": key,
                            "value": value,
                            "decision": "rejected",
                            "reason": "missing_evidence",
                        }
                    )
                    continue
                raw_ev = {"source": raw_record.get("source"), "quote": value}
            source_index = _coerce_source_index(raw_ev.get("source"))
            if source_index is None:
                record_invalid = True
                errors.append(f"invalid_source:{key}")
                field_decisions.append(
                    {
                        "record_index": record_index,
                        "field": key,
                        "value": value,
                        "decision": "rejected",
                        "reason": "invalid_source",
                    }
                )
                continue
            raw_quote = raw_ev.get("quote")
            if raw_quote in (None, "") and not compatibility_items:
                record_invalid = True
                errors.append(f"missing_evidence:{key}")
                field_decisions.append(
                    {
                        "record_index": record_index,
                        "field": key,
                        "value": value,
                        "source": source_index,
                        "decision": "rejected",
                        "reason": "missing_quote",
                    }
                )
                continue
            quote = " ".join(str(raw_quote or value).split())
            field_evidence = FieldEvidence(source=source_index, quote=quote)
            if not _value_supported(value, field_evidence, source_texts, spec, field_spec):
                record_invalid = True
                errors.append(f"ungrounded_field:{key}")
                field_decisions.append(
                    {
                        "record_index": record_index,
                        "field": key,
                        "value": value,
                        "source": source_index,
                        "quote": quote,
                        "decision": "rejected",
                        "reason": "field_value_or_quote_not_grounded",
                    }
                )
                continue
            evidence_map[key] = field_evidence
            field_decisions.append(
                {
                    "record_index": record_index,
                    "field": key,
                    "value": value,
                    "source": source_index,
                    "quote": quote,
                    "decision": "accepted",
                    "reason": "source_quote_and_value_grounded",
                }
            )

        for constraint in _semantic_constraints_for_spec(spec):
            raw_semantic_evidence = _lookup_semantic_evidence(
                raw_semantic,
                constraint,
            )
            if raw_semantic_evidence is None:
                semantic_issues.append(
                    SemanticIssue(
                        kind=constraint.kind,
                        key=constraint.key,
                        requested=constraint.value,
                        reason="missing_semantic_evidence",
                    )
                )
                semantic_evidence_map[constraint.constraint_id] = None
                semantic_decisions.append(
                    {
                        "record_index": record_index,
                        "constraint": constraint.constraint_id,
                        "decision": "partial",
                        "reason": "missing_semantic_evidence",
                    }
                )
                continue
            if not isinstance(raw_semantic_evidence, Mapping):
                record_invalid = True
                errors.append(f"invalid_semantic_evidence:{constraint.constraint_id}")
                semantic_decisions.append(
                    {
                        "record_index": record_index,
                        "constraint": constraint.constraint_id,
                        "decision": "rejected",
                        "reason": "invalid_semantic_evidence",
                    }
                )
                continue
            source_index = _coerce_source_index(raw_semantic_evidence.get("source"))
            if source_index is None:
                record_invalid = True
                errors.append(f"invalid_semantic_source:{constraint.constraint_id}")
                semantic_decisions.append(
                    {
                        "record_index": record_index,
                        "constraint": constraint.constraint_id,
                        "decision": "rejected",
                        "reason": "invalid_source",
                    }
                )
                continue
            quote = " ".join(
                str(raw_semantic_evidence.get("quote") or "").split()
            )
            semantic_field_evidence = FieldEvidence(
                source=source_index,
                quote=quote,
            )
            if not (
                1 <= source_index <= len(source_texts)
                and quote
                and _record_text_supported(
                    source_texts[source_index - 1],
                    quote,
                    reject_negated=False,
                    require_boundary=False,
                )
            ):
                record_invalid = True
                errors.append(f"ungrounded_semantic:{constraint.constraint_id}")
                semantic_decisions.append(
                    {
                        "record_index": record_index,
                        "constraint": constraint.constraint_id,
                        "source": source_index,
                        "quote": quote,
                        "decision": "rejected",
                        "reason": "quote_not_grounded_in_source",
                    }
                )
                continue
            semantic_evidence_map[constraint.constraint_id] = semantic_field_evidence
            match_status = _semantic_match_status(constraint, quote)
            if match_status != "supported":
                semantic_issues.append(
                    SemanticIssue(
                        kind=constraint.kind,
                        key=constraint.key,
                        requested=constraint.value,
                        observed=quote,
                        source=source_index,
                        quote=quote,
                        reason=match_status,
                    )
                )
            semantic_decisions.append(
                {
                    "record_index": record_index,
                    "constraint": constraint.constraint_id,
                    "source": source_index,
                    "quote": quote,
                    "decision": "accepted"
                    if match_status == "supported"
                    else "partial",
                    "reason": match_status,
                }
            )

        if record_invalid:
            pairing_decisions.append(
                {
                    "record_index": record_index,
                    "status": "not_evaluated",
                    "reason": "field_or_semantic_validation_failed",
                }
            )
            continue
        if not any(value for value in fields.values()):
            errors.append("empty_record")
            pairing_decisions.append(
                {
                    "record_index": record_index,
                    "status": "rejected",
                    "reason": "empty_record",
                }
            )
            continue
        if semantic_issues and spec.unsupported_qualifier_policy == "refusal":
            errors.extend(
                f"unsupported_semantic:{issue.constraint_id}"
                for issue in semantic_issues
            )
            pairing_decisions.append(
                {
                    "record_index": record_index,
                    "status": "rejected",
                    "reason": "unsupported_semantic",
                }
            )
            continue
        record = StructuredRecord(
            fields=fields,
            evidence=evidence_map,
            semantic_evidence=semantic_evidence_map,
        )
        if not _record_relation_supported(record, source_texts, spec):
            errors.append("cross_column_or_row_pairing")
            pairing_decisions.append(
                {
                    "record_index": record_index,
                    "status": "rejected",
                    "reason": "cross_column_or_row_pairing",
                }
            )
            continue
        pairing_decisions.append(
            {
                "record_index": record_index,
                "status": "accepted",
                "reason": "same_structural_or_bounded_record_unit",
            }
        )
        accepted_before_dedupe += 1
        source_signature = tuple(
            str(evidence.source)
            for field in spec.requested_fields
            if (evidence := evidence_map.get(field.key)) is not None
        )
        key = tuple(
            [
                *(_record_skeleton(fields.get(field.key) or "") for field in spec.requested_fields),
                *source_signature,
            ]
        )
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        valid_records.append(record)
        unsupported_constraints.extend(semantic_issues)

    unpaired: list[UnpairedValue] = []
    raw_unpaired = payload.get("unpaired_values")
    if isinstance(raw_unpaired, list):
        for item in raw_unpaired:
            if not isinstance(item, dict):
                continue
            value = " ".join(str(item.get("value") or "").split())
            field = " ".join(str(item.get("field") or "").split())
            source_index = _coerce_source_index(item.get("source"))
            if source_index is None:
                continue
            if (
                value
                and field
                and 1 <= source_index <= len(source_texts)
                and _record_text_supported(
                    source_texts[source_index - 1],
                    value,
                    reject_negated=False,
                )
            ):
                unpaired.append(UnpairedValue(field, value, source_index))

    completeness = _completeness_for_result(
        spec,
        source_texts,
        returned_record_count=len(valid_records),
        parsed_record_count=len(raw_records),
        deduplicated_record_count=duplicate_count,
    )
    diagnostics = {
        "parsed_record_count": len(raw_records),
        "validated_record_count": len(valid_records),
        "rejected_record_count": max(0, processed_records - accepted_before_dedupe),
        "deduplicated_record_count": duplicate_count,
        "max_records_applied": len(raw_records) > spec.max_records,
        "field_decisions": field_decisions,
        "semantic_constraint_decisions": semantic_decisions,
        "pairing_decisions": pairing_decisions,
        "unique_candidate_repairs": repair_decisions,
        "completeness": completeness.to_dict(),
    }
    if not valid_records:
        return StructuredValidationResult(
            status="invalid" if raw_records and errors else "not_found",
            unpaired_values=tuple(unpaired),
            unsupported_constraints=tuple(unsupported_constraints),
            errors=tuple(errors),
            completeness=completeness,
            parsed_record_count=len(raw_records),
            validated_record_count=0,
            rejected_record_count=max(0, processed_records - accepted_before_dedupe),
            deduplicated_record_count=duplicate_count,
            diagnostics=diagnostics,
        )
    status = (
        "partial"
        if missing
        or errors
        or unsupported_constraints
        or completeness.status
        in {
            StructuredCompletenessStatus.PARTIAL_SUPPORTED,
            StructuredCompletenessStatus.UNKNOWN,
        }
        else "complete"
    )
    if completeness.status is StructuredCompletenessStatus.INCOMPLETE_UNSAFE:
        status = "invalid"
    if unsupported_constraints and spec.unsupported_qualifier_policy == "clarify":
        status = "clarify"
    return StructuredValidationResult(
        status=status,
        records=tuple(valid_records),
        unpaired_values=tuple(unpaired),
        unsupported_constraints=tuple(unsupported_constraints),
        missing_fields=tuple(sorted(missing)),
        errors=tuple(errors),
        completeness=completeness,
        parsed_record_count=len(raw_records),
        validated_record_count=len(valid_records),
        rejected_record_count=max(0, processed_records - accepted_before_dedupe),
        deduplicated_record_count=duplicate_count,
        diagnostics=diagnostics,
    )


def _render_field_label(field: RequestedField) -> str:
    return field.description.rstrip(" :：")


def _render_record_field_value(
    field: RequestedField,
    value: str,
    evidence: FieldEvidence | None,
) -> str:
    label = f"{field.key} {field.description}".casefold()
    if (
        evidence is not None
        and re.search(r"ผู้เขียน", label)
        and re.search(r"จำนวน|กี่คน|count|number", label)
        and _derived_author_field_supported(value, evidence.quote, field)
    ):
        return f"{value} คน"
    return value


def render_structured_records(
    validation: StructuredValidationResult,
    spec: AnswerSpecification,
) -> str | None:
    """Render validated records without allowing model-authored prose."""

    if validation.status in {"invalid", "not_found", "clarify"} or not validation.records:
        return None
    lines: list[str] = []
    legacy_pair = spec.render_style == "legacy_pair" and {
        field.key for field in spec.requested_fields
    } >= {"name", "role"}
    for record in validation.records:
        populated = [
            (
                field,
                normalize_known_ocr_artifacts(
                    str(record.fields.get(field.key) or "")
                ).strip(),
                record.evidence.get(field.key),
            )
            for field in spec.requested_fields
            if record.fields.get(field.key)
        ]
        if not populated:
            continue
        source_ids = {
            evidence.source
            for _, _, evidence in populated
            if evidence is not None
        }
        source_index = min(source_ids) if source_ids else 1
        if legacy_pair:
            name = next((value for field, value, _ in populated if field.key == "name"), None)
            role = next((value for field, value, _ in populated if field.key == "role"), None)
            line = f"- {name}"
            if role:
                line += f" — {role}"
            lines.append(f"{line} [{source_index}]")
            continue
        if len(spec.requested_fields) == 1:
            # A one-field answer is already self-describing from the query;
            # exposing the planner's field description would leak an internal
            # label such as "name or item that owns the data" to users.
            values = next(value for _, value, _ in populated if value)
        else:
            values = "; ".join(
                f"{_render_field_label(field)}: {_render_record_field_value(field, value, evidence)}"
                for field, value, evidence in populated
                if value
            )
        lines.append(f"- {values} [{source_index}]")

    if not lines:
        return None
    # The old compatibility surface never exposed a machine-generated status
    # line.  Keep that compatibility output stable; the generic renderer
    # still reports partial evidence for new Answer Specifications.
    if validation.unsupported_constraints and spec.planner_reason != "legacy_entity_list_alias":
        seen_issues: set[tuple[str, str | None, int | None]] = set()
        for issue in validation.unsupported_constraints:
            issue_key = (issue.constraint_id, issue.observed, issue.source)
            if issue_key in seen_issues:
                continue
            seen_issues.add(issue_key)
            if issue.observed:
                message = (
                    f"สถานะ: partial — เอกสารระบุ {issue.observed} "
                    f"แต่ไม่ได้ระบุว่า {issue.requested}"
                )
            else:
                message = (
                    f"สถานะ: partial — เอกสารไม่ระบุหลักฐานสำหรับ "
                    f"{issue.requested}"
                )
            if issue.source is not None:
                message += f" [{issue.source}]"
            lines.insert(0, message)
    if (
        validation.status == "partial"
        and validation.missing_fields
        and spec.planner_reason != "legacy_entity_list_alias"
    ):
        missing = ", ".join(validation.missing_fields) or "บางฟิลด์"
        lines.insert(0, f"สถานะ: partial — เอกสารไม่ระบุหลักฐานสำหรับ {missing}")
    if (
        validation.completeness.status
        is StructuredCompletenessStatus.PARTIAL_SUPPORTED
    ):
        lines.insert(
            0,
            "สถานะ: partial — แสดงเฉพาะรายการที่มีหลักฐานรองรับ "
            f"{validation.completeness.returned_record_count} รายการ จากขอบเขตที่ตรวจพบ",
        )
    elif validation.completeness.status is StructuredCompletenessStatus.UNKNOWN:
        lines.insert(
            0,
            "สถานะ: partial — ไม่สามารถยืนยันจำนวนรายการทั้งหมด "
            "จากขอบเขตหลักฐานที่มีได้",
        )
    elif validation.completeness.partial_reason == "truncated_by_limit":
        lines.insert(
            0,
            "สถานะ: capped — แสดงรายการตามขีดจำกัดที่ร้องขอ "
            f"({validation.completeness.returned_record_count})",
        )
    if validation.unpaired_values:
        for item in validation.unpaired_values:
            lines.append(
                f"- {item.field} (ยังจับคู่กับรายการไม่ได้): {item.value} [{item.source}]"
            )
    return "\n".join(lines)


def validate_rendered_record_details(
    text: str,
    source_texts: list[str],
    spec: AnswerSpecification,
) -> tuple[RenderedRecordProof, ...]:
    """Return source-owned proof for each valid rendered record line.

    This is intentionally the same conservative contract as the legacy
    boolean validator, but preserves the field values and source ownership so
    canonical finalization does not have to rediscover them from prose.
    """

    if not source_texts or not spec.is_records:
        return ()
    legacy_pair = spec.render_style == "legacy_pair" and {
        field.key for field in spec.requested_fields
    } >= {"name", "role"}
    proofs: list[RenderedRecordProof] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.casefold().startswith("สถานะ:") or line.casefold().startswith("status:"):
            continue
        cited = re.findall(r"\[(\d+)\]", line)
        if len(cited) != 1:
            return ()
        source_index = int(cited[0])
        if not 1 <= source_index <= len(source_texts):
            return ()
        without_citation = re.sub(r"\s*\[\d+\]\s*$", "", line).strip()
        without_markup = without_citation.lstrip("- ")
        if not without_markup:
            continue
        labeled_fields: dict[str, str] = {}
        field_pairs = tuple(
            (
                match.group("label").strip(),
                match.group("value").strip(),
            )
            for match in re.finditer(
                r"(?P<label>[^:;|]+):\s*(?P<value>[^;|]+)",
                without_markup,
            )
        )
        if field_pairs and len(spec.requested_fields) > 1:
            fields_by_key = {field.key: field for field in spec.requested_fields}
            for label, value in field_pairs:
                field_key = _rendered_field_key(label, spec.requested_fields)
                if (
                    field_key is None
                    or field_key in labeled_fields
                    or not value
                ):
                    return ()
                field = fields_by_key[field_key]
                if not _source_field_value_supported(
                    source_texts[source_index - 1],
                    value,
                    field,
                ):
                    return ()
                labeled_fields[field_key] = value
        if " — " in without_markup:
            values = [part.strip() for part in without_markup.split(" — ", 1)]
        elif labeled_fields:
            values = list(labeled_fields.values())
        else:
            values = [
                value.strip()
                for value in re.findall(r":\s*([^;]+)", without_markup)
            ]
            if not values and len(spec.requested_fields) == 1:
                values = [without_markup]
            if not values and spec.render_style == "legacy_pair":
                values = [without_markup]
        if not values or any(
            value
            and not _record_text_supported(
                source_texts[source_index - 1],
                value,
                )
            for value in values
        ):
            return ()
        rendered_fields: dict[str, str | None] = {}
        rendered_evidence: dict[str, FieldEvidence | None] = {}
        if labeled_fields:
            for field in spec.requested_fields:
                value = labeled_fields.get(field.key)
                if value is not None:
                    rendered_fields[field.key] = value
                    rendered_evidence[field.key] = FieldEvidence(source_index, value)
        elif legacy_pair or " — " in without_markup:
            for field, value in zip(spec.requested_fields, values, strict=False):
                rendered_fields[field.key] = value
                rendered_evidence[field.key] = FieldEvidence(source_index, value)
        elif len(spec.requested_fields) == 1:
            field = spec.requested_fields[0]
            rendered_fields[field.key] = values[0]
            rendered_evidence[field.key] = FieldEvidence(source_index, values[0])
        else:
            for field, value in zip(spec.requested_fields, values, strict=False):
                rendered_fields[field.key] = value
                rendered_evidence[field.key] = FieldEvidence(source_index, value)
        if len([value for value in rendered_fields.values() if value]) > 1:
            rendered_record = StructuredRecord(
                fields=rendered_fields,
                evidence=rendered_evidence,
            )
            if not _record_relation_supported(rendered_record, source_texts, spec):
                return ()
        field_values = tuple(
            (key, value)
            for key, value in rendered_fields.items()
            if value is not None and str(value).strip()
        )
        if not field_values:
            return ()
        identity = next(
            (
                value
                for key, value in field_values
                if key.casefold()
                in {"id", "item", "record", "record_id", "identifier", "name"}
            ),
            None,
        )
        proofs.append(
            RenderedRecordProof(
                claim_text=without_markup,
                source_index=source_index,
                field_values=field_values,
                supporting_values=tuple(value for _key, value in field_values),
                identity=identity,
            )
        )
    return tuple(proofs)


def validate_rendered_records(
    text: str,
    source_texts: list[str],
    spec: AnswerSpecification,
) -> bool:
    """Finalizer-side compatibility wrapper for rendered record validation."""

    return bool(validate_rendered_record_details(text, source_texts, spec))


def is_record_answer_spec(spec: AnswerSpecification | None) -> bool:
    return bool(spec and spec.is_records)
