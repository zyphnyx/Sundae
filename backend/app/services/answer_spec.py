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
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping

from app.utils.query_intent import AnswerContract, QueryClassification, QueryIntent


class AnswerShape(str, Enum):
    SCALAR = "scalar"
    RECORD = "record"
    RECORDS = "records"
    SUMMARY = "summary"
    COMPARISON = "comparison"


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
    allow_partial: bool = True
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
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


LITERAL_ANSWER_OPERATIONS = frozenset({"extract", "show", "list", "direct_structure"})


def is_literal_answer_spec(spec: AnswerSpecification | None) -> bool:
    """Return whether grounded evidence may be rendered without synthesis."""

    return spec is not None and spec.operation.casefold() in LITERAL_ANSWER_OPERATIONS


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


@dataclass(frozen=True, slots=True)
class StructuredValidationResult:
    """Validated extraction result and its quality state."""

    status: str
    records: tuple[StructuredRecord, ...] = ()
    unpaired_values: tuple[UnpairedValue, ...] = ()
    unsupported_constraints: tuple[SemanticIssue, ...] = ()
    missing_fields: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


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
    "date": "วันที่จัดหรือวันที่เกี่ยวข้อง",
    "location": "สถานที่",
    "registration_number": "เลขทะเบียน",
    "missing_fields": "ข้อมูลหรือฟิลด์ที่ขาด",
}

_RECORD_CUE_RE = re.compile(
    r"แต่ละ|รายการ|รายชื่อ|ใคร|ใครบ้าง|ผู้ใด|บุคคลใด|พร้อม|ข้อมูลไม่ครบ|"
    r"ชื่อ\s*(?:และ|กับ)|\b(?:each|list|who|which|records?|with|per)\b",
    re.IGNORECASE,
)
_MANY_CUE_RE = re.compile(
    r"บ้าง|แต่ละ|รายชื่อ|หลาย|ใคร|ใครบ้าง|ผู้ใด|บุคคลใด|รายการใด|"
    r"\b(?:each|list|who|which|all|records?)\b",
    re.IGNORECASE,
)
_FIELD_SEPARATOR_RE = re.compile(r"(?:พร้อม|และ|กับ|รวมถึง|with|and|&|,|/)", re.IGNORECASE)
_FIELD_REQUEST_RE = re.compile(
    r"(?:มี|พร้อม|และ|กับ|รวมถึง|ประกอบด้วย|ระบุ|แสดง|with|and)\s*"
    r"(?P<tail>[^?]+?)(?=\s*(?:อะไร|ใด|บ้าง|เท่าไร|เท่าไหร่|which|what|$))",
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
    r"\b(?:explain|describe|elaborate|what does|how does|why)\b)",
    re.IGNORECASE,
)
_ANALYZE_OPERATION_RE = re.compile(
    r"(?:วิเคราะห์|ประเมิน|ตีความ|\b(?:analy[sz]e|assess|evaluate|interpret)\b)",
    re.IGNORECASE,
)
_LITERAL_OPERATION_RE = re.compile(
    r"(?:แสดง|คัดลอก|ยกข้อความ|อ่านข้อความ|ถอดข้อความ|"
    r"กล่าว(?:ไว้)?ว่า(?:อย่างไร|ยังไง)(?:บ้าง)?|"
    r"ระบุ(?:ไว้)?ว่า(?:อย่างไร|ยังไง)(?:บ้าง)?|"
    r"เขียน(?:ไว้)?ว่า(?:อย่างไร|ยังไง)(?:บ้าง)?|"
    r"\b(?:show|display|extract|quote|list|transcribe)\b)",
    re.IGNORECASE,
)
_OPEN_QUESTION_RE = re.compile(
    r"(?:อะไร|อย่างไร|เพราะเหตุใด|เหตุใด|\b(?:what|how|why)\b)",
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


def _compact(text: str) -> str:
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", (text or "").casefold())


def _stable_dynamic_key(description: str) -> str:
    compact = _compact(description)
    if not compact:
        return "field"
    digest = hashlib.sha1(compact.encode("utf-8")).hexdigest()[:8]
    return f"field_{digest}"


def _family_for_phrase(phrase: str) -> str | None:
    compact = _compact(phrase)
    if not compact:
        return None
    # Longest aliases first prevents ``วัน`` from winning over ``วันเรียน``.
    matches: list[tuple[int, str]] = []
    for family, aliases in _FIELD_FAMILIES:
        for alias in aliases:
            alias_compact = _compact(alias)
            if alias_compact and alias_compact in compact:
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


def _identity_field(text: str) -> RequestedField | None:
    normalized = text.casefold()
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
    if re.search(r"ชื่อ|รายชื่อ|ใคร|บุคคล|ผู้แทน|คน|who|which|list", normalized, re.IGNORECASE):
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
    compact_text = _compact(normalized)
    for family, aliases in _FIELD_FAMILIES:
        best: tuple[int, str] | None = None
        for alias in aliases:
            alias_compact = _compact(alias)
            offset = compact_text.find(alias_compact) if alias_compact else -1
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
    for match in _FIELD_REQUEST_RE.finditer(text):
        tail = match.group("tail")
        for phrase in _FIELD_SEPARATOR_RE.split(tail):
            cleaned = re.sub(
                r"^(?:แต่ละ|รายการ|รายชื่อ|ข้อมูล|บุคคล|คน|ของ|the|a)\s+",
                "",
                phrase.strip(),
                flags=re.IGNORECASE,
            ).strip(" \t\r\n:;,.?()[]{}")
            if not cleaned or len(cleaned) > 80:
                continue
            if cleaned in {
                "\u0e1c\u0e39\u0e49",
                "\u0e1c\u0e39\u0e49\u0e43\u0e14",
                "\u0e17\u0e48\u0e32\u0e19",
                "\u0e17\u0e48\u0e32\u0e19\u0e43\u0e14",
            }:
                continue
            field = _field_from_phrase(cleaned, required=True)
            if field is None or field.key in known_keys:
                continue
            # If a phrase contains a known semantic alias, the known field
            # already owns it; only retain genuinely new descriptions.
            if _family_for_phrase(cleaned) is not None:
                continue
            dynamic.append(field)
            known_keys.add(field.key)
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


def _extract_scope(text: str) -> dict[str, str]:
    scopes: dict[str, str] = {}
    # Accept both ``จาก X`` and Thai text without a space, such as ``จากX``.
    for match in _SEMANTIC_SCOPE_RE.finditer(text):
        value = " ".join(match.group("scope").split()).strip(" -–—")
        if value and len(value) <= 120:
            scopes["organization"] = value
            break
    if not scopes:
        match = _LEADING_ORGANIZATION_SCOPE_RE.search(text)
        if match:
            value = " ".join(match.group("scope").split()).strip(" -â€“â€”")
            compact = _compact(value)
            if (
                value
                and len(value) <= 120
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
    for family in ("product", "course", "project", "event", "company"):
        if any(_compact(alias) in compact for alias in dict(_FIELD_FAMILIES)[family]):
            return family
    if any(token in compact for token in ("บุคคล", "ผู้แทน", "อาจารย์", "วิทยากร", "กรรมการ", "ใคร")):
        return "person"
    return None


def _is_generic_record_question(text: str, classification: QueryClassification) -> bool:
    if classification.answer_contract is AnswerContract.ENTITY_LIST:
        return True
    fields = _extract_known_fields(text)
    qualifiers, relations = _extract_semantic_constraints(text)
    semantic_record_shape = bool(
        (qualifiers or relations)
        and _identity_field(text) is not None
        and (
            _RECORD_CUE_RE.search(text)
            or (relations and re.search(r"(?:ใด|\bwhich\b)", text, re.IGNORECASE))
        )
    )
    return bool(
        semantic_record_shape
        or (_RECORD_CUE_RE.search(text) and (len(fields) >= 2 or _MANY_CUE_RE.search(text)))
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
    if operation == "summarize" and not record_question:
        return AnswerSpecification(
            answer_shape=AnswerShape.SUMMARY,
            operation="summarize",
            cardinality="many",
            allow_partial=False,
            confidence=0.99,
            planner_reason="high_level_summary_intent",
        )
    if operation == "compare" and not record_question:
        return AnswerSpecification(
            answer_shape=AnswerShape.COMPARISON,
            operation="compare",
            cardinality="many",
            allow_partial=True,
            confidence=0.99,
            planner_reason="high_level_comparison_intent",
        )
    if operation in {"explain", "analyze"} and not record_question:
        return AnswerSpecification(
            answer_shape=AnswerShape.SCALAR,
            operation=operation,
            cardinality="one",
            allow_partial=True,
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
            record_type="entity",
            requested_fields=(
                RequestedField(
                    key="overview",
                    description="ข้อมูลที่อธิบายสิ่งที่ถาม",
                    required=True,
                ),
            ),
            scope={"entity": classification.answer_subject or normalized},
            allow_partial=True,
            confidence=0.95,
            planner_reason="entity_overview_compatibility_route",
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
        scope=_extract_scope(normalized),
        qualifiers=qualifiers,
        relations=relations,
        filters=tuple(filters),
        allow_partial=True,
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
        allow_partial=True,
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
    value_compact = _compact(value)
    if not value_compact:
        return None
    for match in re.finditer(
        r"\[Table column (?P<number>\d+)\]\s*(?P<body>[\s\S]*?)\s*\[/Table column (?P=number)\]",
        source,
        flags=re.IGNORECASE,
    ):
        if value_compact in _compact(match.group("body")):
            return int(match.group("number"))
    return None


def _source_marker(source: str, value: str, marker: str) -> str | None:
    """Return an explicit layout/section marker that owns a value."""

    value_compact = _compact(value)
    if not value_compact:
        return None
    pattern = re.compile(
        rf"\[{re.escape(marker)}\s+(?P<id>[^\]]+)\]\s*"
        rf"(?P<body>[\s\S]*?)\s*\[/{re.escape(marker)}\s+(?P=id)\]",
        re.IGNORECASE,
    )
    for match in pattern.finditer(source):
        if value_compact in _compact(match.group("body")):
            return match.group("id").strip()
    return None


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
    for alias in constraint.aliases:
        alias_compact = _compact(alias)
        if alias_compact and alias_compact in quote_compact:
            return "near_match"
    return "unsupported"


def _value_supported(
    value: str,
    evidence: FieldEvidence,
    source_texts: list[str],
    spec: AnswerSpecification,
) -> bool:
    if not (1 <= evidence.source <= len(source_texts)):
        return False
    source = source_texts[evidence.source - 1]
    value_compact = _compact(value)
    quote_compact = _compact(evidence.quote)
    source_compact = _compact(source)
    if not value_compact or value_compact not in source_compact:
        return False
    if quote_compact and value_compact not in quote_compact:
        return False
    for scope_value in spec.scope.values():
        scope_compact = _compact(scope_value)
        if scope_compact and scope_compact not in source_compact:
            return False
    return True


def _record_relation_supported(
    record: StructuredRecord,
    source_texts: list[str],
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
    if len(populated) <= 1:
        return True
    source = source_texts[next(iter(sources)) - 1]
    columns = {
        _source_column(source, value or "")
        for _, value, _ in populated
        if value
    }
    columns.discard(None)
    # Explicit layout ownership is stronger than proximity. Do not pair
    # values from neighboring table columns.
    if len(columns) > 1:
        return False
    for marker in ("Table row", "Section", "Organization"):
        owners = {
            _source_marker(source, value or "", marker)
            for _, value, _ in populated
        }
        owners.discard(None)
        if len(owners) > 1:
            return False
    source_compact = _compact(source)
    offsets = [source_compact.find(_compact(value or "")) for _, value, _ in populated]
    offsets = [offset for offset in offsets if offset >= 0]
    return not offsets or max(offsets) - min(offsets) <= 700


def parse_and_validate_records(
    raw_response: str,
    spec: AnswerSpecification,
    source_texts: list[str],
) -> StructuredValidationResult:
    """Parse model JSON and validate every populated field independently."""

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
    if not raw_records:
        return StructuredValidationResult(status="not_found")

    fields_by_key = {item.key: item for item in spec.requested_fields}
    valid_records: list[StructuredRecord] = []
    errors: list[str] = []
    unsupported_constraints: list[SemanticIssue] = []
    missing: set[str] = set()
    seen: set[tuple[str, ...]] = set()

    for raw_record in raw_records[: spec.max_records]:
        if not isinstance(raw_record, dict):
            errors.append("record_not_object")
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
            value = None if raw_value in (None, "") else " ".join(str(raw_value).split())
            fields[key] = value
            raw_ev = raw_evidence.get(key)
            if value is None:
                evidence_map[key] = None
                if field_spec.required:
                    missing.add(field_spec.description)
                elif not spec.allow_partial:
                    missing.add(field_spec.description)
                continue
            if not isinstance(raw_ev, dict):
                # Generic ``records`` must carry field-level evidence. Only
                # the legacy ``items`` alias may derive a quote from its value.
                if not compatibility_items:
                    record_invalid = True
                    errors.append(f"missing_evidence:{key}")
                    continue
                raw_ev = {"source": raw_record.get("source"), "quote": value}
            try:
                source_index = int(raw_ev.get("source"))
            except (TypeError, ValueError):
                record_invalid = True
                errors.append(f"invalid_source:{key}")
                continue
            quote = " ".join(str(raw_ev.get("quote") or value).split())
            field_evidence = FieldEvidence(source=source_index, quote=quote)
            if not _value_supported(value, field_evidence, source_texts, spec):
                record_invalid = True
                errors.append(f"ungrounded_field:{key}")
                continue
            evidence_map[key] = field_evidence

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
                continue
            if not isinstance(raw_semantic_evidence, Mapping):
                record_invalid = True
                errors.append(f"invalid_semantic_evidence:{constraint.constraint_id}")
                continue
            try:
                source_index = int(raw_semantic_evidence.get("source"))
            except (TypeError, ValueError):
                record_invalid = True
                errors.append(f"invalid_semantic_source:{constraint.constraint_id}")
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
                and _compact(quote)
                in _compact(source_texts[source_index - 1])
            ):
                record_invalid = True
                errors.append(f"ungrounded_semantic:{constraint.constraint_id}")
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

        if record_invalid:
            continue
        if not any(value for value in fields.values()):
            errors.append("empty_record")
            continue
        if semantic_issues and spec.unsupported_qualifier_policy == "refusal":
            errors.extend(
                f"unsupported_semantic:{issue.constraint_id}"
                for issue in semantic_issues
            )
            continue
        record = StructuredRecord(
            fields=fields,
            evidence=evidence_map,
            semantic_evidence=semantic_evidence_map,
        )
        if not _record_relation_supported(record, source_texts):
            errors.append("cross_column_or_row_pairing")
            continue
        key = tuple(_compact(fields.get(field.key) or "") for field in spec.requested_fields)
        if key in seen:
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
            try:
                source_index = int(item.get("source"))
            except (TypeError, ValueError):
                continue
            if (
                value
                and field
                and 1 <= source_index <= len(source_texts)
                and _compact(value) in _compact(source_texts[source_index - 1])
            ):
                unpaired.append(UnpairedValue(field, value, source_index))

    if not valid_records:
        return StructuredValidationResult(
            status="invalid" if raw_records and errors else "not_found",
            unpaired_values=tuple(unpaired),
            unsupported_constraints=tuple(unsupported_constraints),
            errors=tuple(errors),
        )
    status = "partial" if missing or errors or unsupported_constraints else "complete"
    if unsupported_constraints and spec.unsupported_qualifier_policy == "clarify":
        status = "clarify"
    return StructuredValidationResult(
        status=status,
        records=tuple(valid_records),
        unpaired_values=tuple(unpaired),
        unsupported_constraints=tuple(unsupported_constraints),
        missing_fields=tuple(sorted(missing)),
        errors=tuple(errors),
    )


def _render_field_label(field: RequestedField) -> str:
    return field.description.rstrip(" :：")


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
            (field, record.fields.get(field.key), record.evidence.get(field.key))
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
                f"{_render_field_label(field)}: {value}"
                for field, value, _ in populated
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
        and spec.planner_reason != "legacy_entity_list_alias"
    ):
        missing = ", ".join(validation.missing_fields) or "บางฟิลด์"
        lines.insert(0, f"สถานะ: partial — เอกสารไม่ระบุหลักฐานสำหรับ {missing}")
    if validation.unpaired_values:
        for item in validation.unpaired_values:
            lines.append(
                f"- {item.field} (ยังจับคู่กับรายการไม่ได้): {item.value} [{item.source}]"
            )
    return "\n".join(lines)


def validate_rendered_records(
    text: str,
    source_texts: list[str],
    spec: AnswerSpecification,
) -> bool:
    """Finalizer-side check for the server-rendered generic record format."""

    if not source_texts or not spec.is_records:
        return False
    saw_record = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.casefold().startswith("สถานะ:") or line.casefold().startswith("status:"):
            continue
        cited = re.findall(r"\[(\d+)\]", line)
        if len(cited) != 1:
            return False
        source_index = int(cited[0])
        if not 1 <= source_index <= len(source_texts):
            return False
        without_citation = re.sub(r"\s*\[\d+\]\s*$", "", line).strip()
        without_markup = without_citation.lstrip("- ")
        if not without_markup:
            continue
        source_compact = _compact(source_texts[source_index - 1])
        if " — " in without_markup:
            values = [part.strip() for part in without_markup.split(" — ", 1)]
        else:
            values = [
                value.strip()
                for value in re.findall(r":\s*([^;]+)", without_markup)
            ]
            if not values and len(spec.requested_fields) == 1:
                values = [without_markup]
            if not values and spec.render_style == "legacy_pair":
                values = [without_markup]
        if not values or any(_compact(value) and _compact(value) not in source_compact for value in values):
            return False
        saw_record = True
    return saw_record


def is_record_answer_spec(spec: AnswerSpecification | None) -> bool:
    return bool(spec and spec.is_records)
