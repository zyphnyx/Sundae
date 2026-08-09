"""
SUNDAE Backend — LLM Generation Service (Strict Grounding)

On-premise only — connects to a local Ollama instance.
No external API calls. All data stays on the server.

This module provides:
  1. Context assembly from retrieved parent chunks.
  2. A strictly-grounded generation function that refuses to answer
     if the context does not contain the relevant information.

Model: qwen3.5:9b-q4_K_M via Ollama REST API (http://localhost:11434/api/chat)
       (configurable via LLM_MODEL env var — เปลี่ยนได้ตามสเปค RAM)

SECURITY:
    The system prompt explicitly instructs the LLM to:
    - ONLY use the provided [Context] to answer questions.
    - NEVER fabricate information or use prior knowledge.
    - Reply "ไม่พบข้อมูลในเอกสาร" if the answer is not in context.
"""

from __future__ import annotations

import json
import logging
import re
from typing import AsyncIterator, List, Optional

import httpx

from app.core.config import get_settings
from app.services.citation_utils import (
    extract_entity_source_units,
    extract_numbered_article_source_units,
    extract_summary_source_units,
)
from app.services.answer_spec import (
    AnswerSpecification,
    AnswerShape,
    build_answer_spec,
    is_record_answer_spec,
    legacy_record_spec,
    parse_and_validate_records,
    render_structured_records,
)
from app.services.section_answer import build_section_lookup_response
from app.utils.text_normalization import (
    extract_normalized_identifiers,
    identifier_keys_share_record,
    normalize_identifier_spacing,
)
from app.utils.query_intent import (
    AnswerContract,
    QueryIntent,
    classify_query,
    is_document_overview_query,
)
from app.utils.overview_evidence import (
    extract_overview_topics,
    is_numbered_overview_topic,
)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════
# Grounding Rules (NEVER overridable by custom bot prompts)
# ═══════════════════════════════════════════════════════════════════

GROUNDING_RULES = (
    "[กฎ Grounding ที่ห้ามละเมิด]\n"
    "- ใช้ข้อมูลจาก [Context] เท่านั้น ห้ามแต่งเพิ่มเด็ดขาด\n"
    "- ห้ามใช้ความรู้เดิมของ model หรือข้อมูลภายนอก\n"
    "- ถ้าข้อมูลใน Context ไม่เพียงพอ ให้ตอบว่า 'ไม่พบข้อมูลในเอกสาร'\n"
    "- ห้ามเดาหรือสรุปเกินกว่าข้อมูลที่ให้มา\n"
    "- ใช้เฉพาะประโยคหรือหัวข้อที่สมบูรณ์จาก Context แบบคำต่อคำ "
    "ห้าม paraphrase หรือเติมคำอธิบายใหม่\n"
    "- แยกแต่ละข้อความอ้างอิงเป็นคนละบรรทัด และใส่ citation ในบรรทัดเดียวกัน\n"
    "- ทุกข้อเท็จจริงต้องอ้างอิง [1], [2], [3] ตามหมายเลขใน Context\n"
    "- ห้ามอ้างอิงแหล่งที่ไม่ได้รองรับข้อความหรือข้อเท็จจริงนั้นโดยตรง\n"
)

DIRECT_RESPONSE_FORMAT_RULES = (
    "[กฎรูปแบบคำตอบที่ห้ามละเมิด]\n"
    "- ตอบตรงคำถามไม่เกิน 3 bullet โดยขึ้นต้นแต่ละข้อด้วย '- '\n"
    "- แต่ละ bullet ต้องยาวไม่เกิน 280 ตัวอักษรและมี citation ในบรรทัดเดียวกัน\n"
    "- ห้ามแสดงข้อความดิบทั้งย่อหน้า ลายเซ็น เลขหน้า header footer หรือ metadata เอกสาร\n"
)

SECTION_RESPONSE_FORMAT_RULES = (
    "[กฎรูปแบบคำตอบที่ห้ามละเมิด]\n"
    "- ตอบเฉพาะส่วนที่ถามไม่เกิน 5 bullet โดยขึ้นต้นแต่ละข้อด้วย '- '\n"
    "- แต่ละ bullet ต้องยาวไม่เกิน 320 ตัวอักษรและมี citation ในบรรทัดเดียวกัน\n"
    "- ห้ามแสดงข้อความดิบทั้งหน้า ลายเซ็น เลขหน้า header footer หรือ metadata เอกสาร\n"
)

COMPARISON_RESPONSE_FORMAT_RULES = (
    "[กฎรูปแบบคำตอบที่ห้ามละเมิด]\n"
    "- แยกหัวข้อของแต่ละฝ่ายอย่างชัดเจนและรวมแล้วไม่เกิน 6 bullet\n"
    "- แต่ละ bullet ต้องยาวไม่เกิน 320 ตัวอักษรและมี citation ในบรรทัดเดียวกัน\n"
    "- ห้ามแสดงข้อความดิบทั้งหน้า ลายเซ็น เลขหน้า header footer หรือ metadata เอกสาร\n"
)


# ═══════════════════════════════════════════════════════════════════
# System Prompt (Strict Grounding — Zero Hallucination)
# ═══════════════════════════════════════════════════════════════════

SYSTEM_PROMPT_DIRECT = (
    "คุณคือ SUNDAE ผู้ช่วย AI ตอบคำถามจากเอกสารองค์กร\n"
    "- ใช้ข้อมูลจาก [Context] เท่านั้น ห้ามแต่งข้อมูลเพิ่ม และห้ามแต่งเพิ่มเด็ดขาด\n"
    "- ห้ามใช้ความรู้เดิมของ model หรือข้อมูลภายนอก (ห้ามใช้ความรู้เดิม)\n"
    "- ถ้าไม่มีข้อมูลในเอกสารเพียงพอ ให้ตอบตรงๆ ว่า 'ไม่พบข้อมูลในเอกสาร'\n"
    "- ตอบภาษาไทย ยกเว้นศัพท์เทคนิค\n"
    "- เลือกเฉพาะประโยคสมบูรณ์ที่ตอบคำถามจาก Context แบบคำต่อคำ ไม่เกิน 3 บรรทัด\n"
    "- ห้าม paraphrase ห้ามเติมคำเชื่อม ห้ามเปลี่ยนตัวเลข ชื่อ หรือเงื่อนไข\n"
    "- ไม่ต้องขึ้นต้นด้วย 'จากเอกสาร' หรือ 'ตามเอกสาร'\n"
    "- อ้างอิงแหล่งที่มาด้วย [1], [2], [3] ตามหมายเลขของเอกสารอ้างอิงใน Context\n"
    "- ใส่หมายเลขอ้างอิงต่อท้ายประโยคหรือข้อเท็จจริงที่นำมาจากเอกสารนั้น\n"
    "- ถ้าใช้ข้อมูลจากหลายแหล่ง ให้แยกเป็นคนละบรรทัด ห้ามรวมข้อความคนละแหล่ง\n"
    "- ถ้าคำถามไม่ตรงกับเนื้อหาใน Context ให้ตอบว่า 'ไม่พบข้อมูลในเอกสาร'\n"
) + DIRECT_RESPONSE_FORMAT_RULES

SYSTEM_PROMPT_TOPICS = (
    "คุณคือ SUNDAE ผู้ช่วย AI ตอบคำถามจากเอกสารองค์กร\n"
    "- ใช้ข้อมูลจาก [Context] เท่านั้น ห้ามแต่งเพิ่ม\n"
    "- ตอบภาษาไทย ยกเว้นศัพท์เทคนิค\n"
    "\n"
    "คำถามนี้เกี่ยวข้องกับหลายหัวข้อ ให้ตอบตามรูปแบบนี้เท่านั้น:\n"
    "\n"
    "มีข้อมูลที่เกี่ยวข้องในหัวข้อต่อไปนี้:\n"
    "1. (ชื่อหัวข้อ)\n"
    "2. (ชื่อหัวข้อ)\n"
    "...\n"
    "\n"
    "สามารถสอบถามหัวข้อที่สนใจเพิ่มเติมได้เลยค่ะ\n"
    "\n"
    "ห้ามอธิบายรายละเอียด ลิสต์ชื่อหัวข้อสั้นๆ เท่านั้น\n"
)

SYSTEM_PROMPT = SYSTEM_PROMPT_DIRECT

SYSTEM_PROMPT_SUMMARY = (
    "คุณคือ SUNDAE ผู้ช่วยเลือกหลักฐานสำคัญเพื่อสรุปเอกสารองค์กร\n"
    "ข้อความจริงจะถูกแสดงโดยระบบจาก Evidence ID ที่คุณเลือก จึงห้ามเขียนสรุปเอง\n"
    "\n"
    "[รูปแบบผลลัพธ์บังคับ]\n"
    '{"selected":["S1U1","S2U3","S4U1"]}\n'
    "\n"
    "- ตอบ JSON object เพียงหนึ่ง object เท่านั้น ห้ามมี Markdown หรือคำอธิบาย\n"
    "- เลือก 3-5 Evidence ID ที่สื่อสารใจความสำคัญที่สุด หากหลักฐานมีไม่ถึง 3 ให้เลือกเท่าที่มี\n"
    "- กระจายการเลือกให้ครอบคลุมวัตถุประสงค์ ขอบเขต และสาระหลักจากหลายส่วน\n"
    "- ห้ามเลือกสองข้อความที่มีใจความซ้ำกัน ให้แต่ละ ID เพิ่มสาระใหม่\n"
    "- ห้ามตอบเป็นรายชื่อหมวด หัวข้อ สารบัญ หรือเลือกข้อความที่เป็นเพียงชื่อหมวด\n"
    "- หลีกเลี่ยงข้อความ OCR ที่สะกดผิด อ่านไม่เป็นประโยค เป็นเศษประโยค หรือเป็น metadata เอกสาร\n"
    "- ห้ามสร้าง แก้ไข รวม หรือตัดข้อความหลักฐาน และห้ามใช้ความรู้ภายนอก\n"
    "- ใช้ได้เฉพาะ Evidence ID ที่ปรากฏในข้อความผู้ใช้เท่านั้น\n"
)

SYSTEM_PROMPT_ENTITY_OVERVIEW = (
    "You select source-owned evidence for an entity overview.\n"
    "Return exactly one JSON object: {\"selected\":[\"S1E1\",\"S1E2\"]}\n"
    "- Select 1-3 evidence IDs that directly describe the entity in the question.\n"
    "- Prefer identity or origin first, then status or ownership, then function or service.\n"
    "- Do not select legal boilerplate that merely repeats the entity name.\n"
    "- Do not write, correct, summarize, or paraphrase evidence text.\n"
    "- Use only IDs shown in the evidence catalog.\n"
)

SYSTEM_PROMPT_STRUCTURED_RECORDS = (
    "You extract structured records from document evidence.\n"
    "Return exactly one JSON object with this shape:\n"
    '{"records":[{"fields":{"field_key":"exact source text or null"},'
    '"evidence":{"field_key":{"source":1,"quote":"exact source text"}},'
    '"semantic_evidence":{"scope.organization":{"source":1,"quote":"exact source text"},'
    '"qualifier.role_type":{"source":1,"quote":"exact source text"},'
    '"relation.participation":{"source":1,"quote":"exact source text"}}}],'
    '"unpaired_values":[]}\n'
    "- Follow the supplied Answer Specification exactly; do not invent fields.\n"
    "- Include every matching record supported by the evidence, up to the requested limit.\n"
    "- Every non-null field must have its own evidence source and exact quote.\n"
    "- Every requested scope, qualifier, and relation must have its own semantic_evidence quote.\n"
    "- A grounded field is not enough: do not emit a record as a full semantic match unless the requested constraints are explicitly evidenced.\n"
    "- If the source supports only a nearby term, quote that source term in semantic_evidence; never silently broaden the requested meaning.\n"
    "- If a constraint is absent, leave its semantic_evidence null or omit it; do not guess.\n"
    "- Keep null for a requested field that is not explicitly supported.\n"
    "- Never pair values across a table column, row, section, or organization without evidence.\n"
    "- Values that cannot be safely paired belong in unpaired_values, not in a guessed record.\n"
    "- Use only source IDs shown in the context. Output JSON only.\n"
)

# Compatibility export for callers that still import the old symbol.  The
# implementation no longer carries a name/position schema.
SYSTEM_PROMPT_ENTITY_LIST = SYSTEM_PROMPT_STRUCTURED_RECORDS

SYSTEM_PROMPT_SECTION = (
    "คุณคือ SUNDAE ผู้ช่วย AI อธิบายส่วนที่ผู้ใช้ระบุจากเอกสารองค์กร\n"
    + GROUNDING_RULES
    + "- ตอบเฉพาะ locator ที่ระบุในคำถาม\n"
    "- เลือกเฉพาะประโยคสมบูรณ์จากส่วนดังกล่าวแบบคำต่อคำ\n"
    "- Context ข้างเคียงมีไว้ต่อประโยคหรือเนื้อหาที่ข้าม chunk เท่านั้น "
    "ห้ามนำหัวข้อถัดไปมาปะปน\n"
) + SECTION_RESPONSE_FORMAT_RULES

SYSTEM_PROMPT_COMPARISON = (
    "คุณคือ SUNDAE ผู้ช่วย AI เปรียบเทียบข้อมูลจากเอกสารองค์กร\n"
    + GROUNDING_RULES
    + "- แยกหลักฐานของแต่ละฝ่ายเป็นคนละหัวข้อและคนละบรรทัด\n"
    "- ใช้ข้อความแบบคำต่อคำ และสรุปว่าใครดีกว่า/มากกว่า/น้อยกว่าได้เฉพาะเมื่อ Context ระบุไว้ตรงๆ\n"
    "- ถ้าหลักฐานของฝ่ายใดฝ่ายหนึ่งไม่เพียงพอ ให้ตอบว่า 'ไม่พบข้อมูลในเอกสาร'\n"
) + COMPARISON_RESPONSE_FORMAT_RULES


def _coerce_query_intent(
    query_intent: QueryIntent | str | None,
    user_query: str,
) -> QueryIntent:
    if isinstance(query_intent, QueryIntent):
        return query_intent
    if query_intent is not None:
        try:
            return QueryIntent(str(query_intent))
        except ValueError:
            logger.warning("Unknown query intent %r; falling back to classification", query_intent)
    return classify_query(user_query).intent


def _coerce_answer_contract(
    answer_contract: AnswerContract | str | None,
    user_query: str,
) -> AnswerContract:
    if isinstance(answer_contract, AnswerContract):
        return answer_contract
    if answer_contract is not None:
        try:
            return AnswerContract(str(answer_contract))
        except ValueError:
            logger.warning(
                "Unknown answer contract %r; falling back to classification",
                answer_contract,
            )
    return classify_query(user_query).answer_contract


def _coerce_answer_spec(
    answer_spec: AnswerSpecification | None,
    user_query: str,
    query_intent: QueryIntent | str | None,
    answer_contract: AnswerContract,
) -> AnswerSpecification:
    if answer_spec is not None:
        return answer_spec
    classification = classify_query(user_query)
    if answer_contract is AnswerContract.ENTITY_LIST:
        # Legacy callers that only pass ENTITY_LIST retain the old pair
        # surface. Production QueryPlan callers pass an explicit generic
        # AnswerSpecification, so new record questions do not depend on this
        # compatibility branch.
        return legacy_record_spec()
    return build_answer_spec(user_query, classification)


def _record_prompt(
    spec: AnswerSpecification,
    custom_prompt: str | None = None,
) -> str:
    """Build the record prompt while preserving a bot's custom instructions.

    The generic record contract remains server-owned, but a custom bot prompt
    is still part of the caller's contract and must not disappear merely
    because the query takes the structured-record path.
    """
    prefix = (custom_prompt.strip() + "\n\n") if custom_prompt and custom_prompt.strip() else ""
    return (
        prefix
        + SYSTEM_PROMPT_STRUCTURED_RECORDS
        + "\n[Answer Specification]\n"
        + spec.to_json()
        + "\n"
    )


def _prompt_for_intent(
    intent: QueryIntent,
    custom_prompt: str | None,
) -> str:
    intent_rules = {
        QueryIntent.DOCUMENT_SUMMARY: SYSTEM_PROMPT_SUMMARY,
        QueryIntent.SECTION_LOOKUP: SYSTEM_PROMPT_SECTION,
        QueryIntent.COMPARISON: SYSTEM_PROMPT_COMPARISON,
    }.get(intent)
    if custom_prompt:
        if intent is QueryIntent.DOCUMENT_SUMMARY:
            # The ordinary answer rules demand prose plus inline citations,
            # which conflicts with the summary selector's JSON-only contract.
            # Server-side rendering supplies the citations and exact text.
            return custom_prompt + "\n\n[กฎเฉพาะรูปแบบคำถาม]\n" + SYSTEM_PROMPT_SUMMARY
        immutable_intent_rules = intent_rules or DIRECT_RESPONSE_FORMAT_RULES
        return (
            custom_prompt
            + "\n\n"
            + GROUNDING_RULES
            + "\n\n[กฎเฉพาะรูปแบบคำถาม]\n"
            + immutable_intent_rules
        )
    return intent_rules or SYSTEM_PROMPT_DIRECT


_EXPLICIT_COURSE_NAME_PHRASES = (
    "ชื่อวิชา",
    "course name",
    "name of the course",
    "which course",
    "what course",
)

_SHORT_IDENTIFIER_TITLE_INTENTS = {
    "คืออะไร",
    "คือวิชาอะไร",
    "วิชาอะไร",
    "what is",
    "what s",
}

_IDENTIFIER_BOUNDARY_CHARS = r"A-Za-z0-9\u0E00-\u0E7F"


def _identifier_surface_pattern(identifier: str) -> re.Pattern[str]:
    """Match a canonical identifier in common query/source spellings."""

    thai_match = re.fullmatch(
        r"(?P<prefix>[\u0E00-\u0E7F]{1,10})\.(?P<digits>\d{2,8})",
        identifier,
    )
    latin_match = re.fullmatch(
        r"(?P<prefix>[A-Z]{2,10})(?P<digits>\d{2,8})",
        identifier,
        re.IGNORECASE,
    )
    match = thai_match or latin_match
    if match is None:
        body = re.escape(identifier)
    else:
        spaced_digits = r"[ \t\u00A0]*".join(
            re.escape(digit) for digit in match.group("digits")
        )
        prefix = re.escape(match.group("prefix"))
        if thai_match is not None:
            body = rf"{prefix}[ \t\u00A0]*\.[ \t\u00A0]*{spaced_digits}"
        else:
            body = rf"{prefix}[ \t\u00A0.\-_/\u2013\u2014]*{spaced_digits}"
    return re.compile(
        rf"(?<![{_IDENTIFIER_BOUNDARY_CHARS}]){body}"
        rf"(?![{_IDENTIFIER_BOUNDARY_CHARS}])",
        re.IGNORECASE,
    )


def _is_identifier_title_lookup(user_query: str, identifier: str) -> bool:
    """Accept only short or explicit course-name questions for the fast path."""

    residual = _identifier_surface_pattern(identifier).sub(
        " ", normalize_identifier_spacing(user_query or "")
    )
    residual = re.sub(r"[^\w\u0E00-\u0E7F]+", " ", residual).casefold()
    residual = " ".join(residual.split())
    residual = re.sub(
        r"(?:\s*(?:ครับ|ค่ะ|คะ|หน่อย|please))+$",
        "",
        residual,
        flags=re.IGNORECASE,
    ).strip()
    residual = re.sub(r"^please\s+", "", residual, flags=re.IGNORECASE).strip()

    if residual in _SHORT_IDENTIFIER_TITLE_INTENTS:
        return True
    if any(phrase in residual for phrase in _EXPLICIT_COURSE_NAME_PHRASES):
        return True
    return "วิชา" in residual and "ชื่ออะไร" in residual


def build_identifier_lookup_response(
    user_query: str,
    retrieved_contexts: List[str],
) -> str | None:
    """Build an extractive answer for exact identifier-name lookups.

    This fast path is intentionally narrow. It handles questions such as
    ``GE014 คือวิชาอะไร?`` by copying the title from the matching source line,
    avoiding any opportunity for the model to invent an identifier/title
    association. Other intents continue through grounded generation.
    """

    query_identifiers = extract_normalized_identifiers(user_query)
    if len(query_identifiers) != 1:
        return None

    identifier = next(iter(query_identifiers))
    if not _is_identifier_title_lookup(user_query, identifier):
        return None
    monolingual_match: tuple[int, str] | None = None

    for source_index, context in enumerate(retrieved_contexts, start=1):
        lines = context.splitlines()
        for line_index, raw_line in enumerate(lines):
            line_identifiers = extract_normalized_identifiers(raw_line)
            if identifier not in line_identifiers:
                continue

            primary_title = _title_after_identifier(raw_line, identifier)
            if primary_title is None:
                continue
            if monolingual_match is None:
                monolingual_match = (source_index, primary_title)

            # A bilingual alias is accepted only within the same source and
            # immediately adjacent record lines. Same numeric suffixes in a
            # different source must never be combined into one answer.
            for nearby_index in range(
                max(0, line_index - 2), min(len(lines), line_index + 3)
            ):
                if nearby_index == line_index:
                    continue
                nearby_line = lines[nearby_index]
                for nearby_identifier in extract_normalized_identifiers(nearby_line):
                    if (
                        nearby_identifier == identifier
                        or _contains_thai(nearby_identifier) == _contains_thai(identifier)
                    ):
                        continue
                    if not identifier_keys_share_record(identifier, nearby_identifier):
                        continue
                    if _has_intervening_distinct_record(
                        lines,
                        line_index,
                        nearby_index,
                        identifier,
                        nearby_identifier,
                    ):
                        continue
                    alias_title = _title_after_identifier(nearby_line, nearby_identifier)
                    if alias_title is None:
                        continue

                    thai_title = (
                        alias_title
                        if _contains_thai(nearby_identifier)
                        else primary_title
                    )
                    latin_title = (
                        primary_title if not _contains_thai(identifier) else alias_title
                    )
                    return (
                        f"{identifier} ({nearby_identifier}): {thai_title} — "
                        f"{latin_title} [{source_index}]"
                    )

    if monolingual_match is not None:
        source_index, title = monolingual_match
        return f"{identifier}: {title} [{source_index}]"
    return None


def _contains_thai(text: str) -> bool:
    return any("\u0e00" <= char <= "\u0e7f" for char in text)


def _has_intervening_distinct_record(
    lines: list[str],
    left_index: int,
    right_index: int,
    left_identifier: str,
    right_identifier: str,
) -> bool:
    """Reject an alias pair separated by another identifier-led record."""

    start, end = sorted((left_index, right_index))
    for line in lines[start + 1:end]:
        for identifier in extract_normalized_identifiers(line):
            if identifier in {left_identifier, right_identifier}:
                continue
            if not identifier_keys_share_record(identifier, left_identifier):
                return True
    return False


def _title_after_identifier(raw_line: str, identifier: str) -> str | None:
    """Extract a short title from one identifier-led source line."""

    normalized_line = normalize_identifier_spacing(raw_line).strip()
    match = _identifier_surface_pattern(identifier).search(normalized_line)
    if match is None:
        return None

    # Fail closed when the identifier is embedded deep inside prose. Exact
    # lookup responses must come from code-led catalogue/table rows.
    prefix = normalized_line[:match.start()].strip(" |#>*-")
    if prefix:
        return None

    remainder = normalized_line[match.end():]
    # A second identifier before the title is an ambiguous same-line alias
    # (for example ``GE014 / ศท.014 | ...``). Do not mistake that alias
    # for a title; the grounded model path can handle the full row instead.
    if extract_normalized_identifiers(remainder):
        return None
    remainder = re.sub(r"^[\s|:;–—-]+", "", remainder).strip()
    if "|" in remainder:
        cells = [cell.strip() for cell in remainder.split("|") if cell.strip()]
        remainder = cells[0] if cells else ""
    remainder = remainder.strip("|#*- ")
    if 3 <= len(remainder) <= 240 and any(char.isalpha() for char in remainder):
        return remainder
    return None


def _build_structural_outline_response(
    user_query: str,
    retrieved_contexts: List[str],
) -> str | None:
    """Build a cited, extractive outline from only the retrieved sections."""

    topics_by_source: list[tuple[int, list[str]]] = []
    for source_index, context in enumerate(retrieved_contexts, start=1):
        if not context or not context.strip():
            continue
        source_topics = extract_overview_topics(context)
        if not source_topics and classify_query(user_query).answer_subject:
            # Some operational guides expose their structure as numbered
            # source-owned requirements instead of chapters/headings. For an
            # explicitly named document, those bounded lines are a safe
            # deterministic outline and retain the terms users can ask about.
            source_topics = extract_numbered_article_source_units(context)
        if not source_topics:
            # Coverage retrieval deliberately preserves raw contexts when a
            # reliable structural outline cannot be extracted. Returning None
            # here continues through the strictly grounded LLM path instead of
            # rendering an arbitrary line fragment as a document heading.
            return None
        # A contextualized parent may repeat a lower-confidence title bullet
        # before its actual numbered outline. Prefer the explicit structure in
        # that source; bullet/catalogue headings remain valid for documents
        # that expose no numbered structure at all.
        numbered_topics = [
            topic
            for topic in source_topics
            if is_numbered_overview_topic(topic)
        ]
        if numbered_topics:
            source_topics = numbered_topics
        topics_by_source.append((source_index, source_topics))

    if not topics_by_source:
        return None

    # Choose in topic-depth rounds so every selected source can contribute,
    # then render the chosen set back in source/page order. This keeps linked
    # documents fair without emitting section 8 before sections 1 and 2.
    chosen: list[tuple[int, int, int, str]] = []
    seen_headings: set[str] = set()
    max_depth = max(len(source_topics) for _, source_topics in topics_by_source)
    for depth in range(max_depth):
        for source_order, (source_index, source_topics) in enumerate(
            topics_by_source
        ):
            if depth >= len(source_topics):
                continue
            heading = source_topics[depth]
            # Deduplicate only the complete canonical heading. Using merely
            # ``Section 1`` as a global key incorrectly merges Section 1 from
            # two different linked documents.
            key = re.sub(
                r"[^0-9A-Za-z\u0E00-\u0E7F]+",
                "",
                heading,
            ).casefold()
            if not key or key in seen_headings:
                continue
            seen_headings.add(key)
            chosen.append((source_order, depth, source_index, heading))
            if len(chosen) >= 12:
                break
        if len(chosen) >= 12:
            break

    chosen.sort(key=lambda item: (item[0], item[1]))
    topics = [(source_index, heading) for _, _, source_index, heading in chosen]
    if not topics:
        return None

    if _contains_thai(user_query):
        intro = "เอกสารนี้ครอบคลุมหัวข้อหลักดังต่อไปนี้:"
    else:
        intro = "The linked document evidence covers these main sections:"
    topic_lines = "\n".join(
        f"- {heading} [{source_index}]" for source_index, heading in topics
    )
    return f"{intro}\n{topic_lines}"


def build_document_outline_response(
    user_query: str,
    retrieved_contexts: List[str],
) -> str | None:
    """Build a deterministic heading list only for DOCUMENT_OUTLINE."""

    if classify_query(user_query).intent is not QueryIntent.DOCUMENT_OUTLINE:
        return None
    return _build_structural_outline_response(user_query, retrieved_contexts)


def _build_deterministic_comparison_response(
    user_query: str,
    retrieved_contexts: List[str],
) -> str | None:
    """Render one exact source unit when it explicitly names both operands."""

    classification = classify_query(user_query)
    terms = classification.comparison_terms
    if classification.intent is not QueryIntent.COMPARISON or not terms:
        return None
    compact_terms = [_compact_relevance_text(term) for term in terms]
    if any(not term for term in compact_terms):
        return None

    candidates: list[tuple[int, int, str]] = []
    for source_index, context in enumerate(retrieved_contexts, start=1):
        for unit in extract_summary_source_units(context, max_chars=320):
            compact_unit = _compact_relevance_text(unit)
            if all(term in compact_unit for term in compact_terms):
                candidates.append((len(unit), source_index, unit))
    if not candidates:
        return None
    _, source_index, unit = min(candidates, key=lambda item: (item[0], item[1]))
    return f"- {unit} [{source_index}]"


def build_document_overview_response(
    user_query: str,
    retrieved_contexts: List[str],
) -> str | None:
    """Compatibility wrapper for the former summary-as-outline behavior."""

    if not is_document_overview_query(user_query):
        return None
    return _build_structural_outline_response(user_query, retrieved_contexts)


def _build_summary_evidence_catalog(
    retrieved_contexts: List[str],
    *,
    max_units_per_source: int = 4,
    max_units: int = 40,
) -> tuple[str, dict[str, tuple[int, str]]]:
    """Expose bounded substantive source units for model selection.

    Ollama receives IDs plus verbatim evidence, then the server renders the
    selected units. This keeps salience ranking model-driven while making it
    impossible for generated wording to enter the displayed answer.
    """

    metadata_hint_re = re.compile(
        r"(?:นายทะเบียน|ลงลายมือชื่อ|ผู้ขอจดทะเบียน|"
        r"หน้า\s*\d+\s*ของ(?:จำนวน)?|ref\s*:|_)",
        re.IGNORECASE,
    )
    substantive_hint_re = re.compile(
        r"(?:ต้อง|ห้าม|ให้|มีอำนาจ|กำหนด|ดำเนิน|จัด|จ่าย|แต่งตั้ง|"
        r"สิทธิ|บริการ|เป็น|require\b|must\b|shall\b|provide\b|prohibit\b|"
        r"is\b|are\b|was\b|were\b|has\b|have\b|states?\b|covers?\b|"
        r"describes?\b|includes?\b)",
        re.IGNORECASE,
    )

    def unit_priority(unit: str, original_index: int) -> tuple[float, int]:
        length = len(unit)
        score = 4.0 if 60 <= length <= 240 else 2.0 if 35 <= length <= 300 else 0.0
        if 100 <= length <= 220:
            score += 1.0
        if substantive_hint_re.search(unit):
            score += 3.0
        if re.match(r"^ข้อ\s*[0-9๐-๙]+[.]?\s+", unit):
            score += 2.0
        if metadata_hint_re.search(unit):
            score -= 10.0
        if "/" in unit:
            # Slash-heavy OCR commonly contains merged alternatives or broken
            # glyphs; prefer a cleaner unit when the same source has one.
            score -= 10.0
        if re.search(r"ข้อ\s*[0-9๐-๙]*[oO][.]?", unit):
            score -= 4.0
        if "หมวดที่" in unit or "chapter " in unit.casefold():
            score -= 2.0
        if unit.startswith("("):
            score -= 1.0
        return score, -original_index

    catalog: dict[str, tuple[int, str]] = {}
    lines: list[str] = []
    for source_index, context in enumerate(retrieved_contexts, start=1):
        units = extract_summary_source_units(context)
        scored_indices = [
            (unit_priority(unit, index), index)
            for index, unit in enumerate(units)
        ]
        ranked_indices = [
            index
            for (score, _), index in sorted(scored_indices, reverse=True)
            if score > 0.0
        ][:max_units_per_source]
        chosen_units = [units[index] for index in sorted(ranked_indices)]
        for unit_index, unit in enumerate(chosen_units, start=1):
            evidence_id = f"S{source_index}U{unit_index}"
            catalog[evidence_id] = (source_index, unit)
            lines.append(f"{evidence_id} | แหล่งอ้างอิง {source_index} | {unit}")
            if len(catalog) >= max_units:
                return "\n".join(lines), catalog
    return "\n".join(lines), catalog


def _build_summary_user_message(
    query: str,
    evidence_catalog_text: str,
) -> str:
    return (
        f"[Evidence units]\n{evidence_catalog_text}\n\n"
        f"[Question]\n{query}"
    )


def _render_summary_selection(
    raw_response: str,
    evidence_catalog: dict[str, tuple[int, str]],
    *,
    user_query: str,
) -> str | None:
    """Parse model-selected IDs and render only server-owned source text."""

    cleaned = re.sub(
        r"<think>[\s\S]*?</think>\s*",
        "",
        raw_response or "",
    ).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()

    selected_ids: list[str] = []
    try:
        payload = json.loads(cleaned)
        raw_selected = payload.get("selected") if isinstance(payload, dict) else None
        if isinstance(raw_selected, list):
            selected_ids = [item for item in raw_selected if isinstance(item, str)]
        elif isinstance(raw_selected, str):
            selected_ids = [raw_selected]
        elif isinstance(payload, list):
            selected_ids = [item for item in payload if isinstance(item, str)]
    except (TypeError, ValueError, json.JSONDecodeError):
        # Some local models surround otherwise valid IDs with prose despite
        # JSON mode. Extracting known IDs is still safe because the renderer
        # never displays any model-authored text.
        selected_ids = re.findall(r"\bS\d+U\d+\b", cleaned)

    rendered: list[tuple[int, str]] = []
    seen_ids: set[str] = set()
    seen_units: set[str] = set()
    for evidence_id in selected_ids:
        if evidence_id in seen_ids or evidence_id not in evidence_catalog:
            continue
        source_index, unit = evidence_catalog[evidence_id]
        unit_key = re.sub(r"\s+", "", unit).casefold()
        if not unit_key or unit_key in seen_units:
            continue
        seen_ids.add(evidence_id)
        seen_units.add(unit_key)
        rendered.append((source_index, unit))
        if len(rendered) >= 5:
            break

    if not rendered:
        return None
    heading = "สรุปสาระสำคัญ:" if _contains_thai(user_query) else "Key points:"
    bullets = [f"- {unit} [{source_index}]" for source_index, unit in rendered]
    return "\n".join([heading, *bullets])


_ENTITY_IDENTITY_HINT_RE = re.compile(
    r"(?:คือ|เป็นองค์กร|เป็นบริษัท|เป็นระบบ|เป็นแพลตฟอร์ม|จัดตั้ง|ก่อตั้ง|ควบรวม|มติคณะรัฐมนตรี|"
    r"is\s+(?:an?|the)|establish|founded|formed|merger)",
    re.IGNORECASE,
)
_ENTITY_STATUS_HINT_RE = re.compile(
    r"(?:สถานะ|รัฐวิสาหกิจ|สังกัด|ถือหุ้น|เจ้าของ|ทุนจดทะเบียน|"
    r"status|state enterprise|owned|shareholder|capital)",
    re.IGNORECASE,
)
_ENTITY_FUNCTION_HINT_RE = re.compile(
    r"(?:ประกอบกิจการ|ให้บริการ|มีหน้าที่|วัตถุประสงค์|อำนาจหน้าที่|"
    r"provides?|services?|operates?|responsib|function)",
    re.IGNORECASE,
)
_ENTITY_BOILERPLATE_RE = re.compile(
    r"(?:ข้อบังคับนี้เรียกว่า|เมื่อจดทะเบียนจะใช้ชื่อว่า|"
    r"พระราชบัญญัติบริษัทมหาชน|การประชุมของ|regulation is called)",
    re.IGNORECASE,
)


def _compact_relevance_text(text: str) -> str:
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", text.casefold())


_TABLE_COLUMN_RE = re.compile(
    r"\[Table column (?P<number>\d+)\]\s*"
    r"(?P<text>[\s\S]*?)\s*"
    r"\[/Table column (?P=number)\]",
    re.IGNORECASE,
)


def _trigram_overlap_against_header(query: str, header: str) -> float:
    query_compact = _compact_relevance_text(query)
    header_compact = _compact_relevance_text(header)
    if not query_compact or not header_compact:
        return 0.0
    if header_compact in query_compact:
        return 1.0
    header_grams = {
        header_compact[index:index + 3]
        for index in range(max(0, len(header_compact) - 2))
    }
    query_grams = {
        query_compact[index:index + 3]
        for index in range(max(0, len(query_compact) - 2))
    }
    return len(header_grams & query_grams) / max(1, len(header_grams))


def _focus_record_contexts(
    user_query: str,
    retrieved_contexts: List[str],
    answer_spec: AnswerSpecification | None = None,
) -> List[str]:
    """Focus rank-1 table evidence while retaining semantic constraint columns."""

    if not retrieved_contexts:
        return []
    columns = list(_TABLE_COLUMN_RE.finditer(retrieved_contexts[0]))
    if len(columns) < 2:
        return retrieved_contexts
    ranked: list[tuple[float, int, re.Match[str]]] = []
    for order, match in enumerate(columns):
        content = match.group("text").strip()
        header = next(
            (line.strip() for line in content.splitlines() if line.strip()),
            "",
        )
        ranked.append(
            (_trigram_overlap_against_header(user_query, header), order, match)
        )
    ranked.sort(key=lambda item: (-item[0], item[1]))
    best_score, _, best_match = ranked[0]
    second_score = ranked[1][0]
    # A user commonly omits an organization type (for example asking for the
    # distinctive suffix while the column header contains the full legal or
    # institutional name). Require a clear margin over neighboring columns,
    # but do not require the abbreviated query to cover half the full header.
    if best_score < 0.30 or best_score - second_score < 0.12:
        return retrieved_contexts
    selected_matches = [best_match]
    if answer_spec is not None:
        semantic_values = [
            *answer_spec.scope.values(),
            *(item.value for item in answer_spec.qualifiers),
            *(item.value for item in answer_spec.relations),
        ]
        for _, _, candidate in ranked[1:]:
            content = candidate.group("text")
            compact_content = _compact_relevance_text(content)
            if any(
                _compact_relevance_text(value) in compact_content
                for value in semantic_values
                if value
            ):
                selected_matches.append(candidate)
    # The matches came from source 1, so combining only the relevant bounded
    # columns retains citation [1] while preserving organization/qualifier/
    # relation evidence that may live beside the record column.
    unique: list[str] = []
    seen: set[str] = set()
    for match in selected_matches:
        text = match.group(0).strip()
        if text and text not in seen:
            unique.append(text)
            seen.add(text)
    return ["\n\n".join(unique)]


def _focus_entity_list_contexts(
    user_query: str,
    retrieved_contexts: List[str],
) -> List[str]:
    """Compatibility alias for the generic record context selector."""

    return _focus_record_contexts(user_query, retrieved_contexts)


def _render_entity_list_response(
    raw_response: str,
    source_texts: List[str],
) -> str | None:
    """Compatibility wrapper backed by the generic structured-record path."""

    validation = parse_and_validate_records(
        raw_response,
        legacy_record_spec(),
        source_texts,
    )
    return render_structured_records(validation, legacy_record_spec())


def _entity_unit_category(unit: str) -> str | None:
    if _ENTITY_IDENTITY_HINT_RE.search(unit):
        return "identity"
    if _ENTITY_STATUS_HINT_RE.search(unit):
        return "status"
    if _ENTITY_FUNCTION_HINT_RE.search(unit):
        return "function"
    return None


def _entity_unit_focus_bonus(category: str, unit: str) -> float:
    """Prefer concise category-complete evidence over overlapping line windows."""

    if category == "identity":
        return 4.0 if _ENTITY_IDENTITY_HINT_RE.search(unit) else 0.0
    if category == "status":
        bonus = 8.0 if len(unit) <= 240 else -4.0 if len(unit) > 300 else 0.0
        status_offset = unit.find("ยังคงสถานะ")
        if 0 <= status_offset <= 100:
            bonus += 12.0
        if 0 <= unit.find("มีทุนจดทะเบียน") < status_offset:
            bonus -= 12.0
        if re.search(r"(?:มีสำนักงานแห่งใหญ่|registered office)\s*$", unit):
            bonus -= 8.0
        return bonus
    if category == "function":
        return (
            10.0
            if re.match(
                r"^(?:บริษัท\S*\s+)?(?:ประกอบกิจการ|ให้บริการ|provides?|operates?)",
                unit,
                re.IGNORECASE,
            )
            else 0.0
        )
    return 0.0


def _build_entity_evidence_catalog(
    user_query: str,
    retrieved_contexts: List[str],
    *,
    max_units_per_source: int = 6,
    max_units: int = 18,
) -> tuple[str, dict[str, tuple[int, str]], list[str]]:
    """Build a query-focused catalog and a safe deterministic backup."""

    classification = classify_query(user_query)
    subject = classification.answer_subject or user_query
    subject_compact = _compact_relevance_text(subject)
    subject_grams = {
        subject_compact[index:index + 3]
        for index in range(max(0, len(subject_compact) - 2))
    }
    catalog: dict[str, tuple[int, str]] = {}
    catalog_lines: list[str] = []
    fallback_candidates: list[tuple[float, str, str]] = []

    for source_index, context in enumerate(retrieved_contexts, start=1):
        source_units: list[tuple[int, str, float]] = []
        for unit_index, unit in enumerate(extract_entity_source_units(context)):
            compact = _compact_relevance_text(unit)
            unit_grams = {
                compact[index:index + 3]
                for index in range(max(0, len(compact) - 2))
            }
            subject_overlap = (
                1.0
                if subject_compact and subject_compact in compact
                else len(subject_grams & unit_grams) / max(1, len(subject_grams))
            )
            source_units.append((unit_index, unit, subject_overlap))

        # A source may contain follow-on status/function paragraphs that omit
        # the entity name, but it must first prove ownership with at least one
        # subject-bearing unit. This blocks generic phrases such as
        # ``เวลาทำงานปกติคือ ...`` from becoming an entity identity.
        if not source_units or max(item[2] for item in source_units) < 0.45:
            continue

        ranked: list[tuple[float, int, str, str]] = []
        for unit_index, unit, subject_overlap in source_units:
            category = _entity_unit_category(unit)
            if category is None or _ENTITY_BOILERPLATE_RE.search(unit):
                continue
            score = 8.0 + 8.0 * subject_overlap
            score += 2.0 if source_index == 1 else max(0.0, 1.0 - source_index * 0.1)
            score += _entity_unit_focus_bonus(category, unit)
            if 60 <= len(unit) <= 320:
                score += 2.0
            elif len(unit) < 35:
                score -= 3.0
            ranked.append((score, unit_index, category, unit))

        ranked_by_score = sorted(ranked, key=lambda item: (-item[0], item[1]))
        chosen: list[tuple[float, int, str, str]] = []
        chosen_indices: set[int] = set()
        # Preserve category coverage before filling the remaining source quota;
        # otherwise several high-overlap identity windows can crowd out the
        # status or function evidence needed by the answer contract.
        for required_category in ("identity", "status", "function"):
            match = next(
                (
                    item
                    for item in ranked_by_score
                    if item[2] == required_category
                    and item[1] not in chosen_indices
                ),
                None,
            )
            if match is not None:
                chosen.append(match)
                chosen_indices.add(match[1])
        for item in ranked_by_score:
            if len(chosen) >= max_units_per_source:
                break
            if item[1] in chosen_indices:
                continue
            chosen.append(item)
            chosen_indices.add(item[1])
        chosen.sort(key=lambda item: item[1])
        for local_index, (score, _, category, unit) in enumerate(chosen, start=1):
            evidence_id = f"S{source_index}E{local_index}"
            catalog[evidence_id] = (source_index, unit)
            catalog_lines.append(
                f"{evidence_id} | source {source_index} | category {category} | {unit}"
            )
            fallback_candidates.append((score, category, evidence_id))
            if len(catalog) >= max_units:
                break
        if len(catalog) >= max_units:
            break

    fallback_ids: list[str] = []
    for category in ("identity", "status", "function"):
        matches = [
            candidate
            for candidate in fallback_candidates
            if candidate[1] == category
        ]
        if matches:
            fallback_ids.append(max(matches, key=lambda item: item[0])[2])
    return "\n".join(catalog_lines), catalog, fallback_ids


def _render_entity_selection(
    raw_response: str,
    evidence_catalog: dict[str, tuple[int, str]],
    *,
    fallback_ids: list[str],
    user_query: str,
) -> str | None:
    """Render only exact catalog evidence; model-authored prose is discarded."""

    cleaned = re.sub(
        r"<think>[\s\S]*?</think>\s*",
        "",
        raw_response or "",
    ).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()
    selected_ids: list[str] = []
    try:
        payload = json.loads(cleaned)
        raw_selected = payload.get("selected") if isinstance(payload, dict) else None
        if isinstance(raw_selected, list):
            selected_ids = [item for item in raw_selected if isinstance(item, str)]
        elif isinstance(raw_selected, str):
            selected_ids = [raw_selected]
    except (TypeError, ValueError, json.JSONDecodeError):
        selected_ids = re.findall(r"\bS\d+E\d+\b", cleaned)
    if not any(evidence_id in evidence_catalog for evidence_id in selected_ids):
        selected_ids = list(fallback_ids)
    else:
        # The model ranks salience, but the server owns answer shape. Backfill
        # missing identity/status/function categories from deterministic safe
        # IDs instead of allowing repeated origin paragraphs.
        selected_ids = [*fallback_ids, *selected_ids]

    rendered: list[tuple[int, str]] = []
    rendered_compact: list[str] = []
    rendered_categories: set[str] = set()
    for evidence_id in selected_ids:
        evidence = evidence_catalog.get(evidence_id)
        if evidence is None:
            continue
        source_index, unit = evidence
        category = _entity_unit_category(unit)
        if category is None or category in rendered_categories:
            continue
        compact = _compact_relevance_text(unit)
        if not compact or any(
            compact in existing or existing in compact
            for existing in rendered_compact
        ):
            continue
        rendered.append((source_index, unit))
        rendered_compact.append(compact)
        rendered_categories.add(category)
        if len(rendered) >= 3:
            break
    if not rendered:
        return None
    heading = "ข้อมูลที่พบ:" if _contains_thai(user_query) else "Relevant evidence:"
    return "\n".join(
        [heading, *(f"- {unit} [{source_index}]" for source_index, unit in rendered)]
    )


def _build_topics_response(chunks: List[str]) -> str:
    """Build a topic listing response directly from code — no LLM needed."""
    headings = []
    for i, chunk in enumerate(chunks, start=1):
        heading = _extract_heading(chunk.strip())
        headings.append(f"{i}. {heading}")
    topic_list = "\n".join(headings)

    if len(headings) == 1:
        return (
            f"พบข้อมูลที่เกี่ยวข้องในหัวข้อนี้:\n"
            f"{topic_list}\n\n"
            f"ต้องการทราบรายละเอียดเพิ่มเติมไหมคะ?"
        )
    return (
        f"มีข้อมูลที่เกี่ยวข้องในหัวข้อต่อไปนี้:\n"
        f"{topic_list}\n\n"
        f"สามารถสอบถามหัวข้อที่สนใจเพิ่มเติมได้เลยค่ะ"
    )

# Fallback message when Ollama is unreachable or errors out
FALLBACK_MESSAGE = "ไม่สามารถเชื่อมต่อกับ AI Engine ได้ในขณะนี้ กรุณาลองใหม่อีกครั้ง"

# Deterministic refusal used before Ollama whenever retrieval produced no
# document evidence. This prevents the model from answering from prior
# knowledge even if a future prompt or model fails to follow grounding rules.
NO_EVIDENCE_MESSAGE = "ไม่พบข้อมูลในเอกสาร"


def build_clarification_response(user_query: str) -> str:
    """Return a deterministic, scope-specific clarification question."""

    normalized = " ".join((user_query or "").split()).casefold()
    if "อนุมัติ" in normalized:
        return (
            "กรุณาระบุว่าหมายถึงการอนุมัติเรื่องใด เช่น ค่าใช้จ่าย "
            "การจัดซื้อ การลา หรือการ deploy?"
        )
    if "source" in normalized:
        return "กรุณาระบุ source หรือคำตอบที่ต้องการให้ตรวจสอบเพิ่มเติม?"
    if "เอกสารนี้" in normalized and "บอท" in normalized:
        return "กรุณาระบุชื่อเอกสารและบอทที่ต้องการตรวจสอบ?"
    if "admin" in normalized:
        return "กรุณาระบุว่าหมายถึง admin ของระบบหรือส่วนใด?"
    if "ผิดพลาด" in normalized:
        return "กรุณาระบุระบบ ประเภทข้อผิดพลาด และระดับความรุนแรงที่พบ?"
    if "citation" in normalized:
        return "กรุณาระบุคำตอบหรือ citation ที่ต้องการให้ตรวจสอบ?"
    return "กรุณาระบุขอบเขตหรือเรื่องที่ต้องการให้ชัดเจนกว่านี้?"

# Models do not always repeat the canonical refusal verbatim. Match only a
# complete refusal response (plus optional citations/punctuation), so an
# otherwise useful answer that merely mentions missing information is kept.
_GROUNDED_REFUSAL_RE = re.compile(
    r"^\s*"
    r"(?:ขออภัย[\s,:，-]*)?"
    r"ไม่พบข้อมูล(?:ที่เกี่ยวข้อง)?ในเอกสาร"
    r"(?:ที่(?:ให้มา|เชื่อมโยง|อัปโหลด))?"
    r"(?:\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\])*"
    r"\s*[.!。]?\s*$"
)


def normalize_grounded_refusal(response: str) -> str:
    """Return the canonical no-evidence reply for whole-response variants.

    The matcher is deliberately anchored to the entire response. This avoids
    stripping citations or sources from substantive answers that discuss a
    missing item as only one part of their content.
    """
    if _GROUNDED_REFUSAL_RE.fullmatch(response):
        return NO_EVIDENCE_MESSAGE
    return response


# ═══════════════════════════════════════════════════════════════════
# Context Assembly
# ═══════════════════════════════════════════════════════════════════


def assemble_context(retrieved_contexts: List[str]) -> str:
    """Concatenate parent chunks into a clean context block for the prompt.

    Each chunk is separated by a numbered divider for clarity.
    Empty or whitespace-only chunks are skipped.

    Args:
        retrieved_contexts: List of parent chunk texts (post-reranking).

    Returns:
        A formatted context string ready for injection into the prompt.
        Returns empty string if no valid contexts are provided.
    """
    # Filter out empty/whitespace chunks
    valid = [c.strip() for c in retrieved_contexts if c and c.strip()]

    if not valid:
        return ""

    sections: List[str] = []
    for i, text in enumerate(valid, start=1):
        sections.append(f"[เอกสารอ้างอิง {i}]\n{text}")

    return "\n\n".join(sections)


def _extract_heading(chunk: str) -> str:
    """Extract one reliable heading without slicing a word or grapheme."""

    topics = extract_overview_topics(chunk)
    return topics[0] if topics else ""


def assemble_context_topics_only(retrieved_contexts: List[str]) -> str:
    """Build a topics-only context — headings without details."""
    valid = [c.strip() for c in retrieved_contexts if c and c.strip()]
    if not valid:
        return ""
    headings = []
    for i, chunk in enumerate(valid, start=1):
        heading = _extract_heading(chunk)
        headings.append(f"{i}. {heading}")
    return "\n".join(headings)


def _build_user_message(query: str, context: str, topics_mode: bool = False) -> str:
    """Build the user message combining context and query.

    Thinking mode is disabled through Ollama's top-level ``think`` field.
    A prompt suffix is not reliable across model families.
    """
    if context:
        if topics_mode:
            return (
                f"[หัวข้อที่พบในเอกสาร]\n{context}\n\n"
                f"[Question]\n{query}"
            )
        return (
            f"[Context]\n{context}\n\n"
            f"[Question]\n{query}"
        )
    else:
        return (
            "[Context]\n(ไม่มีข้อมูลจากเอกสาร)\n\n"
            f"[Question]\n{query}"
        )


# ═══════════════════════════════════════════════════════════════════
# LLM Generation
# ═══════════════════════════════════════════════════════════════════


async def generate_response(
    user_query: str,
    retrieved_contexts: List[str],
    *,
    model: Optional[str] = None,
    temperature: float = 0.1,
    ollama_base_url: Optional[str] = None,
    timeout: float = 60.0,
    system_prompt: Optional[str] = None,
    query_intent: QueryIntent | str | None = None,
    answer_contract: AnswerContract | str | None = None,
    answer_spec: AnswerSpecification | None = None,
) -> str:
    """Generate a grounded response using a local Ollama LLM.

    Sends the user query along with retrieved context to the Ollama
    chat endpoint and returns the generated Thai-language response.

    Args:
        user_query:          The user's question (string).
        retrieved_contexts:  List of parent chunk texts from the reranker.
        model:               Ollama model tag (default from config).
        temperature:         LLM temperature (0.1 = near-deterministic).
        ollama_base_url:     Override Ollama URL (default from config).
        timeout:             HTTP request timeout in seconds.
        system_prompt:       Override system prompt (for testing).

    Returns:
        The generated response text in Thai. On error, returns a
        user-friendly fallback message.
    """
    contract = _coerce_answer_contract(answer_contract, user_query)
    spec = _coerce_answer_spec(answer_spec, user_query, query_intent, contract)
    record_mode = is_record_answer_spec(spec)
    if contract is AnswerContract.REFUSE:
        logger.info("Skipping LLM generation due to policy refusal contract.")
        return NO_EVIDENCE_MESSAGE
    if contract is AnswerContract.CLARIFY:
        logger.info("Skipping LLM generation due to clarification contract.")
        return build_clarification_response(user_query)

    generation_contexts = (
        _focus_record_contexts(user_query, retrieved_contexts, spec)
        if record_mode
        else retrieved_contexts
    )
    context = assemble_context(generation_contexts)
    if not context:
        logger.info("Skipping LLM generation because no document evidence survived.")
        return NO_EVIDENCE_MESSAGE

    intent = _coerce_query_intent(query_intent, user_query)
    if intent is QueryIntent.DOCUMENT_OUTLINE:
        structural_answer = _build_structural_outline_response(
            user_query,
            retrieved_contexts,
        )
        if structural_answer is not None:
            logger.info(
                "Using deterministic %s response.",
                intent.value.lower(),
            )
            return structural_answer
        logger.info(
            "No reliable structural headings survived for outline response."
        )
        return NO_EVIDENCE_MESSAGE

    if intent is QueryIntent.SECTION_LOOKUP:
        section_answer = build_section_lookup_response(
            user_query,
            retrieved_contexts,
        )
        if section_answer is not None:
            logger.info("Using deterministic section lookup response.")
            return section_answer
        logger.info(
            "No reliable bounded structure survived; using grounded LLM fallback."
        )

    if intent is QueryIntent.COMPARISON:
        comparison_answer = _build_deterministic_comparison_response(
            user_query,
            retrieved_contexts,
        )
        if comparison_answer is not None:
            logger.info("Using deterministic same-source comparison response.")
            return comparison_answer

    extractive_answer = (
        None
        if intent is QueryIntent.DOCUMENT_SUMMARY
        else build_identifier_lookup_response(user_query, retrieved_contexts)
    )
    if extractive_answer is not None:
        logger.info("Using deterministic identifier lookup response.")
        return extractive_answer

    settings = get_settings()
    target_model = model or settings.llm_model
    base_url = ollama_base_url or settings.ollama_base_url

    prompt = _prompt_for_intent(intent, system_prompt)
    summary_catalog: dict[str, tuple[int, str]] = {}
    entity_catalog: dict[str, tuple[int, str]] = {}
    entity_fallback_ids: list[str] = []
    if record_mode:
        prompt = _record_prompt(spec, system_prompt)
        user_message = (
            "[Answer Specification]\n"
            + spec.to_json()
            + "\n"
            + _build_user_message(user_query, context)
        )
    elif contract is AnswerContract.ENTITY_OVERVIEW:
        entity_catalog_text, entity_catalog, entity_fallback_ids = (
            _build_entity_evidence_catalog(user_query, retrieved_contexts)
        )
        if not entity_catalog:
            logger.info("No reliable entity overview evidence units survived.")
            return NO_EVIDENCE_MESSAGE
        prompt = SYSTEM_PROMPT_ENTITY_OVERVIEW
        user_message = _build_summary_user_message(
            user_query,
            entity_catalog_text,
        )
    elif intent is QueryIntent.DOCUMENT_SUMMARY:
        summary_catalog_text, summary_catalog = _build_summary_evidence_catalog(
            retrieved_contexts,
        )
        if not summary_catalog:
            logger.info("No complete substantive units survived for document summary.")
            return NO_EVIDENCE_MESSAGE
        user_message = _build_summary_user_message(
            user_query,
            summary_catalog_text,
        )
    else:
        user_message = _build_user_message(user_query, context)
    output_budget = (
        1024
        if record_mode
        else 192
        if contract is AnswerContract.ENTITY_OVERVIEW
        else 384
        if intent is QueryIntent.DOCUMENT_SUMMARY
        else 768
        if intent is QueryIntent.COMPARISON
        else 640
        if intent is QueryIntent.SECTION_LOOKUP
        else 512
    )

    payload = {
        "model": target_model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        # `/no_think` is model-specific and gemma4 ignores it. The Ollama API
        # field reliably keeps reasoning tokens from consuming the full output
        # budget while leaving message.content empty.
        "think": False,
        "options": {
            "temperature": (
                0.0
                if intent is QueryIntent.DOCUMENT_SUMMARY
                or contract is AnswerContract.ENTITY_OVERVIEW
                or record_mode
                else temperature
            ),
            "num_predict": output_budget,
        },
        "keep_alive": "4h",
    }
    if (
        intent is QueryIntent.DOCUMENT_SUMMARY
        or contract is AnswerContract.ENTITY_OVERVIEW
        or record_mode
    ):
        payload["format"] = "json"

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{base_url}/api/chat",
                json=payload,
            )
            response.raise_for_status()

        try:
            data = response.json()
        except Exception as json_exc:
            logger.error("Ollama response is not valid JSON: %s", json_exc)
            if record_mode:
                return NO_EVIDENCE_MESSAGE
            if contract is AnswerContract.ENTITY_OVERVIEW:
                return _render_entity_selection(
                    "",
                    entity_catalog,
                    fallback_ids=entity_fallback_ids,
                    user_query=user_query,
                ) or NO_EVIDENCE_MESSAGE
            return FALLBACK_MESSAGE

        # Extract the assistant's response (strip Qwen3 <think> blocks)
        raw = data.get("message", {}).get("content", "").strip()
        assistant_message = re.sub(
            r"<think>[\s\S]*?</think>\s*", "", raw
        ).strip()

        if not assistant_message:
            logger.warning(
                "Ollama returned empty response for model=%s", target_model
            )
            if record_mode:
                return NO_EVIDENCE_MESSAGE
            if contract is AnswerContract.ENTITY_OVERVIEW:
                return _render_entity_selection(
                    "",
                    entity_catalog,
                    fallback_ids=entity_fallback_ids,
                    user_query=user_query,
                ) or NO_EVIDENCE_MESSAGE
            return FALLBACK_MESSAGE

        if record_mode:
            validation = parse_and_validate_records(
                assistant_message,
                spec,
                retrieved_contexts,
            )
            rendered_records = render_structured_records(validation, spec)
            if rendered_records is None:
                logger.warning(
                    "Ollama returned no valid structured records (model=%s, status=%s)",
                    target_model,
                    validation.status,
                )
                return NO_EVIDENCE_MESSAGE
            assistant_message = rendered_records
        elif contract is AnswerContract.ENTITY_OVERVIEW:
            rendered_entity = _render_entity_selection(
                assistant_message,
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            )
            if rendered_entity is None:
                logger.warning(
                    "Ollama returned no valid entity evidence IDs (model=%s)",
                    target_model,
                )
                return NO_EVIDENCE_MESSAGE
            assistant_message = rendered_entity
        elif intent is QueryIntent.DOCUMENT_SUMMARY:
            rendered_summary = _render_summary_selection(
                assistant_message,
                summary_catalog,
                user_query=user_query,
            )
            if rendered_summary is None:
                logger.warning(
                    "Ollama returned no valid summary evidence IDs (model=%s)",
                    target_model,
                )
                return NO_EVIDENCE_MESSAGE
            assistant_message = rendered_summary
        else:
            assistant_message = normalize_grounded_refusal(assistant_message)

        logger.info(
            "LLM generation complete (model=%s, context_chunks=%d, response_len=%d)",
            target_model,
            len(retrieved_contexts),
            len(assistant_message),
        )
        return assistant_message

    except httpx.ConnectError as exc:
        logger.error(
            "Cannot connect to Ollama at %s: %s", base_url, exc
        )
        if record_mode:
            return NO_EVIDENCE_MESSAGE
        if contract is AnswerContract.ENTITY_OVERVIEW:
            return _render_entity_selection(
                "",
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            ) or NO_EVIDENCE_MESSAGE
        return FALLBACK_MESSAGE

    except httpx.TimeoutException as exc:
        logger.error(
            "Ollama request timed out after %.0fs: %s", timeout, exc
        )
        if record_mode:
            return NO_EVIDENCE_MESSAGE
        if contract is AnswerContract.ENTITY_OVERVIEW:
            return _render_entity_selection(
                "",
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            ) or NO_EVIDENCE_MESSAGE
        return FALLBACK_MESSAGE

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Ollama returned HTTP %d: %s",
            exc.response.status_code,
            exc.response.text[:500],
        )
        if record_mode:
            return NO_EVIDENCE_MESSAGE
        if contract is AnswerContract.ENTITY_OVERVIEW:
            return _render_entity_selection(
                "",
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            ) or NO_EVIDENCE_MESSAGE
        return FALLBACK_MESSAGE

    except Exception as exc:
        logger.error("Unexpected error during LLM generation: %s", exc)
        if record_mode:
            return NO_EVIDENCE_MESSAGE
        if contract is AnswerContract.ENTITY_OVERVIEW:
            return _render_entity_selection(
                "",
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            ) or NO_EVIDENCE_MESSAGE
        return FALLBACK_MESSAGE


# ═══════════════════════════════════════════════════════════════════
# Streaming LLM Generation
# ═══════════════════════════════════════════════════════════════════


async def generate_response_stream(
    user_query: str,
    retrieved_contexts: List[str],
    *,
    model: Optional[str] = None,
    temperature: float = 0.1,
    ollama_base_url: Optional[str] = None,
    timeout: float = 300.0,
    system_prompt: Optional[str] = None,
    query_intent: QueryIntent | str | None = None,
    answer_contract: AnswerContract | str | None = None,
    answer_spec: AnswerSpecification | None = None,
) -> AsyncIterator[str]:
    """Stream tokens from Ollama as they are generated.

    Yields each token (word/character) immediately, so the frontend
    can display the response in real-time (like ChatGPT).
    """
    contract = _coerce_answer_contract(answer_contract, user_query)
    spec = _coerce_answer_spec(answer_spec, user_query, query_intent, contract)
    record_mode = is_record_answer_spec(spec)
    if contract is AnswerContract.REFUSE:
        logger.info("Skipping streaming LLM due to policy refusal contract.")
        yield NO_EVIDENCE_MESSAGE
        return
    if contract is AnswerContract.CLARIFY:
        logger.info("Skipping streaming LLM due to clarification contract.")
        yield build_clarification_response(user_query)
        return

    generation_contexts = (
        _focus_record_contexts(user_query, retrieved_contexts, spec)
        if record_mode
        else retrieved_contexts
    )
    context = assemble_context(generation_contexts)
    if not context:
        logger.info("Skipping streaming LLM because no document evidence survived.")
        yield NO_EVIDENCE_MESSAGE
        return

    intent = _coerce_query_intent(query_intent, user_query)
    if intent is QueryIntent.DOCUMENT_OUTLINE:
        structural_answer = _build_structural_outline_response(
            user_query,
            retrieved_contexts,
        )
        if structural_answer is not None:
            logger.info(
                "Using deterministic streaming %s response.",
                intent.value.lower(),
            )
            yield structural_answer
            return
        logger.info(
            "No reliable structural headings survived for streaming outline "
            "response."
        )
        yield NO_EVIDENCE_MESSAGE
        return

    if intent is QueryIntent.SECTION_LOOKUP:
        section_answer = build_section_lookup_response(
            user_query,
            retrieved_contexts,
        )
        if section_answer is not None:
            logger.info("Using deterministic streaming section lookup response.")
            yield section_answer
            return
        logger.info(
            "No reliable bounded structure survived; using grounded streaming "
            "LLM fallback."
        )

    if intent is QueryIntent.COMPARISON:
        comparison_answer = _build_deterministic_comparison_response(
            user_query,
            retrieved_contexts,
        )
        if comparison_answer is not None:
            logger.info(
                "Using deterministic streaming same-source comparison response."
            )
            yield comparison_answer
            return

    extractive_answer = (
        None
        if intent is QueryIntent.DOCUMENT_SUMMARY
        else build_identifier_lookup_response(user_query, retrieved_contexts)
    )
    if extractive_answer is not None:
        logger.info("Using deterministic streaming identifier lookup response.")
        yield extractive_answer
        return

    settings = get_settings()
    target_model = model or settings.llm_model
    base_url = ollama_base_url or settings.ollama_base_url

    prompt = _prompt_for_intent(intent, system_prompt)
    summary_catalog: dict[str, tuple[int, str]] = {}
    entity_catalog: dict[str, tuple[int, str]] = {}
    entity_fallback_ids: list[str] = []
    if record_mode:
        prompt = _record_prompt(spec, system_prompt)
        user_message = (
            "[Answer Specification]\n"
            + spec.to_json()
            + "\n"
            + _build_user_message(user_query, context)
        )
    elif contract is AnswerContract.ENTITY_OVERVIEW:
        entity_catalog_text, entity_catalog, entity_fallback_ids = (
            _build_entity_evidence_catalog(user_query, retrieved_contexts)
        )
        if not entity_catalog:
            logger.info("No reliable streaming entity overview evidence survived.")
            yield NO_EVIDENCE_MESSAGE
            return
        prompt = SYSTEM_PROMPT_ENTITY_OVERVIEW
        user_message = _build_summary_user_message(
            user_query,
            entity_catalog_text,
        )
    elif intent is QueryIntent.DOCUMENT_SUMMARY:
        summary_catalog_text, summary_catalog = _build_summary_evidence_catalog(
            retrieved_contexts,
        )
        if not summary_catalog:
            logger.info("No complete substantive units survived for document summary.")
            yield NO_EVIDENCE_MESSAGE
            return
        user_message = _build_summary_user_message(
            user_query,
            summary_catalog_text,
        )
    else:
        user_message = _build_user_message(user_query, context)
    output_budget = (
        1024
        if record_mode
        else 192
        if contract is AnswerContract.ENTITY_OVERVIEW
        else 384
        if intent is QueryIntent.DOCUMENT_SUMMARY
        else 768
        if intent is QueryIntent.COMPARISON
        else 640
        if intent is QueryIntent.SECTION_LOOKUP
        else 512
    )

    payload = {
        "model": target_model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": True,
        "think": False,
        "options": {
            "temperature": (
                0.0
                if intent is QueryIntent.DOCUMENT_SUMMARY
                or contract is AnswerContract.ENTITY_OVERVIEW
                or record_mode
                else temperature
            ),
            "num_predict": output_budget,
        },
        "keep_alive": "4h",
    }
    if (
        intent is QueryIntent.DOCUMENT_SUMMARY
        or contract is AnswerContract.ENTITY_OVERVIEW
        or record_mode
    ):
        payload["format"] = "json"

    try:
        in_think = False
        buf = ""
        emitted_visible_content = False
        summary_parts: list[str] = []
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                f"{base_url}/api/chat",
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        token = data.get("message", {}).get("content", "")
                        if (
                            intent is QueryIntent.DOCUMENT_SUMMARY
                            or contract is AnswerContract.ENTITY_OVERVIEW
                            or record_mode
                        ):
                            summary_parts.append(token)
                            if data.get("done", False):
                                break
                            continue
                        buf += token

                        if not in_think and "<think>" in buf:
                            in_think = True
                            buf = ""

                        if in_think:
                            if "</think>" in buf:
                                in_think = False
                                after = buf.split("</think>", 1)[1]
                                buf = ""
                                if after.strip():
                                    emitted_visible_content = True
                                    yield after
                            continue

                        if buf:
                            if buf.strip():
                                emitted_visible_content = True
                            yield buf
                            buf = ""

                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        logger.warning("[LLM Stream] Non-JSON line from Ollama (skipped): %s", line[:100])
                        continue

        if record_mode:
            validation = parse_and_validate_records(
                "".join(summary_parts),
                spec,
                retrieved_contexts,
            )
            yield render_structured_records(validation, spec) or NO_EVIDENCE_MESSAGE
            return

        if contract is AnswerContract.ENTITY_OVERVIEW:
            rendered_entity = _render_entity_selection(
                "".join(summary_parts),
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            )
            yield rendered_entity or NO_EVIDENCE_MESSAGE
            return

        if intent is QueryIntent.DOCUMENT_SUMMARY:
            rendered_summary = _render_summary_selection(
                "".join(summary_parts),
                summary_catalog,
                user_query=user_query,
            )
            if rendered_summary is None:
                logger.warning(
                    "Ollama stream returned no valid summary evidence IDs "
                    "(model=%s)",
                    target_model,
                )
                yield NO_EVIDENCE_MESSAGE
            else:
                yield rendered_summary
            return

        if not emitted_visible_content:
            logger.warning(
                "Ollama stream completed without visible content for model=%s",
                target_model,
            )
            yield FALLBACK_MESSAGE

    except httpx.ConnectError as exc:
        logger.error("Streaming LLM ConnectError: Cannot connect to Ollama at %s: %s", base_url, exc)
        if record_mode:
            yield NO_EVIDENCE_MESSAGE
        elif contract is AnswerContract.ENTITY_OVERVIEW:
            yield _render_entity_selection(
                "",
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            ) or NO_EVIDENCE_MESSAGE
        else:
            yield FALLBACK_MESSAGE

    except httpx.TimeoutException as exc:
        logger.error("Streaming LLM TimeoutException after %.0fs: %s", timeout, exc)
        if record_mode:
            yield NO_EVIDENCE_MESSAGE
        elif contract is AnswerContract.ENTITY_OVERVIEW:
            yield _render_entity_selection(
                "",
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            ) or NO_EVIDENCE_MESSAGE
        else:
            yield FALLBACK_MESSAGE

    except httpx.HTTPStatusError as exc:
        logger.error("Streaming LLM HTTPStatusError %d: %s", exc.response.status_code, exc.response.text[:500])
        if record_mode:
            yield NO_EVIDENCE_MESSAGE
        elif contract is AnswerContract.ENTITY_OVERVIEW:
            yield _render_entity_selection(
                "",
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            ) or NO_EVIDENCE_MESSAGE
        else:
            yield FALLBACK_MESSAGE

    except Exception as exc:
        logger.error("Streaming LLM generation failed: %s", exc)
        if record_mode:
            yield NO_EVIDENCE_MESSAGE
        elif contract is AnswerContract.ENTITY_OVERVIEW:
            yield _render_entity_selection(
                "",
                entity_catalog,
                fallback_ids=entity_fallback_ids,
                user_query=user_query,
            ) or NO_EVIDENCE_MESSAGE
        else:
            yield FALLBACK_MESSAGE
