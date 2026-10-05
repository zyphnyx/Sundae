"""Shared answer presentation; compatibility exports remain in grounded_answer."""
from __future__ import annotations

import re
from typing import Any, Sequence

_ENGLISH_MESSAGES = {
    "refused": "I could not find supporting information in the accessible document excerpts.",
    "insufficient": "I found related information, but the evidence does not support a reliable answer to this question.",
    "unusable": "The source text is too damaged to support a reliable answer.",
    "degraded": "Source limitation: extraction or OCR errors affect the text; the answer reflects the available evidence.",
    "generation_capacity": "The answer exceeds the capacity available for verified generation. Please narrow the question.",
    "review_capacity": "The answer could not be fully verified within the available review capacity. Please narrow the question.",
    "timeout": "The model request timed out before verification completed. Please try again.",
    "transport": "The model service could not be reached. Please try again.",
    "malformed": "The model returned an invalid response and the permitted recovery did not succeed. Please try again.",
    "system": "The system could not complete a verified answer. Please try again.",
    "ambiguous_table": "More than one source-owned table row matches. Please specify the document, record, or date.",
    "structure_incomplete": "The requested heading was found, but its full content boundary could not be verified.",
    "structure_generation": "The requested content was found, but the system could not produce a verified answer. Please try again.",
}


def answer_message(kind: str, query: str) -> str:
    """Select wording using the request language; operational failures stay explicit."""
    if not re.search(r"[\u0e00-\u0e7f]", query or ""):
        return _ENGLISH_MESSAGES[kind]
    from app.services.llm_generator import NO_EVIDENCE_MESSAGE, FALLBACK_MESSAGE
    return {
        "refused": NO_EVIDENCE_MESSAGE,
        "insufficient": INSUFFICIENT_EVIDENCE_MESSAGE,
        "unusable": SOURCE_QUALITY_DEGRADED_MESSAGE,
        "degraded": SOURCE_QUALITY_WARNING,
        "generation_capacity": LEAN_ANSWER_TOO_LONG_MESSAGE,
        "review_capacity": "ระบบตรวจสอบคำตอบได้ไม่ครบภายในขีดจำกัดที่มี กรุณาถามให้เจาะจงขึ้น",
        "timeout": "ระบบใช้เวลาประมวลผลเกินกำหนดก่อนตรวจสอบคำตอบได้ครบ กรุณาลองอีกครั้ง",
        "transport": "ระบบยังเชื่อมต่อบริการสร้างคำตอบไม่ได้ กรุณาลองอีกครั้ง",
        "malformed": "บริการสร้างคำตอบส่งรูปแบบที่ไม่ถูกต้องและระบบกู้คืนไม่สำเร็จ กรุณาลองอีกครั้ง",
        "system": FALLBACK_MESSAGE,
        "ambiguous_table": _TABLE_PROJECTION_FAILURE_MESSAGES["table_row_ambiguous"],
        "structure_incomplete": STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE,
        "structure_generation": STRUCTURAL_GENERATION_FAILED_MESSAGE,
    }[kind]


def lean_error_message(code: str | None, query: str) -> str:
    code = code or ""
    if code.endswith("_timeout"):
        kind = "timeout"
    elif code == "lean_review_budget_exceeded":
        kind = "review_capacity"
    elif code in {"lean_output_truncated", "lean_prompt_budget_exceeded", "lean_context_budget_empty", "lean_evidence_limit"}:
        kind = "generation_capacity"
    elif "transport" in code:
        kind = "transport"
    elif any(part in code for part in ("invalid", "malformed", "protocol")):
        kind = "malformed"
    else:
        kind = "system"
    return answer_message(kind, query)

STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE = (
    "พบหัวข้อที่ระบุในเอกสาร แต่ยังยืนยันขอบเขตเนื้อหาได้ไม่ครบ "
    "จึงยังไม่สามารถตอบอย่างน่าเชื่อถือได้"
)
STRUCTURAL_GENERATION_FAILED_MESSAGE = (
    "พบเนื้อหาในขอบเขตที่ระบุแล้ว "
    "แต่ระบบยังสังเคราะห์คำตอบที่ผ่านการตรวจสอบไม่ได้ กรุณาลองอีกครั้ง"
)
LEAN_ANSWER_TOO_LONG_MESSAGE = (
    "คำตอบของคำถามนี้ยาวเกินกว่าที่ระบบจะตรวจสอบได้ครบในครั้งเดียว "
    "กรุณาถามให้เจาะจงขึ้น"
)
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "พบข้อมูลที่เกี่ยวข้องในเอกสาร แต่หลักฐานที่มีไม่เพียงพอ"
    "สำหรับตอบคำถามนี้อย่างน่าเชื่อถือ"
)
SOURCE_QUALITY_DEGRADED_MESSAGE = (
    "พบขอบเขตข้อมูลในเอกสารแล้ว แต่คุณภาพข้อความต้นฉบับเสื่อมสภาพ"
    "จนไม่สามารถสรุปคำตอบที่น่าเชื่อถือได้"
)
PRESENTATION_REPAIR_REQUIRED_MESSAGE = (
    "ยืนยันข้อมูลจากเอกสารได้แล้ว แต่รูปแบบคำตอบไม่สมบูรณ์ "
    "จึงยังไม่แสดงคำตอบนี้ กรุณาลองอีกครั้ง"
)
SOURCE_QUALITY_WARNING = (
    "สถานะ: ข้อความต้นฉบับมีความคลาดเคลื่อนจากการสกัด/OCR "
    "จึงแสดงตามหลักฐานโดยไม่รับรองความสมบูรณ์ของถ้อยคำ"
)
_TABLE_PROJECTION_FAILURE_MESSAGES = {
    # A miss in retrieved excerpts does not prove absence from the whole document.
    "table_row_not_found": (
        "ยังไม่พบข้อมูลที่ตรงกับคำถามในส่วนของเอกสารที่ค้นได้ครับ"
    ),
    "table_row_incomplete": (
        "พบข้อมูลที่ตรงกับคำถาม แต่ระบบยังอ่านรายละเอียดจากตารางได้ไม่ครบ "
        "จึงยังสรุปคำตอบไม่ได้ครับ"
    ),
    "table_row_ambiguous": (
        "พบข้อมูลที่ตรงกับคำถามมากกว่าหนึ่งรายการ "
        "กรุณาระบุชื่อเอกสาร รายวิชา หรือวันที่เพิ่มเติมครับ"
    ),
}


_GENERIC_INTERNAL_SLOT_LABELS = frozenset({
    "answer",
    "extract",
    "summary",
    "comparison",
    "overview",
    "detail",
    "heading",
    "scalar",
    "structural",
    "obligation",
    "all",
    "fact",
    "unknown",
})


def _is_meaningful_slot_label(value: Any) -> bool:
    if not value or not isinstance(value, str):
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    if cleaned.casefold() in _GENERIC_INTERNAL_SLOT_LABELS:
        return False
    if cleaned.isdigit() or len(cleaned) < 2:
        return False
    stripped = re.sub(r"^(?:slot[-_]|coverage[-_])", "", cleaned, flags=re.IGNORECASE)
    if (
        (len(stripped) >= 6 and re.fullmatch(r"[0-9a-fA-F-]+", stripped) is not None)
        or stripped.isdigit()
        or len(stripped) < 2
    ):
        return False
    return True


def _format_missing_boundary_note(
    missing_slot_ids: Sequence[str],
    evidence_slot_plan: Any = None,
) -> str:
    """Format a transparent boundary note for missing query facets."""
    if not missing_slot_ids:
        return ""
    slots_by_id = {
        slot.slot_id: slot
        for slot in getattr(evidence_slot_plan, "slots", ())
        if hasattr(slot, "slot_id")
    }
    missing_labels: list[str] = []
    for slot_id in missing_slot_ids:
        slot = slots_by_id.get(slot_id)
        label: str | None = None
        if slot is not None:
            render_label = getattr(slot, "render_label", None)
            subject = getattr(slot, "subject", None)
            property_name = getattr(slot, "property", None)
            request_text = getattr(slot, "request_text", None)

            if _is_meaningful_slot_label(render_label):
                label = str(render_label).strip()
            elif _is_meaningful_slot_label(subject) and _is_meaningful_slot_label(property_name):
                label = f"{subject} ({property_name})"
            elif _is_meaningful_slot_label(subject):
                label = str(subject).strip()
            elif _is_meaningful_slot_label(property_name):
                label = str(property_name).strip()
            elif _is_meaningful_slot_label(request_text) and len(str(request_text).strip()) <= 80:
                label = str(request_text).strip()

        if not label:
            cleaned_id = re.sub(r"^(?:slot[-_]|coverage[-_])", "", str(slot_id))
            cleaned_id = cleaned_id.replace("_", " ").strip()
            if _is_meaningful_slot_label(cleaned_id):
                label = cleaned_id

        if label and label not in missing_labels:
            missing_labels.append(label)

    if not missing_labels:
        return "\n\n⚠️ ข้อจำกัดของข้อมูล: ในเอกสารที่ค้นพบไม่ปรากฏข้อมูลเกี่ยวกับประเด็นที่สอบถามเพิ่มเติม"
    elif len(missing_labels) == 1:
        missing_text = f'"{missing_labels[0]}"'
    elif len(missing_labels) == 2:
        missing_text = f'"{missing_labels[0]}" และ "{missing_labels[1]}"'
    else:
        formatted = [f'"{item}"' for item in missing_labels]
        missing_text = f"{', '.join(formatted[:-1])} และ {formatted[-1]}"

    return f"\n\n⚠️ ข้อจำกัดของข้อมูล: ในเอกสารที่ค้นพบไม่ปรากฏข้อมูลเกี่ยวกับ {missing_text}"


