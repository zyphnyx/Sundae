"""Shared helpers for grounded refusal detection and normalization.

This module provides common refusal recognition and cleaning functions usable
across generation, routers, and answer finalization without circular imports.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from app.utils.text_normalization import extract_normalized_identifiers

NO_EVIDENCE_MESSAGE = "ไม่พบข้อมูลในเอกสาร"

# Standard refusal citation pattern [1], [1][2], etc.
CITATION_PATTERN = re.compile(r"\[(\d+)\]")
_GROUNDED_REFUSAL_CITATION_RE = re.compile(r"\[(?P<values>\d+(?:\s*,\s*\d+)*)\]")

# Pattern matching a complete canonical or polite whole-response refusal
_GROUNDED_REFUSAL_RE = re.compile(
    r"^\s*"
    r"(?:(?:ขออภัย|ทางเรา|ระบบ)[\s,:，-]*(?:ครับ|ค่ะ|คะ|นะคะ|นะครับ)?[\s,:，-]*)?"
    r"(?:ไม่พบข้อมูล|ยังไม่พบข้อมูล|ไม่ปรากฏข้อมูล|ไม่มีข้อมูล|ไม่มีการระบุข้อมูล|เอกสารไม่ได้ระบุข้อมูล)"
    r"(?:ที่เกี่ยวข้อง)?"
    r"(?:ในส่วนของ)?"
    r"(?:ในเอกสาร|ในไฟล์|ในเนื้อหา)?"
    r"(?:ที่(?:ให้มา|เชื่อมโยง|อัปโหลด|ค้นได้|แนบมา))?"
    r"(?:ครับ|ค่ะ|คะ|นะคะ|นะครับ)?"
    r"(?:\s*(?:,|และ)?\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\])*"
    r"\s*[.!。]?\s*$",
    re.IGNORECASE,
)

# Pattern matching a scoped refusal (e.g. "ไม่พบข้อมูลในเอกสารเกี่ยวกับ...")
_SCOPED_REFUSAL_RE = re.compile(
    r"^\s*"
    r"(?:(?:ขออภัย|ทางเรา|ระบบ)[\s,:，-]*(?:ครับ|ค่ะ|คะ|นะคะ|นะครับ)?[\s,:，-]*)?"
    r"(?:ไม่พบข้อมูล|ยังไม่พบข้อมูล|ไม่ปรากฏข้อมูล|ไม่มีข้อมูล|ไม่มีการระบุข้อมูล|เอกสารไม่ได้ระบุข้อมูล)"
    r"(?:ที่เกี่ยวข้อง)?"
    r"(?:ในส่วนของ)?"
    r"(?:ในเอกสาร|ในไฟล์|ในเนื้อหา)?"
    r"(?:ที่(?:ให้มา|เชื่อมโยง|อัปโหลด|ค้นได้|แนบมา))?"
    r"(?:เกี่ยวกับ|สำหรับ|เรื่อง|ตามคำถาม|ที่ถามถึง|ในเรื่อง|ของ)\s*"
    r"(?P<scope>[^.!?。！？\n]{1,240}?)"
    r"(?:ครับ|ค่ะ|คะ|นะคะ|นะครับ)?"
    r"(?:\s*(?:,|และ)?\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\])*"
    r"\s*[.!。]?\s*$",
    re.IGNORECASE,
)

# Terms indicating substantive factual assertion following a refusal prefix
_SCOPED_REFUSAL_SUBSTANTIVE_RE = re.compile(
    r"\b(?:however|but|therefore|is|are|was|were|has|have|"
    r"shows?|states?|means?|because|therefore)\b|"
    r"แต่|อย่างไรก็ตาม|ดังนั้น|คือ|ได้แก่|พบว่า|ระบุว่า|จำนวน|เป็นเวลา|มีผล",
    re.IGNORECASE,
)


def normalize_refusal_presentation(response: str) -> str:
    """Normalize only bounded presentation wrappers around one response."""
    normalized = unicodedata.normalize("NFKC", response or "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = unicodedata.normalize("NFC", normalized)
    normalized = " ".join(normalized.split())
    if normalized.startswith(("-", "•")):
        normalized = normalized[1:].lstrip()
    return normalized


def grounded_refusal_citation_numbers(response: str) -> tuple[int, ...]:
    """Extract citation numbers from a refusal candidate."""
    return tuple(
        int(value)
        for match in _GROUNDED_REFUSAL_CITATION_RE.finditer(response)
        for value in match.group("values").split(",")
    )


def scope_tail_is_query_owned(scope_tail: str, query_text: str | None) -> bool:
    """Require a scoped refusal tail to refer directly to the user query."""
    if not query_text or not scope_tail:
        return False
    tail = normalize_refusal_presentation(scope_tail).strip(" ,;:：?.!。！？ครับค่ะคะนะคะนะครับ")
    query = normalize_refusal_presentation(query_text).strip(" ,;:：?.!。！？ครับค่ะคะนะคะนะครับ")

    compact = lambda value: re.sub(
        r"[^0-9a-z\u0e00-\u0e7f]+", "", value.casefold()
    )
    tail_key = compact(tail)
    query_key = compact(query)

    if not tail_key:
        return False

    # Check identifiers and numbers FIRST: an unmentioned entity or number in the scope
    # tail disqualifies it from being a legitimate query-scoped refusal.
    tail_identifiers = extract_normalized_identifiers(tail)
    query_identifiers = extract_normalized_identifiers(query)
    if tail_identifiers and not tail_identifiers.issubset(query_identifiers):
        return False

    numeric_pattern = re.compile(r"(?<![A-Za-z0-9])\d+(?:[./-]\d+)*(?![A-Za-z0-9])")
    tail_numbers = set(numeric_pattern.findall(tail))
    query_numbers = set(numeric_pattern.findall(query))
    if tail_numbers and not tail_numbers.issubset(query_numbers):
        return False

    # Direct substring in query
    if tail_key in query_key or query_key in tail_key:
        return True

    # Character-ngram overlap between scope tail and user query
    if len(tail_key) >= 4 and len(query_key) >= 4:
        tail_grams = {tail_key[i:i+3] for i in range(len(tail_key) - 2)}
        query_grams = {query_key[i:i+3] for i in range(len(query_key) - 2)}
        overlap = len(tail_grams.intersection(query_grams)) / max(len(tail_grams), 1)
        if overlap >= 0.50:
            return True

    return bool(tail_identifiers or tail_numbers)


def is_pure_refusal(
    response: str,
    *,
    citation_count: int | None = None,
    query_text: str | None = None,
) -> bool:
    """Return True if the entire normalized response is a recognized pure refusal."""
    if not response or not response.strip():
        return False
    normalized = normalize_refusal_presentation(response)
    if normalized == NO_EVIDENCE_MESSAGE:
        return True

    is_refusal = bool(_GROUNDED_REFUSAL_RE.fullmatch(normalized))
    if not is_refusal:
        scoped_match = _SCOPED_REFUSAL_RE.fullmatch(normalized)
        if scoped_match is not None:
            scope_tail = str(scoped_match.group("scope") or "").strip()
            is_refusal = bool(
                not _SCOPED_REFUSAL_SUBSTANTIVE_RE.search(scope_tail)
                and (query_text is None or scope_tail_is_query_owned(scope_tail, query_text))
            )

    if not is_refusal:
        return False

    if citation_count is not None:
        if citation_count < 0 or any(
            citation < 1 or citation > citation_count
            for citation in grounded_refusal_citation_numbers(normalized)
        ):
            return False

    return True


def strip_refusal_citations(response: str) -> str:
    """Strip citation markers from a pure refusal for final delivery."""
    cleaned = CITATION_PATTERN.sub("", response)
    # Clean trailing punctuation and whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_grounded_refusal(
    response: str,
    *,
    citation_count: int | None = None,
    query_text: str | None = None,
) -> str:
    """Return canonical NO_EVIDENCE_MESSAGE if pure refusal, otherwise original response."""
    if is_pure_refusal(response, citation_count=citation_count, query_text=query_text):
        return NO_EVIDENCE_MESSAGE
    return response
