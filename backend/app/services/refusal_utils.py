"""Shared helpers for grounded refusal detection and normalization.

This module provides common refusal recognition and cleaning functions usable
across generation, routers, and answer finalization without circular imports.
"""

from __future__ import annotations

import re
from typing import Sequence

from app.utils.text_normalization import (
    extract_normalized_identifiers,
    normalize_thai_nfkc,
)

NO_EVIDENCE_MESSAGE = "ไม่พบข้อมูลในเอกสาร"

# Linguistic polarity markers are a necessary check, never proof of the
# proposition they negate. Subject, condition and exception remain review duties.
_NEGATION_MARKER_RE = re.compile(
    r"ไม่|มิได้|มิให้|มิใช่|ห้าม|ยกเว้น|งดเว้น|\b(?:no|not|never|neither|without|prohibited|forbidden)\b|"
    r"\b\w+n['’]t\b", re.IGNORECASE,
)
_BARE_DENIAL_RE = re.compile(
    r"(?:ไม่|ไม่มี|ไม่ใช่|มิได้|ไม่ได้|no|not|does\s+not|do\s+not|false)", re.IGNORECASE,
)
_ABSENCE_COMMENTARY_RE = re.compile(
    r"(?:\bno\b[^.!?;\n]*\binformation\b[^.!?;\n]*\bdocuments?\b[^.!?;\n]*?"
    r"(?=\b(?:but|however|and)\b|[.!?;\n]|$)|"
    r"\b(?:the\s+)?(?:supplied\s+)?documents?\s+(?:do|does)\s+not\s+"
    r"(?:state|mention|specify|provide)[^.!?;\n]*?(?=\b(?:but|however|and)\b|[.!?;\n]|$)|"
    r"(?:ไม่มี|ไม่พบ)ข้อมูล[^.!?;\n]*?(?=แต่|อย่างไรก็ตาม|และ(?=\s*(?:ไม่|ห้าม|มิได้))|[.!?;\n]|$))", re.IGNORECASE,
)


def is_bare_denial(text: str) -> bool:
    """A polarity-only answer carries no verifiable proposition."""
    value = normalize_refusal_presentation(text).strip(' .!?。！？')
    return bool(_BARE_DENIAL_RE.fullmatch(value))


def has_explicit_negation(text: str) -> bool:
    """Recognize explicit polarity; callers must still verify its relationship."""
    return bool(_NEGATION_MARKER_RE.search(text or ''))


_INTERROGATIVE_CONDITION_RE = re.compile(r"\bwhether\s+(?:or\s+not\b|[^.!?;\n,()]+\s+or\s+not\b)", re.IGNORECASE)


def has_negative_proposition(text: str) -> bool:
    """Check factual polarity separately from statements about missing evidence.

    Absence commentary stays subject to existing disposition review. Remove
    only that clause; any accompanying negative factual claim is still checked.
    """
    content = _INTERROGATIVE_CONDITION_RE.sub('', _ABSENCE_COMMENTARY_RE.sub('', text or ''))
    return has_explicit_negation(content)


_THAI_INDEPENDENT_CLAUSE_STARTERS = frozenset({
    "สามารถ", "อนุญาต", "ทั้งนี้", "อย่างไรก็ตาม", "นอกจากนี้",
})
_THAI_PRE_CLAUSE_CONTINUERS = frozenset({
    "ไม่", "มิ", "มิได้", "ไม่ได้", "ห้าม", "จะ", "ต้อง", "ควร", "อาจ",
    "ที่", "ซึ่ง", "อัน", "และ", "หรือ", "แต่", "เพื่อ", "โดย",
})


def negative_proposition_fragments(text: str) -> tuple[str, ...]:
    """Return polarity and its following proposition within a sentence/cell.

    Keeping the marker and action together prevents a different sentence, table
    cell or list item from lending its polarity to an otherwise positive fact.
    Subject, coreference and exceptions still require semantic verification.
    """
    content = _INTERROGATIVE_CONDITION_RE.sub('', _ABSENCE_COMMENTARY_RE.sub('', text or ''))
    # A single PDF newline is presentation, not a sentence boundary. Paragraphs
    # and table cells remain separate; never join evidence from distinct units.
    blocks = re.split(r"\n\s*\n|[;|]+", content)
    fragments = []
    # These are grammatical clause introducers, not exceptions to grounding.
    # Tokenization prevents matching a connector inside an unrelated Thai word.
    clause_links = {'และ', 'แต่', 'เว้นแต่', 'ซึ่ง', 'โดย', 'เพื่อ', 'รวมถึง', 'รวมทั้ง', 'เมื่อ', 'หาก', 'ถ้า'}
    for block in blocks:
        normalized = ' '.join(block.split())
        for clause in re.split(r"(?<=[.!?])\s+|[:,()\[\]]", normalized):
            boundaries = []
            if re.search(r'[\u0e00-\u0e7f]', clause):
                from pythainlp.tokenize import word_tokenize
                offset = 0
                saw_ws = False
                prev_non_ws = ''
                for token in word_tokenize(clause, engine='newmm', keep_whitespace=True):
                    if token.isspace():
                        saw_ws = True
                    else:
                        if token in clause_links or (
                            saw_ws
                            and token in _THAI_INDEPENDENT_CLAUSE_STARTERS
                            and prev_non_ws not in _THAI_PRE_CLAUSE_CONTINUERS
                        ):
                            boundaries.append(offset)
                        prev_non_ws = token
                        saw_ws = False
                    offset += len(token)
            for match in _NEGATION_MARKER_RE.finditer(clause):
                end = next((offset for offset in boundaries if offset >= match.end()), len(clause))
                fragments.append(clause[match.start():end].strip())
    return tuple(fragments)

# Standard refusal citation pattern [1], [1][2], etc.
CITATION_PATTERN = re.compile(r"\[(\d+)\]")
_GROUNDED_REFUSAL_CITATION_RE = re.compile(r"\[(?P<values>\d+(?:\s*,\s*\d+)*)\]")

# Pattern matching a complete canonical or polite whole-response refusal
_GROUNDED_REFUSAL_RE = re.compile(
    r"^\s*"
    r"(?:(?:ขออภัย|ทางเรา|ระบบ)[\s,:，-]*(?:ครับ|ค่ะ|คะ|นะคะ|นะครับ)?[\s,:，-]*)?"
    r"(?:(?:ยังไม่พบ|ไม่พบ|ไม่ปรากฏ|ไม่มีการระบุ|เอกสารไม่ได้ระบุ)\s*(?:ข้อมูล)?|ไม่มี\s*ข้อมูล)\s*"
    r"(?:ที่เกี่ยวข้อง)?"
    r"(?:ในส่วนของ)?"
    r"(?:ในเอกสาร|ในไฟล์|ในเนื้อหา|ตามข้อบังคับ|ตามประกาศ|ที่ตรวจสอบ)?"
    r"(?:ที่(?:ให้มา|เชื่อมโยง|อัปโหลด|ค้นได้|แนบมา))?"
    r"(?:ครับ|ค่ะ|คะ|นะคะ|นะครับ)?"
    r"(?:\s*(?:,|และ)?\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\])*"
    r"\s*[.!。]?\s*$",
    re.IGNORECASE,
)

# The named subject can occur on either side of the absence verb. Document
# context or explicit information wording distinguishes absence from a negative
# fact. Query ownership checks scope, but never supplies an absence marker.
_SCOPED_REFUSAL_RE = re.compile(
    r"^\s*"
    r"(?:(?:ขออภัย|ทางเรา|ระบบ)[\s,:，-]*(?:ครับ|ค่ะ|คะ|นะคะ|นะครับ)?[\s,:，-]*)?"
    r"(?:(?P<absence>ยังไม่พบ|ไม่พบ|ไม่ปรากฏ|ไม่มีการระบุ|ไม่มี|เอกสารไม่ได้ระบุ)"
    r"\s*(?P<information>ข้อมูล)?\s*(?P<scope>[^.!?。！？\n\[\]]{1,240}?)"
    r"|(?P<post_scope>[^.!?。！？\n\[\]]{1,240}?)\s*"
    r"(?P<post_absence>ไม่ปรากฏ|ไม่มีระบุ|ไม่พบ)\s*"
    r"(?P<post_document>ในเอกสาร|ในไฟล์|ในเนื้อหา|ตามข้อบังคับ|ตามประกาศ|ที่ตรวจสอบ)?)"
    r"(?:ครับ|ค่ะ|คะ|นะคะ|นะครับ)?"
    r"(?:\s*(?:,|และ)?\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\])*"
    r"\s*[.!。]?\s*$",
    re.IGNORECASE,
)
_REFUSAL_DOCUMENT_RE = re.compile(
    r"ในเอกสาร|ในไฟล์|ในเนื้อหา|ตามข้อบังคับ|ตามประกาศ|ที่ตรวจสอบ"
    r"(?:ที่(?:ให้มา|เชื่อมโยง|อัปโหลด|ค้นได้|แนบมา))?"
)
_REFUSAL_SCOPE_CONNECTOR_RE = re.compile(
    r"^(?:ที่เกี่ยวข้อง|ในส่วนของ|เกี่ยวกับ|สำหรับ|เรื่อง|ตามคำถาม|ที่ถามถึง|ในเรื่อง|ของ)\s*"
)

# Terms indicating substantive factual assertion following a refusal prefix
_SCOPED_REFUSAL_SUBSTANTIVE_RE = re.compile(
    r"\b(?:however|but|therefore|is|are|was|were|has|have|"
    r"shows?|states?|means?|because|therefore)\b|"
    r"แต่|อย่างไรก็ตาม|ดังนั้น|คือ|ได้แก่|พบว่า|ระบุว่า|จำนวน|เป็นเวลา|มีผล",
    re.IGNORECASE,
)

# A document as grammatical subject makes this an evidence-absence statement.
# The bounded tail is checked for additional factual clauses below.
_ENGLISH_DOCUMENT_ABSENCE_RE = re.compile(
    r"(?:the\s+)?(?:supplied\s+)?documents?\s+(?:do|does)\s+not\s+"
    r"(?:state|mention|specify|provide)(?:\s+(?P<scope>[^.!?;\n\[\]]+))?"
    r"(?:\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\])*\s*[.!?]?",
    re.IGNORECASE,
)

# Explicit epistemic gap / omission wording distinguishing a true evidence-absence
# notice from a positive factual assertion or grounded world negation.
_EVIDENCE_ABSENCE_CUE_RE = re.compile(
    r"\b(?:unspecified|unstated|unmentioned|undisclosed|unrecorded|unavailable)\b|"
    r"\bnot\s+(?:specified|stated|mentioned|found|provided|given|included|covered|"
    r"documented|reported|indicated|listed|disclosed|available|addressed|described|"
    r"confirmed|established|shown|recorded)\b|"
    r"\bno\s+(?:information|data|details?|mention|record|evidence|rules?|provisions?|"
    r"specifications?|guidance|reference|indication)\b|"
    r"\bcannot\s+be\s+(?:determined|confirmed|established|verified|ascertained|found)\b|"
    r"\b(?:does|do|did)\s+not\s+(?:state|mention|specify|provide|contain|include|address|"
    r"cover|describe|indicate|list|disclose|record|show|report|give|establish)\b|"
    r"\b(?:is|are|was|were|remains?)\s+(?:missing|absent|omitted|lacking|unknown|unclear|"
    r"not\s+in\s+the\s+(?:document|source|text|material|excerpt|record))\b|"
    r"\bomit(?:s|ted|ting)?\b|"
    r"\blacks?\s+(?:any\s+)?(?:mention|information|details?|data|specification|reference)\b|"
    r"ไม่พบ(?:ข้อมูล|รายละเอียด|หลักฐาน|ข้อกำหนด|เนื้อหา|ระบุ|ในเอกสาร|ในไฟล์|ในแหล่งข้อมูล)?|"
    r"ไม่มี(?:ข้อมูล|การระบุ|ระบุ|การกล่าวถึง|รายละเอียด|หลักฐาน|ปรากฏ)|"
    r"ไม่ปรากฏ(?:ข้อมูล|รายละเอียด|ในเอกสาร|ในเนื้อหา|ระบุ)?|"
    r"ไม่ได้(?:ระบุ|กล่าวถึง|แจ้ง|ให้ข้อมูล)|"
    r"(?:เอกสาร|แหล่งข้อมูล|ข้อความ|เนื้อหา)(?:ที่ให้มา)?\s*ไม่ได้(?:กำหนด|แสดง)|"
    r"ไม่ได้กำหนดไว้ในเอกสาร|"
    r"ไม่ระบุ|"
    r"ขาดข้อมูล|"
    r"ไม่ทราบ(?:ข้อมูล|รายละเอียด)?|"
    r"ไม่สามารถ(?:ระบุ|ยืนยัน|สรุป|ตรวจสอบ)(?:ได้)?(?:จากเอกสาร|จากข้อมูล)?",
    re.IGNORECASE,
)


def has_evidence_absence_cue(text: str) -> bool:
    """Return True when text expresses an evidence-absence/omission notice rather than a substantive fact."""
    if not text or not text.strip():
        return False
    if is_pure_refusal(text):
        return True
    normalized = normalize_refusal_presentation(text)
    return bool(_EVIDENCE_ABSENCE_CUE_RE.search(normalized))


def normalize_refusal_presentation(response: str) -> str:
    """Normalize only bounded presentation wrappers around one response."""
    normalized = normalize_thai_nfkc(response or "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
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
        tail_2grams = {tail_key[i:i+2] for i in range(len(tail_key) - 1)}
        query_2grams = {query_key[i:i+2] for i in range(len(query_key) - 1)}
        overlap_2 = len(tail_2grams.intersection(query_2grams)) / max(len(tail_2grams), 1)
        if overlap_2 >= 0.60:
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
    # Check each displayed clause before whitespace normalization can erase its
    # boundary. A factual line after an absence line is not a pure refusal.
    clauses = [part.strip() for part in re.split(
        r"\r?\n|\s+/\s+|และ(?=\s*(?:ไม่|ห้าม|มิได้))", response
    ) if part.strip()]
    if len(clauses) > 1:
        return all(is_pure_refusal(part, citation_count=citation_count, query_text=query_text)
                   for part in clauses)
    normalized = normalize_refusal_presentation(response)
    if normalized == NO_EVIDENCE_MESSAGE:
        return True

    english_absence = _ENGLISH_DOCUMENT_ABSENCE_RE.fullmatch(normalized)
    if english_absence and has_explicit_negation(english_absence.group('scope') or ''):
        return False
    if _SCOPED_REFUSAL_SUBSTANTIVE_RE.search(
            (english_absence.group('scope') or '') if english_absence else normalized):
        return False

    is_refusal = bool(english_absence or _GROUNDED_REFUSAL_RE.fullmatch(normalized))
    if not is_refusal:
        scoped_match = _SCOPED_REFUSAL_RE.fullmatch(normalized)
        if scoped_match is not None:
            scope_tail = str(scoped_match.group("scope") or scoped_match.group("post_scope") or "").strip()
            document_scoped = bool(_REFUSAL_DOCUMENT_RE.search(scope_tail)
                                   or scoped_match.group("post_document")
                                   or scoped_match.group("absence") == "เอกสารไม่ได้ระบุ")
            scope_tail = _REFUSAL_DOCUMENT_RE.sub("", scope_tail).strip()
            scope_tail = _REFUSAL_SCOPE_CONNECTOR_RE.sub("", scope_tail).strip()
            is_refusal = bool(
                (document_scoped or scoped_match.group("information")
                 or scoped_match.group("absence") in {"ยังไม่พบ", "ไม่พบ", "ไม่ปรากฏ", "ไม่มีการระบุ"}
                 or scoped_match.group("post_absence"))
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
