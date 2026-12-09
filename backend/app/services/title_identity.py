"""Run-scoped, source-observed document title identity.

Titles are metadata candidates, not evidence about document contents.  The
matching contract is intentionally deterministic: presentation normalization
may remove case, punctuation and Thai inter-character spacing, but never uses
fuzzy similarity, aliases or score margins.
"""

from __future__ import annotations

import re
import calendar
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, Iterable, Sequence

from app.utils.overview_evidence import _DOCUMENT_ARTIFACT_RE
from app.utils.text_normalization import normalize_known_ocr_artifacts, normalize_thai_nfkc


TITLE_IDENTITY_VERSION = "source-title-v2"
MAX_TITLE_CANDIDATES = 12
_THAI_SPACE_RE = re.compile(r"(?<=[\u0e00-\u0e7f])\s+(?=[\u0e00-\u0e7f])")
_IDENTITY_CHARACTER_RE = re.compile(r"[a-z0-9\u0e00-\u0e7f]")
_LATIN_TITLE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Za-z0-9'-]*(?![A-Za-z0-9])")
_UPPER_ACRONYM_RE = re.compile(r"^[A-Z]{2,8}$")
_ACRONYM_STOP_WORDS = frozenset({
    "a", "an", "and", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with",
})
# Thai functional words can introduce a title without a separating space:
# ตาม/จาก/ใน express reference, source or location; เกี่ยวกับ/เรื่อง/ว่าด้วย introduce
# a topic or subject matter; ฉบับ introduces an edition/document. These are grammar, not aliases.
# The prefix itself must start at a separator so a suffix inside another word
# cannot grant identity (for example, ตาม inside ติดตาม).
_THAI_TITLE_PREFIX = r"(?:(?:ตาม|จาก|ใน|ของ|แห่ง|ภายใต้|สำหรับ|เกี่ยวกับ|เรื่อง|ว่าด้วย|ฉบับ|สรุป|ขอ|ดู|อ่าน|ค้นหา?|เปิด)(?:เอกสาร|ไฟล์)?|เอกสาร|ไฟล์)"
_LAYOUT_MARKER_RE = re.compile(r"^\s*\[/?(?:table|row|column)(?:\s[^\]]*)?\]\s*$", re.IGNORECASE)
_TABLE_UNIT_RE = re.compile(r"^\s*\[(?:table|row)(?:\s[^\]]*)?\]", re.IGNORECASE)
_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+\S")
_STANDALONE_PAGE_COUNTER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:page|หน้า|้หนา)\s+[0-9๐-๙ivxlcdm]+\s*$",
    re.IGNORECASE,
)
_PAGE_FURNITURE_CUE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:page(?=\s)|หน้า(?=\s)|้หนา(?=\s)|ราชกิจจานุเบกษา\b|official journal of the european union\b)",
    re.IGNORECASE,
)
_GAZETTE_HEADER_RE = re.compile(
    r"ราชกิจจานุเบกษา|official journal of the european union|"
    r"เล่ม\s+[0-9๐-๙]+\s+ตอน|่เลม\s+[0-9๐-๙]+\s+ตอน|\bL\s+\d+/\d+\b",
    re.IGNORECASE,
)
# Cover metadata syntax, not document-name aliases. Only explicitly labelled
# metadata, legal notice prefixes or a whole date line can release the opening
# title position. Ordinary prose still consumes it.
_TITLE_PREAMBLE_RE = re.compile(
    r'^(?:©|copyright\b|all rights reserved\b|สงวนลิขสิทธิ์|'
    r'provided proper attribution\b|permission to reproduce\b|grants permission\b|'
    r'(?:scholarly|journalistic)\s+works\.?|'
    r'ห้ามใช้หรือยึด(?:ร่าง)?นี้เป็นมาตรฐาน|อยู่ระหว่างการ(?:จัดทำ|พิจารณา|ปรับปรุง)|'
    r'มาตรฐาน.*?ฉบับสมบูรณ์จะมีประกาศโดย|'
    r'arxiv:\s*[0-9]{4}\.[0-9]{4,5}|'
    r'(?:document (?:id|number|code)|publication date|published(?: on)?|issued(?: on)?|'
    r'date|revision|version|วันที่|รหัสเอกสาร)\s*[:：])', re.IGNORECASE,
)
_THAI_MONTHS = (
    "มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน",
    "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม",
    "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
    "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.",
)
_ALL_MONTHS = '|'.join(re.escape(name) for name in (*calendar.month_name[1:], *calendar.month_abbr[1:], *_THAI_MONTHS))
_COVER_DATE_RE = re.compile(
    rf'^(?:of\s+)?(?:\d{{4}}(?:[-/.]\d{{1,2}}){{2}}|\d{{1,2}}(?:[-/.]\d{{1,2}})[-/.]\d{{4}}|'
    rf'(?:[0-9๐-๙]{{1,2}}\s+)?(?:{_ALL_MONTHS})(?:\s+[0-9๐-๙]{{1,2}},?)?\s+[0-9๐-๙]{{4}}|'
    rf'(?:[0-9๐-๙]{{1,2}}\s+)?(?:{_ALL_MONTHS})\s+[0-9๐-๙]{{2,4}}|'
    rf'[0-9๐-๙]{{1,2}}\.[0-9๐-๙]{{1,2}}\.[0-9๐-๙]{{4}}|'
    rf'[A-Za-z0-9\u0e00-\u0e7f./_-]+\s+(?:{_ALL_MONTHS})\s+[0-9๐-๙]{{2,4}})$',
    re.IGNORECASE,
)
_CATEGORY_OR_STATUS_RE = re.compile(
    r'^(?:ร่าง|draft|regulations?|directives?|decisions?|\(legislative acts\)|\(non-legislative acts\)|\(text with eea relevance\))$',
    re.IGNORECASE,
)
_ROYAL_COMMAND_RE = re.compile(
    r'^(?:พระบาทสมเด็จ|สมเด็จพระ|มีพระบรมราชโองการ|ให้ไว้\s*ณ\s*วันที่|เป็นปีที่\s*[0-9๐-๙]|โดยที่เป็นการสมควรมี)',
    re.IGNORECASE,
)


def is_title_preamble(value: str) -> bool:
    line = re.sub(r'^\s*#{1,6}\s*', '', value).strip()
    return bool(
        _TITLE_PREAMBLE_RE.match(line)
        or _COVER_DATE_RE.fullmatch(line)
        or _CATEGORY_OR_STATUS_RE.fullmatch(line)
        or _ROYAL_COMMAND_RE.match(line)
        or "อยู่ระหว่างการจัดทำ" in line
        or "ห้ามใช้หรือยึดร่างนี้" in line
    )


# Preserve existing offline audit imports while sharing the public predicate.
_is_title_preamble = is_title_preamble


@dataclass(frozen=True, slots=True)
class SourceTitleIdentity:
    title: str
    identity_kind: str
    page_number: int
    source_block_ids: tuple[str, ...] = ()
    candidate_order: int = 0
    ingestion_run_id: str | None = None
    extractor_version: str = TITLE_IDENTITY_VERSION

    def to_storage_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "normalized_title": normalize_title_identity(self.title),
            "identity_kind": self.identity_kind,
            "page_number": self.page_number,
            "source_block_ids": list(self.source_block_ids),
            "candidate_order": self.candidate_order,
            "extractor_version": self.extractor_version,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.to_storage_dict()
        payload["ingestion_run_id"] = self.ingestion_run_id
        return payload


_THAI_STATUTORY_PREFIX_LB = r"(?:(?<![ก-ฮ\u0e30-\u0e4e])|(?<=ตาม)|(?<=ใน)|(?<=จาก)|(?<=ของ)|(?<=แห่ง)|(?<=ภายใต้))"
_THAI_STATUTORY_ABBREV_RULES = (
    (re.compile(rf"(?:พ\.\s*ร\.\s*บ\.?|{_THAI_STATUTORY_PREFIX_LB}พรบ(?:\.|\s+))"), " พระราชบัญญัติ "),
    (re.compile(rf"(?:พ\.\s*ร\.\s*ก\.?|{_THAI_STATUTORY_PREFIX_LB}พรก(?:\.|\s+))"), " พระราชกำหนด "),
    (re.compile(rf"(?:พ\.\s*ร\.\s*ฎ\.?|{_THAI_STATUTORY_PREFIX_LB}พรฎ(?:\.|\s+))"), " พระราชกฤษฎีกา "),
)


def _expand_thai_statutory_prefixes(value: str) -> str:
    text = normalize_thai_nfkc(normalize_known_ocr_artifacts(str(value or "")))
    for pattern, replacement in _THAI_STATUTORY_ABBREV_RULES:
        text = pattern.sub(replacement, text)
    return normalize_thai_nfkc(text)


def _presentation_phrase(value: str) -> str:
    normalized = _expand_thai_statutory_prefixes(value).casefold()
    normalized = normalized.translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    normalized = re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", " ", normalized)
    return " ".join(normalized.split())


def normalize_title_identity(value: str) -> str:
    """Normalize presentation differences without changing lexical identity."""
    return _THAI_SPACE_RE.sub("", _presentation_phrase(value))


def filename_identity_surfaces(filename: str) -> tuple[str, ...]:
    name = PurePath(str(filename or "").replace("\\", "/")).name.strip()
    stem = re.sub(r"\.[a-z0-9]{1,12}$", "", name, flags=re.IGNORECASE).strip()
    return tuple(dict.fromkeys(value for value in (name, stem) if value))


def _candidate_line(value: str) -> str | None:
    text = " ".join(str(value or "").split()).strip()
    if text.startswith("<!--") and text.endswith("-->"):
        return None
    if not 3 <= len(text) <= 180:
        return None
    if len(text.split()) > 24:
        return None
    if text.endswith((".", "?", "!", "。")):
        return None
    if re.fullmatch(r"^\(?[ivxlcdm]+\)?$", text, re.IGNORECASE):
        return None
    normalized = normalize_title_identity(text)
    if len(normalized.replace(" ", "")) < 3:
        return None
    return text


def is_page_furniture_title(value: str) -> bool:
    """Recognize page counters and gazette publication furniture."""
    text = " ".join(str(value or "").split())
    undecorated = re.sub(r"^#{1,6}\s*", "", text)
    return bool(
        _STANDALONE_PAGE_COUNTER_RE.match(text)
        or _GAZETTE_HEADER_RE.search(text)
        or re.match(r"^(?:หน้า|้หนา)\s+[0-9๐-๙ivxlcdm]+", undecorated, flags=re.IGNORECASE)
        or (
            _PAGE_FURNITURE_CUE_RE.match(text)
            and _DOCUMENT_ARTIFACT_RE.search(undecorated)
        )
    )


def source_title_lines(text: str) -> tuple[str, ...]:
    """Apply one opening-title filter to extraction and locator page recovery."""
    if _TABLE_UNIT_RE.match(text):
        return ()
    result = []
    prev_was_open_notice = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or _LAYOUT_MARKER_RE.fullmatch(line) or line.lstrip().startswith("|"):
            continue
        if line.startswith("<!--") and line.endswith("-->"):
            continue
        if any(line.count(m.group(0)) >= 3 for m in re.finditer(r"[\u0e00-\u0e7fa-zA-Z0-9]{4,}", line)):
            continue
        if is_page_furniture_title(line):
            continue
        if prev_was_open_notice:
            prev_was_open_notice = False
            continue
        if is_title_preamble(line):
            if re.search(r"(?:โดย|by|of|from)\s*$", line, re.IGNORECASE):
                prev_was_open_notice = True
            continue
        if re.fullmatch(r"^\(?[ivxlcdm]+\)?$", line, re.IGNORECASE):
            continue
        if re.fullmatch(r"^[A-Z]{2}$", line):
            continue
        result.append(line)
    return tuple(result)


_TITLE_CONTINUATION_THAI = re.compile(
    r"^(?:ว่าด้วย|เรื่อง|ประจำ|พ\.?\s*ศ\.?|คุ้มครอง|การ|เพื่อ|สำหรับ|ฉบับ|รุ่น|แบบ\s*[0-9])",
    re.IGNORECASE,
)
_FORMAL_PREFIX_THAI = re.compile(
    r"^(?:พระราชบัญญัติ|พระราชกำหนด|พระราชกฤษฎีกา|ระเบียบ|ข้อบังคับ|ประกาศ|คำสั่ง|กฎกระทรวง|รายงาน|แนวทาง|คู่มือ|มาตรฐาน|แบบ\s*[0-9])",
    re.IGNORECASE,
)
_PARENTHESIZED_TITLE_RE = re.compile(
    r"\(([A-Z][A-Za-z0-9\s'-]{5,80}|[\u0e00-\u0e7f\s]{5,80})\)",
)


def _is_title_continuation_line(prev_line: str, next_line: str) -> bool:
    prev_s = prev_line.strip()
    next_s = next_line.strip()
    if not prev_s or not next_s:
        return False
    if prev_s.endswith((":", " -", " –")):
        return True
    if "\u0e00" <= prev_s[0] <= "\u0e7f" or "\u0e00" <= next_s[0] <= "\u0e7f":
        if _FORMAL_PREFIX_THAI.match(prev_s) and len(prev_s) <= 45:
            return True
        if _TITLE_CONTINUATION_THAI.match(next_s):
            return True
        if any(w in prev_s.casefold() for w in ("standard", "guideline", "report")):
            return True
    return False


def extract_source_title_identities(
    segments: Iterable[Any],
) -> tuple[SourceTitleIdentity, ...]:
    """Capture bounded first-page title/heading candidates with provenance."""

    raw_lines_provenance: list[tuple[str, tuple[str, ...]]] = []
    for segment in segments:
        if int(getattr(segment, "page_start", 0) or 0) != 1:
            continue
        block_ids = tuple(
            str(value)
            for value in (getattr(segment, "source_block_ids", ()) or ())
            if str(value)
        )
        if not block_ids:
            continue
        text = str(getattr(segment, "text", "") or "")
        lines = source_title_lines(text)
        for raw in lines:
            raw_lines_provenance.append((raw, block_ids))

    if not raw_lines_provenance:
        return ()

    candidates: list[SourceTitleIdentity] = []
    seen: set[str] = set()

    def _add_candidate(title_str: str, b_ids: tuple[str, ...]) -> None:
        cand_norm = normalize_title_identity(title_str)
        if cand_norm not in seen and len(candidates) < MAX_TITLE_CANDIDATES:
            seen.add(cand_norm)
            candidates.append(
                SourceTitleIdentity(
                    title=title_str,
                    identity_kind="first_page_heading",
                    page_number=1,
                    source_block_ids=b_ids,
                    candidate_order=len(candidates),
                )
            )

    opening_consumed = False
    idx = 0
    while idx < min(len(raw_lines_provenance), 8) and len(candidates) < MAX_TITLE_CANDIDATES:
        raw, b_ids = raw_lines_provenance[idx]
        is_opening = not opening_consumed
        opening_consumed = True

        cand = _candidate_line(raw)
        if not cand:
            idx += 1
            continue

        is_formal = bool(_FORMAL_PREFIX_THAI.match(cand))
        is_heading = bool(_HEADING_LINE_RE.match(raw))
        is_all_caps = bool(re.match(r"^[A-Z0-9\s/_-]{5,80}$", cand))

        if not (is_opening or is_formal or is_heading or is_all_caps):
            idx += 1
            continue

        chain = [(cand, b_ids)]
        idx += 1
        while idx < len(raw_lines_provenance) and len(chain) < 4:
            nxt_raw, nxt_bids = raw_lines_provenance[idx]
            nxt_cand = _candidate_line(nxt_raw)
            if not nxt_cand:
                break
            prev_cand = chain[-1][0]
            if _is_title_continuation_line(prev_cand, nxt_cand):
                chain.append((nxt_cand, nxt_bids))
                idx += 1
            else:
                break

        for i in range(len(chain)):
            curr_text = chain[i][0]
            curr_bids = list(chain[i][1])
            _add_candidate(curr_text, tuple(curr_bids))
            sub_match = re.match(r"^(?:ข้อมูลเพิ่มเติม|เอกสารประกอบ|คู่มือ|รายงาน)?สำหรับ\s*(.+)", curr_text)
            if sub_match:
                sub_title = _candidate_line(sub_match.group(1))
                if sub_title:
                    _add_candidate(sub_title, tuple(curr_bids))
            for j in range(i + 1, min(i + 3, len(chain))):
                nxt_text = chain[j][0]
                nxt_bids = chain[j][1]
                comb = f"{curr_text} {nxt_text}".strip()
                if _candidate_line(comb) and len(comb) <= 180:
                    _add_candidate(comb, tuple(dict.fromkeys(curr_bids + list(nxt_bids))))
                comb_nosp = f"{curr_text}{nxt_text}".strip()
                if _candidate_line(comb_nosp) and len(comb_nosp) <= 180:
                    _add_candidate(comb_nosp, tuple(dict.fromkeys(curr_bids + list(nxt_bids))))
                curr_text = comb
                curr_bids.extend(nxt_bids)

    for raw, b_ids in raw_lines_provenance[:8]:
        match = _PARENTHESIZED_TITLE_RE.search(raw)
        if match:
            paren_title = _candidate_line(match.group(1))
            if paren_title:
                _add_candidate(paren_title, b_ids)

    return tuple(candidates)


def _distinctive(value: str) -> bool:
    normalized = normalize_title_identity(value)
    compact = normalized.replace(" ", "")
    return bool(normalized) and (len(normalized.split()) >= 2 or len(compact) >= 8)


def _computed_title_acronyms(value: str) -> tuple[str, ...]:
    """Derive bounded acronyms from printed, capitalized title words."""
    tokens = [token for token in _LATIN_TITLE_TOKEN_RE.findall(str(value or ""))
              if token.casefold() not in _ACRONYM_STOP_WORDS]
    acronym = "".join(token[0] for token in tokens)
    return (acronym,) if _UPPER_ACRONYM_RE.fullmatch(acronym) else ()


def _title_acronym_in_query(title: str, query: str) -> bool:
    return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(acronym)}(?![A-Za-z0-9])", query)
               for acronym in _computed_title_acronyms(title))


def _reference_names_title(reference: str, title: str) -> bool:
    written = str(reference or "").strip()
    return (_UPPER_ACRONYM_RE.fullmatch(written) is not None
            and written in _computed_title_acronyms(title))


def title_phrase_in_query(title: str, query: str) -> bool:
    return _phrase_in_query(title, query, require_distinctive=True)


def literal_reference_in_query(reference: str, query: str) -> bool:
    """Preserve written references without granting inventory ownership."""
    return _phrase_in_query(reference, query, require_distinctive=False)


def _phrase_in_query(title: str, query: str, *, require_distinctive: bool) -> bool:
    wanted = normalize_title_identity(title)
    # Keep query separators as boundary evidence. Joining all Thai query words
    # makes a shorter identity indistinguishable from a prefix/suffix of a
    # different name. Within the title, OCR presentation spacing is permitted.
    available = _presentation_phrase(query)
    if not wanted or not available or (require_distinctive and not _distinctive(title)):
        return False
    if (require_distinctive or _distinctive(title)) and _title_acronym_in_query(title, str(query or "")):
        return True
    escaped = "".join(
        (r"\s+" if char == " " else re.escape(char))
        + (r"\s*" if "\u0e00" <= char <= "\u0e7f" and index + 1 < len(wanted)
           and "\u0e00" <= wanted[index + 1] <= "\u0e7f" else "")
        for index, char in enumerate(wanted)
    )
    left = r"(?<![a-z0-9\u0e00-\u0e7f])" if _IDENTITY_CHARACTER_RE.search(wanted[:1]) else ""
    if "\u0e00" <= wanted[0] <= "\u0e7f":
        # Keep the lexical boundary before the optional functional prefix;
        # never permit an arbitrary Thai substring on either side of a title.
        left = rf"(?:{left}(?:{_THAI_TITLE_PREFIX})?|(?<=[0-9])\s*)"
    elif _KNOWN_FILE_EXT_RE.search(str(title or "").strip()):
        left = rf"{left}(?:{_THAI_TITLE_PREFIX}\s*)?"
    right = r"(?![a-z0-9\u0e00-\u0e7f])" if _IDENTITY_CHARACTER_RE.search(wanted[-1:]) else ""
    if right:
        # A demonstrative edition classifier, period/edition qualifier,
        # structural locator, or Thai clause-predicate verb can follow a full title.
        thai_right = (
            r"|กำหนด|ระบุ|บัญญัติ|อธิบาย|กล่าวถึง|แสดง|บังคับใช้|ใช้บังคับ|"
            r"ได้กำหนด|ได้ระบุ|ได้บัญญัติ|ต้อง|ห้าม|"
            r"มี(?:ข้อกำหนด|หลักเกณฑ์|เงื่อนไข|ข้อยกเว้น|รายการ|กี่|อะไร)"
            if "\u0e00" <= wanted[-1] <= "\u0e7f"
            else ""
        )
        right = (
            rf'(?:{right}|(?=(?:ฉบับ(?:นี้|นั้น|ดังกล่าว)?|ปี|ประจำปี|พ\.?ศ\.?|ค\.?ศ\.?|ไตรมาส|เล่ม|รุ่น|'
            rf'(?:มาตรา|ข้อ|หมวด|ส่วน|ตาราง|หน้า)(?:\s*ที่)?\s*[0-9๐-๙]|ภาคผนวก(?:\s|$|[0-9๐-๙ก-ฮA-Z])|\d{{4}}{thai_right})))'
        )
    return re.search(f"{left}{escaped}{right}", available) is not None


_PERIOD_TOKEN = re.compile(
    normalize_thai_nfkc(
        r'(?<![a-z0-9])(?:(?:q|quarter|ไตรมาส(?:\s*ที่)?)\s*(?P<quarter>[1-4])(?:\s*(?P<q_year>[12]\d{3}|\d{2}))?(?!\d)|'
        r'(?:(?:year|fy|(?:ประจำ)?(?:ปี)?งบประมาณ\s*(?:พ\.?\s*ศ\.?)?|(?:ประจำ)?ปี\s*(?:พ\.?\s*ศ\.?)?|พ\.?\s*ศ\.?)\s*)(?P<year_labeled>[12]\d{3}|\d{2})(?!\d)|'
        r'(?P<year_standalone>[12]\d{3})(?!\d|\.)|'
        r'(?P<label>edition|issue|volume|version|ver|v\.?|ฉบับ(?:ที่)?|รุ่น)\s*(?P<edition>\d+)(?!\d))'
    ),
    re.IGNORECASE,
)


def _period_surface(value: str) -> str:
    value = normalize_thai_nfkc(value).translate(str.maketrans('๐๑๒๓๔๕๖๗๘๙', '0123456789'))
    return ' '.join(re.sub(r'[-_/(),]+', ' ', value).split()).strip()


def _period_values(match: Any) -> list[tuple[str, str]]:
    results = []
    if match['quarter']:
        results.append(('quarter', match['quarter']))
    year = match['q_year'] or match['year_labeled'] or match['year_standalone']
    if year:
        results.append(('year', year))
    if match['label'] and match['edition']:
        label = match['label'].casefold()
        kind = 'issue' if label == 'issue' else 'volume' if label == 'volume' else 'version' if label.startswith('v') else 'edition'
        results.append((kind, str(int(match['edition']))))
    return results


def split_title_period(value: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Separate a contiguous typed period/edition suffix; never shorten words."""
    text = _period_surface(value)
    end = len(text)
    qualifiers = []
    for match in reversed(list(_PERIOD_TOKEN.finditer(text))):
        if text[match.end():end].strip():
            break
        qualifiers.extend(reversed(_period_values(match)))
        end = match.start()
    return text[:end].strip(), tuple(reversed(qualifiers))


_EDITION_CONJUNCTION_RE = re.compile(
    r"^\s*(?:กับ|และ|หรือ|vs\.?|v\.?|and|or|,|/)\s*",
    re.IGNORECASE,
)


def _extract_period_sets(tail: str) -> list[tuple[tuple[str, str], ...]]:
    period_sets: list[tuple[tuple[str, str], ...]] = []
    current_set: list[tuple[str, str]] = []
    while tail:
        match = _PERIOD_TOKEN.match(tail)
        if match is None:
            break
        vals = _period_values(match)
        if vals:
            current_set.extend(vals)
        tail = tail[match.end():].lstrip()
        conj = _EDITION_CONJUNCTION_RE.match(tail)
        if conj:
            if current_set:
                period_sets.append(tuple(current_set))
                current_set = []
            tail = tail[conj.end():].lstrip()
    if current_set:
        period_sets.append(tuple(current_set))
    return period_sets


_ISO_DATE_STAMP_RE = re.compile(
    r"(?<![0-9])[12]\d{3}[-_/.](?:0[1-9]|1[0-2])[-_/.](?:0[1-9]|[12]\d|3[01])(?![0-9])"
)
_KNOWN_FILE_EXT_RE = re.compile(
    r"\.(?:pdf|docx?|xlsx?|pptx?|csv|tsv|txt|md|markdown|html?|json|ya?ml|xml|rtf|odt|ods|odp|zip|png|jpe?g|tiff?|webp)(?=$|[\s'\"”’`),.;:!?])",
    re.IGNORECASE,
)
_NEGATION_EXCLUSION_RE = re.compile(
    r"(?:\b(?:not|excluding|except|instead\s+of|rather\s+than|other\s+than|unlike|vs\.?|versus)\b|ไม่ใช่|ไม่เอา|ยกเว้น|แทนที่จะ|ต่างจาก)",
    re.IGNORECASE,
)


def _canonical_year(value: str) -> str:
    """Normalize 4-digit Thai Buddhist Era years (2400-2699) to CE."""
    text = str(value or "").strip()
    if len(text) == 4 and text.isdigit():
        year = int(text)
        if 2400 <= year <= 2699:
            return str(year - 543)
    return text


def _filename_stem_period_values(stem: str) -> list[tuple[str, str]]:
    """Extract period/edition tokens appearing anywhere inside a filename stem (excluding ISO date stamps)."""
    masked = _ISO_DATE_STAMP_RE.sub(" ", str(stem or ""))
    results: list[tuple[str, str]] = []
    for match in _PERIOD_TOKEN.finditer(_period_surface(masked)):
        results.extend(_period_values(match))
    return results


def _extract_embedded_period_values(text: str) -> tuple[tuple[str, str], ...]:
    """Extract trailing or embedded period qualifiers from a wrapped title text."""
    base_periods = list(split_title_period(text)[1])
    masked = _ISO_DATE_STAMP_RE.sub(" ", str(text or ""))
    for match in _PERIOD_TOKEN.finditer(_period_surface(masked)):
        for kv in _period_values(match):
            if kv not in base_periods:
                base_periods.append(kv)
    return tuple(base_periods)


def _period_scan_key(value: str) -> str:
    """Normalize text for period scanning while preserving digit-dot-digit identifiers."""
    normalized = _expand_thai_statutory_prefixes(value).casefold()
    normalized = normalized.translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    normalized = re.sub(r"(?<!\d)\.(?!\d)", " ", normalized)
    normalized = re.sub(r"[^0-9a-z\u0e00-\u0e7f.]+", " ", normalized)
    normalized = " ".join(normalized.split())
    return _THAI_SPACE_RE.sub("", normalized)


def _period_scan_with_clause_breaks(value: str) -> str:
    """Normalize text for period scanning while keeping clause-break sentinels."""
    normalized = _expand_thai_statutory_prefixes(value).casefold()
    normalized = normalized.translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    normalized = re.sub(r"(?<!\d)\.(?!\d)", " ", normalized)
    normalized = re.sub(r"[;:\n?!]+", " \ufff0 ", normalized)
    normalized = re.sub(r",+", " \ufff1 ", normalized)
    normalized = re.sub(r"[^0-9a-z\u0e00-\u0e7f.\ufff0\ufff1]+", " ", normalized)
    normalized = " ".join(normalized.split())
    return _THAI_SPACE_RE.sub("", normalized)


def _all_period_sets_for_title(query: str, base: str) -> list[tuple[tuple[str, str], ...]]:
    """Extract all alternative period sets contiguous to title mentions or acronyms in query."""
    broken_query = _period_scan_with_clause_breaks(query)
    base_key = _period_scan_key(base)
    if not base_key:
        return []
    base_pat = r"\s+".join(re.escape(tok) for tok in base_key.split())
    all_sets: list[tuple[tuple[str, str], ...]] = []
    for match_base in re.finditer(base_pat, broken_query):
        tail_raw = broken_query[match_base.end():].lstrip()
        if tail_raw.startswith(("\ufff0", "\ufff1")):
            tail_raw = ""
        elif "\ufff0" in tail_raw:
            tail_raw = tail_raw.split("\ufff0", 1)[0].strip()
        tail = _period_surface(tail_raw.replace("\ufff1", " "))
        tail_sets = _extract_period_sets(tail)

        head_raw = broken_query[:match_base.start()].rstrip()
        last_break = max(head_raw.rfind("\ufff0"), head_raw.rfind("\ufff1"))
        if last_break >= 0:
            head_raw = head_raw[last_break + 1:].strip()
        head = _period_surface(head_raw)
        end = len(head)
        head_qualifiers = []
        for match in reversed(list(_PERIOD_TOKEN.finditer(head))):
            if head[match.end():end].strip():
                break
            head_qualifiers.extend(reversed(_period_values(match)))
            end = match.start()
        head_set = tuple(reversed(head_qualifiers)) if head_qualifiers else ()
        if head_set and tail_sets:
            # When period qualifiers surround the title (e.g. year before, edition after),
            # both constraints must be satisfied conjunctively for the same document.
            for t_set in tail_sets:
                all_sets.append(tuple(dict.fromkeys(head_set + t_set)))
        elif tail_sets:
            all_sets.extend(tail_sets)
        elif head_set:
            all_sets.append(head_set)

    for acronym in _computed_title_acronyms(base):
        for m in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(acronym)}(?![A-Za-z0-9])", query, re.IGNORECASE):
            tail_raw = query[m.end():].lstrip()
            if tail_raw[:1] in ",;:?!\n":
                tail_raw = ""
            else:
                tail_raw = re.split(r"[;:\n?!]", tail_raw, maxsplit=1)[0]
            tail = _period_surface(tail_raw)
            tail_sets = _extract_period_sets(tail)
            head_raw = re.split(r"[,;:\n?!]", query[:m.start()].rstrip())[-1]
            head = _period_surface(head_raw.rstrip())
            end = len(head)
            head_qualifiers = []
            for match in reversed(list(_PERIOD_TOKEN.finditer(head))):
                if head[match.end():end].strip():
                    break
                head_qualifiers.extend(reversed(_period_values(match)))
                end = match.start()
            head_set = tuple(reversed(head_qualifiers)) if head_qualifiers else ()
            if head_set and tail_sets:
                for t_set in tail_sets:
                    all_sets.append(tuple(dict.fromkeys(head_set + t_set)))
            elif tail_sets:
                all_sets.extend(tail_sets)
            elif head_set:
                all_sets.append(head_set)

    return all_sets


def _period_for_title_mention(query: str, base: str) -> tuple[tuple[str, str], ...]:
    """Extract period qualifiers contiguous to a title mention or acronym in query."""
    sets = _all_period_sets_for_title(query, base)
    if not sets:
        return ()
    flat: list[tuple[str, str]] = []
    for s in sets:
        for item in s:
            if item not in flat:
                flat.append(item)
    return tuple(flat)


def _period_after_title(query: str, base: str) -> tuple[tuple[str, str], ...]:
    return _period_for_title_mention(query, base)


def document_edition_reference_in_query(
    query: str,
    documents: Sequence[Any],
    *,
    reference_text: str | None = None,
) -> tuple[str, tuple[tuple[str, str], ...]] | None:
    """Return (base_title, requested_qualifiers) if the query specifies an edition/period of an authorized document."""
    if reference_text:
        ref_base, req = split_title_period(reference_text)
        # Preserve the full composite identity while collecting qualifiers on
        # both sides of it and around its independently verified base title.
        parts = [*req, *_period_for_title_mention(query, ref_base)]
        paren_split = _split_parenthesized_reference(reference_text)
        if paren_split:
            outer_base, _inner = split_title_period(paren_split[0])[0], paren_split[1]
            if outer_base:
                parts.extend(_period_for_title_mention(query, outer_base))
        for document in documents:
            base = composite_document_title(query, document, reference_text)
            if base:
                parts.extend(_period_for_title_mention(query, base))
        if parts:
            return ref_base, tuple(dict.fromkeys(parts))

    for document in documents:
        surfaces = [*filename_identity_surfaces(str(getattr(document, "name", "")))]
        surfaces.extend(
            str(getattr(identity, "title", "") or "")
            for identity in active_title_identities(document)
        )
        for surface in surfaces:
            base, _ = split_title_period(surface)
            if not base or not _distinctive(base):
                continue
            if title_phrase_in_query(base, query):
                requested = _period_for_title_mention(query, base)
                if requested:
                    return base, requested
            for acronym in _computed_title_acronyms(base):
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(acronym)}(?![A-Za-z0-9])", query, re.IGNORECASE):
                    requested = _period_for_title_mention(query, base)
                    if requested:
                        return base, requested
    return None


def active_title_identities(document: Any) -> tuple[Any, ...]:
    """Return active, version-matched, non-furniture, non-preamble title identities for ``document``."""
    if document is None:
        return ()
    active_run_id = getattr(document, "active_ingestion_run_id", None)
    if not active_run_id:
        return ()
    return tuple(
        identity
        for identity in (getattr(document, "title_identities", ()) or ())
        if getattr(identity, "ingestion_run_id", None) == active_run_id
        and getattr(identity, "extractor_version", None) == TITLE_IDENTITY_VERSION
        and not is_page_furniture_title(str(getattr(identity, "title", "") or ""))
        and not is_title_preamble(str(getattr(identity, "title", "") or ""))
    )


def composite_document_title(query: str, document: Any, reference_text: str | None) -> str | None:
    """Bind one filename-observed acronym to an active, verified source title."""
    if not reference_text or not literal_reference_in_query(reference_text, query):
        return None
    reference_base, _ = split_title_period(reference_text)
    tokens = reference_base.split()
    if len(tokens) < 2:
        return None
    filename_surfaces = filename_identity_surfaces(str(getattr(document, 'name', '')))
    if not filename_surfaces:
        return None
    stem = filename_surfaces[-1]
    filename_tokens = set(re.split(r'[^a-z0-9]+', stem.casefold()))
    for token, title_part in ((tokens[0], ' '.join(tokens[1:])),
                              (tokens[-1], ' '.join(tokens[:-1]))):
        if (not _UPPER_ACRONYM_RE.fullmatch(token)
                or token in {'TH', 'EN', 'PDF', 'DOC', 'TXT'}
                or token.casefold() not in filename_tokens):
            continue
        # Match this token adjacent to this title in the raw query: an
        # uppercase occurrence elsewhere cannot validate a lowercase alias.
        title_pattern = r'\s+'.join(re.escape(word) for word in title_part.split())
        token_pattern = rf'(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])'
        title_pattern = rf'(?i:{title_pattern})'
        composite_pattern = (rf'{token_pattern}\s+{title_pattern}' if tokens[0] == token
                             else rf'{title_pattern}\s+{token_pattern}')
        if not re.search(composite_pattern, query):
            continue
        for identity in active_title_identities(document):
            title = str(getattr(identity, 'title', '') or '')
            base, _ = split_title_period(title)
            if (_distinctive(base) and title_phrase_in_query(base, query)
                    and normalize_title_identity(title_part) == normalize_title_identity(base)):
                return base
    return None


_PARENTHESIZED_REF_RE = re.compile(
    r"^\s*['\"“‘]?(?P<outer>.+?)['\"”’]?\s*\((?P<inner>[^()]+)\)\s*$"
)
_FILENAME_EXT_RE = re.compile(r"\.[a-z0-9]{1,12}$", re.IGNORECASE)


def _split_parenthesized_reference(reference_text: str | None) -> tuple[str, str] | None:
    if not reference_text:
        return None
    match = _PARENTHESIZED_REF_RE.fullmatch(str(reference_text).strip())
    if match is None:
        return None
    outer = match.group("outer").strip().strip("'\"“”‘’")
    inner = match.group("inner").strip()
    if not outer or not inner or not split_title_period(inner)[0]:
        return None
    return outer, inner


def _parenthesized_reference_matches_document(
    query: str,
    document: Any,
    documents: Sequence[Any],
    reference_text: str | None,
) -> str | None:
    """Resolve `Title (filename_or_subname)` strictly within one verified document."""
    split_ref = _split_parenthesized_reference(reference_text)
    if split_ref is None or not reference_text or not literal_reference_in_query(reference_text, query):
        return None
    outer, inner_clean = split_ref
    outer_base, _ = split_title_period(outer)
    if not outer_base:
        return None
    outer_key = normalize_title_identity(outer_base)
    file_surfaces = filename_identity_surfaces(str(getattr(document, "name", "")))
    active_titles = [
        str(getattr(identity, "title", "") or "")
        for identity in active_title_identities(document)
    ]

    if _FILENAME_EXT_RE.search(inner_clean):
        if not file_surfaces or normalize_title_identity(inner_clean) != normalize_title_identity(file_surfaces[0]):
            return None
        matching_self_title = next(
            (
                split_title_period(title)[0]
                for title in active_titles
                if normalize_title_identity(split_title_period(title)[0]) == outer_key
            ),
            None,
        )
        outer_matches_self = matching_self_title is not None or any(
            normalize_title_identity(split_title_period(surface)[0]) == outer_key
            for surface in file_surfaces
        )
        outer_matches_other = any(
            getattr(other, "id", None) != getattr(document, "id", None)
            and any(
                normalize_title_identity(split_title_period(surface)[0]) == outer_key
                for surface in (
                    *filename_identity_surfaces(str(getattr(other, "name", ""))),
                    *(str(getattr(i, "title", "") or "") for i in active_title_identities(other)),
                )
            )
            for other in documents
        )
        if outer_matches_other and not outer_matches_self:
            return None
        return matching_self_title or file_surfaces[0]

    matching_self_title = next(
        (
            split_title_period(title)[0]
            for title in active_titles
            if normalize_title_identity(split_title_period(title)[0]) == outer_key
        ),
        None,
    )
    if (not matching_self_title
            or not _distinctive(matching_self_title)
            or not title_phrase_in_query(matching_self_title, query)):
        return None

    inner_base, _ = split_title_period(inner_clean)
    inner_key = normalize_title_identity(inner_clean)
    inner_base_key = normalize_title_identity(inner_base)
    same_doc_surfaces = (*file_surfaces, *active_titles)
    inner_verified = any(
        normalize_title_identity(surface) in {inner_key, inner_base_key}
        or normalize_title_identity(split_title_period(surface)[0]) in {inner_key, inner_base_key}
        for surface in same_doc_surfaces
    ) or any(_reference_names_title(inner_clean, title) for title in active_titles)
    if not inner_verified:
        stem = file_surfaces[-1] if file_surfaces else ""
        filename_tokens = {tok for tok in re.split(r"[^a-z0-9\u0e00-\u0e7f]+", stem.casefold()) if tok}
        active_tokens = {
            tok for title in active_titles for tok in _presentation_phrase(title).split() if tok
        }
        doc_tokens = filename_tokens | active_tokens
        inner_tokens = [tok for tok in _presentation_phrase(inner_clean).split() if len(tok) >= 2]
        if inner_tokens and all(tok in doc_tokens for tok in inner_tokens):
            inner_verified = True
    return matching_self_title if inner_verified else None


def _normalize_apposition_text(value: str) -> str:
    text = normalize_thai_nfkc(normalize_known_ocr_artifacts(str(value or "")))
    text = text.translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")).casefold()
    return " ".join(text.split())


def _explicit_filename_reference_matches_document(
    query: str,
    document: Any,
    documents: Sequence[Any],
    reference_text: str | None,
) -> tuple[str, tuple[tuple[str, str], ...]] | None:
    """Resolve explicit filenames wrapped with descriptive titles or adjacent in query."""
    if not reference_text or not literal_reference_in_query(reference_text, query):
        return None
    file_surfaces = filename_identity_surfaces(str(getattr(document, "name", "")))
    if not file_surfaces or not _FILENAME_EXT_RE.search(file_surfaces[0]):
        return None
    full_filename = file_surfaces[0]

    def _other_doc_matches_text(candidate_text: str) -> bool:
        cleaned = re.sub(r"\(\s*\)", " ", str(candidate_text or ""))
        cleaned = re.sub(r"[\"'“”‘’`]+", " ", cleaned)
        cleaned = " ".join(cleaned.strip(" \t:;-–—,.").split())
        if not cleaned:
            return False
        cand_base, _ = split_title_period(cleaned)
        cand_key = normalize_title_identity(cand_base)
        if not cand_key:
            return False

        def _doc_matches_key(doc_obj: Any) -> bool:
            surfaces = (
                *filename_identity_surfaces(str(getattr(doc_obj, "name", "") or "")),
                *(str(getattr(ident, "title", "") or "") for ident in active_title_identities(doc_obj)),
            )
            return any(
                (surf_base := split_title_period(surf)[0]) and normalize_title_identity(surf_base) == cand_key
                for surf in surfaces
            )

        if _doc_matches_key(document):
            return False
        return any(
            getattr(other, "id", None) != getattr(document, "id", None) and _doc_matches_key(other)
            for other in documents
        )

    norm_ref = _normalize_apposition_text(reference_text)
    norm_file = _normalize_apposition_text(full_filename)
    file_pattern = r"\s+".join(re.escape(part) for part in norm_file.split()) if norm_file else ""
    exact_file_match = (
        re.search(
            rf"(?<![a-z0-9\u0e00-\u0e7f._-])(?:{_THAI_TITLE_PREFIX}\s*)?{file_pattern}(?![a-z0-9\u0e00-\u0e7f])",
            norm_ref,
        )
        if file_pattern
        else None
    )
    if exact_file_match is not None and _phrase_in_query(full_filename, reference_text, require_distinctive=False):
        before_file = norm_ref[max(0, exact_file_match.start() - 40):exact_file_match.start()]
        if _NEGATION_EXCLUSION_RE.search(before_file):
            return None
        remainder = (norm_ref[:exact_file_match.start()] + " " + norm_ref[exact_file_match.end():]).strip()
        if _KNOWN_FILE_EXT_RE.search(remainder):
            return None
        if _other_doc_matches_text(remainder):
            return None
        cleaned_rem = re.sub(r"\(\s*\)", " ", remainder)
        cleaned_rem = re.sub(r"[\"'“”‘’`]+", " ", cleaned_rem)
        cleaned_rem = " ".join(cleaned_rem.strip(" \t:;-–—,.").split())
        extra_periods = _extract_embedded_period_values(cleaned_rem)
        return full_filename, extra_periods

    if (
        not _KNOWN_FILE_EXT_RE.search(norm_ref)
        and not _other_doc_matches_text(reference_text)
        and exact_file_match is None
        and _phrase_in_query(full_filename, query, require_distinctive=False)
    ):
        norm_query = _normalize_apposition_text(query)
        ref_clean = norm_ref.strip("'\"“”‘’` ")
        if not ref_clean or not file_pattern:
            return None
        ref_pat = r"\s+".join(re.escape(part) for part in ref_clean.split())
        apposition_patterns = (
            rf"{ref_pat}\s*['\"”’`]?\s*\(\s*(?:(?:in\s+)?(?:the\s+)?(?:file(?:name)?|document|pdf|ไฟล์|เอกสาร)\s*[:：]?\s*)?['\"“‘`]?\s*{file_pattern}\s*['\"”’`]?\s*\)",
            rf"{file_pattern}\s*['\"”’`]?\s*\(\s*['\"“‘`]?\s*{ref_pat}\s*['\"”’`]?\s*\)",
        )
        for pat in apposition_patterns:
            app_match = re.search(pat, norm_query)
            if app_match is None:
                continue
            lead_window = norm_query[max(0, app_match.start() - 30):app_match.start()]
            if _NEGATION_EXCLUSION_RE.search(app_match.group(0)) or _NEGATION_EXCLUSION_RE.search(lead_window):
                return None
            return full_filename, _extract_embedded_period_values(reference_text)
    return None


def matching_document_ids(query: str, documents: Sequence[Any], *, reference_text: str | None = None) -> tuple[str, ...]:
    """Return every document with an exact normalized identity in ``query``."""

    matches: list[str] = []
    for document in documents:
        file_surfaces = filename_identity_surfaces(str(getattr(document, "name", "")))
        surfaces = [*file_surfaces]
        surfaces.extend(
            str(getattr(identity, "title", "") or "")
            for identity in active_title_identities(document)
        )
        composite_base = composite_document_title(query, document, reference_text)
        paren_base = _parenthesized_reference_matches_document(
            query, document, documents, reference_text,
        )
        wrapped_file_result = _explicit_filename_reference_matches_document(
            query, document, documents, reference_text,
        )
        wrapped_file_base = wrapped_file_result[0] if wrapped_file_result else None
        wrapped_extra_periods = wrapped_file_result[1] if wrapped_file_result else ()
        observed: dict[str, set[str]] = {}
        for surface in surfaces:
            for key, value in split_title_period(surface)[1]:
                observed.setdefault(key, set()).add(value)
        if file_surfaces:
            for key, value in _filename_stem_period_values(file_surfaces[-1]):
                observed.setdefault(key, set()).add(value)
        for surface in surfaces:
            base, _ = split_title_period(surface)
            reference_base, requested = split_title_period(reference_text) if reference_text else (base, ())
            wrapped_match = bool(
                wrapped_file_base and normalize_title_identity(base) == normalize_title_identity(wrapped_file_base)
            )
            if not base or (
                normalize_title_identity(base) != normalize_title_identity(reference_base)
                and not _reference_names_title(reference_base, base)
                and not (composite_base and normalize_title_identity(base) == normalize_title_identity(composite_base))
                and not (paren_base and normalize_title_identity(base) == normalize_title_identity(paren_base))
                and not wrapped_match
            ):
                continue
            # An unsegmented Thai suffix can adjoin the base title. The full
            # typed reference supplies the boundary, never an arbitrary suffix.
            full_period_reference = bool(reference_text and requested and _distinctive(base)
                and literal_reference_in_query(reference_text, query))
            if not title_phrase_in_query(base, query) and not full_period_reference:
                continue
            if reference_text and not literal_reference_in_query(reference_text, query):
                continue

            def _period_match(k: str, v: str) -> bool:
                obs_set = observed.get(k, set())
                if k == 'year':
                    canon_obs = {_canonical_year(obs) for obs in obs_set}
                    canon_v = _canonical_year(v)
                    if canon_obs == {canon_v}:
                        return True
                    if len(v) == 2 and len(canon_obs) == 1 and any(obs.endswith(v) for obs in (obs_set | canon_obs)):
                        return True
                    return False
                if obs_set == {v}:
                    return True
                return False

            req_sets = _all_period_sets_for_title(query, base)
            if reference_text:
                ref_base, ref_req = split_title_period(reference_text)
                reference_sets = _all_period_sets_for_title(query, ref_base)
                # Both surfaces describe the same identity: qualifiers around
                # either surface are conjunctive, alternatives remain separate.
                if reference_sets:
                    req_sets = [tuple(dict.fromkeys(left + right))
                                for left in (req_sets or [()]) for right in reference_sets]
                if ref_req:
                    req_sets = [tuple(dict.fromkeys(group + ref_req))
                                for group in (req_sets or [()])]
                if wrapped_match and wrapped_extra_periods:
                    req_sets = [tuple(dict.fromkeys(group + wrapped_extra_periods))
                                for group in (req_sets or [()])]

            combined_requested = tuple(dict.fromkeys((*requested, *(wrapped_extra_periods if wrapped_match else ()))))
            if req_sets:
                if any(all(_period_match(key, value) for key, value in p_set) for p_set in req_sets):
                    matches.append(str(document.id))
                    break
            else:
                if combined_requested:
                    if all(_period_match(key, value) for key, value in combined_requested):
                        matches.append(str(document.id))
                        break
                else:
                    matches.append(str(document.id))
                    break
    return tuple(dict.fromkeys(matches))


_ANCHOR_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "this", "that", "these", "those",
    "into", "about", "what", "which", "who", "when", "where", "how",
    "of", "in", "on", "at", "to", "by", "is", "as", "be", "or", "an",
    "are", "was", "were", "it", "its", "no", "not", "all", "any",
    "may", "per", "via", "can", "has", "had", "have", "been", "will",
    "document", "documents", "file", "files", "report", "reports",
    "manual", "manuals", "guide", "guides", "summary", "overview",
    "edition", "version", "section", "sections", "page", "pages",
    "table", "tables", "appendix",
    "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "csv", "txt",
    "ltd", "inc", "corp", "llc",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "เอกสาร", "รายงาน", "คู่มือ", "ไฟล์", "สรุป", "ภาพรวม", "ประจำปี", "ฉบับ", "เรื่อง",
    "สำหรับ", "เพื่อ", "ของ", "โดย", "จาก", "ใน", "ที่", "และ", "หรือ", "กับ", "แห่ง",
    "ว่าด้วย", "เกี่ยวกับ", "นี้", "นั้น", "คือ", "ส่วน", "หมวด", "ตาราง", "หน้า",
    "พ.ศ.", "พ.ศ", "ค.ศ.", "ค.ศ", "ร.ศ.", "จ.ศ.", "ม.ศ.",
    "บจก.", "บมจ.", "หจก.", "หสม.", "ฯลฯ",
    "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
    "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.",
})
_STRONG_ANCHOR_CUE_KINDS = frozenset({"thai_abbr", "latin_acr", "thai_phrase", "latin_phrase"})
_THAI_ANCHOR_PREFIX_RE = re.compile(
    r"(?:สำหรับ|เพื่อ(?!น)|ว่าด้วย|เกี่ยวกับ|ประจำปี|เรื่อง)",
)
_THAI_FOLDED_PREFIX_RE = re.compile(
    r"(?:สาหรับ|เพื่อ(?!น)|ว่าด้วย|เกี่ยวกับ|ประจาปี|เรื่อง)",
)
_THAI_ORG_ABBREV_RE = re.compile(
    r"(?:^|(?<=[^\u0e01-\u0e2e\u0e30-\u0e4c])|(?<=ของ)|(?<=โดย)|(?<=จาก)|(?<=ใน)|(?<=กับ)|(?<=และ)|(?<=เพื่อ)|(?<=สำหรับ)|(?<=แห่ง))"
    r"((?:[\u0e01-\u0e2e]{2,6}\.(?:[\u0e01-\u0e2e]{1,3}\.)?|(?:[\u0e01-\u0e2e]\.){2,5}))(?![\u0e01-\u0e2e])"
)
_LATIN_UPPER_ACRONYM_RE = re.compile(r"\b([A-Z][A-Z0-9-]{1,9})\b")
_ANCHOR_TOKEN_SPLIT_RE = re.compile(r"[\s()\[\]{}<>:;,\"'“”‘’/|]+")
_THAI_DIGITS_MAP = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def _anchor_norm(value: str) -> str:
    text = normalize_thai_nfkc(normalize_known_ocr_artifacts(value or ""))
    text = text.translate(_THAI_DIGITS_MAP)
    text = re.sub(r"\u0e4d\s*\u0e32", "\u0e33", text)
    return " ".join(text.split())


def _fold_sara_am(value: str) -> str:
    return value.replace("\u0e33", "\u0e32")


def _is_thai_abbrev(cue: str) -> bool:
    return bool(re.fullmatch(r"(?:[\u0e01-\u0e2e]{2,6}\.(?:[\u0e01-\u0e2e]{1,3}\.)?|(?:[\u0e01-\u0e2e]\.){2,5})", cue))


def _is_thai_stop_phrase(value: str) -> bool:
    return value.casefold() in _ANCHOR_STOPWORDS


def _title_anchor_cues(title: str) -> set[tuple[str, str]]:
    """Return typed anchor cues `(kind, surface)` extracted from one verified title."""
    norm = _anchor_norm(title)
    if not norm:
        return set()
    cues: set[tuple[str, str]] = set()
    for m in _THAI_ORG_ABBREV_RE.finditer(norm):
        abbr = m.group(1)
        if abbr.casefold() not in _ANCHOR_STOPWORDS:
            cues.add(("thai_abbr", abbr))
    for m in _LATIN_UPPER_ACRONYM_RE.finditer(norm):
        acr = m.group(1)
        if acr.casefold() not in _ANCHOR_STOPWORDS:
            cues.add(("latin_acr", acr))
    latin_run: list[str] = []

    def _flush_latin_run() -> None:
        if len(latin_run) >= 2:
            for idx in range(len(latin_run) - 1):
                cues.add(("latin_phrase", f"{latin_run[idx]} {latin_run[idx + 1]}"))
        latin_run.clear()

    for segment in re.split(r"(\s+|[\s()\[\]{}<>:;,\"'“”‘’/|]+)", norm):
        if not segment:
            continue
        if segment.isspace():
            continue
        if _ANCHOR_TOKEN_SPLIT_RE.fullmatch(segment):
            _flush_latin_run()
            continue
        raw_stripped = segment.strip()
        tok = segment.strip(".-_")
        folded_tok = tok.casefold()
        if not tok or raw_stripped.casefold() in _ANCHOR_STOPWORDS or folded_tok in _ANCHOR_STOPWORDS:
            _flush_latin_run()
            continue
        if _is_thai_abbrev(raw_stripped):
            _flush_latin_run()
            cues.add(("thai_abbr", raw_stripped))
            continue
        if re.fullmatch(r"\d{4}", tok):
            _flush_latin_run()
            if 1900 <= int(tok) <= 2699:
                cues.add(("year", tok))
            continue
        if re.fullmatch(r"[A-Za-z0-9-]+", tok):
            if tok.isupper() and 2 <= len(tok) <= 10:
                _flush_latin_run()
            elif len(tok) >= 3 and not tok.isdigit():
                cues.add(("latin_word", folded_tok))
                latin_run.append(folded_tok)
            else:
                _flush_latin_run()
            continue
        _flush_latin_run()
        connector_matches = list(_THAI_FOLDED_PREFIX_RE.finditer(_fold_sara_am(tok)))
        if connector_matches:
            slices: list[str] = []
            pos = 0
            for m in connector_matches:
                slices.append(tok[pos : m.start()].strip())
                pos = m.end()
            slices.append(tok[pos:].strip())
            for part in slices:
                if not part or _is_thai_stop_phrase(part):
                    continue
                if re.fullmatch(r"[A-Za-z0-9-]+", part):
                    if part.isupper() and 2 <= len(part) <= 10:
                        cues.add(("latin_acr", part))
                    elif len(part) >= 3 and not part.isdigit():
                        cues.add(("latin_word", part.casefold()))
                    continue
                if len(part) >= 5 and re.search(r"[\u0e01-\u0e4e]", part):
                    cues.add(("thai_phrase", part))
        elif len(tok) >= 5 and re.search(r"[\u0e01-\u0e4e]", tok) and not _is_thai_stop_phrase(tok):
            cues.add(("thai_phrase", tok))
    _flush_latin_run()
    return cues


def _cue_matches_query(kind: str, cue: str, query_norm: str, query_casefold: str, query_folded: str) -> bool:
    if kind == "thai_abbr":
        stem = re.escape(cue[:-1])
        pat = (
            r"(?:^|(?<=[^\u0e01-\u0e2e\u0e30-\u0e4c])|(?<=ของ)|(?<=โดย)|(?<=จาก)|(?<=ใน)|(?<=กับ)|(?<=และ)|(?<=เพื่อ)|(?<=สำหรับ)|(?<=แห่ง))"
            + stem + r"\.?(?![\u0e01-\u0e2e])"
        )
        return bool(re.search(pat, query_norm))
    if kind == "latin_acr":
        if len(cue) <= 3:
            return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(cue)}(?![A-Za-z0-9])", query_norm))
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(cue.casefold())}(?![A-Za-z0-9])", query_casefold))
    if kind == "year":
        return bool(re.search(rf"(?<!\d){re.escape(cue)}(?!\d)", query_norm))
    if kind == "latin_phrase":
        pat = r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(w) for w in cue.split()) + r"(?![A-Za-z0-9])"
        return bool(re.search(pat, query_casefold))
    if kind == "latin_word":
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(cue)}(?![A-Za-z0-9])", query_casefold))
    cue_cf = cue.casefold()
    if cue_cf in query_casefold:
        return True
    if len(cue_cf) >= 6:
        folded = _fold_sara_am(cue_cf)
        return folded in query_folded
    return False


def anchored_deictic_document_ids(query: str, documents: Sequence[Any]) -> tuple[str, ...]:
    """Resolve one document when deictic phrasing co-occurs with >= 2 verified title-anchor cues."""
    exact = matching_document_ids(query, documents)
    if len(exact) == 1:
        return exact
    query_norm = _anchor_norm(query)
    if not query_norm:
        return ()
    query_casefold = query_norm.casefold()
    query_folded = _fold_sara_am(query_casefold)

    matched_by_doc: dict[str, set[tuple[str, str]]] = {}
    matched_surfaces_by_doc: dict[str, set[str]] = {}
    raw_surfaces_by_doc: dict[str, set[str]] = {}
    for document in documents:
        identities = active_title_identities(document)
        if not identities:
            matched_by_doc[str(document.id)] = set()
            matched_surfaces_by_doc[str(document.id)] = set()
            raw_surfaces_by_doc[str(document.id)] = set()
            continue
        all_cues: set[tuple[str, str]] = set()
        for identity in identities:
            title = getattr(identity, "title", None)
            if title:
                all_cues.update(_title_anchor_cues(str(title)))
        raw_hits = {
            (kind, cue.casefold())
            for kind, cue in all_cues
            if _cue_matches_query(kind, cue, query_norm, query_casefold, query_folded)
        }
        all_surfaces = {cue for _, cue in raw_hits}
        maximal_hits = {
            (kind, cue) for kind, cue in raw_hits
            if not any(cue != other and cue in other for other in all_surfaces)
        }
        matched_by_doc[str(document.id)] = maximal_hits
        matched_surfaces_by_doc[str(document.id)] = {cue for _, cue in maximal_hits}
        raw_surfaces_by_doc[str(document.id)] = all_surfaces

    candidates = [
        doc_id for doc_id, typed_cues in matched_by_doc.items()
        if len(matched_surfaces_by_doc[doc_id]) >= 2
        and any(kind in _STRONG_ANCHOR_CUE_KINDS for kind, _ in typed_cues)
        and all(
            other_raw < raw_surfaces_by_doc[doc_id]
            for other_id, other_raw in raw_surfaces_by_doc.items()
            if other_id != doc_id
        )
    ]
    return tuple(candidates) if len(candidates) == 1 else ()


_GENERIC_DOC_TYPE_TOKENS = frozenset({
    "เอกสาร", "รายงาน", "รายงานประจำปี", "คู่มือ", "ไฟล์", "สรุป", "ภาพรวม", "ประจำปี", "ประจำ", "ปี", "ฉบับ", "เรื่อง",
    "ว่าด้วย", "เกี่ยวกับ", "สำหรับ", "เพื่อ", "ของ", "โดย", "จาก", "ใน", "ที่", "และ",
    "หรือ", "กับ", "แห่ง", "นี้", "นั้น", "ร่าง", "แบบ", "พ.ศ.", "พ", "ศ", "การ", "ความ",
    "พระราชบัญญัติ", "พระราชกำหนด", "พระราชกฤษฎีกา", "ระเบียบ", "ข้อบังคับ",
    "ประกาศ", "คำสั่ง", "กฎกระทรวง", "มาตรฐาน", "แนวทาง", "นโยบาย", "หลักเกณฑ์",
    "document", "documents", "file", "files", "report", "reports", "manual", "guide",
    "guideline", "guidelines", "standard", "standards", "policy", "act", "regulation",
    "regulations", "directive", "order", "draft", "annual", "summary", "overview",
    "edition", "version", "form", "thai", "thailand",
})
_THAI_GENERIC_PARTS = tuple(sorted(
    {w for w in (_ANCHOR_STOPWORDS | _GENERIC_DOC_TYPE_TOKENS) if len(w) >= 2 and re.search(r"[\u0e00-\u0e7f]", w)},
    key=len,
    reverse=True,
))


def _is_generic_doc_term(cf: str) -> bool:
    if cf in _ANCHOR_STOPWORDS or cf in _GENERIC_DOC_TYPE_TOKENS:
        return True
    if not re.search(r"[\u0e00-\u0e7f]", cf):
        return False
    rem = cf
    while rem:
        matched_part = next((p for p in _THAI_GENERIC_PARTS if rem.startswith(p)), None)
        if matched_part is None:
            return False
        rem = rem[len(matched_part):]
    return True


def anchored_named_document_ids(
    query: str,
    documents: Sequence[Any],
    *,
    reference_text: str | None = None,
) -> tuple[str, ...]:
    """Resolve a shortened or preposition-variant named title strictly against one corpus document."""
    if not reference_text or not documents:
        return ()
    ref_clean = normalize_thai_nfkc(str(reference_text or "")).strip(" '\"“”‘’")
    if not ref_clean or _KNOWN_FILE_EXT_RE.search(ref_clean):
        return ()

    from app.utils.text_normalization import semantic_terms

    ref_base, base_periods = split_title_period(ref_clean)
    if not ref_base:
        return ()
    embedded_periods = _extract_embedded_period_values(ref_clean)
    explicit_periods = tuple(dict.fromkeys((*base_periods, *embedded_periods)))
    adjacent_sets = _all_period_sets_for_title(query, ref_base)
    if ref_clean != ref_base:
        for ps in _all_period_sets_for_title(query, ref_clean):
            if ps not in adjacent_sets:
                adjacent_sets.append(ps)
    req_sets: list[tuple[tuple[str, str], ...]] = []
    if adjacent_sets:
        for p_set in adjacent_sets:
            req_sets.append(tuple(dict.fromkeys((*p_set, *explicit_periods))))
    elif explicit_periods:
        req_sets.append(explicit_periods)

    ref_expanded = _expand_thai_statutory_prefixes(ref_base)
    ref_norm = _anchor_norm(ref_expanded)
    ref_thai_abbrs = {
        m.group(1)
        for m in _THAI_ORG_ABBREV_RE.finditer(ref_norm)
        if m.group(1).casefold() not in _ANCHOR_STOPWORDS
    }
    ref_latin_acrs = {
        m.group(1)
        for m in _LATIN_UPPER_ACRONYM_RE.finditer(ref_norm)
        if m.group(1).casefold() not in _ANCHOR_STOPWORDS
        and m.group(1) not in {"TH", "EN", "BE", "CE", "FY"}
    }
    acr_surface_keys = {
        re.sub(r"\.", "", a).casefold()
        for a in (*ref_thai_abbrs, *ref_latin_acrs)
    }

    period_year_nums = {
        _canonical_year(val) if key == "year" else val
        for p_set in (req_sets or [()])
        for key, val in p_set
    }
    period_raw_nums = {val for p_set in (req_sets or [()]) for _k, val in p_set}
    ref_base_digits = _period_surface(ref_base)
    ref_nums = {
        n
        for n in re.findall(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])", ref_base_digits)
        if n not in period_raw_nums and _canonical_year(n) not in period_year_nums
    }

    raw_ref_terms = semantic_terms(ref_expanded)
    ref_content_terms: set[str] = set()
    for term in raw_ref_terms:
        cf = term.casefold()
        if (
            _is_generic_doc_term(cf)
            or re.sub(r"\.", "", cf) in acr_surface_keys
        ):
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", cf):
            continue
        if cf.isascii():
            if len(cf) >= 3:
                ref_content_terms.add(cf)
        elif len(cf) >= 2:
            ref_content_terms.add(cf)

    distinctive = (
        len(ref_content_terms) >= 2
        or ((bool(ref_thai_abbrs) or bool(ref_latin_acrs)) and bool(ref_content_terms | ref_nums))
        or (len(ref_content_terms) == 1 and len(next(iter(ref_content_terms))) >= 8)
    )
    if not distinctive:
        return ()

    matched_doc_ids: list[str] = []
    for document in documents:
        file_surfaces = filename_identity_surfaces(str(getattr(document, "name", "") or ""))
        active_titles = [
            str(getattr(ident, "title", "") or "")
            for ident in active_title_identities(document)
            if str(getattr(ident, "title", "") or "").strip()
        ]
        surfaces = [*file_surfaces, *active_titles]
        if not surfaces:
            continue

        observed: dict[str, set[str]] = {}
        for surface in surfaces:
            for key, value in split_title_period(surface)[1]:
                observed.setdefault(key, set()).add(value)
        if file_surfaces:
            for key, value in _filename_stem_period_values(file_surfaces[-1]):
                observed.setdefault(key, set()).add(value)

        def _period_ok(k: str, v: str) -> bool:
            obs_set = observed.get(k, set())
            if k == "year":
                canon_obs = {_canonical_year(obs) for obs in obs_set}
                canon_v = _canonical_year(v)
                if canon_obs == {canon_v} or (len(canon_obs) > 1 and canon_v in canon_obs):
                    return True
                return len(v) == 2 and len(canon_obs) == 1 and any(obs.endswith(v) for obs in (obs_set | canon_obs))
            return obs_set == {v}

        if req_sets and not any(all(_period_ok(k, v) for k, v in p_set) for p_set in req_sets):
            continue

        expanded_surfaces = [_expand_thai_statutory_prefixes(s) for s in surfaces]
        doc_norm = _anchor_norm(" ".join(expanded_surfaces))
        doc_cf = doc_norm.casefold()
        doc_fold = _fold_sara_am(doc_cf)
        doc_spaceless = re.sub(r"\s+", "", doc_fold)
        doc_terms = {
            t.casefold()
            for surf in expanded_surfaces
            for t in semantic_terms(surf)
        }
        doc_acronyms_computed = {
            acr.casefold()
            for s in surfaces
            for acr in _computed_title_acronyms(s)
        }
        doc_nums = {
            n
            for s in surfaces
            for n in re.findall(
                r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])",
                _period_surface(s),
            )
        }

        if any(not _cue_matches_query("thai_abbr", abbr, doc_norm, doc_cf, doc_fold) for abbr in ref_thai_abbrs):
            continue
        if any(
            not _cue_matches_query("latin_acr", acr, doc_norm, doc_cf, doc_fold)
            and acr.casefold() not in doc_acronyms_computed
            for acr in ref_latin_acrs
        ):
            continue
        if any(n not in doc_nums for n in ref_nums):
            continue

        terms_ok = True
        for term in ref_content_terms:
            if term in doc_terms:
                continue
            if re.search(r"[\u0e00-\u0e7f]", term) and len(term) >= 3 and _fold_sara_am(term) in doc_spaceless:
                continue
            terms_ok = False
            break
        if not terms_ok:
            continue

        matched_doc_ids.append(str(document.id))

    unique = tuple(dict.fromkeys(matched_doc_ids))
    return unique if len(unique) == 1 else ()
