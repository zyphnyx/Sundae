"""Run-scoped, source-observed document title identity.

Titles are metadata candidates, not evidence about document contents.  The
matching contract is intentionally deterministic: presentation normalization
may remove case, punctuation and Thai inter-character spacing, but never uses
fuzzy similarity, aliases or score margins.
"""

from __future__ import annotations

import re
import unicodedata
import calendar
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, Iterable, Sequence

from app.utils.overview_evidence import _DOCUMENT_ARTIFACT_RE
from app.utils.text_normalization import normalize_known_ocr_artifacts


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
# ตาม/จาก/ใน express reference, source or location; เกี่ยวกับ/เรื่อง introduce
# a topic; ฉบับ introduces an edition/document. These are grammar, not aliases.
# The prefix itself must start at a separator so a suffix inside another word
# cannot grant identity (for example, ตาม inside ติดตาม).
_THAI_TITLE_PREFIX = r"(?:ตาม|จาก|ใน|เกี่ยวกับ|เรื่อง|ฉบับ|สรุป|ขอ|ดู|อ่าน|ค้นหา?|เปิด)"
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


def _presentation_phrase(value: str) -> str:
    normalized = unicodedata.normalize(
        "NFKC", normalize_known_ocr_artifacts(str(value or ""))
    ).casefold()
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
    right = r"(?![a-z0-9\u0e00-\u0e7f])" if _IDENTITY_CHARACTER_RE.search(wanted[-1:]) else ""
    if right:
        # A demonstrative edition classifier or period/edition qualifier can adjoin a full written title.
        right = rf'(?:{right}|(?=(?:ฉบับ(?:นี้|นั้น|ดังกล่าว)?|ปี|ประจำปี|พ\.?ศ\.?|ค\.?ศ\.?|ไตรมาส|เล่ม|รุ่น|\d{{4}})))'
    return re.search(f"{left}{escaped}{right}", available) is not None


_PERIOD_TOKEN = re.compile(
    unicodedata.normalize("NFKC",
        r'(?<![a-z0-9])(?:(?:q|quarter|ไตรมาส(?:\s*ที่)?)\s*(?P<quarter>[1-4])(?:\s*(?P<q_year>[12]\d{3}|\d{2}))?(?!\d)|'
        r'(?:(?:year|fy|(?:ประจำ)?(?:ปี)?งบประมาณ\s*(?:พ\.?\s*ศ\.?)?|(?:ประจำ)?ปี\s*(?:พ\.?\s*ศ\.?)?|พ\.?\s*ศ\.?)\s*)(?P<year_labeled>[12]\d{3}|\d{2})(?!\d)|'
        r'(?P<year_standalone>[12]\d{3})(?!\d|\.)|'
        r'(?P<label>edition|issue|volume|version|ver|v\.?|ฉบับ(?:ที่)?|รุ่น)\s*(?P<edition>\d+)(?!\d))'
    ),
    re.IGNORECASE,
)


def _period_surface(value: str) -> str:
    value = unicodedata.normalize('NFKC', value).translate(str.maketrans('๐๑๒๓๔๕๖๗๘๙', '0123456789'))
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


def _all_period_sets_for_title(query: str, base: str) -> list[tuple[tuple[str, str], ...]]:
    """Extract all alternative period sets contiguous to title mentions or acronyms in query."""
    query_key, base_key = normalize_title_identity(query), normalize_title_identity(base)
    all_sets: list[tuple[tuple[str, str], ...]] = []
    start = 0
    while True:
        pos = query_key.find(base_key, start)
        if pos < 0:
            break
        tail = _period_surface(query_key[pos + len(base_key):].lstrip())
        tail_sets = _extract_period_sets(tail)
        head = _period_surface(query_key[:pos].rstrip())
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
        start = pos + len(base_key)

    for acronym in _computed_title_acronyms(base):
        for m in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(acronym)}(?![A-Za-z0-9])", query, re.IGNORECASE):
            tail = _period_surface(query[m.end():].lstrip())
            tail_sets = _extract_period_sets(tail)
            head = _period_surface(query[:m.start()].rstrip())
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
            for identity in (getattr(document, "title_identities", ()) or ())
            if getattr(identity, "ingestion_run_id", None) == getattr(document, "active_ingestion_run_id", None)
            and getattr(document, "active_ingestion_run_id", None)
            and getattr(identity, "extractor_version", None) == TITLE_IDENTITY_VERSION
            and not is_page_furniture_title(str(getattr(identity, "title", "") or ""))
            and not is_title_preamble(str(getattr(identity, 'title', '') or ''))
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
        for identity in getattr(document, 'title_identities', ()) or ():
            title = str(getattr(identity, 'title', '') or '')
            if (not getattr(document, 'active_ingestion_run_id', None)
                    or identity.ingestion_run_id != document.active_ingestion_run_id
                    or identity.extractor_version != TITLE_IDENTITY_VERSION
                    or is_page_furniture_title(title) or is_title_preamble(title)):
                continue
            base, _ = split_title_period(title)
            if (_distinctive(base) and title_phrase_in_query(base, query)
                    and normalize_title_identity(title_part) == normalize_title_identity(base)):
                return base
    return None


def matching_document_ids(query: str, documents: Sequence[Any], *, reference_text: str | None = None) -> tuple[str, ...]:
    """Return every document with an exact normalized identity in ``query``."""

    matches: list[str] = []
    for document in documents:
        surfaces = [*filename_identity_surfaces(str(getattr(document, "name", "")))]
        surfaces.extend(
            str(getattr(identity, "title", "") or "")
            for identity in (getattr(document, "title_identities", ()) or ())
            if getattr(identity, "ingestion_run_id", None) == getattr(document, "active_ingestion_run_id", None)
            and getattr(document, "active_ingestion_run_id", None)
            and getattr(identity, "extractor_version", None) == TITLE_IDENTITY_VERSION
            and not is_page_furniture_title(str(getattr(identity, "title", "") or ""))
            and not is_title_preamble(str(getattr(identity, 'title', '') or ''))
        )
        composite_base = composite_document_title(query, document, reference_text)
        observed: dict[str, set[str]] = {}
        for surface in surfaces:
            for key, value in split_title_period(surface)[1]:
                observed.setdefault(key, set()).add(value)
        for surface in surfaces:
            base, _ = split_title_period(surface)
            reference_base, requested = split_title_period(reference_text) if reference_text else (base, ())
            if not base or (
                normalize_title_identity(base) != normalize_title_identity(reference_base)
                and not _reference_names_title(reference_base, base)
                and not (composite_base and normalize_title_identity(base) == normalize_title_identity(composite_base))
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
                if obs_set == {v}:
                    return True
                if k == 'year' and len(v) == 2 and any(obs.endswith(v) for obs in obs_set):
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

            if req_sets:
                if any(all(_period_match(key, value) for key, value in p_set) for p_set in req_sets):
                    matches.append(str(document.id))
                    break
            else:
                if requested:
                    if all(_period_match(key, value) for key, value in requested):
                        matches.append(str(document.id))
                        break
                else:
                    matches.append(str(document.id))
                    break
    return tuple(dict.fromkeys(matches))

