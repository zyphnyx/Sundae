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
_THAI_TITLE_PREFIX = r"(?:ตาม|จาก|ใน|เกี่ยวกับ|เรื่อง|ฉบับ)"
_LAYOUT_MARKER_RE = re.compile(r"^\s*\[/?(?:table|row|column)(?:\s[^\]]*)?\]\s*$", re.IGNORECASE)
_TABLE_UNIT_RE = re.compile(r"^\s*\[(?:table|row)(?:\s[^\]]*)?\]", re.IGNORECASE)
_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+\S")
_PAGE_FURNITURE_CUE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:page(?=\s)|หน้า(?=\s))",
    re.IGNORECASE,
)
# Cover metadata syntax, not document-name aliases. Only explicitly labelled
# metadata, legal notice prefixes or a whole date line can release the opening
# title position. Ordinary prose still consumes it.
_TITLE_PREAMBLE_RE = re.compile(
    r'^(?:©|copyright\b|all rights reserved\b|สงวนลิขสิทธิ์|'
    r'(?:document (?:id|number|code)|publication date|published(?: on)?|issued(?: on)?|'
    r'date|revision|version|วันที่|รหัสเอกสาร)\s*[:：])', re.IGNORECASE,
)
_MONTHS = '|'.join(re.escape(name) for name in (*calendar.month_name[1:], *calendar.month_abbr[1:]))
_COVER_DATE_RE = re.compile(
    rf'(?:\d{{4}}(?:[-/.]\d{{1,2}}){{2}}|\d{{1,2}}(?:[-/.]\d{{1,2}})[-/.]\d{{4}}|'
    rf'(?:\d{{1,2}}\s+)?(?:{_MONTHS})(?:\s+\d{{1,2}},?)?\s+\d{{4}})', re.IGNORECASE,
)


def is_title_preamble(value: str) -> bool:
    line = re.sub(r'^\s*#{1,6}\s*', '', value).strip()
    return bool(_TITLE_PREAMBLE_RE.match(line) or _COVER_DATE_RE.fullmatch(line))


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
    if not 3 <= len(text) <= 180:
        return None
    if len(text.split()) > 24:
        return None
    if text.endswith((".", "?", "!", "。")):
        return None
    normalized = normalize_title_identity(text)
    if len(normalized.replace(" ", "")) < 3:
        return None
    return text


_STANDALONE_PAGE_COUNTER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:page|หน้า)\s+[0-9๐-๙ivxlcdm]+\s*$",
    re.IGNORECASE,
)


def is_page_furniture_title(value: str) -> bool:
    """Recognize page counters through the shared document-artifact rule."""

    text = " ".join(str(value or "").split())
    undecorated = re.sub(r"^#{1,6}\s*", "", text)
    return bool(
        _STANDALONE_PAGE_COUNTER_RE.match(text)
        or (
            _PAGE_FURNITURE_CUE_RE.match(text)
            and _DOCUMENT_ARTIFACT_RE.search(undecorated)
        )
    )


def source_title_lines(text: str) -> tuple[str, ...]:
    """Apply one opening-title filter to extraction and locator page recovery."""
    if _TABLE_UNIT_RE.match(text):
        return ()
    return tuple(line.strip() for line in text.splitlines()
        if line.strip() and not _LAYOUT_MARKER_RE.fullmatch(line)
        and not line.lstrip().startswith('|')
        and not is_page_furniture_title(line) and not is_title_preamble(line))


def extract_source_title_identities(
    segments: Iterable[Any],
) -> tuple[SourceTitleIdentity, ...]:
    """Capture bounded first-page title/heading candidates with provenance."""

    candidates: list[SourceTitleIdentity] = []
    seen: set[str] = set()
    first_page_segment_seen = False
    for segment in segments:
        if int(getattr(segment, "page_start", 0) or 0) != 1:
            continue
        block_ids = tuple(
            str(value)
            for value in (getattr(segment, "source_block_ids", ()) or ())
            if str(value)
        )
        text = str(getattr(segment, "text", "") or "")
        # Layout ownership denotes a table/column boundary, not a heading.
        # A generated table unit cannot supply a title or consume the opening
        # position. Column wrappers may surround a real printed title.
        if not block_ids:
            continue
        lines = source_title_lines(text)
        if not lines:
            continue
        opening = not first_page_segment_seen
        first_page_segment_seen = True
        for index, raw_line in enumerate(lines):
            # Only the first printed opening line is a title candidate. Later
            # lines need explicit heading syntax; rejecting opening prose must
            # not promote its next body line into an identity.
            if not (opening and index == 0) and not _HEADING_LINE_RE.match(raw_line):
                continue
            title = _candidate_line(raw_line)
            if title is None:
                continue
            normalized = normalize_title_identity(title)
            if normalized in seen:
                continue
            seen.add(normalized)
            order = len(candidates)
            candidates.append(
                SourceTitleIdentity(
                    title=title,
                    identity_kind="first_page_heading",
                    page_number=1,
                    source_block_ids=block_ids,
                    candidate_order=order,
                )
            )
            if len(candidates) >= MAX_TITLE_CANDIDATES:
                return tuple(candidates)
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
    if require_distinctive and _title_acronym_in_query(title, str(query or "")):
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
        left += rf"(?:{_THAI_TITLE_PREFIX})?"
    right = r"(?![a-z0-9\u0e00-\u0e7f])" if _IDENTITY_CHARACTER_RE.search(wanted[-1:]) else ""
    if right:
        # A demonstrative edition classifier can adjoin a full written title.
        # Only this grammatical suffix releases the lexical right boundary.
        right = rf'(?:{right}|(?=ฉบับ(?:นี้|นั้น|ดังกล่าว)))'
    return re.search(f"{left}{escaped}{right}", available) is not None


_PERIOD_TOKEN = re.compile(
    r'(?<![a-z0-9])(?:(?:q|quarter|ไตรมาส(?:\s*ที่)?)\s*(?P<quarter>[1-4])(?:\s*(?P<q_year>[12]\d{3}|\d{2}))?(?!\d)|'
    r'(?:(?:year|ปี|พ\.?\s*ศ\.?|fy)\s*)(?P<year_labeled>[12]\d{3}|\d{2})(?!\d)|'
    r'(?P<year_standalone>[12]\d{3})(?!\d)|'
    r'(?P<label>edition|issue|volume|ฉบับ(?:ที่)?|รุ่น)\s*(?P<edition>\d+)(?!\d))', re.IGNORECASE,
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
        kind = 'issue' if label == 'issue' else 'volume' if label == 'volume' else 'edition'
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


def _period_after_title(query: str, base: str) -> tuple[tuple[str, str], ...]:
    query_key, base_key = normalize_title_identity(query), normalize_title_identity(base)
    position = query_key.find(base_key)
    if position < 0:
        return ()
    tail = query_key[position + len(base_key):].lstrip()
    qualifiers = []
    while (match := _PERIOD_TOKEN.match(tail)) is not None:
        qualifiers.append(_period_value(match))
        tail = tail[match.end():].lstrip()
    return tuple(qualifiers)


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
            requested = requested or _period_after_title(query, base)
            def _period_match(k: str, v: str) -> bool:
                obs_set = observed.get(k, set())
                if obs_set == {v}:
                    return True
                if k == 'year' and len(v) == 2 and any(obs.endswith(v) for obs in obs_set):
                    return True
                return False

            if all(_period_match(key, value) for key, value in requested):
                matches.append(str(document.id))
                break
    return tuple(dict.fromkeys(matches))

