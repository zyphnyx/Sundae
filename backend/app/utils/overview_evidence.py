"""Conservative, extractive topic detection for whole-document overviews.

Overview answers must not treat an arbitrary chunk prefix as a heading.  This
module accepts only explicit structural markers or short, title-like source
lines and never truncates source text at an arbitrary character boundary.
"""

from __future__ import annotations

import re

from app.utils.document_structure import canonical_structural_heading


_THAI_DIGIT_TRANSLATION = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_MAX_TOPIC_CHARS = 180

_LEADING_DECORATION_RE = re.compile(
    r"^\s*(?:(?:#{1,6})\s*|[•·●▪◦]\s*|[-*]\s+)",
)
_MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
_TITLE_BULLET_RE = re.compile(r"^\s*[•·●▪◦]\s*\S")

_THAI_TOPIC_FIRST_RE = re.compile(
    r"^(?P<topic>.+?)\s+"
    r"(?P<kind>หมวด|บท|ส่วน)\s*ที่\s*"
    r"(?P<number>[0-9๐-๙]+)\s*$",
    re.IGNORECASE,
)
_IDENTIFIER_LED_RE = re.compile(
    r"^(?:[A-Z]{2,10}[\s._/\-–—]*\d{2,8}"
    r"|[\u0E00-\u0E7F]{1,10}\s*\.\s*\d{2,8})(?=\s|[:|\-–—]|$)",
)

_LIST_FRAGMENT_RE = re.compile(
    r"^(?:\(?\d+\)?[.)]?|[ก-ฮ][.)])\s+",
    re.IGNORECASE,
)
_CONNECTOR_START_RE = re.compile(
    r"^(?:หรือ|และ|โดย|ซึ่ง|ที่|เพื่อ|เมื่อ|หาก|ถ้า|ของ|รวมทั้ง|ตลอดจน|"
    r"ในกรณี(?:ที่)?|and\b|or\b|but\b|which\b|whereas\b)",
    re.IGNORECASE,
)
_CONNECTOR_END_RE = re.compile(
    r"(?:หรือ|และ|โดย|ของ|เพื่อ|ว่า|ได้แก่|เช่น|ต่อไปนี้|"
    r"and|or|by|of|to|including|such as)\s*$",
    re.IGNORECASE,
)
_DOCUMENT_ARTIFACT_RE = re.compile(
    r"(?:กรมพัฒนาธุรกิจ|กระทรวงพาณิชย|กระทรวงพาณิชย์|นายทะเบียน|"
    r"รับจดทะเบียน|จดทะเบียนเม(?:ื่|ื)?อ|หนังสือรับรอง|"
    r"^\s*ref\s*:|^\s*เลขที่\s*\d|^\s*หน้า\s*\d+\s*ของ|"
    r"\bpage\s+\d+\s+of\s+\d+\b|\bregistration\s+no\.?\b|"
    r"\bregistrar\b)",
    re.IGNORECASE,
)
_DATE_OR_COUNTER_RE = re.compile(
    r"^(?:มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|"
    r"สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)?\s*"
    r"(?:\d{1,4}(?:[./:-]\d{1,4})*\s*)+$",
    re.IGNORECASE,
)


def _clean_line(raw_line: str) -> str:
    cleaned = _LEADING_DECORATION_RE.sub("", raw_line or "", count=1)
    cleaned = re.sub(r"ทมวด[ \t]*ที่", "หมวดที่", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned.strip(" \t|#*•·●▪◦")


def _normalise_number(value: str) -> str:
    translated = value.translate(_THAI_DIGIT_TRANSLATION)
    try:
        return str(int(translated))
    except ValueError:
        return translated


def _is_safe_title(
    text: str, *, max_chars: int = _MAX_TOPIC_CHARS, explicit_heading: bool = False,
) -> bool:
    if not text or len(text) > max_chars:
        return False
    if not explicit_heading and len(text) < 8:
        return False
    if not any(character.isalpha() for character in text):
        return False
    if _LIST_FRAGMENT_RE.match(text):
        return False
    if _CONNECTOR_START_RE.match(text) or _CONNECTOR_END_RE.search(text):
        return False
    if _DOCUMENT_ARTIFACT_RE.search(text) or _DATE_OR_COUNTER_RE.fullmatch(text):
        return False
    if text.endswith((",", ";", ":", "-", "–", "—", "/", "(", "[")):
        return False
    return True


def _canonical_structural_heading(line: str) -> str | None:
    """Return a canonical heading through the shared structural parser."""

    shared = canonical_structural_heading(line)
    if shared is not None:
        if re.match(r"^(?:ข้อ|article)\s", shared, re.IGNORECASE):
            # Article rows are content units, not whole-document outline
            # containers. Callers that need them use the source-unit parser.
            return None
        # Keep the complete shared heading only when its title remains a safe
        # overview label. The marker itself is always useful and canonical.
        locators = shared.split(maxsplit=2)
        if len(locators) < 3 or _is_safe_title(locators[2]):
            return shared
        return " ".join(locators[:2])

    # Topic-first OCR layouts are useful for an overview but are not source
    # boundaries. Keep that presentation-only compatibility outside the
    # canonical index parser.
    match = _THAI_TOPIC_FIRST_RE.fullmatch(line)
    if match is not None:
        kind = match.group("kind")
        number = _normalise_number(match.group("number"))
        marker = f"{kind}ที่ {number}"
        topic = (match.group("topic") or "").strip(" \t:;,.-–—")
        if topic and _is_safe_title(topic):
            return f"{marker} {topic}"
        return marker

    return None


def overview_topic_key(topic: str) -> str:
    """Build a stable key that collapses repeated renderings of one heading."""

    marker = re.match(
        r"^(?P<kind>หมวด|บท|ส่วน)ที่\s*(?P<number>\d+)",
        topic,
        re.IGNORECASE,
    )
    if marker is not None:
        return f"th:{marker.group('kind').casefold()}:{marker.group('number')}"

    english_marker = re.match(
        r"^(?P<kind>chapter|section|part)\s+(?P<number>\d+)",
        topic,
        re.IGNORECASE,
    )
    if english_marker is not None:
        return (
            f"en:{english_marker.group('kind').casefold()}:"
            f"{english_marker.group('number')}"
        )
    return re.sub(r"[^0-9A-Za-z\u0E00-\u0E7F]+", "", topic).casefold()


def is_numbered_overview_topic(topic: str) -> bool:
    """Return whether *topic* is an explicit numbered section heading."""

    return overview_topic_key(topic).startswith(("th:", "en:"))


def _dedupe_prefer_richer(topics: list[str]) -> list[str]:
    order: list[str] = []
    by_key: dict[str, str] = {}
    for topic in topics:
        key = overview_topic_key(topic)
        if not key:
            continue
        if key not in by_key:
            order.append(key)
            by_key[key] = topic
        elif len(topic) > len(by_key[key]):
            by_key[key] = topic
    return [by_key[key] for key in order]


def extract_overview_topics(text: str) -> list[str]:
    """Extract reliable, source-verbatim overview topics from one context.

    Only explicit structural markers, Markdown headings, non-numeric title
    bullets, and identifier-led catalogue headings are accepted. Ordinary
    prose is deliberately not promoted to a heading: an empty list tells the
    caller to use grounded generation instead of manufacturing a fragment.
    """

    numbered_structural: list[str] = []
    title_like: list[str] = []
    for raw_line in (text or "").splitlines():
        line = _clean_line(raw_line)
        if not line:
            continue

        canonical = _canonical_structural_heading(line)
        if canonical is not None:
            numbered_structural.append(canonical)
            continue

        explicitly_title_like = bool(
            _MARKDOWN_HEADING_RE.match(raw_line)
            or _TITLE_BULLET_RE.match(raw_line)
            or _IDENTIFIER_LED_RE.match(line)
        )
        if explicitly_title_like and _is_safe_title(
            line, explicit_heading=bool(_MARKDOWN_HEADING_RE.match(raw_line)),
        ):
            title_like.append(line)

    # A numbered outline is stronger evidence than a title-shaped bullet from
    # the same OCR parent. Prefer it so noisy cover-page bullets cannot consume
    # the small deterministic-overview budget. Title/identifier headings remain
    # available for catalogues and documents that have no numbered structure.
    topics = numbered_structural or title_like
    return _dedupe_prefer_richer(topics)
