"""Deterministic, meaning-preserving normalization for extracted text.

PDF layout extraction frequently inserts whitespace inside identifiers such as
``GE014`` (for example ``GE 01 4``).  Dense retrieval can sometimes recover
those passages, but lexical search and cross-encoder reranking lose the exact
identifier signal. It can also separate Thai vowels and marks from the base
consonant they belong to (for example ``จ ำกัด``). The helpers here repair only
unambiguous intra-token gaps; ordinary word boundaries remain untouched.
"""

from __future__ import annotations

import re


_HORIZONTAL_SPACE = r"[ \t\u00A0]"
_SPACED_DIGIT_SEQUENCE = rf"\d(?:{_HORIZONTAL_SPACE}*\d){{1,7}}"

# Latin identifiers require at least two uppercase letters and two digits.
# Restricting the prefix to uppercase avoids rewriting ordinary prose such as
# "page 12" while still covering course/document codes (GE014, ENL 231, etc.).
_LATIN_IDENTIFIER_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<prefix>[A-Z]{{2,10}})"
    rf"{_HORIZONTAL_SPACE}*(?P<digits>{_SPACED_DIGIT_SEQUENCE})"
    rf"(?![A-Za-z0-9])"
)

# Thai course prefixes normally include a dot (for example ``ศท. 0 1 4``).
# Requiring the dot prevents unrelated Thai prose followed by a number from
# being rewritten.
_THAI_IDENTIFIER_RE = re.compile(
    rf"(?P<prefix>[\u0E00-\u0E7F]{{1,10}}){_HORIZONTAL_SPACE}*\."
    rf"{_HORIZONTAL_SPACE}*"
    rf"(?P<digits>{_SPACED_DIGIT_SEQUENCE})(?!\d)"
)

_LATIN_IDENTIFIER_ALIAS_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<prefix>[A-Z]{{2,10}})"
    rf"[{_HORIZONTAL_SPACE[1:-1]}.\-_/\u2013\u2014]*"
    rf"(?P<digits>{_SPACED_DIGIT_SEQUENCE})"
    rf"(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_CANONICAL_THAI_RE = re.compile(
    r"(?P<prefix>[\u0E00-\u0E7F]{1,10})\.(?P<digits>\d{2,8})(?!\d)"
)

_LOWERCASE_IDENTIFIER_STOPWORDS = {
    "FIGURE",
    "PAGE",
    "SECTION",
    "TABLE",
    "VERSION",
    "YEAR",
}

# Entry headings may be plain lines, Markdown headings/bullets, or table rows.
_ENTRY_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:(?:[#>*-]+|\|)\s*)*"
    r"(?P<code>(?:[A-Z]{2,10}\d{2,8}|[\u0E00-\u0E7F]{1,10}\.\d{2,8}))"
    r"(?=\s|\||$)"
)

# PDF text layers sometimes insert horizontal whitespace between glyphs that
# cannot form separate Thai words: a preposed vowel must be followed by its
# base consonant, and a dependent vowel/mark must attach to a preceding Thai
# glyph. Restricting the rule to those Unicode relationships avoids guessing
# whether two ordinary Thai consonants belong to one word.
_THAI_BASE = r"\u0E01-\u0E2E"
_THAI_PREPOSED_VOWEL = r"\u0E40-\u0E44"
_THAI_DEPENDENT_MARK = r"\u0E31\u0E33-\u0E3A\u0E47-\u0E4E"
_PREPOSED_VOWEL_GAP_RE = re.compile(
    rf"(?<=[{_THAI_PREPOSED_VOWEL}]){_HORIZONTAL_SPACE}+"
    rf"(?=[{_THAI_BASE}])"
)
_DEPENDENT_MARK_GAP_RE = re.compile(
    rf"(?<=[{_THAI_BASE}{_THAI_DEPENDENT_MARK}]){_HORIZONTAL_SPACE}+"
    rf"(?=[{_THAI_DEPENDENT_MARK}])"
)

_MIXED_SCRIPT_TOKEN_RE = re.compile(
    r"(?=[A-Za-z_\u0E00-\u0E7F]*[A-Za-z])"
    r"(?=[A-Za-z_\u0E00-\u0E7F]*[\u0E00-\u0E7F])"
    r"[A-Za-z_\u0E00-\u0E7F]+"
)
_KNOWN_TECHNICAL_TERMS = ("Sundae", "Source", "citation", "chunk_id")


def _bounded_edit_distance(left: str, right: str, *, limit: int) -> int:
    """Return edit distance up to *limit* without a heavyweight dependency."""

    if abs(len(left) - len(right)) > limit:
        return limit + 1
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1]
                    + (left_character != right_character),
                )
            )
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def normalize_known_ocr_artifacts(text: str) -> str:
    """Repair bounded OCR artifacts with unambiguous local evidence.

    Mixed Thai/Latin tokens are compared only with Sundae's small technical
    vocabulary and require at most two edits. A separate Thai repair is
    limited to the grammatical phrase observed when OCR drops both mai-ek
    marks from ``ที่ระบุวันที่``. This is not open-ended spell correction.
    """

    if not text:
        return text

    def replace_mixed_token(match: re.Match[str]) -> str:
        token = match.group(0)
        ranked = sorted(
            (
                _bounded_edit_distance(token.casefold(), term.casefold(), limit=2),
                term,
            )
            for term in _KNOWN_TECHNICAL_TERMS
        )
        best_distance, best_term = ranked[0]
        return best_term if best_distance <= 2 else token

    # OCR can concatenate a Latin field with the following Thai word. Repair
    # the bounded field prefix before the generic token matcher sees the whole
    # mixed-script run as one distant token.
    normalized = re.sub(
        r"ch[\u0E00-\u0E7F]{2}k_id",
        "chunk_id",
        text,
        flags=re.IGNORECASE,
    )
    normalized = _MIXED_SCRIPT_TOKEN_RE.sub(replace_mixed_token, normalized)
    return normalized.replace("ทีระบุวันที", "ที่ระบุวันที่")


def _compact_digits(value: str) -> str:
    return "".join(char for char in value if char.isdigit())


def normalize_identifier_spacing(text: str) -> str:
    """Collapse layout-introduced spacing inside code-like identifiers.

    Examples:
        ``GE 01 4`` -> ``GE014``
        ``ENL 2 31`` -> ``ENL231``
        ``ศท. 0 1 4`` -> ``ศท.014``
    """

    if not text:
        return text

    def replace_latin(match: re.Match[str]) -> str:
        return f"{match.group('prefix')}{_compact_digits(match.group('digits'))}"

    def replace_thai(match: re.Match[str]) -> str:
        return f"{match.group('prefix')}.{_compact_digits(match.group('digits'))}"

    normalized = _LATIN_IDENTIFIER_RE.sub(replace_latin, text)
    return _THAI_IDENTIFIER_RE.sub(replace_thai, normalized)


def normalize_thai_layout_spacing(text: str) -> str:
    """Repair only Unicode-unambiguous Thai glyph gaps from PDF extraction.

    This deliberately does not join consonant-to-consonant gaps or attempt
    dictionary-based spelling correction. It therefore fixes layout damage
    without inventing words that are not supported by the document.
    """

    if not text:
        return text

    normalized = _PREPOSED_VOWEL_GAP_RE.sub("", text)
    return _DEPENDENT_MARK_GAP_RE.sub("", normalized)


def normalize_extracted_text(text: str) -> str:
    """Apply all conservative normalization intended for stored PDF text."""

    return normalize_known_ocr_artifacts(
        normalize_identifier_spacing(normalize_thai_layout_spacing(text))
    )


def extract_normalized_identifiers(text: str) -> set[str]:
    """Return canonical Latin identifiers found in *text*.

    Extraction normalizes spacing first, so a query containing ``GE014`` and
    a parsed passage containing ``GE 01 4`` produce the same identifier set.
    """

    normalized = normalize_identifier_spacing(text or "")
    identifiers: set[str] = set()
    for match in _LATIN_IDENTIFIER_ALIAS_RE.finditer(normalized):
        prefix = match.group("prefix").upper()
        if prefix in _LOWERCASE_IDENTIFIER_STOPWORDS:
            continue
        identifiers.add(f"{prefix}{_compact_digits(match.group('digits'))}")

    for match in _CANONICAL_THAI_RE.finditer(normalized):
        identifiers.add(f"{match.group('prefix')}.{match.group('digits')}")
    return identifiers


def _numeric_suffix(code: str) -> str | None:
    match = re.search(r"(\d{2,8})$", code)
    return match.group(1) if match else None


def _code_family(code: str) -> str:
    return "thai" if any("\u0e00" <= char <= "\u0e7f" for char in code) else "latin"


def identifier_keys_share_record(left: str | None, right: str | None) -> bool:
    """Return whether two leading codes plausibly name one bilingual record."""

    if not left or not right:
        return False
    if left == right:
        return True
    left_suffix = _numeric_suffix(left)
    right_suffix = _numeric_suffix(right)
    return (
        left_suffix is not None
        and left_suffix == right_suffix
        and _code_family(left) != _code_family(right)
    )


def split_identifier_sections(text: str) -> list[str]:
    """Split a parser segment when a new identifier-led record begins.

    Thai and English course-code lines with the same numeric suffix are kept
    together (``ศท.014`` followed by ``GE014``), while a transition from
    ``GE013`` to ``ศท.014`` starts a new section.
    """

    normalized = normalize_extracted_text(text or "").strip()
    if not normalized:
        return []

    matches = list(_ENTRY_LINE_RE.finditer(normalized))
    if len(matches) < 2:
        return [normalized]

    boundaries = [0]
    previous_code: str | None = None
    previous_suffix: str | None = None
    previous_position: int | None = None

    for match_index, match in enumerate(matches):
        position = match.start()
        code = match.group("code").upper()
        suffix = _numeric_suffix(code)

        # A Thai/English pair for one course should remain one section.  Limit
        # the distance so a later mention of the same number can still create
        # a new record.
        same_entry_pair = (
            suffix is not None
            and suffix == previous_suffix
            and previous_code is not None
            and identifier_keys_share_record(code, previous_code)
            and previous_position is not None
            and position - previous_position <= 300
        )
        # Keep any contextual preamble with the first record. Only a later,
        # distinct identifier line starts a new section.
        if (
            match_index > 0
            and position > 0
            and not same_entry_pair
            and position not in boundaries
        ):
            boundaries.append(position)

        previous_code = code
        previous_suffix = suffix
        previous_position = position

    boundaries = sorted(set(boundaries))
    sections: list[str] = []
    for index, start in enumerate(boundaries):
        end = boundaries[index + 1] if index + 1 < len(boundaries) else len(normalized)
        section = normalized[start:end].strip()
        if section:
            sections.append(section)
    return sections or [normalized]


def leading_identifier_key(text: str) -> str | None:
    """Return the full normalized code of a segment's leading record, if any."""

    normalized = normalize_identifier_spacing(text or "")
    match = _ENTRY_LINE_RE.search(normalized)
    if match is None or match.start() > 200:
        return None
    return match.group("code").upper()
