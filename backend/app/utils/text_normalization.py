"""Deterministic, meaning-preserving normalization for extracted text.

PDF layout extraction frequently inserts whitespace inside identifiers such as
``GE014`` (for example ``GE 01 4``).  Dense retrieval can sometimes recover
those passages, but lexical search and cross-encoder reranking lose the exact
identifier signal. It can also separate Thai vowels and marks from the base
consonant they belong to (for example ``จ ำกัด``). The helpers here repair only
unambiguous intra-token gaps; ordinary word boundaries remain untouched.
"""

from __future__ import annotations

from functools import lru_cache
import re
import unicodedata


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
    rf"(?<![A-Za-z0-9])(?P<prefix>[A-Za-z]{{2,10}})"
    rf"(?P<separator>[ \t\u00A0.\-_/\u2013\u2014]*)"
    rf"(?P<digits>{_SPACED_DIGIT_SEQUENCE})"
    rf"(?![A-Za-z0-9])"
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
# Structural recognition is intentionally line-oriented.  The previous
# whole-text pattern used a repeated ``[#>*-]+`` group inside another repeated
# group; a malformed marker-only line could force the backtracking engine to
# explore an exponential number of partitions before it proved that no code
# followed.  Marker consumption is now deterministic and the code grammar is
# matched only against one bounded line.
_ENTRY_CODE_RE = re.compile(
    r"(?P<code>(?:[A-Z]{2,10}\d{2,8}|[\u0E00-\u0E7F]{1,10}\.\d{2,8}))"
    r"(?=\s|\||$)"
)
MAX_IDENTIFIER_STRUCTURAL_LINE_LENGTH = 4096
_ENTRY_MARKER_CHARS = frozenset("#>*-|")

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
_KNOWN_TECHNICAL_TERMS = (
    "Sundae", "Source", "citation", "chunk_id",
    "Document", "Inference", "Interconnect",
)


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


_THAI_PDF_PUA_MAP = str.maketrans({
    "\uf700": "\u0e10",
    "\uf701": "\u0e34",
    "\uf702": "\u0e35",
    "\uf703": "\u0e36",
    "\uf704": "\u0e37",
    "\uf705": "\u0e48",
    "\uf706": "\u0e49",
    "\uf707": "\u0e4a",
    "\uf708": "\u0e4b",
    "\uf709": "\u0e4c",
    "\uf70a": "\u0e48",
    "\uf70b": "\u0e49",
    "\uf70c": "\u0e4a",
    "\uf70d": "\u0e4b",
    "\uf70e": "\u0e4c",
    "\uf70f": "\u0e0d",
    "\uf710": "\u0e31",
    "\uf711": "\u0e4d",
    "\uf712": "\u0e47",
    "\uf713": "\u0e48",
    "\uf714": "\u0e49",
    "\uf715": "\u0e4a",
    "\uf716": "\u0e4b",
    "\uf717": "\u0e4c",
    "\uf718": "\u0e38",
    "\uf719": "\u0e39",
    "\uf71a": "\u0e3a",
})


_THAI_SARA_AM_TONE_RE = re.compile(r"([\u0e48-\u0e4b])\u0e4d\u0e32|\u0e4d([\u0e48-\u0e4b])\u0e32")


def normalize_thai_pdf_pua(text: str) -> str:
    """Translate legacy Thai PDF Private Use Area glyphs (U+F700..U+F71A) to standard Unicode Thai."""
    return text.translate(_THAI_PDF_PUA_MAP) if text else text


def normalize_thai_sara_am(text: str) -> str:
    """Recombine decomposed Thai Sara Am sequences while preserving tone marks before U+0E33."""
    if not text or "\u0e4d" not in text:
        return text
    normalized = _THAI_SARA_AM_TONE_RE.sub(lambda m: (m.group(1) or m.group(2)) + "\u0e33", text)
    return normalized.replace("\u0e4d\u0e32", "\u0e33")


def normalize_thai_pua_and_sara_am(text: str) -> str:
    """Translate Thai PDF PUA glyphs and recombine decomposed Thai Sara Am sequences."""
    return normalize_thai_sara_am(normalize_thai_pdf_pua(text)) if text else text


_INVISIBLE_THAI_LAYOUT_RE = re.compile(r"[\u200b-\u200d\u2060\ufeff\u00ad]")
_THAI_SWAPPED_MARK_ORDER_RE = re.compile(r"([\u0e48-\u0e4c])([\u0e31\u0e34-\u0e3a])")


def normalize_thai_nfkc(text: str) -> str:
    """NFKC-normalize text while keeping canonical Thai sara-am, sara-ae, and mark order."""
    if not text:
        return ""
    normalized = normalize_thai_pdf_pua(text)
    normalized = unicodedata.normalize("NFKC", normalized)
    normalized = _INVISIBLE_THAI_LAYOUT_RE.sub("", normalized)
    normalized = normalized.replace("เเ", "แ")
    normalized = _THAI_SWAPPED_MARK_ORDER_RE.sub(r"\2\1", normalized)
    return normalize_thai_sara_am(normalized)


def normalize_known_ocr_artifacts(text: str) -> str:
    """Repair bounded OCR artifacts with unambiguous local evidence.

    Mixed Thai/Latin tokens are compared only with Sundae's small technical
    vocabulary and require at most two edits. Separate Thai repairs are
    limited to observed OCR omissions in structural phrases. This is not
    open-ended spell correction.
    """

    if not text:
        return text

    # Soft hyphens are layout hints, not lexical characters.  PDF text layers
    # may insert them inside identifiers (for example ``POL\u00adARCH\u00ad2026``),
    # so remove them before the bounded OCR/token checks below.  Ordinary
    # hyphens remain untouched and continue to carry identifier meaning.
    normalized = normalize_thai_pdf_pua(text).replace("\u00ad", "")
    normalized = re.sub(r"(?<=[\u0E00-\u0E7F])[\u0100-\u024F\ufffd]+", "", normalized)
    normalized = re.sub(r"([\u0E31\u0E34-\u0E3A\u0E47-\u0E4E])\1+", r"\1", normalized)

    normalized = normalize_thai_sara_am(normalized)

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
        normalized,
        flags=re.IGNORECASE,
    )
    normalized = _MIXED_SCRIPT_TOKEN_RE.sub(replace_mixed_token, normalized)
    return (
        normalized
        .replace("ทีระบุวันที", "ที่ระบุวันที่")
        .replace("เงือนไข", "เงื่อนไข")
        .replace("โรความดัน", "โรคความดัน")
        .replace("ไม่มีมี", "ไม่มี")
    )


def normalize_display_surface(text: str) -> str:
    """Return a conservative user-visible surface for source-backed text.

    Matching normalization removes soft hyphens, but rendering must preserve
    a soft hyphen inside an identifier or date as a visible token boundary.
    Keeping this helper separate prevents raw, matching, and display surfaces
    from being conflated.
    """

    value = str(text or "")
    value = re.sub(r"(?<=\w)\u00ad(?=\w)", "-", value)
    value = value.replace("\u00ad", "")
    value = value.replace("\u2011", "-")
    return normalize_known_ocr_artifacts(value)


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


_SEMANTIC_PROTECTED_TERM_RE = re.compile(
    r"(?<![0-9A-Za-z\u0E00-\u0E7F])(?:"
    r"[A-Za-z]{2,10}\d{2,8}|"
    r"[A-Za-z][A-Za-z0-9]*(?:[-_/][0-9A-Za-z\u0E00-\u0E7F]+)+|"
    r"[\u0E00-\u0E7F]{1,10}\.\d{2,8}|"
    r"[0-9\u0E50-\u0E59]+(?:[.,][0-9\u0E50-\u0E59]+)?"
    r")(?![0-9A-Za-z\u0E00-\u0E7F])|"
    r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])"
)
_SEMANTIC_TERM_RE = re.compile(
    r"[0-9a-z\u0e00-\u0e7f]+(?:[-_/.][0-9a-z\u0e00-\u0e7f]+)*",
    re.IGNORECASE,
)


_SEMANTIC_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_SEMANTIC_THOUSANDS_SEPARATOR_RE = re.compile(r"(?<![\d,.])\d{1,3}(?:,\d{3})+(?![\d,])")


@lru_cache(maxsize=2048)
def semantic_terms(text: str) -> tuple[str, ...]:
    """Return stable Thai-aware matching terms without erasing semantics.

    PyThaiNLP is imported lazily so this helper does not add server start-up
    cost. Code-like Latin/mixed identifiers and numeric values are segmented
    before ``newmm`` runs; this keeps ``ZX-42`` distinct from ``ZX-420`` and
    preserves the number next to its unit. Negation and condition words are
    intentionally returned like every other lexical term—callers may filter
    only their own non-semantic function words.
    """

    normalized = normalize_identifier_spacing(
        normalize_known_ocr_artifacts(unicodedata.normalize("NFC", str(text or "")))
    ).casefold()
    # Thai documents often print Thai digits while users type Arabic digits.
    # Compare numeric values, not numeral scripts or thousands separators.
    normalized = _SEMANTIC_THOUSANDS_SEPARATOR_RE.sub(
        lambda match: match.group().replace(",", ""), normalized.translate(_SEMANTIC_THAI_DIGITS)
    )
    if not normalized:
        return ()

    def tokenize_unprotected(value: str) -> tuple[str, ...]:
        if not value:
            return ()
        try:
            from pythainlp.tokenize import word_tokenize

            raw_tokens = word_tokenize(
                value,
                engine="newmm",
                keep_whitespace=False,
            )
        except ImportError as exc:
            raise RuntimeError("Thai evidence matching requires PyThaiNLP/newmm") from exc
        return tuple(
            match.group(0).casefold()
            for token in raw_tokens
            for match in _SEMANTIC_TERM_RE.finditer(token)
        )

    terms: list[str] = []
    cursor = 0
    for match in _SEMANTIC_PROTECTED_TERM_RE.finditer(normalized):
        terms.extend(tokenize_unprotected(normalized[cursor:match.start()]))
        terms.append(match.group(0).casefold())
        cursor = match.end()
    terms.extend(tokenize_unprotected(normalized[cursor:]))
    return tuple(term for term in terms if term)


def extract_normalized_identifiers(text: str) -> set[str]:
    """Return canonical Latin identifiers found in *text*.

    Extraction normalizes spacing first, so a query containing ``GE014`` and
    a parsed passage containing ``GE 01 4`` produce the same identifier set.
    """

    normalized = normalize_identifier_spacing(
        normalize_known_ocr_artifacts(text or "")
    )
    identifiers: set[str] = set()
    for match in _LATIN_IDENTIFIER_ALIAS_RE.finditer(normalized):
        surface_prefix = match.group("prefix")
        separator = match.group("separator")
        prefix = surface_prefix.upper()
        if prefix in _LOWERCASE_IDENTIFIER_STOPWORDS:
            continue
        # Lowercase prose followed by a number is not an identifier. Preserve
        # compact short code aliases (``ge014``) and explicitly punctuated
        # aliases (``Ge-014``), while lowercase prose followed by a number
        # remains ordinary language. Uppercase code prefixes
        # retain the existing OCR-spacing tolerance.
        punctuation_signal = bool(re.search(r"[.\-_/\u2013\u2014]", separator))
        compact_short_alias = len(surface_prefix) <= 3 and not separator
        if not (
            surface_prefix.isupper()
            or punctuation_signal
            or compact_short_alias
        ):
            continue
        identifiers.add(f"{prefix}{_compact_digits(match.group('digits'))}")

    for match in _CANONICAL_THAI_RE.finditer(normalized):
        # The era suffix in พ.ศ. / ค.ศ. is a calendar year, not a document
        # code. The code regex otherwise sees only "ศ.2568" and imposes a
        # fictitious identifier invariant on Thai legal questions.
        if (
            match.group("prefix") == "ศ"
            and normalized[max(0, match.start() - 2):match.start()] in {"พ.", "ค."}
        ):
            continue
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


def _entry_marker_end(line: str) -> int:
    """Return the end of a deterministic heading/table marker prefix."""

    index = 0
    line_length = len(line)
    while index < line_length:
        if line[index] in " \t":
            index += 1
            continue
        if line[index] == "|":
            index += 1
        elif line[index] in _ENTRY_MARKER_CHARS:
            while index < line_length and line[index] in "#>*-":
                index += 1
        else:
            break
        while index < line_length and line[index] in " \t":
            index += 1
    return index


def _iter_identifier_entries(text: str):
    """Yield ``(line_start, code)`` for safely recognized identifier lines."""

    offset = 0
    for line in text.split("\n"):
        if len(line) <= MAX_IDENTIFIER_STRUCTURAL_LINE_LENGTH:
            code_start = _entry_marker_end(line)
            match = _ENTRY_CODE_RE.match(line, code_start)
            if match is not None:
                yield offset, match.group("code")
        offset += len(line) + 1


def split_identifier_sections(text: str) -> list[str]:
    """Split a parser segment when a new identifier-led record begins.

    Thai and English course-code lines with the same numeric suffix are kept
    together (``ศท.014`` followed by ``GE014``), while a transition from
    ``GE013`` to ``ศท.014`` starts a new section.
    """

    normalized = normalize_extracted_text(text or "").strip()
    if not normalized:
        return []

    matches = list(_iter_identifier_entries(normalized))
    if len(matches) < 2:
        return [normalized]

    boundaries = [0]
    previous_code: str | None = None
    previous_suffix: str | None = None
    previous_position: int | None = None

    for match_index, (position, raw_code) in enumerate(matches):
        code = raw_code.upper()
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
    match = next(iter(_iter_identifier_entries(normalized)), None)
    if match is None or match[0] > 200:
        return None
    return match[1].upper()
