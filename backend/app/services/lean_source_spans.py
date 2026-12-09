"""Server-owned source spans for lean answer generation.

The catalog exposes half-open character offsets into each retrieved parent's
original text.  It does not claim page geometry or OCR coordinates that are not
present in that text.  Table rows stay atomic, and ordinary text is split at
blank paragraphs and recognized role headers.

Role ownership requires contiguous support wholly inside a block owned by the
requested role. Repeated wording is usable when every match has the same role.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Sequence


NormalizeText = Callable[[str], str]


# Generic grammatical endings, never document/property aliases. This detects
# obvious missing complements; it is not a general sentence-completeness proof.
_DANGLING_END = re.compile(
    r"(?:ที่ต้อง|ซึ่งต้อง|เพื่อ|โดยที่|ได้แก่|เช่น|อื่นที่|ทั้งที่|ส่วนที่|ผู้ที่|บุคคลที่|กรณีที่|และ|หรือ|รวมถึง|ตลอดจน|(?P<modifier>อย่าง)|"
    r"\b(?:must|should|can|will|including|for|to|of|with|and|or|such as|in order to|has\s+(?:a|an|two|three|four|five)))"
    r"[\s.!?…]*$", re.IGNORECASE,
)

# Bounded grammatical cues, not organization/title aliases. A subject/co-actor
# phrase without a predicate can continue across a physical source boundary.
_COACTOR = re.compile(r'ร่วมมือกับ|ร่วมกับ|โดยความร่วมมือของ|ภายใต้ความร่วมมือระหว่าง')
_CLAUSE_PREDICATES = frozenset({
    'ได้', 'จัดทำ', 'จัด', 'ทำ', 'กำหนด', 'พัฒนา', 'ออกแบบ', 'รวบรวม', 'ศึกษา',
    'บูรณาการ', 'เสนอ', 'ประกาศ', 'เป็น', 'มี', 'เพื่อ', 'ให้', 'จะ', 'ต้อง',
    'สามารถ', 'โดย', 'ดำเนิน', 'ตรวจ', 'ผลิต',
})


def _unfinished_coactor_clause(value: str) -> bool:
    tail = re.split(r'\n\s*\n', value)[-1].strip()
    if ('\n' in tail or '\r' in tail or len(tail) > 180
            or not re.fullmatch(r'[\w\u0e00-\u0e7f\s().&/,\-]+', tail)
            or tail.endswith(('.', '!', '?'))):
        return False
    marker = _COACTOR.search(tail)
    if marker is None:
        return False
    before, after = tail[:marker.start()].strip(), tail[marker.end():].strip()
    if not before or not after:
        return False
    # Do not mistake a completed verb-object clause followed by a co-actor for
    # a subject awaiting its predicate. Word boundaries avoid verbs inside names.
    if re.search(r'(?:^|\s)(?:' + '|'.join(sorted(_CLAUSE_PREDICATES)) + ')', before):
        return False
    from app.utils.text_normalization import semantic_terms
    # Parenthetical acronyms are names, not clause predicates. Tokenize Thai
    # rather than finding short verb strings inside arbitrary noun spellings.
    actor_terms = semantic_terms(re.sub(r'\([^()\r\n]*\)', '', after))
    return bool(actor_terms) and not _CLAUSE_PREDICATES.intersection(actor_terms)


_ENUMERATION_COUNT = re.compile(
    r"(?:(?:จำนวน|ทั้งหมด)\s*(?P<thai>[0-9๐-๙]+|สอง|สาม|สี่|ห้า)"
    r"\s*(?:เรื่อง|ข้อ|รายการ|ประการ|ด้าน|หมวด)\s*(?:ได้แก่|คือ)"
    r"|(?:\bthe\s+)?(?:following\s+)?(?P<english>\d+|two|three|four|five)"
    r"\s+(?:items|points|requirements|recommendations|steps|categories)"
    r"\s*(?::|namely\b|including\b|such as\b))\s*:?",
    re.IGNORECASE,
)
_ENUMERATION_ITEM = re.compile(r"(?:\(([0-9๐-๙]+)\)|(?:^|\s)([0-9๐-๙]+)[.)](?=\s))")


def has_incomplete_enumeration_tail(text: str) -> bool:
    """Acquisition hint only: an announced consecutive list stops before its count.

    This must not classify individual claims as syntactically incomplete.
    Missing ordinals suggest inspecting one adjacent source, not inventing items.
    """
    value = str(text or '')[-1600:]
    announcements = list(_ENUMERATION_COUNT.finditer(value))
    if not announcements:
        return False
    announcement = announcements[-1]
    number = (announcement.group('thai') or announcement.group('english')).lower()
    words = {'สอง': 2, 'สาม': 3, 'สี่': 4, 'ห้า': 5,
             'two': 2, 'three': 3, 'four': 4, 'five': 5}
    count = words[number] if number in words else int(number)
    ordinals = [int(m.group(1) or m.group(2))
                for m in _ENUMERATION_ITEM.finditer(value[announcement.end():])]
    return bool(count > 1 and ordinals and ordinals[-1] < count
                and ordinals == list(range(1, len(ordinals) + 1)))


def incomplete_fragment_reason(text: str) -> str | None:
    """Recognize an unfinished complement or unbalanced paired delimiter.

    Apostrophes inside words/possessives and inch marks are not opening quotes.
    Source units and claims share this conservative syntax check.
    """
    value = str(text or '').strip()
    closers = {'(': ')', '[': ']', '{': '}'}
    quotes = {'“': '”', '‘': '’', '"': '"', "'": "'"}
    stack: list[str] = []
    quote_end = None
    for index, char in enumerate(value):
        previous = value[index - 1] if index else ''
        following = value[index + 1:index + 2]
        if quote_end:
            if char == quote_end and not (char in {"'", '’'} and previous.isalnum() and following.isalnum()):
                quote_end = None
            continue
        if char in quotes:
            if char == "'" and previous.isalnum():
                continue
            if char == '"' and previous.isdigit():
                continue
            quote_end = quotes[char]
        elif char in closers:
            stack.append(closers[char])
        elif char in closers.values():
            # A bare closing marker can be list punctuation, such as a leading
            # ordinal. Only an opened pair establishes a balancing obligation.
            if stack and stack.pop() != char:
                return 'unbalanced_delimiter'
    if stack or quote_end:
        return 'unbalanced_delimiter'
    if re.search(r'[\u0e31\u0e47\u0e40-\u0e44]$', value):
        return 'incomplete_syllable'
    if _unfinished_coactor_clause(value):
        return 'dangling_complement'
    if re.search(r';\s*(?:or|and)[\s.!?…]*$', value, re.IGNORECASE):
        return None
    ending = _DANGLING_END.search(value)
    if ending and ending.group('modifier'):
        # Match a modifier token, not an arbitrary suffix of a complete noun
        # or pronoun. Use the shared Thai tokenizer, not word exceptions.
        from app.utils.text_normalization import semantic_terms
        terms = semantic_terms(value)
        if not terms or terms[-1] != ending.group('modifier'):
            return None
    return 'dangling_complement' if ending else None


_ROLE_LABELS: dict[str, frozenset[str]] = {
    "reviewer": frozenset(
        {
            "reviewer",
            "reviewed by",
            "ผู้ตรวจสอบ",
            "ผู้ทบทวน",
        }
    ),
    "approver": frozenset(
        {
            "approver",
            "approved by",
            "ผู้อนุมัติ",
        }
    ),
    "signatory": frozenset(
        {
            "signatory",
            "signer",
            "signed by",
            "ผู้ลงนาม",
        }
    ),
    "preparer": frozenset(
        {
            "preparer",
            "prepared by",
            "ผู้จัดทำ",
        }
    ),
    "requester": frozenset(
        {
            "requester",
            "requested by",
            "ผู้ขอ",
            "ผู้ร้องขอ",
        }
    ),
    "witness": frozenset(
        {
            "witness",
            "witnessed by",
            "พยาน",
        }
    ),
}
_ROLE_BY_LABEL = {
    label: role for role, labels in _ROLE_LABELS.items() for label in labels
}
_ROLE_HEADER = re.compile(r"^\s*(?P<label>[^:：\r\n]{1,64})\s*[:：]")
_TABLE_ROW = re.compile(
    r"\[Table row (?P<row_id>[^\]\r\n]+)\]"
    r"[\s\S]*?"
    r"\[/Table row (?P=row_id)\]",
    re.IGNORECASE,
)
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n|$)")
_ENUMERATED_ITEM = re.compile(r'^\s*(?:\(\d+\)|\([ก-ฮa-zA-Z]+\)|\d+(?:\.\d+)*[.)])\s+')
_THAI_STATUTORY_BODY_LEAD = re.compile(
    r'^\s*(?:มาตรา|ข้อ)\s+[0-9๐-๙]+(?:\.[0-9๐-๙]+)*\s+\S.{14,}$'
)
_EN_STATUTORY_BODY_LEAD = re.compile(
    r'^\s*(?:Article|Section|Clause)\s+\d+(?:\.\d+)*\s+\S',
    re.IGNORECASE,
)
_THAI_NEW_PARAGRAPH_OPENER = re.compile(
    r'^\s*(?:ให้|ห้าม|ในกรณีที่|กรณีที่|หลักเกณฑ์|ทั้งนี้|การ(?:ดำเนินการ|จัดทำ|ประกาศ)|ผู้ใด)'
)
_WRAPPED_PREPOSITIONAL_TAIL = re.compile(
    r'^\s*(?:ตาม(?:มาตรา|ข้อ|วรรค|อนุมาตรา|กฎหมาย|พระราชบัญญัติ|ระเบียบ|ประกาศ|ที่กำหนด)'
    r'|(?:under|pursuant\s+to|in\s+accordance\s+with)\s+(?:Article|Section|Clause|paragraph)\b)',
    re.IGNORECASE,
)
CAUSAL_CONNECTOR = re.compile(
    r'อันเนื่องจาก|เนื่องจาก|เพราะว่า|เพราะ|เหตุจาก|'
    r'\bbecause(?:\s+of)?\b|\bsince\b|\bdue\s+to\b', re.IGNORECASE,
)


def _without_glyph_noise_tail(text: str, start: int, end: int) -> int:
    """Bound a plain unit before a dense final-line glyph run, never repair text.

    Numeric lists, capital initials, formulas and whole-line symbol inventories
    are ambiguous rather than evidence of damaged prose; leave them untouched.
    """
    line_start = max(start, text.rfind('\n', start, end) + 1, text.rfind('\r', start, end) + 1)
    line = text[line_start:end]
    if re.search(r'[|=+*/<>\[\]]', line):
        return end
    tokens = list(re.finditer(r'\S+', line))
    tiny = lambda token: bool(re.fullmatch(
        r'[a-z\d\W]|[\u0e40-\u0e44]?[ก-ฮ][\u0e30-\u0e3a\u0e47-\u0e4e]*', token))
    run = []
    exceptions = 0
    for token in reversed(tokens):
        value = token.group()
        if not tiny(value):
            exceptions += 1
            if exceptions > 2 or len(value) > 10:
                break
        else:
            # Short corrupt tokens can separate several glyph clusters. Bound
            # each gap, not the total across an otherwise dense noise run.
            exceptions = 0
        run.append(token)
    fragments = [token for token in reversed(run) if tiny(token.group())]
    if len(fragments) < 4:
        return end
    tail_tokens = [token for token in run if token.start() >= fragments[0].start()]
    if len(fragments) < 0.6 * len(tail_tokens):
        return end
    # Require letters as well as punctuation/numbers, not a numeric series.
    if sum(any(char.isalpha() for char in token.group()) for token in fragments) < 2:
        return end
    cut = line_start + fragments[0].start()
    prefix = text[line_start:cut].rstrip(' .…')
    if not prefix or prefix.endswith(':'):
        return end
    # A connector in an earlier sentence cannot govern this damaged tail.
    lookback = max(line_start, cut - 40)
    connectors = [m for m in CAUSAL_CONNECTOR.finditer(text, lookback, cut)
                  if not re.search(r'[.!?;。]', text[m.end():cut])]
    if connectors:
        cut = connectors[-1].start()
    while cut > start and (text[cut - 1].isspace() or text[cut - 1] in '.…'):
        cut -= 1
    return cut if cut > start else end


def starts_new_plain_block(text: str) -> bool:
    """Recognize explicit structure that cannot continue a preceding clause."""
    from app.utils.document_structure import canonical_structural_heading

    line = next((line.strip() for line in text.splitlines() if line.strip()), '')
    return bool(_role_header(line) or _canonical_role(line) or _ENUMERATED_ITEM.match(line)
        or re.match(r'^(?:[-•*]\s+|#{1,6}\s+|\[/?(?:Table|Page)\b)', line, re.IGNORECASE)
        or re.fullmatch(r'[^:：\n]{1,80}[:：]', line)
        or canonical_structural_heading(line))


@dataclass(frozen=True, slots=True)
class _SourceBlock:
    start: int
    end: int
    role: str | None = None


def _normalized_label(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _canonical_role(value: str | None) -> str | None:
    label = _normalized_label(str(value or ""))
    if not label:
        return None
    if label in _ROLE_LABELS:
        return label
    return _ROLE_BY_LABEL.get(label)


def _role_header(line: str) -> str | None:
    match = _ROLE_HEADER.match(line)
    if match is None:
        return None
    return _canonical_role(match.group("label"))


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _plain_blocks(text: str, start: int, end: int) -> list[_SourceBlock]:
    """Keep hanging plain clauses contiguous; roles never cross blank lines."""

    blocks: list[_SourceBlock] = []
    block_start: int | None = None
    block_end = start
    block_role: str | None = None
    blank_pending = False

    def flush() -> None:
        nonlocal block_start, block_end, block_role
        if block_start is not None:
            trimmed = _trim_span(text, block_start, block_end)
            if trimmed is not None:
                left, right = trimmed
                if block_role is None:
                    right = _without_glyph_noise_tail(text, left, right)
                blocks.append(_SourceBlock(left, right, role=block_role))
        block_start = None
        block_end = start
        block_role = None

    segment = text[start:end]
    for line_match in _LINE.finditer(segment):
        if line_match.start() == line_match.end():
            continue
        line_start = start + line_match.start()
        line_end = start + line_match.end()
        line = line_match.group(0).rstrip("\r\n")
        if not line.strip():
            blank_pending = True
            continue

        if blank_pending and block_start is not None:
            current = text[block_start:block_end].strip()
            next_stripped = line.strip()
            no_terminal_punct = not re.search(r'[.!?。:：]$', current)
            single_line = len(current.splitlines()) == 1
            single_item_line = (
                single_line
                and bool(_ENUMERATED_ITEM.match(current))
                and not re.search(r'[.!?。]$', current)
            )
            single_statutory_lead = (
                single_line and no_terminal_punct and (
                    (bool(_THAI_STATUTORY_BODY_LEAD.match(current))
                     and not _THAI_NEW_PARAGRAPH_OPENER.match(next_stripped))
                    or (bool(_EN_STATUTORY_BODY_LEAD.match(current))
                        and bool(re.match(r'^[a-z,;]', next_stripped)))
                )
            )
            wrapped_statutory_tail = (
                no_terminal_punct
                and len(next_stripped) <= 80
                and not re.search(r'[.!?。]\s+\S', next_stripped)
                and bool(_WRAPPED_PREPOSITIONAL_TAIL.match(next_stripped))
            )
            wrapped_thai_clause_continuation = (
                no_terminal_punct
                and len(current) >= 45
                and bool(re.search(r'[\u0e00-\u0e7f]', current))
                and not re.match(r'^\s*(?:#{1,6}\s+|บทที่|หมวด|ส่วนที่|ภาคผนวก|ตารางที่|รูปที่)', current)
                and bool(re.match(
                    r'^(?:ซึ่ง|อัน(?:เป็น|เกิด|เนื่อง)|โดย(?:ที่|ไม่|การ|มี|ให้)|เพื่อ(?:ให้|การ|ประโยชน์)|'
                    r'รวมทั้ง|รวมถึง|ตลอดจน|เว้นแต่|อันเป็น|ที่เป็น|ที่จะ|ที่ได้|ที่อาจ|จนกว่า|กล่าวคือ|ได้แก่)',
                    next_stripped,
                ))
            )
            if not (block_role is None and not starts_new_plain_block(line)
                    and (single_item_line or single_statutory_lead or wrapped_statutory_tail
                         or wrapped_thai_clause_continuation
                         or incomplete_fragment_reason(current))):
                flush()
        blank_pending = False

        role = _role_header(line)
        if role is not None:
            flush()
            block_start = line_start
            block_role = role
        elif block_start is None:
            block_start = line_start
        block_end = line_end
    flush()
    return blocks


def _single_role(text: str) -> str | None:
    content = [line.strip() for line in text.splitlines() if line.strip()
               and not re.fullmatch(r"\[/?Table row [^\]]+\]", line.strip(), re.IGNORECASE)]
    if not content or _role_header(content[0]) is None:
        return None
    roles = {
        role
        for line in content
        if (role := _role_header(line)) is not None
    }
    return next(iter(roles)) if len(roles) == 1 else None


def _source_blocks(text: str) -> list[_SourceBlock]:
    """Return ordered, non-overlapping blocks with parent-local offsets."""

    blocks: list[_SourceBlock] = []
    cursor = 0
    for row in _TABLE_ROW.finditer(text):
        blocks.extend(_plain_blocks(text, cursor, row.start()))
        trimmed = _trim_span(text, row.start(), row.end())
        if trimmed is not None:
            row_start, row_end = trimmed
            blocks.append(
                _SourceBlock(
                    row_start,
                    row_end,
                    role=_single_role(text[row_start:row_end]),
                )
            )
        cursor = row.end()
    blocks.extend(_plain_blocks(text, cursor, len(text)))
    return blocks


def catalog_source_spans(parents: Sequence[Any]) -> list[dict[str, Any]]:
    """Catalog stable source blocks without duplicating parent text.

    ``start`` and ``end`` are half-open offsets into ``parents[source - 1].text``.
    The catalog deliberately omits a ``text`` field; callers resolve the exact
    substring from the server-owned parent.  IDs are deterministic for the
    ordered parents and their current text: ``s{source}.b{block}``.
    """

    catalog: list[dict[str, Any]] = []
    for source, parent in enumerate(parents, start=1):
        text = str(getattr(parent, "text", "") or "")
        for block_number, block in enumerate(_source_blocks(text), start=1):
            item: dict[str, Any] = {
                "span_id": f"s{source}.b{block_number}",
                "source": source,
                "start": block.start,
                "end": block.end,
            }
            if block.role is not None:
                item["role"] = block.role
            catalog.append(item)
    return catalog


def _default_normalize(value: str) -> str:
    """Normalize Unicode composition and whitespace, but no factual tokens."""

    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def quote_owned_by_role(
    quote: str,
    parent_text: str,
    requested_role: str | None,
    *,
    normalize: NormalizeText | None = None,
) -> bool:
    """Return whether every matching block belongs to one requested role.

    Supplying ``normalize`` lets the caller use its existing conservative quote
    normalizer without creating a dependency on ``lean_answer``.  Normalization
    is applied independently to every block, so it cannot join text across a
    paragraph, role boundary, or table row.
    """

    normalizer = normalize or _default_normalize
    normalized_quote = normalizer(str(quote or ""))
    if not normalized_quote:
        return False

    canonical_role = _canonical_role(requested_role)
    if requested_role is not None and canonical_role is None:
        return False

    matches: list[_SourceBlock] = []
    source = str(parent_text or "")
    for block in _source_blocks(source):
        normalized_block = normalizer(source[block.start : block.end])
        if normalized_quote in normalized_block:
            matches.append(block)

    if not matches or len({block.role for block in matches}) != 1:
        return False
    if canonical_role is None:
        return True
    return matches[0].role == canonical_role
