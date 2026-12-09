"""Deterministic quote and claim verification for the lean answer path.

The model proposes text and references. This module resolves those references
against unchanged server-owned source text, enforces numeric and identifier
boundaries, and prepares the smallest auditable draft for semantic review.
"""

from __future__ import annotations

import re
import unicodedata
from copy import deepcopy
from decimal import Decimal, localcontext
from typing import Annotated, Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from app.services.lean_source_spans import CAUSAL_CONNECTOR, catalog_source_spans, incomplete_fragment_reason, starts_new_plain_block, has_incomplete_enumeration_tail
from app.services.refusal_utils import (
    _THAI_INDEPENDENT_CLAUSE_STARTERS,
    _THAI_PRE_CLAUSE_CONTINUERS,
    has_evidence_absence_cue,
    has_explicit_negation,
    has_negative_proposition,
    is_bare_denial,
    is_pure_refusal,
    negative_proposition_fragments,
    scope_tail_is_query_owned,
)
from app.services.vector_search import RetrievedParentChunk
from app.utils.text_normalization import (
    _LATIN_IDENTIFIER_ALIAS_RE,
    _LOWERCASE_IDENTIFIER_STOPWORDS,
    _compact_digits,
    extract_normalized_identifiers,
    normalize_known_ocr_artifacts,
    normalize_thai_pdf_pua,
    normalize_thai_sara_am,
)


EVIDENCE_CAPACITY = 64
CLAIM_CAPACITY = 24


class LeanQuote(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: int = Field(ge=1)
    quote: str | None = Field(default=None, min_length=1, max_length=12_000)
    span_id: str | None = None
    _unit_citation: bool = PrivateAttr(default=False)


class CountDerivation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    operation: Literal["count"]
    items: list[Annotated[str, Field(min_length=1, max_length=2000)]] = Field(min_length=1, max_length=50)


class LeanClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=2000)
    evidence: list[Annotated[int, Field(ge=1, le=EVIDENCE_CAPACITY)]] = Field(min_length=1, max_length=EVIDENCE_CAPACITY)
    derivation: CountDerivation | None = None
    entities: list[Annotated[str, Field(min_length=1, max_length=160)]] = Field(default_factory=list, max_length=32)
    _auto_linked_evidence: set[int] = PrivateAttr(default_factory=set)
    _requires_semantic_review: bool = PrivateAttr(default=False)


def copy_claim_preserving_private(
    claim: LeanClaim,
    *,
    update: Mapping[str, Any] | None = None,
    extra_auto_linked: Sequence[int] | set[int] = (),
    requires_semantic_review: bool | None = None,
) -> LeanClaim:
    """Clone a LeanClaim with updates while preserving auto-linked evidence and review markers."""
    copied = claim.model_copy(update=dict(update) if update else None)
    copied._auto_linked_evidence = set(getattr(claim, "_auto_linked_evidence", ())) | set(extra_auto_linked)
    copied._requires_semantic_review = bool(getattr(claim, "_requires_semantic_review", False)) or bool(requires_semantic_review)
    return copied


class LeanDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    evidence: list[LeanQuote] = Field(default_factory=list, max_length=EVIDENCE_CAPACITY)
    claims: list[LeanClaim] = Field(max_length=CLAIM_CAPACITY)
    status: Literal["answered", "partial", "not_found"]
    missing_fields: list[str] = Field(max_length=CLAIM_CAPACITY)


class SupportReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    supported: list[bool] = Field(max_length=CLAIM_CAPACITY)
    # An absence never supplies a factual field. Only absence indices also
    # listed in auxiliary_claims describe wholly unrequested information.
    # The default supports historical in-process reviewers; live wire responses
    # must provide this list, including [] when every claim is substantive.
    absence_claims: list[Annotated[int, Field(ge=1, le=CLAIM_CAPACITY)]] = Field(default_factory=list, max_length=CLAIM_CAPACITY)
    # Historical in-process reviewers may still provide these conservative
    # vetoes. The model-facing schema excludes them; new reviews leave them None.
    query_satisfied: bool | None = None
    scope_complete: bool | None = None
    # Disposition describes the requested information, not the polarity of a
    # supported fact. The default keeps existing in-process reviewers compatible.
    status: Literal["answered", "partial", "not_found"] | None = None
    entities_complete: list[bool] | None = Field(default=None, max_length=CLAIM_CAPACITY)
    # Model-facing audit: enumerate concrete names, including names omitted by
    # the generator. The server checks each against the claim and evidence.
    entity_mentions: list[Annotated[list[Annotated[str, Field(min_length=1, max_length=160)]], Field(max_length=32)]] | None = Field(default=None, max_length=CLAIM_CAPACITY)
    # Orthogonal collection coverage, not claim support or field presence.
    # None denotes an older review that never assessed list completeness.
    collection_complete: bool | None = None
    items_supported: list[list[bool]] | None = Field(default=None, max_length=CLAIM_CAPACITY)
    # One-based claim references let the server recompute required-field
    # coverage after pruning without asking the reviewer a second time.
    field_support: dict[str, list[Annotated[int, Field(ge=1, le=CLAIM_CAPACITY)]]] | None = None
    # Optional per-ordinal mapping (e.g. {"1": [1], "2": [2]}) proving
    # distinct translated non-numeric items cover each source item.
    enumerated_item_support: dict[str, list[Annotated[int, Field(ge=1, le=CLAIM_CAPACITY)]]] | None = None
    # Explicit scope findings; these never rehabilitate a rejected fact.
    auxiliary_claims: list[Annotated[int, Field(ge=1, le=CLAIM_CAPACITY)]] = Field(default_factory=list, max_length=CLAIM_CAPACITY)
    auxiliary_drops: list[Annotated[int, Field(ge=1, le=CLAIM_CAPACITY)]] = Field(default_factory=list, max_length=CLAIM_CAPACITY)
    # Indices into excluded_claims, a separate address space from absence_claims.
    absence_drops: list[Annotated[int, Field(ge=1, le=CLAIM_CAPACITY)]] = Field(default_factory=list, max_length=CLAIM_CAPACITY)


def verify_field_support(
    *,
    field_support: dict[str, list[int]] | None,
    requested_fields: Sequence[Any],
    claims: Sequence[LeanClaim],
    evidence: Sequence[LeanQuote],
    parents: Sequence[Any] = (),
) -> dict[str, list[int]]:
    """Validate that field_support mappings refer to valid surviving claims.

    Semantic property distinction is governed by the field-support reviewer
    against answer_specification.requested_fields. The server validates structural
    integrity and claim-index bounds.
    """
    if not field_support:
        return {}
    verified: dict[str, list[int]] = {}
    field_keys = {getattr(f, "key", "") for f in requested_fields}

    for key, claim_indices in field_support.items():
        if key not in field_keys:
            continue
        valid_indices = [
            idx for idx in claim_indices
            if isinstance(idx, int) and 1 <= idx <= len(claims)
        ]
        verified[key] = valid_indices

    return verified


def normalize_span_payload(payload: dict, spans: Sequence[Mapping[str, Any]]) -> dict:
    """Convert direct model references to the unchanged internal quote protocol.

    Resolve only exact server catalog IDs. Never infer source ownership from an
    ID's spelling, broaden evidence, or alter a claim's factual content.
    Historical integer references pass through unchanged.
    """
    result = deepcopy(payload)
    if not isinstance(result.get('claims'), list):
        return result  # Preserve strict schema validation for malformed claims.
    catalog = {span['span_id']: span for span in spans}
    if len(catalog) != len(spans):
        raise ValueError('lean_invalid_reference_protocol')
    claims = result['claims']
    # Uniform single-address fallback is a protocol signal, not a factual
    # inference. Only catalog entries can rescue a misplaced address; explicit
    # varied links and legacy indices remain authoritative.
    singletons = [c.get('spans') for c in claims if isinstance(c, dict)]
    collapsed = bool(claims) and len(singletons) == len(claims) and all(
        isinstance(refs, list) and len(refs) == 1 and isinstance(refs[0], str)
        and refs[0] in catalog and refs == singletons[0] for refs in singletons)
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get('entities'), list):
            continue
        misplaced = [ref for ref in claim['entities'] if isinstance(ref, str) and ref in catalog]
        claim['entities'] = [ref for ref in claim['entities'] if not (isinstance(ref, str) and ref in catalog)]
        if misplaced and not claim.get('evidence') and (collapsed or not claim.get('spans')):
            claim['spans'] = list(dict.fromkeys(misplaced))
    original_evidence = result.get('evidence', [])
    has_direct = any(isinstance(c, dict) and ('spans' in c or
                     (isinstance(c.get('evidence'), list) and
                      any(isinstance(r, str) for r in c['evidence'])))
                     for c in result.get('claims', []))
    if has_direct:
        if not isinstance(original_evidence, list):
            raise ValueError('lean_invalid_reference_protocol')
        for claim in result.get('claims', []):
            if isinstance(claim, dict) and isinstance(claim.get('evidence'), list):
                if any(type(r) is int and not 1 <= r <= len(original_evidence)
                       for r in claim['evidence']):
                    raise ValueError('lean_invalid_reference_protocol')
    if isinstance(original_evidence, list) and len(original_evidence) > EVIDENCE_CAPACITY:
        # Deduplicate the legacy table only with an explicit index remap.
        # Never truncate facts or let appends rescue dangling original links.
        identities = {}
        compact = []
        remap = {}
        for index, item in enumerate(original_evidence, 1):
            quote = LeanQuote.model_validate(item)
            identity = (quote.source, quote.span_id, quote.quote)
            if identity not in identities:
                compact.append(item)
                identities[identity] = len(compact)
            remap[index] = identities[identity]
        if len(compact) > EVIDENCE_CAPACITY:
            raise ValueError('lean_evidence_limit')
        for claim in result['claims']:
            if not isinstance(claim, dict) or not isinstance(claim.get('evidence'), list):
                continue
            references = claim['evidence']
            if any(type(ref) is int and ref not in remap for ref in references):
                raise ValueError('lean_invalid_reference_protocol')
            claim['evidence'] = [remap[ref] if type(ref) is int else ref for ref in references]
        result['evidence'] = compact
    for claim in result.get('claims', []):
        if not isinstance(claim, dict):
            continue  # The strict draft validator handles malformed objects.
        references = claim.get('evidence', [])
        direct = 'spans' in claim
        string_refs = isinstance(references, list) and any(isinstance(ref, str) for ref in references)
        if not direct and not string_refs:
            if isinstance(references, list) and all(type(ref) is int for ref in references):
                claim['evidence'] = list(dict.fromkeys(references))
                if len(claim['evidence']) > EVIDENCE_CAPACITY:
                    raise ValueError('lean_evidence_limit')
            continue
        if direct:
            if references:
                raise ValueError('lean_invalid_reference_protocol')
            references = claim.pop('spans')
        if not isinstance(references, list) or any(type(ref) not in (str, int) for ref in references):
            raise ValueError('lean_invalid_reference_protocol')
        references = list(dict.fromkeys(references))
        if len(references) > EVIDENCE_CAPACITY:
            raise ValueError('lean_evidence_limit')
        evidence = result.setdefault('evidence', [])
        if not isinstance(evidence, list):
            raise ValueError('lean_invalid_reference_protocol')
        bound = []
        for ref in references:
            if not direct and type(ref) is int:
                bound.append(ref)
                continue
            if not isinstance(ref, str) or ref not in catalog:
                raise ValueError('lean_invalid_reference_protocol')
            source = catalog[ref]['source']
            index = next((i for i, item in enumerate(evidence, 1)
                          if isinstance(item, dict) and item.get('span_id') == ref
                          and item.get('source') == source and item.get('quote') is None), None)
            if index is None:
                if len(evidence) >= EVIDENCE_CAPACITY:
                    raise ValueError('lean_evidence_limit')
                evidence.append({'source': source, 'span_id': ref})
                index = len(evidence)
            bound.append(index)
        claim['evidence'] = list(dict.fromkeys(bound))
    return result


_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_NUMBER = re.compile(r"(?<![0-9])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?(?![0-9])")
_CITATION_WITH_SPACE = re.compile(r"\s*\[\d+\]")
_ZERO_WIDTH = re.compile(r"[​-‍⁠﻿]")

_QUOTE_AND_DASH = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "–": "-", "—": "-", "−": "-", "‐": "-",
})
_SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_DIGIT_TO_SUPERSCRIPT = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
_SCI_POWER_OF_TEN_RE = re.compile(
    r"(?<![0-9.])(?:10\s*(?:(?:\^|\*\*)\s*([+-]?\d{1,3})|([⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3}))|1[eE]([+-]?\d{1,3}))(?![0-9]|\.\d)"
)
_THOUSANDS_GROUP = re.compile(r"(?<![\d,.])\d{1,3}(?:,\d{3})+(?![\d,])")
_THAI_NUMBER_WORD = re.compile(
    r"(?:ศูนย์|หนึ่ง|เอ็ด|สอง|ยี่|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|ร้อย|พัน|หมื่น|แสน|ล้าน)+"
)
_ENGLISH_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "million": 1000000, "billion": 1000000000,
}
_TABLE_LOCATOR = re.compile(r"\[/?Table\b[^\]]*\]\s*", re.IGNORECASE)
_ELLIPSIS = re.compile(r"\s*(?:…|\.{3,})\s*")
_QUOTATION_REQUEST = re.compile(
    r"\b(?:verbatim|transcribe|word[- ]for[- ]word|exact\s+wording)\b"
    r"|(?<!\bprice\s)(?<!\bcost\s)(?<!\bvendor\s)(?<!\bsupplier\s)(?<!\bsales\s)"
    r"(?<!\bpurchase\s)(?<!\bprocurement\s)(?<!\binsurance\s)(?<!\brate\s)(?<!\bfee\s)"
    r"(?<!\bservice\s)(?<!\bbudget\s)(?<!\brepair\s)(?<!\bshipping\s)(?<!\bfreight\s)"
    r"(?<!\bfor\s)(?<!\brfq\s)(?<!\bcommercial\s)(?<!\bbid\s)(?<!\bcontractor\s)"
    r"\b(?:quote|quotation)s?\b"
    r"(?!\s+(?:validity|valid|period|number|no\.?|id|amount|price|total|form|request|comparison|approval|submission|process|document|template|expiry|expiration)\b)"
    r"|คัด(?:ข้อความ|ลอก)|ข้อความตามต้นฉบับ",
    re.IGNORECASE,
)
_COUNT_REQUEST = re.compile(
    r"\b(?:how\s+many|count|number\s+of)\b|กี่(?:คน|รายการ|อย่าง|ข้อ|แห่ง|ตัว|ชิ้น|ประเภท)|จำนวน(?:ทั้งหมด|รวม)",
    re.IGNORECASE,
)
_THAI_MONTHS_NAMES = (
    r"มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|"
    r"กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม|"
    r"ม\.ค\.|ก\.พ\.|มี\.ค\.|เม\.ย\.|พ\.ค\.|มิ\.ย\.|ก\.ค\.|ส\.ค\.|ก\.ย\.|ต\.ค\.|พ\.ย\.|ธ\.ค\."
)
_ENGLISH_MONTHS_NAMES = (
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_QUESTION_YEAR = re.compile(
    r"(?:ปี|พ\.?\s*ศ\.?|\byear\b|\bb\.\s*e\.|\bq[1-4]\s*/|"
    r"\bquarter\s*[1-4]\s*/|ไตรมาส\s*[1-4]\s*/|"
    r"(?:" + _THAI_MONTHS_NAMES + r"|" + _ENGLISH_MONTHS_NAMES + r")\s*)\s*(\d{4})(?!\d|\.\d)",
    re.IGNORECASE,
)
_COORDINATED_QUESTION_YEAR = re.compile(
    r"(?:ปี|พ\.?\s*ศ\.?|\byear\b|\bb\.\s*e\.)\s*\d{4}\s*(?:และ|ถึง|หรือ|and|to|or|[-–—,/])\s*(\d{4})(?!\d|\.\d)",
    re.IGNORECASE,
)
_QUESTION_VERSION = re.compile(
    r"(?:เวอร์ชัน|version|ver\.?|v\.?)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_QUESTION_DAY = re.compile(
    r"(?:วันที่|\bon\b)\s*([0-9]{1,2})\s*(?:" + _THAI_MONTHS_NAMES + r"|" + _ENGLISH_MONTHS_NAMES + r")|"
    r"(?:(?:the\s+)?([0-9]{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?:" + _ENGLISH_MONTHS_NAMES + r"))|"
    r"([0-9]{1,2})\s*(?:" + _THAI_MONTHS_NAMES + r")",
    re.IGNORECASE,
)
_ABBREVIATED_YEAR = re.compile(
    r"(?:\bq[1-4]\s*/|\bquarter\s*[1-4]\s*/|ไตรมาส\s*[1-4]\s*/|"
    r"ปี|พ\.?\s*ศ\.?|\byear\b|\bb\.\s*e\.)"
    r"\s*(\d{2})(?!\d)", re.IGNORECASE,
)
_QUESTION_LOCATOR_SUBDIVISION = re.compile(
    r"(?:\b(?:article|section|rule|clause|item)|(?:มาตรา|ข้อ|กฎ))\s*"
    r"(?P<parent_ordinal>\d+|[ivxlcdm]+|[๐-๙]+)\s*"
    r"(?:\(\s*(?P<sub_ordinal>\d+|[ivxlcdm]+|[๐-๙]+)\s*\)|"
    r"(?:วรรค|paragraph|sub-section|subsection|subclause|sub-clause)\s*(?P<sub_ordinal_alt>\d+|[ivxlcdm]+|[๐-๙]+))",
    re.IGNORECASE,
)


def english_word_numbers(text: str) -> set[str]:
    """Parse contiguous English number phrases without exposing components."""
    vocabulary = "|".join(_ENGLISH_NUMBER_WORDS)
    word = rf"(?:{vocabulary})"
    pattern = rf"\b{word}(?:(?:[ -]+|\s+and\s+){word})*\b"
    found: set[str] = set()
    for match in re.finditer(pattern, text or "", flags=re.IGNORECASE):
        total = current = 0
        previous = None
        valid = True
        for token in re.findall(r"[a-z]+", match.group().casefold()):
            if token == "and":
                continue
            value = _ENGLISH_NUMBER_WORDS[token]
            if value == 100:
                if not 1 <= current <= 9:
                    valid = False
                    break
                current *= value
            elif value >= 1000:
                if not current:
                    valid = False
                    break
                total += current * value
                current = 0
            else:
                if previous is not None and previous < 100 and not (
                    20 <= previous <= 90 and previous % 10 == 0 and 1 <= value <= 9
                ):
                    valid = False
                    break
                current += value
            previous = value
        if valid:
            found.add(str(Decimal(total + current).normalize()))
    return found


def numbers(text: str) -> set[str]:
    text = normalize_thai_pdf_pua(text or "").translate(_THAI_DIGITS)
    text = re.sub(r"[\u2010\u2011\u2013\u2014]", "-", text)
    for identifier in extract_normalized_identifiers(text):
        parts = re.fullmatch(r"([A-Z]{2,10}|[\u0e00-\u0e7f]{1,10}\.)(\d{2,8})", identifier)
        if not parts:
            continue
        prefix, digits = parts.groups()
        pattern = (
            r"(?<![A-Za-z0-9])" + re.escape(prefix)
            + r"[\s.\-_/–—]*" + r"\s*".join(re.escape(digit) for digit in digits)
            + r"(?![A-Za-z0-9])"
        )
        text = re.sub(pattern, "#ID#", text, flags=re.IGNORECASE)
    found = set()
    for match in _NUMBER.finditer(text):
        token = match.group().replace(",", "")
        if token.startswith("-"):
            prev_char = text[match.start() - 1 : match.start()] if match.start() > 0 else ""
            preceding_id = match.start() >= 4 and text[match.start() - 4 : match.start()] == "#ID#"
            if preceding_id or (prev_char and prev_char.isalpha()):
                token = token[1:]
        # Keep extreme exponents as literal tokens rather than expanding them or
        # allowing Decimal's context limits to turn a malformed value into an error.
        exponent = re.search(r"[eE]([+-]?\d+)$", token)
        exponent_digits = exponent.group(1).lstrip('+-').lstrip('0') if exponent else ''
        if exponent and (len(exponent_digits) > 4 or len(exponent.group(1)) > 100):
            found.add(token.casefold())
            continue
        value = Decimal(token)
        with localcontext() as context:
            context.prec = max(context.prec, len(value.as_tuple().digits))
            found.add(str(value.normalize()))
    return found


_SUPERSCRIPT_POWER_EXPLICIT_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{1,3})\s*(?:(?:\^|\*\*)\s*([-+]?\d)\b|([⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹])(?![⁰¹²³⁴⁵⁶⁷⁸⁹]))"
)
_SUPERSCRIPT_POWER_FLAT_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{1,3})\s{0,2}([1-9]|-[1-9])(?![0-9.])"
)
_CROSS_LINGUAL_EXCLUSION_EVIDENCE_RE = re.compile(
    r"เว้นแต่|ปราศจาก|\b(?:exempt(?:ed|ion)?|except(?:\s+(?:where|when|if|for))?|unless|unable|prohibit(?:ed|ion)?|forbid(?:den)?)\b",
    re.IGNORECASE,
)


def _flattened_superscript_identifiers_and_numbers(
    claim_text: str,
    source_text: str,
) -> tuple[set[str], set[str], bool]:
    """Admit exact (base, exponent) pairs when PDF extraction flattens variable/unit superscripts.

    Also flag explicit Unicode/caret superscript mismatches (e.g., claiming m³ against m2).
    """
    def _scan(raw: str) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
        norm = normalize_thai_pdf_pua(raw or "").translate(_THAI_DIGITS).translate(_QUOTE_AND_DASH)
        explicit: set[tuple[str, str]] = set()
        for m in _SUPERSCRIPT_POWER_EXPLICIT_RE.finditer(norm):
            base = m.group(1)
            exp_raw = m.group(2) if m.group(2) is not None else (m.group(3) or "").translate(_SUPERSCRIPT_DIGITS)
            if base and exp_raw:
                try:
                    explicit.add((base.casefold(), str(int(exp_raw))))
                except ValueError:
                    continue
        all_forms: set[tuple[str, str]] = set(explicit)
        for m in _SUPERSCRIPT_POWER_FLAT_RE.finditer(norm):
            base, exp_raw = m.group(1), m.group(2)
            if base and exp_raw:
                try:
                    all_forms.add((base.casefold(), str(int(exp_raw))))
                except ValueError:
                    continue
        return explicit, all_forms

    c_explicit, c_all = _scan(claim_text)
    s_explicit, s_all = _scan(source_text)
    has_unmatched_explicit = bool(c_explicit - s_all)
    if not (c_explicit or s_explicit):
        return set(), set(), False
    # Require explicit superscript syntax on at least one side and exact (base, exp) agreement.
    matched_pairs = (c_explicit & s_all) | (s_explicit & c_all)
    if not matched_pairs:
        return set(), set(), has_unmatched_explicit
    admitted_ids: set[str] = set()
    admitted_nums: set[str] = set()
    for base_cf, exp_str in matched_pairs:
        exp_val = int(exp_str)
        if exp_val >= 1:
            admitted_ids.add(f"{base_cf.upper()}{exp_str}")
        admitted_nums.add(str(Decimal(exp_val).normalize()))
    return admitted_ids, admitted_nums, has_unmatched_explicit


def _flattened_scientific_notation_numbers(claim_text: str, evidence_text: str) -> set[str]:
    """Ground 10^E or 10**E tokens when PDF text extraction flattened the superscript (e.g. 10E)."""
    claim_norm = normalize_thai_pdf_pua(claim_text or "").translate(_THAI_DIGITS).translate(_QUOTE_AND_DASH)
    if not _SCI_POWER_OF_TEN_RE.search(claim_norm):
        return set()
    ev_norm = normalize_thai_pdf_pua(evidence_text or "").translate(_THAI_DIGITS).translate(_QUOTE_AND_DASH)
    recovered: set[str] = set()
    for match in _SCI_POWER_OF_TEN_RE.finditer(claim_norm):
        exp_raw = match.group(1) or (match.group(2) or "").translate(_SUPERSCRIPT_DIGITS) or match.group(3)
        if not exp_raw:
            continue
        exp_int = int(exp_raw)
        exp_clean = exp_raw.lstrip("+")
        exp_super = exp_clean.translate(_DIGIT_TO_SUPERSCRIPT)
        if (
            re.search(rf"(?<![0-9.])10(?:\^|\*\*)?\s*{re.escape(exp_clean)}(?![0-9]|\.\d)", ev_norm)
            or f"10{exp_super}" in ev_norm
        ):
            recovered |= numbers(f"10 {exp_int}") | numbers(str(abs(exp_int)))
            if abs(exp_int) <= 30:
                recovered |= numbers(f"1e{exp_int}")
    return recovered


def quote_key(text: str, *, preserve_thai_spaces: bool = False) -> str:
    """Normalize presentation differences without removing factual content."""
    value = unicodedata.normalize("NFC", normalize_thai_pdf_pua(text or ""))
    value = _TABLE_LOCATOR.sub("", value)
    value = _ZERO_WIDTH.sub(" ", value)
    value = re.sub(r"(?<=[\u0e00-\u0e7f])[\u0100-\u024f\ufffd]+", "", value)
    value = re.sub(r"([\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])\1+", r"\1", value)
    value = normalize_thai_sara_am(value.replace("เเ", "แ").replace("ไม่มีมี", "ไม่มี"))
    value = value.translate(_THAI_DIGITS).translate(_QUOTE_AND_DASH)
    value = _THOUSANDS_GROUP.sub(lambda match: match.group().replace(",", ""), value)
    value = " ".join(value.split())
    if not preserve_thai_spaces:
        value = re.sub(r"(?<=[\u0e01-\u0e4e]) (?=[\u0e01-\u0e4e])", "", value)
    return value.casefold()


def quote_match_key(text: str, *, preserve_thai_spaces: bool = False) -> str:
    """Ignore quotation/sentence wrappers, never a factual character."""
    value = quote_key(text, preserve_thai_spaces=preserve_thai_spaces).strip(" \"'“”‘’")
    if value.endswith(".") and not value.endswith(".."):
        value = value[:-1].rstrip()
    return value


def quote_occurrences(quote: str, block: str):
    wanted = quote_match_key(quote)
    available = quote_key(block)
    if not wanted:
        return
    for match in re.finditer(re.escape(wanted), available):
        before = available[match.start() - 1:match.start()] if match.start() else ""
        after = available[match.end():match.end() + 1]
        if wanted[0].isascii() and wanted[0].isalpha() and before and before.isascii() and before.isalnum():
            continue
        if wanted[-1].isascii() and wanted[-1].isalpha() and after and after.isascii() and after.isalnum():
            continue
        starts_number = bool(re.match(r"[-+]?(?:\d|\.\d)", wanted))
        if starts_number and before and (
            (before.isascii() and before.isalnum()) or before in ".,+-"
        ):
            continue
        if wanted[-1].isdigit() and after and (
            after.isdigit()
            or (after in ".,"
                and available[match.end() + 1:match.end() + 2].isdigit())
            or (after.isascii() and after.isalnum())
        ):
            continue
        yield match


def is_quote_in_block(quote: str, block: str) -> bool:
    return next(quote_occurrences(quote, block), None) is not None


def is_quote_in_parent(quote: str, parent: str) -> bool:
    """Require a contiguous source span contained within one explicit row."""
    if re.search(r"\[Table (?:row|column)\b", parent, re.IGNORECASE):
        pattern = r"\[Table (?:row|column)\b.*?\[/Table (?:row|column)[^\]]*\]"
        blocks = re.findall(pattern, parent, flags=re.DOTALL | re.IGNORECASE)
        prose_blocks = re.split(pattern, parent, flags=re.DOTALL | re.IGNORECASE)
        return any(is_quote_in_block(quote, block) for block in [*blocks, *prose_blocks])
    return is_quote_in_block(quote, parent)


_THAI_SPACE_RE = re.compile(
    r"(?<=[\u0e00-\u0e7f])\s+(?=[\u0e00-\u0e7fa-zA-Z0-9])|(?<=[a-zA-Z0-9])\s+(?=[\u0e00-\u0e7f])"
)
_ENTITY_PREFIX_RE = re.compile(
    r"^(?:คุณ|นาย|นาง|นางสาว|ดร\.|ดร|อาจารย์|ศ\.|ผศ\.|รศ\.|บริษัท|บมจ\.|หจก\.|ฝ่าย|แผนก|กลุ่มธุรกิจ|กลุ่มงาน|กลุ่ม|สายงาน|สำนัก|ส่วนงาน|หน่วยงาน|โครงการ|ทุน|กองทุน|mr\.?|mrs\.?|ms\.?|dr\.?|prof\.?|the|project)\s*",
    re.IGNORECASE,
)
_ENTITY_SUFFIX_RE = re.compile(
    r"\s*(?:co\.,?\s*ltd\.?|ltd\.?|inc\.?|corp\.?|llc|จำกัด(?:\s*\(มหาชน\))?)$",
    re.IGNORECASE,
)
_PUNCT_OR_SPACE_RE = re.compile(r"[_\-/–—\.,:;|]+")


def _normalize_entity_phrase(value: str, *, casefold: bool = True) -> str:
    val = unicodedata.normalize("NFKC", normalize_known_ocr_artifacts(str(value or "")))
    val = _ZERO_WIDTH.sub(" ", val)
    val = normalize_thai_sara_am(val.replace("เเ", "แ"))
    val = val.translate(_THAI_DIGITS).translate(_QUOTE_AND_DASH)
    val = val.replace("|", " ")
    val = _THAI_SPACE_RE.sub("", val)
    val = " ".join(val.split())
    return val.casefold() if casefold else val


def _has_word_boundaries(match_start: int, match_end: int, wanted: str, text: str) -> bool:
    """Ensure ASCII alphanumeric tokens do not match inside larger words."""
    if wanted and wanted[0].isascii() and (wanted[0].isalnum() or wanted[0] == "_"):
        before = text[match_start - 1 : match_start] if match_start > 0 else ""
        if before and before.isascii() and (before.isalnum() or before == "_"):
            return False
    if wanted and wanted[-1].isascii() and (wanted[-1].isalnum() or wanted[-1] == "_"):
        after = text[match_end : match_end + 1] if match_end < len(text) else ""
        if after and after.isascii() and (after.isalnum() or after == "_"):
            return False
    return True


def _phrase_in_source(phrase: str, source: str) -> bool:
    if not phrase or not source:
        return False
    for match in re.finditer(re.escape(phrase), source):
        if _has_word_boundaries(match.start(), match.end(), phrase, source):
            return True
    return False


def _ocr_glyph_entity_in_source(entity: str, source: str) -> bool:
    """Match one OCR glyph error, preserving token boundaries and original case.

    Limit recovery to acronym-style Latin tokens (three characters, at least
    two capitals). Ordinary lowercase i/l spellings, versions, and general
    edit distance are not equivalent. Semantic relation review remains required.
    """
    phrase = _normalize_entity_phrase(entity, casefold=False)
    text = _normalize_entity_phrase(source, casefold=False)
    # Thai PDF vowel composition can confuse sara aa with sara am. Do not
    # equate these vowels globally: they distinguish valid words and names.
    # Require the impossible nominalizer spelling ko-kai/sara-am/ro-ruea in
    # the SAME matched phrase as a corruption witness, at most two errors,
    # and keep every consonant, tone mark and other character unchanged.
    if len(phrase) >= 8 and '\u0e01\u0e32\u0e23' in phrase:
        pattern = re.escape(phrase).replace('\u0e32', '[\u0e32\u0e33]')
        for match in re.finditer(pattern, text):
            candidate = match.group()
            if ('\u0e01\u0e33\u0e23' in candidate
                    and sum(a != b for a, b in zip(phrase, candidate)) <= 3
                    and not any(
                        a != b and idx + 1 < len(phrase) and phrase[idx + 1] == '\u0e30'
                        for idx, (a, b) in enumerate(zip(phrase, candidate))
                    )
                    and all(a == b or (a == '\u0e32' and b == '\u0e33') for a, b in zip(phrase, candidate))
                    and _has_word_boundaries(match.start(), match.end(), phrase, text)):
                return True
    glyphs = {'I': 'l1', 'l': 'I1', '1': 'IlL', 'L': '1'}
    for token in re.finditer(r'(?<![A-Za-z0-9_])[A-Za-z][A-Za-z1]*(?![A-Za-z0-9_])', phrase):
        word = token.group()
        if len(word) < 3 or sum(char.isupper() for char in word) < 2:
            continue
        for offset, char in enumerate(word):
            alternatives = glyphs.get(char)
            if not alternatives:
                continue
            index = token.start() + offset
            # Only this position gets a case-sensitive glyph substitution.
            # The rest keeps the existing case-insensitive exact spelling.
            pattern = (re.escape(phrase[:index]) + '(?-i:[' + alternatives + '])'
                       + re.escape(phrase[index + 1:]))
            for match in re.finditer(pattern, text, flags=re.IGNORECASE | re.ASCII):
                if _has_word_boundaries(match.start(), match.end(), phrase, text):
                    return True
    return False


def _is_thai_token_bounded(token: str, source: str) -> bool:
    """Enforce Thai boundary check for short tokens so they do not collide inside larger words."""
    if not token or not source:
        return False
    from pythainlp.tokenize import word_tokenize
    norm_source = _normalize_entity_phrase(source)
    raw = word_tokenize(norm_source, engine="newmm", keep_whitespace=False)
    tokens = set(raw)
    for i in range(len(raw) - 1):
        tokens.add(raw[i] + raw[i + 1])
    norm_token = _normalize_entity_phrase(token)
    if token in tokens or norm_token in tokens:
        return True
    norm_tokens = {_normalize_entity_phrase(t) for t in tokens}
    return norm_token in norm_tokens


def _is_entity_in_text(entity: str, source: str) -> bool:
    if not entity or not source:
        return False
    norm_e = _normalize_entity_phrase(entity)
    norm_s = _normalize_entity_phrase(source)
    if not norm_e:
        return False
    core_e = _ENTITY_PREFIX_RE.sub("", norm_e)
    core_e = _ENTITY_SUFFIX_RE.sub("", core_e).strip()
    is_thai_core = bool(re.search(r"[\u0e00-\u0e7f]", core_e or norm_e))
    is_short_thai = is_thai_core and 0 < len(core_e) < 3
    if is_short_thai:
        return (
            _is_thai_token_bounded(norm_e, norm_s)
            or _is_thai_token_bounded(core_e, norm_s)
        )
    if is_quote_in_block(entity, source):
        return True
    if _phrase_in_source(norm_e, norm_s):
        return True
    p_clean = " ".join(_PUNCT_OR_SPACE_RE.sub(" ", norm_e).split())
    s_clean = " ".join(_PUNCT_OR_SPACE_RE.sub(" ", norm_s).split())
    if p_clean and _phrase_in_source(p_clean, s_clean):
        return True
    p_nodots = norm_e.replace(".", "")
    s_nodots = norm_s.replace(".", "")
    if p_nodots and _phrase_in_source(p_nodots, s_nodots):
        return True
    p_nohyphen = norm_e.replace("-", "")
    s_nohyphen = norm_s.replace("-", "")
    if len(p_nohyphen) >= 3 and _phrase_in_source(p_nohyphen, s_nohyphen):
        return True
    p_nounderscore = norm_e.replace("_", "")
    s_nounderscore = norm_s.replace("_", "")
    if len(p_nounderscore) >= 3 and _phrase_in_source(p_nounderscore, s_nounderscore):
        return True
    if len(core_e) >= 3 and core_e != norm_e:
        if _phrase_in_source(core_e, norm_s):
            return True
        core_clean = " ".join(_PUNCT_OR_SPACE_RE.sub(" ", core_e).split())
        if core_clean and _phrase_in_source(core_clean, s_clean):
            return True
        core_nodots = core_e.replace(".", "")
        if core_nodots and _phrase_in_source(core_nodots, s_nodots):
            return True
    if _ocr_glyph_entity_in_source(entity, source):
        return True
    return _is_thai_ocr_relaxed_entity_in_text(entity, source, allow_gapped_compound=False)


def _is_thai_ocr_relaxed_entity_in_text(
    entity: str, source_text: str, *, allow_gapped_compound: bool = False,
) -> bool:
    """Match Thai phrases under OCR tone-mark omission or layout segmentation noise."""
    norm_e = _normalize_entity_phrase(entity)
    norm_s = _normalize_entity_phrase(source_text)
    if not norm_e or not norm_s:
        return False
    core_e = _ENTITY_SUFFIX_RE.sub("", _ENTITY_PREFIX_RE.sub("", norm_e)).strip()
    if re.search(r"[\u0e00-\u0e7f]", core_e or norm_e) and 0 < len(core_e) < 3:
        return False
    toneless_e = re.sub(r"[\u0e48-\u0e4c]", "", norm_e)
    toneless_s = re.sub(r"[\u0e48-\u0e4c]", "", norm_s)
    compact_e = re.sub(r"\s+", "", toneless_e)
    compact_s = re.sub(r"\s+", "", toneless_s)
    if not re.search(r"[\u0e01-\u0e3a\u0e40-\u0e47]", compact_e):
        return False
    if len(compact_e) >= 5 and (toneless_e in toneless_s or compact_e in compact_s):
        return True
    if allow_gapped_compound and len(compact_e) >= 6 and re.fullmatch(r"[\u0e01-\u0e4f]+", compact_e):
        for k in range(3, len(compact_e) - 2):
            left, right = compact_e[:k], compact_e[k:]
            if left[-1] in "\u0e40\u0e41\u0e42\u0e43\u0e44":
                continue
            if re.match(r"[\u0e31\u0e33\u0e34-\u0e3a\u0e47-\u0e4e]", right):
                continue
            if re.search(
                re.escape(left) + r".{1,45}?" + re.escape(right),
                toneless_s,
                flags=re.DOTALL,
            ):
                return True
    return False


def normalize_acronym_ocr_glyphs(value: str) -> str:
    """Matching-only repair of Thai ro at the edges of an uppercase acronym.

    Require two uppercase Latin core letters and full token boundaries. Thai
    words, lowercase words, identifier digits and adjacent marks stay unchanged.
    """
    pattern = r'(?<![A-Za-z0-9_\u0e00-\u0e7f])(?:ร[A-Z]{2,}(?:ร|s)?|[A-Z]{2,}ร)(?![A-Za-z0-9_\u0e00-\u0e7f])'
    def repair(match: re.Match[str]) -> str:
        token = match.group()
        if token.startswith('ร'):
            token = 'S' + token[1:]
        if token.endswith('ร'):
            token = token[:-1] + 's'
        return token
    return re.sub(pattern, repair, value)


def normalize_ocr_acronym_lookalikes(text: str) -> str:
    """Canonical reading sidecar; raw sources and citation offsets stay intact."""
    return normalize_acronym_ocr_glyphs(text)


def is_entity_supported_by_quotes(entity: str, quotes: Sequence[str]) -> bool:
    """Prove presentation variants inside cited units, never a bag of tokens.

    Internal group/department classifiers are grammatical wrappers already
    recognized as entity prefixes. Removing one still requires the complete
    head+target phrase in one linked quote; role/relation review remains needed.
    """
    canonical = _normalize_entity_phrase(normalize_acronym_ocr_glyphs(entity), casefold=False)
    variants = {canonical}
    match = re.fullmatch(r'(?P<head>[\u0e00-\u0e7f]{2,}?)(?:กลุ่มธุรกิจ|กลุ่มงาน|กลุ่ม|ฝ่าย|แผนก|สายงาน|หน่วยงาน)'
                        r'(?P<target>[A-Za-z\u0e00-\u0e7f].+)', canonical)
    if match:
        variants.add(match['head'] + match['target'])
    if any(_is_entity_in_text(variant, normalize_acronym_ocr_glyphs(target))
           for target in quotes for variant in variants):
        return True
    if len(quotes) > 1 and not re.search(r"[A-Za-z]", canonical):
        return _is_entity_in_text(canonical, normalize_acronym_ocr_glyphs(" ".join(quotes)))
    return False


_CROSS_LINGUAL_MEASUREMENT_UNITS: frozenset[str] = frozenset({
    "ton", "tons", "tonne", "tonnes", "kg", "kilogram", "kilograms", "g", "gram", "grams",
    "mg", "lb", "lbs", "liter", "liters", "litre", "litres", "l", "ml", "m", "meter", "meters",
    "metre", "metres", "cm", "centimeter", "centimeters", "mm", "millimeter", "millimeters",
    "km", "kilometer", "kilometers", "bar", "bars", "psi", "pa", "kpa", "mpa", "kw", "w", "mw",
    "watt", "watts", "kilowatt", "kilowatts", "v", "vdc", "vac", "volt", "volts", "amp", "amps",
    "ampere", "amperes", "hz", "khz", "mhz", "db", "dba", "hour", "hours", "hr", "hrs",
    "minute", "minutes", "min", "mins", "second", "seconds", "sec", "secs", "day", "days",
    "week", "weeks", "month", "months", "year", "years", "degree", "degrees", "celsius",
    "fahrenheit", "c", "f", "percent", "percentage", "ppm", "ntu", "rpm", "knot", "knots",
    "ohm", "ohms", "megaohm", "megaohms", "mohm", "kbps", "mbps", "baht", "thb", "usd", "eur",
    "per", "of", "at", "to", "and",
    "ตัน", "กิโลกรัม", "กรัม", "มิลลิกรัม", "ลิตร", "มิลลิลิตร", "เมตร", "เซนติเมตร", "ซม",
    "มิลลิเมตร", "มม", "กิโลเมตร", "บาร์", "โวลต์", "วัตต์", "กิโลวัตต์", "แอมป์", "เดซิเบล",
    "ชั่วโมง", "นาที", "วินาที", "วัน", "สัปดาห์", "เดือน", "ปี", "องศา", "เซลเซียส",
    "องศาเซลเซียส", "ฟาเรนไฮต์", "บาท", "ดอลลาร์", "นอต", "เปอร์เซ็นต์", "เมกะโอห์ม",
    "โอห์ม", "รอบ", "ต่อ",
})


def is_cross_lingual_measurement_scalar(
    entity: str,
    quotes: Sequence[str],
    cited_text: str = "",
    *,
    allowed_numbers: set[str] | None = None,
) -> bool:
    """Verify translated numeric scalar+unit mentions across Thai/English evidence."""
    ent_nums = numbers(entity) | thai_word_numbers(entity) | english_word_numbers(entity)
    if not ent_nums:
        return False
    evidence_text = cited_text or " ".join(q for q in quotes if q)
    if not evidence_text:
        return False
    if bool(re.search(r"[\u0e00-\u0e7f]", entity)) == bool(re.search(r"[\u0e00-\u0e7f]", evidence_text)):
        return False
    ev_nums = (
        allowed_numbers
        if allowed_numbers is not None
        else (numbers(evidence_text) | thai_word_numbers(evidence_text) | english_word_numbers(evidence_text))
    )
    if not ent_nums.issubset(ev_nums):
        return False
    words = re.sub(r"[\d,.\-+%/°()]+", " ", (entity or "").casefold()).split()
    return bool(words) and all(word in _CROSS_LINGUAL_MEASUREMENT_UNITS for word in words)


def is_split_query_compound_supported(
    entity: str,
    quotes: Sequence[str],
    parent_texts: Sequence[str],
) -> bool:
    """Support query-echoed compounds whose parts span cited quotes and parent context."""
    from app.utils.text_normalization import semantic_terms

    words = [w for w in semantic_terms(entity) if len(w) >= 2]
    if (
        len(words) >= 2
        and any(any(_is_entity_in_text(w, q) for q in quotes) for w in words)
        and all(
            any(_is_entity_in_text(w, q) for q in quotes)
            or any(_is_entity_in_text(w, pt) for pt in parent_texts)
            for w in words
        )
    ):
        return True
    compact_e = re.sub(r"\s+", "", _normalize_entity_phrase(entity))
    if len(compact_e) >= 6 and re.fullmatch(r"[\u0e01-\u0e4f]+", compact_e):
        for k in range(3, len(compact_e) - 2):
            left, right = compact_e[:k], compact_e[k:]
            if left[-1] in "\u0e40\u0e41\u0e42\u0e43\u0e44":
                continue
            if re.match(r"[\u0e30-\u0e3a\u0e45-\u0e4e]", right):
                continue
            left_in_q = any(_is_entity_in_text(left, q) for q in quotes)
            right_in_q = any(_is_entity_in_text(right, q) for q in quotes)
            if not (left_in_q or right_in_q):
                continue
            left_ok = left_in_q or any(_is_entity_in_text(left, pt) for pt in parent_texts)
            right_ok = right_in_q or any(_is_entity_in_text(right, pt) for pt in parent_texts)
            if left_ok and right_ok:
                return True
    return False


def same_document_parent_texts(
    parents: Sequence[RetrievedParentChunk],
    cited_sources: Sequence[int],
) -> list[str]:
    """Return unique parent texts belonging to any document cited by 1-based *cited_sources*."""
    cited_parents = [parents[src - 1] for src in cited_sources if 1 <= src <= len(parents)]
    cited_doc_ids = {
        getattr(p, "document_id", None)
        for p in cited_parents
        if getattr(p, "document_id", None)
    }
    selected = [
        p.text for p in parents
        if (getattr(p, "document_id", None) and getattr(p, "document_id", None) in cited_doc_ids)
        or p in cited_parents
    ]
    return list(dict.fromkeys(selected))


def is_span_address_mention(value: str) -> bool:
    return bool(re.fullmatch(r'[sSส]\d+\.[bB]\d+', value))


_GENERIC_NOUN_ENTITY_RE = re.compile(
    r"^(?:การประชุม|การสัมมนา|การจัดทำ|การดำเนินงาน|รายงาน|เอกสาร|หนังสือ|ประกาศ|ระเบียบ|ข้อบังคับ|นโยบาย|มาตรการ|โครงการ|แผนงาน|ข้อมูล|ผลการดำเนินงาน|อัตราดอกเบี้ย|"
    r"เมทาดาตา|ชุดข้อมูล|ชุดข้อมูลภาครัฐ|ชุดข้อมูลของหน่วยงาน|บัญชีข้อมูล|บัญชีข้อมูลภาครัฐ|รายการข้อมูล|ฐานข้อมูล|ฐานข้อมูลกลาง|รายละเอียดเกี่ยวกับข้อมูล|แนวทางการจัดทำเมทาดาตา|หน่วยงาน|องค์กร|ประเทศ|ทรัพยากร|ระบบ|ระบบสารสนเทศ|ระบบจัดการทะเบียนบัญชีข้อมูลภาครัฐ|ข้อมูลภาครัฐ|ธรรมาภิบาลข้อมูล|ภาคเอกชน|ประชาชน|เจ้าของข้อมูลส่วนบุคคล|สิทธิในฐานะเจ้าของข้อมูลส่วนบุคคล|"
    r"ตาราง|ตารางสรุป|แบบฟอร์ม|เอกสารแนบ|ภาคผนวก|หัวข้อ|หมวดหมู่|รายละเอียด|คำอธิบาย|สรุป|หมายเหตุ|เงื่อนไข|ข้อกำหนด|คุณลักษณะ|องค์ประกอบ|โครงสร้าง|กระบวนการ|วิธีการ|แนวปฏิบัติ|มาตรฐาน|ตัวชี้วัด|เป้าหมาย|วัตถุประสงค์|ประโยชน์|ผลกระทบ|ปัญหา|อุปสรรค|ความเสี่ยง|ความท้าทาย|สภาพคล่อง|ความสามารถ|การเข้าถึง|กิจกรรม|การประเมิน|การตรวจสอบ|การควบคุม|การบริหาร|การจัดการ|การพัฒนา|การให้บริการ|การเชื่อมโยง|การบูรณาการ|การเปิดเผย|การเผยแพร่|"
    r"meeting|conference|report|document|policy|measure|regulation|guideline|procedure|session|metadata|data|dataset|catalog|database|resource|agency|organization|country|"
    r"เกณฑ์|แนวทาง|ระดับ|หมวด|ขั้นตอน|หลักเกณฑ์|"
    r"addition|subtraction|multiplication|division|operation|calculation|parameter|layer|sublayer|sub-layer|connection|normalization|function|equation|formula|criterion|criteria|stage|threshold|"
    r"temperature|pressure|voltage|current|power|capacity|duration|frequency|อุณหภูมิ|แรงดัน|แรงดันไฟฟ้า|กำลังไฟฟ้า|ความจุ|ระยะเวลา|"
    r"table|form|annex|appendix|section|category|detail|description|summary|note|condition|requirement|specification|component|structure|process|method|practice|standard|indicator|target|objective|benefit|impact|issue|obstacle|risk|challenge|liquidity|capability|accessibility|access|assessment|audit|control|management|development|service|integration|disclosure|publication|"
    r"องศาเซลเซียส|องศาฟาเรนไฮต์|องศา|ชั่วโมง|นาที|วินาที|วัน|สัปดาห์|เดือน|ปี|บาร์|กิโลวัตต์|เมกะวัตต์|วัตต์|แอมแปร์|โวลต์|เฮิรตซ์|เปอร์เซ็นต์|"
    r"degrees?(?:\s+(?:celsius|fahrenheit|kelvin))?|celsius|fahrenheit|kelvin|hour|minute|second|day|week|month|year|kilowatt|megawatt|watt|ampere|volt|hertz|percent|percentage)s?$",
    re.IGNORECASE,
)

_GENERIC_NOMINAL_PHRASE_TH_RE = re.compile(
    r"^(?:(?:ความท้าทาย|ความเสี่ยง|ความสามารถ|สภาพคล่อง|การบริหารจัดการ|การดำเนินงาน|การพัฒนา|การให้บริการ|การจัดทำ|การเชื่อมโยง|การเปิดเผย|ข้อจำกัด|ปัญหา|อุปสรรค|แนวทาง|หลักเกณฑ์|มาตรการ|เงื่อนไข|ข้อกำหนด|รายละเอียด|ข้อมูล)(?:ด้าน|ใน|ของ|ในการ|เกี่ยวกับ|สำหรับ|เพื่อ|ทาง)|(?:การเข้าถึง|กิจกรรม)(?:ด้าน|ใน|ของ|ในการ|เกี่ยวกับ|สำหรับ|เพื่อ|ทาง)?)[\u0e00-\u0e7f\s]{2,60}$"
)

_GENERIC_NOMINAL_PHRASE_EN_RE = re.compile(
    r"^(?:challenges?|risks?|liquidity|accessibility|access|capability|capabilities|limitations?|issues?|obstacles?|guidelines?|criteria|measures?|conditions?|requirements?|details?)\s+"
    r"(?:in|of|to|for|with|on|regarding)\s+[a-z][a-z\s-]{2,60}$"
)
_GENERIC_NUMERIC_TAIL_UNIT_RE = re.compile(
    r"\b(?:degrees?(?:\s+(?:celsius|fahrenheit|kelvin))?|celsius|fahrenheit|kelvin)\b",
    re.IGNORECASE,
)


def is_generic_noun_entity(value: str) -> bool:
    """Identify ordinary common nouns or general categories that are not proper entities."""
    raw = (value or "").strip()
    if not raw or not re.search(r"[A-Za-z0-9\u0e00-\u0e7f]", raw):
        return True
    cleaned = re.sub(r"\s*\([^()]+\)\s*$", "", raw).strip()
    if _GENERIC_NOUN_ENTITY_RE.fullmatch(cleaned):
        return True
    norm_digits = cleaned.translate(_THAI_DIGITS)
    if re.match(r"^(?:(?:ปี|พ\.?\s*ศ\.?)\s*)?[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:\s+|%|$)", norm_digits):
        without_units = _GENERIC_NUMERIC_TAIL_UNIT_RE.sub("", cleaned)
        if not re.search(r"[A-Z]{2,}|[A-Z][a-z]+", without_units):
            return True
    if not re.search(r"[A-Z0-9\u0e50-\u0e59]", raw):
        if not re.search(r"(?:บริษัท|สมาคม|มูลนิธิ|กระทรวง|กรม|สำนักงาน|ธนาคาร|มหาวิทยาลัย|คณะกรรมการ|กองทุน|องค์การ|สถาบัน)", raw):
            if _GENERIC_NOMINAL_PHRASE_TH_RE.fullmatch(raw) or _GENERIC_NOMINAL_PHRASE_EN_RE.fullmatch(raw):
                return True
    return False


_GENERIC_WRAPPER_ADJECTIVES = frozenset({
    "key", "main", "core", "primary", "major", "essential", "important",
    "critical", "principal", "central", "basic", "underlying", "associated",
    "relevant", "related", "designated", "supporting", "applicable", "various",
    "สำคัญ", "หลัก", "กลาง", "พื้นฐาน", "จำเป็น", "เกี่ยวข้อง", "ย่อย",
    "ทั้งหมด", "ต่าง", "ต่างๆ", "เฉพาะ", "เพิ่มเติม", "ดังกล่าว",
})
_GENERIC_WRAPPER_NOUNS = frozenset({
    "system", "systems", "project", "projects", "program", "programs",
    "programme", "programmes", "measure", "measures", "policy", "policies",
    "plan", "plans", "guideline", "guidelines", "procedure", "procedures",
    "mechanism", "mechanisms", "process", "processes", "tool", "tools",
    "component", "components", "part", "parts", "element", "elements",
    "factor", "factors", "activity", "activities", "initiative", "initiatives",
    "document", "documents", "report", "reports", "data", "dataset", "datasets",
    "database", "databases", "agency", "agencies", "unit", "units",
    "work", "service", "services",
    "ระบบ", "ระบบงาน", "งาน", "งานหลัก", "ระบบสารสนเทศ", "โครงการ", "แผนงาน", "แผน",
    "มาตรการ", "แนวทาง", "ขั้นตอน", "กระบวนการ", "กลไก", "เครื่องมือ",
    "เกณฑ์", "หลักเกณฑ์", "นโยบาย", "รายการ", "ส่วน", "องค์ประกอบ", "ส่วนประกอบ",
    "ปัจจัย", "กิจกรรม", "ข้อมูล", "ชุดข้อมูล", "บัญชีข้อมูล", "ฐานข้อมูล",
    "เอกสาร", "รายงาน", "หน่วยงาน", "องค์กร", "บริการ",
})
_GENERIC_WRAPPER_HEAD_TOKENS = _GENERIC_WRAPPER_NOUNS | _GENERIC_WRAPPER_ADJECTIVES
_EN_RELATIVE_WRAPPER_RE = re.compile(
    r"^\s*(?P<head>.+?)\s+(?:that\s+(?:supports?|covers?|handles?|serves?|governs?|enables?|backs?)"
    r"|which\s+(?:supports?|covers?|handles?|serves?|governs?|enables?|backs?)"
    r"|supporting|covering|serving|governing|for\s+(?:supporting|implementing))\s+(?P<target>.+?)\s*$",
    re.IGNORECASE,
)
_TH_RELATIVE_VERBS = frozenset({
    "รองรับ", "สนับสนุน", "เกี่ยวข้อง", "ดำเนินการ", "ดูแล", "กำกับ", "ใช้", "บริการ", "ขับเคลื่อน",
})
_TH_TARGET_CLASSIFIER_PREFIX_RE = re.compile(
    r"^(?:โครงการ|แผนงาน|ระบบงาน|ระบบสารสนเทศ|ระบบ|มาตรการ|แนวทาง|กิจกรรม|นโยบาย|หลักเกณฑ์|เกณฑ์)\s*"
)
_EN_TARGET_CLASSIFIER_PREFIX_RE = re.compile(
    r"^(?:the\s+)?(?:project|program|programme|initiative|system|measure|policy|plan)\s+",
    re.IGNORECASE,
)


def _split_generic_clause_wrapper(value: str) -> tuple[str, str] | None:
    """Split `<generic category> <relative/purpose verb> <target>` wrappers."""
    stripped = (value or "").strip()
    if not stripped:
        return None
    match = _EN_RELATIVE_WRAPPER_RE.match(stripped)
    if match:
        head = re.sub(r"^(?:the|a|an)\s+", "", match.group("head").strip(), flags=re.IGNORECASE)
        tokens = [tok.casefold() for tok in head.split() if tok]
        if (tokens
                and all(tok in _GENERIC_WRAPPER_HEAD_TOKENS for tok in tokens)
                and any(tok in _GENERIC_WRAPPER_NOUNS for tok in tokens)):
            return head, match.group("target").strip()
    if re.search(r"[\u0e00-\u0e7f]", stripped):
        from pythainlp.tokenize import word_tokenize

        raw_tokens = word_tokenize(stripped, engine="newmm", keep_whitespace=True)
        non_ws = [(idx, tok) for idx, tok in enumerate(raw_tokens) if tok.strip()]
        for pos in range(1, len(non_ws) - 1):
            link = non_ws[pos][1]
            verb = non_ws[pos + 1][1]
            if link not in {"ที่", "ซึ่ง", "อัน", "เพื่อ", "สำหรับ"} or verb not in _TH_RELATIVE_VERBS:
                continue
            head_tokens = [tok for _, tok in non_ws[:pos]]
            if not (
                head_tokens
                and all(tok.casefold() in _GENERIC_WRAPPER_HEAD_TOKENS for tok in head_tokens)
                and any(tok.casefold() in _GENERIC_WRAPPER_NOUNS for tok in head_tokens)
            ):
                continue
            target_pos = pos + 2
            if verb == "เกี่ยวข้อง" and target_pos < len(non_ws) and non_ws[target_pos][1] == "กับ":
                target_pos += 1
            elif verb == "ใช้" and target_pos < len(non_ws) and non_ws[target_pos][1] in _TH_RELATIVE_VERBS:
                target_pos += 1
            if target_pos >= len(non_ws):
                continue
            target = "".join(raw_tokens[non_ws[target_pos][0]:]).strip()
            if target:
                return "".join(head_tokens), target
    return None


def is_redundant_clause_wrapper_entity(mention: str, kept_mentions: Sequence[str]) -> bool:
    """Identify a generic-head relative clause wrapping a name already kept separately.

    Must never suppress standalone mentions, proper-noun heads, or wrapped targets
    absent from the remaining kept entities.
    """
    split = _split_generic_clause_wrapper(mention)
    if not split:
        return False
    _, target = split
    mention_key = quote_match_key(mention)
    candidate_targets = [
        target,
        _TH_TARGET_CLASSIFIER_PREFIX_RE.sub("", target).strip(),
        _EN_TARGET_CLASSIFIER_PREFIX_RE.sub("", target).strip(),
    ]
    target_keys = {
        quote_match_key(candidate)
        for candidate in candidate_targets
        if candidate and sum(c.isalpha() for c in quote_match_key(candidate)) >= 2
    }
    if not target_keys:
        return False
    for other in kept_mentions:
        if not isinstance(other, str) or not other:
            continue
        other_key = quote_match_key(other)
        if other_key != mention_key and len(other_key) < len(mention_key) and other_key in target_keys:
            return True
    return False


def is_entity_clause_echo(mention: str, claim_text: str) -> bool:
    """Identify malformed prose entries, never declare a claim entity-free.

    Length alone cannot distinguish a long proper name from a sentence. A
    recognized echo still needs verbatim evidence or an independent name audit.
    """
    text = _normalize_entity_phrase(claim_text).strip(' .;:!?')
    value = _normalize_entity_phrase(mention).strip(' .;:!?')
    if len(value) < 16 or value not in text:
        return False
    def has_predicate(value: str) -> bool:
        if re.search(r'\b(?:is|are|was|were|has|have|must|shall|should|can|will|'
                     r'starts?|ends?|begins?|lasts?|covers?|includes?|requires?|permits?)\b', value):
            return True
        if re.search(r'[\u0e00-\u0e7f]', value):
            from app.utils.text_normalization import semantic_terms
            return bool(set(semantic_terms(value)).intersection({
                'คือ', 'เป็น', 'มี', 'ต้อง', 'เกี่ยวกับ', 'ครอบคลุม', 'เริ่มต้น', 'สิ้นสุด'}))
        return False
    return has_predicate(text) and (value == text or len(value) >= 0.6 * len(text)
        or text.startswith(value) and len(value) >= 96 or len(value) >= 24 and has_predicate(value))


def quote_span_resolution(
    quote: LeanQuote,
    spans: list[dict],
    sources: Mapping[int, str],
) -> tuple[str | None, str, list[str]]:
    normalized_quote = quote_match_key(quote.quote)
    text = sources.get(quote.source)
    if text is None or not normalized_quote:
        return None, "source_missing" if text is None else "empty_quote", []
    matches: list[dict] = []
    for span in spans:
        if span["source"] != quote.source:
            continue
        block = text[span["start"]:span["end"]]
        if is_quote_in_parent(quote.quote, block):
            matches.append(span)
    candidates = [span["span_id"] for span in matches]
    if not matches:
        return None, "quote_not_in_source_unit", candidates
    if len({span.get("role") for span in matches}) > 1:
        return None, "conflicting_roles", candidates
    return (
        matches[0]["span_id"],
        "matched" if len(matches) == 1 else "repeated_same_role",
        candidates,
    )


def resolve_quote_span(
    quote: LeanQuote, spans: list[dict], sources: Mapping[int, str],
) -> str | None:
    return quote_span_resolution(quote, spans, sources)[0]


def _fragment_candidates(
    fragment: str,
    source: int,
    spans: list[dict],
    sources: Mapping[int, str],
) -> list[tuple[int, int, dict]]:
    text = sources.get(source)
    if text is None:
        return []
    candidates: list[tuple[int, int, dict]] = []
    for span_order, span in enumerate(spans):
        if span["source"] != source:
            continue
        block = text[span["start"]:span["end"]]
        for occurrence in quote_occurrences(fragment, block):
            candidates.append((span_order, occurrence.start(), span))
    return candidates


def _ordered_fragment_selection(
    fragments: Sequence[str],
    source: int,
    spans: list[dict],
    sources: Mapping[int, str],
) -> tuple[list[tuple[int, int, dict] | None], str]:
    candidate_sets = [
        _fragment_candidates(fragment, source, spans, sources)
        for fragment in fragments
    ]
    if any(len({candidate[2].get("role") for candidate in candidates}) > 1
           for candidates in candidate_sets):
        return [None for _ in fragments], "ellipsis_conflicting_roles"
    for fragment, candidates in zip(fragments, candidate_sets):
        if candidates:
            continue
        if any(
            _fragment_candidates(fragment, other_source, spans, sources)
            for other_source in sources
            if other_source != source
        ):
            return [None for _ in fragments], "ellipsis_cross_source"
    selected: list[tuple[int, int, dict] | None] = []
    previous = (-1, -1)
    for candidates in candidate_sets:
        choice = next((candidate for candidate in candidates if candidate[:2] > previous), None)
        selected.append(choice)
        if choice is not None:
            previous = choice[:2]
    if all(candidate_sets) and any(choice is None for choice in selected):
        return [None for _ in fragments], "ellipsis_out_of_order"
    roles = {choice[2].get("role") for choice in selected if choice is not None}
    if len(roles) > 1:
        return [None for _ in fragments], "ellipsis_conflicting_roles"
    return selected, "ellipsis_fragments"


def _literal_catalog_fragments(
    quote: LeanQuote, spans: list[dict], sources: Mapping[int, str],
) -> list[tuple[str, dict, int, int]]:
    """Partition one unique character-exact parent match; never invent gaps."""
    text = sources.get(quote.source)
    if text is None:
        return []
    occurrences = list(re.finditer(re.escape(quote.quote), text))
    if len(occurrences) != 1 or not is_quote_in_block(quote.quote, text):
        return []
    start, end = occurrences[0].span()
    fragments: list[tuple[str, dict, int, int]] = []
    cursor = start
    for span in spans:
        if span["source"] != quote.source:
            continue
        left, right = max(start, span["start"]), min(end, span["end"])
        if left >= right:
            continue
        # Only catalog trimming whitespace may lie between fragments. A lost
        # heading, exception, table marker or other non-whitespace is fatal.
        if left < cursor or text[cursor:left].strip():
            return []
        fragment = text[left:right]
        _, _, candidates = quote_span_resolution(
            LeanQuote(source=quote.source, quote=fragment), spans, sources,
        )
        # An ambiguous fragment cannot acquire a different role or location.
        if candidates != [span["span_id"]]:
            return []
        fragments.append((fragment, span, left, right))
        cursor = right
    if (len(fragments) < 2 or text[cursor:end].strip()
            or len({span.get("role") for _, span, _, _ in fragments}) != 1):
        return []
    return fragments


def resolve_evidence_spans(
    draft: LeanDraft,
    spans: list[dict],
    sources: Mapping[int, str],
    *,
    trace: dict[str, Any] | None = None,
    stage: str,
    allow_ellipsis: bool = True,
    allow_literal_fragments: bool = False,
    parents: Sequence[RetrievedParentChunk] = (),
) -> tuple[LeanDraft, set[int]]:
    """Resolve exact quotes and remap ellipsis omissions to independent spans."""
    evidence: list[LeanQuote] = []
    resolved_indexes: set[int] = set()
    reference_map: dict[int, list[int]] = {}

    for original_index, quote in enumerate(draft.evidence, 1):
        if quote.quote is None:
            unit = next((span for span in spans if span['span_id'] == quote.span_id
                         and span['source'] == quote.source), None)
            text = sources.get(quote.source, '')
            valid = (unit is not None and 0 <= unit['start'] < unit['end'] <= len(text)
                     and unit['end'] - unit['start'] <= 12_000)
            new_index = len(evidence) + 1
            resolved = quote.model_copy(update={'quote': text[unit['start']:unit['end']] if valid else ''})
            resolved._unit_citation = True
            evidence.append(resolved)
            reference_map[original_index] = [new_index]
            if valid:
                resolved_indexes.add(new_index)
            if trace is not None:
                trace.setdefault('_lean_private_unit_resolution', []).append({
                    'stage': stage, 'source': quote.source, 'span_id': quote.span_id,
                    'status': 'resolved' if valid else 'unresolved',
                    'role': unit.get('role') if valid else None,
                })
            continue
        span_id, reason, candidates = quote_span_resolution(quote, spans, sources)
        literal_fragments = (
            _literal_catalog_fragments(quote, spans, sources)
            if allow_literal_fragments and reason == "quote_not_in_source_unit"
            else []
        )
        if literal_fragments:
            mapped = []
            for fragment, span, _, _ in literal_fragments:
                new_index = len(evidence) + 1
                mapped.append(new_index)
                resolved_indexes.add(new_index)
                evidence.append(LeanQuote(
                    source=quote.source, quote=fragment, span_id=span["span_id"],
                ))
            reference_map[original_index] = mapped
            if trace is not None:
                trace.setdefault("_lean_private_literal_resolution", []).append({
                    "stage": stage, "evidence_index": original_index,
                    "source": quote.source, "original_quote": quote.quote,
                    "fragments": [{"resolved_span_id": span["span_id"],
                        "start": left, "end": right, "role": span.get("role")}
                        for _, span, left, right in literal_fragments],
                })
            continue
        fragments = [part.strip() for part in _ELLIPSIS.split(quote.quote) if part.strip()]
        use_fragments = allow_ellipsis and span_id is None and len(fragments) >= 2
        if not use_fragments:
            new_index = len(evidence) + 1
            evidence.append(quote.model_copy(update={"span_id": span_id}))
            reference_map[original_index] = [new_index]
            if span_id is not None:
                resolved_indexes.add(new_index)
            if trace is not None:
                trace.setdefault("_lean_private_span_resolution", []).append({
                    "stage": stage,
                    "evidence_index": original_index,
                    "source": quote.source,
                    "supplied_span_id": quote.span_id,
                    "resolved_span_id": span_id,
                    "status": "unique" if span_id is not None else "unresolved",
                    "reason": reason,
                    "candidate_span_ids": candidates,
                    "quote": quote.quote,
                })
            continue

        selected, ellipsis_reason = _ordered_fragment_selection(
            fragments, quote.source, spans, sources,
        )
        mapped: list[int] = []
        diagnostics: list[dict[str, Any]] = []
        for fragment, choice in zip(fragments, selected):
            new_index = len(evidence) + 1
            mapped.append(new_index)
            fragment_span = choice[2]["span_id"] if choice is not None else None
            evidence.append(LeanQuote(
                source=quote.source, quote=fragment, span_id=fragment_span,
            ))
            if fragment_span is not None:
                resolved_indexes.add(new_index)
            diagnostics.append({
                "fragment": fragment,
                "resolved_span_id": fragment_span,
                "status": "resolved" if fragment_span is not None else "unresolved",
            })
        reference_map[original_index] = mapped
        if trace is not None:
            trace.setdefault("_lean_private_ellipsis_resolution", []).append({
                "stage": stage,
                "evidence_index": original_index,
                "source": quote.source,
                "original_quote": quote.quote,
                "reason": ellipsis_reason,
                "fragments": diagnostics,
            })

    claims = [
        claim.model_copy(update={
            "evidence": [
                mapped
                for original in claim.evidence
                for mapped in reference_map.get(original, [])
            ],
        })
        for claim in draft.claims
    ]
    expanded = draft.model_copy(update={"evidence": evidence, "claims": claims})
    if parents:
        expanded, resolved_indexes = align_unique_literal_unit_citations(
            expanded, spans, sources, resolved_indexes, trace=trace,
        )
        expanded, resolved_indexes = _pair_boundary_spans(expanded, resolved_indexes, spans, parents, trace=trace)
        evidence, claims = expanded.evidence, expanded.claims
    if len(evidence) > EVIDENCE_CAPACITY:
        resolved_identities = {(evidence[i - 1].source, evidence[i - 1].span_id, evidence[i - 1].quote)
                               for i in resolved_indexes}
        expanded = compact_review_draft(expanded, claims)
        compact_indices = {(quote.source, quote.span_id, quote.quote): i
                           for i, quote in enumerate(expanded.evidence, 1)}
        reference_map = {original: list(dict.fromkeys(
            compact_indices[(evidence[i - 1].source, evidence[i - 1].span_id, evidence[i - 1].quote)]
            for i in mapped if (evidence[i - 1].source, evidence[i - 1].span_id, evidence[i - 1].quote)
            in compact_indices)) for original, mapped in reference_map.items()}
        resolved_indexes = {i for i, quote in enumerate(expanded.evidence, 1)
                            if (quote.source, quote.span_id, quote.quote) in resolved_identities}
    if trace is not None and any(len(mapped) != 1 for mapped in reference_map.values()):
        trace.setdefault("_lean_private_reference_mappings", []).append({
            "stage": stage,
            "original_to_resolved_evidence": {
                str(index): mapped for index, mapped in reference_map.items()
            },
        })
    return expanded, resolved_indexes


_LEADING_LIST_ORDINAL = re.compile(r"^(?:\([0-9๐-๙]+\)|[0-9๐-๙]+[.)])\s*")
_GOVERNING_NEGATIVE_PREFIX = re.compile(
    r"^(?:(?:ตาม)?\s*(?:มาตรา|ข้อ|หมวด|section|article)\s*[0-9๐-๙a-z]+(?:\s+วรรค\s*[0-9๐-๙a-z]+)?\s*(?:ของ|แห่ง)?\s*)?"
    r"(?:(?:พระราชบัญญัติ|พ\.?\s*ร\.?\s*บ\.?|กฎหมาย|ระเบียบ|ประกาศ|(?:the\s+)?(?:regulation|rule|policy|directive))[^,:]*?)?\s*"
    r"(?:ไม่ใช้บังคับแก่|ไม่บังคับแก่|ยกเว้นแก่|does\s+not\s+apply\s+to|shall\s+not\s+apply\s+to|is\s+not\s+applicable\s+to)\s*",
    re.IGNORECASE,
)
_LITERAL_THAI_SPACE_RE = re.compile(r"(?<=[\u0e00-\u0e7f])\s+(?=[\u0e00-\u0e7f])")


def _literal_list_item_key(value: str, *, source_unit: bool = False) -> str:
    """Return an exact comparison key, ignoring layout-only list numbering and governing negative clauses."""

    normalized = unicodedata.normalize("NFKC", value).casefold()
    if source_unit:
        normalized = _LEADING_LIST_ORDINAL.sub("", normalized)
    else:
        normalized = _LEADING_LIST_ORDINAL.sub("", normalized)
        normalized = _GOVERNING_NEGATIVE_PREFIX.sub("", normalized)
    normalized = _LITERAL_THAI_SPACE_RE.sub("", normalized)
    return " ".join(normalized.split())


def align_unique_literal_unit_citations(
    draft: LeanDraft,
    spans: Sequence[Mapping[str, Any]],
    sources: Mapping[int, str],
    resolved_indexes: set[int],
    *,
    trace: dict[str, Any] | None = None,
) -> tuple[LeanDraft, set[int]]:
    """Realign an exact list item to its unique sibling source unit.

    This is deliberately narrower than semantic address repair. It applies only
    to direct-unit citations with no derivation, stays inside the same
    retrieved parent and structural role, and requires equality after removing
    only an explicit leading list ordinal and governing negative clause. Paraphrases,
    intentional multi-item citations, duplicate matches and cross-role matches
    remain unchanged.
    """

    evidence = list(draft.evidence)
    claims = list(draft.claims)
    resolved = set(resolved_indexes)
    span_by_identity = {
        (int(span["source"]), str(span["span_id"])): span
        for span in spans
    }

    for claim_index, claim in enumerate(claims, 1):
        if claim.derivation is not None:
            continue
        if not claim.evidence or any(
            e not in resolved or not 1 <= e <= len(evidence)
            or not evidence[e - 1]._unit_citation
            or (evidence[e - 1].source, evidence[e - 1].span_id) not in span_by_identity
            for e in claim.evidence
        ):
            continue
        claim_key = _literal_list_item_key(_CITATION_WITH_SPACE.sub("", claim.text).strip())
        if not claim_key:
            continue

        already_cites_target = False
        item_indices = []
        for e in claim.evidence:
            if not (1 <= e <= len(evidence)):
                continue
            q = evidence[e - 1]
            q_src = sources.get(q.source, "")
            q_span = span_by_identity.get((q.source, q.span_id))
            q_text = q_src[q_span["start"]:q_span["end"]] if q_span else (q.quote or "")
            if _literal_list_item_key(q_text, source_unit=True) == claim_key:
                already_cites_target = True
                break
            if _LEADING_LIST_ORDINAL.match(unicodedata.normalize("NFKC", q_text).strip()):
                item_indices.append(e)
        if already_cites_target:
            continue
        # Multiple explicitly cited list items may represent a combined claim.
        if len(item_indices) > 1:
            continue
        # A single cited item identifies the source being repaired. Other
        # explicitly cited sources (for example a governing heading) stay put.
        # With no cited item, all links must identify one source and role.
        scope_refs = item_indices or claim.evidence
        cited_sources = {evidence[e - 1].source for e in scope_refs}
        cited_roles = {span_by_identity[(evidence[e - 1].source, evidence[e - 1].span_id)].get('role')
                       for e in scope_refs}
        if len(cited_sources) != 1 or len(cited_roles) != 1:
            continue
        cited_source = next(iter(cited_sources))
        cited_role = next(iter(cited_roles))

        matches: list[Mapping[str, Any]] = []
        for candidate in spans:
            cand_src = int(candidate["source"])
            if cand_src != cited_source or candidate.get('role') != cited_role:
                continue
            cand_text_src = sources.get(cand_src)
            if cand_text_src is None:
                continue
            start, end = int(candidate["start"]), int(candidate["end"])
            if not 0 <= start < end <= len(cand_text_src):
                continue
            candidate_text = cand_text_src[start:end]
            candidate_key = " ".join(
                unicodedata.normalize("NFKC", candidate_text).casefold().split()
            )
            if _LEADING_LIST_ORDINAL.match(candidate_key) is None:
                continue
            if _literal_list_item_key(candidate_text, source_unit=True) == claim_key:
                matches.append(candidate)
        if len(matches) != 1:
            continue

        target = matches[0]
        target_source_id = int(target["source"])
        target_span_id = str(target["span_id"])
        target_source_text = sources[target_source_id]
        start, end = int(target["start"]), int(target["end"])

        target_index = next((
            index for index, quote in enumerate(evidence, 1)
            if quote._unit_citation and quote.source == target_source_id
            and quote.span_id == target_span_id
        ), None)
        if target_index is None:
            if len(evidence) >= EVIDENCE_CAPACITY:
                continue
            target_quote = LeanQuote(
                source=target_source_id,
                span_id=target_span_id,
                quote=target_source_text[start:end],
            )
            target_quote._unit_citation = True
            evidence.append(target_quote)
            target_index = len(evidence)
            resolved.add(target_index)
        elif target_index not in resolved:
            continue

        new_links = []
        if len(claim.evidence) == 1:
            new_links = [target_index]
        else:
            if not item_indices:
                new_links.append(target_index)
            for e in claim.evidence:
                if e in item_indices:
                    if target_index not in new_links:
                        new_links.append(target_index)
                else:
                    new_links.append(e)
            if target_index not in new_links:
                new_links.append(target_index)

        claims[claim_index - 1] = copy_claim_preserving_private(claim, update={"evidence": new_links})
        if trace is not None:
            trace.setdefault("_lean_private_citation_alignment", []).append({
                "claim_index": claim_index,
                "original_span_id": evidence[(item_indices[0] if item_indices else claim.evidence[0]) - 1].span_id,
                "resolved_span_id": target_span_id,
                "method": "unique_exact_list_item_same_source_role",
            })

    return draft.model_copy(update={"evidence": evidence, "claims": claims}), resolved


def _negative_header_for_item(unit: dict, spans: list[dict], parent_text: str, parents=None):
    local = _local_negative_header_for_item(unit, spans, parent_text)
    if local or parents is None:
        return local
    anchor_parent = parents[unit['source'] - 1]
    if not (getattr(anchor_parent, 'structurally_required', False) and getattr(anchor_parent, 'structural_scope_id', None)
            and getattr(anchor_parent, 'structural_slice_id', None) and getattr(anchor_parent, 'document_id', None) and getattr(anchor_parent, 'ingestion_run_id', None)):
        return None
    group = [(source, p) for source, p in enumerate(parents, 1)
             if p.structurally_required and p.structural_slice_id
             and p.structural_scope_id == anchor_parent.structural_scope_id
             and p.document_id == anchor_parent.document_id
             and p.ingestion_run_id == anchor_parent.ingestion_run_id]
    group.sort(key=lambda row: row[1].chunk_index)
    if any(b.chunk_index != a.chunk_index + 1 for (_, a), (_, b) in zip(group, group[1:])):
        return None
    rows = [(s, p.text[s['start']:s['end']]) for source, p in group
            for s in spans if s['source'] == source]
    marker = r'^\s*(?:\(([0-9๐-๙]+)\)|([0-9๐-๙]+)[.)])\s*'
    header = None
    ordinal = 0
    for span, text in rows:
        if span.get('role'):
            header, ordinal = None, 0
        elif re.search(r'(?:[:：]|\bto|\bfor|แก่|ต่อ|สำหรับ|เว้นแต่|ดังต่อไปนี้|ดังนี้|ต่อไปนี้)\s*$', text, re.IGNORECASE) and has_negative_proposition(text):
            header, ordinal = (span, text), 0
        else:
            item = re.match(marker, text)
            if item and header:
                number = int(item[1] or item[2])
                if number != ordinal + 1:
                    header = None
                ordinal = number
            elif starts_new_plain_block(text):
                header, ordinal = None, 0
            if span['span_id'] == unit['span_id']:
                if header and ordinal:
                    return *header, re.sub(marker, '', text)
                return None
    return None


def _local_negative_header_for_item(unit: dict, spans: list[dict], parent_text: str):
    """Only an open negative clause governing a consecutive numbered list."""
    marker = r'^\s*(?:\([0-9๐-๙]+\)|[0-9๐-๙]+[.)])\s*'
    siblings = [s for s in spans if s['source'] == unit['source']]
    position = next((i for i, s in enumerate(siblings) if s['span_id'] == unit['span_id']), None)
    if position is None or unit.get('role'):
        return None
    body = parent_text[unit['start']:unit['end']]
    current = re.match(marker, body)
    if not current:
        return None
    ordinal = int(re.search(r'[0-9๐-๙]+', current.group())[0])
    for candidate in reversed(siblings[:position]):
        text = parent_text[candidate['start']:candidate['end']]
        if candidate.get('role'):
            return None
        previous = re.match(marker, text)
        if previous:
            number = int(re.search(r'[0-9๐-๙]+', previous.group())[0])
            if number != ordinal - 1:
                return None
            ordinal = number
            continue
        if (re.search(r'(?:[:：]|\bto|\bfor|แก่|ต่อ|สำหรับ|เว้นแต่|ดังต่อไปนี้|ดังนี้|ต่อไปนี้)\s*$', text, re.IGNORECASE)
                and has_negative_proposition(text)):
            return candidate, text, re.sub(marker, '', body)
        return None
    return None


_TABLE_ROW_ID_RE = re.compile(
    r"\[Table row\s+(?P<table_id>[A-Za-z0-9_.-]+?)\.r\d+\]",
    re.IGNORECASE,
)


def _table_header_span_for_row(
    source: int,
    quote_text: str,
    spans: list[dict],
    parents: Sequence[RetrievedParentChunk],
) -> tuple[dict, str] | None:
    """Return the exact [Table header <table_id>] span governing a cited [Table row <table_id>.rN].

    Never binds another data row or a different table ID; only the matching
    header span in the same parent or its immediately preceding active parent.
    """
    match = _TABLE_ROW_ID_RE.search(quote_text or "")
    if match is None or not 1 <= source <= len(parents):
        return None
    table_id = match.group("table_id").strip()
    header_tag = f"[Table header {table_id}]".casefold()
    anchor_parent = parents[source - 1]
    candidate_sources = [source]
    if anchor_parent.document_id and anchor_parent.ingestion_run_id and (anchor_parent.chunk_index or 0) > 0:
        for idx, parent in enumerate(parents, 1):
            if (
                idx != source
                and parent.document_id == anchor_parent.document_id
                and parent.ingestion_run_id == anchor_parent.ingestion_run_id
                and parent.chunk_index == anchor_parent.chunk_index - 1
            ):
                candidate_sources.append(idx)
    for src in candidate_sources:
        parent_text = parents[src - 1].text
        for span in spans:
            if span["source"] != src:
                continue
            span_text = parent_text[span["start"]:span["end"]]
            if header_tag in span_text.casefold():
                return span, span_text
    return None


def _pair_boundary_spans(draft: LeanDraft, valid: set[int], spans: list[dict],
                         parents: Sequence[RetrievedParentChunk], *, trace: dict | None) -> tuple[LeanDraft, set[int]]:
    """Acquire a missing physical half of a cited clause, never invent a quote.

    Only direct, server-resolved unit references qualify. Lexical overlap is an
    acquisition hint; deterministic checks and the reviewer still prove facts.
    """
    from app.utils.text_normalization import semantic_terms

    units = {source: [s for s in spans if s['source'] == source] for source in range(1, len(parents) + 1)}
    pairs = []
    literal_boundary_pairs = set()
    for source, parent in enumerate(parents, 1):
        # A literal sentence can span blank-line units without ending in an
        # obvious dangling connector. Join only adjacent non-structural prose;
        # each claim below must itself cross this exact boundary verbatim.
        for head, tail in zip(units[source], units[source][1:]):
            head_text = parent.text[head['start']:head['end']]
            tail_text = parent.text[tail['start']:tail['end']]
            if (not head.get('role') and not tail.get('role')
                    and not re.search(r'[.!?。;:]\s*$', head_text)
                    and not starts_new_plain_block(tail_text)
                    and not re.search(r'\[/?Table\b', head_text + tail_text)):
                pairs.append((head, head_text, tail, tail_text))
        if not units[source] or not parent.document_id or not parent.ingestion_run_id:
            continue
        head = units[source][-1]
        head_text = parent.text[head['start']:head['end']]
        enumeration_tail = (has_incomplete_enumeration_tail(parent.text)
                            and not re.search(r'[.!?。;:]\s*$', head_text))
        if head.get('role') or not (incomplete_fragment_reason(head_text) or enumeration_tail):
            continue
        following = [i for i, p in enumerate(parents, 1) if p.document_id == parent.document_id
            and p.ingestion_run_id == parent.ingestion_run_id and p.chunk_index == parent.chunk_index + 1
            and units[i]]
        if len(following) != 1:
            continue
        tail = units[following[0]][0]
        tail_parent = parents[following[0] - 1]
        tail_text = tail_parent.text[tail['start']:tail['end']]
        if tail.get('role') or starts_new_plain_block(tail_text):
            continue
        pairs.append((head, head_text, tail, tail_text))
        if enumeration_tail:
            literal_boundary_pairs.add((head['span_id'], tail['span_id']))
    evidence = list(draft.evidence)
    valid = set(valid)
    claims = []
    for ordinal, claim in enumerate(draft.claims, 1):
        links = list(claim.evidence)
        added_auto_refs: set[int] = set()
        claim_terms = set(semantic_terms(claim.text)) if pairs else set()
        for head, head_text, tail, tail_text in pairs:
            if (head['source'] == tail['source']
                    or (head['span_id'], tail['span_id']) in literal_boundary_pairs):
                combined = quote_key(head_text + ' ' + tail_text)
                boundary = len(quote_key(head_text))
                margin = min(12, boundary, len(combined) - boundary)
                crossing_window = combined[boundary - margin : boundary + margin]
                claim_key = quote_key(claim.text)
                if not (any(m.start() < boundary - 12 and m.end() > boundary + 12
                           for m in quote_occurrences(claim.text, combined))
                        or (margin >= 8 and crossing_window in claim_key)):
                    continue
            addresses = {evidence[i - 1].span_id for i in links if i in valid and evidence[i - 1]._unit_citation}
            if not addresses.intersection((head['span_id'], tail['span_id'])):
                continue
            h, t = set(semantic_terms(head_text)), set(semantic_terms(tail_text))
            meaningful = lambda terms: {term for term in terms if len(term) >= 2 or term.isdigit()}
            if not (claim_terms & meaningful(h - t) and claim_terms & meaningful(t - h)):
                continue
            pair_links = []
            missing = [unit for unit in (head, tail) if not any(i in valid and q._unit_citation
                and q.source == unit['source'] and q.span_id == unit['span_id'] for i, q in enumerate(evidence, 1))]
            if len(evidence) + len(missing) > EVIDENCE_CAPACITY:
                continue
            for unit, text in ((head, head_text), (tail, tail_text)):
                index = next((i for i, q in enumerate(evidence, 1) if i in valid and q._unit_citation
                    and q.source == unit['source'] and q.span_id == unit['span_id']), None)
                if index is None:
                    quote = LeanQuote(source=unit['source'], span_id=unit['span_id'], quote=text)
                    quote._unit_citation = True
                    evidence.append(quote)
                    index = len(evidence)
                    valid.add(index)
                pair_links.append(index)
            at = next(i for i, link in enumerate(links) if link in pair_links)
            links = [*links[:at], *pair_links, *(link for link in links[at:] if link not in pair_links)]
            links = list(dict.fromkeys(links))
            if trace is not None:
                trace.setdefault('_lean_private_boundary_span_pairs', []).append({
                    'claim_index': ordinal, 'spans': [head['span_id'], tail['span_id']],
                    'reason': 'adjacent_active_clause_with_two_sided_overlap'})
        for link in list(links):
            quote = evidence[link - 1]
            if not quote._unit_citation:
                continue
            header_pair = _table_header_span_for_row(quote.source, quote.quote, spans, parents)
            if not header_pair:
                continue
            header_span, header_text = header_pair
            index = next(
                (
                    i for i, q in enumerate(evidence, 1)
                    if i in valid and q.span_id == header_span["span_id"] and q.source == header_span["source"]
                ),
                None,
            )
            if index is None and len(evidence) < EVIDENCE_CAPACITY:
                q = LeanQuote(source=header_span["source"], span_id=header_span["span_id"], quote=header_text)
                q._unit_citation = True
                evidence.append(q)
                index = len(evidence)
                valid.add(index)
            if index is not None and index not in links:
                links.append(index)
                added_auto_refs.add(index)
                if trace is not None:
                    trace.setdefault("lean_table_header_bindings", []).append({
                        "claim_index": ordinal,
                        "header_span": header_span["span_id"],
                        "row_span": quote.span_id,
                    })
        if has_negative_proposition(claim.text):
            for link in list(links):
                quote = evidence[link - 1]
                unit = next((s for s in spans if s['source'] == quote.source and s['span_id'] == quote.span_id), None)
                governed = (_negative_header_for_item(unit, spans, parents[quote.source - 1].text, parents)
                            if unit and quote._unit_citation else None)
                if not governed:
                    continue
                header, header_text, _ = governed
                index = next((i for i, q in enumerate(evidence, 1)
                              if i in valid and q.span_id == header['span_id'] and q.source == header['source']), None)
                if index is None and len(evidence) < EVIDENCE_CAPACITY:
                    q = LeanQuote(source=header['source'], span_id=header['span_id'], quote=header_text)
                    q._unit_citation = True
                    evidence.append(q)
                    index = len(evidence)
                    valid.add(index)
                if index is not None and index not in links:
                    links.append(index)
                    added_auto_refs.add(index)
                    if trace is not None:
                        trace.setdefault('lean_negative_header_bindings', []).append({
                            'claim_index': ordinal, 'header_span': header['span_id'], 'item_span': unit['span_id']})
        claims.append(copy_claim_preserving_private(
            claim, update={'evidence': links}, extra_auto_linked=added_auto_refs,
        ))
    return draft.model_copy(update={'evidence': evidence, 'claims': claims}), valid


def thai_word_numbers(text: str) -> set[str]:
    text = normalize_thai_pdf_pua(text or "")
    if not _THAI_NUMBER_WORD.search(text):
        return set()
    from pythainlp.tokenize import word_tokenize
    from pythainlp.util import thaiword_to_num

    found: set[str] = set()
    run: list[str] = []
    for token in [*word_tokenize(text, engine="newmm", keep_whitespace=True), ""]:
        if token and _THAI_NUMBER_WORD.fullmatch(token):
            run.append(token)
            continue
        if run:
            try:
                found.add(str(Decimal(thaiword_to_num("".join(run))).normalize()))
            except (ValueError, KeyError, IndexError):
                pass
            run = []
    return found


def _adjacent_fragment_spans(first: LeanQuote, second: LeanQuote, parents: Sequence[RetrievedParentChunk]) -> bool:
    """A grammatical continuation needs server-owned physical adjacency."""
    left = re.fullmatch(r's(\d+)\.b(\d+)', first.span_id or '')
    right = re.fullmatch(r's(\d+)\.b(\d+)', second.span_id or '')
    if not left or not right or int(left[1]) != first.source or int(right[1]) != second.source:
        return False
    if first.source == second.source:
        return int(right[2]) == int(left[2]) + 1
    a, b = parents[first.source - 1], parents[second.source - 1]
    return bool(a.ingestion_run_id and a.document_id == b.document_id
        and a.ingestion_run_id == b.ingestion_run_id and b.chunk_index == a.chunk_index + 1
        and int(right[2]) == 1 and a.text.rstrip().endswith(first.quote.rstrip()))


_COLLABORATION_ASSERTION = re.compile(
    r'จัดทำร่วมกับ|ร่วมจัดทำ(?:กับ)?|โดยความร่วมมือกับ|บูรณาการร่วมกับ|ร่วมมือกับ|ร่วมกัน|'
    r'\b(?:in collaboration with|jointly(?:\s+with)?|co[- ]authored(?:\s+with)?|in partnership with)\b',
    re.IGNORECASE,
)
_COLLABORATION_EVIDENCE = re.compile(
    r'ร่วมกับ|ร่วมจัดทำ|ความร่วมมือ|ร่วมมือ|บูรณาการร่วม|คณะทำงานร่วม|ร่วมกัน|'
    r'\b(?:jointly|collaboration|co[- ]authored|in partnership with)\b', re.IGNORECASE,
)


_CROSS_LINGUAL_CAUSAL_EVIDENCE_RE = re.compile(
    r"อันเนื่องจาก|เนื่องจาก|เพราะว่า|เพราะ|เหตุจาก|สาเหตุ|ส่งผลให้|ทำให้|จึง|ดังนั้น|เพื่อ|ผลจาก|"
    r"\b(?:because(?:\s+of)?|since|due\s+to|therefore|thus|hence|consequently|"
    r"as\s+a\s+result|results?\s+in|resulting\s+in|leads?\s+to|causes?|caused\s+by|"
    r"so\s+that|in\s+order\s+to|reason)\b",
    re.IGNORECASE,
)


def _causal_clauses_support_status(text: str, quotes: Sequence[str]) -> tuple[bool, bool]:
    """Necessary lexical support for each cause plus cross-lingual delegation status."""
    if not CAUSAL_CONNECTOR.search(text):
        return True, False
    if any(quote_key(text) in quote_key(quote) for quote in quotes):
        return True, False
    from app.utils.text_normalization import semantic_terms

    function_words = {
        'the', 'a', 'an', 'of', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'to', 'in', 'on', 'at', 'for', 'by', 'with', 'from', 'as', 'that', 'which',
        'will', 'would', 'can', 'could', 'may', 'might', 'should', 'must', 'have', 'has', 'had',
        'การ', 'ความ', 'ที่', 'ซึ่ง', 'เป็น', 'มี', 'จะ', 'ได้', 'ให้', 'ทำให้', 'เกิด', 'ทำให้เกิด',
        'ดำเนินการ', 'อาจ', 'สามารถ', 'ต้อง', 'โดย', 'ใน', 'ของ', 'และ', 'หรือ', 'อย่าง', 'เช่น',
    }
    terms = lambda value: set(semantic_terms(value)) - function_words
    # Keep distinct sentences/clauses separate rather than assembling a cause
    # from words scattered across the retrieved unit or unrelated parent text.
    sentences = lambda value: re.split(
        r'[;\r\n]|(?<=[.!?。])\s+|ในขณะที่|ขณะที่|อย่างไรก็ตาม|\b(?:whereas|while|however)\b',
        value,
        flags=re.IGNORECASE,
    )
    support = []
    for quote in quotes:
        for sentence in sentences(quote):
            connectors = list(CAUSAL_CONNECTOR.finditer(sentence))
            if connectors:
                for i, marker in enumerate(connectors):
                    stop = connectors[i + 1].start() if i + 1 < len(connectors) else len(sentence)
                    support.append((terms(sentence[:marker.start()]), terms(sentence[marker.end():stop]), True))
            else:
                support.append((set(), terms(sentence), False))
    requires_semantic_review = False
    for sentence in sentences(text):
        connectors = list(CAUSAL_CONNECTOR.finditer(sentence))
        for i, marker in enumerate(connectors):
            stop = connectors[i + 1].start() if i + 1 < len(connectors) else len(sentence)
            cause_raw = sentence[marker.end():stop]
            cause = terms(cause_raw)
            effect = terms(sentence[:marker.start()])
            explicit_for_effect = any(explicit and effect <= premise
                                      for premise, _, explicit in support)
            if cause and any(cause <= explanation and (
                    bool((effect - cause) & premise) if explicit else
                    not explicit_for_effect and bool(cause - effect))
                    for premise, explanation, explicit in support):
                continue
            cause_thai = _has_thai_script(cause_raw)
            opposite = [q for q in quotes if q and _has_thai_script(q) != cause_thai]
            if cause and opposite and any(_CROSS_LINGUAL_CAUSAL_EVIDENCE_RE.search(q) for q in opposite):
                cause_nums = _all_numeric_tokens(cause_raw)
                opp_nums = {tok for q in opposite for tok in _all_numeric_tokens(q)}
                if cause_nums <= opp_nums:
                    requires_semantic_review = True
                    continue
            return False, False
    return True, requires_semantic_review


def _causal_clauses_supported(text: str, quotes: Sequence[str]) -> bool:
    """Necessary lexical support for each cause, not a semantic verdict.

    Match the explanation itself within one cited clause. Shared effect terms
    or an unrelated causal marker elsewhere in a unit cannot supply it. The
    reviewer must still verify causality, participants and scope after this gate.
    """
    return _causal_clauses_support_status(text, quotes)[0]


def _governed_negative_fragment_supported(fragment: str, header: str, body: str) -> bool:
    """Necessary lexical support within a proven governing clause, not a verdict.

    Only a matching open negative predicate may introduce the target. Grammatical
    case classifiers are ignored; all substantive target terms must be in the
    cited child. The reviewer still checks every restriction and exception.
    """
    from app.utils.text_normalization import semantic_terms
    for prefix in negative_proposition_fragments(quote_key(header.rstrip(':： '))):
        if not fragment.startswith(prefix):
            continue
        suffix = fragment[len(prefix):].strip()
        terms = set(semantic_terms(suffix)) - {'กรณี', 'case', 'cases', 'of', 'the', 'a', 'an'}
        if terms and (_is_entity_in_text(suffix, body)
                      or len(terms) >= 2 and terms.issubset(set(semantic_terms(body)))):
            return True
    return False


def _normalize_ordinal_token(token: str) -> str:
    cleaned = token.strip()
    try:
        return str(Decimal(cleaned).normalize())
    except Exception:
        return cleaned.lower()


def _has_thai_script(text: str) -> bool:
    return bool(re.search(r"[\u0e00-\u0e7f]", text or ""))


EN_GENERIC_ENTITY_TERMS = frozenset({
    "data", "personal", "sensitive", "biometric", "public", "private", "general",
    "official", "national", "central", "local", "primary", "secondary", "annual",
    "technical", "safety", "security", "inspection", "operational", "operating",
    "regulatory", "statutory", "legal", "administrative", "financial", "medical",
    "emergency", "mandatory", "minimum", "maximum", "standard", "internal", "external",
    "competent", "designated", "authorized", "authorised", "relevant", "applicable",
    "controller", "controllers", "processor", "processors", "officer", "officers",
    "authority", "authorities", "committee", "committees", "commission", "council",
    "board", "office", "agency", "agencies", "department", "ministry", "government",
    "state", "organization", "organisation", "organizations", "organisations",
    "institution", "institutions", "entity", "entities", "body", "unit", "division",
    "bureau", "secretariat", "center", "centre", "fund", "bank", "court", "tribunal",
    "operator", "operators", "provider", "providers", "recipient", "recipients",
    "applicant", "applicants", "visitor", "visitors", "escort", "escorts", "staff",
    "personnel", "employee", "employees", "employer", "employers", "worker", "workers",
    "member", "members", "owner", "owners", "subject", "subjects", "party", "parties",
    "individual", "individuals", "person", "persons", "user", "users", "customer", "customers",
    "regulation", "regulations", "rule", "rules", "law", "laws", "act", "policy",
    "policies", "guideline", "guidelines", "manual", "procedure", "procedures",
    "system", "systems", "service", "services", "record", "records", "report", "reports",
    "area", "areas", "zone", "zones", "facility", "facilities", "equipment",
    "tour", "tours", "period", "schedule", "limit", "limits", "threshold", "fee", "fees",
    "protection", "director", "directors", "executive", "audit", "risk", "governance",
    "compliance", "disclosure", "management", "administration", "supervision",
    "enforcement", "appeal", "expert", "advisory", "subcommittee", "secretary",
    "chairman", "president", "commissioner", "auditor", "counsel", "representative",
    "association", "foundation", "institute", "university", "hospital", "school",
    "commercial", "industrial", "environmental", "finance", "financial", "justice",
    "health", "education", "foreign", "affairs", "trade", "investment", "framework",
    "structure", "mechanism", "method", "model", "code", "order", "decree",
    "notification", "announcement", "directive", "circular", "charter", "statute",
    "amendment", "schedule", "annex", "chapter", "section", "article", "clause",
    "paragraph", "item", "part", "title", "company", "enterprise", "parent",
    "subsidiary", "affiliate", "joint", "venture", "shareholder", "shareholders",
    "right", "rights", "duty", "duties", "obligation", "obligations", "consent",
    "exemption", "exemptions", "exception", "exceptions", "prohibition", "penalty",
    "penalties", "liability", "notice", "application", "registration", "license",
    "licence", "permit", "approval", "review", "verification", "certification",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "quarter", "fiscal", "calendar", "buddhist", "era", "phase", "stage", "tier",
    "level", "category", "class", "criteria", "criterion", "requirement", "condition",
    "provision", "measure", "plan", "strategy", "program", "programme", "project",
    "operation", "process", "specification", "parameter", "formula", "equation",
    "value", "unit", "range", "capacity", "total", "average", "rate", "ratio",
    "percent", "percentage", "index", "day", "days", "week", "weeks", "month",
    "months", "year", "years", "hour", "hours",
    "of", "the", "a", "an", "for", "and", "or", "in", "on", "to", "by", "with", "under",
})

EN_INSTITUTIONAL_TO_THAI_CUES: dict[str, str] = {
    "ministry": r"กระทรวง",
    "department": r"กรม",
    "bureau": r"สำนัก",
    "office": r"สำนักงาน",
    "commission": r"คณะกรรมการ",
    "committee": r"คณะกรรมการ",
    "board": r"คณะกรรมการ",
    "council": r"สภา",
    "court": r"ศาล",
    "tribunal": r"ศาล",
    "bank": r"ธนาคาร",
    "university": r"มหาวิทยาลัย",
    "hospital": r"โรงพยาบาล",
    "institute": r"สถาบัน",
    "association": r"สมาคม",
    "foundation": r"มูลนิธิ",
    "authority": r"(?:หน่วยงาน|องค์กร|สำนักงาน|การไฟฟ้า|การประปา|กรม|คณะกรรมการ)",
    "agency": r"(?:หน่วยงาน|องค์กร|สำนักงาน|การไฟฟ้า|การประปา|กรม|คณะกรรมการ)",
}


def is_supported_cross_lingual_generic_english_entity(
    entity: str, quote_texts: Sequence[str]
) -> bool:
    """Permit generic English descriptive/institutional nouns over Thai evidence when Thai institutional cues match."""
    stripped = (entity or "").strip()
    if (
        not stripped
        or not quote_texts
        or not any(_has_thai_script(q) for q in quote_texts)
        or _has_thai_script(stripped)
        or re.search(r"[^A-Za-z\s'-]", stripped)
    ):
        return False
    if re.search(r"\b[A-Z]{2,}\b", stripped) or re.search(
        r"\b(?:corp|corporation|inc|incorporated|ltd|limited|llc|plc|gmbh|mr|mrs|ms|dr|prof)\b\.?",
        stripped,
        re.IGNORECASE,
    ):
        return False
    tokens = [tok.casefold() for tok in re.findall(r"[A-Za-z]+", stripped)]
    if not tokens or not all(tok in EN_GENERIC_ENTITY_TERMS for tok in tokens):
        return False
    for tok in tokens:
        cue_pat = EN_INSTITUTIONAL_TO_THAI_CUES.get(tok)
        if cue_pat and not any(re.search(cue_pat, q) for q in quote_texts):
            return False
    return True


def _all_numeric_tokens(text: str) -> set[str]:
    return numbers(text) | thai_word_numbers(text) | english_word_numbers(text)


_NEGATIVE_CLAUSE_LINKS = frozenset({
    "และ", "แต่", "เว้นแต่", "ซึ่ง", "โดย", "เพื่อ", "รวมถึง", "รวมทั้ง", "เมื่อ", "หาก", "ถ้า",
})


def _expand_be_ce_years(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for tok in tokens:
        if len(tok) == 4 and tok.isdigit():
            year = int(tok)
            if 2400 <= year <= 2700:
                expanded.add(str(year - 543))
            elif 1900 <= year <= 2200:
                expanded.add(str(year + 543))
    return expanded


def _same_clause_negative_numbers(quotes: Sequence[str], *, target_is_thai: bool) -> set[str]:
    nums: set[str] = set()
    for quote in quotes:
        for block in re.split(r"\n\s*\n|[;|]+", quote or ""):
            normalized = " ".join(block.split())
            for clause in re.split(r"(?<=[.!?])\s+|[:,()\[\]]", normalized):
                if not clause.strip():
                    continue
                if _has_thai_script(clause):
                    from pythainlp.tokenize import word_tokenize

                    sub_clauses: list[str] = []
                    start = 0
                    offset = 0
                    for token in word_tokenize(clause, engine="newmm", keep_whitespace=True):
                        if token in _NEGATIVE_CLAUSE_LINKS and offset > start:
                            sub_clauses.append(clause[start:offset])
                            start = offset
                        offset += len(token)
                    sub_clauses.append(clause[start:])
                else:
                    sub_clauses = [clause]
                for sub in sub_clauses:
                    if bool(_has_thai_script(sub)) != target_is_thai and has_explicit_negation(sub):
                        nums.update(_all_numeric_tokens(sub))
    return _expand_be_ce_years(nums)


def _cross_lingual_negative_supported(
    proposition: str, negative_support: Sequence[str], quotes: Sequence[str] = (),
) -> bool:
    """Delegate translated negative propositions to semantic review only when cited text carries opposite-script negative polarity."""
    prop_thai = _has_thai_script(proposition)
    opposite = [sup for sup in negative_support if sup and _has_thai_script(sup) != prop_thai]
    if not opposite:
        return False
    prop_nums = _all_numeric_tokens(proposition)
    if not prop_nums:
        return True
    opposite_nums = _expand_be_ce_years({tok for sup in opposite for tok in _all_numeric_tokens(sup)})
    if quotes:
        opposite_nums.update(_same_clause_negative_numbers(quotes, target_is_thai=prop_thai))
    return prop_nums <= opposite_nums and bool(prop_nums & opposite_nums)


_EXCEPTION_POLARITY_RE = re.compile(
    r"\b(?:unless|except(?:\s+(?:where|when|if))?|exempt(?:ed|ion)?\s+from)\b|เว้นแต่",
    re.IGNORECASE,
)
_NEG_PARAPHRASE_STOPWORDS = frozenset({
    "not", "no", "never", "neither", "nor", "without", "unless", "except", "exempt",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "by", "with", "from", "as",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "shall", "should", "must", "may", "might", "can", "could",
    "will", "would", "if", "when", "where", "that", "which", "who", "this", "these",
    "those", "it", "its", "such", "required", "applicable", "apply", "applies",
    "ไม่", "มิได้", "ไม่ได้", "ไม่ต้อง", "ไม่สามารถ", "ไม่ควร", "ไม่อาจ", "ห้าม", "ยกเว้น", "เว้นแต่", "การ", "ความ", "ที่", "ซึ่ง", "อัน",
    "เป็น", "คือ", "มี", "ได้", "จะ", "ต้อง", "ควร", "อาจ", "สามารถ", "ให้", "มา", "ไป",
    "อยู่", "ไว้", "ด้วย", "โดย", "ใน", "ของ", "แก่", "ต่อ", "กับ", "และ", "หรือ", "แต่",
    "หาก", "ถ้า", "เมื่อ", "กรณี", "กรณีที่", "ในกรณีที่", "เนื่องจาก", "เพราะ", "ว่า",
    "นี้", "นั้น", "ดังกล่าว", "อย่าง", "เช่น", "ตาม", "เพื่อ", "สำหรับ", "ใช้", "มาใช้",
    "ทำ", "ทำให้", "เกิด", "ทำให้เกิด", "ดำเนินการ", "ท่าน", "ของท่าน",
})


def _exception_polarity_fragments(text: str) -> tuple[str, ...]:
    """Extract explicit exception clauses (`unless`, `except`, `เว้นแต่`) from normalized text."""
    fragments: list[str] = []
    for block in re.split(r"\n\s*\n|[;|]+", text or ""):
        normalized = " ".join(block.split())
        for clause in re.split(r"(?<=[.!?])\s+", normalized):
            for match in _EXCEPTION_POLARITY_RE.finditer(clause):
                fragments.append(clause[match.start():].strip())
    return tuple(fragments)


def _conditional_negated_clauses(raw_text: str) -> tuple[str, ...]:
    """Extract subclauses where a conditional antecedent ends in a negative predicate."""
    from app.services.refusal_utils import _NEGATION_MARKER_RE

    units: list[str] = []
    for block in re.split(r"\n\s*\n|[;|]+", unicodedata.normalize("NFKC", raw_text or "")):
        normalized = " ".join(block.split())
        for sentence in re.split(r"(?<=[.!?])\s+", normalized):
            for sub in re.split(
                r"\b(?:and|or|but|however)\b|และ|แต่|หรือ|อย่างไรก็ตาม",
                sentence,
                flags=re.IGNORECASE,
            ):
                candidate = sub.strip()
                if not candidate or not _NEGATION_MARKER_RE.search(candidate):
                    continue
                match = re.search(
                    r"(?:ในกรณีที่|กรณีที่|หาก|ถ้า|\bif\b|\bwhen\b|\bwhere\b).{2,140}?"
                    r"(?:ไม่\s*(?:เพียงพอ|เหมาะสม|ได้|มี|ครบ|เกิน)|\bnot\s+[a-z]{3,})",
                    candidate,
                    re.IGNORECASE,
                )
                if match:
                    units.append(match.group(0).strip())
    return tuple(units)


_THAI_BOUNDARY_AFFIX_STOPWORDS = (
    "ใน", "ที่", "ของ", "จาก", "กับ", "โดย", "เมื่อ", "และ", "หรือ", "แต่",
    "ได้", "จะ", "ว่า", "ให้", "ไว้", "อยู่", "มา", "ไป", "แก่", "ต่อ", "เพื่อ",
)


def _term_matches_support(term: str, sup_terms: set[str]) -> bool:
    if term in sup_terms:
        return True
    if term.isascii() and len(term) >= 5:
        return any(s.isascii() and len(s) >= 5 and s[:5] == term[:5] for s in sup_terms)
    if _has_thai_script(term):
        # Thai `newmm` tokenization can split a compound differently when an
        # adjacent function word is attached (e.g. "นำทาง" + "ใน" -> "นำ", "ทางใน").
        # Permit ONLY exact token match or prefix/suffix alignment against a Thai
        # token already in `sup_terms`, optionally stripping one leading/trailing
        # Thai function affix (never arbitrary middle substrings).
        candidates = [term]
        for affix in _THAI_BOUNDARY_AFFIX_STOPWORDS:
            if term.endswith(affix) and len(term) - len(affix) >= 2:
                candidates.append(term[:-len(affix)])
            if term.startswith(affix) and len(term) - len(affix) >= 2:
                candidates.append(term[len(affix):])
        thai_sup = [s for s in sup_terms if _has_thai_script(s)]
        for cand in candidates:
            if cand in sup_terms:
                return True
            if len(cand) >= 2 and any(
                len(s) > len(cand) and (s.startswith(cand) or s.endswith(cand))
                for s in thai_sup
            ):
                return True
    return False


_UNIVERSAL_UNCONDITIONAL_NEGATION_RE = re.compile(
    r"\b(?:never|in\s+all\s+cases|always\s+exempt|under\s+no\s+circumstances)\b|"
    r"ไม่เคย|ในทุกกรณี|ทุกกรณี|โดยไม่มีข้อยกเว้น",
    re.IGNORECASE,
)


def _split_same_script_clauses(text: str) -> list[str]:
    """Split text on punctuation and independent Thai whitespace clause starters."""
    parts: list[str] = []
    for raw_seg in re.split(r"\n\s*\n|[;|]+|(?<=[.!?])\s+", text or ""):
        seg = raw_seg.strip()
        if not seg:
            continue
        if not _has_thai_script(seg):
            parts.append(seg)
            continue
        from pythainlp.tokenize import word_tokenize

        offset = 0
        split_offsets: list[int] = []
        saw_ws = False
        prev_non_ws = ""
        for token in word_tokenize(seg, engine="newmm", keep_whitespace=True):
            if token.isspace():
                saw_ws = True
            else:
                if (
                    saw_ws
                    and token in _THAI_INDEPENDENT_CLAUSE_STARTERS
                    and prev_non_ws not in _THAI_PRE_CLAUSE_CONTINUERS
                ):
                    split_offsets.append(offset)
                prev_non_ws = token
                saw_ws = False
            offset += len(token)
        if not split_offsets:
            parts.append(seg)
            continue
        start = 0
        for cut in split_offsets:
            sub = seg[start:cut].strip()
            if sub:
                parts.append(sub)
            start = cut
        tail = seg[start:].strip()
        if tail:
            parts.append(tail)
    return parts


def _same_script_negative_paraphrase_supported(
    proposition: str,
    claim_text: str,
    negative_support: Sequence[str],
    quotes: Sequence[str],
) -> bool:
    """Delegate same-script negative paraphrases to semantic review when bounded polarity fragments match."""
    from app.utils.text_normalization import semantic_terms

    prop_thai = _has_thai_script(proposition)
    neg_only_support = [sup for sup in negative_support if sup and _has_thai_script(sup) == prop_thai]
    support_pool = list(neg_only_support)
    for quote in quotes:
        support_pool.extend(
            frag for frag in _exception_polarity_fragments(quote_key(quote))
            if frag and _has_thai_script(frag) == prop_thai
        )
        support_pool.extend(
            unit for unit in _conditional_negated_clauses(quote)
            if unit and _has_thai_script(unit) == prop_thai
        )
    if not support_pool:
        return False

    prop_terms = {
        t for t in semantic_terms(proposition)
        if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
    }
    if len(prop_terms) >= 2:
        target_terms = prop_terms
        target_nums = _all_numeric_tokens(proposition)
    else:
        claim_units = _conditional_negated_clauses(claim_text)
        prop_compact = quote_key(proposition)
        enclosing = next(
            (unit for unit in claim_units if prop_compact in quote_key(unit) or quote_key(unit) in prop_compact),
            None,
        )
        if enclosing is None:
            qk_claim = quote_key(claim_text)
            clauses = [s.strip() for s in re.split(r"[;\r\n]|(?<=[.!?])\s+", qk_claim) if s.strip()]
            enclosing = next((s for s in clauses if prop_compact in s), qk_claim)
        target_terms = {
            t for t in semantic_terms(enclosing)
            if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
        }
        if len(target_terms) < 2:
            return False
        target_nums = _all_numeric_tokens(enclosing)

    def _match_term(term: str, s_terms: set[str], s_nums: set[str]) -> bool:
        if _term_matches_support(term, s_terms):
            return True
        if s_nums:
            t_nums = _all_numeric_tokens(term)
            if t_nums and t_nums <= s_nums:
                return True
        return False

    for sup in support_pool:
        sup_nums = _all_numeric_tokens(sup)
        if not target_nums <= sup_nums:
            continue
        sup_terms = {
            t for t in semantic_terms(sup)
            if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
        }
        matched = sum(1 for t in target_terms if _match_term(t, sup_terms, sup_nums))
        if matched >= 2 and (matched / len(target_terms)) >= 0.75:
            return True

    claim_all_terms = {
        t for t in semantic_terms(claim_text)
        if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
    }
    claim_all_nums = _all_numeric_tokens(claim_text)
    # Branch A: Reordered explicit exception clauses (`except`/`unless`/`เว้นแต่`)
    # where the claim fronts or paraphrases the exception while preserving its
    # restrictive condition (universal unconditional claims remain blocked).
    if not _UNIVERSAL_UNCONDITIONAL_NEGATION_RE.search(claim_text or ""):
        for quote in quotes:
            qk_quote = quote_key(quote)
            for sent in re.split(r"\n\s*\n|[;|]+|(?<=[.!?])\s+", qk_quote):
                sent = sent.strip()
                if not sent or _has_thai_script(sent) != prop_thai:
                    continue
                exc_frags = _exception_polarity_fragments(sent)
                if not exc_frags:
                    continue
                exc_terms = {
                    t for frag in exc_frags
                    for t in semantic_terms(frag)
                    if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
                }
                if not exc_terms or not any(_match_term(t, claim_all_terms, claim_all_nums) for t in exc_terms):
                    continue
                sent_nums = _all_numeric_tokens(sent)
                if not target_nums <= sent_nums:
                    continue
                sent_terms = {
                    t for t in semantic_terms(sent)
                    if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
                }
                matched_sent = sum(1 for t in target_terms if _match_term(t, sent_terms, sent_nums))
                if matched_sent >= 2 and (matched_sent / len(target_terms)) >= 0.75:
                    return True
                if (
                    len(target_terms) >= 1
                    and matched_sent == len(target_terms)
                    and sum(1 for t in claim_all_terms if _match_term(t, sent_terms, sent_nums)) >= 2
                ):
                    return True

        if len(quotes) > 1:
            joined_quotes = " ".join(quote_key(q) for q in quotes if q)
            if (
                joined_quotes
                and _has_thai_script(joined_quotes) == prop_thai
                and (
                    _EXCEPTION_POLARITY_RE.search(joined_quotes)
                    or re.search(r"ไม่ใช้บังคับ|\b(?:does|do|shall)\s+not\s+apply\b|\bexempt\b", joined_quotes, re.IGNORECASE)
                )
            ):
                joined_nums = _all_numeric_tokens(joined_quotes)
                if target_nums <= joined_nums:
                    joined_terms = {
                        t for t in semantic_terms(joined_quotes)
                        if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
                    }
                    exc_pool = _exception_polarity_fragments(joined_quotes)
                    exc_terms_j = {
                        t for frag in exc_pool
                        for t in semantic_terms(frag)
                        if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
                    }
                    has_exc_overlap = (
                        any(_match_term(t, claim_all_terms, claim_all_nums) for t in exc_terms_j)
                        if exc_terms_j else True
                    )
                    if has_exc_overlap:
                        matched_j = sum(1 for t in target_terms if _match_term(t, joined_terms, joined_nums))
                        if matched_j >= 2 and (matched_j / len(target_terms)) >= 0.75:
                            return True

    # Branch B: Reordered negative clauses or multi-span table/header joins where
    # the negative predicate appears inside one cited unit/sentence and the
    # remaining target context is in the same sentence or paired cited unit.
    if neg_only_support:
        sup_pairs = []
        for sup in neg_only_support:
            s_terms = {
                t for t in semantic_terms(sup)
                if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
            }
            s_nums = _all_numeric_tokens(sup)
            if any(_match_term(t, s_terms, s_nums) for t in target_terms) and (
                not target_nums or bool(target_nums & s_nums)
            ):
                sup_pairs.append(sup)
        if sup_pairs:
            quote_norm = " ".join(quote_key(q) for q in quotes)
            scope_candidates = (
                [quote_norm]
                if len(quotes) > 1
                else _split_same_script_clauses(
                    quote_key(quotes[0], preserve_thai_spaces=True)
                )
            )
            for scope_text in scope_candidates:
                qk_scope_text = quote_key(scope_text)
                if len(quotes) == 1 and not any(
                    quote_key(sup) in qk_scope_text
                    or all(t in qk_scope_text for t in semantic_terms(sup) if len(t) >= 2)
                    for sup in sup_pairs
                ):
                    continue
                scope_nums = _all_numeric_tokens(scope_text)
                if not target_nums <= scope_nums:
                    continue
                scope_terms = {
                    t for t in semantic_terms(scope_text)
                    if len(t) >= 2 and t not in _NEG_PARAPHRASE_STOPWORDS
                }
                matched_scope = sum(1 for t in target_terms if _match_term(t, scope_terms, scope_nums))
                if matched_scope >= 2 and (matched_scope / len(target_terms)) >= 0.75:
                    return True

    return False


_INLINE_LIST_ORDINAL_RE = re.compile(
    r"(?:^|[\n:;]|(?<=\s))\s*(?:(\()(\d{1,2})\)|(\d{1,2})\s*([.)]))\s*(?=\S)"
)
_DOC_ID_PHRASE_RE = re.compile(
    r"(?:(?:มาตรฐาน|ประกาศ|ระเบียบ|คำสั่ง|เอกสาร|คู่มือ|พระราชบัญญัติ|พ\.?\s*ร\.?\s*บ\.?|ฉบับ|เล่ม|ที่|เลขที่|"
    r"standard|document|directive|policy|manual|regulation|order|act|file|code|doc|no\.?)\s*[:#\-]?\s*(\d{1,6}))"
    r"|(?:([A-Za-z0-9\u0e00-\u0e7f._-]*\d{1,6}[A-Za-z0-9\u0e00-\u0e7f._-]*\.(?:pdf|docx?|txt|csv|xlsx?|md))\b)",
    re.IGNORECASE,
)
_BULLET_COUNT_EN_RE = re.compile(
    r"\b(\d+|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:items?|types?|categories|conditions?|requirements?|cases?|methods?|steps?|levels?|rules?|exceptions?|ways?|factors?|criteria|points?)\b",
    re.IGNORECASE,
)
_BULLET_COUNT_TH_RE = re.compile(
    r"(?:มี|จำนวน|ทั้งหมด|ทั้งสิ้น)?\s*(\d+|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ)\s*"
    r"(?:ข้อ|ประการ|ประเภท|รายการ|กรณี|วิธี|ขั้นตอน|ระดับ|ด้าน|ส่วน|เงื่อนไข|หลักเกณฑ์|ข้อยกเว้น|ปัจจัย|เรื่อง)"
)
_BULLET_LINE_RE = re.compile(
    r"^\s*(?:[-•●▪◦*]|\((?:[0-9๐-๙]{1,2}|[a-zA-Zก-ฮ])\)|[0-9๐-๙]{1,2}[.)]|(?:ข้อ|clause|item)\s*[0-9๐-๙]{1,2})\s*\S",
    re.IGNORECASE,
)


def _strip_sequential_inline_list_ordinals(text: str) -> str:
    """Strip formatting-only consecutive list prefixes (`1. ... 2. ...` or `(1) ... (2) ...`) when 1..k."""
    norm = (text or "").translate(_THAI_DIGITS)
    matches = []
    for m in _INLINE_LIST_ORDINAL_RE.finditer(norm):
        start_pos = m.start(2) if m.group(2) is not None else m.start(3)
        if start_pos > 0 and norm[start_pos - 1] in "0123456789.":
            continue
        matches.append(m)
    if len(matches) < 2:
        return text
    by_delim: dict[str, list[tuple[int, int, int]]] = {}
    for m in matches:
        if m.group(2) is not None:
            by_delim.setdefault("()", []).append((m.start(1), m.end(), int(m.group(2))))
        else:
            by_delim.setdefault(m.group(4), []).append((m.start(3), m.end(), int(m.group(3))))
    spans_to_strip: list[tuple[int, int]] = []
    for group in by_delim.values():
        nums = [val for _, _, val in group]
        if len(nums) >= 2 and nums == list(range(1, len(nums) + 1)):
            for s_pos, e_pos, _ in group:
                spans_to_strip.append((s_pos, e_pos))
    if not spans_to_strip:
        return text
    chars = list(norm)
    for start, end in spans_to_strip:
        for i in range(start, end):
            chars[i] = " "
    return "".join(chars)


def _doc_identifier_digits(text: str) -> set[str]:
    digits: set[str] = set()
    norm = (text or "").translate(_THAI_DIGITS)
    for m in _DOC_ID_PHRASE_RE.finditer(norm):
        if m.group(1):
            digits.add(str(Decimal(int(m.group(1))).normalize()))
        elif m.group(2):
            for d in re.findall(r"\d{1,6}", m.group(2)):
                digits.add(str(Decimal(int(d)).normalize()))
    return digits


_SUB_ITEM_MARKER_RE = re.compile(
    r"(?:\(\s*(?:[1-9]\d?|[a-zก-ฮ])\s*\)|(?:^|[\r\n;])\s*(?:[1-9]\d?[.)]|[-•▪●◦*])\s+)",
    re.IGNORECASE,
)


def _has_ungrounded_same_script_items(
    text: str,
    quotes: Sequence[str],
    *,
    planned_question: str = "",
) -> bool:
    """Reject unit-cited same-script multi-item claims with ungrounded fabricated sub-items."""
    if (
        not text
        or not quotes
        or is_pure_refusal(text, query_text=planned_question)
        or has_evidence_absence_cue(text)
    ):
        return False
    markers = list(_SUB_ITEM_MARKER_RE.finditer(text))
    if len(markers) < 2:
        return False
    source_text = "\n".join(q for q in quotes if q)
    if not source_text or any(quote_key(text) in quote_key(q) for q in quotes if q):
        return False
    text_thai = _has_thai_script(text)
    if any(_has_thai_script(q) != text_thai for q in quotes if q):
        return False
    from app.utils.text_normalization import semantic_terms

    def _substantive_terms(value: str) -> list[str]:
        result: list[str] = []
        for t in semantic_terms(value):
            if len(t) < 2 or t in _NEG_PARAPHRASE_STOPWORDS or t in _ENGLISH_NUMBER_WORDS:
                continue
            if re.fullmatch(r"[\d.,+\-/]+", t.translate(_THAI_DIGITS)):
                continue
            result.append(t)
        return result

    quote_terms = set(_substantive_terms(source_text))
    if not quote_terms:
        return False

    for idx, marker in enumerate(markers):
        stop = markers[idx + 1].start() if idx + 1 < len(markers) else len(text)
        body = text[marker.end():stop].strip()
        sub_terms = set(_substantive_terms(body))
        if not sub_terms:
            continue
        matched = sum(1 for t in sub_terms if _term_matches_support(t, quote_terms))
        if (len(sub_terms) >= 4 and (matched / len(sub_terms)) < 0.25) or (
            len(sub_terms) >= 3 and matched == 0
        ):
            return True
    return False


_EXPLICIT_SECTION_HEADER_RE = re.compile(
    r"^\s*(?:section|part|subsection|chapter|article|clause|หมวด(?:ที่)?|ส่วน(?:ที่)?)"
    r"\s+(?:[A-Za-z]|\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
_SECTION_HYPHEN_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+(?![A-Za-z0-9])"
)
_SECTION_ALNUM_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]+\d+[A-Za-z0-9]*(?![A-Za-z0-9])"
)


def _extract_section_code_tokens(header_line: str) -> set[str]:
    """Return normalized code/model tokens from an explicit section heading line."""
    stripped = _EXPLICIT_SECTION_HEADER_RE.sub("", header_line or "", count=1).strip()
    if not stripped:
        return set()
    tokens: set[str] = set()
    for match in _SECTION_HYPHEN_CODE_RE.findall(stripped):
        # Only treat hyphenated phrases containing at least one digit as distinct
        # model/entity codes so shared prose terms like "frost-purge" stay ignored.
        if any(ch.isdigit() for ch in match):
            tokens.add(match.casefold())
    for match in _SECTION_ALNUM_CODE_RE.findall(stripped):
        tokens.add(match.casefold())
    return tokens


def _code_token_in_text(token: str, text: str) -> bool:
    return bool(
        re.search(
            rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])",
            text or "",
            re.IGNORECASE,
        )
    )


def _parse_parent_entity_sections(
    parent_text: str,
) -> list[dict[str, Any]]:
    """Split a parent chunk into explicit sections with unique tokens and offsets."""
    sections: list[dict[str, Any]] = []
    cur_header: str | None = None
    cur_header_start = 0
    cur_header_end = 0
    cur_body_lines: list[str] = []

    pos = 0
    for raw_line in (parent_text or "").splitlines(keepends=True):
        line_no_nl = raw_line.rstrip("\r\n")
        stripped = line_no_nl.strip()
        leading_ws = len(line_no_nl) - len(line_no_nl.lstrip())
        line_start = pos + leading_ws
        line_end = pos + len(line_no_nl.rstrip())
        pos += len(raw_line)
        if not stripped:
            if cur_header is not None and cur_body_lines:
                cur_body_lines.append("")
            continue
        if len(stripped) <= 160 and _EXPLICIT_SECTION_HEADER_RE.match(stripped):
            if cur_header is not None:
                sections.append({
                    "index": len(sections),
                    "header": cur_header,
                    "body": "\n".join(cur_body_lines).strip(),
                    "tokens": _extract_section_code_tokens(cur_header),
                    "header_start": cur_header_start,
                    "header_end": cur_header_end,
                    "section_end": line_start,
                })
            cur_header = stripped
            cur_header_start = line_start
            cur_header_end = line_end
            cur_body_lines = []
        elif cur_header is not None:
            cur_body_lines.append(stripped)

    if cur_header is not None:
        sections.append({
            "index": len(sections),
            "header": cur_header,
            "body": "\n".join(cur_body_lines).strip(),
            "tokens": _extract_section_code_tokens(cur_header),
            "header_start": cur_header_start,
            "header_end": cur_header_end,
            "section_end": len(parent_text or ""),
        })

    if len(sections) < 2:
        return []

    for idx, sec in enumerate(sections):
        other_tokens = set().union(*(s["tokens"] for j, s in enumerate(sections) if j != idx))
        sec["unique_tokens"] = sec["tokens"] - other_tokens

    distinct_sections = [s for s in sections if s["unique_tokens"]]
    if len(distinct_sections) < 2:
        return []
    return sections


def _has_cross_section_entity_mismatch(
    claim_text: str,
    claim_evidence_indices: Sequence[int],
    draft: LeanDraft,
    parents: Sequence[RetrievedParentChunk],
    planned_question: str,
) -> bool:
    """Reject claims attributing a sibling section's body evidence to a wrong entity.

    Activates only when a cited parent defines >=2 explicit sections carrying
    disjoint alphanumeric/hyphenated model codes. Uses exact span character offsets
    when `quote.span_id` resolves in `catalog_source_spans(parents)`, falling back
    to normalized substring matching only when `span_id` is absent.
    """
    sections_by_source: dict[int, list[dict[str, Any]]] = {}
    needs_catalog = False
    for index in claim_evidence_indices:
        q_obj = draft.evidence[index - 1]
        src = q_obj.source
        if q_obj.span_id:
            needs_catalog = True
        if src not in sections_by_source and 1 <= src <= len(parents):
            sections_by_source[src] = _parse_parent_entity_sections(parents[src - 1].text)

    if not any(sections_by_source.values()):
        return False

    span_catalog: dict[tuple[int, str], dict[str, Any]] = {}
    if needs_catalog:
        for sp in catalog_source_spans(parents):
            if sp.get("span_id"):
                span_catalog[(int(sp["source"]), str(sp["span_id"]))] = sp

    for src, sections in sections_by_source.items():
        if not sections:
            continue
        parent_text = parents[src - 1].text or ""
        query_targets = {
            s["index"]
            for s in sections
            if s["unique_tokens"] and any(_code_token_in_text(tok, planned_question) for tok in s["unique_tokens"])
        }
        claim_targets = {
            s["index"]
            for s in sections
            if s["unique_tokens"] and any(_code_token_in_text(tok, claim_text) for tok in s["unique_tokens"])
        }
        body_sections: set[int] = set()
        cited_sections: set[int] = set()
        for index in claim_evidence_indices:
            quote = draft.evidence[index - 1]
            if quote.source != src or not quote.quote:
                continue
            sp = span_catalog.get((src, str(quote.span_id))) if quote.span_id else None
            if sp is not None:
                sp_start, sp_end = int(sp["start"]), int(sp["end"])
                for s in sections:
                    if not s["unique_tokens"]:
                        continue
                    if sp_end <= s["header_start"] or sp_start >= s["section_end"]:
                        continue
                    body_slice = parent_text[max(sp_start, s["header_end"]):min(sp_end, s["section_end"])].strip()
                    hdr_slice = parent_text[max(sp_start, s["header_start"]):min(sp_end, s["header_end"])].strip()
                    if body_slice:
                        body_sections.add(s["index"])
                        cited_sections.add(s["index"])
                    elif hdr_slice:
                        cited_sections.add(s["index"])
                continue

            q_key = quote_match_key(quote.quote)
            if not q_key:
                continue
            for s in sections:
                if not s["unique_tokens"]:
                    continue
                body_key = quote_match_key(s["body"]) if s["body"] else ""
                hdr_key = quote_match_key(s["header"])
                full_key = quote_match_key(f"{s['header']} {s['body']}")
                in_body = bool(body_key) and (q_key in body_key or (len(full_key) >= len(q_key) and q_key in full_key and q_key != hdr_key))
                in_hdr = bool(hdr_key) and (q_key in hdr_key or hdr_key in q_key)
                if in_body:
                    body_sections.add(s["index"])
                    cited_sections.add(s["index"])
                elif in_hdr:
                    cited_sections.add(s["index"])

        if not body_sections and not cited_sections:
            continue

        # Rule A1: Stitching across multiple disjoint-entity sections in one claim.
        if len(cited_sections) >= 2 and body_sections:
            is_valid_comparison = (
                cited_sections <= query_targets
                and cited_sections <= claim_targets
            )
            if not is_valid_comparison:
                return True

        # Rule A2: Body quote belongs to section(s) H1, but claim names sibling entity H2 not in body_sections.
        if body_sections and claim_targets and not (claim_targets & body_sections):
            return True

        # Rule B: Question targets section(s) T in this parent, yet claim body comes exclusively from outside T.
        if body_sections and query_targets and not (body_sections & query_targets):
            return True

    return False


def check_claim(
    claim: LeanClaim,
    draft: LeanDraft,
    valid_quotes: set[int],
    parents: list[RetrievedParentChunk] | tuple[RetrievedParentChunk, ...],
    question_numbers: set[str],
    planned_question: str = "",
    verified_doc_titles_by_id: Mapping[str, Sequence[str]] | None = None,
) -> tuple[LeanClaim | None, str | None]:
    """Return a presentation-cleaned claim or its deterministic drop reason."""
    text = _CITATION_WITH_SPACE.sub("", claim.text).strip()
    if not text:
        return None, "invalid_claim_presentation"
    if incomplete_fragment_reason(text):
        return None, 'incomplete_claim_fragment'
    if any(index < 1 or index > len(draft.evidence) for index in claim.evidence):
        return None, "invalid_evidence_link"
    links = [index for index in claim.evidence if index in valid_quotes]
    unit_citation = any(draft.evidence[index - 1]._unit_citation for index in claim.evidence)
    if unit_citation and len(links) != len(claim.evidence):
        return None, 'quote_not_in_source'
    if not links:
        return None, "quote_not_in_source"

    requires_semantic_review = False
    text_without_ordinal = _LEADING_LIST_ORDINAL.sub("", text).strip()
    num_check_text = (
        text_without_ordinal
        if claim.derivation is None
        and len(text_without_ordinal) >= 8
        and not re.match(r"^(?:ข้อ|มาตรา|section|article|rule|clause|item)\s*(?:ที่\s*)?[0-9๐-๙ivxlcdm]+\b", text_without_ordinal, re.IGNORECASE)
        else text
    )
    if claim.derivation is None:
        num_check_text = _strip_sequential_inline_list_ordinals(num_check_text)
    claim_nums = numbers(num_check_text) | thai_word_numbers(num_check_text) | english_word_numbers(num_check_text)
    quotes = [draft.evidence[index - 1].quote for index in links]
    auto_linked = getattr(claim, "_auto_linked_evidence", set())
    authored_links = [index for index in links if index not in auto_linked]
    for first, second in zip(authored_links, authored_links[1:]):
        left, right = draft.evidence[first - 1], draft.evidence[second - 1]
        if incomplete_fragment_reason(left.quote) and not _adjacent_fragment_spans(left, right, parents):
            return None, 'incomplete_fragment'
    source_text = "\n".join(quotes)
    if _has_cross_section_entity_mismatch(text, links, draft, parents, planned_question):
        return None, "cross_section_entity_mismatch"
    if unit_citation:
        causal_ok, causal_needs_review = _causal_clauses_support_status(text, quotes)
        if not causal_ok:
            return None, 'unsupported_causal_clause'
        requires_semantic_review = requires_semantic_review or causal_needs_review
    if unit_citation and claim.derivation is None and _has_ungrounded_same_script_items(
        text, quotes, planned_question=planned_question,
    ):
        return None, "unsupported_ungrounded_item"
    # Necessary relation evidence must be in the cited units, never borrowed
    # from names co-occurring in headers or elsewhere in the parent. A cue is
    # not sufficient: the reviewer still checks participants/action/scope.
    if _COLLABORATION_ASSERTION.search(quote_key(text)) and not any(
            _COLLABORATION_EVIDENCE.search(quote_key(quote)) for quote in quotes):
        return None, 'unsupported_collaboration_relation'
    allowed_numbers = (
        numbers(source_text)
        | thai_word_numbers(source_text)
        | english_word_numbers(source_text)
    )
    # Linked evidence may jointly support a paraphrase, but its artificial join
    # cannot establish a contiguous quotation across source-unit boundaries.
    if _QUOTATION_REQUEST.search(planned_question) and not any(
        quote_key(text) in quote_key(quote) for quote in quotes
    ):
        return None, "nonverbatim_quotation"

    cited_parents = [parents[draft.evidence[index - 1].source - 1] for index in links]
    cited_text = "\n".join(parent.text for parent in cited_parents)
    cited_numbers = (
        numbers(cited_text)
        | thai_word_numbers(cited_text)
        | english_word_numbers(cited_text)
    )
    sci_evidence = source_text if unit_citation else f"{source_text}\n{cited_text}"
    allowed_numbers |= _flattened_scientific_notation_numbers(num_check_text, sci_evidence)
    sup_identifiers, sup_numbers, sup_mismatch = _flattened_superscript_identifiers_and_numbers(text, source_text)
    if sup_mismatch:
        return None, "unsupported_number"
    allowed_numbers |= sup_numbers
    if not unit_citation:
        allowed_numbers |= question_numbers & cited_numbers
    # A requested calendar year is a context qualifier, not permission to
    # borrow amounts/counts from other units. Normalize abbreviated BE years
    # only in calendar-labelled evidence; semantic review still checks the
    # year/subject/value relation against the exact units and parent context.
    short_years = {
        str(Decimal(match[1]).normalize())
        for match in _ABBREVIATED_YEAR.finditer(source_text.translate(_THAI_DIGITS))
    }
    claim_years = {
        str(Decimal(match[1]).normalize())
        for match in (
            *list(_QUESTION_YEAR.finditer(text.translate(_THAI_DIGITS))),
            *list(_COORDINATED_QUESTION_YEAR.finditer(text.translate(_THAI_DIGITS))),
        )
    }
    cited_doc_ids = {getattr(p, "document_id", None) for p in cited_parents if getattr(p, "document_id", None)}
    cited_doc_years = {
        str(Decimal(int(y)).normalize())
        for p in parents
        if (getattr(p, "document_id", None) and getattr(p, "document_id", None) in cited_doc_ids) or p in cited_parents
        for y in (
            *re.findall(r"(?<!\d)\d{4}(?!\d)", (getattr(p, "document_name", None) or "").translate(_THAI_DIGITS)),
            *(match[1] for match in _QUESTION_YEAR.finditer(p.text.translate(_THAI_DIGITS))),
            *(match[1] for match in _COORDINATED_QUESTION_YEAR.finditer(p.text.translate(_THAI_DIGITS))),
        )
    }
    norm_q_digits = planned_question.translate(_THAI_DIGITS)
    year_candidates = {
        match[1]
        for match in (
            *list(_QUESTION_YEAR.finditer(norm_q_digits)),
            *list(_COORDINATED_QUESTION_YEAR.finditer(norm_q_digits)),
        )
    } | {
        y
        for y in re.findall(r"(?<!\d)\d{4}(?!\d|\.\d)", norm_q_digits)
        if str(Decimal(int(y)).normalize()) in (claim_years | cited_doc_years)
    }
    for year_str in year_candidates:
        year = int(year_str)
        requested_year = str(Decimal(year).normalize())
        if (requested_year not in question_numbers or requested_year not in claim_years
                or not (1900 <= year <= 2100 or 2400 <= year <= 2600)):
            continue
        short_year = str(Decimal(year % 100).normalize())
        if (requested_year in cited_numbers or requested_year in cited_doc_years
                or short_year in (allowed_numbers & short_years)):
            allowed_numbers.add(requested_year)

    q_versions = {
        str(Decimal(match[1]).normalize())
        for match in _QUESTION_VERSION.finditer(norm_q_digits)
    }
    claim_versions = {
        str(Decimal(match[1]).normalize())
        for match in _QUESTION_VERSION.finditer(text.translate(_THAI_DIGITS))
    }
    for req_ver in q_versions & claim_versions:
        if req_ver in question_numbers and req_ver in cited_numbers:
            allowed_numbers.add(req_ver)

    for match in _QUESTION_DAY.finditer(planned_question.translate(_THAI_DIGITS)):
        day_raw = next((g for g in match.groups() if g is not None), None)
        if day_raw and 1 <= int(day_raw) <= 31:
            req_day = str(Decimal(int(day_raw)).normalize())
            if req_day in question_numbers and req_day in cited_numbers:
                allowed_numbers.add(req_day)

    # A requested structural subdivision (e.g. Article 83(5), Section 12(3),
    # มาตรา 15 วรรค 2) is a locator context qualifier naming a clause within
    # a verified heading anchor. It permits echoing the qualified locator
    # only when the parent ordinal is already admitted in evidence and the
    # subdivision ordinal is confirmed in the cited parent context.
    for match in _QUESTION_LOCATOR_SUBDIVISION.finditer(planned_question.translate(_THAI_DIGITS)):
        parent_raw = match.group("parent_ordinal")
        sub_raw = match.group("sub_ordinal") or match.group("sub_ordinal_alt")
        if not parent_raw or not sub_raw:
            continue
        norm_parent = _normalize_ordinal_token(parent_raw)
        norm_sub = _normalize_ordinal_token(sub_raw)
        if norm_parent not in (allowed_numbers | cited_numbers):
            continue
        if norm_sub not in (question_numbers & cited_numbers):
            continue
        claim_sub_matches = {
            (
                _normalize_ordinal_token(m.group("parent_ordinal")),
                _normalize_ordinal_token(m.group("sub_ordinal") or m.group("sub_ordinal_alt")),
            )
            for m in _QUESTION_LOCATOR_SUBDIVISION.finditer(text.translate(_THAI_DIGITS))
            if m.group("parent_ordinal") and (m.group("sub_ordinal") or m.group("sub_ordinal_alt"))
        }
        if (norm_parent, norm_sub) in claim_sub_matches:
            allowed_numbers.add(norm_parent)
            allowed_numbers.add(norm_sub)

    _inline_enum_marker = re.compile(r"\(\s*([a-z]|[1-9]|[ก-ฮ])\s*\)", re.IGNORECASE)
    claim_enum_markers = list(
        dict.fromkeys(m.group(1).casefold() for m in _inline_enum_marker.finditer(text.translate(_THAI_DIGITS)))
    )
    source_enum_markers = {
        m.group(1).casefold() for m in _inline_enum_marker.finditer(source_text.translate(_THAI_DIGITS))
    }
    if len(claim_enum_markers) >= 2 and set(claim_enum_markers).issubset(source_enum_markers):
        enum_count = str(Decimal(len(claim_enum_markers)).normalize())
        if enum_count in question_numbers or _COUNT_REQUEST.search(planned_question):
            allowed_numbers.add(enum_count)

    _sub_heading_re = re.compile(r"^\s*(\d+)\.(\d+)(?!\.\d)\b")
    sub_ordinals_by_major: dict[int, set[int]] = {}
    for quote in quotes:
        for line in str(quote or "").translate(_THAI_DIGITS).splitlines():
            sub_match = _sub_heading_re.match(line)
            if sub_match:
                sub_ordinals_by_major.setdefault(int(sub_match.group(1)), set()).add(int(sub_match.group(2)))
    norm_cited_digits = cited_text.translate(_THAI_DIGITS)
    for major_num, sub_nums in sub_ordinals_by_major.items():
        if len(sub_nums) >= 2 and sub_nums == set(range(1, len(sub_nums) + 1)):
            next_sub = len(sub_nums) + 1
            if not re.search(rf"(?m)^\s*{major_num}\.{next_sub}(?!\.\d)\b", norm_cited_digits):
                allowed_numbers.add(str(Decimal(len(sub_nums)).normalize()))

    # Query document-identifier digit (e.g. Standard 402 from Standard_402.pdf):
    # permit ONLY when the same identifier appears in a document/filename phrase
    # in the question, in the cited document's filename, and in a document/filename
    # phrase in the claim (never as a standalone measurement or count).
    q_doc_digits = _doc_identifier_digits(planned_question)
    claim_doc_digits = _doc_identifier_digits(text)
    if q_doc_digits & claim_doc_digits:
        parent_name_digits = {
            str(Decimal(int(d)).normalize())
            for p in cited_parents
            for d in re.findall(r"\d{1,6}", (getattr(p, "document_name", None) or "").translate(_THAI_DIGITS))
        }
        allowed_numbers |= (q_doc_digits & claim_doc_digits & parent_name_digits)

    # Implicit bulleted-item enumeration count: permit the exact count k >= 2
    # ONLY when the cited quote(s) contain k distinct bulleted/list items and the
    # claim explicitly pairs that exact k with an enumeration category noun.
    bullet_lines = [
        line.strip()
        for quote in quotes
        for line in str(quote or "").splitlines()
        if _BULLET_LINE_RE.match(line)
    ]
    item_count = (
        len(bullet_lines)
        if len(bullet_lines) >= 2
        else (
            len(quotes)
            if len(quotes) >= 2
            and all(not re.search(r"\[Table header\s+", q or "", re.IGNORECASE) for q in quotes)
            else 0
        )
    )
    if item_count >= 2:
        stated_counts: set[int] = set()
        th_map = {"สอง": 2, "สาม": 3, "สี่": 4, "ห้า": 5, "หก": 6, "เจ็ด": 7, "แปด": 8, "เก้า": 9, "สิบ": 10}
        for m in _BULLET_COUNT_EN_RE.finditer(text):
            raw_tok = m.group(1).casefold()
            if raw_tok.isdigit():
                stated_counts.add(int(raw_tok))
            elif raw_tok in _ENGLISH_NUMBER_WORDS:
                stated_counts.add(_ENGLISH_NUMBER_WORDS[raw_tok])
        for m in _BULLET_COUNT_TH_RE.finditer(text.translate(_THAI_DIGITS)):
            raw_tok = m.group(1)
            if raw_tok.isdigit():
                stated_counts.add(int(raw_tok))
            elif raw_tok in th_map:
                stated_counts.add(th_map[raw_tok])
        if item_count in stated_counts:
            allowed_numbers.add(str(Decimal(item_count).normalize()))

    if claim.derivation is not None:
        if not (
            _COUNT_REQUEST.search(planned_question)
            or re.search(
                r"\b(?:there\s+(?:are|is)|number\s+of|count\s+of|total\s+of)\b|จำนวน|ทั้งหมด",
                text,
                re.IGNORECASE,
            )
        ):
            return None, "invalid_count_derivation"
        items = [quote_key(item) for item in claim.derivation.items]
        if (
            any(not item for item in items)
            or len(set(items)) != len(items)
            or any(left in right for left in items for right in items if left != right)
        ):
            return None, "invalid_count_derivation"
        if any(not any(is_quote_in_block(item, quote) for quote in quotes)
               for item in claim.derivation.items):
            return None, 'unsupported_number'
        # Only the count number may remain after removing exact listed item
        # labels (which can themselves contain numbers). This is an atomic
        # count claim, not permission for additional arithmetic or estimates.
        count_text = quote_key(text)
        for item in sorted(claim.derivation.items, key=len, reverse=True):
            count_text = quote_key(count_text)
            for occurrence in reversed(list(quote_occurrences(item, count_text))):
                start, end = occurrence.span()
                count_text = count_text[:start] + ' ' + count_text[end:]
        count_values = numbers(count_text) | thai_word_numbers(count_text) | english_word_numbers(count_text)
        if count_values != {str(Decimal(len(items)).normalize())}:
            return None, 'unsupported_number'
        allowed_numbers.add(str(Decimal(len(items)).normalize()))

    cited_doc_name_identifiers: set[str] = set()
    cited_doc_name_keys: set[str] = set()
    for parent in cited_parents:
        doc_name = (getattr(parent, "document_name", None) or "").strip()
        if doc_name:
            stem = doc_name.rsplit(".", 1)[0].strip() if "." in doc_name else ""
            cited_doc_name_keys.add(quote_match_key(doc_name))
            if len(stem) >= 3:
                cited_doc_name_keys.add(quote_match_key(stem))
            if is_quote_in_block(doc_name, text) or (
                len(stem) >= 3 and is_quote_in_block(stem, text)
            ):
                cited_doc_name_identifiers |= extract_normalized_identifiers(doc_name)
        if verified_doc_titles_by_id:
            for raw_vtitle in verified_doc_titles_by_id.get(str(getattr(parent, "document_id", "") or ""), ()):
                vtitle = (raw_vtitle or "").strip()
                if len(vtitle) < 3:
                    continue
                cited_doc_name_keys.add(quote_match_key(vtitle))
                if is_quote_in_block(vtitle, text):
                    cited_doc_name_identifiers |= extract_normalized_identifiers(vtitle)
    allowed_identifiers = (
        extract_normalized_identifiers(source_text)
        | sup_identifiers
        | cited_doc_name_identifiers
        | (
            (set() if unit_citation else extract_normalized_identifiers(planned_question))
            & extract_normalized_identifiers(cited_text)
        )
    )
    claim_identifiers = set(extract_normalized_identifiers(text))
    missing_identifiers = claim_identifiers - allowed_identifiers
    if missing_identifiers:
        raw_norm_text = normalize_known_ocr_artifacts(text).translate(_THAI_DIGITS).translate(_QUOTE_AND_DASH)
        raw_norm_src = normalize_known_ocr_artifacts(source_text).translate(_THAI_DIGITS).translate(_QUOTE_AND_DASH)
        for ident in missing_identifiers:
            id_parts = re.fullmatch(r"([A-Z]{2,10})(\d{2,8})", ident)
            if not id_parts:
                continue
            id_prefix, id_digits = id_parts.groups()
            spaced_digits = r"\s*".join(re.escape(ch) for ch in id_digits)
            punct_in_claim = re.search(
                rf"(?<![A-Za-z0-9]){re.escape(id_prefix)}[.\-_/\u2013\u2014]+{spaced_digits}(?![A-Za-z0-9])",
                raw_norm_text,
                re.IGNORECASE,
            )
            space_in_source = re.search(
                rf"(?<![A-Za-z0-9]){re.escape(id_prefix)}\s+{spaced_digits}(?![A-Za-z0-9])",
                raw_norm_src,
                re.IGNORECASE,
            )
            if punct_in_claim and space_in_source:
                allowed_identifiers.add(ident)
    raw_src_for_sep = normalize_known_ocr_artifacts(source_text).translate(_THAI_DIGITS).translate(_QUOTE_AND_DASH)
    raw_text_for_sep = normalize_known_ocr_artifacts(text).translate(_THAI_DIGITS).translate(_QUOTE_AND_DASH)
    cross_lingual_claim = bool(source_text and text) and (_has_thai_script(text) != _has_thai_script(source_text))
    if cross_lingual_claim:
        norm_src_digits = source_text.translate(_THAI_DIGITS)
        norm_claim_digits = text.translate(_THAI_DIGITS)
        source_years = {
            int(match[1])
            for match in (
                *list(_QUESTION_YEAR.finditer(norm_src_digits)),
                *list(_COORDINATED_QUESTION_YEAR.finditer(norm_src_digits)),
            )
        }
        claim_year_ints = {
            int(match[1])
            for match in (
                *list(_QUESTION_YEAR.finditer(norm_claim_digits)),
                *list(_COORDINATED_QUESTION_YEAR.finditer(norm_claim_digits)),
            )
        }
        src_bare_years = {int(y) for y in re.findall(r"(?<!\d)\d{4}(?!\d|\.\d)", norm_src_digits)}
        claim_bare_years = {int(y) for y in re.findall(r"(?<!\d)\d{4}(?!\d|\.\d)", norm_claim_digits)}
        for sy in (source_years | (src_bare_years if claim_year_ints else set())):
            if 1900 <= sy <= 2100 and (sy + 543) in claim_year_ints:
                allowed_numbers.add(str(sy + 543))
            elif 2443 <= sy <= 2643 and (sy - 543) in (claim_year_ints | (claim_bare_years if sy in source_years else set())):
                allowed_numbers.add(str(sy - 543))
        english_ordinals = {
            "first": "1", "second": "2", "third": "3", "fourth": "4",
            "fifth": "5", "sixth": "6", "seventh": "7", "eighth": "8",
            "ninth": "9", "tenth": "10", "eleventh": "11", "twelfth": "12",
        }
        if _has_thai_script(text) and not _has_thai_script(source_text):
            src_lower = source_text.casefold()
            claim_ord_matches = {
                m.group(1)
                for m in re.finditer(r"(?:ที่|ลำดับที่|ครั้งที่|ขั้นที่|ระดับที่|ระยะที่|ข้อที่|ส่วนที่|ชั้นที่|ปีที่)\s*(\d{1,2})\b", raw_text_for_sep)
            }
            for ord_word, ord_num in english_ordinals.items():
                if ord_num in claim_ord_matches and re.search(rf"\b{ord_word}\b", src_lower):
                    allowed_numbers.add(ord_num)
    for sep_match in _LATIN_IDENTIFIER_ALIAS_RE.finditer(raw_src_for_sep):
        sep = sep_match.group("separator")
        if not re.search(r"[-–—/_]", sep):
            continue
        sep_prefix = sep_match.group("prefix")
        if sep_prefix.upper() in _LOWERCASE_IDENTIFIER_STOPWORDS:
            continue
        if cross_lingual_claim or re.search(
            rf"(?<![A-Za-z0-9]){re.escape(sep_prefix)}(?![A-Za-z0-9])",
            raw_text_for_sep,
            re.IGNORECASE,
        ):
            allowed_numbers.add(str(Decimal(_compact_digits(sep_match.group("digits"))).normalize()))
    if not claim_identifiers.issubset(allowed_identifiers):
        return None, "unsupported_identifier"
    if not claim_nums.issubset(allowed_numbers):
        return None, "unsupported_number"
    if unit_citation:
        for entity in claim.entities:
            if not _is_entity_in_text(entity, text):
                continue
            ent_nums = numbers(entity) | thai_word_numbers(entity) | english_word_numbers(entity)
            if is_generic_noun_entity(entity) and not ent_nums:
                continue
            supported = (
                is_entity_supported_by_quotes(entity, quotes)
                or _is_entity_in_text(entity, cited_text)
                or (bool(cited_doc_name_keys) and quote_match_key(entity) in cited_doc_name_keys)
            )
            if not supported:
                ent_nums = numbers(entity) | thai_word_numbers(entity) | english_word_numbers(entity)
                if ent_nums and ent_nums.issubset(allowed_numbers):
                    # Table scalars and their units need not be contiguous.
                    # Numbers still require exact linked evidence; semantic
                    # review checks the value/unit/subject relation.
                    words = re.sub(r"[\d,.\-+%]+", " ", entity).split()
                    supported = all(
                        any(_is_entity_in_text(word, quote) for quote in quotes)
                        or _is_entity_in_text(word, cited_text)
                        for word in words
                    ) or is_cross_lingual_measurement_scalar(
                        entity, quotes, cited_text, allowed_numbers=allowed_numbers,
                    )
            if (
                not supported
                and planned_question
                and _is_entity_in_text(entity, planned_question)
                and is_split_query_compound_supported(
                    entity,
                    quotes,
                    same_document_parent_texts(
                        parents, [draft.evidence[index - 1].source for index in links],
                    ),
                )
            ):
                supported = True
            if (
                not supported
                and cross_lingual_claim
                and _has_thai_script(entity)
                and not has_evidence_absence_cue(text)
                and quotes
                and not any(_has_thai_script(q) for q in quotes)
                and any(re.search(r"[A-Za-z]", q) for q in quotes)
                and not re.search(r"[A-Za-z0-9\u0e50-\u0e59]", entity)
                and not re.search(
                    r"(?:บริษัท|ห้างหุ้นส่วน|บมจ\.|บจก\.|หจก\.|สมาคม|มูลนิธิ|กระทรวง|กรม|สำนักงาน|ธนาคาร|มหาวิทยาลัย|"
                    r"คณะกรรมการ|สภา|ศาล|สหภาพ|กองทุน|องค์การ|สถาบัน|โรงเรียน|โรงพยาบาล|จังหวัด|อำเภอ|ตำบล|เทศบาล|"
                    r"ประเทศ|ราชอาณาจักร|พระราชบัญญัติ|พระราชกำหนด|พระราชกฤษฎีกา|"
                    r"พ\.ร\.บ\.|พ\.ร\.ก\.|พ\.ร\.ฎ\.|นาย|นาง|นางสาว|ดร\.|ศ\.|รศ\.|ผศ\.|พล\.|คุณ)",
                    entity,
                )
                and len(entity.strip()) >= 4
            ):
                # Pure-Thai common-noun translation in draft entity list over
                # English-only evidence; semantic review still verifies meaning.
                supported = True
            if (
                not supported
                and cross_lingual_claim
                and is_supported_cross_lingual_generic_english_entity(entity, quotes)
            ):
                supported = True
                requires_semantic_review = True
            if not supported:
                return None, 'unsupported_entity'
    # Absence notices are disposition metadata; the shared refusal path and
    # reviewer handle those separately. Literal extraction of negative text is
    # content. A bare denial still omits the proposition needed for verification.
    if is_bare_denial(text) and not _QUOTATION_REQUEST.search(planned_question):
        return None, 'unsupported_negative_assertion'
    # A PDF extractor can split one sentence into separate blank-line units.
    # Permit only a verbatim continuation starting AT the cited quote, never
    # polarity borrowed from arbitrary surrounding parent text. This does not
    # supply numbers, identifiers or entities or bypass semantic relation review.
    negative_support = [
        quote_key(fragment)
        for quote in quotes
        for fragment in negative_proposition_fragments(
            quote_key(quote, preserve_thai_spaces=True)
        )
    ]
    if len(quotes) > 1:
        negative_support.extend(
            quote_key(fragment)
            for fragment in negative_proposition_fragments(
                quote_key(" ".join(quotes), preserve_thai_spaces=True)
            )
        )
    governed_support = []
    if unit_citation:
        catalog = catalog_source_spans(parents)
        for index in links:
            quote = draft.evidence[index - 1]
            unit = next((s for s in catalog if s['source'] == quote.source and s['span_id'] == quote.span_id), None)
            governed = (_negative_header_for_item(unit, catalog, parents[quote.source - 1].text, parents) if unit else None)
            if governed:
                header, header_text, body = governed
                if any(draft.evidence[i - 1].span_id == header['span_id']
                       and draft.evidence[i - 1].source == header['source'] for i in links):
                    negative_support.extend(negative_proposition_fragments(
                        quote_key(header_text.rstrip(':： ') + ' ' + body)))
                    governed_support.append((header_text, body))
    normalized_claim = quote_key(text)
    for index in links:
        evidence = draft.evidence[index - 1]
        for match in quote_occurrences(evidence.quote, normalized_claim):
            tail = normalized_claim[match.start():]
            if is_quote_in_block(tail, parents[evidence.source - 1].text):
                negative_support.extend(negative_proposition_fragments(tail))
    question_paren_negatives = [
        frag
        for seg in re.findall(r"\([^()]+\)", planned_question or "")
        for frag in negative_proposition_fragments(quote_key(seg))
    ]
    claim_paren_negatives = {
        frag
        for seg in re.findall(r"\([^()]+\)", text or "")
        for frag in negative_proposition_fragments(quote_key(seg))
    } if re.sub(r"\([^()]+\)", "", text or "").strip() else set()
    question_cond_negatives = [
        frag
        for m in re.finditer(r"(?:หาก|ในกรณีที่|กรณีที่)\s*([^,;\n?]+)", quote_key(planned_question or ""))
        for frag in negative_proposition_fragments(m.group(1))
    ]
    claim_cond_negatives = {
        frag
        for m in re.finditer(r"(?:หาก|ในกรณีที่|กรณีที่)\s*([^,;\n?]+)", normalized_claim)
        for frag in negative_proposition_fragments(m.group(1))
    } if negative_support else set()
    if (has_negative_proposition(text)
            and not is_pure_refusal(text, query_text=planned_question)
            and not any(is_quote_in_block(text, quote) for quote in quotes)):
        for proposition in negative_proposition_fragments(normalized_claim):
            if (any(_is_entity_in_text(proposition, supported)
                    or _is_entity_in_text(proposition, re.sub(r"ที่(?:ได้|จะ)", "ที่", supported))
                    for supported in negative_support)
                or any(_governed_negative_fragment_supported(proposition, header, body)
                       for header, body in governed_support)
                or (proposition in claim_paren_negatives
                    and any(scope_tail_is_query_owned(proposition, q_frag) for q_frag in question_paren_negatives))
                or (proposition in claim_cond_negatives
                    and any(
                        scope_tail_is_query_owned(proposition, q_frag)
                        or _is_entity_in_text(re.sub(r"คำขอ", "", proposition), q_frag)
                        for q_frag in question_cond_negatives
                    ))):
                continue
            if any(is_quote_in_block(proposition, quote) for quote in quotes):
                requires_semantic_review = True
                continue
            if (_cross_lingual_negative_supported(proposition, negative_support, quotes)
                    or _same_script_negative_paraphrase_supported(
                        proposition, text, negative_support, quotes,
                    )
                    or (
                        any(
                            q and _has_thai_script(q) != _has_thai_script(text)
                            and _CROSS_LINGUAL_EXCLUSION_EVIDENCE_RE.search(q)
                            for q in quotes
                        )
                        and _all_numeric_tokens(proposition) <= allowed_numbers
                    )):
                requires_semantic_review = True
                continue
            return None, 'unsupported_negative_assertion'
    return copy_claim_preserving_private(
        claim,
        update={
            "text": text,
            "evidence": list(dict.fromkeys(links)),
            "derivation": claim.derivation,
        },
        requires_semantic_review=requires_semantic_review,
    ), None


def compact_review_draft(
    draft: LeanDraft, claims: list[LeanClaim],
) -> LeanDraft:
    """Keep referenced evidence, deduplicate identical spans, and remap links."""
    used = list(dict.fromkeys(
        index for claim in claims for index in claim.evidence
    ))
    evidence: list[LeanQuote] = []
    original_to_compact: dict[int, int] = {}
    identity_to_compact: dict[tuple[int, str | None, str], int] = {}
    for original in used:
        quote = draft.evidence[original - 1]
        identity = (quote.source, quote.span_id, quote.quote)
        compact = identity_to_compact.get(identity)
        if compact is None:
            evidence.append(quote)
            compact = len(evidence)
            identity_to_compact[identity] = compact
        original_to_compact[original] = compact
    if len(evidence) > EVIDENCE_CAPACITY:
        raise ValueError("lean_evidence_limit")

    def _remap_claim(claim: LeanClaim) -> LeanClaim:
        copied = claim.model_copy(update={
            "evidence": list(dict.fromkeys(
                original_to_compact[index] for index in claim.evidence
            )),
        })
        copied._auto_linked_evidence = {
            original_to_compact[index]
            for index in getattr(claim, "_auto_linked_evidence", ())
            if index in original_to_compact
        }
        copied._requires_semantic_review = bool(getattr(claim, "_requires_semantic_review", False))
        return copied

    return draft.model_copy(update={
        "evidence": evidence,
        "claims": [_remap_claim(claim) for claim in claims],
    })


def review_reference_mapping(draft: LeanDraft) -> dict[str, Any]:
    """Explicitly state the compact reviewer address space."""
    return {
        "evidence": [
            {
                "evidence": index,
                "source": quote.source,
                "span_id": quote.span_id,
            }
            for index, quote in enumerate(draft.evidence, 1)
        ],
        "claims": [
            {"claim": index, "evidence": list(claim.evidence)}
            for index, claim in enumerate(draft.claims, 1)
        ],
    }


def sanitize_refusal_payload(
    payload: dict[str, Any], *, trace=None, stage: str = "finalization",
) -> dict[str, Any]:
    if payload.get("status") != "not_found":
        return payload
    fields = ("evidence", "claims", "missing_fields")
    discarded = {key: payload.get(key) for key in fields if payload.get(key)}
    if discarded and trace is not None:
        trace.setdefault("_lean_private_refusal_cleanup", []).append({
            "stage": stage, "discarded": discarded,
        })
    return {**payload, **{key: [] for key in fields}}


def generation_reference_invariant(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Erase only protocol addresses, leaving semantic content comparable."""
    value = deepcopy(dict(payload))
    evidence = value.get("evidence")
    claims = value.get("claims")
    if not isinstance(evidence, list) or not isinstance(claims, list):
        return value
    for item in evidence:
        if isinstance(item, dict):
            item["source"] = "<reference>"
            item["span_id"] = "<reference>"
    for item in claims:
        if isinstance(item, dict):
            item["evidence"] = "<references>"
    return value


_INLINE_PAREN_ACRONYM_RE = re.compile(r"\(\s*([A-Za-z0-9][A-Za-z0-9_.-]{1,15})\s*\)")
_ACRONYM_TITLE_CONNECTORS = frozenset({
    "of", "for", "and", "or", "in", "on", "at", "to", "by", "with", "the", "from", "de", "la", "du", "van", "der",
})
_ACRONYM_SENTENCE_OPENERS = frozenset({
    "The", "A", "An", "This", "That", "These", "Those", "When", "Where", "While",
    "If", "Unless", "Only", "All", "Each", "Every", "Any", "Some", "No", "For",
    "In", "On", "At", "By", "With", "From", "Under", "During", "After", "Before",
})
_ACRONYM_INITIALISM_SKIP = frozenset({
    "of", "the", "for", "and", "or", "in", "on", "at", "to", "by", "with", "from", "a", "an",
})


def _extract_title_acronym_pairs(text: str) -> list[tuple[int, int, str, str]]:
    """Locate `<capitalized or initialism phrase> (<ACR>)` candidates with character spans."""
    pairs: list[tuple[int, int, str, str]] = []
    src = text or ""
    for match in _INLINE_PAREN_ACRONYM_RE.finditer(src):
        acronym = match.group(1).strip()
        if sum("A" <= ch <= "Z" for ch in acronym) < 2:
            continue
        prefix = src[:match.start()].rstrip()
        tail_match = re.search(r"[A-Za-z0-9'’./-]+(?:\s+[A-Za-z0-9'’./-]+){0,8}$", prefix)
        if not tail_match:
            continue
        token_spans = [
            (tail_match.start() + tm.start(), tail_match.start() + tm.end(), tm.group(0))
            for tm in re.finditer(r"[A-Za-z0-9'’./-]+", tail_match.group(0))
        ]
        tokens = [tok for _s, _e, tok in token_spans]
        cap_indices: list[int] = []
        idx = len(tokens) - 1
        while idx >= 0:
            tok = tokens[idx]
            if tok and "A" <= tok[0] <= "Z":
                cap_indices.append(idx)
                idx -= 1
                continue
            if tok.lower() in _ACRONYM_TITLE_CONNECTORS and cap_indices:
                probe = idx - 1
                while probe >= 0 and tokens[probe].lower() in _ACRONYM_TITLE_CONNECTORS:
                    probe -= 1
                if probe >= 0 and tokens[probe] and "A" <= tokens[probe][0] <= "Z":
                    for step in range(idx, probe - 1, -1):
                        cap_indices.append(step)
                    idx = probe - 1
                    continue
            break
        cap_indices.reverse()
        while len(cap_indices) > 1 and tokens[cap_indices[0]] in _ACRONYM_SENTENCE_OPENERS:
            cap_indices.pop(0)
        if len(cap_indices) >= 2 or (
            len(cap_indices) == 1
            and len(tokens[cap_indices[0]]) >= 3
            and any(ch.islower() for ch in tokens[cap_indices[0]])
            and acronym[0].lower() == tokens[cap_indices[0]][0].lower()
        ):
            start_off = token_spans[cap_indices[0]][0]
            end_off = token_spans[cap_indices[-1]][1]
            pairs.append((start_off, end_off, " ".join(tokens[i] for i in cap_indices), acronym))
            continue
        acr_letters = "".join(ch.lower() for ch in acronym if ch.isalpha())
        if len(acr_letters) < 2:
            continue
        for size in range(min(len(tokens), 8), 1, -1):
            window = tokens[-size:]
            if any(not re.search(r"[A-Za-z]", w) for w in window):
                continue
            all_initials = "".join(w[0].lower() for w in window)
            non_stop_initials = "".join(w[0].lower() for w in window if w.lower() not in _ACRONYM_INITIALISM_SKIP)
            if all_initials == acr_letters or non_stop_initials == acr_letters:
                pairs.append((token_spans[-size][0], token_spans[-1][1], " ".join(window), acronym))
                break
    return pairs


def _inline_pair_in_sources(candidate: str, acronym: str, sources: Sequence[str], *, thai: bool) -> bool:
    cand_key = quote_key(candidate)
    acr_key = quote_key(acronym)
    if not cand_key or not acr_key:
        return False
    prefix_bound = "" if thai else r"(?<![a-z0-9])"
    pattern = re.compile(
        prefix_bound
        + re.escape(cand_key)
        + r"\s*(?:\(\s*"
        + re.escape(acr_key)
        + r"\s*\)|[:\-–—]\s*"
        + re.escape(acr_key)
        + r"(?![a-z0-9]))"
    )
    return any(bool(pattern.search(quote_key(src))) for src in sources if src)


_THAI_LEFT_BOUNDARY_CONNECTORS = (
    "ใช้เฉพาะเมื่อ", "เฉพาะเมื่อ", "ในกรณีที่", "กรณีที่", "เกี่ยวกับ",
    "สำหรับ", "เมื่อ", "หาก", "ถ้า", "โดย", "จาก", "ตาม", "ของ", "ใน",
    "กับ", "แก่", "ต่อ", "ถึง", "ให้", "ใช้", "เป็น", "คือ", "และ", "หรือ", "ที่", "ซึ่ง",
)
_THAI_SOURCE_INTRODUCERS = (
    "ใช้เฉพาะเมื่อ", "เฉพาะเมื่อ", "ในกรณีที่", "กรณีที่", "เนื่องจาก",
    "สำหรับ", "เกี่ยวกับ", "เมื่อ", "หาก", "ถ้า", "โดยที่", "จาก", "ของ",
    "โดย", "กับ", "ต่อ", "ถึง", "ตาม", "ใน", "คือ", "เป็น",
)
_THAI_SOURCE_INTRODUCER_RE = re.compile(
    "(?:" + "|".join(re.escape(item) for item in _THAI_SOURCE_INTRODUCERS) + ")"
)
_THAI_ENTITY_HEAD_RE = re.compile(
    r"ศูนย์|กรม|สำนัก|สำนักงาน|สถาบัน|กอง|ฝ่าย|แผนก|กระทรวง|คณะ|สมาคม|บริษัท|องค์กร|องค์การ|หน่วยงาน|โรงงาน|ธนาคาร|สถานี|มูลนิธิ|วิทยาลัย|มหาวิทยาลัย"
)


def _thai_pair_definitions_from_sources(acronym: str, sources: Sequence[str]) -> list[str]:
    """Extract complete Thai names explicitly paired with `(ACR)` in cited sources."""
    acr_key = quote_key(acronym)
    if not acr_key:
        return []
    pair_re = re.compile(
        r"([\u0e00-\u0e7f]+(?:\s+[\u0e00-\u0e7f]+)*)\s*(?:\(\s*"
        + re.escape(acr_key)
        + r"\s*\)|[:\-–—]\s*"
        + re.escape(acr_key)
        + r"(?![a-z0-9]))"
    )
    defs: list[str] = []
    for src in sources:
        if not src:
            continue
        for m in pair_re.finditer(quote_key(src, preserve_thai_spaces=True)):
            parts = m.group(1).split()
            for idx in range(len(parts)):
                if idx > 0:
                    preceding = parts[:idx]
                    if any(_THAI_ENTITY_HEAD_RE.search(tok) for tok in preceding):
                        continue
                    if not (
                        _THAI_ENTITY_HEAD_RE.search(parts[idx])
                        or any(parts[idx - 1].endswith(intro) for intro in _THAI_SOURCE_INTRODUCERS)
                    ):
                        continue
                compact_span = "".join(parts[idx:])
                defs.append(compact_span)
                for intro_m in _THAI_SOURCE_INTRODUCER_RE.finditer(compact_span):
                    prefix_before_body = compact_span[:intro_m.end()]
                    body = compact_span[intro_m.end():]
                    if len(body) >= 4 and not _THAI_ENTITY_HEAD_RE.search(prefix_before_body):
                        defs.append(body)
    return list(dict.fromkeys(defs))


def _matches_thai_source_def(claim_parts: Sequence[str], source_thai_defs: Sequence[str]) -> bool:
    """Match normalized Thai acronym phrase spans symmetrically across spaced or joined tokens."""
    if not claim_parts or not source_thai_defs:
        return False
    for idx in range(len(claim_parts)):
        if idx > 0:
            prev_tok = claim_parts[idx - 1]
            if _THAI_ENTITY_HEAD_RE.search(prev_tok):
                continue
            if not (
                _THAI_ENTITY_HEAD_RE.search(claim_parts[idx])
                or any(prev_tok.endswith(conn) for conn in _THAI_LEFT_BOUNDARY_CONNECTORS)
            ):
                continue
        cand_chunk = "".join(claim_parts[idx:])
        for src_def in source_thai_defs:
            if cand_chunk == src_def:
                return True
            if len(cand_chunk) > len(src_def) and cand_chunk.endswith(src_def):
                leftover = cand_chunk[:-len(src_def)]
                if (
                    any(leftover.endswith(conn) for conn in _THAI_LEFT_BOUNDARY_CONNECTORS)
                    and not _THAI_ENTITY_HEAD_RE.search(leftover)
                ):
                    return True
    return False


def find_unsupported_inline_acronym_expansions(
    claim_text: str,
    quote_texts: Sequence[str],
    parent_texts: Sequence[str] = (),
    *,
    reviewed_supported: bool = False,
) -> list[str]:
    """Return unverified `phrase (ACR)` pairs whose expansion lacks cited `name + ACR` evidence."""
    sources = list(dict.fromkeys([*(q for q in quote_texts if q), *(parent_texts if reviewed_supported else ())]))
    text = claim_text or ""
    unsupported: list[str] = []
    source_defs_by_acr: dict[str, list[str]] = {}
    for src in sources:
        for _s, _e, name, acr in _extract_title_acronym_pairs(src):
            source_defs_by_acr.setdefault(acr.casefold(), []).append(name)

    covered_match_positions: set[int] = set()
    for start_off, end_off, cand_phrase, acr in _extract_title_acronym_pairs(text):
        for m in _INLINE_PAREN_ACRONYM_RE.finditer(text):
            if m.start() >= end_off and m.group(1).strip() == acr and not text[end_off:m.start()].strip():
                covered_match_positions.add(m.start())
        if _inline_pair_in_sources(cand_phrase, acr, sources, thai=False):
            continue
        matched_from_cited_def = False
        cand_words = cand_phrase.split()
        lead_ctx = text[:start_off].rstrip()
        at_sentence_start = start_off == 0 or lead_ctx.endswith((".", "!", "?", "\n"))
        for def_name in source_defs_by_acr.get(acr.casefold(), ()):
            def_words = def_name.split()
            if len(cand_words) > len(def_words) and [w.casefold() for w in cand_words[-len(def_words):]] == [w.casefold() for w in def_words]:
                prefix_words = cand_words[:-len(def_words)]
                if (
                    at_sentence_start
                    and len(prefix_words) == 1
                    and any(re.search(r"(?<![A-Za-z])" + re.escape(prefix_words[0].lower()) + r"(?![A-Za-z])", src) for src in sources)
                    and _inline_pair_in_sources(def_name, acr, sources, thai=False)
                ):
                    matched_from_cited_def = True
                    break
        if not matched_from_cited_def:
            unsupported.append(f"{cand_phrase} ({acr})")

    for match in _INLINE_PAREN_ACRONYM_RE.finditer(text):
        if match.start() in covered_match_positions:
            continue
        acr = match.group(1).strip()
        if sum("A" <= ch <= "Z" for ch in acr) < 2:
            continue
        prefix = text[:match.start()].rstrip()
        if not prefix or not ("\u0e00" <= prefix[-1] <= "\u0e7f"):
            continue
        thai_chunk_m = re.search(r"[\u0e00-\u0e7f]+(?:\s+[\u0e00-\u0e7f]+)*$", prefix)
        if not thai_chunk_m:
            continue
        spaced_chunk = quote_key(thai_chunk_m.group(0), preserve_thai_spaces=True)
        claim_parts = spaced_chunk.split()
        if len("".join(claim_parts)) < 2:
            continue
        source_thai_defs = _thai_pair_definitions_from_sources(acr, sources)
        if not _matches_thai_source_def(claim_parts, source_thai_defs):
            unsupported.append(f"{thai_chunk_m.group(0)} ({acr})")

    return list(dict.fromkeys(unsupported))


def source_spans_for_payload(request_payload: Mapping[str, Any]) -> list[dict]:
    spans = request_payload.get("source_spans")
    if spans is not None:
        return spans
    return catalog_source_spans([
        type("_Source", (), {"text": source["text"]})()
        for source in request_payload.get("sources", [])
    ])


# Compatibility aliases retained for callers and focused characterization tests.
_english_word_numbers = english_word_numbers
_numbers = numbers
_quote_key = quote_key
_quote_match_key = quote_match_key
_quote_occurrences = quote_occurrences
_is_quote_in_block = is_quote_in_block
_is_quote_in_parent = is_quote_in_parent
_quote_span_resolution = quote_span_resolution
_resolve_quote_span = resolve_quote_span
_resolve_evidence_spans = resolve_evidence_spans
_align_unique_literal_unit_citations = align_unique_literal_unit_citations
_thai_word_numbers = thai_word_numbers
_check_claim = check_claim
_compact_review_draft = compact_review_draft
_sanitize_refusal_payload = sanitize_refusal_payload
_reference_invariant = generation_reference_invariant
