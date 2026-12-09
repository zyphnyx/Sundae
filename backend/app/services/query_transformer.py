"""
Lightweight query transformation for Sundae RAG.

The transformer improves retrieval input only. It must not answer questions,
invent facts, or change the final user-facing question used for generation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import get_settings
from app.utils.query_intent import QueryLocator, extract_query_locators
from app.utils.text_normalization import (
    extract_normalized_identifiers,
    normalize_identifier_spacing,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TransformedQuery:
    original_query: str
    canonical_query: str
    lexical_query: str
    keywords: list[str]
    used_llm: bool
    transform_reason: str


@dataclass(frozen=True)
class ThaiDocumentSelector:
    """A grounded Thai document locator carried by the user query.

    ``section`` (``หมวดที่``) and ``article`` (``ข้อ``) intentionally remain
    different selector kinds.  Treating the shared number as the locator would
    allow ``ข้อ 5`` to masquerade as evidence for ``หมวดที่ 5``.
    """

    kind: str
    number: int


_THAI_DIGIT_TRANSLATION = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_THAI_DOCUMENT_SELECTOR_RE = re.compile(
    r"(?:(?P<section>หมวด\s*ที่)|(?P<article>ข้อ(?:\s*ที่)?))"
    r"\s*(?P<number>[0-9๐-๙]{1,4})(?![0-9๐-๙])"
)


def extract_thai_document_selectors(text: str) -> tuple[ThaiDocumentSelector, ...]:
    """Extract exact numbered Thai section/article selectors from *text*.

    An incomplete OCR fragment such as ``หมวดที่`` deliberately yields no
    selector; assigning the number from surrounding layout would fabricate an
    association that the stored evidence does not contain.
    """

    selectors: list[ThaiDocumentSelector] = []
    seen: set[tuple[str, int]] = set()
    for match in _THAI_DOCUMENT_SELECTOR_RE.finditer(text or ""):
        kind = "section" if match.group("section") else "article"
        number = int(match.group("number").translate(_THAI_DIGIT_TRANSLATION))
        key = (kind, number)
        if key not in seen:
            selectors.append(ThaiDocumentSelector(kind=kind, number=number))
            seen.add(key)
    return tuple(selectors)


def text_contains_thai_document_selectors(
    text: str,
    selectors: tuple[ThaiDocumentSelector, ...],
) -> bool:
    """Return whether *text* contains every exact typed selector."""

    if not selectors:
        return True
    available = set(extract_thai_document_selectors(text))
    return all(selector in available for selector in selectors)


def _selector_lexical_anchor(selector: ThaiDocumentSelector) -> str:
    label = "หมวดที่" if selector.kind == "section" else "ข้อ"
    return f"{label} {selector.number}"


def _locator_lexical_anchor(locator: QueryLocator) -> str:
    """Render a normalized exact locator in the query's source language."""

    if _contains_thai(locator.raw_text):
        label = {
            "section": "ส่วนที่" if "ส่วน" in locator.raw_text else "หมวดที่",
            "chapter": "บทที่",
            "article": "ข้อ",
        }[locator.kind]
    else:
        label = locator.kind
    return f"{label} {locator.value}"


_MULTI_CLAUSE_MARKERS = (
    " and ",
    " or ",
    " vs ",
    " versus ",
    "?",
    ",",
    ";",
    "/",
    "\u0e41\u0e25\u0e30",  # and
    "\u0e2b\u0e23\u0e37\u0e2d",  # or
)

_VAGUE_TERMS = {
    "source",
    "token",
    "admin",
    "policy",
    "process",
    "step",
    "steps",
    "\u0e02\u0e31\u0e49\u0e19\u0e15\u0e2d\u0e19",  # process/step
    "\u0e19\u0e42\u0e22\u0e1a\u0e32\u0e22",  # policy
    "\u0e40\u0e23\u0e37\u0e48\u0e2d\u0e07\u0e19\u0e35\u0e49",  # this topic
    "\u0e2d\u0e31\u0e19\u0e19\u0e35\u0e49",  # this one
}

_NOISY_PREFIXES = (
    "please ",
    "pls ",
    "can you ",
    "could you ",
    "help me ",
    "i want to ",
    "\u0e0a\u0e48\u0e27\u0e22",  # help
    "\u0e02\u0e2d",  # request/please
)

_DETERMINISTIC_THAI_POLITE_PREFIX_RE = re.compile(
    r"^(?:ช่วย(?:บอก|อธิบาย|สรุป(?:ภาพรวม|เนื้อหา|สาระสำคัญ)?(?:ของ(?:เอกสาร)?)?)(?:ให้)?(?:หน่อย)?(?:ว่า)?|"
    r"อยาก(?:จะ)?(?:ทราบ|รู้)(?:ว่า)?|"
    r"ขอ(?:ทราบ|ถาม|ดู|สรุป(?:ภาพรวม|เนื้อหา|สาระสำคัญ)?(?:ของ(?:เอกสาร)?)?)(?:ว่า)?|"
    r"สรุป(?:ภาพรวม|เนื้อหา|สาระสำคัญ)?(?:ของ(?:เอกสาร)?)?|"
    r"บอก(?:ให้)?หน่อย(?:ว่า)?)\s*",
    re.IGNORECASE,
)

_DETERMINISTIC_THAI_POLITE_SUFFIX_RE = re.compile(
    r"\s*(?:(?:ให้)?หน่อย(?:ครับ|ค่ะ|คะ)?|ครับ|ค่ะ|คะ|นะครับ|นะคะ)\s*$",
    re.IGNORECASE,
)


_GENERIC_KEYWORDS = {
    "please",
    "pls",
    "help",
    "source",
    "admin",
    "policy",
    "process",
    "step",
    "steps",
    "document",
    "docs",
    "info",
    "information",
    "\u0e0a\u0e48\u0e27\u0e22",
    "\u0e02\u0e2d",
    "\u0e02\u0e31\u0e49\u0e19\u0e15\u0e2d\u0e19",
    "\u0e19\u0e42\u0e22\u0e1a\u0e32\u0e22",
    "\u0e40\u0e2d\u0e01\u0e2a\u0e32\u0e23",
    "\u0e02\u0e49\u0e2d\u0e21\u0e39\u0e25",
}

_PROMPT = """You transform a user query for document retrieval.
Return JSON only with this shape:
{"canonical_query":"...","keywords":["..."]}

Rules:
- Preserve the user's original intent.
- Do not answer the question.
- Do not add facts, assumptions, policy names, or synonyms not present in the original query.
- canonical_query must be concise and suitable for embedding/reranking.
- keywords must contain ONLY terms present in the original query.
- Extract keywords only when they are alphanumeric codes, document IDs, English acronyms, product names, proper nouns, or highly specific technical jargon.
- Never extract generic verbs, broad policy words, conversational clutter, or relational stop words.
- If unsure, return the cleaned original query and an empty keywords list.
"""


def _clean_query(query: str) -> str:
    cleaned = (query or "").strip()
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return normalize_identifier_spacing(cleaned)


def _strip_deterministic_polite_prefix(query: str) -> str:
    """Remove only anchored, closed-list Thai conversational prefixes and suffixes."""

    stripped = _DETERMINISTIC_THAI_POLITE_PREFIX_RE.sub("", query, count=1).strip()
    stripped = _DETERMINISTIC_THAI_POLITE_SUFFIX_RE.sub("", stripped, count=1).strip()
    return stripped or query



def _query_hash(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:12]


def _contains_thai(text: str) -> bool:
    return any("\u0e00" <= char <= "\u0e7f" for char in text)


def _contains_latin(text: str) -> bool:
    return any(("a" <= char.lower() <= "z") for char in text)


def _needs_llm(cleaned_query: str) -> tuple[bool, str]:
    # Exact document locators are more valuable than a stylistic rewrite.
    # Keep them deterministic so an LLM cannot turn ``หมวดที่ 5`` into the
    # semantically different ``ข้อ 5`` before retrieval.
    if extract_query_locators(cleaned_query):
        return False, "structured_selector"
    lowered = cleaned_query.casefold()
    if len(cleaned_query) >= 120:
        return True, "long_query"
    if any(marker in lowered for marker in _MULTI_CLAUSE_MARKERS):
        return True, "multi_clause"
    if any(term in lowered for term in _VAGUE_TERMS):
        return True, "vague_terms"
    if any(lowered.startswith(prefix) for prefix in _NOISY_PREFIXES):
        return True, "noisy_prefix"
    if _contains_thai(cleaned_query) and _contains_latin(cleaned_query):
        return True, "mixed_language"
    return False, "deterministic"


def _is_specific_keyword(keyword: str, original_query: str) -> bool:
    kw = _clean_query(keyword)
    if not kw:
        return False
    if len(kw) < 2 or len(kw) > 64:
        return False

    kw_folded = kw.casefold()
    original_folded = original_query.casefold()
    if kw_folded not in original_folded:
        return False
    if kw_folded in _GENERIC_KEYWORDS:
        return False

    has_latin = _contains_latin(kw)
    has_digit = any(char.isdigit() for char in kw)
    has_thai = _contains_thai(kw)
    has_upper_acronym = bool(re.fullmatch(r"[A-Z0-9][A-Z0-9_-]{1,}", kw))
    has_code_like = bool(re.search(r"[A-Za-z]+[-_/]?\d+|\d+[-_/]?[A-Za-z]+", kw))
    has_multi_word_specific = len(kw.split()) > 1 and any(
        token.casefold() not in _GENERIC_KEYWORDS for token in kw.split()
    )

    return (
        has_upper_acronym
        or has_code_like
        or has_digit
        or has_multi_word_specific
        or (has_latin and len(kw) >= 3)
        or (has_thai and len(kw) >= 4)
    )


def _filter_keywords(
    keywords: list[Any],
    original_query: str,
    *,
    max_keywords: int,
) -> list[str]:
    filtered: list[str] = []
    seen: set[str] = set()

    for raw in keywords:
        if not isinstance(raw, str):
            continue
        keyword = _clean_query(raw).strip(".,;:()[]{}")
        key = keyword.casefold()
        if key in seen:
            continue
        if not _is_specific_keyword(keyword, original_query):
            continue
        filtered.append(keyword)
        seen.add(key)
        if len(filtered) >= max_keywords:
            break

    return filtered


def _canonical_is_safe(canonical_query: str, original_query: str) -> bool:
    """Reject rewrites that add identifiers, numbers, or Latin terms."""
    if len(canonical_query) > max(len(original_query) * 2, len(original_query) + 48):
        return False

    original_numbers = set(re.findall(r"\d+(?:[._/-]\d+)*", original_query))
    canonical_numbers = set(re.findall(r"\d+(?:[._/-]\d+)*", canonical_query))
    if not canonical_numbers.issubset(original_numbers):
        return False

    # A shared numeral does not make Thai section/article locators
    # interchangeable.  Reject additions, deletions, and kind changes.
    canonical_locators = {
        (locator.kind, locator.value)
        for locator in extract_query_locators(canonical_query)
    }
    original_locators = {
        (locator.kind, locator.value)
        for locator in extract_query_locators(original_query)
    }
    if canonical_locators != original_locators:
        return False

    # Identifiers are high-value grounding constraints. A rewrite may clean
    # their spacing but must never delete one from the retrieval query.
    original_identifiers = extract_normalized_identifiers(original_query)
    canonical_identifiers = extract_normalized_identifiers(canonical_query)
    if not original_identifiers.issubset(canonical_identifiers):
        return False

    original_terms = set(re.findall(r"[A-Za-z][A-Za-z0-9_-]{1,}", original_query.casefold()))
    canonical_terms = set(re.findall(r"[A-Za-z][A-Za-z0-9_-]{1,}", canonical_query.casefold()))
    return canonical_terms.issubset(original_terms)


def _build_lexical_query(canonical_query: str, keywords: list[str]) -> str:
    locators = extract_query_locators(canonical_query)
    if locators:
        # PostgreSQL full-text ranking should receive the precise locator, not
        # conversational Thai around it.  The unchanged canonical query still
        # feeds embeddings and the cross-encoder.
        return " ".join(_locator_lexical_anchor(locator) for locator in locators)

    parts: list[str] = []
    seen: set[str] = set()
    for value in [canonical_query, *keywords]:
        cleaned = _clean_query(value)
        key = cleaned.casefold()
        if cleaned and key not in seen:
            parts.append(cleaned)
            seen.add(key)
    return " ".join(parts)


def _fallback(
    original_query: str,
    reason: str,
    *,
    max_keywords: int,
) -> TransformedQuery:
    cleaned = _clean_query(original_query)
    canonical = _strip_deterministic_polite_prefix(cleaned)
    keywords: list[str] = []
    lexical = _build_lexical_query(canonical, keywords)
    return TransformedQuery(
        original_query=original_query,
        canonical_query=canonical,
        lexical_query=lexical,
        keywords=keywords[:max_keywords],
        used_llm=False,
        transform_reason=reason,
    )


def fallback_transformed_query(
    original_query: str,
    reason: str = "fallback",
) -> TransformedQuery:
    """Build a deterministic fallback without reading settings."""
    return _fallback(original_query, reason, max_keywords=0)


def _parse_llm_json(content: str) -> dict[str, Any]:
    raw = content.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


async def _transform_with_ollama(
    cleaned_query: str,
    *,
    model: str,
    base_url: str,
    timeout: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _PROMPT},
            {"role": "user", "content": cleaned_query},
        ],
        "stream": False,
        "options": {
            "temperature": 0,
            "seed": 42,
            "top_k": 1,
            "top_p": 1.0,
            "presence_penalty": 0.0,
            "num_predict": 160,
        },
        "keep_alive": "4h",
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(f"{base_url}/api/chat", json=payload)
        response.raise_for_status()
    data = response.json()
    content = data.get("message", {}).get("content", "")
    return _parse_llm_json(content)


def _log_transform_result(result: TransformedQuery, *, fallback_reason: str | None = None) -> None:
    settings = get_settings()
    metadata = {
        "query_hash": _query_hash(result.original_query),
        "canonical_hash": _query_hash(result.canonical_query),
        "query_len": len(result.original_query),
        "canonical_len": len(result.canonical_query),
        "keyword_count": len(result.keywords),
        "used_llm": result.used_llm,
        "reason": result.transform_reason,
        "fallback_reason": fallback_reason,
    }
    if settings.log_raw_queries:
        logger.info(
            "Query transform: %s raw=%r canonical=%r lexical=%r keywords=%r",
            metadata,
            result.original_query,
            result.canonical_query,
            result.lexical_query,
            result.keywords,
        )
    else:
        logger.info("Query transform: %s", metadata)


async def transform_query(original_query: str) -> TransformedQuery:
    """Transform a user query for retrieval with safe deterministic fallback."""
    settings = get_settings()
    mode = (settings.query_transform_mode or "hybrid").lower()
    max_keywords = max(0, int(settings.query_transform_max_keywords))

    if mode == "off":
        result = TransformedQuery(
            original_query=original_query,
            canonical_query=original_query,
            lexical_query=original_query,
            keywords=[],
            used_llm=False,
            transform_reason="off",
        )
        _log_transform_result(result)
        return result

    fallback = _fallback(original_query, "deterministic", max_keywords=max_keywords)
    if mode == "rules":
        _log_transform_result(fallback)
        return fallback

    if mode not in {"hybrid", "llm"}:
        _log_transform_result(fallback, fallback_reason="invalid_mode")
        return fallback

    should_use_llm, reason = _needs_llm(fallback.canonical_query)
    if reason == "structured_selector":
        # Structured locators are retrieval constraints, not prose to rewrite.
        # Honor this even when operators force general query transformation to
        # ``llm`` mode.
        result = _fallback(original_query, reason, max_keywords=max_keywords)
        _log_transform_result(result)
        return result
    if mode == "hybrid" and not should_use_llm:
        _log_transform_result(fallback)
        return fallback

    try:
        model = settings.query_transform_model or settings.llm_model
        data = await _transform_with_ollama(
            fallback.canonical_query,
            model=model,
            base_url=settings.ollama_base_url,
            timeout=float(settings.query_transform_timeout_seconds),
        )
        canonical = _clean_query(str(data.get("canonical_query") or ""))
        if not canonical:
            _log_transform_result(fallback, fallback_reason="empty_canonical")
            return fallback
        if not _canonical_is_safe(canonical, fallback.canonical_query):
            _log_transform_result(fallback, fallback_reason="unsafe_canonical")
            return fallback

        raw_keywords = data.get("keywords") or []
        if not isinstance(raw_keywords, list):
            raw_keywords = []
        keywords = _filter_keywords(
            raw_keywords,
            original_query=fallback.canonical_query,
            max_keywords=max_keywords,
        )
        result = TransformedQuery(
            original_query=original_query,
            canonical_query=canonical,
            lexical_query=_build_lexical_query(canonical, keywords),
            keywords=keywords,
            used_llm=True,
            transform_reason=reason if mode == "hybrid" else "llm_forced",
        )
        _log_transform_result(result)
        return result
    except Exception as exc:
        logger.warning(
            "Query transform LLM fallback: reason=%s query_hash=%s error=%s",
            reason,
            _query_hash(original_query),
            exc,
        )
        _log_transform_result(fallback, fallback_reason=type(exc).__name__)
        return fallback
