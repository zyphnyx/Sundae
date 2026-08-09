"""Deterministic answer contract and renderer for structural lookups.

``SECTION_LOOKUP`` questions already carry an exact document locator such as
``หมวดที่ 1`` or ``ข้อ 3``.  Letting a language model rewrite that evidence is
both slower and less reliable than rendering the selected structure directly.
This module therefore slices the requested structure, preserves source order,
and emits bounded, cited plain text from server-owned rules only.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from app.utils.overview_evidence import extract_overview_topics
from app.utils.query_intent import QueryLocator, extract_query_locators


@dataclass(frozen=True, slots=True)
class SectionAnswerContract:
    """Server-owned output bounds for a structural lookup answer."""

    max_bullets: int = 5
    max_chars_per_bullet: int = 320
    max_heading_chars: int = 220


SECTION_LOOKUP_CONTRACT = SectionAnswerContract()


@dataclass(frozen=True, slots=True)
class _EvidenceLine:
    source_index: int
    text: str


@dataclass(frozen=True, slots=True)
class _LocatedStructure:
    selector: QueryLocator
    heading: str | None
    heading_source_index: int | None
    lines: tuple[_EvidenceLine, ...]


@dataclass(frozen=True, slots=True)
class _ArticleBlock:
    locator: QueryLocator
    source_index: int
    lines: tuple[_EvidenceLine, ...]


_LEADING_DECORATION_RE = re.compile(
    r"^\s*(?:(?:#{1,6})\s*|[•·●▪◦]\s*|[-*]\s+)",
)
_MARKER_PREFIX_STRIP = " \t:;,.-–—|#*•·●▪◦()[]"
_LINE_EDGE_STRIP = " \t:;,.-–—|#*•·●▪◦"
_MALFORMED_THAI_GLYPH_SPACING_RE = re.compile(
    r"[\u0e01-\u0e2e]\s+\u0e32(?=[\u0e01-\u0e3a\u0e40-\u0e4e])"
)
_DOCUMENT_ARTIFACT_RE = re.compile(
    r"(?:^ref\s*:|^หน้า\s*\d+\s*(?:ของ|/)|\bpage\s+\d+\s+of\s+\d+\b|"
    r"ลงลายมือชื่อ|ลายมือชื่อ|กรมพัฒนาธุรกิจการค้า|กระทรวงพาณิชย์|"
    r"นายทะเบียน|ผู้ขอจดทะเบียน)",
    re.IGNORECASE,
)
_DEFINITION_RE = re.compile(
    r"[\"“](?P<term>[^\"”\n]{1,80})[\"”]\s*"
    r"(?P<verb>หมายถึง|means?\b|refers?\s+to\b)",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _clean_line(raw_line: str) -> str:
    cleaned = _LEADING_DECORATION_RE.sub("", raw_line or "", count=1)
    cleaned = re.sub(r"ทมวด[ \t]*ที่", "หมวดที่", cleaned)
    # Parentheses and brackets can be substantive legal text at the end of a
    # line, e.g. ``จำกัด (มหาชน)``.  Strip only presentation decoration here.
    return " ".join(cleaned.split()).strip(_LINE_EDGE_STRIP)


def _marker_first_locator(text: str) -> QueryLocator | None:
    """Return a locator only when it structurally starts the line."""

    for locator in extract_query_locators(text):
        index = text.casefold().find(locator.raw_text.casefold())
        if index < 0:
            continue
        if not text[:index].strip(_MARKER_PREFIX_STRIP):
            return locator
    return None


def _canonical_heading(raw_line: str, selector: QueryLocator) -> str | None:
    """Return the richest safe heading matching *selector*."""

    for topic in extract_overview_topics(raw_line):
        if any(
            locator.kind == selector.kind and locator.value == selector.value
            for locator in extract_query_locators(topic)
        ):
            return topic
    cleaned = _clean_line(raw_line)
    locator = _marker_first_locator(cleaned)
    if (
        locator is not None
        and locator.kind == selector.kind
        and locator.value == selector.value
        and len(cleaned) <= SECTION_LOOKUP_CONTRACT.max_heading_chars
    ):
        return cleaned
    return None


def _locate_structure(
    query_text: str,
    source_texts: Sequence[str],
) -> _LocatedStructure | None:
    selectors = extract_query_locators(query_text)
    if len(selectors) != 1:
        return None
    selector = selectors[0]
    active = False
    found = False
    stopped = False
    heading: str | None = None
    heading_source_index: int | None = None
    article_container: QueryLocator | None = None
    selected_lines: list[_EvidenceLine] = []

    for source_index, source in enumerate(source_texts, start=1):
        for raw_line in (source or "").splitlines():
            cleaned = _clean_line(raw_line)
            if not cleaned:
                continue
            line_locator = _marker_first_locator(cleaned)

            if line_locator is not None:
                if (
                    not active
                    and selector.kind == "article"
                    and line_locator.kind in {"section", "chapter"}
                ):
                    article_container = line_locator
                same_level = line_locator.kind == selector.kind
                same_target = same_level and line_locator.value == selector.value
                if same_target:
                    active = True
                    found = True
                    if selector.kind in {"section", "chapter"}:
                        candidate = _canonical_heading(raw_line, selector)
                        if candidate and (heading is None or len(candidate) > len(heading)):
                            heading = candidate
                            heading_source_index = source_index
                        # Contextualized Docling chunks can repeat the section
                        # heading before every article.  It is context, not a
                        # second answer unit.
                        continue
                    selected_lines.append(_EvidenceLine(source_index, cleaned))
                    continue

                if active and same_level:
                    stopped = True
                    break
                if (
                    active
                    and selector.kind == "article"
                    and line_locator.kind in {"section", "chapter"}
                ):
                    if (
                        article_container is not None
                        and line_locator.kind == article_container.kind
                        and line_locator.value == article_container.value
                    ):
                        # Docling can repeat a parent heading before an article
                        # continuation.  Keep the continuation but do not emit
                        # the repeated parent as article text.
                        continue
                    stopped = True
                    break

            if active:
                selected_lines.append(_EvidenceLine(source_index, cleaned))

        if stopped:
            break

    if not found:
        return None
    return _LocatedStructure(
        selector=selector,
        heading=heading,
        heading_source_index=heading_source_index,
        lines=tuple(selected_lines),
    )


def _article_blocks(lines: Sequence[_EvidenceLine]) -> list[_ArticleBlock]:
    blocks: list[_ArticleBlock] = []
    current_locator: QueryLocator | None = None
    current_source_index = 0
    current_lines: list[_EvidenceLine] = []

    def flush() -> None:
        nonlocal current_locator, current_source_index, current_lines
        if current_locator is not None and current_lines:
            blocks.append(
                _ArticleBlock(
                    locator=current_locator,
                    source_index=current_source_index,
                    lines=tuple(current_lines),
                )
            )
        current_locator = None
        current_source_index = 0
        current_lines = []

    for line in lines:
        locator = _marker_first_locator(line.text)
        if locator is not None and locator.kind == "article":
            flush()
            current_locator = locator
            current_source_index = line.source_index
            current_lines = [line]
        elif locator is not None and locator.kind in {"section", "chapter"}:
            flush()
        elif current_locator is not None:
            current_lines.append(line)
    flush()
    return blocks


def _is_safe_render_unit(text: str, *, max_chars: int) -> bool:
    if not (12 <= len(text) <= max_chars):
        return False
    if not any(character.isalpha() for character in text):
        return False
    if _MALFORMED_THAI_GLYPH_SPACING_RE.search(text):
        return False
    if _DOCUMENT_ARTIFACT_RE.search(text):
        return False
    if "\ufffd" in text or "_" in text:
        return False
    if text.count("(") != text.count(")"):
        return False
    if text.count("[") != text.count("]"):
        return False
    return not text.endswith((",", ";", ":", "-", "–", "—", "/", "(", "[", "…"))


def _article_label(locator: QueryLocator) -> str:
    if any("ก" <= character <= "๛" for character in locator.raw_text):
        return f"ข้อ {locator.value}"
    return f"Article {locator.value}"


def _normalize_article_display(text: str, locator: QueryLocator) -> str:
    """Add presentation spacing after a structural marker without rewriting it."""

    index = text.casefold().find(locator.raw_text.casefold())
    if index < 0:
        return text
    marker_end = index + len(locator.raw_text)
    prefix = text[:marker_end]
    tail = text[marker_end:].lstrip()
    punctuation = ""
    if tail.startswith((".", ")", ":")):
        punctuation = tail[0]
        tail = tail[1:].lstrip()
    if not tail:
        return prefix + punctuation
    return f"{prefix}{punctuation} {tail}"


def _definition_summary(
    block: _ArticleBlock,
    text: str,
    *,
    max_chars: int,
) -> str | None:
    terms: list[str] = []
    uses_thai = False
    for match in _DEFINITION_RE.finditer(text):
        term = " ".join(match.group("term").split()).strip(" \t:;,.-–—")
        if not term or term.casefold() in {value.casefold() for value in terms}:
            continue
        terms.append(term)
        uses_thai = uses_thai or match.group("verb").startswith("หมาย")
    if not terms:
        return None

    label = _article_label(block.locator)
    if uses_thai:
        prefix = f"{label}: คำนิยาม {len(terms)} รายการ — "
        rendered_terms = [f"“{term}”" for term in terms]
    else:
        prefix = f"{label}: {len(terms)} definitions — "
        rendered_terms = [f'“{term}”' for term in terms]
    candidate = prefix + ", ".join(rendered_terms)
    if len(candidate) <= max_chars:
        return candidate

    count_only = (
        f"{label}: มีคำนิยามคำสำคัญ {len(terms)} รายการ"
        if uses_thai
        else f"{label}: contains {len(terms)} defined terms"
    )
    return count_only if len(count_only) <= max_chars else None


def _render_article_block(
    block: _ArticleBlock,
    *,
    max_chars: int,
) -> str | None:
    normalized_lines = [line.text for line in block.lines if line.text]
    if not normalized_lines:
        return None
    normalized_lines[0] = _normalize_article_display(
        normalized_lines[0],
        block.locator,
    )
    complete = " ".join(normalized_lines)
    if _is_safe_render_unit(complete, max_chars=max_chars):
        return complete

    definition = _definition_summary(
        block,
        complete,
        max_chars=max_chars,
    )
    if definition is not None:
        return definition

    # Prefer a complete source line over arbitrary character slicing.  This
    # keeps a long continuation from invalidating an otherwise useful lead.
    first_line = normalized_lines[0]
    if _is_safe_render_unit(first_line, max_chars=max_chars):
        return first_line

    label = _article_label(block.locator)
    marker = _marker_first_locator(first_line)
    body = first_line
    if marker is not None:
        marker_index = body.casefold().find(marker.raw_text.casefold())
        body = body[marker_index + len(marker.raw_text):].lstrip(" \t:;,.–—-)")
    for sentence in _SENTENCE_BOUNDARY_RE.split(body):
        sentence = " ".join(sentence.split()).strip()
        candidate = f"{label}: {sentence}" if sentence else ""
        if candidate and _is_safe_render_unit(candidate, max_chars=max_chars):
            return candidate
    return None


def _fallback_body_units(
    lines: Sequence[_EvidenceLine],
    *,
    max_units: int,
    max_chars: int,
) -> list[tuple[int, str]]:
    selected: list[tuple[int, str]] = []
    seen: set[str] = set()
    for line in lines:
        if _marker_first_locator(line.text) is not None:
            continue
        if not _is_safe_render_unit(line.text, max_chars=max_chars):
            continue
        key = re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", line.text.casefold())
        if not key or key in seen:
            continue
        seen.add(key)
        selected.append((line.source_index, line.text))
        if len(selected) >= max_units:
            break
    return selected


def build_section_lookup_response(
    query_text: str,
    source_texts: Sequence[str],
    *,
    contract: SectionAnswerContract = SECTION_LOOKUP_CONTRACT,
) -> str | None:
    """Render one exact structural locator without calling an LLM.

    The response contains at most five source-ordered bullets, never slices a
    source line at an arbitrary character boundary, and cites every displayed
    unit.  A repeated target heading is ignored; a different same-level
    locator closes the selected range.
    """

    if not source_texts or contract.max_bullets <= 0:
        return None
    located = _locate_structure(query_text, source_texts)
    if located is None:
        return None

    rendered: list[str] = []
    if located.heading and located.heading_source_index is not None:
        if len(located.heading) <= contract.max_heading_chars:
            rendered.append(f"{located.heading} [{located.heading_source_index}]")

    bullets: list[tuple[int, str]] = []
    seen_articles: set[tuple[str, str]] = set()
    for block in _article_blocks(located.lines):
        key = (block.locator.kind, block.locator.value)
        if key in seen_articles:
            continue
        text = _render_article_block(
            block,
            max_chars=contract.max_chars_per_bullet,
        )
        if text is None:
            continue
        seen_articles.add(key)
        bullets.append((block.source_index, text))
        if len(bullets) >= contract.max_bullets:
            break

    if not bullets:
        bullets = _fallback_body_units(
            located.lines,
            max_units=contract.max_bullets,
            max_chars=contract.max_chars_per_bullet,
        )
    if rendered and bullets:
        rendered.append("")
    rendered.extend(f"- {text} [{source_index}]" for source_index, text in bullets)

    # A bare marker such as "หมวดที่ 1" contains no answerable title.  Do not
    # claim success unless at least one body unit was safely rendered.
    if not bullets:
        if not located.heading:
            return None
        heading_locators = extract_query_locators(located.heading)
        if heading_locators and located.heading.strip().casefold() == (
            heading_locators[0].raw_text.strip().casefold()
        ):
            return None
    return "\n".join(rendered) if rendered else None
