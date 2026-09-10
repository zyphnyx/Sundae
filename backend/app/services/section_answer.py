"""Deterministic renderer for literal structural extraction.

A structural locator determines evidence scope, not answer style.  Callers use
this renderer only for literal extract/show/list operations.  Summaries,
explanations, comparisons, and analyses use grounded generation instead.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from app.utils.overview_evidence import extract_overview_topics
from app.utils.query_intent import QueryLocator, extract_query_locators


@dataclass(frozen=True, slots=True)
class SectionAnswerContract:
    """Server-owned output budget for literal structural extraction."""

    max_response_chars: int = 8_000
    max_bullets: int | None = None
    # Preferred size for compact extractive units.  A longer substantive
    # article may still be preserved when the total response budget allows it.
    max_chars_per_bullet: int | None = 320
    max_heading_chars: int = 220


SECTION_LOOKUP_CONTRACT = SectionAnswerContract()

STRUCTURAL_CONTINUATION_NOTICE_TH = (
    "ขอบเขตนี้ยาวเกินกว่าจะแสดงครบในคำตอบเดียว "
    "จึงแบ่งเป็นหลายส่วนและกำลังแสดงส่วนที่ {page} จาก {total}"
)
STRUCTURAL_CONTINUATION_NOTICE_EN = (
    "This scope is too long for one response; showing part {page} of {total}."
)


def resolved_structural_scope_sources(
    source_texts: Sequence[str],
    source_metadata: Sequence[Any] | None,
) -> tuple[tuple[str, tuple[tuple[int, str], ...]], ...]:
    """Group exact structural slices by locator with citation indexes.

    This is the single handoff adapter shared by generation and finalization;
    both therefore validate the same canonical WHERE result.
    """

    if source_metadata is None or len(source_metadata) != len(source_texts):
        return ()
    order: list[str] = []
    grouped: dict[str, list[tuple[int, str]]] = {}
    seen: dict[str, set[tuple[int, str]]] = {}
    for source_index, (text, metadata) in enumerate(
        zip(source_texts, source_metadata),
        start=1,
    ):
        if not bool(getattr(metadata, "structurally_required", False)):
            continue
        group_ids = tuple(getattr(metadata, "structural_group_ids", ()) or ())
        scope_id = getattr(metadata, "structural_scope_id", None)
        if not group_ids and scope_id:
            group_ids = (str(scope_id),)
        for group_id in group_ids:
            if not group_id:
                continue
            if group_id not in grouped:
                order.append(group_id)
                grouped[group_id] = []
                seen[group_id] = set()
            identity = (source_index, text)
            if identity in seen[group_id]:
                continue
            seen[group_id].add(identity)
            grouped[group_id].append(identity)
    return tuple((group_id, tuple(grouped[group_id])) for group_id in order)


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
_DOCUMENT_ARTIFACT_LINE_RE = re.compile(
    r"(?:^ref(?:erence)?\s*[:#].*$|"
    r"^(?:หน้า|เลขหน้า)\s*[0-9๐-๙]+\s*(?:ของ|/).*$|"
    r"^page\s+[0-9]+\s+(?:of|/)\s*[0-9]+$|"
    r"^[_\W]*(?:ลงลายมือชื่อ|ลายมือชื่อ|ลงชื่อ|signature)"
    r"\s*(?:[_:().\-–—]*|\([^)]{0,120}\)|"
    r"(?:พลเอก|พลโท|พลตรี|พันเอก|พันโท|พันตรี|ร้อยเอก|ร้อยโท|ร้อยตรี)"
    r"\s*[_:().\-–—]*)$|"
    r"^[_\W]*(?:นายทะเบียน|(?:กรรมการ)?ผู้ขอจดทะเบียน|ผู้ลงนาม)"
    r"\s*[_:().\-–—]*$|"
    r"^รับจดทะเบียน.{0,80}$|"
    r"^จ[ััต]?[ดต]พิมพ์\s+เมื่อเวลา.{0,40}$|"
    r"^เลข?ย?ที่\s*[0-9].{0,100}$|"
    r"^[0-9๐-๙]{1,2}\s+[^\s]+\s+[0-9๐-๙]{4}\s+เวลา\s+.{0,30}$|"
    r"^\([^()]{1,120}\)$|"
    r"^กรมพัฒนาธุรกิจการค้า(?:\s+กระทรวงพาณิชย์)?\s*$|"
    r"^กระทรวงพาณิชย์\s*$)",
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


def _is_document_artifact_line(text: str) -> bool:
    return bool(_DOCUMENT_ARTIFACT_LINE_RE.fullmatch(" ".join(text.split())))


def _is_safe_render_unit(text: str, *, max_chars: int | None) -> bool:
    if len(text) < 12 or (max_chars is not None and len(text) > max_chars):
        return False
    if not any(character.isalpha() for character in text):
        return False
    if _MALFORMED_THAI_GLYPH_SPACING_RE.search(text):
        return False
    if _is_document_artifact_line(text):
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
    max_chars: int | None,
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
    if max_chars is None or len(candidate) <= max_chars:
        return candidate

    count_only = (
        f"{label}: มีคำนิยามคำสำคัญ {len(terms)} รายการ"
        if uses_thai
        else f"{label}: contains {len(terms)} defined terms"
    )
    return count_only if max_chars is None or len(count_only) <= max_chars else None


def _render_article_block(
    block: _ArticleBlock,
    *,
    max_chars: int | None,
) -> str | None:
    normalized_lines = [
        line.text
        for line in block.lines
        if line.text and not _is_document_artifact_line(line.text)
    ]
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
    # A long substantive clause is safer than silently omitting that clause.
    # The caller still enforces the total response budget and can route to
    # grounded generation when the complete bounded scope does not fit.
    return complete if _is_safe_render_unit(complete, max_chars=None) else None


def _fallback_body_units(
    lines: Sequence[_EvidenceLine],
    *,
    max_units: int | None,
    max_chars: int | None,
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
        if max_units is not None and len(selected) >= max_units:
            break
    return selected


def build_section_summary_evidence_catalog(
    query_text: str,
    source_texts: Sequence[str],
    *,
    max_unit_chars: int = 800,
    max_units: int = 96,
) -> tuple[
    str,
    dict[str, tuple[int, str]],
    dict[str, tuple[str, ...]],
]:
    """Build source-owned units for model-selected structural operations.

    The model receives IDs and exact evidence, then selects the important IDs;
    it never authors displayed wording.  Units are scoped by the resolved
    structural locator and retain their original source index for citations.
    Limits here protect prompt/response budgets rather than imposing a semantic
    item cutoff on the answer.
    """

    if max_unit_chars <= 0 or max_units <= 0:
        return "", {}, {}
    selectors = extract_query_locators(query_text)
    if not selectors:
        return "", {}, {}
    located_structures = [
        located
        for selector in selectors
        if (located := _locate_structure(selector.raw_text, source_texts)) is not None
    ]
    if len(located_structures) != len(selectors):
        return "", {}, {}

    catalog: dict[str, tuple[int, str]] = {}
    catalog_labels: dict[str, str] = {}
    selector_evidence_ids: list[list[str]] = [
        [] for _selector in located_structures
    ]
    source_unit_counts: dict[int, int] = {}
    seen_units: set[str] = set()
    for selector_index, located in enumerate(located_structures):
        for block in _article_blocks(located.lines):
            if len(catalog) >= max_units:
                break
            label = _article_label(block.locator)
            for line_index, evidence_line in enumerate(block.lines):
                if len(catalog) >= max_units:
                    break
                unit = evidence_line.text
                if line_index == 0:
                    unit = _normalize_article_display(unit, block.locator)
                if not _is_safe_render_unit(unit, max_chars=max_unit_chars):
                    continue
                compact = re.sub(
                    r"[^0-9a-z\u0e00-\u0e7f]+",
                    "",
                    unit.casefold(),
                )
                if not compact or compact in seen_units:
                    continue
                seen_units.add(compact)
                source_index = evidence_line.source_index
                unit_number = source_unit_counts.get(source_index, 0) + 1
                source_unit_counts[source_index] = unit_number
                evidence_id = f"S{source_index}U{unit_number}"
                catalog[evidence_id] = (source_index, unit)
                catalog_labels[evidence_id] = label
                selector_evidence_ids[selector_index].append(evidence_id)
    if not catalog:
        return "", {}, {}

    coverage_bands: dict[str, tuple[str, ...]] = {}
    id_to_band: dict[str, str] = {}
    if len(selectors) > 1:
        for selector_index, ids in enumerate(selector_evidence_ids, start=1):
            if not ids:
                return "", {}, {}
            band = f"L{selector_index}"
            coverage_bands[band] = tuple(ids)
            id_to_band.update({evidence_id: band for evidence_id in ids})
    else:
        evidence_ids = list(catalog)
        band_count = min(10, max(1, (len(evidence_ids) + 2) // 3))
        band_size = (len(evidence_ids) + band_count - 1) // band_count
        for band_index in range(band_count):
            ids = tuple(
                evidence_ids[band_index * band_size : (band_index + 1) * band_size]
            )
            if not ids:
                continue
            band = f"B{band_index + 1}"
            coverage_bands[band] = ids
            id_to_band.update({evidence_id: band for evidence_id in ids})

    catalog_lines: list[str] = []
    for evidence_id, (source_index, unit) in catalog.items():
        label = catalog_labels.get(evidence_id, "โครงสร้างที่เลือก")
        catalog_lines.append(
            f"{evidence_id} | ช่วงหลักฐาน {id_to_band[evidence_id]} | "
            f"{label} | แหล่งอ้างอิง {source_index} | {unit}"
        )
    return "\n".join(catalog_lines), catalog, coverage_bands


def build_structural_scope_evidence_catalog(
    scope_sources: Sequence[
        tuple[str, Sequence[tuple[int, str]]]
    ],
    *,
    max_unit_chars: int = 800,
    max_units: int | None = None,
) -> tuple[
    str,
    dict[str, tuple[int, str]],
    dict[str, tuple[str, ...]],
]:
    """Build evidence from already-resolved canonical structural slices.

    Unlike the compatibility helper above, this function never locates a scope
    from query wording. ``scope_sources`` is the authoritative WHERE result;
    this function only converts that exact text into source-owned units.
    """

    if max_unit_chars <= 0 or (max_units is not None and max_units <= 0):
        return "", {}, {}
    catalog: dict[str, tuple[int, str]] = {}
    labels: dict[str, str] = {}
    ids_by_scope: list[list[str]] = []
    seen_units: set[tuple[int, str]] = set()

    for scope_number, (_scope_id, indexed_sources) in enumerate(
        scope_sources,
        start=1,
    ):
        lines: list[_EvidenceLine] = []
        container_locator: QueryLocator | None = None
        for source_index, source_text in indexed_sources:
            for raw_line in (source_text or "").splitlines():
                cleaned = _clean_line(raw_line)
                if not cleaned:
                    continue
                locator = _marker_first_locator(cleaned)
                if container_locator is None and locator is not None:
                    container_locator = locator
                if (
                    locator is not None
                    and container_locator is not None
                    and container_locator.kind in {"section", "chapter"}
                    and locator.kind == container_locator.kind
                    and locator.value == container_locator.value
                ):
                    # Contextualized chunks repeat their owner heading. The
                    # canonical scope already proves ownership, so the repeat
                    # is metadata rather than evidence content.
                    continue
                lines.append(_EvidenceLine(source_index, cleaned))

        scope_ids: list[str] = []
        source_unit_counts: dict[int, int] = {}
        blocks = _article_blocks(lines)
        candidates: list[tuple[int, str, str]] = []
        if blocks:
            for block in blocks:
                label = _article_label(block.locator)
                for line_index, evidence_line in enumerate(block.lines):
                    unit = evidence_line.text
                    if line_index == 0:
                        unit = _normalize_article_display(unit, block.locator)
                    candidates.append((evidence_line.source_index, unit, label))
            represented = {
                (source_index, re.sub(r"\s+", " ", unit).strip())
                for source_index, unit, _label in candidates
            }
            for evidence_line in lines:
                if _marker_first_locator(evidence_line.text) is not None:
                    continue
                key = (
                    evidence_line.source_index,
                    re.sub(r"\s+", " ", evidence_line.text).strip(),
                )
                if key not in represented:
                    candidates.append(
                        (
                            evidence_line.source_index,
                            evidence_line.text,
                            "โครงสร้างที่เลือก",
                        )
                    )
        else:
            candidates.extend(
                (source_index, unit, "โครงสร้างที่เลือก")
                for source_index, unit in _fallback_body_units(
                    lines,
                    max_units=None,
                    max_chars=max_unit_chars,
                )
            )

        for source_index, unit, label in candidates:
            if max_units is not None and len(catalog) >= max_units:
                break
            if not _is_safe_render_unit(unit, max_chars=max_unit_chars):
                continue
            compact = re.sub(
                r"[^0-9a-z\u0e00-\u0e7f]+",
                "",
                unit.casefold(),
            )
            dedupe_key = (source_index, compact)
            if not compact or dedupe_key in seen_units:
                continue
            seen_units.add(dedupe_key)
            unit_number = source_unit_counts.get(source_index, 0) + 1
            source_unit_counts[source_index] = unit_number
            evidence_id = (
                f"S{source_index}U{unit_number}"
                if len(scope_sources) == 1
                else f"L{scope_number}S{source_index}U{unit_number}"
            )
            catalog[evidence_id] = (source_index, unit)
            labels[evidence_id] = label
            scope_ids.append(evidence_id)
        ids_by_scope.append(scope_ids)

    if not catalog or any(not ids for ids in ids_by_scope):
        return "", {}, {}

    coverage_groups: dict[str, tuple[str, ...]] = {}
    if len(ids_by_scope) > 1:
        for scope_number, ids in enumerate(ids_by_scope, start=1):
            coverage_groups[f"L{scope_number}"] = tuple(ids)
    else:
        ids = ids_by_scope[0]
        band_count = min(10, max(1, (len(ids) + 2) // 3))
        band_size = (len(ids) + band_count - 1) // band_count
        for band_index in range(band_count):
            band_ids = tuple(
                ids[band_index * band_size : (band_index + 1) * band_size]
            )
            if band_ids:
                coverage_groups[f"B{band_index + 1}"] = band_ids

    id_to_group = {
        evidence_id: group
        for group, evidence_ids in coverage_groups.items()
        for evidence_id in evidence_ids
    }
    catalog_lines = [
        f"{evidence_id} | ช่วงหลักฐาน {id_to_group[evidence_id]} | "
        f"{labels[evidence_id]} | แหล่งอ้างอิง {source_index} | {unit}"
        for evidence_id, (source_index, unit) in catalog.items()
    ]
    return "\n".join(catalog_lines), catalog, coverage_groups


def _render_complete_article(
    located: _LocatedStructure,
    contract: SectionAnswerContract,
) -> str | None:
    """Preserve a literal article in full, with source-owned continuations."""

    groups: list[tuple[int, list[str]]] = []
    seen_headings: set[str] = set()
    repeated_heading = False
    for line in located.lines:
        text = line.text
        if _is_document_artifact_line(text):
            continue
        locator = _marker_first_locator(text)
        if locator is not None and locator.kind == "article":
            text = _normalize_article_display(text, locator)
            # Docling repeats context headings, not whole answer units. Keep
            # the body after every repetition, including restarted sublists.
            if text in seen_headings:
                repeated_heading = True
                continue
            seen_headings.add(text)
        if not groups or groups[-1][0] != line.source_index:
            groups.append((line.source_index, []))
        groups[-1][1].append(text)

    if not groups:
        return None
    complete = " ".join(text for _source, lines in groups for text in lines)
    # Validate the complete article, not each short subitem such as "(1) ตาย".
    if not _is_safe_render_unit(complete, max_chars=None):
        return None
    preserve_lines = repeated_heading or any(
        re.match(r"^\(?[0-9๐-๙]+[.)]", text)
        for _source, lines in groups for text in lines
    )
    rendered: list[str] = []
    for source_index, lines in groups:
        # Never substitute a title/summary for rejected or over-budget body
        # text. Preserve list boundaries and cite each complete source line;
        # joining across removed context headings creates a non-source unit.
        units = lines if preserve_lines else [" ".join(lines)]
        rendered.extend(f"- {unit} [{source_index}]" for unit in units)
    if contract.max_bullets is not None and len(rendered) > contract.max_bullets:
        return None
    answer = "\n".join(rendered)
    return answer if len(answer) <= contract.max_response_chars else None


def build_section_lookup_response(
    query_text: str,
    source_texts: Sequence[str],
    *,
    contract: SectionAnswerContract = SECTION_LOOKUP_CONTRACT,
) -> str | None:
    """Render one exact structural locator without calling an LLM.

    The response preserves source order, never slices a source line at an
    arbitrary character boundary, and cites every displayed unit.  The output
    is limited by a configurable total response budget rather than a semantic
    five-item cutoff.  If all valid items cannot fit, the renderer fails closed
    so the caller can use grounded generation instead of returning a partial
    literal extract.
    """

    if (
        not source_texts
        or contract.max_response_chars <= 0
        or (contract.max_bullets is not None and contract.max_bullets <= 0)
    ):
        return None
    located = _locate_structure(query_text, source_texts)
    if located is None:
        return None
    if located.selector.kind == "article":
        return _render_complete_article(located, contract)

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
        if (
            contract.max_bullets is not None
            and len(bullets) >= contract.max_bullets
        ):
            return None
        seen_articles.add(key)
        bullets.append((block.source_index, text))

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
    answer = "\n".join(rendered) if rendered else None
    if answer is not None and len(answer) > contract.max_response_chars:
        return None
    return answer


def build_paginated_section_lookup_response(
    query_text: str,
    source_texts: Sequence[str],
    *,
    max_response_chars: int = SECTION_LOOKUP_CONTRACT.max_response_chars,
    page_number: int = 1,
) -> str | None:
    """Render a complete-unit page and explicitly disclose continuation.

    This is used only after canonical scope navigation has proven the full
    structural range.  No evidence is silently dropped: if all complete units
    do not fit, the response states the exact page count.  Page state is kept
    out of retrieval; callers may expose a continuation control separately.
    """

    if not source_texts or max_response_chars <= 0 or page_number <= 0:
        return None
    generous_budget = max(
        max_response_chars,
        sum(len(text or "") for text in source_texts) * 2 + 1_000,
    )
    complete = build_section_lookup_response(
        query_text,
        source_texts,
        contract=SectionAnswerContract(
            max_response_chars=generous_budget,
            max_bullets=None,
            max_chars_per_bullet=None,
            max_heading_chars=SECTION_LOOKUP_CONTRACT.max_heading_chars,
        ),
    )
    if complete is None:
        return None
    if len(complete) <= max_response_chars:
        return complete

    units: list[str] = []
    for line in complete.splitlines():
        if len(line) <= max_response_chars - 200:
            units.append(line)
            continue
        # Preserve source wording and citation while splitting an exceptional
        # single-line clause at sentence boundaries.
        citations = " ".join(f"[{value}]" for value in re.findall(r"\[(\d+)\]", line))
        body = re.sub(r"\s*\[\d+\]\s*", " ", line).strip()
        prefix = "- " if body.startswith("-") else ""
        body = body.lstrip("- ")
        sentence_units = [
            sentence.strip()
            for sentence in _SENTENCE_BOUNDARY_RE.split(body)
            if sentence.strip()
        ]
        if len(sentence_units) <= 1:
            # No safe complete-unit split exists. Signal continuation rather
            # than slicing a sentence or falsely claiming missing evidence.
            sentence_units = [body]
        units.extend(
            f"{prefix}{sentence} {citations}".strip()
            for sentence in sentence_units
        )

    reserve = 180
    pages: list[list[str]] = []
    current: list[str] = []
    current_chars = 0
    for unit in units:
        addition = len(unit) + (1 if current else 0)
        if current and current_chars + addition > max_response_chars - reserve:
            pages.append(current)
            current = []
            current_chars = 0
        current.append(unit)
        current_chars += len(unit) + (1 if current_chars else 0)
    if current:
        pages.append(current)
    if not pages or page_number > len(pages):
        return None

    uses_thai = any("ก" <= char <= "๛" for char in query_text)
    notice_template = (
        STRUCTURAL_CONTINUATION_NOTICE_TH
        if uses_thai
        else STRUCTURAL_CONTINUATION_NOTICE_EN
    )
    notice = notice_template.format(page=page_number, total=len(pages))
    return "\n".join([notice, *pages[page_number - 1]])
