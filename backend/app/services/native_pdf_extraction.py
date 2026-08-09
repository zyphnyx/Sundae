"""Page-level native PDF quality assessment and extractor reconciliation.

PyMuPDF remains the geometry owner.  This module inspects the PDF's font and
text-operator evidence, recommends a native fallback only when multiple
signals agree, and aligns pdfplumber text back onto page geometry.  It is
deliberately document- and domain-agnostic.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any, Iterable, Literal, Sequence


ExtractionQualityStatus = Literal["trusted", "suspicious", "failed"]
CanonicalExtractionStatus = Literal[
    "native_primary",
    "native_rescued",
    "ocr_rescued",
]

_COMPARISON_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0E00-\u0E7F]{2,}")
_PUNCTUATION_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_NUMBER_ONLY_RE = re.compile(r"^[+-]?(?:\d[\d.,:/-]*)$")
_CONTROL_OR_PRIVATE_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\uE000-\uF8FF\uFFFD]")


@dataclass(frozen=True)
class CanonicalBlock:
    """One page-owned block selected for downstream canonical text."""

    page_number: int
    text: str
    bbox: tuple[float, float, float, float] | None
    reading_order: int
    block_type: str = "text"
    source_extractor: str = "pymupdf"
    primary_extractor: str = "pymupdf"
    recovery_reasons: tuple[str, ...] = ()
    confidence: float = 1.0
    column_id: str | None = None
    table_id: str | None = None
    source_block_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("CanonicalBlock requires a positive page number")
        if not self.text or not self.text.strip():
            raise ValueError("CanonicalBlock requires non-empty text")
        if self.reading_order < 0:
            raise ValueError("CanonicalBlock reading_order cannot be negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("CanonicalBlock confidence must be between 0 and 1")
        if self.bbox is not None:
            if len(self.bbox) != 4 or self.bbox[2] < self.bbox[0] or self.bbox[3] < self.bbox[1]:
                raise ValueError("CanonicalBlock has an invalid bbox")


@dataclass(frozen=True)
class FontResourceEvidence:
    """Font resource facts used by page quality assessment."""

    resource_name: str
    base_font: str
    used: bool
    has_to_unicode: bool
    subtype: str | None = None
    encoding: str | None = None
    embedded: bool = False


@dataclass(frozen=True)
class TextOperatorEvidence:
    """Bounded metrics from PDF text-showing operators."""

    text_operator_count: int
    non_whitespace_character_count: int
    fonts_used: tuple[str, ...] = ()
    undecodable_operand_count: int = 0


@dataclass(frozen=True)
class ExtractionQualityReport:
    """Generic page-level decision made before native fallback."""

    status: ExtractionQualityStatus
    score: float
    signals: tuple[str, ...]
    metrics: dict[str, int | float | str | bool | list[str]]
    fallback_recommended: bool


@dataclass(frozen=True)
class CanonicalPage:
    """Single source of page text and provenance for downstream processing."""

    page_number: int
    extraction_status: CanonicalExtractionStatus
    blocks: tuple[CanonicalBlock, ...]
    plain_text: str
    quality_report: ExtractionQualityReport
    extractors_used: tuple[str, ...]
    fallback_reasons: tuple[str, ...]
    parser_version: str

    def __post_init__(self) -> None:
        if self.page_number < 1 or not self.parser_version.strip():
            raise ValueError("CanonicalPage requires page and parser metadata")
        if any(block.page_number != self.page_number for block in self.blocks):
            raise ValueError("CanonicalPage cannot contain cross-page blocks")
        expected_text = "\n\n".join(block.text.strip() for block in self.blocks)
        if self.plain_text != expected_text:
            raise ValueError("CanonicalPage plain_text must be rebuilt from blocks")


def _visible_count(text: str) -> int:
    return sum(not character.isspace() for character in text)


def _comparison_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return "".join(character for character in normalized if character.isalnum())


def _comparison_tokens(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return {match.group(0) for match in _COMPARISON_TOKEN_RE.finditer(normalized)}


def _block_text(blocks: Sequence[CanonicalBlock]) -> str:
    return "\n".join(block.text for block in blocks)


def assess_page_extraction(
    *,
    page_number: int,
    primary_blocks: Sequence[CanonicalBlock],
    font_resources: Sequence[FontResourceEvidence],
    text_operators: TextOperatorEvidence,
    page_bbox: tuple[float, float, float, float],
    native_crosscheck_text: str | None = None,
) -> ExtractionQualityReport:
    """Assess one PyMuPDF page using multiple independent signals.

    Missing ``/ToUnicode`` is evidence, not a decision by itself.  Native
    fallback is recommended only when it combines with observable character
    loss, extractor disagreement, invalid mappings, or a geometry/operator
    mismatch.
    """

    primary_text = _block_text(primary_blocks)
    primary_visible = _visible_count(primary_text)
    crosscheck = native_crosscheck_text or ""
    crosscheck_visible = _visible_count(crosscheck)
    primary_tokens = _comparison_tokens(primary_text)
    crosscheck_tokens = _comparison_tokens(crosscheck)
    additional_tokens = sorted(crosscheck_tokens - primary_tokens)
    primary_comparison = _comparison_text(primary_text)
    crosscheck_comparison = _comparison_text(crosscheck)
    similarity = (
        SequenceMatcher(None, primary_comparison, crosscheck_comparison).ratio()
        if primary_comparison and crosscheck_comparison
        else (1.0 if not primary_comparison and not crosscheck_comparison else 0.0)
    )

    active_missing_tounicode = sorted(
        font.resource_name
        for font in font_resources
        if font.used and not font.has_to_unicode
    )
    punctuation_only_blocks = sum(
        bool(_PUNCTUATION_ONLY_RE.fullmatch(block.text.strip()))
        for block in primary_blocks
    )
    numeric_only_blocks = sum(
        bool(_NUMBER_ONLY_RE.fullmatch(block.text.strip()))
        for block in primary_blocks
    )
    invalid_character_count = len(_CONTROL_OR_PRIVATE_RE.findall(primary_text))
    geometry_area = sum(
        max(0.0, block.bbox[2] - block.bbox[0])
        * max(0.0, block.bbox[3] - block.bbox[1])
        for block in primary_blocks
        if block.bbox is not None
    )
    page_area = max(1.0, (page_bbox[2] - page_bbox[0]) * (page_bbox[3] - page_bbox[1]))

    signals: list[str] = []
    if active_missing_tounicode:
        signals.append("active_font_missing_tounicode")
    if invalid_character_count >= 3 and invalid_character_count * 100 >= max(primary_visible, 1):
        signals.append("invalid_unicode_mapping_characters")
    if punctuation_only_blocks >= 3:
        signals.append("punctuation_only_fragments")
    if numeric_only_blocks >= 3:
        signals.append("orphan_numeric_fragments")
    if (
        text_operators.text_operator_count > 0
        and primary_visible == 0
        and geometry_area > 0
    ):
        signals.append("geometry_without_extracted_text")
    if (
        text_operators.non_whitespace_character_count >= 24
        and text_operators.non_whitespace_character_count
        >= max(24, int(primary_visible * 1.35))
    ):
        signals.append("text_operator_extraction_gap")

    disagreement = bool(
        crosscheck_comparison
        and (
            len(additional_tokens) >= 2
            or crosscheck_visible >= primary_visible + max(12, int(primary_visible * 0.08))
        )
        and similarity < 0.985
    )
    if disagreement:
        signals.append("native_extractor_disagreement")
    if disagreement and active_missing_tounicode and len(additional_tokens) >= 2:
        signals.append("secondary_region_text_missing_from_primary")

    severe_signal = any(
        signal in signals
        for signal in (
            "invalid_unicode_mapping_characters",
            "geometry_without_extracted_text",
        )
    )
    corroborated_mapping_loss = (
        "active_font_missing_tounicode" in signals
        and "native_extractor_disagreement" in signals
    )
    corroborated_operator_loss = (
        "text_operator_extraction_gap" in signals
        and "native_extractor_disagreement" in signals
    )
    fallback_recommended = bool(
        severe_signal or corroborated_mapping_loss or corroborated_operator_loss
    )
    status: ExtractionQualityStatus
    if primary_visible == 0 and crosscheck_visible == 0 and text_operators.text_operator_count > 0:
        status = "failed"
        fallback_recommended = True
    elif fallback_recommended:
        status = "suspicious"
    else:
        status = "trusted"

    penalty = 0.0
    # Missing ToUnicode alone is common in otherwise extractable PDFs and must
    # not lower trust or trigger a fallback without observable loss.
    penalty += 0.34 if disagreement else 0.0
    penalty += 0.24 if "text_operator_extraction_gap" in signals else 0.0
    penalty += 0.30 if severe_signal else 0.0
    penalty += min(0.12, punctuation_only_blocks * 0.02)
    penalty += min(0.12, numeric_only_blocks * 0.02)
    score = round(max(0.0, 1.0 - penalty), 4)

    return ExtractionQualityReport(
        status=status,
        score=score,
        signals=tuple(dict.fromkeys(signals)),
        metrics={
            "page_number": page_number,
            "primary_visible_characters": primary_visible,
            "crosscheck_visible_characters": crosscheck_visible,
            "text_operator_count": text_operators.text_operator_count,
            "text_operator_visible_characters": text_operators.non_whitespace_character_count,
            "active_fonts_missing_tounicode": active_missing_tounicode,
            "primary_block_count": len(primary_blocks),
            "punctuation_only_block_count": punctuation_only_blocks,
            "numeric_only_block_count": numeric_only_blocks,
            "invalid_character_count": invalid_character_count,
            "geometry_coverage_ratio": round(geometry_area / page_area, 6),
            "native_text_similarity": round(similarity, 6),
            "secondary_additional_tokens": additional_tokens[:50],
        },
        fallback_recommended=fallback_recommended,
    )


def _deref(value: Any) -> Any:
    return value.get_object() if hasattr(value, "get_object") else value


def _font_descriptor(font: Any) -> Any | None:
    descriptor = font.get("/FontDescriptor") if hasattr(font, "get") else None
    if descriptor is not None:
        return _deref(descriptor)
    descendants = font.get("/DescendantFonts") if hasattr(font, "get") else None
    descendants = _deref(descendants) if descendants is not None else None
    if isinstance(descendants, (list, tuple)) and descendants:
        descendant = _deref(descendants[0])
        descriptor = descendant.get("/FontDescriptor") if hasattr(descendant, "get") else None
        return _deref(descriptor) if descriptor is not None else None
    return None


def inspect_pypdf_page(
    reader: Any,
    page_index: int,
) -> tuple[list[FontResourceEvidence], TextOperatorEvidence, str]:
    """Return font/operator evidence plus a lightweight native cross-check."""

    from pypdf.generic import ContentStream

    page = reader.pages[page_index]
    resources = _deref(page.get("/Resources") or {})
    fonts = _deref(resources.get("/Font") or {}) if hasattr(resources, "get") else {}
    font_rows: dict[str, FontResourceEvidence] = {}
    for resource_name, font_reference in getattr(fonts, "items", lambda: ())():
        font = _deref(font_reference)
        descriptor = _font_descriptor(font)
        embedded = bool(
            descriptor
            and any(descriptor.get(key) is not None for key in ("/FontFile", "/FontFile2", "/FontFile3"))
        )
        name = str(resource_name)
        font_rows[name] = FontResourceEvidence(
            resource_name=name,
            base_font=str(font.get("/BaseFont") or ""),
            used=False,
            has_to_unicode=font.get("/ToUnicode") is not None,
            subtype=str(font.get("/Subtype") or "") or None,
            encoding=str(font.get("/Encoding") or "") or None,
            embedded=embedded,
        )

    current_font = ""
    fonts_used: set[str] = set()
    operator_count = 0
    visible_characters = 0
    undecodable_operands = 0
    contents = page.get_contents()
    if contents is not None:
        content = ContentStream(contents, reader)
        for operands, operator in content.operations:
            op = operator.decode("latin-1") if isinstance(operator, bytes) else str(operator)
            if op == "Tf" and operands:
                current_font = str(operands[0])
                continue
            if op not in {"Tj", "TJ", "'", '"'}:
                continue
            operator_count += 1
            atoms: list[Any] = []
            for operand in operands:
                if isinstance(operand, (list, tuple)):
                    atoms.extend(operand)
                else:
                    atoms.append(operand)
            showed_text = False
            for atom in atoms:
                original = getattr(atom, "original_bytes", None)
                if original is None:
                    continue
                try:
                    rendered = str(atom)
                except Exception:
                    undecodable_operands += 1
                    continue
                count = _visible_count(rendered)
                if count:
                    showed_text = True
                    visible_characters += count
            if showed_text and current_font:
                fonts_used.add(current_font)

    evidence = [
        replace(row, used=name in fonts_used)
        for name, row in font_rows.items()
    ]
    crosscheck_text = str(page.extract_text() or "").replace("\x00", "").strip()
    return (
        evidence,
        TextOperatorEvidence(
            text_operator_count=operator_count,
            non_whitespace_character_count=visible_characters,
            fonts_used=tuple(sorted(fonts_used)),
            undecodable_operand_count=undecodable_operands,
        ),
        crosscheck_text,
    )


def extract_pdfplumber_blocks(page: Any, page_number: int) -> list[CanonicalBlock]:
    """Extract line/column-safe native blocks from one pdfplumber page."""

    words = list(
        page.extract_words(
            x_tolerance=2,
            y_tolerance=3,
            keep_blank_chars=False,
            use_text_flow=False,
        )
        or ()
    )
    if not words:
        return []
    words.sort(key=lambda word: (float(word.get("top", 0.0)), float(word.get("x0", 0.0))))
    line_groups: list[list[dict[str, Any]]] = []
    for word in words:
        top = float(word.get("top", 0.0))
        if not line_groups:
            line_groups.append([word])
            continue
        baseline = sum(float(item.get("top", 0.0)) for item in line_groups[-1]) / len(line_groups[-1])
        if abs(top - baseline) <= 3.0:
            line_groups[-1].append(word)
        else:
            line_groups.append([word])

    page_width = float(getattr(page, "width", 595.0) or 595.0)
    split_gap = max(24.0, min(60.0, page_width * 0.06))
    blocks: list[CanonicalBlock] = []
    for line_index, line_words in enumerate(line_groups):
        line_words.sort(key=lambda word: float(word.get("x0", 0.0)))
        runs: list[list[dict[str, Any]]] = []
        for word in line_words:
            if not runs:
                runs.append([word])
                continue
            gap = float(word.get("x0", 0.0)) - float(runs[-1][-1].get("x1", 0.0))
            if gap > split_gap:
                runs.append([word])
            else:
                runs[-1].append(word)
        for run_index, run in enumerate(runs):
            text = " ".join(str(word.get("text") or "").strip() for word in run).strip()
            if not text:
                continue
            bbox = (
                min(float(word.get("x0", 0.0)) for word in run),
                min(float(word.get("top", 0.0)) for word in run),
                max(float(word.get("x1", 0.0)) for word in run),
                max(float(word.get("bottom", 0.0)) for word in run),
            )
            blocks.append(
                CanonicalBlock(
                    page_number=page_number,
                    text=text,
                    bbox=bbox,
                    reading_order=len(blocks),
                    source_extractor="pdfplumber",
                    confidence=0.96,
                    column_id=f"xband:{int(bbox[0] // max(1.0, page_width / 4.0))}",
                    source_block_ids=(f"pdfplumber:p{page_number}:l{line_index}:r{run_index}",),
                )
            )
    return blocks


def _vertical_overlap(left: CanonicalBlock, right: CanonicalBlock) -> float:
    if left.bbox is None or right.bbox is None:
        return 0.0
    overlap = max(0.0, min(left.bbox[3], right.bbox[3]) - max(left.bbox[1], right.bbox[1]))
    height = max(1.0, min(left.bbox[3] - left.bbox[1], right.bbox[3] - right.bbox[1]))
    return overlap / height


def _horizontal_gap(left: CanonicalBlock, right: CanonicalBlock) -> float:
    if left.bbox is None or right.bbox is None:
        return float("inf")
    if left.bbox[2] < right.bbox[0]:
        return right.bbox[0] - left.bbox[2]
    if right.bbox[2] < left.bbox[0]:
        return left.bbox[0] - right.bbox[2]
    return 0.0


def _text_similarity(left: str, right: str) -> float:
    left_normalized = _comparison_text(left)
    right_normalized = _comparison_text(right)
    if not left_normalized or not right_normalized:
        return 0.0
    return SequenceMatcher(None, left_normalized, right_normalized).ratio()


def _is_bounded_semantic_insertion(primary: str, secondary: str) -> bool:
    """Return whether secondary differs by one small, localized insertion."""

    primary_normalized = _comparison_text(primary)
    secondary_normalized = _comparison_text(secondary)
    if not primary_normalized or len(secondary_normalized) <= len(primary_normalized):
        return False
    edits = [
        opcode
        for opcode in SequenceMatcher(
            None,
            primary_normalized,
            secondary_normalized,
        ).get_opcodes()
        if opcode[0] != "equal"
    ]
    if len(edits) != 1:
        return False
    tag, primary_start, primary_end, secondary_start, secondary_end = edits[0]
    return bool(
        tag == "insert"
        and primary_start == primary_end
        and 1 <= secondary_end - secondary_start <= 4
    )


def _contains_text(container: str, candidate: str) -> bool:
    container_normalized = _comparison_text(container)
    candidate_normalized = _comparison_text(candidate)
    return bool(candidate_normalized and candidate_normalized in container_normalized)


def _ownership_compatible(left: CanonicalBlock, right: CanonicalBlock) -> bool:
    if left.column_id is not None and right.column_id is not None:
        if left.column_id != right.column_id:
            return False
    if left.table_id is not None and right.table_id is not None:
        if left.table_id != right.table_id:
            return False
    return True


def _same_row(left: CanonicalBlock, right: CanonicalBlock) -> bool:
    return (
        _ownership_compatible(left, right)
        and _vertical_overlap(left, right) >= 0.45
        and _horizontal_gap(left, right) <= 42.0
    )


def _bbox_contains(
    container: tuple[float, float, float, float] | None,
    inner: tuple[float, float, float, float] | None,
    *,
    tolerance: float = 2.0,
) -> bool:
    if container is None or inner is None:
        return False
    return (
        inner[0] >= container[0] - tolerance
        and inner[1] >= container[1] - tolerance
        and inner[2] <= container[2] + tolerance
        and inner[3] <= container[3] + tolerance
    )


def _row_already_represents(
    row_blocks: Sequence[CanonicalBlock],
    secondary: CanonicalBlock,
) -> bool:
    """Detect text split across primary spans before adding a joined copy."""

    if not row_blocks:
        return False
    row_text = " ".join(
        block.text
        for block in sorted(
            row_blocks,
            key=lambda block: block.bbox[0] if block.bbox is not None else block.reading_order,
        )
    )
    if _contains_text(row_text, secondary.text):
        return True
    secondary_tokens = _comparison_tokens(secondary.text)
    row_tokens = _comparison_tokens(row_text)
    return bool(
        secondary_tokens
        and secondary_tokens <= row_tokens
        and _text_similarity(row_text, secondary.text) >= 0.82
    )


def reconcile_page_blocks(
    primary_blocks: Sequence[CanonicalBlock],
    secondary_blocks: Sequence[CanonicalBlock],
) -> list[CanonicalBlock]:
    """Align secondary native text to primary geometry without concatenation."""

    reconciled = list(primary_blocks)
    for secondary in secondary_blocks:
        if any(
            _contains_text(primary.text, secondary.text)
            and _ownership_compatible(primary, secondary)
            and (
                _same_row(primary, secondary)
                or primary.bbox is None
                or secondary.bbox is None
            )
            for primary in reconciled
        ):
            continue
        row_blocks = [
            primary
            for primary in reconciled
            if primary.page_number == secondary.page_number
            and _same_row(primary, secondary)
        ]
        if _row_already_represents(row_blocks, secondary):
            continue
        containing_table = next(
            (
                primary
                for primary in reconciled
                if primary.page_number == secondary.page_number
                and primary.block_type == "table"
                and _bbox_contains(primary.bbox, secondary.bbox)
            ),
            None,
        )
        candidates: list[tuple[float, int, CanonicalBlock]] = []
        for index, primary in enumerate(reconciled):
            if primary.page_number != secondary.page_number:
                continue
            if primary.block_type == "table" and secondary.block_type != "table":
                continue
            if not _ownership_compatible(primary, secondary):
                continue
            vertical = _vertical_overlap(primary, secondary)
            gap = _horizontal_gap(primary, secondary)
            similarity = _text_similarity(primary.text, secondary.text)
            same_row = _same_row(primary, secondary)
            if primary.bbox is not None and secondary.bbox is not None:
                if not same_row:
                    continue
            elif similarity < 0.82:
                continue
            score = vertical * 0.55 + similarity * 0.4 + (0.05 if gap == 0 else 0.0)
            candidates.append((score, index, primary))
        if not candidates:
            reconciled.append(
                replace(
                    secondary,
                    table_id=(
                        secondary.table_id
                        or (
                            containing_table.table_id
                            if containing_table is not None
                            else None
                        )
                    ),
                    recovery_reasons=(
                        "missing_tounicode",
                        "primary_character_loss",
                        "native_extractor_disagreement",
                    ),
                    source_block_ids=tuple(
                        dict.fromkeys(
                            (
                                *(
                                    containing_table.source_block_ids
                                    if containing_table is not None
                                    else ()
                                ),
                                *secondary.source_block_ids,
                            )
                        )
                    ),
                )
            )
            continue
        _, index, primary = max(candidates, key=lambda row: row[0])
        primary_semantic = _comparison_text(primary.text)
        secondary_semantic = _comparison_text(secondary.text)
        replace_primary = bool(
            secondary_semantic
            and (
                (
                    _contains_text(secondary.text, primary.text)
                    and _visible_count(secondary.text) > _visible_count(primary.text)
                    and (
                        len(primary_semantic) <= 32
                        or len(secondary_semantic)
                        >= max(1, int(len(primary_semantic) * 1.5))
                    )
                )
                or not primary_semantic
                or (
                    len(primary_semantic) <= 32
                    and _is_bounded_semantic_insertion(
                        primary.text,
                        secondary.text,
                    )
                )
                or (
                    _text_similarity(primary.text, secondary.text) < 0.55
                    and _visible_count(secondary.text)
                    >= _visible_count(primary.text) + 8
                    and (
                        len(primary_semantic) <= 32
                        or len(secondary_semantic)
                        >= max(1, int(len(primary_semantic) * 1.5))
                    )
                )
            )
        )
        if replace_primary:
            primary_bbox = primary.bbox
            secondary_bbox = secondary.bbox
            union_bbox = secondary_bbox
            if primary_bbox is not None and secondary_bbox is not None:
                union_bbox = (
                    min(primary_bbox[0], secondary_bbox[0]),
                    min(primary_bbox[1], secondary_bbox[1]),
                    max(primary_bbox[2], secondary_bbox[2]),
                    max(primary_bbox[3], secondary_bbox[3]),
                )
            reconciled[index] = replace(
                secondary,
                bbox=union_bbox,
                recovery_reasons=(
                    "missing_tounicode",
                    "primary_character_loss",
                    "native_extractor_disagreement",
                ),
                source_block_ids=tuple(dict.fromkeys((*primary.source_block_ids, *secondary.source_block_ids))),
            )
            reconciled = [
                block
                for candidate_index, block in enumerate(reconciled)
                if candidate_index == index
                or not (
                    _same_row(block, secondary)
                    and _contains_text(secondary.text, block.text)
                )
            ]

    deduplicated: list[CanonicalBlock] = []
    for block in sorted(
        reconciled,
        key=lambda item: (
            item.bbox[1] if item.bbox is not None else float(item.reading_order),
            item.bbox[0] if item.bbox is not None else 0.0,
            item.reading_order,
        ),
    ):
        if any(
            _comparison_text(existing.text) == _comparison_text(block.text)
            and _vertical_overlap(existing, block) >= 0.5
            and _ownership_compatible(existing, block)
            for existing in deduplicated
        ):
            continue
        deduplicated.append(replace(block, reading_order=len(deduplicated)))
    return deduplicated


def native_rescue_is_sufficient(
    primary_blocks: Sequence[CanonicalBlock],
    canonical_blocks: Sequence[CanonicalBlock],
    native_crosscheck_text: str,
) -> bool:
    """Return whether native reconciliation recovered the observed text gap."""

    primary_text = _block_text(primary_blocks)
    canonical_text = _block_text(canonical_blocks)
    improvement = _visible_count(canonical_text) - _visible_count(primary_text)
    if improvement < 4:
        return False
    cross_tokens = _comparison_tokens(native_crosscheck_text)
    canonical_tokens = _comparison_tokens(canonical_text)
    if not cross_tokens:
        return True
    token_coverage = len(cross_tokens & canonical_tokens) / max(1, len(cross_tokens))
    character_similarity = SequenceMatcher(
        None,
        _comparison_text(canonical_text),
        _comparison_text(native_crosscheck_text),
    ).ratio()
    return token_coverage >= 0.82 or character_similarity >= 0.88


def build_canonical_page(
    *,
    page_number: int,
    primary_blocks: Sequence[CanonicalBlock],
    quality_report: ExtractionQualityReport,
    parser_version: str,
    secondary_blocks: Sequence[CanonicalBlock] | None = None,
    native_crosscheck_text: str = "",
) -> CanonicalPage | None:
    """Select primary native text or a validated reconciled native rescue."""

    if not quality_report.fallback_recommended:
        blocks = tuple(replace(block, reading_order=index) for index, block in enumerate(primary_blocks))
        return CanonicalPage(
            page_number=page_number,
            extraction_status="native_primary",
            blocks=blocks,
            plain_text="\n\n".join(block.text.strip() for block in blocks),
            quality_report=quality_report,
            extractors_used=("pymupdf",),
            fallback_reasons=(),
            parser_version=parser_version,
        )
    if not secondary_blocks:
        return None
    reconciled = reconcile_page_blocks(primary_blocks, secondary_blocks)
    if not native_rescue_is_sufficient(primary_blocks, reconciled, native_crosscheck_text):
        return None
    blocks = tuple(reconciled)
    return CanonicalPage(
        page_number=page_number,
        extraction_status="native_rescued",
        blocks=blocks,
        plain_text="\n\n".join(block.text.strip() for block in blocks),
        quality_report=quality_report,
        extractors_used=("pymupdf", "pypdf", "pdfplumber"),
        fallback_reasons=quality_report.signals,
        parser_version=parser_version,
    )


def canonical_pages_plain_text(pages: Iterable[CanonicalPage]) -> str:
    return "\n\n".join(page.plain_text for page in pages if page.plain_text).strip()
