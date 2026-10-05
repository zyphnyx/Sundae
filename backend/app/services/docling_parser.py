"""
Docling-backed structured document parsing for Sundae ingestion.

This module returns page-aware structured segments and deliberately leaves
Sundae's parent-child database model to app.services.chunking.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import logging
import multiprocessing
import os
import re
import threading
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from importlib.metadata import PackageNotFoundError, version as package_version
from io import BytesIO
from time import monotonic
from typing import Any, Callable, Iterable

from app.core.config import Settings, get_settings
from app.services.title_identity import (
    SourceTitleIdentity,
    extract_source_title_identities,
)
from app.services.chunking import StructuredTextSegment
from app.services.document_layout_cleanup import (
    retrieval_document_with_clause_boundaries,
    group_native_paragraphs,
    retrieval_document_without_furniture,
)
from app.services.native_pdf_extraction import (
    CanonicalBlock,
    CanonicalPage,
    ExtractionQualityReport,
    TextOperatorEvidence,
    assess_page_extraction,
    build_canonical_page,
    extract_pdfplumber_blocks,
    inspect_pypdf_page,
)

logger = logging.getLogger(__name__)

DOCLING_PARSER_NAME = "docling"
DOCLING_FAILURE_PARSE_FAILED = "parse_failed"
DOCLING_FAILURE_TIMEOUT = "timeout"
DOCLING_FAILURE_NO_INDEXABLE_TEXT = "no_indexable_text"
DOCLING_FAILURE_EXTRACTED_TEXT_TOO_LARGE = "extracted_text_too_large"
DOCLING_FAILURE_MISSING_CANONICAL_PAGE = "missing_canonical_page"
_DOCLING_FAILURE_KINDS = {
    DOCLING_FAILURE_PARSE_FAILED,
    DOCLING_FAILURE_TIMEOUT,
    DOCLING_FAILURE_NO_INDEXABLE_TEXT,
    DOCLING_FAILURE_EXTRACTED_TEXT_TOO_LARGE,
    DOCLING_FAILURE_MISSING_CANONICAL_PAGE,
}
try:
    DOCLING_PARSER_VERSION = package_version("docling")
except PackageNotFoundError:  # pragma: no cover - deployment packaging guard
    DOCLING_PARSER_VERSION = "unknown"


class DoclingParseError(ValueError):
    """Raised when Docling cannot produce a complete parse.

    Structured attributes are safe to persist on a failed ingestion row. Raw
    dependency errors remain in the originating process and are never sent
    across the OCR IPC boundary.
    """

    def __init__(
        self,
        message: str,
        *,
        page_count: int = 0,
        failed_pages: Iterable[int] = (),
        parser_name: str = DOCLING_PARSER_NAME,
        parser_version: str = DOCLING_PARSER_VERSION,
        failure_kind: str = DOCLING_FAILURE_PARSE_FAILED,
        text_char_count: int | None = None,
    ) -> None:
        super().__init__(message)
        self.page_count = (
            page_count
            if isinstance(page_count, int)
            and not isinstance(page_count, bool)
            and page_count > 0
            else 0
        )
        self.failed_pages = tuple(
            sorted(
                {
                    page
                    for page in failed_pages
                    if isinstance(page, int)
                    and not isinstance(page, bool)
                    and page > 0
                    and (self.page_count == 0 or page <= self.page_count)
                }
            )
        )
        self.parser_name = parser_name or DOCLING_PARSER_NAME
        self.parser_version = parser_version or DOCLING_PARSER_VERSION
        self.failure_kind = (
            failure_kind
            if failure_kind in _DOCLING_FAILURE_KINDS
            else DOCLING_FAILURE_PARSE_FAILED
        )
        self.text_char_count = (
            text_char_count
            if isinstance(text_char_count, int)
            and not isinstance(text_char_count, bool)
            and text_char_count >= 0
            else None
        )

    def add_metadata(
        self,
        *,
        page_count: int,
        failed_pages: Iterable[int],
    ) -> "DoclingParseError":
        """Add the narrowest known failure scope without changing the message."""
        if self.page_count <= 0 and page_count > 0:
            self.page_count = page_count
        if not self.failed_pages:
            self.failed_pages = tuple(
                sorted(
                    {
                        page
                        for page in failed_pages
                        if isinstance(page, int)
                        and not isinstance(page, bool)
                        and page > 0
                        and (self.page_count == 0 or page <= self.page_count)
                    }
                )
            )
        return self


@dataclass(frozen=True)
class PageExtractionMetadata:
    """Per-page evidence source selected by the hybrid parser."""

    page_number: int
    method: str
    quality_score: float | None = None
    extraction_status: str | None = None
    primary_extractor: str = "pymupdf"
    fallback_extractor: str | None = None
    extractors_used: tuple[str, ...] = ()
    fallback_reasons: tuple[str, ...] = ()
    quality_signals: tuple[str, ...] = ()
    quality_metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.page_number < 1 or not self.method.strip():
            raise DoclingParseError("Invalid page extraction metadata.")
        if self.quality_score is not None and not 0.0 <= self.quality_score <= 1.0:
            raise DoclingParseError("Invalid page extraction quality score.")
        status = self.extraction_status
        if status is None:
            if self.method == "pdfplumber_native_rescue":
                status = "native_rescued"
            elif self.method == "ppocrv5_th":
                status = "ocr_rescued"
            else:
                status = "native_primary"
            object.__setattr__(self, "extraction_status", status)
        if status not in {"native_primary", "native_rescued", "ocr_rescued"}:
            raise DoclingParseError("Invalid page extraction status.")
        if not self.primary_extractor.strip():
            raise DoclingParseError("Invalid primary extractor metadata.")
        if not self.extractors_used:
            extractors = [self.primary_extractor]
            if self.method == "pdfplumber_native_rescue":
                extractors.extend(("pypdf", "pdfplumber"))
                object.__setattr__(self, "fallback_extractor", "pdfplumber")
            elif self.method == "ppocrv5_th":
                extractors.append("ppocrv5_th")
                object.__setattr__(self, "fallback_extractor", "ppocrv5_th")
            object.__setattr__(self, "extractors_used", tuple(dict.fromkeys(extractors)))
        if any(not isinstance(reason, str) or not reason for reason in self.fallback_reasons):
            raise DoclingParseError("Invalid extraction fallback reasons.")
        if any(not isinstance(signal, str) or not signal for signal in self.quality_signals):
            raise DoclingParseError("Invalid extraction quality signals.")


def _profile_claims_indexable_content(profile: PageExtractionMetadata) -> bool:
    """Return whether extraction metadata says this page contained text blocks.

    Blank pages are valid and need no canonical segment.  The invariant below
    therefore uses only positive extractor evidence instead of assuming every
    source page must contribute text.
    """

    metrics = profile.quality_metrics
    positive_count_keys = (
        "canonical_block_count",
        "canonical_segment_count",
        "primary_block_count",
        "primary_visible_characters",
        "crosscheck_visible_characters",
        "text_operator_visible_characters",
    )
    if any(
        isinstance(metrics.get(key), (int, float))
        and not isinstance(metrics.get(key), bool)
        and metrics[key] > 0
        for key in positive_count_keys
    ):
        return True
    source_block_ids = metrics.get("source_block_ids")
    return isinstance(source_block_ids, (list, tuple)) and any(
        isinstance(source_id, str) and bool(source_id.strip())
        for source_id in source_block_ids
    )


@dataclass(frozen=True)
class ParsedDocument:
    """Successful parser output with source and provenance metadata.

    ``parse_document`` only returns this object after every non-empty segment
    has a valid, bounded source-page range. ``failed_pages`` is therefore empty
    for the current fail-closed Docling implementation, while remaining an
    explicit integration field if Docling later exposes recoverable page-level
    failures.
    """

    segments: list[StructuredTextSegment]
    text_char_count: int
    canonical_text: str | None = None
    page_count: int = 0
    failed_pages: tuple[int, ...] = ()
    parser_name: str = DOCLING_PARSER_NAME
    parser_version: str = DOCLING_PARSER_VERSION
    extraction_profile: tuple[PageExtractionMetadata, ...] = ()
    title_identities: tuple[SourceTitleIdentity, ...] = ()

    def __post_init__(self) -> None:
        if not self.segments:
            raise DoclingParseError(
                "ParsedDocument requires at least one segment.",
                failure_kind=DOCLING_FAILURE_NO_INDEXABLE_TEXT,
            )
        if not self.title_identities:
            object.__setattr__(
                self,
                "title_identities",
                extract_source_title_identities(self.segments),
            )

        actual_text_char_count = sum(len(segment.text) for segment in self.segments)
        if (
            not isinstance(self.text_char_count, int)
            or isinstance(self.text_char_count, bool)
            or self.text_char_count < 0
            or self.text_char_count != actual_text_char_count
        ):
            raise DoclingParseError(
                "ParsedDocument text_char_count does not match its segments."
            )
        if self.canonical_text is not None and not isinstance(
            self.canonical_text, str
        ):
            raise DoclingParseError(
                "ParsedDocument canonical_text must be text when provided."
            )

        inferred_page_count = max(
            (
                segment.page_end
                for segment in self.segments
                if isinstance(segment.page_end, int)
                and not isinstance(segment.page_end, bool)
            ),
            default=0,
        )
        if self.page_count == 0:
            object.__setattr__(self, "page_count", inferred_page_count)
        if (
            not isinstance(self.page_count, int)
            or isinstance(self.page_count, bool)
            or self.page_count <= 0
        ):
            raise DoclingParseError(
                "ParsedDocument requires a positive page_count."
            )

        for segment_index, segment in enumerate(self.segments, start=1):
            if not segment.text or not segment.text.strip():
                raise DoclingParseError(
                    f"ParsedDocument segment {segment_index} has no text."
                )
            _validate_page_range(
                segment.page_start,
                segment.page_end,
                context=f"ParsedDocument segment {segment_index}",
                page_count=self.page_count,
            )

        for failed_page in self.failed_pages:
            if (
                not isinstance(failed_page, int)
                or isinstance(failed_page, bool)
                or failed_page <= 0
                or failed_page > self.page_count
            ):
                raise DoclingParseError(
                    f"ParsedDocument has invalid failed page {failed_page!r}."
                )
        profile_pages: set[int] = set()
        for profile in self.extraction_profile:
            if profile.page_number > self.page_count or profile.page_number in profile_pages:
                raise DoclingParseError(
                    "ParsedDocument has invalid page extraction metadata."
                )
            profile_pages.add(profile.page_number)
        covered_pages = {
            page_number
            for segment in self.segments
            for page_number in range(segment.page_start, segment.page_end + 1)
        }
        missing_canonical_pages = tuple(
            sorted(
                profile.page_number
                for profile in self.extraction_profile
                if _profile_claims_indexable_content(profile)
                and profile.page_number not in covered_pages
            )
        )
        if missing_canonical_pages:
            raise DoclingParseError(
                "ParsedDocument is missing canonical segments for extracted source pages.",
                page_count=self.page_count,
                failed_pages=missing_canonical_pages,
                parser_name=self.parser_name,
                parser_version=self.parser_version,
                failure_kind=DOCLING_FAILURE_MISSING_CANONICAL_PAGE,
                text_char_count=self.text_char_count,
            )
        if (
            not isinstance(self.parser_name, str)
            or not self.parser_name.strip()
            or not isinstance(self.parser_version, str)
            or not self.parser_version.strip()
        ):
            raise DoclingParseError(
                "ParsedDocument requires parser name and version metadata."
            )


@dataclass(frozen=True)
class _DoclingParserConfig:
    """Pickle-safe parser configuration passed to the isolated worker.

    Do not replace this with ``Settings``: that object also contains database,
    JWT, email, and channel credentials that the OCR process does not need.
    """

    embedding_model: str
    embedding_model_revision: str
    document_max_extracted_chars: int
    docling_device: str
    docling_num_threads: int
    docling_timeout_seconds: float
    docling_max_pages: int
    docling_native_batch_size: int
    docling_scanned_batch_size: int
    docling_native_text_min_chars: int
    docling_chunk_max_tokens: int
    docling_tokenizer_local_files_only: bool
    docling_artifacts_path: str | None
    docling_paddleocr_detection_model_directory: str | None
    docling_paddleocr_recognition_model_directory: str | None
    docling_paddleocr_confidence_threshold: float
    docling_paddleocr_recognition_batch_size: int
    docling_enable_heading_recovery: bool

    @classmethod
    def from_settings(cls, settings: Settings) -> "_DoclingParserConfig":
        return cls(
            embedding_model=settings.embedding_model,
            embedding_model_revision=settings.embedding_model_revision,
            document_max_extracted_chars=settings.document_max_extracted_chars,
            docling_device=settings.docling_device,
            docling_num_threads=settings.docling_num_threads,
            docling_timeout_seconds=settings.docling_timeout_seconds,
            docling_max_pages=settings.docling_max_pages,
            docling_native_batch_size=settings.docling_native_batch_size,
            docling_scanned_batch_size=settings.docling_scanned_batch_size,
            docling_native_text_min_chars=settings.docling_native_text_min_chars,
            docling_chunk_max_tokens=settings.docling_chunk_max_tokens,
            docling_tokenizer_local_files_only=(
                settings.docling_tokenizer_local_files_only
            ),
            docling_artifacts_path=settings.docling_artifacts_path,
            docling_paddleocr_detection_model_directory=(
                settings.docling_paddleocr_detection_model_directory
            ),
            docling_paddleocr_recognition_model_directory=(
                settings.docling_paddleocr_recognition_model_directory
            ),
            docling_paddleocr_confidence_threshold=(
                settings.docling_paddleocr_confidence_threshold
            ),
            docling_paddleocr_recognition_batch_size=(
                settings.docling_paddleocr_recognition_batch_size
            ),
            docling_enable_heading_recovery=(
                settings.docling_enable_heading_recovery
            ),
        )


_ParserSettings = Settings | _DoclingParserConfig


@dataclass(frozen=True)
class _PdfPageProfile:
    page_number: int
    native_text_chars: int
    is_scanned: bool
    force_full_page_ocr: bool = False
    preflight_suspicious: bool = False


@dataclass(frozen=True)
class _PdfBatch:
    page_start: int
    page_end: int
    is_scanned: bool
    force_full_page_ocr: bool = False

    @property
    def page_count(self) -> int:
        return self.page_end - self.page_start + 1

    @property
    def page_range(self) -> tuple[int, int]:
        return self.page_start, self.page_end


def _pdf_batch_kind(batch: _PdfBatch | None) -> str:
    if batch is None:
        return "image"
    if batch.is_scanned:
        return "scan"
    if batch.force_full_page_ocr:
        return "suspect-native-ocr"
    return "native"


_CACHE_LOCK = threading.Lock()
_CONVERSION_LOCK = threading.Lock()
_PARSER_CACHE: dict[tuple[object, ...], tuple[Any, Any]] = {}
_FORCED_OCR_CONVERTER_CACHE: dict[tuple[object, ...], Any] = {}
_WORKER_POLL_INTERVAL_SECONDS = 0.05
_WORKER_TERMINATE_GRACE_SECONDS = 0.5
_MAX_REPORTED_FAILED_PAGES = 1000
_WORKER_SECRET_ENVIRONMENT_VARIABLES = (
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_JWT_SECRET",
    "SUPABASE_DB_URL",
    "RESEND_API_KEY",
    "LINE_CHANNEL_SECRET",
    "LINE_ENCRYPTION_KEY",
)

ParseProgressCallback = Callable[[dict[str, Any]], Any]


def _emit_parse_progress(
    callback: ParseProgressCallback | None,
    stage: str,
    **details: Any,
) -> None:
    """Report content-free parser progress without affecting extraction."""
    if callback is None:
        return
    try:
        callback({"stage": stage, **details})
    except Exception as exc:
        logger.debug("Parser progress callback failed at %s: %s", stage, exc)

_THAI_DIGIT_TRANSLATION = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_INCOMPLETE_THAI_SECTION_RE = re.compile(
    r"หมวด[ \t]*ที่[ \t]*(?!\r?\n[ \t]*[0-9๐-๙])(?=\r?$)",
    re.MULTILINE,
)
_RECOVERED_THAI_SECTION_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:[-*•][ \t]*)?"
    r"หมวด[ \t]*ที่[ \t]*([0-9๐-๙]{1,3})"
    r"(?![0-9๐-๙])(?=$|[ \t]|[\u0e00-\u0e4f])(?P<title>.*)$",
    re.MULTILINE,
)
_CORRUPTED_THAI_SECTION_MARKER_RE = re.compile(
    r"ทมวด[ \t]*ที่",
)
_BARE_THAI_SECTION_RE = re.compile(
    r"(?P<prefix>[ \t]*(?:#{1,6}[ \t]*)?(?:[-*•][ \t]*)?)"
    r"หมวด[ \t]*ที่[ \t]*(?P<number>[0-9๐-๙]{1,3})"
    r"(?![0-9๐-๙])[ \t]*$",
)
_PRIMARY_TOPIC_FIRST_SECTION_RE = re.compile(
    r"^[ \t]*(?P<title>[^\r\n]{3,180}?)\s+"
    r"หมวด[ \t]*ที่[ \t]*(?P<number>[0-9๐-๙]{1,3})"
    r"(?![0-9๐-๙])[ \t]*$",
    re.MULTILINE,
)
_MAX_GAP_RECOVERY_OCR_PAGES = 8
_MALFORMED_THAI_SPACING_RE = re.compile(
    r"[\u0e01-\u0e2e][ \t]+[\u0e30-\u0e3a\u0e45\u0e47-\u0e4e]"
)
_MALFORMED_THAI_SPACING_CAPTURE_RE = re.compile(
    r"(?P<base>[\u0e01-\u0e2e])[ \t]+"
    r"(?P<mark>[\u0e30-\u0e3a\u0e45\u0e47-\u0e4e])"
)


def _repair_native_thai_spacing(text: str) -> tuple[str, int]:
    """Repair a narrow broken-ToUnicode pattern without guessing words.

    Some Thai PDF fonts encode sara am as a missing glyph followed by a
    separated sara aa, producing ``จ ากัด`` instead of ``จำกัด``. Other Thai
    combining marks can be separated by the same mapping defect. Rejoining
    only a consonant and its immediately separated mark is deterministic; no
    dictionary, fuzzy correction, or model-authored text enters the evidence.
    """

    repair_count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal repair_count
        repair_count += 1
        mark = match.group("mark")
        if mark == "า":
            mark = "ำ"
        return f'{match.group("base")}{mark}'

    return _MALFORMED_THAI_SPACING_CAPTURE_RE.sub(replace, text), repair_count


def _native_text_layer_is_safely_repairable(text: str) -> bool:
    """Return whether the known spacing defect is the only unsafe signal."""

    repaired, repair_count = _repair_native_thai_spacing(text)
    return (
        repair_count > 0
        and _native_text_layer_is_suspicious(text)
        and not _native_text_layer_is_suspicious(repaired)
    )


def _native_text_layer_is_suspicious(text: str) -> bool:
    """Return whether extracted native text is unsafe to trust as document text.

    Some Thai PDFs render correctly but expose a broken character map, yielding
    text such as ``จ ากัด`` and ``ด าเนินการ``. Unicode normalization cannot
    reconstruct the missing glyphs, so pages with a repeated, statistically
    meaningful pattern are routed through full-page OCR instead. A small number
    of replacement/private-use glyphs is tolerated to avoid OCRing otherwise
    healthy native pages for an isolated symbol.
    """
    if not text:
        return False

    thai_character_count = sum("\u0e00" <= char <= "\u0e7f" for char in text)
    malformed_thai_spacing_count = len(_MALFORMED_THAI_SPACING_RE.findall(text))
    if (
        malformed_thai_spacing_count >= 3
        and malformed_thai_spacing_count * 300 >= max(thai_character_count, 1)
    ):
        return True

    non_whitespace_count = sum(not char.isspace() for char in text)
    invalid_mapping_count = sum(
        char == "\ufffd" or "\ue000" <= char <= "\uf8ff" for char in text
    )
    return (
        invalid_mapping_count >= 3
        and invalid_mapping_count * 100 >= max(non_whitespace_count, 1)
    )


def _native_page_quality_score(text: str) -> float:
    """Return a conservative character-map quality score for native text."""

    visible = [character for character in text if not character.isspace()]
    if not visible:
        return 0.0
    invalid = sum(
        character == "\ufffd" or "\ue000" <= character <= "\uf8ff"
        for character in visible
    )
    malformed_spacing = len(_MALFORMED_THAI_SPACING_RE.findall(text))
    penalty = min(len(visible), invalid + malformed_spacing)
    return round(max(0.0, 1.0 - penalty / len(visible)), 4)


def _normalize_native_block_text(text: str) -> tuple[str, int]:
    """Normalize one geometry-owned native text region without changing words."""

    repaired, repair_count = _repair_native_thai_spacing(text)
    lines = [
        " ".join(line.replace("\x00", "").split())
        for line in repaired.splitlines()
        if line.strip()
    ]
    return "\n".join(line for line in lines if line).strip(), repair_count


def _logical_table_dividers(table: Any) -> list[float]:
    """Return repeated internal x-edges that separate logical table columns.

    PDF producers often split a visual two-column table into several tiny
    header cells. A real body divider, unlike those decorative edges, repeats
    through multiple body rows. Counting geometry therefore preserves column
    ownership without trusting PyMuPDF's Thai cell-text reconstruction.
    """

    rows = list(getattr(table, "rows", ()) or ())
    bbox = tuple(float(value) for value in getattr(table, "bbox", ()) or ())
    if len(rows) < 2 or len(bbox) != 4:
        return []

    edge_counts: Counter[float] = Counter()
    for row in rows[1:]:
        for cell in getattr(row, "cells", ()) or ():
            if cell is None or len(cell) != 4:
                continue
            edge_counts[round(float(cell[0]), 2)] += 1
            edge_counts[round(float(cell[2]), 2)] += 1

    minimum_repetitions = max(2, len(rows[1:]) // 2)
    x0, _, x1, _ = bbox
    minimum_band_width = max(18.0, (x1 - x0) * 0.08)
    candidates = sorted(
        edge
        for edge, count in edge_counts.items()
        if count >= minimum_repetitions
        and edge - x0 >= minimum_band_width
        and x1 - edge >= minimum_band_width
    )
    # Adjacent PDF drawing edges may differ by fractions of a point. Keep one
    # stable divider instead of creating empty sliver columns.
    dividers: list[float] = []
    for candidate in candidates:
        if not dividers or candidate - dividers[-1] >= minimum_band_width:
            dividers.append(candidate)
    return dividers


def _native_table_rows(
    page: Any,
    table: Any,
    boundaries: list[float],
) -> list[tuple[tuple[float, float, float, float], tuple[str, ...]]]:
    """Read source text one physical table row and logical column at a time.

    PyMuPDF's table matrix is useful for geometry, but its reconstructed cell
    strings can damage Thai combining marks. Reading each geometry-owned band
    from the original character map keeps both the row relation and the native
    Unicode text.
    """

    table_bbox = tuple(float(value) for value in getattr(table, "bbox", ()) or ())
    if len(table_bbox) != 4:
        return []

    physical_rows: list[tuple[float, float]] = []
    for row in getattr(table, "rows", ()) or ():
        row_bbox = tuple(float(value) for value in getattr(row, "bbox", ()) or ())
        if len(row_bbox) != 4:
            cells = [
                tuple(float(value) for value in cell)
                for cell in (getattr(row, "cells", ()) or ())
                if cell is not None and len(cell) == 4
            ]
            if not cells:
                continue
            row_bbox = (
                table_bbox[0],
                min(cell[1] for cell in cells),
                table_bbox[2],
                max(cell[3] for cell in cells),
            )
        top = max(table_bbox[1], row_bbox[1])
        bottom = min(table_bbox[3], row_bbox[3])
        if bottom - top >= 1.0:
            physical_rows.append((top, bottom))

    # Some PDFs expose a detector envelope as the first "row": one cell spans
    # the entire body while the remaining cells describe only the header. It
    # is not a record boundary. Remove any band that strictly contains two or
    # more source rows, then recover the header band above the first leaf row.
    envelope_rows = {
        index
        for index, (top, bottom) in enumerate(physical_rows)
        if sum(
            other_index != index
            and other_top >= top - 0.5
            and other_bottom <= bottom + 0.5
            and (other_top > top + 0.5 or other_bottom < bottom - 0.5)
            for other_index, (other_top, other_bottom) in enumerate(physical_rows)
        )
        >= 2
    }
    leaf_rows = [
        band for index, band in enumerate(physical_rows) if index not in envelope_rows
    ]
    leaf_rows.sort(key=lambda band: (band[0], band[1]))
    deduplicated_rows: list[tuple[float, float]] = []
    for band in leaf_rows:
        if deduplicated_rows and all(
            abs(value - previous) <= 0.5
            for value, previous in zip(band, deduplicated_rows[-1])
        ):
            continue
        deduplicated_rows.append(band)
    if envelope_rows and deduplicated_rows:
        first_leaf_top = deduplicated_rows[0][0]
        if first_leaf_top - table_bbox[1] >= 1.0:
            deduplicated_rows.insert(0, (table_bbox[1], first_leaf_top))

    extracted: list[
        tuple[tuple[float, float, float, float], tuple[str, ...]]
    ] = []
    for top, bottom in deduplicated_rows:
        values: list[str] = []
        for left, right in zip(boundaries, boundaries[1:]):
            # Avoid vertical border strokes while retaining all source glyphs.
            horizontal_inset = min(0.2, max(0.0, (right - left) * 0.01))
            cell_rect = (
                left + horizontal_inset,
                top,
                right - horizontal_inset,
                bottom,
            )
            cell_text, _ = _normalize_native_block_text(
                str(page.get_textbox(cell_rect) or "")
            )
            values.append(cell_text)

        if any(values):
            extracted.append(
                ((table_bbox[0], top, table_bbox[2], bottom), tuple(values))
            )
    return extracted


def _native_table_hierarchical_rows(
    page: Any, table: Any,
) -> list[tuple[tuple[float, float, float, float], tuple[str, ...]]]:
    """Keep spanning header cells attached to their geometry-owned body fields.

    Reading a merged header through body-column bands splits its words and
    loses the parent metric. Read each complete header cell instead, then
    inherit it only into columns fully contained by that cell.
    """
    header = getattr(table, "header", None)
    header_bbox = tuple(getattr(header, "bbox", ()) or ())
    if len(header_bbox) != 4 or getattr(header, "external", False):
        return []
    header_bottom = float(header_bbox[3])
    rows = list(getattr(table, "rows", ()) or ())
    header_cells = sorted({
        tuple(float(value) for value in cell)
        for row in rows
        for cell in (getattr(row, "cells", ()) or ())
        if cell is not None and len(cell) == 4
        and float(cell[3]) <= header_bottom + 0.5
    }, key=lambda cell: (cell[1], cell[0]))
    # Ordinary one-level tables and parallel lists retain the existing path.
    if len({round(cell[1], 1) for cell in header_cells}) < 2:
        return []
    body = [
        row for row in rows
        if len(getattr(row, "bbox", ()) or ()) == 4
        and float(row.bbox[1]) >= header_bottom - 0.5
    ]
    if len(body) < 2:
        return []
    first_cells = [cell for cell in body[0].cells if cell is not None]
    columns = sorted({(float(cell[0]), float(cell[2])) for cell in first_cells})
    if len(columns) < 2 or any(
        right > next_left + 0.5
        for (_, right), (next_left, _) in zip(columns, columns[1:])
    ):
        return []

    def read_cell(cell: tuple[float, ...]) -> str:
        left, top, right, bottom = cell
        text, _ = _normalize_native_block_text(str(page.get_textbox(
            (left + 0.2, top + 0.2, right - 0.2, bottom - 0.2)
        ) or ""))
        return text

    labels = []
    for left, right in columns:
        parts = [
            " / ".join(read_cell(cell).splitlines())
            for cell in header_cells
            if cell[0] <= left + 0.5 and cell[2] >= right - 0.5
        ]
        labels.append(" / ".join(dict.fromkeys(part for part in parts if part)))
    if not all(labels):
        return []
    result = [(tuple(float(value) for value in header_bbox), tuple(labels))]
    minimum_fields = max(2, (len(columns) * 3 + 3) // 4)
    for row in body:
        values = []
        for left, right in columns:
            matches = [
                tuple(float(value) for value in cell)
                for cell in row.cells if cell is not None
                and abs(float(cell[0]) - left) <= 0.5
                and abs(float(cell[2]) - right) <= 0.5
                and float(cell[1]) >= float(row.bbox[1]) - 0.5
                and float(cell[3]) <= float(row.bbox[3]) + 0.5
            ]
            values.append(read_cell(matches[0]) if len(matches) == 1 else "")
        if sum(bool(value) for value in values) < minimum_fields:
            return []
        result.append((tuple(float(value) for value in row.bbox), tuple(values)))
    return result


def _native_table_relational_prefix(
    rows: list[tuple[tuple[float, float, float, float], tuple[str, ...]]],
) -> list[tuple[tuple[float, float, float, float], tuple[str, ...]]]:
    """Return the header plus the contiguous, geometry-owned record rows."""

    if len(rows) < 3:
        return []
    column_count = max((len(values) for _, values in rows), default=0)
    if column_count < 2:
        return []
    # Find the first row that represents a multi-column table header
    # (skipping single-cell title rows or decorative labels at the top of the table).
    search_limit = min(len(rows), 6)
    header_index = next(
        (
            index
            for index, (_bbox, values) in enumerate(rows[:search_limit])
            if sum(bool(str(value or "").strip()) for value in values) >= 2
        ),
        None,
    )
    if header_index is None:
        return []

    minimum_fields = max(2, (column_count * 3 + 3) // 4)
    body: list[tuple[tuple[float, float, float, float], tuple[str, ...]]] = []
    for row in rows[header_index + 1 :]:
        values = row[1]
        if not any(values):
            continue
        if sum(bool(str(value or "").strip()) for value in values) < minimum_fields:
            if len(body) >= 2 and _native_table_total_footer(values):
                body.append(row)
            break
        body.append(row)
    if len(body) < 2:
        return []
    return [rows[header_index], *body]


def _native_table_total_footer(values: tuple[str, ...]) -> tuple[str, str] | None:
    """Recognize a numeric grand-total row without pairing arbitrary columns."""

    if len(values) < 2:
        return None
    amount = str(values[-1] or "").strip()
    if not re.fullmatch(r"[+\-−]?\d[\d,]*(?:\.\d+)?", amount):
        return None
    parts = [" ".join(str(part or "").split()) for part in values[:-1] if str(part or "").strip()]
    if not parts:
        return None
    label = (
        "".join(parts)
        if all(re.search(r"[ก-๙]", part) for part in parts)
        else " ".join(parts)
    )
    compact = re.sub(r"\s+", "", label).casefold()
    if not (
        re.search(r"รวม.*(?:งบ|เงิน|ทั้งสิ้น|ยอด)", compact)
        or re.search(r"\b(?:grand)?total\b", label, re.IGNORECASE)
    ):
        return None
    return label, amount


def _native_table_is_row_relational(
    rows: list[tuple[tuple[float, float, float, float], tuple[str, ...]]],
) -> bool:
    """Return whether most body rows carry values across the table schema.

    Dense rows are records whose fields must remain together for retrieval.
    Sparse parallel lists retain the legacy column-owned representation so an
    entity in one column is never paired with a role from another column.
    """

    return bool(_native_table_relational_prefix(rows))


def _render_native_table_rows(
    table_index: int,
    rows: list[tuple[tuple[float, float, float, float], tuple[str, ...]]],
    *,
    page_number: int | None = None,
) -> list[tuple[tuple[float, ...], str]]:
    """Serialize each relational row as its own retrieval-owned region."""

    header_index = next(
        index for index, (_, values) in enumerate(rows) if any(values)
    )
    header_bbox, headers = rows[header_index]
    table_id = (
        f"p{page_number}.t{table_index + 1}"
        if page_number is not None
        else f"t{table_index + 1}"
    )
    rendered: list[tuple[tuple[float, ...], str]] = [
        (
            header_bbox,
            f"[Table header {table_id}]\n"
            + " | ".join(value for value in headers if value)
            + f"\n[/Table header {table_id}]",
        )
    ]

    for row_index, (row_bbox, values) in enumerate(
        rows[header_index + 1 :],
        start=header_index + 2,
    ):
        fields: list[str] = []
        footer = _native_table_total_footer(values)
        if footer and sum(bool(value) for value in values) < max(
            2, (len(headers) * 3 + 3) // 4
        ):
            fields.append(f"{footer[0]}: {footer[1]}")
        else:
            for column_index, value in enumerate(values):
                if not value:
                    continue
                header = headers[column_index] if column_index < len(headers) else ""
                label = " / ".join(header.splitlines()).strip()
                value = " ".join(value.splitlines())
                fields.append(
                    f"{label}: {value}"
                    if label
                    else f"Table column {column_index + 1}: {value}"
                )
        if not fields:
            continue
        marker_id = f"{table_id}.r{row_index}"
        rendered.append(
            (
                row_bbox,
                f"[Table row {marker_id}]\n"
                + "\n".join(fields)
                + f"\n[/Table row {marker_id}]",
            )
        )
    return rendered


def _extract_native_table_layouts(
    page: Any, *, page_number: int | None = None
) -> list[tuple[tuple[float, ...], str]]:
    """Extract table rows or columns as explicit source-owned regions.

    Only tables with a repeated body divider are rewritten. Borderless prose
    that PyMuPDF tentatively labels as a one-column table remains ordinary
    native text. Dense record tables preserve row relationships; sparse
    parallel layouts retain independent column ownership.
    """

    find_tables = getattr(page, "find_tables", None)
    if not callable(find_tables):
        return []
    try:
        # Filled title/background rectangles can connect unrelated page areas
        # into one detector envelope. Explicit borders preserve the table grid.
        detected = find_tables(strategy="lines_strict")
        strict_tables = tuple(getattr(detected, "tables", ()) or ())
        if not strict_tables or not any(
            _logical_table_dividers(table)
            or _native_table_hierarchical_rows(page, table)
            for table in strict_tables
        ):
            detected = find_tables()
    except TypeError:
        detected = find_tables()
    except Exception as exc:
        logger.debug("Native table detection was unavailable: %s", exc)
        return []

    layouts: list[tuple[tuple[float, ...], str]] = []
    for table_index, table in enumerate(getattr(detected, "tables", ()) or ()):
        bbox = tuple(float(value) for value in getattr(table, "bbox", ()) or ())
        if len(bbox) != 4:
            continue
        hierarchical_rows = _native_table_hierarchical_rows(page, table)
        if hierarchical_rows:
            layouts.extend(_render_native_table_rows(
                table_index, hierarchical_rows, page_number=page_number,
            ))
            continue
        dividers = _logical_table_dividers(table)
        if not dividers:
            continue
        boundaries = [bbox[0], *dividers, bbox[2]]
        rows = _native_table_rows(page, table, boundaries)
        relational_rows = _native_table_relational_prefix(rows)
        if relational_rows:
            layouts.extend(
                _render_native_table_rows(
                    table_index, relational_rows, page_number=page_number
                )
            )
            continue

        # Some slide cards look like a table to PyMuPDF, but the proposed
        # dividers cut through intact text spans (including currency values).
        # Column extraction then invents broken tokens. Keep the original
        # bounded region text when multiple spans cross those dividers.
        crossing_spans = 0
        for block in page.get_text("dict", sort=True).get("blocks", ()):
            if int(block.get("type", 0)) != 0:
                continue
            for line in block.get("lines", ()):
                for span in line.get("spans", ()):
                    span_bbox = tuple(float(v) for v in span.get("bbox", ()))
                    if len(span_bbox) != 4 or not _rectangle_intersection(bbox, span_bbox):
                        continue
                    if any(
                        span_bbox[0] + 1.0 < divider < span_bbox[2] - 1.0
                        for divider in dividers
                    ):
                        crossing_spans += 1
        if crossing_spans >= 2:
            region_text, _ = _normalize_native_block_text(
                str(page.get_textbox(bbox) or "")
            )
            if region_text:
                layouts.append((bbox, region_text))
                continue

        rendered_columns: list[str] = []
        for column_index, (left, right) in enumerate(
            zip(boundaries, boundaries[1:]),
            start=1,
        ):
            # Pull text from the original character map inside the geometry;
            # ``table.extract()`` corrupts Thai combining marks in some PDFs.
            column_rect = (left + 0.2, bbox[1], right - 0.2, bbox[3])
            column_text, _ = _normalize_native_block_text(
                str(page.get_textbox(column_rect) or "")
            )
            if column_text:
                rendered_columns.append(
                    f"[Table column {column_index}]\n{column_text}\n"
                    f"[/Table column {column_index}]"
                )
        if len(rendered_columns) >= 2:
            layouts.append((bbox, "\n\n".join(rendered_columns)))
    return layouts


def _rectangle_intersection(
    left: tuple[float, ...],
    right: tuple[float, ...],
) -> tuple[float, float, float, float] | None:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _subtract_rectangle(
    source: tuple[float, ...],
    cutout: tuple[float, ...],
) -> list[tuple[float, float, float, float]]:
    """Return non-overlapping source rectangles outside one table bbox."""

    intersection = _rectangle_intersection(source, cutout)
    if intersection is None:
        return [tuple(float(value) for value in source)]  # type: ignore[list-item]
    sx0, sy0, sx1, sy1 = source
    ix0, iy0, ix1, iy1 = intersection
    pieces = [
        (sx0, sy0, sx1, iy0),
        (sx0, iy1, sx1, sy1),
        (sx0, iy0, ix0, iy1),
        (ix1, iy0, sx1, iy1),
    ]
    return [
        piece
        for piece in pieces
        if piece[2] - piece[0] >= 2.0 and piece[3] - piece[1] >= 2.0
    ]


def _extract_primary_native_page_blocks(
    page: Any,
    page_number: int,
) -> tuple[list[CanonicalBlock], str, int]:
    """Extract PyMuPDF-owned blocks while retaining their source geometry."""

    raw_page_blocks: list[str] = []
    page_repair_count = 0
    table_layouts = _extract_native_table_layouts(page, page_number=page_number)
    page_elements: list[tuple[float, float, CanonicalBlock]] = []
    for table_index, (bbox, text) in enumerate(table_layouts):
        marker = re.search(r"\[Table (?:header|row)\s+(?P<id>[^\]]+)\]", text, re.I)
        marker_id = marker.group("id") if marker is not None else ""
        table_scope = re.sub(r"[.]r\d+$", "", marker_id)
        table_owner = (
            f"pymupdf:{table_scope}"
            if table_scope
            else f"pymupdf:p{page_number}:table{table_index}"
        )
        source_owner = (
            f"pymupdf:{marker_id}" if marker_id else table_owner
        )
        page_elements.append(
            (
                bbox[1],
                bbox[0],
                CanonicalBlock(
                    page_number=page_number,
                    text=text,
                    bbox=tuple(float(value) for value in bbox),
                    reading_order=0,
                    block_type="table",
                    table_id=table_owner,
                    source_block_ids=(source_owner,),
                ),
            )
        )
    page_dict = page.get_text("dict", sort=True)
    for block_index, block in enumerate(page_dict.get("blocks", ())):
        if int(block.get("type", 0)) != 0:
            continue
        for line_index, line in enumerate(block.get("lines", ())):
            region = tuple(float(value) for value in line.get("bbox", ()))
            if len(region) != 4:
                continue
            spans = list(line.get("spans", ()))
            raw_text = "".join(str(span.get("text") or "") for span in spans)
            if any(
                _rectangle_intersection(region, table_bbox) is not None
                for table_bbox, _ in table_layouts
            ):
                unowned_spans = []
                for span in spans:
                    span_bbox = tuple(float(value) for value in span.get("bbox", ()))
                    if len(span_bbox) != 4 or any(
                        _rectangle_intersection(span_bbox, table_bbox) is not None
                        for table_bbox, _ in table_layouts
                    ):
                        continue
                    unowned_spans.append(str(span.get("text") or ""))
                raw_text = "".join(unowned_spans)
                if not raw_text.strip():
                    continue
            raw_page_blocks.append(raw_text)
            region_text, repair_count = _normalize_native_block_text(raw_text)
            page_repair_count += repair_count
            if not region_text:
                continue
            page_elements.append(
                (
                    region[1],
                    region[0],
                    CanonicalBlock(
                        page_number=page_number,
                        text=region_text,
                        bbox=tuple(float(value) for value in region),
                        reading_order=0,
                        recovery_reasons=(
                            ("native_thai_spacing_repaired",)
                            if repair_count
                            else ()
                        ),
                        source_block_ids=(
                            f"pymupdf:p{page_number}:b{block_index}:l{line_index}",
                        ),
                    ),
                )
            )
    blocks = [
        replace(element, reading_order=index)
        for index, (_, _, element) in enumerate(sorted(page_elements, key=lambda row: (row[0], row[1])))
    ]
    return blocks, "\n\n".join(raw_page_blocks), page_repair_count


def _profile_from_canonical_page(page: CanonicalPage) -> PageExtractionMetadata:
    repaired = any(
        "native_thai_spacing_repaired" in block.recovery_reasons
        for block in page.blocks
    )
    method = (
        "pdfplumber_native_rescue"
        if page.extraction_status == "native_rescued"
        else ("pymupdf_native_repaired" if repaired else "pymupdf_native")
    )
    fallback_extractor = (
        "pdfplumber" if page.extraction_status == "native_rescued" else None
    )
    quality_metrics = dict(page.quality_report.metrics)
    quality_metrics.update(
        {
            "canonical_block_count": len(page.blocks),
            "recovered_block_count": sum(
                block.source_extractor != "pymupdf" for block in page.blocks
            ),
            "source_block_ids": list(
                dict.fromkeys(
                    source_id
                    for block in page.blocks
                    for source_id in block.source_block_ids
                )
            ),
        }
    )
    return PageExtractionMetadata(
        page_number=page.page_number,
        method=method,
        quality_score=page.quality_report.score,
        extraction_status=page.extraction_status,
        primary_extractor="pymupdf",
        fallback_extractor=fallback_extractor,
        extractors_used=page.extractors_used,
        fallback_reasons=page.fallback_reasons,
        quality_signals=page.quality_report.signals,
        quality_metrics=quality_metrics,
    )


def _canonical_page_segments(page: CanonicalPage) -> list[StructuredTextSegment]:
    return [
        StructuredTextSegment(
            text=block.text,
            page_start=page.page_number,
            page_end=page.page_number,
            structural_owner=block.table_id or block.column_id,
            source_block_ids=block.source_block_ids,
        )
        for block in group_native_paragraphs(page.blocks)
        if block.text.strip()
    ]


def _extract_native_batch_pages(
    file_bytes: bytes,
    batch: _PdfBatch,
    settings: _ParserSettings,
) -> dict[int, CanonicalPage | None]:
    """Resolve every native page through primary, quality, and native rescue."""

    import fitz
    from pypdf import PdfReader

    pdf = fitz.open(stream=file_bytes, filetype="pdf")
    try:
        pypdf_reader: Any | None
        try:
            pypdf_reader = PdfReader(BytesIO(file_bytes))
        except Exception as exc:
            pypdf_reader = None
            logger.warning("Native PDF cross-check initialization failed: %s", exc)
        plumber_pdf: Any | None = None
        resolved: dict[int, CanonicalPage | None] = {}
        try:
            for page_number in range(batch.page_start, batch.page_end + 1):
                page = pdf.load_page(page_number - 1)
                primary_blocks, _raw_page_text, _repair_count = (
                    _extract_primary_native_page_blocks(page, page_number)
                )
                font_resources = []
                text_operators = TextOperatorEvidence(0, 0)
                native_crosscheck_text = ""
                if pypdf_reader is not None:
                    try:
                        (
                            font_resources,
                            text_operators,
                            native_crosscheck_text,
                        ) = inspect_pypdf_page(pypdf_reader, page_number - 1)
                    except Exception as exc:
                        logger.warning(
                            "Native PDF cross-check failed on page %d: %s",
                            page_number,
                            exc,
                        )
                report = assess_page_extraction(
                    page_number=page_number,
                    primary_blocks=primary_blocks,
                    font_resources=font_resources,
                    text_operators=text_operators,
                    page_bbox=tuple(float(value) for value in page.rect),
                    native_crosscheck_text=native_crosscheck_text,
                )
                secondary_blocks: list[CanonicalBlock] | None = None
                if report.fallback_recommended:
                    try:
                        if plumber_pdf is None:
                            import pdfplumber

                            plumber_pdf = pdfplumber.open(BytesIO(file_bytes))
                        secondary_blocks = extract_pdfplumber_blocks(
                            plumber_pdf.pages[page_number - 1],
                            page_number,
                        )
                    except Exception as exc:
                        logger.warning(
                            "pdfplumber native rescue failed on page %d: %s",
                            page_number,
                            exc,
                        )
                        secondary_blocks = []
                canonical_page = build_canonical_page(
                    page_number=page_number,
                    primary_blocks=primary_blocks,
                    quality_report=report,
                    parser_version=DOCLING_PARSER_VERSION,
                    secondary_blocks=secondary_blocks,
                    native_crosscheck_text=native_crosscheck_text,
                )
                if canonical_page is None:
                    logger.warning(
                        "Native extractors could not produce trustworthy text for page %d; OCR is required.",
                        page_number,
                    )
                elif canonical_page.extraction_status == "native_rescued":
                    logger.warning(
                        "Native page %d was rescued with pdfplumber (%s).",
                        page_number,
                        ", ".join(canonical_page.fallback_reasons),
                    )
                resolved[page_number] = canonical_page
        finally:
            if plumber_pdf is not None:
                plumber_pdf.close()
        return resolved
    finally:
        pdf.close()


def _extract_native_page_segments(
    file_bytes: bytes,
    batch: _PdfBatch,
    settings: _ParserSettings,
) -> tuple[list[StructuredTextSegment], tuple[PageExtractionMetadata, ...]]:
    """Backward-compatible adapter over canonical native page extraction."""

    pages = _extract_native_batch_pages(file_bytes, batch, settings)
    if any(page is None for page in pages.values()):
        return [], ()
    canonical_pages = [
        page
        for page_number in range(batch.page_start, batch.page_end + 1)
        if (page := pages.get(page_number)) is not None
    ]
    return (
        [segment for page in canonical_pages for segment in _canonical_page_segments(page)],
        tuple(_profile_from_canonical_page(page) for page in canonical_pages),
    )


def _resolve_native_pdf_batches(
    file_bytes: bytes,
    batches: Sequence[_PdfBatch],
    settings: _ParserSettings,
) -> tuple[list[_PdfBatch], dict[int, CanonicalPage]]:
    """Split unresolved native pages into bounded OCR batches before parsing."""

    resolved_batches: list[_PdfBatch] = []
    canonical_pages: dict[int, CanonicalPage] = {}
    for batch in batches:
        if batch.is_scanned or batch.force_full_page_ocr:
            resolved_batches.append(batch)
            continue
        try:
            page_results = _extract_native_batch_pages(file_bytes, batch, settings)
        except Exception as exc:
            # Preflight and extraction use independent parser instances. If
            # page-level validation itself cannot run, preserve the existing
            # bounded Docling path instead of turning that diagnostic failure
            # into a whole-document failure.
            logger.warning(
                "Native page validation failed for %s; retaining the bounded "
                "Docling fallback: %s",
                _batch_label(batch),
                exc,
            )
            resolved_batches.append(batch)
            continue
        run_start = batch.page_start
        run_requires_ocr = page_results.get(run_start) is None
        run_end = run_start

        def flush_run(start: int, end: int, requires_ocr: bool) -> None:
            maximum = (
                settings.docling_scanned_batch_size
                if requires_ocr
                else settings.docling_native_batch_size
            )
            cursor = start
            while cursor <= end:
                bounded_end = min(end, cursor + maximum - 1)
                resolved_batches.append(
                    _PdfBatch(
                        page_start=cursor,
                        page_end=bounded_end,
                        is_scanned=False,
                        force_full_page_ocr=requires_ocr,
                    )
                )
                cursor = bounded_end + 1

        for page_number in range(batch.page_start, batch.page_end + 1):
            page = page_results.get(page_number)
            if page is not None:
                canonical_pages[page_number] = page
            requires_ocr = page is None
            if page_number == run_start:
                continue
            if requires_ocr != run_requires_ocr:
                flush_run(run_start, run_end, run_requires_ocr)
                run_start = page_number
                run_requires_ocr = requires_ocr
            run_end = page_number
        flush_run(run_start, run_end, run_requires_ocr)
    return resolved_batches, canonical_pages


def _cache_key(settings: _ParserSettings) -> tuple[object, ...]:
    return (
        settings.embedding_model,
        settings.embedding_model_revision,
        settings.docling_device.lower(),
        settings.docling_num_threads,
        settings.docling_timeout_seconds,
        settings.docling_chunk_max_tokens,
        settings.docling_tokenizer_local_files_only,
        settings.docling_artifacts_path,
        settings.docling_paddleocr_detection_model_directory,
        settings.docling_paddleocr_recognition_model_directory,
        settings.docling_paddleocr_confidence_threshold,
        settings.docling_paddleocr_recognition_batch_size,
    )


def _build_document_converter(
    settings: _ParserSettings,
    *,
    force_full_page_ocr: bool = False,
) -> Any:
    """Build a Docling converter for normal or selective full-page OCR."""
    from docling.datamodel.accelerator_options import (
        AcceleratorDevice,
        AcceleratorOptions,
    )
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import (
        DocumentConverter,
        ImageFormatOption,
        PdfFormatOption,
    )

    from app.services.paddleocr_v5 import (
        PaddleOcrV5ThaiOptions,
        PaddleOcrV5ThaiPdfPipeline,
    )

    requested_device = settings.docling_device.lower()
    device = AcceleratorDevice.CPU
    if requested_device == "cuda":
        import torch

        if torch.cuda.is_available():
            device = AcceleratorDevice.CUDA
        else:
            logger.warning(
                "Docling CUDA was requested but unavailable; using CPU."
            )
    elif requested_device != "cpu":
        logger.warning(
            "Unknown Docling device %r; using CPU.", settings.docling_device
        )

    pipeline_options = PdfPipelineOptions()
    pipeline_options.accelerator_options = AcceleratorOptions(
        num_threads=settings.docling_num_threads,
        device=device,
    )
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True
    pipeline_options.document_timeout = settings.docling_timeout_seconds
    if settings.docling_artifacts_path:
        pipeline_options.artifacts_path = settings.docling_artifacts_path
    pipeline_options.ocr_options = PaddleOcrV5ThaiOptions(
        lang=["th", "en"],
        confidence_threshold=settings.docling_paddleocr_confidence_threshold,
        text_detection_model_dir=(
            settings.docling_paddleocr_detection_model_directory
        ),
        text_recognition_model_dir=(
            settings.docling_paddleocr_recognition_model_directory
        ),
        text_recognition_batch_size=(
            settings.docling_paddleocr_recognition_batch_size
        ),
        force_full_page_ocr=force_full_page_ocr,
    )

    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.IMAGE],
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                pipeline_cls=PaddleOcrV5ThaiPdfPipeline,
            ),
            InputFormat.IMAGE: ImageFormatOption(
                pipeline_options=pipeline_options,
                pipeline_cls=PaddleOcrV5ThaiPdfPipeline,
            ),
        },
    )
    logger.info(
        "Docling converter initialized (device=%s, threads=%d, full_page_ocr=%s).",
        device,
        settings.docling_num_threads,
        force_full_page_ocr,
    )
    return converter


def _build_parser(settings: _ParserSettings) -> tuple[Any, Any]:
    """Build a converter and a BGE-M3-aligned Docling chunker."""
    from transformers import AutoTokenizer

    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.hierarchical_chunker import (
        ChunkingDocSerializer,
        ChunkingSerializerProvider,
    )
    from docling_core.transforms.chunker.tokenizer.huggingface import (
        HuggingFaceTokenizer,
    )
    from docling_core.transforms.serializer.markdown import MarkdownTableSerializer

    converter = _build_document_converter(settings)

    class MarkdownSerializerProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc: Any) -> Any:
            return ChunkingDocSerializer(
                doc=doc,
                table_serializer=MarkdownTableSerializer(),
            )

    bge_tokenizer = AutoTokenizer.from_pretrained(
        settings.embedding_model,
        revision=settings.embedding_model_revision,
        local_files_only=settings.docling_tokenizer_local_files_only,
    )
    chunker = HybridChunker(
        tokenizer=HuggingFaceTokenizer(
            tokenizer=bge_tokenizer,
            max_tokens=settings.docling_chunk_max_tokens,
        ),
        serializer_provider=MarkdownSerializerProvider(),
        # Peer merging ignores page boundaries when headings match. Once two
        # pages are merged, later course-record splitting cannot recover exact
        # provenance (for example GE014 on page 9 became pages 8–9).
        merge_peers=False,
    )
    logger.info(
        "Docling parser initialized (tokenizer=%s).",
        settings.embedding_model,
    )
    return converter, chunker


def _get_parser(settings: _ParserSettings) -> tuple[Any, Any]:
    key = _cache_key(settings)
    with _CACHE_LOCK:
        parser = _PARSER_CACHE.get(key)
        if parser is None:
            parser = _build_parser(settings)
            _PARSER_CACHE[key] = parser
        return parser


def _get_forced_ocr_converter(settings: _ParserSettings) -> Any:
    """Return a cached converter that ignores suspect native text layers."""
    key = _cache_key(settings)
    with _CACHE_LOCK:
        converter = _FORCED_OCR_CONVERTER_CACHE.get(key)
        if converter is None:
            converter = _build_document_converter(
                settings,
                force_full_page_ocr=True,
            )
            _FORCED_OCR_CONVERTER_CACHE[key] = converter
        return converter


def _plan_pdf_batches(
    file_bytes: bytes,
    file_name: str,
    settings: _ParserSettings,
) -> list[_PdfBatch]:
    """Classify PDF pages and return bounded, ordered conversion ranges.

    PyMuPDF reads the existing text layer only; it does not perform OCR. A page
    with too little text is conservatively treated as scanned. Docling OCR
    remains enabled for every batch so diagrams and mixed-content native pages
    do not lose extractable text.
    """
    try:
        import fitz

        pdf = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise DoclingParseError(f"PDF preflight failed: {exc}") from exc

    profiles: list[_PdfPageProfile] = []
    try:
        page_count = pdf.page_count
        known_failed_pages = (
            tuple(range(1, page_count + 1))
            if 0 < page_count <= _MAX_REPORTED_FAILED_PAGES
            else ()
        )
        if pdf.needs_pass:
            raise DoclingParseError(
                "Password-protected PDFs are not supported.",
                page_count=page_count,
                failed_pages=known_failed_pages,
            )

        if page_count < 1:
            raise DoclingParseError(
                "PDF contains no pages.",
                failure_kind=DOCLING_FAILURE_NO_INDEXABLE_TEXT,
            )
        if page_count > settings.docling_max_pages:
            raise DoclingParseError(
                f"PDF has {page_count} pages, exceeding the configured limit "
                f"of {settings.docling_max_pages}.",
                page_count=page_count,
                failed_pages=known_failed_pages,
            )

        for zero_based_page_number in range(page_count):
            page_number = zero_based_page_number + 1
            try:
                native_text = pdf.load_page(zero_based_page_number).get_text(
                    "text",
                    sort=True,
                )
                native_text_chars = sum(
                    1 for character in native_text if not character.isspace()
                )
                is_scanned = (
                    native_text_chars < settings.docling_native_text_min_chars
                )
                suspicious_native = (
                    not is_scanned
                    and _native_text_layer_is_suspicious(native_text)
                )
                repairable_native = (
                    suspicious_native
                    and _native_text_layer_is_safely_repairable(native_text)
                )
                # Character-map suspicion is not sufficient to OCR a native
                # page. The canonical native pipeline will inspect font/text
                # operators and attempt pdfplumber reconciliation first.
                force_full_page_ocr = False
                if repairable_native:
                    logger.info(
                        "PDF preflight found a repairable Thai text layer in "
                        "%s page %d; preserving native evidence.",
                        file_name,
                        page_number,
                    )
                if suspicious_native and not repairable_native:
                    logger.warning(
                        "PDF preflight detected a suspicious native text layer "
                        "in %s page %d; scheduling native quality validation.",
                        file_name,
                        page_number,
                    )
            except Exception as exc:
                # Failure to inspect the text layer is not proof that the page
                # is unreadable. Route it through the safer scanned-page path.
                logger.warning(
                    "PDF preflight could not inspect %s page %d; treating it as scanned: %s",
                    file_name,
                    page_number,
                    exc,
                )
                native_text_chars = 0
                is_scanned = True
                force_full_page_ocr = False
                suspicious_native = False
            profiles.append(
                _PdfPageProfile(
                    page_number=page_number,
                    native_text_chars=native_text_chars,
                    is_scanned=is_scanned,
                    force_full_page_ocr=force_full_page_ocr,
                    preflight_suspicious=suspicious_native,
                )
            )
    finally:
        pdf.close()

    batches: list[_PdfBatch] = []
    batch_start = profiles[0].page_number
    batch_end = batch_start
    batch_is_scanned = profiles[0].is_scanned
    batch_force_full_page_ocr = profiles[0].force_full_page_ocr

    for profile in profiles[1:]:
        batch_limit = (
            settings.docling_scanned_batch_size
            if batch_is_scanned or batch_force_full_page_ocr
            else settings.docling_native_batch_size
        )
        batch_is_full = batch_end - batch_start + 1 >= batch_limit
        profile_kind_changed = (
            profile.is_scanned != batch_is_scanned
            or profile.force_full_page_ocr != batch_force_full_page_ocr
        )
        if profile_kind_changed or batch_is_full:
            batches.append(
                _PdfBatch(
                    page_start=batch_start,
                    page_end=batch_end,
                    is_scanned=batch_is_scanned,
                    force_full_page_ocr=batch_force_full_page_ocr,
                )
            )
            batch_start = profile.page_number
            batch_is_scanned = profile.is_scanned
            batch_force_full_page_ocr = profile.force_full_page_ocr
        batch_end = profile.page_number

    batches.append(
        _PdfBatch(
            page_start=batch_start,
            page_end=batch_end,
            is_scanned=batch_is_scanned,
            force_full_page_ocr=batch_force_full_page_ocr,
        )
    )

    suspect_native_page_count = sum(
        profile.preflight_suspicious for profile in profiles
    )
    native_page_count = sum(
        not profile.is_scanned for profile in profiles
    )
    scanned_page_count = sum(profile.is_scanned for profile in profiles)
    batch_summary = ", ".join(
        f"{batch.page_start}-{batch.page_end}:{_pdf_batch_kind(batch)}"
        for batch in batches
    )
    logger.info(
        "PDF preflight %s: pages=%d native=%d scanned=%d suspect_native=%d "
        "batches=[%s].",
        file_name,
        len(profiles),
        native_page_count,
        scanned_page_count,
        suspect_native_page_count,
        batch_summary,
    )
    return batches


def _chunk_page_range(doc_items: Iterable[Any]) -> tuple[int | None, int | None]:
    page_numbers: list[int] = []
    try:
        item_iterator = iter(doc_items)
    except TypeError as exc:
        raise DoclingParseError(
            "Docling chunk has invalid page provenance metadata."
        ) from exc
    for item_index, item in enumerate(item_iterator, start=1):
        try:
            provenances = list(getattr(item, "prov", None) or [])
        except TypeError as exc:
            raise DoclingParseError(
                f"Docling chunk item {item_index} has invalid page provenance."
            ) from exc
        if not provenances:
            raise DoclingParseError(
                f"Docling chunk item {item_index} is missing page provenance."
            )
        for provenance in provenances:
            page_number = getattr(provenance, "page_no", None)
            if (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number <= 0
            ):
                raise DoclingParseError(
                    "Docling returned invalid page provenance "
                    f"{page_number!r} for chunk item {item_index}."
                )
            page_numbers.append(page_number)
    if not page_numbers:
        return None, None
    return min(page_numbers), max(page_numbers)


def _document_page_range(document: Any) -> tuple[int | None, int | None]:
    """Return the full page range when a document-level fallback is needed."""
    pages = getattr(document, "pages", None) or {}
    page_numbers: list[int] = []
    for page_number in getattr(pages, "keys", lambda: [])():
        try:
            normalized_page_number = int(page_number)
        except (TypeError, ValueError):
            continue
        if normalized_page_number > 0:
            page_numbers.append(normalized_page_number)
    if not page_numbers:
        return None, None
    return min(page_numbers), max(page_numbers)


def _conversion_error_message(result: Any) -> str:
    errors = getattr(result, "errors", None) or []
    if not errors:
        return "Docling did not return a complete conversion result."
    return "; ".join(str(error) for error in errors[:3])[:800]


def _batch_label(batch: _PdfBatch | None) -> str:
    if batch is None:
        return "document"
    return f"pages {batch.page_start}-{batch.page_end}"


def _validate_batch_provenance(
    page_start: int | None,
    page_end: int | None,
    batch: _PdfBatch | None,
) -> None:
    if batch is None or page_start is None or page_end is None:
        return
    if page_start < batch.page_start or page_end > batch.page_end:
        raise DoclingParseError(
            "Docling returned page provenance "
            f"{page_start}-{page_end} outside requested "
            f"{batch.page_start}-{batch.page_end}."
        )


def _validate_page_range(
    page_start: int | None,
    page_end: int | None,
    *,
    context: str,
    page_count: int | None = None,
) -> None:
    """Require a valid, optionally document-bounded source-page range."""

    if page_start is None or page_end is None:
        raise DoclingParseError(f"{context} is missing page provenance.")
    if (
        not isinstance(page_start, int)
        or isinstance(page_start, bool)
        or not isinstance(page_end, int)
        or isinstance(page_end, bool)
        or page_start <= 0
        or page_end <= 0
        or page_start > page_end
    ):
        raise DoclingParseError(
            f"{context} has invalid page provenance {page_start!r}-{page_end!r}."
        )
    if page_count is not None and page_end > page_count:
        raise DoclingParseError(
            f"{context} has page provenance {page_start}-{page_end} outside "
            f"the document page count of {page_count}."
        )


def _validate_parsed_segments(
    segments: list[StructuredTextSegment],
    *,
    file_name: str,
    page_count: int,
) -> None:
    """Enforce the page-aware parser contract before publishing a result."""

    if page_count <= 0:
        raise DoclingParseError(
            f"Docling could not determine a valid page count for {file_name}."
        )
    for segment_index, segment in enumerate(segments, start=1):
        _validate_page_range(
            segment.page_start,
            segment.page_end,
            context=f"Docling segment {segment_index} for {file_name}",
            page_count=page_count,
        )


def _has_incomplete_thai_section_heading(text: str) -> bool:
    """Return whether Docling omitted a number after a Thai section marker."""
    return _INCOMPLETE_THAI_SECTION_RE.search(text) is not None


def _has_bare_thai_section_heading(text: str) -> bool:
    """Return whether a section number survived but its title did not."""

    return any(
        _BARE_THAI_SECTION_RE.fullmatch(line.rstrip("\r\n")) is not None
        for line in text.splitlines(keepends=True)
    )


def _normalize_corrupted_thai_section_markers(text: str) -> str:
    """Canonicalize one observed OCR substitution in a structural marker.

    ``ทมวดที่`` is not treated as a general spelling correction. The rewrite
    applies only to that exact heading marker shape, allowing the existing
    evidence-based section parser to process the line without changing body
    prose or titles.
    """

    if not text:
        return text
    return _CORRUPTED_THAI_SECTION_MARKER_RE.sub("หมวดที่", text)


def _normalize_heading_topic(text: str) -> str:
    """Normalize a heading topic only for conservative same-page comparison."""
    return "".join(character.lower() for character in text if character.isalnum())


def _explicit_recovered_section_headings(
    recovered_ocr_text: str,
) -> list[tuple[str, str]]:
    """Extract section numbers that a second OCR engine read explicitly.

    Matches must begin a line so a body reference such as ``ตามหมวดที่ 5``
    cannot be promoted into heading evidence.
    """
    headings: list[tuple[str, str]] = []
    for match in _RECOVERED_THAI_SECTION_RE.finditer(recovered_ocr_text):
        raw_number = match.group(1).translate(_THAI_DIGIT_TRANSLATION)
        number = str(int(raw_number))
        if number == "0":
            continue
        headings.append((number, match.group("title")))
    return headings


def _matching_recovered_section_number(
    primary_heading_line: str,
    recovered_headings: list[tuple[str, str]],
) -> str | None:
    """Choose one directly observed number or reject ambiguous evidence."""
    primary_topic = _INCOMPLETE_THAI_SECTION_RE.sub("", primary_heading_line)
    normalized_primary_topic = _normalize_heading_topic(primary_topic)

    if not normalized_primary_topic:
        unique_numbers = {number for number, _ in recovered_headings}
        return next(iter(unique_numbers)) if len(unique_numbers) == 1 else None

    scored_candidates: list[tuple[float, str]] = []
    for number, recovered_topic in recovered_headings:
        normalized_recovered_topic = _normalize_heading_topic(recovered_topic)
        if not normalized_recovered_topic:
            continue
        similarity = SequenceMatcher(
            None,
            normalized_primary_topic,
            normalized_recovered_topic,
        ).ratio()
        if similarity >= 0.6:
            scored_candidates.append((similarity, number))

    if not scored_candidates:
        return None
    best_similarity = max(score for score, _ in scored_candidates)
    best_numbers = {
        number
        for score, number in scored_candidates
        if best_similarity - score <= 0.05
    }
    return next(iter(best_numbers)) if len(best_numbers) == 1 else None


def _recover_incomplete_thai_section_headings(
    primary_text: str,
    recovered_ocr_text: str,
) -> str:
    """Merge only explicitly recognized numbers into incomplete headings.

    The second OCR result is evidence, not replacement body text. No section
    number is inferred from neighboring sections or document order.
    """
    recovered_headings = _explicit_recovered_section_headings(recovered_ocr_text)
    if not recovered_headings:
        return primary_text

    recovered_titles_by_number: dict[str, list[str]] = {}
    for number, title in recovered_headings:
        formatted = _format_recovered_section_heading(number, title)
        if formatted == f"หมวดที่ {number}":
            continue
        recovered_titles_by_number.setdefault(number, []).append(title)

    recovered_lines: list[str] = []
    for line in primary_text.splitlines(keepends=True):
        match = _INCOMPLETE_THAI_SECTION_RE.search(line)
        if match is not None:
            section_number = _matching_recovered_section_number(
                line,
                recovered_headings,
            )
            if section_number is not None:
                recovered_lines.append(
                    line[: match.start()]
                    + f"หมวดที่ {section_number}"
                    + line[match.end() :]
                )
                continue

        line_body = line.rstrip("\r\n")
        line_ending = line[len(line_body) :]
        bare_match = _BARE_THAI_SECTION_RE.fullmatch(line_body)
        if bare_match is not None:
            raw_number = bare_match.group("number").translate(
                _THAI_DIGIT_TRANSLATION
            )
            section_number = str(int(raw_number))
            unique_titles = list(
                dict.fromkeys(recovered_titles_by_number.get(section_number, []))
            )
            if len(unique_titles) == 1:
                recovered_lines.append(
                    bare_match.group("prefix")
                    + _format_recovered_section_heading(
                        section_number,
                        unique_titles[0],
                    )
                    + line_ending
                )
                continue

        recovered_lines.append(line)
    return "".join(recovered_lines)


def _ocr_pdf_page_for_heading(file_bytes: bytes, page_number: int) -> str:
    """Run an independent, high-resolution OCR pass on one suspect PDF page."""
    import fitz
    from PIL import Image as PILImage

    from app.services.ocr_service import ocr_page_image

    document = fitz.open(stream=file_bytes, filetype="pdf")
    try:
        page = document.load_page(page_number - 1)
        pixmap = page.get_pixmap(dpi=300, alpha=False)
        image = PILImage.frombytes(
            "RGB",
            (pixmap.width, pixmap.height),
            pixmap.samples,
        )
        return ocr_page_image(image)
    finally:
        document.close()


def _segment_page_numbers(
    segment: StructuredTextSegment,
    batch: _PdfBatch,
) -> list[int]:
    """Return pages that can safely provide evidence for this segment."""
    if segment.page_start is None or segment.page_end is None:
        return [batch.page_start] if batch.page_count == 1 else []
    page_start = max(segment.page_start, batch.page_start)
    page_end = min(segment.page_end, batch.page_end)
    if page_start > page_end:
        return []
    return list(range(page_start, page_end + 1))


def _recover_scanned_section_headings(
    file_bytes: bytes,
    segments: list[StructuredTextSegment],
    batch: _PdfBatch,
    file_name: str,
) -> list[StructuredTextSegment]:
    """Recover incomplete headings using a second OCR engine on suspect pages."""
    if not batch.is_scanned:
        return segments

    recovered_pages: dict[int, str] = {}
    recovered_segments: list[StructuredTextSegment] = []
    for segment in segments:
        canonical_text = _normalize_corrupted_thai_section_markers(segment.text)
        canonical_segment = StructuredTextSegment(
            text=canonical_text,
            page_start=segment.page_start,
            page_end=segment.page_end,
        )
        if not (
            _has_incomplete_thai_section_heading(canonical_text)
            or _has_bare_thai_section_heading(canonical_text)
        ):
            recovered_segments.append(canonical_segment)
            continue

        page_numbers = _segment_page_numbers(canonical_segment, batch)
        page_ocr: list[str] = []
        for page_number in page_numbers:
            if page_number not in recovered_pages:
                try:
                    recovered_pages[page_number] = _ocr_pdf_page_for_heading(
                        file_bytes,
                        page_number,
                    )
                except Exception as exc:
                    logger.warning(
                        "Heading recovery OCR failed for %s page %d: %s",
                        file_name,
                        page_number,
                        exc,
                    )
                    recovered_pages[page_number] = ""
            page_ocr.append(recovered_pages[page_number])

        recovered_text = _recover_incomplete_thai_section_headings(
            canonical_text,
            "\n".join(page_ocr),
        )
        if recovered_text != segment.text:
            logger.info(
                "Recovered an explicitly recognized Thai section number in %s %s.",
                file_name,
                _batch_label(batch),
            )
        recovered_segments.append(
            StructuredTextSegment(
                text=recovered_text,
                page_start=segment.page_start,
                page_end=segment.page_end,
            )
        )
    return recovered_segments


def _primary_section_observations(
    segments: list[StructuredTextSegment],
) -> dict[int, int]:
    """Map explicit section numbers to their earliest observed source page."""

    observations: dict[int, int] = {}
    for segment in segments:
        if segment.page_start is None:
            continue
        text = _normalize_corrupted_thai_section_markers(segment.text)
        matches = list(_RECOVERED_THAI_SECTION_RE.finditer(text))
        matches.extend(_PRIMARY_TOPIC_FIRST_SECTION_RE.finditer(text))
        for match in matches:
            raw_number = (
                match.group("number")
                if "number" in match.groupdict()
                else match.group(1)
            )
            try:
                number = int(raw_number.translate(_THAI_DIGIT_TRANSLATION))
            except (TypeError, ValueError):
                continue
            if number <= 0:
                continue
            observations[number] = min(
                observations.get(number, segment.page_start),
                segment.page_start,
            )
    return observations


def _format_recovered_section_heading(number: str, title: str) -> str:
    """Format OCR-observed heading evidence without arbitrary truncation."""

    cleaned_title = " ".join((title or "").split()).strip(" \t:;,.-–—")
    if (
        not cleaned_title
        or len(cleaned_title) > 180
        or not any(character.isalpha() for character in cleaned_title)
    ):
        return f"หมวดที่ {number}"
    return f"หมวดที่ {number} {cleaned_title}"


def _recover_missing_scanned_outline_headings(
    file_bytes: bytes,
    segments: list[StructuredTextSegment],
    *,
    scanned_pages: set[int],
    file_name: str,
) -> list[StructuredTextSegment]:
    """Recover explicit headings from pages inside observed numeric gaps.

    A gap such as sections 5 then 7 is used only to choose candidate scanned
    pages. A heading is added only when the independent OCR pass explicitly
    reads the missing section number at the start of a heading line. This
    keeps recovery bounded and prevents document-order inference.
    """

    if not segments or not scanned_pages:
        return segments

    observations = _primary_section_observations(segments)
    ordered_numbers = sorted(observations)
    pages_to_expected_numbers: dict[int, set[int]] = {}
    for left_number, right_number in zip(
        ordered_numbers,
        ordered_numbers[1:],
    ):
        if right_number <= left_number + 1:
            continue
        left_page = observations[left_number]
        right_page = observations[right_number]
        if right_page <= left_page:
            continue
        missing_numbers = set(range(left_number + 1, right_number))
        for page_number in range(left_page + 1, right_page):
            if page_number in scanned_pages:
                pages_to_expected_numbers.setdefault(page_number, set()).update(
                    missing_numbers
                )

    candidate_pages = sorted(pages_to_expected_numbers)
    if len(candidate_pages) > _MAX_GAP_RECOVERY_OCR_PAGES:
        logger.warning(
            "Skipping outline-gap OCR for %s: %d candidate pages exceeds limit %d.",
            file_name,
            len(candidate_pages),
            _MAX_GAP_RECOVERY_OCR_PAGES,
        )
        return segments

    recovered_by_page: dict[int, list[str]] = {}
    for page_number in candidate_pages:
        try:
            recovered_ocr_text = _ocr_pdf_page_for_heading(
                file_bytes,
                page_number,
            )
        except Exception as exc:
            logger.warning(
                "Outline-gap OCR failed for %s page %d: %s",
                file_name,
                page_number,
                exc,
            )
            continue

        expected_numbers = pages_to_expected_numbers[page_number]
        for number, title in _explicit_recovered_section_headings(
            recovered_ocr_text
        ):
            numeric_number = int(number)
            if numeric_number not in expected_numbers:
                continue
            heading = _format_recovered_section_heading(number, title)
            recovered_by_page.setdefault(page_number, []).append(heading)

    if not recovered_by_page:
        return segments

    recovered_segments = list(segments)
    for page_number, headings in sorted(recovered_by_page.items()):
        unique_headings = list(dict.fromkeys(headings))
        inserted = False
        for index, segment in enumerate(recovered_segments):
            if (
                segment.page_start is None
                or segment.page_end is None
                or not (segment.page_start <= page_number <= segment.page_end)
            ):
                continue
            prefix = "\n".join(unique_headings)
            recovered_segments[index] = StructuredTextSegment(
                text=f"{prefix}\n{segment.text}",
                page_start=segment.page_start,
                page_end=segment.page_end,
            )
            inserted = True
            break
        if not inserted:
            insertion_index = next(
                (
                    index
                    for index, segment in enumerate(recovered_segments)
                    if segment.page_start is not None
                    and segment.page_start > page_number
                ),
                len(recovered_segments),
            )
            recovered_segments.insert(
                insertion_index,
                StructuredTextSegment(
                    text="\n".join(unique_headings),
                    page_start=page_number,
                    page_end=page_number,
                ),
            )
        logger.info(
            "Recovered %d explicit outline heading(s) in %s page %d.",
            len(unique_headings),
            file_name,
            page_number,
        )
    return recovered_segments


def _segments_from_conversion(
    result: Any,
    chunker: Any,
    file_name: str,
    batch: _PdfBatch | None,
) -> list[StructuredTextSegment]:
    document_page_start, document_page_end = _document_page_range(result.document)
    _validate_batch_provenance(document_page_start, document_page_end, batch)
    retrieval_document = retrieval_document_with_clause_boundaries(
        retrieval_document_without_furniture(result.document)
    )

    segments: list[StructuredTextSegment] = []
    for chunk in chunker.chunk(dl_doc=retrieval_document):
        text = chunker.contextualize(chunk=chunk).strip()
        if not text:
            continue
        chunk_meta = getattr(chunk, "meta", None)
        page_start, page_end = _chunk_page_range(
            getattr(chunk_meta, "doc_items", None) or []
        )
        _validate_page_range(
            page_start,
            page_end,
            context=f"Docling chunk for {file_name} {_batch_label(batch)}",
            page_count=(document_page_end if batch is None else None),
        )
        _validate_batch_provenance(page_start, page_end, batch)
        segments.append(
            StructuredTextSegment(
                text=text,
                page_start=page_start,
                page_end=page_end,
            )
        )

    # HybridChunker intentionally omits heading-only documents. Docling still
    # gives us valid Markdown in that case, which is preferable to rejecting
    # a short but meaningful page range.
    if not segments:
        export_to_markdown = getattr(retrieval_document, "export_to_markdown", None)
        fallback_markdown = export_to_markdown() if callable(export_to_markdown) else ""
        fallback_text = str(fallback_markdown or "").replace("\x00", "").strip()
        if fallback_text:
            _validate_page_range(
                document_page_start,
                document_page_end,
                context=(
                    f"Docling Markdown fallback for {file_name} "
                    f"{_batch_label(batch)}"
                ),
            )
            _validate_batch_provenance(
                document_page_start,
                document_page_end,
                batch,
            )
            segments.append(
                StructuredTextSegment(
                    text=fallback_text,
                    page_start=document_page_start,
                    page_end=document_page_end,
                )
            )
            logger.warning(
                "Docling HybridChunker returned no chunks for %s %s; "
                "using Markdown fallback.",
                file_name,
                _batch_label(batch),
            )
    return segments


def _canonical_text_from_conversion(result: Any) -> str | None:
    """Export non-contextualized Docling text for source-order OCR metrics."""
    export_to_markdown = getattr(result.document, "export_to_markdown", None)
    if not callable(export_to_markdown):
        return None
    try:
        canonical_text = export_to_markdown()
    except Exception:
        # Canonical text is an evaluation aid; retrieval segments remain the
        # ingestion contract. Keep any dependency traceback/path out of logs.
        logger.warning("Docling canonical Markdown export was unavailable.")
        return None
    if not isinstance(canonical_text, str):
        return None
    canonical_text = canonical_text.strip()
    return canonical_text or None


def parse_document(
    file_bytes: bytes,
    file_name: str,
    *,
    settings: _ParserSettings | None = None,
    include_canonical_text: bool = True,
    progress_callback: ParseProgressCallback | None = None,
) -> ParsedDocument:
    """Parse a document; direct callers retain canonical text by default."""
    from docling.datamodel.base_models import DocumentStream
    from docling.datamodel.document import ConversionStatus

    active_settings = settings or get_settings()
    is_pdf = file_name.lower().endswith(".pdf")
    pdf_batches: list[_PdfBatch | None]
    if is_pdf:
        pdf_batches = list(
            _plan_pdf_batches(file_bytes, file_name, active_settings)
        )
    else:
        pdf_batches = [None]

    # PDF preflight reads the source container directly, so its final page is
    # authoritative even when a blank page produces no chunk. Supported image
    # uploads (PNG/JPEG) are single-page documents.
    page_count = (
        max(batch.page_end for batch in pdf_batches if batch is not None)
        if is_pdf
        else 1
    )
    all_pages = tuple(range(1, page_count + 1))
    native_page_count = sum(
        batch.page_count
        for batch in pdf_batches
        if batch is not None
        and not batch.is_scanned
        and not batch.force_full_page_ocr
    )
    ocr_page_count = page_count - native_page_count
    progress_common = {
        "pages_total": page_count,
        "native_pages": native_page_count,
        "ocr_pages": ocr_page_count,
        "batches_total": len(pdf_batches),
    }
    pages_completed = 0
    _emit_parse_progress(
        progress_callback,
        "analyzing",
        pages_completed=pages_completed,
        **progress_common,
    )

    resolved_native_pages: dict[int, CanonicalPage] = {}
    if is_pdf:
        pdf_batches, resolved_native_pages = _resolve_native_pdf_batches(
            file_bytes,
            [batch for batch in pdf_batches if batch is not None],
            active_settings,
        )
        native_page_count = sum(
            batch.page_count
            for batch in pdf_batches
            if batch is not None
            and not batch.is_scanned
            and not batch.force_full_page_ocr
        )
        ocr_page_count = page_count - native_page_count
        progress_common = {
            "pages_total": page_count,
            "native_pages": native_page_count,
            "ocr_pages": ocr_page_count,
            "batches_total": len(pdf_batches),
        }

    segments: list[StructuredTextSegment] = []
    canonical_text_parts: list[str] = []
    extraction_profile: list[PageExtractionMetadata] = []
    converter: Any | None = None
    chunker: Any | None = None
    for batch_number, batch in enumerate(pdf_batches, start=1):
        batch_failed_pages = (
            tuple(range(batch.page_start, batch.page_end + 1))
            if batch is not None
            else all_pages
        )
        current_start = batch.page_start if batch is not None else 1
        current_end = batch.page_end if batch is not None else page_count
        batch_page_count = (
            batch.page_count if batch is not None else page_count
        )
        intended_native = (
            batch is not None
            and not batch.is_scanned
            and not batch.force_full_page_ocr
        )
        _emit_parse_progress(
            progress_callback,
            "extracting_native" if intended_native else "ocr",
            pages_completed=pages_completed,
            current_page_start=current_start,
            current_page_end=current_end,
            batch_number=batch_number,
            **progress_common,
        )
        if (
            batch is not None
            and not batch.is_scanned
            and not batch.force_full_page_ocr
        ):
            canonical_batch_pages = [
                resolved_native_pages[page_number]
                for page_number in range(batch.page_start, batch.page_end + 1)
                if page_number in resolved_native_pages
            ]
            if len(canonical_batch_pages) == batch.page_count:
                native_segments = [
                    segment
                    for canonical_page in canonical_batch_pages
                    for segment in _canonical_page_segments(canonical_page)
                ]
                native_profiles = tuple(
                    _profile_from_canonical_page(canonical_page)
                    for canonical_page in canonical_batch_pages
                )
            else:
                try:
                    native_segments, native_profiles = _extract_native_page_segments(
                        file_bytes,
                        batch,
                        active_settings,
                    )
                except Exception as exc:
                    native_segments, native_profiles = [], ()
                    logger.warning(
                        "Native block extraction failed for %s %s; using Docling: %s",
                        file_name,
                        _batch_label(batch),
                        exc,
                    )
            if native_segments:
                segments.extend(native_segments)
                extraction_profile.extend(native_profiles)
                if include_canonical_text:
                    canonical_text_parts.extend(
                        canonical_page.plain_text
                        for canonical_page in canonical_batch_pages
                        if canonical_page.plain_text
                    )
                    if not canonical_batch_pages:
                        canonical_text_parts.append(
                            "\n\n".join(segment.text for segment in native_segments)
                        )
                logger.info(
                    "Using canonical native blocks for %s %s (%d segments).",
                    file_name,
                    _batch_label(batch),
                    len(native_segments),
                )
                pages_completed += batch_page_count
                _emit_parse_progress(
                    progress_callback,
                    "extracting_native",
                    pages_completed=pages_completed,
                    current_page_start=current_start,
                    current_page_end=current_end,
                    batch_number=batch_number,
                    **progress_common,
                )
                continue

        if converter is None or chunker is None:
            try:
                converter, chunker = _get_parser(active_settings)
            except DoclingParseError as exc:
                raise exc.add_metadata(
                    page_count=page_count,
                    failed_pages=batch_failed_pages,
                )
            except Exception as exc:
                raise DoclingParseError(
                    "Docling parser initialization failed.",
                    page_count=page_count,
                    failed_pages=batch_failed_pages,
                ) from exc

        batch_converter = converter
        if batch is not None and batch.force_full_page_ocr:
            try:
                batch_converter = _get_forced_ocr_converter(active_settings)
            except Exception as exc:
                raise DoclingParseError(
                    "Docling full-page OCR initialization failed for "
                    f"{_batch_label(batch)}.",
                    page_count=page_count,
                    failed_pages=batch_failed_pages,
                ) from exc
        stream = DocumentStream(name=file_name, stream=BytesIO(file_bytes))
        convert_kwargs: dict[str, Any] = {
            "raises_on_error": False,
            # Docling validates this limit against the full source page count,
            # not just page_range. Preflight already rejects oversized PDFs.
            "max_num_pages": active_settings.docling_max_pages,
            "max_file_size": len(file_bytes),
        }
        if batch is not None:
            convert_kwargs["page_range"] = batch.page_range

        logger.info(
            "Docling converting %s %s (batch %d/%d, kind=%s).",
            file_name,
            _batch_label(batch),
            batch_number,
            len(pdf_batches),
            _pdf_batch_kind(batch),
        )

        # Converter/model objects are process-wide and may not be thread-safe.
        # Serializing each conversion avoids duplicate model work and CPU-memory
        # spikes while allowing another queued document between page batches.
        try:
            with _CONVERSION_LOCK:
                result = batch_converter.convert(stream, **convert_kwargs)
        except DoclingParseError as exc:
            raise exc.add_metadata(
                page_count=page_count,
                failed_pages=batch_failed_pages,
            )
        except TimeoutError as exc:
            raise DoclingParseError(
                f"Docling conversion timed out for {_batch_label(batch)}.",
                page_count=page_count,
                failed_pages=batch_failed_pages,
                failure_kind=DOCLING_FAILURE_TIMEOUT,
            ) from exc
        except Exception as exc:
            raise DoclingParseError(
                f"Docling conversion failed for {_batch_label(batch)}.",
                page_count=page_count,
                failed_pages=batch_failed_pages,
            ) from exc

        if (
            result.status is not ConversionStatus.SUCCESS
            or result.has_errors()
            or result.has_timeout_errors()
            or result.document is None
        ):
            raise DoclingParseError(
                f"Docling failed for {_batch_label(batch)}: "
                f"{_conversion_error_message(result)}",
                page_count=page_count,
                failed_pages=batch_failed_pages,
                failure_kind=(
                    DOCLING_FAILURE_TIMEOUT
                    if result.has_timeout_errors()
                    else DOCLING_FAILURE_PARSE_FAILED
                ),
            )

        if include_canonical_text:
            canonical_batch_text = _canonical_text_from_conversion(result)
            if canonical_batch_text:
                canonical_text_parts.append(canonical_batch_text)
        try:
            batch_segments = _segments_from_conversion(
                result,
                chunker,
                file_name,
                batch,
            )
            if (
                active_settings.docling_enable_heading_recovery
                and batch is not None
                and (batch.is_scanned or batch.force_full_page_ocr)
            ):
                batch_segments = _recover_scanned_section_headings(
                    file_bytes,
                    batch_segments,
                    batch,
                    file_name,
                )
        except DoclingParseError as exc:
            raise exc.add_metadata(
                page_count=page_count,
                failed_pages=batch_failed_pages,
            )
        except Exception as exc:
            raise DoclingParseError(
                f"Docling output processing failed for {_batch_label(batch)}.",
                page_count=page_count,
                failed_pages=batch_failed_pages,
            ) from exc
        if not batch_segments:
            logger.warning(
                "Docling produced no indexable text for %s %s.",
                file_name,
                _batch_label(batch),
            )
        segments.extend(batch_segments)
        method = (
            "ppocrv5_th"
            if batch is None or batch.is_scanned or batch.force_full_page_ocr
            else "docling_native_fallback"
        )
        extraction_profile.extend(
            PageExtractionMetadata(
                page_number=page_number,
                method=method,
                quality_score=None,
            )
            for page_number in batch_failed_pages
        )
        pages_completed += batch_page_count
        _emit_parse_progress(
            progress_callback,
            "ocr" if method == "ppocrv5_th" else "extracting_native",
            pages_completed=pages_completed,
            current_page_start=current_start,
            current_page_end=current_end,
            batch_number=batch_number,
            **progress_common,
        )

    if not segments:
        raise DoclingParseError(
            "Docling produced no indexable text segments.",
            page_count=page_count,
            failed_pages=all_pages,
            failure_kind=DOCLING_FAILURE_NO_INDEXABLE_TEXT,
        )

    _emit_parse_progress(
        progress_callback,
        "finalizing_extraction",
        pages_completed=pages_completed,
        **progress_common,
    )
    scanned_pages = {
        page_number
        for batch in pdf_batches
        if batch is not None and batch.is_scanned
        for page_number in range(batch.page_start, batch.page_end + 1)
    }
    try:
        if (
            active_settings.docling_enable_heading_recovery
            and scanned_pages
        ):
            segments = _recover_missing_scanned_outline_headings(
                file_bytes,
                segments,
                scanned_pages=scanned_pages,
                file_name=file_name,
            )
        _validate_parsed_segments(
            segments,
            file_name=file_name,
            page_count=page_count,
        )
    except DoclingParseError as exc:
        raise exc.add_metadata(
            page_count=page_count,
            failed_pages=all_pages,
        )
    except Exception as exc:
        raise DoclingParseError(
            "Docling final output validation failed.",
            page_count=page_count,
            failed_pages=all_pages,
        ) from exc

    text_char_count = sum(len(segment.text) for segment in segments)
    logger.info(
        "Docling %s parsed %s (%d pages) in %d batch(es) into %d segments "
        "(%d chars).",
        DOCLING_PARSER_VERSION,
        file_name,
        page_count,
        len(pdf_batches),
        len(segments),
        text_char_count,
    )
    return ParsedDocument(
        segments=segments,
        text_char_count=text_char_count,
        canonical_text="\n\n".join(canonical_text_parts) or None,
        page_count=page_count,
        failed_pages=(),
        parser_name=DOCLING_PARSER_NAME,
        parser_version=DOCLING_PARSER_VERSION,
        extraction_profile=tuple(extraction_profile),
    )


def _safe_worker_file_name(file_name: str) -> str:
    """Return a display name with no parent path or control characters."""
    basename = file_name.replace("\\", "/").rsplit("/", 1)[-1]
    basename = "".join(
        character
        for character in basename
        if character.isprintable() and character not in "\r\n\x00"
    ).strip()
    if not basename or basename in {".", ".."}:
        return "document"
    # Keep the end so a long upload name retains its extension for format
    # selection. This name is used only inside the isolated worker.
    return basename[-255:]


def _encode_worker_result(
    parsed_document: ParsedDocument,
    *,
    include_canonical_text: bool,
) -> tuple[object, ...]:
    """Encode a parser result as validated, version-independent primitives."""
    return (
        "ok",
        parsed_document.text_char_count,
        parsed_document.page_count,
        tuple(parsed_document.failed_pages),
        parsed_document.parser_name,
        parsed_document.parser_version,
        (
            parsed_document.canonical_text
            if include_canonical_text
            else None
        ),
        tuple(
            (
                segment.text,
                segment.page_start,
                segment.page_end,
                segment.structural_owner,
                segment.source_block_ids,
            )
            for segment in parsed_document.segments
        ),
        tuple(
            {
                "page_number": profile.page_number,
                "method": profile.method,
                "quality_score": profile.quality_score,
                "extraction_status": profile.extraction_status,
                "primary_extractor": profile.primary_extractor,
                "fallback_extractor": profile.fallback_extractor,
                "extractors_used": profile.extractors_used,
                "fallback_reasons": profile.fallback_reasons,
                "quality_signals": profile.quality_signals,
                "quality_metrics": profile.quality_metrics,
            }
            for profile in parsed_document.extraction_profile
        ),
    )


def _decode_worker_result(
    response: object,
    *,
    include_canonical_text: bool,
) -> ParsedDocument:
    """Validate the child response before exposing it to ingestion code."""
    if not isinstance(response, tuple) or not response:
        raise DoclingParseError(
            "Docling worker returned an invalid parse result."
        )

    response_kind = response[0]
    if response_kind == "parse_error":
        try:
            if len(response) != 7:
                raise TypeError
            (
                _,
                failure_kind,
                page_count,
                failed_pages,
                parser_name,
                parser_version,
                text_char_count,
            ) = response
            if (
                failure_kind not in _DOCLING_FAILURE_KINDS
                or not isinstance(page_count, int)
                or isinstance(page_count, bool)
                or page_count < 0
                or not isinstance(failed_pages, (list, tuple))
                or any(
                    not isinstance(page, int)
                    or isinstance(page, bool)
                    or page <= 0
                    or (page_count > 0 and page > page_count)
                    for page in failed_pages
                )
                or not isinstance(parser_name, str)
                or not parser_name
                or not isinstance(parser_version, str)
                or not parser_version
                or (
                    text_char_count is not None
                    and (
                        not isinstance(text_char_count, int)
                        or isinstance(text_char_count, bool)
                        or text_char_count < 0
                    )
                )
            ):
                raise TypeError
            parse_error = DoclingParseError(
                "Docling could not produce a complete page-aware parse.",
                page_count=page_count,
                failed_pages=failed_pages,
                parser_name=parser_name,
                parser_version=parser_version,
                failure_kind=failure_kind,
                text_char_count=text_char_count,
            )
        except (TypeError, ValueError):
            raise DoclingParseError(
                "Docling worker returned an invalid parse result."
            ) from None
        raise parse_error
    if response_kind != "ok" or len(response) not in {8, 9}:
        raise DoclingParseError(
            "Docling worker failed before completing the document parse."
        )

    try:
        if len(response) == 9:
            (
                _,
                text_char_count,
                page_count,
                failed_pages,
                parser_name,
                parser_version,
                canonical_text,
                segment_rows,
                extraction_rows,
            ) = response
        else:
            (
                _,
                text_char_count,
                page_count,
                failed_pages,
                parser_name,
                parser_version,
                canonical_text,
                segment_rows,
            ) = response
            extraction_rows = ()
        if (
            not isinstance(text_char_count, int)
            or isinstance(text_char_count, bool)
            or text_char_count < 0
            or not isinstance(page_count, int)
            or isinstance(page_count, bool)
            or page_count <= 0
            or not isinstance(failed_pages, (list, tuple))
            or any(
                not isinstance(page, int)
                or isinstance(page, bool)
                or page <= 0
                or page > page_count
                for page in failed_pages
            )
            or not isinstance(parser_name, str)
            or not parser_name
            or not isinstance(parser_version, str)
            or not parser_version
            or not isinstance(extraction_rows, (list, tuple))
            or (canonical_text is not None and not isinstance(canonical_text, str))
            or not isinstance(segment_rows, (list, tuple))
        ):
            raise TypeError
        segments: list[StructuredTextSegment] = []
        extraction_profile: list[PageExtractionMetadata] = []
        for row in extraction_rows:
            if isinstance(row, dict):
                extraction_page = row.get("page_number")
                extraction_method = row.get("method")
                quality_score = row.get("quality_score")
                extraction_status = row.get("extraction_status")
                primary_extractor = row.get("primary_extractor", "pymupdf")
                fallback_extractor = row.get("fallback_extractor")
                extractors_used = row.get("extractors_used") or ()
                fallback_reasons = row.get("fallback_reasons") or ()
                quality_signals = row.get("quality_signals") or ()
                quality_metrics = row.get("quality_metrics") or {}
            elif isinstance(row, (list, tuple)) and len(row) == 3:
                extraction_page, extraction_method, quality_score = row
                extraction_status = None
                primary_extractor = "pymupdf"
                fallback_extractor = None
                extractors_used = ()
                fallback_reasons = ()
                quality_signals = ()
                quality_metrics = {}
            else:
                raise TypeError
            if (
                not isinstance(extraction_page, int)
                or isinstance(extraction_page, bool)
                or not isinstance(extraction_method, str)
                or (
                    quality_score is not None
                    and not isinstance(quality_score, (int, float))
                )
                or (extraction_status is not None and not isinstance(extraction_status, str))
                or not isinstance(primary_extractor, str)
                or (fallback_extractor is not None and not isinstance(fallback_extractor, str))
                or not isinstance(extractors_used, (list, tuple))
                or not isinstance(fallback_reasons, (list, tuple))
                or not isinstance(quality_signals, (list, tuple))
                or not isinstance(quality_metrics, dict)
            ):
                raise TypeError
            extraction_profile.append(
                PageExtractionMetadata(
                    page_number=extraction_page,
                    method=extraction_method,
                    quality_score=(
                        float(quality_score) if quality_score is not None else None
                    ),
                    extraction_status=extraction_status,
                    primary_extractor=primary_extractor,
                    fallback_extractor=fallback_extractor,
                    extractors_used=tuple(extractors_used),
                    fallback_reasons=tuple(fallback_reasons),
                    quality_signals=tuple(quality_signals),
                    quality_metrics=dict(quality_metrics),
                )
            )
        for row in segment_rows:
            if not isinstance(row, (list, tuple)) or len(row) not in {3, 5}:
                raise TypeError
            if len(row) == 5:
                (
                    text,
                    page_start,
                    page_end,
                    structural_owner,
                    source_block_ids,
                ) = row
            else:
                text, page_start, page_end = row
                structural_owner = None
                source_block_ids = ()
            if not isinstance(text, str):
                raise TypeError
            if structural_owner is not None and not isinstance(structural_owner, str):
                raise TypeError
            if not isinstance(source_block_ids, (list, tuple)) or any(
                not isinstance(source_id, str) for source_id in source_block_ids
            ):
                raise TypeError
            segments.append(
                StructuredTextSegment(
                    text=text,
                    page_start=page_start,
                    page_end=page_end,
                    structural_owner=structural_owner,
                    source_block_ids=tuple(source_block_ids),
                )
            )
        return ParsedDocument(
            segments=segments,
            text_char_count=text_char_count,
            canonical_text=(canonical_text if include_canonical_text else None),
            page_count=page_count,
            failed_pages=tuple(failed_pages),
            parser_name=parser_name,
            parser_version=parser_version,
            extraction_profile=tuple(extraction_profile),
        )
    except (DoclingParseError, TypeError, ValueError):
        # Do not forward child exception text: Docling and its native
        # dependencies may include local paths or tracebacks in errors.
        raise DoclingParseError(
            "Docling worker returned an invalid parse result."
        ) from None


def _docling_worker_entrypoint(
    file_bytes: bytes,
    file_name: str,
    parser_config: _DoclingParserConfig,
    include_canonical_text: bool,
    send_connection: Any,
) -> None:
    """Windows-spawn-safe OCR target; keep this function at module scope."""
    for variable_name in _WORKER_SECRET_ENVIRONMENT_VARIABLES:
        os.environ.pop(variable_name, None)
    try:
        try:
            def report_progress(payload: dict[str, Any]) -> None:
                try:
                    send_connection.send(("progress", payload))
                except (BrokenPipeError, EOFError, OSError, ValueError):
                    pass

            parsed_document = parse_document(
                file_bytes,
                file_name,
                settings=parser_config,
                include_canonical_text=include_canonical_text,
                progress_callback=report_progress,
            )
            if (
                parsed_document.text_char_count
                > parser_config.document_max_extracted_chars
                or (
                    include_canonical_text
                    and len(parsed_document.canonical_text or "")
                    > parser_config.document_max_extracted_chars
                )
            ):
                raise DoclingParseError(
                    "Extracted document text exceeds the configured safety limit.",
                    page_count=parsed_document.page_count,
                    failed_pages=(),
                    parser_name=parsed_document.parser_name,
                    parser_version=parsed_document.parser_version,
                    failure_kind=DOCLING_FAILURE_EXTRACTED_TEXT_TOO_LARGE,
                    text_char_count=parsed_document.text_char_count,
                )
            response = _encode_worker_result(
                parsed_document,
                include_canonical_text=include_canonical_text,
            )
        except DoclingParseError as exc:
            response = (
                "parse_error",
                exc.failure_kind,
                exc.page_count,
                tuple(exc.failed_pages),
                exc.parser_name,
                exc.parser_version,
                exc.text_char_count,
            )
        except BaseException:
            # The parent receives a stable public error, never a native
            # traceback, local model path, or source-file path.
            response = ("worker_error",)
        try:
            send_connection.send(response)
        except (BrokenPipeError, EOFError, OSError, ValueError):
            # The request was cancelled or timed out and the parent has
            # already closed its side of the pipe.
            pass
    finally:
        try:
            send_connection.close()
        except (OSError, ValueError):
            pass


def _get_spawn_context() -> Any:
    """Return the explicit spawn context used on every operating system."""
    return multiprocessing.get_context("spawn")


class _DoclingWorkerTimedOut(Exception):
    """Internal signal used to run deterministic process cleanup."""


def _process_is_alive(process: Any) -> bool:
    try:
        return bool(process.is_alive())
    except (AssertionError, ValueError):
        return False


def _terminate_and_join_process(process: Any) -> None:
    """Stop a worker deterministically, escalating from terminate to kill."""
    if _process_is_alive(process):
        try:
            process.terminate()
        except (OSError, ValueError):
            pass
        try:
            process.join(timeout=_WORKER_TERMINATE_GRACE_SECONDS)
        except (AssertionError, OSError, ValueError):
            pass

    if _process_is_alive(process):
        kill = getattr(process, "kill", None)
        if callable(kill):
            try:
                kill()
            except (OSError, ValueError):
                pass
        try:
            process.join(timeout=_WORKER_TERMINATE_GRACE_SECONDS)
        except (AssertionError, OSError, ValueError):
            pass
    else:
        try:
            process.join(timeout=0)
        except (AssertionError, OSError, ValueError):
            pass


def _close_process_handle(process: Any) -> None:
    close = getattr(process, "close", None)
    if callable(close) and not _process_is_alive(process):
        try:
            close()
        except (OSError, ValueError):
            pass


def _receive_worker_response(receive_connection: Any) -> object:
    """Block outside the event loop until the child finishes one IPC message."""
    try:
        return receive_connection.recv()
    except (EOFError, OSError):
        return ("worker_error",)


async def _await_task_ignoring_cancellation(task: asyncio.Task[Any]) -> Any:
    """Finish resource cleanup even if a caller repeats cancellation."""
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


async def _cleanup_process_async(process: Any) -> None:
    cleanup_task = asyncio.create_task(
        asyncio.to_thread(_terminate_and_join_process, process)
    )
    await _await_task_ignoring_cancellation(cleanup_task)


async def _settle_receive_task(task: asyncio.Task[object]) -> None:
    try:
        await _await_task_ignoring_cancellation(task)
    except Exception:
        pass


async def _wait_for_worker_response(
    process: Any,
    receive_task: asyncio.Task[object],
    deadline: float,
) -> object:
    response: object | None = None
    while True:
        if response is None and receive_task.done():
            response = receive_task.result()
            if (
                isinstance(response, tuple)
                and len(response) == 2
                and response[0] == "progress"
            ):
                return response

        if not _process_is_alive(process):
            try:
                process.join(timeout=0)
            except (AssertionError, OSError, ValueError):
                pass
            if response is None:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise _DoclingWorkerTimedOut
                try:
                    response = await asyncio.wait_for(
                        asyncio.shield(receive_task),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    raise _DoclingWorkerTimedOut from None
            return response if response is not None else ("worker_error",)

        remaining = deadline - monotonic()
        if remaining <= 0:
            raise _DoclingWorkerTimedOut
        await asyncio.sleep(min(_WORKER_POLL_INTERVAL_SECONDS, remaining))


async def _parse_document_in_subprocess(
    file_bytes: bytes,
    file_name: str,
    settings: Settings,
    *,
    include_canonical_text: bool,
    progress_callback: ParseProgressCallback | None = None,
) -> ParsedDocument:
    try:
        context = _get_spawn_context()
        receive_connection, send_connection = context.Pipe(duplex=False)
    except Exception:
        raise DoclingParseError(
            "Docling worker could not be initialized."
        ) from None

    process: Any | None = None
    started = False
    receive_task: asyncio.Task[object] | None = None
    deadline = monotonic() + settings.docling_job_timeout_seconds
    try:
        try:
            process = context.Process(
                target=_docling_worker_entrypoint,
                args=(
                    file_bytes,
                    _safe_worker_file_name(file_name),
                    _DoclingParserConfig.from_settings(settings),
                    include_canonical_text,
                    send_connection,
                ),
                name="sundae-docling",
                daemon=True,
            )
            start_task = asyncio.create_task(asyncio.to_thread(process.start))
            try:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError
                await asyncio.wait_for(
                    asyncio.shield(start_task),
                    timeout=remaining,
                )
            except asyncio.CancelledError:
                try:
                    await _await_task_ignoring_cancellation(start_task)
                    started = True
                except Exception:
                    pass
                if started:
                    await _cleanup_process_async(process)
                raise
            except asyncio.TimeoutError:
                try:
                    await _await_task_ignoring_cancellation(start_task)
                    started = True
                except Exception:
                    pass
                if started:
                    await _cleanup_process_async(process)
                raise _DoclingWorkerTimedOut from None
            started = True
        except asyncio.CancelledError:
            raise
        except _DoclingWorkerTimedOut:
            raise DoclingParseError(
                "Docling parsing exceeded the configured whole-job timeout.",
                failure_kind=DOCLING_FAILURE_TIMEOUT,
            ) from None
        except Exception:
            if process is not None and _process_is_alive(process):
                await _cleanup_process_async(process)
            raise DoclingParseError(
                "Docling worker could not be started."
            ) from None
        finally:
            # Only the spawned worker owns this endpoint after ``start``.
            try:
                send_connection.close()
            except (OSError, ValueError):
                pass

        if process is None:  # pragma: no cover - guarded by startup branch
            raise DoclingParseError("Docling worker could not be started.")
        try:
            while True:
                receive_task = asyncio.create_task(
                    asyncio.to_thread(_receive_worker_response, receive_connection)
                )
                response = await _wait_for_worker_response(
                    process,
                    receive_task,
                    deadline,
                )
                if (
                    isinstance(response, tuple)
                    and len(response) == 2
                    and response[0] == "progress"
                    and isinstance(response[1], dict)
                ):
                    if progress_callback is not None:
                        try:
                            callback_result = progress_callback(response[1])
                            if asyncio.iscoroutine(callback_result):
                                await callback_result
                        except Exception as exc:
                            logger.debug(
                                "Parent parser progress callback failed: %s", exc
                            )
                    receive_task = None
                    continue
                break
        except asyncio.CancelledError:
            await _cleanup_process_async(process)
            if receive_task is not None:
                await _settle_receive_task(receive_task)
            raise
        except _DoclingWorkerTimedOut:
            await _cleanup_process_async(process)
            if receive_task is not None:
                await _settle_receive_task(receive_task)
            raise DoclingParseError(
                "Docling parsing exceeded the configured whole-job timeout.",
                failure_kind=DOCLING_FAILURE_TIMEOUT,
            ) from None
        except Exception:
            await _cleanup_process_async(process)
            if receive_task is not None:
                await _settle_receive_task(receive_task)
            raise DoclingParseError(
                "Docling worker failed before completing the document parse."
            ) from None
        return _decode_worker_result(
            response,
            include_canonical_text=include_canonical_text,
        )
    finally:
        try:
            receive_connection.close()
        except (OSError, ValueError):
            pass
        if process is not None and started and _process_is_alive(process):
            await _cleanup_process_async(process)
        if receive_task is not None and not receive_task.done():
            await _settle_receive_task(receive_task)
        if process is not None:
            _close_process_handle(process)


async def parse_document_async(
    file_bytes: bytes,
    file_name: str,
    *,
    settings: Settings | None = None,
    include_canonical_text: bool = False,
    progress_callback: ParseProgressCallback | None = None,
) -> ParsedDocument:
    """Run isolated Docling without transporting canonical text by default."""
    active_settings = settings or get_settings()
    if not active_settings.docling_process_isolation:
        # Explicit dev/test escape hatch. A thread cannot stop native OCR after
        # cancellation, so production deployments should keep isolation on.
        event_loop = asyncio.get_running_loop()

        def report_progress(payload: dict[str, Any]) -> None:
            if progress_callback is None:
                return
            result = progress_callback(payload)
            if asyncio.iscoroutine(result):
                asyncio.run_coroutine_threadsafe(result, event_loop)

        return await asyncio.to_thread(
            parse_document,
            file_bytes,
            file_name,
            settings=active_settings,
            include_canonical_text=include_canonical_text,
            progress_callback=report_progress,
        )
    return await _parse_document_in_subprocess(
        file_bytes,
        file_name,
        active_settings,
        include_canonical_text=include_canonical_text,
        progress_callback=progress_callback,
    )


def reset_docling_parser_cache() -> None:
    """Clear singleton state for isolated tests."""
    with _CACHE_LOCK:
        _PARSER_CACHE.clear()
