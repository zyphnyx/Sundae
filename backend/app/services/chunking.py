"""
Parent-Child Chunking Service

Implements the Small-to-Big chunking strategy:
  1. Split document text into large **Parent Chunks** (context for LLM).
  2. For each parent, split into small **Child Chunks** (for vector search).
  3. Return structured data ready for database insertion.

Production OCR enters through ``StructuredTextSegment`` so page provenance is
explicit. Sentinel parsing remains only for legacy plain-text callers.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from app.utils.thai_text_splitter import ThaiTextSplitter
from app.services.chunk_quality import ChunkQualityClass, classify_chunk_text
from app.utils.text_normalization import (
    identifier_keys_share_record,
    leading_identifier_key,
    normalize_extracted_text,
    split_identifier_sections,
)

# Matches page sentinels injected by extract_text_from_pdf
_PAGE_SENTINEL_RE = re.compile(r"<<<PAGE:(\d+)>>>")
_ATOMIC_TABLE_BLOCK_RE = re.compile(
    r"^\s*\[Table (?:header|row|column)\s+[^\]]+\][\s\S]*"
    r"\[/Table (?:header|row|column)\s+[^\]]+\]\s*$",
    re.IGNORECASE,
)


def _extract_pages_from_text(text: str) -> Tuple[Optional[int], Optional[int]]:
    """Find the lowest and highest page numbers cited by sentinels in *text*.

    Returns:
        (page_start, page_end) — both None if no sentinels found.
    """
    found = [int(m) for m in _PAGE_SENTINEL_RE.findall(text)]
    if not found:
        return None, None
    return min(found), max(found)


def _strip_sentinels(text: str) -> str:
    """Remove page sentinel lines from chunk text before storage."""
    cleaned = re.sub(r"\n?<<<PAGE:\d+>>>\n?", "\n", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


@dataclass
class ChildChunk:
    """A small chunk used for high-precision vector similarity search."""

    id: str
    parent_id: str
    text: str
    chunk_index: int
    page_start: Optional[int] = None
    page_end: Optional[int] = None


@dataclass
class ParentChunk:
    """A large chunk providing full context to the LLM."""

    id: str
    document_id: str
    text: str
    chunk_index: int
    children: List[ChildChunk] = field(default_factory=list)
    page_start: Optional[int] = None
    page_end: Optional[int] = None


@dataclass(frozen=True)
class StructuredTextSegment:
    """Parser-produced text with source pages (required by production OCR)."""

    text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    structural_owner: Optional[str] = None
    source_block_ids: tuple[str, ...] = ()


def create_parent_child_chunks_from_segments(
    segments: List[StructuredTextSegment],
    document_id: str,
    *,
    parent_chunk_size: int = 1500,
) -> List[ParentChunk]:
    """Adapt structured parser segments to Sundae's parent-child schema.

    Each segment becomes one retrieval child. Contiguous children are grouped
    into parent contexts without flattening tables, headings, or provenance.
    """
    candidates: List[StructuredTextSegment] = []
    for segment in segments:
        if not segment.text or not segment.text.strip():
            continue
        # Docling can place adjacent course/catalogue records in one hybrid
        # segment. Split those records before creating retrieval children and
        # canonicalize layout-spaced identifiers at the same boundary.
        sections = (
            [segment.text]
            if _ATOMIC_TABLE_BLOCK_RE.fullmatch(segment.text)
            else split_identifier_sections(segment.text)
        )
        for section in sections:
            candidates.append(
                StructuredTextSegment(
                    text=section,
                    page_start=segment.page_start,
                    page_end=segment.page_end,
                    structural_owner=segment.structural_owner,
                    source_block_ids=segment.source_block_ids,
                )
            )
    valid_segments: List[StructuredTextSegment] = []
    pending_metadata: StructuredTextSegment | None = None
    for index, segment in enumerate(candidates):
        previous_same_page = bool(
            valid_segments
            and valid_segments[-1].page_start == segment.page_start
            and valid_segments[-1].page_end == segment.page_end
        )
        next_segment = candidates[index + 1] if index + 1 < len(candidates) else None
        next_same_page = bool(
            next_segment is not None
            and next_segment.page_start == segment.page_start
            and next_segment.page_end == segment.page_end
        )
        previous_same_owner = bool(
            previous_same_page
            and (
                segment.structural_owner is None
                or valid_segments[-1].structural_owner == segment.structural_owner
            )
        )
        next_same_owner = bool(
            next_same_page
            and (
                segment.structural_owner is None
                or next_segment.structural_owner == segment.structural_owner
            )
        )
        decision = classify_chunk_text(
            segment.text,
            has_structural_owner=segment.structural_owner is not None,
            has_adjacent_context=previous_same_page or next_same_page,
        )
        if decision.classification in {
            ChunkQualityClass.NOISE,
            ChunkQualityClass.INVALID,
        }:
            continue
        if decision.classification in {
            ChunkQualityClass.MERGEABLE_FRAGMENT,
            ChunkQualityClass.STRUCTURAL_METADATA,
        }:
            if next_same_owner:
                pending_metadata = segment
                continue
            if previous_same_owner:
                previous = valid_segments[-1]
                valid_segments[-1] = StructuredTextSegment(
                    text=f"{previous.text.strip()}\n{segment.text.strip()}",
                    page_start=previous.page_start,
                    page_end=previous.page_end,
                    structural_owner=(
                        previous.structural_owner or segment.structural_owner
                    ),
                    source_block_ids=tuple(
                        dict.fromkeys(
                            (*previous.source_block_ids, *segment.source_block_ids)
                        )
                    ),
                )
                continue
        if pending_metadata is not None:
            if (
                pending_metadata.page_start == segment.page_start
                and pending_metadata.page_end == segment.page_end
                and (
                    pending_metadata.structural_owner is None
                    or pending_metadata.structural_owner
                    == segment.structural_owner
                )
            ):
                segment = StructuredTextSegment(
                    text=f"{pending_metadata.text.strip()}\n{segment.text.strip()}",
                    page_start=segment.page_start,
                    page_end=segment.page_end,
                    structural_owner=(
                        pending_metadata.structural_owner
                        or segment.structural_owner
                    ),
                    source_block_ids=tuple(
                        dict.fromkeys(
                            (
                                *pending_metadata.source_block_ids,
                                *segment.source_block_ids,
                            )
                        )
                    ),
                )
            pending_metadata = None
        valid_segments.append(segment)
    if not valid_segments:
        return []

    parent_chunks: List[ParentChunk] = []
    current_segments: List[StructuredTextSegment] = []
    current_size = 0
    current_identifier_key: str | None = None
    active_table_header: tuple[str, StructuredTextSegment] | None = None
    _table_header_re = re.compile(
        r"^\s*\[Table header\s+(?P<table_id>[^\]]+)\][\s\S]*?\[/Table header\s+(?P=table_id)\]\s*$",
        re.IGNORECASE,
    )
    _table_row_re = re.compile(
        r"^\s*\[Table row\s+(?P<table_id>[^\]]+?)\.r\d+\]",
        re.IGNORECASE,
    )

    def flush_parent() -> None:
        nonlocal current_segments, current_size, current_identifier_key
        if not current_segments:
            return

        parent_id = str(uuid.uuid4())
        parent_text = "\n\n".join(
            segment.text.strip() for segment in current_segments
        )
        page_starts = [
            segment.page_start
            for segment in current_segments
            if segment.page_start is not None
        ]
        page_ends = [
            segment.page_end
            for segment in current_segments
            if segment.page_end is not None
        ]
        if active_table_header is not None:
            first_row_match = _table_row_re.match(current_segments[0].text.strip())
            if (
                first_row_match is not None
                and first_row_match.group("table_id").strip().casefold() == active_table_header[0].casefold()
                and f"[table header {active_table_header[0]}]" not in parent_text.casefold()
            ):
                parent_text = f"{active_table_header[1].text.strip()}\n\n{parent_text}"
                if active_table_header[1].page_start is not None:
                    page_starts.append(active_table_header[1].page_start)
                if active_table_header[1].page_end is not None:
                    page_ends.append(active_table_header[1].page_end)
        children = [
            ChildChunk(
                id=str(uuid.uuid4()),
                parent_id=parent_id,
                text=segment.text.strip(),
                chunk_index=index,
                page_start=segment.page_start,
                page_end=segment.page_end,
            )
            for index, segment in enumerate(current_segments)
        ]
        parent_chunks.append(
            ParentChunk(
                id=parent_id,
                document_id=document_id,
                text=parent_text,
                chunk_index=len(parent_chunks),
                children=children,
                page_start=min(page_starts) if page_starts else None,
                page_end=max(page_ends) if page_ends else None,
            )
        )
        current_segments = []
        current_size = 0
        current_identifier_key = None

    for segment in valid_segments:
        stripped_segment = segment.text.strip()
        header_match = _table_header_re.match(stripped_segment)
        row_match = _table_row_re.match(stripped_segment)

        if header_match is not None:
            new_table_id = header_match.group("table_id").strip()
            if (
                active_table_header is not None
                and new_table_id.casefold() != active_table_header[0].casefold()
                and current_segments
            ):
                flush_parent()
            active_table_header = (new_table_id, segment)
        elif row_match is not None:
            if (
                active_table_header is not None
                and row_match.group("table_id").strip().casefold() != active_table_header[0].casefold()
            ):
                if current_segments:
                    flush_parent()
                active_table_header = None
        else:
            if current_segments and any(_table_row_re.match(s.text.strip()) for s in current_segments):
                flush_parent()
                active_table_header = None

        segment_size = len(stripped_segment)
        segment_identifier_key = leading_identifier_key(segment.text)
        starts_new_record = (
            bool(current_segments)
            and segment_identifier_key is not None
            and not identifier_keys_share_record(
                segment_identifier_key,
                current_identifier_key,
            )
        )
        if current_segments and (
            starts_new_record
            or current_size + segment_size > parent_chunk_size
        ):
            carried_header: StructuredTextSegment | None = None
            if (
                row_match is not None
                and active_table_header is not None
                and row_match.group("table_id").strip().casefold() == active_table_header[0].casefold()
                and len(current_segments) >= 2
                and current_segments[-1].text.strip() == active_table_header[1].text.strip()
            ):
                carried_header = current_segments.pop()
                current_size -= len(carried_header.text.strip())
            flush_parent()
            if carried_header is not None:
                current_segments.append(carried_header)
                current_size += len(carried_header.text.strip())
                current_identifier_key = leading_identifier_key(carried_header.text)

        if not current_segments:
            current_identifier_key = segment_identifier_key
        elif (
            current_identifier_key is None
            and segment_identifier_key is not None
        ):
            current_identifier_key = segment_identifier_key
        current_segments.append(segment)
        current_size += segment_size

    flush_parent()
    return parent_chunks


def create_parent_child_chunks(
    text: str,
    document_id: str,
    *,
    parent_chunk_size: int = 1500,
    parent_chunk_overlap: int = 200,
    child_chunk_size: int = 400,
    child_chunk_overlap: int = 50,
) -> List[ParentChunk]:
    """Split *text* into a Parent-Child chunk hierarchy.

    Page sentinels in the text are used to compute ``page_start`` /
    ``page_end`` for each chunk, then stripped from the stored text.

    Args:
        text:                 Full document text (may contain page sentinels).
        document_id:          ID of the source document.
        parent_chunk_size:    Target size for parent chunks.
        parent_chunk_overlap: Overlap between parent chunks.
        child_chunk_size:     Target size for child chunks.
        child_chunk_overlap:  Overlap between child chunks.

    Returns:
        A list of ``ParentChunk`` objects, each containing its ``ChildChunk``
        children.
    """
    parent_splitter = ThaiTextSplitter.create_parent_splitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=parent_chunk_overlap,
    )
    child_splitter = ThaiTextSplitter.create_child_splitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap,
    )

    # Normalize conservative extraction artifacts before splitting so the
    # chunker never treats a detached Thai vowel/mark as a word boundary.
    normalized_text = normalize_extracted_text(text)
    parent_texts = parent_splitter.split_text(normalized_text)
    parent_chunks: List[ParentChunk] = []

    for p_idx, parent_text in enumerate(parent_texts):
        parent_id = str(uuid.uuid4())

        # Extract page range from sentinels BEFORE stripping
        p_start, p_end = _extract_pages_from_text(parent_text)
        clean_parent_text = normalize_extracted_text(
            _strip_sentinels(parent_text)
        )

        # Split each parent into child chunks (use raw text with sentinels
        # so children inherit page context)
        child_texts = child_splitter.split_text(parent_text)
        children = []
        for c_idx, child_text in enumerate(child_texts):
            c_start, c_end = _extract_pages_from_text(child_text)
            clean_child_text = normalize_extracted_text(
                _strip_sentinels(child_text)
            )
            children.append(
                ChildChunk(
                    id=str(uuid.uuid4()),
                    parent_id=parent_id,
                    text=clean_child_text,
                    chunk_index=c_idx,
                    page_start=c_start,
                    page_end=c_end,
                )
            )

        parent_chunks.append(
            ParentChunk(
                id=parent_id,
                document_id=document_id,
                text=clean_parent_text,
                chunk_index=p_idx,
                children=children,
                page_start=p_start,
                page_end=p_end,
            )
        )

    return parent_chunks
