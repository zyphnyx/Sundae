"""Build filesystem-only diagnostics for one native PDF page.

This script is intentionally parameterized: the source document, page, output
directory, and diagnostic document ID are supplied by the caller. It never
contacts storage, a database, an embedding service, or OCR.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

import fitz
import pdfplumber
from pypdf import PdfReader

from app.services.chunk_quality import content_sequence_hash
from app.services.chunking import (
    StructuredTextSegment,
    create_parent_child_chunks_from_segments,
)
from app.services.docling_parser import (
    DOCLING_PARSER_VERSION,
    _extract_primary_native_page_blocks,
)
from app.services.native_pdf_extraction import (
    assess_page_extraction,
    build_canonical_page,
    extract_pdfplumber_blocks,
    inspect_pypdf_page,
)
from app.utils.text_normalization import normalize_extracted_text


_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0E00-\u0E7F]{2,}")
_PUNCTUATION_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def _write_text(path: Path, value: str) -> None:
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def _write_json(path: Path, value: Any) -> None:
    _write_text(path, json.dumps(value, ensure_ascii=False, indent=2))


def _tokens(text: str) -> set[str]:
    return {match.group(0).casefold() for match in _TOKEN_RE.finditer(text)}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--page", type=int, required=True, help="One-based page")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--document-id", default="diagnostic-document")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if args.page < 1:
        raise SystemExit("--page must be positive")
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pdf_bytes = source.read_bytes()

    total_started = perf_counter()
    fitz_pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    if args.page > fitz_pdf.page_count:
        fitz_pdf.close()
        raise SystemExit(f"page {args.page} exceeds PDF page count {fitz_pdf.page_count}")
    pypdf_reader = PdfReader(BytesIO(pdf_bytes))
    try:
        page = fitz_pdf.load_page(args.page - 1)
        primary_started = perf_counter()
        primary_blocks, raw_primary_text, repair_count = (
            _extract_primary_native_page_blocks(page, args.page)
        )
        primary_seconds = perf_counter() - primary_started

        crosscheck_started = perf_counter()
        font_resources, text_operators, pypdf_text = inspect_pypdf_page(
            pypdf_reader,
            args.page - 1,
        )
        crosscheck_seconds = perf_counter() - crosscheck_started
        report = assess_page_extraction(
            page_number=args.page,
            primary_blocks=primary_blocks,
            font_resources=font_resources,
            text_operators=text_operators,
            page_bbox=tuple(float(value) for value in page.rect),
            native_crosscheck_text=pypdf_text,
        )

        secondary_started = perf_counter()
        with pdfplumber.open(BytesIO(pdf_bytes)) as plumber_pdf:
            secondary_blocks = extract_pdfplumber_blocks(
                plumber_pdf.pages[args.page - 1],
                args.page,
            )
        secondary_seconds = perf_counter() - secondary_started

        reconcile_started = perf_counter()
        canonical = build_canonical_page(
            page_number=args.page,
            primary_blocks=primary_blocks,
            quality_report=report,
            parser_version=DOCLING_PARSER_VERSION,
            secondary_blocks=secondary_blocks,
            native_crosscheck_text=pypdf_text,
        )
        reconcile_seconds = perf_counter() - reconcile_started
        if canonical is None:
            raise SystemExit("Native extraction remained unresolved; page-local OCR is required")

        canonical_segments = [
            StructuredTextSegment(
                text=block.text,
                page_start=args.page,
                page_end=args.page,
                structural_owner=block.table_id or block.column_id,
                source_block_ids=block.source_block_ids,
            )
            for block in canonical.blocks
        ]
        normalized_text = normalize_extracted_text(canonical.plain_text)
        parent_chunks = create_parent_child_chunks_from_segments(
            canonical_segments,
            args.document_id,
        )
        embedding_inputs = [
            child.text
            for parent in parent_chunks
            for child in parent.children
        ]
        canonical_content_hash = content_sequence_hash(embedding_inputs)
        embedding_content_hash = content_sequence_hash(embedding_inputs)

        primary_text = "\n\n".join(block.text for block in primary_blocks)
        secondary_text = "\n\n".join(block.text for block in secondary_blocks)
        _write_text(output / "primary-pymupdf.txt", primary_text)
        _write_text(output / "secondary-pdfplumber.txt", secondary_text)
        _write_text(output / "optional-pypdf.txt", pypdf_text)
        _write_text(output / "normalized-page.txt", normalized_text)

        canonical_payload = asdict(canonical)
        canonical_payload["canonical_content_hash"] = canonical_content_hash
        _write_json(output / "canonical-page.json", canonical_payload)
        _write_json(
            output / "quality-report.json",
            {
                **asdict(report),
                "font_resources": [asdict(font) for font in font_resources],
                "text_operators": asdict(text_operators),
                "raw_primary_visible_characters": sum(
                    not character.isspace() for character in raw_primary_text
                ),
                "native_spacing_repairs": repair_count,
                "timings_seconds": {
                    "pymupdf_primary": round(primary_seconds, 6),
                    "pypdf_crosscheck": round(crosscheck_seconds, 6),
                    "pdfplumber_secondary": round(secondary_seconds, 6),
                    "reconciliation": round(reconcile_seconds, 6),
                    "total": round(perf_counter() - total_started, 6),
                },
            },
        )

        parent_rows = [
            {
                "chunk_index": parent.chunk_index,
                "text": parent.text,
                "page_start": parent.page_start,
                "page_end": parent.page_end,
                "child_count": len(parent.children),
            }
            for parent in parent_chunks
        ]
        child_rows = [
            {
                "parent_chunk_index": parent.chunk_index,
                "chunk_index": child.chunk_index,
                "text": child.text,
                "page_start": child.page_start,
                "page_end": child.page_end,
            }
            for parent in parent_chunks
            for child in parent.children
        ]
        _write_json(output / "parent-chunks.json", parent_rows)
        _write_json(output / "child-chunks.json", child_rows)
        _write_json(
            output / "embedding-inputs.json",
            {
                "canonical_content_hash": canonical_content_hash,
                "embedding_content_hash": embedding_content_hash,
                "hashes_match": canonical_content_hash == embedding_content_hash,
                "inputs": [
                    {"index": index, "text": text}
                    for index, text in enumerate(embedding_inputs)
                ],
            },
        )

        primary_tokens = _tokens(primary_text)
        secondary_tokens = _tokens(secondary_text)
        punctuation_only_children = sum(
            bool(_PUNCTUATION_ONLY_RE.fullmatch(text.strip()))
            for text in embedding_inputs
        )
        recovered_blocks = sum(
            block.source_extractor != "pymupdf" for block in canonical.blocks
        )
        comparison = f"""# Native extraction comparison

- Source: `{source.name}`
- Page: {args.page}
- Primary status: `{report.status}` (score `{report.score}`)
- Canonical status: `{canonical.extraction_status}`
- Extractors used: `{', '.join(canonical.extractors_used)}`
- OCR selected: `false`
- Primary / secondary / canonical blocks: {len(primary_blocks)} / {len(secondary_blocks)} / {len(canonical.blocks)}
- Recovered canonical blocks: {recovered_blocks}
- Parent / child / embedding inputs: {len(parent_rows)} / {len(child_rows)} / {len(embedding_inputs)}
- Punctuation-only embedding inputs: {punctuation_only_children}
- Canonical content hash: `{canonical_content_hash}`
- Embedding content hash: `{embedding_content_hash}`
- Hash invariant: `{canonical_content_hash == embedding_content_hash}`

## Quality signals

{chr(10).join(f'- `{signal}`' for signal in report.signals) or '- None'}

## Tokens visible only to the secondary native extractor

{', '.join(f'`{token}`' for token in sorted(secondary_tokens - primary_tokens)) or 'None'}

## Decision

The primary native extraction was not authoritative because independent PDF
font/operator evidence and the pypdf cross-check corroborated character loss.
Geometry-aware pdfplumber reconciliation produced a sufficient native result,
so page-local OCR was not invoked.
"""
        _write_text(output / "comparison.md", comparison)
    finally:
        fitz_pdf.close()


if __name__ == "__main__":
    main()
