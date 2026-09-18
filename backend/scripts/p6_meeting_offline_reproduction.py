"""Run the production extraction-to-chunk-preparation path without DB writes."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any


REPO = Path(__file__).resolve().parents[2]
EXPECTED_SHA256 = (
    "D124F14A1917E1ABA9B6A9750BC466E72D7D4F08E0DA90AC6AF288BAF36F7F0E"
)


def _compact(text: str) -> str:
    return "".join(text.split())


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest().upper()


def _parse(pdf_path: Path) -> Any:
    sys.path.insert(0, str(REPO / "backend"))
    from app.core.config import get_settings
    from app.services.docling_parser import parse_document_async

    return asyncio.run(
        parse_document_async(
            pdf_path.read_bytes(),
            pdf_path.name,
            settings=get_settings(),
            progress_callback=None,
        )
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    pdf_path = args.pdf.resolve()
    pdf_bytes = pdf_path.read_bytes()
    pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest().upper()
    if pdf_sha256 != EXPECTED_SHA256:
        raise RuntimeError(
            f"Unexpected meeting PDF SHA-256: {pdf_sha256}; refusing to run."
        )

    extraction_started = time.perf_counter()
    parsed = _parse(pdf_path)
    extraction_seconds = round(time.perf_counter() - extraction_started, 6)

    from app.services.chunking import create_parent_child_chunks_from_segments
    from app.utils.text_normalization import (
        MAX_IDENTIFIER_STRUCTURAL_LINE_LENGTH,
        normalize_extracted_text,
        split_identifier_sections,
    )

    split_started = time.perf_counter()
    structural_section_count = 0
    input_non_whitespace_chars = 0
    output_non_whitespace_chars = 0
    no_content_loss = True
    segment_rows: list[dict[str, Any]] = []
    for index, segment in enumerate(parsed.segments):
        normalized = normalize_extracted_text(segment.text).strip()
        sections = split_identifier_sections(segment.text)
        structural_section_count += len(sections)
        input_compact = _compact(normalized)
        output_compact = _compact("".join(sections))
        input_non_whitespace_chars += len(input_compact)
        output_non_whitespace_chars += len(output_compact)
        segment_no_loss = input_compact == output_compact
        no_content_loss = no_content_loss and segment_no_loss
        segment_rows.append(
            {
                "index": index,
                "page_start": segment.page_start,
                "page_end": segment.page_end,
                "input_chars": len(segment.text),
                "normalized_chars": len(normalized),
                "section_count": len(sections),
                "content_no_loss": segment_no_loss,
            }
        )
    structural_split_seconds = round(time.perf_counter() - split_started, 6)

    parent_started = time.perf_counter()
    parents = create_parent_child_chunks_from_segments(
        parsed.segments,
        args.document_id,
        parent_chunk_size=args.parent_chunk_size,
    )
    parent_generation_seconds = round(time.perf_counter() - parent_started, 6)
    children = [child for parent in parents for child in parent.children]
    parent_child_text = "\n".join(parent.text for parent in parents)
    child_text = "\n".join(child.text for child in children)

    output = {
        "schema_version": "p6-meeting-offline-reproduction-1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "pdf": {
            "path": str(pdf_path),
            "bytes": len(pdf_bytes),
            "sha256": pdf_sha256,
        },
        "extraction": {
            "seconds": extraction_seconds,
            "parser_name": parsed.parser_name,
            "parser_version": parsed.parser_version,
            "page_count": parsed.page_count,
            "segment_count": len(parsed.segments),
            "text_char_count": parsed.text_char_count,
            "no_database_writes": True,
        },
        "structural_split": {
            "seconds": structural_split_seconds,
            "section_count": structural_section_count,
            "input_non_whitespace_chars": input_non_whitespace_chars,
            "output_non_whitespace_chars": output_non_whitespace_chars,
            "no_content_loss": no_content_loss,
            "max_identifier_structural_line_length": MAX_IDENTIFIER_STRUCTURAL_LINE_LENGTH,
            "oversized_lines_are_ordinary_content": True,
            "segment_rows": segment_rows,
        },
        "parent_generation": {
            "seconds": parent_generation_seconds,
            "parent_count": len(parents),
            "child_count": len(children),
            "parent_text_chars": len(parent_child_text),
            "child_text_chars": len(child_text),
            "parent_text_sha256": _sha256(parent_child_text),
            "child_text_sha256": _sha256(child_text),
        },
        "production_path": [
            "parse_document_async",
            "normalize_extracted_text",
            "split_identifier_sections",
            "create_parent_child_chunks_from_segments",
        ],
        "no_secrets_recorded": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "output": str(args.output.resolve()),
        "extraction_seconds": extraction_seconds,
        "structural_split_seconds": structural_split_seconds,
        "parent_generation_seconds": parent_generation_seconds,
        "parent_count": len(parents),
        "child_count": len(children),
        "no_content_loss": no_content_loss,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--document-id", default="p6-offline-meeting")
    parser.add_argument("--parent-chunk-size", type=int, default=1500)
    args = parser.parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
