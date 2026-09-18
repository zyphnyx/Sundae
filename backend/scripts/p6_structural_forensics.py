"""Bounded forensic probe for the production extraction-to-structural-split path.

The probe parses the authoritative PDF through the normal Docling path, then
invokes the structural splitter in isolated spawned processes. A pathological
matcher can therefore be terminated without leaving a runaway worker behind.
It writes evidence only; it never writes database state or fabricated chunks.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any


REPO = Path(__file__).resolve().parents[2]
EXPECTED_MEETING_SHA256 = (
    "D124F14A1917E1ABA9B6A9750BC466E72D7D4F08E0DA90AC6AF288BAF36F7F0E"
)
_SAFE_ENTRY_PREFIX_RE = re.compile(
    r"^(?:[A-Z]{2,10}\d{2,8}|[\u0E00-\u0E7F]{1,10}\.\d{2,8})(?=\s|\||$)"
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest().upper()


def _text_stats(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    entry_like = 0
    for line in lines:
        candidate = line.lstrip(" \t#>*-|\u2022\u00b7\u25cf\u25aa\u25e6")
        if _SAFE_ENTRY_PREFIX_RE.match(candidate):
            entry_like += 1
    counts = Counter(
        {
            "thai": sum("\u0e00" <= char <= "\u0e7f" for char in text),
            "latin": sum(char.isascii() and char.isalpha() for char in text),
            "digits": sum(char.isdigit() for char in text),
            "whitespace": sum(char.isspace() for char in text),
            "other": sum(
                not (
                    "\u0e00" <= char <= "\u0e7f"
                    or (char.isascii() and char.isalpha())
                    or char.isdigit()
                    or char.isspace()
                )
                for char in text
            ),
        }
    )
    return {
        "chars": len(text),
        "lines": len(lines),
        "max_line_length": max((len(line) for line in lines), default=0),
        "entry_like_line_count": entry_like,
        "unicode_distribution": dict(counts),
        "sha256": _sha256_text(text),
    }


def _probe_worker(operation: str, payload: str, connection: Any) -> None:
    """Run exactly one potentially unsafe operation in a killable child."""

    try:
        if operation == "normalize":
            from app.utils.text_normalization import normalize_extracted_text

            normalized = normalize_extracted_text(payload)
            result = {"normalized": normalized, "stats": _text_stats(normalized)}
        elif operation == "regex":
            from app.utils.text_normalization import _ENTRY_LINE_RE

            matches = list(_ENTRY_LINE_RE.finditer(payload))
            result = {
                "match_count": len(matches),
                "first_positions": [match.start() for match in matches[:20]],
            }
        elif operation == "line_regex":
            from app.utils.text_normalization import _ENTRY_LINE_RE

            lines = payload.splitlines()
            match_count = sum(
                1 for line in lines if _ENTRY_LINE_RE.match(line) is not None
            )
            result = {"line_count": len(lines), "match_count": match_count}
        elif operation == "split":
            from app.utils.text_normalization import split_identifier_sections

            sections = split_identifier_sections(payload)
            result = {
                "section_count": len(sections),
                "coverage_chars": sum(len(section) for section in sections),
                "section_lengths": [len(section) for section in sections],
            }
        else:
            raise ValueError(f"Unknown forensic operation: {operation}")
        connection.send({"status": "ok", "result": result})
    except BaseException as exc:  # pragma: no cover - diagnostic child boundary
        try:
            connection.send(
                {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:500],
                }
            )
        except (BrokenPipeError, EOFError, OSError, ValueError):
            pass
    finally:
        try:
            connection.close()
        except (OSError, ValueError):
            pass


_CHILD_PROBE_CODE = r'''
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "backend"))
operation = sys.argv[1]
payload = sys.stdin.read()
if operation == "normalize":
    from app.utils.text_normalization import normalize_extracted_text
    normalized = normalize_extracted_text(payload)
    result = {"normalized": normalized}
elif operation == "regex":
    from app.utils.text_normalization import _ENTRY_CODE_RE
    matches = list(_ENTRY_CODE_RE.finditer(payload))
    result = {"match_count": len(matches), "first_positions": [m.start() for m in matches[:20]]}
elif operation == "line_regex":
    from app.utils.text_normalization import _ENTRY_CODE_RE
    lines = payload.splitlines()
    result = {"line_count": len(lines), "match_count": sum(1 for line in lines if _ENTRY_CODE_RE.match(line) is not None)}
elif operation == "split":
    from app.utils.text_normalization import split_identifier_sections
    sections = split_identifier_sections(payload)
    result = {"section_count": len(sections), "coverage_chars": sum(len(section) for section in sections), "section_lengths": [len(section) for section in sections]}
else:
    raise ValueError(f"Unknown forensic operation: {operation}")
print(json.dumps(result, ensure_ascii=False))
'''


def _run_bounded(operation: str, payload: str, timeout_seconds: float) -> dict[str, Any]:
    """Run a probe in a killable subprocess without relying on spawn pickling."""

    started = time.perf_counter()
    process = subprocess.Popen(
        [sys.executable, "-c", _CHILD_PROBE_CODE, operation],
        cwd=REPO,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        stdout, stderr = process.communicate(
            input=payload,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        return {
            "status": "timeout",
            "seconds": round(time.perf_counter() - started, 6),
            "timeout_seconds": timeout_seconds,
            "exitcode": process.returncode,
        }

    if process.returncode != 0:
        return {
            "status": "error",
            "seconds": round(time.perf_counter() - started, 6),
            "exitcode": process.returncode,
            "error_tail": stderr[-500:],
        }
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        return {
            "status": "no_result",
            "seconds": round(time.perf_counter() - started, 6),
            "exitcode": process.returncode,
            "stdout_tail": stdout[-500:],
        }
    return {
        "status": "ok",
        "seconds": round(time.perf_counter() - started, 6),
        "exitcode": process.returncode,
        "result": result,
    }


def _prefix_probes(text: str, timeout_seconds: float) -> list[dict[str, Any]]:
    lengths = []
    candidate = 256
    while candidate < len(text):
        lengths.append(candidate)
        candidate *= 2
    lengths.append(len(text))
    probes: list[dict[str, Any]] = []
    for length in dict.fromkeys(lengths):
        value = text[:length]
        result = _run_bounded("split", value, timeout_seconds)
        probes.append(
            {
                "kind": "character_prefix",
                "length": length,
                "sha256": _sha256_text(value),
                **result,
            }
        )

    lines = text.splitlines(keepends=True)
    line_counts = []
    count = 1
    while count < len(lines):
        line_counts.append(count)
        count *= 2
    if lines:
        line_counts.append(len(lines))
    for count in dict.fromkeys(line_counts):
        value = "".join(lines[:count])
        result = _run_bounded("split", value, timeout_seconds)
        probes.append(
            {
                "kind": "line_prefix",
                "line_count": count,
                "chars": len(value),
                "sha256": _sha256_text(value),
                **result,
            }
        )
    return probes


def _parse_document(pdf_path: Path) -> Any:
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
    if pdf_sha256 != EXPECTED_MEETING_SHA256:
        raise RuntimeError(
            f"Unexpected meeting PDF SHA-256: {pdf_sha256}; refusing to probe."
        )

    extraction_started = time.perf_counter()
    parsed = _parse_document(pdf_path)
    extraction_seconds = round(time.perf_counter() - extraction_started, 6)
    segment_records = []
    for index, segment in enumerate(parsed.segments):
        segment_records.append(
            {
                "index": index,
                "page_start": segment.page_start,
                "page_end": segment.page_end,
                "structural_owner": segment.structural_owner,
                "source_block_id_count": len(segment.source_block_ids),
                "stats": _text_stats(segment.text),
            }
        )

    split_results: list[dict[str, Any]] = []
    timeout_index: int | None = None
    for index, segment in enumerate(parsed.segments):
        result = _run_bounded("split", segment.text, args.timeout_seconds)
        record = {
            "index": index,
            "page_start": segment.page_start,
            "page_end": segment.page_end,
            "stats": _text_stats(segment.text),
            **result,
        }
        split_results.append(record)
        if result["status"] == "timeout":
            timeout_index = index
            break

    target: dict[str, Any] | None = None
    if timeout_index is not None:
        target_text = parsed.segments[timeout_index].text
        normalize_result = _run_bounded(
            "normalize", target_text, args.timeout_seconds
        )
        target = {
            "index": timeout_index,
            "page_start": parsed.segments[timeout_index].page_start,
            "page_end": parsed.segments[timeout_index].page_end,
            "stats": _text_stats(target_text),
            "normalize": {
                key: value
                for key, value in normalize_result.items()
                if key != "result"
            },
        }
        if normalize_result.get("status") == "ok":
            normalized = normalize_result["result"]["normalized"]
            regex_result = _run_bounded(
                "regex", normalized, args.timeout_seconds
            )
            line_result = _run_bounded(
                "line_regex", normalized, args.timeout_seconds
            )
            target["normalized_stats"] = _text_stats(normalized)
            target["whole_text_regex"] = regex_result
            target["line_bounded_regex"] = line_result
        target["prefix_probes"] = _prefix_probes(
            target_text, args.timeout_seconds
        )

    total_chars = sum(len(segment.text) for segment in parsed.segments)
    total_lines = sum(len(segment.text.splitlines()) for segment in parsed.segments)
    max_line = max(
        (max((len(line) for line in segment.text.splitlines()), default=0) for segment in parsed.segments),
        default=0,
    )
    output = {
        "schema_version": "p6-structural-chunking-forensic-1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "pdf": {
            "path": str(pdf_path),
            "bytes": len(pdf_bytes),
            "sha256": pdf_sha256,
        },
        "extraction": {
            "seconds": extraction_seconds,
            "text_char_count": parsed.text_char_count,
            "segment_char_sum": total_chars,
            "line_count": total_lines,
            "max_line_length": max_line,
            "page_count": parsed.page_count,
            "segment_count": len(parsed.segments),
            "parser_name": parsed.parser_name,
            "parser_version": parsed.parser_version,
            "no_database_writes": True,
        },
        "segment_records": segment_records,
        "split_probe": {
            "timeout_seconds": args.timeout_seconds,
            "completed_segment_count": len(split_results),
            "timeout_index": timeout_index,
            "structural_splitter_timeout": timeout_index is not None,
            "results": split_results,
            "target": target,
        },
        "root_cause_status": "observed_splitter_blocker_requires_followup_forensic_classification",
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
        "segment_count": len(parsed.segments),
        "timeout_index": timeout_index,
        "structural_splitter_timeout": timeout_index is not None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    args = parser.parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
