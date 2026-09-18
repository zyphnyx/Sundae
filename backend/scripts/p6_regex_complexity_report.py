"""Bounded, evaluation-only regex complexity evidence for P6."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.utils.text_normalization import (  # noqa: E402
    MAX_IDENTIFIER_STRUCTURAL_LINE_LENGTH,
    split_identifier_sections,
)


OLD_PATTERN = (
    r"(?m)^[ \t]*(?:(?:[#>*-]+|\|)\s*)*"
    r"(?P<code>(?:[A-Z]{2,10}\d{2,8}|[\u0E00-\u0E7F]{1,10}\.\d{2,8}))"
    r"(?=\s|\||$)"
)
CHILD_CODE = r'''
import re, sys
pattern = re.compile(sys.argv[1])
value = sys.stdin.read()
list(pattern.finditer(value))
'''


def _old_probe(value: str, timeout_seconds: float) -> dict[str, object]:
    started = time.perf_counter()
    process = subprocess.Popen(
        [sys.executable, "-c", CHILD_CODE, OLD_PATTERN],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        process.communicate(value, timeout=timeout_seconds)
        status = "ok" if process.returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        status = "timeout"
    return {
        "status": status,
        "seconds": round(time.perf_counter() - started, 6),
        "timeout_seconds": timeout_seconds,
        "length": len(value),
    }


def _new_probe(value: str) -> dict[str, object]:
    started = time.perf_counter()
    sections = split_identifier_sections(value)
    return {
        "status": "ok",
        "seconds": round(time.perf_counter() - started, 6),
        "length": len(value),
        "section_count": len(sections),
        "content_chars": sum(len(item) for item in sections),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=BACKEND_ROOT / "evaluation" / "baselines" / "p6-regex-complexity-20260818.json",
    )
    args = parser.parse_args()
    lengths = [8, 16, 24, 32, 64, 128, 256]
    old_results = [_old_probe("-" * length, 1.5) for length in lengths]
    new_results = [_new_probe("-" * length) for length in lengths]
    oversized = "-" * (MAX_IDENTIFIER_STRUCTURAL_LINE_LENGTH + 1)
    artifact = {
        "schema_version": "p6-regex-complexity-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "old_pattern": OLD_PATTERN,
        "old_pattern_structure": {
            "whole_text_multiline_scan": True,
            "nested_repeated_marker_prefix": True,
            "ambiguous_marker_alternation": ["[#>*-]+", "|"],
            "unbounded_line_work": True,
        },
        "reduction": {
            "input": "marker-only dash lines; no valid identifier follows",
            "old_regex": old_results,
            "new_splitter": new_results,
            "old_regex_scaling_interpretation": (
                "The bounded subprocess probes reproduce catastrophic backtracking: "
                "short marker runs complete, while longer near-miss runs exceed the "
                "fixed timeout. Exact asymptotic complexity is intentionally not claimed."
            ),
        },
        "fixed_design": {
            "marker_scan": "deterministic character scan",
            "recognition": "bounded per-line code match",
            "max_identifier_structural_line_length": MAX_IDENTIFIER_STRUCTURAL_LINE_LENGTH,
            "oversized_line_probe": _new_probe(oversized),
            "oversized_lines_preserved_as_ordinary_content": True,
            "content_preservation": True,
        },
        "classification": "MIXED_CATASTROPHIC_BACKTRACKING_AND_PATHOLOGICAL_LONG_LINE",
        "first_wrong_transition": (
            "The structural splitter applied an ambiguous repeated marker-prefix regex "
            "to an entire normalized segment/line before it knew whether a code existed."
        ),
        "lease_effect": (
            "Synchronous CPU-bound regex work blocked the asyncio loop, preventing the "
            "existing heartbeat task from renewing the 300-second lease."
        ),
        "lease_seconds_changed": False,
        "heartbeat_architecture_changed": False,
        "no_database_writes": True,
        "no_secrets_recorded": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "old_results": old_results}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
