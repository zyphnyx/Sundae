"""
SUNDAE Backend — Citation Utilities

Post-processing utilities for inline citations [1], [2], [3] in RAG responses.

Provides:
  1. extract_citations()         — find all [N] in text
  2. validate_citations()        — check at least one valid ref exists
  3. inject_fallback_citations() — append [1][2]... if LLM forgot
  4. strip_citations()           — remove [N] for channels that don't support them
  5. clean_invalid_citations()   — remove out-of-range [N]
  6. build_citation_footer()     — build a footer mapping [N] → doc name + page
"""

from __future__ import annotations

import re
from typing import List, Optional

# Matches [1], [2], [12], etc.
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def extract_citations(text: str) -> set[int]:
    """Extract all citation numbers [N] from text.

    Args:
        text: The response text to scan.

    Returns:
        Set of unique citation numbers found (e.g., {1, 2, 5}).
    """
    return {int(m) for m in CITATION_PATTERN.findall(text)}


def validate_citations(text: str, num_sources: int) -> bool:
    """Check if text has at least one valid citation within range [1..num_sources].

    Args:
        text:        The response text to check.
        num_sources: Total number of available source chunks.

    Returns:
        True if at least one citation references a valid source.
    """
    if num_sources == 0:
        return True  # No sources → nothing to cite → valid
    cited = extract_citations(text)
    valid = {n for n in cited if 1 <= n <= num_sources}
    return len(valid) > 0


def inject_fallback_citations(text: str, num_sources: int) -> str:
    """If the LLM didn't produce any valid citations, append [1]...[N] at end.

    This is a safety net — ideally the LLM produces citations via the prompt,
    but smaller models (Qwen 9B) may forget. In that case, we append all
    source numbers so the user at least knows sources were used.

    Args:
        text:        The LLM response text.
        num_sources: Number of context chunks that were provided.

    Returns:
        The text with citations appended if none were present.
    """
    if num_sources == 0:
        return text
    if validate_citations(text, num_sources):
        return text  # LLM already cited correctly — don't modify
    # Append only up to top 2 sources with space separator to prevent overclaiming
    max_fallback = min(num_sources, 2)
    refs = " ".join(f"[{i}]" for i in range(1, max_fallback + 1))
    return f"{text} {refs}"



def strip_citations(text: str) -> str:
    """Remove all [N] citation markers from text.

    Use this for channels that don't support interactive citations
    (e.g., if LINE channel opts out of citations).

    Args:
        text: The response text with citations.

    Returns:
        Text with all [N] markers removed.
    """
    cleaned = CITATION_PATTERN.sub("", text)
    # Clean up double spaces left behind
    cleaned = re.sub(r"  +", " ", cleaned)
    return cleaned.strip()


def clean_invalid_citations(text: str, num_sources: int) -> str:
    """Remove citation numbers that exceed the number of available sources.

    Keeps valid citations [1]..[num_sources], removes anything out of range.

    Args:
        text:        The response text.
        num_sources: Number of context chunks that were provided.

    Returns:
        Text with only valid citation numbers.
    """
    if num_sources == 0:
        return strip_citations(text)

    def _replace(m: re.Match) -> str:
        n = int(m.group(1))
        return m.group(0) if 1 <= n <= num_sources else ""

    result = CITATION_PATTERN.sub(_replace, text)
    # Clean up double spaces left behind
    result = re.sub(r"  +", " ", result)
    return result.strip()


def build_citation_footer(
    source_names: List[Optional[str]],
    source_pages: List[Optional[int]],
) -> str:
    """Build a citation footer for text-only channels (e.g., LINE).

    Produces a footer like:
        📄 [1] report.pdf หน้า 3
        📄 [2] policy.docx

    Args:
        source_names: List of document names (one per source, in order).
        source_pages: List of page_start values (one per source, in order).

    Returns:
        Formatted footer string. Empty string if no sources.
    """
    if not source_names:
        return ""

    lines = []
    for i, (name, page) in enumerate(zip(source_names, source_pages), start=1):
        label = name or f"เอกสาร {i}"
        page_str = f" หน้า {page}" if page is not None else ""
        lines.append(f"📄 [{i}] {label}{page_str}")

    return "\n".join(lines)
