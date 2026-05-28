"""
SUNDAE Backend — Citation Utilities Unit Tests

Verifies that citation helpers correctly parse, validate, clean, inject, strip,
and build footers for inline citations [1], [2], [3] in RAG responses.
"""

from __future__ import annotations

from app.services.citation_utils import (
    extract_citations,
    validate_citations,
    inject_fallback_citations,
    strip_citations,
    clean_invalid_citations,
    build_citation_footer,
)


def test_extract_citations():
    """Verify citations [N] are correctly parsed from text."""
    assert extract_citations("Hello [1] and [2] world.") == {1, 2}
    assert extract_citations("No citations here.") == set()
    assert extract_citations("Invalid citation [abc] or [0.5].") == set()
    assert extract_citations("Multiple of same [1] and [1].") == {1}
    assert extract_citations("Double digits [10] and [99].") == {10, 99}


def test_validate_citations():
    """Verify that a response is flagged as valid if it has at least one valid citation."""
    # 3 sources available
    assert validate_citations("Hello [1] world", 3) is True
    assert validate_citations("Hello [4] world", 3) is False  # out of range
    assert validate_citations("Hello [0] world", 3) is False  # invalid index
    assert validate_citations("Hello [1][4] world", 3) is True  # at least one valid
    assert validate_citations("Hello world", 3) is False  # no citations
    assert validate_citations("Hello world", 0) is True  # no sources → valid


def test_inject_fallback_citations():
    """Verify fallback citations are appended only if LLM forgot to cite."""
    # LLM cited correctly
    assert inject_fallback_citations("Hello [1] world", 2) == "Hello [1] world"
    # LLM forgot to cite
    assert inject_fallback_citations("Hello world", 2) == "Hello world [1] [2]"
    # LLM cited out of range
    assert inject_fallback_citations("Hello [3] world", 2) == "Hello [3] world [1] [2]"
    # Zero sources
    assert inject_fallback_citations("Hello world", 0) == "Hello world"


def test_strip_citations():
    """Verify citation markers are completely stripped for clean text display."""
    assert strip_citations("Hello [1] and [2] world.") == "Hello and world."
    assert strip_citations("Hello [12] world.") == "Hello world."
    assert strip_citations("No citations.") == "No citations."


def test_clean_invalid_citations():
    """Verify out-of-range citations are cleanly removed from response."""
    # 2 sources available
    assert clean_invalid_citations("Hello [1] and [2] and [3].", 2) == "Hello [1] and [2] and ."
    assert clean_invalid_citations("Hello [3] world.", 2) == "Hello world."
    assert clean_invalid_citations("Hello [1] world.", 2) == "Hello [1] world."
    assert clean_invalid_citations("Hello [0] world.", 2) == "Hello world."
    assert clean_invalid_citations("Hello [1] world.", 0) == "Hello world."


def test_build_citation_footer():
    """Verify the text citation footer is formatted correctly for text channels."""
    names = ["report.pdf", "policy.docx", None]
    pages = [3, None, 12]
    
    expected = (
        "📄 [1] report.pdf หน้า 3\n"
        "📄 [2] policy.docx\n"
        "📄 [3] เอกสาร 3 หน้า 12"
    )
    assert build_citation_footer(names, pages) == expected
    assert build_citation_footer([], []) == ""
