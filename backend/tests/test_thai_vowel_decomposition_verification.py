"""Synthetic tests for Thai vowel decomposition normalization in lean entity verification."""
import pytest
from app.services.lean_verification import is_entity_supported_by_quotes, _is_entity_in_text


def test_thai_decomposed_sara_am_entity_support():
    # 'จํากัด' with decomposed U+0E4D (nikhahit) + U+0E32 (sara aa)
    decomposed_quote = "ห้างหุ้นส่วนจ\u0e4d\u0e32กัด และ บริษัทจ\u0e4d\u0e32กัด สาขาใหญ่"
    # 'จำกัด' with composed U+0E33 (sara am)
    composed_entity = "บริษัทจำกัด"
    
    assert is_entity_supported_by_quotes(composed_entity, [decomposed_quote]) is True


def test_thai_decomposed_sara_am_with_tone_mark():
    # 'น\u0e49\u0e4d\u0e32มัน' with tone mark and decomposed nikhahit + sara aa
    decomposed_source = "ธุรกิจน\u0e49\u0e4d\u0e32มันและก\u0e4d\u0e32รค\u0e49\u0e32ปลีก"
    composed_entity = "ธุรกิจน้ำมันและการค้าปลีก"
    
    assert _is_entity_in_text(composed_entity, decomposed_source) is True


def test_thai_prefix_suffix_only_entity():
    # An entity composed entirely of known prefix and suffix
    quote = "มีผู้ถือหุ้นรายใหญ่ในบริษัทจำกัดในคราวเดียวกัน"
    assert is_entity_supported_by_quotes("บริษัทจำกัด", [quote]) is True
