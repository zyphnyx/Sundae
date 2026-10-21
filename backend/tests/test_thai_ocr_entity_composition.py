"""THAI_OCR_GLYPH_ENTITY_MISMATCH: witnessed composition, never global vowels."""
import pytest
from app.services.lean_verification import _is_entity_in_text


@pytest.mark.parametrize('name,source', [
    ('โครงการการเพาะพันธุ์', 'โครงการกำรเพาะพันธุ์'),
    ('ศูนย์การค้าชุมชน', 'ศูนย์กำรค้ำชุมชน'),
])
def test_corrupted_nominalizer_witness_allows_bounded_vowel_recovery(name, source):
    assert _is_entity_in_text(name, source)


@pytest.mark.parametrize('name,source', [
    ('วารี', 'วำรี'),
    ('ศูนย์ค้าชุมชน', 'ศูนย์ค้ำชุมชน'),
    ('โครงการการเพาะพันธุ์', 'โครงกำรกำรเพำะพันธุ์'),
    ('ศูนย์การค้าชุมชน', 'ศูนย์กำรท้ำชุมชน'),
])
def test_unwitnessed_names_consonants_and_excess_errors_remain_strict(name, source):
    assert not _is_entity_in_text(name, source)
