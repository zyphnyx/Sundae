"""SOURCE_TITLE_PREAMBLE_SHADOWING: independent first-page covers."""
import pytest
from app.services.chunking import StructuredTextSegment
from app.services.title_identity import extract_source_title_identities


@pytest.mark.parametrize('preamble,title', [
    ('14 February 2031', 'Orchard Irrigation Handbook'),
    ('Copyright 2032 Workshop Cooperative. All rights reserved.', 'Workshop Ventilation Guide'),
    ('Document ID: N-18', 'Nursery Storage Procedures'),
    ('2033-05-17', 'Harbor Crane Inspection Manual'),
    ('18.06.2034', 'Depot Ventilation Handbook'),
    ('2035.07.19', 'Garden Storage Manual'),
])
@pytest.mark.parametrize('separate', [False, True])
def test_preamble_does_not_consume_source_title_position(preamble, title, separate):
    segments = ([StructuredTextSegment(preamble, 1, 1, source_block_ids=('cover:metadata',)),
                 StructuredTextSegment(title, 1, 1, source_block_ids=('cover:title',))] if separate else
                [StructuredTextSegment(preamble + '\n' + title, 1, 1, source_block_ids=('cover:combined',))])
    titles = extract_source_title_identities(segments)
    assert [identity.title for identity in titles] == [title]
    assert titles[0].source_block_ids == (('cover:title',) if separate else ('cover:combined',))


def test_unmarked_body_prose_does_not_grant_title_position_to_following_line():
    segments = [StructuredTextSegment('This paragraph describes the orchard.\nIrrigation requirements',
        1, 1, source_block_ids=('body',))]
    assert extract_source_title_identities(segments) == ()
