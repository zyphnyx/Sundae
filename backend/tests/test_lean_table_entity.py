"""Table cell entity fragmentation: independent Thai and English examples."""
import pytest

from app.services import lean_answer as lean
from app.services.lean_verification import _is_entity_in_text
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft, unit_review


THAI_ROW = '| นาย | สมเกียรติ | รักดี |'
ENGLISH_ROW = '| Dr. | Jane | Doe | Chief Officer |'


@pytest.mark.parametrize('entity,row', [
    ('สมเกียรติ รักดี', THAI_ROW),
    ('นายสมเกียรติ รักดี', THAI_ROW),
    ('Jane Doe', ENGLISH_ROW),
    ('Dr. Jane Doe', ENGLISH_ROW),
])
def test_entity_spanning_adjacent_table_cells_matches(entity, row):
    assert _is_entity_in_text(entity, row)


@pytest.mark.parametrize('entity,row', [
    ('สมศักดิ์ รักดี', THAI_ROW),
    ('นายสมเกียรติ เจริญพร', THAI_ROW),
    ('Jane Roe', ENGLISH_ROW),
    ('Jane Doe', '| Dr. | Janet | Doe |'),
    ('Jane Doe', '| Dr. | Jane | Doeson |'),
])
def test_table_delimiters_do_not_allow_invented_names_or_ascii_substrings(entity, row):
    assert not _is_entity_in_text(entity, row)


@pytest.mark.parametrize('entity,row', [
    ('สม', '| คุณ | สมบัติ |'),
    ('คุณสม', '| คุณ | สมบัติ |'),
    ('กร', '| นาย | กรุงเทพมหานคร |'),
    ('นายกร', '| นาย | กรุงเทพมหานคร |'),
])
def test_short_thai_entities_keep_token_boundaries(entity, row):
    assert not _is_entity_in_text(entity, row)


@pytest.mark.parametrize('entity,row', [
    ('สม', '| คุณ | สม |'),
    ('กร', '| นาย | กร |'),
])
def test_short_thai_entities_still_match_actual_cells(entity, row):
    assert _is_entity_in_text(entity, row)


@pytest.mark.asyncio
@pytest.mark.parametrize('row,entity,claim', [
    (THAI_ROW, 'สมเกียรติ รักดี', 'ชื่อผู้เข้าร่วมคือ สมเกียรติ รักดี'),
    (ENGLISH_ROW, 'Jane Doe', 'Jane Doe is the Chief Officer.'),
])
async def test_table_name_survives_verification_with_exact_source_quote(row, entity, claim):
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft(claim, [entity]), planned(row), review_fn=review,
    )
    assert result.answer and entity in result.answer
    review.assert_awaited_once()
    assert review.await_args.args[1].evidence[0].quote == row


@pytest.mark.asyncio
async def test_invented_table_name_rejects_before_semantic_review():
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('ชื่อผู้เข้าร่วมคือ สมศักดิ์ รักดี', ['สมศักดิ์ รักดี']),
        planned(THAI_ROW), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_delimiter_normalization_does_not_override_semantic_role_rejection():
    review = unit_review(False)
    result = await lean.finalize_lean_response(
        unit_draft('Jane Doe is the auditor.', ['Jane Doe']),
        planned(ENGLISH_ROW), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_claim_unsupported'
    review.assert_awaited_once()
