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


QUANTITY_TABLES = [
    ('หน่วยวัด: กิโลกรัม', 'Mass: 2,500.00', '2,500.00 กิโลกรัม'),
    ('Volume unit: cubic metres', 'Volume: 48.25', '48.25 cubic metres'),
    ('Share unit: percent', 'Share: 7.25', '7.25%'),
]


def quantity_table(header, cell):
    return header + '\n\n[Table row synthetic.quantity.r1]\n' + cell + '\n[/Table row synthetic.quantity.r1]'


@pytest.mark.asyncio
@pytest.mark.parametrize('header,cell,entity', QUANTITY_TABLES)
async def test_quantity_entity_can_use_scalar_cell_and_separate_unit_header(header, cell, entity):
    source = quantity_table(header, cell)
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('Reported quantity: ' + entity, [entity], address='s1.b2'),
        planned(source), review_fn=review,
    )
    assert result.answer and entity in result.answer
    review.assert_awaited_once()
    quote = review.await_args.args[1].evidence[0].quote
    assert cell in quote and header not in quote


@pytest.mark.asyncio
@pytest.mark.parametrize('entity,reason', [
    ('2,500.00 ดอลลาร์', 'lean_unsupported_entity'),
    ('2,500.00 กิโลกรัม โดยประมาณ', 'lean_unsupported_entity'),
    ('9,999.00 กิโลกรัม', 'lean_unsupported_number'),
])
async def test_quantity_fallback_keeps_unsupported_words_and_numbers_rejected(entity, reason):
    source = quantity_table('หน่วยวัด: กิโลกรัม', 'Mass: 2,500.00')
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('Reported quantity: ' + entity, [entity], address='s1.b2'),
        planned(source), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == reason
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_quantity_unit_cannot_be_borrowed_from_an_uncited_parent():
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('Reported quantity: 2,500.00 dollars', ['2,500.00 dollars'], address='s1.b2'),
        planned(quantity_table('Mass unit: kilograms', 'Mass: 2,500.00'), 'Currency unit: dollars'),
        review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_quantity_number_cannot_be_borrowed_from_another_cell_or_question():
    source = quantity_table('หน่วยวัด: กิโลกรัม', 'Mass: 2,500.00')
    source += '\n\n[Table row synthetic.quantity.r2]\nMass: 9,999.00\n[/Table row synthetic.quantity.r2]'
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('Reported quantity: 9,999.00 กิโลกรัม', ['9,999.00 กิโลกรัม'], address='s1.b2'),
        planned(source, query='Is the reported mass 9,999.00 kilograms?'), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_number'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_remaining_quantity_words_keep_ascii_word_boundaries():
    source = quantity_table('Volume unit: cubic metres', 'Volume: 48.25')
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('Reported quantity: 48.25 cubic metre', ['48.25 cubic metre'], address='s1.b2'),
        planned(source), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_quantity_component_support_does_not_override_semantic_relation_rejection():
    review = unit_review(False)
    result = await lean.finalize_lean_response(
        unit_draft('Mass of the unrelated batch: 2,500.00 กิโลกรัม', ['2,500.00 กิโลกรัม'], address='s1.b2'),
        planned(quantity_table('หน่วยวัด: กิโลกรัม', 'Mass of the calibration batch: 2,500.00')),
        review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_claim_unsupported'
    review.assert_awaited_once()
