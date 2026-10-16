"""NEGATION_PDF_CLAUSE_BOUNDARY: independent workshop and nursery extracts."""
import pytest

from app.services import lean_answer as lean
from app.services.refusal_utils import negative_proposition_fragments
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_review
from tests.test_reviewer_consistency import response


@pytest.mark.asyncio
@pytest.mark.parametrize('source', [
    'โรงเพาะชำรับรายการจากผู้ที่ไม่ใช่สมาชิก\nเพื่อจัดอบรม และจัดส่งอุปกรณ์ตามรายการ',
    'อู่ตรวจรับรถซึ่งไม่ได้เป็นของพนักงาน\nเพื่อประเมินสภาพ และแจ้งผลการตรวจ',
    'โรงเก็บรับเครื่องมือซึ่งมีวัสดุหุ้มที่ไม่เพียงพอ\nโดยเจ้าหน้าที่จะจัดวัสดุเพิ่มเติม',
    'ผู้เข้าชมสามารถรับถาดเพาะได้โดยไม่ต้องชำระค่ามัดจำ\nและนำไปคืนภายหลังการอบรม',
    'The workshop accepts tools that are not for sale\nand logs their serial numbers.',
])
async def test_line_wrapped_relative_clause_survives_context_lead_in(source):
    text = 'Handling note: ' + ' '.join(source.split())
    result = await lean.finalize_lean_response(response(text), planned(source), review_fn=unit_review(True))
    assert result.answer and text in result.answer


def test_thai_negative_predicate_does_not_include_unrelated_following_clause():
    fragments = negative_proposition_fragments('รับรายการจากผู้ที่ไม่ใช่สมาชิก และจัดส่งถาดหลังการอบรม')
    assert fragments == ('ไม่ใช่สมาชิก',)


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('ห้ามสูบบุหรี่\nในโรงเก็บ และสามารถรับถาดไปใช้ได้', 'ห้ามรับถาดไปใช้'),
    ('Staff must not smoke\nnear the nursery. Tool delivery is available.', 'Tool delivery is not available.'),
])
async def test_whitespace_normalization_cannot_lend_unrelated_negation(source, claim):
    review = unit_review(True)
    result = await lean.finalize_lean_response(response(claim), planned(source), review_fn=review)
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('source', [
    'โรงเพาะชำรับคำสั่งซื้อจากผู้เยี่ยมชม\n\nซึ่งไม่ได้เป็นสมาชิกของสโมสร',
    'โรงเก็บรับถาดที่มีวัสดุหุ้ม\n\nไม่เพียงพอ โดยเจ้าหน้าที่จัดวัสดุเพิ่มเติม',
])
async def test_exact_continuation_anchored_to_cited_opening_survives(source):
    text = 'Handling note: ' + ' '.join(source.split())
    result = await lean.finalize_lean_response(response(text), planned(source), review_fn=unit_review(True))
    assert result.answer and text in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('The workshop accepts tools.\n\nVisitors must not smoke.',
     'The workshop does not accept tools.'),
    ('โรงเพาะชำรับถาดจากสมาชิก\n\nห้ามสูบบุหรี่', 'โรงเพาะชำห้ามรับถาดจากสมาชิก'),
])
async def test_parent_negation_without_verbatim_cited_continuation_cannot_help(source, claim):
    review = unit_review(True)
    result = await lean.finalize_lean_response(response(claim), planned(source), review_fn=review)
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()
