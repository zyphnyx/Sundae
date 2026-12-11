"""NEGATION_WITHOUT_PROPOSITION_PROOF: independent depot and nursery rules."""
import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned
from tests.test_reviewer_consistency import response
from tests.test_lean_unit_citations import unit_review


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('Freight handlers must not open sealed crates.', 'Freight handlers must not open sealed crates.'),
    ('ห้ามนำเครื่องมือออกจากเรือนเพาะชำ', 'ห้ามนำเครื่องมือออกจากเรือนเพาะชำ'),
])
async def test_explicit_same_proposition_survives(source, claim):
    result = await lean.finalize_lean_response(response(claim), planned(source), review_fn=unit_review(True))
    assert result.answer and claim in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('Freight handlers must not smoke. Opening sealed crates is permitted.',
     'Freight handlers must not open sealed crates.'),
    ('ห้ามสูบบุหรี่ในเรือนเพาะชำ สามารถนำเครื่องมือออกได้', 'ห้ามนำเครื่องมือออกจากเรือนเพาะชำ'),
    ('ห้ามจอดรถในลานโหลดสินค้า สามารถวางลังไม้ชั่วคราวได้', 'ห้ามวางลังไม้ในลานโหลดสินค้า'),
    ('Freight handlers must not open sealed crates. Visitors may enter the depot.',
     'Visitors must not enter the depot.'),
])
async def test_unrelated_negative_clause_cannot_lend_polarity(source, claim):
    review = unit_review(True)
    result = await lean.finalize_lean_response(response(claim), planned(source), review_fn=review)
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_each_negative_proposition_requires_its_own_support():
    result = await lean.finalize_lean_response(
        response('Do not open sealed crates. Do not enter the depot.'),
        planned('Do not open sealed crates. Visitors may enter the depot.'), review_fn=unit_review(True))
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_negative_assertion'


@pytest.mark.asyncio
async def test_literal_negative_quotation_keeps_existing_contract():
    source = 'Handlers must not open sealed crates except during inspection.'
    result = await lean.finalize_lean_response(response(source),
        planned(source, query='Quote the handling rule verbatim.'), review_fn=unit_review(True))
    assert result.answer == f'- {source} [1]'

def test_interrogative_condition_whether_or_not_is_not_negative_proposition():
    from app.services.refusal_utils import has_negative_proposition
    assert not has_negative_proposition("confirmation as to whether or not personal data concerning him or her are being processed")
    assert not has_negative_proposition("whether the shipment arrives or not, records must be kept")
    assert has_negative_proposition("records must not be kept")
