"""ADJACENT_BLOCK_SENTENCE_CONTINUATION: literal synthetic split sentences."""
import pytest
from app.services import lean_answer as lean
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft, unit_review


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second', [
    ('The workshop keeps the visitor register during', 'the entire apprenticeship and the archive period.'),
    ('The nursery stores the irrigation log throughout', 'the growing season and the winter inspection period.'),
])
async def test_literal_sentence_acquires_sibling(first, second):
    review = unit_review(True)
    trace = {}
    result = await lean.finalize_lean_response(unit_draft(first + ' ' + second, []),
        planned(first + '\n\n' + second), review_fn=review, trace=trace)
    assert result.answer and not result.dropped
    assert len(review.await_args.args[1].evidence) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('second', ['(2) Another registration rule applies.', 'Approver: Nora approves the register.'])
async def test_structural_sibling_is_not_implicitly_bound(second):
    first = 'The workshop keeps the visitor register during'
    review = unit_review(True)
    await lean.finalize_lean_response(unit_draft(first + ' ' + second, []),
        planned(first + '\n\n' + second), review_fn=review)
    if review.await_count:
        assert len(review.await_args.args[1].evidence) == 1
