"""STATUTORY_NEGATIVE_ASSERTION_BLOCK_SPLIT: scoped synthetic policies."""
import pytest
from app.services import lean_answer as lean
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft, unit_review


@pytest.mark.asyncio
@pytest.mark.parametrize('item', ['nursery seed trays', 'depot return pallets'])
@pytest.mark.parametrize('ending', [':', ''])
async def test_negative_header_is_bound_and_reviewed_with_its_child(item, ending):
    source = 'This policy does not apply to' + ending + '\n\n(1) ' + item
    review = unit_review(True)
    trace = {}
    result = await lean.finalize_lean_response(unit_draft('This policy does not apply to ' + item, [], address='s1.b2'),
        planned(source), review_fn=review, trace=trace)
    assert result.answer and not result.dropped
    assert len(review.await_args.args[1].evidence) == 2
    assert trace['lean_negative_header_bindings']


@pytest.mark.asyncio
@pytest.mark.parametrize('prefix', ['', 'Do not open the loading gate.\n\nOther procedures:\n\n'])
async def test_question_or_unrelated_polarity_cannot_supply_missing_header(prefix):
    source = prefix + '(1) nursery seed trays'
    address = 's1.b3' if prefix else 's1.b1'
    review = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft('This policy does not apply to nursery seed trays', [], address=address),
        planned(source, query='What does this policy not apply to?'), review_fn=review)
    assert not result.answer and result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()
