"""FIELD_PRESENCE_AS_COMPLETENESS: independent stores and nursery records."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_outcome import classify_answer_outcome, AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned


def setup(source, claims, *, collection=False, status='answered', allow_partial=True):
    p = planned(source, query='List the recorded inspection information.')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORDS if collection else AnswerShape.RECORD,
        cardinality='many' if collection else 'one', allow_partial=allow_partial,
        requested_fields=(RequestedField('inspection', 'Inspection information', True),))))
    raw = json.dumps({'claims': [{'text': text, 'spans': ['s1.b1'], 'entities': []} for text in claims],
                      'status': status, 'missing_fields': []})
    return p, raw


def review(flags, indices, *, collection_complete=None):
    return AsyncMock(return_value=lean.SupportReview(supported=flags,
        entity_mentions=[[] for _ in flags], field_support={'inspection': indices},
        collection_complete=collection_complete))


@pytest.mark.asyncio
@pytest.mark.parametrize('source,item', [
    ('Inspection categories: crates, pallets, seals.', 'Inspection category: crates.'),
    ('Inspection categories: trays, pots, seedlings.', 'Inspection category: trays.'),
])
async def test_populated_collection_field_does_not_prove_all_three_items(source, item):
    p, raw = setup(source, [item], collection=True)
    trace = {}
    result = await lean.finalize_lean_response(raw, p, trace=trace, review_fn=review([True], [1]))
    assert result.answer and result.partial and not result.scope_complete
    assert classify_answer_outcome(answer=result.answer, strategy='lean_validated',
                                   partial=result.partial) is AnswerOutcome.PARTIAL
    assert trace['lean_scope_completeness']['fields_present'] is True
    assert trace['lean_scope_completeness']['collection_covered'] is False


@pytest.mark.asyncio
async def test_substantive_drop_cannot_be_erased_by_remaining_field_mapping():
    source = 'Inspection covers crates and pallets.'
    p, raw = setup(source, ['Inspection covers crates.', 'Inspection covers refrigerated tanks.'])
    result = await lean.finalize_lean_response(raw, p, review_fn=review([True, False], [1]))
    assert result.answer and result.partial and not result.scope_complete
    assert result.dropped


@pytest.mark.asyncio
async def test_explicit_partial_draft_cannot_be_promoted_by_complete_field_mapping():
    source = 'Inspection is on Monday.'
    p, raw = setup(source, [source], status='partial')
    result = await lean.finalize_lean_response(raw, p, review_fn=review([True], [1]))
    assert result.answer and result.partial and not result.scope_complete


@pytest.mark.asyncio
@pytest.mark.parametrize('source,auxiliary', [
    ('Inspection is on Monday.', 'The depot door is blue.'),
    ('Inspection is on Tuesday.', 'The nursery walls are white.'),
])
async def test_complete_scalar_record_with_verified_auxiliary_pruning_stays_complete(source, auxiliary):
    p, raw = setup(source + ' ' + auxiliary, [source, auxiliary], allow_partial=False)
    trace = {}
    result = await lean.finalize_lean_response(raw, p, trace=trace, review_fn=review([True, True], [1]))
    assert result.answer == f'- {source} [1]'
    assert not result.partial and result.scope_complete and not result.dropped
    assert trace['lean_pruned_auxiliary_claims'][0]['text'] == auxiliary
    assert classify_answer_outcome(answer=result.answer, strategy='lean_validated',
                                   partial=result.partial) is AnswerOutcome.ANSWERED


@pytest.mark.asyncio
async def test_strict_incomplete_collection_fails_closed():
    p, raw = setup('Inspection covers crates, pallets and seals.', ['Inspection covers crates.'],
                   collection=True, allow_partial=False)
    # An exhaustive request is strict; an open-ended plural request may now
    # deliver its verified subset with an explicit limitation.
    p = replace(p, plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec, cardinality='all')))
    result = await lean.finalize_lean_response(raw, p, review_fn=review([True], [1], collection_complete=False))
    assert result.answer is None and result.rejection_reason == 'lean_required_scope_incomplete'


@pytest.mark.asyncio
async def test_known_three_item_bound_cannot_use_a_single_item_or_legacy_complete_flag():
    p, raw = setup('Inspection covers crates, pallets and seals.', ['Inspection covers crates.'],
                   collection=True, allow_partial=False)
    p = replace(p, plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec, cardinality='exact:3')))
    verdict = review([True], [1])
    verdict.return_value.query_satisfied = True
    verdict.return_value.scope_complete = True
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer is None and result.rejection_reason == 'lean_required_scope_incomplete'


@pytest.mark.asyncio
async def test_requested_fact_cannot_be_reclassified_as_auxiliary():
    p, raw = setup('Inspection is on Monday.', ['Inspection is on Monday.'])
    verdict = review([True], [1])
    verdict.return_value.auxiliary_claims = [1]
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer is None and result.rejection_reason == 'lean_review_malformed_response'


@pytest.mark.asyncio
async def test_explicitly_audited_unrequested_deterministic_drop_does_not_remove_verified_answer():
    p, raw = setup('Inspection is on Monday.', ['Inspection is on Monday.', 'Delivery costs 83 credits.'],
                   allow_partial=False)
    verdict = review([True], [1])
    verdict.return_value.auxiliary_drops = [1]
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer == '- Inspection is on Monday. [1]' and not result.partial
    assert result.dropped == (('Delivery costs 83 credits.', 'unsupported_number'),)
