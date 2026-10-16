"""Synthetic field ownership and auxiliary content, independent of benchmarks."""
import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned


EXAMPLES = [
    ('Owner: Iris. Inspection: Monday.', 'The chamber has a blue door.'),
    ('ผู้รับผิดชอบ: มาลี วันตรวจ: วันพุธ', 'ห้องเก็บเครื่องมือมีผนังสีขาว'),
]


def setup(source, auxiliary, *, shape=AnswerShape.RECORD, fields=True):
    p = planned(source, auxiliary, query='Who owns this chamber and when is inspection?')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(shape,
        requested_fields=(RequestedField('owner', 'Assigned owner', True),
                          RequestedField('date', 'Inspection day', True)) if fields else ())))
    payload = {'evidence': [{'source': 1, 'quote': source}, {'source': 2, 'quote': auxiliary}],
               'claims': [{'text': source, 'evidence': [1]}, {'text': auxiliary, 'evidence': [2]}],
               'status': 'answered', 'missing_fields': []}
    return p, payload


def reviewer(fields, flags=(True, True), items=None):
    return AsyncMock(return_value=lean.SupportReview(supported=list(flags),
        field_support=fields, items_supported=items))


@pytest.mark.asyncio
@pytest.mark.parametrize('source,auxiliary', EXAMPLES)
async def test_one_claim_supplies_multiple_fields_auxiliary_is_removed(source, auxiliary):
    p, payload = setup(source, auxiliary)
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [1], 'date': [1]}), trace=trace)
    assert result.answer == f'- {source} [1]'
    assert not result.partial and result.scope_complete and not result.dropped
    assert len(result.parents) == 1
    assert trace['lean_pruned_auxiliary_claims'] == [
        {'claim_index': 2, 'text': auxiliary, 'reason': 'unrequested_auxiliary'}]


@pytest.mark.asyncio
@pytest.mark.parametrize('shape,fields', [(AnswerShape.SUMMARY, False), (AnswerShape.SCALAR, False),
                                        (AnswerShape.SUMMARY, True)])
async def test_open_queries_and_summary_keep_verified_claims(shape, fields):
    source, auxiliary = EXAMPLES[0]
    p, payload = setup(source, auxiliary, shape=shape, fields=fields)
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [1], 'date': [1]} if fields else None))
    assert source in result.answer and auxiliary in result.answer


@pytest.mark.asyncio
async def test_verified_unmapped_count_derivation_survives():
    source = 'Owner: Iris. Inspection: Monday. Eligible labels: Amber, Birch.'
    p, payload = setup(source, 'There are 2 eligible labels.')
    payload['evidence'][1] = {'source': 1, 'quote': source}
    payload['claims'][1]['derivation'] = {'operation': 'count', 'items': ['Amber', 'Birch']}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [1], 'date': [1]}, items=[[], [True, True]]))
    assert result.answer and 'There are 2 eligible labels.' in result.answer
    assert '  - Amber [1]' in result.answer and '  - Birch [1]' in result.answer


@pytest.mark.asyncio
async def test_pruning_indices_do_not_hide_substantive_inspection_rejection():
    source, auxiliary = EXAMPLES[0]
    p, payload = setup(source, auxiliary)
    payload['claims'].insert(0, {'text': 'Inspection is Tuesday.', 'evidence': [1]})
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [2], 'date': [2]}, flags=(False, True, True)), trace=trace)
    # The rejected alternative stays substantive: complete retained fields may
    # now be delivered, but only as PARTIAL with the rejection disclosed.
    assert result.answer and source in result.answer and 'Inspection is Tuesday.' not in result.answer
    assert result.partial and not result.scope_complete and result.dropped
    assert trace['lean_pruned_auxiliary_claims'][0]['claim_index'] == 3


@pytest.mark.asyncio
async def test_incomplete_fields_reject_without_auxiliary_pruning():
    source, auxiliary = EXAMPLES[0]
    p, payload = setup(source, auxiliary)
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [1], 'date': []}), trace=trace)
    assert result.answer is None and result.rejection_reason == 'lean_required_scope_incomplete'
    assert 'lean_pruned_auxiliary_claims' not in trace


@pytest.mark.asyncio
async def test_requested_literal_notice_is_retained_as_content():
    source = 'Example data only.'
    p = planned(source, query='Quote the printed disclaimer verbatim.')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORD,
        requested_fields=(RequestedField('notice', 'Printed notice text', True),))))
    payload = {'evidence': [{'source': 1, 'quote': source}],
               'claims': [{'text': source, 'evidence': [1]}], 'status': 'answered', 'missing_fields': []}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'notice': [1]}, flags=(True,)))
    assert result.answer == f'- {source} [1]'
