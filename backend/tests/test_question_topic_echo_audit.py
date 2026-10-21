"""QUESTION_TOPIC_ECHO_AUDIT: independent harbor and nursery records."""
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned
from tests.test_reviewer_consistency import response


EXAMPLES = [
    ('draft handbook HBD', 'HBD issued the handbook, revision 4.', 'draft handbook HBD is revision 4.'),
    ('final procedure NRC', 'NRC issued the procedure, revision 7.', 'final procedure NRC is revision 7.'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('topic,source,claim', EXAMPLES)
@pytest.mark.parametrize('context', ['original_query', 'standalone_query', 'subject', 'organization', 'entity'])
async def test_supported_question_topic_echo_retains_required_property(topic, source, claim, context):
    # Explicit organization/entity scopes also require independent parent
    # ownership proof. Keep it outside the cited property unit.
    parent = source + f'\n\nRecord scope: {topic}.' if context in ('organization', 'entity') else source
    p = planned(parent, query='Which revision?')
    spec = AnswerSpecification(AnswerShape.RECORD,
        requested_fields=(RequestedField('revision', 'Revision', True),),
        scope={context: topic} if context in ('subject', 'organization', 'entity') else {})
    updates = {'answer_spec': spec}
    if context.endswith('query'):
        updates[context] = f'Which revision is {topic}?'
    p = replace(p, plan=replace(p.plan, **updates))
    trace = {}
    result = await lean.finalize_lean_response(response(claim), p, trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            entity_mentions=[[topic]], field_support={'revision': [1]})))
    assert result.answer and not result.partial and not result.dropped
    assert trace['lean_entity_audit'][0]['unsupported'] == []
    assert trace['lean_entity_audit'][0]['question_echo_mentions'] == [topic]


@pytest.mark.asyncio
@pytest.mark.parametrize('actual,altered', [('Iris Vale', 'Iris Valex'), ('Elena', 'Elina'),
                                           ('Harbor Board', 'Invented Registry')])
async def test_non_echoed_invented_or_changed_name_still_fails(actual, altered):
    trace = {}
    result = await lean.finalize_lean_response(response(f'{altered} issues the handbook.'),
        planned(f'{actual} issues the handbook.', query=f'What does {actual} issue?'), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[altered]])))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'
    assert trace['lean_entity_audit'][0]['unsupported'] == [altered]


@pytest.mark.asyncio
@pytest.mark.parametrize('topic,source,claim', EXAMPLES)
async def test_question_echo_cannot_override_reviewer_rejection(topic, source, claim):
    trace = {}
    result = await lean.finalize_lean_response(response(claim),
        planned(source, query=f'Which revision is {topic}?'), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[False], entity_mentions=[[topic]])))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'
    assert 'question_echo_mentions' not in trace['lean_entity_audit'][0]


@pytest.mark.asyncio
async def test_query_topic_does_not_exempt_an_additional_unsupported_name():
    topic = 'draft handbook HBD'
    result = await lean.finalize_lean_response(response(f'{topic} was issued by Invented Registry.'),
        planned('HBD issued the handbook.', query=f'Who issued {topic}?'),
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            entity_mentions=[[topic, 'Invented Registry']])))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'
