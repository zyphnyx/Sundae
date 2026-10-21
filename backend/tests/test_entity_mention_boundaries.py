"""ENTITY_MENTION_BOUNDARY_CONFLATION: synthetic harbor and nursery records.

Model replies are mocked: these test contracts and verification, not live NER quality.
"""
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned
from tests.test_reviewer_consistency import response


EXAMPLES = [
    ('HBD', 'Harbor Board (HBD) issued the draft handbook, revision 4.',
     'The draft handbook from HBD is revision 4.'),
    ('NRC', 'Nursery Council (NRC) issued the final procedure, revision 7.',
     'The final procedure from NRC is revision 7.'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('name,source,claim', EXAMPLES)
@pytest.mark.parametrize('repair', [False, True])
async def test_exact_name_boundaries_survive_main_review_and_bounded_repair(monkeypatch, name, source, claim, repair):
    entries = [name, 'Unrelated background'] if repair else [name]
    replies = [json.dumps({'supported': [True], 'entity_mentions': [entries]})]
    if repair:
        replies.append(json.dumps({'entity_mentions': [[name]]}))
    chat = AsyncMock(side_effect=replies)
    monkeypatch.setattr(lean, '_chat', chat)
    trace = {}
    result = await lean.finalize_lean_response(response(claim), planned(source), trace=trace)
    assert result.answer and claim in result.answer and not result.dropped
    assert trace['lean_entity_audit'][0]['unsupported'] == []
    assert chat.await_count == (2 if repair else 1)
    for call in chat.await_args_list:
        prompt = call.args[0][0]['content']
        assert lean._ENTITY_MENTION_BOUNDARY_GUIDANCE in prompt
    if repair:
        request = json.loads(chat.await_args.args[0][1]['content'])
        assert request == {'claims': [claim]}
        assert trace['lean_entity_mention_repair']['attempts'] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('name,source,claim', EXAMPLES)
async def test_misspelled_name_after_boundary_extraction_still_fails(monkeypatch, name, source, claim):
    altered = name + 'x'
    claim = claim.replace(name, altered)
    chat = AsyncMock(return_value=json.dumps({'supported': [True], 'entity_mentions': [[altered]]}))
    monkeypatch.setattr(lean, '_chat', chat)
    trace = {}
    result = await lean.finalize_lean_response(response(claim), planned(source), trace=trace)
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'
    assert trace['lean_entity_audit'][0]['unsupported'] == [altered]


@pytest.mark.asyncio
@pytest.mark.parametrize('name,accepted', [('Draft Safety Board', True), ('Draft Safety Board North', False)])
async def test_official_multiword_names_are_checked_whole(monkeypatch, name, accepted):
    source = 'Draft Safety Board issued the procedure.'
    claim = f'{name} issued the procedure.'
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({
        'supported': [True], 'entity_mentions': [[name]]})))
    result = await lean.finalize_lean_response(response(claim), planned(source))
    assert bool(result.answer) is accepted


@pytest.mark.asyncio
async def test_correct_name_inventory_cannot_override_unsupported_authority(monkeypatch):
    claim = 'Harbor Board approved the procedure.'
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({
        'supported': [False], 'entity_mentions': [['Harbor Board']]})))
    result = await lean.finalize_lean_response(response(claim),
        planned('Harbor Board reviewed the procedure; approval remains pending.'))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'


@pytest.mark.asyncio
async def test_conflated_phrase_is_never_automatically_reduced_to_matching_substring(monkeypatch):
    claim = 'The draft handbook from HBD is revision 4.'
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({
        'supported': [True], 'entity_mentions': [['draft handbook from HBD']]})))
    result = await lean.finalize_lean_response(response(claim), planned(EXAMPLES[0][1]))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'
