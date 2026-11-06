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
@pytest.mark.parametrize('claim,valid,invalid', [
    ('ศูนย์ท่าเรือเปิดวันจันทร์', 'ศูนย์ท่าเรือ', 'ศูนย์ท่าเรือกรุงเทพ'),
    ('สภาสวนเปิดวันอังคาร', 'สภาสวน', 'สภาสวนเชียงใหม่'),
])
async def test_repair_rejects_invented_candidate_even_with_valid_name(monkeypatch, claim, valid, invalid):
    quote = lean.LeanQuote(source=1, quote=claim)
    draft = lean.LeanDraft(status='answered', missing_fields=[], evidence=[quote],
                           claims=[lean.LeanClaim(text=claim, evidence=[1], entities=[])])
    candidates = [invalid, valid]
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({'entity_mentions': [candidates]})))
    trace = {}
    with pytest.raises(ValueError, match='lean_review_malformed_response'):
        await lean._sanitize_entity_mentions(draft, [[invalid]], trace=trace)
    assert trace['lean_entity_mention_repair']['status'] == 'failed_closed'


@pytest.mark.asyncio
@pytest.mark.parametrize('name,claim', [
    ('Iris', 'Iris is the orchard manager every Tuesday.'),
    ('Owen', 'Owen is the harbor inspector every Thursday.'),
])
async def test_repair_keeps_valid_name_alongside_clause_echo(monkeypatch, name, claim):
    quote = lean.LeanQuote(source=1, quote=claim)
    draft = lean.LeanDraft(status='answered', missing_fields=[], evidence=[quote],
                           claims=[lean.LeanClaim(text=claim, evidence=[1], entities=[])])
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({'entity_mentions': [[claim, name]]})))
    trace = {}
    clean, _ = await lean._sanitize_entity_mentions(draft, [['InventedName']], trace=trace)
    assert clean == [[name]]
    assert trace['lean_entity_mention_repair']['status'] == 'extracted'


@pytest.mark.asyncio
@pytest.mark.parametrize('name,source', [('Mira', 'Lena manages the harbor.'),
                                         ('Orin', 'Nora manages the nursery.')])
async def test_failed_repair_records_protocol_error(monkeypatch, name, source):
    claim = f'{name} manages the facility.'
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({'entity_mentions': [['Invented Name']]})))
    trace = {}
    result = await lean.finalize_lean_response(response(claim), planned(source), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[['Outside Name']])))
    assert result.rejection_reason == 'lean_support_review_failed'
    assert trace['lean_final_error']['code'] == 'lean_review_malformed_response'


@pytest.mark.asyncio
@pytest.mark.parametrize('name,claim,label', [
    ('Iris', 'Iris is the orchard manager.', 'person/organization'),
    ('Owen', 'Owen is the harbor inspector.', 'องค์กร/สกุลเงิน'),
])
async def test_repair_discards_entity_type_labels_before_claim_check(monkeypatch, name, claim, label):
    quote = lean.LeanQuote(source=1, quote=claim)
    draft = lean.LeanDraft(status='answered', missing_fields=[], evidence=[quote],
                           claims=[lean.LeanClaim(text=claim, evidence=[1], entities=[])])
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({'entity_mentions': [[label, name]]})))
    clean, _ = await lean._sanitize_entity_mentions(draft, [['Outside Name']])
    assert clean == [[name]]


def test_slash_in_proper_name_is_not_a_category_label():
    assert not lean._is_entity_type_label('AC/DC')


@pytest.mark.asyncio
async def test_repair_caps_merged_entities_at_32(monkeypatch):
    names = [f'Name{index:02d}' for index in range(33)]
    claim = ' '.join(names)
    quote = lean.LeanQuote(source=1, quote=claim)
    draft = lean.LeanDraft(status='answered', missing_fields=[], evidence=[quote],
                           claims=[lean.LeanClaim(text=claim, evidence=[1], entities=[])])
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({'entity_mentions': [names]})))
    clean, _ = await lean._sanitize_entity_mentions(draft, [['AbsentName']])
    assert clean == [names[:32]]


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
