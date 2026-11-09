"""ENTITY_MENTION_BOUNDARY_CONFLATION: synthetic harbor and nursery records.

Model replies are mocked: these test contracts and verification, not live NER quality.
"""
import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned
from tests.test_reviewer_consistency import response
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField, SemanticConstraint


def definition_request(source, query, scope=None):
    p = planned(source, query=query)
    spec = AnswerSpecification(AnswerShape.RECORD, operation='extract',
        requested_fields=(RequestedField('definition', 'Requested definition', required=True),),
        scope=scope or {}, allow_partial=False)
    return replace(p, plan=replace(p.plan, answer_spec=spec))


@pytest.mark.asyncio
@pytest.mark.parametrize('names,fragment,prefix,suffix', [
    (['Cedar Circle', 'Willow Collective', 'Maple Union', 'Pine Council'],
     'Willow Collective, Maple Uni', 'The orchard stewards are ',
     ' and are responsible for routine care, equipment inspection, and safe daily access to the orchard.'),
    (['กลุ่มสายหมอก', 'สภาสวนสน', 'สมาคมใบเฟิร์น', 'คณะทุ่งหญ้า'],
     'สภาสวนสน, สมาคมใบเฟ', 'ผู้ดูแลแปลงคือ ',
     ' และมีหน้าที่ดูแลการเปิดพื้นที่ การตรวจอุปกรณ์ และการจัดกิจกรรมในแปลงอย่างปลอดภัยตามหน้าที่ของแต่ละกลุ่ม'),
])
async def test_repaired_list_fragment_is_ignored_but_names_still_audited(monkeypatch, names, fragment, prefix, suffix):
    claim = prefix + ', '.join(names) + suffix
    source = '\n'.join(names)
    repair = AsyncMock(return_value=json.dumps({'entity_mentions': [names]}))
    monkeypatch.setattr(lean, '_chat', repair)
    initial = [claim[:int(len(claim) * .7)], fragment, claim[-int(len(claim) * .7):]]
    trace = {}
    result = await lean.finalize_lean_response(response(claim),
        definition_request(source, 'Define the orchard stewards.'), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            field_support={'definition': [1]}, entity_mentions=[initial])))
    repair.assert_awaited_once()
    assert result.answer and trace['lean_entity_audit'][0]['unsupported'] == []
    assert fragment in trace['lean_entity_audit'][0]['ignored_mentions']
    assert all(name in trace['lean_entity_audit'][0]['mentions'] for name in names)


@pytest.mark.asyncio
@pytest.mark.parametrize('title,framed,query', [
    ('Orchard Charter', 'In Orchard Charter', 'According to Orchard Charter, define the care cycle.'),
    ('กฎบัตรแปลงเมฆ', 'ในกฎบัตรแปลงเมฆ', 'ตามกฎบัตรแปลงเมฆวงจรดูแลคืออะไร'),
])
@pytest.mark.parametrize('scope_key', [None, 'document', 'document_edition_reference'])
async def test_framed_request_title_survives_entity_repair(monkeypatch, title, framed, query, scope_key):
    fact = 'The care cycle is a repeating inspection process.'
    claim = framed + ': ' + fact
    repair = AsyncMock(return_value=json.dumps({'entity_mentions': [[framed]]}))
    monkeypatch.setattr(lean, '_chat', repair)
    trace = {}
    p = definition_request(fact, query if scope_key is None else 'Define the care cycle.',
                           {scope_key: title} if scope_key else {})
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[
        replace(parent, document_name=title) for parent in p.rag_result.parent_chunks]))
    result = await lean.finalize_lean_response(response(claim), p, trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            field_support={'definition': [1]}, entity_mentions=[['Outside inventory']])))
    assert result.answer
    assert trace['lean_entity_audit'][0]['question_echo_mentions'] == [framed]


@pytest.mark.asyncio
@pytest.mark.parametrize('title,framed,phrase', [
    ('Orchard Charter', 'In Orchard Charter', 'local orchard branch'),
    ('กฎบัตรแปลงเมฆ', 'ในกฎบัตรแปลงเมฆ', 'ส่วนดูแลแปลงย่อย'),
])
@pytest.mark.parametrize('qualifier_only', [False, True])
async def test_framed_title_and_unframed_scope_qualifier_echoes(title, framed, phrase, qualifier_only):
    fact = 'The care cycle is a repeating inspection process.'
    p = definition_request(fact, 'Define the care cycle.',
                           {'document': title, **({} if qualifier_only else {'subject': 'Unit: ' + phrase})})
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[
        replace(parent, document_name=title) for parent in p.rag_result.parent_chunks]))
    if qualifier_only:
        spec = replace(p.plan.answer_spec, qualifiers=(
            SemanticConstraint('qualifier', 'unit', phrase, 'Requested unit'),))
        p = replace(p, plan=replace(p.plan, answer_spec=spec))
    trace = {}
    result = await lean.finalize_lean_response(response(framed + ', ' + phrase + ': ' + fact),
        p, trace=trace, review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            field_support={'definition': [1]}, entity_mentions=[[framed, phrase]])))
    assert result.answer
    assert trace['lean_entity_audit'][0]['question_echo_mentions'] == [framed, phrase]


@pytest.mark.asyncio
@pytest.mark.parametrize('framed,query', [
    ('In Phantom Charter', 'According to Orchard Charter, define the care cycle.'),
    ('In Cedar', 'According to Cedarwood Charter, define the care cycle.'),
    ('In Cedarwood', 'According to Cedarwood Charter, define the care cycle.'),
    ('According to Cedarwood', 'According to Cedarwood Charter, define the care cycle.'),
    ('ในกฎบัตรสวน', 'ตามกฎบัตรสวนสนเหนือวงจรดูแลคืออะไร'),
    ('ในกฎบัตรสมมติ', 'ตามกฎบัตรแปลงเมฆวงจรดูแลคืออะไร'),
])
async def test_framed_invented_entity_is_still_rejected(monkeypatch, framed, query):
    fact = 'The care cycle is a repeating inspection process.'
    trace = {}
    result = await lean.finalize_lean_response(response(framed + ': ' + fact),
        definition_request(fact, query), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            field_support={'definition': [1]}, entity_mentions=[[framed]])))
    assert result.rejection_reason == 'lean_claim_unsupported'
    assert trace['lean_entity_audit'][0]['unsupported'] == [framed]


@pytest.mark.asyncio
@pytest.mark.parametrize('backed,unbacked', [('Cedar Circle', 'Shadow Guild'),
                                           ('กลุ่มสายหมอก', 'คณะเงาลวง')])
async def test_repair_cannot_erase_distinct_unbacked_name_alongside_echo(monkeypatch, backed, unbacked):
    claim = f'{backed}, {unbacked} are the orchard stewards and are responsible for safe access.'
    repair = AsyncMock(return_value=json.dumps({'entity_mentions': [[backed]]}))
    monkeypatch.setattr(lean, '_chat', repair)
    trace = {}
    result = await lean.finalize_lean_response(response(claim),
        definition_request(backed, 'Define the orchard stewards.'), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            field_support={'definition': [1]}, entity_mentions=[[unbacked, claim]])))
    assert result.rejection_reason == 'lean_claim_unsupported'
    assert unbacked in trace['lean_entity_audit'][0]['unsupported']


@pytest.mark.parametrize('entry,names,claim', [
    ('Cedar Circle, Maple', ['Cedar Circle', 'Maple Union'],
     'Cedar Circle, Maple are stewards. Maple Union is elsewhere.'),
    ('สภาสวนสน, สมาคมใบ', ['สภาสวนสน', 'สมาคมใบเฟิร์น'],
     'สภาสวนสน, สมาคมใบ เป็นผู้ดูแล ส่วนสมาคมใบเฟิร์นอยู่อีกพื้นที่'),
    ('Cedar', ['Cedar Circle'], 'Cedar and Cedar Circle are distinct groups.'),
])
def test_complete_local_name_is_not_erased_by_a_longer_repaired_name(entry, names, claim):
    assert not lean._superseded_entity_fragment(entry, names, claim)


@pytest.mark.parametrize('title,partial,framed', [
    ('Cedarwood Charter', 'In Cedarwood', 'In Cedarwood Charter'),
    ('กฎบัตรสวนสนเหนือ', 'ในกฎบัตรสวน', 'ในกฎบัตรสวนสนเหนือ'),
])
def test_explicit_identity_requires_the_entire_name(title, partial, framed):
    assert lean._request_entity_echo(framed, [], [title])
    assert not lean._request_entity_echo(partial, [], [title])


@pytest.mark.parametrize('mention', ['In Ox', 'Inside Orchard Charter', 'ในก', 'In Phantom Charter'])
def test_framing_normalization_requires_nontrivial_request_match(mention):
    assert not lean._request_entity_echo(mention, ['according to orchard charter', 'ตามกฎบัตรแปลงเมฆ'])


@pytest.mark.parametrize('mention,request_text', [
    ('Under Orchard Charter', 'According to Orchard Charter'),
    ('According to Orchard Charter', 'In Orchard Charter'),
    ('Per Orchard Charter', 'Under Orchard Charter'),
    ('ตามกฎบัตรแปลงเมฆ', 'ในกฎบัตรแปลงเมฆ'),
    ('จากกฎบัตรแปลงเมฆ', 'ตามกฎบัตรแปลงเมฆ'),
    ('ภายใต้กฎบัตรแปลงเมฆ', 'จากกฎบัตรแปลงเมฆ'),
])
def test_generic_framing_variants_match_request_identity(mention, request_text):
    assert lean._request_entity_echo(mention, [lean._quote_match_key(request_text)])


@pytest.mark.asyncio
async def test_request_title_echo_cannot_override_negative_reviewer_verdict():
    fact = 'The care cycle is a repeating inspection process.'
    result = await lean.finalize_lean_response(response('In Orchard Charter: ' + fact),
        definition_request(fact, 'According to Orchard Charter, define the care cycle.'),
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[False],
            field_support={'definition': []}, entity_mentions=[['In Orchard Charter']])))
    assert result.rejection_reason == 'lean_claim_unsupported'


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
