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
    quote = lean.LeanQuote(source=1, quote=valid)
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
    quote = lean.LeanQuote(source=1, quote=name)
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
    quote = lean.LeanQuote(source=1, quote=name)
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
    quote = lean.LeanQuote(source=1, quote=', '.join(names))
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
    replies = [json.dumps({"absence_claims": [], 'supported': [True], 'entity_mentions': [entries]})]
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
    chat = AsyncMock(return_value=json.dumps({"absence_claims": [], 'supported': [True], 'entity_mentions': [[altered]]}))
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
        "absence_claims": [],
        'supported': [True], 'entity_mentions': [[name]]})))
    result = await lean.finalize_lean_response(response(claim), planned(source))
    assert bool(result.answer) is accepted


@pytest.mark.asyncio
async def test_correct_name_inventory_cannot_override_unsupported_authority(monkeypatch):
    claim = 'Harbor Board approved the procedure.'
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({
        "absence_claims": [],
        'supported': [False], 'entity_mentions': [['Harbor Board']]})))
    result = await lean.finalize_lean_response(response(claim),
        planned('Harbor Board reviewed the procedure; approval remains pending.'))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'


@pytest.mark.asyncio
async def test_conflated_phrase_is_never_automatically_reduced_to_matching_substring(monkeypatch):
    claim = 'The draft handbook from HBD is revision 4.'
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({
        "absence_claims": [],
        'supported': [True], 'entity_mentions': [['draft handbook from HBD']]})))
    result = await lean.finalize_lean_response(response(claim), planned(EXAMPLES[0][1]))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'


@pytest.mark.asyncio
async def test_e2e_generic_only_repair_mentions_and_prompt_contracts_via_mock_transport(monkeypatch):
    """Generic nouns can filter to an empty inventory. Unsupported echoes and HTTP failures fail closed."""
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    real_async_client = httpx.AsyncClient

    # Case 1: Bilingual generic-noun-only repair through MockTransport must NOT raise SYSTEM_ERROR.
    for source, claim, repair_generic in (
        (
            'ผู้เข้าร่วมต้องลงทะเบียนการประชุมประจำเดือนล่วงหน้าเสมอ',
            'ผู้เข้าร่วมต้องลงทะเบียนการประชุมล่วงหน้าเสมอ',
            ['การประชุม'],
        ),
        (
            'Visitors must register before the laboratory safety meeting begins.',
            'Visitors must register before the safety meeting begins.',
            ['meeting'],
        ),
    ):
        p = planned(source, query='What rule applies?')
        draft_json = unit_draft(claim, [], address='s1.b1')
        calls = 0

        def respond_generic(request: httpx.Request, *, _rg=repair_generic) -> httpx.Response:
            nonlocal calls
            calls += 1
            body = json.loads(request.content)
            required = set(body['format'].get('required', []))
            if 'supported' in required:
                return httpx.Response(200, json={'message': {'content': json.dumps({
                    "absence_claims": [],
                    'supported': [True],
                    'query_satisfied': True,
                    'scope_complete': True,
                    'entities_complete': [True],
                    'entity_mentions': [['OutsideDummyEntity']],
                })}})
            return httpx.Response(200, json={'message': {'content': json.dumps({
                'entity_mentions': [_rg],
            })}})

        transport = httpx.MockTransport(respond_generic)
        monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))

        res = await lean.finalize_lean_response(draft_json, p)
        assert res.answer is not None
        assert claim in res.answer
        assert calls == 2

    # The repair repeats the paraphrase without extracting its names.
    p_fail = planned('Harbor Authority must inspect Pier 4 every Monday.', query='When must Harbor Authority inspect Pier 4?')
    draft_fail = unit_draft('Harbor Authority must inspect Pier 4 weekly.', [], address='s1.b1')

    def respond_echo(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        required = set(body['format'].get('required', []))
        if 'supported' in required:
            return httpx.Response(200, json={'message': {'content': json.dumps({
                "absence_claims": [],
                'supported': [True],
                'query_satisfied': True,
                'scope_complete': True,
                'entities_complete': [True],
                'entity_mentions': [['OutsideDummy']],
            })}})
        return httpx.Response(200, json={'message': {'content': json.dumps({
            'entity_mentions': [['Harbor Authority must inspect Pier 4 weekly']],
        })}})

    transport_echo = httpx.MockTransport(respond_echo)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport_echo, **kwargs))
    trace_echo = {}
    res_echo = await lean.finalize_lean_response(draft_fail, p_fail, trace=trace_echo)
    assert res_echo.answer is None
    assert res_echo.rejection_reason == 'lean_support_review_failed'
    assert trace_echo['lean_final_error']['code'] == 'lean_review_malformed_response'

    def respond_500(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        required = set(body['format'].get('required', []))
        if 'supported' in required:
            return httpx.Response(200, json={'message': {'content': json.dumps({
                "absence_claims": [],
                'supported': [True],
                'query_satisfied': True,
                'scope_complete': True,
                'entities_complete': [True],
                'entity_mentions': [['OutsideDummy']],
            })}})
        return httpx.Response(500, json={'error': 'upstream repair failure'})

    transport_500 = httpx.MockTransport(respond_500)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport_500, **kwargs))
    res_500 = await lean.finalize_lean_response(draft_fail, p_fail)
    assert res_500.answer is None
    assert res_500.rejection_reason == 'lean_support_review_failed'

    # Case 3: Verify updated generation + field_support prompt instructions reach outbound requests cleanly.
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation='extract',
        cardinality='one',
        allow_partial=True,
        requested_fields=(
            RequestedField('version', 'Document version', required=True),
            RequestedField('agency', 'Co-developing agency', required=True),
        ),
    )
    p_spec = replace(planned('Manual v2.0. Co-developed by Metro Institute.', query='What is the version and agency?'),
                     plan=replace(planned('Manual v2.0.', query='What is the version and agency?').plan, answer_spec=spec))
    captured_gen: list[dict] = []

    def respond_gen(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_gen.append(body)
        return httpx.Response(200, json={'message': {'content': json.dumps({
            'claims': [
                {'text': 'Manual version is 2.0.', 'spans': ['s1.b1'], 'entities': []},
                {'text': 'Metro Institute co-developed it.', 'spans': ['s1.b1'], 'entities': ['Metro Institute']},
            ],
            'status': 'answered',
            'missing_fields': [],
        })}})

    transport_gen = httpx.MockTransport(respond_gen)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport_gen, **kwargs))
    await lean.generate_lean_response(p_spec)
    gen_sys_prompt = captured_gen[0]['messages'][0]['content']
    assert 'distinct requested details' in gen_sys_prompt
    assert 'crosses a page header' in gen_sys_prompt

    captured_rev: list[dict] = []

    def respond_rev(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_rev.append(body)
        return httpx.Response(200, json={'message': {'content': json.dumps({
            "absence_claims": [],
            'supported': [True, True],
            'query_satisfied': True,
            'scope_complete': True,
            'entities_complete': [True, True],
            'auxiliary_claims': [],
            'field_support': {'version': [1], 'agency': [2]},
            'entity_mentions': [[], ['Metro Institute']],
        })}})

    transport_rev = httpx.MockTransport(respond_rev)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport_rev, **kwargs))
    raw_two = json.dumps({
        'evidence': [{'source': 1, 'span_id': 's1.b1'}],
        'claims': [
            {'text': 'Manual version is 2.0.', 'evidence': [1], 'entities': []},
            {'text': 'Co-developed by Metro Institute.', 'evidence': [1], 'entities': ['Metro Institute']},
        ],
        'status': 'answered',
        'missing_fields': [],
    })
    res_two = await lean.finalize_lean_response(raw_two, p_spec)
    assert res_two.answer is not None
    assert 'Manual version is 2.0.' in res_two.answer
    assert 'Co-developed by Metro Institute.' in res_two.answer
    rev_sys_prompt = captured_rev[0]['messages'][0]['content']
    assert 'draft.claims[i-1].text itself' in rev_sys_prompt
    assert 'legacy Thai PDF font glyphs' in rev_sys_prompt


@pytest.mark.asyncio
async def test_repair_records_generic_nouns_and_fails_closed_on_span_or_formula_only_outputs(monkeypatch):
    """_sanitize_entity_mentions records skipped generic nouns in ignored[index] and fails closed on span/formula/label-only repair."""
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    # 1. Generic-noun-only repair records skipped entries into ignored[0] rather than silently dropping them.
    p_generic = planned('Visitors must register before the safety meeting begins.', query='What rule applies?')
    d_generic = lean.LeanDraft.model_validate_json(
        unit_draft('Visitors must register before the safety meeting begins.', [], address='s1.b1')
    )
    clean, ignored = await lean._sanitize_entity_mentions(d_generic, [['meeting']])
    assert clean == [[]]
    assert ignored == [['meeting']]

    # 2. Adversarial repair outputs consisting ONLY of span addresses, formulas, or off-claim labels fail closed.
    real_async_client = httpx.AsyncClient
    cases = (
        (
            'Northwind must immediately log inspections under s1.b1.',
            'Northwind must log inspections under s1.b1.',
            ['s1.b1'],
        ),
        (
            'Every quarter the applicable Harbor tariff formula is =A+B.',
            'Harbor tariff formula =A+B applies.',
            ['=A+B'],
        ),
        (
            'Harbor Authority enforces Pier 4 safety rules.',
            'Harbor Authority enforces Pier 4 rules.',
            ['ORGANIZATION'],
        ),
        (
            'Registration is required before the safety meeting begins.',
            'Visitors must register before the safety meeting begins.',
            ['ORGANIZATION', 'meeting'],
        ),
    )
    for source, claim, bad_repair in cases:
        p_case = planned(source, query='What rule applies?')
        d_case = unit_draft(claim, [], address='s1.b1')

        def respond_bad(request: httpx.Request, *, _bad=bad_repair) -> httpx.Response:
            body = json.loads(request.content)
            required = set(body['format'].get('required', []))
            if 'supported' in required:
                return httpx.Response(200, json={'message': {'content': json.dumps({
                    "absence_claims": [],
                    'supported': [True],
                    'query_satisfied': True,
                    'scope_complete': True,
                    'entities_complete': [True],
                    'entity_mentions': [['OutsideDummy']],
                })}})
            return httpx.Response(200, json={'message': {'content': json.dumps({
                'entity_mentions': [_bad],
            })}})

        transport = httpx.MockTransport(respond_bad)
        monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
        trace_bad: dict = {}
        res = await lean.finalize_lean_response(d_case, p_case, trace=trace_bad)
        assert res.answer is None
        assert res.rejection_reason == 'lean_support_review_failed'
        assert trace_bad['lean_final_error']['code'] == 'lean_review_malformed_response'


@pytest.mark.asyncio
@pytest.mark.parametrize('query,source,claim,mention', [
    (
        'มปพ. ได้พัฒนาระบบใดเพื่อบริการชุมชน?',
        'แอปพลิเคชันเรือนไม้ได้รับการพัฒนาสู่ระบบบริการกลางเพื่อชุมชน',
        'มปพ. ได้พัฒนาระบบเรือนไม้เพื่อบริการชุมชน',
        'มปพ.',
    ),
    (
        'ร่างมาตรฐาน มปพ. ว่าด้วยการจัดเก็บเมล็ดพันธุ์เป็นฉบับใด?',
        'เอกสารฉบับนี้เป็นฉบับที่ 3 สำหรับการจัดเก็บเมล็ดพันธุ์',
        'ร่างมาตรฐาน มปพ. เป็นฉบับที่ 3',
        'มปพ.',
    ),
    (
        'ตามประกาศ อ.ก.พ. กำหนดให้ยื่นแบบฟอร์มเมื่อใด?',
        'ให้ยื่นแบบฟอร์มภายใน 15 วันนับแต่วันที่รับหนังสือ',
        'อ.ก.พ. กำหนดให้ยื่นแบบฟอร์มภายใน 15 วัน',
        'อ.ก.พ.',
    ),
    (
        'What revision did HBD issue for pier access?',
        'The harbor handbook revision 4 governs pier access.',
        'HBD issued pier access revision 4.',
        'HBD',
    ),
    (
        'Which charter rules apply under UN shipping policy?',
        'Vessel manifests must be filed 24 hours prior to entry.',
        'Under UN policy, vessel manifests must be filed 24 hours prior to entry.',
        'UN',
    ),
])
async def test_short_unframed_request_acronym_echo_passes_end_to_end(
    monkeypatch, query, source, claim, mention,
):
    """SHORT_UNFRAMED_REQUEST_ENTITY_ECHO: bounded 2-3 char request acronyms survive audit."""
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    captured = []
    real_async_client = httpx.AsyncClient

    def respond_ok(request: httpx.Request) -> httpx.Response:
        req = json.loads(request.content)
        captured.append(req)
        return httpx.Response(200, json={'message': {'content': json.dumps({
            "absence_claims": [],
            'supported': [True],
            'field_support': {'definition': [1]},
            'query_satisfied': True,
            'scope_complete': True,
            'entities_complete': [True],
            'entity_mentions': [[mention]],
            'auxiliary_claims': [],
            'auxiliary_drops': [],
        })}})

    transport = httpx.MockTransport(respond_ok)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    trace = {}
    p = definition_request(source, query)
    result = await lean.finalize_lean_response(unit_draft(claim, [], address='s1.b1'), p, trace=trace)
    assert len(captured) == 1
    assert captured[0]['options']['temperature'] == 0.0
    assert 'properties' in captured[0]['format']
    assert result.answer and claim in result.answer
    assert trace['lean_entity_audit'][0]['unsupported'] == []
    assert mention in trace['lean_entity_audit'][0]['question_echo_mentions']


@pytest.mark.asyncio
@pytest.mark.parametrize('query,header,body,claim,mention', [
    (
        'มปพ. ได้พัฒนาระบบใดเพื่อบริการชุมชน?',
        'ประกาศ มปพ.',
        'แอปพลิเคชันเรือนไม้ได้รับการพัฒนาสู่ระบบบริการกลางเพื่อชุมชน',
        'มปพ. ได้พัฒนาระบบเรือนไม้เพื่อบริการชุมชน',
        'มปพ.',
    ),
    (
        'What revision did HBD issue for pier access?',
        'HBD Bulletin',
        'The harbor handbook revision 4 governs pier access.',
        'HBD issued pier access revision 4.',
        'HBD',
    ),
])
async def test_short_unframed_generator_entity_outside_cited_unit_survives_via_request_echo(
    monkeypatch, query, header, body, claim, mention,
):
    """Generator entity present in parent header & question passes review audit even if omitted in body unit."""
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    captured = []
    real_async_client = httpx.AsyncClient

    def respond_ok(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={'message': {'content': json.dumps({
            "absence_claims": [],
            'supported': [True],
            'field_support': {'definition': [1]},
            'query_satisfied': True,
            'scope_complete': True,
            'entities_complete': [True],
            'entity_mentions': [[]],
            'auxiliary_claims': [],
            'auxiliary_drops': [],
        })}})

    transport = httpx.MockTransport(respond_ok)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    trace = {}
    p = definition_request(f'{header}\n\n{body}', query)
    result = await lean.finalize_lean_response(unit_draft(claim, [mention], address='s1.b2'), p, trace=trace)
    assert len(captured) == 1
    assert captured[0]['options']['temperature'] == 0.0
    assert result.answer and claim in result.answer
    assert trace['lean_entity_audit'][0]['unsupported'] == []
    assert trace['lean_entity_audit'][0]['question_echo_mentions'] == [mention]


@pytest.mark.asyncio
@pytest.mark.parametrize('query,source,claim,mention', [
    (
        'หน่วยงาน ขมปพ. ประกาศกฎนี้เมื่อใด?',
        'ประกาศกฎนี้มีผลตั้งแต่วันที่ 1 เมษายนเป็นต้นไป',
        'มปพ. ประกาศกฎนี้ตั้งแต่วันที่ 1 เมษายน',
        'มปพ.',
    ),
    (
        'ตามกฎบัตรแปลงเมฆ วงจรดูแลคืออะไร?',
        'รอบการตรวจสอบกำหนดไว้ทุกเดือน',
        'เมฆกำหนดรอบการตรวจสอบทุกเดือน',
        'เมฆ',
    ),
    (
        'What revision did UHBD issue for pier access?',
        'The harbor handbook revision 4 governs pier access.',
        'HBD issued pier access revision 4.',
        'HBD',
    ),
    (
        'What are the rules for harbor workers?',
        'Workers must wear reflective vests at night.',
        'For workers must wear reflective vests at night.',
        'For',
    ),
])
async def test_short_unframed_substring_or_stopword_is_rejected_end_to_end(
    monkeypatch, query, source, claim, mention,
):
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    captured = []
    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda req: (
        captured.append(json.loads(req.content))
        or httpx.Response(200, json={'message': {'content': json.dumps({
            "absence_claims": [],
            'supported': [True],
            'field_support': {'definition': [1]},
            'query_satisfied': True,
            'scope_complete': True,
            'entities_complete': [True],
            'entity_mentions': [[mention]],
            'auxiliary_claims': [],
            'auxiliary_drops': [],
        })}})
    ))
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    trace = {}
    result = await lean.finalize_lean_response(
        unit_draft(claim, [], address='s1.b1'),
        definition_request(source, query),
        trace=trace,
    )
    assert len(captured) == 1
    assert result.answer is None
    assert result.rejection_reason == 'lean_claim_unsupported'
    assert mention in trace['lean_entity_audit'][0]['unsupported']


@pytest.mark.asyncio
async def test_short_unframed_echo_cannot_override_negative_reviewer_verdict(monkeypatch):
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={'message': {'content': json.dumps({
        "absence_claims": [],
        'supported': [False],
        'field_support': {'definition': []},
        'entity_mentions': [['มปพ.']],
    })}}))
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    result = await lean.finalize_lean_response(
        unit_draft('มปพ. กำหนดเกณฑ์นี้ไว้แล้ว', [], address='s1.b1'),
        definition_request('กำหนดเกณฑ์นี้ไว้แล้ว', 'มปพ. กำหนดเกณฑ์ไว้อย่างไร'),
    )
    assert result.answer is None
    assert result.rejection_reason == 'lean_claim_unsupported'


@pytest.mark.asyncio
@pytest.mark.parametrize('query,subject,head,framed_tail,fact', [
    (
        'What does Harbor Officer under Regional Ordinance mean?',
        'Harbor Officer under Regional Ordinance',
        'Harbor Officer',
        'under Regional Ordinance',
        'Safety inspections must be logged daily before dusk.',
    ),
    (
        'ผู้กำกับดูแล ในเขตบริหารส่วนภูมิภาค หมายความว่าอย่างไร',
        'ผู้กำกับดูแล ในเขตบริหารส่วนภูมิภาค',
        'ผู้กำกับดูแล',
        'ในเขตบริหารส่วนภูมิภาค',
        'ต้องบันทึกการตรวจสอบประจำวันก่อนพลบค่ำ',
    ),
    (
        'ผู้กำกับดูแลในเขตบริหารส่วนภูมิภาค หมายความว่าอย่างไร',
        'ผู้กำกับดูแลในเขตบริหารส่วนภูมิภาค',
        'ผู้กำกับดูแล',
        'ในเขตบริหารส่วนภูมิภาค',
        'ต้องบันทึกการตรวจสอบประจำวันก่อนพลบค่ำ',
    ),
    (
        'According to Code A, under Regional Ordinance, define Harbor Officer.',
        None,
        'Harbor Officer',
        'under Regional Ordinance',
        'Harbor Officer oversees daily safety inspections.',
    ),
    (
        'ตามระเบียบ ก, ในเขตบริหารส่วนภูมิภาค, นิยามผู้กำกับดูแลคืออะไร',
        None,
        'ผู้กำกับดูแล',
        'ในเขตบริหารส่วนภูมิภาค',
        'ผู้กำกับดูแลรับผิดชอบการตรวจสอบความปลอดภัยประจำวัน',
    ),
])
async def test_framed_trailing_scope_and_multiclause_echoes_pass_end_to_end(
    monkeypatch, query, subject, head, framed_tail, fact,
):
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    captured = []
    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda req: (
        captured.append(json.loads(req.content))
        or httpx.Response(200, json={'message': {'content': json.dumps({
            "absence_claims": [],
            'supported': [True],
            'field_support': {'definition': [1]},
            'query_satisfied': True,
            'scope_complete': True,
            'entities_complete': [True],
            'entity_mentions': [[head, framed_tail]],
            'auxiliary_claims': [],
            'auxiliary_drops': [],
        })}})
    ))
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    claim = f'{head} {framed_tail}: {fact}'
    source = f'{head}: {fact}'
    trace = {}
    scope = {'subject': subject} if subject else {}
    result = await lean.finalize_lean_response(
        unit_draft(claim, [], address='s1.b1'),
        definition_request(source, query, scope),
        trace=trace,
    )
    assert len(captured) == 1
    assert captured[0]['format']['type'] == 'object'
    assert captured[0]['options']['temperature'] == 0.0
    user_payload = json.loads(captured[0]['messages'][1]['content'])
    assert user_payload['request']['question']
    assert user_payload['request']['answer_specification']['requested_fields'][0]['description']
    assert user_payload['draft']['evidence']
    assert result.answer
    assert result.rejection_reason is None
    assert framed_tail in trace['lean_entity_audit'][0]['question_echo_mentions']


@pytest.mark.asyncio
@pytest.mark.parametrize('subject,framed_partial,head', [
    ('Harbor Officer under Regional Ordinance', 'under Regional', 'Harbor Officer'),
    ('ผู้กำกับดูแล ในกฎบัตรสวนสนเหนือ', 'ในกฎบัตรสวน', 'ผู้กำกับดูแล'),
    ('ผู้กำกับดูแลภายในส่วนบริหาร', 'ในส่วนบริหาร', 'ผู้กำกับดูแล'),
    ('ผู้กำกับดูแล ในเขตพัฒนาพิเศษ (ตอนเหนือ)', 'ในเขตพัฒนาพิเศษ', 'ผู้กำกับดูแล'),
])
async def test_framed_trailing_truncation_or_internal_word_remains_rejected(
    monkeypatch, subject, framed_partial, head,
):
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={'message': {'content': json.dumps({
        "absence_claims": [],
        'supported': [True],
        'field_support': {'definition': [1]},
        'query_satisfied': True,
        'scope_complete': True,
        'entities_complete': [True],
        'entity_mentions': [[head, framed_partial]],
        'auxiliary_claims': [],
        'auxiliary_drops': [],
    })}}))
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    fact = 'Inspection records are maintained daily.'
    trace = {}
    result = await lean.finalize_lean_response(
        unit_draft(f'{head} {framed_partial}: {fact}', [], address='s1.b1'),
        definition_request(f'{head}: {fact}', f'{subject} คืออะไร', {'subject': subject}),
        trace=trace,
    )
    assert result.answer is None
    assert result.rejection_reason == 'lean_claim_unsupported'
    assert framed_partial in trace['lean_entity_audit'][0]['unsupported']


@pytest.mark.asyncio
async def test_framed_trailing_echo_cannot_override_negative_reviewer_verdict(monkeypatch):
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={'message': {'content': json.dumps({
        "absence_claims": [],
        'supported': [False],
        'field_support': {'definition': []},
        'entity_mentions': [['ผู้กำกับดูแล', 'ในเขตบริหารส่วนภูมิภาค']],
    })}}))
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    result = await lean.finalize_lean_response(
        unit_draft('ผู้กำกับดูแล ในเขตบริหารส่วนภูมิภาค: มีหน้าที่ตรวจตรา', [], address='s1.b1'),
        definition_request(
            'ผู้กำกับดูแลมีหน้าที่ตรวจตรา',
            'ผู้กำกับดูแล ในเขตบริหารส่วนภูมิภาค หมายความว่าอย่างไร',
            {'subject': 'ผู้กำกับดูแล ในเขตบริหารส่วนภูมิภาค'},
        ),
    )
    assert result.answer is None
    assert result.rejection_reason == 'lean_claim_unsupported'


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,wrapper,target', [
    (
        'Project Horizon handles registration; key system components cover intake and billing.',
        'The key system supporting Project Horizon includes HarborDesk and BeaconPay.',
        'key system supporting Project Horizon',
        'Project Horizon',
    ),
    (
        'ระบบหลักครอบคลุมการลงทะเบียน โครงการพัฒนาสายหมอกให้บริการประชาชน',
        'มาตรการสำคัญที่รองรับโครงการพัฒนาสายหมอก ได้แก่ โครงการพัฒนาสายหมอก',
        'มาตรการสำคัญที่รองรับโครงการพัฒนาสายหมอก',
        'พัฒนาสายหมอก',
    ),
])
@pytest.mark.parametrize('via_repair', [True, False])
async def test_redundant_clause_wrapper_suppressed_end_to_end_when_target_kept(
    monkeypatch, source, claim, wrapper, target, via_repair,
):
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    captured = []
    real_async_client = httpx.AsyncClient

    def handle_request(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        captured.append(body)
        required = set(body['format'].get('required', []))
        if 'supported' in required:
            mentions = [[wrapper, 'OutsideAlias']] if via_repair else [[wrapper, target]]
            return httpx.Response(200, json={'message': {'content': json.dumps({
                "absence_claims": [],
                'supported': [True],
                'field_support': {'definition': [1]},
                'query_satisfied': True,
                'scope_complete': True,
                'entities_complete': [True],
                'entity_mentions': mentions,
                'auxiliary_claims': [],
                'auxiliary_drops': [],
            })}})
        return httpx.Response(200, json={'message': {'content': json.dumps({
            'entity_mentions': [[wrapper, target]],
        })}})

    transport = httpx.MockTransport(handle_request)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    trace = {}
    result = await lean.finalize_lean_response(
        unit_draft(claim, [], address='s1.b1'),
        definition_request(source, f'Explain {target} components'),
        trace=trace,
    )
    expected_calls = 2 if via_repair else 1
    assert len(captured) == expected_calls
    for req_body in captured:
        assert req_body['options']['temperature'] == 0.0
        assert 'preceding generic category and relative/purpose phrase' in req_body['messages'][0]['content']
        assert 'numbered section/part headings' in req_body['messages'][0]['content']
        assert 'กลไกที่รองรับ X' in req_body['messages'][0]['content']
    assert result.answer
    assert result.rejection_reason is None
    assert target in trace['lean_entity_audit'][0]['mentions']
    assert wrapper in trace['lean_entity_audit'][0]['ignored_mentions']


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,wrapper,extra_mentions', [
    (
        'Project Horizon handles registration; HarborDesk serves intake.',
        'The key system supporting Fake Citadel uses HarborDesk.',
        'key system supporting Fake Citadel',
        ['HarborDesk'],
    ),
    (
        'ระบบหลักครอบคลุมการลงทะเบียน โครงการพัฒนาสายหมอกให้บริการประชาชน',
        'มาตรการสำคัญที่รองรับโครงการลวงโลกใช้งานระบบพัฒนาสายหมอก',
        'มาตรการสำคัญที่รองรับโครงการลวงโลก',
        ['พัฒนาสายหมอก'],
    ),
    (
        'Project Horizon oversees registration.',
        'Harbor Authority supporting Project Horizon runs intake.',
        'Harbor Authority supporting Project Horizon',
        ['Project Horizon'],
    ),
])
async def test_clause_wrapper_with_unextracted_target_or_proper_head_stays_rejected(
    monkeypatch, source, claim, wrapper, extra_mentions,
):
    import httpx
    from tests.test_lean_unit_citations import unit_draft

    captured = []
    real_async_client = httpx.AsyncClient

    def handle_request(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        captured.append(body)
        required = set(body['format'].get('required', []))
        if 'supported' in required:
            return httpx.Response(200, json={'message': {'content': json.dumps({
                "absence_claims": [],
                'supported': [True],
                'field_support': {'definition': [1]},
                'query_satisfied': True,
                'scope_complete': True,
                'entities_complete': [True],
                'entity_mentions': [[wrapper, 'OutsideAlias']],
                'auxiliary_claims': [],
                'auxiliary_drops': [],
            })}})
        return httpx.Response(200, json={'message': {'content': json.dumps({
            'entity_mentions': [[wrapper, *extra_mentions]],
        })}})

    transport = httpx.MockTransport(handle_request)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    trace = {}
    result = await lean.finalize_lean_response(
        unit_draft(claim, [], address='s1.b1'),
        definition_request(source, 'What systems apply?'),
        trace=trace,
    )
    assert len(captured) == 2
    assert result.answer is None
    assert result.rejection_reason == 'lean_claim_unsupported'
    assert wrapper in trace['lean_entity_audit'][0]['unsupported']
