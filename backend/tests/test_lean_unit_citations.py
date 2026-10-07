"""UNIT_ID_CITATION: workshop and Thai nursery, no evaluation-derived text."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport

EXAMPLES = [
    ('Workshop supervisor Nora permits 7 visitors except during maintenance.',
     'Nora permits 7 visitors except during maintenance.', ['Nora']),
    ('ผู้ดูแลแปลงสมุนไพรชื่อมาลี อนุญาตให้เข้าชม ๗ คน ยกเว้นขณะซ่อมบำรุง',
     'มาลีอนุญาตให้เข้าชม 7 คน ยกเว้นขณะซ่อมบำรุง', ['มาลี']),
]

def unit_draft(text, entities, *, source=1, address='s1.b1', status='answered'):
    return json.dumps({'evidence':[{'source':source,'span_id':address}],
        'claims':[{'text':text,'evidence':[1],'entities':entities}],
        'status':status,'missing_fields':[]},ensure_ascii=False)

def unit_review(*supported, entities_complete=None, complete=True):
    payload={'supported':list(supported),'query_satisfied':True,'scope_complete':complete,
        'entities_complete':list(supported) if entities_complete is None else entities_complete}
    return AsyncMock(return_value=SimpleNamespace(**payload,model_dump=lambda:payload))

@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,entities',EXAMPLES)
async def test_unit_ids_need_no_model_quote_and_server_materializes_exact_unit(source,claim,entities):
    review=unit_review(True)
    result=await lean.finalize_lean_response(unit_draft(claim,entities),planned(source),review_fn=review)
    assert result.answer and claim in result.answer
    evidence=review.await_args.args[1].evidence
    assert [(q.source,q.span_id,q.quote) for q in evidence]==[(1,'s1.b1',source)]

@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,entities',EXAMPLES)
async def test_one_character_entity_change_and_wrong_numbers_refuse_before_review(source,claim,entities):
    changed_name=entities[0][:-1]+('า' if entities[0]=='มาลี' else 'e')
    for wrong,mentions in [(claim.replace('7','9'),entities),
        (claim.replace(entities[0],changed_name),[changed_name])]:
        review=unit_review(True)
        result=await lean.finalize_lean_response(unit_draft(wrong,mentions),planned(source),review_fn=review)
        assert result.answer is None
        assert result.rejection_reason in {'lean_unsupported_number','lean_unsupported_entity'}
        review.assert_not_awaited()

@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,entities',EXAMPLES)
async def test_missing_entity_inventory_requires_negative_coverage_review(source,claim,entities):
    review=unit_review(True,entities_complete=[False])
    result=await lean.finalize_lean_response(unit_draft(claim,[]),planned(source),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_claim_unsupported'

@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,entities',EXAMPLES)
async def test_unit_citation_refuses_without_semantic_review_or_entity_coverage(monkeypatch,source,claim,entities):
    review=AsyncMock(return_value=lean.SupportReview(supported=[True],query_satisfied=True,scope_complete=True))
    result=await lean.finalize_lean_response(unit_draft(claim,entities),planned(source),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_review_malformed_response'
    monkeypatch.setattr(lean,'get_settings',lambda:SimpleNamespace(rag_lean_max_claims=20,rag_lean_semantic_review=False))
    result=await lean.finalize_lean_response(unit_draft(claim,entities),planned(source),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_unit_review_required'

@pytest.mark.asyncio
@pytest.mark.parametrize('mutation',['identifier','wrong_parent','unknown_id','mixed_protocol','cross_role','negation','exception','strict_scope'])
async def test_unit_controls_keep_boundaries_and_full_meaning(mutation):
    source='Workshop supervisor Nora must not open WK-42 except during inspection.'
    claim=source; entities=['Nora']; raw=None; p=planned(source); review=unit_review(True)
    if mutation=='identifier':claim=claim.replace('WK-42','WK-43')
    elif mutation=='wrong_parent':raw=unit_draft(claim,entities,source=1,address='s2.b1');p=planned('Unrelated inventory.',source)
    elif mutation=='unknown_id':raw=unit_draft(claim,entities,address='s1.b99')
    elif mutation=='mixed_protocol':
        payload=json.loads(unit_draft(claim,entities));payload['evidence'][0]['quote']='Invented evidence.';raw=json.dumps(payload)
    elif mutation=='cross_role':
        p=planned('Preparer: Nora\n\nApprover: Mina')
        p=replace(p,plan=replace(p.plan,answer_spec=AnswerSpecification(AnswerShape.SCALAR,scope={'role':'approver'})))
        claim='Nora is the approver.'
    elif mutation=='negation':claim=claim.replace('must not','must');review=unit_review(False)
    elif mutation=='exception':claim=claim.split(' except')[0]+'.';review=unit_review(False)
    elif mutation=='strict_scope':
        p=replace(p,plan=replace(p.plan,answer_spec=AnswerSpecification(AnswerShape.RECORDS,cardinality='all')))
        review=unit_review(True,complete=False)
    result=await lean.finalize_lean_response(raw or unit_draft(claim,entities),p,review_fn=review)
    assert result.answer is None and result.rejection_reason

@pytest.mark.asyncio
async def test_generation_exposes_units_and_never_requires_transcribed_quotes(monkeypatch):
    source,claim,entities=EXAMPLES[0];p=planned(source+'\n\nWorkshop opening time is noon.')
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':unit_draft(claim,entities)}}])
    raw=await lean.generate_lean_response(p)
    assert raw
    request=json.loads(calls[0]['messages'][1]['content'])
    assert request['sources'][0]['units'][0]=={'span_id':'s1.b1','text':source}
    assert 'text' not in request['sources'][0]
    schema=calls[0]['format']['$defs']['LeanQuote']
    assert 'quote' not in schema['properties'] and 'span_id' in schema['required']
    assert schema['properties']['span_id']['enum']==['s1.b1','s1.b2']
    assert 'quote' not in json.loads(raw)['evidence'][0]

@pytest.mark.asyncio
async def test_unknown_unit_uses_only_existing_bounded_address_retry(monkeypatch):
    source,claim,entities=EXAMPLES[0];p=planned(source)
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':unit_draft(claim,entities,address='s1.b99')}},
        {'message':{'content':unit_draft(claim,entities)}}])
    trace={};raw=await lean.generate_lean_response(p,trace=trace)
    assert raw and len(calls)==2 and trace['lean_retry']['attempts']==1 and trace['lean_retry']['recovered']

@pytest.mark.asyncio
async def test_direct_quote_requires_literal_output_even_when_address_is_valid():
    source='Nora must wear gloves.'
    result=await lean.finalize_lean_response(unit_draft('Nora needs gloves.',['Nora']),
        planned(source,query='Quote the safety rule verbatim.'),review_fn=unit_review(True))
    assert result.answer is None and result.rejection_reason=='lean_nonverbatim_quotation'

@pytest.mark.asyncio
async def test_not_found_sanitization_retains_no_unit_facts():
    raw=unit_draft('Nora permits 7 visitors.',['Nora'],status='not_found')
    result=await lean.finalize_lean_response(raw,planned(EXAMPLES[0][0]),review_fn=unit_review(True))
    assert result.refused and result.answer is None

@pytest.mark.asyncio
async def test_real_review_schema_requests_coverage_and_keeps_private_unit_mapping(monkeypatch):
    source,claim,entities=EXAMPLES[0];p=planned(source)
    verdict={'supported':[True],'entities_complete':[True],'query_satisfied':True,'scope_complete':True}
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':json.dumps(verdict)}}])
    result=await lean.finalize_lean_response(unit_draft(claim,entities),p)
    assert result.answer
    schema=calls[0]['format']
    assert 'entities_complete' in schema['required']
    assert schema['properties']['entities_complete']['minItems']==1
    content=json.loads(calls[0]['messages'][1]['content'])
    assert content['draft']['claims'][0]['entities']==['Nora']
    assert content['draft']['evidence'][0]['quote']==source

@pytest.mark.asyncio
async def test_unit_number_in_uncited_parent_cannot_be_borrowed_from_question():
    source='Nora has 7 permits.\n\nThe archive retained 9 permits.'
    review=unit_review(True)
    result=await lean.finalize_lean_response(unit_draft('Nora has 9 permits.',['Nora']),
        planned(source,query='Does Nora have 9 permits?'),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_unsupported_number'
    review.assert_not_awaited()
