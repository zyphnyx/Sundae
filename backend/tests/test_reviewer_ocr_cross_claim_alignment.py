"""REVIEWER_OCR_ACRONYM_AND_CROSS_CLAIM_ENTITY_ALIGNMENT, synthetic device/service names."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.lean_verification import normalize_ocr_acronym_lookalikes
from tests.test_lean_answer import planned
from tests.test_reviewer_consistency import response
from tests.test_lean_generation_retry import _mock_generation_transport


@pytest.mark.parametrize('raw,clean', [('รXT','SXT'), ('QZPร','QZPs'), ('รDKร','SDKs'), ('รLA','SLA')])
def test_server_canonical_acronym_reading(raw,clean):
    assert normalize_ocr_acronym_lookalikes('Device: '+raw+'.') == 'Device: '+clean+'.'


@pytest.mark.parametrize('text',['รพ.','รมต.','ระบบ','regular Latin text','SXT-42','prefix_รXTร','รXTร42','รXTร์'])
def test_reading_preserves_ordinary_text_and_identifier_boundaries(text):
    assert normalize_ocr_acronym_lookalikes(text)==text


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second', [('Amber Crane','Birch Hoist'),('Cedar Valve','Maple Pump')])
async def test_global_reviewer_union_does_not_contaminate_individual_claims(monkeypatch,first,second):
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value=json.dumps({'entity_mentions':[[first],[second]]})))
    texts=[first+' opens at noon.',second+' closes at dusk.']
    p=planned(*texts)
    raw=json.dumps({'status':'answered','missing_fields':[], 'claims':[
        {'text':text,'spans':[f's{i}.b1'],'entities':[name]} for i,(name,text) in enumerate(zip([first,second],texts),1)]})
    trace={}
    result=await lean.finalize_lean_response(raw,p,trace=trace,review_fn=AsyncMock(return_value=lean.SupportReview(
        supported=[True,True],entity_mentions=[[first,second],[first,second]])))
    assert result.answer and all(text in result.answer for text in texts)
    assert trace['lean_entity_audit'][0]['ignored_mentions']==[second]
    assert trace['lean_entity_audit'][1]['ignored_mentions']==[first]
    assert all(not item['not_in_claim'] for item in trace['lean_entity_audit'])


@pytest.mark.asyncio
@pytest.mark.parametrize('raw,canonical', [('รXTร','SXTs'),('รQZร','SQZs')])
async def test_raw_span_and_normalized_reading_reach_actual_review_wire(monkeypatch,raw,canonical):
    source='Device '+raw+' opens at noon.'
    claim='Device '+canonical+' opens at noon.'
    p=planned(source)
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':json.dumps({
        "absence_claims": [],
        'supported':[True],'entity_mentions':[[canonical]]})}}])
    trace={}
    result=await lean.finalize_lean_response(response(claim,[canonical]),p,trace=trace)
    assert result.answer
    request=json.loads(calls[0]['messages'][-1]['content'])
    evidence=request['draft']['evidence'][0]
    assert evidence['quote']==source and evidence['ocr_normalized_quote']==claim
    assert request['request']['sources'][0] == {
        'source': 1, 'document_name': None, 'chunk_index': 0}
    bound=request['draft']['evidence'][request['claim_evidence'][0]['evidence'][0] - 1]
    assert bound['quote']==source and bound['ocr_normalized_quote']==claim
    assert p.rag_result.parent_chunks[0].text==source
    generator_view=json.loads(lean._user_payload(p,p.rag_result.parent_chunks,unit_ids=True))['sources'][0]['units'][0]
    assert generator_view=={'span_id':'s1.b1','text':source,'ocr_normalized_text':claim}


@pytest.mark.asyncio
async def test_extra_context_mention_uses_canonical_classifier_support(monkeypatch):
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value='{"entity_mentions":[[]]}'))
    source='ลูกค้า รXTร ได้รับบริการ\n\nThe service opens at noon.'
    p=planned(source)
    raw=json.dumps({'status':'answered','missing_fields':[], 'claims':[
        {'text':'The service opens at noon.','spans':['s1.b2'],'entities':[]}]})
    trace={}
    result=await lean.finalize_lean_response(raw,p,trace=trace,review_fn=AsyncMock(return_value=lean.SupportReview(
        supported=[True],entity_mentions=[['ลูกค้ากลุ่มSXTs']])))
    assert result.answer
    assert trace['lean_entity_audit'][0]['ignored_mentions']==['ลูกค้ากลุ่มSXTs']


@pytest.mark.asyncio
async def test_actual_asserted_entity_cannot_borrow_another_claims_citation():
    p=planned('The service opens at noon.','Birch Hoist closes at dusk.')
    raw=json.dumps({'status':'answered','missing_fields':[], 'claims':[
        {'text':'Birch Hoist opens at noon.','spans':['s1.b1'],'entities':[]},
        {'text':'Birch Hoist closes at dusk.','spans':['s2.b1'],'entities':['Birch Hoist']}]})
    trace={}
    result=await lean.finalize_lean_response(raw,p,trace=trace,review_fn=AsyncMock(return_value=lean.SupportReview(
        supported=[True,True],entity_mentions=[['Birch Hoist'],['Birch Hoist']])))
    assert ('Birch Hoist opens at noon.','claim_unsupported') in result.dropped
    assert trace['lean_entity_audit'][0]['unsupported']==['Birch Hoist']


@pytest.mark.asyncio
async def test_canonical_reading_never_overrides_semantic_veto(monkeypatch):
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':json.dumps({
        "absence_claims": [],
        'supported':[False],'entity_mentions':[['SXTs']]})}}])
    result=await lean.finalize_lean_response(response('SXTs is approved.',['SXTs']),planned('รXTร is proposed.'))
    assert result.answer is None and result.rejection_reason=='lean_claim_unsupported'
    assert 'ocr_normalized_quote' in calls[0]['messages'][-1]['content']
