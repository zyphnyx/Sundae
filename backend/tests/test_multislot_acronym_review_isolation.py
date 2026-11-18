"""BALANCED_MULTI_SLOT_FILL_AND_ACRONYM_VERBATIM_REVIEW_ISOLATION, synthetic domains."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean,lean_retrieval as retrieval
from app.services.lean_source_spans import incomplete_fragment_reason
from app.services.vector_search import RetrievedParentChunk
from app.services.answer_spec import AnswerShape,AnswerSpecification,RequestedField
from tests.test_property_slot_acquisition import property_plan,DOMAINS
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_unit_citations import unit_review


@pytest.mark.parametrize('domain',DOMAINS)
@pytest.mark.parametrize('explicit',[True,False])
def test_secondary_slot_candidates_precede_dominant_global_fill(domain,explicit):
    plan,slots=property_plan(*domain)
    ids=['a1','a2','a3','a4','b1','b2','b3']
    parents=[RetrievedParentChunk(id=key,document_id='guide',text=key+' detail.',
        evidence_slot_ids=(slots[0 if key.startswith('a')else 1].slot_id,))for key in ids]
    candidates={slots[0].slot_id:['a1','a2','a3'],slots[1].slot_id:['b1','b2','b3']}
    selected=retrieval._select_with_required_slot_coverage(parents=parents,ranked=parents,required_slots=slots,
        limit=5,per_slot_candidates=candidates if explicit else None)
    assert [p.id for p in selected]==['a1','b1','a2','b2','a3']


@pytest.mark.parametrize('limit,budget',[(2,1000),(5,35),(5,1)])
def test_secondary_fill_preserves_chunk_and_text_budgets(limit,budget):
    _,slots=property_plan(*DOMAINS[0])
    ps=[RetrievedParentChunk(id=key,document_id='guide',text='bounded text',evidence_slot_ids=(slots[i//2].slot_id,))
        for i,key in enumerate(['a1','a2','b1','b2'])]
    selected=retrieval._select_with_required_slot_coverage(parents=ps,ranked=ps,required_slots=slots,
        limit=limit,context_budget_chars=budget,fits_fn=lambda rows:len(rows)<=3)
    assert len(selected)<=min(limit,3)and sum(len(p.text)for p in selected)<=budget
    assert len({p.id for p in selected})==len(selected)


@pytest.mark.parametrize('text',['จัดวางถาดอย่าง','ตรวจเครื่องมืออย่าง'])
def test_unfinished_thai_modifier_is_dangling(text):
    assert incomplete_fragment_reason(text)=='dangling_complement'


@pytest.mark.parametrize('text',['จัดวางถาดอย่างระมัดระวัง','ตรวจเครื่องมืออย่างละเอียด','“อย่าง”',
    'พิจารณาตัวอย่าง','เตรียมบางอย่าง','ตรวจทุกอย่าง'])
def test_finished_thai_modifier_is_not_dangling(text):
    assert incomplete_fragment_reason(text)is None


ACRONYMS=[('ZPT','Zinnia Plant Team'),('KVR','Kestrel Valve Research')]


@pytest.mark.asyncio
@pytest.mark.parametrize('short,full',ACRONYMS)
async def test_generator_wire_requires_verbatim_acronyms_and_definition_citations(monkeypatch,short,full):
    source=short+' jointly designed the nursery tools.'
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':[{'text':source,'entities':[short],'spans':['s1.b1']}]})
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':raw}}])
    await lean.generate_lean_response(planned(source))
    prompt=calls[0]['messages'][0]['content']
    assert 'Never expand' in prompt and 'abbreviation' in prompt and 'acronym' in prompt
    assert 'text and entities' in prompt and 'defin' in prompt and 'relation unit' in prompt
    result=await lean.finalize_lean_response(raw,planned(source),review_fn=unit_review(True))
    assert result.answer and short in result.answer
    invented=json.dumps({'status':'answered','missing_fields':[],'claims':[{'text':source.replace(short,full),'entities':[full],'spans':['s1.b1']}]})
    result=await lean.finalize_lean_response(invented,planned(source),review_fn=unit_review(True))
    assert not result.answer and result.rejection_reason=='lean_unsupported_entity'


@pytest.mark.asyncio
@pytest.mark.parametrize('short,full',ACRONYMS)
async def test_cited_definition_and_relation_units_allow_a_supported_full_name(short,full):
    p=planned(short+' jointly designed the nursery tools.',short+' means '+full+'.')
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':[{'text':full+' jointly designed the nursery tools.',
        'entities':[full],'spans':['s1.b1','s2.b1']}]})
    result=await lean.finalize_lean_response(raw,p,review_fn=unit_review(True))
    assert result.answer
    payload=json.loads(raw);payload['claims'][0]['spans']=['s1.b1']
    result=await lean.finalize_lean_response(json.dumps(payload),p,review_fn=unit_review(True))
    assert not result.answer and result.rejection_reason=='lean_unsupported_entity'


@pytest.mark.asyncio
@pytest.mark.parametrize('issuer,title,version',[('Orchard Board','Irrigation Manual','3.1'),('Workshop Council','Handling Guide','4.7')])
async def test_surviving_review_is_independent_with_split_cover_and_excluded_claim(monkeypatch,issuer,title,version):
    source='DRAFT\n\n'+issuer+'\n\n'+title+' version '+version+'.'
    p=planned(source,query='Give the version and partner.')
    p=replace(p,plan=replace(p.plan,answer_spec=AnswerSpecification(AnswerShape.RECORD,
        scope={'subject':'Draft '+issuer+' '+title},requested_fields=(RequestedField('version','Printed version',True),RequestedField('partner','Partner',True)))))
    valid=title+' version '+version+'.'
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':[
        {'text':valid,'spans':['s1.b3'],'entities':[]},
        {'text':'Invented Council approved the tools.','spans':['s1.b3'],'entities':['Invented Council']}]})
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':json.dumps({"absence_claims": [], 'supported':[True],
        'absence_drops': [], 'auxiliary_drops': [],
        'entity_mentions':[[title]],'field_support':{'version':[1],'partner':[]}})}}])
    trace={};result=await lean.finalize_lean_response(raw,p,trace=trace)
    assert trace['lean_support']['supported']==[True]and trace['lean_support']['field_support']['version']==[1]
    prompt=calls[0]['messages'][0]['content'];payload=json.loads(calls[0]['messages'][-1]['content'])
    assert 'independently' in prompt and 'excluded_claims' in prompt and 'unfulfilled' in prompt
    assert 'same source document' in prompt and 'split' in prompt and 'qualifier' in prompt
    assert 'literal substrings' in prompt and 'draft.claims[i].text' in prompt
    assert len(payload['draft']['claims'])==1 and payload['excluded_claims'][0]['reason']=='unsupported_entity'
    assert source==payload['request']['sources'][0]['text']
    # The supported version still maps independently, but an absent required
    # partner cannot turn the whole strict record into a complete answer.
    assert not result.answer and result.rejection_reason=='lean_required_scope_incomplete'


def test_secondary_round_prioritizes_the_currently_underrepresented_slot():
    _,slots=property_plan(*DOMAINS[0])
    keys=['a1','a2','a3','b1','b2','b3']
    ps=[RetrievedParentChunk(id=k,document_id='guide',text=k,evidence_slot_ids=(
        (slots[0].slot_id,slots[1].slot_id)if k=='b1'else (slots[0 if k.startswith('a')else 1].slot_id,)))for k in keys]
    candidates={slots[0].slot_id:['a1','a2','a3'],slots[1].slot_id:['b1','b2','b3']}
    selected=retrieval._select_with_required_slot_coverage(parents=ps,ranked=ps,required_slots=slots,limit=5,per_slot_candidates=candidates)
    assert [p.id for p in selected]==['a1','b1','b2','a2','b3']


def test_blocked_secondary_does_not_prevent_other_slot_candidates():
    _,slots=property_plan(*DOMAINS[1])
    ps=[RetrievedParentChunk(id=k,document_id='guide',text=k,evidence_slot_ids=(slots[0 if k.startswith('a')else 1].slot_id,))
        for k in ['a1','a2','a3','a4','b1','b2','b3']]
    candidates={slots[0].slot_id:['a1','a2','a3'],slots[1].slot_id:['b1','b2','b3']}
    selected=retrieval._select_with_required_slot_coverage(parents=ps,ranked=ps,required_slots=slots,limit=5,
        per_slot_candidates=candidates,fits_fn=lambda rows:not any(p.id=='a2'for p in rows))
    assert [p.id for p in selected]==['a1','b1','b2','a3','b3']
