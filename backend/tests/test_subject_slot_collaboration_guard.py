"""SUBJECT_SCOPED_SINGLE_DOCUMENT_SLOT_ACQUISITION_AND_COLLABORATION_RELATION_GUARD."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_retrieval as retrieval, lean_answer as lean
from app.services.answer_spec import AnswerShape,AnswerSpecification,RequestedField
from app.services.vector_search import RetrievedParentChunk
from tests.test_property_slot_acquisition import property_plan,DOMAINS
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_review


@pytest.mark.asyncio
@pytest.mark.parametrize('title,first,second',DOMAINS)
@pytest.mark.parametrize('metadata_only',[False,True])
@pytest.mark.parametrize('reordered',[False,True])
async def test_noise_pool_uses_one_subject_matched_document(monkeypatch,title,first,second,metadata_only,reordered):
    plan,slots=property_plan(title,first,second)
    plan=replace(plan,answer_spec=replace(plan.answer_spec,scope={'subject':title}))
    surface_title=' '.join(reversed(title.split())) if reordered else title
    a=RetrievedParentChunk(id='matched',document_id='guide',ingestion_run_id='active',chunk_index=3,
        document_name=surface_title+'.pdf' if metadata_only else 'generic.pdf',
        text=first+'.' if metadata_only else surface_title+': '+first+'.',evidence_slot_ids=(slots[0].slot_id,))
    noise=replace(a,id='noise',document_id='other',document_name='Other Guide.pdf',text='Unrelated operations.',evidence_slot_ids=())
    b=replace(a,id='second',chunk_index=1,text=second+'.',evidence_slot_ids=())
    fetch=AsyncMock(return_value=[b]);monkeypatch.setattr(retrieval,'fetch_document_overview_chunks',fetch)
    rank=AsyncMock(return_value=[SimpleNamespace(original_index=2,score=.9)])
    monkeypatch.setattr(retrieval,'get_reranker_service',lambda:SimpleNamespace(rerank=rank))
    trace={'candidate_decisions':[]};proofs={}
    result,count=await retrieval._retrieve_missing_slots(plan=plan,parents=[a,noise],owned_document_ids=set(),
        organization_id='org',bot_id='bot',supabase=None,authorized_document_ids=['guide','other'],trace=trace,proof_context=proofs)
    assert count==1 and trace['slot_scope_source']=='unique_subject_matched_document'
    assert fetch.await_args.kwargs['document_ids']==['guide']
    assert fetch.await_args.kwargs['max_chunks']==48
    assert any(slots[1].slot_id in p.evidence_slot_ids for p in result)
    assert proofs['second']['accepted'] and not proofs['second']['document_owned']


@pytest.mark.asyncio
@pytest.mark.parametrize('mode',['two_matches','no_match','unauthorized','only_common_term'])
async def test_subject_scope_cannot_guess_an_ambiguous_or_unauthorized_document(monkeypatch,mode):
    plan,_=property_plan(*DOMAINS[0]);plan=replace(plan,answer_spec=replace(plan.answer_spec,scope={'subject':'Cedar Orchard Handbook'}))
    a=RetrievedParentChunk(id='a',document_id='guide',text='Cedar Orchard Handbook',document_name='generic.pdf')
    b=replace(a,id='b',document_id='other',text='Unrelated nursery guidance.')
    if mode=='two_matches':b=replace(b,text=a.text)
    if mode=='no_match':a=replace(a,text='Independent orchard notes.')
    if mode=='only_common_term':a=replace(a,text='Handbook introduction.')
    fetch=AsyncMock();monkeypatch.setattr(retrieval,'fetch_document_overview_chunks',fetch)
    result,count=await retrieval._retrieve_missing_slots(plan=plan,parents=[a,b],owned_document_ids=set(),
        organization_id='org',bot_id='bot',supabase=None,authorized_document_ids=['other'] if mode=='unauthorized'else ['guide','other'],trace={},proof_context={})
    assert result==[a,b]and count==0
    fetch.assert_not_awaited()


RELATIONS=[('Aster Works','Birch Council','in collaboration with'),('ศูนย์ทดสอบตะวัน','สำนักพัฒนาวัสดุ','จัดทำร่วมกับ')]


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second,cue',RELATIONS)
@pytest.mark.parametrize('genuine',[False,True])
async def test_collaboration_needs_action_in_cited_units(first,second,cue,genuine):
    claim=f'{first} {cue} {second}'
    source=claim if genuine else first+' / '+second
    review=unit_review(True)
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':[{'text':claim,'spans':['s1.b1'],'entities':[first,second]}]},ensure_ascii=False)
    result=await lean.finalize_lean_response(raw,planned(source),review_fn=review)
    assert bool(result.answer)is genuine
    if not genuine:
        assert result.rejection_reason=='lean_unsupported_collaboration_relation'
        review.assert_not_awaited()


@pytest.mark.asyncio
async def test_uncited_collaboration_word_cannot_prove_affiliation_header():
    claim='Aster Works in collaboration with Birch Council'
    source='Aster Works / Birch Council\n\nMaple Lab in collaboration with Cedar Council.'
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':[{'text':claim,'spans':['s1.b1'],'entities':['Aster Works','Birch Council']}]})
    result=await lean.finalize_lean_response(raw,planned(source),review_fn=unit_review(True))
    assert not result.answer and result.rejection_reason=='lean_unsupported_collaboration_relation'


@pytest.mark.asyncio
async def test_retained_version_remains_partial_after_rejected_extra_relation():
    p=planned('Version 4.2.\n\nAster Works / Birch Council',query='What version is recorded?')
    p=replace(p,plan=replace(p.plan,answer_spec=AnswerSpecification(AnswerShape.RECORD,
        allow_partial=True,requested_fields=(RequestedField('version','Recorded version',True),))))
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':[
        {'text':'Version 4.2.','spans':['s1.b1'],'entities':[]},
        {'text':'Aster Works in collaboration with Birch Council','spans':['s1.b2'],'entities':['Aster Works','Birch Council']}]})
    review=AsyncMock(return_value=lean.SupportReview(supported=[True],entity_mentions=[[]],field_support={'version':[1]}))
    result=await lean.finalize_lean_response(raw,p,review_fn=review)
    assert result.answer and 'Version 4.2.'in result.answer and result.partial and not result.scope_complete
    assert len(result.dropped)==1 and result.dropped[0][1]=='unsupported_collaboration_relation'


@pytest.mark.asyncio
async def test_collaboration_cue_never_overrides_reviewer_relation_veto():
    claim='Aster Works in collaboration with Birch Council'
    source='Aster Works in collaboration with Cedar Council. Birch Council publishes separately.'
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':[{'text':claim,'spans':['s1.b1'],'entities':['Aster Works','Birch Council']}]})
    review=unit_review(False)
    result=await lean.finalize_lean_response(raw,planned(source),review_fn=review)
    assert not result.answer and result.rejection_reason=='lean_claim_unsupported'
    review.assert_awaited_once()



@pytest.mark.asyncio
@pytest.mark.parametrize('title,first,second',DOMAINS)
async def test_active_title_identity_and_classification_subject_scope_missing_slots(monkeypatch,title,first,second):
    from app.services.semantic_query_planner import AuthorizedDocument
    from app.services.title_identity import SourceTitleIdentity

    plan,slots=property_plan(title,first,second)
    plan=replace(
        plan,
        answer_spec=replace(plan.answer_spec,scope={}),
        effective_classification=replace(plan.effective_classification, answer_subject=title),
        resolved_documents=(
            AuthorizedDocument(
                id='guide', name='doc_01.pdf', status='ready', active_ingestion_run_id='active',
                title_identities=(SourceTitleIdentity(title, 'first_page_heading', 1, ingestion_run_id='active'),),
            ),
            AuthorizedDocument(
                id='other', name='doc_02.pdf', status='ready', active_ingestion_run_id='active',
                title_identities=(SourceTitleIdentity('Unrelated Operations Manual', 'first_page_heading', 1, ingestion_run_id='active'),),
            ),
        ),
    )
    a=RetrievedParentChunk(id='matched',document_id='guide',ingestion_run_id='active',chunk_index=3,
        document_name='doc_01.pdf',text=first+'.',evidence_slot_ids=(slots[0].slot_id,))
    noise=replace(a,id='noise',document_id='other',document_name='doc_02.pdf',text='Unrelated operations.',evidence_slot_ids=())
    b=replace(a,id='second',chunk_index=1,text=second+'.',evidence_slot_ids=())
    fetch=AsyncMock(return_value=[b]);monkeypatch.setattr(retrieval,'fetch_document_overview_chunks',fetch)
    rank=AsyncMock(return_value=[SimpleNamespace(original_index=2,score=.9)])
    monkeypatch.setattr(retrieval,'get_reranker_service',lambda:SimpleNamespace(rerank=rank))
    trace={'candidate_decisions':[]};proofs={}
    result,count=await retrieval._retrieve_missing_slots(plan=plan,parents=[a,noise],owned_document_ids=set(),
        organization_id='org',bot_id='bot',supabase=None,authorized_document_ids=['guide','other'],trace=trace,proof_context=proofs)
    assert count==1 and trace['slot_scope_source']=='unique_subject_matched_document'
    assert any(slots[1].slot_id in p.evidence_slot_ids for p in result)
