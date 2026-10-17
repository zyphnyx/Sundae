"""SINGLE_DOCUMENT_MISSING_SLOT_AND_BOUNDARY_CONTINUATION, synthetic guides."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_retrieval as retrieval, lean_answer as lean
from app.services.vector_search import RetrievedParentChunk
from tests.test_property_slot_acquisition import property_plan, DOMAINS
from tests.test_lean_source_boundaries import retrieve_boundary, chunks


@pytest.mark.asyncio
@pytest.mark.parametrize('title,first,second', DOMAINS)
async def test_unique_candidate_document_acquires_missing_property_without_owned_ids(monkeypatch,title,first,second):
    plan, slots = property_plan(title,first,second)
    plan = replace(plan,answer_spec=replace(plan.answer_spec,scope={}))
    a = RetrievedParentChunk(id='first',document_id='guide',ingestion_run_id='active',text=first+'.',evidence_slot_ids=(slots[0].slot_id,))
    b = replace(a,id='second',text=second+'.',evidence_slot_ids=(),chunk_index=1)
    fetch = AsyncMock(return_value=[b])
    monkeypatch.setattr(retrieval,'fetch_document_overview_chunks',fetch)
    rank = AsyncMock(return_value=[SimpleNamespace(original_index=1,score=.9)])
    monkeypatch.setattr(retrieval,'get_reranker_service',lambda:SimpleNamespace(rerank=rank))
    trace={'candidate_decisions':[]}; proofs={}
    result,count = await retrieval._retrieve_missing_slots(plan=plan,parents=[a],owned_document_ids=set(),
        organization_id='org',bot_id='bot',supabase=None,authorized_document_ids=['guide'],trace=trace,proof_context=proofs)
    assert count == 1 and any(slots[1].slot_id in p.evidence_slot_ids for p in result)
    assert fetch.await_args.kwargs['document_ids'] == ['guide']
    assert trace['slot_scope_source'] == 'unique_candidate_document'
    assert proofs['second']['accepted']


@pytest.mark.asyncio
@pytest.mark.parametrize('conflict', ['ambiguous','unauthorized'])
async def test_fallback_never_guesses_document_or_bypasses_authorization(monkeypatch,conflict):
    plan,_ = property_plan(*DOMAINS[0])
    a = RetrievedParentChunk(id='a',document_id='guide',text='Watering record.')
    parents = [a,replace(a,id='b',document_id='other')] if conflict=='ambiguous' else [a]
    fetch = AsyncMock(); monkeypatch.setattr(retrieval,'fetch_document_overview_chunks',fetch)
    result,count = await retrieval._retrieve_missing_slots(plan=plan,parents=parents,owned_document_ids=set(),
        organization_id='org',bot_id='bot',supabase=None,authorized_document_ids=['other'],trace={},proof_context={})
    assert result == parents and count == 0
    fetch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('head_text,tail_text', [('แผนงานพั','ฒนาพื้นที่เพาะปลูก'),('รายการและ','ข้อกำหนดการตรวจโรงงาน')])
async def test_full_top_k_includes_one_boundary_sibling_through_final_prompt(monkeypatch,head_text,tail_text):
    head,tail = chunks(head_text,tail_text)
    head=replace(head,chunk_index=0); tail=replace(tail,chunk_index=1)
    p,_ = await retrieve_boundary(monkeypatch,head,tail)
    assert [v.chunk_index for v in p.rag_result.parent_chunks] == [0,1]
    monkeypatch.setattr(lean,'_prompt_fits',lambda *args:True)
    bounded=lean.prepare_lean_context(p)
    assert [v.id for v in bounded.rag_result.parent_chunks] == ['head','tail']


@pytest.mark.asyncio
async def test_multiple_dangling_anchors_add_at_most_one_extra_chunk():
    from tests.test_lean_answer import planned
    a=RetrievedParentChunk(id='a',document_id='guide',ingestion_run_id='active',chunk_index=0,text='Inspectors must')
    b=replace(a,id='b',chunk_index=2,text='Workers must')
    tails=[replace(a,id='a-tail',chunk_index=1,text='check lamps.'),replace(b,id='b-tail',chunk_index=3,text='check crates.')]
    trace={}
    result=await retrieval._include_boundary_continuations([a,b],available=[a,b,*tails],plan=planned(a.text).plan,
        organization_id='org',bot_id='bot',supabase=None,context_budget_chars=1000,trace=trace)
    assert [p.id for p in result] == ['a','a-tail','b']
    assert trace['boundary_continuations'][1]['reason']=='boundary_extra_chunk_limit'
