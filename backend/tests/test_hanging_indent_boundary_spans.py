"""HANGING_INDENT_ENUMERATED_BLOCK_SPLIT_AND_CHUNK_BOUNDARY_SPAN_PAIRING."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.lean_source_spans import catalog_source_spans
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_review


EXAMPLES=[('Inspect nursery trays for','loose hinges.','Record the storage','location.'),
          ('ตรวจถาดเพาะชำเพื่อ','เตรียมการขนย้าย','บันทึกตำแหน่งของ','โรงเก็บอุปกรณ์')]


@pytest.mark.asyncio
@pytest.mark.parametrize('a,b,c,d',EXAMPLES)
async def test_hanging_indent_items_are_complete_raw_offset_units(a,b,c,d):
    text=f'(1) {a}\n\n{b}\n\n(2) {c}\n\n{d}\n\n(3) {a}\n\n{b}\n\n(4) {c}\n\n{d}'
    p=planned(text)
    spans=catalog_source_spans(p.rag_result.parent_chunks)
    assert len(spans)==4
    for i,span in enumerate(spans,1):
        assert text[span['start']:span['end']].startswith(f'({i}) ')
        assert '\n\n' in text[span['start']:span['end']]
    claims=[{'text':' '.join(text[s['start']:s['end']].split()),'spans':[s['span_id']],'entities':[]}for s in spans]
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':claims},ensure_ascii=False)
    review=unit_review(True,True,True,True)
    result=await lean.finalize_lean_response(raw,p,review_fn=review)
    assert result.answer and not result.dropped
    assert [q.quote for q in review.await_args.args[1].evidence]==[text[s['start']:s['end']]for s in spans]


@pytest.mark.asyncio
@pytest.mark.parametrize('head,tail,claim',[
    ('(4) Nursery workers must','inspect the amber trays.','(4) Nursery workers must inspect the amber trays.'),
    ('(ก) เจ้าหน้าที่โรงเพาะชำเพื่อ','เตรียมการขนย้ายถาด','(ก) เจ้าหน้าที่โรงเพาะชำเพื่อเตรียมการขนย้ายถาด')])
@pytest.mark.parametrize('cite',['s1.b1','s2.b1'])
async def test_complete_cross_chunk_clause_pairs_both_sides(head,tail,claim,cite):
    p=planned(head,tail)
    ps=[replace(v,document_id='nursery',ingestion_run_id='active',chunk_index=i+7)for i,v in enumerate(p.rag_result.parent_chunks)]
    p=replace(p,rag_result=replace(p.rag_result,parent_chunks=ps))
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':[{'text':claim,'spans':[cite],'entities':[]}]},ensure_ascii=False)
    review=unit_review(True);trace={}
    result=await lean.finalize_lean_response(raw,p,review_fn=review,trace=trace)
    assert result.answer and not result.dropped
    draft=review.await_args.args[1]
    assert [draft.evidence[i-1].span_id for i in draft.claims[0].evidence]==['s1.b1','s2.b1']
    assert [q.quote for q in draft.evidence]==[head,tail] or [q.quote for q in draft.evidence]==[tail,head]
    assert trace['_lean_private_boundary_span_pairs']


@pytest.mark.parametrize('next_line',['(2) New item','2. New item','- New bullet','Approver:\nNora','# New section','Section 8: Storage','[Table column grid.c1]'])
def test_hanging_indent_does_not_swallow_new_structural_unit(next_line):
    text='(1) Inspect nursery trays for\n\n'+next_line
    spans=catalog_source_spans(planned(text).rag_result.parent_chunks)
    assert len(spans)>=2
    assert text[spans[0]['start']:spans[0]['end']]=='(1) Inspect nursery trays for'


def test_complete_numbered_sentence_does_not_swallow_unrelated_paragraph():
    text='(1) Inspect trays.\n\nIndependent workshop notice.'
    assert len(catalog_source_spans(planned(text).rag_result.parent_chunks))==2


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation',['nonadjacent','stale','other_document','new_item','no_overlap','unrelated_suffix'])
async def test_boundary_pairing_never_borrows_unrelated_evidence(mutation):
    head='(4) Nursery workers must';tail='inspect the amber trays.'
    p=planned(head,tail);a,b=p.rag_result.parent_chunks
    a=replace(a,document_id='nursery',ingestion_run_id='active',chunk_index=7)
    b=replace(b,document_id='nursery',ingestion_run_id='active',chunk_index=8)
    if mutation=='nonadjacent':b=replace(b,chunk_index=12)
    if mutation=='stale':b=replace(b,ingestion_run_id='stale')
    if mutation=='other_document':b=replace(b,document_id='other')
    if mutation=='new_item':b=replace(b,text='(5) inspect the amber trays.')
    claim='(4) Nursery workers must inspect the amber trays.' if mutation!='no_overlap' else '(4) Nursery workers must record dispatch.'
    if mutation=='unrelated_suffix':b=replace(b,text='Nursery staff record dispatch.');claim='(4) Nursery workers must record dispatch.'
    p=replace(p,rag_result=replace(p.rag_result,parent_chunks=[a,b]))
    trace={};review=unit_review(False)
    raw=json.dumps({'status':'answered','missing_fields':[],'claims':[{'text':claim,'spans':['s2.b1'],'entities':[]}]})
    result=await lean.finalize_lean_response(raw,p,review_fn=review,trace=trace)
    assert not result.answer
    if mutation == 'unrelated_suffix':
        # Physical adjacency/overlap acquires evidence; it never overrides a
        # negative semantic verdict about the resulting assertion.
        assert result.rejection_reason == 'lean_claim_unsupported'
        review.assert_awaited_once()
    else:
        assert not trace.get('_lean_private_boundary_span_pairs')
