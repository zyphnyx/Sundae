"""NONADJACENT_SOURCE_FRAGMENT_SPLICE: independent workshop/nursery sources."""
from dataclasses import replace
import json

import pytest

from app.services import lean_answer as lean, lean_retrieval as retrieval
from app.services.lean_source_spans import incomplete_fragment_reason
from app.services.vector_search import RetrievedParentChunk
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_review


@pytest.mark.parametrize('formula', [
    'Combine(A, B) = sqrt(A * B)',
    'Adjust(P, Q) = (P + Q) / 3',
])
def test_complete_formula_is_not_a_fragment(formula):
    assert incomplete_fragment_reason(formula) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('first,last,claim', [
    ('Combine(A, B) = sqrt(A *', ' B)', 'Combine(A, B) = sqrt(A * B)'),
    ('Adjust(P, Q) = (P +', ' Q) / 3', 'Adjust(P, Q) = (P + Q) / 3'),
])
@pytest.mark.parametrize('second_index,accepted', [(6, True), (20, False)])
async def test_split_formula_requires_source_adjacency(first, last, claim, second_index, accepted):
    p = planned(first, last)
    a, b = p.rag_result.parent_chunks
    parents = [replace(a, document_id='workshop', ingestion_run_id='active', chunk_index=5),
               replace(b, document_id='workshop', ingestion_run_id='active', chunk_index=second_index)]
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=parents))
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': claim, 'spans': ['s1.b1', 's2.b1'], 'entities': []}]})
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert bool(result.answer) is accepted
    if not accepted:
        assert result.rejection_reason == 'lean_incomplete_fragment'
        review.assert_not_awaited()


@pytest.mark.parametrize('text', ['ผู้รับอื่นที่', 'เก็บถาดและ', 'ต้นพั', 'เ', 'รายการรวมถึง'])
def test_incomplete_thai_syntax(text):
    assert incomplete_fragment_reason(text)


@pytest.mark.parametrize('text', ['เก็บถาดและล้างเครื่องมือ', 'พื้นที่', 'ระยะไกล', 'คนอื่น', '“และ”', '1) Inspect tools.'])
def test_complete_thai_syntax_and_literal_quotation(text):
    assert incomplete_fragment_reason(text) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('existing', [False, True])
async def test_sibling_inserted_after_anchor_before_unrelated_ranked_chunk(existing):
    anchor = RetrievedParentChunk(id='head', document_id='nursery', ingestion_run_id='active', chunk_index=5, text='Workers must')
    tail = replace(anchor, id='tail', chunk_index=6, text='inspect trays.')
    other = replace(anchor, id='other', chunk_index=20, text='Separate inventory.')
    p = planned(anchor.text)
    selected = [anchor, other, tail] if existing else [anchor, other]
    result = await retrieval._include_boundary_continuations(selected, available=[anchor, tail, other],
        plan=p.plan, organization_id='org', bot_id='bot', supabase=None, context_budget_chars=10000, trace={})
    assert [parent.id for parent in result] == ['head', 'tail', 'other']


@pytest.mark.asyncio
@pytest.mark.parametrize('first_index,second_index,run,accepted', [(5,6,'active',True), (20,6,'active',False), (5,6,'stale',False)])
async def test_fragment_requires_actual_source_adjacency(first_index, second_index, run, accepted):
    p = planned('Workers must', 'inspect trays.')
    a,b = p.rag_result.parent_chunks
    parents = [replace(a, document_id='workshop', ingestion_run_id='active', chunk_index=first_index),
               replace(b, document_id='workshop', ingestion_run_id=run, chunk_index=second_index)]
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=parents))
    raw = json.dumps({'status':'answered','missing_fields':[], 'claims':[
        {'text':'Workers must inspect trays.', 'spans':['s1.b1','s2.b1'], 'entities':[]}]})
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw,p,review_fn=review)
    assert bool(result.answer) is accepted
    if not accepted:
        assert result.rejection_reason == 'lean_incomplete_fragment'
        review.assert_not_awaited()
    assert [s['chunk_index'] for s in json.loads(lean._user_payload(p, parents))['sources']] == [first_index,second_index]


@pytest.mark.asyncio
@pytest.mark.parametrize('block,accepted', [(2,True),(3,False)])
async def test_same_chunk_requires_immediate_next_block(block, accepted):
    # Explicit item boundaries keep three units under hanging-indent merging.
    p = planned('Workers must\n\n(1) inspect trays.\n\n(2) record dispatch.')
    raw = json.dumps({'status':'answered','missing_fields':[], 'claims':[
        {'text':'Workers must inspect trays.', 'spans':['s1.b1',f's1.b{block}'], 'entities':[]}]})
    result = await lean.finalize_lean_response(raw,p,review_fn=unit_review(True))
    assert bool(result.answer) is accepted
    if not accepted:
        assert result.rejection_reason == 'lean_incomplete_fragment'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'chunk_text,claim_text,cited_span,heading_span',
    [
        (
            'Workshop Safety Protocol\n\nInspect benches daily.\n\nClean floor mats and',
            'Workshop Safety Protocol requires staff to clean floor mats.',
            's1.b3',
            's1.b1',
        ),
        (
            'คู่มือปฏิบัติงานห้องเก็บเมล็ดพันธุ์\n\nตรวจเช็กถาดเพาะทุกวัน\n\nจัดเก็บถาดเพาะและ',
            'คู่มือปฏิบัติงานห้องเก็บเมล็ดพันธุ์กำหนดให้จัดเก็บถาดเพาะอย่างเป็นระเบียบ',
            's1.b3',
            's1.b1',
        ),
    ],
)
async def test_auto_linked_heading_does_not_trigger_nonadjacent_fragment_rejection(
    chunk_text, claim_text, cited_span, heading_span,
):
    """Auto-linked backward heading context must not look like an authored splice."""
    p = planned(chunk_text)
    trace: dict = {}
    raw = json.dumps({
        'status': 'answered',
        'missing_fields': [],
        'claims': [{'text': claim_text, 'spans': [cited_span], 'entities': []}],
    })
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review, trace=trace)
    assert result.answer is not None
    assert result.rejection_reason is None
    assert any(link['span_id'] == heading_span for link in trace.get('lean_sibling_heading_links', []))
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_authored_nonadjacent_fragment_splice_still_rejected_with_auto_linked_heading():
    """Even when a heading is auto-linked, generator-authored nonadjacent fragments still fail."""
    p = planned(
        'Workshop Safety Protocol\n\n(1) Inspect benches daily and\n\n(2) Separate bin.\n\n(3) Record log.',
    )
    raw = json.dumps({
        'status': 'answered',
        'missing_fields': [],
        'claims': [{
            'text': 'Workshop Safety Protocol states to inspect benches and record log.',
            'spans': ['s1.b2', 's1.b4'],
            'entities': [],
        }],
    })
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer is None
    assert result.rejection_reason == 'lean_incomplete_fragment'
    review.assert_not_awaited()
