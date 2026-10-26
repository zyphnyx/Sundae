"""Failure class: a TOC anchor prevents acquired body headings reaching navigation.

The fixtures are independent synthetic manuals. Only storage/embedding I/O is
stubbed; locator resolution, ownership, navigation and finalization stay real.
"""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.lean_retrieval import plan_lean_retrieval
from app.services.locator_navigation import navigate_locator_plan
from app.services.query_orchestrator import build_query_plan
from app.services.rag_pipeline import retrieve_and_rerank
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.vector_search import ActiveParentPage, RetrievedParentChunk
from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor


@pytest.mark.asyncio
@pytest.mark.parametrize('section,title,fact', [
    ('3.2', 'Belt adjustment', 'The belt clearance is 8 mm.'),
    ('7.4', 'Parcel retention', 'Parcels remain in storage for 9 days.'),
])
@pytest.mark.parametrize('variant', ['body', 'neighbor', 'stale', 'other_document', 'ambiguous', 'toc_request'])
async def test_toc_to_body_requires_owned_active_section(monkeypatch, section, title, fact, variant):
    query = f'What does section {section} require?'
    if variant == 'toc_request':
        query = f'What page number is section {section} on in the table of contents?'
    plan = build_query_plan(query)
    documents = tuple(AuthorizedDocument(id=d, name=f'{d}.pdf', status='ready',
                                        active_ingestion_run_id='active') for d in ('manual', 'other'))
    plan = replace(plan, resolved_documents=documents)
    toc = RetrievedParentChunk(id='toc', document_id='manual', document_name='manual.pdf',
        ingestion_run_id='active', chunk_index=0,
        text=f'TABLE OF CONTENTS\nSection {section} {title} ........ 12')
    body = RetrievedParentChunk(id='body', document_id='manual', document_name='manual.pdf',
        ingestion_run_id='active', chunk_index=5,
        text=f'Section {section} {title}\n{fact}\nSection 99 Unrelated\nDo not return this material.')
    if variant == 'neighbor':
        body = replace(body, text='Section 98 Other procedure\nDo not return this material.')
    elif variant == 'stale':
        body = replace(body, ingestion_run_id='old')
    elif variant == 'other_document':
        body = replace(body, document_id='other', document_name='other.pdf')
    parents = [body]
    storage = [toc, body]
    if variant == 'ambiguous':
        extra = replace(body, id='other-body', document_id='other', document_name='other.pdf')
        parents.append(extra)
        storage.append(extra)

    from app.utils.document_structure import build_document_structure_index
    anchor = build_document_structure_index([toc]).scopes[0].anchor
    anchors = (anchor,)
    if variant == 'ambiguous':
        extra_toc = replace(toc, id='toc-other', document_id='other', document_name='other.pdf')
        storage.append(extra_toc)
        anchors += (build_document_structure_index([extra_toc]).scopes[0].anchor,)
    resolution = LocatorResolution(plan.locator_plan.mentions[0],
        LocatorResolutionStatus.AMBIGUOUS if len(anchors) > 1 else LocatorResolutionStatus.RESOLVED,
        candidates=anchors, selected=anchors if len(anchors) == 1 else ())
    locator = plan.locator_plan.with_resolutions((resolution,))

    async def fetch(**kw):
        doc_id = kw.get('document_id') or (kw['anchor'].document_id if 'anchor' in kw else None)
        run_id = kw.get('ingestion_run_id') or (kw['anchor'].ingestion_run_id if 'anchor' in kw else None)
        rows = [p for p in storage if p.document_id == doc_id
                and p.ingestion_run_id == run_id
                and p.chunk_index >= kw['start_chunk_index']]
        return ActiveParentPage(tuple(rows[:kw['limit']]), reached_document_end=len(rows) <= kw['limit'])

    async def navigate(value, **kw):
        return await navigate_locator_plan(value, fetch_page_fn=fetch, **kw)

    monkeypatch.setattr('app.services.lean_retrieval.search_parent_chunks_hybrid', AsyncMock(return_value=parents))
    monkeypatch.setattr('app.services.lean_retrieval.fetch_active_parent_page', fetch)
    monkeypatch.setattr('app.services.lean_retrieval.get_reranker_service',
                        lambda: SimpleNamespace(rerank=AsyncMock(return_value=[])))
    result = await plan_lean_retrieval(plan=plan, organization_id='org', bot_id='bot', supabase=None,
        context_budget_chars=8000, retrieval_top_k=10, rerank_top_k=5, transform_fn=None,
        retrieve_fn=retrieve_and_rerank,
        embedding_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        locator_resolver_fn=AsyncMock(return_value=locator), navigation_fn=navigate)
    texts = '\n'.join(p.text for p in result.rag_result.parent_chunks)
    if variant == 'body':
        assert fact in texts
        assert 'Do not return this material' not in texts
        assert 'TABLE OF CONTENTS' not in texts
        assert result.rag_result.retrieval_trace['toc_body_recovery'] == 'resolved'
        from app.services.lean_answer import finalize_lean_response
        from tests.test_lean_answer import draft, reviewer
        answer = await finalize_lean_response(draft(fact, fact), result, review_fn=reviewer(True))
        assert answer.answer and fact in answer.answer
    elif variant == 'toc_request':
        assert f'Section {section}' in texts and ('12' in texts or 'TABLE OF CONTENTS' in texts)
    else:
        assert not result.rag_result.parent_chunks
