"""SOURCE_BOUNDARY_FRAGMENT_ACCEPTANCE: synthetic workshop/nursery prose."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
import json

import pytest

from app.services import lean_answer as lean
from app.services import lean_retrieval as retrieval
from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.evidence_slots import EvidenceSlotPlan
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.rag_pipeline import RerankedResult
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.vector_search import RetrievedParentChunk
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_review
from tests.test_reviewer_consistency import response


@pytest.mark.asyncio
@pytest.mark.parametrize('fragment', [
    'เครื่องมือที่ต้อง', 'เก็บถาดเพื่อ', 'รายการได้แก่',
    'Workers must', 'Tools such as', 'Store the pots (until inspection',
    'The supervisor said “keep the trays',
])
async def test_verbatim_dangling_fragment_is_not_a_complete_grounded_claim(fragment):
    verdict = unit_review(True)
    result = await lean.finalize_lean_response(response(fragment), planned(fragment), review_fn=verdict)
    assert result.answer is None and result.rejection_reason == 'lean_incomplete_claim_fragment'
    verdict.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('text', [
    'Workers must inspect the tools.', 'เก็บถาดเพื่อเตรียมการอบรม',
    "Workers' tools are stored here.", 'The supervisor said “keep the trays”.',
    '1) Inspect the tools before dispatch.', 'ก) เก็บถาดก่อนปิดเรือนเพาะชำ',
])
async def test_complete_predicates_quotes_and_possessives_still_pass(text):
    result = await lean.finalize_lean_response(response(text), planned(text), review_fn=unit_review(True))
    assert result.answer and text in result.answer


async def retrieve_boundary(monkeypatch, head, tail, *, in_pool=True, budget=10000, page_status='ok'):
    plan = replace(build_query_plan('Explain the handling rule.'),
        answer_spec=AnswerSpecification(AnswerShape.SCALAR), evidence_slot_plan=EvidenceSlotPlan(),
        resolved_documents=(AuthorizedDocument(id=head.document_id, name='Synthetic Workshop.pdf',
            status='ready', active_ingestion_run_id=head.ingestion_run_id),))
    rank = AsyncMock(return_value=[SimpleNamespace(original_index=0, score=0.9)])
    monkeypatch.setattr(retrieval, 'get_reranker_service', lambda: SimpleNamespace(rerank=rank))
    monkeypatch.setattr(retrieval, 'get_settings', lambda: SimpleNamespace(
        rag_lean_top_k=1, rag_lean_min_rerank_score=0, vector_search_top_k=10))
    fetch = AsyncMock(return_value=SimpleNamespace(status=page_status, parents=(tail,)))
    monkeypatch.setattr(retrieval, 'fetch_active_parent_page', fetch)
    pool = [head, tail] if in_pool else [head]
    result = await plan_and_retrieve(user_query=plan.original_query, query_plan=plan,
        organization_id='org', bot_id='bot', answer_path='lean', context_budget_chars=budget,
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        retrieve_fn=AsyncMock(return_value=RerankedResult(pool, [p.text for p in pool])))
    return result, fetch


def chunks(prefix, continuation):
    return [RetrievedParentChunk(id=name, document_id='workshop', ingestion_run_id='active',
        chunk_index=index, text=text) for name, index, text in (
            ('head', 3, prefix), ('tail', 4, continuation))]


@pytest.mark.asyncio
@pytest.mark.parametrize('prefix,continuation', [
    ('Workers must', 'inspect tools before dispatch.'),
    ('เก็บถาดเพื่อ', 'เตรียมการอบรมก่อนเปิดโรงเพาะชำ'),
])
async def test_available_adjacent_continuation_is_included_without_rewriting_sources(monkeypatch, prefix, continuation):
    head, tail = chunks(prefix, continuation)
    p, fetch = await retrieve_boundary(monkeypatch, head, tail)
    assert [p.text for p in p.rag_result.parent_chunks] == [prefix, continuation]
    fetch.assert_not_awaited()
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': prefix + ' ' + continuation, 'spans': ['s1.b1', 's2.b1'], 'entities': []}]})
    result = await lean.finalize_lean_response(raw, p, review_fn=unit_review(True))
    assert result.answer and prefix in result.answer and continuation in result.answer


@pytest.mark.asyncio
async def test_missing_continuation_uses_bounded_active_run_bot_scoped_fetch(monkeypatch):
    head, tail = chunks('Workers must', 'inspect tools before dispatch.')
    p, fetch = await retrieve_boundary(monkeypatch, head, tail, in_pool=False)
    assert [p.id for p in p.rag_result.parent_chunks] == ['head', 'tail']
    assert fetch.await_args.kwargs == dict(document_id='workshop', ingestion_run_id='active',
        organization_id='org', bot_id='bot', start_chunk_index=4, limit=1, supabase=None)


@pytest.mark.asyncio
@pytest.mark.parametrize('changes', [dict(document_id='other'), dict(ingestion_run_id='stale'), dict(chunk_index=7)])
async def test_continuation_never_crosses_document_run_or_nonadjacent_chunk(monkeypatch, changes):
    head, tail = chunks('Workers must', 'inspect tools before dispatch.')
    p, _ = await retrieve_boundary(monkeypatch, head, replace(tail, **changes), in_pool=False)
    assert [p.id for p in p.rag_result.parent_chunks] == ['head']


@pytest.mark.asyncio
async def test_continuation_cannot_overflow_context_budget(monkeypatch):
    head, tail = chunks('Workers must', 'inspect tools before dispatch.')
    p, _ = await retrieve_boundary(monkeypatch, head, tail, budget=len(head.text))
    assert [p.id for p in p.rag_result.parent_chunks] == ['head']
    assert p.rag_result.retrieval_trace['boundary_continuations'][0]['reason'] == 'context_budget_exceeded'


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['active_run_mismatch', 'document_not_eligible'])
async def test_unavailable_active_page_cannot_supply_a_continuation(monkeypatch, status):
    head, tail = chunks('Workers must', 'inspect tools before dispatch.')
    p, _ = await retrieve_boundary(monkeypatch, head, tail, in_pool=False, page_status=status)
    assert [p.id for p in p.rag_result.parent_chunks] == ['head']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefix,continuation",
    [
        ("Each module has two", "independent cooling loops."),
        ("แต่ละโมดูลมีองค์ประกอบที่ต้อง", "ตรวจสอบก่อนเปิดใช้งานระบบ"),
    ],
)
async def test_split_cardinal_clause_boundary_fetches_adjacent_continuation(
    monkeypatch, prefix: str, continuation: str
):
    head, tail = chunks(prefix, continuation)
    p, fetch = await retrieve_boundary(monkeypatch, head, tail, in_pool=False)
    assert [c.text for c in p.rag_result.parent_chunks] == [prefix, continuation]
    fetch.assert_awaited_once()
