"""MULTI_PROPERTY_SLOT_STARVATION: independent orchard/workshop requests."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services import lean_retrieval as retrieval
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.query_transformer import fallback_transformed_query
from app.services.vector_search import RetrievedParentChunk
from tests.test_lean_answer import planned
from tests.test_lean_retrieval import _ready_document


DOMAINS = [('Orchard Guide', 'watering schedule', 'storage conditions'),
           ('Workshop Guide', 'inspection cycle', 'dispatch requirements')]


def property_plan(title, first, second):
    broad = f'Explain {first} and {second} from {title}.'
    slots = tuple(EvidenceSlot(slot_id=f'property-{i}', subject=None, property=key,
        request_text=description, retrieval_query=broad, requirement=SlotRequirement.REQUIRED,
        ordinal=i) for i, (key, description) in enumerate((('first', first), ('second', second)), 1))
    plan = replace(build_query_plan(broad), answer_spec=AnswerSpecification(AnswerShape.RECORD,
        requested_fields=tuple(RequestedField(slot.property, slot.request_text, True) for slot in slots),
        scope={'document': title}), evidence_slot_plan=EvidenceSlotPlan(slots=slots),
        resolved_documents=(_ready_document('guide', title + '.pdf'),))
    return plan, slots


@pytest.mark.asyncio
@pytest.mark.parametrize('title,first,second', DOMAINS)
async def test_shared_broad_query_becomes_property_specific_and_reserves_tight_parent_slots(monkeypatch, title, first, second):
    plan, slots = property_plan(title, first, second)
    texts = [f'General discussion of {first}. ' * 30, f'{first}: recorded here.', f'{second}: recorded here.']
    parents = [RetrievedParentChunk(id=f'p{i}', document_id='guide', document_name=title + '.pdf',
        ingestion_run_id='active', text=text, chunk_index=i) for i, text in enumerate(texts)]
    monkeypatch.setattr(retrieval, 'search_parent_chunks_hybrid', AsyncMock(return_value=[parents[0]]))
    monkeypatch.setattr(retrieval, 'fetch_document_overview_chunks', AsyncMock(return_value=parents[1:]))
    async def rank(*, query, passages, top_k, **kwargs):
        # A broad query scores the long opening highest; focused property
        # queries have independent preferred candidates, with overlapping tails.
        if first in query and second not in query:
            order = [1, 0, 2]
        elif second in query and first not in query:
            order = [2, 0, 1]
        else:
            order = [0, 1, 2]
        return [SimpleNamespace(original_index=i, score=0.95 - n * 0.1)
                for n, i in enumerate(order[:top_k])]
    rerank = AsyncMock(side_effect=rank)
    monkeypatch.setattr(retrieval, 'get_reranker_service', lambda: SimpleNamespace(rerank=rerank))
    monkeypatch.setattr(retrieval, 'get_settings', lambda: SimpleNamespace(
        vector_search_top_k=10, rag_lean_top_k=2, rag_lean_min_rerank_score=0))
    budget = len(texts[1]) + len(texts[2])
    result = await plan_and_retrieve(user_query=plan.original_query, query_plan=plan,
        organization_id='org', bot_id='bot', answer_path='lean', context_budget_chars=budget,
        transform_fn=AsyncMock(return_value=fallback_transformed_query(plan.original_query, 'synthetic')),
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])))
    local_queries = [call.kwargs['query'] for call in rerank.await_args_list[:-1]]
    assert len(set(local_queries)) == 2
    assert any(first in q and second not in q for q in local_queries)
    assert any(second in q and first not in q for q in local_queries)
    assert {p.id for p in result.rag_result.parent_chunks} == {'p1', 'p2'}
    assert sum(len(p.text) for p in result.rag_result.parent_chunks) <= budget
    assert result.rag_result.retrieval_trace['missing_required_slot_ids'] == []
    assert result.rag_result.retrieval_trace['property_relation_assessed'] is False


@pytest.mark.parametrize('title,first,second', DOMAINS)
def test_final_prompt_budget_preserves_distinct_properties_before_extra_detail(monkeypatch, title, first, second):
    plan, slots = property_plan(title, first, second)
    texts = [first + ' details ' * 100, first + '.', second + '.']
    p = planned(*texts, query=plan.original_query)
    parents = [replace(parent, evidence_slot_ids=(slots[0 if i < 2 else 1].slot_id,))
               for i, parent in enumerate(p.rag_result.parent_chunks)]
    p = replace(p, plan=plan, rag_result=replace(p.rag_result, parent_chunks=parents))
    budget = len(texts[0]) + 1  # The first large property fits alone, but starves the second.
    def fits(messages, _reserve):
        payload = json.loads(messages[-1]['content'])
        return sum(len(unit['text']) for source in payload['sources'] for unit in source['units']) <= budget
    monkeypatch.setattr(lean, '_prompt_fits', fits)
    bounded = lean.prepare_lean_context(p)
    assert {parent.id for parent in bounded.rag_result.parent_chunks} == {'p1', 'p2'}
    assert set(bounded.rag_result.context_omitted_parent_ids) == {'p0'}


def test_missing_property_has_no_invented_candidate_and_empty_budget_stays_empty():
    _plan, slots = property_plan(*DOMAINS[0])
    parent = RetrievedParentChunk(id='first-only', document_id='guide', text='Only the first property.',
        evidence_slot_ids=(slots[0].slot_id,))
    selected = retrieval._select_with_required_slot_coverage(parents=[parent], ranked=[parent],
        required_slots=slots, limit=2, per_slot_candidates={slots[0].slot_id: [parent.id], slots[1].slot_id: []})
    assert selected == [parent] and slots[1].slot_id not in retrieval._parent_slot_ids(parent)
    selected = retrieval._select_with_required_slot_coverage(parents=[parent], ranked=[parent],
        required_slots=slots, limit=2, context_budget_chars=1)
    assert selected == []


def test_one_available_source_can_cover_two_candidates_without_duplication():
    _plan, slots = property_plan(*DOMAINS[1])
    parent = RetrievedParentChunk(id='joint', document_id='guide', text='Both properties are recorded.',
        evidence_slot_ids=tuple(slot.slot_id for slot in slots))
    selected = retrieval._select_with_required_slot_coverage(parents=[parent], ranked=[parent],
        required_slots=slots, limit=1)
    assert selected == [parent]


def test_distinct_existing_subqueries_are_preserved():
    plan, slots = property_plan(*DOMAINS[1])
    focused = tuple(replace(slot, retrieval_query=slot.request_text) for slot in slots)
    assert [retrieval._slot_acquisition_query(plan, slot, focused) for slot in focused] == [
        slot.retrieval_query for slot in focused]
