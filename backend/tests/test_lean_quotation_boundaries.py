"""Quoted delivery cannot manufacture adjacency across evidence boundaries."""
import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.lean_answer import SupportReview, finalize_lean_response
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk


DOMAINS = [
    ('Harbor gate closes at dusk.', 'Emergency craft are exempt.',
     'Dock records are archived.', 'Quote the passage verbatim.'),
    ('ประตูสวนปิดเวลาเย็น', 'ยกเว้นรถพยาบาล',
     'เจ้าหน้าที่ลงทะเบียนที่ศาลา', 'คัดข้อความตามต้นฉบับ'),
]


def plan(texts, question):
    query = build_query_plan(question)
    query = replace(query, answer_spec=AnswerSpecification(AnswerShape.SCALAR, operation='extract'))
    parents = [RetrievedParentChunk(id=f'p{i}', document_id=f'd{i}',
        text=text, ingestion_run_id='active') for i, text in enumerate(texts)]
    return PlannedRetrieval(query, fallback_transformed_query(question, 'synthetic'), [],
        RerankedResult(parents, list(texts)), answer_path='lean')


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second,middle,question', DOMAINS)
@pytest.mark.parametrize('separate_sources', [False, True])
async def test_quotation_rejects_artificial_join(first, second, middle, question, separate_sources):
    sources = [first, second] if separate_sources else [f'{first}\n\n{middle}\n\n{second}']
    raw = json.dumps({'status': 'answered', 'missing_fields': [],
        'evidence': [{'source': 1, 'quote': first},
                     {'source': 2 if separate_sources else 1, 'quote': second}],
        'claims': [{'text': f'{first} {second}', 'evidence': [1, 2]}]})
    review = AsyncMock(return_value=SupportReview(supported=[True],
        query_satisfied=True, scope_complete=True))
    result = await finalize_lean_response(raw, plan(sources, question), review_fn=review)
    assert result.answer is None
    assert result.rejection_reason == 'lean_nonverbatim_quotation'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second,middle,question', DOMAINS)
async def test_separately_cited_quotations_remain_valid(first, second, middle, question):
    raw = json.dumps({'status': 'answered', 'missing_fields': [],
        'evidence': [{'source': 1, 'quote': first}, {'source': 1, 'quote': second}],
        'claims': [{'text': first, 'evidence': [1]}, {'text': second, 'evidence': [2]}]})
    review = AsyncMock(return_value=SupportReview(supported=[True, True],
        query_satisfied=True, scope_complete=True))
    result = await finalize_lean_response(raw,
        plan([f'{first}\n\n{middle}\n\n{second}'], question), review_fn=review)
    assert result.answer is not None
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second,middle,question', DOMAINS)
async def test_multi_evidence_paraphrases_still_require_semantic_review(first, second, middle, question):
    raw = json.dumps({'status': 'answered', 'missing_fields': [],
        'evidence': [{'source': 1, 'quote': first}, {'source': 1, 'quote': second}],
        'claims': [{'text': f'{first} {second}', 'evidence': [1, 2]}]})
    for supported in (True, False):
        review = AsyncMock(return_value=SupportReview(supported=[supported],
            query_satisfied=True, scope_complete=True))
        result = await finalize_lean_response(raw,
            plan([f'{first}\n\n{middle}\n\n{second}'], 'Summarize the access policy.'),
            review_fn=review)
        assert (result.answer is not None) is supported
        review.assert_awaited_once()
