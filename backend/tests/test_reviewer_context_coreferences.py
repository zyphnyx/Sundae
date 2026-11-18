"""REVIEWER_CONTEXT_COREFERENCE_ENTITY_REJECTION: independent mutual/cooperative contexts."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.semantic_query_planner import AuthorizedDocument
from tests.test_lean_answer import planned
from tests.test_reviewer_consistency import response
from tests.test_lean_generation_retry import _mock_generation_transport


NAMES = ['Aster Mutual', 'Birch Cooperative']


@pytest.mark.asyncio
@pytest.mark.parametrize('name', NAMES)
@pytest.mark.parametrize('context', ['source', 'query', 'document', 'subject'])
async def test_supported_anaphoric_claim_survives_context_echo(monkeypatch, name, context):
    monkeypatch.setattr(lean, "_chat", AsyncMock(return_value='{"entity_mentions":[[]]}'))
    claim = 'The company opens at noon.'
    p = planned(f'{name}. {claim}' if context == 'source' else claim,
                query=f'When does {name} open?' if context == 'query' else 'When does the company open?')
    if context == 'document':
        p = replace(p, plan=replace(p.plan, resolved_documents=(
            AuthorizedDocument('d0', name + '.pdf', 'ready', 'active'),)))
    if context == 'subject':
        p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
            AnswerShape.SCALAR, scope={'subject': name})))
    trace = {}
    result = await lean.finalize_lean_response(response(claim), p, trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[name]])))
    assert result.answer and claim in result.answer
    audit = trace['lean_entity_audit'][0]
    assert audit['ignored_mentions'] == [name]
    assert audit['unsupported'] == audit['not_in_claim'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('name', NAMES)
async def test_question_topic_echo_defers_to_affirmative_semantic_verdict(name):
    claim = f'{name} opens at noon.'
    trace = {}
    result = await lean.finalize_lean_response(response(claim),
        planned('The other company opens at noon.', query=f'When does {name} open?'),
        trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[name]])))
    assert result.answer
    assert trace['lean_entity_audit'][0]['question_echo_mentions'] == [name]


@pytest.mark.asyncio
@pytest.mark.parametrize('name', NAMES)
async def test_unanchored_extra_audit_name_still_fails_closed(monkeypatch, name):
    monkeypatch.setattr(lean, "_chat", AsyncMock(return_value='{"entity_mentions":[["Still Outside"]]}'))
    claim = 'The company opens at noon.'
    result = await lean.finalize_lean_response(response(claim), planned('The company opens its doors at noon.'),
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[name]])))
    assert not result.answer and result.rejection_reason == 'lean_support_review_failed'


@pytest.mark.asyncio
async def test_reviewer_prompt_requires_literal_names_without_coreference(monkeypatch):
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps({
        "absence_claims": [],
        'supported': [True], 'entity_mentions': [[]]})}}])
    claim = 'The company opens at noon.'
    result = await lean.finalize_lean_response(response(claim), planned(claim))
    assert result.answer
    prompt = calls[0]['messages'][0]['content']
    assert 'Do not resolve' in prompt and 'pronouns' in prompt
