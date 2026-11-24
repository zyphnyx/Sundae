"""Independent semantic support and server aggregation contracts."""
import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from tests.test_reviewer_consistency import EXAMPLES, request, response
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


def review(fields, supported=(True,), entities=(True,)):
    return AsyncMock(return_value=lean.SupportReview(
        supported=list(supported), entities_complete=list(entities), field_support=fields))


@pytest.mark.asyncio
@pytest.mark.parametrize('source,owner,date', EXAMPLES)
async def test_complete_fields_derive_aggregate_without_model_flags(source, owner, date):
    trace = {}
    result = await lean.finalize_lean_response(response(source, [owner]), request(source),
        review_fn=review({'owner': [1], 'date': [1]}), trace=trace)
    assert result.answer and result.query_satisfied and result.scope_complete
    assert trace['_lean_private_derived_review']['status'] == 'answered'


@pytest.mark.asyncio
@pytest.mark.parametrize('fields', [{'owner': [1], 'date': []}, {'owner': [], 'date': []}, None])
@pytest.mark.parametrize('allow_partial', [False, True])
async def test_missing_required_field_never_accepts(fields, allow_partial):
    source, owner, _ = EXAMPLES[0]
    p = request(source)
    p = replace(p, plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec, allow_partial=allow_partial)))
    result = await lean.finalize_lean_response(response(source, [owner]), p, review_fn=review(fields))
    if allow_partial and fields == {'owner': [1], 'date': []}:
        assert result.answer is not None
        assert result.partial is True
        assert result.scope_complete is False
        assert result.query_satisfied is True
        assert result.limitation_notice is not None and 'Inspection day' in result.limitation_notice
    else:
        assert result.answer is None
        assert result.rejection_reason == ('lean_query_unsatisfied' if allow_partial else 'lean_required_scope_incomplete')


@pytest.mark.asyncio
async def test_rejected_claim_cannot_supply_required_fields():
    source, owner, _ = EXAMPLES[0]
    result = await lean.finalize_lean_response(response(source, [owner]), request(source),
        review_fn=review({'owner': [1], 'date': [1]}, entities=(False,)))
    assert result.answer is None and result.rejection_reason == 'lean_claim_unsupported'


@pytest.mark.asyncio
async def test_field_reference_to_pruned_claim_does_not_cover_field():
    source, owner, _ = EXAMPLES[0]
    payload = json.loads(response(source, [owner]))
    payload['claims'].append({'text': 'The chamber is reserved for visitors.', 'spans': ['s1.b1'], 'entities': []})
    result = await lean.finalize_lean_response(json.dumps(payload), request(source),
        review_fn=review({'owner': [1], 'date': [2]}, supported=(True, False), entities=(True, False)))
    assert result.answer is None and result.rejection_reason == 'lean_required_scope_incomplete'


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,query', [
    ('ผู้ตรวจ: มาลี ผู้อนุมัติ: กานต์', 'มาลีเป็นผู้อนุมัติ', 'ใครเป็นผู้อนุมัติ'),
    ('The cabinet is green.', 'Maintenance is not available.', 'Is maintenance available?'),
])
async def test_wrong_role_and_unproven_negation_fail_closed(source, claim, query):
    result = await lean.finalize_lean_response(response(claim), planned(source, query=query),
        review_fn=review(None, supported=(False,)))
    assert result.answer is None


@pytest.mark.asyncio
async def test_obsolete_wire_status_cannot_force_refusal(monkeypatch):
    source, owner, _ = EXAMPLES[0]
    payload = {"absence_claims": [], 'supported': [True], 'entity_mentions': [[owner]],
               'field_support': {'owner': [1], 'date': [1]},
               'status': 'not_found', 'query_satisfied': False, 'scope_complete': False}
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps(payload)}}])
    result = await lean.finalize_lean_response(response(source, [owner]), request(source))
    assert result.answer and result.query_satisfied and result.scope_complete and not result.refused
    for key in ('status', 'query_satisfied', 'scope_complete'):
        assert key not in calls[0]['format']['properties']
        assert key not in calls[0]['format']['required']
        assert key not in calls[0]['messages'][0]['content']


@pytest.mark.asyncio
@pytest.mark.parametrize('configured', [None, 'synthetic-review-model'])
async def test_review_model_selection_and_generator_stability(monkeypatch, configured):
    settings = lean.get_settings()
    monkeypatch.setattr(settings, 'reviewer_model', configured)
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': '{}'}}] * 2)
    trace = {}
    for stage in ('generation', 'review'):
        await lean._chat([{'role': 'user', 'content': 'test'}], {'type': 'object'},
                         output_tokens=256, stage=stage, trace=trace)
    assert calls[0]['model'] == settings.llm_model
    assert calls[1]['model'] == (configured or settings.llm_model)
    assert trace['lean_ollama'][1]['model'] == calls[1]['model']


@pytest.mark.asyncio
async def test_target_subject_included_in_review_prompt(monkeypatch):
    source, owner, _ = EXAMPLES[0]
    payload = {"absence_claims": [], 'supported': [True], 'entity_mentions': [[owner]],
               'field_support': {'owner': [1], 'date': [1]}}
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps(payload)}}])
    p = request(source)
    p = replace(p, plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec, scope={'subject': 'Synthetic Target Entity'})))
    await lean.finalize_lean_response(response(source, [owner]), p)
    system_prompt = calls[0]['messages'][0]['content']
    assert 'The requested subject/entity is: "Synthetic Target Entity"' in system_prompt
    assert 'MUST specifically pertain to and prove facts about "Synthetic Target Entity"' in system_prompt
