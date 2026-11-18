"""ENTITY_CATALOG_VERDICT_CONFLATION: depot schedules and orchard ownership."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned
from tests.test_reviewer_consistency import response
from tests.test_lean_generation_retry import _mock_generation_transport


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['Inspection lasts 9 days.', 'การตรวจใช้เวลา 8 วัน',
                                  'Inspection is on 6 March 2028.'])
async def test_supported_duration_without_names_ignores_obsolete_false_flag(source):
    p = planned(source)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORD,
        requested_fields=(RequestedField('schedule', 'Inspection schedule', True),))))
    trace = {}
    result = await lean.finalize_lean_response(response(source), p, trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            entity_mentions=[[]], entities_complete=[False], field_support={'schedule': [1]})))
    assert result.answer and source in result.answer and not result.partial
    assert trace['lean_entity_audit'] == [{'mentions': [], 'unsupported': [], 'not_in_claim': []}]


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,mention', [
    ('Orchard owner: Elena.', 'Orchard owner: Elina.', 'Elina'),
    ('ผู้รับผิดชอบโรงเก็บชื่อกมล', 'ผู้รับผิดชอบโรงเก็บชื่อวิชัย', 'วิชัย'),
    ('Owner: Cedar Logistics.', 'Owner: Juniper Logistics.', 'Juniper Logistics'),
    ('Device: OrchardPump.', 'Device: MeadowValve.', 'MeadowValve'),
    ('Site: Birch Harbour.', 'Site: Aspen Ridge.', 'Aspen Ridge'),
    ('Method: magnetic cooling.', 'Method: catalytic cooling.', 'catalytic cooling'),
])
async def test_reviewer_audit_catches_changed_name_omitted_from_generator_catalog(source, claim, mention):
    result = await lean.finalize_lean_response(response(claim), planned(source),
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            entity_mentions=[[mention]], entities_complete=[True])))
    assert result.answer is None and result.rejection_reason == 'lean_claim_unsupported'


@pytest.mark.asyncio
async def test_generator_declared_changed_name_still_fails_before_review():
    review = AsyncMock()
    result = await lean.finalize_lean_response(response('Orchard owner: Elina.', ['Elina']),
        planned('Orchard owner: Elena.'), review_fn=review)
    assert result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_invented_audit_mention_fails_closed(monkeypatch):
    monkeypatch.setattr(lean, '_chat', AsyncMock(return_value='{"entity_mentions":[["Elena"]]}'))
    result = await lean.finalize_lean_response(response('Inspection lasts 9 days.'),
        planned('Inspection duration: 9 days.'), review_fn=AsyncMock(return_value=lean.SupportReview(
            supported=[True], entity_mentions=[['Elena']])))
    assert result.answer is None


@pytest.mark.asyncio
async def test_wire_requests_concrete_mentions_and_rejects_boolean_only_response(monkeypatch):
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps({
        'supported': [True], 'entities_complete': [False]})}}])
    result = await lean.finalize_lean_response(response('Inspection lasts 9 days.'), planned('Inspection lasts 9 days.'))
    assert result.answer is None and result.rejection_reason == 'lean_support_review_failed'
    assert 'entity_mentions' in calls[0]['format']['required']
    assert 'entities_complete' not in calls[0]['format']['properties']
