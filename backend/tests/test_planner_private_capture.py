"""Opt-in rejected-payload custody; planner decisions and public data unchanged."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import semantic_query_planner as planner
from app.services.grounded_answer import grounded_trace_metadata
from evaluation import run_archetype_benchmark as runner
from tests.test_lean_answer import planned
from tests.test_semantic_query_planner import (
    READY_DOCUMENT, _PlannerClient, _planner_wire_payload, _planner_settings,
)


DOMAINS = ['What is the workshop access condition?', 'แปลงสมุนไพรมีเงื่อนไขการให้น้ำอย่างไร']


def client_setup(monkeypatch, query, *, recover=False):
    original = _planner_wire_payload(standalone_query=query, qualifiers=[{
        'kind': 'condition', 'key': 'access', 'value': '',
        'description': 'private synthetic condition', 'excluded': not recover,
    }])
    repaired = _planner_wire_payload(standalone_query=query, qualifiers=[{
        **original['qualifiers'][0], 'value': 'permit required' if recover else '',
    }])
    client = _PlannerClient([original, repaired])
    monkeypatch.setattr(planner, 'get_settings', lambda: _planner_settings())
    monkeypatch.setattr(planner.httpx, 'AsyncClient', lambda **kwargs: client)
    return original, repaired, client


@pytest.mark.asyncio
@pytest.mark.parametrize('query', DOMAINS)
async def test_rejected_original_and_repair_remain_private(monkeypatch, query, caplog):
    original, repaired, client = client_setup(monkeypatch, query)
    trace = {}
    with pytest.raises(planner.SemanticPlannerError, match='incomplete_qualifiers_constraint') as caught:
        await planner.plan_semantic_query(user_query=query, previous_query=None,
            authorized_documents=(READY_DOCUMENT,), private_trace=trace)
    payloads = trace['_planner_private_rejected_payloads']
    assert [p['stage'] for p in payloads] == ['original', 'repair']
    assert [json.loads(p['raw_json']) for p in payloads] == [original, repaired]
    assert [p['error_code'] for p in payloads] == ['incomplete_qualifiers_constraint'] * 2
    assert len(client.calls) == 2
    assert query in client.calls[1][1]['messages'][1]['content']
    assert caught.value.planner_retry['attempts'] == 1
    assert query not in str(caught.value) and query not in caplog.text
    public = grounded_trace_metadata(planned('A synthetic rule.'), claim_answer=None,
        repair_trace=SimpleNamespace(to_dict=lambda: {}), generation_trace=trace)
    assert '_planner_private_rejected_payloads' not in public
    assert 'private synthetic condition' not in json.dumps(public)


@pytest.mark.asyncio
async def test_successful_repair_captures_only_rejected_original(monkeypatch):
    original, _, client = client_setup(monkeypatch, DOMAINS[0], recover=True)
    trace = {}
    result = await planner.plan_semantic_query(user_query=DOMAINS[0], previous_query=None,
        authorized_documents=(READY_DOCUMENT,), private_trace=trace)
    assert result.planner_retry['recovered']
    assert len(client.calls) == 2
    assert [json.loads(p['raw_json']) for p in trace['_planner_private_rejected_payloads']] == [original]


@pytest.mark.asyncio
async def test_default_live_planner_has_no_payload_capture(monkeypatch):
    _, _, client = client_setup(monkeypatch, DOMAINS[0])
    with pytest.raises(planner.SemanticPlannerError) as caught:
        await planner.plan_semantic_query(user_query=DOMAINS[0], previous_query=None,
            authorized_documents=(READY_DOCUMENT,))
    assert len(client.calls) == 2
    assert '_planner_private_rejected_payloads' not in vars(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize('repair', [False, True])
async def test_malformed_json_body_is_captured_without_logging(monkeypatch, repair, caplog):
    _, _, client = client_setup(monkeypatch, DOMAINS[0])
    client.responses = (
        [client.responses[0], 'Malformed synthetic JSON']
        if repair
        else ['Malformed synthetic JSON', 'Malformed synthetic JSON']
    )
    trace = {}
    with pytest.raises(planner.SemanticPlannerError):
        await planner.plan_semantic_query(user_query=DOMAINS[0], previous_query=None,
            authorized_documents=(READY_DOCUMENT,), private_trace=trace)
    captures = trace['_planner_private_rejected_payloads']
    assert [p['stage'] for p in captures] == ['original', 'repair']
    assert json.loads(captures[-1]['raw_json']) == 'Malformed synthetic JSON'
    assert len(client.calls) == 2
    assert 'Malformed synthetic JSON' not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['legacy', 'lean'])
async def test_actual_benchmark_opts_in_without_changing_timings_or_retries(monkeypatch, path):
    original, repaired, _ = client_setup(monkeypatch, DOMAINS[0])
    async def plan_call(*, user_query, semantic_plan_fn, **kwargs):
        return await semantic_plan_fn(user_query=user_query, previous_query=None,
                                      authorized_documents=(READY_DOCUMENT,))
    monkeypatch.setattr(runner, 'build_semantic_query_plan', plan_call)
    execute = AsyncMock(side_effect=AssertionError('No grounded turn after planner failure'))
    monkeypatch.setattr(runner, 'execute_grounded_turn', execute)
    result = await runner.run_bot_query({'query': DOMAINS[0], 'id': 'synthetic-private-capture',
        'archetype': 'synthetic', 'key_factual_anchors': [], 'answerable': True}, None, answer_path=path)
    trace = result['generation_trace']
    assert [json.loads(p['raw_json']) for p in trace['_planner_private_rejected_payloads']] == [original, repaired]
    assert result['outcome'] == 'SYSTEM_ERROR'
    assert trace['planner_retry']['attempts'] == 1
    assert result['stage_timings_seconds']['semantic_planning_seconds'] >= 0
    assert result['stage_timings_seconds']['grounded_turn'] is None
    execute.assert_not_awaited()
