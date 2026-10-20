"""ENTITY_AUDIT_SCOPE_CONTAMINATION: independent orchard and harbor facts."""
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned
from tests.test_reviewer_consistency import response


@pytest.mark.asyncio
@pytest.mark.parametrize('name,other', [('Iris Vale', 'Cedar Workshop'), ('Nora Reed', 'Harbor Office')])
@pytest.mark.parametrize('altered', [False, True])
async def test_source_only_inventory_is_reextracted_from_claim_and_names_still_checked(monkeypatch, name, other, altered):
    actual = name + 'x' if altered else name
    source = f'{name} manages {other}. Source-only background.'
    claim = f'{actual} manages {other}.'
    repair = AsyncMock(return_value=json.dumps({'entity_mentions': [[actual, other]]}))
    monkeypatch.setattr(lean, '_chat', repair)
    trace = {}
    result = await lean.finalize_lean_response(response(claim), planned(source), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            entity_mentions=[[name, other, 'Source-only background', 'Invented context prose']])))
    repair.assert_awaited_once()
    request = json.loads(repair.await_args.args[0][1]['content'])
    assert request == {'claims': [claim]}
    assert 'Source-only background' not in json.dumps(repair.await_args.args[0])
    assert bool(result.answer) is (not altered)
    assert trace['lean_entity_audit'][0]['unsupported'] == ([actual] if altered else [])
    assert trace['lean_entity_audit'][0]['not_in_claim'] == []


@pytest.mark.asyncio
async def test_entity_free_duration_can_be_repaired_without_inventing_names(monkeypatch):
    repair = AsyncMock(return_value='{"entity_mentions":[[]]}')
    monkeypatch.setattr(lean, '_chat', repair)
    result = await lean.finalize_lean_response(response('Inspection lasts 9 days.'),
        planned('Inspection lasts 9 days.'), review_fn=AsyncMock(return_value=lean.SupportReview(
            supported=[True], entity_mentions=[['Unrelated Registry']])))
    assert result.answer
    repair.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('reply', ['{"entity_mentions":[["Other Person"]]}', '{"entity_mentions":[]}', '{'])
async def test_failed_extraction_is_explicit_protocol_failure_and_never_retried_again(monkeypatch, reply):
    repair = AsyncMock(return_value=reply)
    monkeypatch.setattr(lean, '_chat', repair)
    trace = {}
    result = await lean.finalize_lean_response(response('Iris manages the nursery.'),
        planned('Iris manages the nursery.'), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[['Elsewhere']])))
    assert not result.answer and result.rejection_reason == 'lean_support_review_failed'
    assert trace['lean_final_error']['code'] == 'lean_review_malformed_response'
    repair.assert_awaited_once()


@pytest.mark.asyncio
async def test_repair_cannot_erase_existing_local_unsupported_name(monkeypatch):
    repair = AsyncMock(return_value='{"entity_mentions":[[]]}')
    monkeypatch.setattr(lean, '_chat', repair)
    result = await lean.finalize_lean_response(response('Elina manages the orchard.'),
        planned('Elena manages the orchard.'), review_fn=AsyncMock(return_value=lean.SupportReview(
            supported=[True], entity_mentions=[['Elina', 'Outside Registry']])))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'
    repair.assert_awaited_once()
