"""OPEN_COLLECTION_COVERAGE_POLICY: independent depot/nursery inventories."""
from dataclasses import replace
import json

import pytest

from app.services import lean_answer as lean
from tests.test_field_scope_completeness import setup, review
from tests.test_lean_generation_retry import _mock_generation_transport


EXAMPLES = [
    ('Inspection covers crates and pallets.', ['Inspection covers crates.', 'Inspection covers pallets.']),
    ('Inspection covers trays and pots.', ['Inspection covers trays.', 'Inspection covers pots.']),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claims', EXAMPLES)
@pytest.mark.parametrize('legacy_query', [None, True])
async def test_independent_scope_attestation_allows_intact_plural_answer(source, claims, legacy_query):
    p, raw = setup(source, claims, collection=True, allow_partial=False)
    verdict = review([True, True], [1, 2])
    verdict.return_value.scope_complete = True
    verdict.return_value.query_satisfied = legacy_query
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer and not result.partial and result.scope_complete


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claims', EXAMPLES)
@pytest.mark.parametrize('attestation', [None, False])
async def test_unknown_or_incomplete_open_collection_delivers_limited_verified_facts(source, claims, attestation):
    p, raw = setup(source, claims, collection=True, allow_partial=False)
    verdict = review([True, True], [1, 2])
    verdict.return_value.collection_complete = attestation
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer and all(text in result.answer for text in claims)
    assert result.partial and not result.scope_complete and 'Limitation:' in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claims', EXAMPLES)
async def test_substantive_loss_vetoes_positive_collection_attestation(source, claims):
    p, raw = setup(source, claims, collection=True, allow_partial=False)
    verdict = review([True, False], [1, 2])
    verdict.return_value.collection_complete = True
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer and claims[0] in result.answer and claims[1] not in result.answer
    assert result.partial and not result.scope_complete


@pytest.mark.asyncio
@pytest.mark.parametrize('cardinality,operation', [('all', 'extract'), ('exact:3', 'extract'),
                                                 ('many', 'compare'), ('many', 'count')])
async def test_closed_or_strict_requests_cannot_deliver_incomplete_list(cardinality, operation):
    p, raw = setup('Inspection covers crates and pallets.', ['Inspection covers crates.'],
                   collection=True, allow_partial=False)
    p = replace(p, plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec,
        cardinality=cardinality, operation=operation)))
    verdict = review([True], [1])
    verdict.return_value.collection_complete = False
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer is None


@pytest.mark.asyncio
@pytest.mark.parametrize('field_refs,query_satisfied', [([], None), ([1], False)])
async def test_partial_delivery_never_overrides_missing_fields_or_unsatisfied_query(field_refs, query_satisfied):
    p, raw = setup('Inspection covers crates.', ['Inspection covers crates.'],
                   collection=True, allow_partial=False)
    verdict = review([True], field_refs)
    verdict.return_value.query_satisfied = query_satisfied
    verdict.return_value.collection_complete = True
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer is None


@pytest.mark.asyncio
async def test_explicit_three_item_enumeration_review_keeps_subset_partial():
    source = 'There are three inspection categories: crates, pallets and seals.'
    p, raw = setup(source, ['Inspection category: crates.'], collection=True, allow_partial=False)
    verdict = review([True], [1])
    verdict.return_value.collection_complete = False  # One item cannot cover the stated three.
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer and result.partial and not result.scope_complete


@pytest.mark.asyncio
@pytest.mark.parametrize('status,scope', [('partial', True), ('answered', False)])
async def test_explicit_partial_veto_survives_positive_coverage(status, scope):
    p, raw = setup('Inspection covers crates.', ['Inspection covers crates.'],
                   collection=True, status=status, allow_partial=False)
    verdict = review([True], [1])
    verdict.return_value.scope_complete = scope
    verdict.return_value.collection_complete = True
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer and result.partial and not result.scope_complete


@pytest.mark.asyncio
@pytest.mark.parametrize('complete', [True, False])
async def test_wire_review_requests_independent_collection_coverage(monkeypatch, complete):
    source, claims = EXAMPLES[0]
    p, raw = setup(source, claims, collection=True, allow_partial=False)
    payload = {'absence_claims': [], 'supported': [True, True], 'entity_mentions': [[], []],
               'field_support': {'inspection': [1, 2]}, 'auxiliary_claims': [],
               'auxiliary_drops': [], 'collection_complete': complete}
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps(payload)}}])
    result = await lean.finalize_lean_response(raw, p)
    assert result.answer and result.partial is not complete
    schema = calls[0]['format']
    assert 'collection_complete' in schema['required']
    assert not {'query_satisfied', 'scope_complete', 'status'}.intersection(schema['properties'])
    assert 'explicit stated total' in calls[0]['messages'][0]['content']


@pytest.mark.asyncio
async def test_wire_collection_review_missing_coverage_fails_closed(monkeypatch):
    source, claims = EXAMPLES[0]
    p, raw = setup(source, claims, collection=True, allow_partial=False)
    payload = {'absence_claims': [], 'supported': [True, True], 'entity_mentions': [[], []],
               'field_support': {'inspection': [1, 2]}}
    _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps(payload)}}])
    result = await lean.finalize_lean_response(raw, p)
    assert result.answer is None and result.rejection_reason == 'lean_support_review_failed'


@pytest.mark.asyncio
async def test_five_surviving_items_are_not_discarded_for_sixth_rejection():
    items = ['crates', 'pallets', 'seals', 'trays', 'pots', 'seedlings']
    claims = [f'Inspection covers {item}.' for item in items]
    p, raw = setup(' '.join(claims), claims, collection=True, allow_partial=False)
    verdict = review([True] * 5 + [False], list(range(1, 7)))
    verdict.return_value.collection_complete = True
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer and all(text in result.answer for text in claims[:5])
    assert claims[5] not in result.answer and result.partial and not result.scope_complete
