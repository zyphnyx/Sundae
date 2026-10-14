"""EVIDENCE_BUDGET_CAPACITY: generated inventories outside evaluation data."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_outcome import AnswerOutcome
from app.services.grounded_answer import finalize_response_for_path
from app.services.lean_source_spans import catalog_source_spans
from app.services.lean_verification import (
    LeanDraft, compact_review_draft, normalize_span_payload, resolve_evidence_spans,
)
from tests.test_lean_answer import planned


def inventory(count):
    lines = [f'Inventory label {chr(97 + i // 26)}{chr(97 + i % 26)} is recorded.' for i in range(count)]
    source = '\n\n'.join(lines)
    spans = catalog_source_spans([SimpleNamespace(text=source)])
    assert len(spans) == count
    payload = {'claims': [{'text': lines[0], 'spans': [s['span_id'] for s in spans], 'entities': []}],
               'status': 'answered', 'missing_fields': []}
    return source, spans, payload, lines


@pytest.mark.parametrize('count', [30, 40, 48])
def test_capacity_normalizes_resolves_compacts_and_validates(count):
    source, spans, payload, _ = inventory(count)
    draft = LeanDraft.model_validate(normalize_span_payload(payload, spans))
    resolved, valid = resolve_evidence_spans(draft, spans, {1: source}, stage='test')
    compact = compact_review_draft(resolved, resolved.claims)
    validated = LeanDraft.model_validate(compact.model_dump())
    assert len(validated.evidence) == count
    assert validated.claims[0].evidence == list(range(1, count + 1))
    assert valid == set(range(1, count + 1))


def test_repeated_references_deduplicate_without_discarding_unique_evidence():
    _, spans, payload, _ = inventory(48)
    payload['claims'][0]['spans'] *= 2
    result = normalize_span_payload(payload, spans)
    assert len(result['evidence']) == 48
    assert result['claims'][0]['evidence'] == list(range(1, 49))


def test_duplicate_legacy_table_remaps_old_indices_safely():
    source, spans, payload, _ = inventory(48)
    payload = normalize_span_payload(payload, spans)
    payload['evidence'].append(dict(payload['evidence'][0]))
    payload['claims'][0]['evidence'] = [49, 48]
    result = LeanDraft.model_validate(normalize_span_payload(payload, spans))
    assert len(result.evidence) == 48
    assert result.claims[0].evidence == [1, 48]


def test_duplicate_legacy_claim_links_are_bounded_by_unique_references():
    _, spans, payload, _ = inventory(40)
    payload = normalize_span_payload(payload, spans)
    payload['claims'][0]['evidence'] *= 2
    result = LeanDraft.model_validate(normalize_span_payload(payload, spans))
    assert result.claims[0].evidence == list(range(1, 41))


def test_duplicate_quote_expansion_compacts_and_remaps_resolution_trace():
    source, spans, _, lines = inventory(30)
    quote = {'source': 1, 'quote': ' ... '.join(lines)}
    draft = LeanDraft.model_validate({'evidence': [quote, quote],
        'claims': [{'text': lines[0], 'evidence': [1, 2]}], 'status': 'answered', 'missing_fields': []})
    trace = {}
    resolved, valid = resolve_evidence_spans(draft, spans, {1: source}, stage='test', trace=trace)
    LeanDraft.model_validate(resolved.model_dump())
    assert len(resolved.evidence) == 30 and valid == set(range(1, 31))
    assert resolved.claims[0].evidence == list(range(1, 31))
    mappings = trace['_lean_private_reference_mappings'][0]['original_to_resolved_evidence']
    assert mappings == {'1': list(range(1, 31)), '2': list(range(1, 31))}


@pytest.mark.asyncio
async def test_unique_legacy_table_overflow_is_clarification():
    source, spans, _, lines = inventory(49)
    payload = {'evidence': [{'source': 1, 'span_id': s['span_id']} for s in spans],
               'claims': [{'text': lines[0], 'evidence': [1]}], 'status': 'answered', 'missing_fields': []}
    result = await finalize_response_for_path(json.dumps(payload), planned(source), generation_trace={})
    assert result.outcome is AnswerOutcome.CLARIFICATION and result.rejection_reason == 'lean_evidence_limit'


@pytest.mark.asyncio
async def test_unique_overflow_is_controlled_and_never_system_error():
    source, _, payload, _ = inventory(49)
    result = await finalize_response_for_path(json.dumps(payload), planned(source), generation_trace={})
    assert result.outcome is AnswerOutcome.CLARIFICATION
    assert not result.outcome.answered and not result.outcome.refused
    assert result.rejection_reason == 'lean_evidence_limit'


@pytest.mark.asyncio
async def test_quote_expansion_overflow_is_controlled():
    source, _, _, lines = inventory(49)
    payload = {'evidence': [{'source': 1, 'quote': ' ... '.join(lines)}],
               'claims': [{'text': lines[0], 'evidence': [1]}], 'status': 'answered', 'missing_fields': []}
    result = await finalize_response_for_path(json.dumps(payload), planned(source), generation_trace={})
    assert result.outcome is AnswerOutcome.CLARIFICATION
    assert result.rejection_reason == 'lean_evidence_limit'


@pytest.mark.asyncio
async def test_large_valid_draft_reaches_semantic_review():
    source, _, payload, lines = inventory(40)
    review = AsyncMock(return_value=lean.SupportReview(supported=[True], entities_complete=[True]))
    result = await lean.finalize_lean_response(json.dumps(payload), planned(source), review_fn=review)
    assert result.answer == f'- {lines[0]} [1]'
    assert len(review.await_args.args[1].evidence) == 40


def test_wire_schema_uses_expanded_capacity():
    schema = lean._generation_schema(unit_ids=('s1.b1',), direct_spans=True)
    assert schema['properties']['evidence']['maxItems'] == 48
    assert schema['$defs']['LeanClaim']['properties']['spans']['maxItems'] == 48
    legacy = lean._generation_schema()
    assert legacy['$defs']['LeanClaim']['properties']['evidence']['items']['maximum'] == 48
