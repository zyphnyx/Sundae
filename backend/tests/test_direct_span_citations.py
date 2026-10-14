"""CITATION_INDIRECTION_MISALIGNMENT: independent synthetic source evidence."""
import json

import pytest

from app.services import lean_answer as lean
from app.services.lean_source_spans import catalog_source_spans
from app.services.lean_verification import LeanDraft, normalize_span_payload
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_unit_citations import unit_review


EXAMPLES = [
    ('Workshop lead Iris permits 8 visitors except during maintenance.', ['Iris']),
    ('Laboratory lead ธารา permits 6 visitors except during calibration.', ['ธารา']),
]


def payload(text, entities, spans):
    return {'claims': [{'text': text, 'spans': spans, 'entities': entities}],
            'status': 'answered', 'missing_fields': []}


@pytest.mark.asyncio
@pytest.mark.parametrize('text,entities', EXAMPLES)
@pytest.mark.parametrize('format', ['direct', 'strings', 'legacy'])
async def test_generation_and_finalization_preserve_supported_content(monkeypatch, text, entities, format):
    p = planned('Unrelated opening hours.', text)
    obj = payload(text, entities, ['s2.b1'])
    if format == 'strings':
        obj['claims'][0]['evidence'] = obj['claims'][0].pop('spans')
    elif format == 'legacy':
        obj['evidence'] = [{'source': 2, 'span_id': 's2.b1'}]
        obj['claims'][0].pop('spans')
        obj['claims'][0]['evidence'] = [1]
    raw = json.dumps(obj, ensure_ascii=False)
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': raw}}])
    normalized = await lean.generate_lean_response(p)
    value = json.loads(normalized)
    assert value['claims'][0]['evidence'] == [1]
    assert 'spans' not in value['claims'][0]
    assert value['evidence'] == [{'source': 2, 'span_id': 's2.b1'}]
    schema = calls[0]['format']
    assert 'evidence' not in schema['required']
    assert 'spans' in schema['$defs']['LeanClaim']['required']
    assert 'evidence' not in schema['$defs']['LeanClaim']['properties']
    for candidate in [raw, normalized]:
        review = unit_review(True)
        result = await lean.finalize_lean_response(candidate, p, review_fn=review)
        assert result.answer == f'- {text} [1]'
        quote = review.await_args.args[1].evidence[0]
        assert (quote.source, quote.span_id, quote.quote) == (2, 's2.b1', text)


@pytest.mark.asyncio
async def test_multiple_units_and_shared_references_are_deduplicated():
    p = planned('Chamber capacity is 9 litres.\n\nDisconnect power before cleaning.')
    text = 'Chamber capacity is 9 litres. Disconnect power before cleaning.'
    obj = payload(text, [], ['s1.b1', 's1.b2', 's1.b1'])
    original = json.loads(json.dumps(obj))
    normalized = normalize_span_payload(obj, catalog_source_spans(p.rag_result.parent_chunks))
    assert obj == original
    assert normalized['claims'][0]['evidence'] == [1, 2]
    assert len(LeanDraft.model_validate(normalized).evidence) == 2
    result = await lean.finalize_lean_response(json.dumps(obj), p, review_fn=unit_review(True))
    assert result.answer == f'- {text} [1]'


@pytest.mark.asyncio
@pytest.mark.parametrize('refs', [['s9.b1'], ['s1.b999'], [''], [1], 's1.b1', ['s1.b1', 's1.b999']])
async def test_invalid_direct_addresses_never_reach_review(refs):
    p = planned('Chamber capacity is 9 litres.')
    review = unit_review(True)
    raw = json.dumps(payload('Chamber capacity is 9 litres.', [], refs))
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer is None and result.rejection_reason
    review.assert_not_awaited()
    request = json.loads(lean._user_payload(p, p.rag_result.parent_chunks))
    check = lean._check_generation_protocol(raw, source_count=1, request_payload=request)
    assert check.error_code == 'lean_invalid_reference_protocol'
    assert not check.repairable


@pytest.mark.parametrize('mutation', ['number', 'name'])
@pytest.mark.asyncio
async def test_direct_references_preserve_factual_gates(mutation):
    text, entities = EXAMPLES[0]
    wrong = text.replace('8', '11') if mutation == 'number' else text.replace('Iris', 'Iriz')
    review = unit_review(True)
    obj = payload(wrong, entities if mutation == 'number' else ['Iriz'], ['s1.b1'])
    result = await lean.finalize_lean_response(json.dumps(obj), planned(text), review_fn=review)
    assert result.rejection_reason == f'lean_unsupported_{mutation if mutation == "number" else "entity"}'
    review.assert_not_awaited()


def test_direct_append_cannot_rescue_invalid_legacy_index():
    obj = payload('A supported fact.', [], ['s1.b1'])
    obj['claims'].insert(0, {'text': 'Unbound fact.', 'evidence': [1]})
    with pytest.raises(ValueError, match='lean_invalid_reference_protocol'):
        normalize_span_payload(obj, [{'span_id': 's1.b1', 'source': 1}])


def test_refusal_without_top_level_evidence_is_valid():
    assert LeanDraft.model_validate({'claims': [], 'status': 'not_found', 'missing_fields': []}).evidence == []


def test_all_generation_prompts_use_direct_references_and_verbatim_names():
    for prompt in [lean._GENERATION_PROMPT, lean._TABLE_GENERATION_PROMPT,
                   lean._LOCATOR_GENERATION_PROMPT, lean._SUMMARY_GENERATION_PROMPT]:
        assert '"spans":["s1.b1"]' in prompt
        assert 'letter-by-letter without alteration' in prompt
        assert 'evidence-array' not in prompt and '1-based' not in prompt


def test_unique_evidence_limit_and_shared_claim_spans():
    catalog = [{'span_id': f's1.b{i}', 'source': 1} for i in range(1, 26)]
    obj = payload('A supported fact.', [], [s['span_id'] for s in catalog[:24]])
    obj['claims'].append({'text': 'Another supported fact.', 'spans': ['s1.b1']})
    normalized = normalize_span_payload(obj, catalog)
    assert len(normalized['evidence']) == 24
    assert normalized['claims'][1]['evidence'] == [1]
    obj['claims'][1]['spans'] = ['s1.b25']
    with pytest.raises(ValueError, match='lean_evidence_limit'):
        normalize_span_payload(obj, catalog)


def test_catalog_ownership_is_not_inferred_from_id_spelling():
    obj = payload('A supported fact.', [], ['s1.b1'])
    normalized = normalize_span_payload(obj, [{'span_id': 's1.b1', 'source': 2}])
    assert normalized['evidence'] == [{'source': 2, 'span_id': 's1.b1'}]
