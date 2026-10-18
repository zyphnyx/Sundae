"""ENUMERATED_COLLECTION_COVERAGE_ATTESTATION: synthetic depot/nursery lists."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned


DOMAINS = [
    ['Inspect crate seals.', 'Record pallet locations.', 'Clean loading ramps.',
     'Check dispatch lamps.', 'Test trolley brakes.', 'Close storage shutters.'],
    ['Water seed trays.', 'Count empty pots.', 'Clean nursery benches.',
     'Check irrigation valves.', 'Label growing beds.', 'Store pruning tools.'],
]


def marker(number, style):
    digits = str(number).translate(str.maketrans('0123456789', '๐๑๒๓๔๕๖๗๘๙')) if 'thai' in style else str(number)
    return '(' + digits + ')' if style.startswith('paren') else digits + '.'


def collection_case(items, covered, *, style='paren', cardinality='many', split=None):
    lines = [marker(i, style) + ' ' + text for i, text in enumerate(items, 1)]
    texts = ['\n\n'.join(lines)] if split is None else ['\n\n'.join(lines[:split]), '\n\n'.join(lines[split:])]
    p = planned(*texts, query='List the recorded handling tasks.')
    parents = [replace(parent, document_id='synthetic-guide', ingestion_run_id='active', chunk_index=i + 5)
               for i, parent in enumerate(p.rag_result.parent_chunks)]
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORDS,
        cardinality=cardinality, requested_fields=(RequestedField('tasks', 'Handling tasks', True),))),
        rag_result=replace(p.rag_result, parent_chunks=parents))
    claims = [{'text': text, 'spans': [f's{1 if split is None or i < split else 2}.b{(i if split is None or i < split else i - split) + 1}'],
               'entities': []} for i, text in enumerate(items[:covered])]
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': claims})
    reviewer = AsyncMock(return_value=lean.SupportReview(supported=[True] * covered,
        entity_mentions=[[] for _ in range(covered)], field_support={'tasks': list(range(1, covered + 1))},
        collection_complete=True))
    return p, raw, reviewer


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
@pytest.mark.parametrize('style', ['paren', 'paren-thai', 'dot', 'dot-thai'])
async def test_uncovered_sibling_items_veto_positive_reviewer_attestation(items, style):
    p, raw, reviewer = collection_case(items, 4, style=style, split=4)
    trace = {}
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer, trace=trace)
    assert result.answer and result.partial and not result.scope_complete
    assert 'Limitation:' in result.answer and all(text in result.answer for text in items[:4])
    assert all(text not in result.answer for text in items[4:])
    assert trace['lean_claim_count'] == 4 and not result.dropped
    assert trace['lean_scope_completeness']['coverage_attestation'] is True
    assert trace['lean_scope_completeness']['collection_covered'] is False
    assert trace['lean_scope_completeness']['uncovered_enumerated_items'] is True


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
@pytest.mark.parametrize('style', ['paren', 'paren-thai', 'dot', 'dot-thai'])
async def test_fully_covered_numbered_collection_keeps_positive_attestation(items, style):
    p, raw, reviewer = collection_case(items[:3], 3, style=style, split=2)
    trace = {}
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer, trace=trace)
    assert result.answer and not result.partial and result.scope_complete
    assert 'Limitation:' not in result.answer and not result.dropped
    assert trace['lean_claim_count'] == 3
    assert trace['lean_scope_completeness']['collection_covered'] is True
    assert trace['lean_scope_completeness']['uncovered_enumerated_items'] is False


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
@pytest.mark.parametrize('change', ['different_document', 'different_run', 'nonadjacent'])
async def test_other_document_run_or_nonadjacent_list_cannot_extend_sequence(items, change):
    p, raw, reviewer = collection_case(items, 4, split=4)
    first, second = p.rag_result.parent_chunks
    second = replace(second, **{
        'different_document': {'document_id': 'other-guide'},
        'different_run': {'ingestion_run_id': 'stale'},
        'nonadjacent': {'chunk_index': 40},
    }[change])
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[first, second]))
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer)
    assert result.answer and not result.partial


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
@pytest.mark.parametrize('separator', ['\n\n# Other tasks\n\n', '\n\n'])
async def test_separate_heading_or_reset_enumeration_does_not_pollute_covered_list(items, separator):
    p, raw, reviewer = collection_case(items[:3], 3)
    other = '\n\n'.join(f'({i}) {text}' for i, text in enumerate(items[3:], 1))
    parent = p.rag_result.parent_chunks[0]
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[replace(parent, text=parent.text + separator + other)]))
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer)
    assert result.answer and not result.partial


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
async def test_closed_collection_retains_strict_delivery_contract(items):
    p, raw, reviewer = collection_case(items, 4, cardinality='all')
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer)
    assert result.answer is None and result.rejection_reason == 'lean_required_scope_incomplete'


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
async def test_scalar_record_does_not_require_rest_of_list(items):
    p, raw, reviewer = collection_case(items, 1, cardinality='one')
    p = replace(p, plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec, answer_shape=AnswerShape.RECORD)))
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer)
    assert result.answer and not result.partial


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
async def test_dropped_claim_citations_do_not_count_as_surviving_coverage(items):
    p, raw, reviewer = collection_case(items[:3], 3)
    reviewer.return_value.supported = [True, True, False]
    trace = {}
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer, trace=trace)
    assert result.answer and result.partial and trace['lean_claim_count'] == 2
    assert trace['lean_scope_completeness']['uncovered_enumerated_items'] is True


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
@pytest.mark.parametrize('covered', [4, 6])
async def test_shared_coarse_span_cannot_hide_omitted_items(items, covered):
    p, raw, reviewer = collection_case(items, covered)
    parent = p.rag_result.parent_chunks[0]
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[replace(parent, text=parent.text.replace('\n\n', '\n'))]))
    payload = json.loads(raw)
    for claim in payload['claims']: claim['spans'] = ['s1.b1']
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), p, review_fn=reviewer, trace=trace)
    assert result.answer and result.partial is (covered < len(items))
    assert trace['lean_scope_completeness']['uncovered_enumerated_items'] is (covered < len(items))


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
async def test_same_document_new_heading_ends_sequence_even_if_numbers_continue(items):
    p, raw, reviewer = collection_case(items, 4)
    parent = p.rag_result.parent_chunks[0]
    text = parent.text.replace('(5)', '# Other tasks\n\n(5)')
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[replace(parent, text=text)]))
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer)
    assert result.answer and not result.partial


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
async def test_literal_legacy_quotes_do_not_bypass_enumerated_coverage(items):
    p, raw, reviewer = collection_case(items, 4)
    payload = json.loads(raw)
    payload['evidence'] = [{'source': 1, 'quote': text} for text in items[:4]]
    for i, claim in enumerate(payload['claims'], 1):
        claim.pop('spans'); claim['evidence'] = [i]
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), p, review_fn=reviewer, trace=trace)
    assert result.answer and result.partial and not result.dropped
    assert trace['lean_scope_completeness']['uncovered_enumerated_items'] is True


@pytest.mark.asyncio
@pytest.mark.parametrize('items', DOMAINS)
async def test_complete_item_mention_can_supply_coarse_unit_coverage(items):
    p, raw, reviewer = collection_case(items[:3], 3)
    parent = p.rag_result.parent_chunks[0]
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[replace(parent, text=parent.text.replace('\n\n', '\n'))]))
    payload = json.loads(raw)
    payload['claims'] = [{'text': ' '.join(items[:3]), 'spans': ['s1.b1'], 'entities': []}]
    reviewer.return_value = lean.SupportReview(supported=[True], entity_mentions=[[]],
        field_support={'tasks': [1]}, collection_complete=True)
    result = await lean.finalize_lean_response(json.dumps(payload), p, review_fn=reviewer)
    assert result.answer and not result.partial


@pytest.mark.asyncio
@pytest.mark.parametrize('items,paraphrase', [
    (DOMAINS[0], 'Pallet locations must be recorded.'),
    (DOMAINS[1], 'Empty pots must be counted.'),
])
async def test_duplicate_boundary_item_is_covered_by_either_identical_occurrence(items, paraphrase):
    p, raw, reviewer = collection_case(items[:3], 3, split=2)
    first, second = p.rag_result.parent_chunks
    second = replace(second, text='(2) ' + items[1] + '\n\n' + second.text)
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[first, second]))
    payload = json.loads(raw)
    payload['claims'][1]['text'] = paraphrase
    payload['claims'][2]['spans'] = ['s2.b2']
    result = await lean.finalize_lean_response(json.dumps(payload), p, review_fn=reviewer)
    assert result.answer and not result.partial
