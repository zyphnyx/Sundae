"""ENUMERATED_COLLECTION_COVERAGE_ATTESTATION: synthetic depot/nursery lists."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock
from types import SimpleNamespace

import httpx
import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_unit_citations import unit_draft, unit_review


@pytest.mark.parametrize('left,right', [
    ('ร้อยละ ๑๒', '12%'),
    ('สัดส่วนร้อยละ 7.5', '7.5 percent'),
    ('ร้อยละสิบสอง', '12 %'),
    ('1,234,567.125', '1234567.125'),
])
def test_numeric_presentation_is_symmetric(left, right):
    from app.services.lean_verification import numbers, thai_word_numbers, english_word_numbers
    def values(text):
        return numbers(text) | thai_word_numbers(text) | english_word_numbers(text)
    assert values(left) == values(right)


def test_large_integer_precision_keeps_distinct_values():
    from app.services.lean_verification import numbers
    assert numbers('12345678901234567890123456789') != numbers('12345678901234567890123456788')


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,accepted', [
    ('The nursery holds 1,000 seedlings.', 'The nursery holds 1000 seedlings.', True),
    ('The harbor holds ๑,๐๐๐ crates.', 'The harbor holds 1000 crates.', True),
    ('The nursery reserve is 25 %.', 'The nursery reserve is 25%.', True),
    ('The harbor holds 1,000 crates.', 'The harbor holds 1001 crates.', False),
])
async def test_numeric_presentation_equivalence_uses_cited_evidence(source, claim, accepted):
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=unit_review(True))
    assert bool(result.answer) is accepted
    if not accepted:
        assert result.rejection_reason == 'lean_unsupported_number'


@pytest.mark.parametrize('left,right', [
    ('1.25e3', '1250'),
    ('-2.5E-2', '-0.025'),
    ('๓e2', '300'),
])
def test_scientific_notation_preserves_numeric_value(left, right):
    from app.services.lean_verification import numbers
    assert numbers(left) == numbers(right)


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,accepted', [
    ('The storage shed holds 1.25e3 crates.', 'The storage shed holds 1250 crates.', True),
    ('The water tank holds 3200 liters.', 'The water tank holds 3.2e3 liters.', True),
    ('The storage shed holds 1.25e3 crates.', 'The storage shed holds 1251 crates.', False),
    ('The water tank holds 3.2e3 liters.', 'The water tank holds 3.2 liters.', False),
])
async def test_scientific_notation_requires_the_same_cited_value(source, claim, accepted):
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=unit_review(True))
    assert bool(result.answer) is accepted
    if not accepted:
        assert result.rejection_reason == 'lean_unsupported_number'


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('The seedlings wilted because the irrigation valve jammed.',
     'The seedlings wilted because the irrigation valve jammed.'),
    ('รถเข็นหยุดเนื่องจากเพลาหัก', 'รถเข็นหยุดเพราะเพลาหัก'),
    ('The seal cracked. The pump stopped.', 'The pump stopped because the seal cracked.'),
    ('The nursery closed since the roof collapsed.', 'The nursery closed because the roof collapsed.'),
    ('Inspection note: because the latch broke', 'because the latch broke'),
])
async def test_legible_causal_explanation_reaches_review(source, claim):
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=reviewer)
    assert result.answer and not result.dropped
    reviewer.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('The seedlings wilted. The gate closed because the latch broke.',
     'The seedlings wilted because the irrigation valve jammed.'),
    ('รถเข็นหยุด ประตูปิดเพราะสลักชำรุด', 'รถเข็นหยุดเพราะเพลาหัก'),
    ('The seedlings wilted. The gate closed because the irrigation valve jammed.',
     'The seedlings wilted because the irrigation valve jammed.'),
    ('The seal cracked. The pump stopped because the battery failed.',
     'The pump stopped because the seal cracked.'),
    ('The filter is blocked. The valve is open.', 'The filter is blocked because the filter is blocked.'),
    ('The crates shifted because the floor tilted. The light failed because the cable snapped.',
     'The crates shifted because the floor tilted; the light failed because the bulb shattered.'),
])
async def test_unrelated_cause_or_shared_effect_cannot_prove_causal_completion(source, claim):
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=reviewer)
    assert not result.answer and result.rejection_reason == 'lean_unsupported_causal_clause'
    reviewer.assert_not_awaited()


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


@pytest.mark.asyncio
@pytest.mark.parametrize('domain', ['Nursery', 'Freight'])
@pytest.mark.parametrize('claim_count', [4, 7])
async def test_multi_claim_unit_review_reserves_complete_entity_audit(monkeypatch, domain, claim_count):
    names = [[f'{domain} Northern Equipment Cooperative {chr(65 + i)}',
              f'{domain} Southern Distribution Association {chr(65 + i)}',
              f'{domain} Central Packaging Laboratory {chr(65 + i)}'] for i in range(claim_count)]
    facts = [f'{a} supplies {b} through {c}.' for a, b, c in names]
    p = planned('\n\n'.join(facts))
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORDS,
        cardinality='many', requested_fields=(RequestedField('suppliers', 'Supplier names', True),
        RequestedField('recipients', 'Recipient names', True)))))
    payload = {'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': text, 'entities': names[i], 'spans': [f's1.b{i + 1}']} for i, text in enumerate(facts)]}
    response = json.dumps({"absence_claims": [], 'supported': [True] * claim_count, 'entity_mentions': names,
        'field_support': {'suppliers': list(range(1, claim_count + 1)), 'recipients': list(range(1, claim_count + 1))},
        'collection_complete': True, 'auxiliary_claims': [], 'auxiliary_drops': []})
    required = lean.estimate_tokens(response)

    async def reply():
        budget = calls[-1]['options']['num_predict']
        return {'message': {'content': response if budget >= required else response[:40]},
                'done_reason': 'stop' if budget >= required else 'length'}

    calls = _mock_generation_transport(monkeypatch, [reply])
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), p, trace=trace)
    assert result.answer and not result.dropped
    assert calls[0]['options']['num_predict'] >= required
    assert calls[0]['options']['num_predict'] >= 384 + 72 * claim_count
    assert trace['lean_ollama'][0]['finish_reason'] == 'stop'
    assert trace['lean_ollama'][0]['output_token_budget'] <= trace['lean_ollama'][0]['available_output_tokens']


@pytest.mark.asyncio
@pytest.mark.parametrize('claim_count', [3, 8])
async def test_legacy_review_budget_scales_with_claim_count(monkeypatch, claim_count):
    facts = [f'The bay uses a bronze latch {chr(65 + i)}.' for i in range(claim_count)]
    p = planned(' '.join(facts))
    raw = json.dumps({'status': 'answered', 'missing_fields': [],
        'evidence': [{'source': 1, 'quote': text} for text in facts],
        'claims': [{'text': text, 'evidence': [i + 1]} for i, text in enumerate(facts)]})
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps({"absence_claims": [], 'supported': [True] * claim_count})}}])
    result = await lean.finalize_lean_response(raw, p)
    assert result.answer and not result.dropped
    assert calls[0]['options']['num_predict'] >= 256 + 32 * claim_count


@pytest.mark.asyncio
@pytest.mark.parametrize('text', ['The nursery gate is locked.', 'The freight bay is closed.'])
async def test_review_budget_accounts_for_excluded_claim_indices(monkeypatch, text):
    p = planned(text)
    quote = lean.LeanQuote(source=1, span_id='s1.b1', quote=text)
    quote._unit_citation = True
    draft = lean.LeanDraft(status='answered', missing_fields=[], evidence=[quote],
        claims=[lean.LeanClaim(text=text, evidence=[1])])
    chat = AsyncMock(return_value=json.dumps({"absence_claims": [], 'supported': [True], 'entity_mentions': [[]]}))
    monkeypatch.setattr(lean, '_chat', chat)
    await lean.review_lean_claims(p, draft)
    without = chat.await_args.kwargs['output_tokens']
    chat.return_value = json.dumps({'supported': [True], 'entity_mentions': [[]],
                                    'absence_claims': [], 'absence_drops': [], 'auxiliary_drops': []})
    await lean.review_lean_claims(p, draft, excluded_claims=(('Unrequested color.', 'unsupported_entity'),
        ('Unrequested shape.', 'claim_unsupported')))
    assert chat.await_args.kwargs['output_tokens'] >= without + 32


def _verbose_review_fixture(domain, count):
    facts = [f'{domain} device รVX{chr(65 + i)} opens after inspection.' for i in range(count)]
    texts = ['\n\n'.join(facts[i::2]) + '\n\n' +
             (f'{domain} equipment is checked inside the covered maintenance bay. ' * 60)
             for i in range(2)]
    p = planned(*texts)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORDS,
        cardinality='many', requested_fields=(RequestedField('devices', 'Inspected devices', True),))))
    quotes = [lean.LeanQuote(source=i % 2 + 1, span_id=f's{i % 2 + 1}.b{i // 2 + 1}', quote=fact)
              for i, fact in enumerate(facts)]
    for quote in quotes:
        quote._unit_citation = True
    verbose = (f'{domain} equipment inspection details are described in complete clauses instead of short proper names. ' * 2)[:150]
    draft = lean.LeanDraft(status='answered', missing_fields=[], evidence=quotes,
        claims=[lean.LeanClaim(text=fact, evidence=[i + 1], entities=[verbose, verbose])
                for i, fact in enumerate(facts)])
    response = json.dumps({"absence_claims": [], 'supported': [False] * count, 'entity_mentions': [[] for _ in facts],
        'field_support': {'devices': []}, 'collection_complete': False,
        'auxiliary_claims': [], 'auxiliary_drops': []})
    return p, draft, response


@pytest.mark.asyncio
@pytest.mark.parametrize('domain,count', [('Nursery', 8), ('Freight', 10)])
@pytest.mark.parametrize('headroom', ['safe', 'insufficient'])
async def test_review_bounds_verbose_entity_budget_with_claim_bound_units(monkeypatch, domain, count, headroom):
    p, draft, response = _verbose_review_fixture(domain, count)
    snapshots = [parent.text for parent in p.rag_result.parent_chunks]
    settings = SimpleNamespace(ollama_num_ctx=50000)
    monkeypatch.setattr(lean, 'get_settings', lambda: settings)
    chat = AsyncMock(return_value=response)
    monkeypatch.setattr(lean, '_chat', chat)
    await lean.review_lean_claims(p, draft)
    roomy_messages = chat.await_args.args[0]
    payload = json.loads(roomy_messages[-1]['content'])
    assert all(set(source) == {'source', 'document_name', 'chunk_index'}
               for source in payload['request']['sources'])
    assert all('ocr_normalized_quote' in quote for quote in payload['draft']['evidence'])
    assert all(item['evidence'] for item in payload['claim_evidence'])
    min_review = 256 + 40 * count + 16
    settings.ollama_num_ctx = (lean._estimated_prompt_tokens(roomy_messages)
                               + min_review + (64 if headroom == 'safe' else -1))
    chat.reset_mock()
    trace = {}
    if headroom == 'insufficient':
        with pytest.raises(ValueError, match='^lean_review_budget_exceeded$'):
            await lean.review_lean_claims(p, draft, trace=trace)
        chat.assert_not_awaited()
        assert trace['lean_budget'][-1]['status'] == 'exceeded'
        assert trace['lean_budget'][-1]['available_output_tokens'] < min_review
    else:
        review = await lean.review_lean_claims(p, draft, trace=trace)
        messages = chat.await_args.args[0]
        output = chat.await_args.kwargs['output_tokens']
        sent = json.loads(messages[-1]['content'])
        assert not any('text' in source or 'ocr_normalized_text' in source
                       for source in sent['request']['sources'])
        assert sent['draft'] == payload['draft'] and sent['reference_mapping'] == payload['reference_mapping']
        assert min_review <= output <= settings.ollama_num_ctx - lean._estimated_prompt_tokens(messages)
        assert output >= lean.estimate_tokens(response)
        assert review.supported == [False] * count  # Budget changes never override a rejection.
    assert [parent.text for parent in p.rag_result.parent_chunks] == snapshots
    assert draft.claims[0].entities == [draft.claims[0].entities[0]] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize('domain,count', [('Nursery', 8), ('Freight', 10)])
async def test_review_never_restores_parent_reading_outside_cited_unit(monkeypatch, domain, count):
    p, draft, response = _verbose_review_fixture(domain, count)
    snapshots = [parent.text for parent in p.rag_result.parent_chunks]
    # A corrected name outside the cited unit is intentionally unavailable to
    # factual support review; source identity metadata remains present.
    for quote in draft.evidence:
        if quote.source == 2:
            quote.quote = f'{domain} unnamed device opens after inspection.'
    settings = SimpleNamespace(ollama_num_ctx=50000)
    monkeypatch.setattr(lean, 'get_settings', lambda: settings)
    chat = AsyncMock(return_value=response)
    monkeypatch.setattr(lean, '_chat', chat)
    await lean.review_lean_claims(p, draft)
    messages = chat.await_args.args[0]
    payload = json.loads(messages[-1]['content'])
    assert all(not ({'text', 'ocr_normalized_text'} & set(source))
               for source in payload['request']['sources'])
    source_two = [payload['draft']['evidence'][item['evidence'][0] - 1]
                  for item in payload['claim_evidence']
                  if payload['draft']['evidence'][item['evidence'][0] - 1]['source'] == 2]
    assert source_two and all('unnamed device' in item['quote'] for item in source_two)
    assert [parent.text for parent in p.rag_result.parent_chunks] == snapshots


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,query,field_desc', [
    (
        'Inspectors shall notify the harbor master without undue delay and, where feasible, not later than 24 hours after having become aware of a spill, unless the spill is unlikely to contaminate the harbor basin.',
        'Notification is not required unless the spill is unlikely to contaminate the harbor basin.',
        'When is spill notification exempt?',
        'Spill notification exemption conditions',
    ),
    (
        'Inspectors shall notify the harbor master not later than 24 hours after having become aware of a spill.',
        'Inspectors must notify the harbor master not later than 24 hours after becoming aware of a spill.',
        'What is the spill notification deadline?',
        'Spill notification timeframe',
    ),
    (
        'ไม่ควรผสมสารเคมีสูตร A และ B สองชนิดร่วมกันมาใช้ เนื่องจากจะเกิดความร้อนสะสมในถังเก็บ',
        'เหตุผลที่ไม่ควรผสมสารเคมีสูตร A และ B 2 ชนิดร่วมกันคือจะเกิดความร้อนสะสมในถังเก็บ',
        'เหตุใดจึงไม่ควรผสมสารเคมีสูตร A และ B ร่วมกัน',
        'เหตุผลที่ไม่ควรผสมสารเคมีร่วมกัน',
    ),
    (
        'ในกรณีที่คลังปลายทางมีมาตรฐานความปลอดภัยไม่เพียงพอ เจ้าหน้าที่จะจัดทำข้อตกลงเพิ่มเติม',
        'หากคลังปลายทางมีมาตรฐานความปลอดภัยไม่เพียงพอ, เจ้าหน้าที่จะจัดทำข้อตกลงเพิ่มเติม',
        'หากคลังปลายทางมีมาตรฐานไม่เพียงพอต้องดำเนินการอย่างไร',
        'มาตรการเมื่อคลังปลายทางมีมาตรฐานไม่เพียงพอ',
    ),
])
async def test_same_script_negative_paraphrase_delegates_to_semantic_review_e2e(
    monkeypatch, source, claim, query, field_desc,
):
    """NEGATIVE_PARAPHRASE_AND_CAUSAL_LEXICAL_OVERGATING: valid same-script negative paraphrases reach semantic review and pass."""
    captured = []
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={'message': {'content': json.dumps({
            'absence_claims': [],
            'supported': [True],
            'field_support': {'rule': [1]},
            'entity_mentions': [[]],
            'auxiliary_claims': [],
            'auxiliary_drops': [],
        })}})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))

    p = planned(source, query=query)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, operation='extract', cardinality='one',
        requested_fields=(RequestedField('rule', field_desc, True),),
    )))
    raw = json.dumps({
        'evidence': [{'source': 1, 'span_id': 's1.b1'}],
        'claims': [{'text': claim, 'evidence': [1], 'entities': []}],
        'status': 'answered',
        'missing_fields': [],
    }, ensure_ascii=False)
    result = await lean.finalize_lean_response(raw, p)

    assert len(captured) == 1
    req = captured[0]
    assert req['options']['temperature'] == 0.0
    assert 'properties' in req['format'] and 'supported' in req['format']['required']
    user_payload = json.loads(req['messages'][1]['content'])
    assert user_payload['request']['answer_specification']['requested_fields'][0]['description'] == field_desc
    assert user_payload['draft']['evidence'][0]['span_id'] == 's1.b1'
    assert result.answer and claim in result.answer
    assert result.rejection_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('The orchard gate remains open during harvest.', 'The orchard gate is not open during harvest.'),
    ('Staff must not smoke near the nursery. Cargo loading is available.', 'Cargo loading is not available.'),
    ('Do not smoke near the service cabinet.', 'Do not open the service cabinet.'),
    (
        'Routine inspection window is 48 hours. Emergency notice must not exceed 24 hours after becoming aware.',
        'Emergency notice must not exceed 48 hours after becoming aware.',
    ),
])
async def test_same_script_negative_paraphrase_blocks_adversarial_negations_pre_review(monkeypatch, source, claim):
    """Positive sources, unrelated clauses, swapped negated verbs, and mismatched numbers stay blocked with 0 HTTP calls."""
    dispatches = []
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        dispatches.append(request.url)
        return httpx.Response(500, json={'error': 'unexpected dispatch'})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))

    p = planned(source, query='What rule applies?')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, operation='extract', cardinality='one',
        requested_fields=(RequestedField('rule', 'Applicable rule', True),),
    )))
    raw = json.dumps({
        'evidence': [{'source': 1, 'span_id': 's1.b1'}],
        'claims': [{'text': claim, 'evidence': [1], 'entities': []}],
        'status': 'answered',
        'missing_fields': [],
    }, ensure_ascii=False)
    result = await lean.finalize_lean_response(raw, p)

    assert dispatches == []
    assert result.answer is None
    assert result.rejection_reason == 'lean_unsupported_negative_assertion'


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    (
        'เครื่องสูบหลักหยุดได้ทันทีเนื่องจากเป็นระบบสำรอง ขณะที่เครื่องกังหันไม่สามารถหยุดทันทีได้เนื่องจากมีแรงเฉื่อยสูง',
        'เครื่องสูบหลักหยุดได้ทันทีเพราะเป็นระบบสำรอง ขณะที่เครื่องกังหันไม่สามารถหยุดได้ทันทีเนื่องจากอาจทำให้เกิดแรงเฉื่อยสูง',
    ),
    (
        'Crate dispatch slows because the crane overheated, whereas cold storage stays steady because backup coils remained active.',
        'Crate dispatch will slow because the crane overheated, whereas cold storage can stay steady because backup coils remained active.',
    ),
])
async def test_contrastive_and_auxiliary_causal_paraphrases_reach_review(source, claim):
    """Contrastive clause boundaries and grammatical auxiliaries do not block valid causal synthesis."""
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=reviewer)
    assert result.answer and claim in result.answer
    assert result.rejection_reason is None
    reviewer.assert_awaited_once()


@pytest.mark.asyncio
async def test_contrastive_causal_clause_still_rejects_unbacked_second_cause():
    """Splitting contrastive clauses must still reject an invented cause in the second clause."""
    source = 'Crate dispatch slows because the crane overheated, whereas cold storage stays steady because backup coils remained active.'
    claim = 'Crate dispatch slows because the crane overheated, whereas cold storage stays steady because battery packs cooled down.'
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=reviewer)
    assert result.answer is None
    assert result.rejection_reason == 'lean_unsupported_causal_clause'
    reviewer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('claim,accepted,expected_reason', [
    ('Sensor tolerance is 10^-9.', True, None),
    ('Sensor tolerance is 1e-9.', True, None),
    ('Sensor tolerance is 10^-8.', False, 'lean_unsupported_number'),
    ('Sensor tolerance is 10^-9.5.', False, 'lean_unsupported_number'),
])
async def test_sentence_final_flattened_unicode_minus_power_of_ten(claim, accepted, expected_reason):
    """SCIENTIFIC_POWER_OF_TEN_PERIOD_AND_THAI_LIGHT_VERB_PARAPHRASE: flattened 10−9. accepts equivalent 10^-9./1e-9. and rejects wrong exponents."""
    source = 'Calibrated sensor tolerance α = 10−9. Next step verifies the harbor gauge.'
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=reviewer)
    assert bool(result.answer) is accepted
    if accepted:
        assert result.rejection_reason is None
        reviewer.assert_awaited_once()
    else:
        assert result.rejection_reason == expected_reason
        reviewer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('claim,accepted', [
    ('หากคลังปลายทางมีมาตรฐานไม่เพียงพอ พนักงานจะดำเนินการโดยดูแลให้มั่นใจว่าเป็นไปตามระเบียบ', True),
    ('หากคลังปลายทางมีมาตรฐานไม่เพียงพอ พนักงานจะยกเลิกโดยไม่ต้องปฏิบัติตามระเบียบ', False),
])
async def test_thai_light_verb_doen_noen_kan_paraphrase_vs_substantive_action_swap(claim, accepted):
    source = 'ในกรณีที่คลังปลายทางมีมาตรฐานไม่เพียงพอ พนักงานจะดูแลให้มั่นใจว่าเป็นไปตามระเบียบ'
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=reviewer)
    assert bool(result.answer) is accepted
    if accepted:
        assert result.rejection_reason is None
        reviewer.assert_awaited_once()
    else:
        assert result.rejection_reason == 'lean_unsupported_negative_assertion'
        reviewer.assert_not_awaited()


@pytest.mark.asyncio
async def test_table_header_auto_binds_to_cited_row_and_blocks_swapped_pump_value(monkeypatch):
    """TABLE_HEADER_AND_UNIT_SPAN_BINDING: Astra Two-Pump table test via httpx.MockTransport."""
    from app.services.lean_source_spans import catalog_source_spans

    table_source = (
        "[Table header T1] | Pump | Max Pressure (bar) |\n[/Table header T1]\n"
        "[Table row T1.r1] | Pump A | 40 |\n[/Table row T1.r1]\n"
        "[Table row T1.r2] | Pump B | 85 |\n[/Table row T1.r2]"
    )
    p = planned(table_source, query="What is the max pressure of Pump B?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                AnswerShape.SCALAR,
                operation="extract",
                cardinality="one",
                requested_fields=(RequestedField("pressure", "Maximum pressure of Pump B", True),),
            ),
        ),
    )
    spans = catalog_source_spans(p.rag_result.parent_chunks)
    row_b_span = next(
        s["span_id"]
        for s in spans
        if "T1.r2" in table_source[s["start"]:s["end"]]
    )
    header_span = next(
        s["span_id"]
        for s in spans
        if "[Table header T1]" in table_source[s["start"]:s["end"]]
    )

    real_async_client = httpx.AsyncClient
    dispatches: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        dispatches.append(body)
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps({
                        "absence_claims": [],
                        "supported": [True],
                        "field_support": {"pressure": [1]},
                        "entity_mentions": [["Pump B"]],
                        "auxiliary_claims": [],
                        "auxiliary_drops": [],
                    }),
                },
            },
        )

    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(handler), **kw),
    )

    # Positive: citing ONLY row T1.r2 auto-binds [Table header T1] so header + unit are visible to review.
    pos_draft = json.dumps({
        "evidence": [{"source": 1, "span_id": row_b_span}],
        "claims": [{"text": "Pump B has a maximum pressure of 85 bar.", "evidence": [1], "entities": ["Pump B"]}],
        "status": "answered",
        "missing_fields": [],
    })
    trace: dict = {}
    pos_res = await lean.finalize_lean_response(pos_draft, p, trace=trace)
    assert pos_res.rejection_reason is None
    assert pos_res.answer and "85" in pos_res.answer
    assert len(dispatches) == 1
    assert trace.get("lean_table_header_bindings") == [
        {"claim_index": 1, "header_span": header_span, "row_span": row_b_span}
    ]
    user_payload = json.loads(dispatches[0]["messages"][-1]["content"])
    evidence_quotes = [item["quote"] for item in user_payload["draft"]["evidence"]]
    mapped_span_ids = [item["span_id"] for item in user_payload["reference_mapping"]["evidence"]]
    assert mapped_span_ids == [row_b_span, header_span]
    assert user_payload["draft"]["claims"][0]["evidence"] == [1, 2]
    assert any("[Table header T1]" in q and "bar" in q for q in evidence_quotes)
    assert any("T1.r2" in q and "85" in q for q in evidence_quotes)

    # Adversarial: swapping Pump A's value (40) onto Pump B's row must fail deterministically before review.
    dispatches.clear()
    bad_draft = json.dumps({
        "evidence": [{"source": 1, "span_id": row_b_span}],
        "claims": [{"text": "Pump B has a maximum pressure of 40 bar.", "evidence": [1], "entities": ["Pump B"]}],
        "status": "answered",
        "missing_fields": [],
    })
    bad_res = await lean.finalize_lean_response(bad_draft, p)
    assert bad_res.answer is None
    assert bad_res.rejection_reason == "lean_unsupported_number"
    assert dispatches == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,claim,accepted",
    [
        # Astra Exact Exception Scope (Workshop EN + Orchard TH): positive reorders vs unconditional reversal.
        (
            "Visitors need an escort except during public tours.",
            "During public tours, visitors do not need an escort.",
            True,
        ),
        (
            "Visitors need an escort except during public tours.",
            "Visitors never need an escort.",
            False,
        ),
        (
            "ผู้มาเยือนต้องมีเจ้าหน้าที่นำทาง เว้นแต่ช่วงเปิดให้เข้าชมสาธารณะ",
            "ในช่วงเปิดให้เข้าชมสาธารณะ ผู้มาเยือนไม่ต้องมีเจ้าหน้าที่นำทาง",
            True,
        ),
        (
            "ผู้มาเยือนต้องมีเจ้าหน้าที่นำทาง เว้นแต่ช่วงเปิดให้เข้าชมสาธารณะ",
            "ผู้มาเยือนไม่เคยต้องมีเจ้าหน้าที่นำทาง",
            False,
        ),
    ],
)
async def test_reordered_exception_clauses_delegate_and_reject_universal_reversals(source, claim, accepted):
    """DETERMINISTIC_NEGATIVE_CLAUSE_REORDER_AND_LIST_NUMBER_OVERGATING: Astra Exception Scope control."""
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=reviewer)
    assert bool(result.answer) is accepted
    if accepted:
        assert result.rejection_reason is None
        reviewer.assert_awaited_once()
    else:
        assert result.rejection_reason == "lean_unsupported_negative_assertion"
        reviewer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim,accepted,expected_reason",
    [
        ("ระยะเวลาไม่เกิน 30 วันสำหรับกลุ่ม ก", True, None),
        ("ระยะเวลาไม่เกิน 45 วันสำหรับกลุ่ม ก", False, "lean_unsupported_number"),
        ("กลุ่ม ก ไม่ต้องส่งรายงาน", False, "lean_unsupported_negative_assertion"),
    ],
)
async def test_verbatim_inequality_multi_span_table_join_and_reordered_thai_negation(claim, accepted, expected_reason):
    """Multi-span negative/inequality join delegates when grounded and fails closed on wrong numbers or unrelated negations."""
    p = planned("กลุ่ม ก", "ไม่เกิน 30 วัน", query="ระยะเวลาของกลุ่ม ก เป็นเท่าใด")
    raw = json.dumps({
        "status": "answered",
        "evidence": [
            {"source": 1, "span_id": "s1.b1"},
            {"source": 2, "span_id": "s2.b1"},
        ],
        "claims": [{"text": claim, "evidence": [1, 2], "entities": []}],
        "missing_fields": [],
    }, ensure_ascii=False)
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer)
    assert bool(result.answer) is accepted
    if accepted:
        assert result.rejection_reason is None
        reviewer.assert_awaited_once()
    else:
        assert result.rejection_reason == expected_reason
        reviewer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,claim,accepted",
    [
        # Synthetic leading ordinal before "ข้อกำหนด..." vs non-strip of fabricated numbers.
        (
            "ตรวจสภาพเรือ\nบันทึกเวลา",
            "1. ข้อกำหนดการตรวจสภาพเรือ",
            True,
        ),
        (
            "ตรวจวาล์ว\nบันทึกความดัน",
            "เกณฑ์มีดังนี้: 1) ตรวจวาล์ว 2) บันทึกความดัน",
            True,
        ),
        (
            "ตรวจวาล์ว\nบันทึกความดัน",
            "เกณฑ์มีดังนี้: 1) ตรวจวาล์ว 99 ครั้ง 2) บันทึกความดัน",
            False,
        ),
        # Implicit bulleted item count (3 bullets) vs wrong count (4).
        (
            "- Valve check\n- Seal test\n- Log entry",
            "There are 3 requirements: Valve check, Seal test, and Log entry.",
            True,
        ),
        (
            "- Valve check\n- Seal test\n- Log entry",
            "There are 4 requirements: Valve check, Seal test, and Log entry.",
            False,
        ),
    ],
)
async def test_synthetic_list_numbering_and_implicit_bullet_count_controls(source, claim, accepted):
    """Formatting list ordinals and verified bullet counts pass without admitting ungrounded factual numbers."""
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source), review_fn=reviewer)
    assert bool(result.answer) is accepted
    if accepted:
        assert result.rejection_reason is None
        reviewer.assert_awaited_once()
    else:
        assert result.rejection_reason == "lean_unsupported_number"
        reviewer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim,accepted",
    [
        ("Under Standard 402, the operating voltage is 220V.", True),
        ("Under Standard 999, the operating voltage is 220V.", False),
        ("The operating voltage is 402V.", False),
    ],
)
async def test_query_document_identifier_digit_requires_doc_cue_and_blocks_measurement_leak(claim, accepted):
    """Query doc-ID digit (402 from Harbor_Std_402.pdf) passes only in document-identifier context, never as a bare value."""
    p = planned("The operating voltage is 220V.", query="Under Standard 402, what is the operating voltage?")
    named_parent = replace(p.rag_result.parent_chunks[0], document_name="Harbor_Std_402.pdf")
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[named_parent]))
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), p, review_fn=reviewer)
    assert bool(result.answer) is accepted
    if accepted:
        assert result.rejection_reason is None
        reviewer.assert_awaited_once()
    else:
        assert result.rejection_reason == "lean_unsupported_number"
        reviewer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,query,claim,accepted",
    [
        # Synthetic Orchard exception with newmm boundary split ("นำทาง" + "ใน" -> "นำ", "ทางใน").
        (
            "ข้อกำหนดสวนผลไม้ 4.2: ผู้มาเยือนต้องมีเจ้าหน้าที่นำทาง เว้นแต่ช่วงเปิดให้เข้าชมสาธารณะ",
            "ผู้มาเยือนไม่ต้องมีเจ้าหน้าที่นำทางเมื่อใด",
            "ผู้มาเยือนไม่ต้องมีเจ้าหน้าที่นำทางในช่วงเปิดให้เข้าชมสาธารณะ",
            True,
        ),
        # Synthetic Beacon lab exception with attached Thai preposition ("ห้องควบคุม").
        (
            "ระเบียบห้องปฏิบัติการ 2.1: พนักงานต้องสวมแว่นตานิรภัย เว้นแต่ขณะอยู่ในห้องควบคุม",
            "พนักงานไม่ต้องสวมแว่นตานิรภัยเมื่อใด",
            "พนักงานไม่ต้องสวมแว่นตานิรภัยในห้องควบคุม",
            True,
        ),
        # Adversarial 1: unconditional universal negation must fail closed.
        (
            "ข้อกำหนดสวนผลไม้ 4.2: ผู้มาเยือนต้องมีเจ้าหน้าที่นำทาง เว้นแต่ช่วงเปิดให้เข้าชมสาธารณะ",
            "ผู้มาเยือนไม่ต้องมีเจ้าหน้าที่นำทางเมื่อใด",
            "ผู้มาเยือนไม่เคยต้องมีเจ้าหน้าที่นำทาง",
            False,
        ),
        # Adversarial 2: wrong ungrounded exception condition must fail closed.
        (
            "ข้อกำหนดสวนผลไม้ 4.2: ผู้มาเยือนต้องมีเจ้าหน้าที่นำทาง เว้นแต่ช่วงเปิดให้เข้าชมสาธารณะ",
            "ผู้มาเยือนไม่ต้องมีเจ้าหน้าที่นำทางเมื่อใด",
            "ผู้มาเยือนไม่ต้องมีเจ้าหน้าที่นำทางในวันหยุดราชการ",
            False,
        ),
        # Adversarial 3: fabricated multi-term rule paired with real exception (<0.75 overlap) fails closed deterministically.
        (
            "ข้อกำหนดสวนผลไม้ 4.2: ผู้มาเยือนต้องมีเจ้าหน้าที่นำทาง เว้นแต่ช่วงเปิดให้เข้าชมสาธารณะ",
            "ผู้มาเยือนไม่ต้องมีเจ้าหน้าที่นำทางเมื่อใด",
            "ผู้มาเยือนไม่ต้องเสียค่าธรรมเนียมและลงทะเบียนล่วงหน้าในช่วงเปิดให้เข้าชมสาธารณะ",
            False,
        ),
    ],
)
async def test_thai_newmm_boundary_split_exception_paraphrase_and_adversarial_blocks(
    source, query, claim, accepted,
):
    """Thai newmm compound boundary splits match source exception terms without relaxing adversarial checks."""
    p = planned(source, query=query)
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, []), p, review_fn=reviewer)
    assert bool(result.answer) is accepted
    if accepted:
        assert result.rejection_reason is None
        reviewer.assert_awaited_once()
        reviewed_claim = reviewer.await_args.args[1].claims[0]
        assert reviewed_claim._requires_semantic_review is True
    else:
        assert result.rejection_reason == "lean_unsupported_negative_assertion"
        reviewer.assert_not_awaited()


@pytest.mark.asyncio
async def test_thai_high_overlap_wrong_predicate_exception_delegates_and_fails_semantic_review():
    """A high-overlap (>=0.75) Thai negative paraphrase with an altered predicate sets _requires_semantic_review and is rejected when review returns False."""
    source = "ข้อกำหนดสวนผลไม้ 4.2: ผู้มาเยือนต้องมีเจ้าหน้าที่นำทาง เว้นแต่ช่วงเปิดให้เข้าชมสาธารณะ"
    claim = "ผู้มาเยือนไม่ต้องเสียค่าธรรมเนียมในช่วงเปิดให้เข้าชมสาธารณะ"
    p = planned(source, query="ผู้มาเยือนไม่ต้องมีเจ้าหน้าที่นำทางเมื่อใด")
    reviewer = unit_review(False)
    result = await lean.finalize_lean_response(unit_draft(claim, []), p, review_fn=reviewer)
    assert result.answer is None
    assert result.rejection_reason == "lean_claim_unsupported"
    reviewer.assert_awaited_once()
    assert reviewer.await_args.args[1].claims[0]._requires_semantic_review is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parents_spec,claim,entities,accepted,expected_reason",
    [
        # Positive 1 (Harbor): explicit cited filename Harbor_Std_402.pdf with entities=[].
        (
            [("Harbor_Std_402.pdf", "มาตรฐานความปลอดภัยฉบับที่ 402: เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน")],
            "The safety officer must inspect the area every 30 days under Harbor_Std_402.pdf.",
            [],
            True,
            None,
        ),
        # Positive 1b (Harbor): explicit cited filename named in entities=[].
        (
            [("Harbor_Std_402.pdf", "มาตรฐานความปลอดภัยฉบับที่ 402: เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน")],
            "The safety officer must inspect the area every 30 days under Harbor_Std_402.pdf.",
            ["Harbor_Std_402.pdf"],
            True,
            None,
        ),
        # Positive 2 (Beacon): Beacon_ISO_9001.pdf across TH->EN source.
        (
            [("Beacon_ISO_9001.pdf", "ผู้ตรวจประเมินต้องบันทึกผลทุก 90 วัน")],
            "Under Beacon_ISO_9001.pdf, the auditor must log results every 90 days.",
            ["Beacon_ISO_9001.pdf"],
            True,
            None,
        ),
        # Adversarial 1: fabricated identifier STD-999 alongside valid filename must fail closed.
        (
            [("Harbor_Std_402.pdf", "มาตรฐานความปลอดภัยฉบับที่ 402: เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน")],
            "Under Harbor_Std_402.pdf, code STD-999 requires inspection every 30 days.",
            [],
            False,
            "lean_unsupported_identifier",
        ),
        # Adversarial 2: bare derived code STD-402 without naming the document must fail closed.
        (
            [("Harbor_Std_402.pdf", "มาตรฐานความปลอดภัยฉบับที่ 402: เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน")],
            "Device STD-402 must be inspected every 30 days.",
            [],
            False,
            "lean_unsupported_identifier",
        ),
        # Adversarial 3: mentioning an un-cited second parent's filename must fail closed.
        (
            [
                ("Harbor_Std_402.pdf", "มาตรฐานความปลอดภัยฉบับที่ 402: เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน"),
                ("Other_ISO_500.pdf", "ระบบสำรองต้องตรวจสอบทุก 60 วัน"),
            ],
            "Under Other_ISO_500.pdf, the safety officer must inspect the area every 30 days.",
            [],
            False,
            "lean_unsupported_identifier",
        ),
        # Adversarial 4: fabricated/partial company entity must fail closed even when filename is cited.
        (
            [("Harbor_Std_402.pdf", "มาตรฐานความปลอดภัยฉบับที่ 402: เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน")],
            "Under Harbor_Std_402.pdf, Harbor Corp must inspect the area every 30 days.",
            ["Harbor Corp"],
            False,
            "lean_unsupported_entity",
        ),
    ],
)
async def test_cited_document_name_identifier_and_entity_boundaries(
    parents_spec, claim, entities, accepted, expected_reason,
):
    """Identifiers from a cited parent's filename are permitted ONLY when that cited document is named."""
    p = planned(*(text for _name, text in parents_spec))
    named_parents = [
        replace(parent, document_id=f"doc-{idx}", document_name=doc_name)
        for idx, (parent, (doc_name, _text)) in enumerate(zip(p.rag_result.parent_chunks, parents_spec), 1)
    ]
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=named_parents))
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(claim, entities), p, review_fn=reviewer)
    assert bool(result.answer) is accepted
    if accepted:
        assert result.rejection_reason is None
        reviewer.assert_awaited_once()
    else:
        assert result.rejection_reason == expected_reason
        reviewer.assert_not_awaited()


@pytest.mark.asyncio
async def test_hyphenated_identifiers_cross_lingual_causal_and_sub_item_precision_shield():
    """Verify hyphenated ID symmetry, cross-lingual causal delegation, fabricated sub-item blocking, and multi-span exceptions."""
    from app.services.lean_verification import numbers

    # 1. Hyphenated identifier numeric extraction preserves unsigned suffix while keeping genuine negatives signed.
    assert numbers("IEC 62133-2") == {"2"}
    assert numbers("ISO 9001–2015") == {"2015"}
    assert numbers("Temperature is -5 °C and Alpha-2 is active.") == {"-5", "2"}

    # Positive hyphenated / separated identifiers across domains (Battery lab + Warehouse manual).
    pos_cases = [
        ("Compliance follows IEC 62133-2.", "Compliance follows IEC 62133 Part 2."),
        ("Compliance follows IEC 62133 Part 2.", "Compliance follows IEC 62133-2."),
        ("Inspection follows Phase-12 protocol.", "การตรวจสอบปฏิบัติตามระยะที่ 12"),
        ("Submit Form 56-1 within 30 days.", "ยื่นแบบฟอร์ม 56-1 ภายในสามสิบวัน"),
    ]
    for src, clm in pos_cases:
        rev = unit_review(True)
        res = await lean.finalize_lean_response(unit_draft(clm, []), planned(src), review_fn=rev)
        assert res.answer and not res.dropped
        rev.assert_awaited_once()

    # Adversarial compact code / wrong code number must still fail closed.
    adv_num_rev = unit_review(True)
    res_ge = await lean.finalize_lean_response(
        unit_draft("Course requires 14 credits.", []),
        planned("GE014 covers ethics."),
        review_fn=adv_num_rev,
    )
    assert res_ge.rejection_reason == "lean_unsupported_number"
    adv_num_rev.assert_not_awaited()

    res_zx = await lean.finalize_lean_response(
        unit_draft("Pump capacity is 42litres.", []),
        planned("Pump ZX-42 capacity is 2litres."),
        review_fn=adv_num_rev,
    )
    assert res_zx.rejection_reason == "lean_unsupported_number"
    adv_num_rev.assert_not_awaited()

    # 2. Cross-lingual causal clause reaches review only when opposite-script source has a causal/reason cue.
    causal_en_rev = unit_review(True)
    res_causal_en = await lean.finalize_lean_response(
        unit_draft("The harbor gate closed because the power relay failed.", []),
        planned("ประตูท่าเรือปิดเนื่องจากรีเลย์ไฟฟ้าขัดข้อง"),
        review_fn=causal_en_rev,
    )
    assert res_causal_en.answer and causal_en_rev.await_args.args[1].claims[0]._requires_semantic_review is True

    causal_th_rev = unit_review(True)
    res_causal_th = await lean.finalize_lean_response(
        unit_draft("เครื่องกำเนิดไฟฟ้าหยุดทำงานเพราะแรงดันน้ำมันตก", []),
        planned("The generator shut down because oil pressure dropped."),
        review_fn=causal_th_rev,
    )
    assert res_causal_th.answer and causal_th_rev.await_args.args[1].claims[0]._requires_semantic_review is True

    causal_no_cue_rev = unit_review(True)
    res_causal_nocue = await lean.finalize_lean_response(
        unit_draft("The harbor gate closed because the power relay failed.", []),
        planned("ประตูท่าเรือปิดเวลา 18.00 น."),
        review_fn=causal_no_cue_rev,
    )
    assert res_causal_nocue.rejection_reason == "lean_unsupported_causal_clause"
    causal_no_cue_rev.assert_not_awaited()

    # 3. Same-script multi-item fabricated sub-items are rejected deterministically (Thai & English),
    # while single-sentence unbacked claims still flow to semantic review.
    sub_src = "ข้อยกเว้นนี้รวมถึง: (1) การบำรุงรักษาระบบทำความเย็นตามรอบ (2) การทดสอบวาล์วฉุกเฉินประจำเดือน"
    sub_fab = (
        "ข้อยกเว้นนี้รวมถึง: (1) การบำรุงรักษาระบบทำความเย็นตามรอบ "
        "(2) การทดสอบวาล์วฉุกเฉินประจำเดือน "
        "(3) การเปิดเผยข้อมูลทางภาษีของนิติบุคคลข้ามชาติและการสอบบัญชีอิสระ"
    )
    fab_rev = unit_review(True)
    res_fab = await lean.finalize_lean_response(unit_draft(sub_fab, []), planned(sub_src), review_fn=fab_rev)
    assert res_fab.rejection_reason == "lean_unsupported_ungrounded_item"
    fab_rev.assert_not_awaited()

    sub_en_src = "Exemptions include: (1) routine cooling system maintenance (2) monthly emergency valve testing"
    sub_en_fab = (
        "Exemptions include: (1) routine cooling system maintenance "
        "(2) monthly emergency valve testing "
        "(3) offshore customs bonded warehouse audits and treasury licensing"
    )
    fab_en_rev = unit_review(True)
    res_fab_en = await lean.finalize_lean_response(unit_draft(sub_en_fab, []), planned(sub_en_src), review_fn=fab_en_rev)
    assert res_fab_en.rejection_reason == "lean_unsupported_ungrounded_item"
    fab_en_rev.assert_not_awaited()

    single_unbacked_rev = unit_review(False)
    res_single_unbacked = await lean.finalize_lean_response(
        unit_draft("Aviation runway tariff surcharge schedule governs regional cargo flights.", []),
        planned("Annual fiscal allocation covers park maintenance budgets."),
        review_fn=single_unbacked_rev,
    )
    assert res_single_unbacked.answer is None
    single_unbacked_rev.assert_awaited_once()

    # Cross-lingual list translation remains exempt from same-script token overlap checks.
    x_list_rev = unit_review(True)
    res_x_list = await lean.finalize_lean_response(
        unit_draft("Exemptions cover: (1) routine cooling system maintenance (2) monthly emergency valve testing", []),
        planned(sub_src),
        review_fn=x_list_rev,
    )
    assert res_x_list.answer
    x_list_rev.assert_awaited_once()

    # 4. Multi-span negative exception + Thai word-number equivalence reaches review while universal reversal fails closed.
    exc_src = "ห้ามนำยานพาหนะเข้าพื้นที่เก็บสารเคมี\n\nเว้นแต่รถขนส่งที่ได้รับอนุญาตไม่เกินสามสิบวัน"
    exc_claim = "รถขนส่งที่ได้รับอนุญาตไม่ถูกห้ามเข้าพื้นที่เก็บสารเคมีหากจอดไม่เกิน 30 วัน"
    exc_draft = json.dumps({
        "status": "answered",
        "claims": [{"text": exc_claim, "spans": ["s1.b1", "s1.b2"], "entities": []}],
        "missing_fields": [],
    }, ensure_ascii=False)
    exc_rev = unit_review(True)
    res_exc = await lean.finalize_lean_response(exc_draft, planned(exc_src, query="รถขนส่งจอดได้กี่วัน"), review_fn=exc_rev)
    assert res_exc.answer and exc_rev.await_args.args[1].claims[0]._requires_semantic_review is True

    univ_rev = unit_review(True)
    res_univ = await lean.finalize_lean_response(
        unit_draft("รถขนส่งไม่เคยต้องขออนุญาตในทุกกรณี", []),
        planned(exc_src, query="รถขนส่งจอดได้กี่วัน"),
        review_fn=univ_rev,
    )
    assert res_univ.rejection_reason == "lean_unsupported_negative_assertion"
    univ_rev.assert_not_awaited()


