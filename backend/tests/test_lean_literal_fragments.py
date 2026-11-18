"""LITERAL_MULTI_UNIT_QUOTE: independent evidence, unchanged safety gates."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from tests.test_lean_answer import draft, planned, reviewer


# The same two non-evaluation domains used in the read-only characterization.
EXAMPLES = [
    ('Workshop orientation is compulsory.',
     'Participants must wear protective gloves except in the observation booth.',
     'Workshop orientation is compulsory, and participants must wear protective gloves except in the observation booth.'),
    ('แปลงสมุนไพรใช้ระบบน้ำหยด',
     'ห้ามรดน้ำเมื่อฝนตก ยกเว้นแปลงที่มีหลังคา',
     'แปลงสมุนไพรใช้ระบบน้ำหยด และห้ามรดน้ำเมื่อฝนตก ยกเว้นแปลงที่มีหลังคา'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second,claim', EXAMPLES)
async def test_literal_parent_quote_becomes_independent_units(first, second, claim):
    source = f'{first}\n\n{second}'
    trace = {}
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft(claim, source), planned(source),
                                              trace=trace, review_fn=review)
    assert result.answer and claim in result.answer
    reviewed = review.await_args.args[1]
    assert [q.quote for q in reviewed.evidence] == [first, second]
    assert [q.span_id for q in reviewed.evidence] == ['s1.b1', 's1.b2']
    assert [q.source for q in reviewed.evidence] == [1, 1]
    assert reviewed.claims[0].evidence == [1, 2]
    assert trace['_lean_private_literal_resolution'][0]['fragments'][1]['end'] == len(source)


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second,claim', EXAMPLES)
async def test_unresolved_review_cannot_accept_literal_fragments(first, second, claim):
    source = f'{first}\n\n{second}'
    result = await lean.finalize_lean_response(draft(claim, source), planned(source),
        review_fn=AsyncMock(side_effect=ValueError('lean_review_malformed_response')))
    assert result.answer is None
    assert result.rejection_reason == 'lean_support_review_failed'


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second,claim', EXAMPLES)
async def test_recovery_requires_semantic_review_enabled(monkeypatch, first, second, claim):
    monkeypatch.setattr(lean, 'get_settings', lambda: SimpleNamespace(
        rag_lean_max_claims=20, rag_lean_semantic_review=False))
    review = reviewer(True)
    source = f'{first}\n\n{second}'
    result = await lean.finalize_lean_response(draft(claim, source), planned(source), review_fn=review)
    assert result.rejection_reason == 'lean_quote_not_in_source'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', ['number', 'identifier', 'nonliteral', 'wrong_source', 'cross_source', 'cross_role'])
async def test_unsafe_grounding_never_reaches_review(mutation):
    first, second, _ = EXAMPLES[0]
    source = f'{first}\n\n{second}'
    quote, claim, source_number = source, f'{first} {second}', 1
    sources = [source]
    if mutation == 'number':
        sources = [f'{first} Entry limit is 7.\n\n{second}']
        quote = sources[0]
        claim = 'Entry limit is 9.'
    elif mutation == 'identifier':
        sources = [f'{first} Badge WK-42 is required.\n\n{second}']
        quote = sources[0]
        claim = 'Badge WK-43 is required.'
    elif mutation == 'nonliteral':
        quote = source.replace('compulsory', 'optional')
    elif mutation == 'wrong_source':
        sources = ['An unrelated inventory page.', source]
    elif mutation == 'cross_source':
        sources = [first, second]
    elif mutation == 'cross_role':
        sources = ['Preparer: Nora\n\nApprover: Mina']
        quote = sources[0]
        claim = 'Nora is the approver.'
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft(claim, quote, source=source_number),
                                              planned(*sources), review_fn=review)
    assert result.answer is None
    assert result.rejection_reason == {
        'number': 'lean_unsupported_number', 'identifier': 'lean_unsupported_identifier',
    }.get(mutation, 'lean_quote_not_in_source')
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('claim', [
    'Workshop orientation is optional.',
    'Participants must wear protective gloves everywhere.',
    'Workshop admission is free.',
])
async def test_semantic_controls_keep_full_context_and_refuse(monkeypatch, claim):
    first, second, _ = EXAMPLES[0]
    source = f'{first}\n\n{second}'
    async def private_review(messages, schema, **kwargs):
        payload = json.loads(messages[1]['content'])
        assert payload['request']['sources'][0]['text'] == source
        assert [q['quote'] for q in payload['draft']['evidence']] == [first, second]
        assert payload['draft']['claims'][0]['text'] == claim
        # Controlled reviewer verdict, not evidence of served model accuracy.
        return json.dumps({'supported': [False], 'absence_claims': [], 'query_satisfied': True, 'scope_complete': True})
    chat = AsyncMock(side_effect=private_review)
    monkeypatch.setattr(lean, '_chat', chat)
    result = await lean.finalize_lean_response(draft(claim, source), planned(source))
    assert result.rejection_reason == 'lean_claim_unsupported'
    chat.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('query,spec,locator', [
    ('Quote the passage verbatim.', None, False),
    ('How many entries are approved?', None, False),
    ('Explain the passage.', AnswerSpecification(AnswerShape.RECORDS, cardinality='all', allow_partial=True), False),
    ('Explain the passage.', AnswerSpecification(AnswerShape.SCALAR, operation='locate'), True),
])
async def test_strict_requests_do_not_gain_fragment_recovery(query, spec, locator):
    first, second, claim = EXAMPLES[0]
    source = f'{first}\n\n{second}'
    p = planned(source, query=query)
    if spec:
        p = replace(p, plan=replace(p.plan, answer_spec=spec))
    if locator:
        p = replace(p, locator_plan=SimpleNamespace(mentions=('synthetic-locator',)))
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft(claim, source), p, review_fn=review)
    assert result.rejection_reason == 'lean_quote_not_in_source'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_strict_scope_miss_still_refuses_resolved_evidence():
    first, second, _ = EXAMPLES[0]
    p = planned(f'{first}\n\n{second}', query='List every requirement.')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORDS, cardinality='all', allow_partial=True)))
    result = await lean.finalize_lean_response(draft(first, first), p,
                                              review_fn=reviewer(True, complete=False))
    assert result.rejection_reason == 'lean_required_scope_incomplete'


@pytest.mark.asyncio
async def test_incomplete_eligible_review_stays_partial():
    first, second, claim = EXAMPLES[0]
    source = f'{first}\n\n{second}'
    result = await lean.finalize_lean_response(draft(claim, source), planned(source),
                                              review_fn=reviewer(True, complete=False))
    assert result.answer and result.partial and 'Limitation:' in result.answer


@pytest.mark.asyncio
async def test_evidence_budget_failure_happens_before_review():
    paragraphs = [f'Workshop rule {i} remains mandatory.' for i in range(65)]
    source = '\n\n'.join(paragraphs)
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft('Workshop rules remain mandatory.', source),
                                              planned(source), review_fn=review)
    assert result.rejection_reason == 'lean_evidence_limit'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_fragment_expansion_retains_unrelated_reference_mapping():
    first, second, claim = EXAMPLES[0]
    source = f'{first}\n\n{second}'
    other = 'Badge check is mandatory.'
    raw = json.dumps({'status': 'answered', 'missing_fields': [],
        'evidence': [{'source': 1, 'quote': source}, {'source': 2, 'quote': other}],
        'claims': [{'text': claim, 'evidence': [1]}, {'text': other, 'evidence': [2]}]})
    review = reviewer(True, True)
    result = await lean.finalize_lean_response(raw, planned(source, other), review_fn=review)
    assert result.answer
    reviewed = review.await_args.args[1]
    assert [c.evidence for c in reviewed.claims] == [[1, 2], [3]]
    assert [q.source for q in reviewed.evidence] == [1, 1, 2]


@pytest.mark.asyncio
async def test_review_token_budget_still_fails_before_http(monkeypatch):
    first, second, claim = EXAMPLES[0]
    source = f'{first}\n\n{second}'
    monkeypatch.setattr(lean, '_prompt_fits', lambda *args: False)
    chat = AsyncMock(side_effect=AssertionError('HTTP must not be reached'))
    monkeypatch.setattr(lean, '_chat', chat)
    result = await lean.finalize_lean_response(draft(claim, source), planned(source))
    assert result.rejection_reason == 'lean_review_budget_exceeded'
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_negative_subject_verdict_still_refuses():
    first, second, claim = EXAMPLES[0]
    source = f'{first}\n\n{second}'
    result = await lean.finalize_lean_response(draft(claim, source),
        planned(source, query='What is the museum admission fee?'), review_fn=AsyncMock(
            return_value=lean.SupportReview(supported=[True], query_satisfied=False, scope_complete=False)))
    assert result.rejection_reason == 'lean_query_unsatisfied'


@pytest.mark.asyncio
async def test_not_found_sanitization_is_unchanged():
    first, second, claim = EXAMPLES[0]
    source = f'{first}\n\n{second}'
    trace = {}
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft(claim, source, status='not_found'),
        planned(source), trace=trace, review_fn=review)
    assert result.refused and result.answer is None
    assert '_lean_private_literal_resolution' not in trace
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_repeated_literal_parent_match_remains_unresolved():
    first, second, claim = EXAMPLES[0]
    quote = f'{first}\n\n{second}'
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft(claim, quote),
        planned(f'{quote}\n\n{quote}'), review_fn=review)
    assert result.rejection_reason == 'lean_quote_not_in_source'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_fragmented_table_rows_do_not_license_wrong_cell_assignment(monkeypatch):
    source = ('[Table row p1.t1.r1]\nWorkshop A | Gloves required\n[/Table row p1.t1.r1]\n\n'
              '[Table row p1.t1.r2]\nWorkshop B | Gloves prohibited\n[/Table row p1.t1.r2]')
    async def private_review(messages, schema, **kwargs):
        payload = json.loads(messages[1]['content'])
        quotes = [q['quote'] for q in payload['draft']['evidence']]
        assert len(quotes) == 2
        assert 'Workshop A' in quotes[0] and 'Workshop B' not in quotes[0]
        assert 'Workshop B' in quotes[1] and 'Workshop A' not in quotes[1]
        return json.dumps({'supported': [False], 'absence_claims': [], 'query_satisfied': False, 'scope_complete': True})
    chat = AsyncMock(side_effect=private_review)
    monkeypatch.setattr(lean, '_chat', chat)
    result = await lean.finalize_lean_response(draft('Workshop A prohibits gloves.', source), planned(source))
    assert result.rejection_reason == 'lean_claim_unsupported'
    chat.assert_awaited_once()
