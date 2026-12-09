"""Independent synthetic field contracts and laboratory/storage prohibitions."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_review


EXAMPLES = [
    ('The service chamber is assigned to Iris. Inspection is on Monday.', 'Iris', 'Monday'),
    ('The storage cabinet is assigned to ธารา. Inspection is on Tuesday.', 'ธารา', 'Tuesday'),
]


def request(source):
    p = planned(source, query='Who is assigned and when is inspection?')
    return replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, requested_fields=(RequestedField('owner', 'Assigned person', True),
                                            RequestedField('date', 'Inspection day', True)))))


def response(text, entities=()):
    return json.dumps({'claims': [{'text': text, 'spans': ['s1.b1'], 'entities': list(entities)}],
                       'status': 'answered', 'missing_fields': []}, ensure_ascii=False)


def verdict(supported=True, satisfied=False, fields=None, complete=True):
    obj = {'supported': [supported], 'entities_complete': [supported],
           'query_satisfied': satisfied, 'scope_complete': complete, 'status': 'answered',
           'field_support': fields if fields is not None else {'owner': [1], 'date': [1]}}
    return AsyncMock(return_value=SimpleNamespace(**obj, model_dump=lambda: obj))


@pytest.mark.asyncio
@pytest.mark.parametrize('source,owner,date', EXAMPLES)
async def test_complete_surviving_fields_cannot_override_false_aggregate(source, owner, date):
    trace = {}
    result = await lean.finalize_lean_response(response(source, [owner]), request(source),
                                             trace=trace, review_fn=verdict())
    assert result.answer is None
    assert result.rejection_reason == 'lean_query_unsatisfied'
    assert trace['lean_support']['query_satisfied'] is False
    assert '_lean_private_verdict_reconciliation' not in trace


@pytest.mark.asyncio
@pytest.mark.parametrize('source,owner,date', EXAMPLES)
@pytest.mark.parametrize('mutation', ['missing', 'rejected', 'scope', 'bad_index', 'not_found'])
async def test_field_reconciliation_cannot_override_failed_invariants(source, owner, date, mutation):
    review = verdict(satisfied=True)
    if mutation == 'missing': review.return_value.field_support = {'owner': [], 'date': []}
    elif mutation == 'rejected': review.return_value.supported = [False]
    elif mutation == 'scope':
        review.return_value.query_satisfied = False
        review.return_value.scope_complete = False
    elif mutation == 'bad_index': review.return_value.field_support = {'owner': [2], 'date': [2]}
    else: review.return_value.status = 'not_found'
    result = await lean.finalize_lean_response(response(source, [owner]), request(source), review_fn=review)
    assert result.answer is None


@pytest.mark.asyncio
@pytest.mark.parametrize('claim', ['ไม่', 'no', 'not', 'does not', 'ไม่ใช่', 'มิได้'])
async def test_bare_denial_cannot_use_omission_or_unrelated_prohibition(claim):
    for source in ['The service chamber has green walls.', 'Do not smoke in the service chamber.']:
        review = unit_review(True)
        result = await lean.finalize_lean_response(response(claim),
            planned(source, query='Is the service chamber climate controlled?'), review_fn=review)
        assert result.answer is None
        review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['Visitors must not open the service chamber.',
                                  'ห้ามเปิดตู้เก็บอุปกรณ์ระหว่างสอบเทียบ'])
async def test_explicit_negative_proposition_remains_answerable(source):
    result = await lean.finalize_lean_response(response(source), planned(source), review_fn=unit_review(True))
    assert result.answer == f'- {source} [1]' and not result.refused


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('The service chamber has green walls.', 'Visitors must not open the service chamber.'),
    ('ตู้เก็บอุปกรณ์มีสีเขียว', 'ห้ามเปิดตู้เก็บอุปกรณ์ระหว่างสอบเทียบ'),
])
async def test_negative_proposition_requires_polarity_in_linked_unit(source, claim):
    review = unit_review(True)
    result = await lean.finalize_lean_response(response(claim), planned(source), review_fn=review)
    assert result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_unlinked_prohibition_cannot_support_negative_claim():
    p = planned('The service chamber has green walls.\n\nVisitors must not open the chamber.')
    review = unit_review(True)
    result = await lean.finalize_lean_response(response('Visitors must not open the chamber.'), p,
                                             review_fn=review)
    assert result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('affirmative,prohibition', [
    ('The orchard shed has a copper roof.', 'Visitors must not open the seed chest.'),
    ('ห้องเพาะกล้ามีผนังสีเหลือง', 'ห้ามเปิดตู้เมล็ดพันธุ์ขณะตรวจสภาพ'),
])
@pytest.mark.parametrize('explicit_citation', [False, True])
async def test_later_negative_sibling_requires_its_own_citation(affirmative, prohibition, explicit_citation):
    from tests.test_lean_unit_citations import unit_draft
    trace = {}
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft(prohibition, [], address='s1.b2' if explicit_citation else 's1.b1'),
        planned(affirmative + '\n\n' + prohibition), review_fn=review, trace=trace)
    if explicit_citation:
        assert result.answer and prohibition in result.answer
        review.assert_awaited_once()
        assert review.await_args.args[1].evidence[0].span_id == 's1.b2'
    else:
        assert result.answer is None
        assert result.rejection_reason == 'lean_unsupported_negative_assertion'
        review.assert_not_awaited()
        assert not any(link['span_id'] == 's1.b2'
                       for link in trace.get('lean_sibling_heading_links', []))


@pytest.mark.asyncio
async def test_negation_marker_does_not_override_negative_subject_review():
    source = 'Do not smoke near the cabinet.'
    result = await lean.finalize_lean_response(response('Do not open the cabinet.'), planned(source),
                                             review_fn=unit_review(False))
    # The proposition gate now rejects this before the semantic reviewer.
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_negative_assertion'


@pytest.mark.asyncio
async def test_absence_prefix_does_not_hide_negative_fact_without_evidence():
    source = 'The equipment cabinet is green.'
    review = unit_review(True)
    claim = 'ไม่มีข้อมูล แต่ห้ามเปิดตู้เก็บอุปกรณ์'
    result = await lean.finalize_lean_response(response(claim), planned(source), review_fn=review)
    assert result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejected_auxiliary_claim_does_not_override_complete_surviving_fields():
    source, owner, _ = EXAMPLES[0]
    obj = json.loads(response(source, [owner]))
    obj['claims'].append({'text': 'The service chamber is available for booking.',
                          'spans': ['s1.b1'], 'entities': []})
    review = verdict(satisfied=True)
    review.return_value.supported = [True, False]
    review.return_value.entities_complete = [True, False]
    review.return_value.auxiliary_claims = [2]
    result = await lean.finalize_lean_response(json.dumps(obj), request(source), review_fn=review)
    assert result.answer and source in result.answer
    assert 'available for booking' not in result.answer
    assert result.query_satisfied
