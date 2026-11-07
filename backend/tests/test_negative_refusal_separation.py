"""Synthetic document absence versus world negation contracts."""
from dataclasses import replace
import json

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.refusal_utils import is_pure_refusal
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_review
from tests.test_reviewer_consistency import response, request, verdict, EXAMPLES


@pytest.mark.parametrize('text,query', [
    ('ไม่มีลิฟต์ในอาคาร', 'อาคารมีลิฟต์หรือไม่'),
    ('ไม่มีการเปิดรับสมัครในปีนี้', 'ปีนี้มีการเปิดรับสมัครหรือไม่'),
    ('ไม่ได้เปิดรับสมัคร', 'เปิดรับสมัครหรือไม่'),
    ('does not offer maintenance', 'Does this facility offer maintenance?'),
    ('ไม่มี', 'มีบริการหรือไม่'),
    ('บริการ: ไม่มี', 'มีบริการหรือไม่'),
    ('service: false', 'Is service available?'),
])
def test_world_negation_is_not_refusal_even_when_query_matches(text, query):
    assert not is_pure_refusal(text, query_text=query)
    assert not is_pure_refusal(text)


@pytest.mark.parametrize('text', [
    'ไม่พบข้อมูลในเอกสาร',
    'ไม่มีการระบุข้อมูลในเอกสารเกี่ยวกับเวลาทำการ',
    'เอกสารไม่ได้ระบุ',
    'The documents do not state the opening hours.',
])
def test_explicit_document_absence_is_refusal(text):
    assert is_pure_refusal(text)


@pytest.mark.parametrize('text', [
    'The documents do not state opening hours, but maintenance is not available.',
    'The documents do not state opening hours and do not offer maintenance.',
    'ไม่พบข้อมูลในเอกสาร\nไม่มีบริการบำรุงรักษา',
])
def test_factual_clause_cannot_be_hidden_in_absence_notice(text):
    assert not is_pure_refusal(text, query_text='มีบริการบำรุงรักษาหรือไม่')


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,query', [
    ('ตู้เก็บอุปกรณ์มีสีเขียว', 'ไม่มีบริการบำรุงรักษา', 'มีบริการบำรุงรักษาหรือไม่'),
    ('ห้องเก็บเครื่องมือมีผนังสีขาว', 'ไม่มีการเปิดรับสมัครในปีนี้', 'ปีนี้มีการเปิดรับสมัครหรือไม่'),
])
async def test_omission_cannot_support_query_matching_negative(source, claim, query):
    review = unit_review(True)
    result = await lean.finalize_lean_response(response(claim), planned(source, query=query), review_fn=review)
    assert result.answer is None
    assert result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('prefix', ['The documents do not state opening hours', 'No information in the documents'])
@pytest.mark.parametrize('connector', ['but', 'and'])
async def test_english_absence_prefix_does_not_erase_negative_assertion(connector, prefix):
    review = unit_review(True)
    claim = f'{prefix} {connector} maintenance is not available.'
    result = await lean.finalize_lean_response(response(claim),
        planned('The cabinet is green.', query='Is maintenance available?'), review_fn=review)
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['ห้ามเปิดตู้เก็บอุปกรณ์', 'Visitors must not open the service chamber.'])
async def test_explicit_supported_negative_is_answerable(source):
    result = await lean.finalize_lean_response(response(source), planned(source), review_fn=unit_review(True))
    assert result.answer == f'- {source} [1]' and not result.refused


@pytest.mark.asyncio
async def test_english_document_absence_routes_to_refusal_without_review():
    review = unit_review(True)
    trace = {}
    result = await lean.finalize_lean_response(
        response('The supplied documents do not state the opening hours.'),
        planned('The service chamber has green walls.', query='What are the opening hours?'),
        review_fn=review, trace=trace)
    assert result.refused and result.answer is None and result.rejection_reason is None
    assert trace['lean_status'] == 'not_found'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('source,owner,date', EXAMPLES)
async def test_populated_fields_do_not_override_unsatisfied_review(source, owner, date):
    result = await lean.finalize_lean_response(response(source, [owner]), request(source), review_fn=verdict())
    assert result.answer is None
    assert result.rejection_reason == 'lean_query_unsatisfied'


@pytest.mark.asyncio
async def test_negative_plus_auxiliary_fact_cannot_pass_contradictory_review():
    source = 'The cabinet is green. Do not smoke near the cabinet.'
    p = planned(source, query='Is cabinet maintenance available?')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, requested_fields=(RequestedField('availability', 'Maintenance availability', True),))))
    payload = json.loads(response('Maintenance is not available.'))
    payload['claims'].append({'text': 'The cabinet is green.', 'spans': ['s1.b1'], 'entities': []})
    # Only the auxiliary claim reaches review after proposition binding.
    review = verdict(fields={'availability': [1]}, complete=False)
    review.return_value.supported = [True]
    review.return_value.entities_complete = [True]
    result = await lean.finalize_lean_response(json.dumps(payload), p, review_fn=review)
    assert result.answer is None
    assert result.rejection_reason == 'lean_query_unsatisfied'


@pytest.mark.parametrize('claim,query', [
    ('ไม่พบข้อมูลเวลาเปิดในเอกสารและไม่มีบริการซ่อม', 'เวลาเปิดและบริการซ่อม'),
    ('ไม่พบข้อมูลความชื้นในเอกสารและไม่เปิดรับสมัคร', 'ข้อมูลความชื้นและเปิดรับสมัคร'),
])
@pytest.mark.asyncio
async def test_thai_absence_followed_by_negative_fact_is_not_pure_refusal(claim, query):
    assert not is_pure_refusal(claim, query_text=query)
    review = unit_review(True)
    result = await lean.finalize_lean_response(response(claim),
        planned('The storage room has a green door.', query=query), review_fn=review)
    assert not result.refused and result.answer is None
    assert result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.parametrize('text,query', [
    ('ไม่พบข้อมูลเวลาเปิดในเอกสารและไม่พบข้อมูลวันปิดในเอกสาร', 'เวลาเปิดและวันปิด'),
    ('ไม่พบข้อมูลความชื้นและอุณหภูมิในเอกสาร', 'ความชื้นและอุณหภูมิ'),
])
def test_thai_multiple_absences_remain_refusals(text, query):
    assert is_pure_refusal(text, query_text=query)
