"""GARBLED_CLAUSE_COMPLETION_AND_CATEGORY_BUNDLING, independent synthetic prose."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.lean_source_spans import catalog_source_spans
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_unit_citations import unit_review


DOMAINS = [
    ('seedling flats', 'bulk bins', 'uneven moisture', 'unstable tubing', 'q ก 7 m ฝ ๕ w ส'),
    ('small valves', 'large pumps', 'surface staining', 'internal fractures', 'p จ 4 t ฏ ๘ y ฟ'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('target,other,condition,guess,noise', DOMAINS)
async def test_generation_wire_separates_categories_and_stops_before_garble(
        monkeypatch, target, other, condition, guess, noise):
    source = f'Figure: equipment condition. The {other} are stable; the {target} need inspection.\n\n'
    source += f'The {target} show {condition} because {noise}'
    p = planned(source, query=f'Give the condition and action for {target}.')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORD,
        requested_fields=(RequestedField('action', 'Requested category action', True),
                          RequestedField('condition', 'Requested category condition', True)))))
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': f'The {target} need inspection.', 'entities': [], 'spans': ['s1.b1']},
        {'text': f'The {target} show {condition}.', 'entities': [], 'spans': ['s1.b2']}]})
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': raw}}])
    generated = await lean.generate_lean_response(p)
    prompt = calls[0]['messages'][0]['content']
    assert 'Never guess or complete unreadable/garbled' in prompt
    assert 'legible fact' in prompt and 'missing_fields' in prompt
    assert 'affected clause and its connector' in prompt
    assert 'requested subject/category' in prompt and 'contrasting categories' in prompt
    assert 'ordinary common nouns' in prompt and 'economic indicators' in prompt
    reviewer = unit_review(True, True)
    reviewer.return_value.field_support = {'action': [1], 'condition': [2]}
    result = await lean.finalize_lean_response(generated, p, review_fn=reviewer)
    assert result.answer and not result.partial and not result.dropped
    assert other not in result.answer and guess not in result.answer and noise not in result.answer
    assert p.rag_result.parent_chunks[0].text == source
    end = catalog_source_spans(p.rag_result.parent_chunks)[-1]['end']
    assert source[:end].endswith(condition)
    assert end < len(source)


@pytest.mark.asyncio
@pytest.mark.parametrize('target,other,condition,guess,noise', DOMAINS)
async def test_evidenced_common_label_does_not_fail_entity_gate(target, other, condition, guess, noise):
    source = f'The {target} show ' + condition.replace(' ', '\n') + '.'
    p = planned(source)
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': f'The {target} show {condition}.', 'entities': [condition], 'spans': ['s1.b1']}]})
    result = await lean.finalize_lean_response(raw, p, review_fn=unit_review(True))
    assert result.answer and not result.dropped


@pytest.mark.asyncio
@pytest.mark.parametrize('target,other,condition,guess,noise', DOMAINS)
async def test_guessed_cause_still_requires_semantic_support(target, other, condition, guess, noise):
    p = planned(f'The {target} show {condition} because {noise}')
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': f'The {target} show {condition} because of {guess}.', 'entities': [], 'spans': ['s1.b1']}]})
    reviewer = unit_review(False)
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer)
    assert not result.answer and result.rejection_reason == 'lean_unsupported_causal_clause'
    reviewer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('first,second,invented', [
    ('Copper Horticulture Council', 'Silver Nursery Company', 'Copper Nursery Council'),
    ('Cedar Valve Council', 'Birch Packaging Company', 'Cedar Packaging Council'),
])
async def test_scattered_words_never_prove_a_new_proper_name(first, second, invented):
    p = planned(first + ' approved the schedule.', second + ' stores the tools.')
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': invented + ' approved the schedule.', 'entities': [invented], 'spans': ['s1.b1', 's2.b1']}]})
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer)
    assert not result.answer and result.rejection_reason == 'lean_unsupported_entity'
    reviewer.assert_not_awaited()


@pytest.mark.parametrize('prompt', [lean._GENERATION_PROMPT, lean._TABLE_GENERATION_PROMPT,
                                  lean._LOCATOR_GENERATION_PROMPT, lean._SUMMARY_GENERATION_PROMPT],
                         ids=['general', 'table', 'locator', 'summary'])
def test_garble_and_category_guidance_reaches_all_modes(prompt):
    assert 'Never guess or complete unreadable/garbled' in prompt
    assert 'requested subject/category' in prompt


@pytest.mark.parametrize('legible,tail', [
    ('The seed trays need inspection', ' because readings show r จ 3 รุ ๗ v ชุ x'),
    ('เครื่องกรองต้องตรวจสอบ', ' เนื่องจากพบรอย ทู จ ๓ 5 ฟ้าแลบ มู ด 8'),
    ('The cargo crates need inspection', ' due to readings k ฉ 6 ลุ ๔ z ปุ w'),
    ('The irrigation line is closed', ' . f h 2 j 5 k'),
    ('The freight lift needs inspection', ' because the calibrated readings show t ฉ 2 zwrt ลุ 4 prxx y ถ 6 mnnt ผุ 8 z'),
    ('เครื่องพ่นหยุด', ' เพราะค่าที่อ่านได้แสดงความผิดปกติ ธู จ ๔ 5 ฮวบลม ปุ ด 8 กลิ้งพัง ฮุ 3 ถู เฉี่ยวชำ 6 ฝุ'),
    ('The nursery gate is closed', ' because ' + ' '.join(['r', '5', 'ฉุ', 'v', '๓', 'มู'] * 10)),
])
def test_catalog_trims_noise_and_nearby_connector_without_mutating_source(legible, tail):
    p = planned(legible + tail)
    parent = p.rag_result.parent_chunks[0]
    span, = catalog_source_spans([parent])
    assert parent.text == legible + tail
    assert parent.text[span['start']:span['end']] == legible


@pytest.mark.parametrize('source', [
    'The valve is closed because the seal cracked.',
    'เครื่องกรองหยุดเพราะมอเตอร์ชำรุด',
    'The named bays are A B C D E.',
    'The recorded readings are 1 2 3 4 5.',
    'The equation is x + y = z.',
    'Approver:\nInitials: A B C D',
    '[Table row depot.t1.r1]\nValues: a b c d\n[/Table row depot.t1.r1]',
    'a b c d',
    'The first sentence ends because the seal cracked. The noise follows f h 2 j 5 k',
])
def test_legible_structured_and_non_tail_content_is_not_trimmed_incorrectly(source):
    p = planned(source)
    span, = catalog_source_spans(p.rag_result.parent_chunks)
    expected = source.split(' f h')[0] if 'noise follows' in source else source
    assert source[span['start']:span['end']] == expected
