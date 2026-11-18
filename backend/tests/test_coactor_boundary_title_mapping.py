"""UNFINISHED_CONJUNCTION_HEADER_CONTINUATION_AND_FIELD_SUPPORT_MAPPING."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean, lean_retrieval as retrieval
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.lean_source_spans import incomplete_fragment_reason
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_source_boundaries import chunks
from tests.test_lean_unit_citations import unit_review
from tests.test_property_slot_acquisition import DOMAINS, property_plan


EXAMPLES = [
    ('องค์กรสวนไม้ (อส.) ร่วมกับ กลุ่มโรงเพาะชำ (กพ.)',
     'และชมรมถาดปลูก ได้จัดทำคู่มือการตรวจถาด', 'องค์กรสวนไม้'),
    ('คณะโรงงาน (คร.) ร่วมมือกับ ทีมคลังสินค้า (ทค.)',
     'และกลุ่มขนส่ง ได้ศึกษาแนวทางการขนย้าย', 'คณะโรงงาน'),
]


@pytest.mark.parametrize('head,tail,_', EXAMPLES)
def test_unfinished_coactors_need_the_predicate(head, tail, _):
    assert incomplete_fragment_reason(head) == 'dangling_complement'
    assert incomplete_fragment_reason('หัวเรื่อง\n\n' + head) == 'dangling_complement'
    assert incomplete_fragment_reason(head + ' ' + tail) is None


@pytest.mark.parametrize('text', [
    'องค์กรสวนไม้ ร่วมกับ กลุ่มโรงเพาะชำ ได้จัดทำคู่มือ',
    'คณะโรงงาน ร่วมมือกับ ทีมคลังสินค้า ออกแบบเครื่องมือ',
    'องค์กรสวนไม้ ได้จัดทำคู่มือร่วมกับ กลุ่มโรงเพาะชำ (กพ.)',
    'คณะโรงงาน เสนอแนวทางร่วมมือกับ ทีมคลังสินค้า (ทค.)',
    'องค์กรสวนไม้ ร่วมกับ\nกลุ่มโรงเพาะชำ (กพ.)',
    '“องค์กรสวนไม้ ร่วมกับ กลุ่มโรงเพาะชำ (กพ.)”',
    'องค์กรสวนไม้ ร่วมกับ กลุ่มโรงเพาะชำ (กพ.).',
    ('รายละเอียด' * 30) + ' ร่วมกับ กลุ่มโรงเพาะชำ (กพ.)',
    'องค์กรสวนไม้ ร่วมกับ กลุ่มโรงเพาะชำ (กพ.) มีเครื่องมือ',
])
def test_complete_predicates_quotations_and_unbounded_shapes_not_reclassified(text):
    assert incomplete_fragment_reason(text) is None


@pytest.mark.parametrize('marker', ['ร่วมกับ', 'ร่วมมือกับ', 'โดยความร่วมมือของ', 'ภายใต้ความร่วมมือระหว่าง'])
def test_generic_coactor_markers_and_unparenthesized_names(marker):
    assert incomplete_fragment_reason(f'องค์กรสวนไม้ {marker} กลุ่มโรงเพาะชำ') == 'dangling_complement'


@pytest.mark.asyncio
@pytest.mark.parametrize('head_text,tail_text,_', EXAMPLES)
@pytest.mark.parametrize('cite', ['s1.b1', 's2.b1'])
async def test_physical_adjacent_coactor_units_are_paired(head_text, tail_text, _, cite):
    head, tail = chunks(head_text, tail_text)
    p = planned(head_text, tail_text)
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[head, tail]))
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': head_text + ' ' + tail_text, 'spans': [cite], 'entities': []}]}, ensure_ascii=False)
    trace = {}; reviewer = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=reviewer, trace=trace)
    assert result.answer and not result.dropped
    draft = reviewer.await_args.args[1]
    assert [draft.evidence[i - 1].span_id for i in draft.claims[0].evidence] == ['s1.b1', 's2.b1']
    assert trace['_lean_private_boundary_span_pairs']


@pytest.mark.asyncio
@pytest.mark.parametrize('head_text,tail_text,_', EXAMPLES)
@pytest.mark.parametrize('in_pool', [True, False])
@pytest.mark.parametrize('tail_ranked_first', [True, False])
async def test_full_multislot_selection_keeps_continuation_adjacent_in_model_budget(
        monkeypatch, head_text, tail_text, _, in_pool, tail_ranked_first):
    plan, slots = property_plan(*DOMAINS[0])
    head, tail = chunks(head_text, tail_text)
    head = replace(head, document_id='guide', document_name=DOMAINS[0][0] + '.pdf')
    tail = replace(tail, document_id='guide', document_name=DOMAINS[0][0] + '.pdf')
    head = replace(head, evidence_slot_ids=(slots[1].slot_id,))
    other = replace(head, id='other', chunk_index=10, text='Printed edition 4.2.',
                    evidence_slot_ids=(slots[0].slot_id,))
    filler = replace(other, id='filler', chunk_index=11, text='Unrequested storage detail.')
    fetch = AsyncMock(return_value=SimpleNamespace(status='ok', parents=(tail,)))
    monkeypatch.setattr(retrieval, 'fetch_active_parent_page', fetch)
    trace = {'per_slot_candidate_ids': {slots[0].slot_id: ['other'], slots[1].slot_id: ['head']}}
    selected = await retrieval._include_boundary_continuations(
        [other, head, filler], available=[other, head, filler, *([tail] if in_pool else [])],
        plan=plan, organization_id='org', bot_id='bot', supabase=None,
        context_budget_chars=10000, trace=trace)
    assert [p.id for p in selected] == ['other', 'head', 'tail', 'filler']
    assert len(selected) == 4  # Three ranked sources plus the bounded physical sibling.
    assert fetch.await_count == (0 if in_pool else 1)
    if tail_ranked_first:
        trace['per_slot_candidate_ids'][slots[0].slot_id] = ['tail', 'other']
        tail = replace(tail, evidence_slot_ids=(slots[0].slot_id,))
        selected = [tail, other, head, filler]
    p = planned(head_text)
    p = replace(p, plan=plan, rag_result=replace(p.rag_result, parent_chunks=selected, retrieval_trace=trace))
    # Real wire payload length: all three required sources fit, filler does not.
    monkeypatch.setattr(lean, '_prompt_fits', lambda messages, reserve:
                        len(json.loads(messages[-1]['content'])['sources']) <= 3)
    bounded = lean.prepare_lean_context(p)
    ids = [p.id for p in bounded.rag_result.parent_chunks]
    assert ids == (['head', 'tail', 'other'] if tail_ranked_first else ['other', 'head', 'tail'])
    assert [p.text for p in bounded.rag_result.parent_chunks][ids.index('head'):ids.index('head') + 2] == [head_text, tail_text]


@pytest.mark.asyncio
@pytest.mark.parametrize('head_text,tail_text,_', EXAMPLES)
@pytest.mark.parametrize('mutation', ['stale', 'other_document', 'nonadjacent', 'budget'])
async def test_coactor_acquisition_preserves_physical_and_budget_guards(monkeypatch, head_text, tail_text, _, mutation):
    head, tail = chunks(head_text, tail_text)
    if mutation == 'stale': tail = replace(tail, ingestion_run_id='stale')
    if mutation == 'other_document': tail = replace(tail, document_id='different')
    if mutation == 'nonadjacent': tail = replace(tail, chunk_index=99)
    monkeypatch.setattr(retrieval, 'fetch_active_parent_page', AsyncMock(
        return_value=SimpleNamespace(status='ok', parents=(tail,))))
    selected = await retrieval._include_boundary_continuations([head], available=[head, tail],
        plan=planned(head_text).plan, organization_id='org', bot_id='bot', supabase=None,
        context_budget_chars=len(head_text) if mutation == 'budget' else 10000, trace={})
    assert selected == [head]


@pytest.mark.asyncio
@pytest.mark.parametrize('issuer,title,version', [
    ('Orchard Board', 'Irrigation Manual', '3.1'),
    ('Workshop Council', 'Handling Guide', '4.7'),
])
async def test_title_metadata_field_maps_independently_without_restoring_excluded_fact(
        monkeypatch, issuer, title, version):
    source = issuer + '\n\n' + title + ' version ' + version + '.'
    p = planned(source, query='Give the version and partner.')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORD,
        scope={'subject': title}, requested_fields=(RequestedField('version', 'Printed version', True),
        RequestedField('partner', 'Joint author', True)))))
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': title + ' version ' + version + '.', 'spans': ['s1.b2'], 'entities': []},
        {'text': 'Invented Guild jointly authored this guide.', 'spans': ['s1.b2'], 'entities': ['Invented Guild']}]})
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps({
        'absence_claims': [], 'auxiliary_drops': [], 'absence_drops': [],
        'supported': [True], 'entity_mentions': [[title]], 'field_support': {'version': [1], 'partner': []}})}}])
    trace = {}; result = await lean.finalize_lean_response(raw, p, trace=trace)
    prompt = calls[0]['messages'][0]['content']
    assert 'Explicit document attributes' in prompt and 'title/cover unit' in prompt
    assert 'bare organization header' in prompt and 'collaboration relation' in prompt
    assert 'Map each required field independently' in prompt
    assert 'even if another required field is missing' in prompt
    assert 'infer a property/relation from a title alone' not in prompt
    assert trace['lean_support']['field_support'] == {'version': [1], 'partner': []}
    assert not result.answer and result.rejection_reason == 'lean_required_scope_incomplete'


@pytest.mark.parametrize('head,tail,_', EXAMPLES)
def test_generation_requires_split_names_and_action_units(head, tail, _):
    prompt = lean._generation_prompt(planned(head, tail))
    assert 'names, abbreviations and action verb span units' in prompt
    assert 'cite all those units together' in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize('title,attribute,value', [
    ('Orchard Manual', 'edition', '3.1'), ('Workshop Guide', 'code', 'ZX-42'),
])
async def test_explicit_cover_attribute_can_complete_scalar_record(monkeypatch, title, attribute, value):
    text = f'{title} {attribute} {value}.'
    p = planned(text)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORD,
        requested_fields=(RequestedField(attribute, 'Printed document attribute', True),))))
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': text, 'spans': ['s1.b1'], 'entities': [title]}]})
    _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps({
        'absence_claims': [],
        'supported': [True], 'entity_mentions': [[title]], 'field_support': {attribute: [1]}})}}])
    result = await lean.finalize_lean_response(raw, p)
    assert result.answer and not result.partial
