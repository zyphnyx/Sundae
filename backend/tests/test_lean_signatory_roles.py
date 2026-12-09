"""SIGNATORY_ROLE_CONFUSION: independent depot and greenhouse workflows."""
import json
from dataclasses import replace

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.lean_source_spans import catalog_source_spans
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


WORKFLOWS = [
    ('Depot', 'Asha', 'Mira', 'Check crate labels.', 'Inspect crate seals.'),
    ('Greenhouse', 'Lena', 'Owen', 'Review tray spacing.', 'Reserve the shaded aisle.'),
]


def workflow(domain, reviewer, approver, preliminary_note, approval_note):
    source = (f'[Table column p1.t1.c1]\nWorkflow: {domain}\nRole: ผู้ตรวจเรื่อง\n'
              f'Name: {reviewer}\nTitle: Examiner\nDate: Monday\nNote: {preliminary_note}\n'
              '[/Table column p1.t1.c1]\n\n'
              f'[Table column p1.t1.c2]\nWorkflow: {domain}\nRole: ผู้อนุมัติ\n'
              f'Name: {approver}\nTitle: Facility lead\nDate: Tuesday\nCondition: {approval_note}\n'
              '[/Table column p1.t1.c2]')
    p = planned(source, query=f'ใครเป็นผู้อนุมัติในเอกสาร {domain} และมีเงื่อนไขอะไร')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORD,
        requested_fields=(RequestedField('approver', 'Person with final approval authority', True),
                          RequestedField('condition', 'That approver\'s own condition', True)))))
    spans = catalog_source_spans(p.rag_result.parent_chunks)
    assert len(spans) == 2
    return p, spans


@pytest.mark.asyncio
@pytest.mark.parametrize('example', WORKFLOWS)
@pytest.mark.parametrize('variant', ['correct', 'joint_approver', 'swapped_note', 'swapped_title_date'])
async def test_parallel_signature_roles_and_conditions(monkeypatch, example, variant):
    domain, reviewer, approver, preliminary_note, approval_note = example
    p, spans = workflow(*example)
    claim = f'ผู้อนุมัติคือ {approver}; เงื่อนไข: {approval_note}'
    entities = [approver]
    refs = [spans[1]['span_id']]
    if variant == 'joint_approver':
        claim = f'ผู้อนุมัติคือ {reviewer} และ {approver}; เงื่อนไข: {approval_note}'
        entities = [reviewer, approver]
    elif variant == 'swapped_note':
        claim = f'ผู้อนุมัติคือ {approver}; เงื่อนไข: {preliminary_note}'
    elif variant == 'swapped_title_date':
        claim = f'ผู้อนุมัติคือ {approver}; Title: Examiner; Date: Monday; เงื่อนไข: {approval_note}'
    if variant != 'correct':
        # All names/words are present in cited evidence. Semantic verification
        # must reject the relationship, rather than mere token absence.
        refs = [s['span_id'] for s in spans]
    draft = {'claims': [{'text': claim, 'entities': entities, 'spans': refs}],
             'status': 'answered', 'missing_fields': []}
    accepted = variant == 'correct'
    verdict = {'absence_claims': [], 'supported': [accepted], 'entity_mentions': [entities],
               'field_support': {'approver': [1] if accepted else [], 'condition': [1] if accepted else []}}
    calls = _mock_generation_transport(monkeypatch, [
        {'message': {'content': json.dumps(draft, ensure_ascii=False)}},
        {'message': {'content': json.dumps(verdict)}},
    ])
    raw = await lean.generate_lean_response(p)
    result = await lean.finalize_lean_response(raw, p)
    assert len(calls) == 2
    generation_prompt = calls[0]['messages'][0]['content']
    review_prompt = calls[1]['messages'][0]['content']
    assert 'never merge a reviewer or proposer into a joint approver claim' in generation_prompt
    assert 'Reject joint approver claims that merge distinct roles' in review_prompt
    assert 'remark borrowed from another signatory' in review_prompt
    request = json.loads(calls[1]['messages'][1]['content'])
    evidence = request['draft']['evidence']
    assert any(approver in q['quote'] and approval_note in q['quote'] for q in evidence)
    if accepted:
        assert result.answer == f'- {claim} [1]'
        assert reviewer not in result.answer and preliminary_note not in result.answer
        assert result.query_satisfied and result.scope_complete
    else:
        assert result.answer is None and result.rejection_reason == 'lean_claim_unsupported'


@pytest.mark.parametrize('prompt', [lean._GENERATION_PROMPT, lean._TABLE_GENERATION_PROMPT,
                                  lean._LOCATOR_GENERATION_PROMPT, lean._SUMMARY_GENERATION_PROMPT])
def test_workflow_guidance_reaches_every_generation_mode(prompt):
    assert 'ผู้ตรวจเรื่อง' in prompt and 'ผู้อนุมัติ' in prompt
    assert 'Physical/textual proximity alone does not establish authority' in prompt
