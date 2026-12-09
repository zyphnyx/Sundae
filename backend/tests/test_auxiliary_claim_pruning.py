"""Synthetic field ownership and auxiliary content, independent of benchmarks."""
import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned


@pytest.mark.asyncio
@pytest.mark.parametrize('text,query,subject', [
    ('The coolant is 20 C.', 'What are the coolant temperature value and unit?', 'coolant'),
    ('สารหล่อเย็นมีอุณหภูมิ 20 C', 'ค่าและหน่วยของอุณหภูมิสารหล่อเย็นคืออะไร', 'สารหล่อเย็น'),
])
@pytest.mark.parametrize('unit_supported', [True, False])
async def test_verified_value_unit_mapping_and_strict_scope(text, query, subject, unit_supported):
    # One factual claim may legitimately supply multiple requested fields.
    p = planned(text, query=query)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, cardinality='one', allow_partial=False,
        requested_fields=(RequestedField('value', 'Numeric value', True),
                          RequestedField('unit', 'Measurement unit', True)),
        scope={'subject': subject})))
    payload = {'status': 'answered', 'missing_fields': [],
               'evidence': [{'source': 1, 'span_id': 's1.b1'}],
               'claims': [{'text': text, 'evidence': [1], 'entities': []}]}
    review = AsyncMock(return_value=lean.SupportReview(
        supported=[True], field_support={'value': [1], 'unit': [1] if unit_supported else []},
        entity_mentions=[[]], auxiliary_claims=[]))
    result = await lean.finalize_lean_response(json.dumps(payload, ensure_ascii=False), p, review_fn=review)
    review.assert_awaited_once()
    if unit_supported:
        assert result.answer and text in result.answer
        assert result.scope_complete and not result.partial
    else:
        assert result.answer is None
        assert result.rejection_reason == 'lean_required_scope_incomplete'


EXAMPLES = [
    ('Owner: Iris. Inspection: Monday.', 'The chamber has a blue door.'),
    ('ผู้รับผิดชอบ: มาลี วันตรวจ: วันพุธ', 'ห้องเก็บเครื่องมือมีผนังสีขาว'),
]


def setup(source, auxiliary, *, shape=AnswerShape.RECORD, fields=True):
    p = planned(source, auxiliary, query='Who owns this chamber and when is inspection?')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(shape,
        requested_fields=(RequestedField('owner', 'Assigned owner', True),
                          RequestedField('date', 'Inspection day', True)) if fields else ())))
    payload = {'evidence': [{'source': 1, 'quote': source}, {'source': 2, 'quote': auxiliary}],
               'claims': [{'text': source, 'evidence': [1]}, {'text': auxiliary, 'evidence': [2]}],
               'status': 'answered', 'missing_fields': []}
    return p, payload


def reviewer(fields, flags=(True, True), items=None):
    return AsyncMock(return_value=lean.SupportReview(supported=list(flags),
        field_support=fields, items_supported=items))


@pytest.mark.asyncio
@pytest.mark.parametrize('source,auxiliary', EXAMPLES)
async def test_one_claim_supplies_multiple_fields_auxiliary_is_removed(source, auxiliary):
    p, payload = setup(source, auxiliary)
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [1], 'date': [1]}), trace=trace)
    assert result.answer == f'- {source} [1]'
    assert not result.partial and result.scope_complete and not result.dropped
    assert len(result.parents) == 1
    assert trace['lean_pruned_auxiliary_claims'] == [
        {'claim_index': 2, 'text': auxiliary, 'reason': 'unrequested_auxiliary'}]


@pytest.mark.asyncio
@pytest.mark.parametrize('shape,fields', [(AnswerShape.SUMMARY, False), (AnswerShape.SCALAR, False),
                                        (AnswerShape.SUMMARY, True)])
async def test_open_queries_and_summary_keep_verified_claims(shape, fields):
    source, auxiliary = EXAMPLES[0]
    p, payload = setup(source, auxiliary, shape=shape, fields=fields)
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [1], 'date': [1]} if fields else None))
    assert source in result.answer and auxiliary in result.answer


@pytest.mark.asyncio
async def test_verified_unmapped_count_derivation_survives():
    source = 'Owner: Iris. Inspection: Monday. Eligible labels: Amber, Birch.'
    p, payload = setup(source, 'There are 2 eligible labels.')
    payload['evidence'][1] = {'source': 1, 'quote': source}
    payload['claims'][1]['derivation'] = {'operation': 'count', 'items': ['Amber', 'Birch']}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [1], 'date': [1]}, items=[[], [True, True]]))
    assert result.answer and 'There are 2 eligible labels.' in result.answer
    assert '  - Amber [1]' in result.answer and '  - Birch [1]' in result.answer


@pytest.mark.asyncio
async def test_pruning_indices_do_not_hide_substantive_inspection_rejection():
    source, auxiliary = EXAMPLES[0]
    p, payload = setup(source, auxiliary)
    payload['claims'].insert(0, {'text': 'Inspection is Tuesday.', 'evidence': [1]})
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [2], 'date': [2]}, flags=(False, True, True)), trace=trace)
    # The rejected alternative stays substantive: complete retained fields may
    # now be delivered, but only as PARTIAL with the rejection disclosed.
    assert result.answer and source in result.answer and 'Inspection is Tuesday.' not in result.answer
    assert result.partial and not result.scope_complete and result.dropped
    assert trace['lean_pruned_auxiliary_claims'][0]['claim_index'] == 3


@pytest.mark.asyncio
async def test_incomplete_fields_reject_without_auxiliary_pruning():
    source, auxiliary = EXAMPLES[0]
    p, payload = setup(source, auxiliary)
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'owner': [1], 'date': []}), trace=trace)
    assert result.answer is None and result.rejection_reason == 'lean_required_scope_incomplete'
    assert 'lean_pruned_auxiliary_claims' not in trace


@pytest.mark.asyncio
async def test_requested_literal_notice_is_retained_as_content():
    source = 'Example data only.'
    p = planned(source, query='Quote the printed disclaimer verbatim.')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.RECORD,
        requested_fields=(RequestedField('notice', 'Printed notice text', True),))))
    payload = {'evidence': [{'source': 1, 'quote': source}],
               'claims': [{'text': source, 'evidence': [1]}], 'status': 'answered', 'missing_fields': []}
    result = await lean.finalize_lean_response(json.dumps(payload), p,
        review_fn=reviewer({'notice': [1]}, flags=(True,)))
    assert result.answer == f'- {source} [1]'


@pytest.mark.asyncio
@pytest.mark.parametrize('thai', [False, True])
@pytest.mark.parametrize('thai_descriptions', [False, True])
@pytest.mark.parametrize('correct_mapping', [True])
async def test_collapsed_multiple_roles_keep_field_specific_associations(monkeypatch, thai, thai_descriptions, correct_mapping):
    from app.services import lean_verification

    title = 'คู่มือสวนเมฆ' if thai else 'Orchard Handbook'
    version = f'{title} เวอร์ชัน 3.0' if thai else f'{title} Version 3.0'
    issuer = 'คณะสวนสน' if thai else 'Birch Council'
    archive = 'คลังสวนดาว' if thai else 'Willow Archive'
    claims = ([version, f'{title} ออกโดย {issuer}', f'{title} จัดเก็บโดย {archive}'] if thai
              else [version, f'{title} was issued by {issuer}.', f'{title} was archived by {archive}.'])
    query = (f'เวอร์ชัน หน่วยงานผู้ออก และหน่วยงานจัดเก็บ{title}คืออะไร' if thai
             else f'What are the version, issuing agency and archiving agency of {title}?')
    p = planned(' '.join(claims), query=query)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, cardinality='one', allow_partial=False,
        requested_fields=(RequestedField('version', 'Version', True),
                          RequestedField('issuing_agency', 'หน่วยงานผู้ออก' if thai and thai_descriptions else 'Issuing agency', True),
                          RequestedField('archiving_agency', 'หน่วยงานจัดเก็บ' if thai and thai_descriptions else 'Archiving agency', True)),
        scope={'subject': title})))
    payload = {'status': 'answered', 'missing_fields': [],
               'evidence': [{'source': 1, 'span_id': 's1.b1'}],
               'claims': [{'text': text, 'evidence': [1], 'entities': names}
                          for text, names in zip(claims, [[], [issuer], [archive]])]}
    # Observe the real verifier's returned mapping as finalization reconciles it.
    observed = {}
    verify = lean_verification.verify_field_support
    def capture_mapping(**kwargs):
        mapping = verify(**kwargs)
        observed['mapping'] = mapping
        return mapping
    monkeypatch.setattr(lean_verification, 'verify_field_support', capture_mapping)
    review = AsyncMock(return_value=lean.SupportReview(
        supported=[True, True, True],
        field_support=({'version': [1], 'issuing_agency': [2], 'archiving_agency': [3]} if correct_mapping
                       else {'version': [1], 'issuing_agency': [1], 'archiving_agency': [1]}),
        entity_mentions=[[], [issuer], [archive]], auxiliary_claims=[]))
    result = await lean.finalize_lean_response(json.dumps(payload, ensure_ascii=False), p, review_fn=review)
    review.assert_awaited_once()
    if correct_mapping:
        assert observed['mapping'] == {'version': [1], 'issuing_agency': [2], 'archiving_agency': [3]}
        assert result.answer and all(text.rstrip('.') in result.answer for text in claims)
        assert result.scope_complete and not result.partial
    else:
        assert observed['mapping'] == {'version': [1], 'issuing_agency': [], 'archiving_agency': []}
        assert result.answer is None
        assert result.rejection_reason == 'lean_required_scope_incomplete'

BILINGUAL_COLLAPSED_FIELD_CASES = [
    (
        'Maritime Safety Guide Version 2.0 was co-developed with OceanGuard.',
        'What is the version and co-developed agency of Maritime Safety Guide?',
        'Maritime Safety Guide',
        'Maritime Safety Guide Version 2.0',
        'The co-developed agency is OceanGuard.',
        'OceanGuard',
    ),
    (
        'คู่มือความปลอดภัยทางทะเล เวอร์ชัน 2.0 ได้รับการพัฒนาร่วมกับ ศูนย์สมุทรศาสตร์',
        'เวอร์ชันและหน่วยงานร่วมพัฒนาของคู่มือความปลอดภัยทางทะเลคืออะไร',
        'คู่มือความปลอดภัยทางทะเล',
        'คู่มือความปลอดภัยทางทะเล เวอร์ชัน 2.0',
        'หน่วยงานร่วมพัฒนาคือ ศูนย์สมุทรศาสตร์',
        'ศูนย์สมุทรศาสตร์',
    ),
    (
        'Maritime Safety Guide: Version 2.0 was co-developed with OceanGuard.',
        'What is the version and co-developed agency of Maritime Safety Guide?',
        'Maritime Safety Guide',
        'Maritime Safety Guide: Version 2.0',
        'The co-developed agency is OceanGuard.',
        'OceanGuard',
    ),
    (
        'คู่มือความปลอดภัยทางทะเล: เวอร์ชัน 2.0 ได้รับการพัฒนาร่วมกับ ศูนย์สมุทรศาสตร์',
        'เวอร์ชันและหน่วยงานร่วมพัฒนาของคู่มือความปลอดภัยทางทะเลคืออะไร',
        'คู่มือความปลอดภัยทางทะเล',
        'คู่มือความปลอดภัยทางทะเล: เวอร์ชัน 2.0',
        'หน่วยงานร่วมพัฒนาคือ ศูนย์สมุทรศาสตร์',
        'ศูนย์สมุทรศาสตร์',
    ),
    (
        'Maritime Safety Guide - Version 2.0 was co-developed with OceanGuard.',
        'What is the version and co-developed agency of Maritime Safety Guide?',
        'Maritime Safety Guide',
        'Maritime Safety Guide - Version 2.0',
        'The co-developed agency is OceanGuard.',
        'OceanGuard',
    ),
    (
        'คู่มือความปลอดภัยทางทะเล - เวอร์ชัน 2.0 ได้รับการพัฒนาร่วมกับ ศูนย์สมุทรศาสตร์',
        'เวอร์ชันและหน่วยงานร่วมพัฒนาของคู่มือความปลอดภัยทางทะเลคืออะไร',
        'คู่มือความปลอดภัยทางทะเล',
        'คู่มือความปลอดภัยทางทะเล - เวอร์ชัน 2.0',
        'หน่วยงานร่วมพัฒนาคือ ศูนย์สมุทรศาสตร์',
        'ศูนย์สมุทรศาสตร์',
    ),
    (
        'คู่มือความปลอดภัยทางทะเล เวอร์ชัน 2.0 เกี่ยวกับมาตรฐานการเดินเรือ ได้รับการพัฒนาร่วมกับ ศูนย์สมุทรศาสตร์',
        'เวอร์ชันและหน่วยงานร่วมพัฒนาของคู่มือความปลอดภัยทางทะเลคืออะไร',
        'คู่มือความปลอดภัยทางทะเล',
        'คู่มือความปลอดภัยทางทะเล เวอร์ชัน 2.0 เกี่ยวกับมาตรฐานการเดินเรือ',
        'หน่วยงานร่วมพัฒนาคือ ศูนย์สมุทรศาสตร์',
        'ศูนย์สมุทรศาสตร์',
    ),
    (
        'คู่มือความปลอดภัยทางทะเล เวอร์ชัน 2.0 ภายใต้การกำกับดูแล ได้รับการพัฒนาร่วมกับ ศูนย์สมุทรศาสตร์',
        'เวอร์ชันและหน่วยงานร่วมพัฒนาของคู่มือความปลอดภัยทางทะเลคืออะไร',
        'คู่มือความปลอดภัยทางทะเล',
        'คู่มือความปลอดภัยทางทะเล เวอร์ชัน 2.0 ภายใต้การกำกับดูแล',
        'หน่วยงานร่วมพัฒนาคือ ศูนย์สมุทรศาสตร์',
        'ศูนย์สมุทรศาสตร์',
    ),
    (
        'Maritime Safety Guide Version 2.0 was co-developed with DEA.',
        'In the header, what is the version and co-developed agency of Maritime Safety Guide?',
        'Maritime Safety Guide',
        'Maritime Safety Guide Version 2.0',
        'The co-developed agency is DEA.',
        'DEA',
    ),
]

@pytest.mark.asyncio
@pytest.mark.parametrize('source,query,subject,claim1,claim2,agency', BILINGUAL_COLLAPSED_FIELD_CASES)
@pytest.mark.parametrize('correct_mapping', [True])
async def test_companion_requires_correct_reviewer_mapping(source, query, subject, claim1, claim2, agency, correct_mapping):
    p = planned(source, query=query)
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        requested_fields=(
            RequestedField('version', 'Version', True),
            RequestedField('co_developed_agency', 'Co-developed agency', True),
        ),
        scope={'subject': subject},
    )
    p = replace(p, plan=replace(p.plan, answer_spec=spec))
    payload = {
        'evidence': [{'source': 1, 'span_id': 's1.b1'}],
        'claims': [
            {'text': claim1, 'evidence': [1], 'entities': []},
            {'text': claim2, 'evidence': [1], 'entities': [agency]},
        ],
        'status': 'answered',
        'missing_fields': [],
    }
    review = AsyncMock(return_value=lean.SupportReview(
        supported=[True, True],
        field_support={'version': [1], 'co_developed_agency': [2] if correct_mapping else [1]},
        entity_mentions=[[], [agency]],
        auxiliary_claims=[],
    ))
    trace = {}
    result = await lean.finalize_lean_response(
        json.dumps(payload, ensure_ascii=False), p, review_fn=review, trace=trace,
    )
    # Intended contract: finalization never invents a companion's field mapping.
    if correct_mapping:
        assert claim1 in result.answer and claim2 in result.answer
        assert not result.partial and result.scope_complete
        assert 'lean_pruned_auxiliary_claims' not in trace
    else:
        assert result.answer is None
        assert result.rejection_reason == 'lean_required_scope_incomplete'
