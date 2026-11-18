"""UNIT_ID_CITATION: workshop and Thai nursery, no evaluation-derived text."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport

EXAMPLES = [
    ('Workshop supervisor Nora permits 7 visitors except during maintenance.',
     'Nora permits 7 visitors except during maintenance.', ['Nora']),
    ('ผู้ดูแลแปลงสมุนไพรชื่อมาลี อนุญาตให้เข้าชม ๗ คน ยกเว้นขณะซ่อมบำรุง',
     'มาลีอนุญาตให้เข้าชม 7 คน ยกเว้นขณะซ่อมบำรุง', ['มาลี']),
]

def unit_draft(text, entities, *, source=1, address='s1.b1', status='answered'):
    return json.dumps({'evidence':[{'source':source,'span_id':address}],
        'claims':[{'text':text,'evidence':[1],'entities':entities}],
        'status':status,'missing_fields':[]},ensure_ascii=False)

def unit_review(*supported, entities_complete=None, complete=True):
    payload={"absence_claims": [], 'supported':list(supported),'query_satisfied':True,'scope_complete':complete,
        'entities_complete':list(supported) if entities_complete is None else entities_complete}
    return AsyncMock(return_value=SimpleNamespace(**payload,model_dump=lambda:payload))

@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,entities',EXAMPLES)
async def test_unit_ids_need_no_model_quote_and_server_materializes_exact_unit(source,claim,entities):
    review=unit_review(True)
    result=await lean.finalize_lean_response(unit_draft(claim,entities),planned(source),review_fn=review)
    assert result.answer and claim in result.answer
    evidence=review.await_args.args[1].evidence
    assert [(q.source,q.span_id,q.quote) for q in evidence]==[(1,'s1.b1',source)]

@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,entities',EXAMPLES)
async def test_one_character_entity_change_and_wrong_numbers_refuse_before_review(source,claim,entities):
    changed_name=entities[0][:-1]+('า' if entities[0]=='มาลี' else 'e')
    for wrong,mentions in [(claim.replace('7','9'),entities),
        (claim.replace(entities[0],changed_name),[changed_name])]:
        review=unit_review(True)
        result=await lean.finalize_lean_response(unit_draft(wrong,mentions),planned(source),review_fn=review)
        assert result.answer is None
        assert result.rejection_reason in {'lean_unsupported_number','lean_unsupported_entity'}
        review.assert_not_awaited()

@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,entities',EXAMPLES)
async def test_missing_entity_inventory_requires_negative_coverage_review(source,claim,entities):
    review=unit_review(True,entities_complete=[False])
    result=await lean.finalize_lean_response(unit_draft(claim,[]),planned(source),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_claim_unsupported'

@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,entities',EXAMPLES)
async def test_unit_citation_refuses_without_semantic_review_or_entity_coverage(monkeypatch,source,claim,entities):
    review=AsyncMock(return_value=lean.SupportReview(supported=[True],query_satisfied=True,scope_complete=True))
    result=await lean.finalize_lean_response(unit_draft(claim,entities),planned(source),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_review_malformed_response'
    monkeypatch.setattr(lean,'get_settings',lambda:SimpleNamespace(rag_lean_max_claims=20,rag_lean_semantic_review=False))
    result=await lean.finalize_lean_response(unit_draft(claim,entities),planned(source),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_unit_review_required'

@pytest.mark.asyncio
@pytest.mark.parametrize('mutation',['identifier','wrong_parent','unknown_id','mixed_protocol','cross_role','negation','exception','strict_scope'])
async def test_unit_controls_keep_boundaries_and_full_meaning(mutation):
    source='Workshop supervisor Nora must not open WK-42 except during inspection.'
    claim=source; entities=['Nora']; raw=None; p=planned(source); review=unit_review(True)
    if mutation=='identifier':claim=claim.replace('WK-42','WK-43')
    elif mutation=='wrong_parent':raw=unit_draft(claim,entities,source=1,address='s2.b1');p=planned('Unrelated inventory.',source)
    elif mutation=='unknown_id':raw=unit_draft(claim,entities,address='s1.b99')
    elif mutation=='mixed_protocol':
        payload=json.loads(unit_draft(claim,entities));payload['evidence'][0]['quote']='Invented evidence.';raw=json.dumps(payload)
    elif mutation=='cross_role':
        p=planned('Preparer: Nora\n\nApprover: Mina')
        p=replace(p,plan=replace(p.plan,answer_spec=AnswerSpecification(AnswerShape.SCALAR,scope={'role':'approver'})))
        claim='Nora is the approver.'
    elif mutation=='negation':claim=claim.replace('must not','must');review=unit_review(False)
    elif mutation=='exception':claim=claim.split(' except')[0]+'.';review=unit_review(False)
    elif mutation=='strict_scope':
        p=replace(p,plan=replace(p.plan,answer_spec=AnswerSpecification(AnswerShape.RECORDS,cardinality='all')))
        review=unit_review(True,complete=False)
    result=await lean.finalize_lean_response(raw or unit_draft(claim,entities),p,review_fn=review)
    assert result.answer is None and result.rejection_reason

@pytest.mark.asyncio
async def test_generation_exposes_units_and_never_requires_transcribed_quotes(monkeypatch):
    source,claim,entities=EXAMPLES[0];p=planned(source+'\n\nWorkshop opening time is noon.')
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':unit_draft(claim,entities)}}])
    raw=await lean.generate_lean_response(p)
    assert raw
    request=json.loads(calls[0]['messages'][1]['content'])
    assert request['sources'][0]['units'][0]=={'span_id':'s1.b1','text':source}
    assert 'text' not in request['sources'][0]
    schema=calls[0]['format']['$defs']['LeanQuote']
    assert 'quote' not in schema['properties'] and 'span_id' in schema['required']
    assert schema['properties']['span_id']['enum']==['s1.b1','s1.b2']
    assert 'quote' not in json.loads(raw)['evidence'][0]

@pytest.mark.asyncio
async def test_unknown_unit_uses_only_existing_bounded_address_retry(monkeypatch):
    source,claim,entities=EXAMPLES[0];p=planned(source)
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':unit_draft(claim,entities,address='s1.b99')}},
        {'message':{'content':unit_draft(claim,entities)}}])
    trace={};raw=await lean.generate_lean_response(p,trace=trace)
    assert raw and len(calls)==2 and trace['lean_retry']['attempts']==1 and trace['lean_retry']['recovered']

@pytest.mark.asyncio
async def test_direct_quote_requires_literal_output_even_when_address_is_valid():
    source='Nora must wear gloves.'
    result=await lean.finalize_lean_response(unit_draft('Nora needs gloves.',['Nora']),
        planned(source,query='Quote the safety rule verbatim.'),review_fn=unit_review(True))
    assert result.answer is None and result.rejection_reason=='lean_nonverbatim_quotation'

@pytest.mark.asyncio
async def test_not_found_sanitization_retains_no_unit_facts():
    raw=unit_draft('Nora permits 7 visitors.',['Nora'],status='not_found')
    result=await lean.finalize_lean_response(raw,planned(EXAMPLES[0][0]),review_fn=unit_review(True))
    assert result.refused and result.answer is None

@pytest.mark.asyncio
async def test_real_review_schema_requests_coverage_and_keeps_private_unit_mapping(monkeypatch):
    source,claim,entities=EXAMPLES[0];p=planned(source)
    verdict={"absence_claims": [], 'supported':[True],'entity_mentions':[['Nora']],'query_satisfied':True,'scope_complete':True}
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':json.dumps(verdict)}}])
    result=await lean.finalize_lean_response(unit_draft(claim,entities),p)
    assert result.answer
    schema=calls[0]['format']
    assert 'entity_mentions' in schema['required']
    assert schema['properties']['entity_mentions']['minItems']==1
    assert 'entities_complete' not in schema['properties']
    content=json.loads(calls[0]['messages'][1]['content'])
    assert content['draft']['claims'][0]['entities']==['Nora']
    assert content['draft']['evidence'][0]['quote']==source

@pytest.mark.asyncio
async def test_unit_number_in_uncited_parent_cannot_be_borrowed_from_question():
    source='Nora has 7 permits.\n\nThe archive retained 9 permits.'
    review=unit_review(True)
    result=await lean.finalize_lean_response(unit_draft('Nora has 9 permits.',['Nora']),
        planned(source,query='Does Nora have 9 permits?'),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_unsupported_number'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('Iris has 4 keys.\n\nThe depot stored 8 keys.', 'Iris has 8 keys.'),
    ('Owen has 5 crates.\n\nThe warehouse listed 12 crates.', 'Owen has 12 crates.'),
])
async def test_unrelated_sibling_number_cannot_support_claim(source, claim):
    review = unit_review(True)
    trace = {}
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source),
                                               review_fn=review, trace=trace)
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_number'
    assert not trace.get('lean_sibling_heading_links')
    review.assert_not_awaited()

@pytest.mark.asyncio
async def test_entity_in_parent_text_or_prefix_variation_accepted():
    source = 'Workshop supervisor Nora permits 7 visitors except during maintenance.'
    review = unit_review(True)
    # Prefix variation: "Supervisor Nora" or "Dr. Nora"
    result = await lean.finalize_lean_response(
        unit_draft('Supervisor Nora permits 7 visitors except during maintenance.', ['Supervisor Nora']),
        planned(source), review_fn=review,
    )
    assert result.answer is not None

@pytest.mark.asyncio
async def test_thai_entity_prefix_variation_accepted():
    source = 'ผู้ดูแลแปลงสมุนไพรชื่อมาลี อนุญาตให้เข้าชม ๗ คน ยกเว้นขณะซ่อมบำรุง'
    review = unit_review(True)
    # Thai prefix variation: "คุณมาลี"
    result = await lean.finalize_lean_response(
        unit_draft('คุณมาลีอนุญาตให้เข้าชม 7 คน ยกเว้นขณะซ่อมบำรุง', ['คุณมาลี']),
        planned(source), review_fn=review,
    )
    assert result.answer is not None

@pytest.mark.asyncio
async def test_entity_in_uncited_parent_chunk_accepted():
    # Source has parent with Nora, but unit cited is block 2
    source = 'Research facility supervisor Nora.\n\nThe team permits 7 visitors except during maintenance.'
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('Nora permits 7 visitors except during maintenance.', ['Nora'], address='s1.b2'),
        planned(source), review_fn=review,
    )
    assert result.answer is not None

@pytest.mark.asyncio
async def test_extraneous_inventory_entity_not_in_claim_does_not_reject():
    source = 'Workshop supervisor Nora permits 7 visitors except during maintenance.'
    review = unit_review(True)
    # Model added "Facility" to entities, but claim text only mentions Nora
    result = await lean.finalize_lean_response(
        unit_draft('Nora permits 7 visitors except during maintenance.', ['Nora', 'Facility']),
        planned(source), review_fn=review,
    )
    assert result.answer is not None


@pytest.mark.asyncio
async def test_hallucinated_compound_entity_from_disparate_spans_refuses_before_review():
    source = 'Workshop supervisor Nora permits 7 visitors except during maintenance.\n\nAuditor Charlie Brown inspected the room.'
    review = unit_review(True)
    # Nora and Brown appear in separate blocks; Nora Brown is a hallucinated compound entity
    result = await lean.finalize_lean_response(
        unit_draft('Nora Brown permits 7 visitors except during maintenance.', ['Nora Brown']),
        planned(source), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_substring_entity_inside_word_refuses_before_review():
    source = 'Workshop supervisor Nora permits 7 visitors except during maintenance.'
    review = unit_review(True)
    # "No" is a substring of "Nora", but not an independent entity mention
    result = await lean.finalize_lean_response(
        unit_draft('No permits 7 visitors except during maintenance.', ['No']),
        planned(source), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_entity_punctuation_and_acronym_variation_accepted():
    source = 'The facility provides Wi-Fi and 5 grants under NT-Scholarship.'
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('The facility provides WiFi and 5 grants under NT Scholarship.', ['WiFi', 'NT Scholarship']),
        planned(source), review_fn=review,
    )
    assert result.answer is not None


@pytest.mark.asyncio
async def test_trick_question_with_false_entity_in_planned_question_refused():
    source = 'Workshop supervisor Nora permits 7 visitors except during maintenance.'
    review = unit_review(True)
    p = planned(source, query='Did Charlie supervise the workshop?')
    result = await lean.finalize_lean_response(
        unit_draft('Charlie permits 7 visitors except during maintenance.', ['Charlie']),
        p, review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_entity_from_uncited_parent_chunk_refused():
    parent1 = 'Facility director Charlie issued guidelines.'
    parent2 = 'Workshop supervisor Nora permits 7 visitors except during maintenance.'
    review = unit_review(True)
    p = planned(parent1, parent2)
    result = await lean.finalize_lean_response(
        unit_draft('Charlie permits 7 visitors except during maintenance.', ['Charlie'], source=2, address='s2.b1'),
        p, review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_mixed_script_entity_spacing_normalization_accepted():
    source = 'โรงพยาบาลเปิดให้บริการฉีดวัคซีนPfizer สำหรับบุคคลทั่วไป ๗ โดส'
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('โรงพยาบาลให้บริการวัคซีน Pfizer จำนวน 7 โดส', ['วัคซีน Pfizer']),
        planned(source), review_fn=review,
    )
    assert result.answer is not None


@pytest.mark.asyncio
async def test_short_thai_substring_collision_refused():
    source = 'กระบวนการดำเนินงานมีความเหมาะสมและผ่านเกณฑ์ ๑ โครงการ'
    review = unit_review(True)
    for bad_entity in ['สม', 'คุณสม']:
        result = await lean.finalize_lean_response(
            unit_draft(f'{bad_entity}ผ่านเกณฑ์ 1 โครงการ', [bad_entity]),
            planned(source), review_fn=review,
        )
        assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
        review.assert_not_awaited()

    # Pre-fixed short entities inside compound words
    source_qual = 'คุณสมบัติของผู้สมัครประกอบด้วย ๑ ข้อ'
    res_qual = await lean.finalize_lean_response(
        unit_draft('คุณสมประกอบด้วย 1 ข้อ', ['คุณสม']),
        planned(source_qual), review_fn=review,
    )
    assert res_qual.answer is None and res_qual.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()

    source_pm = 'นายกรัฐมนตรีแถลงผลการดำเนินงาน ๑ โครงการ'
    res_pm = await lean.finalize_lean_response(
        unit_draft('นายกรแถลงผลการดำเนินงาน 1 โครงการ', ['นายกร']),
        planned(source_pm), review_fn=review,
    )
    assert res_pm.answer is None and res_pm.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


def test_is_entity_in_text_mixed_script_and_short_thai_guards():
    from app.services.lean_verification import _is_entity_in_text
    assert _is_entity_in_text('วัคซีน Pfizer', 'ฉีดวัคซีนPfizer') is True
    assert _is_entity_in_text('แอป Shopee', 'เปิดแอปShopee') is True
    assert _is_entity_in_text('สม', 'กระบวนการทำงานมีความเหมาะสม') is False
    assert _is_entity_in_text('คุณสม', 'กระบวนการทำงานมีความเหมาะสม') is False
    assert _is_entity_in_text('นายกร', 'กรุงเทพมหานคร') is False
    assert _is_entity_in_text('สม', 'ผู้ดูแลชื่อ สม ได้รับการแต่งตั้ง') is True
    assert _is_entity_in_text('คุณสม', 'คุณสมบัติของผู้สมัคร') is False
    assert _is_entity_in_text('นายกร', 'นายกรัฐมนตรีแถลงข่าว') is False
    assert _is_entity_in_text('คุณสม', 'คุณสม ได้รับเลือก') is True
    assert _is_entity_in_text('นายกร', 'นายกร ได้รับเลือก') is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'source,claim',
    [
        (
            'Workshop agar plate count must remain below < 1.0 x 103 CFU/g after incubation.',
            'Workshop agar plate count must remain below 1.0 x 10^3 CFU/g after incubation.',
        ),
        (
            'ค่าการนำไฟฟ้าของสารละลายมาตรฐานอยู่ที่ 2.5 x 10-4 S/cm ตามประกาศห้องปฏิบัติการ',
            'ค่าการนำไฟฟ้าของสารละลายมาตรฐานอยู่ที่ 2.5 x 10^-4 S/cm',
        ),
    ],
)
async def test_scientific_notation_flattened_exponent_is_grounded(source, claim):
    """Careted scientific notation in a claim is grounded against PDF-flattened 10E exponents."""
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft(claim, []),
        planned(source),
        review_fn=review,
    )
    assert result.answer is not None and claim in result.answer
    assert result.rejection_reason is None
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_scientific_notation_mismatched_exponent_still_rejected():
    """Flattened 103 must never authorize a fabricated exponent like 10^5."""
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('Workshop agar plate count must remain below 1.0 x 10^5 CFU/g.', []),
        planned('Workshop agar plate count must remain below < 1.0 x 103 CFU/g.'),
        review_fn=review,
    )
    assert result.answer is None
    assert result.rejection_reason == 'lean_unsupported_number'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'parent_text,query,claim,entity',
    [
        (
            'Central Seed Depot Storage Rules\n\nDepot Building: maximum load is 12 pallets.',
            'What is the maximum load of the Central Depot Building?',
            'Central Depot Building has a maximum load of 12 pallets.',
            'Central Depot Building',
        ),
        (
            'หลักเกณฑ์คลังวัสดุกลาง\n\nอาคารคลังเก็บเมล็ดพันธุ์: รองรับน้ำหนักได้สูงสุด 12 ตัน',
            'อาคารคลังวัสดุกลางรองรับน้ำหนักได้สูงสุดเท่าใด?',
            'อาคารคลังวัสดุกลางรองรับน้ำหนักได้สูงสุด 12 ตัน',
            'อาคารคลังวัสดุกลาง',
        ),
    ],
)
async def test_split_query_echoed_compound_noun_supported_across_quote_and_parent(
    parent_text, query, claim, entity,
):
    """Query-echoed compound phrases whose constituent terms span row quote + parent header pass."""
    p = planned(parent_text, query=query)
    raw = json.dumps({
        'status': 'answered',
        'missing_fields': [],
        'claims': [{'text': claim, 'spans': ['s1.b2'], 'entities': [entity]}],
    }, ensure_ascii=False)
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer is not None and claim in result.answer
    assert result.rejection_reason is None
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_entity_audit_accepts_thai_common_noun_with_ocr_tone_mark_omission(monkeypatch):
    """Post-review audit accepts a reviewer-extracted Thai noun missing a tone mark/space in OCR."""
    import httpx

    source = 'การตรวจสอบข้อมูลชีวมิติต้องบันทึกผลภายใน 24 ชั่วโมง โดยขอมูลชีวมิติของผู้ปฏิบัติงานจะถูกเข้ารหัส'
    claim = 'ระบบบันทึกข้อมูลชีวมิติของผู้ปฏิบัติงานภายใน 24 ชั่วโมง'
    p = planned(source, query='ระบบบันทึกผลภายในกี่ชั่วโมง?')
    raw = unit_draft(claim, [])
    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={'message': {'content': json.dumps({
        "absence_claims": [],
        'supported': [True],
        'entities_complete': [True],
        'entity_mentions': [['ข้อมูลชีวมิติ']],
        'auxiliary_claims': [],
        'auxiliary_drops': [],
    }, ensure_ascii=False)}}))
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    trace: dict = {}
    result = await lean.finalize_lean_response(raw, p, trace=trace)
    assert result.answer is not None and claim in result.answer
    assert trace['lean_entity_audit'][0]['unsupported'] == []


@pytest.mark.asyncio
async def test_entity_audit_accepts_gapped_thai_compound_noun_with_layout_noise(monkeypatch):
    """Post-review audit accepts a reviewer-extracted compound noun split by OCR layout noise."""
    import httpx

    # Parent header + table cell have layout/column noise inserted between compound morphemes
    source = 'ตารางอัตราสิ้นเปลือง [Col 1] น้ำมัน | เกรด B | ดีเซล ใช้ไม่เกิน 18 ลิตรต่อชั่วโมง'
    claim = 'อัตราสิ้นเปลืองน้ำมันดีเซลไม่เกิน 18 ลิตรต่อชั่วโมง'
    p = planned(source, query='อัตราสิ้นเปลืองสูงสุดกี่ลิตรต่อชั่วโมง?')
    raw = unit_draft(claim, [])
    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={'message': {'content': json.dumps({
        "absence_claims": [],
        'supported': [True],
        'entities_complete': [True],
        'entity_mentions': [['น้ำมันดีเซล']],
        'auxiliary_claims': [],
        'auxiliary_drops': [],
    }, ensure_ascii=False)}}))
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=transport, **kwargs))
    trace: dict = {}
    result = await lean.finalize_lean_response(raw, p, trace=trace)
    assert result.answer is not None and claim in result.answer
    assert trace['lean_entity_audit'][0]['unsupported'] == []


@pytest.mark.asyncio
async def test_single_newmm_token_query_echoed_thai_compound_supported_across_row_and_parent(monkeypatch):
    """Unspaced single-newmm-token Thai compound echoed from query resolves across row + parent."""
    import httpx
    from app.utils.text_normalization import semantic_terms

    assert semantic_terms('พิพิธภัณฑ์สัตว์น้ำ') == ('พิพิธภัณฑ์สัตว์น้ำ',)
    source = (
        'ระเบียบการเข้าชมพิพิธภัณฑ์ประจำจังหวัด (ฉบับปรับปรุงใหม่ สำหรับงานตรวจนับประจำปีและบันทึกบัญชีวัสดุ)\n\n'
        'หมายเหตุทั่วไปสำหรับผู้ติดต่อประสานงานและเจ้าหน้าที่ประจำจุดลงทะเบียนด้านหน้าอาคารหลัก\n\n'
        'โซนจัดแสดงสัตว์น้ำ เปิดให้เข้าชมตั้งแต่เวลา 09.00 น.'
    )
    claim = 'พิพิธภัณฑ์สัตว์น้ำเปิดให้เข้าชมตั้งแต่เวลา 09.00 น.'
    raw = json.dumps({
        'status': 'answered',
        'missing_fields': [],
        'claims': [{'text': claim, 'spans': ['s1.b3'], 'entities': ['พิพิธภัณฑ์สัตว์น้ำ']}],
    }, ensure_ascii=False)

    captured_requests: list[tuple[str, dict]] = []
    real_async_client = httpx.AsyncClient

    def handler(req: httpx.Request) -> httpx.Response:
        body_json = json.loads(req.content.decode('utf-8'))
        captured_requests.append((req.method, body_json))
        return httpx.Response(200, json={'message': {'content': json.dumps({
            "absence_claims": [],
            'supported': [True],
            'entities_complete': [True],
            'entity_mentions': [['พิพิธภัณฑ์สัตว์น้ำ']],
            'auxiliary_claims': [],
            'auxiliary_drops': [],
        }, ensure_ascii=False)}})

    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs))

    p = planned(source, query='พิพิธภัณฑ์สัตว์น้ำเปิดให้เข้าชมเวลาใด?')
    trace: dict = {}
    result = await lean.finalize_lean_response(raw, p, trace=trace)
    assert result.answer is not None and claim in result.answer
    assert result.rejection_reason is None
    assert len(captured_requests) == 1
    method, req_body = captured_requests[0]
    assert method == 'POST'
    assert isinstance(req_body.get('format'), dict) and req_body['format'].get('type') == 'object'
    assert req_body['options']['temperature'] == 0.0
    assert 'พิพิธภัณฑ์สัตว์น้ำ' in trace['lean_entity_audit'][0].get('question_echo_mentions', [])
    assert trace['lean_entity_audit'][0]['unsupported'] == []

    # Negative control: when the compound is NOT echoed from the query, it remains ungrounded.
    p_non_echo = planned(source, query='เวลาเปิดให้เข้าชมคือเวลาใด?')
    captured_requests.clear()
    neg_result = await lean.finalize_lean_response(raw, p_non_echo)
    assert neg_result.answer is None
    assert neg_result.rejection_reason == 'lean_unsupported_entity'
    assert captured_requests == []


@pytest.mark.asyncio
async def test_single_newmm_token_query_echoed_thai_compound_supported_across_same_doc_chunks(monkeypatch):
    """Single-token query-echoed Thai compound resolves when head noun is in cited row and modifier in same-doc chunk."""
    from dataclasses import replace
    import httpx
    from app.utils.text_normalization import semantic_terms

    assert semantic_terms('พิพิธภัณฑ์สัตว์น้ำ') == ('พิพิธภัณฑ์สัตว์น้ำ',)
    chunk_header = 'ระเบียบการเข้าชมพิพิธภัณฑ์ประจำจังหวัด (ฉบับปรับปรุงสำหรับตรวจนับวัสดุ)'
    chunk_row = '[Table row p1.t1.r1]\nโซนจัดแสดงสัตว์น้ำ | เปิดให้เข้าชมตั้งแต่เวลา 09.00 น.\n[/Table row p1.t1.r1]'
    claim = 'พิพิธภัณฑ์สัตว์น้ำเปิดให้เข้าชมตั้งแต่เวลา 09.00 น.'
    raw = json.dumps({
        'status': 'answered',
        'missing_fields': [],
        'claims': [{'text': claim, 'spans': ['s2.b1'], 'entities': ['พิพิธภัณฑ์สัตว์น้ำ']}],
    }, ensure_ascii=False)

    captured_requests: list[tuple[str, dict]] = []
    real_async_client = httpx.AsyncClient

    def handler(req: httpx.Request) -> httpx.Response:
        body_json = json.loads(req.content.decode('utf-8'))
        captured_requests.append((req.method, body_json))
        return httpx.Response(200, json={'message': {'content': json.dumps({
            "absence_claims": [],
            'supported': [True],
            'entities_complete': [True],
            'entity_mentions': [['พิพิธภัณฑ์สัตว์น้ำ']],
            'auxiliary_claims': [],
            'auxiliary_drops': [],
        }, ensure_ascii=False)}})

    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs))

    p_same_doc = planned(chunk_header, chunk_row, query='พิพิธภัณฑ์สัตว์น้ำเปิดให้เข้าชมเวลาใด?')
    shared_parents = [replace(pc, document_id='aquarium_doc', chunk_index=i) for i, pc in enumerate(p_same_doc.rag_result.parent_chunks)]
    p_same_doc = replace(p_same_doc, rag_result=replace(p_same_doc.rag_result, parent_chunks=shared_parents))
    trace: dict = {}
    result = await lean.finalize_lean_response(raw, p_same_doc, trace=trace)
    assert result.answer is not None and claim in result.answer
    assert result.rejection_reason is None
    assert len(captured_requests) == 1
    assert captured_requests[0][0] == 'POST'
    assert captured_requests[0][1]['options']['temperature'] == 0.0
    assert 'พิพิธภัณฑ์สัตว์น้ำ' in trace['lean_entity_audit'][0].get('question_echo_mentions', [])
    assert trace['lean_entity_audit'][0]['unsupported'] == []

    # Cross-document negative control: different document_id must NOT cross-pollinate compound parts.
    diff_parents = [
        replace(shared_parents[0], document_id='other_doc'),
        replace(shared_parents[1], document_id='aquarium_doc'),
    ]
    p_diff_doc = replace(p_same_doc, rag_result=replace(p_same_doc.rag_result, parent_chunks=diff_parents))
    captured_requests.clear()
    neg_result = await lean.finalize_lean_response(raw, p_diff_doc)
    assert neg_result.answer is None
    assert neg_result.rejection_reason == 'lean_unsupported_entity'
    assert captured_requests == []





