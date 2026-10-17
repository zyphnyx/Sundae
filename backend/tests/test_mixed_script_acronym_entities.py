"""MIXED_SCRIPT_ACRONYM_OCR_AND_CLASSIFIER_ENTITY_DROP: independent synthetic acronyms."""
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.lean_verification import is_entity_supported_by_quotes, normalize_acronym_ocr_glyphs
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft


@pytest.mark.parametrize('raw,expected', [('รXTร', 'SXTs'), ('รQZร', 'SQZs'),
    ('รXT', 'SXT'), ('SXTร', 'SXTs'), ('รQZs', 'SQZs')])
def test_bounded_acronym_glyph_recovery(raw, expected):
    assert normalize_acronym_ocr_glyphs('Device: ' + raw + '.') == 'Device: ' + expected + '.'


@pytest.mark.parametrize('text', ['โรงงานรอเปิด', 'รabcร', 'รAbร', 'รAร', 'xรXTร',
    'รXTรx', 'prefix_รXTร', 'รXTร12', 'รXTร์', 'รXTรถ'])
def test_no_ordinary_word_or_identifier_rewrite(text):
    assert normalize_acronym_ocr_glyphs(text) == text


@pytest.mark.parametrize('head,classifier,clean,ocr', [
    ('ลูกค้า', 'กลุ่ม', 'SXTs', 'รXTร'), ('สมาชิก', 'ฝ่าย', 'SQZs', 'รQZร')])
@pytest.mark.asyncio
async def test_claim_and_modern_review_use_only_cited_classifier_and_acronym_support(head, classifier, clean, ocr):
    entity = head + classifier + clean
    source = head + ' ' + ocr + ' ได้รับบริการตามรอบปกติ\n\n' + classifier + ' ' + clean + ' ใช้รอบปกติ'
    claim = entity + ' ได้รับบริการตามรอบปกติ'
    raw = json.dumps({'claims': [{'text': claim, 'entities': [entity], 'spans': ['s1.b1', 's1.b2']}],
        'status': 'answered', 'missing_fields': []}, ensure_ascii=False)
    review = AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[entity]]))
    result = await lean.finalize_lean_response(raw, planned(source), review_fn=review)
    assert result.answer and claim in result.answer
    review.assert_awaited_once()
    # Classifier removal is a presentation variant; head+target must be proved.
    assert is_entity_supported_by_quotes(entity, [head + ' ' + ocr])
    assert not is_entity_supported_by_quotes(entity, [classifier + ' ' + clean])


@pytest.mark.parametrize('entity,quotes', [
    ('ลูกค้ากลุ่มSXTs', ['ลูกค้า รQZร']),
    ('สมาชิกฝ่ายSQZs', ['ผู้จัดการ รQZร']),
    ('ลูกค้ากลุ่มSXTs', ['ลูกค้า', 'กลุ่ม รXTร']),
    ('สมาชิกฝ่ายSQZs', ['สมาชิก', 'ฝ่าย รQZร'])])
def test_entity_name_and_role_cannot_be_invented_or_bag_joined(entity, quotes):
    assert not is_entity_supported_by_quotes(entity, quotes)


@pytest.mark.asyncio
@pytest.mark.parametrize('uncited', ['parent', 'unit', 'question'])
@pytest.mark.parametrize('entity,proof', [('ลูกค้ากลุ่มSXTs', 'ลูกค้า รXTร'),
                                        ('สมาชิกฝ่ายSQZs', 'สมาชิก รQZร')])
async def test_new_variants_cannot_borrow_uncited_proof(uncited, entity, proof):
    source = 'The depot opens at noon.'
    sources = [source, proof] if uncited == 'parent' else [source + '\n\n' + proof] if uncited == 'unit' else [source]
    query = entity + ' เปิดเมื่อไร' if uncited == 'question' else 'What is recorded?'
    review = AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[entity]]))
    result = await lean.finalize_lean_response(unit_draft(entity + ' ได้รับบริการ', [entity]),
                                              planned(*sources, query=query), review_fn=review)
    assert not result.answer and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('entity,proof', [('ลูกค้ากลุ่มSXTs', 'ลูกค้า รXTร'),
                                        ('สมาชิกฝ่ายSQZs', 'สมาชิก รQZร')])
async def test_surface_match_cannot_override_negative_semantic_verdict(entity, proof):
    review = AsyncMock(return_value=lean.SupportReview(supported=[False], entity_mentions=[[entity]]))
    result = await lean.finalize_lean_response(unit_draft(entity + ' เป็นผู้อนุมัติ', [entity]),
        planned(proof + ' เป็นผู้เสนอเรื่อง'), review_fn=review)
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'
    review.assert_awaited_once()
