"""DERIVED_COUNT: response-visible items with individual source and meaning checks."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft
from tests.test_lean_generation_retry import _mock_generation_transport

DOMAINS = [
    ('Approved workshop stations: Beacon, Cedar, Maple.', ['Beacon','Cedar','Maple'],
     'There are 3 approved stations.', 'How many workshop stations are listed?'),
    ('แปลงสมุนไพรที่อนุมัติ: กระเพรา โหระพา สะระแหน่', ['กระเพรา','โหระพา','สะระแหน่'],
     'มีแปลงสมุนไพรที่อนุมัติทั้งหมด 3 แปลง', 'มีแปลงสมุนไพรที่อนุมัติกี่แปลง'),
]

def counted(text, items):
    value=json.loads(unit_draft(text,[]))
    value['claims'][0]['derivation']={'operation':'count','items':items}
    return json.dumps(value,ensure_ascii=False)

def count_review(*flags, complete=True):
    value={'absence_claims': [], 'supported':[True],'entities_complete':[True],'items_supported':[list(flags)],
        'query_satisfied':True,'scope_complete':complete}
    return AsyncMock(return_value=SimpleNamespace(**value,model_dump=lambda:value))

@pytest.mark.asyncio
@pytest.mark.parametrize('source,items,claim,question',DOMAINS)
async def test_count_items_are_visible_and_individually_reviewed(source,items,claim,question):
    review=count_review(True,True,True)
    result=await lean.finalize_lean_response(counted(claim,items),planned(source,query=question),review_fn=review)
    assert result.answer and claim in result.answer
    for item in items:assert f'  - {item} [1]' in result.answer
    assert len([line for line in result.answer.splitlines() if line.startswith('  - ')])==3

@pytest.mark.asyncio
@pytest.mark.parametrize('source,items,claim,question',DOMAINS)
async def test_matching_source_number_cannot_mask_mismatched_computed_count(source,items,claim,question):
    source+='\nArchived inspection code: 2.'
    wrong=claim.replace('3','2');review=count_review(True,True,True)
    result=await lean.finalize_lean_response(counted(wrong,items),planned(source,query=question),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_unsupported_number'
    review.assert_not_awaited()

@pytest.mark.asyncio
@pytest.mark.parametrize('source,items,claim,question',DOMAINS)
@pytest.mark.parametrize('flags',[(True,False,True),(True,True),(True,True,True,True)])
async def test_failed_or_missing_individual_verdict_refuses_count(source,items,claim,question,flags):
    result=await lean.finalize_lean_response(counted(claim,items),planned(source,query=question),
        review_fn=count_review(*flags))
    assert result.answer is None and result.rejection_reason in {'lean_claim_unsupported','lean_review_malformed_response'}

@pytest.mark.asyncio
@pytest.mark.parametrize('source,items,claim,question',DOMAINS)
async def test_count_item_must_exist_in_cited_unit_not_other_source(source,items,claim,question):
    first=source.replace(items[-1],'');p=planned(first,source,query=question)
    review=count_review(True,True,True)
    result=await lean.finalize_lean_response(counted(claim,items),p,review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_unsupported_number'
    review.assert_not_awaited()

@pytest.mark.asyncio
@pytest.mark.parametrize('source,items,claim,question',DOMAINS)
async def test_sample_never_authorizes_total_count(source,items,claim,question):
    result=await lean.finalize_lean_response(counted(claim,items),planned(source,query=question),
        review_fn=count_review(True,True,True,complete=False))
    assert result.answer is None and result.rejection_reason=='lean_required_scope_incomplete'

@pytest.mark.asyncio
async def test_item_numeric_labels_do_not_change_response_count():
    source='Workshop bays: Bay 7, Bay 9.'
    raw=counted('There are 2 bays: Bay 7, Bay 9.',['Bay 7','Bay 9'])
    result=await lean.finalize_lean_response(raw,planned(source,query='How many bays are listed?'),
        review_fn=count_review(True,True))
    assert result.answer and '  - Bay 7 [1]' in result.answer

@pytest.mark.asyncio
async def test_real_reviewer_requests_individual_item_flags(monkeypatch):
    source,items,claim,question=DOMAINS[0]
    value={'absence_claims': [], 'supported':[True],'entity_mentions':[[]],'items_supported':[[True,True,True]],
        'query_satisfied':True,'scope_complete':True}
    calls=_mock_generation_transport(monkeypatch,[{'message':{'content':json.dumps(value)}}])
    result=await lean.finalize_lean_response(counted(claim,items),planned(source,query=question))
    assert result.answer
    assert 'items_supported' in calls[0]['format']['required']

@pytest.mark.asyncio
async def test_condition_dropped_from_counted_item_stays_refused():
    source='Workshop station Beacon is approved only during inspection. Cedar is approved.'
    raw=counted('There are 2 approved stations.',['Beacon','Cedar'])
    result=await lean.finalize_lean_response(raw,planned(source,query='How many stations are approved?'),
        review_fn=count_review(False,True))
    assert result.answer is None and result.rejection_reason=='lean_claim_unsupported'

@pytest.mark.asyncio
async def test_derived_count_refuses_when_review_disabled(monkeypatch):
    source,items,claim,question=DOMAINS[0]
    monkeypatch.setattr(lean,'get_settings',lambda:SimpleNamespace(rag_lean_max_claims=20,rag_lean_semantic_review=False))
    # A historical quote draft also cannot bypass individual review.
    value=json.loads(counted(claim,items));value['evidence']=[{'source':1,'quote':source}]
    result=await lean.finalize_lean_response(json.dumps(value),planned(source,query=question))
    assert result.answer is None and result.rejection_reason=='lean_count_review_required'

@pytest.mark.asyncio
@pytest.mark.parametrize('source,items,claim,question',DOMAINS)
async def test_one_character_item_changes_and_duplicate_items_refuse(source,items,claim,question):
    changed=[*items[:-1],items[-1][:-1]+('า' if 'แปลง' in source else 'x')]
    duplicate=[items[0],items[0],items[2]]
    for values in (changed,duplicate):
        result=await lean.finalize_lean_response(counted(claim,values),planned(source,query=question),
            review_fn=count_review(True,True,True))
        assert result.answer is None

@pytest.mark.asyncio
@pytest.mark.parametrize('source,items,claim,question',DOMAINS)
async def test_positive_item_flags_cannot_override_failed_full_meaning_review(source,items,claim,question):
    review=count_review(True,True,True);review.return_value.supported=[False]
    result=await lean.finalize_lean_response(counted(claim,items),planned(source,query=question),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_claim_unsupported'

@pytest.mark.asyncio
async def test_bad_count_cannot_disappear_into_a_partial_factual_answer():
    source='Approved workshop stations: Beacon, Cedar, Maple. Nora supervises.'
    value=json.loads(counted('There are 2 approved stations.',['Beacon','Cedar','Maple']))
    value['claims'].append({'text':'Nora supervises.','entities':['Nora'],'evidence':[1]})
    review=count_review();review.return_value.items_supported=[[]]
    result=await lean.finalize_lean_response(json.dumps(value),planned(source),review_fn=review)
    assert result.answer is None and result.rejection_reason=='lean_required_scope_incomplete'
