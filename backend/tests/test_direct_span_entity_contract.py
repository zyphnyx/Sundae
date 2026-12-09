"""DIRECT_SPAN_FIELD_ORDER / ENTITY_SENTENCE_ECHO: synthetic depot and nursery."""
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.lean_source_spans import catalog_source_spans
from app.services.lean_verification import normalize_span_payload
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_reviewer_consistency import response


def test_direct_wire_order_matches_prompt_and_omits_evidence_table():
    schema = lean._generation_schema(unit_ids=('s1.b1', 's1.b2'), direct_spans=True)
    claim = schema['$defs']['LeanClaim']
    assert list(claim['properties']) == ['text', 'spans', 'entities', 'derivation']
    assert claim['required'] == ['text', 'spans', 'entities']
    assert 'evidence' not in schema['properties'] and 'evidence' not in schema['required']
    legacy = lean._generation_schema(unit_ids=('s1.b1',), direct_spans=False)
    assert 'evidence' in legacy['properties'] and 'evidence' in legacy['$defs']['LeanClaim']['properties']


@pytest.mark.parametrize('facts', [
    ['The depot opens at dawn.', 'The depot closes at dusk.'],
    ['The nursery opens at noon.', 'The nursery closes at sunset.'],
])
@pytest.mark.parametrize('style', ['collapsed', 'empty', 'missing', 'distinct'])
def test_misplaced_catalog_addresses_are_rescued_only_for_unambiguous_pattern(facts, style):
    p = planned('Heading.\n\n' + '\n\n'.join(facts))
    spans = catalog_source_spans(p.rag_result.parent_chunks)
    claims = [{'text': text, 'entities': [f's1.b{i + 2}'], 'spans': ['s1.b1']}
              for i, text in enumerate(facts)]
    for i, claim in enumerate(claims):
        if style == 'empty': claim['spans'] = []
        if style == 'missing': claim.pop('spans')
        if style == 'distinct': claim['spans'] = [f's1.b{i + 1}']
    original = {'status': 'answered', 'missing_fields': [], 'claims': claims}
    snapshot = json.dumps(original, sort_keys=True)
    normalized = normalize_span_payload(original, spans)
    assert json.dumps(original, sort_keys=True) == snapshot
    assert all(claim['entities'] == [] for claim in normalized['claims'])
    bound = [normalized['evidence'][claim['evidence'][0] - 1]['span_id'] for claim in normalized['claims']]
    assert bound == ([f's1.b{i + 1}' for i in range(2)] if style == 'distinct' else ['s1.b2', 's1.b3'])


def test_catalog_cleanup_does_not_override_legacy_or_rescue_invalid_explicit_address():
    spans = [{'span_id': 's1.b1', 'source': 1}, {'span_id': 's1.b2', 'source': 1}]
    legacy = {'evidence': [{'source': 1, 'span_id': 's1.b1'}],
              'claims': [{'text': 'The seal is intact.', 'entities': ['s1.b2'], 'evidence': [1]}]}
    result = normalize_span_payload(legacy, spans)
    assert result['claims'][0]['entities'] == [] and result['claims'][0]['evidence'] == [1]
    assert result['evidence'] == legacy['evidence']
    bad = {'claims': [{'text': 'The seal is intact.', 'spans': ['s9.b9'], 'entities': ['s1.b2']}]}
    with pytest.raises(ValueError, match='lean_invalid_reference_protocol'):
        normalize_span_payload(bad, spans)


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim', [
    ('Inspection window: 7 June 2031 to 14 June 2031.', 'The start date is 7 June 2031.'),
    ('กำหนดตรวจเริ่มวันที่ ๙ สิงหาคม ๒๕๗๔', 'วันเริ่มต้นคือ 9 สิงหาคม 2574'),
])
async def test_date_echo_is_removed_but_named_entity_extraction_is_still_required(monkeypatch, source, claim):
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps({'entity_mentions': [[]]})}}])
    reviewer = AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[claim, 's1.b1']]))
    trace = {}
    result = await lean.finalize_lean_response(response(claim), planned(source), review_fn=reviewer, trace=trace)
    assert result.answer and not result.dropped
    audit = trace['lean_entity_audit'][0]
    assert audit['unsupported'] == audit['not_in_claim'] == []
    assert set(audit['ignored_mentions']) == {claim, 's1.b1'}
    assert len(calls) == 1  # One extraction-only repair, never another support verdict.


@pytest.mark.asyncio
@pytest.mark.parametrize('domain', ['nursery', 'depot'])
async def test_truncated_prose_echo_preserves_names_without_requiring_a_prose_entity(monkeypatch, domain):
    claim = f'The {domain} must inspect every sealed container before dispatch and record the location of every inspected container in the operational register before handing it to the next shift.'
    calls = _mock_generation_transport(monkeypatch, [])
    trace = {}
    result = await lean.finalize_lean_response(response(claim), planned(claim), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[claim[:160]]])))
    assert result.answer and not result.dropped and not calls
    assert trace['lean_entity_audit'][0]['ignored_mentions'] == [claim[:160]]


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,name', [
    ('Cedar Logistics is responsible for inspections.', 'Juniper Logistics is responsible for inspections.', 'Juniper Logistics'),
    ('ผู้รับผิดชอบคือบริษัทใบชา', 'ผู้รับผิดชอบคือบริษัทแสงดาว', 'บริษัทแสงดาว'),
])
async def test_fabricated_embedded_name_in_echo_still_fails_strict_audit(monkeypatch, source, claim, name):
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps({'entity_mentions': [[name]]})}}])
    trace = {}
    result = await lean.finalize_lean_response(response(claim), planned(source), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[claim]])))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'
    assert name in trace['lean_entity_audit'][0]['unsupported'] and len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('bad', ['echo', 'wrong_count', 'unknown_name'])
async def test_entity_echo_repair_is_bounded_and_fails_closed(monkeypatch, bad):
    claim = 'The start date is 7 June 2031.'
    mentions = {'echo': [[claim]], 'wrong_count': [], 'unknown_name': [['Invented Council']]}[bad]
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps({'entity_mentions': mentions})}}])
    result = await lean.finalize_lean_response(response(claim), planned('Inspection window: 7 June 2031.'),
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[claim]])))
    assert len(calls) == 1
    assert not result.answer and result.rejection_reason == 'lean_support_review_failed'


@pytest.mark.asyncio
@pytest.mark.parametrize('main_echo', [False, True], ids=['outside-only', 'echo-only'])
@pytest.mark.parametrize('source,claim', [
    ('Cedar Logistics is responsible for inspections.', 'Juniper Logistics is responsible for inspections.'),
    ('ผู้รับผิดชอบคือบริษัทใบชา', 'ผู้รับผิดชอบคือบริษัทแสงดาว'),
])
async def test_repeated_clause_echo_cannot_hide_fabricated_name(monkeypatch, source, claim, main_echo):
    calls = _mock_generation_transport(monkeypatch, [
        {'message': {'content': json.dumps({'entity_mentions': [[claim]]})}},
    ])
    trace = {}
    review = lean.SupportReview(supported=[True], entity_mentions=[[claim if main_echo else 'OutsideDummy']])
    result = await lean.finalize_lean_response(response(claim), planned(source), trace=trace,
                                              review_fn=AsyncMock(return_value=review))
    assert len(calls) == 1
    assert result.answer is None and result.rejection_reason == 'lean_support_review_failed'
    assert trace['lean_entity_mention_repair']['reason'] == 'invalid_entity_extraction'


@pytest.mark.asyncio
@pytest.mark.parametrize('cite_echo', [True, False])
async def test_repaired_echo_without_names_requires_its_own_citation(monkeypatch, cite_echo):
    echo = 'The nursery is open every morning'
    claim = echo + ' for visitors.'
    evidence = [lean.LeanQuote(source=1, quote=echo), lean.LeanQuote(source=2, quote='Visitors may enter daily.')]
    draft = lean.LeanDraft(status='answered', missing_fields=[], evidence=evidence, claims=[
        lean.LeanClaim(text=claim, evidence=[1 if cite_echo else 2], entities=[])])
    calls = _mock_generation_transport(monkeypatch, [
        {'message': {'content': json.dumps({'entity_mentions': [[echo]]})}}])
    if cite_echo:
        clean, ignored = await lean._sanitize_entity_mentions(draft, [['OutsideDummy']])
        assert clean == [[]] and echo in ignored[0]
    else:
        with pytest.raises(ValueError, match='^lean_review_malformed_response$'):
            await lean._sanitize_entity_mentions(draft, [['OutsideDummy']])
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_long_fabricated_name_is_not_an_echo_because_of_length(monkeypatch):
    name = 'Northern International Observatory for Cooperative Agricultural Instrumentation Research'
    calls = _mock_generation_transport(monkeypatch, [])
    result = await lean.finalize_lean_response(response(name), planned('Southern Laboratory.'),
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[name]])))
    assert not result.answer and not calls


@pytest.mark.asyncio
@pytest.mark.parametrize('facts', [
    ['Depot crates hold 6 jars.', 'Depot racks hold 9 jars.'],
    ['Nursery trays hold 8 pots.', 'Nursery benches hold 4 pots.'],
])
async def test_rescued_addresses_reach_verification_without_weakening_numeric_gate(facts):
    from tests.test_lean_unit_citations import unit_review
    p = planned('Opening notice.\n\n' + '\n\n'.join(facts))
    claims = [{'text': fact, 'spans': ['s1.b1'], 'entities': [f's1.b{i + 2}']}
              for i, fact in enumerate(facts)]
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': claims})
    result = await lean.finalize_lean_response(raw, p, review_fn=unit_review(True, True))
    assert result.answer and all(fact in result.answer for fact in facts)
    claims[0]['text'] = facts[0].replace('6', '7').replace('8', '7')
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': claims})
    result = await lean.finalize_lean_response(raw, p, review_fn=unit_review(True))
    assert result.answer and [reason for _, reason in result.dropped] == ['unsupported_number']


@pytest.mark.asyncio
async def test_internal_date_clause_echo_is_repaired_without_discarding_real_name(monkeypatch):
    source = 'The depot is assigned to Iris. Inspection window: 7 June 2031.'
    claim = 'The depot is assigned to Iris, and the inspection start date is 7 June 2031.'
    echo = 'the inspection start date is 7 June 2031'
    calls = _mock_generation_transport(monkeypatch, [{'message': {'content': json.dumps({'entity_mentions': [['Iris']]})}}])
    trace = {}
    result = await lean.finalize_lean_response(response(claim, ['Iris']), planned(source), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[['Iris', echo]])))
    assert result.answer and len(calls) == 1
    assert trace['lean_entity_audit'][0]['mentions'] == ['Iris']
    assert trace['lean_entity_audit'][0]['ignored_mentions'] == [echo]


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['timeout', 'malformed_json'])
async def test_audit_extraction_system_error_is_not_hidden_as_safe_abstention(monkeypatch, failure):
    import httpx
    claim = 'The start date is 7 June 2031.'
    chat = AsyncMock(side_effect=httpx.ReadTimeout('synthetic timeout')) if failure == 'timeout' else AsyncMock(return_value='{')
    monkeypatch.setattr(lean, '_chat', chat)
    trace = {}
    result = await lean.finalize_lean_response(response(claim), planned('Inspection window: 7 June 2031.'), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[[claim]])))
    assert not result.answer and result.rejection_reason == 'lean_support_review_failed'
    assert trace['lean_final_error']['code'] == ('lean_review_timeout' if failure == 'timeout' else 'lean_review_malformed_response')
    assert trace['lean_entity_mention_repair']['status'] == 'system_error'
    chat.assert_awaited_once()
