"""CITATION_SCOPE_LEAK: support review is bound to each cited source unit."""
from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.lean_source_spans import catalog_source_spans
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft, unit_review
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField


EXAMPLES = (
    (
        "Nursery irrigation is inspected on Thursday.",
        "The seedling room uses filtered water.",
    ),
    (
        "Freight seals are audited every fourteen days.",
        "The loading bay has a blue safety gate.",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize('issuer_fact,edition_fact,issuer,query', [
    ('The orchard guide was prepared by Meadow Circle.',
     'The orchard guide is edition 7.', 'Meadow Circle',
     'Who prepared the orchard guide and what is its edition?'),
    ('คู่มือแปลงผักจัดทำโดยกลุ่มสายหมอก',
     'คู่มือแปลงผักเป็นฉบับที่ 7', 'กลุ่มสายหมอก',
     'ใครจัดทำคู่มือแปลงผักและเป็นฉบับที่เท่าใด'),
])
@pytest.mark.parametrize('edition_supported', [False, True])
async def test_record_replay_preserves_supported_field_after_numeric_drop(
    monkeypatch, issuer_fact, edition_fact, issuer, query, edition_supported,
):
    """Mock verdicts test evidence transport and strict scope, not LLM accuracy."""
    source = '18 42 73\n\n' + issuer_fact
    if edition_supported:
        source += '\n\n' + edition_fact
    p = planned(source, query=query)
    spec = AnswerSpecification(
        AnswerShape.RECORD, operation='extract', cardinality='one', allow_partial=False,
        requested_fields=(RequestedField('issuer', 'Preparing organization', required=True),
                          RequestedField('edition', 'Edition number', required=True)),
    )
    p = replace(p, plan=replace(p.plan, answer_spec=spec))
    raw = json.dumps({
        'status': 'answered', 'missing_fields': [],
        'evidence': [{'source': 1, 'span_id': 's1.b1'},
                     {'source': 1, 'span_id': 's1.b2'},
                     *([{'source': 1, 'span_id': 's1.b3'}] if edition_supported else [])],
        'claims': [{'text': issuer_fact, 'evidence': [2], 'entities': [issuer]},
                   {'text': edition_fact, 'evidence': [3 if edition_supported else 1],
                    'entities': []}],
    }, ensure_ascii=False)

    async def inspect_compacted_review(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]['content'])
        claims = payload['draft']['claims']
        assert [c['text'] for c in claims] == (
            [issuer_fact, edition_fact] if edition_supported else [issuer_fact])
        for item, expected in zip(payload['claim_evidence'],
                                  [issuer_fact, edition_fact] if edition_supported else [issuer_fact]):
            quotes = [payload['draft']['evidence'][i - 1]['quote'] for i in item['evidence']]
            assert expected in quotes
            assert '18 42 73' not in quotes
        assert payload['excluded_claims'] == ([] if edition_supported else [
            {'text': edition_fact, 'reason': 'unsupported_number'}])
        return json.dumps({
            "absence_claims": [],
            'supported': [True] * len(claims),
            'entity_mentions': [[issuer]] + ([[]] if edition_supported else []),
            'field_support': {'issuer': [1], 'edition': [2] if edition_supported else []},
            'scope_complete': edition_supported,
            'query_satisfied': edition_supported,
            'auxiliary_claims': [],
            **({} if edition_supported else {'absence_drops': [], 'auxiliary_drops': []}),
        })

    chat = AsyncMock(side_effect=inspect_compacted_review)
    monkeypatch.setattr(lean, '_chat', chat)
    trace = {}
    result = await lean.finalize_lean_response(raw, p, trace=trace)
    chat.assert_awaited_once()
    assert trace['lean_support']['supported'] == ([True, True] if edition_supported else [True])
    assert trace['lean_support']['field_support']['issuer'] == [1]
    if edition_supported:
        assert result.answer and issuer_fact in result.answer and edition_fact in result.answer
        assert not result.partial
    else:
        assert (edition_fact, 'unsupported_number') in result.dropped
        assert result.answer is None
        assert result.rejection_reason == 'lean_required_scope_incomplete'


def _unit_draft(*, claim: str, cited_quote: str) -> lean.LeanDraft:
    quote = lean.LeanQuote(source=1, span_id="s1.b1", quote=cited_quote)
    quote._unit_citation = True
    return lean.LeanDraft(
        status="answered",
        missing_fields=[],
        evidence=[quote],
        claims=[lean.LeanClaim(text=claim, evidence=[1], entities=[])],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("fact", "unrelated"), EXAMPLES)
async def test_uncited_sibling_fact_cannot_enter_claim_support_context(
    monkeypatch, fact: str, unrelated: str,
):
    value = _unit_draft(claim=fact, cited_quote=unrelated)

    async def review(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]["content"])
        assert payload["request"]["sources"] == [
            {"source": 1, "document_name": None, "chunk_index": 0}
        ]
        assert payload["claim_evidence"] == [{
            "claim": 1,
            "evidence": [1],
        }]
        assert payload["draft"]["evidence"][0]["quote"] == unrelated
        assert "Resolve only that claim’s IDs" in messages[0]["content"]
        assert "Never use an ID that is not listed for this claim" in messages[0]["content"]
        assert "A shared ID is valid only when it is listed for this claim" in messages[0]["content"]
        return json.dumps({"absence_claims": [], "supported": [False], "entity_mentions": [[]]})

    chat = AsyncMock(side_effect=review)
    monkeypatch.setattr(lean, "_chat", chat)

    result = await lean.review_lean_claims(
        planned(f"{unrelated}\n\n{fact}"), value,
    )

    assert result.supported == [False]
    chat.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("fact", "unrelated"), EXAMPLES)
async def test_exact_cited_unit_remains_available_to_support_reviewer(
    monkeypatch, fact: str, unrelated: str,
):
    value = _unit_draft(claim=fact, cited_quote=fact)

    async def review(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]["content"])
        bound = payload["claim_evidence"][0]["evidence"]
        assert [payload["draft"]["evidence"][item - 1]["quote"] for item in bound] == [fact]
        assert unrelated not in json.dumps(payload, ensure_ascii=False)
        return json.dumps({"absence_claims": [], "supported": [True], "entity_mentions": [[]]})

    chat = AsyncMock(side_effect=review)
    monkeypatch.setattr(lean, "_chat", chat)

    result = await lean.review_lean_claims(
        planned(f"{fact}\n\n{unrelated}"), value,
    )

    assert result.supported == [True]
    chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_shared_unit_citations_use_one_copy_of_evidence(monkeypatch):
    fact1 = "Pump A operates at 12 bar in the primary loop."
    fact2 = "Pump A temperature threshold is 85 degrees Celsius."
    quote = lean.LeanQuote(source=1, span_id="s1.b1", quote=f"{fact1} {fact2}")
    quote._unit_citation = True
    draft = lean.LeanDraft(
        status="answered",
        missing_fields=[],
        evidence=[quote],
        claims=[
            lean.LeanClaim(text=fact1, evidence=[1], entities=[]),
            lean.LeanClaim(text=fact2, evidence=[1], entities=[]),
        ],
    )
    p = planned(f"{fact1} {fact2}")

    async def verify_tight(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]["content"])
        assert payload["draft"]["evidence"][0]["quote"] == f"{fact1} {fact2}"
        assert [item["evidence"] for item in payload["claim_evidence"]] == [[1], [1]]
        assert messages[-1]["content"].count(f"{fact1} {fact2}") == 1
        return json.dumps({"absence_claims": [], "supported": [True, True], "entity_mentions": [[], []]})

    monkeypatch.setattr(lean, "_chat", AsyncMock(side_effect=verify_tight))
    result = await lean.review_lean_claims(p, draft)
    assert result.supported == [True, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["Harbor", "Orchard"])
async def test_review_preserves_later_evidence_ids(monkeypatch, domain):
    quotes = [lean.LeanQuote(source=1, span_id=f"s1.b{index}",
                             quote=f"{domain} inspection record number {index}.")
              for index in range(1, 16)]
    for quote in quotes:
        quote._unit_citation = True
    draft = lean.LeanDraft(status="answered", missing_fields=[], evidence=quotes,
                           claims=[lean.LeanClaim(text=f"{domain} has inspection records.",
                                                 evidence=[9, 10, 15], entities=[])])

    async def verify(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]["content"])
        ids = payload["claim_evidence"][0]["evidence"]
        assert ids == [9, 10, 15]
        assert [payload["draft"]["evidence"][i - 1]["span_id"] for i in ids] == [
            "s1.b9", "s1.b10", "s1.b15"]
        return json.dumps({"absence_claims": [], "supported": [True], "entity_mentions": [[]]})

    monkeypatch.setattr(lean, "_chat", AsyncMock(side_effect=verify))
    assert (await lean.review_lean_claims(planned("Synthetic inspection records."), draft)).supported == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("first,second,context", [
    ("- Inspect the nursery beds.", "- Water the seed trays.", "Nursery procedures apply after inspection."),
    ("- Check the loading doors.", "- Record the freight seals.", "Freight procedures apply after inspection."),
])
@pytest.mark.parametrize("change,linked", [
    ("explicit_shared", True), ("same_scope", False), ("other_document", False), ("other_revision", False),
    ("other_scope", False), ("unverified_scope", False), ("nonadjacent", False),
])
async def test_sibling_context_stays_claim_specific(monkeypatch, first, second, context, change, linked):
    p = planned(first + "\n\n" + second, context)
    a, b = p.rag_result.parent_chunks
    a = replace(a, document_id="synthetic-doc", ingestion_run_id="rev-a", chunk_index=5,
                structural_scope_id="section-a", structurally_required=True)
    b = replace(b, document_id="synthetic-doc", ingestion_run_id="rev-a", chunk_index=4,
                structural_scope_id="section-a", structurally_required=True)
    changes = {"other_document": {"document_id": "other-doc"},
               "other_revision": {"ingestion_run_id": "rev-b"},
               "other_scope": {"structural_scope_id": "section-b"},
               "unverified_scope": {"structurally_required": False},
               "nonadjacent": {"chunk_index": 20}}
    if change in changes:
        b = replace(b, **changes[change])
    parents = [a, b]
    quotes = [lean.LeanQuote(source=1, span_id="s1.b1", quote=first),
              lean.LeanQuote(source=1, span_id="s1.b2", quote=second),
              lean.LeanQuote(source=2, span_id="s2.b1", quote=context)]
    for quote in quotes:
        quote._unit_citation = True
    draft = lean.LeanDraft(status="answered", missing_fields=[], evidence=quotes,
                           claims=[lean.LeanClaim(text=first[2:], evidence=[1, 3], entities=[]),
                                   lean.LeanClaim(text=second[2:], evidence=[2, 3] if linked else [2], entities=[])])
    result = lean._link_sibling_heading_units(draft, parents, catalog_source_spans(parents), {1, 2, 3})
    assert (3 in result.claims[1].evidence) is linked
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=parents))

    async def inspect_request(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]['content'])
        assert payload['claim_evidence'][0]['evidence'] == [1, 3]
        assert (3 in payload['claim_evidence'][1]['evidence']) is linked
        assert payload['draft']['evidence'][2]['quote'] == context
        return json.dumps({"absence_claims": [], 'supported': [True, True], 'entity_mentions': [[], []]})

    monkeypatch.setattr(lean, '_chat', AsyncMock(side_effect=inspect_request))
    assert (await lean.review_lean_claims(p, result)).supported == [True, True]


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,query,supported', [
    ('Workers inspect the trays before noon.', 'The trays are inspected before noon.',
     'When are the trays inspected?', True),
    ('Workers inspect the trays before noon.', 'The trays are inspected after noon.',
     'When are the trays inspected?', False),
    ('ตรวจถาดก่อนเที่ยง', 'ตรวจถาดในช่วงก่อนเที่ยง', 'ตรวจถาดเมื่อไร', True),
    ('ตรวจถาดก่อนเที่ยง', 'ตรวจถาดหลังเที่ยง', 'ตรวจถาดเมื่อไร', False),
])
async def test_mock_reviewer_verdict_controls_formatted_answer(monkeypatch, source, claim, query, supported):
    async def mock_review(messages, _schema, **_kwargs):
        prompt = messages[0]['content']
        payload = json.loads(messages[-1]['content'])
        assert 'condition' in prompt and 'Never use an ID that is not listed for this claim' in prompt
        ids = payload['claim_evidence'][0]['evidence']
        assert [payload['draft']['evidence'][i - 1]['quote'] for i in ids] == [source]
        return json.dumps({"absence_claims": [], 'supported': [supported], 'entity_mentions': [[]]})

    chat = AsyncMock(side_effect=mock_review)
    monkeypatch.setattr(lean, '_chat', chat)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source, query=query))
    chat.assert_awaited_once()
    if supported:
        assert result.answer == f'- {claim} [1]' and not result.partial
    else:
        assert result.answer is None and result.rejection_reason == 'lean_claim_unsupported'


@pytest.mark.asyncio
@pytest.mark.parametrize('spans_texts,claim_text,entities', [
    (
        (
            'คณะทำงานด้านความปลอดภัย\nประธานคณะทำงาน',
            'คณะทำงานด้านความปลอดภัย\nรองประธานคณะทำงาน',
            'คณะทำงานด้านความปลอดภัย\nนางสาวดารณี แสงจันทร์',
        ),
        'นางสาวดารณี แสงจันทร์ ร่วมอยู่ในคณะทำงานด้านความปลอดภัย',
        ['นางสาวดารณี แสงจันทร์'],
    ),
    (
        (
            'Harbor Oversight Panel\nChairperson',
            'Harbor Oversight Panel\nVice Chairperson',
            'Harbor Oversight Panel\nElena Vasquez',
        ),
        'Elena Vasquez serves on the Harbor Oversight Panel',
        ['Elena Vasquez'],
    ),
])
async def test_repeated_multiline_heading_prefix_does_not_link_sibling_spans(spans_texts, claim_text, entities):
    """REPEATED_HEADING_PREFIX_SIBLING_CONTAMINATION: shared first line of multi-line cards must not link sibling roles."""
    source = '\n\n'.join(spans_texts)
    p = planned(source, query='Who holds the role?')
    trace = {}
    result = await lean.finalize_lean_response(
        unit_draft(claim_text, entities, address='s1.b3'),
        p,
        review_fn=unit_review(True),
        trace=trace,
    )
    assert result.answer is not None
    assert not trace.get('lean_sibling_heading_links')


@pytest.mark.asyncio
async def test_repeated_slash_or_and_compound_prefix_not_linked_while_unique_compound_still_links():
    """Compound separators only link split sub-parts that are unique across sibling spans."""
    source = '\n\n'.join((
        'Operations Division / Chairperson',
        'Operations Division / Vice Chairperson',
        'Operations Division / Jordan Blake',
        'Cold Chain Audit / Calibration Checklist',
    ))
    p = planned(source, query='Which items apply?')
    trace_shared = {}
    res_shared = await lean.finalize_lean_response(
        unit_draft('Jordan Blake serves in the Operations Division', ['Jordan Blake'], address='s1.b3'),
        p,
        review_fn=unit_review(True),
        trace=trace_shared,
    )
    assert res_shared.answer is not None
    assert not trace_shared.get('lean_sibling_heading_links')

    trace_unique = {}
    await lean.finalize_lean_response(
        unit_draft(
            'Calibration Checklist applies alongside Jordan Blake',
            ['Jordan Blake', 'Calibration Checklist'],
            address='s1.b3',
        ),
        p,
        review_fn=unit_review(True),
        trace=trace_unique,
    )
    assert trace_unique.get('lean_sibling_heading_links') == [
        {'claim': 1, 'source': 1, 'span_id': 's1.b4'},
    ]


@pytest.mark.asyncio
async def test_e2e_finalize_with_mock_transport_blocks_sibling_role_prefix_contamination(monkeypatch):
    """Production entrypoint via httpx.MockTransport never leaks sibling role spans into review evidence."""
    import httpx

    source = '\n\n'.join((
        'คณะทำงานด้านความปลอดภัย\nประธานคณะทำงาน',
        'คณะทำงานด้านความปลอดภัย\nรองประธานคณะทำงาน',
        'คณะทำงานด้านความปลอดภัย\nนางสาวดารณี แสงจันทร์',
    ))
    p = planned(source, query='นางสาวดารณี แสงจันทร์ ดำรงตำแหน่งใดในคณะทำงานด้านความปลอดภัย')
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation='extract',
        cardinality='one',
        allow_partial=False,
        requested_fields=(
            RequestedField('role', 'role held by Daranee Saengchan', required=True),
        ),
    )
    p = replace(p, plan=replace(p.plan, answer_spec=spec))
    draft_json = unit_draft(
        'นางสาวดารณี แสงจันทร์ ดำรงตำแหน่งรองประธานในคณะทำงานด้านความปลอดภัย',
        ['นางสาวดารณี แสงจันทร์'],
        address='s1.b3',
    )
    captured_requests: list[tuple[str, str, dict]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_requests.append((request.method, str(request.url), body))
        required_props = set(body['format'].get('required', []))
        if 'field_support' in required_props or 'supported' in required_props:
            return httpx.Response(200, json={'message': {'content': json.dumps({
                "absence_claims": [],
                'supported': [False],
                'query_satisfied': False,
                'scope_complete': False,
                'entities_complete': [True],
                'field_support': {'role': []},
                'auxiliary_claims': [],
                'entity_mentions': [['นางสาวดารณี แสงจันทร์']],
            })}})
        return httpx.Response(200, json={'message': {'content': json.dumps({
            'entity_mentions': [['นางสาวดารณี แสงจันทร์']],
        })}})

    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: client_class(transport=transport, **kwargs))

    result = await lean.finalize_lean_response(draft_json, p)
    assert result.answer is None
    assert result.rejection_reason == 'lean_claim_unsupported'
    assert len(captured_requests) >= 1
    review_method, review_url, review_body = captured_requests[-1]
    assert review_method == 'POST'
    assert review_url.endswith('/api/chat')
    assert review_body['options']['temperature'] == 0.0
    assert isinstance(review_body['format'], dict) and review_body['format']['type'] == 'object'
    assert review_body['format'].get('additionalProperties') is False
    review_payload = json.loads(review_body['messages'][-1]['content'])
    assert review_payload['request']['answer_specification']['requested_fields']
    assert review_payload['claim_evidence'] == [{'claim': 1, 'evidence': [1]}]
    evidence_quotes = [item['quote'] for item in review_payload['draft']['evidence']]
    assert evidence_quotes == ['คณะทำงานด้านความปลอดภัย\nนางสาวดารณี แสงจันทร์']
    assert all('รองประธาน' not in q for q in evidence_quotes)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'blocks,claim_text',
    [
        (
            (
                'Operations Division / Chairperson',
                'Operations Division / Vice Chairperson',
                'Operations Division / Jordan Blake',
            ),
            'Jordan Blake is Vice Chairperson in the Operations Division',
        ),
        (
            (
                'ฝ่ายปฏิบัติการ และ ประธาน',
                'ฝ่ายปฏิบัติการ และ รองประธาน',
                'ฝ่ายปฏิบัติการ และ นายสมบัติ ใจดี',
            ),
            'นายสมบัติ ใจดี เป็นรองประธานในฝ่ายปฏิบัติการ',
        ),
        (
            (
                'Safety Review Panel\nChairperson',
                'Safety Review Panel\nVice Chairperson',
                'Safety Review Panel\nMorgan Lee',
            ),
            'Morgan Lee serves on Safety Review Panel Vice Chairperson',
        ),
        (
            (
                'คณะกรรมการตรวจสอบภายใน\nประธาน',
                'คณะกรรมการตรวจสอบภายใน\nรองประธาน',
                'คณะกรรมการตรวจสอบภายใน\nนางสาวกัลยา ศรีสุข',
            ),
            'นางสาวกัลยา ศรีสุข เป็นคณะกรรมการตรวจสอบภายใน รองประธาน',
        ),
    ],
)
async def test_repeated_slash_and_multiline_sibling_cards_never_link_role_parts(blocks, claim_text):
    source = '\n\n'.join(blocks)
    p = planned(source, query='Who holds which role?')
    trace = {}
    res = await lean.finalize_lean_response(
        unit_draft(claim_text, [], address='s1.b3'),
        p,
        review_fn=unit_review(False),
        trace=trace,
    )
    assert res.answer is None
    assert res.rejection_reason == 'lean_claim_unsupported'
    assert not trace.get('lean_sibling_heading_links')


@pytest.mark.asyncio
async def test_e2e_finalize_with_mock_transport_blocks_attack_variants_and_malformed_verdicts(monkeypatch):
    """Verify both repeated-prefix sibling isolation and protocol failure modes via MockTransport."""
    import httpx

    source = '\n\n'.join((
        'Operations Division / Chairperson',
        'Operations Division / Vice Chairperson',
        'Operations Division / Jordan Blake',
    ))
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation='extract',
        cardinality='one',
        allow_partial=False,
        requested_fields=(
            RequestedField('role', 'Role held by Jordan Blake', required=True),
        ),
    )
    p = replace(
        planned(source, query='What role does Jordan Blake hold?'),
        plan=replace(planned(source, query='What role does Jordan Blake hold?').plan, answer_spec=spec),
    )
    draft_json = unit_draft('Jordan Blake is Vice Chairperson in the Operations Division', ['Jordan Blake'], address='s1.b3')
    client_class = httpx.AsyncClient

    # 1. Confirm s1.b2 never leaks into outbound review payload and rejection_reason is exact.
    captured: list[dict] = []

    def respond_unsupported(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        return httpx.Response(200, json={'message': {'content': json.dumps({
            "absence_claims": [],
            'supported': [False],
            'query_satisfied': False,
            'scope_complete': False,
            'entities_complete': [True],
            'field_support': {'role': []},
            'auxiliary_claims': [],
            'entity_mentions': [['Jordan Blake']],
        })}})

    transport_ok = httpx.MockTransport(respond_unsupported)
    monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: client_class(transport=transport_ok, **kwargs))
    res = await lean.finalize_lean_response(draft_json, p)
    assert res.rejection_reason == 'lean_claim_unsupported'
    payload = json.loads(captured[0]['messages'][-1]['content'])
    assert [e['quote'] for e in payload['draft']['evidence']] == ['Operations Division / Jordan Blake']

    # 2. Malformed JSON, wrong nested type, schema OOB (>20), claim-count OOB ([2]), conflicting verdict.
    bad_responses = [
        ('{not valid json', 'lean_support_review_failed', 'lean_review_malformed_response'),
        (json.dumps({
            "absence_claims": [],
            'supported': [True],
            'query_satisfied': True,
            'scope_complete': True,
            'field_support': {'role': [1]},
            'auxiliary_claims': [],
            'entity_mentions': 123,
        }), 'lean_support_review_failed', 'lean_review_malformed_response'),
        (json.dumps({
            "absence_claims": [],
            'supported': [True],
            'query_satisfied': True,
            'scope_complete': True,
            'entities_complete': [True],
            'field_support': {'role': [1]},
            'auxiliary_claims': [99],
            'entity_mentions': [['Jordan Blake']],
        }), 'lean_support_review_failed', 'lean_review_malformed_response'),
        (json.dumps({
            "absence_claims": [],
            'supported': [True],
            'query_satisfied': True,
            'scope_complete': True,
            'entities_complete': [True],
            'field_support': {'role': [1]},
            'auxiliary_claims': [2],
            'entity_mentions': [['Jordan Blake']],
        }), 'lean_review_malformed_response', None),
        (json.dumps({
            "absence_claims": [],
            'supported': [True],
            'query_satisfied': True,
            'scope_complete': True,
            'entities_complete': [True],
            'field_support': {'role': [1]},
            'auxiliary_claims': [1],
            'entity_mentions': [['Jordan Blake']],
        }), 'lean_review_malformed_response', None),
    ]
    for content, expected_reason, expected_err_code in bad_responses:
        def respond_bad(_request: httpx.Request, *, _c=content) -> httpx.Response:
            return httpx.Response(200, json={'message': {'content': _c}})

        transport_bad = httpx.MockTransport(respond_bad)
        monkeypatch.setattr(lean.httpx, 'AsyncClient', lambda **kwargs: client_class(transport=transport_bad, **kwargs))
        tr = {}
        bad_res = await lean.finalize_lean_response(draft_json, p, trace=tr)
        assert bad_res.answer is None
        assert bad_res.rejection_reason == expected_reason
        if expected_err_code is not None:
            assert tr['lean_final_error']['code'] == expected_err_code
