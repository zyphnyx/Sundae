"""CITATION_SCOPE_LEAK: support review is bound to each cited source unit."""
from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.lean_source_spans import catalog_source_spans
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft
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
            'supported': [True] * len(claims),
            'entity_mentions': [[issuer]] + ([[]] if edition_supported else []),
            'field_support': {'issuer': [1], 'edition': [2] if edition_supported else []},
            'scope_complete': edition_supported,
            'query_satisfied': edition_supported,
            'auxiliary_claims': [], 'auxiliary_drops': [],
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
        return json.dumps({"supported": [False], "entity_mentions": [[]]})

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
        return json.dumps({"supported": [True], "entity_mentions": [[]]})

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
        return json.dumps({"supported": [True, True], "entity_mentions": [[], []]})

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
        return json.dumps({"supported": [True], "entity_mentions": [[]]})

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
        return json.dumps({'supported': [True, True], 'entity_mentions': [[], []]})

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
        return json.dumps({'supported': [supported], 'entity_mentions': [[]]})

    chat = AsyncMock(side_effect=mock_review)
    monkeypatch.setattr(lean, '_chat', chat)
    result = await lean.finalize_lean_response(unit_draft(claim, []), planned(source, query=query))
    chat.assert_awaited_once()
    if supported:
        assert result.answer == f'- {claim} [1]' and not result.partial
    else:
        assert result.answer is None and result.rejection_reason == 'lean_claim_unsupported'
