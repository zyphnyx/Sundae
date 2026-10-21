"""ENUMERATED_LIST_CHUNK_BOUNDARY_TRUNCATION: independent nursery/laboratory lists."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from app.services import lean_retrieval as retrieval
from app.services.lean_source_spans import (
    has_incomplete_enumeration_tail, incomplete_fragment_reason, catalog_source_spans,
)
from app.services.lean_verification import LeanClaim, LeanDraft, LeanQuote, resolve_evidence_spans
from app.services.vector_search import RetrievedParentChunk
from tests.test_lean_answer import planned

EXAMPLES = [
    ('The following 3 items: (1) Nursery access logs remain inside the secure',
     'cabinet beside the inspection desk.\n\n(2) Seal trays.\n\n(3) Lock gates.'),
    ('The following four requirements namely (1) Check certificates.\n\n(2) Laboratory vendor calibration reports',
     'must include independent instrument measurements.\n\n(3) Verify storage.\n\n(4) Check delivery.'),
]


@pytest.mark.parametrize('head,tail', EXAMPLES)
def test_list_acquisition_hint_does_not_reject_complete_individual_claims(head, tail):
    assert incomplete_fragment_reason(head) is None
    assert has_incomplete_enumeration_tail(head)
    assert not has_incomplete_enumeration_tail(head + ' ' + tail)


@pytest.mark.parametrize('text', [
    'จำนวน ๓ รายการ ได้แก่ (๑) เก็บถาด (๒) ล้างถาด (๓) ตรวจถาด',
    'ทั้งหมดสามด้าน คือ (๑) เก็บถาด (๒) ล้างถาด (๓) ตรวจถาด',
    'The following 3 items: (1) Store. (2) Wash. (3) Inspect.',
    'The following 3 items: (2) Wash.',
    'The following 3 items: (1) Store. (3) Inspect.',
    'The following 3 items: (1) Store. (2) Wash. (1) Restart.',
])
def test_completed_or_unproven_sequence_does_not_trigger(text):
    assert not has_incomplete_enumeration_tail(text)


@pytest.mark.parametrize('text', [
    'จำนวน ๓ รายการ ได้แก่ (๑) เก็บถาด',
    'ทั้งหมดสามด้าน คือ (๑) เก็บถาด (๒) ล้างถาด',
    '3 points including 1. Store logs',
])
def test_generic_count_and_marker_forms(text):
    assert has_incomplete_enumeration_tail(text)


@pytest.mark.asyncio
@pytest.mark.parametrize('head,tail', EXAMPLES)
@pytest.mark.parametrize('mode', ['valid', 'budget', 'stale', 'other_document', 'gap', 'complete'])
async def test_acquisition_keeps_existing_active_scope_and_budget_checks(monkeypatch, head, tail, mode):
    a = RetrievedParentChunk(id='head', document_id='nursery', ingestion_run_id='active',
                             chunk_index=8, text=head)
    b = replace(a, id='tail', chunk_index=9, text=tail)
    if mode == 'stale': b = replace(b, ingestion_run_id='old')
    if mode == 'other_document': b = replace(b, document_id='other')
    if mode == 'gap': b = replace(b, chunk_index=10)
    if mode == 'complete': a = replace(a, text=head + ' ' + tail)
    fetch = AsyncMock(return_value=SimpleNamespace(status='ok', parents=(b,)))
    monkeypatch.setattr(retrieval, 'fetch_active_parent_page', fetch)
    result = await retrieval._include_boundary_continuations([a], available=[a, b],
        plan=planned(a.text).plan, organization_id='org', bot_id='bot', supabase=None,
        context_budget_chars=len(head) if mode == 'budget' else 10000, trace={})
    assert [p.id for p in result] == (['head', 'tail'] if mode == 'valid' else ['head'])
    if mode == 'complete': fetch.assert_not_awaited()


@pytest.mark.parametrize('head,tail', EXAMPLES)
@pytest.mark.parametrize('changed', [False, True])
def test_pairing_requires_literal_two_sided_continuation(head, tail, changed):
    parents = [RetrievedParentChunk(id='a', document_id='nursery', ingestion_run_id='active',
        chunk_index=8, text=head), RetrievedParentChunk(id='b', document_id='nursery',
        ingestion_run_id='active', chunk_index=9, text=tail)]
    spans = catalog_source_spans(parents)
    left = [s for s in spans if s['source'] == 1][-1]
    right = [s for s in spans if s['source'] == 2][0]
    text = head[left['start']:left['end']] + ' ' + tail[right['start']:right['end']]
    if changed: text = text.replace('secure', 'unsecured').replace('reports', 'invoices')
    draft = LeanDraft(status='answered', missing_fields=[], claims=[LeanClaim(text=text, evidence=[1])],
        evidence=[LeanQuote(source=1, span_id=left['span_id'])])
    result, valid = resolve_evidence_spans(draft, spans, {1:head, 2:tail},
        parents=parents, trace={}, stage='synthetic')
    assert len(result.claims[0].evidence) == (1 if changed else 2)
