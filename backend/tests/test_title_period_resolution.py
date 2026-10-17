"""TITLE_PERIOD_QUALIFIER_CONFLATION: synthetic dated editions."""
from dataclasses import replace

import pytest
from app.services.query_orchestrator import build_semantic_query_plan
from app.services.semantic_query_planner import SemanticDecision, PlannedField
from app.services.title_identity import matching_document_ids
from tests.test_title_identity import _document, _identity


@pytest.mark.asyncio
@pytest.mark.parametrize('title,period,filename', [
    ('Orchard Operations Review', 'Q2 2031', 'orchard-q2-2031.pdf'),
    ('Workshop Safety Bulletin', 'Edition 4', 'workshop-edition-4.pdf'),
])
async def test_unique_base_title_and_supported_period_resolve(title, period, filename):
    document = _document('target', filename, title)
    reference = title + ' ' + period
    query = 'Summarize ' + reference
    async def planner(**kwargs):
        return SemanticDecision(intent='document_overview', operation='summarize', answer_shape='summary',
            cardinality='one', evidence_domains=('document_content',), standalone_query=query,
            retrieval_query=query, requested_fields=(PlannedField('summary', 'key points'),),
            document_reference_kind='named', document_reference_text=reference, scope={'document': reference})
    assert matching_document_ids(query, (document,), reference_text=reference) == ('target',)
    plan = await build_semantic_query_plan(query, organization_id='org', bot_id='bot',
        authorized_documents=(document,), semantic_plan_fn=planner)
    assert plan.resolved_documents == (document,) and plan.clarification_reason is None
    assert plan.answer_spec.scope['document'] == title


@pytest.mark.asyncio
async def test_duplicate_edition_support_requires_clarification():
    title, period = 'Nursery Dispatch Review', 'Q3 2032'
    docs = tuple(_document(f'doc-{i}', f'upload-{i}.pdf', title,
                          run_id=f'run-{i}') for i in range(2))
    docs = tuple(replace(doc, title_identities=(*doc.title_identities,
        _identity(period, run_id=doc.active_ingestion_run_id))) for doc in docs)
    ref = title + ' ' + period
    async def planner(**kwargs):
        return SemanticDecision(intent='fact_qa', operation='extract', answer_shape='scalar', cardinality='one',
            evidence_domains=('document_content',), standalone_query=ref, retrieval_query=ref,
            document_reference_kind='named', document_reference_text=ref, scope={'document': ref})
    plan = await build_semantic_query_plan(ref, organization_id='org', bot_id='bot',
        authorized_documents=docs, semantic_plan_fn=planner)
    assert plan.clarification_reason == 'multiple_documents' and plan.direct_answer


@pytest.mark.parametrize('filename,metadata', [
    ('review-q1-2031.pdf', ()), ('opaque.pdf', ()),
    ('review-q2-2031.pdf', ('Q1 2031',)),
])
def test_missing_or_conflicting_period_never_matches(filename, metadata):
    doc = _document('target', filename, 'Orchard Operations Review')
    doc = replace(doc, title_identities=(*doc.title_identities, *(_identity(value) for value in metadata)))
    ref = 'Orchard Operations Review Q2 2031'
    assert matching_document_ids(ref, (doc,), reference_text=ref) == ()


def test_immediate_query_period_selects_edition_without_model_reference():
    title = 'Orchard Operations Review'
    docs = (_document('spring', 'orchard-q1-2031.pdf', title),
            _document('summer', 'orchard-q2-2031.pdf', title))
    assert matching_document_ids(title + ' Q2 2031', docs) == ('summer',)
    assert matching_document_ids(title, docs) == ('spring', 'summer')


def test_stale_period_title_is_not_period_support():
    doc = _document('target', 'opaque.pdf', 'Nursery Dispatch Review')
    doc = replace(doc, title_identities=(*doc.title_identities, _identity('Q3 2032', run_id='stale')))
    assert matching_document_ids('Nursery Dispatch Review Q3 2032', (doc,)) == ()


def test_thai_quarter_and_digits_are_typed_period_metadata():
    title = 'คู่มือการขนส่งในโรงเพาะชำ'
    doc = _document('target', 'nursery-q2-2574.pdf', title)
    ref = title + ' ไตรมาส ที่ ๒ ปี๒๕๗๔'
    assert matching_document_ids(ref, (doc,), reference_text=ref) == ('target',)


@pytest.mark.parametrize('title', ['รายงานการดูแลสวนผลไม้', 'รายงานการขนส่งในโรงเพาะชำ'])
def test_unspaced_thai_period_keeps_exact_full_reference_boundary(title):
    doc = _document('target', 'quarterly-2574-q2.pdf', title)
    ref = title + 'ไตรมาส 2 ปี 2574'
    assert matching_document_ids(ref + ' สรุปประเด็นหลัก', (doc,), reference_text=ref) == ('target',)
    # The same full name embedded inside an unrelated compound is not a title.
    assert matching_document_ids('กลุ่ม' + ref, (doc,), reference_text=ref) == ()
